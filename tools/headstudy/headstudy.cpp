// headstudy: experiment M9 (docs/DESIGN.md 6.1) on real data, CPU only.
//
//   headstudy --x NAME=FILE.f32 [--x ...] [--max-pos N] [--block P] --out DIR
//
// Inputs: x_final recordings (float32, rows of 2048, tools/headstudy/headdump) and the real Q6_K matrix output.weight
// ($RUE_MODEL). Every position's x is first passed through the act32 round trip (the activation the GPU head really
// multiplies: int8 per 32 values, scale maxabs/127), and ALL scores below are products with that x'.
//
// For each position and each workgroup of 1,024 rows (the grid of head_pre) it computes the exact logits E (Q6_K row . x')
// and the approximate scores A of the preselector designs
//   hi2    w~ = d sc (16 hi2 - 24.5)           (bit planes: the 2 high bits of q = lo4 | hi2 << 4)
//   hi3    w~ = d sc (8 hi3 - 28.5)            (3 high bits)
//   sk256, sk384   rank-r sketch  W ~ (W Vr) Vr^T  (Vr = top-r right singular vectors, subspace iteration on W^T W)
// and records, per (position, workgroup, design): tau16 / tau32 (16th / 32nd best approximate score), the approximate rank of
// the workgroup's true top-20, the exact logits of its top-16 / top-32 candidates, and the largest error |E - A|.
// The post-pass (per position, after all workgroups) merges them: miss rates with the guard off, kappa_obs, the global
// guard and the per-workgroup fallback of review F7.
// Output: report text on stdout (tables per text kind) + DIR/need_*.bin (per-position, per-workgroup guard margins).
#include <omp.h>
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"
#include "quant/quant.hpp"

using namespace rue;

static constexpr int K = 2048;
static constexpr int ROWS = 248320;
static constexpr int WGR = 1024;                       // rows per workgroup of head_pre
static constexpr int NWG = (ROWS + WGR - 1) / WGR;     // 243
static constexpr int NTOP = 20;

static double now() { return omp_get_wtime(); }

// ---------------------------------------------------------------------------------------------------------------------
// act32 round trip (docs/DESIGN.md 4): q = round_half_even(v * 127/maxabs), clamp +-127, d = maxabs / 127
static void act32_roundtrip(const float* v, float* out) {
  for (int b = 0; b < K / 32; ++b) {
    float mx = 0;
    for (int i = 0; i < 32; ++i) mx = std::max(mx, std::fabs(v[b * 32 + i]));
    if (mx == 0) { for (int i = 0; i < 32; ++i) out[b * 32 + i] = 0; continue; }
    float inv = 127.0f / mx, d = mx / 127.0f;
    for (int i = 0; i < 32; ++i) {
      float q = std::nearbyint(v[b * 32 + i] * inv);
      q = std::min(127.0f, std::max(-127.0f, q));
      out[b * 32 + i] = q * d;
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// Q6_K decode (own loops, checked against quant::dequantize_rows): q = lo4 | hi2 << 4, w = d * sc * (q - 32)
struct Q6Matrix {
  std::vector<float> w, w2, w3;      // exact, hi2 approximation, hi3 approximation (f32, row-major [ROWS][K])
};
static float h2f(uint16_t h) { return quant::f16_to_f32(h); }

static void decode_all(const gguf::Tensor& t, Q6Matrix& m) {
  m.w.resize((size_t)ROWS * K);
  m.w2.resize((size_t)ROWS * K);
  m.w3.resize((size_t)ROWS * K);
#pragma omp parallel for schedule(static)
  for (int r = 0; r < ROWS; ++r) {
    for (int sb = 0; sb < K / 256; ++sb) {
      const uint8_t* blk = t.data + (size_t)r * t.row_bytes() + sb * 210;
      const uint8_t* ql = blk;
      const uint8_t* qh = blk + 128;
      const int8_t* sc = (const int8_t*)(blk + 192);
      uint16_t dh;
      std::memcpy(&dh, blk + 208, 2);
      float d = h2f(dh);
      float* o = &m.w[(size_t)r * K + sb * 256];
      float* o2 = &m.w2[(size_t)r * K + sb * 256];
      float* o3 = &m.w3[(size_t)r * K + sb * 256];
      for (int h = 0; h < 2; ++h) {
        const uint8_t* qlh = ql + 64 * h;
        const uint8_t* qhh = qh + 32 * h;
        const int8_t* sch = sc + 8 * h;
        for (int l = 0; l < 32; ++l) {
          int is = l / 16;
          int q[4];
          q[0] = (qlh[l] & 15) | (((qhh[l] >> 0) & 3) << 4);
          q[1] = (qlh[l + 32] & 15) | (((qhh[l] >> 2) & 3) << 4);
          q[2] = (qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4);
          q[3] = (qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4);
          for (int k = 0; k < 4; ++k) {
            float s = d * (float)sch[is + 2 * k];
            int pos = 128 * h + 32 * k + l;
            o[pos] = s * (float)(q[k] - 32);
            o2[pos] = s * (16.0f * (float)(q[k] >> 4) - 24.5f);
            o3[pos] = s * (8.0f * (float)(q[k] >> 3) - 28.5f);
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------------------------------
// C[m][n] = sum_k A[m][k] * B[n][k]   (A: m x kk, B: n x kk, both row-major, K contiguous); 4x4 register blocks, AVX-512.
// Loop order: B slab of 4 rows outermost, all A rows inside (A block of <= 16-32 rows stays in L2, B streams once).
static inline float hsum(__m512 v) { return _mm512_reduce_add_ps(v); }
static void gemm_nt_serial(const float* A, int lda, int m, const float* B, int ldb, int n, int kk, float* C, int ldc) {
  for (int ni = 0; ni < n; ni += 4) {
    int nn = std::min(4, n - ni);
    for (int mi = 0; mi < m; mi += 4) {
      int mm = std::min(4, m - mi);
      __m512 acc[4][4];
      for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) acc[a][b] = _mm512_setzero_ps();
      const float* ap[4]; const float* bp[4];
      for (int a = 0; a < 4; ++a) ap[a] = A + (size_t)(mi + std::min(a, mm - 1)) * lda;
      for (int b = 0; b < 4; ++b) bp[b] = B + (size_t)(ni + std::min(b, nn - 1)) * ldb;
      for (int k = 0; k < kk; k += 16) {
        __m512 av[4], bv[4];
        for (int a = 0; a < 4; ++a) av[a] = _mm512_loadu_ps(ap[a] + k);
        for (int b = 0; b < 4; ++b) bv[b] = _mm512_loadu_ps(bp[b] + k);
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b) acc[a][b] = _mm512_fmadd_ps(av[a], bv[b], acc[a][b]);
      }
      for (int a = 0; a < mm; ++a) for (int b = 0; b < nn; ++b) C[(size_t)(mi + a) * ldc + ni + b] = hsum(acc[a][b]);
    }
  }
}
// parallel over blocks of 16 rows of A
static void gemm_nt(const float* A, int lda, int m, const float* B, int ldb, int n, int kk, float* C, int ldc) {
#pragma omp parallel for schedule(dynamic, 1)
  for (int mi = 0; mi < m; mi += 16)
    gemm_nt_serial(A + (size_t)mi * lda, lda, std::min(16, m - mi), B, ldb, n, kk, C + (size_t)mi * ldc, ldc);
}

// ---------------------------------------------------------------------------------------------------------------------
// subspace of the top right singular vectors of W: Vr (l x K, rows orthonormal), sorted by singular value
static void orthonormalise_rows(std::vector<double>& Q, int l, int n) {   // modified Gram-Schmidt on rows, twice
  for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < l; ++i) {
      double* qi = &Q[(size_t)i * n];
      for (int j = 0; j < i; ++j) {
        const double* qj = &Q[(size_t)j * n];
        double dot = 0;
        for (int t = 0; t < n; ++t) dot += qi[t] * qj[t];
        for (int t = 0; t < n; ++t) qi[t] -= dot * qj[t];
      }
      double nn = 0;
      for (int t = 0; t < n; ++t) nn += qi[t] * qi[t];
      nn = std::sqrt(nn);
      for (int t = 0; t < n; ++t) qi[t] /= nn;
    }
}

static void jacobi_eig(std::vector<double>& A, int n, std::vector<double>& evec, std::vector<double>& eval) {  // symmetric
  evec.assign((size_t)n * n, 0.0);
  for (int i = 0; i < n; ++i) evec[(size_t)i * n + i] = 1.0;
  for (int sweep = 0; sweep < 30; ++sweep) {
    double off = 0, tot = 0;
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) { tot += A[(size_t)i * n + j] * A[(size_t)i * n + j]; if (i != j) off += A[(size_t)i * n + j] * A[(size_t)i * n + j]; }
    if (off <= 1e-22 * tot) break;
    for (int p = 0; p < n - 1; ++p)
      for (int q = p + 1; q < n; ++q) {
        double apq = A[(size_t)p * n + q];
        if (std::fabs(apq) < 1e-300) continue;
        double theta = (A[(size_t)q * n + q] - A[(size_t)p * n + p]) / (2 * apq);
        double t = (theta >= 0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1));
        double c = 1 / std::sqrt(t * t + 1), s = t * c;
        for (int k = 0; k < n; ++k) {
          double akp = A[(size_t)k * n + p], akq = A[(size_t)k * n + q];
          A[(size_t)k * n + p] = c * akp - s * akq;
          A[(size_t)k * n + q] = s * akp + c * akq;
        }
        for (int k = 0; k < n; ++k) {
          double apk = A[(size_t)p * n + k], aqk = A[(size_t)q * n + k];
          A[(size_t)p * n + k] = c * apk - s * aqk;
          A[(size_t)q * n + k] = s * apk + c * aqk;
        }
        for (int k = 0; k < n; ++k) {
          double vkp = evec[(size_t)k * n + p], vkq = evec[(size_t)k * n + q];
          evec[(size_t)k * n + p] = c * vkp - s * vkq;
          evec[(size_t)k * n + q] = s * vkp + c * vkq;
        }
      }
  }
  eval.resize(n);
  for (int i = 0; i < n; ++i) eval[i] = A[(size_t)i * n + i];
}

// returns Vr as l_keep rows of K floats; also U = W Vr^T  (ROWS x l_keep), column order = singular value order
static void build_sketch(const Q6Matrix& m, int l_keep, std::vector<float>& Vr, std::vector<float>& U) {
  const int l = l_keep + 24;
  double t0 = now();
  // M = W^T W  (K x K) accumulated in blocks of 512 rows
  std::vector<double> M((size_t)K * K, 0.0);
  {
    const int RB = 512;
    std::vector<float> Wt((size_t)K * RB), Ct((size_t)K * K);
    for (int r0 = 0; r0 < ROWS; r0 += RB) {
      int nb = std::min(RB, ROWS - r0);
      for (int i = 0; i < nb; ++i)
        for (int k = 0; k < K; ++k) Wt[(size_t)k * RB + i] = m.w[(size_t)(r0 + i) * K + k];
      if (nb < RB) for (int k = 0; k < K; ++k) for (int i = nb; i < RB; ++i) Wt[(size_t)k * RB + i] = 0;
      gemm_nt(Wt.data(), RB, K, Wt.data(), RB, K, RB, Ct.data(), K);
      for (size_t i = 0; i < (size_t)K * K; ++i) M[i] += Ct[i];
    }
  }
  fprintf(stderr, "sketch: W^T W done %.1f s\n", now() - t0);
  // subspace iteration Y <- orth(M Y), rows of Y are the basis vectors (l x K)
  std::mt19937_64 rng(12345);
  std::normal_distribution<double> nd;
  std::vector<double> Q((size_t)l * K), Y((size_t)l * K);
  for (auto& v : Q) v = nd(rng);
  orthonormalise_rows(Q, l, K);
  for (int it = 0; it < 12; ++it) {
#pragma omp parallel for
    for (int i = 0; i < l; ++i)
      for (int a = 0; a < K; ++a) {
        const double* mr = &M[(size_t)a * K];
        const double* qi = &Q[(size_t)i * K];
        double s = 0;
        for (int b = 0; b < K; ++b) s += mr[b] * qi[b];
        Y[(size_t)i * K + a] = s;
      }
    Q = Y;
    orthonormalise_rows(Q, l, K);
  }
  // Rayleigh-Ritz: T = Q M Q^T (l x l)
  std::vector<double> MQ((size_t)l * K), T((size_t)l * l);
#pragma omp parallel for
  for (int i = 0; i < l; ++i)
    for (int a = 0; a < K; ++a) {
      const double* mr = &M[(size_t)a * K];
      const double* qi = &Q[(size_t)i * K];
      double s = 0;
      for (int b = 0; b < K; ++b) s += mr[b] * qi[b];
      MQ[(size_t)i * K + a] = s;
    }
  for (int i = 0; i < l; ++i)
    for (int j = 0; j < l; ++j) {
      double s = 0;
      for (int a = 0; a < K; ++a) s += Q[(size_t)i * K + a] * MQ[(size_t)j * K + a];
      T[(size_t)i * l + j] = s;
    }
  for (int i = 0; i < l; ++i) for (int j = 0; j < i; ++j) { double a = 0.5 * (T[(size_t)i * l + j] + T[(size_t)j * l + i]); T[(size_t)i * l + j] = T[(size_t)j * l + i] = a; }
  std::vector<double> ev, eval;
  jacobi_eig(T, l, ev, eval);
  std::vector<int> ord(l);
  std::iota(ord.begin(), ord.end(), 0);
  std::sort(ord.begin(), ord.end(), [&](int a, int b) { return eval[a] > eval[b]; });
  double tr = 0, kept = 0;
  for (int i = 0; i < K; ++i) tr += M[(size_t)i * K + i];
  Vr.assign((size_t)l_keep * K, 0.f);
  for (int r = 0; r < l_keep; ++r) {
    int c = ord[r];
    kept += eval[c];
    for (int a = 0; a < K; ++a) {
      double s = 0;
      for (int i = 0; i < l; ++i) s += ev[(size_t)i * l + c] * Q[(size_t)i * K + a];
      Vr[(size_t)r * K + a] = (float)s;
    }
  }
  fprintf(stderr, "sketch rank %d: energy kept %.4f of ||W||_F^2 (top eigenvalues %.3g %.3g ... %.3g) %.1f s\n", l_keep, kept / tr,
          eval[ord[0]], eval[ord[1]], eval[ord[l_keep - 1]], now() - t0);
  // U = W Vr^T
  U.assign((size_t)ROWS * l_keep, 0.f);
  gemm_nt(m.w.data(), K, ROWS, Vr.data(), K, l_keep, K, U.data(), l_keep);
  fprintf(stderr, "sketch: U done %.1f s\n", now() - t0);
}

// ---------------------------------------------------------------------------------------------------------------------
// per position records
enum Design { D_HI2, D_HI3, D_SK256, D_SK384, N_DES };
static const char* DES_NAME[N_DES] = {"hi2", "hi3", "sk256", "sk384"};
static const int CANDS[2] = {16, 32};

struct WgRec {                  // one (position, workgroup, design)
  float tau[2];                 // 16th / 32nd best approximate score
  uint16_t rank20[NTOP];        // approximate rank (0 = best) of the workgroup's true top-20
  float cexact[2][NTOP];        // exact logits of the candidates, best first (top 20 of them; -inf padded)
  float maxerr_pos, maxerr_neg; // max (E - A), max (A - E) over the workgroup's rows
};
struct TruthRec {               // one (position, workgroup)
  int32_t id[NTOP];
  float val[NTOP];
};

struct PosResult {              // everything the post-pass derived for one position and design
  float need[2][2][NWG];        // [cands][K=1|20][wg]: (L*_K - tau_wg) / ||x||   (guard passes for wg if kappa' < need)
  uint8_t miss1[2], miss20[2];
  uint8_t cand_has_top1[2];
  uint16_t tg[NTOP];            // workgroup of the global true top-20
  uint16_t trk[NTOP];           // its approximate rank inside that workgroup
};

struct PosCommon {
  float xnorm;
  float truth_val[NTOP];
  int32_t truth_id[NTOP];
  float margin12;
  float maxerr_pos[N_DES], maxerr_neg[N_DES];
};

int main(int argc, char** argv) {
  std::vector<std::pair<std::string, std::string>> sets;
  int max_pos = 1 << 30, P = 1024, skip = 0;
  bool no_sketch = false;
  std::string outdir = ".";
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--x") { std::string v = argv[++i]; auto e = v.find('='); sets.push_back({v.substr(0, e), v.substr(e + 1)}); }
    else if (a == "--max-pos") max_pos = atoi(argv[++i]);
    else if (a == "--block") P = atoi(argv[++i]);
    else if (a == "--out") outdir = argv[++i];
    else if (a == "--no-sketch") no_sketch = true;
    else if (a == "--skip") skip = atoi(argv[++i]);
    else { fprintf(stderr, "unknown %s\n", a.c_str()); return 2; }
  }
  const char* mp = getenv("RUE_MODEL");
  if (!mp) { fprintf(stderr, "RUE_MODEL unset\n"); return 2; }
  // ---- positions
  std::vector<float> X;      // act32 round-tripped x'
  std::vector<int> kind;
  std::vector<std::string> kind_names;
  for (auto& s : sets) {
    FILE* f = fopen(s.second.c_str(), "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", s.second.c_str()); return 2; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    int n = (int)(sz / (K * 4));
    std::vector<float> raw((size_t)n * K);
    if (fread(raw.data(), 4, raw.size(), f) != raw.size()) return 2;
    fclose(f);
    int take = std::min(n, max_pos);
    size_t o = X.size();
    X.resize(o + (size_t)take * K);
    for (int p = 0; p < take; ++p) act32_roundtrip(&raw[(size_t)p * K], &X[o + (size_t)p * K]);
    kind_names.push_back(s.first);
    for (int p = 0; p < take; ++p) kind.push_back((int)kind_names.size() - 1);
    fprintf(stderr, "set %s: %d positions\n", s.first.c_str(), take);
  }
  const int NP = (int)kind.size();
  // ---- matrix
  auto file = gguf::File::open(mp);
  const gguf::Tensor& t = file.get("output.weight");
  if (t.dims[0] != K || t.dims[1] != ROWS || t.type != gguf::Type::Q6_K) { fprintf(stderr, "unexpected output.weight\n"); return 2; }
  double t0 = now();
  Q6Matrix m;
  decode_all(t, m);
  {   // check own decode against the library decoder on 2000 rows
    std::vector<float> ref((size_t)64 * K);
    size_t bad = 0;
    for (int r0 = 0; r0 < ROWS; r0 += 4096) {
      quant::dequantize_rows(t, r0, 64, ref.data());
      for (size_t i = 0; i < ref.size(); ++i) if (ref[i] != m.w[(size_t)r0 * K + i]) bad++;
    }
    fprintf(stderr, "decode check vs quant::dequantize_rows: %zu differing elements; decode %.1f s\n", bad, now() - t0);
    if (bad) return 3;
  }
  std::vector<float> Vr, U;
  const int RK = 384;
  if (!no_sketch) build_sketch(m, RK, Vr, U);
  // ---- passes
  std::vector<PosCommon> pc(NP);
  std::vector<std::vector<double>> kgk(N_DES, std::vector<double>(64 * NWG, 0.0));   // [design][kind * NWG + wg]: max |E-A| / ||x'|| over positions
  std::vector<PosResult> res((size_t)N_DES * 0);   // sized below
  std::vector<std::vector<PosResult>> pres(N_DES, std::vector<PosResult>(NP));
  const int ndes = no_sketch ? 2 : N_DES;

  for (int p0 = skip; p0 < NP; p0 += P) {
    int np = std::min(P, NP - p0);
    double tb = now();
    std::vector<float> Z;                                   // sketch coordinates z = Vr x' (np x RK)
    if (!no_sketch) {
      Z.assign((size_t)np * RK, 0.f);
      gemm_nt(&X[(size_t)p0 * K], K, np, Vr.data(), K, RK, K, Z.data(), RK);
      // gemm_nt computes C[m][n] with m = positions, n = rank: Z[p][j] = x'_p . Vr_j
    }
    std::vector<std::vector<WgRec>> wrec(N_DES, std::vector<WgRec>((size_t)np * NWG));
    std::vector<TruthRec> trec((size_t)np * NWG);
    std::vector<float> E((size_t)WGR * np), A((size_t)WGR * np);     // [pos][row]
    for (int g = 0; g < NWG; ++g) {
      int r0 = g * WGR, nr = std::min(WGR, ROWS - r0);
      gemm_nt(&X[(size_t)p0 * K], K, np, &m.w[(size_t)r0 * K], K, nr, K, E.data(), WGR);
#pragma omp parallel
      {
        std::vector<int> idx(WGR);
#pragma omp for schedule(static)
        for (int p = 0; p < np; ++p) {
          const float* e = &E[(size_t)p * WGR];
          for (int i = 0; i < nr; ++i) idx[i] = i;
          auto cmpE = [&](int a, int b) { return e[a] != e[b] ? e[a] > e[b] : a < b; };
          std::partial_sort(idx.begin(), idx.begin() + NTOP, idx.begin() + nr, cmpE);
          TruthRec& tr = trec[(size_t)p * NWG + g];
          for (int i = 0; i < NTOP; ++i) { tr.id[i] = r0 + idx[i]; tr.val[i] = e[idx[i]]; }
        }
      }
      for (int d = 0; d < ndes; ++d) {
        if (d == D_HI2) gemm_nt(&X[(size_t)p0 * K], K, np, &m.w2[(size_t)r0 * K], K, nr, K, A.data(), WGR);
        else if (d == D_HI3) gemm_nt(&X[(size_t)p0 * K], K, np, &m.w3[(size_t)r0 * K], K, nr, K, A.data(), WGR);
        else {
          int rk = d == D_SK256 ? 256 : 384;
          gemm_nt(Z.data(), RK, np, &U[(size_t)r0 * RK], RK, nr, rk, A.data(), WGR);
        }
#pragma omp parallel
        {
          std::vector<int> idx(WGR);
#pragma omp for schedule(static)
          for (int p = 0; p < np; ++p) {
            const float* a_ = &A[(size_t)p * WGR];
            const float* e = &E[(size_t)p * WGR];
            for (int i = 0; i < nr; ++i) idx[i] = i;
            auto cmpA = [&](int x, int y) { return a_[x] != a_[y] ? a_[x] > a_[y] : x < y; };
            std::partial_sort(idx.begin(), idx.begin() + 32, idx.begin() + nr, cmpA);
            WgRec& w = wrec[d][(size_t)p * NWG + g];
            w.tau[0] = a_[idx[15]];
            w.tau[1] = a_[idx[31]];
            const TruthRec& tr = trec[(size_t)p * NWG + g];
            for (int i = 0; i < NTOP; ++i) {
              int id = tr.id[i] - r0;
              float v = a_[id];
              int rk = 0;
              for (int j = 0; j < nr; ++j) rk += (a_[j] > v) | ((a_[j] == v) & (j < id));
              w.rank20[i] = (uint16_t)rk;
            }
            for (int c = 0; c < 2; ++c) {
              float ex[32];
              for (int i = 0; i < CANDS[c]; ++i) ex[i] = e[idx[i]];
              std::sort(ex, ex + CANDS[c], std::greater<float>());
              for (int i = 0; i < NTOP; ++i) w.cexact[c][i] = i < CANDS[c] ? ex[i] : -INFINITY;
            }
            float mp_ = -INFINITY, mn_ = -INFINITY;
            for (int i = 0; i < nr; ++i) { float er = e[i] - a_[i]; mp_ = std::max(mp_, er); mn_ = std::max(mn_, -er); }
            w.maxerr_pos = mp_;
            w.maxerr_neg = mn_;
          }
        }
      }
    }
    // ---- post-pass per position
#pragma omp parallel for schedule(static)
    for (int p = 0; p < np; ++p) {
      PosCommon& c = pc[p0 + p];
      double nn = 0;
      for (int k = 0; k < K; ++k) nn += (double)X[(size_t)(p0 + p) * K + k] * X[(size_t)(p0 + p) * K + k];
      c.xnorm = (float)std::sqrt(nn);
      // global truth top-20: merge workgroup lists; remember (wg, rank-in-wg)
      struct Ent { float v; int id, g, i; };
      std::vector<Ent> all;
      all.reserve((size_t)NWG * NTOP);
      for (int g = 0; g < NWG; ++g)
        for (int i = 0; i < NTOP; ++i) { const TruthRec& tr = trec[(size_t)p * NWG + g]; all.push_back({tr.val[i], tr.id[i], g, i}); }
      std::partial_sort(all.begin(), all.begin() + NTOP, all.end(), [](const Ent& a, const Ent& b) { return a.v != b.v ? a.v > b.v : a.id < b.id; });
      for (int i = 0; i < NTOP; ++i) { c.truth_val[i] = all[i].v; c.truth_id[i] = all[i].id; }
      c.margin12 = all[0].v - all[1].v;
      for (int d = 0; d < ndes; ++d) {
        PosResult& r = pres[d][p0 + p];
        float mxp = -INFINITY, mxn = -INFINITY;
        for (int g = 0; g < NWG; ++g) { mxp = std::max(mxp, wrec[d][(size_t)p * NWG + g].maxerr_pos); mxn = std::max(mxn, wrec[d][(size_t)p * NWG + g].maxerr_neg); }
        for (int g = 0; g < NWG; ++g) {
          double e = std::max(wrec[d][(size_t)p * NWG + g].maxerr_pos, wrec[d][(size_t)p * NWG + g].maxerr_neg) / c.xnorm;
#pragma omp critical(kgk)
          kgk[d][kind[p0 + p] * NWG + g] = std::max(kgk[d][kind[p0 + p] * NWG + g], e);
        }
        c.maxerr_pos[d] = mxp;
        c.maxerr_neg[d] = mxn;
        for (int cc = 0; cc < 2; ++cc) {
          // misses
          for (int i = 0; i < NTOP; ++i) { r.tg[i] = (uint16_t)all[i].g; r.trk[i] = wrec[d][(size_t)p * NWG + all[i].g].rank20[all[i].i]; }
          r.miss1[cc] = wrec[d][(size_t)p * NWG + all[0].g].rank20[all[0].i] >= CANDS[cc];
          r.cand_has_top1[cc] = !r.miss1[cc];
          bool m20 = false;
          for (int i = 0; i < NTOP; ++i) if (wrec[d][(size_t)p * NWG + all[i].g].rank20[all[i].i] >= CANDS[cc]) m20 = true;
          r.miss20[cc] = m20;
          // L*_K over the candidates' exact logits
          std::vector<float> ce;
          ce.reserve((size_t)NWG * NTOP);
          for (int g = 0; g < NWG; ++g) for (int i = 0; i < NTOP; ++i) ce.push_back(wrec[d][(size_t)p * NWG + g].cexact[cc][i]);
          std::partial_sort(ce.begin(), ce.begin() + NTOP, ce.end(), std::greater<float>());
          float L1 = ce[0], L20 = ce[NTOP - 1];
          for (int g = 0; g < NWG; ++g) {
            float tau = wrec[d][(size_t)p * NWG + g].tau[cc];
            r.need[cc][0][g] = (L1 - tau) / c.xnorm;
            r.need[cc][1][g] = (L20 - tau) / c.xnorm;
          }
        }
      }
    }
    fprintf(stderr, "block %d..%d done, %.1f s (total %.1f s)\n", p0, p0 + np, now() - tb, now() - t0);
  }

  // ---------------------------------------------------------------------------------------------------------------
  // report
  auto pct = [](std::vector<double>& v, double q) { if (v.empty()) return 0.0; size_t i = std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5)); std::nth_element(v.begin(), v.begin() + i, v.end()); return v[i]; };
  std::vector<int> groups_all(NP);
  std::vector<std::string> gname = kind_names;
  gname.push_back("ALL");
  printf("# headstudy: %d positions, sets:", NP);
  for (size_t k = 0; k < kind_names.size(); ++k) { int n = (int)std::count(kind.begin(), kind.end(), (int)k); printf(" %s=%d", kind_names[k].c_str(), n); }
  printf("\n# x' = act32 round trip of result_norm; exact = Q6_K row . x'; 1024 rows per workgroup; %d workgroups\n", NWG);
  {
    std::vector<double> xn, mg;
    for (int p = 0; p < NP; ++p) { xn.push_back(pc[p].xnorm); mg.push_back(pc[p].margin12); }
    printf("# ||x'||: median %.1f p99 %.1f; top1-top2 logit margin: p10 %.3f median %.3f p90 %.3f\n", pct(xn, .5), pct(xn, .99), pct(mg, .1), pct(mg, .5), pct(mg, .9));
  }
  for (int d = 0; d < ndes; ++d) {
    // kappa_obs per kind
    printf("\n## design %s\n", DES_NAME[d]);
    double kall_pos = 0, kall_neg = 0;
    std::vector<double> kk_pos(kind_names.size(), 0), kk_neg(kind_names.size(), 0);
    for (int p = 0; p < NP; ++p) {
      double kp = pc[p].maxerr_pos[d] / pc[p].xnorm, kn = pc[p].maxerr_neg[d] / pc[p].xnorm;
      kk_pos[kind[p]] = std::max(kk_pos[kind[p]], kp); kk_neg[kind[p]] = std::max(kk_neg[kind[p]], kn);
      kall_pos = std::max(kall_pos, kp); kall_neg = std::max(kall_neg, kn);
    }
    double kobs = std::max(kall_pos, kall_neg), kappa = 1.5 * kobs;
    printf("kappa_obs = max |E - A| / ||x'||: ALL %.4f (E-A max %.4f, A-E max %.4f); per kind:", kobs, kall_pos, kall_neg);
    for (size_t k = 0; k < kind_names.size(); ++k) printf(" %s=%.4f", kind_names[k].c_str(), std::max(kk_pos[k], kk_neg[k]));
    printf("\nguard kappa = 1.5 x kappa_obs(ALL) = %.4f\n", kappa);
    // held-out check: kappa calibrated on all other kinds vs this kind
    printf("held-out: kappa_obs of the other kinds vs this kind:");
    for (size_t k = 0; k < kind_names.size(); ++k) {
      double other = 0;
      for (size_t j = 0; j < kind_names.size(); ++j) if (j != k) other = std::max(other, std::max(kk_pos[j], kk_neg[j]));
      printf(" %s: other %.4f / own %.4f (%s);", kind_names[k].c_str(), other, std::max(kk_pos[k], kk_neg[k]), other * 1.5 >= std::max(kk_pos[k], kk_neg[k]) ? "covered by 1.5x" : "NOT covered");
    }
    printf("\n");
    printf("%-8s %5s %-6s | %9s %9s | %8s %8s | %8s %8s %8s %8s %8s %8s | %8s\n", "kind", "cand", "K", "miss1", "miss20", "gFB%", "gFB%@1x", "wg mean", "wg p50", "wg p90", "wg p99", "wg max", "us/tok", "viol");
    for (int cc = 0; cc < 2; ++cc)
      for (int K_i = 0; K_i < 2; ++K_i)
        for (size_t gk = 0; gk <= kind_names.size(); ++gk) {
          int n = 0, m1 = 0, m20 = 0, gfb = 0, gfb1 = 0, viol = 0;
          std::vector<double> cnt;
          for (int p = 0; p < NP; ++p) {
            if (gk < kind_names.size() && kind[p] != (int)gk) continue;
            n++;
            const PosResult& r = pres[d][p];
            m1 += r.miss1[cc]; m20 += r.miss20[cc];
            float mn = INFINITY; int unsafe = 0, unsafe1 = 0;
            for (int g = 0; g < NWG; ++g) { float nd_ = r.need[cc][K_i][g]; mn = std::min(mn, nd_); if (nd_ <= kappa) unsafe++; if (nd_ <= kobs / 1.5) unsafe1++; }
            gfb += mn <= kappa; gfb1 += mn <= kobs;
            (void)unsafe1;
            cnt.push_back(unsafe);
            // violation: a workgroup the guard calls SAFE holds a true top-K row that is not among its candidates
            int KK = K_i == 0 ? 1 : NTOP;
            for (int i = 0; i < KK; ++i)
              if (r.need[cc][K_i][r.tg[i]] > kappa && r.trk[i] >= CANDS[cc]) { viol++; break; }
          }
          double mean = 0; for (double c : cnt) mean += c; mean /= std::max<size_t>(1, cnt.size());
          printf("%-8s %5d %-6s | %8.3f%% %8.3f%% | %7.2f%% %7.2f%% | %8.1f %8.0f %8.0f %8.0f %8.0f %8.1f | %8d\n", gname[gk].c_str(), CANDS[cc], K_i == 0 ? "top1" : "top20",
                 100.0 * m1 / std::max(1, n), 100.0 * m20 / std::max(1, n), 100.0 * gfb / std::max(1, n), 100.0 * gfb1 / std::max(1, n), mean, pct(cnt, .5), pct(cnt, .9), pct(cnt, .99), pct(cnt, 1.0), mean * 2.5, viol);
        }
    // per-workgroup kappa (a table of 243 floats per design): kappa_g = max over calibration positions of max_rows |E-A| / ||x'||
    printf("per-workgroup kappa_g (guard uses 1.5 x kappa_g of the CALIBRATION kinds); calibration = all other kinds (leave-one-kind-out)\n");
    printf("%-8s %5s %-6s | %8s %8s %8s %8s %8s %8s | %8s %8s\n", "kind", "cand", "K", "wg mean", "wg p50", "wg p90", "wg p99", "wg max", "us/tok", "gFB%", "viol");
    for (int cc = 0; cc < 2; ++cc)
      for (int K_i = 0; K_i < 2; ++K_i)
        for (size_t gk = 0; gk < kind_names.size(); ++gk) {
          int n = 0, gfb = 0, viol = 0;
          std::vector<double> cnt;
          std::vector<double> kg(NWG, 0.0);
          for (size_t j = 0; j < kind_names.size(); ++j) if (j != gk || kind_names.size() == 1) for (int g = 0; g < NWG; ++g) kg[g] = std::max(kg[g], kgk[d][j * NWG + g]);
          for (int p = 0; p < NP; ++p) {
            if (kind[p] != (int)gk) continue;
            n++;
            const PosResult& r = pres[d][p];
            int unsafe = 0;
            for (int g = 0; g < NWG; ++g) if (r.need[cc][K_i][g] <= 1.5 * kg[g]) unsafe++;
            cnt.push_back(unsafe);
            gfb += unsafe > 0;
            int KK = K_i == 0 ? 1 : NTOP;
            for (int i = 0; i < KK; ++i)
              if (r.need[cc][K_i][r.tg[i]] > 1.5 * kg[r.tg[i]] && r.trk[i] >= CANDS[cc]) { viol++; break; }
          }
          double mean = 0; for (double c : cnt) mean += c; mean /= std::max<size_t>(1, cnt.size());
          printf("%-8s %5d %-6s | %8.1f %8.0f %8.0f %8.0f %8.0f %8.1f | %7.2f%% %8d\n", gname[gk].c_str(), CANDS[cc], K_i == 0 ? "top1" : "top20", mean, pct(cnt, .5), pct(cnt, .9), pct(cnt, .99), pct(cnt, 1.0), mean * 2.5, 100.0 * gfb / std::max(1, n), viol);
        }
    {   // the table itself for the GPU guard: kappa_g over all kinds
      std::string fn = outdir + "/kappa_g_" + DES_NAME[d] + ".f32";
      std::vector<float> kg(NWG, 0.f);
      for (size_t j = 0; j < kind_names.size(); ++j) for (int g = 0; g < NWG; ++g) kg[g] = std::max(kg[g], (float)kgk[d][j * NWG + g]);
      FILE* f = fopen(fn.c_str(), "wb");
      if (f) { fwrite(kg.data(), 4, NWG, f); fclose(f); }
      std::vector<double> kv(kg.begin(), kg.end());
      printf("kappa_g over all kinds: min %.4f median %.4f max %.4f (global kappa_obs above)\n", *std::min_element(kv.begin(), kv.end()), pct(kv, .5), *std::max_element(kv.begin(), kv.end()));
    }
  }
  // dump needs for offline use
  {
    std::string fn = outdir + "/kind.bin";
    FILE* f = fopen(fn.c_str(), "wb");
    if (f) { fwrite(kind.data(), 4, kind.size(), f); fclose(f); }
    for (int d = 0; d < ndes; ++d) {
      fn = outdir + "/need_" + DES_NAME[d] + ".bin";   // [pos][cand 2][K 2][NWG] float32
      f = fopen(fn.c_str(), "wb");
      if (!f) continue;
      for (int p = 0; p < NP; ++p) fwrite(pres[d][p].need, sizeof(float), 2 * 2 * NWG, f);
      fclose(f);
    }
    fn = outdir + "/truth.bin";   // [pos][20] id int32, [20] val f32 ; xnorm
    f = fopen(fn.c_str(), "wb");
    if (f) { for (int p = 0; p < NP; ++p) { fwrite(pc[p].truth_id, 4, NTOP, f); fwrite(pc[p].truth_val, 4, NTOP, f); fwrite(&pc[p].xnorm, 4, 1, f); } fclose(f); }
  }
  return 0;
}
