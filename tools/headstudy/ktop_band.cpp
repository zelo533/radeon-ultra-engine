// ktop_band: CPU study of the gather of the K-list head: how many rows must be rescored exactly, as a function of the threshold Lk and the number of candidates
// per workgroup, on RECORDED x_final vectors and the real output.weight. For every position (act32 of x, the preselector scores s of every row, the exact logits z of every row,
// kappa_g x mult, ||x'||):
//   candidates of a workgroup = the NC rows of largest s; tau_g = the (NC+1)-th largest s; a workgroup is unsafe when tau_g + kappa_g ||x'|| + 0.002 >= Lk;
//   the gather of an unsafe workgroup = the non-candidate rows with Lk - kappa_g ||x'|| - 0.004 <= s <= tau_g (what head_kfb rescored);
//   Lk variants for the list depth Kp: A = the Kp-th largest exact value of the workgroup winners (the kernel), B = of the 3 best candidates of every workgroup,
//   C = of all candidates, D = the true Kp-th best exact value (the oracle: no threshold can be higher).
// Also reported: the old fallback (whole workgroups of 1,024 rows) and a check that the gathered rows contain every true top-Kp row that is not a candidate (exactness of the rule).
//   ktop_band --x NAME=FILE.f32 ... --kappa kappa_g_hi2.f32 [--mult 1.5] [--npos 40] [--stride 17] [--threads 12]
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "kernels/defs/head_common.hpp"
#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
struct Acc {
  double n = 0, unsafe = 0, rows = 0, whole = 0, miss = 0;
  std::vector<double> rows_all;
};
float xnorm(const Act32& x) {
  double s = 0;
  for (uint32_t b = 0; b < 64; ++b) {
    int sq = 0;
    for (uint32_t i = 0; i < 32; ++i) sq += int(x.q[b * 32 + i]) * int(x.q[b * 32 + i]);
    s += double(sq) * x.d[b] * x.d[b];
  }
  return float(std::sqrt(s));
}
}  // namespace

int main(int argc, char** argv) {
  struct Set { std::string name, path; };
  std::vector<Set> sets;
  std::string kappa_path;
  double mult = 1.5;
  uint32_t npos = 40, stride = 17, threads = 12;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
    if (a == "--x") { std::string v = need(); auto e = v.find('='); sets.push_back({v.substr(0, e), v.substr(e + 1)}); }
    else if (a == "--kappa") kappa_path = need();
    else if (a == "--mult") mult = std::atof(need().c_str());
    else if (a == "--npos") npos = std::atoi(need().c_str());
    else if (a == "--stride") stride = std::atoi(need().c_str());
    else if (a == "--threads") threads = std::atoi(need().c_str());
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  if (!have_model() || sets.empty() || kappa_path.empty()) { std::fprintf(stderr, "need RUE_MODEL, --x and --kappa\n"); return 77; }
  const uint32_t rows = kVocab, nwg = (rows + 1023) / 1024;
  std::vector<float> kap(nwg);
  { FILE* f = std::fopen(kappa_path.c_str(), "rb"); if (!f || std::fread(kap.data(), 4, nwg, f) != nwg) { std::fprintf(stderr, "bad kappa file\n"); return 2; } std::fclose(f); }
  for (float& k : kap) k = float(k * mult);
  const gguf::Tensor& t = model_file().get("output.weight");
  std::printf("splitting output.weight ...\n");
  std::fflush(stdout);
  Split w = split_q6k(t.data, rows);
  // positions
  std::vector<Act32> xs;
  std::vector<std::string> names;
  for (const Set& s : sets) {
    FILE* f = std::fopen(s.path.c_str(), "rb");
    if (!f) { std::fprintf(stderr, "cannot open %s\n", s.path.c_str()); return 2; }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f) / (4 * kK);
    for (uint32_t p = 0; p < npos; ++p) {
      std::vector<float> x(kK);
      std::fseek(f, long(((long(p) * stride) % n) * 4 * kK), SEEK_SET);
      if (std::fread(x.data(), 4, kK, f) != kK) break;
      xs.push_back(act32_quantize(x.data(), kK));
      names.push_back(s.name);
    }
    std::fclose(f);
  }
  const uint32_t NCs[] = {8, 16, 32};
  const uint32_t Kps[] = {21, 27};
  struct Cell { Acc a[4]; };   // Lk variants A B C D
  std::vector<Cell> cells(3 * 2);
  std::mutex mu;
  std::atomic<uint32_t> next{0};
  auto work = [&]() {
    std::vector<float> s(rows), z(rows);
    for (;;) {
      const uint32_t pi = next.fetch_add(1);
      if (pi >= xs.size()) break;
      const Act32& x = xs[pi];
      for (uint32_t r = 0; r < rows; ++r) { s[r] = clean(row_score(w, r, x, 2)); z[r] = clean(row_score(w, r, x, 0)); }
      const float xn = xnorm(x);
      std::vector<float> zs(z);
      std::sort(zs.begin(), zs.end(), std::greater<float>());
      for (uint32_t ni = 0; ni < 3; ++ni) {
        const uint32_t NC = NCs[ni];
        // candidates, tau per workgroup; per workgroup the exact values of the candidates sorted
        std::vector<float> tau(nwg, neg_inf());
        std::vector<std::vector<uint32_t>> cand(nwg);
        std::vector<std::vector<float>> cz(nwg);
        for (uint32_t g = 0; g < nwg; ++g) {
          const uint32_t r0 = g * 1024, r1 = std::min(rows, r0 + 1024);
          std::vector<uint32_t> idx;
          for (uint32_t r = r0; r < r1; ++r) idx.push_back(r);
          const uint32_t m = std::min<uint32_t>(NC, uint32_t(idx.size()));
          std::partial_sort(idx.begin(), idx.begin() + std::min<size_t>(idx.size(), m + 1), idx.end(), [&](uint32_t a, uint32_t b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
          cand[g].assign(idx.begin(), idx.begin() + m);
          tau[g] = idx.size() > m ? s[idx[m]] : neg_inf();
          for (uint32_t r : cand[g]) cz[g].push_back(z[r]);
          std::sort(cz[g].begin(), cz[g].end(), std::greater<float>());
        }
        for (uint32_t ki = 0; ki < 2; ++ki) {
          const uint32_t Kp = Kps[ki];
          float Lk[4];
          {
            std::vector<float> a, b, c;
            for (uint32_t g = 0; g < nwg; ++g) {
              if (!cz[g].empty()) a.push_back(cz[g][0]);
              for (uint32_t j = 0; j < 3 && j < cz[g].size(); ++j) b.push_back(cz[g][j]);
              for (float v : cz[g]) c.push_back(v);
            }
            auto kth = [&](std::vector<float>& v) { std::sort(v.begin(), v.end(), std::greater<float>()); return v.size() >= Kp ? v[Kp - 1] : neg_inf(); };
            Lk[0] = kth(a); Lk[1] = kth(b); Lk[2] = kth(c); Lk[3] = zs[Kp - 1];
          }
          for (uint32_t vi = 0; vi < 4; ++vi) {
            double unsafe = 0, grows = 0, whole = 0, miss = 0;
            for (uint32_t g = 0; g < nwg; ++g) {
              const float bnd = kap[g] * xn;
              if (!(tau[g] != neg_inf() && tau[g] + bnd + 0.002f >= Lk[vi])) continue;
              ++unsafe;
              whole += std::min<uint32_t>(1024, rows - g * 1024);
              const float th = (Lk[vi] - bnd) - 0.004f;
              for (uint32_t r = g * 1024; r < std::min(rows, (g + 1) * 1024); ++r) {
                const bool iscand = std::find(cand[g].begin(), cand[g].end(), r) != cand[g].end();
                if (!iscand && s[r] >= th && s[r] <= tau[g]) ++grows;
              }
            }
            // exactness: every true top-Kp row that is not a candidate must lie in the gather of its workgroup
            for (uint32_t r = 0; r < rows; ++r)
              if (z[r] >= zs[Kp - 1]) {
                const uint32_t g = r / 1024;
                const bool iscand = std::find(cand[g].begin(), cand[g].end(), r) != cand[g].end();
                if (iscand) continue;
                const float bnd = kap[g] * xn;
                const bool unsafe_g = tau[g] != neg_inf() && tau[g] + bnd + 0.002f >= Lk[vi];
                const float th = (Lk[vi] - bnd) - 0.004f;
                if (!(unsafe_g && s[r] >= th && s[r] <= tau[g])) ++miss;
              }
            std::lock_guard<std::mutex> lk(mu);
            Acc& A = cells[ni * 2 + ki].a[vi];
            A.n += 1; A.unsafe += unsafe; A.rows += grows; A.whole += whole; A.miss += miss;
            A.rows_all.push_back(grows);
          }
        }
      }
    }
  };
  std::vector<std::thread> th;
  for (uint32_t i = 0; i < threads; ++i) th.emplace_back(work);
  for (auto& t2 : th) t2.join();
  std::printf("%zu positions (%u per set, stride %u), kappa x %.2f\n", xs.size(), npos, stride, mult);
  std::printf("%-3s %-3s %-9s | %10s %12s %12s %10s %10s %8s\n", "NC", "Kp", "Lk", "unsafe wg", "gather rows", "p50 rows", "p95 rows", "old whole", "missed");
  const char* vn[] = {"A winners", "B top-3", "C all cand", "D oracle"};
  for (uint32_t ni = 0; ni < 3; ++ni)
    for (uint32_t ki = 0; ki < 2; ++ki)
      for (uint32_t vi = 0; vi < 4; ++vi) {
        Acc& A = cells[ni * 2 + ki].a[vi];
        std::sort(A.rows_all.begin(), A.rows_all.end());
        std::printf("%-3u %-3u %-9s | %10.1f %12.0f %12.0f %10.0f %10.0f %8.0f\n", NCs[ni], Kps[ki], vn[vi], A.unsafe / A.n, A.rows / A.n, A.rows_all[A.rows_all.size() / 2], A.rows_all[A.rows_all.size() * 95 / 100], A.whole / A.n, A.miss);
      }
  return 0;
}
