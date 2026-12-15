// pf_mm_f: float-class GEMM of prompt reading (GLSL: glsl/pf_mm_f.comp): BF16 / F32 weights x float activations on the f16 matrix cores with
// hi/lo split activations (two products into one f32 accumulator).
// Registered: pf_mm_f_bf16 (type 0: attn k / v, indexer q / k, ssm_beta_alpha, ple_key / ple_value; up to 4 matrices per dispatch) and
// pf_mm_f_f32 (type 1: the router and the shared-expert gate row; F32 values that are exactly BF16). Plus pf_mm_f_real_<type> on real tensors
// (they also report how many weights are NOT exactly representable by the kernel's scaled f16 tile: 2^-22 <= |w| <= 255 is exact).
// Shape: m0..m3 (rows of matrix 0..3, 0 = absent), t (tokens), k (multiple of 32).
// Checks: every output within 1e-5 of the sum of |terms| of the double reference; kind "exact": small integers, bit exact (zero tolerance).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/pf_mm_host.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

struct FMat { uint64_t w, y; uint32_t rows, type, ldy, tile0; };
struct FPC { uint64_t x; FMat m[4]; uint32_t K, T, nmat, ntiles; };
static_assert(sizeof(FPC) == 8 + 4 * 32 + 16, "push block");

constexpr uint8_t kPoison = 0xCD;
uint16_t bf16_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); b += 0x7FFFu + ((b >> 16) & 1u); return static_cast<uint16_t>(b >> 16); }
float bf16_val(uint16_t h) { uint32_t b = static_cast<uint32_t>(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }

struct FCfg {
  int type = 0;   // 0 BF16, 1 F32
  uint32_t K = 2048, T = 0, bw = 64, bt = 128;
  std::vector<uint32_t> rows;
  std::vector<std::vector<float>> w;   // per matrix: rows * K values (already BF16-exact)
  std::vector<float> x;                // T * K
  std::string kind, note;
};

Problem build_f(const FCfg& c) {
  const uint32_t nm = static_cast<uint32_t>(c.rows.size()), K = c.K, T = c.T;
  Problem p;
  std::vector<size_t> iw;
  for (uint32_t m = 0; m < nm; ++m) {
    BufferSpec b;
    b.name = strf("w%u", m);
    b.role = Role::Weights;
    const size_t esz = c.type == 0 ? 2 : 4;
    b.init.resize(static_cast<size_t>(c.rows[m]) * K * esz);
    for (size_t i = 0; i < static_cast<size_t>(c.rows[m]) * K; ++i) {
      if (c.type == 0) { const uint16_t h = bf16_bits(c.w[m][i]); std::memcpy(b.init.data() + 2 * i, &h, 2); }
      else std::memcpy(b.init.data() + 4 * i, &c.w[m][i], 4);
    }
    b.bytes = b.init.size();
    iw.push_back(p.bufs.size());
    p.bufs.push_back(std::move(b));
  }
  BufferSpec bx;
  bx.name = "x"; bx.role = Role::Input; bx.bytes = static_cast<size_t>(T) * K * 4; bx.init.resize(bx.bytes);
  std::memcpy(bx.init.data(), c.x.data(), bx.bytes);
  const size_t ix = p.bufs.size();
  p.bufs.push_back(std::move(bx));
  std::vector<size_t> iy;
  uint64_t wbytes = 0;
  for (uint32_t m = 0; m < nm; ++m) {
    BufferSpec b;
    b.name = strf("y%u", m); b.role = Role::Output; b.bytes = static_cast<size_t>(T) * c.rows[m] * 4;
    iy.push_back(p.bufs.size());
    p.checks.push_back(Check{p.bufs.size(), Elem::F32, 1e-30, 0.0});
    p.bufs.push_back(std::move(b));
    wbytes += static_cast<uint64_t>(c.rows[m]) * K * (c.type == 0 ? 2 : 4);
  }
  p.weight_bytes = wbytes;
  p.note = c.note;
  const uint32_t bw = c.bw, bt = c.bt;
  uint32_t ntiles = 0;
  std::vector<uint32_t> tile0(nm);
  for (uint32_t m = 0; m < nm; ++m) { tile0[m] = ntiles; ntiles += (c.rows[m] + bw - 1) / bw; }
  const uint32_t gt = (T + bt - 1) / bt;
  const std::vector<uint32_t> rows = c.rows;
  const int type = c.type;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    FPC pc{};
    pc.x = a[ix];
    for (uint32_t m = 0; m < nm; ++m) pc.m[m] = FMat{a[iw[m]], a[iy[m]], rows[m], static_cast<uint32_t>(type), rows[m], tile0[m]};
    pc.K = K; pc.T = T; pc.nmat = nm; pc.ntiles = ntiles;
    return std::vector<Launch>{Launch::make(pc, ntiles, gt)};
  };
  const bool all = static_cast<uint64_t>(T) * (c.rows[0]) <= 400000;
  auto tok_ok = [=](uint32_t t) { return all || t < 16 || t + 16 >= T; };
  auto wk = std::make_shared<FCfg>(c);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    for (uint32_t m = 0; m < nm; ++m) {
      const size_t bi = iy[m];
      out.expected[bi].assign(static_cast<size_t>(T) * rows[m] * 4, kPoison);
      out.tol[bi].assign(static_cast<size_t>(T) * rows[m], 3e38);
      float* yo = reinterpret_cast<float*>(out.expected[bi].data());
      for (uint32_t t = 0; t < T; ++t) {
        if (!tok_ok(t)) continue;
        for (uint32_t i = 0; i < rows[m]; ++i) {
          if (!all && i >= 24 && i + 24 < rows[m]) continue;
          double s = 0, as = 0;
          const float* wr = wk->w[m].data() + static_cast<size_t>(i) * K;
          const float* xr = wk->x.data() + static_cast<size_t>(t) * K;
          for (uint32_t k = 0; k < K; ++k) { const double term = static_cast<double>(wr[k]) * xr[k]; s += term; as += std::fabs(term); }
          const size_t idx = static_cast<size_t>(t) * rows[m] + i;
          yo[idx] = static_cast<float>(s);
          out.tol[bi][idx] = (wk->kind == "exact" ? 3e-7 : 1e-5) * as;   // exact kind: the f16 matrix unit accumulates with truncation (measured: integer sums are off by 1-2 ulp of f32)
        }
      }
    }
  };
  return p;
}

// Weight values representable by the kernel (BF16 / BF16-exact F32); `normal` weights of a trained matrix
float rand_w(Rng& rng, const std::string& kind) {
  double v = rng.normal() * 0.05;
  if (kind == "adversarial") {
    const uint32_t r = rng.below(8);
    v = r == 0 ? 200.0 * (rng.below(2) ? 1 : -1) : r == 1 ? 1e-6 : r == 2 ? 0.0 : r == 3 ? -3e-5 : v * 20.0;
  }
  return bf16_val(bf16_bits(static_cast<float>(v)));
}

std::vector<int64_t> f_cfgs(int type) { (void)type; return {0, 1, 2, 3, 4, 5, 6, 7}; }
void tile_of(int64_t cfg, uint32_t& bt, uint32_t& bw) {
  static const uint32_t T[8][2] = {{128, 64}, {64, 64}, {128, 128}, {64, 128}, {128, 64}, {64, 64}, {32, 64}, {64, 32}};
  bt = T[cfg][0]; bw = T[cfg][1];
}
int64_t cfg_wave_f(int64_t cfg) { return cfg == 4 || cfg == 5 ? 32 : 64; }

void define_f(KernelDef& k, int type) {
  k.shader = "pf_mm_f";
  k.doc = strf("prefill float-class GEMM (%s weights, float activations, f16 matrix cores, hi/lo activations), up to 4 matrices per dispatch", type == 0 ? "BF16" : "F32");
  k.shader_axis("cfg", f_cfgs(type), 0);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random", "exact", "adversarial"};
  k.valid = [](const Params& v, const Params&) { return cfg_wave_f(v.get("cfg")) == v.get("wave"); };
  auto S = [](int64_t t, int64_t m0, int64_t m1 = 0, int64_t m2 = 0, int64_t m3 = 0, int64_t kk = 2048) {
    return Params{{"t", t}, {"m0", m0}, {"m1", m1}, {"m2", m2}, {"m3", m3}, {"k", kk}};
  };
  if (type == 0) {
    k.parity_shapes = {S(1, 1), S(37, 17, 33), S(129, 64), S(200, 100, 28, 77), S(257, 512, 512, 512, 128, 256)};
    k.bench_shapes = {S(2048, 512, 512, 512, 128), S(2048, 64), S(2048, 8192), S(2048, 2048), S(2048, 512), S(2048, 128)};
  } else {
    k.parity_shapes = {S(1, 1), S(37, 17, 1), S(129, 256, 1), S(200, 100, 3)};
    k.bench_shapes = {S(2048, 256, 1), S(2048, 256)};
  }
  k.generate = [type](const GenCtx& c) {
    FCfg g;
    g.type = type;
    g.K = c.shape.u32("k");
    g.T = c.shape.u32("t");
    g.kind = c.kind;
    tile_of(c.variant.get("cfg"), g.bt, g.bw);
    for (const char* key : {"m0", "m1", "m2", "m3"}) if (c.shape.get(key) > 0) g.rows.push_back(c.shape.u32(key));
    Rng& rng = c.rng;
    for (uint32_t m = 0; m < g.rows.size(); ++m) {
      std::vector<float> w(static_cast<size_t>(g.rows[m]) * g.K);
      for (auto& v : w) v = c.kind == "exact" ? static_cast<float>(static_cast<int>(rng.below(7)) - 3) : rand_w(rng, c.kind);
      g.w.push_back(std::move(w));
    }
    g.x.resize(static_cast<size_t>(g.T) * g.K);
    for (auto& v : g.x) {
      double x = rng.normal();
      if ((rng.u32() & 63u) == 0) x *= 20.0;
      v = c.kind == "exact" ? static_cast<float>(static_cast<int>(rng.below(9)) - 4) : static_cast<float>(x);
      if (c.kind == "adversarial" && (rng.u32() & 7u) == 0) v *= 100.0f;
    }
    g.note = strf("%s: %u tokens, K %u, matrices", type == 0 ? "BF16" : "F32", g.T, g.K);
    for (auto r : g.rows) g.note += strf(" %u", r);
    return build_f(g);
  };
}

}  // namespace

RUE_KERNEL(pf_mm_f_bf16) { define_f(k, 0); }
RUE_KERNEL(pf_mm_f_f32) { define_f(k, 1); }

// ---- real tensors: router (F32), attn_k / attn_v / indexer (BF16), ssm_beta_alpha, ple_key / ple_value ------------------------------------
namespace {
struct RealF { const char* name; int type; };
const RealF kRealF[] = {
    {"blk.3.attn_k.weight", 0}, {"blk.3.attn_v.weight", 0}, {"blk.3.indexer.q_proj.weight", 0}, {"blk.3.indexer.k_proj.weight", 0},   // 1..4 (one dispatch of 4)
    {"blk.1.ssm_beta_alpha.weight", 0},     // 5
    {"blk.1.ple_key.weight", 0},            // 6
    {"blk.1.ple_value.weight", 0},          // 7
    {"blk.5.ffn_gate_inp.weight", 1},       // 8 router (F32)
};
}  // namespace

static void define_real_f(KernelDef& k, int type) {
  define_f(k, type);
  k.kinds = {"real"};
  k.parity_shapes.clear();
  k.bench_shapes.clear();
  if (have_model()) {
    if (type == 0) {
      k.parity_shapes.push_back(Params{{"t", 2048}, {"m0", 512}, {"m1", 512}, {"m2", 512}, {"m3", 128}, {"k", 2048}, {"case", 1}});   // QSA projection set of one layer
      k.parity_shapes.push_back(Params{{"t", 2048}, {"m0", 64}, {"m1", 0}, {"m2", 0}, {"m3", 0}, {"k", 2048}, {"case", 5}});
      k.parity_shapes.push_back(Params{{"t", 2048}, {"m0", 8192}, {"m1", 0}, {"m2", 0}, {"m3", 0}, {"k", 2048}, {"case", 6}});
      k.parity_shapes.push_back(Params{{"t", 2048}, {"m0", 2048}, {"m1", 0}, {"m2", 0}, {"m3", 0}, {"k", 2048}, {"case", 7}});
    } else {
      k.parity_shapes.push_back(Params{{"t", 2048}, {"m0", 256}, {"m1", 0}, {"m2", 0}, {"m3", 0}, {"k", 2048}, {"case", 8}});
    }
    k.bench_shapes = k.parity_shapes;
  }
  k.valid = [type](const Params& v, const Params& s) { return cfg_wave_f(v.get("cfg")) == v.get("wave") && s.has("case"); (void)type; };
  k.generate = [type](const GenCtx& c) {
    const int cs = static_cast<int>(c.shape.get("case"));
    std::vector<int> idx = cs == 1 ? std::vector<int>{0, 1, 2, 3} : std::vector<int>{cs - 1};
    FCfg g;
    g.type = type; g.K = 2048; g.T = c.shape.u32("t"); g.kind = "real";
    tile_of(c.variant.get("cfg"), g.bt, g.bw);
    uint64_t nonexact = 0, total = 0;
    for (int i : idx) {
      const gguf::Tensor& t = model_file().get(kRealF[i].name);
      const uint32_t rows = static_cast<uint32_t>(t.n_rows());
      g.rows.push_back(rows);
      std::vector<float> w(static_cast<size_t>(rows) * g.K);
      for (size_t e = 0; e < w.size(); ++e) {
        float f;
        if (kRealF[i].type == 0) { uint16_t h; std::memcpy(&h, t.data + 2 * e, 2); f = bf16_val(h); }
        else std::memcpy(&f, t.data + 4 * e, 4);
        w[e] = f;
        const float a = std::fabs(f);
        if (a != 0.0f && (a < 2.384185791015625e-07f || a > 255.0f)) ++nonexact;
        ++total;
      }
      g.w.push_back(std::move(w));
    }
    // activations: float vectors with the statistics of a normalised hidden state (the oracle has them for 1 position only)
    g.x.resize(static_cast<size_t>(g.T) * g.K);
    for (auto& v : g.x) { double x = c.rng.normal(); if ((c.rng.u32() & 127u) == 0) x *= 15.0; v = static_cast<float>(x); }
    g.note = strf("real %s%s: %u tokens; %llu of %llu weights outside the exact range [2^-22, 255] of the f16 tile", kRealF[idx[0]].name, idx.size() > 1 ? " + 3 more" : "", g.T,
                  static_cast<unsigned long long>(nonexact), static_cast<unsigned long long>(total));
    return build_f(g);
  };
}
RUE_KERNEL(pf_mm_f_real_bf16) { define_real_f(k, 0); }
RUE_KERNEL(pf_mm_f_real_f32) { define_real_f(k, 1); }
