// head_front and head_fb: the fused two-stage head for greedy / Gumbel-max sampling (K = 1).
//   head_front  glsl/head_pre.comp with FUSE = 1: preselector (packed-key selection, optional sampling noise) + exact rescoring of the candidates
//               + the guard of the LAST workgroup (unsafe flags, compacted pair list, result when nothing is unsafe).
//   head_fb     glsl/head_fb.comp: exact rows of the unsafe workgroups in sub-blocks + the final merge by the last block of the column.
// References: a CPU emulation of the whole kernel (head_common.hpp lane arithmetic, head_gumbel.hpp, the same key transform and bound rule),
// compared bit for bit on every output (wgtop, tau, flags, pairs, cnt, result).
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/head_common.hpp"
#include "kernels/head_gumbel.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::head;

namespace {
constexpr uint32_t kSampStride = 64;
constexpr uint32_t kPoison = 0xCDCDCDCDu;

struct FrontPC {
  uint64_t pre, b3, xq, xd, xs, wgtop, tau, low, kappa, uflag, pairs, cnt, ctrl, result, samp;
  uint32_t rows, nwg, samp_stride, pad0;
};
struct FbPC {
  uint64_t pre, low, xq, xd, xs, wgtop, pairs, cnt, subtop, done, result, samp;
  uint32_t rows, nwg, samp_stride, pad0;
};

uint32_t okey(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
float unokey(uint32_t o) {
  uint32_t u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
uint32_t bitsf(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

BufferSpec mkb(const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = std::max<size_t>(bytes, 16); b.init = std::move(init);
  if (b.role != Role::Output && b.init.size() > b.bytes) b.bytes = b.init.size();
  return b;
}
template <class T>
std::vector<uint8_t> rawv(const std::vector<T>& v) {
  std::vector<uint8_t> o(v.size() * sizeof(T));
  if (!v.empty()) std::memcpy(o.data(), v.data(), o.size());
  return o;
}

struct SampSpec {
  bool noise = false;
  float a = 1.0f;
  uint64_t seed = 0;
  uint32_t pos0 = 0;
};
std::vector<uint8_t> samp_buffer(const SampSpec& s, uint32_t ncols) {
  std::vector<uint8_t> b(size_t(ncols) * kSampStride, 0);
  for (uint32_t c = 0; c < ncols; ++c) {
    uint32_t w[8] = {s.noise ? 1u : 0u, bitsf(s.a), s.pos0 + c, uint32_t(s.seed), uint32_t(s.seed >> 32), 0, 0, 0};
    std::memcpy(&b[size_t(c) * kSampStride], w, 32);
  }
  return b;
}
float noisy(const SampSpec& s, float z, uint32_t col, uint32_t row) {
  return s.noise ? rue::gumbel::perturbed(z, s.a, rue::gumbel::gumbel(s.seed, s.pos0 + col, row)) : z;
}

// ||x'|| exactly as the kernel computes it (lane j: blocks j and j + 32, butterfly over the lanes)
float xnorm_ref(const Act32& x) {
  float part[32];
  for (uint32_t lane = 0; lane < 32; ++lane) {
    float t2[2];
    for (uint32_t h = 0; h < 2; ++h) {
      uint32_t b = lane + 32 * h;
      int sq = 0;
      for (uint32_t i = 0; i < 32; ++i) sq += int(x.q[b * 32 + i]) * int(x.q[b * 32 + i]);
      float t = float(sq) * x.d[b];
      t2[h] = t * x.d[b];
    }
    part[lane] = t2[0] + t2[1];
  }
  return std::sqrt(row_sum_butterfly(part));
}

struct FrontCfg {
  uint32_t ncols, NC, NCW, il;
  uint32_t kap;     // 0: kappa 0, 1: kappa 1000, 2: alternating
};

// ---- CPU emulation of head_pre FUSE = 1
struct FrontOut {
  std::vector<uint32_t> wgtop;   // [(c * nwg + wg) * 2]
  std::vector<float> tau;
  std::vector<uint32_t> uflag, pairs, cnt, result;
};

FrontOut front_ref(const Split& w, const std::vector<Act32>& x, const std::vector<float>& kappa, const SampSpec& sp, const FrontCfg& cf) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  FrontOut o;
  o.wgtop.assign(size_t(cf.ncols) * nwg * 2, 0);
  o.tau.assign(size_t(cf.ncols) * nwg, 0);
  o.uflag.assign(size_t(cf.ncols) * nwg, 0);
  o.pairs.assign(size_t(cf.ncols) * nwg, kPoison);
  o.cnt.assign(std::max<size_t>(4, cf.ncols), kPoison);
  o.result.assign(size_t(cf.ncols) * 48, kPoison);
  for (uint32_t c = 0; c < cf.ncols; ++c) {
    const Act32& xc = x[c % x.size()];
    std::vector<float> top_v(nwg);
    std::vector<uint32_t> top_i(nwg);
    for (uint32_t g = 0; g < nwg; ++g) {
      // keys of the rows of the workgroup
      std::vector<uint32_t> key(1024, 0);
      for (uint32_t lid = 0; lid < 1024; ++lid) {
        uint32_t row = g * 1024 + lid;
        if (row >= rows) continue;
        float s = row_score(w, row, xc, 2);
        s = noisy(sp, s, c, row);
        key[lid] = (okey(clean(s)) & 0xFFFFFC00u) | (1023u - lid);
      }
      std::vector<uint32_t> surv;
      uint32_t B = 0;
      for (uint32_t wv = 0; wv < 8; ++wv) {
        std::vector<uint32_t> k;
        for (uint32_t m = 0; m < 4; ++m)
          for (uint32_t lane = 0; lane < 32; ++lane) k.push_back(key[cf.il ? (m * 8 + wv) * 32 + lane : wv * 128 + m * 32 + lane]);
        std::sort(k.begin(), k.end(), std::greater<uint32_t>());
        for (uint32_t t = 0; t < cf.NCW; ++t) surv.push_back(k[t]);
        B = std::max(B, k[cf.NCW - 1]);
      }
      std::sort(surv.begin(), surv.end(), std::greater<uint32_t>());
      surv.resize(std::max<size_t>(surv.size(), cf.NC), 0);
      B = std::max(B, surv[cf.NC - 1]);
      float bv = neg_inf();
      uint32_t bi = kNoId;
      for (uint32_t t = 0; t < cf.NC; ++t) {
        if (surv[t] == 0) continue;
        uint32_t row = g * 1024 + (1023u - (surv[t] & 1023u));
        float z = row_score(w, row, xc, 0);
        float q = clean(noisy(sp, z, c, row));
        if (q == neg_inf()) continue;
        if (q > bv || (q == bv && row < bi)) { bv = q; bi = row; }
      }
      top_v[g] = bv;
      top_i[g] = bi;
      o.wgtop[(size_t(c) * nwg + g) * 2] = bi;
      o.wgtop[(size_t(c) * nwg + g) * 2 + 1] = bitsf(bv);
      o.tau[size_t(c) * nwg + g] = B == 0 ? neg_inf() : unokey((B & 0xFFFFFC00u) | 0x3FFu);
    }
    float L = neg_inf();
    uint32_t Lid = kNoId;
    for (uint32_t g = 0; g < nwg; ++g)
      if (top_i[g] != kNoId && (top_v[g] > L || (top_v[g] == L && top_i[g] < Lid))) { L = top_v[g]; Lid = top_i[g]; }
    const float xn = xnorm_ref(xc);
    uint32_t total = 0;
    for (uint32_t g = 0; g < nwg; ++g) {
      float tau = o.tau[size_t(c) * nwg + g];
      float ka = sp.noise ? kappa[g] * sp.a : kappa[g];
      float th = std::fmaf(ka, xn, tau);
      bool unsafe = !std::isinf(tau) && !std::isnan(tau) && th >= L;
      o.uflag[size_t(c) * nwg + g] = unsafe;
      if (unsafe) o.pairs[size_t(c) * nwg + total++] = (c << 16) | g;
    }
    o.cnt[c] = total;
    if (total == 0) {
      o.result[size_t(c) * 48 + 0] = Lid;
      o.result[size_t(c) * 48 + 1] = bitsf(L);
      o.result[size_t(c) * 48 + 2] = 0;
      o.result[size_t(c) * 48 + 3] = 0;
    }
  }
  return o;
}

Problem build_front(const GenCtx& c, Split w, std::vector<Act32> x, const std::string& note) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  FrontCfg cf;
  cf.ncols = c.variant.u32("cols");
  cf.NC = c.variant.u32("nc");
  cf.NCW = c.variant.u32("ncw");
  cf.il = c.variant.u32("il");
  cf.kap = c.shape.has("kap") ? c.shape.u32("kap") : 2;
  SampSpec sp;
  sp.noise = c.variant.get("noise", 0) != 0;
  sp.a = 1.0f / 0.8f;
  sp.seed = 0xC0FFEE1234ull ^ c.rng.u64();
  sp.pos0 = c.rng.below(50000);
  std::vector<float> kappa(nwg);
  for (uint32_t g = 0; g < nwg; ++g) kappa[g] = cf.kap == 0 ? 0.0f : cf.kap == 1 ? 1000.0f : ((g & 1) ? 1000.0f : 0.0f);
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, cf.ncols, xq, xd, xs);
  const size_t nc_ = cf.ncols;
  p.bufs = {mkb("pre", Role::Weights, w.pre.size(), w.pre),
            mkb("b3", Role::Input, 16),
            xq, xd, xs,
            mkb("wgtop", Role::Output, nc_ * nwg * 8),
            mkb("tau", Role::Output, nc_ * nwg * 4),
            mkb("low", Role::Weights, w.low.size(), w.low),
            mkb("kappa", Role::Input, nwg * 4, rawv(kappa)),
            mkb("uflag", Role::Output, nc_ * nwg * 4),
            mkb("pairs", Role::Output, nc_ * nwg * 4),
            mkb("cnt", Role::Output, nc_ * 4),
            mkb("ctrl", Role::Input, 16, std::vector<uint8_t>(16, 0)),
            mkb("result", Role::Output, nc_ * 192),
            mkb("samp", Role::Input, nc_ * kSampStride, samp_buffer(sp, cf.ncols))};
  p.checks = {Check{5, Elem::U32, 0, 0}, Check{6, Elem::F32, 1e-30, 0}, Check{9, Elem::U32, 0, 0}, Check{10, Elem::U32, 0, 0}, Check{11, Elem::U32, 0, 0}, Check{13, Elem::U32, 0, 0}};
  p.parity_calls = 2;     // the second call depends on the last workgroup having reset the counter
  p.weight_bytes = uint64_t(rows) * kPreRow;
  std::vector<size_t> bytes_;
  for (auto& b : p.bufs) bytes_.push_back(b.bytes);
  p.note = strf("%u rows x %u cols, nc=%u ncw=%u kap=%u noise=%d, %s", rows, cf.ncols, cf.NC, cf.NCW, cf.kap, int(sp.noise), note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(FrontPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[13], a[14], rows, nwg, kSampStride, 0}, nwg)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  auto kap_ = std::make_shared<std::vector<float>>(kappa);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    FrontOut o = front_ref(*w_, *x_, *kap_, sp, cf);
    out.expected[5] = rawv(o.wgtop);
    out.expected[6] = rawv(o.tau);
    out.expected[9] = rawv(o.uflag);
    out.expected[10] = rawv(o.pairs);
    out.expected[11] = rawv(o.cnt);
    out.expected[13] = rawv(o.result);
    for (size_t i : {5, 6, 9, 10, 11, 13}) if (out.expected[i].size() < bytes_[i]) out.expected[i].resize(bytes_[i], 0xCD);   // tiny buffers are padded to 16 bytes
  };
  return p;
}

void front_axes(KernelDef& k) {
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8}, 1);
  k.spec_axis("nc", 2, {16, 32}, 32);
  k.spec_axis("pb", 3, {2}, 2);
  k.spec_axis("rpw", 5, {2, 4, 8}, 4);
  k.spec_axis("fuse", 6, {1}, 1);
  k.spec_axis("ncw", 7, {8, 16}, 16);
  k.spec_axis("ld", 11, {0, 1}, 0);   // 1: coalesced scale / d loads + shuffles (head_pre.comp)
  k.spec_axis("il", 10, {0, 1}, 0);   // 1: interleaved row groups of the 8 waves (DRAM locality)
  k.spec_axis("red", 12, {0, 1, 2}, 1);   // 1, 2: transposed row reduction (reduce-scatter over a group of rows x columns), bit-identical scores
  k.spec_axis("xp", 8, {0, 1, 2, 3, 4, 5}, 0);   // timing experiments only: 1 = no selection, 2 = no score arithmetic (the result is wrong, bench with --no-verify); 5 = no exact rescoring
  k.info_axis("noise", {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return 8 * v.get("ncw") >= v.get("nc"); };
}
}  // namespace

RUE_KERNEL(head_front) {
  k.doc = "fused two-stage head front: preselector (+noise), exact rescoring of the candidates, guard by the last workgroup (greedy / Gumbel-max)";
  k.shader = "head_pre";
  front_axes(k);
  k.parity_shapes = {Params{{"rows", 1}, {"kap", 2}}, Params{{"rows", 33}, {"kap", 1}}, Params{{"rows", 1000}, {"kap", 0}}, Params{{"rows", 1025}, {"kap", 2}},
                     Params{{"rows", 3000}, {"kap", 2}}, Params{{"rows", 3000}, {"kap", 1}}, Params{{"rows", 9000}, {"kap", 2}}};
  k.bench_shapes = {Params{{"rows", 248320}, {"kap", 0}}};
  k.generate = [](const GenCtx& c) {
    const bool adv = c.kind == "adversarial";
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), adv);
    std::vector<Act32> x;
    for (int i = 0; i < 8; ++i) x.push_back(random_act(c.rng, adv));
    return build_front(c, split_q6k(q6.data(), c.shape.u32("rows")), x, adv ? "adversarial" : "random");
  };
}

RUE_KERNEL(head_front_real) {
  k.doc = "head_front on real output.weight rows and real x_final vectors";
  k.shader = "head_pre";
  k.kinds = {"real"};
  front_axes(k);
  if (have_model()) {
    k.parity_shapes = {Params{{"rows", 3000}, {"row0", 0}, {"kap", 2}}, Params{{"rows", 5100}, {"row0", 200000}, {"kap", 2}}};
    k.bench_shapes = {Params{{"rows", 248320}, {"row0", 0}, {"kap", 0}}};
  }
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), row0 = c.shape.u32("row0");
    const gguf::Tensor& t = model_file().get("output.weight");
    std::vector<uint8_t> q6(t.data + size_t(row0) * kQ6Row, t.data + size_t(row0 + rows) * kQ6Row);
    std::vector<Act32> x;
    std::string note = strf("output.weight rows %u..%u", row0, row0 + rows);
    if (!oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        for (int pos : {0, 3, 7, 23}) {
          std::vector<float> xv = set.load_f32(set.get(pos, "result_norm"));
          if (xv.size() == kK) x.push_back(act32_quantize(xv.data(), kK));
        }
        note += ", x_final of oracle short24";
      } catch (const rue::Error&) { x.clear(); }
    }
    while (x.size() < 8) x.push_back(random_act(c.rng, false));
    return build_front(c, split_q6k(q6.data(), rows), x, note);
  };
}

// ---- head_fb: synthetic inputs (wgtop random, pairs a random subset); the reference is the plain maximum over wgtop and the exact rows of the pairs
namespace {
Problem build_fb(const GenCtx& c, Split w, std::vector<Act32> x, const std::string& note) {
  const uint32_t rows = w.rows, nwg = (rows + kWgRows - 1) / kWgRows;
  const uint32_t SUBS = c.variant.u32("subs"), GPV = c.variant.u32("gp");
  SampSpec sp;
  sp.noise = c.variant.get("noise", 0) != 0;
  sp.a = 1.0f / 1.3f;
  sp.seed = 0xFEEDBEEFull ^ c.rng.u64();
  sp.pos0 = c.rng.below(50000);
  const uint32_t ncols = 1;
  // wgtop: random candidate winners (values around the typical exact range), some empty
  std::vector<uint32_t> wgtop(size_t(nwg) * 2);
  std::vector<float> wgv(nwg);
  std::vector<uint32_t> wgi(nwg);
  for (uint32_t g = 0; g < nwg; ++g) {
    bool empty = c.rng.below(7) == 0;
    uint32_t id = g * 1024 + c.rng.below(std::min<uint32_t>(1024, rows - g * 1024));
    float v = float(c.rng.uniform(-30.0, 30.0));
    wgi[g] = empty ? kNoId : id;
    wgv[g] = empty ? neg_inf() : v;
    wgtop[size_t(g) * 2] = wgi[g];
    wgtop[size_t(g) * 2 + 1] = bitsf(wgv[g]);
  }
  std::vector<uint32_t> pairs(nwg, kPoison);
  uint32_t n = 0;
  const uint32_t mode = c.shape.has("n") ? c.shape.u32("n") : 99;
  for (uint32_t g = 0; g < nwg; ++g) {
    bool take = mode == 99 ? (c.rng.below(3) == 0 || g == nwg - 1) : (n < mode && (g % std::max<uint32_t>(1, nwg / std::max<uint32_t>(mode, 1)) == 0));
    if (take && !(mode == 0)) pairs[n++] = g;
  }
  Problem p;
  BufferSpec xq, xd, xs;
  pack_act_columns(x, ncols, xq, xd, xs);
  std::vector<uint32_t> cnt(4, 0);
  cnt[0] = n;
  p.bufs = {mkb("pre", Role::Weights, w.pre.size(), w.pre), mkb("low", Role::Weights, w.low.size(), w.low), xq, xd, xs,
            mkb("wgtop", Role::Input, size_t(nwg) * 8, rawv(wgtop)), mkb("pairs", Role::Input, size_t(nwg) * 4, rawv(pairs)), mkb("cnt", Role::Input, 16, rawv(cnt)),
            mkb("subtop", Role::Output, size_t(nwg) * SUBS * 8), mkb("done", Role::Input, 16, std::vector<uint8_t>(16, 0)), mkb("result", Role::Output, 192),
            mkb("samp", Role::Input, kSampStride, samp_buffer(sp, ncols))};
  p.checks = {Check{10, Elem::U32, 0, 0}};
  p.parity_calls = 2;
  p.weight_bytes = uint64_t(n) * 1024 * (kPreRow + kLowRow);
  p.note = strf("%u rows, %u unsafe workgroups of %u, subs=%u noise=%d, %s", rows, n, nwg, SUBS, int(sp.noise), note.c_str());
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    return std::vector<Launch>{Launch::make(FbPC{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], rows, nwg, kSampStride, 0}, std::min(nwg, GPV) * SUBS, ncols)};
  };
  auto w_ = std::make_shared<Split>(std::move(w));
  auto x_ = std::make_shared<std::vector<Act32>>(x);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    float bv = neg_inf();
    uint32_t bi = kNoId;
    for (uint32_t g = 0; g < nwg; ++g)
      if (wgi[g] != kNoId && (wgv[g] > bv || (wgv[g] == bv && wgi[g] < bi))) { bv = wgv[g]; bi = wgi[g]; }
    for (uint32_t k = 0; k < n; ++k) {
      uint32_t g = pairs[k];
      for (uint32_t r = g * kWgRows; r < std::min(rows, (g + 1) * kWgRows); ++r) {
        float q = clean(noisy(sp, row_score(*w_, r, (*x_)[0], 0), 0, r));
        if (q == neg_inf()) continue;
        if (q > bv || (q == bv && r < bi)) { bv = q; bi = r; }
      }
    }
    std::vector<uint32_t> res(48, kPoison);
    if (n > 0) { res[0] = bi; res[1] = bitsf(bv); res[2] = 2; res[3] = n; }
    out.expected[10] = rawv(res);
  };
  return p;
}
}  // namespace

RUE_KERNEL(head_fb) {
  k.doc = "fused two-stage head fallback: exact rows of the unsafe workgroups in 128-row blocks + final merge by the last block (greedy / Gumbel-max)";
  k.shader = "head_fb";
  k.spec_axis("cols", 1, {1}, 1);
  k.spec_axis("rpw", 5, {2, 4, 8}, 4);
  k.spec_axis("subs", 9, {8}, 8);
  k.spec_axis("gp", 13, {4, 16, 1024}, 16);   // pairs in flight: grid = min(nwg, gp) * subs, a workgroup walks the pairs p0, p0 + gp, ...
  k.info_axis("noise", {0, 1}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"rows", 1}}, Params{{"rows", 1000}}, Params{{"rows", 1025}}, Params{{"rows", 3000}}, Params{{"rows", 3000}, {"n", 0}}, Params{{"rows", 9000}}, Params{{"rows", 30000}}, Params{{"rows", 30000}, {"n", 29}}};
  k.bench_shapes = {Params{{"rows", 248320}, {"n", 1}}, Params{{"rows", 248320}, {"n", 0}}, Params{{"rows", 248320}, {"n", 8}}, Params{{"rows", 248320}, {"n", 32}}};
  k.generate = [](const GenCtx& c) {
    const bool adv = c.kind == "adversarial";
    auto q6 = random_q6k(c.rng, c.shape.u32("rows"), adv);
    std::vector<Act32> x;
    x.push_back(random_act(c.rng, adv));
    return build_fb(c, split_q6k(q6.data(), c.shape.u32("rows")), x, adv ? "adversarial" : "random");
  };
}
