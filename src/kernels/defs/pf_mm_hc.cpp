// pf_mm_hc: the hyper-connection shapes of the prefill GEMM.
//   pf_mm_hcdown   hc_down 260 x 8192 (Q8_0) with split-K: grid z = SPLIT slices of K, partial sums float [SPLIT][T][260]
//                  (shader pf_mm, OUT 0, ksteps = K / 64 / SPLIT); the test compares every slice with the double reference of that slice
//   pf_mm_hcfin    the finisher: lo_raw = sum of the slices in a fixed order, act32 of silu(lo_raw[0..255] / 4)
// hc_up (8192 x 256 with the stream-mix epilogue) is pf_mm_hcup in pf_mm_out.cpp.
#include "kernels/defs/pf_mm_host.hpp"
#include "kernels/support/act32.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;
using namespace rue::kernels::pfh;

namespace {
constexpr uint8_t kPoison = 0xCD;

Problem build_hcdown(const PfCfg& c, uint32_t split) {
  const uint32_t M = 260, K = c.K, T = c.T, rb = pf_row_bytes(kPQ8, K);
  const uint32_t bt = static_cast<uint32_t>(cfg_tile_bt(c.cfg)), bw = static_cast<uint32_t>(cfg_tile_bw(c.cfg));
  const uint32_t ksteps = K / 64 / split;
  Problem p;
  auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
    BufferSpec b; b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
    p.bufs.push_back(std::move(b));
  };
  add("w", Role::Weights, c.gguf->size(), *c.gguf);
  std::vector<uint8_t> xq(static_cast<size_t>(K) * T), xd(static_cast<size_t>(K / 8) * T), xs(static_cast<size_t>(K / 4) * T);
  for (uint32_t t = 0; t < T; ++t) {
    std::memcpy(xq.data() + static_cast<size_t>(t) * K, c.acts[t].q.data(), K);
    std::memcpy(xd.data() + static_cast<size_t>(t) * (K / 8), c.acts[t].d.data(), K / 8);
    std::memcpy(xs.data() + static_cast<size_t>(t) * (K / 4), c.acts[t].s.data(), K / 4);
  }
  add("xq", Role::Input, xq.size(), xq); add("xd", Role::Input, xd.size(), xd); add("xs", Role::Input, xs.size(), xs);
  add("part", Role::Output, static_cast<size_t>(split) * T * M * 4);
  p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
  p.weight_bytes = static_cast<uint64_t>(M) * rb;
  p.note = c.note + strf(", split %u", split);
  const uint32_t order = c.order, gx_w = (M + bw - 1) / bw, gx_t = (T + bt - 1) / bt;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PfPC pc;
    pc.w = a[0]; pc.aq = a[1]; pc.ad = a[2]; pc.as_ = a[3]; pc.y = a[4];
    pc.M = M; pc.K = K; pc.T = T; pc.row_bytes = rb; pc.ldy = M; pc.order = order; pc.ksteps = ksteps;
    return std::vector<Launch>{order ? Launch::make(pc, gx_t, gx_w, split) : Launch::make(pc, gx_w, gx_t, split)};
  };
  const bool all = static_cast<uint64_t>(M) * T <= 400000;
  auto tok_ok = [=](uint32_t t) { return all || t < 16 || t + 16 >= T; };
  auto g_keep = c.gguf;
  auto acts = std::make_shared<std::vector<Act32>>(c.acts);
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    out.expected[4].assign(static_cast<size_t>(split) * T * M * 4, kPoison);
    out.tol[4].assign(static_cast<size_t>(split) * T * M, 3e38);
    float* yo = reinterpret_cast<float*>(out.expected[4].data());
    std::vector<float> row(K);
    std::vector<std::vector<float>> xd2(T);
    for (uint32_t t = 0; t < T; ++t) if (tok_ok(t)) { xd2[t].resize(K); act32_dequantize((*acts)[t], xd2[t].data()); }
    const uint32_t per = K / split;
    for (uint32_t i = 0; i < M; ++i) {
      quant::dequantize(gguf::Type::Q8_0, g_keep->data() + static_cast<size_t>(i) * rb, row.data(), K);
      for (uint32_t t = 0; t < T; ++t) {
        if (!tok_ok(t)) continue;
        for (uint32_t z = 0; z < split; ++z) {
          double s = 0, as = 0;
          for (uint32_t k = z * per; k < (z + 1) * per; ++k) { const double term = static_cast<double>(row[k]) * xd2[t][k]; s += term; as += std::fabs(term); }
          const size_t idx = (static_cast<size_t>(z) * T + t) * M + i;
          yo[idx] = static_cast<float>(s);
          out.tol[4][idx] = 1e-5 * as;
        }
      }
    }
  };
  return p;
}

void def_hcdown(KernelDef& k) {
  k.shader = "pf_mm";
  k.doc = "hc_down 260 x 8192 Q8_0 x act32 tokens with split-K (partial sums float [SPLIT][T][260]); finisher: pf_mm_hcfin";
  const std::vector<int64_t> cfgs = {cfg_of(kPQ8, 2, 64, 0), cfg_of(kPQ8, 3, 64, 0), cfg_of(kPQ8, 2, 32, 0), cfg_of(kPQ8, 3, 32, 0), cfg_of(kPQ8, 4, 64, 0), cfg_of(kPQ8, 5, 64, 0)};
  k.shader_axis("cfg", cfgs, cfgs[0]);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random"};
  k.valid = [](const Params& v, const Params& s) {
    return cfg_wave(v.get("cfg")) == v.get("wave") && (s.get("k") / 64) % s.get("split") == 0;
  };
  auto S = [](int64_t t, int64_t split, int64_t kk = 8192, int64_t order = 1) { return Params{{"t", t}, {"split", split}, {"k", kk}, {"order", order}}; };
  k.parity_shapes = {S(1, 1), S(37, 4), S(129, 2, 8192, 0), S(200, 8), S(150, 4, 2048)};
  k.bench_shapes = {S(2048, 1), S(2048, 2), S(2048, 4), S(2048, 8), S(2048, 16)};
  k.generate = [](const GenCtx& c) {
    PfCfg g;
    g.ty = kPQ8; g.M = 260; g.K = c.shape.u32("k"); g.T = c.shape.u32("t"); g.order = static_cast<uint32_t>(c.shape.get("order", 1));
    g.cfg = c.variant.get("cfg"); g.kind = c.kind;
    *g.gguf = gen_blocks(kQ8, "random", 260, g.K, c.rng);
    for (uint32_t t = 0; t < g.T; ++t) g.acts.push_back(make_act("random", g.K, c.rng));
    g.note = strf("hc_down 260 x %u, %u tokens", g.K, g.T);
    return build_hcdown(g, c.shape.u32("split"));
  };
}

// ---- finisher ---------------------------------------------------------------------------------------------------------------
struct PcFin { uint64_t part, lo_raw, oq, od, os; uint32_t T, ldp, ldr, nsplit; };
}  // namespace

RUE_KERNEL(pf_mm_hcdown) { def_hcdown(k); }

RUE_KERNEL(pf_mm_hcfin) {
  k.doc = "hc_down split-K finisher: lo_raw = fixed-order sum of the slices, act32 of silu(lo_raw / 4)";
  k.spec_axis("wg", 0, {32, 64}, 64);                  // workgroup = one wave
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random"};
  k.valid = [](const Params& v, const Params&) { return v.get("wg") == v.get("wave"); };
  auto S = [](int64_t t, int64_t split) { return Params{{"t", t}, {"split", split}}; };
  k.parity_shapes = {S(1, 4), S(37, 4), S(100, 2), S(65, 8)};
  k.bench_shapes = {S(2048, 4)};
  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("t"), split = c.shape.u32("split");
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b; b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    std::vector<float> part(static_cast<size_t>(split) * T * 260);
    for (auto& v : part) v = static_cast<float>(c.rng.normal() * 40.0);
    std::vector<uint8_t> pb(part.size() * 4);
    std::memcpy(pb.data(), part.data(), pb.size());
    add("part", Role::Input, pb.size(), pb);
    add("lo_raw", Role::Output, static_cast<size_t>(T) * 260 * 4);
    add("oq", Role::Output, static_cast<size_t>(T) * 256);
    add("od", Role::Output, static_cast<size_t>(T) * 8 * 4);
    add("os", Role::Output, static_cast<size_t>(T) * 16 * 4);
    p.checks = {Check{1, Elem::F32, 0.0, 0.0}};   // bit exact: the sum order is fixed
    p.note = strf("%u tokens, %u slices", T, split);
    const uint32_t wave = c.variant.u32("wave");
    (void)wave;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcFin{a[0], a[1], a[2], a[3], a[4], T, 260, 260, split}, T)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[1].resize(static_cast<size_t>(T) * 260 * 4);
      float* lo = reinterpret_cast<float*>(out.expected[1].data());
      for (uint32_t t = 0; t < T; ++t)
        for (uint32_t j = 0; j < 260; ++j) {
          float s = part[static_cast<size_t>(t) * 260 + j];
          for (uint32_t z = 1; z < split; ++z) s += part[(static_cast<size_t>(z) * T + t) * 260 + j];
          lo[static_cast<size_t>(t) * 260 + j] = s;
        }
    };
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* lo = reinterpret_cast<const float*>(got[1].data());
      const int8_t* q = reinterpret_cast<const int8_t*>(got[2].data());
      const float* d = reinterpret_cast<const float*>(got[3].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[4].data());
      for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> v(256);
        for (uint32_t j = 0; j < 256; ++j) {
          const double x = lo[static_cast<size_t>(t) * 260 + j] * 0.25;
          v[j] = static_cast<float>(x / (1.0 + std::exp(-x)));
        }
        std::string why;
        if (!act32_valid(v.data(), 256, q + static_cast<size_t>(t) * 256, d + static_cast<size_t>(t) * 8, s + static_cast<size_t>(t) * 16, &why)) return strf("token %u: %s", t, why.c_str());
      }
      return "";
    };
    return p;
  };
}
