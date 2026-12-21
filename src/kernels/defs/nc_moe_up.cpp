// nc_moe_up: Mistral 5 Nano routed-expert up projection + relu^2 soft clamp -> act32 hidden of the 10 picks
// (GLSL: glsl/nc_moe_up.comp; layouts in defs/nc_moe_common.hpp). Variants t: 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS.
// Checks, every call:
//   * hidden act32 (q bytes, d words, s sums) bit for bit against the card twin: nc::up_rows_card (block integers from the
//     GGUF bytes, not from the card layout, so the tile permutation is tested too) + ref::a32::quantize (the card's act32
//     producer); slots that the mode skips must stay untouched (poison);
//   * the twin's float path against the references: the row sums against a double product of quant::dequantize weights
//     and the dequantised latent (2e-5 of the sum of |terms|), nc_relu2 against ref::nc::relu2_clamp (libm tanh, 4 ulp).
// Shapes: hits (0 no pick in a slot, 1 all, 2 mixed), mode (0 all picks, 1 hits only, 2 misses without host partial),
// part (host status: 0 no partial, 1 every miss has one, 2 picks 1 and 4 have one), dir (1: scrambled host copy and pool found
// through the u64 directories hdir / pdir, slot_bytes = host_stride = 0; nc_moe_common.hpp make_directory).
#ifdef RUE_KERNELS_WITH_REF
#include <cmath>
#include <cstring>

#include "kernels/defs/nc_moe_common.hpp"
#include "ref/a32.hpp"
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

struct PcU {
  uint64_t pool, host, mail, aq, ad, oq, od, os, hstat;
  uint32_t slot_bytes, host_stride, mode, pad;
  uint64_t hdir, pdir;
};
static_assert(sizeof(PcU) == 104, "push constants of nc_moe_up.comp");

constexpr uint32_t NBH = nc::kHidden / 32;   // 128 act32 blocks per hidden vector

struct UCase {
  std::shared_ptr<ncm::MoeCase> m;
  uint32_t mode = 0, hstat = 0, wg = 128;
  std::vector<int8_t> aq;
  std::vector<float> ad;
  std::vector<int32_t> as;
  bool computed(int j) const {
    const bool miss = m->slots[j] == nc::kMiss;
    if (mode == 1) return !miss;
    if (mode == 2) return miss && ((hstat >> j) & 1u) == 0;
    return true;
  }
};

Problem build(std::shared_ptr<UCase> cp) {
  const UCase& c = *cp;
  const ncm::MoeCase& m = *c.m;
  Problem p;
  auto buf = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
    BufferSpec b;
    b.name = name;
    b.role = role;
    b.bytes = bytes;
    b.init = std::move(init);
    p.bufs.push_back(std::move(b));
  };
  auto bytes = [](const void* d, size_t n) { return std::vector<uint8_t>(static_cast<const uint8_t*>(d), static_cast<const uint8_t*>(d) + n); };
  buf("pool", Role::Weights, m.pool.size(), m.pool);                          // 0
  buf("host", Role::Input, m.host.size(), m.host);                            // 1
  buf("mail", Role::Input, 256, ncm::u32_bytes(m.mail));                      // 2
  buf("aq", Role::Input, nc::kLatent, bytes(c.aq.data(), nc::kLatent));       // 3
  buf("ad", Role::Input, nc::kLatent / 8, bytes(c.ad.data(), nc::kLatent / 8));   // 4
  buf("oq", Role::Output, static_cast<size_t>(nc::kUsed) * nc::kHidden);      // 5
  buf("od", Role::Output, static_cast<size_t>(nc::kUsed) * NBH * 4);          // 6
  buf("os", Role::Output, static_cast<size_t>(nc::kUsed) * NBH * 8);          // 7
  std::vector<uint32_t> hs(4, 0);
  hs[0] = c.hstat;
  buf("hstat", Role::Input, 16, ncm::u32_bytes(hs));                          // 8
  const bool dir = m.dir;
  if (dir) {
    buf("hdir", Role::Input, m.hdir.size() * 8, ncm::u64_bytes(m.hdir));      // 9
    buf("pdir", Role::Input, m.pdir.size() * 8, ncm::u64_bytes(m.pdir));      // 10
  }
  p.checks = {Check{5, Elem::U8, 0, 0}, Check{6, Elem::U32, 0, 0}, Check{7, Elem::U32, 0, 0}};
  uint64_t wb = 0;
  for (int j = 0; j < nc::kUsed; ++j) wb += c.computed(j) ? m.tb : 0;
  p.weight_bytes = wb;
  p.note = strf("%s, mode %u, misses 0x%03x, host partials 0x%03x, %s%s", nc::nc_type(m.t) == gguf::Type::MXFP4 ? "MXFP4" : gguf::type_name(nc::nc_type(m.t)), c.mode,
                m.mail[30], c.hstat, m.kind.c_str(), dir ? ", directories" : "");
  const uint32_t wg = c.wg, mode = c.mode, slot_bytes = m.slot_bytes;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PcU pc{};
    pc.pool = a[0]; pc.host = a[1]; pc.mail = a[2]; pc.aq = a[3]; pc.ad = a[4]; pc.oq = a[5]; pc.od = a[6]; pc.os = a[7]; pc.hstat = a[8];
    pc.slot_bytes = slot_bytes; pc.host_stride = slot_bytes; pc.mode = mode;
    if (dir) { pc.hdir = a[9]; pc.pdir = a[10]; pc.slot_bytes = 0; pc.host_stride = 0; }
    return std::vector<Launch>{Launch::make(pc, NBH / (wg / 32), nc::kUsed)};
  };
  p.reference = [cp](const Blobs&, unsigned, Reference& out) {
    const UCase& c = *cp;
    const ncm::MoeCase& m = *c.m;
    out.expected[5].assign(static_cast<size_t>(nc::kUsed) * nc::kHidden, 0xCD);
    out.expected[6].assign(static_cast<size_t>(nc::kUsed) * NBH * 4, 0xCD);
    out.expected[7].assign(static_cast<size_t>(nc::kUsed) * NBH * 8, 0xCD);
    std::vector<float> h(nc::kHidden), d(NBH);
    std::vector<int8_t> q(nc::kHidden);
    std::vector<int32_t> s(2 * NBH);
    for (int j = 0; j < nc::kUsed; ++j) {
      if (!c.computed(j)) continue;
      nc::up_rows_card(m.ex[m.ids[j]].ints, c.aq.data(), c.ad.data(), h.data());
      ref::a32::quantize(h.data(), nc::kHidden, d.data(), q.data(), s.data());
      std::memcpy(out.expected[5].data() + static_cast<size_t>(j) * nc::kHidden, q.data(), nc::kHidden);
      std::memcpy(out.expected[6].data() + static_cast<size_t>(j) * NBH * 4, d.data(), NBH * 4);
      std::memcpy(out.expected[7].data() + static_cast<size_t>(j) * NBH * 8, s.data(), NBH * 8);
    }
  };
  p.validate = [cp](const Blobs&, const Blobs&, unsigned) -> std::string {
    // the twin's float path against the references (rows of the first computed pick)
    const UCase& c = *cp;
    const ncm::MoeCase& m = *c.m;
    int j0 = -1;
    for (int j = 0; j < nc::kUsed && j0 < 0; ++j)
      if (c.computed(j)) j0 = j;
    if (j0 < 0) return "";
    const ncm::Expert& ex = m.ex[m.ids[j0]];
    std::vector<float> wrow(nc::kLatent), xdeq(nc::kLatent);
    for (uint32_t i = 0; i < nc::kLatent; ++i) xdeq[i] = static_cast<float>(c.aq[i]) * c.ad[i / 32];
    const uint32_t bpr = nc::kLatent / nc::nc_gguf_block_elems(m.t);
    double worst_ulp = 0;
    for (uint32_t r = 0; r < nc::kHidden; r += 61) {
      quant::dequantize(nc::nc_type(m.t), ex.gguf.data() + static_cast<size_t>(r) * bpr * nc::nc_gguf_block_bytes(m.t), wrow.data(), nc::kLatent);
      double sum = 0, abs_sum = 0;
      for (uint32_t i = 0; i < nc::kLatent; ++i) {
        sum += static_cast<double>(wrow[i]) * xdeq[i];
        abs_sum += std::fabs(static_cast<double>(wrow[i]) * xdeq[i]);
      }
      float acc = 0.0f;
      for (uint32_t kb = 0; kb < nc::kLatent / 32; ++kb) {
        const size_t b = static_cast<size_t>(r) * (nc::kLatent / 32) + kb;
        acc = std::fma(static_cast<float>(nc::block_isum(ex.ints, b, c.aq.data() + 32 * kb)), ex.ints.f(b, c.ad[kb]), acc);
      }
      if (std::isfinite(sum) && std::fabs(acc - sum) > 2e-5 * abs_sum + 1e-30)
        return strf("pick %d row %u: twin row sum %.9g, double reference %.9g (sum |terms| %.3g)", j0, r, acc, sum, abs_sum);
      float yr;
      ref::nc::relu2_clamp(&acc, &yr, 1, 16.0f);
      const float yc = nc::nc_relu2(acc);
      if (yr > 1e-30f) {
        const double ulp = std::fabs(static_cast<double>(yc) - yr) / std::ldexp(1.0, std::ilogb(yr) - 23);
        worst_ulp = std::max(worst_ulp, ulp);
        if (ulp > 4.0) return strf("pick %d row %u: nc_relu2(%.9g) = %.9g, relu2_clamp %.9g (%.1f ulp)", j0, r, acc, yc, yr, ulp);
      } else if (yc > 1e-30f) {
        return strf("pick %d row %u: nc_relu2(%.9g) = %.9g, relu2_clamp %.9g", j0, r, acc, yc, yr);
      }
    }
    if (!env_str("RUE_NC_STATS").empty()) std::fprintf(stderr, "nc_moe_up: relu2 vs relu2_clamp max %.1f ulp\n", worst_ulp);
    return "";
  };
  return p;
}

}  // namespace

RUE_KERNEL(nc_moe_up) {
  k.doc = "M5 Nano routed expert up 768->4096 for the 10 picks (slot pool / host copy) + relu^2 soft clamp -> act32 hidden; t 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS";
  k.spec_axis("wg", 0, {32, 64, 128}, 128);
  k.shader_axis("t", {0, 1, 2, 3}, 0);
  k.subgroup_axis("wave", {32}, 32);
  auto S = [](int64_t hits, int64_t mode, int64_t part, int64_t dir = 0) { return Params{{"hits", hits}, {"mode", mode}, {"part", part}, {"dir", dir}}; };
  k.parity_shapes = {S(2, 0, 0), S(0, 0, 0), S(1, 0, 0), S(2, 1, 0), S(2, 2, 2), S(0, 2, 1), S(2, 0, 0, 1), S(2, 2, 2, 1)};
  k.bench_shapes = {S(1, 0, 0), S(0, 0, 0)};
  k.generate = [](const GenCtx& g) {
    auto c = std::make_shared<UCase>();
    const int t = static_cast<int>(g.variant.get("t"));
    c->m = ncm::make_case(t, false, static_cast<int>(g.shape.get("hits")), g.kind, g.rng);
    if (g.shape.get("dir", 0)) ncm::make_directory(*c->m);
    c->mode = g.shape.u32("mode");
    c->wg = g.variant.u32("wg");
    const uint32_t miss = c->m->mail[30], part = g.shape.u32("part");
    c->hstat = part == 0 ? 0u : part == 1 ? miss : (miss & 0x12u);
    std::vector<float> lat(nc::kLatent);
    for (uint32_t i = 0; i < nc::kLatent; ++i) {
      double v = g.rng.normal();
      if (g.kind == "adversarial") v = (i / 32) % 4 == 0 ? 0.0 : (i / 32) % 4 == 1 ? v * 1e4 : v * ((i & 63u) == 0 ? 60.0 : 1.0);
      lat[i] = static_cast<float>(v);
    }
    c->ad.resize(nc::kLatent / 32);
    c->aq.resize(nc::kLatent);
    c->as.resize(nc::kLatent / 16);
    ref::a32::quantize(lat.data(), nc::kLatent, c->ad.data(), c->aq.data(), c->as.data());
    return build(c);
  };
}
#endif  // RUE_KERNELS_WITH_REF
