// nc_moe_down: Mistral 5 Nano routed-expert down projection 4096->768 of the 10 picks and their weighted sum in slot order
// (GLSL: glsl/nc_moe_down.comp; layouts in defs/nc_moe_common.hpp). Variants t: 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS.
// Checks, every call:
//   * out[768] bit for bit against the card twin (nc::down_row_card per pick, nc::down_sum in slot order), whatever the
//     source of each pick: slot pool, host copy (miss without host partial) or the host partial (made here with
//     nc::down_row_card, i.e. what a host worker would send). Equal bits for every hit / miss / partial pattern = the host
//     partial path is identical to computing everything on the card;
//   * against the references: twin rows against a double product of quant::dequantize weights and the dequantised hidden
//     vector (2e-5 of the sum of |terms|), the slot-order fma sum against ggml's order (e_j = y_j * w_j; acc = e_0 + e_1 + ...,
//     ref::nc::latent_moe) within 1e-6 of the sum of |e_j|.
// Shapes: hits (0 no pick in a slot, 1 all, 2 mixed), part (host partials: 0 none, 1 every miss, 2 picks 1 and 4 only).
// Host partials of picks that are not missed or whose status bit is clear are NaN, so using one by mistake fails.
#ifdef RUE_KERNELS_WITH_REF
#include <cmath>
#include <cstring>
#include <limits>

#include "kernels/defs/nc_moe_common.hpp"
#include "ref/a32.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

struct PcD {
  uint64_t pool, host, mail, hq, hd, hp, hstat, out;
  uint32_t slot_bytes, host_stride, down_off, pad;
  uint64_t hdir, pdir;
};
static_assert(sizeof(PcD) == 96, "push constants of nc_moe_down.comp");

constexpr uint32_t NBH = nc::kHidden / 32;

struct DCase {
  std::shared_ptr<ncm::MoeCase> m;
  uint32_t hstat = 0, wg = 128, nr = 2;
  std::vector<int8_t> hq;      // [10][4096]
  std::vector<float> hd;       // [10][128]
  std::vector<float> hp;       // [10][768]
  std::vector<float> y;        // [10][768] the twin's y_j (all picks)
};

Problem build(std::shared_ptr<DCase> cp) {
  const DCase& c = *cp;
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
  buf("pool", Role::Weights, m.pool.size(), m.pool);                              // 0
  buf("host", Role::Input, m.host.size(), m.host);                                // 1
  buf("mail", Role::Input, 256, ncm::u32_bytes(m.mail));                          // 2
  buf("hq", Role::Input, c.hq.size(), bytes(c.hq.data(), c.hq.size()));           // 3
  buf("hd", Role::Input, c.hd.size() * 4, bytes(c.hd.data(), c.hd.size() * 4));   // 4
  buf("hp", Role::Input, c.hp.size() * 4, bytes(c.hp.data(), c.hp.size() * 4));   // 5
  std::vector<uint32_t> hs(4, 0);
  hs[0] = c.hstat;
  buf("hstat", Role::Input, 16, ncm::u32_bytes(hs));                              // 6
  buf("out", Role::Output, nc::kLatent * 4);                                      // 7
  const bool dir = m.dir;
  if (dir) {
    buf("hdir", Role::Input, m.hdir.size() * 8, ncm::u64_bytes(m.hdir));          // 8
    buf("pdir", Role::Input, m.pdir.size() * 8, ncm::u64_bytes(m.pdir));          // 9
  }
  p.checks = {Check{7, Elem::U32, 0, 0}};
  uint64_t wb = 0;
  for (int j = 0; j < nc::kUsed; ++j) wb += (m.slots[j] != nc::kMiss || ((c.hstat >> j) & 1u) == 0) ? m.tb : 0;
  p.weight_bytes = wb;
  p.note = strf("%s, misses 0x%03x, host partials 0x%03x, %s%s", nc::nc_type(m.t) == gguf::Type::MXFP4 ? "MXFP4" : gguf::type_name(nc::nc_type(m.t)), m.mail[30], c.hstat,
                m.kind.c_str(), dir ? ", directories" : "");
  const uint32_t wg = c.wg, nr = c.nr, slot_bytes = m.slot_bytes, down_off = m.down_off;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PcD pc{};
    pc.pool = a[0]; pc.host = a[1]; pc.mail = a[2]; pc.hq = a[3]; pc.hd = a[4]; pc.hp = a[5]; pc.hstat = a[6]; pc.out = a[7];
    pc.slot_bytes = slot_bytes; pc.host_stride = slot_bytes; pc.down_off = down_off;
    if (dir) { pc.hdir = a[8]; pc.pdir = a[9]; pc.slot_bytes = 0; pc.host_stride = 0; }
    return std::vector<Launch>{Launch::make(pc, nc::kLatent / (nr * (wg / 32)))};
  };
  p.reference = [cp](const Blobs&, unsigned, Reference& out) {
    const DCase& c = *cp;
    std::vector<float> o(nc::kLatent);
    for (uint32_t r = 0; r < nc::kLatent; ++r) o[r] = nc::down_sum(c.y.data() + r, c.m->w, nc::kUsed, nc::kLatent);
    out.expected[7].resize(nc::kLatent * 4);
    std::memcpy(out.expected[7].data(), o.data(), nc::kLatent * 4);
  };
  p.validate = [cp](const Blobs&, const Blobs& got, unsigned) -> std::string {
    const DCase& c = *cp;
    const ncm::MoeCase& m = *c.m;
    const float* og = reinterpret_cast<const float*>(got[7].data());
    double worst = 0;
    for (uint32_t r = 0; r < nc::kLatent; ++r) {   // ggml's order: e_j = y_j * w_j, acc = e_0, acc = acc + e_j
      float acc = 0.0f;
      double abs_sum = 0;
      for (int j = 0; j < nc::kUsed; ++j) {
        const float e = c.y[static_cast<size_t>(j) * nc::kLatent + r] * m.w[j];
        acc = j == 0 ? e : acc + e;
        abs_sum += std::fabs(static_cast<double>(e));
      }
      if (!std::isfinite(acc) || !std::isfinite(og[r])) continue;
      const double err = std::fabs(static_cast<double>(og[r]) - acc);
      if (abs_sum > 0) worst = std::max(worst, err / abs_sum);
      if (err > 1e-6 * abs_sum) return strf("row %u: card %.9g, ggml order %.9g (sum |e| %.3g)", r, og[r], acc, abs_sum);
    }
    // twin rows of pick 0 against a double product of the dequantised weights and hidden vector
    const ncm::Expert& ex = m.ex[m.ids[0]];
    std::vector<float> wrow(nc::kHidden);
    const uint32_t bpr = nc::kHidden / nc::nc_gguf_block_elems(m.t);
    for (uint32_t r = 0; r < nc::kLatent; r += 37) {
      quant::dequantize(nc::nc_type(m.t), ex.gguf.data() + static_cast<size_t>(r) * bpr * nc::nc_gguf_block_bytes(m.t), wrow.data(), nc::kHidden);
      double sum = 0, abs_sum = 0;
      for (uint32_t i = 0; i < nc::kHidden; ++i) {
        const double t = static_cast<double>(wrow[i]) * (static_cast<double>(c.hq[i]) * c.hd[i / 32]);
        sum += t;
        abs_sum += std::fabs(t);
      }
      const float y = c.y[r];
      if (std::isfinite(sum) && std::isfinite(y) && std::fabs(y - sum) > 2e-5 * abs_sum + 1e-30)
        return strf("pick 0 row %u: twin %.9g, double reference %.9g (sum |terms| %.3g)", r, y, sum, abs_sum);
    }
    if (!env_str("RUE_NC_STATS").empty()) std::fprintf(stderr, "nc_moe_down: max |card - ggml order| / sum |e| = %.3g\n", worst);
    return "";
  };
  return p;
}

}  // namespace

RUE_KERNEL(nc_moe_down) {
  k.doc = "M5 Nano routed expert down 4096->768 of the 10 picks (slot pool / host copy / host partials), weighted sum in slot order; t 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS";
  k.spec_axis("wg", 0, {32, 64, 128, 256}, 128);
  k.spec_axis("nr", 1, {1, 2, 4}, 2);
  k.shader_axis("t", {0, 1, 2, 3}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) { return nc::kLatent % (v.get("nr") * (v.get("wg") / 32)) == 0; };
  auto S = [](int64_t hits, int64_t part, int64_t dir = 0) { return Params{{"hits", hits}, {"part", part}, {"dir", dir}}; };
  k.parity_shapes = {S(1, 0), S(0, 0), S(0, 1), S(2, 0), S(2, 1), S(2, 2), S(2, 0, 1), S(2, 2, 1)};
  k.bench_shapes = {S(1, 0), S(0, 0)};
  k.generate = [](const GenCtx& g) {
    auto c = std::make_shared<DCase>();
    const int t = static_cast<int>(g.variant.get("t"));
    c->m = ncm::make_case(t, true, static_cast<int>(g.shape.get("hits")), g.kind, g.rng);
    if (g.shape.get("dir", 0)) ncm::make_directory(*c->m);
    c->wg = g.variant.u32("wg");
    c->nr = g.variant.u32("nr");
    const uint32_t miss = c->m->mail[30], part = g.shape.u32("part");
    c->hstat = part == 0 ? 0u : part == 1 ? miss : (miss & 0x12u);
    c->hq.resize(static_cast<size_t>(nc::kUsed) * nc::kHidden);
    c->hd.resize(static_cast<size_t>(nc::kUsed) * NBH);
    std::vector<float> h(nc::kHidden);
    std::vector<int32_t> s(2 * NBH);
    for (int j = 0; j < nc::kUsed; ++j) {
      for (uint32_t i = 0; i < nc::kHidden; ++i) {
        const double v = g.rng.normal();
        h[i] = static_cast<float>(g.kind == "adversarial" && (i / 32) % 3 == 0 ? ((i / 32) % 2 ? 256.0 : 0.0) : v * v);   // relu^2-like, >= 0
      }
      ref::a32::quantize(h.data(), nc::kHidden, c->hd.data() + static_cast<size_t>(j) * NBH, c->hq.data() + static_cast<size_t>(j) * nc::kHidden, s.data());
    }
    c->y.resize(static_cast<size_t>(nc::kUsed) * nc::kLatent);
    c->hp.assign(static_cast<size_t>(nc::kUsed) * nc::kLatent, std::numeric_limits<float>::quiet_NaN());
    for (int j = 0; j < nc::kUsed; ++j) {
      const nc::BlockInts& D = c->m->ex[c->m->ids[j]].ints;
      const int8_t* q = c->hq.data() + static_cast<size_t>(j) * nc::kHidden;
      const float* d = c->hd.data() + static_cast<size_t>(j) * NBH;
      for (uint32_t r = 0; r < nc::kLatent; ++r) c->y[static_cast<size_t>(j) * nc::kLatent + r] = nc::down_row_card(D, r, q, d);
      if ((c->hstat >> j) & 1u)
        std::memcpy(c->hp.data() + static_cast<size_t>(j) * nc::kLatent, c->y.data() + static_cast<size_t>(j) * nc::kLatent, nc::kLatent * 4);
    }
    return build(c);
  };
}
#endif  // RUE_KERNELS_WITH_REF
