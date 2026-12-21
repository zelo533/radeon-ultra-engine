// nc_router: Mistral 5 Nano router mat-vec + sigmoid + score bias + top-10 (ggml argsort order) + weights + slot look-up
// (GLSL: glsl/nc_router.comp). Weights BF16 or F32 [512][K].
// Checks, every call:
//   * bit for bit against the card twin (defs/nc_host.hpp): logits (router_logit), p and s (dbg buffer), and the MAIL
//     (ids from nc::SortEmu = libstdc++ introsort, weights from route_card, slots, miss mask, count, tie flag);
//   * the ids against std::sort itself (ref::nc::argsort_desc on the card's scores): identical;
//   * against ref::nc::route (libm sigmoid, double sum) on the same logits: ids equal except at scores within 8 ulp of each
//     other, weights within 1e-6 relative (stats on stderr with RUE_NC_STATS=1);
//   * kinds "ties" and "allequal" must take the tie path (flag bit 0), so the sort emulation is what is being tested.
// Kinds: random (normal weights, small random bias), ties (duplicated rows with equal bias pushed to the top, saturated
// sigmoid rows), allequal (every row and bias equal: the whole top 10 is std::sort's tie order).
// Shapes: k (K), hits: slot table 0 = every expert MISS, 1 = every expert in a slot, 2 = random half.
#ifdef RUE_KERNELS_WITH_REF
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/nc_host.hpp"
#include "kernels/kernel.hpp"
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

constexpr uint32_t kRows = 512, kMailWords = 64;

struct PcR {
  uint64_t x, w, logits, bias, table, mail, ctr, dbg;
  uint32_t nunits, row_bytes, rows;
  float scale;
};
static_assert(sizeof(PcR) == 80, "push constants of nc_router.comp");

inline uint16_t bf16_round(float f) {
  uint32_t b = nc::f_bits(f);
  b += 0x7FFFu + ((b >> 16) & 1u);
  return static_cast<uint16_t>(b >> 16);
}

struct RCase {
  int ty = 1;
  uint32_t K = 3072, wg = 256;
  std::string kind;
  std::vector<uint8_t> w;
  std::vector<float> x, bias;
  std::vector<uint32_t> table;
};

void put_weight(RCase& c, uint32_t r, uint32_t k, float f) {
  if (c.ty == 0) { uint16_t h = bf16_round(f); std::memcpy(c.w.data() + (static_cast<size_t>(r) * c.K + k) * 2, &h, 2); }
  else std::memcpy(c.w.data() + (static_cast<size_t>(r) * c.K + k) * 4, &f, 4);
}

void copy_row(RCase& c, uint32_t from, uint32_t to) {
  const size_t rb = static_cast<size_t>(c.K) * (c.ty == 0 ? 2 : 4);
  std::memcpy(c.w.data() + to * rb, c.w.data() + from * rb, rb);
}

Problem build(std::shared_ptr<RCase> cp) {
  const RCase& c = *cp;
  const uint32_t rb = c.K * (c.ty == 0 ? 2 : 4);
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
  buf("w", Role::Weights, c.w.size(), c.w);                                   // 0
  buf("x", Role::Input, c.K * 4, bytes(c.x.data(), c.K * 4));                 // 1
  buf("bias", Role::Input, kRows * 4, bytes(c.bias.data(), kRows * 4));       // 2
  buf("table", Role::Input, kRows * 4, bytes(c.table.data(), kRows * 4));     // 3
  buf("logits", Role::Output, kRows * 4);                                     // 4
  buf("mail", Role::Output, kMailWords * 4);                                  // 5
  buf("ctr", Role::Input, 16, std::vector<uint8_t>(16, 0));                   // 6
  buf("dbg", Role::Output, 2 * kRows * 4);                                    // 7
  p.checks = {Check{4, Elem::U32, 0, 0}, Check{5, Elem::U32, 0, 0}, Check{7, Elem::U32, 0, 0}};
  p.weight_bytes = static_cast<uint64_t>(kRows) * rb;
  p.note = strf("%u x %u %s, %s", kRows, c.K, c.ty == 0 ? "BF16" : "F32", c.kind.c_str());
  const uint32_t wg = c.wg, K = c.K;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PcR pc{};
    pc.x = a[1]; pc.w = a[0]; pc.logits = a[4]; pc.bias = a[2]; pc.table = a[3]; pc.mail = a[5]; pc.ctr = a[6]; pc.dbg = a[7];
    pc.nunits = K / 8; pc.row_bytes = rb; pc.rows = kRows; pc.scale = nc::kRouteScale;
    return std::vector<Launch>{Launch::make(pc, kRows / (wg / 32))};
  };
  p.reference = [cp, rb](const Blobs&, unsigned, Reference& out) {
    const RCase& c = *cp;
    std::vector<float> lg(kRows);
    for (uint32_t r = 0; r < kRows; ++r) lg[r] = nc::router_logit(c.ty, c.w.data() + static_cast<size_t>(r) * rb, c.K, c.x.data());
    const nc::RouteOut ro = nc::route_card(lg.data(), c.bias.data(), kRows, nc::kRouteScale);
    out.expected[4].resize(kRows * 4);
    std::memcpy(out.expected[4].data(), lg.data(), kRows * 4);
    std::vector<uint32_t> mail(kMailWords, 0xCDCDCDCDu);
    uint32_t miss = 0, nmiss = 0;
    for (int j = 0; j < nc::kUsed; ++j) {
      mail[j] = static_cast<uint32_t>(ro.ids[j]);
      mail[10 + j] = nc::f_bits(ro.w[j]);
      mail[20 + j] = c.table[ro.ids[j]];
      if (c.table[ro.ids[j]] == nc::kMiss) { miss |= 1u << j; ++nmiss; }
    }
    bool nan = false;
    for (float s : ro.s) nan = nan || std::isnan(s);
    mail[30] = miss;
    mail[31] = nmiss;
    mail[32] = (ro.tie ? 1u : 0u) | (nan ? 2u : 0u);
    out.expected[5].resize(kMailWords * 4);
    std::memcpy(out.expected[5].data(), mail.data(), kMailWords * 4);
    out.expected[7].resize(2 * kRows * 4);
    std::memcpy(out.expected[7].data(), ro.p.data(), kRows * 4);
    std::memcpy(out.expected[7].data() + kRows * 4, ro.s.data(), kRows * 4);
  };
  p.validate = [cp](const Blobs&, const Blobs& got, unsigned) -> std::string {
    const RCase& c = *cp;
    const float* lg = reinterpret_cast<const float*>(got[4].data());
    const uint32_t* mail = reinterpret_cast<const uint32_t*>(got[5].data());
    const float* dbg = reinterpret_cast<const float*>(got[7].data());
    // ids against std::sort itself on the card's scores
    std::vector<int32_t> order(kRows);
    ref::nc::argsort_desc(dbg + kRows, kRows, order.data());
    for (int j = 0; j < nc::kUsed; ++j)
      if (static_cast<int32_t>(mail[j]) != order[j]) return strf("id %d: card %u, std::sort on the card's scores %d", j, mail[j], order[j]);
    if ((c.kind == "ties" || c.kind == "allequal") && (mail[32] & 1u) == 0) return "tie case did not take the sort path (flag bit 0 clear)";
    // against the ggml reference (libm sigmoid, double sum)
    ref::nc::RouterCfg cfg;
    int32_t rid[nc::kUsed];
    float rw[nc::kUsed];
    ref::nc::route(cfg, lg, c.bias.data(), rid, rw);
    std::vector<float> rs(kRows);
    for (uint32_t i = 0; i < kRows; ++i) rs[i] = 1.f / (1.f + std::exp(-lg[i])) + c.bias[i];
    double max_rel_w = 0;
    int id_diff = 0;
    for (int j = 0; j < nc::kUsed; ++j) {
      const uint32_t id = mail[j];
      if (static_cast<int32_t>(id) != rid[j]) {
        ++id_diff;
        const double a = rs[id], b = rs[rid[j]];
        if (std::fabs(a - b) > 8.0 * std::ldexp(1.0, std::ilogb(std::max(std::fabs(a), std::fabs(b))) - 23))
          return strf("id %d: card %u (score %.9g), ggml %d (score %.9g): not a near tie", j, id, a, rid[j], b);
        continue;
      }
      const double wc = nc::bits_f(mail[10 + j]), e = std::fabs(wc - rw[j]) / std::max(1e-30, std::fabs(static_cast<double>(rw[j])));
      max_rel_w = std::max(max_rel_w, e);
      if (e > 1e-6) return strf("weight %d (expert %u): card %.9g ggml %.9g", j, id, wc, rw[j]);
    }
    if (!env_str("RUE_NC_STATS").empty())
      std::fprintf(stderr, "nc_router %s: tie path %u, ids differing from ggml %d (near ties), max rel weight error vs ggml %.3g\n", c.kind.c_str(), mail[32] & 1u, id_diff,
                   max_rel_w);
    return "";
  };
  return p;
}

}  // namespace

RUE_KERNEL(nc_router) {
  k.doc = "M5 Nano router: 512-row mat-vec (BF16/F32) + sigmoid + score bias + top-10 in std::sort order + weights + slot look-up -> mail";
  k.spec_axis("wg", 0, {64, 128, 256}, 256);
  k.spec_axis("type", 2, {0, 1}, 1);   // 0 BF16, 1 F32
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "ties", "allequal"};
  auto S = [](int64_t kk, int64_t hits) { return Params{{"k", kk}, {"hits", hits}}; };
  k.parity_shapes = {S(3072, 2), S(3072, 0), S(3072, 1), S(256, 2)};
  k.bench_shapes = {S(3072, 2)};
  k.valid = [](const Params& v, const Params& s) { return s.get("k") % 256 == 0 && v.get("wave") == 32; };
  k.generate = [](const GenCtx& g) {
    auto c = std::make_shared<RCase>();
    c->ty = static_cast<int>(g.variant.get("type"));
    c->K = g.shape.u32("k");
    c->wg = g.variant.u32("wg");
    c->kind = g.kind;
    c->w.resize(static_cast<size_t>(kRows) * c->K * (c->ty == 0 ? 2 : 4));
    c->x.resize(c->K);
    c->bias.assign(kRows, 0.0f);
    for (auto& v : c->x) v = static_cast<float>(g.rng.normal());
    const double ws = 1.0 / std::sqrt(static_cast<double>(c->K));
    const bool eq = g.kind == "allequal";
    for (uint32_t r = 0; r < kRows; ++r)
      for (uint32_t k = 0; k < c->K; ++k) put_weight(*c, r, k, static_cast<float>(g.rng.normal() * ws * 2.0));
    if (eq) {
      for (uint32_t r = 1; r < kRows; ++r) copy_row(*c, 0, r);
      const float b = static_cast<float>(g.rng.uniform(-0.1, 0.1));
      for (auto& v : c->bias) v = b;
    } else {
      for (auto& v : c->bias) v = static_cast<float>(g.rng.uniform(-0.02, 0.02));
    }
    if (g.kind == "ties") {
      // groups of equal rows with equal bias pushed to the top, plus rows that saturate the sigmoid (p = 1 exactly)
      const uint32_t grp[][4] = {{7, 100, 200, 300}, {9, 50, 51, 511}, {400, 3, 4, 5}};
      for (auto& gr : grp)
        for (int i = 1; i < 4; ++i) copy_row(*c, gr[0], gr[i]);
      for (auto& gr : grp)
        for (int i = 0; i < 4; ++i) c->bias[gr[i]] = 0.5f + 0.25f * static_cast<float>(&gr - grp);
      for (uint32_t r : {20u, 21u, 22u, 23u, 24u, 25u})
        for (uint32_t k = 0; k < c->K; ++k) put_weight(*c, r, k, c->x[k] >= 0 ? 0.05f : -0.05f);   // logit ~ 0.04 K: p = 1
      for (uint32_t r : {20u, 21u, 22u, 23u, 24u, 25u}) c->bias[r] = 0.5f;
    }
    const int64_t hits = g.shape.get("hits");
    c->table.resize(kRows);
    for (uint32_t e = 0; e < kRows; ++e) {
      const bool hit = hits == 1 || (hits == 2 && (g.rng.u32() & 1u));
      c->table[e] = hit ? (e * 7u) % 301u : nc::kMiss;
    }
    return build(c);
  };
}
#endif  // RUE_KERNELS_WITH_REF
