// pf_idx_score, pf_idx_union, pf_idx_select: the indexer side of the sparse attention for a chunk of T tokens (docs/DESIGN-prefill.md 6.2; MODEL.md 4.7).
//   pf_idx_score  (glsl/pf_idx_score.comp): scores of every complete pooled block for 16-row tiles on the matrix cores, iq as f16 hi + lo
//   pf_idx_union  (glsl/pf_idx_union.comp): union of the selections of the rows of a tile + masks (what pf_attn_sparse reads)
//   pf_idx_select (the decode shader idx_select, launched with one workgroup per row): top 512 blocks per row, ties to the lower index, ascending ids
// Shape keys: pos (position of token 0), t (rows). Scores and selection are for the rows of the sparse domain (p >= 2051); a tile that also holds dense rows computes
// (and ignores) their scores.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>

#include "kernels/defs/pf_common.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::pf;

namespace {
void add_buf(Problem& p, const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
  BufferSpec b;
  b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
  p.bufs.push_back(std::move(b));
}
std::vector<uint8_t> u16bytes(const std::vector<uint16_t>& v) { std::vector<uint8_t> b(v.size() * 2); std::memcpy(b.data(), v.data(), b.size()); return b; }
std::vector<uint8_t> u32bytes(const std::vector<uint32_t>& v) { std::vector<uint8_t> b(v.size() * 4); std::memcpy(b.data(), v.data(), b.size()); return b; }
uint32_t round16(uint32_t x) { return (x + 15) / 16 * 16; }

// ---------------------------------------------------------------- pf_idx_score ----------------------------------------------------------------
struct PCS { uint64_t iqh, pooled, score; uint32_t pos0, T, trow0, stride; };
enum { S_IQH, S_POOL, S_SCORE };

// a drifting query (random walk of the 4 x 128 numbers over positions: nearby rows pick nearby blocks) against random pooled keys
void make_iq(uint64_t seed, uint32_t p, bool adv, float* y) {
  Rng r(mix(mix(seed, 0x3C), p / 8));
  Rng r2(mix(mix(seed, 0x3D), p));
  for (int i = 0; i < 512; ++i) y[i] = static_cast<float>(r.normal() * (adv ? 20.0 : 1.2) + 0.05 * r2.normal());
}
}  // namespace

RUE_KERNEL(pf_idx_score) {
  k.doc = "prefill indexer scoring on the matrix cores: relu(iq_h . pooled_b) summed over 4 heads for 16-row tiles x blocks, iq as f16 hi + lo (2 products)";
  k.spec_axis("nb", 1, {1, 2, 4, 8}, 4);
  k.spec_axis("split", 2, {1, 0}, 1);
  k.spec_axis("waves", 3, {1, 2, 4}, 4);
  k.spec_axis("wg", 0, {32, 64, 128, 256}, 256);
  k.spec_axis("wave_c", 4, {32, 64}, 64);
  k.spec_axis("ord", 5, {0, 1}, 0);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.valid = [](const Params& v, const Params&) { return v.get("wg") == v.get("waves") * v.get("wave") && v.get("wave") == v.get("wave_c"); };
  auto shp = [](int64_t pos, int64_t t) { return Params{{"pos", pos}, {"t", t}}; };
  for (auto s : {std::pair{2051, 1}, {2040, 40}, {2100, 17}, {8000, 33}, {8191, 48}, {20000, 20}, {2048, 33}, {37000, 16}}) k.parity_shapes.push_back(shp(s.first, s.second));
  k.bench_shapes = {shp(8192, 2048), shp(36864, 2048), shp(129024, 512), shp(36864, 512)};
  for (auto& s : k.bench_shapes) s.set("cold", 1);
  k.kinds = {"random", "adversarial"};
  k.generate = [](const GenCtx& c) {
    const uint32_t pos0 = c.shape.u32("pos"), T = c.shape.u32("t"), Tpad = round16(T);
    const bool adv = c.kind == "adversarial", cold = c.shape.get("cold", 0) != 0;
    const bool split = c.variant.get("split") != 0;
    const uint64_t seed = hash_str(c.kind) ^ 0x1D3C;
    const uint32_t nvmax = (pos0 + T) / 4, nblk = round16(std::max(nvmax, 1u)), stride = nblk;
    std::vector<uint16_t> pooled(static_cast<size_t>(nblk) * 128);
    fast_f16(pooled, 0, pooled.size(), mix(seed, 1), adv ? 6.0 : 1.0);
    if (adv)
      for (uint32_t b = 0; b < nblk; ++b) {
        if (b % 11 == 0) std::fill_n(pooled.begin() + static_cast<size_t>(b) * 128, 128, 0);                                                 // an all-zero key: score exactly 0
        if (b % 13 == 5 && b > 0) std::copy_n(pooled.begin() + static_cast<size_t>(b - 1) * 128, 128, pooled.begin() + static_cast<size_t>(b) * 128);   // duplicate: equal scores
      }
    std::vector<float> y(static_cast<size_t>(T) * 512);
    std::vector<uint16_t> iqh(static_cast<size_t>(Tpad) * 1024, 0);
    for (uint32_t t = 0; t < T; ++t) {
      make_iq(seed, pos0 + t, adv, &y[static_cast<size_t>(t) * 512]);
      for (int h = 0; h < 4; ++h)
        for (int d = 0; d < 128; ++d) {
          const float v = y[static_cast<size_t>(t) * 512 + h * 128 + d];
          const uint16_t hi = f32_to_f16(v);
          iqh[((static_cast<size_t>(t) * 2) * 4 + h) * 128 + d] = hi;
          iqh[((static_cast<size_t>(t) * 2 + 1) * 4 + h) * 128 + d] = f32_to_f16(v - f16_to_f32(hi));
        }
    }
    Problem p;
    add_buf(p, "iqh", Role::Input, iqh.size() * 2, u16bytes(iqh));
    add_buf(p, "pooled", cold ? Role::Weights : Role::Input, pooled.size() * 2, u16bytes(pooled));
    add_buf(p, "score", Role::Output, static_cast<size_t>(Tpad) * stride * 4);
    const uint32_t waves = c.variant.u32("waves"), nb = c.variant.u32("nb");
    const uint32_t gy = (((nvmax + 15) / 16) + waves * nb - 1) / (waves * nb);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PCS pc{a[S_IQH], a[S_POOL], a[S_SCORE], pos0, T, 0, stride};
      return std::vector<Launch>{Launch::make(pc, Tpad / 16, std::max(gy, 1u))};
    };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    auto pooled_sh = std::make_shared<std::vector<uint16_t>>(std::move(pooled));
    auto iqh_sh = std::make_shared<std::vector<uint16_t>>(std::move(iqh));
    auto y_sh = std::make_shared<std::vector<float>>(std::move(y));
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* sc = reinterpret_cast<const float*>(got[S_SCORE].data());
      std::vector<uint32_t> rows;
      for (uint32_t t = 0; t < T; ++t) if (pos0 + t >= 2051) rows.push_back(t);
      const size_t step = rows.size() <= 12 ? 1 : rows.size() / 12;
      double worst = 0;
      uint64_t flips = 0, sets = 0, maxflip = 0;
      for (size_t ri = 0; ri < rows.size(); ri += step) {
        const uint32_t t = rows[ri], nv = (pos0 + t + 1) / 4;
        std::vector<double> exact(nv), mine(nv);
        for (uint32_t b = 0; b < nv; ++b) {
          double s = 0, s2 = 0, ab = 0;
          for (int h = 0; h < 4; ++h) {
            double d = 0, d2 = 0, da = 0;
            for (int e = 0; e < 128; ++e) {
              const double kv = f16_to_f32((*pooled_sh)[static_cast<size_t>(b) * 128 + e]);
              const double hi = f16_to_f32((*iqh_sh)[((static_cast<size_t>(t) * 2) * 4 + h) * 128 + e]), lo = f16_to_f32((*iqh_sh)[((static_cast<size_t>(t) * 2 + 1) * 4 + h) * 128 + e]);
              d += (split ? hi + lo : hi) * kv;
              d2 += static_cast<double>((*y_sh)[static_cast<size_t>(t) * 512 + h * 128 + e]) * kv;
              da += std::fabs(hi * kv) + std::fabs(lo * kv);
            }
            s += std::max(d, 0.0);
            s2 += std::max(d2, 0.0);
            ab += da;
          }
          s /= std::sqrt(128.0); s2 /= std::sqrt(128.0); ab /= std::sqrt(128.0);
          const double got_s = sc[static_cast<size_t>(t) * stride + b];
          const double tol = (split ? 4e-6 : 1e-5) * ab + 1e-7;      // f32 accumulation of 128 products per head; the one-product variant is checked against its own sum
          const double err = std::fabs(got_s - s);
          worst = std::max(worst, err / (ab + 1e-30));
          if (!(err <= tol)) return strf("row %u (position %u) block %u of %u: score %.9g expected %.9g (|err| %.3g, tolerance %.3g)", t, pos0 + t, b, nv, got_s, s, err, tol);
          exact[b] = s2; mine[b] = got_s;
        }
        // the 512 best blocks of the exact (f32-query) scores against those of the GPU scores
        if (nv > 512) {
          auto top = [&](const std::vector<double>& v) {
            std::vector<uint32_t> idx(nv);
            for (uint32_t i = 0; i < nv; ++i) idx[i] = i;
            std::nth_element(idx.begin(), idx.begin() + 512, idx.end(), [&](uint32_t a, uint32_t b) { return v[a] > v[b] || (v[a] == v[b] && a < b); });
            return std::set<uint32_t>(idx.begin(), idx.begin() + 512);
          };
          const auto a = top(exact), b = top(mine);
          uint64_t diff = 0;
          for (uint32_t x : a) diff += b.count(x) ? 0 : 1;
          flips += diff; maxflip = std::max<uint64_t>(maxflip, diff); ++sets;
        }
      }
      std::fprintf(stderr, "pf_idx_score pos %u rows %u split %d: worst |err| / sum|terms| %.3g; selection vs the exact f32-query scores: %llu blocks differ over %llu rows (max %llu per row)\n", pos0, T, split ? 1 : 0, worst,
                   static_cast<unsigned long long>(flips), static_cast<unsigned long long>(sets), static_cast<unsigned long long>(maxflip));
      return {};
    };
    // work: 4 heads x 128 dims x (1 or 2 products) x nv blocks per row
    double macs = 0;
    for (uint32_t t = 0; t < T; ++t) macs += 512.0 * (split ? 2 : 1) * static_cast<double>((pos0 + t + 1) / 4);
    p.weight_bytes = static_cast<uint64_t>(nblk) * 256 * ((T + 15) / 16);
    p.note = strf("%u rows from position %u, %d product(s), %.3g GFLOP of matrix work (tiles are computed whole)", T, pos0, split ? 2 : 1, macs * 2e-9);
    return p;
  };
}

// ---------------------------------------------------------------- pf_idx_union ----------------------------------------------------------------
namespace {
struct PCU { uint64_t sel, ublk, umask, ucount; uint32_t pos0, T, trow0, ucap; };
enum { U_SEL, U_UBLK, U_UMASK, U_UCNT };
}  // namespace

RUE_KERNEL(pf_idx_union) {
  k.doc = "prefill: union of the selected blocks (+ tail blocks) of the 16 rows of a tile, with per-row masks, for pf_attn_sparse";
  k.subgroup_axis("wave", {32}, 32);
  auto shp = [](int64_t pos, int64_t t, int64_t ov) { return Params{{"pos", pos}, {"t", t}, {"ov", ov}}; };
  for (auto s : {std::pair{2051, 1}, {2040, 40}, {2100, 17}, {8000, 33}, {8191, 48}, {20000, 20}, {2048, 33}}) k.parity_shapes.push_back(shp(s.first, s.second, 24));
  k.parity_shapes.push_back(shp(8000, 32, 4));
  k.parity_shapes.push_back(shp(60000, 32, 2));
  k.bench_shapes = {shp(36864, 2048, 24), shp(8192, 2048, 24), shp(129024, 256, 24)};
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    const uint32_t pos0 = c.shape.u32("pos"), T = c.shape.u32("t"), ntile = (T + 15) / 16;
    Sticky m;
    m.seed = hash_str(c.kind) ^ 0xAB12;
    m.period = c.shape.u32("ov");
    std::vector<uint32_t> sel = sticky_selection(m, pos0, T);
    for (uint32_t t = 0; t < T; ++t) if (pos0 + t <= kDenseMaxPos) std::fill_n(sel.begin() + static_cast<size_t>(t) * 512, 512, 0xFFFFFFFFu);
    Problem p;
    add_buf(p, "sel", Role::Input, sel.size() * 4, u32bytes(sel));
    add_buf(p, "ublk", Role::Output, static_cast<size_t>(ntile) * kUCap * 4);
    add_buf(p, "umask", Role::Output, static_cast<size_t>(ntile) * kUCap * 4);
    add_buf(p, "ucount", Role::Output, static_cast<size_t>(ntile) * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PCU pc{a[U_SEL], a[U_UBLK], a[U_UMASK], a[U_UCNT], pos0, T, 0, kUCap};
      return std::vector<Launch>{Launch::make(pc, ntile)};
    };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    auto sel_sh = std::make_shared<std::vector<uint32_t>>(std::move(sel));
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const Union u = build_union(sel_sh->data(), pos0, T);
      const uint32_t* cnt = reinterpret_cast<const uint32_t*>(got[U_UCNT].data());
      const uint32_t* blk = reinterpret_cast<const uint32_t*>(got[U_UBLK].data());
      const uint32_t* msk = reinterpret_cast<const uint32_t*>(got[U_UMASK].data());
      for (uint32_t tl = 0; tl < ntile; ++tl) {
        if (cnt[tl] != u.count[tl]) return strf("tile %u: %u union blocks, expected %u", tl, cnt[tl], u.count[tl]);
        for (uint32_t i = 0; i < u.count[tl]; ++i) {
          if (blk[static_cast<size_t>(tl) * kUCap + i] != u.blk[static_cast<size_t>(tl) * kUCap + i]) return strf("tile %u entry %u: block %u expected %u", tl, i, blk[static_cast<size_t>(tl) * kUCap + i], u.blk[static_cast<size_t>(tl) * kUCap + i]);
          if (msk[static_cast<size_t>(tl) * kUCap + i] != u.mask[static_cast<size_t>(tl) * kUCap + i]) return strf("tile %u entry %u (block %u): mask %08x expected %08x", tl, i, u.blk[static_cast<size_t>(tl) * kUCap + i], msk[static_cast<size_t>(tl) * kUCap + i], u.mask[static_cast<size_t>(tl) * kUCap + i]);
        }
      }
      return {};
    };
    p.weight_bytes = 0;
    p.note = strf("%u rows from position %u, sticky period %u", T, pos0, m.period);
    return p;
  };
}

// ---------------------------------------------------------------- pf_idx_select ----------------------------------------------------------------
namespace {
struct PCL { uint64_t score, sel; uint32_t pos0, stride, pad0, pad1; };
}  // namespace

static void define_select(KernelDef& k, bool v2) {
  if (!v2) {
    k.shader = "idx_select";
    k.spec_axis("ept", 1, {8, 16, 32}, 32);
    k.subgroup_axis("wave", {32}, 32);
    k.valid = [](const Params& v, const Params& s) { return 1024ll * v.get("ept") >= (s.get("pos") + s.get("t")) / 4 + 4; };
  } else {   // pf_idx_select2: workgroup size, scores per thread, histogram replicas as variants
    k.shader = "pf_idx_select2";
    k.spec_axis("wg", 0, {256, 512, 1024}, 1024);
    k.spec_axis("ept", 1, {16, 32, 64}, 32);
    k.spec_axis("hrep", 2, {1, 2, 4, 8, 16}, 8);
    k.subgroup_axis("wave", {32}, 32);
    k.valid = [](const Params& v, const Params& s) { return v.get("wg") * v.get("ept") >= (s.get("pos") + s.get("t")) / 4 + 4 && v.get("wg") * v.get("ept") <= 32768; };
  }
  auto shp = [](int64_t pos, int64_t t) { return Params{{"pos", pos}, {"t", t}}; };
  for (auto s : {std::pair{2051, 1}, {2040, 40}, {2100, 17}, {8000, 33}, {20000, 20}, {2048, 5}}) k.parity_shapes.push_back(shp(s.first, s.second));
  k.bench_shapes = {shp(8192, 2048), shp(36864, 2048), shp(129024, 512)};
  k.kinds = {"random", "adversarial", "relu"};   // relu: the shape of the real scores (sum of four ReLUs: non-negative, 6 % exact zeros, a few octaves)
  k.generate = [](const GenCtx& c) {
    const uint32_t pos0 = c.shape.u32("pos"), T = c.shape.u32("t");
    const bool adv = c.kind == "adversarial", relu = c.kind == "relu";
    const uint64_t seed = hash_str(c.kind) ^ 0x5E1E;
    const uint32_t nvmax = (pos0 + T) / 4, stride = (nvmax + 15) / 16 * 16;
    std::vector<float> sc(static_cast<size_t>(T) * stride, 0.f);
    for (uint32_t t = 0; t < T; ++t) {
      Rng r(mix(seed, t));
      for (uint32_t b = 0; b < stride; ++b) {
        float v = static_cast<float>(r.normal());
        if (adv) v = std::round(v * 8.0f) / 8.0f;     // lots of equal scores: ties
        if (relu) { v = 0.f; for (int h = 0; h < 4; ++h) v += std::max(0.f, 2.5f * static_cast<float>(r.normal())); v *= 0.08838835f; }
        sc[static_cast<size_t>(t) * stride + b] = v;
      }
    }
    Problem p;
    sc.resize(sc.size() + 32768, 0.f);   // idx_select reads 1024 x EPT scores per row whatever the row length: keep the last rows inside the buffer
    add_buf(p, "score", Role::Weights, sc.size() * 4, bytes_of(sc));
    add_buf(p, "sel", Role::Output, static_cast<size_t>(T) * 512 * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PCL pc{a[0], a[1], pos0, stride, 0, 0};
      return std::vector<Launch>{Launch::make(pc, T)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      const float* s = reinterpret_cast<const float*>(host[0].data());
      std::vector<uint32_t> e(static_cast<size_t>(T) * 512);
      for (uint32_t t = 0; t < T; ++t) {
        const uint32_t nv = (pos0 + t + 1) / 4;
        std::vector<uint32_t> idx(nv);
        for (uint32_t i = 0; i < nv; ++i) idx[i] = i;
        const float* row = s + static_cast<size_t>(t) * stride;
        if (nv > 512) {
          std::nth_element(idx.begin(), idx.begin() + 512, idx.end(), [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
          idx.resize(512);
          std::sort(idx.begin(), idx.end());
        }
        for (uint32_t i = 0; i < 512; ++i) e[static_cast<size_t>(t) * 512 + i] = i < idx.size() ? idx[i] : 0xFFFFFFFFu;
      }
      out.expected[1].resize(e.size() * 4);
      std::memcpy(out.expected[1].data(), e.data(), e.size() * 4);
    };
    p.checks = {Check{1, Elem::U32, 0, 0}};
    p.weight_bytes = static_cast<uint64_t>(T) * stride * 4;
    p.note = strf("%u rows, %u blocks per row (stride %u)", T, (pos0 + T) / 4, stride);
    return p;
  };
}

RUE_KERNEL(pf_idx_select) {
  k.doc = "prefill selection: the decode shader idx_select (radix select, one workgroup per row) launched for every row of the chunk";
  define_select(k, false);
}
RUE_KERNEL(pf_idx_select2) {
  k.doc = "prefill selection, variants: the radix select of idx_select with the workgroup size / scores per thread / histogram replicas as axes (bit-identical output)";
  define_select(k, true);
}
