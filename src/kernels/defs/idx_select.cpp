// idx_select: top 512 blocks of the indexer scores per column, ties to the LOWER block index, written as ascending block ids
// (GLSL glsl/idx_select.comp; MODEL.md 4.7; DESIGN.md 5.4 Q3c, experiment M5). Exact integer comparison with the CPU reference
// (sort by (key desc, index asc), take 512, sort ascending). Data kinds: random scores, adversarial (heavy ties at and around the 512th
// value, all equal, signed zeros, negatives, huge dynamic range, a tiny cluster of distinct floats). Real data: the oracle's indexer_score
// of positions 2098 and 2099 (layers 3, 7, 19, 39): the set of selected blocks must equal the oracle's indexer_top_k.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <set>

#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/attn_real.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t score, sel;
  uint32_t pos0, score_stride, pad0, pad1;
};
enum { B_SCORE, B_SEL };
uint32_t to_key(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if (std::isnan(x)) return 0;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
}  // namespace

RUE_KERNEL(idx_select) {
  k.doc = "top-512 block selection (radix select on the order-preserving key, ties to the lower index), ascending block ids";
  k.spec_axis("ept", 1, {8, 16, 32}, 16);   // n <= 16384 blocks (65K positions); 32 for up to 131K
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) { return 1024 * v.get("ept") >= (s.get("pos") + s.get("ncols", 1)) / 4 || v.get("ept") == 16; };   // the default must be valid for every shape (it clamps the position)
  auto shp = [](int64_t ncols, int64_t pos) { return Params{{"ncols", ncols}, {"pos", pos}}; };
  for (int pos : {100, 2047, 2048, 2050, 2051, 2052, 2053, 2099, 2100, 3000, 8191, 8192, 37999}) k.parity_shapes.push_back(shp(1, pos));
  k.parity_shapes.push_back(shp(4, 2100));
  k.parity_shapes.push_back(shp(3, 36999));
  k.parity_shapes.push_back(shp(1, 131071));          // 32768 blocks: the maximum
  if (have_real())
    for (int layer : {3, 7, 19, 39})
      for (int pos : {2098, 2099}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", pos}, {"real", 1}, {"layer", layer}});
  k.bench_shapes = {shp(1, 4095), shp(1, 8191), shp(1, 36999), shp(1, 131071), shp(4, 36999)};
  k.kinds = {"random", "adversarial", "ties"};

  k.generate = [](const GenCtx& c) {
    const uint32_t ncols = c.shape.u32("ncols"), pos = std::min<uint32_t>(c.shape.u32("pos"), 4096u * c.variant.u32("ept") - ncols);
    const bool real = c.shape.get("real", 0) != 0;
    const uint64_t seed = hash_str(c.kind) ^ 0x4242;
    const uint32_t nvmax = (pos + ncols) / 4;
    const uint32_t stride = (nvmax + 3) & ~3u;
    std::vector<float> score(static_cast<size_t>(ncols) * stride, 0.f);
    std::shared_ptr<AttnOracle> orc;
    if (!real) {
      for (uint32_t i = 0; i < ncols; ++i) {
        Rng r(mix(mix(seed, 0x61), pos + i));
        float* s = &score[static_cast<size_t>(i) * stride];
        const uint32_t nv = (pos + i + 1) / 4;
        for (uint32_t b = 0; b < nv; ++b) {
          if (c.kind == "random") s[b] = static_cast<float>(std::max(0.0, r.normal() * 3.0 + 1.0));   // like relu sums: many exact zeros
          else if (c.kind == "ties") s[b] = static_cast<float>(r.below(40)) * 0.25f;                   // 40 distinct values: the 512th value is a tie
          else {
            switch (r.below(8)) {
              case 0: s[b] = 0.0f; break;
              case 1: s[b] = -0.0f; break;
              case 2: s[b] = 5.0f; break;
              case 3: s[b] = std::nextafter(5.0f, 10.0f); break;
              case 4: s[b] = static_cast<float>(-r.uniform(0, 1e30)); break;
              case 5: s[b] = static_cast<float>(r.uniform(0, 1e-30)); break;
              case 6: s[b] = 1.0f + static_cast<float>(r.below(5)) * 1.2e-7f; break;                   // adjacent floats
              default: s[b] = static_cast<float>(r.uniform(0, 1e30)); break;
            }
          }
        }
      }
    } else {
      orc = std::make_shared<AttnOracle>(load_attn_oracle("long2100", static_cast<int>(pos), static_cast<uint32_t>(c.shape.get("layer", 3))));
      for (uint32_t b = 0; b < (pos + 1) / 4; ++b) score[b] = orc->score[b];
    }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("score", Role::Input, score.size() * 4, bytes_of(score));
    add("sel", Role::Output, static_cast<size_t>(ncols) * 512 * 4);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.score = a[B_SCORE]; pc.sel = a[B_SEL];
      pc.pos0 = pos; pc.score_stride = stride;
      return std::vector<Launch>{Launch::make(pc, ncols)};
    };
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      const std::vector<float> sc = floats_of(host[B_SCORE]);
      std::vector<uint32_t> sel(static_cast<size_t>(ncols) * 512, 0xFFFFFFFFu);
      for (uint32_t i = 0; i < ncols; ++i) {
        const uint32_t nv = (pos + i + 1) / 4;
        std::vector<uint32_t> idx(nv);
        for (uint32_t b = 0; b < nv; ++b) idx[b] = b;
        const float* s = &sc[static_cast<size_t>(i) * stride];
        std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return to_key(s[a]) > to_key(s[b]); });   // ties keep the lower index first
        const uint32_t n = std::min<uint32_t>(nv, 512);
        idx.resize(n);
        std::sort(idx.begin(), idx.end());
        for (uint32_t j = 0; j < n; ++j) sel[static_cast<size_t>(i) * 512 + j] = idx[j];
      }
      out.expected[B_SEL].resize(sel.size() * 4);
      std::memcpy(out.expected[B_SEL].data(), sel.data(), sel.size() * 4);
    };
    p.checks = {Check{B_SEL, Elem::U32, 0.0, 0.0}};
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      if (!real) return {};
      const uint32_t* s = reinterpret_cast<const uint32_t*>(got[B_SEL].data());
      std::set<int32_t> want(orc->top_k.begin(), orc->top_k.end()), have;
      for (int i = 0; i < 512; ++i) have.insert(static_cast<int32_t>(s[i]));
      if (want != have) {
        size_t miss = 0;
        for (int32_t x : want) miss += have.count(x) ? 0 : 1;
        return strf("selected block set differs from the oracle's indexer_top_k: %zu of %zu oracle blocks missing", miss, want.size());
      }
      std::fprintf(stderr, "idx_select real layer %lld position %u: selected set equals the oracle's top_k (%zu blocks)\n", static_cast<long long>(c.shape.get("layer", 0)), pos, want.size());
      return {};
    };
    p.weight_bytes = static_cast<uint64_t>(ncols) * nvmax * 4;
    p.note = strf("%u column(s), %u scores each", ncols, (pos + 1) / 4);
    return p;
  };
}
