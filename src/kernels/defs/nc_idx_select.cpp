// nc_idx_select: Mistral 5 Nano lightning indexer, the top 2048 cells (GLSL glsl/nc_idx_select.comp). Exact against
// nc::top_k (ggml_top_k: libstdc++ partial_sort on the indices with data[a] > data[b], then the first two swapped):
// mode 0 = the picked cells as an ascending set (what the sparse attention reads), mode 1 = ggml's exact order.
// n <= 2048: 0 .. n-1 then 0xFFFFFFFF. The info words (threshold key, #above, #equal, path) are checked as well, so every
// shape states which path ran. Data kinds: random (distinct normal scores); ties (a handful of values, half of the cells exactly 0:
// the 2048th value is tied and the heap replay decides which tied cells stay); ascending (every later cell enters the heap:
// the replay's worst case); equal (every score 0, -0 and +0 mixed); decoy (every 128th cell far above the rest: at n = 131072 the
// sampled bound leaves fewer than 2048 candidates, the passes read the column without a bound); hidden (every 32nd cell far below
// the rest: at n = 131072 only those are sampled, more than 4096 candidates, the passes read the column with the bound).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/nc_attn_common.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::ncattn;

namespace {
struct PC {
  uint64_t score, out, info;
  uint32_t pos0, score_stride, out_stride, mode;
};
enum { B_SCORE, B_OUT, B_INFO };

uint32_t sel_key(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  if ((u & 0x7fffffffu) == 0) return 0x80000000u;
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
}  // namespace

RUE_KERNEL(nc_idx_select) {
  k.doc = "Mistral 5 Nano indexer top-2048 of n cells exactly as ggml_top_k (radix select, libstdc++ heap replay on threshold ties); ascending set or ggml order";
  k.subgroup_axis("wave", {32}, 32);
  auto s = [](int64_t n, int64_t ncols, int64_t mode) { return Params{{"n", n}, {"ncols", ncols}, {"mode", mode}}; };
  for (int64_t n : {1, 100, 2048, 2049, 2050, 4096, 4097, 5000, 8192, 40000, 131072, 262144}) k.parity_shapes.push_back(s(n, 1, 0));
  for (int64_t n : {2049, 40000, 131072}) k.parity_shapes.push_back(s(n, 1, 1));
  k.parity_shapes.push_back(s(2047, 4, 0));
  k.parity_shapes.push_back(s(40000, 2, 1));
  // bench runs the "random" data; ties=1 benches the "ties" data instead (the threshold value tied: heap replay path)
  k.bench_shapes = {s(4096, 1, 0), s(16384, 1, 0), s(40000, 1, 0), s(65536, 1, 0), s(131072, 1, 0), s(262144, 1, 0), s(131072, 1, 1)};
  for (int64_t n : {40000, 131072}) {
    Params t = s(n, 1, 0);
    t.set("ties", 1);
    k.bench_shapes.push_back(t);
  }
  k.kinds = {"random", "ties", "ascending", "equal", "decoy", "hidden"};

  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n"), ncols = c.shape.u32("ncols"), mode = c.shape.u32("mode");
    const std::string kind = c.shape.get("ties", 0) ? std::string("ties") : c.kind;
    const uint32_t rows = n + ncols - 1, stride = (rows + 63) / 64 * 64;
    auto sc = std::make_shared<std::vector<float>>(static_cast<size_t>(ncols) * stride, 0.0f);
    Rng r(hash_str(kind) ^ 0x7e1 ^ (static_cast<uint64_t>(rows) << 20));
    for (uint32_t cc = 0; cc < ncols; ++cc)
      for (uint32_t i = 0; i < rows; ++i) {
        float& x = (*sc)[static_cast<size_t>(cc) * stride + i];
        if (kind == "random") x = static_cast<float>(r.normal());
        else if (kind == "ties") {
          const uint32_t b = r.below(16);
          x = b < 8 ? (b & 1 ? -0.0f : 0.0f) : b < 12 ? 1.5f : b < 14 ? -2.0f : b == 14 ? 7.0f : static_cast<float>(r.normal());
        } else if (kind == "ascending") x = static_cast<float>(i) * 0.25f - 1000.0f;
        else if (kind == "decoy") x = (i % 128u == 0u) ? 100.0f + static_cast<float>(i) * 1e-3f : static_cast<float>(r.normal());
        else if (kind == "hidden") x = static_cast<float>(r.normal()) - ((i % 32u == 0u) ? 100.0f : 0.0f);
        else x = (i & 1) ? -0.0f : 0.0f;
      }
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("score", Role::Input, sc->size() * 4, bytes_of(*sc));
    add("out", Role::Output, static_cast<size_t>(ncols) * kTopK * 4, {});
    add("info", Role::Output, static_cast<size_t>(ncols) * 16, {});
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PC pc{};
      pc.score = a[B_SCORE]; pc.out = a[B_OUT]; pc.info = a[B_INFO];
      pc.pos0 = n - 1;
      pc.score_stride = stride;
      pc.out_stride = kTopK;
      pc.mode = mode;
      return std::vector<Launch>{Launch::make(pc, 1, ncols)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<uint32_t> o(static_cast<size_t>(ncols) * kTopK), info(static_cast<size_t>(ncols) * 4, 0);
      for (uint32_t cc = 0; cc < ncols; ++cc) {
        const uint32_t nc = n + cc;
        uint32_t* oc = &o[static_cast<size_t>(cc) * kTopK];
        if (nc <= kTopK) {
          for (uint32_t i = 0; i < kTopK; ++i) oc[i] = i < nc ? i : 0xffffffffu;
          continue;
        }
        const float* x = &(*sc)[static_cast<size_t>(cc) * stride];
        std::vector<int32_t> idx(kTopK);
        rue::ref::nc::top_k(x, static_cast<int>(nc), static_cast<int>(kTopK), idx.data());
        if (mode == 0) std::sort(idx.begin(), idx.end());
        for (uint32_t i = 0; i < kTopK; ++i) oc[i] = static_cast<uint32_t>(idx[i]);
        // threshold key, #above, #equal, path
        std::vector<uint32_t> keys(nc);
        for (uint32_t i = 0; i < nc; ++i) keys[i] = sel_key(x[i]);
        std::vector<uint32_t> ks = keys;
        std::nth_element(ks.begin(), ks.begin() + (kTopK - 1), ks.end(), std::greater<uint32_t>());
        const uint32_t T = ks[kTopK - 1];
        uint32_t G = 0, E = 0;
        for (uint32_t kk : keys) { G += kk > T; E += kk == T; }
        uint32_t* ic = &info[static_cast<size_t>(cc) * 4];
        ic[0] = T; ic[1] = G; ic[2] = E; ic[3] = (mode != 0 || E != kTopK - G) ? 2u : 1u;
      }
      out.expected[B_OUT] = bytes_u32(o);
      out.expected[B_INFO] = bytes_u32(info);
    };
    p.checks = {Check{B_OUT, Elem::U32, 0.0, 0.0}, Check{B_INFO, Elem::U32, 0.0, 0.0}};
    p.weight_bytes = static_cast<uint64_t>(rows) * 4 * ncols;
    p.note = strf("n %u, %u column(s), %s", n, ncols, mode ? "ggml order" : "ascending set");
    return p;
  };
}
