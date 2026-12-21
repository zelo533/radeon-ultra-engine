// Shared test data and CPU references of the Mistral 5 Nano attention kernel definitions (nc_attn_part, nc_attn_merge).
// Header only, not a kernel. The references are nc::mqa_chunk / nc::mqa_head / nc::top_k / nc::top_k_mask (src/ref/nc_ops),
// the functions the CPU reference forward pass uses, so kernel parity and reference parity cannot drift.
//
// A shape: n = cells of column 0 (its position + 1), ncols columns (column c sees n + c cells), nch chunks, mode (0 dense,
// 1 sparse with ggml's cell-index chunks, 2 sparse with equal counts), pad (1: the cache size n_kv is rounded up to 256 as
// llama.cpp pads it; the chunk length follows n_kv, the extra cells are masked).
#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "kernels/defs/attn_common.hpp"
#include "kernels/kernel.hpp"
#include "ref/nc_ops.hpp"

namespace rue::kernels::ncattn {

using namespace rue::kernels::seq;

constexpr uint32_t kDim = 256, kHeads = 16, kTopK = 2048, kNcPartStride = 260;
constexpr float kScale = 0.0625f;   // 1 / sqrt(256)

struct Data {
  uint32_t n = 0, ncols = 1, nch = 1, mode = 0, n_kv = 0, len = 0;
  std::vector<float> q;                    // [ncols][16][256]
  std::vector<uint16_t> k, v;              // [rows][256] f16 bits, rows = n + ncols - 1
  std::vector<uint32_t> sel;               // [ncols][2048] ascending (modes 1, 2)
  uint32_t ncell(uint32_t c) const { return n + c; }
};

inline uint16_t h16(float x) { return f32_to_f16(x); }

// N(0, 1) samples for the bulk of the cache data (tens of millions of values): 65,536 true normals drawn once, then picked
// by 16 random bits each (4 per u64), about 20 x faster than Rng::normal; the values end up as f16 anyway.
struct FastNormal {
  std::vector<float> tab;
  uint64_t bits = 0;
  int left = 0;
  explicit FastNormal(Rng& r) : tab(65536) {
    for (auto& x : tab) x = static_cast<float>(r.normal());
  }
  float operator()(Rng& r) {
    if (left == 0) {
      bits = r.u64();
      left = 4;
    }
    const float x = tab[bits & 0xffffu];
    bits >>= 16;
    --left;
    return x;
  }
};

// Data of a shape. Kinds: "random" (N(0,1) q, K, V); "adversarial" (scores spread over hundreds: exp underflows to denormals
// and to 0, head 0's scores rise along the cache so its max moves at nearly every cell, V with exact zeros, -0 and values
// near the f16 limit).
inline Data make_data(const Params& shape, const std::string& kind) {
  Data d;
  d.n = static_cast<uint32_t>(shape.get("n"));
  d.ncols = static_cast<uint32_t>(shape.get("ncols", 1));
  d.nch = static_cast<uint32_t>(shape.get("nch", 1));
  d.mode = static_cast<uint32_t>(shape.get("mode", 0));
  const uint32_t rows = d.n + d.ncols - 1;
  d.n_kv = shape.get("pad", 0) ? (rows + 255) / 256 * 256 : rows;
  const bool adv = kind == "adversarial";
  const uint64_t seed = hash_str(kind) ^ 0x6e63ull ^ (static_cast<uint64_t>(rows) << 20);
  Rng r(seed);
  d.q.resize(static_cast<size_t>(d.ncols) * kHeads * kDim);
  for (auto& x : d.q) x = static_cast<float>(r.normal() * (adv ? 24.0 : 1.0));
  d.k.resize(static_cast<size_t>(rows) * kDim);
  d.v.resize(d.k.size());
  FastNormal fn(r);
  for (uint32_t i = 0; i < rows; ++i) {
    const float ramp = adv ? 6.0f * static_cast<float>(i % 1999) / 1999.0f : 0.0f;
    for (uint32_t e = 0; e < kDim; ++e) {
      float kv = fn(r);
      if (adv) kv += d.q[e] > 0 ? ramp : -ramp;   // head 0 of column 0: rising scores
      d.k[static_cast<size_t>(i) * kDim + e] = h16(kv);
      float vv = fn(r);
      if (adv) {
        const uint32_t sel = r.below(16);
        vv = sel == 0 ? 0.0f : sel == 1 ? -0.0f : sel == 2 ? (r.below(2) ? 65504.0f : -65504.0f) : std::clamp(vv * 1000.0f, -60000.0f, 60000.0f);
      }
      d.v[static_cast<size_t>(i) * kDim + e] = h16(vv);
    }
  }
  if (d.mode != 0) {
    d.sel.assign(static_cast<size_t>(d.ncols) * kTopK, 0);
    for (uint32_t c = 0; c < d.ncols; ++c) {
      const uint32_t nc = d.ncell(c);
      std::vector<float> sc(nc);
      Rng rs(mix(seed, 0x5e1 + c));
      // random scores; adversarial: the selection clusters at the start and the end of the cache
      for (uint32_t i = 0; i < nc; ++i) {
        sc[i] = static_cast<float>(rs.normal());
        if (adv && (i < 700 || i + 1200 >= nc)) sc[i] += 10.0f;
      }
      std::vector<int32_t> idx(kTopK);
      rue::ref::nc::top_k(sc.data(), static_cast<int>(nc), static_cast<int>(kTopK), idx.data());
      std::sort(idx.begin(), idx.end());
      for (uint32_t j = 0; j < kTopK; ++j) d.sel[static_cast<size_t>(c) * kTopK + j] = static_cast<uint32_t>(idx[j]);
    }
  }
  // chunk length: dense and mode 1 cut the (padded) cache into nch ranges like ggml; mode 2 cuts the 2048 selected cells
  d.len = d.mode == 2 ? (kTopK + d.nch - 1) / d.nch : (d.n_kv + d.nch - 1) / d.nch;
  return d;
}

// The mask of column c over n_kv cells: 0 for the cells it may see, -inf for the rest (sparse: the top-k mask on top).
inline std::vector<float> column_mask(const Data& d, uint32_t c) {
  std::vector<float> m(d.n_kv, -INFINITY);
  const uint32_t nc = d.ncell(c);
  for (uint32_t i = 0; i < nc; ++i) m[i] = 0.0f;
  if (d.mode == 1) {
    std::vector<float> mm(d.n_kv);
    std::vector<int32_t> picks(kTopK);
    for (uint32_t j = 0; j < kTopK; ++j) picks[j] = static_cast<int32_t>(d.sel[static_cast<size_t>(c) * kTopK + j]);
    rue::ref::nc::top_k_mask(m.data(), static_cast<int>(d.n_kv), picks.data(), static_cast<int>(kTopK), mm.data());
    m.swap(mm);
  }
  return m;
}

// Mode 2: the selected rows of column c gathered into contiguous K and V rows.
inline void gather(const Data& d, uint32_t c, std::vector<uint16_t>& kg, std::vector<uint16_t>& vg) {
  kg.resize(static_cast<size_t>(kTopK) * kDim);
  vg.resize(kg.size());
  for (uint32_t j = 0; j < kTopK; ++j) {
    const uint32_t cell = d.sel[static_cast<size_t>(c) * kTopK + j];
    std::memcpy(&kg[static_cast<size_t>(j) * kDim], &d.k[static_cast<size_t>(cell) * kDim], kDim * 2);
    std::memcpy(&vg[static_cast<size_t>(j) * kDim], &d.v[static_cast<size_t>(cell) * kDim], kDim * 2);
  }
}

// f(i) for i in [0, n) on up to 8 threads (the CPU references of the long shapes take seconds; every f(i) writes its own outputs)
template <class F>
inline void par_for(uint32_t n, F&& f) {
  const uint32_t nt = std::min<uint32_t>({n, 8u, std::max(1u, std::thread::hardware_concurrency())});
  if (nt <= 1) {
    for (uint32_t i = 0; i < n; ++i) f(i);
    return;
  }
  std::atomic<uint32_t> next{0};
  std::vector<std::thread> ts;
  for (uint32_t t = 0; t < nt; ++t)
    ts.emplace_back([&] {
      for (uint32_t i; (i = next.fetch_add(1)) < n;) f(i);
    });
  for (auto& t : ts) t.join();
}

// The partials the GPU partial kernel must produce: part[c][ch][h][260] = vkq[256], M, S, 0, 0 (nc::mqa_chunk per chunk).
inline std::vector<float> partials(const Data& d) {
  std::vector<float> part(static_cast<size_t>(d.ncols) * d.nch * kHeads * kNcPartStride, 0.0f);
  for (uint32_t c = 0; c < d.ncols; ++c) {
    std::vector<uint16_t> kg, vg;
    std::vector<float> mask;
    const uint16_t* kp = d.k.data();
    const uint16_t* vp = d.v.data();
    const float* mp = nullptr;
    int limit;
    if (d.mode == 2) {
      gather(d, c, kg, vg);
      kp = kg.data();
      vp = vg.data();
      limit = static_cast<int>(kTopK);
    } else {
      mask = column_mask(d, c);
      mp = mask.data();
      limit = static_cast<int>(d.n_kv);
    }
    par_for(d.nch * kHeads, [&](uint32_t job) {
      const uint32_t ch = job / kHeads, h = job % kHeads;
      const int c0 = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(ch) * d.len, static_cast<uint64_t>(limit)));
      const int c1 = static_cast<int>(std::min<uint64_t>(static_cast<uint64_t>(c0) + d.len, static_cast<uint64_t>(limit)));
      float* o = &part[((static_cast<size_t>(c) * d.nch + ch) * kHeads + h) * kNcPartStride];
      float M, S;
      rue::ref::nc::mqa_chunk(&d.q[(static_cast<size_t>(c) * kHeads + h) * kDim], kp, vp, kDim, kDim, mp, c0, c1, kScale, M, S, o);
      o[256] = M;
      o[257] = S;
    });
  }
  return part;
}

// The attention output [ncols][4096] by nc::mqa_head with n_chunks = nch (the split-KV path; nch = 1: the single-chunk path).
inline std::vector<float> outputs(const Data& d) {
  std::vector<float> out(static_cast<size_t>(d.ncols) * kHeads * kDim);
  for (uint32_t c = 0; c < d.ncols; ++c) {
    std::vector<uint16_t> kg, vg;
    std::vector<float> mask;
    if (d.mode == 2) gather(d, c, kg, vg);
    else mask = column_mask(d, c);
    par_for(kHeads, [&](uint32_t h) {
      const float* q = &d.q[(static_cast<size_t>(c) * kHeads + h) * kDim];
      float* o = &out[(static_cast<size_t>(c) * kHeads + h) * kDim];
      if (d.mode == 2)
        rue::ref::nc::mqa_head(q, kg.data(), vg.data(), kDim, kDim, nullptr, static_cast<int>(kTopK), kScale, o, static_cast<int>(d.nch));
      else
        rue::ref::nc::mqa_head(q, d.k.data(), d.v.data(), kDim, kDim, mask.data(), static_cast<int>(d.n_kv), kScale, o, static_cast<int>(d.nch));
    });
  }
  return out;
}

inline std::vector<uint8_t> bytes_u16(const std::vector<uint16_t>& v) {
  std::vector<uint8_t> b(v.size() * 2);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}
inline std::vector<uint8_t> bytes_u32(const std::vector<uint32_t>& v) {
  std::vector<uint8_t> b(v.size() * 4);
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

// number of 32-bit words that differ (bit patterns), and the first one
inline size_t bit_diffs(const uint8_t* a, const uint8_t* b, size_t bytes, size_t* first) {
  size_t nd = 0;
  for (size_t i = 0; i + 4 <= bytes; i += 4)
    if (std::memcmp(a + i, b + i, 4) != 0) {
      if (nd == 0 && first) *first = i / 4;
      ++nd;
    }
  return nd;
}

// The shapes the task asks for (n_kv 1, 100, 2048, 2049, 40,000 and 131,072; dense and sparse) plus awkward chunkings.
inline std::vector<Params> parity_shapes() {
  auto s = [](int64_t n, int64_t nch, int64_t mode, int64_t pad, int64_t ncols = 1) {
    return Params{{"n", n}, {"ncols", ncols}, {"nch", nch}, {"mode", mode}, {"pad", pad}};
  };
  return {s(1, 1, 0, 0),      s(1, 4, 0, 1),      s(100, 1, 0, 0),     s(100, 7, 0, 0),    s(100, 3, 0, 1, 2),
          s(2048, 1, 0, 0),   s(2048, 32, 0, 0),  s(2049, 33, 0, 1),   s(40000, 64, 0, 1), s(131072, 64, 0, 0),
          s(2049, 8, 1, 1),   s(2049, 32, 2, 0),  s(40000, 32, 1, 1),  s(40000, 32, 2, 1), s(40000, 5, 2, 0, 2),
          s(131072, 64, 1, 0), s(131072, 32, 2, 0)};
}

}  // namespace rue::kernels::ncattn
