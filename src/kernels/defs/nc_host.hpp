// nc_host.hpp: host twins of the Mistral 5 Nano MoE kernels (glsl/nc_router.comp, nc_moe_up.comp, nc_moe_down.comp,
// glsl/include/nc_math.glsl, nc_mxfp4.glsl). Header only, no Vulkan: the defs (defs/nc_*.cpp) use it as the bit-exact
// reference, and the engine's host expert workers can use the same functions to produce per-slot partials that are
// identical to what the card computes (research/m5n/DESIGN.md 3.3).
//
// FLOAT RULES (both sides): every rounding step is an IEEE single operation (std::fma on the host, fma() on the card, which
// ACO keeps fused); divisions are Newton-Markstein on the card and IEEE `/` here (correctly rounded for the operand ranges
// used, checked by the parity tests); the card flushes denormal results, so the host flushes them too (ftz()). Inputs are
// assumed finite unless a function says otherwise.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gguf/gguf.hpp"
#include "quant/quant.hpp"

namespace rue::kernels::nc {

constexpr uint32_t kMiss = 0xFFFFFFFFu;   // slot table / mail: expert not in the VRAM slot pool
constexpr int kExperts = 512, kUsed = 10, kLatent = 768, kHidden = 4096;
constexpr float kRouteScale = 3.16f;
constexpr float kSumFloor = 6.103515625e-5f;   // ggml_clamp(sum, 6.1035e-5, inf) when norm_eps == 0
constexpr uint32_t kTileBlocks = 32;          // a card tile = 32 consecutive 32-weight blocks (LTL convention)
constexpr uint32_t kMxTileBytes = 544;        // MXFP4 card tile: 32 x 16 B nibbles, then 32 scale bytes

inline float bits_f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
inline uint32_t f_bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
inline float ftz(float x) { return (std::fabs(x) < 1.17549435e-38f) ? std::copysign(0.0f, x) : x; }

// ---- scalar math of include/nc_math.glsl ---------------------------------------------------------------------------------
// exp(t): Cody-Waite reduction by ln 2 and a degree-7 Taylor polynomial (|error| < 1 ulp + 0.06 ulp of the series);
// t is clamped to [-110, 100] (results: 0 after flushing / +inf).
inline float nc_exp(float t) {
  t = std::min(std::max(t, -110.0f), 100.0f);
  const float k = std::nearbyint(t * 1.44269502f);   // round half even (default rounding mode)
  float r = std::fma(-k, 0.693145751953125f, t);      // ln2 high part (exact product)
  r = std::fma(-k, 1.42860677e-06f, r);               // ln2 low part
  float p = 1.98412701e-04f;
  p = std::fma(p, r, 1.38888892e-03f);
  p = std::fma(p, r, 8.33333377e-03f);
  p = std::fma(p, r, 4.16666679e-02f);
  p = std::fma(p, r, 1.66666672e-01f);
  p = std::fma(p, r, 0.5f);
  p = std::fma(p, r, 1.0f);
  p = std::fma(p, r, 1.0f);
  return ftz(std::ldexp(p, static_cast<int>(k)));
}
// nc_rcp (Markstein, b in [1, 2^126]) and nc_div_exact (long division) of nc_math.glsl: the IEEE quotient, denormals flushed.
inline float nc_rcp(float b) { return ftz(1.0f / b); }
inline float nc_div_exact(float a, float b) { return ftz(a / b); }
// sigmoid(x) = 1 / (1 + exp(-x)); 0 when 1 + exp(-x) > 2^126 (x < -87.3: the true value is below the normal range).
inline float nc_sigmoid(float x) {
  const float d = 1.0f + nc_exp(-x);
  return d > 8.50705917e+37f ? 0.0f : nc_rcp(d);
}
// tanh(u) for u > 0: odd Taylor series to u^17 below 0.55, 1 - 2 / (exp(2u) + 1) up to 9, 1 above.
inline float nc_tanh_pos(float u) {
  if (u > 9.0f) return 1.0f;
  if (u >= 0.55f) {
    const float d = nc_exp(u + u) + 1.0f;
    return 1.0f - 2.0f * nc_rcp(d);
  }
  const float z = u * u;
  float p = 5.90027426e-04f;
  p = std::fma(p, z, -1.45583437e-03f);
  p = std::fma(p, z, 3.59212793e-03f);
  p = std::fma(p, z, -8.86323582e-03f);
  p = std::fma(p, z, 2.18694881e-02f);
  p = std::fma(p, z, -5.39682545e-02f);
  p = std::fma(p, z, 1.33333340e-01f);
  p = std::fma(p, z, -3.33333343e-01f);
  const float w = z * p;
  return std::fma(u, w, u);
}
// relu(16 tanh(x / 16))^2 (nc_ops::relu2_clamp with limit 16); 0 for x <= 0 and NaN.
inline float nc_relu2(float x) {
  if (!(x > 0.0f)) return 0.0f;
  const float u = ftz(x * 0.0625f);
  if (u == 0.0f) return 0.0f;
  const float t = nc_tanh_pos(u) * 16.0f;
  return ftz(t * t);
}

// ---- libstdc++ std::sort emulation (top-k prefix), the twin of nc_router.comp's tie path ----------------------------------
// ggml_argsort DESC = std::sort(idx, idx + n, data[a] > data[b]) (GCC libstdc++: introsort, threshold 16, depth 2*lg(n),
// median of three, unguarded partition, heap sort fallback, final insertion sort). Only ranges that start before k are
// processed (a range that starts at k or later cannot change positions 0..k-1), and the final insertion sort runs over
// [0, min(n, k + 16)): after the introsort every segment of at most 16 elements is >= every later one, so elements never move
// across segment boundaries. Writes the first k indices.
struct SortEmu {
  const float* x;
  std::vector<int32_t> a;
  bool cmp(int32_t i, int32_t j) const { return x[i] > x[j]; }
  void adjust_heap(int first, int hole, int len, int32_t value) {
    const int top = hole;
    int second = hole;
    while (second < (len - 1) / 2) {
      second = 2 * (second + 1);
      if (cmp(a[first + second], a[first + second - 1])) second--;
      a[first + hole] = a[first + second];
      hole = second;
    }
    if ((len & 1) == 0 && second == (len - 2) / 2) {
      second = 2 * (second + 1);
      a[first + hole] = a[first + second - 1];
      hole = second - 1;
    }
    int parent = (hole - 1) / 2;
    while (hole > top && cmp(a[first + parent], value)) {
      a[first + hole] = a[first + parent];
      hole = parent;
      parent = (hole - 1) / 2;
    }
    a[first + hole] = value;
  }
  void heap_sort(int first, int last) {   // __partial_sort(first, last, last)
    const int len = last - first;
    if (len >= 2)
      for (int parent = (len - 2) / 2; parent >= 0; --parent) adjust_heap(first, parent, len, a[first + parent]);
    for (int l = last; l - first > 1;) {
      --l;
      const int32_t v = a[l];
      a[l] = a[first];
      adjust_heap(first, 0, l - first, v);
    }
  }
  int partition_pivot(int first, int last) {
    const int mid = first + (last - first) / 2;
    const int A = first + 1, B = mid, C = last - 1;
    int pick;
    if (cmp(a[A], a[B])) pick = cmp(a[B], a[C]) ? B : (cmp(a[A], a[C]) ? C : A);
    else pick = cmp(a[A], a[C]) ? A : (cmp(a[B], a[C]) ? C : B);
    std::swap(a[first], a[pick]);
    int lo = first + 1, hi = last;
    const int32_t pv = a[first];
    while (true) {
      while (lo < last && cmp(a[lo], pv)) ++lo;
      --hi;
      while (hi > first && cmp(pv, a[hi])) --hi;
      if (!(lo < hi)) return lo;
      std::swap(a[lo], a[hi]);
      ++lo;
    }
  }
  void run(const float* data, int n, int k, int32_t* out) {
    x = data;
    a.resize(n);
    for (int i = 0; i < n; ++i) a[i] = i;
    int lg = 0;
    while ((2 << lg) <= n) ++lg;
    int st_f[64], st_l[64], st_d[64], sp = 0;
    st_f[0] = 0; st_l[0] = n; st_d[0] = 2 * lg; sp = 1;
    while (sp > 0) {
      --sp;
      int first = st_f[sp], last = st_l[sp], depth = st_d[sp];
      while (last - first > 16 && first < k) {
        if (depth == 0) { heap_sort(first, last); break; }
        --depth;
        const int cut = partition_pivot(first, last);
        if (cut < k && sp < 64) { st_f[sp] = cut; st_l[sp] = last; st_d[sp] = depth; ++sp; }
        last = cut;
      }
    }
    const int m = std::min(n, k + 16);
    for (int i = 1; i < m; ++i) {
      const int32_t v = a[i];
      int j = i;
      while (j > 0 && cmp(v, a[j - 1])) { a[j] = a[j - 1]; --j; }
      a[j] = v;
    }
    for (int i = 0; i < k && i < n; ++i) out[i] = a[i];
  }
};

// ---- router (nc_router.comp) ---------------------------------------------------------------------------------------------
// logit of one row: lane l of a wave takes the 8-weight units l, l + 32, ... (fma per weight in order), then the xor
// butterfly 16..1. ty: 0 BF16, 1 F32 (row in file layout).
inline float router_logit(int ty, const uint8_t* row, uint32_t K, const float* x) {
  float v[32], w[32];
  for (uint32_t l = 0; l < 32; ++l) {
    v[l] = 0.0f;
    for (uint32_t u = l; u < K / 8; u += 32)
      for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t k = 8 * u + i;
        float wt;
        if (ty == 0) { uint16_t h; std::memcpy(&h, row + 2 * k, 2); wt = bits_f(static_cast<uint32_t>(h) << 16); }
        else std::memcpy(&wt, row + 4 * k, 4);
        v[l] = std::fma(wt, x[k], v[l]);
      }
  }
  for (uint32_t o = 16; o > 0; o >>= 1) {
    for (uint32_t l = 0; l < 32; ++l) w[l] = v[l] + v[l ^ o];
    std::memcpy(v, w, sizeof v);
  }
  return v[0];
}

struct RouteOut {
  std::vector<float> p, s;   // probabilities and selection scores, [rows]
  int32_t ids[kUsed];
  float w[kUsed];
  bool tie = false;          // the top 11 scores are not strictly decreasing (or NaN): the card takes its sort path
};
// The last workgroup of nc_router: sigmoid, bias in score space, std::sort's top 10, weights normalised and scaled.
inline RouteOut route_card(const float* logits, const float* bias, int rows, float scale) {
  RouteOut o;
  o.p.resize(rows);
  o.s.resize(rows);
  for (int i = 0; i < rows; ++i) {
    o.p[i] = nc_sigmoid(logits[i]);
    o.s[i] = ftz(o.p[i] + bias[i]);
  }
  SortEmu se;
  se.run(o.s.data(), rows, kUsed, o.ids);
  std::vector<float> top(o.s);
  std::vector<int32_t> ord(rows);
  for (int i = 0; i < rows; ++i) ord[i] = i;
  std::partial_sort(ord.begin(), ord.begin() + std::min(rows, kUsed + 1), ord.end(), [&](int a, int b) { return top[a] > top[b]; });
  for (int i = 0; i < rows; ++i) o.tie = o.tie || std::isnan(o.s[i]);
  for (int j = 0; j < kUsed && j + 1 < rows; ++j) o.tie = o.tie || !(top[ord[j]] > top[ord[j + 1]]);
  float sum = 0.0f;
  for (int j = 0; j < kUsed; ++j) sum = (j == 0) ? o.p[o.ids[0]] : sum + o.p[o.ids[j]];
  sum = std::max(sum, kSumFloor);
  for (int j = 0; j < kUsed; ++j) o.w[j] = ftz(nc_div_exact(o.p[o.ids[j]], sum) * scale);
  return o;
}

// ---- expert weights -------------------------------------------------------------------------------------------------------
// Weight types of the expert kernels (shader variant t): 0 MXFP4, 1 IQ3_S, 2 IQ2_S, 3 IQ2_XXS.
inline gguf::Type nc_type(int t) {
  return t == 0 ? gguf::Type::MXFP4 : t == 1 ? gguf::Type::IQ3_S : t == 2 ? gguf::Type::IQ2_S : gguf::Type::IQ2_XXS;
}
inline uint32_t nc_tile_bytes(int t) { return t == 0 ? kMxTileBytes : t == 1 ? 440u : t == 2 ? 328u : 264u; }
inline uint32_t nc_gguf_block_bytes(int t) { return t == 0 ? 17u : t == 1 ? 110u : t == 2 ? 82u : 66u; }   // per 32 / 256 weights
inline uint32_t nc_gguf_block_elems(int t) { return t == 0 ? 32u : 256u; }

// MXFP4 GGUF blocks (n_blocks % 32 == 0) -> MX tiles (include/nc_mxfp4.glsl). Same size, a permutation of the bytes.
inline std::vector<uint8_t> mx_to_card(const uint8_t* gguf, size_t n_blocks) {
  std::vector<uint8_t> out(n_blocks * 17);
  for (size_t b = 0; b < n_blocks; ++b) {
    uint8_t* tile = out.data() + (b / 32) * kMxTileBytes;
    const uint8_t* blk = gguf + b * 17;
    tile[512 + b % 32] = blk[0];
    std::memcpy(tile + 16 * (b % 32), blk + 1, 16);
  }
  return out;
}

// The integers of a tensor per 32-weight block, as the card's decoders see them: weight w[32 b + i] (MXFP4: the doubled E2M1
// value; IQ: grid value * sign * integer sub-block scale), and the block's float scale: MXFP4 the exponent e (scale =
// ldexp(act_d, e - 128)), IQ the float dscale (half d times 1, 1/8, 1/8; scale = dscale * act_d).
struct BlockInts {
  int t = 0;
  std::vector<int16_t> w;
  std::vector<float> ds;
  std::vector<uint8_t> e;
  size_t n_blocks() const { return t == 0 ? e.size() : ds.size(); }
  float f(size_t b, float act_d) const { return t == 0 ? ftz(std::ldexp(act_d, static_cast<int>(e[b]) - 128)) : ftz(ds[b] * act_d); }
};
inline BlockInts block_ints(int t, const uint8_t* gguf, size_t n_weights) {
  static constexpr int8_t kv[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
  BlockInts bi;
  bi.t = t;
  const size_t nb = n_weights / 32;
  bi.w.resize(n_weights);
  if (t == 0) {
    bi.e.resize(nb);
    for (size_t b = 0; b < nb; ++b) {
      const uint8_t* blk = gguf + b * 17;
      bi.e[b] = blk[0];
      for (int j = 0; j < 16; ++j) {
        bi.w[32 * b + j] = kv[blk[1 + j] & 15];
        bi.w[32 * b + j + 16] = kv[blk[1 + j] >> 4];
      }
    }
    return bi;
  }
  bi.ds.resize(nb);
  const uint32_t bb = nc_gguf_block_bytes(t);
  const double factor = t == 1 ? 1.0 : 0.125;
  std::vector<float> y(256);
  for (size_t sb = 0; sb < n_weights / 256; ++sb) {
    const uint8_t* blk = gguf + sb * bb;
    uint16_t h;
    std::memcpy(&h, blk, 2);
    const double ds = static_cast<double>(quant::f16_to_f32(h)) * factor;
    quant::dequantize(nc_type(t), blk, y.data(), 256);
    for (int i = 0; i < 256; ++i) bi.w[256 * sb + i] = static_cast<int16_t>(ds != 0.0 ? std::llround(static_cast<double>(y[i]) / ds) : 0);
    for (int k = 0; k < 8; ++k) bi.ds[8 * sb + k] = static_cast<float>(ds);
  }
  return bi;
}
inline int32_t block_isum(const BlockInts& bi, size_t b, const int8_t* q) {
  int32_t s = 0;
  for (int i = 0; i < 32; ++i) s += static_cast<int32_t>(bi.w[32 * b + i]) * q[i];
  return s;
}

// nc_moe_up of one expert: pre-act32 hidden values h[4096] = nc_relu2(row sums), U = the up tensor's ints ([4096][768]),
// the latent act32 (q [768], d [24]). Quantise h with ref::a32::quantize (the card's act32 producer) to get hid.
inline void up_rows_card(const BlockInts& U, const int8_t* aq, const float* ad, float* h) {
  constexpr uint32_t NB = kLatent / 32;
  for (uint32_t r = 0; r < kHidden; ++r) {
    float acc = 0.0f;
    for (uint32_t kb = 0; kb < NB; ++kb) {
      const size_t b = static_cast<size_t>(r) * NB + kb;
      acc = std::fma(static_cast<float>(block_isum(U, b, aq + 32 * kb)), U.f(b, ad[kb]), acc);
    }
    h[r] = nc_relu2(acc);
  }
}
// nc_moe_down of one expert and row: y = D[row] . hid (D = [768][4096] ints, hid act32 q [4096], d [128]).
inline float down_row_card(const BlockInts& D, uint32_t row, const int8_t* hq, const float* hd) {
  float v[32], w[32];
  for (uint32_t l = 0; l < 32; ++l) {
    v[l] = 0.0f;
    for (uint32_t t = 0; t < 4; ++t) {
      const uint32_t kb = 32 * t + l;
      const size_t b = static_cast<size_t>(row) * (kHidden / 32) + kb;
      v[l] = std::fma(static_cast<float>(block_isum(D, b, hq + 32 * kb)), D.f(b, hd[kb]), v[l]);
    }
  }
  for (uint32_t o = 16; o > 0; o >>= 1) {
    for (uint32_t l = 0; l < 32; ++l) w[l] = v[l] + v[l ^ o];
    std::memcpy(v, w, sizeof v);
  }
  return v[0];
}
// the weighted sum in slot order: out = fma(y_j, w_j, out), j = 0..n-1, out from 0
inline float down_sum(const float* y, const float* w, int n, size_t stride) {
  float out = 0.0f;
  for (int j = 0; j < n; ++j) out = std::fma(y[static_cast<size_t>(j) * stride], w[j], out);
  return out;
}

}  // namespace rue::kernels::nc
