// Shared helpers of the sequence-mixing kernel definitions (gdn_*, attn_*, idx_*). Header only, not a kernel.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "kernels/kernel.hpp"
#include "kernels/support/fixtures.hpp"
#include "kernels/support/kv_q8.hpp"

namespace rue::kernels::seq {

inline uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

inline uint64_t mix(uint64_t a, uint64_t b) {
  uint64_t x = a ^ (b + 0x9E3779B97F4A7C15ull + (a << 6) + (a >> 2));
  x ^= x >> 31;
  x *= 0xD6E8FEB86659FD93ull;
  x ^= x >> 29;
  return x;
}

inline uint64_t hash_str(const std::string& s) { return fnv(s.data(), s.size()); }

inline float f16r(float x) { return f16_to_f32(f32_to_f16(x)); }

// Process-wide record of output hashes: the same logical row (same key) must produce the same words in every variant of the
// same process run (row-exactness across COLS, workgroup shapes, lanes per row ...). Returns "" when consistent.
inline std::string xcheck(const std::string& key, uint64_t h) {
  static std::map<std::string, std::pair<uint64_t, std::string>> seen;
  return seen.emplace(key, std::make_pair(h, std::string())).second || seen[key].first == h
             ? std::string()
             : strf("row-exactness: output words of '%s' differ from an earlier variant of this process", key.c_str());
}

template <class T>
inline void put(std::vector<uint8_t>& v, size_t byte_off, const T* src, size_t n) {
  if (v.size() < byte_off + n * sizeof(T)) v.resize(byte_off + n * sizeof(T));
  std::memcpy(v.data() + byte_off, src, n * sizeof(T));
}

inline std::vector<uint8_t> bytes_of(const std::vector<float>& f) {
  std::vector<uint8_t> b(f.size() * 4);
  std::memcpy(b.data(), f.data(), b.size());
  return b;
}
inline std::vector<float> floats_of(const std::vector<uint8_t>& b, size_t byte_off = 0, size_t n = SIZE_MAX) {
  if (n == SIZE_MAX) n = (b.size() - byte_off) / 4;
  std::vector<float> f(n);
  std::memcpy(f.data(), b.data() + byte_off, n * 4);
  return f;
}

inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }
inline double silu_d(double x) { return x / (1.0 + std::exp(-x)); }

// Environment helpers: real-data cases exist only when both are set.
inline bool have_real() { return have_model() && !oracle_root().empty(); }


// ---- attention-side CPU references (double) --------------------------------------------------------------------------------------
constexpr uint32_t kHeadDim = 256, kQHeads = 16, kKvHeads = 2, kChunk = 64, kNChunks = 33, kPartStride = 260, kIdxRing = 37;

// exact RoPE angle of pair i at position p: p * 1e7^(-i/32), long double
inline void rope_angle(uint64_t p, int i, double& c, double& s) {
  const long double f = std::pow(10.0L, -7.0L * static_cast<long double>(i) / 32.0L);
  long double a = static_cast<long double>(p) * f;
  const long double tp = 2.0L * 3.14159265358979323846264338327950288L;
  a -= tp * std::floor(a / tp);
  c = static_cast<double>(std::cos(a));
  s = static_cast<double>(std::sin(a));
}

// NEOX RoPE on the first 64 dims of x (double), position p
inline void rope_apply(std::vector<double>& x, size_t off, uint64_t p) {
  for (int i = 0; i < 32; ++i) {
    double c, s;
    rope_angle(p, i, c, s);
    const double x0 = x[off + i], x1 = x[off + i + 32];
    x[off + i] = x0 * c - x1 * s;
    x[off + i + 32] = x0 * s + x1 * c;
  }
}

// rms(x) * gamma, double: x * (1 / sqrt(mean(x^2) + 1e-6))
inline std::vector<double> rms_gamma(const float* x, const float* gamma, size_t n) {
  double ss = 0;
  for (size_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
  const double sc = 1.0 / std::sqrt(ss / static_cast<double>(n) + 1e-6);
  std::vector<double> y(n);
  for (size_t i = 0; i < n; ++i) y[i] = x[i] * sc * static_cast<double>(gamma[i]);
  return y;
}

// The cells of chunk `ch` of a row, in the kernel's order. Dense: absolute positions 64ch.. (up to p). Sparse: chunk < 32 = blocks
// sel[16ch .. 16ch+15] (4 cells each), chunk 32 = the tail 4*nv .. p.
inline std::vector<uint32_t> chunk_cells(bool sparse, uint32_t p, uint32_t ch, const uint32_t* sel) {
  std::vector<uint32_t> cells;
  if (!sparse) {
    for (uint32_t i = 0; i < kChunk; ++i)
      if (ch * kChunk + i <= p) cells.push_back(ch * kChunk + i);
  } else if (ch < 32) {
    for (uint32_t b = 0; b < 16; ++b)
      for (uint32_t j = 0; j < 4; ++j) cells.push_back(sel[ch * 16 + b] * 4 + j);
  } else {
    const uint32_t nv = (p + 1) / 4;
    for (uint32_t t = 0; t < (p + 1) % 4; ++t) cells.push_back(4 * nv + t);
  }
  return cells;
}

struct Partial {
  bool present = false;
  double m = 0, l = 0;
  std::vector<double> o;      // [256]
  std::vector<double> oabs;   // sum of |p v| per dim, for tolerances
  double sabs = 0;            // max over cells of sum |q k| / 16 (scale of the score rounding error)
};

// value of one cache element: f16 bits or an exact float (the 8-bit cache read by the decode kernel)
inline double cache_val(uint16_t h) { return static_cast<double>(f16_to_f32(h)); }
inline double cache_val(float f) { return static_cast<double>(f); }

// partial of one row (q: 256 floats, rounded to f16 here) and one chunk. kc, vc: the cache [cell][2][256] as f16 bits or as floats.
template <class T>
inline Partial partial_ref(const float* q, const T* kc, const T* vc, uint32_t g, bool sparse, uint32_t p, uint32_t ch, const uint32_t* sel) {
  Partial r;
  const std::vector<uint32_t> cells = chunk_cells(sparse, p, ch, sel);
  if (cells.empty()) return r;
  r.present = true;
  std::vector<double> s(cells.size());
  for (size_t i = 0; i < cells.size(); ++i) {
    double a = 0;
    double aa = 0;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const double t = static_cast<double>(f16r(q[d])) * cache_val(kc[(static_cast<size_t>(cells[i]) * 2 + g) * 256 + d]);
      a += t;
      aa += std::fabs(t);
    }
    s[i] = a / 16.0;
    r.sabs = std::max(r.sabs, aa / 16.0);
  }
  r.m = *std::max_element(s.begin(), s.end());
  r.o.assign(256, 0.0);
  r.oabs.assign(256, 0.0);
  for (size_t i = 0; i < cells.size(); ++i) {
    const double pe = std::exp(s[i] - r.m);
    r.l += pe;
    for (uint32_t d = 0; d < kHeadDim; ++d) {
      const double v = pe * cache_val(vc[(static_cast<size_t>(cells[i]) * 2 + g) * 256 + d]);
      r.o[d] += v;
      r.oabs[d] += std::fabs(v);
    }
  }
  return r;
}

// merged row output (before the gate): chunks in order
inline std::vector<double> merge_ref(const std::vector<Partial>& parts) {
  double M = -1e300;
  for (auto& p : parts) if (p.present) M = std::max(M, p.m);
  double L = 0;
  std::vector<double> o(256, 0.0);
  for (auto& p : parts) {
    if (!p.present) continue;
    const double w = std::exp(p.m - M);
    L += w * p.l;
    for (int d = 0; d < 256; ++d) o[d] += w * p.o[d];
  }
  for (auto& x : o) x /= L;
  return o;
}

// ---- the 8-bit attention cache (kernels/support/kv_q8.hpp): checks shared by the kernel definitions ----------------------------------------------------------
// A (cell, head) of an 8-bit layer array against exact values `want[256]` (double) with a per-value tolerance `tol[256]` (the error of the kernel's f32 chain; may be null): each group's scale
// within an f16 ulp (plus the chain's error) of amax / 127, each value within half a quantisation step of the exact one (plus the chain's error and the f16 rounding of the dequantised value).
inline std::string kv8_check_head(const uint8_t* layer, uint64_t cell, uint32_t head, const double* want, const double* tol, const std::string& what) {
  const int8_t* q = reinterpret_cast<const int8_t*>(layer + kv8::value_offset(cell, head));
  uint16_t s[kv8::kGroups];
  std::memcpy(s, layer + kv8::scale_offset(cell, head), sizeof s);
  for (uint32_t g = 0; g < kv8::kGroups; ++g) {
    double amax = 0, tmax = 0;
    for (uint32_t i = 0; i < 32; ++i) {
      amax = std::max(amax, std::fabs(want[g * 32 + i]));
      tmax = std::max(tmax, tol ? tol[g * 32 + i] : 0.0);
    }
    const double d = f16_to_f32(s[g]);
    if (std::fabs(d - amax / 127.0) > amax / 127.0 * 1.0e-3 + tmax / 127.0 + 4e-8)
      return strf("%s: cell %llu head %u group %u: scale %.9g, expected about %.9g (amax %.9g)", what.c_str(), static_cast<unsigned long long>(cell), head, g, d, amax / 127.0, amax);
    for (uint32_t i = 0; i < 32; ++i) {
      const double deq = static_cast<double>(kv8::dequant_f32(q[g * 32 + i], s[g]));
      const double bound = 0.5 * d * 1.001 + (tol ? tol[g * 32 + i] : 0.0) + std::fabs(deq) * 1.0e-3 + 1e-9;
      if (std::fabs(deq - want[g * 32 + i]) > bound)
        return strf("%s: cell %llu head %u dim %u: stored %d x %.9g = %.9g, exact %.9g (step %.3g, allowed %.3g)", what.c_str(), static_cast<unsigned long long>(cell), head, g * 32 + i, static_cast<int>(q[g * 32 + i]), d,
                    deq, want[g * 32 + i], d, bound);
    }
  }
  return {};
}
// Are the value bytes and the scale bytes of (cell, head) still the poison of the harness (0xCD)? (a cell the dispatch does not own)
inline bool kv8_head_is_poison(const uint8_t* layer, uint64_t cell, uint32_t head) {
  const uint8_t* v = layer + kv8::value_offset(cell, head);
  const uint8_t* sc = layer + kv8::scale_offset(cell, head);
  for (uint32_t i = 0; i < 256; ++i) if (v[i] != 0xCD) return false;
  for (uint32_t i = 0; i < 16; ++i) if (sc[i] != 0xCD) return false;
  return true;
}
// FNV of the raw record of one cell (both heads: values then scales), for the row-exactness hashes
inline uint64_t kv8_cell_hash(const uint8_t* layer, uint64_t cell, uint64_t h = 1469598103934665603ull) {
  for (uint32_t g = 0; g < 2; ++g) h = fnv(layer + kv8::value_offset(cell, g), 256, h);
  for (uint32_t g = 0; g < 2; ++g) h = fnv(layer + kv8::scale_offset(cell, g), 16, h);
  return h;
}

// Compares one stored (cell, head) of an 8-bit layer array with the CPU twin of the quantiser applied to the f32 values `x256`. Returns "" when the stored int8 values and the 8 scales are equal.
inline std::string kv8_check_twin(const uint8_t* layer, uint64_t cell, uint32_t head, const float* x256, const char* what) {
  std::vector<uint8_t> twin(kv8::kBlockBytes, 0);
  kv8::store_cell_head(twin.data(), cell % 4, head, x256);
  const uint8_t* qv = twin.data() + kv8::value_offset(cell % 4, head);
  const uint8_t* qs = twin.data() + kv8::scale_offset(cell % 4, head);
  const uint8_t* gv = layer + kv8::value_offset(cell, head);
  const uint8_t* gs = layer + kv8::scale_offset(cell, head);
  for (uint32_t g = 0; g < kv8::kGroups; ++g) {
    uint16_t a, b;
    std::memcpy(&a, gs + g * 2, 2);
    std::memcpy(&b, qs + g * 2, 2);
    if (a != b) return strf("%s cell %llu head %u group %u: stored scale %04x (%.9g), the CPU twin makes %04x (%.9g)", what, static_cast<unsigned long long>(cell), head, g, a, f16_to_f32(a), b, f16_to_f32(b));
  }
  for (uint32_t i = 0; i < 256; ++i)
    if (gv[i] != qv[i])
      return strf("%s cell %llu head %u dim %u: stored %d, the CPU twin makes %d (input %.9g, scale %.9g)", what, static_cast<unsigned long long>(cell), head, i, static_cast<int>(static_cast<int8_t>(gv[i])), static_cast<int>(static_cast<int8_t>(qv[i])),
                  static_cast<double>(x256[i]), f16_to_f32(*reinterpret_cast<const uint16_t*>(gs + (i / 32) * 2)));
  return {};
}

}  // namespace rue::kernels::seq
