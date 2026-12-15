// Shared by the tests that compare against ggml (oracle_test, model_test, gen_golden). Built only with -DRUE_ORACLE_LLAMACPP.
#pragma once

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#include "ggml.h"
#include "quant/quant.hpp"

namespace oracle {

using rue::gguf::Type;

inline ggml_type to_ggml(Type t) { return static_cast<ggml_type>(static_cast<uint32_t>(t)); }

// ggml's decoder for a type (F32 has none in the traits table: it is a copy).
inline void ggml_decode(Type t, const uint8_t* src, float* dst, int64_t n_elems) {
  if (t == Type::F32) {
    std::memcpy(dst, src, size_t(n_elems) * 4);
    return;
  }
  const ggml_type_traits* tr = ggml_get_type_traits(to_ggml(t));
  tr->to_float(src, dst, n_elems);
}

// Offsets of the fp16 scale fields inside one block of each type (IQ1_M hides its scale in four nibbles: handled apart).
inline std::vector<size_t> half_offsets(Type t) {
  switch (t) {
    case Type::Q4_K: case Type::Q5_K: return {0, 2};
    case Type::Q6_K: return {208};
    case Type::Q4_0: case Type::Q8_0: case Type::IQ4_NL: case Type::IQ4_XS: case Type::IQ3_S: case Type::IQ3_XXS:
    case Type::IQ2_S: case Type::IQ2_XS: case Type::IQ2_XXS: case Type::IQ1_S: return {0};
    default: return {};
  }
}

// Pseudo-random blocks with finite scales (random bytes would put NaN/Inf in the scale fields, whose NaN payloads
// are not part of the contract). Everything else is uniformly random, so every grid index, sign code and scale
// value occurs.
inline std::vector<uint8_t> random_blocks(Type t, uint64_t seed, size_t nblocks) {
  const size_t bb = rue::gguf::type_block_bytes(t);
  std::vector<uint8_t> v(bb * nblocks);
  std::mt19937_64 rng(seed * 0x9E3779B97F4A7C15ull + uint64_t(t));
  for (size_t i = 0; i < v.size(); i += 8) {
    uint64_t r = rng();
    std::memcpy(&v[i], &r, std::min<size_t>(8, v.size() - i));
  }
  for (size_t b = 0; b < nblocks; b++) {
    uint8_t* p = &v[b * bb];
    for (size_t off : half_offsets(t))
      if ((p[off + 1] & 0x7c) == 0x7c) p[off + 1] &= 0xbf;   // exponent 31 -> clear its top bit
    if (t == Type::IQ1_M) {   // scale f16 = top nibbles of the four u16 at offset 48
      unsigned h = (p[49] >> 4) | ((p[51] >> 4) << 4) | ((p[53] >> 4) << 8) | ((p[55] >> 4) << 12);
      if ((h & 0x7c00) == 0x7c00) p[55] &= 0xbf;
    } else if (t == Type::F16) {
      if ((p[1] & 0x7c) == 0x7c) p[1] &= 0xbf;
    } else if (t == Type::BF16) {
      if ((p[1] & 0x7f) == 0x7f && (p[0] & 0x80)) p[1] &= 0xbf;   // exponent (bits 14..7) all ones
    } else if (t == Type::F32) {
      if ((p[3] & 0x7f) == 0x7f && (p[2] & 0x80)) p[3] &= 0xbf;
    }
  }
  return v;
}

struct Diff {
  uint64_t n = 0;          // elements compared
  uint64_t bit_diff = 0;   // elements whose bit pattern differs
  uint64_t nan_diff = 0;   // of those: elements where either side is not finite
  double max_abs = 0, max_rel = 0;
  void add(const Diff& o) {
    n += o.n; bit_diff += o.bit_diff; nan_diff += o.nan_diff;
    if (o.max_abs > max_abs) max_abs = o.max_abs;
    if (o.max_rel > max_rel) max_rel = o.max_rel;
  }
};

inline Diff compare(const float* a, const float* b, size_t n) {
  Diff d;
  d.n = n;
  for (size_t i = 0; i < n; i++) {
    uint32_t x, y;
    std::memcpy(&x, &a[i], 4);
    std::memcpy(&y, &b[i], 4);
    if (x == y) continue;
    d.bit_diff++;
    if (!(a[i] - a[i] == 0.f) || !(b[i] - b[i] == 0.f)) {
      d.nan_diff++;
      continue;
    }
    const double ad = std::abs(double(a[i]) - double(b[i]));
    const double den = std::max(std::abs(double(a[i])), std::abs(double(b[i])));
    if (ad > d.max_abs) d.max_abs = ad;
    if (den > 0 && ad / den > d.max_rel) d.max_rel = ad / den;
  }
  return d;
}

inline const Type kRequiredTypes[] = {Type::F32, Type::F16, Type::BF16, Type::Q4_0, Type::Q8_0, Type::Q4_K,
                                       Type::Q5_K, Type::Q6_K, Type::IQ4_NL, Type::IQ4_XS, Type::IQ3_S,
                                       Type::IQ3_XXS, Type::IQ2_S, Type::IQ2_XS, Type::IQ2_XXS, Type::IQ1_S,
                                       Type::IQ1_M};

}  // namespace oracle
