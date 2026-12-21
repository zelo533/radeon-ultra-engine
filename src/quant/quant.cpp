// Decoders written against ggml/src/ggml-quants.c (dequantize_row_*) of llama.cpp commit b344b48, MIT licence.
// The expressions and their evaluation order are kept the same on purpose (float rounding is part of the
// contract); this file is compiled with -ffp-contract=off so no compiler can fuse a multiply and an add.
#include "quant/quant.hpp"

#include <cstring>

#include "quant/tables.hpp"

namespace rue::quant {

using gguf::Type;
namespace tb = tables;

namespace {

inline uint16_t ld16(const uint8_t* p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
inline uint32_t ld32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
inline float bits_to_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline float half_at(const uint8_t* p) { return f16_to_f32(ld16(p)); }

// byte j of a little-endian grid word
inline int ubyte(uint64_t g, int j) { return int((g >> (8 * j)) & 0xff); }
inline int sbyte(uint64_t g, int j) { return int(int8_t((g >> (8 * j)) & 0xff)); }

constexpr float kNeg = -1.f;
constexpr float kPos = 1.f;

// ---------------------------------------------------------------------------------------------------------
void dq_q4_0(const uint8_t* x, float* y, size_t nb) {   // block: d f16 | qs[16]   (18 B, 32 elems)
  for (size_t i = 0; i < nb; i++, x += 18, y += 32) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    for (int j = 0; j < 16; ++j) {
      const int x0 = (qs[j] & 0x0F) - 8;
      const int x1 = (qs[j] >> 4) - 8;
      y[j + 0] = x0 * d;
      y[j + 16] = x1 * d;
    }
  }
}

void dq_q8_0(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[32] int8   (34 B, 32 elems)
  for (size_t i = 0; i < nb; i++, x += 34, y += 32) {
    const float d = half_at(x);
    const int8_t* qs = reinterpret_cast<const int8_t*>(x + 2);
    for (int j = 0; j < 32; ++j) y[j] = qs[j] * d;
  }
}

void dq_iq4_nl(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[16]   (18 B, 32 elems)
  for (size_t i = 0; i < nb; i++, x += 18, y += 32) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    for (int j = 0; j < 16; ++j) {
      y[j + 0] = d * tb::kvalues_iq4nl[qs[j] & 0xf];
      y[j + 16] = d * tb::kvalues_iq4nl[qs[j] >> 4];
    }
  }
}

// 6-bit scale/min pairs of Q4_K / Q5_K: 12 bytes hold 8 scales and 8 mins.
inline void scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}

void dq_q4_k(const uint8_t* x, float* y, size_t nb) {   // d f16 | dmin f16 | scales[12] | qs[128]   (144 B)
  for (size_t i = 0; i < nb; i++, x += 144) {
    const float d = half_at(x);
    const float min = half_at(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* q = x + 16;
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}

void dq_q5_k(const uint8_t* x, float* y, size_t nb) {   // d f16 | dmin f16 | scales[12] | qh[32] | qs[128]   (176 B)
  for (size_t i = 0; i < nb; i++, x += 176) {
    const float d = half_at(x);
    const float min = half_at(x + 2);
    const uint8_t* scales = x + 4;
    const uint8_t* qh = x + 16;
    const uint8_t* ql = x + 48;
    int is = 0;
    uint8_t sc, m;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
      scale_min_k4(is + 0, scales, &sc, &m);
      const float d1 = d * sc;
      const float m1 = min * m;
      scale_min_k4(is + 1, scales, &sc, &m);
      const float d2 = d * sc;
      const float m2 = min * m;
      for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
      for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
      ql += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

void dq_q6_k(const uint8_t* x, float* y, size_t nb) {   // ql[128] | qh[64] | scales[16] int8 | d f16   (210 B)
  for (size_t i = 0; i < nb; i++, x += 210) {
    const float d = half_at(x + 208);
    const uint8_t* ql = x;
    const uint8_t* qh = x + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(x + 192);
    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        int is = l / 16;
        const int8_t q1 = (int8_t)((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int8_t q3 = (int8_t)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int8_t q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[l + 0] = d * sc[is + 0] * q1;
        y[l + 32] = d * sc[is + 2] * q2;
        y[l + 64] = d * sc[is + 4] * q3;
        y[l + 96] = d * sc[is + 6] * q4;
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

void dq_iq4_xs(const uint8_t* x, float* y, size_t nb) {   // d f16 | scales_h u16 | scales_l[4] | qs[128]   (136 B)
  for (size_t i = 0; i < nb; i++, x += 136) {
    const float d = half_at(x);
    const unsigned scales_h = ld16(x + 2);
    const uint8_t* scales_l = x + 4;
    const uint8_t* qs = x + 8;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
      const float dl = d * (ls - 32);
      for (int j = 0; j < 16; ++j) {
        y[j + 0] = dl * tb::kvalues_iq4nl[qs[j] & 0xf];
        y[j + 16] = dl * tb::kvalues_iq4nl[qs[j] >> 4];
      }
      y += 32;
      qs += 16;
    }
  }
}

void dq_iq2_xxs(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs: 8 groups of (4 grid idx bytes, u32 signs+scale)   (66 B)
  for (size_t i = 0; i < nb; i++, x += 66) {
    const float d = half_at(x);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint8_t* q = x + 2 + 8 * ib32;
      const uint32_t aux1 = ld32(q + 4);
      const float db = d * (0.5f + (aux1 >> 28)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const uint64_t grid = tb::iq2xxs_grid[q[l]];
        const uint8_t signs = tb::ksigns_iq2xs[(aux1 >> 7 * l) & 127];
        for (int j = 0; j < 8; ++j) y[j] = db * ubyte(grid, j) * (signs & tb::kmask_iq2xs[j] ? kNeg : kPos);
        y += 8;
      }
    }
  }
}

void dq_iq2_xs(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs u16[32] | scales[8]   (74 B)
  for (size_t i = 0; i < nb; i++, x += 74) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    const uint8_t* scales = x + 66;
    float db[2];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
      db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const uint16_t q = ld16(qs + 2 * (4 * ib32 + l));
        const uint64_t grid = tb::iq2xs_grid[q & 511];
        const uint8_t signs = tb::ksigns_iq2xs[q >> 9];
        for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * ubyte(grid, j) * (signs & tb::kmask_iq2xs[j] ? kNeg : kPos);
        y += 8;
      }
    }
  }
}

void dq_iq2_s(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[64] (32 idx + 32 sign bytes) | qh[8] | scales[8]   (82 B)
  for (size_t i = 0; i < nb; i++, x += 82) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    const uint8_t* qh = x + 66;
    const uint8_t* scales = x + 74;
    const uint8_t* signs = qs + 32;
    float db[2];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
      db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const float dl = db[l / 2];
        const uint64_t grid = tb::iq2s_grid[qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)];
        for (int j = 0; j < 8; ++j) y[j] = dl * ubyte(grid, j) * (signs[l] & tb::kmask_iq2xs[j] ? kNeg : kPos);
        y += 8;
      }
      qs += 4;
      signs += 4;
    }
  }
}

void dq_iq3_xxs(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[64] grid idx | u32[8] (signs 4x7 bits + scale 4 bits)   (98 B)
  for (size_t i = 0; i < nb; i++, x += 98) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    const uint8_t* scales_and_signs = qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint32_t aux32 = ld32(scales_and_signs + 4 * ib32);
      const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
      for (int l = 0; l < 4; ++l) {
        const uint8_t signs = tb::ksigns_iq2xs[(aux32 >> 7 * l) & 127];
        const uint32_t g1 = tb::iq3xxs_grid[qs[2 * l + 0]];
        const uint32_t g2 = tb::iq3xxs_grid[qs[2 * l + 1]];
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db * ubyte(g1, j) * (signs & tb::kmask_iq2xs[j + 0] ? kNeg : kPos);
          y[j + 4] = db * ubyte(g2, j) * (signs & tb::kmask_iq2xs[j + 4] ? kNeg : kPos);
        }
        y += 8;
      }
      qs += 8;
    }
  }
}

void dq_iq3_s(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[64] | qh[8] | signs[32] | scales[4]   (110 B)
  for (size_t i = 0; i < nb; i++, x += 110) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    const uint8_t* qh = x + 66;
    const uint8_t* signs = x + 74;
    const uint8_t* scales = x + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
      const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
      const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
      for (int l = 0; l < 4; ++l) {
        const uint32_t g1 = tb::iq3s_grid[qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)];
        const uint32_t g2 = tb::iq3s_grid[qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)];
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db1 * ubyte(g1, j) * (signs[l] & tb::kmask_iq2xs[j + 0] ? kNeg : kPos);
          y[j + 4] = db1 * ubyte(g2, j) * (signs[l] & tb::kmask_iq2xs[j + 4] ? kNeg : kPos);
        }
        y += 8;
      }
      qs += 8;
      signs += 4;
      for (int l = 0; l < 4; ++l) {
        const uint32_t g1 = tb::iq3s_grid[qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)];
        const uint32_t g2 = tb::iq3s_grid[qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)];
        for (int j = 0; j < 4; ++j) {
          y[j + 0] = db2 * ubyte(g1, j) * (signs[l] & tb::kmask_iq2xs[j + 0] ? kNeg : kPos);
          y[j + 4] = db2 * ubyte(g2, j) * (signs[l] & tb::kmask_iq2xs[j + 4] ? kNeg : kPos);
        }
        y += 8;
      }
      qh += 2;
      qs += 8;
      signs += 4;
    }
  }
}

void dq_iq1_s(const uint8_t* x, float* y, size_t nb) {   // d f16 | qs[32] | qh u16[8]   (50 B)
  for (size_t i = 0; i < nb; i++, x += 50) {
    const float d = half_at(x);
    const uint8_t* qs = x + 2;
    const uint8_t* qh = x + 34;
    for (int ib = 0; ib < 8; ++ib) {
      const unsigned h = ld16(qh + 2 * ib);
      const float dl = d * (2 * ((h >> 12) & 7) + 1);
      const float delta = h & 0x8000 ? -tb::kIq1Delta : tb::kIq1Delta;
      for (int l = 0; l < 4; ++l) {
        const uint64_t grid = tb::iq1s_grid[qs[l] | (((h >> 3 * l) & 7) << 8)];
        for (int j = 0; j < 8; ++j) y[j] = dl * (sbyte(grid, j) + delta);
        y += 8;
      }
      qs += 4;
    }
  }
}

void dq_iq1_m(const uint8_t* x, float* y, size_t nb) {   // qs[32] | qh[16] | scales[8] (no d: it hides in the scales' top nibbles)   (56 B)
  for (size_t i = 0; i < nb; i++, x += 56) {
    const uint8_t* qs = x;
    const uint8_t* qh = x + 32;
    uint16_t sc[4];
    for (int k = 0; k < 4; k++) sc[k] = ld16(x + 48 + 2 * k);
    const uint16_t scale16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = f16_to_f32(scale16);
    float delta[4];
    uint16_t idx[4];
    for (int ib = 0; ib < 8; ++ib) {
      const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
      const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
      idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
      idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
      idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
      idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
      delta[0] = qh[0] & 0x08 ? -tb::kIq1Delta : tb::kIq1Delta;
      delta[1] = qh[0] & 0x80 ? -tb::kIq1Delta : tb::kIq1Delta;
      delta[2] = qh[1] & 0x08 ? -tb::kIq1Delta : tb::kIq1Delta;
      delta[3] = qh[1] & 0x80 ? -tb::kIq1Delta : tb::kIq1Delta;
      for (int l = 0; l < 2; ++l) {
        const uint64_t grid = tb::iq1s_grid[idx[l]];
        for (int j = 0; j < 8; ++j) y[j] = dl1 * (sbyte(grid, j) + delta[l]);
        y += 8;
      }
      for (int l = 2; l < 4; ++l) {
        const uint64_t grid = tb::iq1s_grid[idx[l]];
        for (int j = 0; j < 8; ++j) y[j] = dl2 * (sbyte(grid, j) + delta[l]);
        y += 8;
      }
      qs += 4;
      qh += 2;
    }
  }
}

void dq_f32(const uint8_t* x, float* y, size_t n) { std::memcpy(y, x, n * 4); }
void dq_f16(const uint8_t* x, float* y, size_t n) {
  for (size_t i = 0; i < n; i++) y[i] = f16_to_f32(ld16(x + 2 * i));
}
void dq_bf16(const uint8_t* x, float* y, size_t n) {
  for (size_t i = 0; i < n; i++) y[i] = bf16_to_f32(ld16(x + 2 * i));
}

using Fn = void (*)(const uint8_t*, float*, size_t);
Fn decoder(Type t) {
  switch (t) {
    case Type::F32: return dq_f32;
    case Type::F16: return dq_f16;
    case Type::BF16: return dq_bf16;
    case Type::Q4_0: return dq_q4_0;
    case Type::Q8_0: return dq_q8_0;
    case Type::MXFP4: return dequant_mxfp4;
    case Type::Q4_K: return dq_q4_k;
    case Type::Q5_K: return dq_q5_k;
    case Type::Q6_K: return dq_q6_k;
    case Type::IQ4_NL: return dq_iq4_nl;
    case Type::IQ4_XS: return dq_iq4_xs;
    case Type::IQ3_S: return dq_iq3_s;
    case Type::IQ3_XXS: return dq_iq3_xxs;
    case Type::IQ2_S: return dq_iq2_s;
    case Type::IQ2_XS: return dq_iq2_xs;
    case Type::IQ2_XXS: return dq_iq2_xxs;
    case Type::IQ1_S: return dq_iq1_s;
    case Type::IQ1_M: return dq_iq1_m;
    default: return nullptr;
  }
}

}  // namespace

float f16_to_f32(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000) << 16;
  const uint32_t exp = (h >> 10) & 0x1f;
  const uint32_t man = h & 0x3ff;
  if (exp == 0) {   // zero or subnormal: man * 2^-24, exact in float
    const float v = float(man) * 0x1p-24f;
    return sign ? -v : v;
  }
  if (exp == 31) return bits_to_float(sign | 0x7f800000u | (man ? 0x00400000u | (man << 13) : 0u));
  return bits_to_float(sign | ((exp + 112) << 23) | (man << 13));
}

float bf16_to_f32(uint16_t h) { return bits_to_float(uint32_t(h) << 16); }

size_t block_elems(Type t) { return gguf::type_block_elems(t); }
size_t block_bytes(Type t) { return gguf::type_block_bytes(t); }
float bits_per_weight(Type t) {
  const size_t e = block_elems(t);
  return e ? float(8.0 * double(block_bytes(t)) / double(e)) : 0.f;
}
bool supported(Type t) { return decoder(t) != nullptr; }

void dequantize(Type t, const uint8_t* src, float* dst, size_t n_elems) {
  Fn fn = decoder(t);
  if (!fn) fail("quant::dequantize: type %s is not supported", gguf::type_name(t));
  const size_t be = block_elems(t);
  if (n_elems % be != 0)
    fail("quant::dequantize: %zu elements is not a whole number of %s blocks (%zu elements each)", n_elems,
         gguf::type_name(t), be);
  fn(src, dst, n_elems / be);   // the plain types have be == 1: their "block count" is the element count
}

void dequantize_rows(const gguf::Tensor& t, uint64_t row0, uint64_t n_rows, float* dst) {
  Fn fn = decoder(t.type);
  if (!fn) fail("quant::dequantize_rows: tensor '%s' has unsupported type %s", t.name.c_str(), gguf::type_name(t.type));
  const uint64_t total = t.n_rows();
  if (row0 > total || n_rows > total - row0)
    fail("quant::dequantize_rows: rows [%llu, %llu) are outside tensor '%s' (%llu rows)", (unsigned long long)row0,
         (unsigned long long)row0 + (unsigned long long)n_rows, t.name.c_str(), (unsigned long long)total);
  const uint64_t re = t.row_elems();
  const uint64_t rb = t.row_bytes();
  const size_t be = block_elems(t.type);
  for (uint64_t r = 0; r < n_rows; r++) fn(t.data + (row0 + r) * rb, dst + r * re, re / be);
}

}  // namespace rue::quant
