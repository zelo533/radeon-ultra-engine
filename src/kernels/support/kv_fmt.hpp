// The compressed attention caches: formats, layouts, quantisers and the rotation. Header only; the shaders' twin is kernels/glsl/include/kv_fmt.glsl.
//
// One attention layer's K (or V) array holds `cells` cells (a multiple of 4), each cell 2 kv heads x 256 dims. K and V have a format each (KvFmt::k, KvFmt::v):
//
//   F16    1,024 bytes per cell, [2][256] f16 (the v1.2.0 cache)
//   Q8     blocks of 4 cells, 2,176 bytes: int8 values [4 cells][2 heads][256] (2,048 B), f16 scales [4][2][8 groups of 32 dims] (128 B)        (kv_q8.hpp, the first 8-bit cache)
//   Q4     blocks of 4 cells, 1,152 bytes: 4-bit values [4][2][128 bytes] (dims 2 i and 2 i + 1 in byte i, low nibble first) (1,024 B), f16 scales [4][2][8 groups of 32] (128 B)
//          llama.cpp's q4_0 quantiser: d = (the value of the largest magnitude, with its sign) / -8, q = round(x / d) + 8 clamped to 0..15; a value is (q - 8) * d
//   NVFP4  blocks of 4 cells, 1,152 bytes: E2M1 values [4][2][128 bytes] (the same nibble order) (1,024 B), UE4M3 scales [4][2][16 groups of 16 dims] (128 B)
//          llama.cpp's NVFP4 (ggml quantize_row_nvfp4_ref): scale = ue4m3(amax / 6), the nearest of the 16 signed E2M1 codes; a value is E2M1(code) * scale. There is no per-tensor second scale.
//          This is an emulation: the card has no FP4 hardware; the values are stored as nibbles and decoded in the shaders.
// A block holds the values of its 8 (cell, head) pairs first, then their 8 x 16 bytes of scales. A (cell, head) of the compressed formats: values at value_offset, scales at scale_offset.
//
// The rotation (KvFmt::rot): a normalised Walsh-Hadamard transform (the Sylvester matrix H, H x H = I, entries +-1/sqrt(n)), llama.cpp's attention rotation: K and the query rows by n = 256 (the whole
// head), V by n = 64 (four blocks of the head), applied after the RoPE; the attention output of a head is rotated back by the same n = 64 transform before the gate. Computed as the butterfly
// below (stage s = 1, 2, 4, ...: y[i] = x[i] + x[i ^ s] when bit s of i is clear, x[i ^ s] - x[i] when set; then times 1/sqrt(n), exact for n = 64 and 256).
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/kernel.hpp"   // f32_to_f16, f16_to_f32
#include "kernels/support/kv_q8.hpp"

namespace rue::kernels::kvf {

enum Fmt : uint8_t { F16 = 0, Q8 = 1, Q4 = 2, NVFP4 = 3 };

struct KvFmt {
  Fmt k = F16, v = F16;
  bool rot = false;
  bool compressed() const { return k != F16 || v != F16; }
  bool operator==(const KvFmt& o) const { return k == o.k && v == o.v && rot == o.rot; }
  bool operator!=(const KvFmt& o) const { return !(*this == o); }
};

constexpr uint32_t kHeads = 2, kDim = 256;
constexpr uint32_t block_bytes(Fmt f) { return f == Q8 ? 2176u : (f == F16 ? 4096u : 1152u); }
constexpr uint32_t value_bytes(Fmt f) { return f == Q8 ? 256u : (f == F16 ? 512u : 128u); }      // per (cell, head)
constexpr uint32_t scale_off(Fmt f) { return f == Q8 ? 2048u : 1024u; }                        // of a block (compressed formats)
constexpr uint32_t group_dims(Fmt f) { return f == NVFP4 ? 16u : 32u; }
constexpr uint64_t layer_bytes(Fmt f, uint64_t cells) { return f == F16 ? cells * 1024 : cells / 4 * block_bytes(f); }
constexpr uint64_t value_offset(Fmt f, uint64_t cell, uint32_t head) { return (cell / 4) * block_bytes(f) + ((cell % 4) * 2 + head) * value_bytes(f); }
constexpr uint64_t scale_offset(Fmt f, uint64_t cell, uint32_t head) { return (cell / 4) * block_bytes(f) + scale_off(f) + ((cell % 4) * 2 + head) * 16; }
// canonical record of one cell: both heads' values then scales (what the host readers return per cell)
constexpr uint32_t record_bytes(Fmt f) { return f == F16 ? 1024u : kHeads * (value_bytes(f) + 16); }

// ---- the rotation ---------------------------------------------------------------------------------------------------------------------------------------------------
inline void wht(float* x, uint32_t n) {   // n = 64 or 256, in place
  for (uint32_t s = 1; s < n; s <<= 1) {
    float y[256];
    for (uint32_t i = 0; i < n; ++i) y[i] = (i & s) ? x[i ^ s] - x[i] : x[i] + x[i ^ s];
    for (uint32_t i = 0; i < n; ++i) x[i] = y[i];
  }
  const float sc = n == 64 ? 0.125f : (n == 256 ? 0.0625f : 1.0f / std::sqrt(static_cast<float>(n)));
  for (uint32_t i = 0; i < n; ++i) x[i] *= sc;
}
inline void rotate_k(float* head256) { wht(head256, 256); }                                       // K and the query rows
inline void rotate_v(float* head256) { for (uint32_t b = 0; b < 4; ++b) wht(head256 + b * 64, 64); }   // V and (the same transform) the attention output

// ---- UE4M3 (llama.cpp ggml-impl.h: ggml_fp32_to_ue4m3 / ggml_ue4m3_to_fp32; the decoded value is half of the real one, the E2M1 table is doubled) ------------------------------------
constexpr int8_t kE2M1x2[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
inline float ue4m3_to_f32(uint8_t x) {
  if (x == 0 || x == 0x7F) return 0.0f;
  const int exp = (x >> 3) & 0xF, man = x & 7;
  const float raw = exp == 0 ? std::ldexp(static_cast<float>(man), -9) : std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
  return raw * 0.5f;
}
inline uint8_t f32_to_ue4m3(float x) {
  if (!(x > 0.0f)) return 0;
  if (x > 448.0f) x = 448.0f;
  uint32_t bits;
  std::memcpy(&bits, &x, 4);
  const int fp32_exp = static_cast<int>((bits >> 23) & 0xFF) - 127, fp32_man = static_cast<int>((bits >> 20) & 0x7);
  int ue_exp = fp32_exp + 7;
  if (ue_exp <= 0) {
    int man = static_cast<int>(x * 512.0f + 0.5f);
    if (man > 7) man = 7;
    if (man < 1) return 0;
    return static_cast<uint8_t>(man);
  }
  if (ue_exp >= 15) return 0x7E;
  const int round_bit = static_cast<int>((bits >> 19) & 1);
  int ue_man = fp32_man + round_bit;
  if (ue_man > 7) {
    ue_man = 0;
    ue_exp++;
    if (ue_exp >= 15) return 0x7E;
  }
  return static_cast<uint8_t>((ue_exp << 3) | ue_man);
}

// ---- quantisers (one group; the shaders do the same word for word) --------------------------------------------------------------------------------------------------------
// Q4: n[32] = codes 0..15, returns the scale word (f16 bits of d)
inline uint16_t quant_group_q4(const float* x, uint8_t* n) {
  float amax = 0.f, mx = 0.f;
  for (int i = 0; i < 32; ++i)
    if (amax < std::fabs(x[i])) { amax = std::fabs(x[i]); mx = x[i]; }   // the first of equal magnitudes, as llama.cpp
  const float d32 = mx * -0.125f;
  const uint16_t sbits = amax == 0.f ? uint16_t(0) : f32_to_f16(d32);   // a zero group has the scale word 0 (not -0)
  const float d = f16_to_f32(sbits);
  for (int i = 0; i < 32; ++i) {
    if (d == 0.f) { n[i] = 8; continue; }
    const float r = std::nearbyint(x[i] / d);
    int best = 0;
    float best_err = 0.f;
    bool first = true;
    for (int c = -1; c <= 1; ++c) {
      int cand = static_cast<int>(r) + c;
      cand = cand < -8 ? -8 : (cand > 7 ? 7 : cand);
      const float err = std::fabs(std::fma(-static_cast<float>(cand), d, x[i]));
      if (first || err < best_err) { best = cand; best_err = err; first = false; }
    }
    n[i] = static_cast<uint8_t>(best + 8);
  }
  return sbits;
}
// NVFP4: n[16] = E2M1 codes 0..15 (llama.cpp's index of kvalues_fp4), returns the UE4M3 scale byte
inline uint8_t quant_group_nvfp4(const float* x, uint8_t* n) {
  float amax = 0.f;
  for (int i = 0; i < 16; ++i)
    if (amax < std::fabs(x[i])) amax = std::fabs(x[i]);
  const uint8_t ue = f32_to_ue4m3(amax * 0.16666667163372040f);   // llama.cpp divides by 6.0f; the shaders multiply by the f32 nearest 1/6 (a division is not exact on the card): at most one f32 ulp apart
  const float d = ue4m3_to_f32(ue);
  for (int i = 0; i < 16; ++i) {
    int best = 0;
    float best_err = std::fabs(static_cast<float>(kE2M1x2[0]) * d - x[i]);
    for (int j = 1; j < 16; ++j) {
      const float err = std::fabs(static_cast<float>(kE2M1x2[j]) * d - x[i]);
      if (err < best_err) { best = j; best_err = err; }
    }
    n[i] = static_cast<uint8_t>(best);
  }
  return ue;
}

// ---- one (cell, head) of a layer array ------------------------------------------------------------------------------------------------------------------------------
// Writes 256 f32 values (already rotated when the format rotates).
inline void store_cell_head(Fmt f, uint8_t* layer, uint64_t cell, uint32_t head, const float* x256) {
  if (f == F16) {
    uint16_t* o = reinterpret_cast<uint16_t*>(layer) + (cell * 2 + head) * 256;
    for (int i = 0; i < 256; ++i) o[i] = f32_to_f16(x256[i]);
  } else if (f == Q8) {
    kv8::store_cell_head(layer, cell, head, x256);
  } else if (f == Q4) {
    uint8_t n[256];
    uint16_t s[8];
    for (int g = 0; g < 8; ++g) s[g] = quant_group_q4(x256 + g * 32, n + g * 32);
    uint8_t* v = layer + value_offset(f, cell, head);
    for (int i = 0; i < 128; ++i) v[i] = static_cast<uint8_t>(n[2 * i] | (n[2 * i + 1] << 4));
    std::memcpy(layer + scale_offset(f, cell, head), s, sizeof s);
  } else {
    uint8_t n[256], s[16];
    for (int g = 0; g < 16; ++g) s[g] = quant_group_nvfp4(x256 + g * 16, n + g * 16);
    uint8_t* v = layer + value_offset(f, cell, head);
    for (int i = 0; i < 128; ++i) v[i] = static_cast<uint8_t>(n[2 * i] | (n[2 * i + 1] << 4));
    std::memcpy(layer + scale_offset(f, cell, head), s, sizeof s);
  }
}
// The exact f32 value of dim i (what the decode kernel multiplies with); the prompt-reading kernel uses f16(this) (f32_to_f16 rounds to nearest even).
inline float dequant_f32(Fmt f, const uint8_t* layer, uint64_t cell, uint32_t head, uint32_t i) {
  if (f == F16) return f16_to_f32(reinterpret_cast<const uint16_t*>(layer)[(cell * 2 + head) * 256 + i]);
  if (f == Q8) {
    const int8_t q = reinterpret_cast<const int8_t*>(layer + kv8::value_offset(cell, head))[i];
    uint16_t s;
    std::memcpy(&s, layer + kv8::scale_offset(cell, head) + (i / 32) * 2, 2);
    return kv8::dequant_f32(q, s);
  }
  const uint8_t b = layer[value_offset(f, cell, head) + i / 2];
  const uint32_t nib = (i & 1) ? (b >> 4) : (b & 15);
  if (f == Q4) {
    uint16_t s;
    std::memcpy(&s, layer + scale_offset(f, cell, head) + (i / 32) * 2, 2);
    return static_cast<float>(static_cast<int>(nib) - 8) * f16_to_f32(s);
  }
  const uint8_t s = layer[scale_offset(f, cell, head) + i / 16];
  return static_cast<float>(kE2M1x2[nib]) * ue4m3_to_f32(s);
}
inline uint16_t dequant_f16(Fmt f, const uint8_t* layer, uint64_t cell, uint32_t head, uint32_t i) { return f32_to_f16(dequant_f32(f, layer, cell, head, i)); }

inline void unpack_to_f32(Fmt f, const uint8_t* layer, uint64_t cells, float* out) {
  for (uint64_t c = 0; c < cells; ++c)
    for (uint32_t h = 0; h < 2; ++h)
      for (uint32_t i = 0; i < 256; ++i) out[(c * 2 + h) * 256 + i] = dequant_f32(f, layer, c, h, i);
}
inline void pack_from_f16(Fmt f, const uint16_t* f16cells, uint64_t cells, uint8_t* layer) {
  float x[256];
  for (uint64_t c = 0; c < cells; ++c)
    for (uint32_t h = 0; h < 2; ++h) {
      for (uint32_t i = 0; i < 256; ++i) x[i] = f16_to_f32(f16cells[(c * 2 + h) * 256 + i]);
      store_cell_head(f, layer, c, h, x);
    }
}

}  // namespace rue::kernels::kvf
