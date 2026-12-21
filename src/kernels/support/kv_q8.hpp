// The 8-bit attention cache ("KV8"): physical layout and the CPU reference of its arithmetic. Header only.
//
// One attention layer's K (or V) cache holds `cells` cells (`cells` a multiple of 4), each cell 2 kv heads x 256 dims. The f16 cache stores a cell as
// [2][256] f16 (1,024 bytes, cell c at c * 1,024). The 8-bit cache stores one BLOCK of 4 cells (the unit the indexer selects) contiguously, 2,176 bytes:
//
//     bytes    0 .. 2,047   int8 values   [4 cells][2 heads][256 dims]   (cell i of the block, head g: 256 contiguous bytes at (i * 2 + g) * 256)
//     bytes 2,048 .. 2,175  f16 scales     [4 cells][2 heads][8 groups]   (16 contiguous bytes at 2,048 + (i * 2 + g) * 16: scale of dims 32 s .. 32 s + 31)
//
// block b starts at b * 2,176. A K row of one lane (8 dims) is one 8-byte load plus one 2-byte scale; a V pair is one 2-byte load plus the scale; the 16 scales of a
// (cell, head) are one 16-byte line. 53.1 % of the f16 cache (2,176 / 4,096).
//
// Quantisation (one group = 32 consecutive dims of one head of one cell), written by the writers from the f32 values they compute (not from rounded f16):
//     amax = max |x|;  d32 = amax * (1 / 127) (one f32 multiply);  d = f16(d32) (round to nearest even);  scale word = bits of d
//     q = clamp(round(x / d), -127, 127) chosen exactly (the candidates r-1, r, r+1 of r = roundEven(x / d) compared by |fma(-q, d, x)|, first minimum wins, so the
//     result does not depend on how the division was rounded); d = 0 (amax below 2^-24 * 127 / 2, or a zero group) gives q = 0.
// Dequantisation: a value is q * d (exact in f32: 7 x 11 bits). The decode kernel (attn_part: decode steps, windows, the draft block) uses it as it is, in f32; the prompt-reading kernel
// (pf_attn2) needs f16 operands for the matrix cores and uses f16(q * d), round to nearest even (rounded in integer arithmetic in the shader: the result does not depend on the rounding mode of the
// hardware conversions). The two differ by at most 2^-11 of the value, a tenth of the step of the quantiser.
#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "kernels/kernel.hpp"   // f32_to_f16, f16_to_f32

namespace rue::kernels::kv8 {

constexpr uint32_t kCellsPerBlock = 4, kHeads = 2, kDim = 256, kGroupDims = 32, kGroups = kDim / kGroupDims;
constexpr uint32_t kBlockBytes = 2176, kValueBytes = 2048, kScaleOff = 2048;
inline float inv127() { const uint32_t b = 0x3C010204u; float f; std::memcpy(&f, &b, 4); return f; }   // the f32 nearest 1 / 127 (the shaders use uintBitsToFloat(0x3C010204u))

constexpr uint64_t block_of(uint64_t cell) { return cell / kCellsPerBlock; }
// byte offset of the 256 int8 values of (cell, head) / of its 8 scales, from the start of the layer's K (or V) array
constexpr uint64_t value_offset(uint64_t cell, uint32_t head) { return (cell / 4) * kBlockBytes + ((cell % 4) * 2 + head) * 256; }
constexpr uint64_t scale_offset(uint64_t cell, uint32_t head) { return (cell / 4) * kBlockBytes + kScaleOff + ((cell % 4) * 2 + head) * 16; }
// bytes of one layer's K (or V) array for `cells` cells
constexpr uint64_t layer_bytes(uint64_t cells) { return cells / kCellsPerBlock * kBlockBytes; }
// the same for the f16 cache
constexpr uint64_t layer_bytes_f16(uint64_t cells) { return cells * kHeads * kDim * 2; }
// bytes of the canonical record of one cell (values then scales, both heads): what read_cells_raw returns per cell
constexpr uint32_t kCellRecordBytes = kHeads * kDim + kHeads * kGroups * 2;

// Quantises one group of 32 values: q[32], returns the scale word.
inline uint16_t quant_group(const float* x, int8_t* q) {
  float amax = 0.f;
  for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x[i]));
  const float d32 = amax * inv127();
  const uint16_t sbits = f32_to_f16(d32);
  const float d = f16_to_f32(sbits);
  for (int i = 0; i < 32; ++i) {
    if (d == 0.f) { q[i] = 0; continue; }
    const float r = std::nearbyint(x[i] / d);   // round to nearest even (default rounding mode)
    int best = 0;
    float best_err = 0.f;
    bool first = true;
    for (int c = -1; c <= 1; ++c) {
      int cand = static_cast<int>(r) + c;
      cand = cand < -127 ? -127 : (cand > 127 ? 127 : cand);
      const float err = std::fabs(std::fma(-static_cast<float>(cand), d, x[i]));
      if (first || err < best_err) { best = cand; best_err = err; first = false; }
    }
    q[i] = static_cast<int8_t>(best);
  }
  return sbits;
}

// f16 bits of one dequantised value (the prompt-reading kernel's operand) and the exact f32 value (the decode kernel's)
inline uint16_t dequant_f16(int8_t q, uint16_t sbits) { return f32_to_f16(static_cast<float>(q) * f16_to_f32(sbits)); }
inline float dequant_f32(int8_t q, uint16_t sbits) { return static_cast<float>(q) * f16_to_f32(sbits); }

// Writes one (cell, head) of 256 f32 values into a layer array (the CPU twin of the writers).
inline void store_cell_head(uint8_t* layer, uint64_t cell, uint32_t head, const float* x256) {
  int8_t q[256];
  uint16_t s[kGroups];
  for (uint32_t g = 0; g < kGroups; ++g) s[g] = quant_group(x256 + g * 32, q + g * 32);
  std::memcpy(layer + value_offset(cell, head), q, 256);
  std::memcpy(layer + scale_offset(cell, head), s, sizeof s);
}

// Reads one (cell, head) back as f16 bits (the readers' view): out[256].
inline void load_cell_head_f16(const uint8_t* layer, uint64_t cell, uint32_t head, uint16_t* out256) {
  const int8_t* q = reinterpret_cast<const int8_t*>(layer + value_offset(cell, head));
  uint16_t s[kGroups];
  std::memcpy(s, layer + scale_offset(cell, head), sizeof s);
  for (uint32_t i = 0; i < 256; ++i) out256[i] = dequant_f16(q[i], s[i / 32]);
}

// A whole f16 cache [cells][2][256] -> the 8-bit layer array and back (tests: the reader kernels are given the quantised form of their generated f16 data and the
// reference reads the dequantised form back).
inline void pack_from_f16(const uint16_t* f16cells, uint64_t cells, uint8_t* layer) {
  float x[256];
  for (uint64_t c = 0; c < cells; ++c)
    for (uint32_t h = 0; h < 2; ++h) {
      for (uint32_t i = 0; i < 256; ++i) x[i] = f16_to_f32(f16cells[(c * 2 + h) * 256 + i]);
      store_cell_head(layer, c, h, x);
    }
}
inline void unpack_to_f16(const uint8_t* layer, uint64_t cells, uint16_t* f16cells) {
  for (uint64_t c = 0; c < cells; ++c)
    for (uint32_t h = 0; h < 2; ++h) load_cell_head_f16(layer, c, h, f16cells + (c * 2 + h) * 256);
}
inline void unpack_to_f32(const uint8_t* layer, uint64_t cells, float* out) {
  for (uint64_t c = 0; c < cells; ++c)
    for (uint32_t h = 0; h < 2; ++h) {
      const int8_t* q = reinterpret_cast<const int8_t*>(layer + value_offset(c, h));
      uint16_t s[kGroups];
      std::memcpy(s, layer + scale_offset(c, h), sizeof s);
      for (uint32_t i = 0; i < 256; ++i) out[(c * 2 + h) * 256 + i] = dequant_f32(q[i], s[i / 32]);
    }
}

}  // namespace rue::kernels::kv8
