// MXFP4 (GGUF type 39): 32 values in 17 bytes, one E8M0 scale byte then 16 bytes of E2M1 nibbles. CPU decoder, the
// MXFP4 x Q8_0 dot product.
//
// Written against llama.cpp tree src-m5n (commit 77ea610b2, MIT licence), the one used for the Mistral 5 Nano model:
//   ggml/src/ggml-quants.c      dequantize_row_mxfp4
//   ggml/src/ggml-common.h      kvalues_fp4 (= kvalues_mxfp4)
//   ggml/src/ggml-impl.h        ggml_e8m0_to_fp32_half
//   ggml/src/ggml-cpu/quants.c  ggml_vec_dot_mxfp4_q8_0_generic
// The expressions and their evaluation order are kept on purpose (float rounding is part of the contract); this file is
// compiled with -ffp-contract=off. The dot product is ggml's scalar function, not its AVX2 one: the AVX2 function sums in
// another order (two 8-lane accumulators with fused multiply-adds) and differs from it in the last bits.
#include <cstring>

#include "quant/quant.hpp"

namespace rue::quant {

namespace {

// ggml's kvalues_fp4: the E2M1 values, doubled (the scale carries the missing factor 1/2, see e8m0_to_f32_half).
constexpr int8_t kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

constexpr size_t kQk = 32;          // values per block (QK_MXFP4 = QK8_0)
constexpr size_t kBytes = 17;       // block_mxfp4: e, qs[16]
constexpr size_t kQ8Bytes = 34;     // block_q8_0: d f16, qs[32] (the GGUF Q8_0 layout)

inline float bits_to_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

float e8m0_to_f32_half(uint8_t x) {
  // 2^(x-128), the denormals 2^-128 and 2^-127 for x = 0 and 1; x = 255 is not treated as NaN (ggml does not either)
  return bits_to_float(x < 2 ? uint32_t(0x00200000u) << x : uint32_t(x - 1) << 23);
}

void dequant_mxfp4(const uint8_t* x, float* y, size_t nb) {
  for (size_t i = 0; i < nb; i++, x += kBytes, y += kQk) {
    const float d = e8m0_to_f32_half(x[0]);
    const uint8_t* qs = x + 1;
    for (size_t j = 0; j < kQk / 2; ++j) {
      const int8_t x0 = kvalues_mxfp4[qs[j] & 0x0F];
      const int8_t x1 = kvalues_mxfp4[qs[j] >> 4];
      y[j + 0] = x0 * d;
      y[j + kQk / 2] = x1 * d;
    }
  }
}

float vec_dot_mxfp4_q8_0(const uint8_t* x, const uint8_t* y, size_t n) {
  if (n % kQk != 0) fail("quant::vec_dot_mxfp4_q8_0: %zu elements is not a whole number of blocks (32 elements each)", n);
  const size_t nb = n / kQk;
  float sumf = 0;
  for (size_t ib = 0; ib < nb; ++ib, x += kBytes, y += kQ8Bytes) {
    uint16_t dh;
    std::memcpy(&dh, y, 2);
    const int8_t* q8 = reinterpret_cast<const int8_t*>(y + 2);
    const float d = f16_to_f32(dh) * e8m0_to_f32_half(x[0]);
    int sumi1 = 0;
    int sumi2 = 0;
    for (size_t j = 0; j < kQk / 2; ++j) {
      sumi1 += q8[j + 0] * kvalues_mxfp4[x[1 + j] & 0xf];
      sumi2 += q8[j + kQk / 2] * kvalues_mxfp4[x[1 + j] >> 4];
    }
    sumf += d * (sumi1 + sumi2);
  }
  return sumf;
}

}  // namespace rue::quant
