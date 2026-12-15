// act32: the activation rounding of the GPU kernels, as a plain function for the reference's Mode::Act32.
//
// COPY of src/kernels/support/act32.cpp (act32_quantize / act32_dequantize), kept here so that src/ref does not depend on
// Vulkan (rue_kernels links rue_vk). The two are compared bit for bit by rue_ref_a32check (src/ref/tools), which links both.
//
// Format (docs/DESIGN.md section 4, glsl/include/act32.glsl): blocks of 32 values, per block
//   maxabs = max |v_i|;  d = maxabs / 127;  q_i = round_half_even(v_i * (127 / maxabs)) clamped to [-127, 127];  value = q_i * d
// Policy copied from the GPU producer (act32.glsl, "differs from the CPU act32_quantize ONLY here"): a block is the exact zero
// block when it holds +-Inf, when maxabs < 2^-118 or when it is all zero; a NaN lane gets q = 0 and does not take part in the
// maximum. For every other block the result equals the kernels' CPU act32_quantize (and the GPU) bit for bit.
#pragma once

#include <cstddef>
#include <cstdint>

namespace rue::ref::a32 {

// n must be a multiple of 32. q (int8 [n]) and s (int32 [n/16], half-block sums) may be null.
void quantize(const float* v, size_t n, float* d /*[n/32]*/, int8_t* q = nullptr, int32_t* s = nullptr);
// the dequantised values q_i * d (float32 product, exactly what the GPU multiplies), out[n]
void round_trip(const float* v, size_t n, float* out);

}  // namespace rue::ref::a32
