// Arithmetic of llama.cpp's CPU backend (ggml-cpu), reproduced for the reference "GGML mode".
//
// What is here: the activation quantisers (Q8_0, Q8_K, BF16, F16 rounding), the integer dot products of every weight
// type in our file against its activation format, the vector transcendental ggml uses for silu / softmax
// (ggml_v_expf, bit for bit), and the small float kernels whose summation order is part of the result (RMS norm,
// float dot products).
//
// Source: llama.cpp b344b48 (MIT licence, Copyright (c) 2023-2026 The ggml authors): ggml/src/ggml-cpu/quants.c
// (the *_generic dot products), ggml/src/ggml-quants.c (quantize_row_q8_K_ref), ggml/src/ggml-cpu/arch/x86/quants.c
// (quantize_row_q8_0, the AVX2 variant the oracle executes), ggml/src/ggml-cpu/vec.h (ggml_v_expf),
// ggml/src/ggml-cpu/vec.cpp (vec_dot_f32/bf16 and the soft_max loop), ggml/src/ggml-cpu/ops.cpp (rms_norm).
// Ported to C++ with the same operation order; see the NOTICE.md line for src/ref.
#pragma once

#include <cstddef>
#include <cstdint>

#include "gguf/gguf.hpp"

namespace rue::ref::gm {

// ---- element conversions --------------------------------------------------------------------------------------
uint16_t f32_to_f16(float x);        // round to nearest even (what F16C does)
float f16_to_f32(uint16_t h);
uint16_t f32_to_bf16(float x);       // ggml_compute_fp32_to_bf16: RNE, quiet NaN
float bf16_to_f32(uint16_t h);
inline float round_f16(float x) { return f16_to_f32(f32_to_f16(x)); }
inline float round_bf16(float x) { return bf16_to_f32(f32_to_bf16(x)); }

// ---- activation formats ---------------------------------------------------------------------------------------
#pragma pack(push, 1)
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };                     // 34 bytes
#pragma pack(pop)
struct BlockQ8_K { float d; int8_t qs[256]; int16_t bsums[16]; };    // 292 bytes (ggml block_q8_K)

void quantize_q8_0(const float* x, BlockQ8_0* y, size_t n);          // n % 32 == 0; x86 AVX2 rule: d = amax/127, id = 127/amax, RNE
void quantize_q8_K(const float* x, BlockQ8_K* y, size_t n);          // n % 256 == 0; quantize_row_q8_K_ref
void quantize_bf16(const float* x, uint16_t* y, size_t n);
void dequantize_q8_0(const BlockQ8_0* x, float* y, size_t n);
void dequantize_q8_K(const BlockQ8_K* x, float* y, size_t n);

// The activation format a weight type multiplies with (ggml-cpu type_traits_cpu[t].vec_dot_type).
enum class ActFmt { F32, Q8_0, Q8_K, BF16 };
ActFmt act_format(gguf::Type weight_type);

// One quantised activation vector in every format that has been asked for (lazily filled by the caller).
struct ActBufs {
  const float* x = nullptr;
  size_t n = 0;
  const BlockQ8_0* q8_0 = nullptr;
  const BlockQ8_K* q8_k = nullptr;
  const uint16_t* bf16 = nullptr;
};

// dot product of ONE weight row (n elements, raw file bytes of weight type `t`) with the activation, in ggml's
// integer arithmetic. `a` must carry the buffer act_format(t) asks for.
float vec_dot(gguf::Type t, const uint8_t* wrow, const ActBufs& a, size_t n);

// float x float dot with ggml's lane structure (AVX512 vec_dot_f32: 4 x 16 FMA lanes, pairwise reduce)
float dot_f32(const float* w, const float* x, size_t n);
// ggml_vec_dot_f16_f32 (flash attention's q.k): x is an F16 row already widened to float, y float; 4 x 16 FMA lanes summed
// as ((acc0 + acc1) + (acc2 + acc3)) then a horizontal add
float dot_f16_f32(const float* x, const float* y, size_t n);
// plain float dot used by FLOAT mode: float products, 16-lane partial sums per block of 256 added into a double
float dot_f32_clean(const float* w, const float* x, size_t n);

// ---- transcendentals / elementwise -----------------------------------------------------------------------------
float v_expf(float x);                // ggml_v_expf (AVX512 polynomial), bit for bit
float silu_v(float x);                // ggml_v_silu:  x / (1 + v_expf(-x))   (used for whole 16-lane groups)
float sigmoid_s(float x);             // 1 / (1 + expf(-x)), libm expf (unary-ops.cpp / ggml_vec_sigmoid_f32)
float softplus_s(float x);            // x > 20 ? x : log1pf(expf(x))
void silu_vec(const float* x, float* y, size_t n);                // ggml_vec_silu_f32 (16-lane groups, scalar tail)
void swiglu_vec(const float* gate, const float* up, float* y, size_t n);   // silu(gate) * up
void softmax_row(const float* x, float* y, size_t n);             // ggml soft_max (scale 1, no mask)
// rms_norm over n values: y = x * (1 / sqrtf((float)(sum_double(x*x) / n) + eps)); optional gamma multiply after
void rms_norm(const float* x, float* y, size_t n, float eps, const float* gamma = nullptr);

}  // namespace rue::ref::gm
