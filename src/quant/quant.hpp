// CPU decoders of the tensor types in our model file. They are the reference every GPU kernel is checked against:
// the arithmetic (operations, order, intermediate roundings) is ggml's, so results are bit-identical to
// ggml's dequantize_row_* (src/quant/oracle_test.cpp proves it on every tensor of the real file).
#pragma once

#include <cstddef>
#include <cstdint>

#include "gguf/gguf.hpp"

namespace rue::quant {

size_t block_elems(gguf::Type t);   // elements per block: 1 (F32/F16/BF16), 32 (Q4_0, Q8_0, IQ4_NL), 256 (K- and i-quants)
size_t block_bytes(gguf::Type t);   // bytes per block (4, 2, 2, 18, 34, 18, 144, 176, 210, 66, 74, 98, 50, 56, 110, 82, 136)
float bits_per_weight(gguf::Type t);   // 8 * block_bytes / block_elems

// True for the types dequantize() can decode: F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS,
// IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M.
bool supported(gguf::Type t);

// Decode n_elems elements (a whole number of blocks) starting at src into dst. src needs no alignment.
// Throws rue::Error for an unsupported type or when n_elems is not a multiple of block_elems(t).
void dequantize(gguf::Type t, const uint8_t* src, float* dst, size_t n_elems);

// Decode rows [row0, row0 + n_rows) of a tensor into dst (n_rows * dims[0] floats). A row is dims[0] elements;
// rows are numbered across all higher dimensions, so for an expert tensor with dims [K, rows, experts] the row of
// expert e, row r is e * rows + r. Throws when the range is outside the tensor.
void dequantize_rows(const gguf::Tensor& t, uint64_t row0, uint64_t n_rows, float* dst);

// fp16 / bf16 -> float, exactly as the hardware (F16C) does it (a signalling NaN becomes a quiet NaN).
float f16_to_f32(uint16_t h);
float bf16_to_f32(uint16_t h);

}  // namespace rue::quant
