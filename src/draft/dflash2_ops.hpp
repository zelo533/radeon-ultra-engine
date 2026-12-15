// Pieces of the DFlash2 drafter that need no model file (unit tests: dflash2_ops_test.cpp).
#pragma once

#include <cstddef>
#include <cstdint>

#include "draft/dflash2.hpp"

namespace rue::ref { class ThreadPool; }

namespace rue::draft::ops {

// y[r * n + o] = dot(row o of W, x[r * k ..]) for r < rows, o < W.n, in ggml's CPU arithmetic (the activation row is quantised to
// W's vec_dot_type once; bf16_act = false multiplies BF16 weights with the float32 activation instead). pool may be null (single thread).
void matmul(const Mat& W, const float* x, int rows, float* y, rue::ref::ThreadPool* pool, bool bf16_act = true);

// RMS norm of every row (n_per_row elements, eps) times gamma (null = none): x * (1/sqrtf(mean(x^2) + eps)) * gamma, ggml's order.
void rms_rows(const float* x, float* y, int rows, int n_per_row, float eps, const float* gamma);

// The dynamic depthwise causal convolution of dflash2.cpp build_dflash2_conv, over ONE block of `rows` rows (zero left padding at
// the block start). dyn: [rows][2 sides * kernel * groups] (output of attn_conv_proj / ffn_conv_proj); coefficient of (side, tap,
// group) at dyn[side * kernel * groups + tap * groups + group]; channel c has group c / group_size. base: [side][tap][channel].
//   out[t][c] = sum over tap (ascending) of (dyn[t][side,tap,c/group_size] + base[side][tap][c]) * x[t - tap][c]   (0 when t - tap < 0)
void dyn_conv(const float* x, const float* dyn, const float* base, int side, int rows, int n_embd, int kernel, int group_size, float* out);

// RoPE NEOX (pairs i, i + n/2 over the whole head, theta_i = pos * base^(-2i/n), cos/sin as ggml computes them) in place on
// `heads` consecutive heads of head_dim floats at position pos.
void rope_heads(float* x, int heads, int head_dim, int64_t pos, float base);

// One query head of causal / windowed attention over explicit K/V rows (head_dim 128): ggml's CPU flash attention order
// (online softmax, F16-valued K read as floats, V accumulated with fmaf). cells = pointers to K rows and V rows in attendance order.
void attn_head(const float* q, const float* const* k_rows, const float* const* v_rows, int n_cells, int head_dim, float scale, float* out);

// The selector walk of common/speculative.cpp draft_dflash2: rows 1 .. rows-1; score[r] is a [K][K] matrix (index a * K + b: candidate
// a of row r-1, candidate b of row r); the walk starts with a = 0, picks b = first maximum of score[r][a][*], and returns
// the chosen candidate id and the max softmax 1 / sum_b exp(score[b] - score[chosen]).
void selector_walk(const int32_t* cand, const float* score, int rows, int K, int32_t* choice, int32_t* token, float* conf);

}  // namespace rue::draft::ops
