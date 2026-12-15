// Model-independent pieces of the forward pass, each small enough to test by hand (ref_unit_test.cpp):
// the n-gram hash, RoPE, one step of the gated delta rule, the sliding-window convolutions with their state
// shifting, and top-k selection.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rue::ref::ops {

// ---- n-gram (PLE) hash -----------------------------------------------------------------------------------------
struct PleParams {
  int n_gram = 3;                       // ple.ngram_size
  int heads_per_ngram = 8;              // ple.heads_per_ngram
  int n_heads = 16;                     // (n_gram - 1) * heads_per_ngram
  int64_t eos = 248044;                 // ple.eos_token_id
  uint64_t mult[8] = {};                // ple.layer_multipliers
  uint32_t vocab[32] = {};              // ple.head_vocab_sizes
  uint32_t offset[32] = {};             // ple.head_offsets
};
// Table row of every head for the token at some position. prev1 / prev2 = the token 1 / 2 positions earlier, or -1 when
// the position is before the start of the sequence (that reads as an end-of-sequence token, and an EOS cuts all older
// context). rows must hold p.n_heads entries.
void ngram_rows(const PleParams& p, int64_t tok, int64_t prev1, int64_t prev2, int32_t* rows);

// ---- RoPE (ggml rope, mode IMROPE with equal position on every axis = plain NEOX rotation of the first n_dims) -----
float rope_theta_scale(float freq_base, int n_dims);          // powf(base, -2 / n_dims), float
// cache[2i], cache[2i+1] = cos, sin of pair i (i < n_dims/2): theta starts at pos and is multiplied by theta_scale
// once per pair (float), as ggml_mrope_cache_init does
void rope_cache(int64_t pos, int n_dims, float theta_scale, float* cache);
// rotate x[0 .. n_dims) in place: pairs (i, i + n_dims/2); the rest of the head is untouched
void rope_apply(float* x, int n_dims, const float* cache);

// ---- gated delta rule ------------------------------------------------------------------------------------------
// One head, one token, ggml's order. S is stored transposed: S[j * d + i] = S_matrix[i][j].
//   S *= expf(g); delta[j] = (v[j] - dot(S[j], k)) * beta; S[j] += k * delta[j]; out[j] = dot(S[j], q) * (1/sqrtf(d))
void delta_rule_step(float* S, const float* q, const float* k, const float* v, float g, float beta, float* out, int d = 128);

// ---- sliding window convolutions -------------------------------------------------------------------------------
// GDN conv for one token: state[c * 3 + col] (col 0 oldest) holds the previous 3 pre-conv columns, w[c * 4 + k] the
// taps (k = 3 multiplies the current column). out[c] = ((s0*w0 + s1*w1) + s2*w2) + cur*w3; then the state shifts:
// (s0, s1, s2) <- (s1, s2, cur). Returns nothing; out and state may not alias cur.
void conv4_step(float* state, const float* cur, const float* w, float* out, int channels);
// PLE conv for one token: hist[c * 9 + col] (col 0 oldest), w[c * 4 + k]; taps at columns 0, 3, 6 of the history and the
// current value: out[c] = sum_k w[c*4+k] * (k < 3 ? hist[c*9 + 3k] : cur[c]) (k ascending, float); then hist shifts by one.
void conv_ple_step(float* hist, const float* cur, const float* w, float* out, int channels);

// ---- selection --------------------------------------------------------------------------------------------------
// The k largest of x[0..n) sorted by value descending; equal values keep ascending index order (the lower index is
// ranked first). NaN ranks last. idx receives the k indices.
void topk_desc(const float* x, int n, int k, int32_t* idx);

// ---- sparse attention: the indexer's scoring and selection ----------------------------------------------------------
// q: the token's indexer query [4 heads][128] (RMS-normed, rotated); pool: nv pooled keys [nv][128] as floats (the F16 cache
// values). score[b] = sum over heads h (ascending) of max(q_h . k_b, 0) * (1/sqrtf(128)), dot product in ggml's lane order.
void index_scores(const float* q, const float* pool, int nv, float* score);
// The blocks attended: all nv when nv <= budget, otherwise the `budget` highest scores (equal scores: lower index first),
// returned in ascending block order.
std::vector<int32_t> select_blocks(const float* score, int nv, int budget);
// The cells attended by the token of rank r: the 4 cells of every picked block (ascending blocks), then the cells of the
// incomplete tail 4*nv .. r in DESCENDING rank order (the order of llama.cpp's cell list).
std::vector<int32_t> attended_cells(const std::vector<int32_t>& picks, int nv, int r);

// One query head of llama.cpp's CPU flash attention (ggml_compute_forward_flash_attn_ext_f16, K and V cached as F16):
// q (256 floats) stays float32 (type_traits_cpu[F16].vec_dot_type is F32 in this build: docs/MODEL.md's "q converted to F16"
// is wrong), s = dot(q, K[cell]) * scale with K widened from F16, online softmax in the order of `cells`, V accumulated in
// float32 and divided by the sum at the end. k_cache / v_cache are [token][2 heads][256] F16 bits, kv_head in {0, 1}.
void flash_head(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int kv_head, const int32_t* cells, int n_cells,
                float scale, float* out);

}  // namespace rue::ref::ops
