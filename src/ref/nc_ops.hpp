// Reference math of Mistral 5 Nano (GGUF architecture "nemochonk"): the operations of llama.cpp's nemochonk graph, one
// function per graph piece, in float32 with ggml's CPU arithmetic (operation order, double accumulators, fused multiply-adds
// where the compiled ggml-cpu uses them). Pure functions: no model loading, no allocation beyond small scratch vectors.
// Shared by the CPU reference forward pass and the kernel definitions' CPU emulations.
//
// Source: llama.cpp 77ea610b2 (MIT licence, Copyright (c) 2023-2026 The ggml authors): src/models/nemochonk.cpp (the graph),
// src/models/models.h (build_gdn_l2_norm), src/llama-graph.cpp (build_moe_ffn, build_ffn, build_relu_clamp, build_norm,
// build_top_k_mask), ggml/src/ggml-cpu/ops.cpp (norm, rms_norm, ssm_conv, gated_delta_net, argsort, top_k, top_k_mask,
// lightning_indexer, flash_attn_ext), ggml/src/ggml-cpu/vec.{h,cpp} (vec_dot_f32, vec_mad_f32, vec_cvar_f32, vec_sum_f32),
// ggml/src/ggml-cpu/unary-ops.cpp. Ported with the same operation order; see the NOTICE.md line for src/ref/nc_ops.*.
// Each function names the source lines it mirrors (line numbers of that commit).
//
// Layout conventions (ggml's, so tensors can be compared element by element):
//   streams  [n_embd][3]: element e of stream s at e*3 + s (nemochonk.cpp build_trunk repeats x into 3 interleaved streams)
//   GDP      channel vector = [q: h*d][k: r steps][h][d][v: r steps][h][v] (the converter's update-major order);
//            conv state [channel][3] (column 0 oldest); recurrent state per head is ggml's square [d][d] with the value
//            dimension padded to d: S[j*d + i] = S_matrix[i][j] (rows j >= v stay zero)
//   matrices row-major [rows][cols]: y[r] = dot(W[r], x), the way ggml's mul_mat runs src0 rows against src1 columns
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rue::ref::nc {

// ---- dot product -----------------------------------------------------------------------------------------------------
// ggml_vec_dot_f32 (vec.cpp 11, AVX512 build of the box, verified on the compiled libggml-cpu.so): 4 x 16 FMA lanes over
// the first n & ~63 elements, lane reduce (0+2, 1+3, then 0+1, then _mm512_reduce_add_ps) into a FLOAT sum. The leftover loop
// `sumf += x[i]*y[i]` is compiled by GCC into in-order chunks of 16, 8 and 4 (products rounded, then added one by one, no
// fusion) and a scalar tail of (leftover mod 4) elements done with fused multiply-adds.
float dot_f32(const float* x, const float* y, size_t n);

// ---- norms -----------------------------------------------------------------------------------------------------------
// ggml rms_norm (ops.cpp 4256): sum of x*x in double, mean = (float)(sum/n), y = x * (1/sqrtf(mean + eps)); then the
// separate ggml_mul by gamma when gamma != nullptr ((x*scale)*gamma).
void rms_norm(const float* x, float* y, size_t n, float eps, const float* gamma = nullptr);
// build_gdn_l2_norm (models.h 14): ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrtf(n)) with n = (float)len.
void l2_norm(const float* x, float* y, size_t n, float eps);
// LLM_NORM through build_norm (llama-graph.cpp build_norm, ops.cpp norm_f32 4159): mean = (float sum of a double
// accumulation)/n, centred values, variance = ggml_vec_cvar_f32 (16-lane products reduced into a double, scalar tail),
// y = (x - mean) * (1/sqrtf(var + eps)); then * gamma, + beta (each optional, separate ggml ops).
void layer_norm(const float* x, float* y, size_t n, float eps, const float* gamma = nullptr, const float* beta = nullptr);

// ---- hyper-connection streams (nemochonk.cpp build_trunk read / write lambdas, 219-227) ---------------------------------
// read: sum[e] = mul_mat(read_w {3}, streams) = dot_f32(read_w, streams[e*3 .. +3], 3), then RMS norm (eps) * norm.
// read_w is the converter's sigmoid(read_logit) (pre-transformed in the GGUF).
void hc_read(const float* streams, size_t n_embd, const float read_w[3], const float* norm, float eps, float* out);
// write: streams = mul_mat(mix {3,3}, streams) + mul_mat(write_w as {1,3}, update as {1,E}):
//   new[e*3+s] = dot_f32(mix[s*3 .. +3], streams[e*3 .. +3], 3) + dot_f32(&write_w[s], &update[e], 1)
// mix is the F32 3x3 the converter writes (diag(1 - 0.1*sigmoid(-retention_logit))), write_w = 2*sigmoid(write_logit).
void hc_write(float* streams, size_t n_embd, const float mix[9], const float write_w[3], const float* update);

// ---- gated delta product (GDP) mixer: nemochonk.cpp build_gdp 354-405 ----------------------------------------------------
struct GdpDims {
  int h = 24;    // heads (ssm_n_group)
  int d = 128;   // key / state dim (ssm_d_state)
  int v = 64;    // value dim per head (ssm_d_inner / h)
  int r = 3;     // delta updates per token (ssm_householder_count)
  int channels() const { return h * (d + r * (d + v)); }
};
struct GdpWeights {
  const float* conv_w = nullptr;     // ssm_conv1d {4, channels}: conv_w[c*4 + k], k = 3 multiplies the current token
  const float* dt_b = nullptr;       // ssm_dt bias {h}
  const float* a = nullptr;          // ssm_a {h} = -exp(A_log) (the converter writes it negated and exponentiated)
  const float* ssm_norm = nullptr;   // {h*v}, one weight per channel (not shared across heads)
  float decay_min = 0.0f;            // ssm_decay_min: g is clamped to [decay_min, 0] only when decay_min < 0
  float rms_eps = 1e-5f;             // f_norm_rms_eps (the per-head output norm)
  float l2_eps = 1e-6f;              // build_gdn_l2_norm eps for q and k
};
// The token's projections (the matrix products are the caller's: wq|wk|wv, ssm_beta, ssm_alpha, wg).
struct GdpIn {
  const float* qkv = nullptr;        // [channels] = concat(wq x, wk x, wv x)
  const float* beta_in = nullptr;    // [r*h] = ssm_beta x, layout [step][head]
  const float* alpha_in = nullptr;   // [h] = ssm_alpha x
  const float* gate_in = nullptr;    // [h*v] = wg x
};
// Optional views of the intermediate values (each pointer may be null).
struct GdpTrace {
  float* mixed = nullptr;            // [channels] silu(conv) before the norms
  float* q = nullptr;                // [h*d] L2-normed q
  float* k = nullptr;                // [r*h*d] L2-normed k, [step][head][d]
  float* beta = nullptr;             // [r*h] sigmoid
  float* g = nullptr;                // [h] softplus(alpha + dt_b) * a (after the optional clamp)
  float* core = nullptr;             // [h*v] delta-net output of the last update (before the gate)
};
// One token. conv_state [channels][3] and state [h][d][d] (see layout above) are updated in place; out [h*v] is the input of
// wo: rms_norm_per_head(core * silu(gate_in)) * ssm_norm. The three updates per head: decay g only on the first, q only on
// the last (the graph pads q in front and g behind with zeros; ggml still multiplies the state by expf(0) = 1, skipped here
// because x*1 == x), v padded with zeros to d, read scale 1/sqrtf(d).
void gdp_step(const GdpDims& dm, const GdpWeights& w, float* conv_state, float* state, const GdpIn& in, float* out,
              GdpTrace* tr = nullptr);
// ggml_ssm_conv for d_conv = 4 and one token (ops.cpp 10077-10128; GCC turns the 4-term loop into rounded products added in
// order, no fusion, verified in the compiled library), then the state shift. out may not alias cur.
void conv4_step(float* conv_state, const float* cur, const float* conv_w, float* out, int channels);
// One update of ggml_gated_delta_net (ops.cpp 11449-11500, scalar gate) on one head: S *= expf(g); delta[j] = (v[j] -
// dot_f32(S[j], k)) * beta; S[j] = fma(k, delta[j], S[j]); out[j] = dot_f32(S[j], q) * (1/sqrtf(d)) when q != nullptr.
// rows = how many rows j to update (rows >= v are all-zero and stay zero when their v is the zero padding).
void delta_update(float* S, const float* q, const float* k, const float* v, float g, float beta, float* out, int d,
                  int rows);

// ---- MQA (nemochonk.cpp build_mqa 287-294, build_attn_mha flash path) ------------------------------------------------------
// One query head of ggml's CPU flash attention (ops.cpp flash_attn_ext_f16_one_chunk 8938): K and V are F16 rows (bits) of
// `dim` values at row_stride uint16 apart; q stays float32 (F16's vec_dot_type is F32 in this build); s = dot_f16_f32(K, q) *
// scale + mask; cells with mask == -inf are skipped (this is how the indexer's top-k mask makes the key set sparse); online
// softmax in ascending cell order; V accumulated with fused multiply-adds; out = VKQ / S.
// n_chunks > 1 mirrors the split-KV path (ops.cpp 9619-9654, taken for one token when n_kv >= 512, no kv_rows, and more than
// one thread): cells are cut into n_chunks ranges of ceil(n_kv / n_chunks) (n_chunks = the thread count), each is reduced
// alone, then the partials are merged in chunk order (ggml_flash_attn_ext_reduce_partials 9503). With n_chunks = 1 both
// paths give the same bits.
void mqa_head(const float* q, const uint16_t* k, const uint16_t* v, size_t row_stride, int dim, const float* mask, int n_kv,
              float scale, float* out, int n_chunks = 1);
// One chunk of that: cells [c0, c1) of one query head reduced alone (ggml flash_attn_ext_f16_one_chunk), giving the running
// max M, the sum S and the unnormalised VKQ in vkq[dim] (M = -inf, S = 0, vkq = 0 when every cell is masked). mqa_head is
// built from it; it is exposed for the parity test of the GPU partial kernel (src/kernels/defs/nc_attn_part.cpp).
void mqa_chunk(const float* q, const uint16_t* k, const uint16_t* v, size_t row_stride, int dim, const float* mask, int c0,
               int c1, float scale, float& M, float& S, float* vkq);

// ---- lightning indexer (nemochonk.cpp build_indexer_mask 321-352) ------------------------------------------------------
// ggml_lightning_indexer (ops.cpp 12948): score[c] = sum over heads h ascending of fmaf(max(dot_f32(q_h, k_c), 0), w[h],
// score) (the compiled op fuses this), then + mask[c]. q [heads][dim], keys [n_kv][dim] as floats (the F16 cache values),
// w [heads] already scaled by 1/sqrtf(dim*heads) (ggml_scale of indexer_proj x), mask [n_kv] (F16 values).
void indexer_scores(const float* q, int heads, int dim, const float* keys, int n_kv, const float* w, const float* mask,
                    float* score);
// ggml_top_k (ops.cpp 8881): indices 0..n-1, std::partial_sort of the first k with data[a] > data[b], then the first two
// swapped ("the order is not important"). Equal scores fall where libstdc++'s heap puts them; this calls the same algorithm.
void top_k(const float* x, int n, int k, int32_t* idx);
// top-k mask (ops.cpp top_k_mask 11911, and build_top_k_mask's fill/set_rows/add, which gives the same values): every cell
// -inf except the picked ones, which keep the original mask value. Picks outside [0, n_kv) are ignored.
void top_k_mask(const float* mask, int n_kv, const int32_t* picks, int n_picks, float* out);

// ---- router (llama-graph.cpp build_moe_ffn 2439+) -------------------------------------------------------------------------
struct RouterCfg {
  int n_expert = 512;
  int n_used = 10;
  bool bias_on_logits = false;       // router_bias_space == "logit" (this model's params.json says "score")
  bool norm_w = true;                // expert_weights_norm (NORMALIZED_SIGMOID)
  float norm_eps = 0.0f;             // hparams.expert_weights_norm_eps (not loaded for nemochonk: 0 -> clamp the sum)
  float scale = 3.16f;               // expert_weights_scale (applied when != 0 and != 1)
};
// probs = sigmoid(logits); selection = (bias_on_logits ? logits : probs) + bias (bias may be null); ids = ggml_argsort_top_k
// = std::sort of 0..n-1 with data[a] > data[b] (unstable: ties fall where libstdc++'s introsort puts them, mirrored by the
// same call), first n_used; weights = probs[ids]; when norm_w: sum (double accumulation, float result), then sum + eps when
// eps > 0 else max(sum, 6.103515625e-5), w /= sum; then w *= scale.
void route(const RouterCfg& cfg, const float* logits, const float* bias, int32_t* ids, float* weights);
// ggml_argsort DESC (ops.cpp 8813): full std::sort of the indices, data[a] > data[b].
void argsort_desc(const float* x, int n, int32_t* idx);

// ---- FFN pieces ------------------------------------------------------------------------------------------------------
// LLM_FFN_RELU_SQR with build_relu_clamp (llama-graph.cpp 2214): limit > 0: x = tanhf(x * (1/limit)) * limit; then
// relu (x > 0 ? x : 0); then x*x. limit = hparams.relu_clamp (16).
void relu2_clamp(const float* x, float* y, size_t n, float limit);

// A matrix-vector product y = W x (y has rows() values). The reference plugs in its own products (float, ggml-quantised,
// kernel emulation); DenseF32 is the plain F32 one with ggml's vec_dot_f32 order (what mul_mat does for one token).
struct MatVec {
  virtual ~MatVec() = default;
  virtual int64_t rows() const = 0;
  virtual int64_t cols() const = 0;
  virtual void mul(const float* x, float* y) const = 0;
};
// The same for a stack of experts: y = W_e x.
struct ExpertMatVec {
  virtual ~ExpertMatVec() = default;
  virtual int64_t rows() const = 0;
  virtual int64_t cols() const = 0;
  virtual void mul(int expert, const float* x, float* y) const = 0;
};
struct DenseF32 final : MatVec {
  const float* w; int64_t r, c;
  DenseF32(const float* w_, int64_t rows_, int64_t cols_) : w(w_), r(rows_), c(cols_) {}
  int64_t rows() const override { return r; }
  int64_t cols() const override { return c; }
  void mul(const float* x, float* y) const override;
};
struct DenseF32Experts final : ExpertMatVec {
  const float* w; int64_t r, c;      // w[e][r][c]
  DenseF32Experts(const float* w_, int64_t rows_, int64_t cols_) : w(w_), r(rows_), c(cols_) {}
  int64_t rows() const override { return r; }
  int64_t cols() const override { return c; }
  void mul(int expert, const float* x, float* y) const override;
};

// Dense / shared-expert FFN (build_ffn with LLM_FFN_RELU_SQR, no gate): y = down(relu2_clamp(up x)).
void relu2_ffn(const MatVec& up, const MatVec& down, const float* x, float* y, float limit);

// Latent MoE block (nemochonk.cpp build_moe 296-319): logits = gate_inp routed; latent = latent_down routed; route; every
// picked expert e: down_e(relu2_clamp(up_e latent)) * w_e, summed in pick order (e0 + e1, + e2, ...); RMS norm (rms_eps) *
// routed_norm; out = shared_ffn(x) + latent_up(latent').  x feeds the shared expert, routed the router and latent_down
// (the shortcut read, or x itself when the layer has no ffn_pre_exp_norm read).
struct LatentMoe {
  const MatVec* gate_inp = nullptr;      // {n_embd} -> {n_expert}
  const float* exp_probs_b = nullptr;    // {n_expert} or null
  const MatVec* latent_down = nullptr;   // {n_embd} -> {latent}
  const ExpertMatVec* up_exps = nullptr;     // {latent} -> {ff}
  const ExpertMatVec* down_exps = nullptr;   // {ff} -> {latent}
  const float* routed_norm = nullptr;    // {latent}
  const MatVec* latent_up = nullptr;     // {latent} -> {n_embd}
  const MatVec* up_shexp = nullptr;      // {n_embd} -> {ff_shared}
  const MatVec* down_shexp = nullptr;    // {ff_shared} -> {n_embd}
  RouterCfg router;
  float relu_limit = 16.0f;
  float rms_eps = 1e-5f;
};
struct MoeTrace {
  std::vector<int32_t> ids;
  std::vector<float> weights;
  std::vector<float> latent;             // the routed latent sum before its norm
};
void latent_moe(const LatentMoe& m, const float* x, const float* routed, float* out, MoeTrace* tr = nullptr);

}  // namespace rue::ref::nc
