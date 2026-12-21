// CPU reference forward pass of Mistral 5 Nano (GGUF architecture "nemochonk"): the model specification in code for the
// second model family (research/m5n/DESIGN.md, work package W2-ref). step(state, token) -> logits follows llama.cpp
// 77ea610b2 src/models/nemochonk.cpp (https://github.com/ggml-org/llama.cpp at that commit) line by line, with the operations of nc_ops.hpp.
//
// The weights file is mapped read-only (gguf::File, mmap); nothing of it is copied into anonymous memory. Every product
// reads the mapped bytes directly, so the resident set is the page cache of the touched tensors plus the small state.
//
// Two arithmetic modes for the weight-times-activation products (everything else is identical):
//   Mode::Float  exact decoded weights (BF16 and MXFP4 values are exact in float32) x float32 activations, 16 fused lanes
//                summed in double: the clean mathematical definition
//   Mode::Ggml   what llama.cpp's CPU backend does on the box (Zen 5, AVX512-BF16, oracle run with --no-repack):
//                BF16 weights: the activation is rounded to BF16, ggml_vec_dot_bf16 (2 x vdpbf16ps, reduce into a double);
//                MXFP4 experts: the activation is quantised to Q8_0 (quantize_row_q8_0), ggml_vec_dot_mxfp4_q8_0 of the x86
//                AVX2 build (pairs of blocks into two 8-lane accumulators, hsum_float_8);
//                F32 weights (router, indexer projection, hyper-connection vectors): ggml_vec_dot_f32.
//   (Act32, the card's rounding, comes with the card engine.)
// The F16 attention cache and the flash-attention split (n_kv padded to 256, split-KV over attn_threads chunks once
// n_kv >= 512) are the oracle's in both modes; attn_threads must equal the oracle's --threads for bit equality there.
//
// Tap names follow llama.cpp's graph node names so that oracle_acts dumps convert by name (nc_dump.hpp): a node "X-N" of
// layer N is the tap "LN.X", a node without a layer keeps its name. Taps (all float32 unless noted):
//   embd [3072]                             token embedding row
//   LN.attn_norm [3072]                     read of the streams for the mixer (hc_attn_read, attn_norm)
//   LN.moe_routed [3072]                    MoE layers: read for the router and latent (hc_moe_read, ffn_pre_exp_norm)
//   LN.gdp_core [1536] / LN.gdp_out [1536]  GDP layers: delta-net output of the last update / normed gated output (wo input)
//   LN.idx_k [128]                          MQA layers: normed indexer key of the token (what goes to the cache)
//   LN.kqv_out [4096]                       MQA layers: attention output of the 16 heads (wo input)
//   LN.attn_out [3072]                      mixer output (after wo)
//   LN.attn_streams [3 x 3072]              streams after the mixer write (element e of stream s at e*3 + s)
//   LN.ffn_norm [3072]                      read for the FFN (hc_ffn_read, ffn_norm)
//   LN.ffn_moe_logits [512], LN.ffn_moe_topk [10] (i32), LN.ffn_moe_weights_scaled [10] (after norm and scale),
//   LN.ffn_moe_out [768] (routed sum before ffn_routed_norm)
//   LN.ffn_out [3072]                       FFN / MoE output
//   LN.l_out [3 x 3072]                     streams after the block
//   result_norm [3072], result_output [262144]
// MTP (draft_step): the same names with layer 40 (L40.*) plus L40.eh_proj [3072], L40.h_out [3072].
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "ref/nc_ops.hpp"
#include "ref/ref.hpp"

namespace rue::gguf { class File; }

namespace rue::ref::nc {

// ---- the model's dimensions, all read (and checked) from the file -------------------------------------------------------
struct Config {
  int n_layer = 0;              // trunk blocks (block_count - nextn_predict_layers)
  int n_layer_all = 0;          // block_count (with the MTP block)
  bool has_mtp = false;
  int n_embd = 0, n_head = 0, head_dim = 0, n_vocab = 0, n_stream = 3;
  int n_expert = 0, n_used = 0, latent = 0;
  int idx_heads = 0, idx_dim = 0, idx_top_k = 0;
  GdpDims gdp;
  float rms_eps = 0, ln_eps = 0, decay_min = 0, relu_limit = 16.0f;
  RouterCfg router;
  std::vector<int> n_ff, n_ff_exp, n_head_kv;   // per block (n_layer_all entries)
  bool is_gdp(int il) const { return n_head_kv[il] == 0; }
  bool is_moe(int il) const { return n_ff_exp[il] != 0; }
  bool has_ffn(int il) const { return n_ff[il] != 0 || n_ff_exp[il] != 0; }
  std::string describe() const;                 // one line per fact, for logs and the report
};
Config read_config(const gguf::File& f);         // throws rue::Error when the file is not a nemochonk model this code serves

struct Options {
  Mode mode = Mode::Ggml;
  int threads = 16;          // worker threads inside a step
  int attn_threads = 16;     // the oracle's thread count: split-KV chunks of the flash attention once n_kv >= 512 (1 = never split)
  int n_ctx = 4096;          // the oracle's context: n_kv = min(n_ctx, max(256, pad256(n_pos + 1)))
};

// ---- per-sequence state ---------------------------------------------------------------------------------------------
struct MqaCache {
  std::vector<uint16_t> k, v;     // F16 bits: [cell][256]
  std::vector<uint16_t> idx;      // F16 bits: [cell][128] normed indexer keys
};
struct State {
  int n_pos = 0;
  std::vector<int32_t> tokens;
  std::vector<std::vector<float>> conv;   // per trunk block: GDP [channels][3] (empty for MQA blocks)
  std::vector<std::vector<float>> S;      // per trunk block: GDP [h][d][d] (empty for MQA blocks)
  std::vector<MqaCache> attn;             // per trunk block (empty for GDP blocks)
};
struct MtpState {
  int n_pos = 0;
  MqaCache cache;
};

class Reference {
 public:
  static std::unique_ptr<Reference> load(const std::string& model, const Options& opts = {});
  ~Reference();
  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;

  const Config& config() const;
  const Options& options() const;
  void set_mode(Mode m);
  State new_state() const;

  // Consume one token at position state.n_pos; writes n_vocab logits (logits == nullptr and no taps: the output head is skipped).
  // h_nextn (optional, n_embd floats) receives result_norm, the input of the MTP block for the next position.
  // feed (optional): the streams after every block (tap LN.l_out) are replaced by feed->fill's values when it returns true.
  void step(State& st, int token, float* logits, Taps* taps = nullptr, float* h_nextn = nullptr, Feed* feed = nullptr);

  // The MTP block as a draft head (llama.cpp build_mtp): consumes token x and h (result_norm of the trunk at the previous
  // position, or h_out of the previous draft row), predicts the next token. Writes logits (may be null) and h_out (n_embd).
  MtpState new_mtp_state() const;
  void draft_step(MtpState& st, int token, const float* h_prev, float* logits, float* h_out, Taps* taps = nullptr);

 private:
  Reference();
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// The n_kv the oracle's cache reports for a sequence of n_cells cells (llama_kv_cache::get_n_kv: pad to 256, at least 256).
int padded_n_kv(int n_cells, int n_ctx);

// Dot products of the Ggml mode, exposed for the unit test.
float dot_bf16_ggml(const uint16_t* x, const uint16_t* y, size_t n);              // ggml_vec_dot_bf16 (AVX512-BF16 path)
float dot_bf16_emul(const uint16_t* x, const uint16_t* y, size_t n);              // the same without the instruction
bool have_bf16_instructions();                                                    // dot_bf16_ggml runs vdpbf16ps
float dot_mxfp4_q8_0_x86(const uint8_t* mxfp4_row, const uint8_t* q8_0_row, size_t n);   // ggml_vec_dot_mxfp4_q8_0 (AVX2 path)

}  // namespace rue::ref::nc
