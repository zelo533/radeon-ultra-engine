// DFlash2 block drafter, CPU reference (rue::draft). The exact computation of llama.cpp b344b48 (src/models/dflash.cpp,
// dflash2.cpp, common/speculative.cpp draft_dflash2) with the arithmetic of its CPU backend (the activation of every product is
// quantised to the weight's vec_dot_type and multiplied as ggml does, src/ref/ggml_math.hpp). Where docs/DESIGN-windows.md 7.2
// and the source differ, the source is followed; the differences are listed in README-dflash2.md.
//
//   weights  = Dflash2Weights::load(drafter.gguf, target weights shard)   (the drafter has no embedding and no output head:
//                                                                         it uses the target's token_embd and output.weight)
//   drafter  = Dflash2(*weights, options)
//   state    = drafter.new_state()
//   drafter.inject(state, taps, n, pos0)     committed rows: taps [n][5][2048] of the target positions pos0 .. pos0+n-1
//   fc = drafter.forecast(state, anchor, pos)   the block [anchor, mask x 7] at positions pos .. pos+7 (pos == state.n_pos)
//
// Licence: llama.cpp is MIT (Copyright (c) 2023-2026 The ggml authors); the algorithm is read from its source, the code is ours.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf/gguf.hpp"

namespace rue::draft {

constexpr int kMaxBlock = 32;     // most rows a forecast can hold (the drafter's own block is 8 rows: Dflash2Config::block_size; the studies ask for more)
constexpr int kMaxTopK = 16;      // selector candidates per row

// A weight matrix as stored in a GGUF file: n rows of k elements (dims [k, n]), rows contiguous.
struct Mat {
  gguf::Type type = gguf::Type::F32;
  int64_t k = 0, n = 0;
  const uint8_t* data = nullptr;
  size_t row_bytes = 0;
  size_t bytes() const { return row_bytes * static_cast<size_t>(n); }
};

struct Dflash2Config {
  int n_layer = 5, n_embd = 2048, n_ff = 6144, n_head = 16, n_kv = 2, head_dim = 128;
  int block_size = 8, conv_kernel = 2, conv_group = 16, rank = 256, top_k = 16, window = 2048, n_tap = 5;
  float eps = 1e-6f, rope_base = 1e7f;
  int mask_token = 248077;
  int n_vocab = 248320;
  bool causal = true;
  std::vector<int> target_layers;   // 20 24 28 32 36: the blocks whose attention input is the tap
};

struct Dflash2Layer {
  std::vector<float> attn_norm, ffn_norm, q_norm, k_norm;   // F32
  std::vector<float> attn_conv_base, ffn_conv_base;         // [2 sides][kernel][n_embd] as stored: c + n_embd * (tap + kernel * side)
  Mat wq, wk, wv, wo, gate, up, down, attn_conv_proj, ffn_conv_proj;
};

struct Dflash2Weights {
  Dflash2Config cfg;
  std::vector<Dflash2Layer> layers;
  Mat fc, sel_hidden, sel_pred, sel_succ;
  std::vector<float> enc_norm, out_norm;
  Mat embd, head;                                  // the target's token_embd (BF16) and output.weight (Q6_K)
  std::unique_ptr<gguf::File> drafter_file, target_file;   // keep the maps alive (null for synthetic weights)
  std::vector<std::vector<float>> owned;           // storage of synthetic weights

  static std::unique_ptr<Dflash2Weights> load(const std::string& drafter_path, const std::string& target_path);

  // bytes read per call, by tensor group (the cost drivers of the GPU design)
  struct Cost { std::string what; size_t inject_bytes = 0, forecast_bytes = 0; };
  std::vector<Cost> cost() const;
};

struct Dflash2Options {
  int threads = 16;
  bool kv_f16 = true;       // llama.cpp stores K and V of the drafter in an F16 cache: round them the same way
  float noise_g = 0;        // test hook: multiply the fused context vector g (inject) by 1 + noise_g * u, u in [-1, 1) (noise-floor experiment)
  bool bf16_act = true;     // BF16 weights take the activation rounded to BF16 (ggml's vec_dot_type); false = float32 activation
};

// Per-sequence drafter state: the K/V ring of committed rows (the injected context).
struct Dflash2State {
  int ring = 2048;
  std::vector<std::vector<float>> k, v;    // per layer [ring][n_kv][head_dim], already rounded to F16 when kv_f16
  int64_t n_pos = 0;                       // committed positions: 0 .. n_pos-1 have been injected
};

struct Forecast {
  // rows 1..7 (row 0 is the anchor and proposes nothing)
  int32_t cand[kMaxBlock][kMaxTopK] = {};         // candidate token ids of the row, descending logit (ties: lower id first)
  float logit[kMaxBlock][kMaxTopK] = {};          // their logits (the target's output head on the drafter's hidden state)
  float score[kMaxBlock][kMaxTopK][kMaxTopK] = {}; // score[r][a][b]: candidate b of row r given candidate a of row r-1 (row 1: all a equal)
  int32_t choice[kMaxBlock] = {};                 // index b chosen by the walk
  int32_t token[kMaxBlock] = {};                  // proposed token id of row r (r = 1..7)
  float conf[kMaxBlock] = {};                     // 1 / sum_b exp(score[b] - score[chosen]) = max softmax of the row
};

struct ForecastDebug {                            // optional: intermediate values for comparisons
  std::vector<float> layer_out;                   // [n_layer][8][n_embd] residual after each layer (l_out)
  std::vector<float> hn;                          // [8][n_embd] result_norm
  std::map<std::string, std::vector<float>> nodes0;   // layer 0 intermediates under llama.cpp's node names (inp_noise_embd, noise_norm-0, ...)
};

// ---- measurement hooks (studies only; the engine does not use them) ----------------------------------------------------------------
// A subset of the target's output head rows (the card's shortlist): ids ascending, rows gathered into `store` (Q6_K rows as in the file).
struct HeadSet {
  std::vector<int32_t> ids;
  std::vector<uint8_t> store;
  Mat mat;
  static HeadSet gather(const Mat& head, std::vector<int32_t> ids);   // ids sorted ascending, distinct
};

struct ForecastOpts {
  int rows = 0;                          // block rows including the anchor row (0 = Dflash2Config::block_size); at most kMaxBlock
  int64_t block_pos = -1;                // position of the anchor row (-1 = st.n_pos); the committed cells stay 0 .. st.n_pos - 1 (a larger value leaves a gap)
  const HeadSet* head = nullptr;         // restricted head (null: all 248,320 rows)
  std::vector<int32_t> extra_ids;        // further head rows read in this call (the card's recent-token ring); only with `head`
  const int32_t* truth = nullptr;        // optional [rows - 1]: the tokens at positions block_pos + 1 .. block_pos + rows - 1 (fills Forecast::rewalk)
  std::vector<float>* blk_kv = nullptr;  // out: K then V of the block rows after the F16 rounding, [2][n_layer][rows][n_kv * head_dim]
};

struct Rewalk {                          // the selector walk redone after a verification that ended with a token other than the walk's
  int32_t token[kMaxBlock][kMaxBlock] = {};   // token[a][r]: proposal of row r (r >= a + 2) when the first a proposals were accepted and the next token is `truth[a + 1]`
  float conf[kMaxBlock][kMaxBlock] = {};
};

class Dflash2 {
 public:
  Dflash2(const Dflash2Weights& w, const Dflash2Options& o = {});
  ~Dflash2();
  Dflash2State new_state() const;
  // taps: n rows of [n_tap][n_embd] floats (the five tap vectors of one target position, concatenated), positions pos0 .. pos0+n-1.
  // pos0 must equal state.n_pos (rows are committed in order).
  void inject(Dflash2State& st, const float* taps, int n, int64_t pos0, ForecastDebug* dbg = nullptr);   // dbg: inp_g_embeddings, Kcur_injected-l, Vcur_injected-l
  // The draft block at positions pos .. pos+7 for the anchor token (the last committed token, not yet in the context).
  // The state is not modified (the provisional block rows live in scratch). pos must equal state.n_pos.
  Forecast forecast(const Dflash2State& st, int anchor, int64_t pos, ForecastDebug* dbg = nullptr) const;
  // The study form: one transformer pass, one Forecast per mask of allowed ids (masks null / empty: one forecast with the head of `o`).
  // A mask restricts the candidates (and so the walk) to those ids; it needs the full head (o.head == null).
  std::vector<Forecast> forecast_multi(const Dflash2State& st, int anchor, const ForecastOpts& o, const std::vector<const uint8_t*>& masks = {},
                                       Rewalk* rewalk = nullptr, ForecastDebug* dbg = nullptr) const;
  const Dflash2Weights& weights() const { return w_; }

 private:
  struct Impl;
  const Dflash2Weights& w_;
  std::unique_ptr<Impl> p_;
};

}  // namespace rue::draft
