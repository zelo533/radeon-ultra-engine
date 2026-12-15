// CPU reference forward pass of Qwen4-35B-A3B (GGUF architecture qwen4exp) for our file: the model specification in
// code. step(state, token) -> logits is the definition of the model; every GPU kernel and the GPU engine are checked
// against it. Correctness is the only goal, speed just has to be tolerable.
//
// Three arithmetic modes for the weight-times-activation products (everything else is identical):
//   Mode::Float  decoded float32 weights x float32 activations: the clean mathematical definition
//   Mode::Ggml   what llama.cpp's CPU backend does: the activation vector is first quantised to the weight type's
//                vec_dot_type (Q8_0 / Q8_K / BF16 / F32) and multiplied in integers (ggml_math.hpp)
//   Mode::Act32  what the GPU kernels do (docs/DESIGN.md section 4): a product with QUANTISED weights (Q8_0, Q4_K, Q5_K, Q6_K,
//                IQ*) takes its input vector rounded to the act32 format (int8, one scale per 32 values, a32.hpp); products with
//                BF16 / F32 weights take the float32 activation; the attention query is rounded to F16 before the scores. Weights
//                are decoded floats, so a product equals the kernels' exact integer sums up to float rounding (~1e-7 of the sum
//                of |terms|); the rounding points are listed in src/ref/README.md and docs/TAPS.md.
// The names and layouts of the intermediate quantities ("taps") are documented in docs/TAPS.md.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <regex>
#include <string>
#include <vector>

namespace rue::ref {

enum class Mode { Float, Ggml, Act32 };
const char* mode_name(Mode m);
Mode parse_mode(const std::string& s);   // "float" | "ggml" | "act32"; throws rue::Error otherwise

struct Options {
  Mode mode = Mode::Ggml;
  int threads = 16;                 // worker threads inside a step
  double expert_cache_gb = 6.0;     // Float / Act32 mode: LRU cache of decoded routed-expert matrices
  // Act32 mode only: which BF16-weight kernels of the GPU round their float activation to BF16 first (the `rndbf` axis of
  // ple_proj, hc_head_down, hc_head_up). Bit 0 = ple_proj (the n-gram embedding), bit 1 =
  // hc_head_down (final mixer input xn), bit 2 = hc_head_up (final mixer lo). Default 0: float32 activations everywhere;
  // the default of the hyper-connection kernels for hc_head_up is bit 2 set (7 = what llama.cpp does).
  unsigned a32_rndbf = 0;
};

// ---- constants of the model (all read from the file, these are the values of our file) ---------------------------
constexpr int kLayers = 40;             // trunk layers; block 40 is the MTP block
constexpr int kEmbd = 2048;
constexpr int kStreams = 4;
constexpr int kVocab = 248320;
constexpr int kHcDim = kStreams * kEmbd;

// ---- taps: named intermediate values of one step ------------------------------------------------------------------
class Taps {
 public:
  // filter = ECMAScript regex matched with regex_search against the tap name; empty = every tap except the "heavy" ones
  // (names containing ".state_": the recurrent matrices, 2 MB each). A heavy tap is recorded only when the filter is non-empty
  // and matches it.
  explicit Taps(const std::string& filter = "");
  bool want(const std::string& name) const;
  void f32(const std::string& name, const float* p, const std::vector<int64_t>& shape);
  void i32(const std::string& name, const int32_t* p, const std::vector<int64_t>& shape);
  void clear() { entries.clear(); }

  struct Entry {
    std::string name;
    bool is_int = false;
    std::vector<int64_t> shape;      // file order, shape[0] is the fastest dimension
    std::vector<uint8_t> raw;        // little-endian float32 / int32 values
  };
  std::vector<Entry> entries;        // in execution order

 private:
  bool has_filter_ = false;
  std::regex re_;
};

// ---- per-sequence state ---------------------------------------------------------------------------------------------
struct AttnCache {                   // one attention layer (trunk layers 3, 7, ..., 39 and the MTP block)
  std::vector<uint16_t> k, v;        // F16 bits: [token][2 heads][256] after q/k-norm and RoPE (k), raw (v)
  std::vector<uint16_t> raw;         // F16 bits: [token][128] raw indexer key
  std::vector<uint16_t> pool;        // F16 bits: [block][128] pooled, normed, rotated indexer key (complete blocks only)
};

struct State {
  int n_pos = 0;                                // tokens consumed so far (= position of the next token)
  std::vector<int32_t> tokens;                  // token history
  std::vector<std::vector<float>> conv;         // 30 GDN layers: [8192 channels][3 columns] pre-conv history
  std::vector<std::vector<float>> S;            // 30 GDN layers: [32 heads][128 j][128 i] recurrent state (S[h][j][i])
  std::vector<float> ple_hist;                  // [8192 channels][9 columns] history of the PLE convolution
  std::vector<AttnCache> attn;                  // 10 trunk attention layers
};

// Test hook: when given to step(), the residual after the embedding, after the PLE injection and after every attention
// half and FFN half is replaced by the values a reference dump holds for that tap (names as in docs/TAPS.md) when fill()
// returns true. The taps still record what this code computed from the incoming value, so a comparison then shows the
// error of each block ALONE, without the error inherited from the layers before it.
struct Feed {
  virtual ~Feed() = default;
  virtual bool fill(const std::string& tap, float* dst, size_t n) = 0;
};

struct MtpState {                               // the MTP block's own cache (no recurrent state)
  int n_pos = 0;
  AttnCache cache;
};

class Reference {
 public:
  // model = weights shard (RUE_MODEL), ngram = n-gram table shard (RUE_NGRAM)
  static std::unique_ptr<Reference> load(const std::string& model, const std::string& ngram, const Options& opts = {});
  ~Reference();
  Reference(const Reference&) = delete;
  Reference& operator=(const Reference&) = delete;

  const Options& options() const;
  void set_mode(Mode m);
  void set_a32_rndbf(unsigned mask);       // Options::a32_rndbf
  State new_state() const;

  // Consume one token at position state.n_pos and write the 248,320 logits of the next token (logits == nullptr skips the
  // output head entirely unless taps are requested: the cheap way to feed a prompt).
  // taps (optional) receives every tap the filter wants; h_nextn (optional, 8192 floats) receives the trunk residual
  // after layer 39, before the final mixer (the input of the MTP block).
  void step(State& state, int token, float* logits, Taps* taps = nullptr, float* h_nextn = nullptr, Feed* feed = nullptr);

  // The MTP block (blk.40) as a draft head: the row at position q consumes the token x_q and h_{q-1} (the trunk residual
  // of the PREVIOUS position, 8192 floats, h_nextn of step) and predicts the token at q+1. Writes draft logits and the
  // block's own residual after its FFN (8192 floats, the h for the next draft row).
  MtpState new_mtp_state() const;
  void draft_step(MtpState& st, int token, const float* h_prev, float* logits, float* h_out, Taps* taps = nullptr);

  // statistics
  size_t resident_float_bytes() const;     // Float mode: decoded dense weights + cached experts

 private:
  Reference();
  struct Impl;
  std::unique_ptr<Impl> p_;
};

// ---- helpers shared by the program and the tests ---------------------------------------------------------------
std::vector<int32_t> read_token_file(const std::string& path);   // whitespace/comma separated ints, JSON array, or {"ids":[...]}

}  // namespace rue::ref
