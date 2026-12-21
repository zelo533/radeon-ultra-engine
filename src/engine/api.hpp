// Radeon Ultra Engine: the token-level interface of an inference engine.
//
// Everything above this line of the stack (chat format, HTTP server, command-line tools, benchmarks) talks to an
// engine through these two classes and never to a concrete implementation. There are two implementations:
//
//   make_ref_engine()   the CPU reference (src/ref): slow, used for correctness work and as a stand-in
//   make_gpu_engine()   the Vulkan engine (src/engine): the product
//
// Tokens are model token ids. Text, chat templates and stop strings are not this layer's business.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>

namespace rue::engine {

// Resolved sampling settings (the caller has already applied defaults).
struct SamplingParams {
  float temperature = 0.0f;        // 0 = greedy (argmax, ties to the lowest id); the other fields are then ignored
  float top_p = 1.0f;
  int top_k = 0;                   // 0 = no top-k limit (an engine may refuse or fall back to a slower path above 20)
  float presence_penalty = 0.0f;
  float frequency_penalty = 0.0f;
  float repetition_penalty = 1.0f;
  float min_p = 0.0f;              // > 0: drop tokens below min_p x the top probability (after top_p); 0 = off
  uint64_t seed = 0;               // same seed + same prompt + same engine build = same tokens
};

enum class StopReason {
  MaxTokens,     // the requested number of tokens was produced
  StopToken,     // the model produced an end-of-turn / end-of-text token (reported in GenerateResult::stop_token)
  Cancelled,     // the token callback returned false
  ContextFull,   // the context window is full
};

struct GenerateResult {
  StopReason reason = StopReason::MaxTokens;
  int32_t stop_token = -1;         // StopToken only; the stop token is NOT delivered through the callback
  int n_tokens = 0;                // tokens delivered through the callback
};

// Counters of the most recent set_prompt() / generate() pair of a session.
struct RunStats {
  int prompt_tokens = 0;           // tokens the session holds after set_prompt()
  int cached_tokens = 0;           // of those, kept from the session's previous content (not recomputed)
  int generated_tokens = 0;
  double prompt_ms = 0.0;          // wall time of set_prompt()
  double generation_ms = 0.0;      // wall time of generate()
  int draft_tokens = 0;            // drafted tokens proposed to the model (0 for engines that do not draft)
  int draft_accepted = 0;
};

// One sequence: the model state of one conversation. A session is used by one thread at a time.
class Session {
 public:
  virtual ~Session() = default;

  // After this call the model has read exactly `tokens`. The longest common prefix with what the session already
  // holds is kept when the engine can keep it (reuse_prefix = false forces a full re-read). `on_progress(done, total)`
  // may be empty; returning false from it cancels: the session then holds a valid shorter prefix of `tokens` and the
  // call returns false. Throws rue::Error when the tokens cannot fit the context window.
  virtual bool set_prompt(std::span<const int32_t> tokens, bool reuse_prefix,
                          const std::function<bool(int done, int total)>& on_progress) = 0;

  // Decodes up to max_tokens tokens that continue the session's content, appending them to it. `on_tokens` receives
  // the new tokens in order, one or more per call (an engine that verifies several drafted tokens per pass delivers
  // them together); returning false stops after the delivered ones. Stop tokens end the generation and are not delivered.
  virtual GenerateResult generate(const SamplingParams& sampling, int max_tokens,
                                  const std::function<bool(std::span<const int32_t>)>& on_tokens) = 0;

  virtual int n_tokens() const = 0;          // tokens the session currently holds
  virtual RunStats stats() const = 0;
  virtual void reset() = 0;                  // forget everything
};

class Engine {
 public:
  virtual ~Engine() = default;
  virtual std::string name() const = 0;          // for logs and receipts: "ref-ggml", "ref-float", "gpu"
  virtual int context_length() const = 0;        // tokens a session can hold
  virtual bool is_stop_token(int32_t token) const = 0;
  virtual std::unique_ptr<Session> new_session() = 0;
};

struct EngineOptions {
  std::string model;               // weights GGUF (RUE_MODEL when empty)
  std::string ngram;               // n-gram table GGUF (RUE_NGRAM when empty)
  int context = 65536;             // tokens (GPU engine: at most 131,072)
  std::string offload = "auto";    // GPU engine, qwen4: weights that do not fit the card: "auto" (the routed experts of the last layers stay in system memory, as many as are missing), "off" (refuse) or N = MiB of experts to keep there (RUE_OFFLOAD)
  std::string kv = "auto";         // GPU engine: attention cache "f16", "q8" or "auto" (= f16; RUE_KV when "auto")
  int threads = 0;                 // host threads, 0 = automatic
  std::string ref_mode = "ggml";   // CPU reference only: "ggml" (llama.cpp's arithmetic) or "float"
  // Drafting, GPU engine only. "none" = plain decode. "mtp", "dflash2", "copy", "auto" (MTP in thinking text, DFlash2 in the answer, copy on long matches).
  std::string draft = "none";
  std::string drafter;             // the DFlash2 drafter GGUF (RUE_DRAFTER, or Qwen4-35B-A3B-DFlash2-Q8_0.gguf in RUE_DRAFTER_DIR, when empty); "auto" drafts without it
  int window_rows = 0;             // GPU engine, drafting: the widest verification window in rows (1..16); 0 = RUE_WINDOW_ROWS, else the built-in default
};

std::unique_ptr<Engine> make_ref_engine(const EngineOptions& options);
std::unique_ptr<Engine> make_gpu_engine(const EngineOptions& options);

}  // namespace rue::engine
