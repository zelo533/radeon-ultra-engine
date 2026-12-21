// Radeon Ultra Engine: the chat backend. Implements server::Backend on top of any Engine: chat prompt (src/tok) ->
// Session::set_prompt (prompt-cache reuse) -> Session::generate (sampling defaults) -> ChatStreamParser -> EventSink.
// Behaviour notes are in src/cli/README.md.
#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "engine/api.hpp"
#include "server/backend.hpp"
#include "tok/chat.hpp"
#include "tok/chat_format.hpp"
#include "tok/tokenizer.hpp"

namespace rue::engine {

// Sampling defaults when the client sends nothing (docs/MODEL.md section 10, the model card). One table, here.
struct SamplingDefaults {
  float temperature, top_p;
  int top_k;
  float presence_penalty, frequency_penalty, repetition_penalty;
  float min_p = 0.0f;
};
constexpr SamplingDefaults kThinkingDefaults{1.0f, 0.95f, 20, 0.0f, 0.0f, 1.0f};      // effort low / medium / high / xhigh
constexpr SamplingDefaults kNonThinkingDefaults{0.7f, 0.8f, 20, 1.5f, 0.0f, 1.0f};    // effort off
// Mistral 5 Nano (nemochonk), every effort: the model card's "Recommended sampling: temperature=1.0, top_p=1.0 and
// min_p=0.005" (mistralai/NemoChonk-Nano-95B-A7B-Preview README, revision 734979ee; the repo has no generation_config).
constexpr SamplingDefaults kMistralDefaults{1.0f, 1.0f, 0, 0.0f, 0.0f, 1.0f, 0.005f};

struct ChatBackendOptions {
  std::string model_name = "rue-qwen4";
  int slots = 1;
  // false (default): a client cannot inject control tokens (<|im_start|> ...) through message text. true = llama-server's
  // default behaviour (the whole rendered prompt is tokenised with control tokens recognised).
  bool special_in_messages = false;
  // The template knows off / low / high / xhigh only. Medium (an explicit "medium", and the server default) is rendered as:
  server::Effort medium_is = server::Effort::High;
  // general.architecture of the model: picks the chat format (tok::make_chat_format: qwen4exp -> Qwen4, nemochonk -> Mistral).
  std::string architecture = "qwen4exp";
};

// What a request did, for tools and tests (optional).
struct ChatTrace {
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> generated_ids;   // every token the engine delivered (the stop token is not one of them)
  SamplingParams sampling;              // as resolved
};

// The sampling a request resolves to: client fields over the defaults table above; temperature <= 0 means greedy.
// The Qwen4 tables have no min_p and ignore the client's (min_p stays 0 there: the qwen4 path is unchanged).
SamplingParams resolve_sampling(const server::ChatRequest& req, bool thinking);
SamplingParams resolve_sampling(const server::ChatRequest& req, const SamplingDefaults& d);

class ChatBackend : public server::Backend {
 public:
  // `tokenizer` must outlive the backend. One Session per slot is created on first use.
  ChatBackend(Engine& engine, const tok::Tokenizer& tokenizer, ChatBackendOptions options = {});
  std::string model_name() const override { return opt_.model_name; }
  int context_length() const override { return engine_.context_length(); }
  void generate(int slot, const server::ChatRequest& request, server::EventSink& sink) override;
  void generate_traced(int slot, const server::ChatRequest& request, server::EventSink& sink, ChatTrace* trace);
  int count_prompt_tokens(const server::ChatRequest& request) override;
  tok::ChatPrompt build_prompt(const server::ChatRequest& request) const;

 private:
  Session& session(int slot);
  Engine& engine_;
  const tok::Tokenizer& tk_;
  ChatBackendOptions opt_;
  std::unique_ptr<tok::ChatFormat> fmt_;
  std::mutex mu_;
  std::vector<std::unique_ptr<Session>> sessions_;
};

}  // namespace rue::engine
