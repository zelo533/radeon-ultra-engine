// Radeon Ultra Engine: the chat format of a model, behind one interface.
//
//   ChatFormat::build_prompt()        request -> prompt text and ids (what llama.cpp's server makes of the model's template)
//   ChatFormat::render_text()         the same text without a tokenizer (parts: template text versus request text)
//   ChatFormat::make_stream_parser()  generated ids -> reasoning / content / tool call events
//
// Two formats:
//   * Qwen4 (general.architecture qwen4exp): chat.hpp, unchanged (build_chat_prompt, render_chat_text, ChatStreamParser).
//   * Mistral (nemochonk, Mistral 5 Nano): chat_mistral.cpp, chat_mistral_parse.cpp, from the model's NemoChonk template
//     (the GGUF's tokenizer.chat_template) and llama.cpp's ministral_3 handler.
// The rules of both are in README.md ("Chat format", "Mistral 5 Nano chat format").
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "tok/chat.hpp"

namespace rue::tok {

class ChatFormat {
 public:
  virtual ~ChatFormat() = default;
  virtual const char* name() const = 0;   // "qwen4", "mistral"
  virtual std::string render_text(const server::ChatRequest& req, const ChatOptions& opt, std::vector<PromptPart>* parts = nullptr,
                                  bool* in_reasoning = nullptr, bool* prefill = nullptr) const = 0;
  virtual ChatPrompt build_prompt(const Tokenizer& tk, const server::ChatRequest& req, const ChatOptions& opt) const = 0;
  // The reader for the answer to `prompt` (built by build_prompt from `req`).
  virtual std::unique_ptr<ChatReader> make_stream_parser(const Tokenizer& tk, const ChatPrompt& prompt, const server::ChatRequest& req) const = 0;
  // Whether the request runs with the "thinking" sampling defaults (engine/chat_backend.hpp).
  virtual bool thinking(const server::ChatRequest& req) const = 0;
};

// The format of a model by its general.architecture: "qwen4exp" -> Qwen4, "nemochonk" -> Mistral. Throws ChatError for
// anything else.
std::unique_ptr<ChatFormat> make_chat_format(std::string_view architecture);
std::unique_ptr<ChatFormat> make_qwen4_chat_format();
std::unique_ptr<ChatFormat> make_mistral_chat_format();

// ---- the Mistral 5 Nano format (chat_mistral.cpp) ----------------------------------------------------------------
// The template's reasoning_effort for a request: low, high or max (the template knows no other value and no "off").
//   Low -> "low"; Medium -> opt.medium_is (default High) -> "high"; High -> "high"; XHigh (also "max") -> "max";
//   Off -> "high": llama.cpp drops "none"/"off" for this template, which then applies its default (high).
const char* mistral_effort(server::Effort e, server::Effort medium_is = server::Effort::High);
std::string render_mistral_text(const server::ChatRequest& req, const ChatOptions& opt = {}, std::vector<PromptPart>* parts = nullptr,
                                bool* in_reasoning = nullptr, bool* prefill = nullptr);
ChatPrompt build_mistral_prompt(const Tokenizer& tk, const server::ChatRequest& req, const ChatOptions& opt = {});

// What the model writes back (chat_mistral_parse.cpp):
//   [ [THINK] reasoning [/THINK] ] content [ [TOOL_CALLS]NAME[ARGS]{json} ]...
// The four markers are recognised as TOKENS ([THINK] only as the very first token of the answer). Like llama.cpp:
// * reasoning: raw (no white space dropped); it also ends at [TOOL_CALLS] (a call with tools, else content text).
// * content: leading white space dropped, the rest raw (trailing white space before a call kept).
// * tool calls (only when the request has tools and tool_choice is not "none"; otherwise the markers are text): NAME must be one of the request's tools;
//   the arguments are one JSON object, emitted when it closes. Calls follow each other directly; anything else after
//   a call, and an unknown tool name, ends the answer (the rest is dropped, as llama.cpp's parser does).
// Differences to llama.cpp: a call cut before its JSON closes is dropped (llama.cpp reports the partial arguments
// text); white space between [ARGS] and the JSON is accepted. `prefill_content`: the prompt continues an answer text,
// so the reader starts in the content and keeps its leading white space.
class MistralStreamParser : public ChatReader {
 public:
  MistralStreamParser(const Tokenizer& tk, bool in_reasoning, bool prefill_content, const json::Value& tools = json::Value(),
                      bool tool_calls_allowed = true);
  void push(Id id, std::vector<ChatEvent>& out) override;
  using ChatReader::push;
  void feed_text(std::string_view text, std::vector<ChatEvent>& out) override;
  void finish(std::vector<ChatEvent>& out) override;
  int n_calls() const override;
  bool in_reasoning() const override;

  MistralStreamParser(MistralStreamParser&&) noexcept;
  MistralStreamParser& operator=(MistralStreamParser&&) noexcept;
  ~MistralStreamParser() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rue::tok
