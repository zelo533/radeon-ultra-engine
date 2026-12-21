// Radeon Ultra Engine: the Qwen4 chat format, natively (no template engine).
//
//   * build_chat_prompt(): messages + tools + reasoning effort -> the prompt text and token ids that llama.cpp's
//     server produces from the model's own chat template (tokenizer.chat_template, models/templates/Qwen4-35B-A3B.jinja).
//   * ChatStreamParser: generated text -> reasoning / content / tool call events (backend contract, src/server/README.md).
//
// The rules are documented in src/tok/README.md ("Chat format"). Both sides are validated against llama.cpp
// (oracle_batch chat) in tests/tok_model_test.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/common.hpp"
#include "json/json.hpp"
#include "server/backend.hpp"
#include "tok/tokenizer.hpp"

namespace rue::tok {

// A request the format cannot express or that llama.cpp's server refuses with a 400 (prefilling an assistant turn that
// has tool calls, two assistant messages at the end, unusable tool arguments, a malformed tool definition).
class ChatError : public Error {
 public:
  using Error::Error;
};

struct ChatOptions {
  // llama-server's default (--chat-input-special): the whole rendered prompt is tokenised with control-token
  // spellings recognised, so a user message containing "<|im_end|>" produces the real token. false: text that came
  // from the request (message content, reasoning, tool names, raw string arguments) is tokenised as plain text.
  bool special_in_messages = true;
  // The template knows the efforts off, low, high, xhigh only; llama.cpp's server refuses "medium". The default
  // maps Medium to the template's own default, high (what a request without any effort gets).
  server::Effort medium_is = server::Effort::High;
  // Only matters with special_in_messages = false: llama.cpp tokenises the effort word as request text when the client
  // named it (low, xhigh, an explicit high) and as template text when it is the template's default (high) or off.
  // The request has no way to say which, so high is taken as the default unless this is set.
  bool high_is_explicit = false;
  // llama.cpp quirk, on by default: when the last message is an assistant message with neither text nor reasoning
  // (a prefill of nothing) the prompt ends after the previous message, WITHOUT the assistant header.
  // false: treat it like a normal request (header and <think> appended).
  bool empty_prefill_quirk = true;
  // ChatFormat::build_prompt of the Qwen4 format only (the chat backend sets it): with special_in_messages = false the
  // effort word of the first line ("low", "xhigh", "high") is tokenised as template text, not as request text. It comes
  // from a closed set the client cannot extend, and as request text "set to low" would cost one token more than in
  // llama-server's default mode. build_chat_prompt() ignores it.
  bool effort_word_as_template = false;
};

struct ChatPrompt {
  std::string text;                 // the rendered prompt
  std::vector<Id> ids;              // its token ids
  std::string effort;               // "off" "low" "high" "xhigh": what the system line says
  bool prefill = false;             // the last assistant message is continued instead of a new turn started
  bool in_reasoning = false;        // generation starts inside the reasoning block (the prompt ends in an open <think>)
};

// Prompt text only (no tokenizer needed). `parts`, when given, receives the text split into template text (false) and
// text that came from the request (true), which is how llama.cpp tokenises with special_in_messages = false.
struct PromptPart {
  std::string text;
  bool from_request = false;
};
std::string render_chat_text(const server::ChatRequest& req, const ChatOptions& opt = {}, std::vector<PromptPart>* parts = nullptr,
                             bool* in_reasoning = nullptr, bool* prefill = nullptr);

ChatPrompt build_chat_prompt(const Tokenizer& tk, const server::ChatRequest& req, const ChatOptions& opt = {});

// jinja's `tojson` as llama.cpp implements it (", " and ": " separators, UTF-8 left as is, floats as Python's repr,
// unsigned integers above INT64_MAX wrap like llama.cpp's int64 conversion). Exposed for tests.
std::string tojson(const json::Value& v);
std::string float_repr(double v);

// What the model's text looks like when it is read back. The model writes (see README.md, "Reading the answer"):
//   [reasoning] </think> [content] [<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>]...
// The four marker tokens (</think>, <tool_call>, </tool_call>; `<think>` is only text) are recognised as TOKENS, like
// llama.cpp: the same spelling written with ordinary tokens is plain text.
enum class ChatEventKind { Reasoning, Content, ToolCall };
struct ChatEvent {
  ChatEventKind kind = ChatEventKind::Content;
  std::string text;               // Reasoning, Content: the delta (valid UTF-8, never cut inside a character)
  server::ToolCall call;          // ToolCall: name and arguments (id left empty)
};

// A streaming reader of what the model writes after the prompt: the interface of every chat format's reader
// (ChatFormat::make_stream_parser, chat_format.hpp). push() takes the generated ids (the end-of-turn token excluded),
// finish() releases what is held back; events as described for ChatStreamParser below.
class ChatReader {
 public:
  virtual ~ChatReader() = default;
  virtual void push(Id id, std::vector<ChatEvent>& out) = 0;
  void push(const Id* ids, size_t n, std::vector<ChatEvent>& out) { for (size_t i = 0; i < n; i++) push(ids[i], out); }
  // Text input for tests and tools: the marker spellings in the text count as markers.
  virtual void feed_text(std::string_view text, std::vector<ChatEvent>& out) = 0;
  virtual void finish(std::vector<ChatEvent>& out) = 0;
  virtual int n_calls() const = 0;
  virtual bool in_reasoning() const = 0;   // the next token belongs to the reasoning block (count reasoning_tokens with this)
};

// Streaming reader of what the model writes after the prompt of build_chat_prompt() (the Qwen4 format).
//   ChatStreamParser p(tk, prompt.in_reasoning, request.tools);
//   for each generated id (the end-of-turn token excluded):  p.push(id, events);   ... at the end: p.finish(events);
// * reasoning: leading white space dropped, ONE newline before </think> dropped, text up to finish() otherwise raw
//   (a generation that never closes the block is all reasoning).
// * content: leading white space dropped, trailing newlines before a tool call dropped, the rest raw; nothing the
//   model wrote is dropped (text after a tool call is content again).
// * tool call: emitted whole when its </function> (or </tool_call>) arrives. Argument values whose schema allows a
//   string stay strings, others are read as JSON (Python spellings True/False/None accepted); an unknown tool or
//   parameter is read without a schema (JSON if it parses, else string). A call cut before it is complete is dropped.
// Tolerant: any prefix of a generation gives well-formed events, and the events of a longer prefix extend those of a
// shorter one (text deltas only ever append).
class ChatStreamParser : public ChatReader {
 public:
  // tool_calls_allowed: false when the request says tool_choice "none"; without tools in the request <tool_call> is text.
  ChatStreamParser(const Tokenizer& tk, bool in_reasoning, const json::Value& tools = json::Value(), bool tool_calls_allowed = true);
  void push(Id id, std::vector<ChatEvent>& out) override;
  using ChatReader::push;
  // Text input for tests and tools: the marker spellings in the text count as markers.
  void feed_text(std::string_view text, std::vector<ChatEvent>& out) override;
  void finish(std::vector<ChatEvent>& out) override;
  int n_calls() const override;
  bool in_reasoning() const override;   // the next token belongs to the reasoning block (count reasoning_tokens with this)

  ChatStreamParser(ChatStreamParser&&) noexcept;
  ChatStreamParser& operator=(ChatStreamParser&&) noexcept;
  ~ChatStreamParser();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rue::tok
