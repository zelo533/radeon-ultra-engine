// Radeon Ultra Engine: a scripted backend for testing the wire protocol and the server's own overhead. It plays a
// fixed answer at a configurable tokens-per-second rate; there is no model behind it.
//
// Behaviour (see README.md):
//   * reasoning first when the request's effort is not Off (length scales with the effort), then the answer text
//   * the last message is a user message containing "tool" (any case), the request has tools and tool_choice is not
//     none, or tool_choice is required/named: a tool call with arguments made up from the tool's schema
//   * the last message is a tool result: a short text answer that quotes it
//   * the last user message starts with "echo: ": the answer is the rest of that message, verbatim
//   * the last user message starts with "echo-bytes: ": reasoning (if on) and answer are that text, one BYTE per token
//   * the last user message contains "[[dump]]": the answer is a JSON description of the ChatRequest as received
//   * max_tokens (reasoning tokens count), stop strings and cancellation are honoured
#pragma once

#include <string>
#include <vector>

#include "server/backend.hpp"

namespace rue::server {

struct DummyConfig {
  std::string model = "rue-dummy";
  int context = 131072;
  double tokens_per_second = 100;          // 0: no pacing, as fast as the server can go
  int answer_tokens = 120;                 // length of the default answer text
  int reasoning_tokens = 60;               // at effort Medium; Low x0.5, High x2, XHigh x3
  double prefill_tokens_per_second = 50000;   // simulated prompt reading speed (0: instant)
  double draft_accept_rate = 0.6;          // reported draft statistics: every token drafted, this share accepted
  int slots = 1;                           // for the per-slot prompt cache simulation
};

class DummyBackend final : public Backend {
 public:
  explicit DummyBackend(const DummyConfig& cfg);
  std::string model_name() const override { return cfg_.model; }
  int context_length() const override { return cfg_.context; }
  void generate(int slot, const ChatRequest& request, EventSink& sink) override;
  int count_prompt_tokens(const ChatRequest& request) override;

  // The ChatRequest as the backend received it, as JSON (what a "[[dump]]" request answers with).
  static json::Value describe(const ChatRequest& r);
  static std::string render_prompt(const ChatRequest& r);   // the text the token estimate and the cache use
  static int estimate_tokens(const std::string& text);      // ~ bytes / 4

 private:
  DummyConfig cfg_;
  std::vector<std::string> last_prompt_;    // per slot: simulates the slot's prompt cache
};

}  // namespace rue::server
