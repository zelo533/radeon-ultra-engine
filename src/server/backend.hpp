// Radeon Ultra Engine: the contract between the HTTP server and the inference engine.
//
// The server owns every wire format (OpenAI chat completions, Anthropic messages, SSE, errors). The backend knows
// nothing about HTTP or JSON request shapes: it receives a ChatRequest, produces events into an EventSink, and
// reports statistics when it finishes. See src/server/README.md for the full semantics; the short version:
//
//   * Backend::generate() is called on a server thread, blocks until the answer is complete, and is called for at
//     most one request per slot at a time (slot = 0 .. slots-1). Different slots may run in parallel.
//   * It must call EventSink::finish() exactly once before returning (the server turns a missing or repeated finish
//     and an escaped exception into an error answer, but a backend should not rely on that).
//   * Every sink call that emits returns false once the client has gone (or the server is shutting down): stop
//     generating, release the slot's state, call finish(Cancelled) and return. EventSink::cancelled() asks the same
//     question without emitting; poll it at least once per decoded token or per prompt-reading chunk.
//   * Backend::count_prompt_tokens() may be called concurrently with generate() and with itself; it must be
//     thread-safe (tokenizing is read-only) and must not touch GPU state.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "json/json.hpp"

namespace rue::server {

enum class Role { System, User, Assistant, Tool };
const char* role_name(Role r);

// How much the model should think. Off means "no reasoning block at all" (chat template with thinking disabled).
enum class Effort { Off, Low, Medium, High, XHigh };
const char* effort_name(Effort e);                       // "off" "low" "medium" "high" "xhigh"
std::optional<Effort> parse_effort(std::string_view s);  // also: none, minimal(=low), max(=xhigh); nullopt if unknown

struct ToolCall {
  std::string id;          // empty from the backend is fine: the server then makes one up (call_<hex> / toolu_<hex>)
  std::string name;
  json::Value arguments;   // normally a JSON object; a client's argument string that was not valid JSON arrives as a
                           // JSON string value; an empty argument string arrives as {}
};

struct ChatMessage {
  Role role = Role::User;
  std::string content;                // text only (array-of-parts and Anthropic blocks are flattened; see README)
  // Where the 2nd, 3rd, ... text part of an array content starts in `content` (byte offsets, only when the parts are
  // joined without separator). The Mistral format tokenises each part separately in plain-text mode, as llama.cpp does.
  std::vector<size_t> content_breaks;
  std::string reasoning;              // assistant: thinking text the client sent back (reasoning_content / thinking)
  std::vector<ToolCall> tool_calls;   // assistant
  std::string tool_call_id;           // tool: the id of the call this answers
  std::string name;                   // tool: optional tool name
};

enum class ToolChoiceMode { Auto, None, Required, Named };

struct Sampling {
  std::optional<double> temperature;        // unset: the engine's default
  std::optional<double> top_p;
  std::optional<int> top_k;
  std::optional<double> min_p;              // llama.cpp / vLLM extension; used by the Mistral sampling table only
  std::optional<double> presence_penalty;
  std::optional<double> frequency_penalty;
  std::optional<int64_t> seed;
};

struct ChatRequest {
  std::string model;                        // what the client asked for (may be empty); informational
  std::string request_id;                   // for logs
  std::vector<ChatMessage> messages;        // never empty; system messages are first-class: Anthropic "system" arrives as one
  json::Value tools;                        // null, or an array of {"type":"function","function":{name,description,parameters}}
  ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
  std::string tool_choice_name;             // when tool_choice == Named
  Effort effort = Effort::Medium;
  int reasoning_budget_tokens = -1;         // Anthropic thinking.budget_tokens, -1 when not given
  Sampling sampling;
  int max_tokens = -1;                      // -1: no limit from the client (the engine caps at the context)
  std::vector<std::string> stop;            // the backend applies these; the matched text is not emitted
  bool cache_prompt = true;                 // false: do not reuse the slot's cached prompt prefix
  bool stream = false;                      // informational (the backend emits the same events either way)
};

enum class FinishReason {
  Stop,        // end of turn, or a stop string matched
  Length,      // max_tokens reached (reasoning tokens count)
  ToolCalls,   // the answer ends in tool calls (the server also derives this when tool calls were emitted)
  Cancelled,   // the sink asked to stop (client gone, server shutting down)
  Error,
};
const char* finish_reason_name(FinishReason r);

enum class ErrorKind { Internal, InvalidRequest };   // for FinishReason::Error: 500 versus 400

struct Stats {
  int prompt_tokens = 0;        // all prompt tokens of this request, including the cached ones
  int cached_tokens = 0;        // of those, served from the slot's cache (not recomputed)
  int completion_tokens = 0;    // every generated token: reasoning + text + tool-call tokens
  int reasoning_tokens = 0;     // of those, the ones inside the reasoning block
  double prompt_ms = 0;         // time spent reading the (uncached) prompt
  double generation_ms = 0;     // time spent decoding
  int draft_tokens = 0;         // drafted (speculative) tokens proposed
  int draft_accepted = 0;       // of those, accepted
};

struct Finish {
  FinishReason reason = FinishReason::Stop;
  Stats stats;
  std::string stop_sequence;    // Stop: the stop string that matched, if any
  ErrorKind error_kind = ErrorKind::Internal;   // Error only
  std::string error_message;                    // Error only; safe to show to the client
};

class EventSink {
 public:
  virtual ~EventSink() = default;

  // Optional: the prompt has been read. Lets a streaming answer start (and report input tokens) before the first
  // generated token. Not calling it is fine.
  virtual bool prompt_done(int prompt_tokens, int cached_tokens) = 0;
  virtual bool reasoning(std::string_view text) = 0;    // delta of the reasoning block
  virtual bool content(std::string_view text) = 0;      // delta of the answer text
  virtual bool tool_call(ToolCall call) = 0;            // one whole call (not partial); call again for more
  virtual bool cancelled() = 0;                         // true once the client has gone or the server is stopping
  virtual void finish(const Finish& f) = 0;             // exactly once, last
};

class Backend {
 public:
  virtual ~Backend() = default;
  virtual std::string model_name() const = 0;           // id reported by /v1/models and echoed in answers
  virtual int context_length() const { return 0; }      // tokens, 0 = unknown (shown in /v1/models)
  virtual void generate(int slot, const ChatRequest& request, EventSink& sink) = 0;
  // Tokens the chat-templated prompt of this request would occupy (tools included, generation prompt included).
  virtual int count_prompt_tokens(const ChatRequest& request) = 0;
};

}  // namespace rue::server
