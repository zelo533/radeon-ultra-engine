// Radeon Ultra Engine: the wire formats. Request parsing (OpenAI chat completions, Anthropic messages) into the
// backend's ChatRequest, and Responders that turn the backend's events into OpenAI / Anthropic answers (plain JSON
// or server-sent events). Nothing here touches sockets: output goes through the small Output interface, so the
// formats are testable byte for byte.
#pragma once

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "json/json.hpp"
#include "server/backend.hpp"

namespace rue::server {

enum class Dialect { OpenAI, Anthropic };

// A request the server rejects, with the HTTP status and the error body fields.
class ApiException : public std::exception {
 public:
  ApiException(int status, std::string type, std::string message, std::string param = {})
      : status_(status), type_(std::move(type)), message_(std::move(message)), param_(std::move(param)) {}
  int status() const { return status_; }
  const std::string& type() const { return type_; }
  const std::string& message() const { return message_; }
  const std::string& param() const { return param_; }
  const char* what() const noexcept override { return message_.c_str(); }

 private:
  int status_;
  std::string type_, message_, param_;
};

[[noreturn]] void bad_request(std::string message, std::string param = {});   // 400 invalid_request_error

struct ApiConfig {
  Effort default_effort = Effort::Medium;   // when the request does not say
};

struct ParsedRequest {
  ChatRequest chat;
  bool stream = false;
  bool include_usage = false;     // OpenAI stream_options.include_usage
  bool omit_thinking = false;     // Anthropic thinking.display == "omitted"
};

// Throw ApiException (400) for anything the server cannot serve; rue::Error from the JSON accessors is turned into
// the same by the caller (see server.cpp) and is also fine to let escape.
ParsedRequest parse_openai_chat(const json::Value& body, const ApiConfig& cfg);
// for_count_tokens: max_tokens is not required.
ParsedRequest parse_anthropic_messages(const json::Value& body, const ApiConfig& cfg, bool for_count_tokens = false);

// Effort mappings (documented in README.md).
Effort effort_from_budget_tokens(int budget);            // Anthropic thinking.budget_tokens

// {"error":{...}} (OpenAI) or {"type":"error","error":{...}} (Anthropic)
std::string error_body(Dialect d, int status, std::string_view message, std::string_view type = {},
                       std::string_view param = {});
const char* error_type_for_status(Dialect d, int status);

// Statistics blocks (exposed for tests)
json::Value openai_usage_json(const Stats& s);
json::Value timings_json(const Stats& s);

std::string random_hex(size_t n);

struct Reply {
  int status = 200;
  std::string body;   // JSON
};

// Where streamed bytes go.
class Output {
 public:
  virtual ~Output() = default;
  virtual bool start_stream() = 0;            // send the HTTP head of a text/event-stream answer; false: peer gone
  virtual bool write(std::string_view sse) = 0;   // one or more complete SSE messages, delivered promptly
  virtual void end_stream() = 0;              // terminate the HTTP body
  virtual bool gone() = 0;                    // the client is gone or the server is stopping
};

struct ResponseMeta {
  std::string id;            // chatcmpl-... / msg_...
  int64_t created = 0;       // unix seconds (OpenAI)
  std::string model;
  std::string fingerprint = "rue";
};

class Responder : public EventSink {
 public:
  // After the backend returned: the plain answer (non-streaming) or an error answer when a stream had not started
  // yet. nullopt: the answer went out as a stream.
  virtual std::optional<Reply> take_reply() = 0;
  virtual bool finished() const = 0;
  virtual const Finish& result() const = 0;   // what the backend reported (valid once finished())
  // The backend did not finish properly (threw, or returned without finish()): complete the answer as an error.
  virtual void fail(ErrorKind kind, const std::string& message) = 0;
};

std::unique_ptr<Responder> make_openai_responder(const ResponseMeta& meta, bool stream, bool include_usage, Output& out);
std::unique_ptr<Responder> make_anthropic_responder(const ResponseMeta& meta, bool stream, bool omit_thinking,
                                                    Output& out);

}  // namespace rue::server
