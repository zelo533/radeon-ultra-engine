// Radeon Ultra Engine: a small HTTP/1.1 layer: an incremental request parser (testable without sockets), response
// serialisation, and a blocking socket connection with timeouts and disconnect detection.
#pragma once

#include <atomic>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace rue::server {

struct Header {
  std::string name;    // request headers: lower case
  std::string value;
};

struct HttpRequest {
  std::string method;
  std::string target;          // as sent
  std::string path;            // target without query
  std::string query;           // without '?'
  int version_minor = 1;       // HTTP/1.<minor>
  std::vector<Header> headers;
  std::string body;
  bool keep_alive = true;
  const std::string* header(std::string_view lower_name) const;   // first match, or nullptr
};

struct RequestLimits {
  size_t max_head_bytes = 64 * 1024;          // request line + headers
  size_t max_body_bytes = 64ull << 20;
  size_t max_target_bytes = 8192;
  size_t max_headers = 100;
};

// Feed bytes as they arrive. Handles Content-Length and chunked bodies, pipelining and Expect: 100-continue.
class RequestParser {
 public:
  enum class State { NeedMore, Done, Error };
  explicit RequestParser(const RequestLimits& limits = {});

  State feed(const char* data, size_t n);   // append and advance
  State state() const { return state_; }

  // Done: the parsed request (valid until next()).
  const HttpRequest& request() const { return req_; }
  HttpRequest take_request() { return std::move(req_); }
  // Error: what to answer. The connection must be closed after answering.
  int error_status() const { return err_status_; }
  const std::string& error_message() const { return err_msg_; }
  // True once (per request) when the head has been read, the body is still missing and the client asked for
  // "Expect: 100-continue"; the caller then sends "HTTP/1.1 100 Continue\r\n\r\n".
  bool take_continue();
  // After Done: forget that request and look at bytes already buffered (a pipelined request). Returns the new state.
  State next();
  bool has_buffered() const { return pos_ < buf_.size(); }
  size_t buffer_size() const { return buf_.size(); }   // bytes held (consumed requests are dropped by next())

 private:
  enum class Stage { Head, BodyFixed, ChunkSize, ChunkData, ChunkDataEnd, Trailers, Done, Error };
  State advance();
  bool parse_head(std::string_view head);
  bool fail(int status, std::string msg);
  bool read_line(std::string_view& line, size_t max_len, int status_if_long, const char* what);

  RequestLimits lim_;
  std::string buf_;
  size_t pos_ = 0;          // consumed prefix of buf_
  size_t scan_ = 0;         // Head stage: how far we have already looked for the blank line
  Stage stage_ = Stage::Head;
  State state_ = State::NeedMore;
  HttpRequest req_;
  size_t body_remaining_ = 0;   // BodyFixed / ChunkData
  size_t trailer_bytes_ = 0;
  size_t skipped_blank_ = 0;    // empty lines skipped before the request line (bytes), bounded by kMaxLeadingBlank
  static constexpr size_t kMaxLeadingBlank = 1024;
  bool continue_pending_ = false;
  int err_status_ = 0;
  std::string err_msg_;
};

const char* http_status_text(int status);

struct HttpResponse {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  std::vector<Header> headers;   // extra headers
};

// "HTTP/1.1 200 OK ... \r\n\r\n" + body. `close` adds "Connection: close"; otherwise keep-alive for 1.1 (and for
// 1.0 only when keep_alive_10 is set).
std::string serialize_response(const HttpResponse& r, int version_minor, bool close, bool keep_alive_10 = false);

// Blocking socket connection. One thread uses it at a time.
class Connection {
 public:
  Connection(int fd, std::string peer, const std::atomic<bool>* stopping);
  ~Connection();
  Connection(const Connection&) = delete;
  Connection& operator=(const Connection&) = delete;

  enum class Read { Data, Eof, Timeout, Error, Stopping };
  // Appends what arrives (at most 64 KiB) to `out`. Waits up to timeout_ms, in slices that notice a server stop.
  Read read_some(std::string& out, int timeout_ms);
  bool write_all(std::string_view data);    // false: the peer is gone or stopped reading (then gone() is true)
  bool gone();                              // peer closed/reset (cheap poll), a failed write, or the server stopping
  void shutdown_write();
  const std::string& peer() const { return peer_; }
  int fd() const { return fd_; }
  void set_write_timeout_ms(int ms) { write_timeout_ms_ = ms; }

 private:
  int fd_;
  std::string peer_;
  const std::atomic<bool>* stopping_;
  bool gone_ = false;
  int write_timeout_ms_ = 30000;
};

// Create a listening TCP socket (SO_REUSEADDR). Returns the fd and the bound port. Throws rue::Error.
int listen_tcp(const std::string& host, int port, int* bound_port);

}  // namespace rue::server
