// Radeon Ultra Engine: the HTTP server. Threads, sockets, slots, routing; the wire formats live in api.hpp and the
// engine behind backend.hpp.
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include "server/backend.hpp"

namespace rue::server {

struct ServerConfig {
  std::string host = "127.0.0.1";
  int port = 8080;                       // 0: pick a free port (see Server::port())
  std::string api_key;                   // empty: no authentication
  int slots = 1;                         // requests served at the same time; others wait their turn (FIFO)
  size_t max_body_bytes = 64ull << 20;   // request body limit, 413 beyond
  size_t max_head_bytes = 64 * 1024;     // request line + headers, 431 beyond
  int max_connections = 64;              // open connections; more get 503
  int idle_timeout_s = 120;              // a keep-alive connection waiting for its next request
  int request_timeout_s = 60;            // from the first byte of a request until it is complete (else 408)
  int write_timeout_s = 30;              // a client that stops reading a response is dropped after this
  Effort default_effort = Effort::Medium;   // reasoning effort when the request does not say
  std::string cors_origin;               // non-empty: answer OPTIONS and add Access-Control-Allow-Origin
  bool log_requests = true;              // one log line per request (no prompt text)
};

class Server {
 public:
  Server(const ServerConfig& cfg, Backend& backend);
  ~Server();
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  void start();       // bind and listen; throws rue::Error. After this port() is valid.
  int port() const;
  void run();         // serve until stop(); then cancel running requests and wait for them. Call start() first.
  void stop();        // ask run() to return; safe to call from a signal handler and from any thread

  // SIGINT/SIGTERM call stop() (a second signal exits at once), SIGPIPE is ignored. One server per process.
  static void install_signal_handlers(Server& server);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rue::server
