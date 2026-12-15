#include "server/server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <mutex>
#include <thread>

#include "common/common.hpp"
#include "json/json.hpp"
#include "server/api.hpp"
#include "server/http.hpp"

namespace rue::server {

using json::Value;

namespace {

// ---- slots -----------------------------------------------------------------------------------------------------

class SlotPool {
 public:
  explicit SlotPool(int n) : busy_(static_cast<size_t>(n < 1 ? 1 : n), false) {}

  // Waits for a free slot in arrival order. Returns -1 when the client went away or the server is stopping.
  int acquire(Connection& c, const std::atomic<bool>& stopping) {
    std::unique_lock<std::mutex> lk(m_);
    Waiter w;
    q_.push_back(&w);
    for (;;) {
      if (q_.front() == &w) {
        for (size_t i = 0; i < busy_.size(); ++i) {
          if (!busy_[i]) {
            busy_[i] = true;
            q_.pop_front();
            cv_.notify_all();
            return static_cast<int>(i);
          }
        }
      }
      cv_.wait_for(lk, std::chrono::milliseconds(100));
      if (stopping.load() || c.gone()) {
        for (auto it = q_.begin(); it != q_.end(); ++it) {
          if (*it == &w) {
            q_.erase(it);
            break;
          }
        }
        cv_.notify_all();
        return -1;
      }
    }
  }

  void release(int slot) {
    std::lock_guard<std::mutex> lk(m_);
    busy_[static_cast<size_t>(slot)] = false;
    cv_.notify_all();
  }

 private:
  struct Waiter {};
  std::mutex m_;
  std::condition_variable cv_;
  std::vector<bool> busy_;
  std::deque<Waiter*> q_;
};

struct SlotLease {
  SlotPool& pool;
  int slot;
  ~SlotLease() {
    if (slot >= 0) pool.release(slot);
  }
};

// ---- SSE output ------------------------------------------------------------------------------------------------

class SseOutput final : public Output {
 public:
  SseOutput(Connection& c, int version_minor, bool keep_alive, const std::string& cors_origin)
      : c_(c), chunked_(version_minor >= 1), keep_alive_(keep_alive), cors_(cors_origin) {}

  bool start_stream() override {
    std::string h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\n"
                    "X-Accel-Buffering: no\r\nServer: rue\r\n";
    if (chunked_) h += "Transfer-Encoding: chunked\r\n";
    h += (chunked_ && keep_alive_) ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
    if (!cors_.empty()) h += "Access-Control-Allow-Origin: " + cors_ + "\r\n";
    h += "\r\n";
    started_ = true;
    return c_.write_all(h);
  }

  bool write(std::string_view sse) override {
    if (sse.empty()) return true;
    if (!chunked_) return c_.write_all(sse);
    char hdr[24];
    int n = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", sse.size());
    std::string frame;
    frame.reserve(static_cast<size_t>(n) + sse.size() + 2);
    frame.append(hdr, static_cast<size_t>(n));
    frame.append(sse);
    frame += "\r\n";
    return c_.write_all(frame);   // one send(): every event leaves the socket at once (TCP_NODELAY is on)
  }

  void end_stream() override {
    if (chunked_) c_.write_all("0\r\n\r\n");
    ended_ = true;
  }

  bool gone() override { return c_.gone(); }
  bool started() const { return started_; }
  bool ended() const { return ended_; }
  // Can the connection serve another request after this answer?
  bool reusable() const { return chunked_ && keep_alive_ && ended_ && !c_.gone(); }

 private:
  Connection& c_;
  bool chunked_, keep_alive_;
  std::string cors_;
  bool started_ = false, ended_ = false;
};

bool constant_time_equal(const std::string& a, const std::string& b) {
  unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
  size_t n = std::max(a.size(), b.size());
  for (size_t i = 0; i < n; ++i) {
    unsigned char x = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
    unsigned char y = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
    diff |= static_cast<unsigned char>(x ^ y);
  }
  return diff == 0;
}

std::string lower_copy(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

std::atomic<Server*> g_signal_server{nullptr};
std::atomic<int> g_signal_count{0};

void on_signal(int) {
  if (g_signal_count.fetch_add(1) >= 1) _exit(130);   // second signal: do not wait for running requests
  if (Server* s = g_signal_server.load()) s->stop();
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------------

struct Server::Impl {
  Impl(const ServerConfig& c, Backend& b) : cfg(c), backend(b), slots(c.slots) {
    if (cfg.slots < 1) cfg.slots = 1;
    if (cfg.max_connections < 1) cfg.max_connections = 1;
    api.default_effort = cfg.default_effort;
    started_unix = std::time(nullptr);
  }

  ServerConfig cfg;
  Backend& backend;
  ApiConfig api;
  SlotPool slots;
  int listen_fd = -1;
  int wake_fd = -1;
  int bound_port = 0;
  int64_t started_unix = 0;
  std::atomic<bool> stopping{false};
  std::atomic<int> active{0};
  std::mutex drain_m;
  std::condition_variable drain_cv;

  // ---- accept loop ----

  void accept_loop() {
    while (!stopping.load()) {
      pollfd p[2] = {{listen_fd, POLLIN, 0}, {wake_fd, POLLIN, 0}};
      int r = ::poll(p, 2, 1000);
      if (r < 0) {
        if (errno == EINTR) continue;
        RUE_ERROR("server: poll failed: %s", std::strerror(errno));
        break;
      }
      if (p[1].revents & POLLIN) break;
      if (!(p[0].revents & POLLIN)) continue;
      sockaddr_storage ss{};
      socklen_t len = sizeof(ss);
      int fd = ::accept4(listen_fd, reinterpret_cast<sockaddr*>(&ss), &len, SOCK_CLOEXEC);
      if (fd < 0) {
        if (errno != EINTR && errno != EAGAIN && errno != ECONNABORTED) {
          RUE_WARN("server: accept failed: %s", std::strerror(errno));
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        continue;
      }
      std::string peer = describe_peer(ss);
      if (active.load() >= cfg.max_connections) {
        static const std::string busy_body =
            "{\"error\":{\"message\":\"too many connections\",\"type\":\"server_error\",\"param\":null,\"code\":null}}";
        static const std::string busy = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: " +
                                        std::to_string(busy_body.size()) + "\r\nConnection: close\r\n\r\n" + busy_body;
        (void)!::send(fd, busy.data(), busy.size(), MSG_NOSIGNAL | MSG_DONTWAIT);
        ::close(fd);
        continue;
      }
      active.fetch_add(1);
      try {
        std::thread([this, fd, peer] {
          serve_connection(fd, peer);
          // Decrement under the lock: run() may return (and the server be destroyed) as soon as it sees 0, so the
          // last thread must not touch the mutex or the condition variable after the count has become visible.
          std::lock_guard<std::mutex> lk(drain_m);
          active.fetch_sub(1);
          drain_cv.notify_all();
        }).detach();
      } catch (const std::exception& e) {
        RUE_ERROR("server: cannot start a connection thread: %s", e.what());
        active.fetch_sub(1);
        ::close(fd);
      }
    }
  }

  static std::string describe_peer(const sockaddr_storage& ss) {
    char buf[64] = "?";
    if (ss.ss_family == AF_INET) {
      const auto* a = reinterpret_cast<const sockaddr_in*>(&ss);
      inet_ntop(AF_INET, &a->sin_addr, buf, sizeof(buf));
      return strf("%s:%d", buf, ntohs(a->sin_port));
    }
    if (ss.ss_family == AF_INET6) {
      const auto* a = reinterpret_cast<const sockaddr_in6*>(&ss);
      inet_ntop(AF_INET6, &a->sin6_addr, buf, sizeof(buf));
      return strf("[%s]:%d", buf, ntohs(a->sin6_port));
    }
    return buf;
  }

  // ---- one connection ----

  void serve_connection(int fd, const std::string& peer) {
    try {
      Connection conn(fd, peer, &stopping);
      conn.set_write_timeout_ms(cfg.write_timeout_s * 1000);
      serve_loop(conn);
    } catch (const std::exception& e) {
      RUE_ERROR("server: connection %s: unexpected error: %s", peer.c_str(), e.what());
    } catch (...) {
      RUE_ERROR("server: connection %s: unexpected error", peer.c_str());
    }
  }

  static void linger_close(Connection& conn) {
    // The client may still be sending a body we refused: read and drop it for a moment so that the answer we just
    // wrote is not destroyed by a connection reset.
    conn.shutdown_write();
    std::string sink;
    double deadline = now_s() + 0.5;
    size_t total = 0;
    while (now_s() < deadline && total < (8u << 20)) {
      sink.clear();
      Connection::Read r = conn.read_some(sink, 100);
      if (r == Connection::Read::Data) {
        total += sink.size();
        continue;
      }
      if (r != Connection::Read::Timeout) break;
    }
  }

  void serve_loop(Connection& conn) {
    RequestLimits lim;
    lim.max_body_bytes = cfg.max_body_bytes;
    lim.max_head_bytes = cfg.max_head_bytes;
    RequestParser parser(lim);
    for (;;) {
      double t_first = parser.has_buffered() ? now_s() : 0;
      while (parser.state() == RequestParser::State::NeedMore) {
        int timeout_ms;
        if (t_first > 0) {
          double left = cfg.request_timeout_s - (now_s() - t_first);
          if (left <= 0) {
            send_error(conn, 408, "request timed out");
            return;
          }
          timeout_ms = static_cast<int>(left * 1000) + 1;
        } else {
          timeout_ms = cfg.idle_timeout_s * 1000;
        }
        std::string data;
        Connection::Read r = conn.read_some(data, timeout_ms);
        if (r == Connection::Read::Timeout) {
          if (t_first > 0) send_error(conn, 408, "request timed out");
          return;
        }
        if (r != Connection::Read::Data) return;   // closed, error, or server stopping
        if (t_first == 0) t_first = now_s();
        RequestParser::State st = parser.feed(data.data(), data.size());
        if (st == RequestParser::State::NeedMore && parser.take_continue()) {
          if (!conn.write_all("HTTP/1.1 100 Continue\r\n\r\n")) return;
        }
      }
      if (parser.state() == RequestParser::State::Error) {
        send_error(conn, parser.error_status(), parser.error_message());
        linger_close(conn);
        return;
      }
      HttpRequest req = parser.take_request();
      bool keep = handle(conn, req);
      if (!keep || stopping.load()) return;
      parser.next();
    }
  }

  // ---- answers ----

  static bool starts_with(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

  void add_cors(HttpResponse& r) const {
    if (!cfg.cors_origin.empty()) r.headers.push_back(Header{"Access-Control-Allow-Origin", cfg.cors_origin});
  }

  bool send_response(Connection& conn, HttpResponse r, const HttpRequest* req, bool force_close = false) {
    add_cors(r);
    bool close = force_close || !req || !req->keep_alive;
    bool keep10 = req && req->version_minor == 0 && req->keep_alive;
    std::string wire = serialize_response(r, req ? req->version_minor : 1, close, keep10);
    bool ok = conn.write_all(wire);
    return ok && !close;
  }

  // An error answer for a request that never became a HttpRequest (parser errors, timeouts): always closes.
  void send_error(Connection& conn, int status, const std::string& message) {
    HttpResponse r;
    r.status = status;
    r.body = error_body(Dialect::OpenAI, status, message);
    send_response(conn, std::move(r), nullptr, true);
  }

  bool authorized(const HttpRequest& req, bool anthropic_route) const {
    if (cfg.api_key.empty()) return true;
    if (const std::string* a = req.header("authorization")) {
      if (a->size() > 7 && lower_copy(a->substr(0, 7)) == "bearer ") {
        std::string tok = a->substr(7);
        size_t b = tok.find_first_not_of(' ');
        if (b != std::string::npos) tok = tok.substr(b);
        if (constant_time_equal(tok, cfg.api_key)) return true;
      }
    }
    if (anthropic_route) {
      if (const std::string* k = req.header("x-api-key")) {
        if (constant_time_equal(*k, cfg.api_key)) return true;
      }
    }
    return false;
  }

  // Returns whether the connection can be reused.
  bool handle(Connection& conn, HttpRequest& req) {
    double t0 = now_s();
    bool anthropic = starts_with(req.path, "/v1/messages");
    Dialect d = anthropic ? Dialect::Anthropic : Dialect::OpenAI;
    int status = 0;
    std::string note;
    bool keep = false;
    try {
      keep = route(conn, req, d, status, note);
    } catch (const ApiException& e) {
      status = e.status();
      HttpResponse r;
      r.status = status;
      r.body = error_body(d, status, e.message(), e.type(), e.param());
      keep = send_response(conn, std::move(r), &req);
    } catch (const json::ParseError& e) {
      status = 400;
      keep = send_simple_error(conn, req, d, 400, std::string("invalid JSON: ") + e.what());
    } catch (const Error& e) {
      status = 400;
      keep = send_simple_error(conn, req, d, 400, e.what());
    } catch (const std::exception& e) {
      RUE_ERROR("server: %s %s: unhandled exception: %s", req.method.c_str(), req.path.c_str(), e.what());
      status = 500;
      keep = send_simple_error(conn, req, d, 500, "internal server error");
    } catch (...) {
      status = 500;
      keep = send_simple_error(conn, req, d, 500, "internal server error");
    }
    if (cfg.log_requests && req.path != "/health" && req.path != "/v1/health") {
      RUE_INFO("%s %s %s -> %d in %.0f ms%s", conn.peer().c_str(), req.method.c_str(), req.path.c_str(), status,
               (now_s() - t0) * 1000.0, note.c_str());
    }
    return keep;
  }

  bool send_simple_error(Connection& conn, const HttpRequest& req, Dialect d, int status, const std::string& msg) {
    HttpResponse r;
    r.status = status;
    r.body = error_body(d, status, msg);
    return send_response(conn, std::move(r), &req);
  }

  bool send_json(Connection& conn, const HttpRequest& req, int status, std::string body) {
    HttpResponse r;
    r.status = status;
    r.body = std::move(body);
    return send_response(conn, std::move(r), &req);
  }

  bool route(Connection& conn, HttpRequest& req, Dialect d, int& status, std::string& note) {
    const std::string& path = req.path;
    const std::string& m = req.method;
    struct Route {
      const char* path;
      const char* method;
    };
    static const Route routes[] = {
        {"/health", "GET"},
        {"/v1/health", "GET"},
        {"/v1/models", "GET"},
        {"/models", "GET"},
        {"/v1/chat/completions", "POST"},
        {"/chat/completions", "POST"},
        {"/v1/messages", "POST"},
        {"/v1/messages/count_tokens", "POST"},
    };
    bool path_known = false;
    const char* allowed = nullptr;
    for (const Route& r : routes) {
      if (path == r.path) {
        path_known = true;
        allowed = r.method;
        if (m == r.method) break;
      }
    }

    if (m == "OPTIONS" && !cfg.cors_origin.empty()) {
      HttpResponse r;
      r.status = 204;
      r.headers.push_back(Header{"Access-Control-Allow-Methods", "GET, POST, OPTIONS"});
      // Browser SDKs add headers of their own (x-stainless-*, anthropic-beta, anthropic-dangerous-direct-browser-access,
      // openai-organization, ...) and the preflight fails when one of them is not listed: allow what was asked for.
      const std::string* asked = req.header("access-control-request-headers");
      r.headers.push_back(Header{"Access-Control-Allow-Headers",
                                 asked && !asked->empty() ? *asked : "authorization, content-type, x-api-key, anthropic-version"});
      r.headers.push_back(Header{"Access-Control-Max-Age", "600"});
      status = 204;
      return send_response(conn, std::move(r), &req);
    }
    if (!path_known) {
      status = 404;
      return send_simple_error(conn, req, d, 404, "no such route: " + path);
    }
    if (m != allowed) {
      status = 405;
      HttpResponse r;
      r.status = 405;
      r.body = error_body(d, 405, "method " + m + " is not allowed here; use " + allowed);
      r.headers.push_back(Header{"Allow", allowed});
      return send_response(conn, std::move(r), &req);
    }

    if (path == "/health" || path == "/v1/health") {
      status = 200;
      return send_json(conn, req, 200, "{\"status\":\"ok\"}");
    }
    if (!authorized(req, d == Dialect::Anthropic)) {
      status = 401;
      HttpResponse r;
      r.status = 401;
      r.body = error_body(d, 401, "invalid or missing API key");
      r.headers.push_back(Header{"WWW-Authenticate", "Bearer"});
      return send_response(conn, std::move(r), &req);
    }

    if (path == "/v1/models" || path == "/models") {
      status = 200;
      Value model = Value::object();
      model.set("id", backend.model_name());
      model.set("object", "model");
      model.set("created", started_unix);
      model.set("owned_by", "rue");
      if (int ctx = backend.context_length(); ctx > 0) model.set("context_length", ctx);
      Value root = Value::object({{"object", "list"}, {"data", Value::array({std::move(model)})}});
      return send_json(conn, req, 200, json::dump(root));
    }

    // POST with a JSON body
    if (req.body.empty()) {
      status = 400;
      return send_simple_error(conn, req, d, 400, "the request body is empty");
    }
    json::ParseOptions po;
    po.max_depth = 128;
    Value body;
    try {
      body = json::parse(req.body, po);
    } catch (const json::ParseError& e) {
      status = 400;
      return send_simple_error(conn, req, d, 400, std::string("invalid JSON: ") + e.what());
    }

    if (path == "/v1/messages/count_tokens") {
      ParsedRequest pr = parse_anthropic_messages(body, api, true);
      int n;
      try {
        n = backend.count_prompt_tokens(pr.chat);
      } catch (const std::exception& e) {
        status = 500;
        return send_simple_error(conn, req, d, 500, std::string("token counting failed: ") + e.what());
      }
      status = 200;
      note = strf(" tokens=%d", n);
      return send_json(conn, req, 200, json::dump(Value::object({{"input_tokens", n}})));
    }
    ParsedRequest pr = d == Dialect::Anthropic ? parse_anthropic_messages(body, api, false) : parse_openai_chat(body, api);
    return run_chat(conn, req, d, std::move(pr), status, note);
  }

  bool run_chat(Connection& conn, HttpRequest& req, Dialect d, ParsedRequest pr, int& status, std::string& note) {
    ResponseMeta meta;
    meta.id = (d == Dialect::Anthropic ? "msg_" : "chatcmpl-") + random_hex(d == Dialect::Anthropic ? 24 : 28);
    meta.created = std::time(nullptr);
    meta.model = pr.chat.model.empty() ? backend.model_name() : pr.chat.model;
    meta.fingerprint = "rue";
    pr.chat.request_id = meta.id;

    SseOutput out(conn, req.version_minor, req.keep_alive && !stopping.load(), cfg.cors_origin);
    std::unique_ptr<Responder> resp = d == Dialect::Anthropic
                                          ? make_anthropic_responder(meta, pr.stream, pr.omit_thinking, out)
                                          : make_openai_responder(meta, pr.stream, pr.include_usage, out);

    int slot = slots.acquire(conn, stopping);
    if (slot < 0) {
      status = 499;
      note = " (client gone while waiting for a slot)";
      if (stopping.load()) {
        status = 503;
        send_simple_error(conn, req, d, 503, "the server is shutting down");
      }
      return false;
    }
    double t_gen = now_s();
    {
      SlotLease lease{slots, slot};
      try {
        backend.generate(slot, pr.chat, *resp);
      } catch (const std::exception& e) {
        RUE_ERROR("server: backend threw: %s", e.what());
        resp->fail(ErrorKind::Internal, std::string("backend error: ") + e.what());
      } catch (...) {
        resp->fail(ErrorKind::Internal, "backend error");
      }
      if (!resp->finished()) {
        RUE_ERROR("server: backend returned without calling finish()");
        resp->fail(ErrorKind::Internal, "the backend returned without finishing the request");
      }
    }
    const Finish& f = resp->result();
    note = strf(" slot=%d prompt=%d cached=%d completion=%d reason=%s gen=%.0f ms", slot, f.stats.prompt_tokens,
                f.stats.cached_tokens, f.stats.completion_tokens, finish_reason_name(f.reason), (now_s() - t_gen) * 1000.0);
    std::optional<Reply> reply = resp->take_reply();
    if (reply) {
      status = reply->status;
      return send_json(conn, req, reply->status, std::move(reply->body)) && !conn.gone();
    }
    status = 200;
    if (f.reason == FinishReason::Cancelled) note += " (cancelled)";
    return out.reusable();
  }
};

// ---------------------------------------------------------------------------------------------------------------

Server::Server(const ServerConfig& cfg, Backend& backend) : impl_(std::make_unique<Impl>(cfg, backend)) {}

Server::~Server() {
  if (impl_) {
    if (impl_->listen_fd >= 0) ::close(impl_->listen_fd);
    if (impl_->wake_fd >= 0) ::close(impl_->wake_fd);
    Server* self = this;
    g_signal_server.compare_exchange_strong(self, nullptr);
  }
}

void Server::start() {
  if (impl_->listen_fd >= 0) fail("server: already started");
  impl_->wake_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
  if (impl_->wake_fd < 0) fail("server: eventfd failed: %s", std::strerror(errno));
  impl_->listen_fd = listen_tcp(impl_->cfg.host, impl_->cfg.port, &impl_->bound_port);
  RUE_INFO("server: listening on %s:%d (%d slot%s, model %s)", impl_->cfg.host.c_str(), impl_->bound_port,
           impl_->cfg.slots, impl_->cfg.slots == 1 ? "" : "s", impl_->backend.model_name().c_str());
}

int Server::port() const { return impl_->bound_port; }

void Server::stop() {
  impl_->stopping.store(true);
  if (impl_->wake_fd >= 0) {
    uint64_t one = 1;
    (void)!::write(impl_->wake_fd, &one, sizeof(one));   // async-signal-safe
  }
}

void Server::run() {
  if (impl_->listen_fd < 0) fail("server: run() before start()");
  impl_->accept_loop();
  impl_->stopping.store(true);
  ::close(impl_->listen_fd);
  impl_->listen_fd = -1;
  RUE_INFO("server: shutting down, waiting for %d connection(s)", impl_->active.load());
  std::unique_lock<std::mutex> lk(impl_->drain_m);
  impl_->drain_cv.wait(lk, [this] { return impl_->active.load() == 0; });
  RUE_INFO("server: stopped");
}

void Server::install_signal_handlers(Server& server) {
  g_signal_server.store(&server);
  g_signal_count.store(0);
  struct sigaction sa;
  std::memset(&sa, 0, sizeof(sa));
  sa.sa_handler = on_signal;
  sigemptyset(&sa.sa_mask);
  sigaction(SIGINT, &sa, nullptr);
  sigaction(SIGTERM, &sa, nullptr);
  signal(SIGPIPE, SIG_IGN);
}

}  // namespace rue::server
