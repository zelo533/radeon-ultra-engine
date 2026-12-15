#include "server/http.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

#include "common/common.hpp"

namespace rue::server {

const std::string* HttpRequest::header(std::string_view lower_name) const {
  for (const Header& h : headers) {
    if (h.name == lower_name) return &h.value;
  }
  return nullptr;
}

namespace {

bool is_tchar(unsigned char c) {
  if (c >= '0' && c <= '9') return true;
  if (c >= 'a' && c <= 'z') return true;
  if (c >= 'A' && c <= 'Z') return true;
  return c != 0 && std::strchr("!#$%&'*+-.^_`|~", c) != nullptr;
}

std::string lower(std::string_view s) {
  std::string r(s);
  for (char& c : r) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return r;
}

std::string_view trim_ows(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

bool has_token(std::string_view list, std::string_view token) {
  size_t i = 0;
  while (i <= list.size()) {
    size_t j = list.find(',', i);
    if (j == std::string_view::npos) j = list.size();
    if (lower(trim_ows(list.substr(i, j - i))) == token) return true;
    i = j + 1;
  }
  return false;
}

}  // namespace

RequestParser::RequestParser(const RequestLimits& limits) : lim_(limits) {}

bool RequestParser::fail(int status, std::string msg) {
  stage_ = Stage::Error;
  state_ = State::Error;
  err_status_ = status;
  err_msg_ = std::move(msg);
  return false;
}

RequestParser::State RequestParser::feed(const char* data, size_t n) {
  buf_.append(data, n);
  if (state_ != State::NeedMore) return state_;
  return advance();
}

bool RequestParser::take_continue() {
  if (continue_pending_ && (stage_ == Stage::BodyFixed || stage_ == Stage::ChunkSize)) {
    continue_pending_ = false;
    return true;
  }
  return false;
}

RequestParser::State RequestParser::next() {
  if (state_ != State::Done) return state_;
  req_ = HttpRequest();
  stage_ = Stage::Head;
  state_ = State::NeedMore;
  scan_ = pos_;
  body_remaining_ = 0;
  trailer_bytes_ = 0;
  skipped_blank_ = 0;
  continue_pending_ = false;
  if (pos_ > 0) {   // forget the requests already handed out: a long pipelined stream must not pile up in the buffer
    buf_.erase(0, pos_);
    pos_ = scan_ = 0;
  }
  return advance();
}

// Reads one line (without its line end) starting at pos_. false: need more bytes, or failed (state_ is Error).
bool RequestParser::read_line(std::string_view& line, size_t max_len, int status_if_long, const char* what) {
  size_t nl = buf_.find('\n', pos_);
  if (nl == std::string::npos) {
    if (buf_.size() - pos_ > max_len) fail(status_if_long, std::string(what) + " too long");
    return false;
  }
  size_t end = nl;
  if (end > pos_ && buf_[end - 1] == '\r') --end;
  if (end - pos_ > max_len) {
    fail(status_if_long, std::string(what) + " too long");
    return false;
  }
  line = std::string_view(buf_).substr(pos_, end - pos_);
  pos_ = nl + 1;
  return true;
}

RequestParser::State RequestParser::advance() {
  for (;;) {
    if (state_ == State::Error) return state_;
    switch (stage_) {
      case Stage::Head: {
        // Find the blank line that ends the head. Leading blank lines before the request line are skipped.
        // scan_ is always the start of the first line not yet examined.
        size_t i = std::max(scan_, pos_);
        size_t head_end = std::string::npos;
        for (;;) {
          size_t nl = buf_.find('\n', i);
          if (nl == std::string::npos) break;
          size_t e = nl;
          if (e > i && buf_[e - 1] == '\r') --e;
          if (e == i) {   // blank line
            if (i == pos_) {   // before the request line: skip it (a few; a flood of them is not a request)
              skipped_blank_ += nl + 1 - pos_;
              if (skipped_blank_ > kMaxLeadingBlank) {
                fail(400, "too many empty lines before the request line");
                return state_;
              }
              pos_ = nl + 1;
              i = pos_;
              continue;
            }
            head_end = nl + 1;
            break;
          }
          i = nl + 1;
        }
        scan_ = i;
        if (head_end == std::string::npos && pos_ > 0) {   // drop what was skipped: the buffer must not grow with it
          buf_.erase(0, pos_);
          scan_ -= pos_;
          pos_ = 0;
        }
        if (head_end == std::string::npos) {
          if (buf_.size() - pos_ > lim_.max_head_bytes) {
            fail(431, "request head too large");
            return state_;
          }
          return State::NeedMore;
        }
        if (head_end - pos_ > lim_.max_head_bytes) {
          fail(431, "request head too large");
          return state_;
        }
        std::string_view head = std::string_view(buf_).substr(pos_, head_end - pos_);
        bool ok = parse_head(head);
        pos_ = head_end;
        if (!ok) return state_;
        break;
      }
      case Stage::BodyFixed: {
        size_t avail = buf_.size() - pos_;
        size_t take = std::min(avail, body_remaining_);
        req_.body.append(buf_, pos_, take);
        pos_ += take;
        body_remaining_ -= take;
        if (body_remaining_ == 0) {
          stage_ = Stage::Done;
          break;
        }
        // all buffered bytes consumed
        buf_.clear();
        pos_ = scan_ = 0;
        return State::NeedMore;
      }
      case Stage::ChunkSize: {
        std::string_view line;
        if (!read_line(line, 1024, 400, "chunk header")) return state_ == State::Error ? state_ : State::NeedMore;
        size_t k = 0;
        uint64_t size = 0;
        while (k < line.size()) {
          char c = line[k];
          int d;
          if (c >= '0' && c <= '9') d = c - '0';
          else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
          else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
          else break;
          if (k >= 15) {
            fail(413, "chunk too large");
            return state_;
          }
          size = size * 16 + static_cast<uint64_t>(d);
          ++k;
        }
        if (k == 0) {
          fail(400, "malformed chunk size");
          return state_;
        }
        std::string_view rest = trim_ows(line.substr(k));
        if (!rest.empty() && rest[0] != ';') {
          fail(400, "malformed chunk size");
          return state_;
        }
        if (size == 0) {
          stage_ = Stage::Trailers;
          break;
        }
        if (size > lim_.max_body_bytes || req_.body.size() + size > lim_.max_body_bytes) {
          fail(413, "request body too large");
          return state_;
        }
        body_remaining_ = static_cast<size_t>(size);
        stage_ = Stage::ChunkData;
        break;
      }
      case Stage::ChunkData: {
        size_t avail = buf_.size() - pos_;
        size_t take = std::min(avail, body_remaining_);
        req_.body.append(buf_, pos_, take);
        pos_ += take;
        body_remaining_ -= take;
        if (body_remaining_ == 0) {
          stage_ = Stage::ChunkDataEnd;
          break;
        }
        buf_.clear();
        pos_ = scan_ = 0;
        return State::NeedMore;
      }
      case Stage::ChunkDataEnd: {
        if (buf_.size() - pos_ < 1) return State::NeedMore;
        if (buf_[pos_] == '\n') {
          ++pos_;
        } else if (buf_[pos_] == '\r') {
          if (buf_.size() - pos_ < 2) return State::NeedMore;
          if (buf_[pos_ + 1] != '\n') {
            fail(400, "malformed chunk terminator");
            return state_;
          }
          pos_ += 2;
        } else {
          fail(400, "malformed chunk terminator");
          return state_;
        }
        stage_ = Stage::ChunkSize;
        break;
      }
      case Stage::Trailers: {
        std::string_view line;
        if (!read_line(line, 8192, 431, "trailer")) return state_ == State::Error ? state_ : State::NeedMore;
        trailer_bytes_ += line.size() + 2;
        if (trailer_bytes_ > 8192) {
          fail(431, "trailers too large");
          return state_;
        }
        if (line.empty()) stage_ = Stage::Done;
        break;
      }
      case Stage::Done:
        state_ = State::Done;
        return state_;
      case Stage::Error:
        return state_;
    }
  }
}

bool RequestParser::parse_head(std::string_view head) {
  if (head.find('\0') != std::string_view::npos) return fail(400, "NUL byte in request head");
  req_ = HttpRequest();

  // split into lines
  std::vector<std::string_view> lines;
  size_t i = 0;
  while (i < head.size()) {
    size_t nl = head.find('\n', i);
    if (nl == std::string_view::npos) nl = head.size();
    size_t e = nl;
    if (e > i && head[e - 1] == '\r') --e;
    lines.push_back(head.substr(i, e - i));
    i = nl + 1;
  }
  while (!lines.empty() && lines.back().empty()) lines.pop_back();
  if (lines.empty()) return fail(400, "empty request");

  // request line
  std::string_view rl = lines[0];
  size_t sp1 = rl.find(' ');
  size_t sp2 = rl.rfind(' ');
  if (sp1 == std::string_view::npos || sp2 == sp1) return fail(400, "malformed request line");
  std::string_view method = rl.substr(0, sp1);
  std::string_view target = rl.substr(sp1 + 1, sp2 - sp1 - 1);
  std::string_view version = rl.substr(sp2 + 1);
  if (method.empty() || method.size() > 16) return fail(400, "malformed method");
  for (char c : method) {
    if (!is_tchar(static_cast<unsigned char>(c))) return fail(400, "malformed method");
  }
  if (target.empty()) return fail(400, "empty request target");
  if (target.size() > lim_.max_target_bytes) return fail(414, "request target too long");
  for (char c : target) {
    unsigned char u = static_cast<unsigned char>(c);
    if (u <= 0x20 || u == 0x7f) return fail(400, "malformed request target");
  }
  if (target[0] != '/' && target != "*") return fail(400, "unsupported request target form");
  if (version == "HTTP/1.1") {
    req_.version_minor = 1;
  } else if (version == "HTTP/1.0") {
    req_.version_minor = 0;
  } else if (version.substr(0, 5) == "HTTP/") {
    return fail(505, "HTTP version not supported");
  } else {
    return fail(400, "malformed request line");
  }
  req_.method = std::string(method);
  req_.target = std::string(target);
  size_t q = target.find('?');
  req_.path = std::string(target.substr(0, q));
  if (q != std::string_view::npos) req_.query = std::string(target.substr(q + 1));

  // headers
  for (size_t li = 1; li < lines.size(); ++li) {
    std::string_view line = lines[li];
    if (line.empty()) return fail(400, "malformed header");
    if (line[0] == ' ' || line[0] == '\t') return fail(400, "obsolete header folding is not supported");
    size_t colon = line.find(':');
    if (colon == std::string_view::npos || colon == 0) return fail(400, "malformed header");
    std::string_view name = line.substr(0, colon);
    for (char c : name) {
      if (!is_tchar(static_cast<unsigned char>(c))) return fail(400, "malformed header name");
    }
    std::string_view value = trim_ows(line.substr(colon + 1));
    for (char c : value) {
      unsigned char u = static_cast<unsigned char>(c);
      if ((u < 0x20 && u != '\t') || u == 0x7f) return fail(400, "control character in header value");
    }
    if (req_.headers.size() >= lim_.max_headers) return fail(431, "too many headers");
    req_.headers.push_back(Header{lower(name), std::string(value)});
  }

  // framing
  bool have_cl = false;
  uint64_t content_length = 0;
  bool chunked = false;
  bool have_te = false;
  bool expect_continue = false;
  req_.keep_alive = req_.version_minor == 1;
  for (const Header& h : req_.headers) {
    if (h.name == "content-length") {
      if (h.value.empty() || h.value.size() > 18) {
        if (!h.value.empty() && h.value.size() > 18 && h.value.find_first_not_of("0123456789") == std::string::npos) {
          return fail(413, "request body too large");
        }
        return fail(400, "invalid Content-Length");
      }
      uint64_t v = 0;
      for (char c : h.value) {
        if (c < '0' || c > '9') return fail(400, "invalid Content-Length");
        v = v * 10 + static_cast<uint64_t>(c - '0');
      }
      if (have_cl && v != content_length) return fail(400, "conflicting Content-Length headers");
      have_cl = true;
      content_length = v;
    } else if (h.name == "transfer-encoding") {
      have_te = true;
      if (lower(trim_ows(h.value)) != "chunked") return fail(501, "unsupported Transfer-Encoding");
      chunked = true;
    } else if (h.name == "content-encoding") {
      if (lower(trim_ows(h.value)) != "identity") return fail(415, "compressed request bodies are not supported");
    } else if (h.name == "expect") {
      if (lower(trim_ows(h.value)) != "100-continue") return fail(417, "unsupported Expect");
      expect_continue = true;
    } else if (h.name == "connection") {
      if (has_token(h.value, "close")) req_.keep_alive = false;
      else if (has_token(h.value, "keep-alive")) req_.keep_alive = true;
    }
  }
  if (have_te && have_cl) return fail(400, "both Content-Length and Transfer-Encoding");
  if (have_te && req_.version_minor == 0) return fail(400, "Transfer-Encoding in an HTTP/1.0 request");

  if (chunked) {
    stage_ = Stage::ChunkSize;
  } else if (have_cl && content_length > 0) {
    if (content_length > lim_.max_body_bytes) return fail(413, "request body too large");
    req_.body.reserve(static_cast<size_t>(std::min<uint64_t>(content_length, 4u << 20)));
    body_remaining_ = static_cast<size_t>(content_length);
    stage_ = Stage::BodyFixed;
  } else {
    stage_ = Stage::Done;
  }
  continue_pending_ = expect_continue && stage_ != Stage::Done;
  return true;
}

const char* http_status_text(int status) {
  switch (status) {
    case 100: return "Continue";
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 414: return "URI Too Long";
    case 415: return "Unsupported Media Type";
    case 417: return "Expectation Failed";
    case 422: return "Unprocessable Entity";
    case 429: return "Too Many Requests";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 503: return "Service Unavailable";
    case 505: return "HTTP Version Not Supported";
    case 529: return "Overloaded";
    default: return status >= 500 ? "Server Error" : (status >= 400 ? "Client Error" : "OK");
  }
}

std::string serialize_response(const HttpResponse& r, int version_minor, bool close, bool keep_alive_10) {
  std::string out;
  out.reserve(256 + r.body.size());
  out += "HTTP/1.1 ";
  out += std::to_string(r.status);
  out += ' ';
  out += http_status_text(r.status);
  out += "\r\n";
  if (r.status != 204) {
    out += "Content-Type: ";
    out += r.content_type;
    out += "\r\n";
    out += "Content-Length: ";
    out += std::to_string(r.body.size());
    out += "\r\n";
  }
  for (const Header& h : r.headers) {
    out += h.name;
    out += ": ";
    out += h.value;
    out += "\r\n";
  }
  out += "Server: rue\r\n";
  if (close) out += "Connection: close\r\n";
  else if (version_minor == 0 && keep_alive_10) out += "Connection: keep-alive\r\n";
  out += "\r\n";
  out += r.body;
  return out;
}

// ---------------------------------------------------------------------------------------------------------------

Connection::Connection(int fd, std::string peer, const std::atomic<bool>* stopping)
    : fd_(fd), peer_(std::move(peer)), stopping_(stopping) {
  int one = 1;
  setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  setsockopt(fd_, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
  int fl = fcntl(fd_, F_GETFL, 0);
  if (fl >= 0) fcntl(fd_, F_SETFL, fl | O_NONBLOCK);   // reads and writes wait in poll() with timeouts
}

Connection::~Connection() {
  if (fd_ >= 0) ::close(fd_);
}

Connection::Read Connection::read_some(std::string& out, int timeout_ms) {
  double deadline = now_s() + timeout_ms / 1000.0;
  for (;;) {
    if (stopping_ && stopping_->load(std::memory_order_relaxed)) return Read::Stopping;
    double left = deadline - now_s();
    if (left <= 0) return Read::Timeout;
    int slice = static_cast<int>(std::min(left * 1000.0, 200.0)) + 1;
    pollfd p{fd_, POLLIN, 0};
    int r = ::poll(&p, 1, slice);
    if (r < 0) {
      if (errno == EINTR) continue;
      return Read::Error;
    }
    if (r == 0) continue;
    char buf[65536];
    ssize_t n = ::recv(fd_, buf, sizeof(buf), 0);
    if (n > 0) {
      out.append(buf, static_cast<size_t>(n));
      return Read::Data;
    }
    if (n == 0) return Read::Eof;
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
    return Read::Error;
  }
}

bool Connection::write_all(std::string_view data) {
  if (gone_) return false;
  while (!data.empty()) {
    ssize_t n = ::send(fd_, data.data(), data.size(), MSG_NOSIGNAL);
    if (n > 0) {
      data.remove_prefix(static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      pollfd p{fd_, POLLOUT, 0};
      int r = ::poll(&p, 1, write_timeout_ms_);
      if (r > 0) continue;
      if (r < 0 && errno == EINTR) continue;
    }
    gone_ = true;
    return false;
  }
  return true;
}

bool Connection::gone() {
  if (gone_) return true;
  if (stopping_ && stopping_->load(std::memory_order_relaxed)) return true;
  pollfd p{fd_, POLLRDHUP, 0};
  int r = ::poll(&p, 1, 0);
  if (r > 0 && (p.revents & (POLLRDHUP | POLLHUP | POLLERR | POLLNVAL))) {
    gone_ = true;
    return true;
  }
  return false;
}

void Connection::shutdown_write() { ::shutdown(fd_, SHUT_WR); }

int listen_tcp(const std::string& host, int port, int* bound_port) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;
  std::string h = host == "localhost" ? "127.0.0.1" : host;
  addrinfo* res = nullptr;
  int rc = getaddrinfo(h.empty() ? nullptr : h.c_str(), std::to_string(port).c_str(), &hints, &res);
  if (rc != 0 || !res) fail("cannot resolve listen address '%s': %s", host.c_str(), gai_strerror(rc));
  int fd = -1;
  std::string last_err = "no address";
  for (addrinfo* a = res; a; a = a->ai_next) {
    fd = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
    if (fd < 0) {
      last_err = std::strerror(errno);
      continue;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (a->ai_family == AF_INET6) {
      int off = 0;
      setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &off, sizeof(off));
    }
    if (::bind(fd, a->ai_addr, a->ai_addrlen) == 0 && ::listen(fd, 128) == 0) break;
    last_err = std::strerror(errno);
    ::close(fd);
    fd = -1;
  }
  freeaddrinfo(res);
  if (fd < 0) fail("cannot listen on %s:%d: %s", host.c_str(), port, last_err.c_str());
  sockaddr_storage ss{};
  socklen_t len = sizeof(ss);
  if (getsockname(fd, reinterpret_cast<sockaddr*>(&ss), &len) == 0) {
    if (ss.ss_family == AF_INET) *bound_port = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
    else if (ss.ss_family == AF_INET6) *bound_port = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
    else *bound_port = port;
  } else {
    *bound_port = port;
  }
  return fd;
}

}  // namespace rue::server
