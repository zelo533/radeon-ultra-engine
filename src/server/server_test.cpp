// Unit test for rue_server: HTTP request parsing, request mapping for both APIs, golden wire output (streaming and
// plain) for both APIs, error shapes, and the dummy backend driven through the responders. No sockets.
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "json/json.hpp"
#include "server/api.hpp"
#include "server/dummy_backend.hpp"
#include "server/http.hpp"

using namespace rue::server;
using rue::json::Value;

static int g_bad = 0, g_checks = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    ++g_checks;                                                            \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_bad;                                                             \
    }                                                                      \
  } while (0)

static void check_eq(const std::string& got, const std::string& want, const char* what) {
  ++g_checks;
  if (got != want) {
    ++g_bad;
    std::fprintf(stderr, "FAIL: %s differs\n--- got ---\n%s\n--- want ---\n%s\n", what, got.c_str(), want.c_str());
  }
}

// ---------------------------------------------------------------------------------------------------------------
// HTTP parser

struct Parsed {
  RequestParser::State state = RequestParser::State::NeedMore;
  HttpRequest req;
  int err = 0;
};

static Parsed parse_whole(const std::string& raw, const RequestLimits& lim = {}) {
  RequestParser p(lim);
  Parsed r;
  r.state = p.feed(raw.data(), raw.size());
  if (r.state == RequestParser::State::Done) r.req = p.request();
  if (r.state == RequestParser::State::Error) r.err = p.error_status();
  return r;
}

// Same input delivered in awkward pieces must give the same answer.
static Parsed parse_split(const std::string& raw, size_t step, const RequestLimits& lim = {}) {
  RequestParser p(lim);
  Parsed r;
  for (size_t i = 0; i < raw.size(); i += step) {
    r.state = p.feed(raw.data() + i, std::min(step, raw.size() - i));
    if (r.state != RequestParser::State::NeedMore) break;
  }
  if (r.state == RequestParser::State::Done) r.req = p.request();
  if (r.state == RequestParser::State::Error) r.err = p.error_status();
  return r;
}

static void expect_error(const std::string& raw, int status, const char* what, const RequestLimits& lim = {}) {
  for (size_t step : {raw.size() + 1, size_t{1}, size_t{7}}) {
    Parsed r = step > raw.size() ? parse_whole(raw, lim) : parse_split(raw, step, lim);
    if (r.state != RequestParser::State::Error || r.err != status) {
      std::fprintf(stderr, "FAIL: %s: state %d status %d (wanted error %d) step %zu\n", what, static_cast<int>(r.state),
                   r.err, status, step);
      ++g_bad;
    }
    ++g_checks;
  }
}

static void test_http() {
  const std::string get = "GET /v1/models?x=1&y=2 HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer k\r\n\r\n";
  for (size_t step : {get.size(), size_t{1}, size_t{3}, size_t{64}}) {
    Parsed r = parse_split(get, step);
    CHECK(r.state == RequestParser::State::Done);
    CHECK(r.req.method == "GET" && r.req.path == "/v1/models" && r.req.query == "x=1&y=2");
    CHECK(r.req.version_minor == 1 && r.req.keep_alive);
    CHECK(r.req.header("authorization") && *r.req.header("authorization") == "Bearer k");
    CHECK(r.req.body.empty());
  }

  const std::string post = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 11\r\nContent-Type: application/json\r\n\r\n{\"a\":[1,2]}";
  for (size_t step : {post.size(), size_t{1}, size_t{5}}) {
    Parsed r = parse_split(post, step);
    CHECK(r.state == RequestParser::State::Done);
    CHECK(r.req.body == "{\"a\":[1,2]}");
  }

  const std::string chunked =
      "POST /x HTTP/1.1\r\nTransfer-Encoding: Chunked\r\n\r\n5;ext=1\r\nhello\r\n6\r\n world\r\nA\r\n0123456789\r\n0\r\nX-Trailer: 1\r\n\r\n";
  for (size_t step : {chunked.size(), size_t{1}, size_t{2}, size_t{9}}) {
    Parsed r = parse_split(chunked, step);
    CHECK(r.state == RequestParser::State::Done);
    CHECK(r.req.body == "hello world0123456789");
  }

  // keep-alive rules
  CHECK(!parse_whole("GET / HTTP/1.0\r\n\r\n").req.keep_alive);
  CHECK(parse_whole("GET / HTTP/1.0\r\nConnection: Keep-Alive\r\n\r\n").req.keep_alive);
  CHECK(!parse_whole("GET / HTTP/1.1\r\nConnection: close\r\n\r\n").req.keep_alive);
  CHECK(!parse_whole("GET / HTTP/1.1\r\nConnection: TE, Close\r\n\r\n").req.keep_alive);
  // lenient line ends and leading blank lines
  CHECK(parse_whole("GET /a HTTP/1.1\nHost: x\n\n").state == RequestParser::State::Done);
  CHECK(parse_whole("\r\n\r\nGET /a HTTP/1.1\r\n\r\n").req.path == "/a");
  CHECK(parse_split("\r\nGET /a HTTP/1.1\r\n\r\n", 1).req.path == "/a");
  CHECK(parse_whole("OPTIONS * HTTP/1.1\r\n\r\n").req.path == "*");
  // header value trimming, case-insensitive names
  {
    Parsed r = parse_whole("GET / HTTP/1.1\r\nX-Api-Key:   secret \t\r\n\r\n");
    CHECK(r.req.header("x-api-key") && *r.req.header("x-api-key") == "secret");
  }

  // pipelining: two requests in one buffer
  {
    RequestParser p;
    std::string two = "POST /a HTTP/1.1\r\nContent-Length: 3\r\n\r\nabcGET /b HTTP/1.1\r\n\r\n";
    CHECK(p.feed(two.data(), two.size()) == RequestParser::State::Done);
    CHECK(p.request().path == "/a" && p.request().body == "abc");
    CHECK(p.has_buffered());
    CHECK(p.next() == RequestParser::State::Done);
    CHECK(p.request().path == "/b");
    CHECK(!p.has_buffered());
    CHECK(p.next() == RequestParser::State::NeedMore);
    std::string more = "GET /c HTTP/1.1\r\n\r\n";
    CHECK(p.feed(more.data(), more.size()) == RequestParser::State::Done);
    CHECK(p.request().path == "/c");
  }

  // Expect: 100-continue
  {
    RequestParser p;
    std::string head = "POST /a HTTP/1.1\r\nExpect: 100-continue\r\nContent-Length: 4\r\n\r\n";
    CHECK(p.feed(head.data(), head.size()) == RequestParser::State::NeedMore);
    CHECK(p.take_continue());
    CHECK(!p.take_continue());
    CHECK(p.feed("data", 4) == RequestParser::State::Done);
    CHECK(p.request().body == "data");
  }

  // errors
  expect_error("GARBAGE\r\n\r\n", 400, "garbage");
  expect_error("GET /\r\n\r\n", 400, "no version");
  expect_error("GET / HTTP/2.0\r\n\r\n", 505, "http 2");
  expect_error("GET / FTP/1.1\r\n\r\n", 400, "not http");
  expect_error("GET / HTTP/1.1\r\nBad Header: x\r\n\r\n", 400, "space in header name");
  expect_error("GET / HTTP/1.1\r\n folded: x\r\n\r\n", 400, "obs-fold");
  expect_error("GET / HTTP/1.1\r\nNoColon\r\n\r\n", 400, "no colon");
  expect_error("GET / HTTP/1.1\r\nX: a\x01" "b\r\n\r\n", 400, "control char in value");
  expect_error(std::string("GET / HTTP/1.1\r\nX: a\0b\r\n\r\n", 26), 400, "NUL");
  expect_error("GET http://example.com/ HTTP/1.1\r\n\r\n", 400, "absolute form");
  expect_error("GET /a b HTTP/1.1\r\n\r\n", 400, "space in target");
  expect_error("POST / HTTP/1.1\r\nContent-Length: abc\r\n\r\n", 400, "bad content-length");
  expect_error("POST / HTTP/1.1\r\nContent-Length: -1\r\n\r\n", 400, "negative content-length");
  expect_error("POST / HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx", 400, "conflicting content-length");
  expect_error("POST / HTTP/1.1\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n", 400, "CL and TE");
  expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: gzip, chunked\r\n\r\n", 501, "TE gzip");
  expect_error("POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n", 400, "TE in 1.0");
  expect_error("POST / HTTP/1.1\r\nContent-Encoding: gzip\r\nContent-Length: 0\r\n\r\n", 415, "gzip body");
  expect_error("POST / HTTP/1.1\r\nExpect: magic\r\n\r\n", 417, "expect");
  expect_error("POST / HTTP/1.1\r\nContent-Length: 99999999999999999999\r\n\r\n", 413, "huge CL");
  expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", 400, "bad chunk size");
  expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n\r\n", 400, "empty chunk size");
  expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXY", 400, "missing chunk CRLF");
  expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nFFFFFFFFFFFFFFFFFFF\r\n", 413, "chunk size overflow");
  {
    RequestLimits lim;
    lim.max_body_bytes = 10;
    expect_error("POST / HTTP/1.1\r\nContent-Length: 11\r\n\r\n", 413, "CL over limit (before the body arrives)", lim);
    expect_error("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n6\r\nabcdef\r\n6\r\nabcdef\r\n0\r\n\r\n", 413,
                 "chunked over limit", lim);
    CHECK(parse_whole("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\n0123456789", lim).state == RequestParser::State::Done);
    RequestLimits head;
    head.max_head_bytes = 200;
    expect_error("GET / HTTP/1.1\r\nX: " + std::string(300, 'a') + "\r\n\r\n", 431, "head too large", head);
    expect_error("GET / HTTP/1.1\r\nX: " + std::string(300, 'a'), 431, "unterminated head too large", head);
    RequestLimits few;
    few.max_headers = 3;
    expect_error("GET / HTTP/1.1\r\nA: 1\r\nB: 2\r\nC: 3\r\nD: 4\r\n\r\n", 431, "too many headers", few);
    RequestLimits tgt;
    tgt.max_target_bytes = 20;
    expect_error("GET /" + std::string(40, 'a') + " HTTP/1.1\r\n\r\n", 414, "target too long", tgt);
  }

  // random splits never change the outcome
  std::mt19937 rng(5);
  const std::string inputs[] = {post, chunked, get, "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabcXY"};
  for (const std::string& in : inputs) {
    Parsed ref = parse_whole(in);
    for (int t = 0; t < 200; ++t) {
      RequestParser p;
      size_t i = 0;
      RequestParser::State st = RequestParser::State::NeedMore;
      while (i < in.size() && st == RequestParser::State::NeedMore) {
        size_t n = 1 + rng() % 12;
        n = std::min(n, in.size() - i);
        st = p.feed(in.data() + i, n);
        i += n;
      }
      CHECK(st == ref.state);
      if (st == RequestParser::State::Done) CHECK(p.request().body == ref.req.body);
    }
  }

  // response serialisation
  {
    HttpResponse r;
    r.status = 404;
    r.body = "{}";
    r.headers.push_back(Header{"Allow", "GET"});
    check_eq(serialize_response(r, 1, false),
             "HTTP/1.1 404 Not Found\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: 2\r\nAllow: GET\r\n"
             "Server: rue\r\n\r\n{}",
             "serialised response");
    CHECK(serialize_response(r, 1, true).find("Connection: close\r\n") != std::string::npos);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// request mapping

static ParsedRequest oai(const char* body, Effort def = Effort::Medium) {
  ApiConfig cfg;
  cfg.default_effort = def;
  return parse_openai_chat(rue::json::parse(body), cfg);
}
static ParsedRequest ant(const char* body, Effort def = Effort::Medium, bool count = false) {
  ApiConfig cfg;
  cfg.default_effort = def;
  return parse_anthropic_messages(rue::json::parse(body), cfg, count);
}

template <typename F>
static void expect_bad(F&& f, const char* needle, const char* what) {
  ++g_checks;
  try {
    f();
  } catch (const ApiException& e) {
    if (e.status() != 400 || std::string(e.message()).find(needle) == std::string::npos) {
      std::fprintf(stderr, "FAIL: %s: status %d message '%s' (wanted 400 containing '%s')\n", what, e.status(), e.message().c_str(),
                   needle);
      ++g_bad;
    }
    return;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s: wrong exception: %s\n", what, e.what());
    ++g_bad;
    return;
  }
  std::fprintf(stderr, "FAIL: %s: accepted\n", what);
  ++g_bad;
}

static void test_openai_request() {
  {
    ParsedRequest p = oai(R"({"model":"x","messages":[{"role":"user","content":"hi"}]})");
    CHECK(p.chat.messages.size() == 1 && p.chat.messages[0].role == Role::User && p.chat.messages[0].content == "hi");
    CHECK(p.chat.model == "x");
    CHECK(!p.stream && !p.include_usage);
    CHECK(p.chat.max_tokens == -1 && p.chat.cache_prompt && p.chat.effort == Effort::Medium);
    CHECK(p.chat.tools.is_null() && p.chat.tool_choice == ToolChoiceMode::Auto);
  }
  {
    ParsedRequest p = oai(R"({"messages":[
        {"role":"developer","content":"be brief"},
        {"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]},
        {"role":"assistant","content":null,"reasoning_content":"hmm","tool_calls":[
           {"id":"c1","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},
           {"id":"c2","type":"function","function":{"name":"g","arguments":""}},
           {"id":"c3","type":"function","function":{"name":"h","arguments":"not json"}}]},
        {"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"r1"}]},
        {"role":"tool","tool_call_id":"c2","name":"g","content":"r2"}],
        "future_field":{"a":1},"user":"u","store":true,"parallel_tool_calls":false})");
    CHECK(p.chat.messages.size() == 5);
    CHECK(p.chat.messages[0].role == Role::System && p.chat.messages[0].content == "be brief");
    CHECK(p.chat.messages[1].content == "a\nb");
    const ChatMessage& a = p.chat.messages[2];
    CHECK(a.role == Role::Assistant && a.content.empty() && a.reasoning == "hmm" && a.tool_calls.size() == 3);
    CHECK(a.tool_calls[0].id == "c1" && a.tool_calls[0].name == "f" && rue::json::dump(a.tool_calls[0].arguments) == "{\"x\":1}");
    CHECK(rue::json::dump(a.tool_calls[1].arguments) == "{}");
    CHECK(a.tool_calls[2].arguments.is_string() && a.tool_calls[2].arguments.as_string() == "not json");
    CHECK(p.chat.messages[3].role == Role::Tool && p.chat.messages[3].tool_call_id == "c1" && p.chat.messages[3].content == "r1");
    CHECK(p.chat.messages[4].name == "g");
  }
  {
    ParsedRequest p = oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":50,"max_completion_tokens":60,
        "temperature":0.5,"top_p":0.9,"top_k":40,"presence_penalty":0.1,"frequency_penalty":-0.2,"seed":-5,
        "stop":["a","","b"],"stream":true,"stream_options":{"include_usage":true},"cache_prompt":false})");
    CHECK(p.chat.max_tokens == 60);   // max_completion_tokens wins
    CHECK(*p.chat.sampling.temperature == 0.5 && *p.chat.sampling.top_p == 0.9 && *p.chat.sampling.top_k == 40);
    CHECK(*p.chat.sampling.presence_penalty == 0.1 && *p.chat.sampling.frequency_penalty == -0.2 && *p.chat.sampling.seed == -5);
    CHECK(p.chat.stop.size() == 2 && p.chat.stop[0] == "a" && p.chat.stop[1] == "b");
    CHECK(p.stream && p.include_usage && !p.chat.cache_prompt);
    CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":50.0,"stop":"END","temperature":null})").chat.max_tokens == 50);
    CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"stop":"END"})").chat.stop[0] == "END");
  }
  // reasoning effort
  auto eff = [](const char* extra, Effort def = Effort::Medium) {
    return oai((std::string(R"({"messages":[{"role":"user","content":"x"}])") + extra + "}").c_str(), def).chat.effort;
  };
  CHECK(eff("") == Effort::Medium);
  CHECK(eff("", Effort::Off) == Effort::Off);
  CHECK(eff(R"(,"reasoning_effort":"none")") == Effort::Off);
  CHECK(eff(R"(,"reasoning_effort":"minimal")") == Effort::Low);
  CHECK(eff(R"(,"reasoning_effort":"low")") == Effort::Low);
  CHECK(eff(R"(,"reasoning_effort":"HIGH")") == Effort::High);
  CHECK(eff(R"(,"reasoning_effort":"xhigh")") == Effort::XHigh);
  CHECK(eff(R"(,"reasoning_effort":"max")") == Effort::XHigh);
  CHECK(eff(R"(,"reasoning":{"effort":"low"})") == Effort::Low);
  CHECK(eff(R"(,"chat_template_kwargs":{"enable_thinking":false})") == Effort::Off);
  CHECK(eff(R"(,"chat_template_kwargs":{"enable_thinking":true})", Effort::Off) == Effort::Medium);
  CHECK(eff(R"(,"chat_template_kwargs":{"enable_thinking":false,"reasoning_effort":"high"})") == Effort::High);
  CHECK(eff(R"(,"reasoning_effort":"low","chat_template_kwargs":{"reasoning_effort":"high"})") == Effort::Low);
  // tools
  {
    ParsedRequest p = oai(R"({"messages":[{"role":"user","content":"x"}],
        "tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string"}}}}},
                 {"type":"function","function":{"name":"g"}}],
        "tool_choice":{"type":"function","function":{"name":"g"}}})");
    CHECK(p.chat.tools.size() == 2);
    CHECK(rue::json::dump(p.chat.tools.at(1)) ==
          R"({"type":"function","function":{"name":"g","parameters":{"type":"object","properties":{}}}})");
    CHECK(p.chat.tool_choice == ToolChoiceMode::Named && p.chat.tool_choice_name == "g");
    CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"required"})")
              .chat.tool_choice == ToolChoiceMode::Required);
    CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f"}}],"tool_choice":"none"})")
              .chat.tool_choice == ToolChoiceMode::None);
    CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[]})").chat.tools.is_null());
  }
  // rejections
  expect_bad([] { oai("[]"); }, "JSON object", "body is array");
  expect_bad([] { oai("{}"); }, "messages", "no messages");
  expect_bad([] { oai(R"({"messages":[]})"); }, "messages", "empty messages");
  expect_bad([] { oai(R"({"messages":"hi"})"); }, "messages", "messages string");
  expect_bad([] { oai(R"({"messages":[{"role":"wizard","content":"x"}]})"); }, "role", "bad role");
  expect_bad([] { oai(R"({"messages":["x"]})"); }, "messages[0]", "message not object");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}]})"); }, "image_url", "image");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":5}]})"); }, "content", "numeric content");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"temperature":3})"); }, "temperature", "temperature");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"temperature":"hot"})"); }, "temperature", "temperature type");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"top_p":2})"); }, "top_p", "top_p");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})"); }, "max_tokens", "max_tokens 0");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":"x"})"); }, "max_tokens", "max_tokens string");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":1.5})"); }, "max_tokens", "max_tokens fraction");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"n":2})"); }, "n = 1", "n=2");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"logprobs":true})"); }, "logprobs", "logprobs");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_object"}})"); }, "response_format", "json mode");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"reasoning_effort":"extreme"})"); }, "extreme", "effort value");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"stop":5})"); }, "stop", "stop type");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"retrieval"}]})"); }, "tool type", "tool type");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{}}]})"); }, "name", "tool name");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tool_choice":"required"})"); }, "tools", "required without tools");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tool_choice":"sometimes"})"); }, "tool_choice", "tool_choice value");
  expect_bad([] { oai(R"({"messages":[{"role":"assistant","tool_calls":[{"function":{"arguments":"{}"}}]}]})"); }, "name", "tool call without name");
}

static void test_anthropic_request() {
  {
    ParsedRequest p = ant(R"({"model":"claude-x","max_tokens":100,"system":"be brief","messages":[{"role":"user","content":"hi"}],
        "stop_sequences":["END"],"temperature":0.3,"top_k":5,"stream":true,"metadata":{"user_id":"u"},"anthropic_beta":"x"})");
    CHECK(p.chat.messages.size() == 2 && p.chat.messages[0].role == Role::System && p.chat.messages[0].content == "be brief");
    CHECK(p.chat.messages[1].content == "hi" && p.chat.max_tokens == 100 && p.stream && !p.include_usage);
    CHECK(p.chat.stop.size() == 1 && p.chat.stop[0] == "END" && *p.chat.sampling.temperature == 0.3 && *p.chat.sampling.top_k == 5);
    CHECK(p.chat.model == "claude-x");
  }
  {
    ParsedRequest p = ant(R"({"max_tokens":10,"system":[{"type":"text","text":"A","cache_control":{"type":"ephemeral"}},{"type":"text","text":"B"}],
        "messages":[
          {"role":"user","content":[{"type":"text","text":"q1"},{"type":"text","text":"q2"}]},
          {"role":"assistant","content":[{"type":"thinking","thinking":"hm","signature":"zz"},{"type":"text","text":"let me look"},
              {"type":"tool_use","id":"toolu_1","name":"get","input":{"k":"v"}}]},
          {"role":"user","content":[{"type":"text","text":"before"},
              {"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"r"},{"type":"text","text":"s"}]},
              {"type":"text","text":"after"}]},
          {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_9","content":"plain","is_error":true}]}]})");
    const auto& m = p.chat.messages;
    CHECK(m.size() == 7);
    CHECK(m[0].role == Role::System && m[0].content == "A\n\nB");
    CHECK(m[1].role == Role::User && m[1].content == "q1\nq2");
    CHECK(m[2].role == Role::Assistant && m[2].reasoning == "hm" && m[2].content == "let me look" && m[2].tool_calls.size() == 1);
    CHECK(m[2].tool_calls[0].id == "toolu_1" && m[2].tool_calls[0].name == "get" && rue::json::dump(m[2].tool_calls[0].arguments) == R"({"k":"v"})");
    CHECK(m[3].role == Role::User && m[3].content == "before");
    CHECK(m[4].role == Role::Tool && m[4].tool_call_id == "toolu_1" && m[4].name == "get" && m[4].content == "r\ns");
    CHECK(m[5].role == Role::User && m[5].content == "after");
    CHECK(m[6].role == Role::Tool && m[6].tool_call_id == "toolu_9" && m[6].name.empty() && m[6].content == "plain");
  }
  {
    ParsedRequest p = ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],
        "tools":[{"name":"get","description":"d","input_schema":{"type":"object","properties":{"k":{"type":"string"}},"required":["k"]}},{"name":"nop"}],
        "tool_choice":{"type":"any","disable_parallel_tool_use":true}})");
    CHECK(p.chat.tools.size() == 2 && p.chat.tool_choice == ToolChoiceMode::Required);
    CHECK(rue::json::dump(p.chat.tools.at(0)) ==
          R"({"type":"function","function":{"name":"get","description":"d","parameters":{"type":"object","properties":{"k":{"type":"string"}},"required":["k"]}}})");
    CHECK(ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"tools":[{"name":"a"}],"tool_choice":{"type":"tool","name":"a"}})")
              .chat.tool_choice_name == "a");
    CHECK(ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"tools":[{"name":"a"}],"tool_choice":{"type":"none"}})")
              .chat.tool_choice == ToolChoiceMode::None);
  }
  // thinking / effort mapping
  auto eff = [](const char* extra, Effort def = Effort::Medium) {
    return ant((std::string(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}])") + extra + "}").c_str(), def).chat.effort;
  };
  CHECK(eff("") == Effort::Medium);
  CHECK(eff("", Effort::Off) == Effort::Off);
  CHECK(eff(R"(,"thinking":{"type":"disabled"})") == Effort::Off);
  CHECK(eff(R"(,"thinking":{"type":"between_tools"})") == Effort::Off);
  CHECK(eff(R"(,"thinking":{"type":"disabled"},"output_config":{"effort":"high"})") == Effort::Off);
  CHECK(eff(R"(,"thinking":{"type":"adaptive"})") == Effort::Medium);
  CHECK(eff(R"(,"thinking":{"type":"adaptive"})", Effort::Off) == Effort::Medium);
  CHECK(eff(R"(,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"})") == Effort::Low);
  CHECK(eff(R"(,"output_config":{"effort":"xhigh"})") == Effort::XHigh);
  CHECK(eff(R"(,"output_config":{"effort":"max"})") == Effort::XHigh);
  CHECK(eff(R"(,"output_config":{"effort":"high"})", Effort::Off) == Effort::High);
  CHECK(eff(R"(,"thinking":{"type":"enabled","budget_tokens":1024})") == Effort::Low);
  CHECK(eff(R"(,"thinking":{"type":"enabled","budget_tokens":4000})") == Effort::Medium);
  CHECK(eff(R"(,"thinking":{"type":"enabled","budget_tokens":10000})") == Effort::High);
  CHECK(eff(R"(,"thinking":{"type":"enabled","budget_tokens":31999})") == Effort::XHigh);
  CHECK(eff(R"(,"thinking":{"type":"enabled","budget_tokens":2000},"output_config":{"effort":"high"})") == Effort::High);
  CHECK(ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"enabled","budget_tokens":4000}})")
            .chat.reasoning_budget_tokens == 4000);
  CHECK(ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"adaptive","display":"omitted"}})").omit_thinking);
  CHECK(!ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"adaptive","display":"summarized"}})").omit_thinking);
  // count_tokens needs no max_tokens
  CHECK(ant(R"({"messages":[{"role":"user","content":"x"}]})", Effort::Medium, true).chat.max_tokens == -1);
  // rejections
  expect_bad([] { ant(R"({"messages":[{"role":"user","content":"x"}]})"); }, "max_tokens", "max_tokens missing");
  expect_bad([] { ant(R"({"max_tokens":10})"); }, "messages", "no messages");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user"}]})"); }, "content", "no content");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"robot","content":"x"}]})"); }, "role", "bad role");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":[{"type":"image","source":{}}]}]})"); }, "image", "image block");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":[{"type":"document"}]}]})"); }, "document", "document block");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":[{"type":"tool_use","id":"a","name":"b","input":{}}]}]})"); }, "assistant", "tool_use in user");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"assistant","content":[{"type":"tool_result","tool_use_id":"a","content":"x"}]}]})"); }, "user", "tool_result in assistant");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"tools":[{"type":"web_search_20250305","name":"w"}]})"); }, "web_search", "server tool");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"thinking":{"type":"turbo"}})"); }, "thinking.type", "thinking type");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"output_config":{"effort":"extreme"}})"); }, "effort", "effort value");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":"x"}],"tool_choice":{"type":"any"}})"); }, "tools", "any without tools");
  expect_bad([] { ant(R"({"max_tokens":10,"messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"a","content":[{"type":"image"}]}]}]})"); }, "image", "image in tool_result");
}

// ---------------------------------------------------------------------------------------------------------------
// wire output

struct MemOut : Output {
  std::vector<std::string> writes;
  bool started = false, ended = false, peer_gone = false;
  int fail_after = -1;   // writes that succeed before the "socket" breaks
  bool start_stream() override {
    started = true;
    return !peer_gone;
  }
  bool write(std::string_view s) override {
    if (fail_after == 0) return false;
    if (fail_after > 0) --fail_after;
    writes.emplace_back(s);
    return true;
  }
  void end_stream() override { ended = true; }
  bool gone() override { return peer_gone; }
  std::string all() const {
    std::string s;
    for (const auto& w : writes) s += w;
    return s;
  }
};

static Stats sample_stats() {
  Stats s;
  s.prompt_tokens = 10;
  s.cached_tokens = 4;
  s.completion_tokens = 7;
  s.reasoning_tokens = 2;
  s.prompt_ms = 12.5;
  s.generation_ms = 70;
  s.draft_tokens = 5;
  s.draft_accepted = 3;
  return s;
}

static void play(Responder& r, bool tool) {
  r.prompt_done(10, 4);
  r.reasoning("think ");
  r.reasoning("more");
  r.content("Hel");
  r.content("lo \"q\"\n");
  if (tool) {
    ToolCall c;
    c.id = "call_1";
    c.name = "get_weather";
    c.arguments = rue::json::parse("{\"city\":\"Paris\"}");
    r.tool_call(c);
  }
  Finish f;
  f.reason = tool ? FinishReason::ToolCalls : FinishReason::Stop;
  f.stats = sample_stats();
  r.finish(f);
}

static ResponseMeta meta_of(const char* id) {
  ResponseMeta m;
  m.id = id;
  m.created = 1700000000;
  m.model = "m";
  return m;
}

static std::vector<std::string> event_names(const std::string& sse) {
  std::vector<std::string> out;
  size_t i = 0;
  while ((i = sse.find("event: ", i)) != std::string::npos) {
    size_t e = sse.find('\n', i);
    out.push_back(sse.substr(i + 7, e - i - 7));
    i = e;
  }
  return out;
}

// Golden wire output. Reviewed by hand against the OpenAI chat-completions and Anthropic streaming references.
static const std::string G_ANTHROPIC_PLAIN = R"GOLD({"id":"msg_test","type":"message","role":"assistant","model":"m","content":[{"type":"thinking","thinking":"think more","signature":""},{"type":"text","text":"Hello \"q\"\n"}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":7},"timings":{"cache_n":4,"prompt_n":6,"prompt_ms":12.5,"prompt_per_token_ms":2.0833333333333335,"prompt_per_second":480.0,"predicted_n":7,"predicted_ms":70.0,"predicted_per_token_ms":10.0,"predicted_per_second":100.0,"draft_n":5,"draft_n_accepted":3}})GOLD";

static const std::string G_ANTHROPIC_STREAM_TOOL = R"GOLD(event: message_start
data: {"type":"message_start","message":{"id":"msg_test","type":"message","role":"assistant","content":[],"model":"m","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":0}}}

event: ping
data: {"type":"ping"}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":"","signature":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"think "}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"more"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":""}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: content_block_start
data: {"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hel"}}

event: content_block_delta
data: {"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"lo \"q\"\n"}}

event: content_block_stop
data: {"type":"content_block_stop","index":1}

event: content_block_start
data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"call_1","name":"get_weather","input":{}}}

event: content_block_delta
data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"city\":\"Paris\"}"}}

event: content_block_stop
data: {"type":"content_block_stop","index":2}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"tool_use","stop_sequence":null},"usage":{"input_tokens":6,"cache_creation_input_tokens":0,"cache_read_input_tokens":4,"output_tokens":7}}

event: message_stop
data: {"type":"message_stop"}

)GOLD";

static const std::string G_OPENAI_PLAIN_TOOL = R"GOLD({"id":"chatcmpl-test","object":"chat.completion","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"message":{"role":"assistant","content":"Hello \"q\"\n","reasoning_content":"think more","tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"logprobs":null,"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":2}},"timings":{"cache_n":4,"prompt_n":6,"prompt_ms":12.5,"prompt_per_token_ms":2.0833333333333335,"prompt_per_second":480.0,"predicted_n":7,"predicted_ms":70.0,"predicted_per_token_ms":10.0,"predicted_per_second":100.0,"draft_n":5,"draft_n_accepted":3}})GOLD";

static const std::string G_OPENAI_STREAM_TOOL = R"GOLD(data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"reasoning_content":"think "},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"reasoning_content":"more"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"content":"lo \"q\"\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}],"timings":{"cache_n":4,"prompt_n":6,"prompt_ms":12.5,"prompt_per_token_ms":2.0833333333333335,"prompt_per_second":480.0,"predicted_n":7,"predicted_ms":70.0,"predicted_per_token_ms":10.0,"predicted_per_second":100.0,"draft_n":5,"draft_n_accepted":3}}

data: [DONE]

)GOLD";

static const std::string G_OPENAI_STREAM_USAGE = R"GOLD(data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"reasoning_content":"think "},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"reasoning_content":"more"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{"content":"lo \"q\"\n"},"finish_reason":null}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: {"id":"chatcmpl-test","object":"chat.completion.chunk","created":1700000000,"model":"m","system_fingerprint":"rue","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":7,"total_tokens":17,"prompt_tokens_details":{"cached_tokens":4},"completion_tokens_details":{"reasoning_tokens":2}},"timings":{"cache_n":4,"prompt_n":6,"prompt_ms":12.5,"prompt_per_token_ms":2.0833333333333335,"prompt_per_second":480.0,"predicted_n":7,"predicted_ms":70.0,"predicted_per_token_ms":10.0,"predicted_per_second":100.0,"draft_n":5,"draft_n_accepted":3}}

data: [DONE]

)GOLD";


static void test_wire() {
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("chatcmpl-test"), true, true, o);
    play(*r, false);
    check_eq(o.all(), G_OPENAI_STREAM_USAGE, "openai stream with usage");
    CHECK(o.started && o.ended && !r->take_reply());
    CHECK(o.writes.size() == 6);   // role, 2 reasoning, 2 content, then finish + usage + [DONE] in one write
    CHECK(o.writes.back().find("data: [DONE]\n\n") != std::string::npos);
  }
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("chatcmpl-test"), true, false, o);
    play(*r, true);
    check_eq(o.all(), G_OPENAI_STREAM_TOOL, "openai stream with tool call, no usage block");
  }
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("chatcmpl-test"), false, false, o);
    play(*r, true);
    CHECK(!o.started && !o.ended && o.writes.empty());
    auto rep = r->take_reply();
    CHECK(rep && rep->status == 200);
    check_eq(rep->body, G_OPENAI_PLAIN_TOOL, "openai plain with tool call");
  }
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_test"), true, false, o);
    play(*r, true);
    check_eq(o.all(), G_ANTHROPIC_STREAM_TOOL, "anthropic stream with thinking and tool_use");
    CHECK((event_names(o.all()) ==
           std::vector<std::string>{"message_start", "ping", "content_block_start", "content_block_delta", "content_block_delta",
                                    "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta",
                                    "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta",
                                    "content_block_stop", "message_delta", "message_stop"}));
  }
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_test"), false, false, o);
    play(*r, false);
    auto rep = r->take_reply();
    CHECK(rep && rep->status == 200);
    check_eq(rep->body, G_ANTHROPIC_PLAIN, "anthropic plain");
  }

  // stop sequence, length, tool calls normalisation
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_t"), false, false, o);
    r->content("abc");
    Finish f;
    f.reason = FinishReason::Stop;
    f.stop_sequence = "END";
    f.stats = sample_stats();
    r->finish(f);
    Value v = rue::json::parse(r->take_reply()->body);
    CHECK(v["stop_reason"].as_string() == "stop_sequence" && v["stop_sequence"].as_string() == "END");
  }
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_t"), false, false, o);
    r->reasoning("only thinking");
    Finish f;
    f.reason = FinishReason::Length;
    f.stats = sample_stats();
    r->finish(f);
    Value v = rue::json::parse(r->take_reply()->body);
    CHECK(v["stop_reason"].as_string() == "max_tokens" && v["content"].size() == 1 && v["content"].at(0)["type"].as_string() == "thinking");
  }
  {
    MemOut o;   // a backend that reports Stop after emitting a tool call: the server says tool_calls
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    ToolCall c;
    c.name = "f";
    c.arguments = Value::object();
    r->tool_call(c);
    Finish f;
    f.reason = FinishReason::Stop;
    r->finish(f);
    Value v = rue::json::parse(r->take_reply()->body);
    CHECK(v["choices"].at(0)["finish_reason"].as_string() == "tool_calls");
    CHECK(v["choices"].at(0)["message"]["content"].is_null());
    const std::string& id = v["choices"].at(0)["message"]["tool_calls"].at(0)["id"].as_string();
    CHECK(id.rfind("call_", 0) == 0 && id.size() > 10);   // the server made one up
  }
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    r->content("cut");
    Finish f;
    f.reason = FinishReason::Length;
    r->finish(f);
    CHECK(rue::json::parse(r->take_reply()->body)["choices"].at(0)["finish_reason"].as_string() == "length");
  }
  // omitted thinking text
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_t"), true, true, o);
    r->reasoning("secret");
    r->content("answer");
    Finish f;
    r->finish(f);
    const std::string s = o.all();
    CHECK(s.find("secret") == std::string::npos && s.find("\"thinking\":\"\"") != std::string::npos &&
          s.find("signature_delta") != std::string::npos && s.find("answer") != std::string::npos);
  }

  // errors
  {
    MemOut o;   // stream, error before anything was sent: a plain HTTP error answer
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    Finish f;
    f.reason = FinishReason::Error;
    f.error_kind = ErrorKind::InvalidRequest;
    f.error_message = "prompt too long";
    r->finish(f);
    auto rep = r->take_reply();
    CHECK(!o.started && rep && rep->status == 400);
    check_eq(rep->body, R"({"error":{"message":"prompt too long","type":"invalid_request_error","param":null,"code":null}})", "openai 400 body");
  }
  {
    MemOut o;   // stream, error after the stream began: an error event, then [DONE]
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    r->content("x");
    r->fail(ErrorKind::Internal, "kaput");
    CHECK(!r->take_reply() && o.ended);
    check_eq(o.writes.back(), "data: {\"error\":{\"message\":\"kaput\",\"type\":\"server_error\",\"param\":null,\"code\":null}}\n\ndata: [DONE]\n\n",
             "openai mid-stream error");
  }
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_t"), true, false, o);
    r->content("x");
    r->fail(ErrorKind::Internal, "kaput");
    CHECK(o.ended);
    check_eq(o.writes.back(), "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\"kaput\"}}\n\n",
             "anthropic mid-stream error");
  }
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("msg_t"), false, false, o);
    r->fail(ErrorKind::InvalidRequest, "bad");
    auto rep = r->take_reply();
    CHECK(rep && rep->status == 400);
    check_eq(rep->body, R"({"type":"error","error":{"type":"invalid_request_error","message":"bad"}})", "anthropic 400 body");
  }
  {
    MemOut o;   // cancelled: 503 in non-stream, an error event in stream
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    Finish f;
    f.reason = FinishReason::Cancelled;
    r->finish(f);
    CHECK(r->take_reply()->status == 503);
  }
  check_eq(error_body(Dialect::OpenAI, 401, "no"), R"({"error":{"message":"no","type":"authentication_error","param":null,"code":null}})", "401 openai");
  check_eq(error_body(Dialect::Anthropic, 413, "big"), R"({"type":"error","error":{"type":"request_too_large","message":"big"}})", "413 anthropic");
  check_eq(error_body(Dialect::OpenAI, 400, "m", "", "messages"), R"({"error":{"message":"m","type":"invalid_request_error","param":"messages","code":null}})", "param");

  // the client goes away: every sink call says so and nothing more is written
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    CHECK(r->content("a"));
    o.peer_gone = true;
    CHECK(r->cancelled());
    CHECK(!r->content("b"));
    CHECK(!r->reasoning("c"));
    CHECK(o.writes.size() == 2);   // role chunk + "a"
  }
  {
    MemOut o;   // a write that fails (broken socket) is noticed by the next call
    o.fail_after = 3;
    auto r = make_anthropic_responder(meta_of("msg_t"), true, false, o);
    CHECK(r->content("a"));          // message_start+ping, then block start: the second write fails
    CHECK(!r->content("b"));
    CHECK(r->cancelled());
  }
  {
    MemOut o;
    o.peer_gone = true;   // non-streaming: the sink still reports it
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    CHECK(!r->content("a"));
  }
  // finish twice: the second one is ignored
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    Finish f;
    r->finish(f);
    Finish g;
    g.reason = FinishReason::Error;
    r->finish(g);
    r->fail(ErrorKind::Internal, "late");
    CHECK(r->take_reply()->status == 200);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// dummy backend behind the responders

static Value run_dummy(DummyBackend& be, const ParsedRequest& pr, bool anthropic, bool cancel_after_first = false) {
  MemOut o;
  ResponseMeta m = meta_of(anthropic ? "msg_d" : "chatcmpl-d");
  auto r = anthropic ? make_anthropic_responder(m, false, false, o) : make_openai_responder(m, false, false, o);
  (void)cancel_after_first;
  be.generate(0, pr.chat, *r);
  CHECK(r->finished());
  auto rep = r->take_reply();
  CHECK(rep.has_value());
  return rue::json::parse(rep->body);
}

static void test_dummy() {
  DummyConfig dc;
  dc.tokens_per_second = 0;      // unpaced
  dc.prefill_tokens_per_second = 0;
  dc.answer_tokens = 20;
  dc.reasoning_tokens = 5;
  DummyBackend be(dc);

  Value v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"none"})"), false);
  CHECK(v["usage"]["completion_tokens"].as_int() == 20 && v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_int() == 0);
  CHECK(v["choices"].at(0)["message"]["reasoning_content"].is_null());
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "stop");
  CHECK(v["timings"]["predicted_n"].as_int() == 20 && v["timings"]["draft_n_accepted"].as_int() == 12);

  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"})"), false);
  CHECK(v["usage"]["completion_tokens_details"]["reasoning_tokens"].as_int() == 10);   // 5 x 2
  CHECK(v["usage"]["completion_tokens"].as_int() == 30);
  CHECK(!v["choices"].at(0)["message"]["reasoning_content"].as_string().empty());

  // max_tokens counts reasoning tokens; reaching it is "length"
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":12})"), false);
  CHECK(v["usage"]["completion_tokens"].as_int() == 12 && v["choices"].at(0)["finish_reason"].as_string() == "length");
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"hi"}],"max_tokens":3})"), false);
  CHECK(v["usage"]["completion_tokens"].as_int() == 3 && v["choices"].at(0)["message"]["content"].as_string().empty());

  // tool call
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"Please use the tool now"}],"reasoning_effort":"none",
      "tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"enum":["c","f"]}},"required":["city","days","unit"]}}}]})"),
        false);
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "tool_calls");
  const Value& tc = v["choices"].at(0)["message"]["tool_calls"].at(0);
  CHECK(tc["function"]["name"].as_string() == "get_weather");
  CHECK(rue::json::parse(tc["function"]["arguments"].as_string()) == rue::json::parse(R"({"city":"example","days":1,"unit":"c"})"));
  // no "tool" in the message: no tool call
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"hello"}],"reasoning_effort":"none",
      "tools":[{"type":"function","function":{"name":"f"}}]})"), false);
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "stop");
  // tool_choice none suppresses it
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"use the tool"}],"reasoning_effort":"none","tool_choice":"none",
      "tools":[{"type":"function","function":{"name":"f"}}]})"), false);
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "stop");
  // a tool result gets a text answer
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"use the tool"},
      {"role":"assistant","content":null,"tool_calls":[{"id":"c","type":"function","function":{"name":"f","arguments":"{}"}}]},
      {"role":"tool","tool_call_id":"c","content":"sunny"}],"reasoning_effort":"none","tools":[{"type":"function","function":{"name":"f"}}]})"),
        false);
  CHECK(v["choices"].at(0)["message"]["content"].as_string() == "The tool returned: sunny");

  // echo, stop strings, dump
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"echo: héllo wörld 😀 end"}],"reasoning_effort":"none"})"), false);
  CHECK(v["choices"].at(0)["message"]["content"].as_string() == "h\xc3\xa9llo w\xc3\xb6rld \xf0\x9f\x98\x80 end");
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"echo: one two STOP three"}],"stop":["STOP"],"reasoning_effort":"none"})"), false);
  CHECK(v["choices"].at(0)["message"]["content"].as_string() == "one two ");
  v = run_dummy(be, ant(R"({"max_tokens":50,"messages":[{"role":"user","content":"echo: one two STOP three"}],"stop_sequences":["STOP"],"thinking":{"type":"disabled"}})"), true);
  CHECK(v["stop_reason"].as_string() == "stop_sequence" && v["stop_sequence"].as_string() == "STOP");
  v = run_dummy(be, ant(R"({"max_tokens":50,"system":"S","messages":[{"role":"user","content":"[[dump]] x"}],"temperature":0.25,"thinking":{"type":"disabled"}})"), true);
  Value d = rue::json::parse(v["content"].at(0)["text"].as_string());
  CHECK(d["messages"].at(0)["role"].as_string() == "system" && d["messages"].at(1)["content"].as_string() == "[[dump]] x");
  CHECK(d["sampling"]["temperature"].as_double() == 0.25 && d["effort"].as_string() == "off" && d["max_tokens"].as_int() == 50);

  // cached prompt: the second identical request reads (almost) nothing
  {
    MemOut o1, o2;
    ParsedRequest p = oai(R"({"messages":[{"role":"user","content":"echo: a fairly long prompt so that the cache has something to match"}],"reasoning_effort":"none"})");
    auto r1 = make_openai_responder(meta_of("c1"), false, false, o1);
    DummyBackend be2(dc);
    be2.generate(0, p.chat, *r1);
    auto r2 = make_openai_responder(meta_of("c2"), false, false, o2);
    be2.generate(0, p.chat, *r2);
    Value u1 = rue::json::parse(r1->take_reply()->body), u2 = rue::json::parse(r2->take_reply()->body);
    CHECK(u1["usage"]["prompt_tokens_details"]["cached_tokens"].as_int() == 0);
    CHECK(u2["usage"]["prompt_tokens_details"]["cached_tokens"].as_int() > 10);
    CHECK(u2["timings"]["cache_n"].as_int() == u2["usage"]["prompt_tokens_details"]["cached_tokens"].as_int());
    CHECK(u2["timings"]["prompt_n"].as_int() + u2["timings"]["cache_n"].as_int() == u2["usage"]["prompt_tokens"].as_int());
  }
  // count_prompt_tokens grows with the content
  CHECK(be.count_prompt_tokens(oai(R"({"messages":[{"role":"user","content":"hi"}]})").chat) <
        be.count_prompt_tokens(oai(R"({"messages":[{"role":"user","content":"hi there, this is a longer message"}]})").chat));

  // a client that is gone stops the dummy: finish reason cancelled
  {
    MemOut o;
    o.peer_gone = true;
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    DummyConfig slow = dc;
    slow.tokens_per_second = 50;
    DummyBackend sb(slow);
    double t0 = rue::now_s();
    sb.generate(0, oai(R"({"messages":[{"role":"user","content":"hi"}]})").chat, *r);
    CHECK(rue::now_s() - t0 < 0.5);
    CHECK(r->finished() && r->result().reason == FinishReason::Cancelled);
  }
}

// Golden request pairs: a client request and the ChatRequest the backend receives (as the dummy backend prints it).
static void test_request_goldens() {
  ApiConfig cfg;
  const char* openai_request = R"GOLD({"model":"gpt-x","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":[{"type":"text","text":"Weather in Paris?"}]},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"call_1","content":"18C, cloudy"},{"role":"user","content":"Thanks. Summarize."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","reasoning_effort":"low","max_completion_tokens":256,"temperature":0.7,"top_p":0.95,"top_k":40,"presence_penalty":0.5,"frequency_penalty":0.25,"seed":42,"stop":["###"],"stream":true,"stream_options":{"include_usage":true},"cache_prompt":false,"unknown_field":1})GOLD";
  const char* openai_expected = R"GOLD({"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":"","tool_calls":[{"id":"call_1","name":"get_weather","arguments":{"city":"Paris"}}]},{"role":"tool","content":"18C, cloudy","tool_call_id":"call_1"},{"role":"user","content":"Thanks. Summarize."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","tool_choice_name":"","effort":"low","reasoning_budget_tokens":-1,"max_tokens":256,"stop":["###"],"sampling":{"temperature":0.7,"top_p":0.95,"top_k":40,"presence_penalty":0.5,"frequency_penalty":0.25,"seed":42},"cache_prompt":false,"stream":true})GOLD";
  ParsedRequest p = parse_openai_chat(rue::json::parse(openai_request), cfg);
  check_eq(rue::json::dump(DummyBackend::describe(p.chat)), openai_expected, "openai request -> ChatRequest");
  CHECK(p.stream && p.include_usage);

  const char* anthropic_request = R"GOLD({"model":"claude-x","max_tokens":1024,"system":[{"type":"text","text":"Be brief."},{"type":"text","text":"Use tools."}],"messages":[{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":[{"type":"thinking","thinking":"I should call the tool.","signature":"abc"},{"type":"text","text":"Checking."},{"type":"tool_use","id":"toolu_1","name":"get_weather","input":{"city":"Paris"}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"18C, cloudy"}]},{"type":"text","text":"Thanks. Summarize."}]}],"tools":[{"name":"get_weather","description":"Current weather","input_schema":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}],"tool_choice":{"type":"tool","name":"get_weather"},"thinking":{"type":"enabled","budget_tokens":10000},"stop_sequences":["###"],"temperature":0.7,"top_p":0.95,"top_k":40,"stream":true,"metadata":{"user_id":"u1"}})GOLD";
  const char* anthropic_expected = R"GOLD({"messages":[{"role":"system","content":"Be brief.\n\nUse tools."},{"role":"user","content":"Weather in Paris?"},{"role":"assistant","content":"Checking.","reasoning":"I should call the tool.","tool_calls":[{"id":"toolu_1","name":"get_weather","arguments":{"city":"Paris"}}]},{"role":"tool","content":"18C, cloudy","tool_call_id":"toolu_1","name":"get_weather"},{"role":"user","content":"Thanks. Summarize."}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"named","tool_choice_name":"get_weather","effort":"high","reasoning_budget_tokens":10000,"max_tokens":1024,"stop":["###"],"sampling":{"temperature":0.7,"top_p":0.95,"top_k":40},"cache_prompt":true,"stream":true})GOLD";
  ParsedRequest q = parse_anthropic_messages(rue::json::parse(anthropic_request), cfg);
  check_eq(rue::json::dump(DummyBackend::describe(q.chat)), anthropic_expected, "anthropic request -> ChatRequest");
  CHECK(q.stream && !q.include_usage);
}


// ---------------------------------------------------------------------------------------------------------------
// regressions found by the adversarial pass (serverqa, 2026-12-12)

// What a client reassembles from the SSE writes of an OpenAI stream: the content and reasoning text, and whether
// every data line is valid JSON (a byte-split code point used to become U+FFFD inside the stream).
static void openai_texts(const std::string& sse, std::string& content, std::string& reasoning, bool& all_valid) {
  size_t i = 0;
  all_valid = true;
  while (i < sse.size()) {
    size_t e = sse.find("\n\n", i);
    if (e == std::string::npos) break;
    std::string ev = sse.substr(i, e - i);
    i = e + 2;
    if (ev.rfind("data: ", 0) != 0 || ev == "data: [DONE]") continue;
    auto v = rue::json::try_parse(ev.substr(6));
    if (!v) {
      all_valid = false;
      continue;
    }
    for (const Value& ch : (*v)["choices"].is_array() ? (*v)["choices"].as_array() : rue::json::Array{}) {
      content += ch["delta"].get_string("content");
      reasoning += ch["delta"].get_string("reasoning_content");
    }
  }
}

static void anthropic_texts(const std::string& sse, std::string& text, std::string& thinking) {
  size_t i = 0;
  while (i < sse.size()) {
    size_t e = sse.find("\n\n", i);
    if (e == std::string::npos) break;
    std::string ev = sse.substr(i, e - i);
    i = e + 2;
    size_t d = ev.find("\ndata: ");
    if (d == std::string::npos) continue;
    auto v = rue::json::try_parse(ev.substr(d + 7));
    CHECK(v.has_value());
    if (!v || (*v)["type"].as_string() != "content_block_delta") continue;
    const Value& dl = (*v)["delta"];
    if (dl["type"].as_string() == "text_delta") text += dl["text"].as_string();
    if (dl["type"].as_string() == "thinking_delta") thinking += dl["thinking"].as_string();
  }
}

static void test_utf8_split() {
  const std::string text = "h\xc3\xa9llo \xe6\x97\xa5\xe6\x9c\xac \xf0\x9f\x98\x80 end";   // 2-, 3- and 4-byte sequences
  Finish f;
  f.stats = sample_stats();
  for (bool anthropic : {false, true}) {
    for (size_t step : {size_t{1}, size_t{2}, size_t{3}}) {
      MemOut o;
      auto r = anthropic ? make_anthropic_responder(meta_of("m"), true, false, o) : make_openai_responder(meta_of("c"), true, false, o);
      for (size_t i = 0; i < text.size(); i += step) r->reasoning(std::string_view(text).substr(i, step));
      for (size_t i = 0; i < text.size(); i += step) r->content(std::string_view(text).substr(i, step));
      r->finish(f);
      std::string c, rs;
      bool valid = true;
      if (anthropic) anthropic_texts(o.all(), c, rs);
      else openai_texts(o.all(), c, rs, valid);
      CHECK(valid && c == text && rs == text);
      // no write ever carries an incomplete sequence: every write is valid UTF-8 as a whole
      for (const std::string& w : o.writes) CHECK(rue::json::valid_utf8(w));
    }
  }
  // text that ends inside a code point: the tail is sent at the end (as U+FFFD), nothing is lost silently, and a
  // switch from reasoning to content flushes the held bytes of the reasoning in order
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    r->reasoning("ab\xe6\x97");   // incomplete
    r->content("x");              // other kind: the held reasoning bytes go out first
    r->content("y\xf0\x9f");      // incomplete at the end of the answer
    r->finish(f);
    std::string c, rs;
    bool valid = true;
    openai_texts(o.all(), c, rs, valid);
    CHECK(valid && rs == "ab" + rue::json::sanitize_utf8("\xe6\x97") && c == "xy" + rue::json::sanitize_utf8("\xf0\x9f"));
    CHECK(rs.size() > 2 && c.size() > 2);
  }
  // not a lead byte, or a stray continuation byte: nothing is held back for it
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), true, false, o);
    r->content("a\x80");
    r->content("b\xff");
    r->finish(f);
    std::string c, rs;
    bool valid = true;
    openai_texts(o.all(), c, rs, valid);
    CHECK(valid && c == "a\xef\xbf\xbd" "b\xef\xbf\xbd");
  }
  // a tool call after a held tail flushes it first (order on the wire: text, then the call)
  {
    MemOut o;
    auto r = make_anthropic_responder(meta_of("m"), true, false, o);
    r->content("t\xc3");
    ToolCall tc;
    tc.name = "f";
    tc.arguments = Value::object();
    r->tool_call(tc);
    Finish g;
    g.stats = sample_stats();
    r->finish(g);
    std::string t, th;
    anthropic_texts(o.all(), t, th);
    CHECK(t == "t" + rue::json::sanitize_utf8("\xc3"));
  }
  // the non-streaming answer is assembled from the raw bytes and is whole
  {
    MemOut o;
    auto r = make_openai_responder(meta_of("c"), false, false, o);
    for (size_t i = 0; i < text.size(); ++i) r->content(std::string_view(text).substr(i, 1));
    r->finish(f);
    CHECK(rue::json::parse(r->take_reply()->body)["choices"].at(0)["message"]["content"].as_string() == text);
  }
}

static void test_qa_requests() {
  // an Anthropic message without content blocks, or one that keeps nothing after the server drops its blocks, used
  // to leave ChatRequest::messages empty: the backend then read messages.back() of an empty vector
  expect_bad([] { ant(R"({"max_tokens":5,"messages":[{"role":"user","content":[]}]})"); }, "empty array", "empty content array");
  expect_bad([] { ant(R"({"max_tokens":5,"messages":[{"role":"user","content":[{"type":"redacted_thinking","data":"x"}]}]})"); },
             "at least one message", "only redacted_thinking");
  expect_bad([] { ant(R"({"max_tokens":5,"messages":[{"role":"user","content":[]}]})", Effort::Medium, true); }, "empty array",
             "empty content array (count_tokens)");
  CHECK(ant(R"({"max_tokens":5,"messages":[{"role":"user","content":""}]})").chat.messages.size() == 1);

  // clients written for llama.cpp / vLLM send top_k = -1 and max_tokens = -1 for "off" / "no limit"
  ParsedRequest p = oai(R"({"messages":[{"role":"user","content":"x"}],"top_k":-1,"max_tokens":-1})");
  CHECK(p.chat.sampling.top_k && *p.chat.sampling.top_k == 0 && p.chat.max_tokens == -1);
  p = oai(R"({"messages":[{"role":"user","content":"x"}],"max_completion_tokens":-1,"max_tokens":7})");
  CHECK(p.chat.max_tokens == 7);
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":0})"); }, "at least 1", "max_tokens 0");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":-2})"); }, "'max_tokens'", "max_tokens -2");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"max_tokens":-9223372036854775807})"); }, "'max_tokens'",
             "max_tokens -2^63");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"top_k":-99999999999})"); }, "'top_k'", "top_k out of int range");
  expect_bad([] { ant(R"({"max_tokens":5,"messages":[{"role":"user","content":"x"}],"top_k":-1})"); }, "'top_k'", "anthropic top_k -1");

  // tool parameters must be a JSON schema object (the backend renders them into the prompt)
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":"str"}}]})"); },
             "parameters", "parameters is a string");
  expect_bad([] { oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":[1]}}]})"); },
             "parameters", "parameters is an array");
  CHECK(oai(R"({"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"f","parameters":null}}]})").chat.tools.size() == 1);

  // the dummy copes with tool schemas whose inner keys have the wrong kind (it used to throw: HTTP 500)
  DummyConfig dc;
  dc.tokens_per_second = 0;
  dc.prefill_tokens_per_second = 0;
  dc.answer_tokens = 3;
  DummyBackend be(dc);
  Value v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"use the tool"}],"reasoning_effort":"none","tools":[{"type":"function",
      "function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":["string"]},"b":{"type":{"x":1}},"c":{"enum":5}},"required":"a"}}}]})"),
                      false);
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "tool_calls");
  v = run_dummy(be, oai(R"({"messages":[{"role":"user","content":"use the tool"}],"reasoning_effort":"none","tools":[{"type":"function",
      "function":{"name":"f","parameters":{"type":"object","properties":{"a":7,"b":null},"required":[1,"a"]}}}]})"),
                false);
  CHECK(v["choices"].at(0)["finish_reason"].as_string() == "tool_calls");
}


static void test_qa_http() {
  // a stream of empty lines before the request line used to be kept in the buffer without limit (1.5 GB of RSS for
  // 1.5 GB sent): a few are ignored (RFC 9112 2.2), a flood is an error
  std::string few(2 * 200, '\0');
  for (size_t i = 0; i < few.size(); i += 2) {
    few[i] = '\r';
    few[i + 1] = '\n';
  }
  const std::string req = "GET /a HTTP/1.1\r\n\r\n";
  for (size_t step : {few.size() + req.size(), size_t{1}, size_t{7}}) {
    Parsed r = parse_split(few + req, step);
    CHECK(r.state == RequestParser::State::Done && r.req.path == "/a");
  }
  std::string flood(2 * 5000, '\0');
  for (size_t i = 0; i < flood.size(); i += 2) {
    flood[i] = '\r';
    flood[i + 1] = '\n';
  }
  expect_error(flood + req, 400, "flood of empty lines");
  expect_error(std::string(100000, '\n') + req, 400, "flood of bare LFs");
  // the allowance is per request: a keep-alive connection can send a few empty lines before every request
  {
    RequestParser p;
    std::string two = few + req + few + req;
    RequestParser::State st = p.feed(two.data(), two.size());
    CHECK(st == RequestParser::State::Done && p.request().path == "/a");
    st = p.next();
    CHECK(st == RequestParser::State::Done && p.request().path == "/a");
  }
  // a long pipelined stream (every recv ends in the middle of a request) must not pile up in the buffer
  {
    RequestParser p;
    const std::string one = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello";
    std::string stream;
    for (int i = 0; i < 4000; ++i) stream += one;
    size_t max_buf = 0;
    int done = 0;
    for (size_t i = 0; i < stream.size(); i += 1000) {
      RequestParser::State st = p.feed(stream.data() + i, std::min<size_t>(1000, stream.size() - i));
      while (st == RequestParser::State::Done) {
        CHECK(p.request().body == "hello");
        ++done;
        st = p.next();
      }
      CHECK(st == RequestParser::State::NeedMore);
      max_buf = std::max(max_buf, p.buffer_size());
    }
    CHECK(done == 4000);
    CHECK(max_buf < 2500);   // a chunk plus the unfinished tail, not the 250 KB that went through
  }
  // 100,000 lone newlines delivered a chunk at a time: the error comes long before the end
  {
    RequestParser p;
    std::string chunk(4096, '\n');
    int fed = 0;
    RequestParser::State st = RequestParser::State::NeedMore;
    while (st == RequestParser::State::NeedMore && fed < 100) {
      st = p.feed(chunk.data(), chunk.size());
      ++fed;
    }
    CHECK(st == RequestParser::State::Error && p.error_status() == 400 && fed <= 2);
  }
}

static void run_all() {
  test_http();
  test_openai_request();
  test_anthropic_request();
  test_request_goldens();
  test_wire();
  test_dummy();
  test_utf8_split();
  test_qa_requests();
  test_qa_http();
}

int main() {
  try {
    run_all();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: uncaught exception: %s\n", e.what());
    ++g_bad;
  }
  if (g_bad) {
    std::fprintf(stderr, "server: %d of %d checks FAILED\n", g_bad, g_checks);
    return 1;
  }
  std::printf("server: ok (%d checks)\n", g_checks);
  return 0;
}
