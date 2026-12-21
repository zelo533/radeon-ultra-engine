#include "server/api.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <map>
#include <random>

#include "common/common.hpp"

namespace rue::server {

using json::Value;

// ---------------------------------------------------------------------------------------------------------------
// small enums

const char* role_name(Role r) {
  switch (r) {
    case Role::System: return "system";
    case Role::User: return "user";
    case Role::Assistant: return "assistant";
    case Role::Tool: return "tool";
  }
  return "?";
}

const char* effort_name(Effort e) {
  switch (e) {
    case Effort::Off: return "off";
    case Effort::Low: return "low";
    case Effort::Medium: return "medium";
    case Effort::High: return "high";
    case Effort::XHigh: return "xhigh";
  }
  return "?";
}

std::optional<Effort> parse_effort(std::string_view s) {
  std::string t(s);
  for (char& c : t) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  if (t == "off" || t == "none") return Effort::Off;
  if (t == "minimal" || t == "low") return Effort::Low;
  if (t == "medium") return Effort::Medium;
  if (t == "high") return Effort::High;
  if (t == "xhigh" || t == "max") return Effort::XHigh;
  return std::nullopt;
}

const char* finish_reason_name(FinishReason r) {
  switch (r) {
    case FinishReason::Stop: return "stop";
    case FinishReason::Length: return "length";
    case FinishReason::ToolCalls: return "tool_calls";
    case FinishReason::Cancelled: return "cancelled";
    case FinishReason::Error: return "error";
  }
  return "?";
}

Effort effort_from_budget_tokens(int budget) {
  if (budget <= 2048) return Effort::Low;
  if (budget <= 8192) return Effort::Medium;
  if (budget <= 24576) return Effort::High;
  return Effort::XHigh;
}

std::string random_hex(size_t n) {
  static thread_local std::mt19937_64 rng{std::random_device{}()};
  static const char hex[] = "0123456789abcdef";
  std::string s(n, '0');
  uint64_t bits = 0;
  int have = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!have) {
      bits = rng();
      have = 16;
    }
    s[i] = hex[bits & 15];
    bits >>= 4;
    --have;
  }
  return s;
}

void bad_request(std::string message, std::string param) {
  throw ApiException(400, "invalid_request_error", std::move(message), std::move(param));
}

// ---------------------------------------------------------------------------------------------------------------
// errors

const char* error_type_for_status(Dialect d, int status) {
  switch (status) {
    case 400: return "invalid_request_error";
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return d == Dialect::Anthropic ? "request_too_large" : "invalid_request_error";
    case 429: return "rate_limit_error";
    case 529: return "overloaded_error";
    default: break;
  }
  if (status >= 500) return d == Dialect::Anthropic ? "api_error" : "server_error";
  return "invalid_request_error";
}

std::string error_body(Dialect d, int status, std::string_view message, std::string_view type, std::string_view param) {
  std::string t(type.empty() ? error_type_for_status(d, status) : std::string(type));
  Value err = Value::object();
  if (d == Dialect::Anthropic) err.set("type", Value(t));   // field order as the real APIs print it
  err.set("message", Value(message));
  if (d == Dialect::OpenAI) err.set("type", Value(t));
  if (d == Dialect::OpenAI) {
    err.set("param", param.empty() ? Value(nullptr) : Value(param));
    err.set("code", Value(nullptr));
    Value root = Value::object();
    root.set("error", std::move(err));
    return json::dump(root);
  }
  Value root = Value::object();
  root.set("type", "error");
  root.set("error", std::move(err));
  return json::dump(root);
}

// ---------------------------------------------------------------------------------------------------------------
// request parsing, shared pieces

namespace {

std::string idx_path(const std::string& base, size_t i) { return base + "[" + std::to_string(i) + "]"; }

int clamp_int(int64_t v) { return static_cast<int>(std::min<int64_t>(v, INT_MAX)); }

// Text of a content value: string, null, or an array of text parts/blocks joined by `sep`.
std::string flatten_text(const Value& content, const std::string& where, const char* sep) {
  if (content.is_null()) return {};
  if (content.is_string()) return content.as_string();
  if (!content.is_array()) bad_request(where + " must be a string or an array of content parts", where);
  std::string out;
  bool first = true;
  const json::Array& parts = content.as_array();
  for (size_t i = 0; i < parts.size(); ++i) {
    const Value& p = parts[i];
    std::string pw = idx_path(where, i);
    if (p.is_string()) {
      if (!first) out += sep;
      out += p.as_string();
      first = false;
      continue;
    }
    if (!p.is_object()) bad_request(pw + " must be an object", pw);
    std::string type = p.get_string("type");
    if (type == "text" || type == "input_text" || type == "output_text") {
      const Value& t = p["text"];
      if (!t.is_string()) bad_request(pw + ".text must be a string", pw + ".text");
      if (!first) out += sep;
      out += t.as_string();
      first = false;
    } else {
      bad_request("unsupported content part type '" + type + "' at " + pw + " (this server is text only)", pw);
    }
  }
  return out;
}

Value normalize_arguments(const Value& args) {
  if (args.is_null()) return Value::object();
  if (args.is_string()) {
    const std::string& s = args.as_string();
    if (s.find_first_not_of(" \t\r\n") == std::string::npos) return Value::object();
    auto parsed = json::try_parse(s);
    if (parsed) return std::move(*parsed);
    return args;   // not JSON: the model gets the string as is
  }
  return args;
}

// OpenAI-shaped tool definitions (also the form handed to the backend).
Value make_tool(const std::string& name, const Value* description, const Value* parameters) {
  Value fn = Value::object();
  fn.set("name", name);
  if (description && description->is_string()) fn.set("description", *description);
  if (parameters && !parameters->is_null()) {
    fn.set("parameters", *parameters);
  } else {
    fn.set("parameters", Value::object({{"type", "object"}, {"properties", Value::object()}}));
  }
  Value tool = Value::object();
  tool.set("type", "function");
  tool.set("function", std::move(fn));
  return tool;
}

std::optional<double> number_in(const Value& body, const char* key, double lo, double hi) {
  const Value* v = body.find(key);
  if (!v || v->is_null()) return std::nullopt;
  if (!v->is_number()) bad_request(std::string("'") + key + "' must be a number", key);
  double d = v->as_double();
  if (!(d >= lo && d <= hi)) bad_request(strf("'%s' must be between %g and %g", key, lo, hi), key);
  return d;
}

std::optional<int> int_at_least(const Value& body, const char* key, int64_t lo) {
  const Value* v = body.find(key);
  if (!v || v->is_null()) return std::nullopt;
  if (!v->is_number()) bad_request(std::string("'") + key + "' must be an integer", key);
  int64_t n;
  try {
    n = v->as_int();
  } catch (const Error&) {
    bad_request(std::string("'") + key + "' must be an integer", key);
  }
  if (n < lo) bad_request(strf("'%s' must be at least %lld", key, static_cast<long long>(lo)), key);
  return clamp_int(n);
}

// negative_top_k_off: the OpenAI-compatible ecosystem (llama.cpp, vLLM and the UIs written for them) sends
// top_k = -1 for "disabled"; Anthropic's API only takes values >= 0.
void parse_common_sampling(const Value& body, ChatRequest& r, bool negative_top_k_off) {
  r.sampling.temperature = number_in(body, "temperature", 0.0, 2.0);
  r.sampling.top_p = number_in(body, "top_p", 0.0, 1.0);
  r.sampling.top_k = int_at_least(body, "top_k", negative_top_k_off ? INT_MIN : 0);
  if (r.sampling.top_k && *r.sampling.top_k < 0) r.sampling.top_k = 0;
  r.sampling.min_p = number_in(body, "min_p", 0.0, 1.0);
  r.sampling.presence_penalty = number_in(body, "presence_penalty", -2.0, 2.0);
  r.sampling.frequency_penalty = number_in(body, "frequency_penalty", -2.0, 2.0);
  if (const Value* s = body.find("seed"); s && !s->is_null()) {
    if (!s->is_number()) bad_request("'seed' must be an integer", "seed");
    try {
      r.sampling.seed = s->as_int();
    } catch (const Error&) {
      bad_request("'seed' must be an integer", "seed");
    }
  }
  r.cache_prompt = body.get_bool("cache_prompt", true);
}

void parse_stop(const Value& v, const char* key, ChatRequest& r) {
  if (v.is_null()) return;
  auto add = [&](const Value& s) {
    if (!s.is_string()) bad_request(std::string("'") + key + "' must be a string or an array of strings", key);
    if (!s.as_string().empty()) r.stop.push_back(s.as_string());
  };
  if (v.is_string()) {
    add(v);
  } else if (v.is_array()) {
    if (v.size() > 16) bad_request(std::string("'") + key + "' may hold at most 16 strings", key);
    for (const Value& s : v.as_array()) add(s);
  } else {
    bad_request(std::string("'") + key + "' must be a string or an array of strings", key);
  }
}

}  // namespace

// The backend relies on a request holding at least one message (messages.back() is the message to answer). Content
// blocks the server drops (redacted_thinking) can leave a request without any.
void require_conversation(const ChatRequest& r) {
  if (r.messages.empty()) bad_request("'messages' must contain at least one message with content", "messages");
}

// ---------------------------------------------------------------------------------------------------------------
// OpenAI request

namespace {

ToolCall parse_openai_tool_call(const Value& tc, const std::string& where) {
  if (!tc.is_object()) bad_request(where + " must be an object", where);
  ToolCall c;
  c.id = tc.get_string("id");
  const Value& fn = tc["function"];
  if (!fn.is_object()) bad_request(where + ".function must be an object", where + ".function");
  c.name = fn.get_string("name");
  if (c.name.empty()) bad_request(where + ".function.name is required", where + ".function.name");
  c.arguments = normalize_arguments(fn["arguments"]);
  return c;
}

void parse_openai_message(const Value& m, size_t i, ChatRequest& r) {
  std::string where = idx_path("messages", i);
  if (!m.is_object()) bad_request(where + " must be an object", where);
  std::string role = m.get_string("role");
  ChatMessage cm;
  if (role == "system" || role == "developer") cm.role = Role::System;
  else if (role == "user") cm.role = Role::User;
  else if (role == "assistant") cm.role = Role::Assistant;
  else if (role == "tool") cm.role = Role::Tool;
  else bad_request("unsupported message role '" + role + "' at " + where + ".role", where + ".role");
  cm.content = flatten_text(m["content"], where + ".content", "\n");
  if (cm.role == Role::Assistant) {
    for (size_t k = 0; k < m.get_array("tool_calls").size(); ++k) {
      cm.tool_calls.push_back(parse_openai_tool_call(m.get_array("tool_calls")[k], idx_path(where + ".tool_calls", k)));
    }
    cm.reasoning = m.get_string("reasoning_content");
    if (cm.reasoning.empty()) cm.reasoning = m.get_string("reasoning");
  } else if (cm.role == Role::Tool) {
    cm.tool_call_id = m.get_string("tool_call_id");
    cm.name = m.get_string("name");
  }
  r.messages.push_back(std::move(cm));
}

void parse_openai_tools(const Value& body, ChatRequest& r) {
  const Value& tools = body["tools"];
  if (!tools.is_null()) {
    if (!tools.is_array()) bad_request("'tools' must be an array", "tools");
    Value out = Value::array();
    for (size_t i = 0; i < tools.size(); ++i) {
      const Value& t = tools.as_array()[i];
      std::string where = idx_path("tools", i);
      if (!t.is_object()) bad_request(where + " must be an object", where);
      std::string type = t.get_string("type", "function");
      if (type != "function") bad_request("unsupported tool type '" + type + "' at " + where + ".type", where + ".type");
      const Value& fn = t["function"];
      if (!fn.is_object()) bad_request(where + ".function must be an object", where + ".function");
      std::string name = fn.get_string("name");
      if (name.empty()) bad_request(where + ".function.name is required", where + ".function.name");
      const Value* params = fn.find("parameters");
      if (params && !params->is_null() && !params->is_object()) {
        bad_request(where + ".function.parameters must be an object (a JSON schema)", where + ".function.parameters");
      }
      out.push_back(make_tool(name, fn.find("description"), params));
    }
    if (out.size() > 0) r.tools = std::move(out);
  }
  const Value& tc = body["tool_choice"];
  if (tc.is_null()) return;
  if (tc.is_string()) {
    const std::string& s = tc.as_string();
    if (s == "auto") r.tool_choice = ToolChoiceMode::Auto;
    else if (s == "none") r.tool_choice = ToolChoiceMode::None;
    else if (s == "required") r.tool_choice = ToolChoiceMode::Required;
    else bad_request("unsupported tool_choice '" + s + "'", "tool_choice");
  } else if (tc.is_object()) {
    std::string type = tc.get_string("type");
    std::string name = tc["function"].is_object() ? tc["function"].get_string("name") : std::string();
    if (type != "function" || name.empty()) bad_request("tool_choice must be \"auto\", \"none\", \"required\" or {\"type\":\"function\",\"function\":{\"name\":...}}", "tool_choice");
    r.tool_choice = ToolChoiceMode::Named;
    r.tool_choice_name = name;
  } else {
    bad_request("'tool_choice' must be a string or an object", "tool_choice");
  }
  if ((r.tool_choice == ToolChoiceMode::Required || r.tool_choice == ToolChoiceMode::Named) && r.tools.is_null()) {
    bad_request("tool_choice requires 'tools'", "tool_choice");
  }
}

}  // namespace

ParsedRequest parse_openai_chat(const Value& body, const ApiConfig& cfg) {
  if (!body.is_object()) bad_request("the request body must be a JSON object");
  ParsedRequest pr;
  ChatRequest& r = pr.chat;
  r.model = body.get_string("model");
  const Value& msgs = body["messages"];
  if (!msgs.is_array() || msgs.size() == 0) bad_request("'messages' must be a non-empty array", "messages");
  for (size_t i = 0; i < msgs.size(); ++i) parse_openai_message(msgs.as_array()[i], i, r);
  require_conversation(r);

  parse_openai_tools(body, r);
  parse_common_sampling(body, r, true);
  parse_stop(body["stop"], "stop", r);

  // max_tokens = -1 is "no limit" for llama.cpp and the clients written for it
  auto limit_of = [&](const char* key) -> std::optional<int> {
    std::optional<int> v = int_at_least(body, key, -1);
    if (v && *v == -1) return std::nullopt;
    if (v && *v < 1) bad_request(std::string("'") + key + "' must be at least 1", key);
    return v;
  };
  std::optional<int> mt = limit_of("max_completion_tokens");
  if (!mt) mt = limit_of("max_tokens");
  r.max_tokens = mt ? *mt : -1;

  if (const Value* n = body.find("n"); n && !n->is_null()) {
    if (!n->is_number() || n->as_double() != 1.0) bad_request("only n = 1 is supported", "n");
  }
  if (body.get_bool("logprobs", false)) bad_request("logprobs are not supported", "logprobs");
  if (const Value& rf = body["response_format"]; rf.is_object()) {
    std::string t = rf.get_string("type", "text");
    if (t != "text") bad_request("response_format '" + t + "' is not supported", "response_format");
  }

  // reasoning effort: reasoning_effort > reasoning.effort > chat_template_kwargs > server default
  r.effort = cfg.default_effort;
  auto effort_of = [&](const Value& v, const char* what) {
    if (!v.is_string()) bad_request(std::string("'") + what + "' must be a string", what);
    auto e = parse_effort(v.as_string());
    if (!e) {
      bad_request("unsupported " + std::string(what) + " '" + v.as_string() +
                      "' (use none, minimal, low, medium, high, xhigh or max)",
                  what);
    }
    return *e;
  };
  if (const Value& v = body["reasoning_effort"]; !v.is_null()) {
    r.effort = effort_of(v, "reasoning_effort");
  } else if (const Value& rs = body["reasoning"]; rs.is_object() && !rs["effort"].is_null()) {
    r.effort = effort_of(rs["effort"], "reasoning.effort");
  } else if (const Value& kw = body["chat_template_kwargs"]; kw.is_object()) {
    if (!kw["reasoning_effort"].is_null()) {
      r.effort = effort_of(kw["reasoning_effort"], "chat_template_kwargs.reasoning_effort");
    } else if (const Value* et = kw.find("enable_thinking"); et && et->is_bool()) {
      if (!et->as_bool()) r.effort = Effort::Off;
      else if (r.effort == Effort::Off) r.effort = Effort::Medium;
    }
  }

  pr.stream = body.get_bool("stream", false);
  r.stream = pr.stream;
  if (const Value& so = body["stream_options"]; so.is_object()) pr.include_usage = so.get_bool("include_usage", false);
  return pr;
}

// ---------------------------------------------------------------------------------------------------------------
// Anthropic request

namespace {

void parse_anthropic_tools(const Value& body, ChatRequest& r) {
  const Value& tools = body["tools"];
  if (!tools.is_null()) {
    if (!tools.is_array()) bad_request("'tools' must be an array", "tools");
    Value out = Value::array();
    for (size_t i = 0; i < tools.size(); ++i) {
      const Value& t = tools.as_array()[i];
      std::string where = idx_path("tools", i);
      if (!t.is_object()) bad_request(where + " must be an object", where);
      std::string type = t.get_string("type", "custom");
      if (type != "custom") {
        bad_request("tool type '" + type + "' at " + where + " is not supported (only client-defined tools)", where + ".type");
      }
      std::string name = t.get_string("name");
      if (name.empty()) bad_request(where + ".name is required", where + ".name");
      const Value& schema = t["input_schema"];
      if (!schema.is_null() && !schema.is_object()) bad_request(where + ".input_schema must be an object", where + ".input_schema");
      out.push_back(make_tool(name, t.find("description"), schema.is_null() ? nullptr : &schema));
    }
    if (out.size() > 0) r.tools = std::move(out);
  }
  const Value& tc = body["tool_choice"];
  if (tc.is_null()) return;
  if (!tc.is_object()) bad_request("'tool_choice' must be an object", "tool_choice");
  std::string type = tc.get_string("type");
  if (type == "auto") {
    r.tool_choice = ToolChoiceMode::Auto;
  } else if (type == "none") {
    r.tool_choice = ToolChoiceMode::None;
  } else if (type == "any") {
    r.tool_choice = ToolChoiceMode::Required;
  } else if (type == "tool") {
    std::string name = tc.get_string("name");
    if (name.empty()) bad_request("tool_choice.name is required for type 'tool'", "tool_choice.name");
    r.tool_choice = ToolChoiceMode::Named;
    r.tool_choice_name = name;
  } else {
    bad_request("unsupported tool_choice type '" + type + "'", "tool_choice.type");
  }
  if ((r.tool_choice == ToolChoiceMode::Required || r.tool_choice == ToolChoiceMode::Named) && r.tools.is_null()) {
    bad_request("tool_choice requires 'tools'", "tool_choice");
  }
}

// tool_result content: a string or an array of text blocks
std::string tool_result_text(const Value& content, const std::string& where) {
  if (content.is_null()) return {};
  if (content.is_string()) return content.as_string();
  if (!content.is_array()) bad_request(where + " must be a string or an array of content blocks", where);
  std::string out;
  bool first = true;
  const json::Array& blocks = content.as_array();
  for (size_t i = 0; i < blocks.size(); ++i) {
    const Value& b = blocks[i];
    std::string bw = idx_path(where, i);
    if (!b.is_object()) bad_request(bw + " must be an object", bw);
    std::string type = b.get_string("type");
    if (type != "text") bad_request("unsupported tool_result content block type '" + type + "' at " + bw + " (text only)", bw);
    if (!first) out += "\n";
    out += b.get_string("text");
    first = false;
  }
  return out;
}

void parse_anthropic_message(const Value& m, size_t i, ChatRequest& r, std::map<std::string, std::string>& tool_names) {
  std::string where = idx_path("messages", i);
  if (!m.is_object()) bad_request(where + " must be an object", where);
  std::string role = m.get_string("role");
  Role rl;
  if (role == "user") rl = Role::User;
  else if (role == "assistant") rl = Role::Assistant;
  else if (role == "system") rl = Role::System;
  else bad_request("unsupported message role '" + role + "' at " + where + ".role", where + ".role");

  const Value& content = m["content"];
  if (content.is_null()) bad_request(where + ".content is required", where + ".content");
  if (content.is_string()) {
    ChatMessage cm;
    cm.role = rl;
    cm.content = content.as_string();
    r.messages.push_back(std::move(cm));
    return;
  }
  if (!content.is_array()) bad_request(where + ".content must be a string or an array of content blocks", where + ".content");
  if (content.size() == 0) bad_request(where + ".content must not be an empty array", where + ".content");

  ChatMessage cur;
  cur.role = rl;
  bool cur_has_text = false;
  bool cur_used = false;
  auto flush = [&] {
    if (cur_used) r.messages.push_back(std::move(cur));
    cur = ChatMessage();
    cur.role = rl;
    cur_has_text = false;
    cur_used = false;
  };
  const json::Array& blocks = content.as_array();
  for (size_t b = 0; b < blocks.size(); ++b) {
    const Value& blk = blocks[b];
    std::string bw = idx_path(where + ".content", b);
    if (!blk.is_object()) bad_request(bw + " must be an object", bw);
    std::string type = blk.get_string("type");
    if (type == "text") {
      if (!blk["text"].is_string()) bad_request(bw + ".text must be a string", bw + ".text");
      if (cur_has_text) cur.content += "\n";
      cur.content += blk["text"].as_string();
      cur_has_text = true;
      cur_used = true;
    } else if (type == "thinking") {
      if (rl != Role::Assistant) bad_request("thinking blocks are only valid in assistant messages (" + bw + ")", bw);
      cur.reasoning += blk.get_string("thinking");
      cur_used = true;
    } else if (type == "redacted_thinking") {
      // opaque; nothing the model can read here
    } else if (type == "tool_use") {
      if (rl != Role::Assistant) bad_request("tool_use blocks are only valid in assistant messages (" + bw + ")", bw);
      ToolCall c;
      c.id = blk.get_string("id");
      c.name = blk.get_string("name");
      if (c.name.empty()) bad_request(bw + ".name is required", bw + ".name");
      c.arguments = normalize_arguments(blk["input"]);
      tool_names[c.id] = c.name;
      cur.tool_calls.push_back(std::move(c));
      cur_used = true;
    } else if (type == "tool_result") {
      if (rl != Role::User) bad_request("tool_result blocks are only valid in user messages (" + bw + ")", bw);
      flush();   // text before the result stays a separate user message, in order
      ChatMessage tm;
      tm.role = Role::Tool;
      tm.tool_call_id = blk.get_string("tool_use_id");
      auto it = tool_names.find(tm.tool_call_id);
      if (it != tool_names.end()) tm.name = it->second;
      tm.content = tool_result_text(blk["content"], bw + ".content");
      r.messages.push_back(std::move(tm));
    } else {
      bad_request("unsupported content block type '" + type + "' at " + bw + " (this server is text only)", bw);
    }
  }
  flush();
}

}  // namespace

ParsedRequest parse_anthropic_messages(const Value& body, const ApiConfig& cfg, bool for_count_tokens) {
  if (!body.is_object()) bad_request("the request body must be a JSON object");
  ParsedRequest pr;
  ChatRequest& r = pr.chat;
  r.model = body.get_string("model");

  // system
  const Value& sys = body["system"];
  if (!sys.is_null()) {
    std::string text = sys.is_string() ? sys.as_string() : flatten_text(sys, "system", "\n\n");
    if (!text.empty()) {
      ChatMessage cm;
      cm.role = Role::System;
      cm.content = std::move(text);
      r.messages.push_back(std::move(cm));
    }
  }

  const Value& msgs = body["messages"];
  if (!msgs.is_array() || msgs.size() == 0) bad_request("'messages' must be a non-empty array", "messages");
  std::map<std::string, std::string> tool_names;
  for (size_t i = 0; i < msgs.size(); ++i) parse_anthropic_message(msgs.as_array()[i], i, r, tool_names);
  require_conversation(r);

  parse_anthropic_tools(body, r);
  parse_common_sampling(body, r, false);
  parse_stop(body["stop_sequences"], "stop_sequences", r);

  std::optional<int> mt = int_at_least(body, "max_tokens", 1);
  if (!mt && !for_count_tokens) bad_request("'max_tokens' is required", "max_tokens");
  r.max_tokens = mt ? *mt : -1;

  // thinking / effort
  r.effort = cfg.default_effort;
  std::optional<Effort> from_effort;
  if (const Value& oc = body["output_config"]; oc.is_object() && !oc["effort"].is_null()) {
    if (!oc["effort"].is_string()) bad_request("'output_config.effort' must be a string", "output_config.effort");
    from_effort = parse_effort(oc["effort"].as_string());
    if (!from_effort || *from_effort == Effort::Off) {
      bad_request("unsupported output_config.effort '" + oc["effort"].as_string() + "' (use low, medium, high, xhigh or max)",
                  "output_config.effort");
    }
  }
  const Value& th = body["thinking"];
  bool thinking_on_unspecified = true;
  if (!th.is_null()) {
    if (!th.is_object()) bad_request("'thinking' must be an object", "thinking");
    std::string type = th.get_string("type");
    if (type == "disabled" || type == "between_tools") {
      r.effort = Effort::Off;
      thinking_on_unspecified = false;
    } else if (type == "enabled") {
      const Value& bt = th["budget_tokens"];
      if (!bt.is_null()) {
        if (!bt.is_number()) bad_request("'thinking.budget_tokens' must be an integer", "thinking.budget_tokens");
        int64_t b;
        try {
          b = bt.as_int();
        } catch (const Error&) {
          bad_request("'thinking.budget_tokens' must be an integer", "thinking.budget_tokens");
        }
        if (b < 1) bad_request("'thinking.budget_tokens' must be positive", "thinking.budget_tokens");
        r.reasoning_budget_tokens = clamp_int(b);
        r.effort = effort_from_budget_tokens(r.reasoning_budget_tokens);
      } else {
        r.effort = r.effort == Effort::Off ? Effort::Medium : r.effort;
      }
    } else if (type == "adaptive") {
      if (r.effort == Effort::Off) r.effort = Effort::Medium;
    } else {
      bad_request("unsupported thinking.type '" + type + "'", "thinking.type");
    }
    if (th.get_string("display") == "omitted") pr.omit_thinking = true;
  }
  if (from_effort && thinking_on_unspecified) r.effort = *from_effort;

  pr.stream = body.get_bool("stream", false);
  r.stream = pr.stream;
  return pr;
}

// ---------------------------------------------------------------------------------------------------------------
// statistics

namespace {
double per_second(double n, double ms) { return ms > 0 ? n * 1000.0 / ms : 0.0; }
double per_token_ms(double n, double ms) { return n > 0 ? ms / n : 0.0; }
}  // namespace

Value openai_usage_json(const Stats& s) {
  Value u = Value::object();
  u.set("prompt_tokens", s.prompt_tokens);
  u.set("completion_tokens", s.completion_tokens);
  u.set("total_tokens", static_cast<int64_t>(s.prompt_tokens) + s.completion_tokens);
  u.set("prompt_tokens_details", Value::object({{"cached_tokens", s.cached_tokens}}));
  u.set("completion_tokens_details", Value::object({{"reasoning_tokens", s.reasoning_tokens}}));
  return u;
}

Value timings_json(const Stats& s) {
  int prompt_n = std::max(0, s.prompt_tokens - s.cached_tokens);
  Value t = Value::object();
  t.set("cache_n", s.cached_tokens);
  t.set("prompt_n", prompt_n);
  t.set("prompt_ms", s.prompt_ms);
  t.set("prompt_per_token_ms", per_token_ms(prompt_n, s.prompt_ms));
  t.set("prompt_per_second", per_second(prompt_n, s.prompt_ms));
  t.set("predicted_n", s.completion_tokens);
  t.set("predicted_ms", s.generation_ms);
  t.set("predicted_per_token_ms", per_token_ms(s.completion_tokens, s.generation_ms));
  t.set("predicted_per_second", per_second(s.completion_tokens, s.generation_ms));
  t.set("draft_n", s.draft_tokens);
  t.set("draft_n_accepted", s.draft_accepted);
  return t;
}

// ---------------------------------------------------------------------------------------------------------------
// responders

namespace {

struct ErrorInfo {
  int status;
  std::string message;
  std::string type_override;   // empty: by status
};

ErrorInfo error_info_for(const Finish& f) {
  if (f.reason == FinishReason::Cancelled) return {503, "the request was cancelled (the server is shutting down)", ""};
  if (f.error_kind == ErrorKind::InvalidRequest) {
    return {400, f.error_message.empty() ? "invalid request" : f.error_message, ""};
  }
  return {500, f.error_message.empty() ? "internal error" : f.error_message, ""};
}

// Reason after reconciling it with what was actually emitted.
FinishReason effective_reason(const Finish& f, size_t tool_calls) {
  if (f.reason == FinishReason::Stop && tool_calls > 0) return FinishReason::ToolCalls;
  if (f.reason == FinishReason::ToolCalls && tool_calls == 0) return FinishReason::Stop;
  return f.reason;
}

Stats merge_stats(Stats s, int prompt_seen, int cached_seen) {
  if (s.prompt_tokens == 0 && prompt_seen > 0) {
    s.prompt_tokens = prompt_seen;
    s.cached_tokens = cached_seen;
  }
  return s;
}

std::string str_json(std::string_view s) {
  std::string out;
  json::write_string(out, s);
  return out;
}

// Streaming text arrives as backend tokens, and a token of a byte-level vocabulary can end in the middle of a UTF-8
// sequence. JSON strings must be valid UTF-8, so a stream chunk may only carry whole code points: the incomplete
// tail of a delta is held back until the next delta completes it (or until the text ends, when it goes out as is
// and the JSON writer turns it into U+FFFD). The backend contract asks backends to do this themselves; this is the
// safety net, so that one backend bug does not corrupt every non-ASCII answer.
class Utf8Holdback {
 public:
  // Returns what may be sent now (pending bytes + text, minus an incomplete trailing sequence).
  std::string take(std::string_view text) {
    std::string all;
    all.reserve(pending_.size() + text.size());
    all += pending_;
    all += text;
    size_t keep = incomplete_tail(all);
    pending_.assign(all, all.size() - keep, keep);
    all.resize(all.size() - keep);
    return all;
  }
  // Whatever is still held (an incomplete sequence at the end of the text).
  std::string flush() {
    std::string r;
    r.swap(pending_);
    return r;
  }
  bool empty() const { return pending_.empty(); }

 private:
  static size_t incomplete_tail(const std::string& s) {
    size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; ++back) {
      unsigned char c = static_cast<unsigned char>(s[n - back]);
      if ((c & 0xC0) == 0x80) continue;                  // continuation byte: look further back for its lead
      size_t need = c >= 0xF0 && c <= 0xF4 ? 4 : c >= 0xE0 ? 3 : c >= 0xC2 ? 2 : 1;
      if (c >= 0xF5) need = 1;                           // not a valid lead byte: nothing to wait for
      return need > back ? back : 0;
    }
    return 0;
  }
  std::string pending_;
};

// ---- OpenAI ----------------------------------------------------------------------------------------------------

class OpenAIResponder final : public Responder {
 public:
  OpenAIResponder(const ResponseMeta& meta, bool stream, bool include_usage, Output& out)
      : meta_(meta), stream_(stream), include_usage_(include_usage), out_(out) {
    prefix_ = "data: {\"id\":" + str_json(meta.id) + ",\"object\":\"chat.completion.chunk\",\"created\":" +
              std::to_string(meta.created) + ",\"model\":" + str_json(meta.model) +
              ",\"system_fingerprint\":" + str_json(meta.fingerprint) + ",\"choices\":[{\"index\":0,\"delta\":";
  }

  bool prompt_done(int prompt_tokens, int cached_tokens) override {
    prompt_seen_ = prompt_tokens;
    cached_seen_ = cached_tokens;
    if (stream_ && !start()) return false;
    return alive();
  }

  bool reasoning(std::string_view text) override {
    if (!alive()) return false;
    if (text.empty()) return true;
    if (!stream_) {
      reasoning_.append(text);
      return true;
    }
    if (!flush_held(chb_, false)) return false;
    std::string ready = rhb_.take(text);
    return ready.empty() || send_delta("reasoning_content", ready);
  }

  bool content(std::string_view text) override {
    if (!alive()) return false;
    if (text.empty()) return true;
    if (!stream_) {
      content_.append(text);
      return true;
    }
    if (!flush_held(rhb_, true)) return false;
    std::string ready = chb_.take(text);
    return ready.empty() || send_delta("content", ready);
  }

  bool tool_call(ToolCall call) override {
    if (!alive()) return false;
    if (call.id.empty()) call.id = "call_" + random_hex(24);
    size_t index = calls_.size();
    if (stream_) {
      if (!flush_all_held()) return false;
      if (!start()) return false;
      Value fn = Value::object({{"name", call.name}, {"arguments", json::dump(call.arguments)}});
      Value tc = Value::object({{"index", index}, {"id", call.id}, {"type", "function"}, {"function", std::move(fn)}});
      Value delta = Value::object();
      delta.set("tool_calls", Value::array({std::move(tc)}));
      calls_.push_back(std::move(call));
      return emit(chunk(json::dump(delta), "null"));
    }
    calls_.push_back(std::move(call));
    return true;
  }

  bool cancelled() override { return dead_ || out_.gone(); }

  void finish(const Finish& f) override {
    if (finished_) return;
    finished_ = true;
    fin_ = f;
    if (f.reason == FinishReason::Error || f.reason == FinishReason::Cancelled) {
      finish_error(error_info_for(f));
      return;
    }
    Stats st = merge_stats(f.stats, prompt_seen_, cached_seen_);
    const char* reason = finish_reason_name(effective_reason(f, calls_.size()));
    if (stream_) {
      if (!flush_all_held()) return;
      if (!start()) return;
      Value last = last_chunk_value(reason);
      std::string tail;
      if (!include_usage_) {
        last.set("timings", timings_json(st));   // timings ride on the last chunk
        tail = "data: " + json::dump(last) + "\n\n";
      } else {
        tail = "data: " + json::dump(last) + "\n\n";
        Value u = Value::object();
        u.set("id", meta_.id);
        u.set("object", "chat.completion.chunk");
        u.set("created", meta_.created);
        u.set("model", meta_.model);
        u.set("system_fingerprint", meta_.fingerprint);
        u.set("choices", Value::array());
        u.set("usage", openai_usage_json(st));
        u.set("timings", timings_json(st));
        tail += "data: " + json::dump(u) + "\n\n";
      }
      tail += "data: [DONE]\n\n";
      if (emit(tail)) out_.end_stream();
      return;
    }
    // non-streaming
    Value msg = Value::object();
    msg.set("role", "assistant");
    msg.set("content", content_.empty() && !calls_.empty() ? Value(nullptr) : Value(content_));
    if (!reasoning_.empty()) msg.set("reasoning_content", reasoning_);
    if (!calls_.empty()) {
      Value arr = Value::array();
      for (const ToolCall& c : calls_) {
        Value fn = Value::object({{"name", c.name}, {"arguments", json::dump(c.arguments)}});
        arr.push_back(Value::object({{"id", c.id}, {"type", "function"}, {"function", std::move(fn)}}));
      }
      msg.set("tool_calls", std::move(arr));
    }
    Value choice = Value::object();
    choice.set("index", 0);
    choice.set("message", std::move(msg));
    choice.set("logprobs", nullptr);
    choice.set("finish_reason", reason);
    Value root = Value::object();
    root.set("id", meta_.id);
    root.set("object", "chat.completion");
    root.set("created", meta_.created);
    root.set("model", meta_.model);
    root.set("system_fingerprint", meta_.fingerprint);
    root.set("choices", Value::array({std::move(choice)}));
    root.set("usage", openai_usage_json(st));
    root.set("timings", timings_json(st));
    reply_ = Reply{200, json::dump(root)};
  }

  void fail(ErrorKind kind, const std::string& message) override {
    if (finished_) return;
    Finish f;
    f.reason = FinishReason::Error;
    f.error_kind = kind;
    f.error_message = message;
    finish(f);
  }

  std::optional<Reply> take_reply() override {
    std::optional<Reply> r = std::move(reply_);
    reply_.reset();
    return r;
  }
  bool finished() const override { return finished_; }
  const Finish& result() const override { return fin_; }

 private:
  bool alive() {
    if (dead_) return false;
    if (out_.gone()) dead_ = true;
    return !dead_;
  }

  bool emit(const std::string& s) {
    if (!out_.write(s)) dead_ = true;
    return !dead_;
  }

  bool send_delta(const char* field, const std::string& text) {
    if (!start()) return false;
    return emit(chunk(std::string("{\"") + field + "\":" + str_json(text) + "}", "null"));
  }

  // Send what a holdback still keeps (an incomplete UTF-8 tail that no later text completed).
  bool flush_held(Utf8Holdback& hb, bool reasoning) {
    if (hb.empty()) return true;
    return send_delta(reasoning ? "reasoning_content" : "content", hb.flush());
  }
  bool flush_all_held() { return flush_held(rhb_, true) && flush_held(chb_, false); }

  bool start() {
    if (started_) return !dead_;
    started_ = true;
    if (!out_.start_stream()) {
      dead_ = true;
      return false;
    }
    return emit(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null"));
  }

  std::string chunk(const std::string& delta, const std::string& finish_reason) const {
    std::string s;
    s.reserve(prefix_.size() + delta.size() + finish_reason.size() + 40);
    s += prefix_;
    s += delta;
    s += ",\"finish_reason\":";
    s += finish_reason;
    s += "}]}\n\n";
    return s;
  }

  // The finish chunk as a Value (so "timings" can be added when include_usage is off).
  Value last_chunk_value(const char* reason) const {
    Value choice = Value::object();
    choice.set("index", 0);
    choice.set("delta", Value::object());
    choice.set("finish_reason", reason);
    Value root = Value::object();
    root.set("id", meta_.id);
    root.set("object", "chat.completion.chunk");
    root.set("created", meta_.created);
    root.set("model", meta_.model);
    root.set("system_fingerprint", meta_.fingerprint);
    root.set("choices", Value::array({std::move(choice)}));
    return root;
  }

  void finish_error(const ErrorInfo& e) {
    if (!stream_ || !started_) {
      if (stream_ && dead_) return;
      reply_ = Reply{e.status, error_body(Dialect::OpenAI, e.status, e.message, e.type_override)};
      return;
    }
    std::string s = "data: " + error_body(Dialect::OpenAI, e.status, e.message, e.type_override) + "\n\ndata: [DONE]\n\n";
    if (emit(s)) out_.end_stream();
  }

  ResponseMeta meta_;
  bool stream_, include_usage_;
  Output& out_;
  std::string prefix_;
  bool started_ = false, dead_ = false, finished_ = false;
  int prompt_seen_ = 0, cached_seen_ = 0;
  std::string content_, reasoning_;
  Utf8Holdback rhb_, chb_;
  std::vector<ToolCall> calls_;
  std::optional<Reply> reply_;
  Finish fin_;
};

// ---- Anthropic -------------------------------------------------------------------------------------------------

class AnthropicResponder final : public Responder {
 public:
  AnthropicResponder(const ResponseMeta& meta, bool stream, bool omit_thinking, Output& out)
      : meta_(meta), stream_(stream), omit_thinking_(omit_thinking), out_(out) {}

  bool prompt_done(int prompt_tokens, int cached_tokens) override {
    prompt_seen_ = prompt_tokens;
    cached_seen_ = cached_tokens;
    if (stream_ && !start()) return false;
    return alive();
  }

  bool reasoning(std::string_view text) override {
    if (!alive()) return false;
    if (!stream_) {
      if (blocks_.empty() || blocks_.back().kind != Kind::Thinking) blocks_.push_back(Block{Kind::Thinking, {}, {}});
      if (!omit_thinking_) blocks_.back().text.append(text);
      return true;
    }
    if (!flush_held(chb_, false)) return false;
    std::string ready = rhb_.take(text);
    if (ready.empty() && !text.empty()) return true;   // all of it is an incomplete sequence: wait for the rest
    return send_thinking(ready);
  }

  bool content(std::string_view text) override {
    if (!alive()) return false;
    if (text.empty()) return true;
    if (!stream_) {
      if (blocks_.empty() || blocks_.back().kind != Kind::Text) blocks_.push_back(Block{Kind::Text, {}, {}});
      blocks_.back().text.append(text);
      return true;
    }
    if (!flush_held(rhb_, true)) return false;
    std::string ready = chb_.take(text);
    return ready.empty() || send_text(ready);
  }

  bool tool_call(ToolCall call) override {
    if (!alive()) return false;
    if (call.id.empty()) call.id = "toolu_" + random_hex(24);
    if (!stream_) {
      blocks_.push_back(Block{Kind::Tool, {}, std::move(call)});
      ++n_calls_;
      return true;
    }
    if (!flush_all_held()) return false;
    if (!start()) return false;
    if (!close_block()) return false;
    size_t idx = next_index_++;
    Value start_blk = Value::object({{"type", "tool_use"}, {"id", call.id}, {"name", call.name}, {"input", Value::object()}});
    std::string s = event("content_block_start", Value::object({{"type", "content_block_start"}, {"index", idx},
                                                                 {"content_block", std::move(start_blk)}}));
    s += event("content_block_delta",
               Value::object({{"type", "content_block_delta"},
                              {"index", idx},
                              {"delta", Value::object({{"type", "input_json_delta"}, {"partial_json", json::dump(call.arguments)}})}}));
    s += event("content_block_stop", Value::object({{"type", "content_block_stop"}, {"index", idx}}));
    ++n_calls_;
    return emit(s);
  }

  bool cancelled() override { return dead_ || out_.gone(); }

  void finish(const Finish& f) override {
    if (finished_) return;
    finished_ = true;
    fin_ = f;
    if (f.reason == FinishReason::Error || f.reason == FinishReason::Cancelled) {
      ErrorInfo e = error_info_for(f);
      if (!stream_ || !started_) {
        if (stream_ && dead_) return;
        reply_ = Reply{e.status, error_body(Dialect::Anthropic, e.status, e.message, e.type_override)};
        return;
      }
      std::string s = "event: error\ndata: " + error_body(Dialect::Anthropic, e.status, e.message, e.type_override) + "\n\n";
      if (emit(s)) out_.end_stream();
      return;
    }
    Stats st = merge_stats(f.stats, prompt_seen_, cached_seen_);
    FinishReason er = effective_reason(f, n_calls_);
    const char* stop_reason = "end_turn";
    Value stop_sequence(nullptr);
    if (er == FinishReason::Length) stop_reason = "max_tokens";
    else if (er == FinishReason::ToolCalls) stop_reason = "tool_use";
    else if (!f.stop_sequence.empty()) {
      stop_reason = "stop_sequence";
      stop_sequence = Value(f.stop_sequence);
    }
    int input_tokens = std::max(0, st.prompt_tokens - st.cached_tokens);
    Value usage = Value::object({{"input_tokens", input_tokens},
                                 {"cache_creation_input_tokens", 0},
                                 {"cache_read_input_tokens", st.cached_tokens},
                                 {"output_tokens", st.completion_tokens}});
    if (stream_) {
      if (!flush_all_held()) return;
      if (!start()) return;
      if (!close_block()) return;
      std::string s = event("message_delta",
                            Value::object({{"type", "message_delta"},
                                           {"delta", Value::object({{"stop_reason", stop_reason}, {"stop_sequence", stop_sequence}})},
                                           {"usage", std::move(usage)}}));
      s += event("message_stop", Value::object({{"type", "message_stop"}}));
      if (emit(s)) out_.end_stream();
      return;
    }
    Value content = Value::array();
    for (const Block& b : blocks_) {
      switch (b.kind) {
        case Kind::Thinking:
          content.push_back(Value::object({{"type", "thinking"}, {"thinking", b.text}, {"signature", ""}}));
          break;
        case Kind::Text:
          content.push_back(Value::object({{"type", "text"}, {"text", b.text}}));
          break;
        case Kind::Tool:
          content.push_back(Value::object(
              {{"type", "tool_use"}, {"id", b.call.id}, {"name", b.call.name}, {"input", b.call.arguments}}));
          break;
        case Kind::None:
          break;
      }
    }
    if (content.size() == 0) content.push_back(Value::object({{"type", "text"}, {"text", ""}}));
    Value root = Value::object();
    root.set("id", meta_.id);
    root.set("type", "message");
    root.set("role", "assistant");
    root.set("model", meta_.model);
    root.set("content", std::move(content));
    root.set("stop_reason", stop_reason);
    root.set("stop_sequence", std::move(stop_sequence));
    root.set("usage", std::move(usage));
    root.set("timings", timings_json(st));
    reply_ = Reply{200, json::dump(root)};
  }

  void fail(ErrorKind kind, const std::string& message) override {
    if (finished_) return;
    Finish f;
    f.reason = FinishReason::Error;
    f.error_kind = kind;
    f.error_message = message;
    finish(f);
  }

  std::optional<Reply> take_reply() override {
    std::optional<Reply> r = std::move(reply_);
    reply_.reset();
    return r;
  }
  bool finished() const override { return finished_; }
  const Finish& result() const override { return fin_; }

 private:
  enum class Kind { None, Thinking, Text, Tool };
  struct Block {
    Kind kind;
    std::string text;
    ToolCall call;
  };

  bool alive() {
    if (dead_) return false;
    if (out_.gone()) dead_ = true;
    return !dead_;
  }

  bool emit(const std::string& s) {
    if (!out_.write(s)) dead_ = true;
    return !dead_;
  }

  bool send_thinking(const std::string& text) {
    if (!start()) return false;
    if (!ensure_block(Kind::Thinking)) return false;
    if (omit_thinking_ || text.empty()) return true;
    return emit(delta_event("thinking_delta", "thinking", text));
  }
  bool send_text(const std::string& text) {
    if (!start()) return false;
    if (!ensure_block(Kind::Text)) return false;
    return emit(delta_event("text_delta", "text", text));
  }
  bool flush_held(Utf8Holdback& hb, bool reasoning) {
    if (hb.empty()) return true;
    return reasoning ? send_thinking(hb.flush()) : send_text(hb.flush());
  }
  bool flush_all_held() { return flush_held(rhb_, true) && flush_held(chb_, false); }

  static std::string event(const char* name, const Value& data) {
    std::string s = "event: ";
    s += name;
    s += "\ndata: ";
    json::dump_to(s, data);
    s += "\n\n";
    return s;
  }

  std::string delta_event(const char* delta_type, const char* field, std::string_view text) const {
    std::string s = "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":";
    s += std::to_string(block_index_);
    s += ",\"delta\":{\"type\":\"";
    s += delta_type;
    s += "\",\"";
    s += field;
    s += "\":";
    json::write_string(s, text);
    s += "}}\n\n";
    return s;
  }

  bool start() {
    if (started_) return !dead_;
    started_ = true;
    if (!out_.start_stream()) {
      dead_ = true;
      return false;
    }
    int input_tokens = std::max(0, prompt_seen_ - cached_seen_);
    Value usage = Value::object({{"input_tokens", input_tokens},
                                 {"cache_creation_input_tokens", 0},
                                 {"cache_read_input_tokens", cached_seen_},
                                 {"output_tokens", 0}});
    Value message = Value::object({{"id", meta_.id},
                                   {"type", "message"},
                                   {"role", "assistant"},
                                   {"content", Value::array()},
                                   {"model", meta_.model},
                                   {"stop_reason", nullptr},
                                   {"stop_sequence", nullptr},
                                   {"usage", std::move(usage)}});
    std::string s = event("message_start", Value::object({{"type", "message_start"}, {"message", std::move(message)}}));
    s += event("ping", Value::object({{"type", "ping"}}));
    return emit(s);
  }

  bool ensure_block(Kind want) {
    if (open_ == want) return true;
    if (!close_block()) return false;
    block_index_ = next_index_++;
    open_ = want;
    std::string s;
    if (want == Kind::Thinking) {
      s = event("content_block_start",
                Value::object({{"type", "content_block_start"},
                               {"index", block_index_},
                               {"content_block", Value::object({{"type", "thinking"}, {"thinking", ""}, {"signature", ""}})}}));
      if (omit_thinking_) s += delta_event("thinking_delta", "thinking", "");
    } else {
      s = event("content_block_start",
                Value::object({{"type", "content_block_start"},
                               {"index", block_index_},
                               {"content_block", Value::object({{"type", "text"}, {"text", ""}})}}));
    }
    return emit(s);
  }

  bool close_block() {
    if (open_ == Kind::None) return true;
    std::string s;
    if (open_ == Kind::Thinking) {
      s += delta_event("signature_delta", "signature", "");
    }
    s += event("content_block_stop", Value::object({{"type", "content_block_stop"}, {"index", block_index_}}));
    open_ = Kind::None;
    return emit(s);
  }

  ResponseMeta meta_;
  bool stream_, omit_thinking_;
  Output& out_;
  bool started_ = false, dead_ = false, finished_ = false;
  int prompt_seen_ = 0, cached_seen_ = 0;
  Kind open_ = Kind::None;
  size_t block_index_ = 0, next_index_ = 0;
  size_t n_calls_ = 0;
  std::vector<Block> blocks_;
  Utf8Holdback rhb_, chb_;
  std::optional<Reply> reply_;
  Finish fin_;
};

}  // namespace

std::unique_ptr<Responder> make_openai_responder(const ResponseMeta& meta, bool stream, bool include_usage, Output& out) {
  return std::make_unique<OpenAIResponder>(meta, stream, include_usage, out);
}

std::unique_ptr<Responder> make_anthropic_responder(const ResponseMeta& meta, bool stream, bool omit_thinking, Output& out) {
  return std::make_unique<AnthropicResponder>(meta, stream, omit_thinking, out);
}

}  // namespace rue::server
