// The Qwen4 chat format: prompt rendering. Mirrors what llama.cpp's server (b344b48, MIT) does with the model's
// chat template, rule by rule; the rules are listed in README.md and checked against llama.cpp in the model test.
// float_repr() is a port of llama.cpp's common/jinja/value.cpp float_repr (MIT, b344b48), see NOTICE.md.
#include "tok/chat.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

#include "tok/unicode.hpp"

namespace rue::tok {

using server::ChatMessage;
using server::ChatRequest;
using server::Effort;
using server::Role;

// ---------------------------------------------------------------------------------------------------------------
// tojson (jinja's, as llama.cpp implements it: common/jinja/value.cpp)

// A float as Python's repr() writes it (llama.cpp float_repr): the shortest of 15, 16, 17 significant digits that
// reads back as the same double; fixed notation for 1e-4 <= |x| < 1e16, otherwise d.ddde+XX.
std::string float_repr(double val) {
  if (!std::isfinite(val)) return std::isnan(val) ? "nan" : val < 0 ? "-inf" : "inf";
  const double mag = std::fabs(val);
  int exp2 = 0;
  const bool is_pow2 = std::frexp(mag, &exp2) == 0.5;
  std::string digits;
  int exp10 = 0;
  for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; digits.empty(); prec++) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, mag);
    const char* e = std::strchr(buf, 'e');
    std::string d(buf, e - buf);
    d.erase(std::remove_if(d.begin(), d.end(), [](char c) { return c < '0' || c > '9'; }), d.end());
    exp10 = std::atoi(e + 1);
    const auto reads_back = [&](const std::string& cand) {
      return std::strtod((cand + "e" + std::to_string(exp10 - prec)).c_str(), nullptr) == mag;
    };
    if (prec == 16 || reads_back(d)) {
      digits = d;
    } else if (is_pow2 && d.back() != '9') {
      d.back()++;
      if (reads_back(d)) digits = d;
    }
  }
  while (digits.size() > 1 && digits.back() == '0') digits.pop_back();
  const int n = static_cast<int>(digits.size());
  const int point = exp10 + 1;
  std::string out = std::signbit(val) ? "-" : "";
  if (point > -4 && point <= 16) {
    if (point <= 0) out += "0." + std::string(-point, '0') + digits;
    else if (point >= n) out += digits + std::string(point - n, '0') + ".0";
    else out += digits.substr(0, point) + "." + digits.substr(point);
  } else {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
    out += digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + buf;
  }
  return out;
}

namespace {

void tojson_to(std::string& out, const json::Value& v, int depth) {
  switch (v.type()) {
    case json::Type::Null: out += "null"; break;
    case json::Type::Bool: out += v.as_bool() ? "true" : "false"; break;
    case json::Type::Int: out += std::to_string(v.as_int()); break;
    case json::Type::UInt: out += std::to_string(static_cast<int64_t>(v.as_uint())); break;   // llama.cpp: get<int64_t>()
    case json::Type::Double: {
      double d = v.as_double();
      out += std::isnan(d) ? "NaN" : std::isinf(d) ? (d < 0 ? "-Infinity" : "Infinity") : float_repr(d);
      break;
    }
    case json::Type::String: {
      out += '"';
      for (char c : v.as_string()) {
        switch (c) {
          case '"': out += "\\\""; break;
          case '\\': out += "\\\\"; break;
          case '\b': out += "\\b"; break;
          case '\f': out += "\\f"; break;
          case '\n': out += "\\n"; break;
          case '\r': out += "\\r"; break;
          case '\t': out += "\\t"; break;
          default:
            if (static_cast<unsigned char>(c) < 0x20) {
              char buf[8];
              std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
              out += buf;
            } else {
              out += c;
            }
        }
      }
      out += '"';
      break;
    }
    case json::Type::Array: {
      if (depth >= 64) throw ChatError("value is nested more than 64 levels deep");
      out += '[';
      bool first = true;
      for (const json::Value& x : v.as_array()) {
        if (!first) out += ", ";
        first = false;
        tojson_to(out, x, depth + 1);
      }
      out += ']';
      break;
    }
    case json::Type::Object: {
      if (depth >= 64) throw ChatError("value is nested more than 64 levels deep");
      out += '{';
      bool first = true;
      for (const auto& m : v.as_object()) {
        if (!first) out += ", ";
        first = false;
        tojson_to(out, json::Value(m.key), depth + 1);
        out += ": ";
        tojson_to(out, m.value, depth + 1);
      }
      out += '}';
      break;
    }
  }
}

// jinja's `trim` (Python str.strip(): Unicode white space, plus U+001C..U+001F)
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

std::string_view py_trim(std::string_view s) {
  // decode forwards for the left end; for the right end walk codepoint starts backwards
  size_t b = 0;
  const size_t n = s.size();
  while (b < n) {
    unsigned char c = static_cast<unsigned char>(s[b]);
    uint32_t cp;
    size_t len;
    if (c < 0x80) { cp = c; len = 1; }
    else if ((c & 0xE0) == 0xC0 && b + 1 < n) { cp = ((c & 0x1F) << 6) | (s[b + 1] & 0x3F); len = 2; }
    else if ((c & 0xF0) == 0xE0 && b + 2 < n) { cp = ((c & 0x0F) << 12) | ((s[b + 1] & 0x3F) << 6) | (s[b + 2] & 0x3F); len = 3; }
    else break;
    if (!py_space(cp)) break;
    b += len;
  }
  size_t e = n;
  while (e > b) {
    size_t k = e - 1;
    while (k > b && (static_cast<unsigned char>(s[k]) & 0xC0) == 0x80) k--;
    unsigned char c = static_cast<unsigned char>(s[k]);
    uint32_t cp;
    size_t len = e - k;
    if (c < 0x80 && len == 1) cp = c;
    else if ((c & 0xE0) == 0xC0 && len == 2) cp = ((c & 0x1F) << 6) | (s[k + 1] & 0x3F);
    else if ((c & 0xF0) == 0xE0 && len == 3) cp = ((c & 0x0F) << 12) | ((s[k + 1] & 0x3F) << 6) | (s[k + 2] & 0x3F);
    else break;
    if (!py_space(cp)) break;
    e = k;
  }
  return s.substr(b, e - b);
}

struct Out {
  std::vector<PromptPart> parts;
  void lit(std::string_view s) { add(s, false); }
  // Text that came from the request. An EMPTY request string still separates the template text on both sides of it
  // (llama.cpp tokenises the pieces of the rendered template one by one when special_in_messages is off).
  void req(std::string_view s) { add(s, true); }
  void add(std::string_view s, bool from_request) {
    if (s.empty() && !from_request) return;
    if (!parts.empty() && parts.back().from_request == from_request) parts.back().text.append(s);
    else parts.push_back({std::string(s), from_request});
  }
};

const char* kToolsHeader =
    "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
const char* kToolsFooter =
    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
    "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";

const char* effort_text(Effort e, Effort medium_is) {
  if (e == Effort::Medium) e = medium_is;
  switch (e) {
    case Effort::Off: return "off";
    case Effort::Low: return "low";
    case Effort::Medium:
    case Effort::High: return "high";
    case Effort::XHigh: return "xhigh";
  }
  return "high";
}

// "name", "description", "parameters" (+ "defer_loading") of one tool as llama.cpp hands them to the template
std::string tool_json(const json::Value& tool) {
  if (!tool.is_object()) throw ChatError("Failed to parse tools: expected a tool object");
  const json::Value* type = tool.find("type");
  if (!type) throw ChatError("Failed to parse tools: Missing tool type");
  if (!type->is_string() || type->as_string() != "function") throw ChatError("Failed to parse tools: Unsupported tool type");
  const json::Value* fn = tool.find("function");
  if (!fn || !fn->is_object()) throw ChatError("Failed to parse tools: Missing tool function");
  const json::Value* name = fn->find("name");
  if (!name || !name->is_string()) throw ChatError("Failed to parse tools: tool function name must be a string");
  const json::Value* desc = fn->find("description");
  if (desc && !desc->is_string()) throw ChatError("Failed to parse tools: tool description must be a string");
  const json::Value* params = fn->find("parameters");
  const json::Value* defer = fn->find("defer_loading");
  if (!defer) defer = tool.find("defer_loading");
  if (defer && !defer->is_bool()) throw ChatError("Failed to parse tools: Expected 'defer_loading' to be a boolean");
  json::Value f = json::Value::object();
  f.set("name", *name);
  f.set("description", desc ? *desc : json::Value(""));
  f.set("parameters", params ? *params : json::Value::object());
  if (defer && defer->as_bool()) f.set("defer_loading", true);
  json::Value t = json::Value::object();
  t.set("type", "function");
  t.set("function", std::move(f));
  return tojson(t);
}

void render_tool_calls(Out& out, const std::vector<server::ToolCall>& calls) {
  for (const server::ToolCall& c : calls) {
    out.lit("<tool_call>\n<function=");
    out.req(c.name);
    out.lit(">\n");
    const json::Value& a = c.arguments;
    if (a.is_object()) {
      for (const auto& m : a.as_object()) {
        out.lit("<parameter=");
        out.lit(m.key);   // (a key of the arguments object loses the request mark in llama.cpp's template engine)
        out.lit(">\n");
        if (m.value.is_string()) out.req(m.value.as_string());
        else out.lit(tojson(m.value));
        out.lit("\n</parameter>\n");
      }
    } else if (a.is_null()) {
      // no arguments
    } else if (a.is_string() && py_trim(a.as_string()).empty()) {
      // an empty argument string: no arguments
    } else if (a.is_string()) {
      throw ChatError("Failed to parse tool call arguments as JSON: the arguments of tool call '" + c.name + "' are not a JSON object");
    } else {
      throw ChatError("Unexpected argument types. Expected dict.");
    }
    out.lit("</function>\n</tool_call>");
  }
}

}  // namespace

std::string tojson(const json::Value& v) {
  std::string s;
  tojson_to(s, v, 0);
  return s;
}

std::string render_chat_text(const ChatRequest& req, const ChatOptions& opt, std::vector<PromptPart>* parts_out, bool* in_reasoning,
                             bool* prefill_out) {
  const auto& msgs = req.messages;
  const std::string effort = effort_text(req.effort, opt.medium_is);
  const bool off = effort == "off";

  // llama-server prefill: the last message is an assistant message -> it is continued, not answered
  bool prefill = !msgs.empty() && msgs.back().role == Role::Assistant;
  if (prefill) {
    if (msgs.size() >= 2 && msgs[msgs.size() - 2].role == Role::Assistant)
      throw ChatError("Cannot have 2 or more assistant messages at the end of the list.");
    if (!msgs.back().tool_calls.empty()) throw ChatError("Cannot continue an assistant message that contains tool calls.");
  }
  const size_t n_render = prefill ? msgs.size() - 1 : msgs.size();

  Out out;
  // system line
  out.lit("<|im_start|>system\nReasoning effort is set to ");
  // the effort word comes from the request (reasoning_effort) except when it is the template's own default or off
  if (effort == "low" || effort == "xhigh" || (effort == "high" && opt.high_is_explicit)) out.req(effort);
  else out.lit(effort);
  out.lit(".");
  if (req.tools.is_array() && req.tools.size() > 0) {
    out.lit(kToolsHeader);
    for (const json::Value& t : req.tools.as_array()) {
      out.lit(tool_json(t));
      out.lit("\n");
    }
    out.lit(kToolsFooter);
  }
  out.lit("<|im_end|>\n");

  // order the messages: a run of tool results is sorted by the position of its call when every id resolves
  struct Pending {
    int position;
    const ChatMessage* msg;
  };
  std::vector<const ChatMessage*> order;
  order.reserve(n_render);
  std::vector<std::string> call_ids;
  std::vector<Pending> pending;
  bool unresolved = false;
  auto flush = [&]() {
    if (!unresolved) std::sort(pending.begin(), pending.end(), [](const Pending& a, const Pending& b) { return a.position < b.position; });
    for (const Pending& p : pending) order.push_back(p.msg);
    pending.clear();
    unresolved = false;
  };
  for (size_t i = 0; i < n_render; i++) {
    const ChatMessage& m = msgs[i];
    if (m.role != Role::Tool) {
      flush();
      if (m.role == Role::Assistant) {
        call_ids.clear();
        for (const server::ToolCall& c : m.tool_calls)
          if (!c.id.empty()) call_ids.push_back(c.id);
      }
      order.push_back(&m);
    } else {
      int pos = -1;
      if (!m.tool_call_id.empty()) {
        for (size_t k = 0; k < call_ids.size(); k++)
          if (call_ids[k] == m.tool_call_id) { pos = static_cast<int>(k); break; }
      }
      if (pos < 0) unresolved = true;
      pending.push_back({pos, &m});
    }
  }
  flush();

  for (const ChatMessage* m : order) {
    switch (m->role) {
      case Role::System:
        out.lit("<|im_start|>system\n");
        out.req(m->content);
        out.lit("<|im_end|>\n");
        break;
      case Role::User:
        out.lit("<|im_start|>user\n");
        out.req(m->content);
        out.lit("<|im_end|>\n");
        break;
      case Role::Assistant:
        out.lit("<|im_start|>assistant\n<think>");
        out.req(py_trim(m->reasoning));
        out.lit("</think>");
        out.req(py_trim(m->content));
        render_tool_calls(out, m->tool_calls);
        out.lit("<|im_end|>\n");
        break;
      case Role::Tool:
        out.lit("<|im_start|>tool\n");
        out.req(m->content);
        out.lit("\n<|im_end|>\n");
        break;
    }
  }

  bool reasoning_open = false;
  if (prefill) {
    const ChatMessage& last = msgs.back();
    const bool empty = last.content.empty() && last.reasoning.empty() && last.tool_call_id.empty() && last.name.empty();
    if (empty && opt.empty_prefill_quirk) {
      // llama.cpp: nothing to continue, so nothing is appended (not even the assistant header)
    } else if (empty) {
      prefill = false;
    } else {
      out.lit("<|im_start|>assistant\n<think>");
      out.req(last.reasoning);
      if (last.content.empty() && !last.reasoning.empty()) {
        reasoning_open = true;   // reasoning continues
      } else {
        out.lit("</think>");
        out.req(last.content);
      }
    }
  }
  if (!prefill) {
    out.lit("<|im_start|>assistant\n<think>");
    if (off) out.lit("</think>");
    else reasoning_open = true;
  }

  std::string text;
  size_t total = 0;
  for (const PromptPart& p : out.parts) total += p.text.size();
  text.reserve(total);
  for (const PromptPart& p : out.parts) text += p.text;
  if (parts_out) *parts_out = std::move(out.parts);
  if (in_reasoning) *in_reasoning = reasoning_open;
  if (prefill_out) *prefill_out = prefill;
  return text;
}

ChatPrompt build_chat_prompt(const Tokenizer& tk, const ChatRequest& req, const ChatOptions& opt) {
  ChatPrompt p;
  std::vector<PromptPart> parts;
  p.text = render_chat_text(req, opt, &parts, &p.in_reasoning, &p.prefill);
  p.effort = effort_text(req.effort, opt.medium_is);
  p.ids.reserve(p.text.size() / 3 + 16);
  if (opt.special_in_messages) {
    tk.encode(p.text, /*parse_special=*/true, p.ids);
  } else {
    for (const PromptPart& part : parts) tk.encode(part.text, /*parse_special=*/!part.from_request, p.ids);
  }
  return p;
}

}  // namespace rue::tok
