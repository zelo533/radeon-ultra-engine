// The Mistral 5 Nano chat format (general.architecture nemochonk): prompt rendering, natively.
// Written from the model's own template (tokenizer.chat_template, "NemoChonk") and from what llama.cpp's server
// (77ea610b2, MIT) does around it: common_chat_params_init_ministral_3 (common/parsers/ministral3.cpp: reasoning and
// text of system/assistant messages become typed content blocks), the request parsing of tools/server/server-common.cpp
// (reasoning_effort, prefill) and common/chat.cpp (continuation of a prefilled answer). The rules are listed in README.md
// ("Mistral 5 Nano chat format"); the renders are compared byte for byte with llama.cpp's (tools/cases/gen_m5n.py).

#include "tok/chat_format.hpp"

namespace rue::tok {

using server::ChatMessage;
using server::ChatRequest;
using server::Effort;
using server::Role;

namespace {

// Rendered text as template text and request text (same rules as chat.cpp's Out).
struct Out {
  std::vector<PromptPart> parts;
  void lit(std::string_view s) { add(s, false); }
  void req(std::string_view s) { add(s, true); }
  // request text that llama.cpp keeps as a part of its own (tokenised on its own in plain-text mode)
  void req_part(std::string_view s) {
    if (s.empty()) return;
    parts.push_back({std::string(s), true});
  }
  void add(std::string_view s, bool from_request) {
    if (s.empty() && !from_request) return;
    if (!parts.empty() && parts.back().from_request == from_request) parts.back().text.append(s);
    else parts.push_back({std::string(s), from_request});
  }
};

// jinja truthiness of a JSON value
bool truthy(const json::Value& v) {
  switch (v.type()) {
    case json::Type::Null: return false;
    case json::Type::Bool: return v.as_bool();
    case json::Type::Int: return v.as_int() != 0;
    case json::Type::UInt: return v.as_uint() != 0;
    case json::Type::Double: return v.as_double() != 0;
    case json::Type::String: return !v.as_string().empty();
    case json::Type::Array:
    case json::Type::Object: return v.size() > 0;
  }
  return false;
}

bool has_string(const json::Value& v) {
  if (v.is_string()) return true;
  if (v.is_array()) {
    for (const json::Value& x : v.as_array())
      if (has_string(x)) return true;
  } else if (v.is_object()) {
    for (const auto& kv : v.as_object())
      if (has_string(kv.value)) return true;
  }
  return false;
}

// {'type': 'function', 'function': {'name', 'description' or '', 'parameters' or {}}} | tojson, after llama.cpp's checks
// of the request's tool list (the same checks as the Qwen4 format)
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
  json::Value spec = json::Value::object();
  spec.set("name", *name);
  spec.set("description", desc && truthy(*desc) ? *desc : json::Value(""));
  spec.set("parameters", params && truthy(*params) ? *params : json::Value::object());
  json::Value t = json::Value::object();
  t.set("type", "function");
  t.set("function", std::move(spec));
  return tojson(t);
}

}  // namespace

const char* mistral_effort(Effort e, Effort medium_is) {
  if (e == Effort::Medium) e = medium_is;
  switch (e) {
    case Effort::Low: return "low";
    case Effort::XHigh: return "max";
    case Effort::Off:      // llama.cpp: "none"/"off" is not a level of this template, so it is dropped -> default
    case Effort::Medium:   // (medium_is = Medium: the template has no medium either)
    case Effort::High: return "high";
  }
  return "high";
}

std::string render_mistral_text(const ChatRequest& req, const ChatOptions& opt, std::vector<PromptPart>* parts_out, bool* in_reasoning,
                                bool* prefill_out) {
  const auto& msgs = req.messages;

  // llama-server prefill: the last message is an assistant message -> it is continued, not answered
  bool prefill = !msgs.empty() && msgs.back().role == Role::Assistant;
  if (prefill) {
    if (msgs.size() >= 2 && msgs[msgs.size() - 2].role == Role::Assistant)
      throw ChatError("Cannot have 2 or more assistant messages at the end of the list.");
    if (!msgs.back().tool_calls.empty()) throw ChatError("Cannot continue an assistant message that contains tool calls.");
  }
  const size_t n = prefill ? msgs.size() - 1 : msgs.size();
  const bool has_tools = req.tools.is_array() && req.tools.size() > 0;

  Out out;   // (the template's leading bos_token is not part of the text: the tokenizer adds BOS, see build_mistral_prompt)
  bool first_user = true;
  bool text = false;                                  // ns.text: the role group already has text -> "\n\n" before more
  std::vector<const server::ToolCall*> calls;         // ns.calls
  std::vector<const ChatMessage*> results;            // ns.results

  // content(message, state) for a string content (user, tool) or the typed blocks llama.cpp makes of system and
  // assistant messages ([thinking], [text]): the separator goes before the first text only.
  auto content = [&](const ChatMessage& m, bool& state_text, bool blocks) {
    std::string_view sep = state_text ? "\n\n" : "";
    if (blocks && !m.reasoning.empty()) {
      if (m.role != Role::Assistant) throw ChatError("Unsupported content for system");   // (only system gets here)
      out.lit("[THINK]");
      out.req(m.reasoning);
      out.lit("[/THINK]");
      sep = "";
      state_text = false;
    }
    if (!m.content.empty()) {
      out.lit(sep);
      // an array content: every text part is a string of its own in the template
      size_t at = 0;
      for (size_t b : m.content_breaks) {
        if (b <= at || b >= m.content.size()) continue;
        out.req_part(std::string_view(m.content).substr(at, b - at));
        at = b;
      }
      out.req_part(std::string_view(m.content).substr(at));
      state_text = true;
    }
  };

  for (size_t i = 0; i < n; i++) {
    const ChatMessage& m = msgs[i];
    const bool first = i == 0 || msgs[i - 1].role != m.role;
    const bool last = i + 1 == n || msgs[i + 1].role != m.role;
    if (first || m.role == Role::System) text = false;
    switch (m.role) {
      case Role::System:
        out.lit("[SYSTEM_PROMPT]");
        content(m, text, true);
        out.lit("[/SYSTEM_PROMPT]");
        break;
      case Role::User:
        if (first_user) {
          first_user = false;
          if (has_tools) {
            out.lit("[AVAILABLE_TOOLS][");
            bool firstt = true;
            for (const json::Value& t : req.tools.as_array()) {
              if (!firstt) out.lit(", ");
              firstt = false;
              out.lit(tool_json(t));
            }
            out.lit("][/AVAILABLE_TOOLS]");
          }
          out.lit("[MODEL_SETTINGS]{\"reasoning_effort\": \"");
          out.lit(mistral_effort(req.effort, opt.medium_is));
          out.lit("\"}[/MODEL_SETTINGS]");
        }
        if (first) out.lit("[INST]");
        content(m, text, false);
        if (last) out.lit("[/INST]");
        break;
      case Role::Assistant:
        content(m, text, true);
        if (first) calls.clear();
        for (const server::ToolCall& c : m.tool_calls) calls.push_back(&c);
        if (last) {
          for (const server::ToolCall* c : calls) {
            out.lit("[TOOL_CALLS]");
            out.req(c->name);
            out.lit("[ARGS]");
            const json::Value& a = c->arguments;
            if (a.is_string())   // llama.cpp parses argument strings as JSON before the template sees them
              throw ChatError("Failed to parse tool call arguments as JSON: the arguments of tool call '" + c->name + "' are not valid JSON");
            // llama.cpp: tojson's text counts as request text when the value holds a string (keys do not count)
            if (!truthy(a)) out.lit("{}");
            else if (has_string(a)) out.req_part(tojson(a));
            else out.lit(tojson(a));
          }
          out.lit("</s>");
        }
        break;
      case Role::Tool:
        results.push_back(&m);
        if (last) {
          auto emit = [&](const ChatMessage& r) {
            bool fresh = false;
            out.lit("[TOOL_RESULTS]");
            content(r, fresh, false);
            out.lit("[/TOOL_RESULTS]");
          };
          // results in the order of the calls' ids (every result with that id), then the ones no id matches
          for (const server::ToolCall* c : calls) {
            if (c->id.empty()) continue;
            for (const ChatMessage* r : results)
              if (r->tool_call_id == c->id) emit(*r);
          }
          for (const ChatMessage* r : results) {
            bool known = false;
            if (!r->tool_call_id.empty())
              for (const server::ToolCall* c : calls)
                if (c->id == r->tool_call_id) { known = true; break; }
            if (!known) emit(*r);
          }
          results.clear();
          calls.clear();
        }
        break;
    }
  }

  bool reasoning_open = false;
  if (prefill) {
    const ChatMessage& lm = msgs.back();
    const bool empty = lm.content.empty() && lm.reasoning.empty() && lm.tool_call_id.empty() && lm.name.empty();
    if (empty) {
      // llama.cpp: nothing to continue, so nothing is appended (the empty message is not rendered either)
      if (!opt.empty_prefill_quirk) prefill = false;
    } else {
      // generation prompt of the continuation: [THINK]reasoning, and [/THINK]content unless only reasoning was given
      out.lit("[THINK]");
      if (!lm.reasoning.empty()) out.req(lm.reasoning);
      if (lm.content.empty() && !lm.reasoning.empty()) {
        reasoning_open = true;
      } else {
        out.lit("[/THINK]");
        if (!lm.content.empty()) out.req(lm.content);
      }
    }
  }

  std::string s;
  size_t total = 0;
  for (const PromptPart& p : out.parts) total += p.text.size();
  s.reserve(total);
  for (const PromptPart& p : out.parts) s += p.text;
  if (parts_out) *parts_out = std::move(out.parts);
  if (in_reasoning) *in_reasoning = reasoning_open;
  if (prefill_out) *prefill_out = prefill;
  return s;
}

ChatPrompt build_mistral_prompt(const Tokenizer& tk, const ChatRequest& req, const ChatOptions& opt) {
  ChatPrompt p;
  std::vector<PromptPart> parts;
  p.text = render_mistral_text(req, opt, &parts, &p.in_reasoning, &p.prefill);
  p.effort = mistral_effort(req.effort, opt.medium_is);
  p.ids.reserve(p.text.size() / 3 + 16);
  // The template starts with bos_token; llama.cpp renders it, drops it from the text and lets the tokenizer add BOS.
  if (tk.add_bos() && tk.bos() != kNoToken) p.ids.push_back(tk.bos());
  if (opt.special_in_messages) {
    tk.encode(p.text, /*parse_special=*/true, p.ids);
  } else {
    for (const PromptPart& part : parts) tk.encode(part.text, /*parse_special=*/!part.from_request, p.ids);
  }
  return p;
}

}  // namespace rue::tok
