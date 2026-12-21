#include "tok/chat_json.hpp"

#include <optional>

namespace rue::tok {

using server::ChatRequest;

// OpenAI-style request body -> the backend contract's ChatRequest, the way llama.cpp's server reads it: content
// parts are concatenated without separator (the typed content of the template), `reasoning_content` is the reasoning.
ChatRequest chat_request_from_json(const json::Value& body) {
  using server::Role;
  ChatRequest r;
  auto content_text = [](const json::Value& c, std::vector<size_t>* breaks) -> std::string {
    if (c.is_null()) return "";
    if (c.is_string()) return c.as_string();
    if (c.is_array()) {
      std::string s;
      for (const json::Value& part : c.as_array()) {
        std::string t;
        if (part.is_string()) t = part.as_string();
        else if (part.get_string("type") == "text") t = part.get_string("text");
        else fail("unsupported content part");
        if (!s.empty() && !t.empty()) breaks->push_back(s.size());
        s += t;
      }
      return s;
    }
    fail("content must be a string or an array");
  };
  for (const json::Value& m : body.get_array("messages")) {
    server::ChatMessage msg;
    std::string role = m.get_string("role");
    if (role == "system" || role == "developer") msg.role = Role::System;
    else if (role == "user") msg.role = Role::User;
    else if (role == "assistant") msg.role = Role::Assistant;
    else if (role == "tool") msg.role = Role::Tool;
    else fail("unknown role '%s'", role.c_str());
    if (const json::Value* c = m.find("content")) msg.content = content_text(*c, &msg.content_breaks);
    msg.reasoning = m.get_string("reasoning_content");
    msg.tool_call_id = m.get_string("tool_call_id");
    msg.name = m.get_string("name");
    for (const json::Value& tc : m.get_array("tool_calls")) {
      server::ToolCall call;
      call.id = tc.get_string("id");
      const json::Value& fn = tc["function"];
      call.name = fn.get_string("name");
      const json::Value& a = fn["arguments"];
      if (a.is_string()) {
        if (a.as_string().empty()) call.arguments = json::Value::object();
        else if (auto v = json::try_parse(a.as_string())) call.arguments = *v;
        else call.arguments = a;
      } else {
        call.arguments = a;
      }
      msg.tool_calls.push_back(std::move(call));
    }
    r.messages.push_back(std::move(msg));
  }
  if (const json::Value* t = body.find("tools")) r.tools = *t;
  r.effort = server::Effort::Medium;   // no effort given: the template default (high)
  auto effort_of = [](const std::string& e) -> std::optional<server::Effort> {
    if (e == "none" || e == "off") return server::Effort::Off;
    if (e == "minimal" || e == "low") return server::Effort::Low;
    if (e == "medium") return server::Effort::Medium;
    if (e == "high") return server::Effort::High;
    if (e == "xhigh" || e == "max") return server::Effort::XHigh;
    return std::nullopt;
  };
  const json::Value& kw = body["chat_template_kwargs"];
  if (kw.is_object()) {
    if (kw.contains("enable_thinking") && kw["enable_thinking"].is_bool() && !kw["enable_thinking"].as_bool()) r.effort = server::Effort::Off;
    if (kw.contains("reasoning_effort") && kw["reasoning_effort"].is_string()) {
      if (auto e = effort_of(kw["reasoning_effort"].as_string())) r.effort = *e;
    }
  }
  if (body.contains("reasoning_effort") && body["reasoning_effort"].is_string() && !body["reasoning_effort"].as_string().empty()) {
    auto e = effort_of(body["reasoning_effort"].as_string());
    if (!e) fail("unknown reasoning_effort '%s'", body["reasoning_effort"].as_string().c_str());
    r.effort = *e;
  }
  return r;
}

}  // namespace rue::tok
