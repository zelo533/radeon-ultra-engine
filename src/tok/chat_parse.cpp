// The Qwen4 chat format: reading the model's answer back (reasoning, content, tool calls).
// The schema typing of parameter values follows llama.cpp (common/json-schema.cpp may_be_string, chat-auto-parser-generator.cpp,
// MIT, b344b48); the rest is our own scanner, checked against llama.cpp's parser in tok_model_test and README.md.
#include <cstring>
#include <map>
#include <set>

#include "tok/chat.hpp"

namespace rue::tok {

namespace {

bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }

// ---- schema typing -----------------------------------------------------------------------------------------------

const json::Value* resolve_ref(const json::Value& root, const std::string& ref) {
  if (ref.empty() || ref[0] != '#') return nullptr;
  const json::Value* cur = &root;
  size_t pos = 1;
  while (pos < ref.size()) {
    if (ref[pos] != '/') return nullptr;
    size_t e = ref.find('/', pos + 1);
    std::string key = ref.substr(pos + 1, e == std::string::npos ? std::string::npos : e - pos - 1);
    std::string un;
    for (size_t i = 0; i < key.size(); i++) {
      if (key[i] == '~' && i + 1 < key.size() && key[i + 1] == '1') { un += '/'; i++; }
      else if (key[i] == '~' && i + 1 < key.size() && key[i + 1] == '0') { un += '~'; i++; }
      else un += key[i];
    }
    if (cur->is_object()) cur = cur->find(un);
    else if (cur->is_array()) {
      char* end = nullptr;
      long idx = std::strtol(un.c_str(), &end, 10);
      if (*end || idx < 0 || static_cast<size_t>(idx) >= cur->size()) return nullptr;
      cur = &cur->at(static_cast<size_t>(idx));
    } else return nullptr;
    if (!cur) return nullptr;
    pos = e == std::string::npos ? ref.size() : e;
  }
  return cur;
}

// llama.cpp's common_chat_schema::may_be_string(): can a value of this schema be a string?
bool may_be_string(const json::Value& root, const json::Value& s, std::set<const json::Value*>& visiting, int depth) {
  if (depth > 32 || !s.is_object()) return false;   // true/false/absent schema: "any": read as JSON
  if (const json::Value* ref = s.find("$ref")) {
    if (!ref->is_string()) return false;
    const json::Value* t = resolve_ref(root, ref->as_string());
    if (!t || !visiting.insert(t).second) return false;
    bool r = may_be_string(root, *t, visiting, depth + 1);
    visiting.erase(t);
    return r;
  }
  if (const json::Value* c = s.find("const")) return c->is_string();
  if (const json::Value* e = s.find("enum")) {
    if (e->is_array())
      for (const json::Value& v : e->as_array())
        if (v.is_string()) return true;
    return false;
  }
  for (const char* key : {"anyOf", "oneOf"}) {
    if (const json::Value* a = s.find(key)) {
      if (a->is_array())
        for (const json::Value& c : a->as_array())
          if (may_be_string(root, c, visiting, depth + 1)) return true;
      return false;
    }
  }
  if (const json::Value* a = s.find("allOf")) {
    bool any = false;
    if (a->is_array()) {
      for (const json::Value& c : a->as_array()) {
        if (c.is_object() && c.size() == 0) continue;
        if (!may_be_string(root, c, visiting, depth + 1)) return false;
        any = true;
      }
    }
    return any;
  }
  if (const json::Value* t = s.find("type")) {
    if (t->is_string()) return t->as_string() == "string";
    if (t->is_array()) {
      for (const json::Value& x : t->as_array())
        if (x.is_string() && x.as_string() == "string") return true;
    }
  }
  return false;
}

// The non-string kinds a schema also allows (llama.cpp reads such a value as that kind when it is written as one):
// bit 0 number (integer or number), 1 boolean, 2 null, 3 array, 4 object
enum : unsigned { kNum = 1, kBool = 2, kNull = 4, kArr = 8, kObj = 16 };
unsigned other_kinds(const json::Value& root, const json::Value& s, std::set<const json::Value*>& visiting, int depth) {
  if (depth > 32 || !s.is_object()) return 0;
  unsigned k = 0;
  auto from_type = [&](const std::string& t) {
    if (t == "integer" || t == "number") k |= kNum;
    else if (t == "boolean") k |= kBool;
    else if (t == "null") k |= kNull;
    else if (t == "array") k |= kArr;
    else if (t == "object") k |= kObj;
  };
  if (const json::Value* ref = s.find("$ref")) {
    if (!ref->is_string()) return 0;
    const json::Value* t = resolve_ref(root, ref->as_string());
    if (!t || !visiting.insert(t).second) return 0;
    k = other_kinds(root, *t, visiting, depth + 1);
    visiting.erase(t);
    return k;
  }
  auto from_value = [&](const json::Value& v) {
    if (v.is_number()) k |= kNum;
    else if (v.is_bool()) k |= kBool;
    else if (v.is_null()) k |= kNull;
    else if (v.is_array()) k |= kArr;
    else if (v.is_object()) k |= kObj;
  };
  if (const json::Value* c = s.find("const")) from_value(*c);
  if (const json::Value* e = s.find("enum"); e && e->is_array())
    for (const json::Value& v : e->as_array()) from_value(v);
  for (const char* key : {"anyOf", "oneOf", "allOf"})
    if (const json::Value* a = s.find(key); a && a->is_array())
      for (const json::Value& c : a->as_array()) k |= other_kinds(root, c, visiting, depth + 1);
  if (const json::Value* t = s.find("type")) {
    if (t->is_string()) from_type(t->as_string());
    else if (t->is_array())
      for (const json::Value& x : t->as_array())
        if (x.is_string()) from_type(x.as_string());
  }
  return k;
}

struct ToolSchema {
  json::Value parameters;   // the function's "parameters" schema (root for $ref)
};

// Python spellings of the three constants -> JSON, only for a value that is not JSON yet
std::optional<json::Value> parse_loose(std::string_view v) {
  if (auto j = json::try_parse(v)) return j;
  std::string s(v);
  size_t b = 0, e = s.size();
  while (b < e && is_ws(s[b])) b++;
  while (e > b && is_ws(s[e - 1])) e--;
  s = s.substr(b, e - b);
  if (s == "True") return json::Value(true);
  if (s == "False") return json::Value(false);
  if (s == "None") return json::Value(nullptr);
  return std::nullopt;
}

}  // namespace

// ---- parser ------------------------------------------------------------------------------------------------------

struct ChatStreamParser::Impl {
  enum class Seg { Reasoning, Content, Tool };
  enum class Marker { ThinkEnd, ToolStart, ToolEnd };

  const Tokenizer* tk;
  Id id_think_end = kNoToken, id_tool_start = kNoToken, id_tool_end = kNoToken;
  std::map<std::string, json::Value> schemas;   // tool name -> parameters schema
  Seg seg;
  bool lead = true;               // at the start of a text segment: drop white space
  std::string held_ws;            // white space not yet emitted (may be the trailing edge of the segment)
  std::string utf8_hold;          // bytes of an unfinished character
  std::string call_buf;           // text of the tool call being read
  bool tools_on = false;          // the request has tools (and does not forbid them): <tool_call> is a call, else text
  bool swallow_tool_end = false;  // a call just ended by </function>: the </tool_call> that follows is not content
  std::string mhold;              // feed_text: bytes that may be the start of a marker spelling
  int n_calls = 0;
  std::vector<ChatEvent>* out = nullptr;

  void emit(ChatEventKind k, std::string text) {
    if (text.empty()) return;
    ChatEvent e;
    e.kind = k;
    e.text = std::move(text);
    out->push_back(std::move(e));
  }
  ChatEventKind kind() const { return seg == Seg::Reasoning ? ChatEventKind::Reasoning : ChatEventKind::Content; }

  // text of a Reasoning or Content segment (bytes, may cut a character)
  void seg_text(std::string_view bytes) {
    utf8_hold.append(bytes);
    size_t incomplete = 0;
    std::string clean;
    size_t consumed = 0;
    while (consumed < utf8_hold.size()) {
      std::string_view rest = std::string_view(utf8_hold).substr(consumed);
      size_t v = utf8_valid_prefix(rest, &incomplete);
      clean.append(rest.substr(0, v));
      consumed += v;
      if (v == rest.size() || incomplete) break;
      clean += "\xEF\xBF\xBD";
      consumed += 1;
    }
    utf8_hold.erase(0, consumed);
    plain_text(clean);
  }
  void plain_text(std::string_view s) {
    size_t b = 0;
    if (lead) {
      while (b < s.size() && is_ws(s[b])) b++;
      if (b == s.size()) return;
      lead = false;
    }
    s.remove_prefix(b);
    if (s.empty()) return;
    size_t e = s.size();
    while (e > 0 && is_ws(s[e - 1])) e--;
    if (e == 0) {
      held_ws.append(s);
      return;
    }
    std::string text = std::move(held_ws);
    held_ws.clear();
    text.append(s.substr(0, e));
    held_ws.assign(s.substr(e));
    emit(kind(), std::move(text));
  }
  // the segment ends at a marker: trailing white space is dropped, an unfinished character becomes U+FFFD
  enum class Edge { Drop, KeepAll, DropOneNewline, DropNewlines };
  void seg_end(Edge edge) {
    if (!utf8_hold.empty()) {
      std::string rep;
      for (size_t i = 0; i < utf8_hold.size(); i++) rep += "\xEF\xBF\xBD";
      utf8_hold.clear();
      plain_text(rep);
    }
    if (!held_ws.empty() && !lead) {
      if (edge == Edge::DropOneNewline && held_ws.back() == '\n') held_ws.pop_back();
      if (edge == Edge::DropNewlines)
        while (!held_ws.empty() && held_ws.back() == '\n') held_ws.pop_back();
      if (edge != Edge::Drop) emit(kind(), std::move(held_ws));
    }
    held_ws.clear();
    lead = true;
  }

  void marker(Marker m) {
    switch (seg) {
      case Seg::Reasoning:
        if (m == Marker::ThinkEnd) { seg_end(Edge::DropOneNewline); seg = Seg::Content; }
        else if (m == Marker::ToolStart && tools_on) { seg_end(Edge::DropOneNewline); seg = Seg::Tool; call_buf.clear(); }
        else if (m == Marker::ToolStart) seg_text("<tool_call>");
        else seg_text("</tool_call>");
        break;
      case Seg::Content:
        if (m == Marker::ThinkEnd) seg_text("</think>");
        else if (m == Marker::ToolStart && tools_on) { seg_end(Edge::DropNewlines); seg = Seg::Tool; call_buf.clear(); swallow_tool_end = false; }
        else if (m == Marker::ToolStart) seg_text("<tool_call>");
        else if (swallow_tool_end) swallow_tool_end = false;
        else seg_text("</tool_call>");
        break;
      case Seg::Tool:
        if (m == Marker::ToolEnd) finish_call(false);
        else call_buf += (m == Marker::ThinkEnd ? "</think>" : "<tool_call>");
        break;
    }
  }

  // Text of a tool call. A call ends at its </function>, but only where the format allows that tag (a parameter
  // value may contain it), so the call is tried whenever the buffer ends in the tag and kept growing if it does not parse
  // as a whole.
  void tool_text(std::string_view s) {
    call_buf.append(s);
    size_t e = call_buf.size();
    while (e > 0 && is_ws(call_buf[e - 1])) e--;
    static const char kEnd[] = "</function>";
    if (e >= 11 && call_buf.compare(e - 11, 11, kEnd) == 0) {
      std::string rest = call_buf.substr(e);
      std::string body = call_buf.substr(0, e);
      if (parse_call(body)) {
        call_buf = std::move(body);
        finish_call(true);
        if (!rest.empty()) text(rest);
      }
    }
  }

  void text(std::string_view s) {
    if (seg == Seg::Tool) tool_text(s);
    else seg_text(s);
  }

  // The call text is "\n<function=NAME>\n<parameter=A>\nVALUE\n</parameter>\n...</function>" (white space between the
  // elements is free). Emits the call; `by_function_end`: the call ended at </function> and the </tool_call> to come
  // is swallowed.
  void finish_call(bool by_function_end) {
    std::optional<server::ToolCall> call = parse_call(call_buf);
    call_buf.clear();
    seg = Seg::Content;
    lead = true;
    held_ws.clear();
    swallow_tool_end = by_function_end;
    if (call) {
      ChatEvent e;
      e.kind = ChatEventKind::ToolCall;
      e.call = std::move(*call);
      out->push_back(std::move(e));
      n_calls++;
    }
  }

  std::optional<server::ToolCall> parse_call(const std::string& body) {
    size_t i = 0;
    auto skip = [&]() { while (i < body.size() && is_ws(body[i])) i++; };
    auto starts = [&](const char* lit) { return body.compare(i, std::strlen(lit), lit) == 0; };
    skip();
    if (!starts("<function=")) return std::nullopt;
    i += 10;
    size_t gt = body.find('>', i);
    if (gt == std::string::npos) return std::nullopt;
    server::ToolCall call;
    call.name = body.substr(i, gt - i);
    while (!call.name.empty() && is_ws(call.name.back())) call.name.pop_back();
    if (call.name.empty()) return std::nullopt;
    i = gt + 1;
    call.arguments = json::Value::object();
    const json::Value* schema = nullptr;
    auto sit = schemas.find(call.name);
    if (sit != schemas.end()) schema = &sit->second;
    for (;;) {
      skip();
      if (i >= body.size()) break;   // </function> missing (the call ended with </tool_call>): the parameters so far are the call
      if (starts("<parameter=")) {
        i += 11;
        size_t pgt = body.find('>', i);
        if (pgt == std::string::npos) return std::nullopt;
        std::string pname = body.substr(i, pgt - i);
        i = pgt + 1;
        size_t pend = body.find("</parameter>", i);
        if (pend == std::string::npos) return std::nullopt;
        std::string value = body.substr(i, pend - i);
        i = pend + 12;
        if (!value.empty() && value[0] == '\n') value.erase(0, 1);
        else if (value.size() >= 2 && value[0] == '\r' && value[1] == '\n') value.erase(0, 2);
        if (!value.empty() && value.back() == '\n') value.pop_back();
        if (!value.empty() && value.back() == '\r') value.pop_back();
        call.arguments.set(pname, typed_value(schema, pname, value));
      } else if (starts("</function>")) {
        break;
      } else {
        return std::nullopt;
      }
    }
    return call;
  }

  // no schema information: exactly a JSON value (no white space around it) is that value, but a JSON string stays
  // the text as written, anything else is a string
  static json::Value generic_value(const std::string& value) {
    const bool padded = !value.empty() && (is_ws(value.front()) || is_ws(value.back()));
    if (!padded)
      if (auto v = json::try_parse(value))
        if (!v->is_string()) return *v;
    return json::Value(value);
  }

  // llama.cpp: a parameter whose schema allows a string is the raw text, except that a union with another kind
  // takes the value as that kind when it is written as one ("5" for string|integer is 5); any other parameter is
  // read as JSON; a parameter without a schema is JSON when the text is exactly a JSON value, else a string.
  json::Value typed_value(const json::Value* params, const std::string& pname, const std::string& value) {
    const bool padded = !value.empty() && (is_ws(value.front()) || is_ws(value.back()));
    if (params && params->is_object()) {
      const json::Value* props = params->find("properties");
      const json::Value* ps = props && props->is_object() ? props->find(pname) : nullptr;
      if (ps) {
        std::set<const json::Value*> visiting;
        if (may_be_string(*params, *ps, visiting, 0)) {
          visiting.clear();
          unsigned kinds = other_kinds(*params, *ps, visiting, 0);
          if (kinds && !padded) {
            if (auto v = json::try_parse(value)) {
              if ((v->is_number() && (kinds & kNum)) || (v->is_bool() && (kinds & kBool)) || (v->is_null() && (kinds & kNull)) ||
                  (v->is_array() && (kinds & kArr)) || (v->is_object() && (kinds & kObj)))
                return *v;
            }
          }
          return json::Value(value);
        }
        visiting.clear();
        if (other_kinds(*params, *ps, visiting, 0) == 0) return generic_value(value);   // a schema that says nothing
        if (auto v = parse_loose(value)) return *v;
        return json::Value(value);
      }
    }
    return generic_value(value);
  }

  // ---- text input: marker spellings are markers
  void feed_text_in(std::string_view s) {
    mhold.append(s);
    static const struct { const char* lit; Marker m; } kMarkers[] = {
        {"</think>", Marker::ThinkEnd}, {"<tool_call>", Marker::ToolStart}, {"</tool_call>", Marker::ToolEnd}};
    size_t pos = 0;
    while (pos < mhold.size()) {
      size_t lt = mhold.find('<', pos);
      if (lt == std::string::npos) {
        text(std::string_view(mhold).substr(pos));
        pos = mhold.size();
        break;
      }
      if (lt > pos) text(std::string_view(mhold).substr(pos, lt - pos));
      pos = lt;
      std::string_view rest = std::string_view(mhold).substr(pos);
      bool matched = false, prefix = false;
      for (const auto& mk : kMarkers) {
        size_t n = std::strlen(mk.lit);
        if (rest.size() >= n && rest.compare(0, n, mk.lit) == 0) {
          marker(mk.m);
          pos += n;
          matched = true;
          break;
        }
        if (rest.size() < n && std::strncmp(rest.data(), mk.lit, rest.size()) == 0) prefix = true;
      }
      if (matched) continue;
      if (prefix) break;   // wait for more text
      text(rest.substr(0, 1));
      pos += 1;
    }
    mhold.erase(0, pos);
  }
};

ChatStreamParser::ChatStreamParser(const Tokenizer& tk, bool in_reasoning, const json::Value& tools, bool tool_calls_allowed) : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.tk = &tk;
  m.id_think_end = tk.find("</think>");
  m.id_tool_start = tk.find("<tool_call>");
  m.id_tool_end = tk.find("</tool_call>");
  m.seg = in_reasoning ? Impl::Seg::Reasoning : Impl::Seg::Content;
  m.tools_on = tool_calls_allowed && tools.is_array() && tools.size() > 0;
  if (tools.is_array()) {
    for (const json::Value& t : tools.as_array()) {
      const json::Value* fn = t.find("function");
      if (!fn || !fn->is_object()) continue;
      const json::Value* name = fn->find("name");
      if (!name || !name->is_string()) continue;
      const json::Value* params = fn->find("parameters");
      m.schemas[name->as_string()] = params ? *params : json::Value::object();
    }
  }
}

void ChatStreamParser::push(Id id, std::vector<ChatEvent>& out) {
  Impl& m = *impl_;
  m.out = &out;
  if (id != kNoToken && id == m.id_think_end) m.marker(Impl::Marker::ThinkEnd);
  else if (id != kNoToken && id == m.id_tool_start) m.marker(Impl::Marker::ToolStart);
  else if (id != kNoToken && id == m.id_tool_end) m.marker(Impl::Marker::ToolEnd);
  else m.text(m.tk->piece(id));
}

void ChatStreamParser::feed_text(std::string_view text, std::vector<ChatEvent>& out) {
  impl_->out = &out;
  impl_->feed_text_in(text);
}

void ChatStreamParser::finish(std::vector<ChatEvent>& out) {
  Impl& m = *impl_;
  m.out = &out;
  if (!m.mhold.empty()) {   // a marker prefix that never completed is text
    std::string rest = std::move(m.mhold);
    m.mhold.clear();
    m.text(rest);
  }
  if (m.seg == Impl::Seg::Tool) {
    m.call_buf.clear();   // a call that was cut is dropped
    return;
  }
  m.seg_end(Impl::Edge::KeepAll);
}

int ChatStreamParser::n_calls() const { return impl_->n_calls; }
bool ChatStreamParser::in_reasoning() const { return impl_->seg == Impl::Seg::Reasoning; }
ChatStreamParser::ChatStreamParser(ChatStreamParser&&) noexcept = default;
ChatStreamParser& ChatStreamParser::operator=(ChatStreamParser&&) noexcept = default;
ChatStreamParser::~ChatStreamParser() = default;

}  // namespace rue::tok
