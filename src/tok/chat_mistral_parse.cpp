// The Mistral 5 Nano chat format: reading the model's answer back (reasoning, content, tool calls).
// Follows what llama.cpp's parser for this template does (common/parsers/ministral3.cpp, 77ea610b2, MIT): an optional
// [THINK]...[/THINK] block at the very start, content, then [TOOL_CALLS]NAME[ARGS]{json} calls. Our own scanner;
// rules and the two deliberate differences in chat_format.hpp, compared with llama.cpp in tools/cases/gen_m5n_parse.py.
#include <cstring>
#include <optional>
#include <set>

#include "tok/chat_format.hpp"

namespace rue::tok {

namespace {
bool is_ws(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r'; }
}  // namespace

struct MistralStreamParser::Impl {
  enum class St { Start, Reasoning, Content, Name, Args, After, Dead };
  enum class Marker { Think, ThinkEnd, Calls, Args };

  const Tokenizer* tk = nullptr;
  Id id_think = kNoToken, id_think_end = kNoToken, id_calls = kNoToken, id_args = kNoToken;
  St st = St::Start;
  bool lead = true;            // content: white space at its start is dropped
  bool tools_on = false;
  std::set<std::string> names;
  std::string utf8_hold;       // bytes of an unfinished character (reasoning, content)
  std::string name, args;      // the call being read
  int depth = 0;
  bool in_str = false, esc = false, started = false;
  std::string mhold;           // feed_text: bytes that may be the start of a marker spelling
  int n_calls = 0;
  std::vector<ChatEvent>* out = nullptr;

  void emit(ChatEventKind k, std::string text) {
    if (text.empty()) return;
    ChatEvent e;
    e.kind = k;
    e.text = std::move(text);
    out->push_back(std::move(e));
  }
  // reasoning or content text: whole characters only, a byte that cannot start one becomes U+FFFD
  void seg_text(std::string_view bytes) {
    utf8_hold.append(bytes);
    std::string clean;
    size_t consumed = 0, incomplete = 0;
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
    put(clean);
  }
  void put(std::string_view s) {
    if (st == St::Content && lead) {
      size_t b = 0;
      while (b < s.size() && is_ws(s[b])) b++;
      s.remove_prefix(b);
      if (s.empty()) return;
      lead = false;
    }
    emit(st == St::Reasoning ? ChatEventKind::Reasoning : ChatEventKind::Content, std::string(s));
  }
  void seg_end() {   // an unfinished character at the end of a segment becomes U+FFFD
    if (utf8_hold.empty()) return;
    std::string rep;
    for (size_t i = 0; i < utf8_hold.size(); i++) rep += "\xEF\xBF\xBD";
    utf8_hold.clear();
    put(rep);
  }
  static const char* spelling(Marker m) {
    switch (m) {
      case Marker::Think: return "[THINK]";
      case Marker::ThinkEnd: return "[/THINK]";
      case Marker::Calls: return "[TOOL_CALLS]";
      case Marker::Args: return "[ARGS]";
    }
    return "";
  }
  void start_call() {
    seg_end();
    st = St::Name;
    name.clear();
  }

  void marker(Marker m) {
    switch (st) {
      case St::Start:
        if (m == Marker::Think) { st = St::Reasoning; return; }
        st = St::Content;
        marker(m);
        return;
      case St::Reasoning:
        if (m == Marker::ThinkEnd) { seg_end(); st = St::Content; lead = true; }
        else if (m == Marker::Calls) {   // ends the reasoning; without tools it is content text
          seg_end();
          if (tools_on) start_call();
          else { st = St::Content; lead = true; seg_text(spelling(m)); }
        } else seg_text(spelling(m));
        return;
      case St::Content:
        if (m == Marker::Calls && tools_on) start_call();
        else seg_text(spelling(m));
        return;
      case St::Name:
        if (m == Marker::Args && names.count(name)) {
          st = St::Args;
          args.clear();
          depth = 0;
          in_str = esc = started = false;
        } else {
          st = St::Dead;   // an unknown tool or a broken call: llama.cpp's parser stops here
        }
        return;
      case St::Args:
        args_text(spelling(m));
        return;
      case St::After:
        if (m == Marker::Calls) start_call();
        else st = St::Dead;
        return;
      case St::Dead:
        return;
    }
  }

  // arguments: one JSON object; complete when its braces close
  void args_text(std::string_view s) {
    size_t i = 0;
    for (; i < s.size() && st == St::Args; i++) {
      const char c = s[i];
      args += c;
      if (!started) {
        if (is_ws(c)) continue;
        if (c != '{') { st = St::Dead; return; }
        started = true;
        depth = 1;
        continue;
      }
      if (in_str) {
        if (esc) esc = false;
        else if (c == '\\') esc = true;
        else if (c == '"') in_str = false;
        continue;
      }
      if (c == '"') in_str = true;
      else if (c == '{' || c == '[') depth++;
      else if (c == '}' || c == ']') {
        if (--depth == 0) finish_call();
      }
    }
    if (st == St::After && i < s.size()) st = St::Dead;   // text after a call ends the answer
  }
  void finish_call() {
    std::optional<json::Value> v = json::try_parse(args);
    if (!v || !v->is_object()) {
      st = St::Dead;
      return;
    }
    ChatEvent e;
    e.kind = ChatEventKind::ToolCall;
    e.call.name = name;
    e.call.arguments = std::move(*v);
    out->push_back(std::move(e));
    n_calls++;
    st = St::After;
  }

  void text(std::string_view s) {
    if (s.empty()) return;
    switch (st) {
      case St::Start: st = St::Content; seg_text(s); return;
      case St::Reasoning:
      case St::Content: seg_text(s); return;
      case St::Name: name.append(s); return;
      case St::Args: args_text(s); return;
      case St::After: st = St::Dead; return;
      case St::Dead: return;
    }
  }

  void feed_text_in(std::string_view s) {
    mhold.append(s);
    static const struct { const char* lit; Marker m; } kMarkers[] = {
        {"[THINK]", Marker::Think}, {"[/THINK]", Marker::ThinkEnd}, {"[TOOL_CALLS]", Marker::Calls}, {"[ARGS]", Marker::Args}};
    size_t pos = 0;
    while (pos < mhold.size()) {
      size_t lb = mhold.find('[', pos);
      if (lb == std::string::npos) {
        text(std::string_view(mhold).substr(pos));
        pos = mhold.size();
        break;
      }
      if (lb > pos) text(std::string_view(mhold).substr(pos, lb - pos));
      pos = lb;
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

MistralStreamParser::MistralStreamParser(const Tokenizer& tk, bool in_reasoning, bool prefill_content, const json::Value& tools,
                                         bool tool_calls_allowed)
    : impl_(std::make_unique<Impl>()) {
  Impl& m = *impl_;
  m.tk = &tk;
  m.id_think = tk.find("[THINK]");
  m.id_think_end = tk.find("[/THINK]");
  m.id_calls = tk.find("[TOOL_CALLS]");
  m.id_args = tk.find("[ARGS]");
  if (in_reasoning) m.st = Impl::St::Reasoning;
  else if (prefill_content) { m.st = Impl::St::Content; m.lead = false; }
  m.tools_on = tool_calls_allowed && tools.is_array() && tools.size() > 0;
  if (tools.is_array()) {
    for (const json::Value& t : tools.as_array()) {
      const json::Value* fn = t.find("function");
      if (!fn || !fn->is_object()) continue;
      const json::Value* name = fn->find("name");
      if (name && name->is_string()) m.names.insert(name->as_string());
    }
  }
}

void MistralStreamParser::push(Id id, std::vector<ChatEvent>& out) {
  Impl& m = *impl_;
  m.out = &out;
  if (id == kNoToken) return;
  if (id == m.id_think) m.marker(Impl::Marker::Think);
  else if (id == m.id_think_end) m.marker(Impl::Marker::ThinkEnd);
  else if (id == m.id_calls) m.marker(Impl::Marker::Calls);
  else if (id == m.id_args) m.marker(Impl::Marker::Args);
  else m.text(m.tk->piece(id));
}

void MistralStreamParser::feed_text(std::string_view text, std::vector<ChatEvent>& out) {
  impl_->out = &out;
  impl_->feed_text_in(text);
}

void MistralStreamParser::finish(std::vector<ChatEvent>& out) {
  Impl& m = *impl_;
  m.out = &out;
  if (!m.mhold.empty()) {   // a marker prefix that never completed is text
    std::string rest = std::move(m.mhold);
    m.mhold.clear();
    m.text(rest);
  }
  if (m.st == Impl::St::Reasoning || m.st == Impl::St::Content) m.seg_end();
  // a call cut before its arguments closed is dropped
}

int MistralStreamParser::n_calls() const { return impl_->n_calls; }
bool MistralStreamParser::in_reasoning() const { return impl_->st == Impl::St::Reasoning; }
MistralStreamParser::MistralStreamParser(MistralStreamParser&&) noexcept = default;
MistralStreamParser& MistralStreamParser::operator=(MistralStreamParser&&) noexcept = default;
MistralStreamParser::~MistralStreamParser() = default;

}  // namespace rue::tok
