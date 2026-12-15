#include "server/dummy_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <thread>

#include "common/common.hpp"

namespace rue::server {

using json::Value;

namespace {

const char* kReasoningText =
    "Let me think about this carefully. The request asks for a scripted answer, so there is nothing to look up. "
    "First I check what was asked, then I decide how long the answer should be, and finally I write it out one "
    "token at a time at the configured speed. The speed is the only thing that matters here, because this backend "
    "has no model behind it. ";

const char* kAnswerText =
    "This is a scripted answer from the rue dummy backend. It exists to test the wire protocol: reasoning "
    "first, then text, then an optional tool call, with statistics at the end. Every word arrives as its own "
    "token at a fixed rate, so a client that measures decode speed should see the configured number and "
    "nothing slower. ";

// " word" pieces from a corpus, cycled to n pieces.
std::vector<std::string> word_pieces(const char* corpus, int n) {
  std::vector<std::string> words;
  std::string cur;
  for (const char* p = corpus; *p; ++p) {
    if (*p == ' ') {
      if (!cur.empty()) words.push_back(cur);
      cur.clear();
    } else {
      cur += *p;
    }
  }
  if (!cur.empty()) words.push_back(cur);
  std::vector<std::string> out;
  out.reserve(static_cast<size_t>(std::max(n, 0)));
  for (int i = 0; i < n; ++i) out.push_back((i == 0 ? "" : " ") + words[static_cast<size_t>(i) % words.size()]);
  return out;
}

// Pieces of up to `cp` UTF-8 code points each; concatenated they give back `s` exactly.
std::vector<std::string> utf8_chunks(const std::string& s, int cp) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < s.size()) {
    size_t j = i;
    for (int k = 0; k < cp && j < s.size(); ++k) {
      ++j;
      while (j < s.size() && (static_cast<unsigned char>(s[j]) & 0xC0) == 0x80) ++j;
    }
    out.push_back(s.substr(i, j - i));
    i = j;
  }
  return out;
}

// One piece per byte: tokens of a byte-level BPE vocabulary routinely end inside a UTF-8 sequence.
std::vector<std::string> byte_chunks(const std::string& s) {
  std::vector<std::string> out;
  for (char c : s) out.push_back(std::string(1, c));
  return out;
}

std::string lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return s;
}

Value make_arguments(const Value& parameters) {
  Value args = Value::object();
  const Value& props = parameters["properties"];
  if (!props.is_object()) return args;
  std::vector<std::string> wanted;
  if (parameters["required"].is_array()) {   // a client's schema can be anything: only look at what has the right kind
    for (const Value& r : parameters["required"].as_array()) {
      if (r.is_string()) wanted.push_back(r.as_string());
    }
  }
  for (const auto& m : props.as_object()) {
    if (!wanted.empty() && std::find(wanted.begin(), wanted.end(), m.key) == wanted.end()) continue;
    const Value& spec = m.value;
    std::string type = spec.is_object() && spec["type"].is_string() ? spec["type"].as_string() : "string";
    if (spec.is_object() && spec["enum"].is_array() && spec["enum"].size() > 0) {
      args.set(m.key, spec["enum"].as_array()[0]);
    } else if (type == "integer" || type == "number") {
      args.set(m.key, 1);
    } else if (type == "boolean") {
      args.set(m.key, true);
    } else if (type == "array") {
      args.set(m.key, Value::array());
    } else if (type == "object") {
      args.set(m.key, Value::object());
    } else {
      args.set(m.key, "example");
    }
  }
  return args;
}

}  // namespace

Value DummyBackend::describe(const ChatRequest& r) {
  Value msgs = Value::array();
  for (const ChatMessage& m : r.messages) {
    Value o = Value::object();
    o.set("role", role_name(m.role));
    o.set("content", m.content);
    if (!m.reasoning.empty()) o.set("reasoning", m.reasoning);
    if (!m.tool_calls.empty()) {
      Value calls = Value::array();
      for (const ToolCall& c : m.tool_calls) {
        calls.push_back(Value::object({{"id", c.id}, {"name", c.name}, {"arguments", c.arguments}}));
      }
      o.set("tool_calls", std::move(calls));
    }
    if (!m.tool_call_id.empty()) o.set("tool_call_id", m.tool_call_id);
    if (!m.name.empty()) o.set("name", m.name);
    msgs.push_back(std::move(o));
  }
  Value tools = Value::array();
  for (const Value& t : r.tools.is_array() ? r.tools.as_array() : json::Array{}) tools.push_back(t);
  Value stop = Value::array();
  for (const std::string& s : r.stop) stop.push_back(s);
  Value samp = Value::object();
  if (r.sampling.temperature) samp.set("temperature", *r.sampling.temperature);
  if (r.sampling.top_p) samp.set("top_p", *r.sampling.top_p);
  if (r.sampling.top_k) samp.set("top_k", *r.sampling.top_k);
  if (r.sampling.presence_penalty) samp.set("presence_penalty", *r.sampling.presence_penalty);
  if (r.sampling.frequency_penalty) samp.set("frequency_penalty", *r.sampling.frequency_penalty);
  if (r.sampling.seed) samp.set("seed", *r.sampling.seed);
  const char* tc = r.tool_choice == ToolChoiceMode::Auto ? "auto"
                   : r.tool_choice == ToolChoiceMode::None ? "none"
                   : r.tool_choice == ToolChoiceMode::Required ? "required" : "named";
  Value root = Value::object();
  root.set("messages", std::move(msgs));
  root.set("tools", std::move(tools));
  root.set("tool_choice", tc);
  root.set("tool_choice_name", r.tool_choice_name);
  root.set("effort", effort_name(r.effort));
  root.set("reasoning_budget_tokens", r.reasoning_budget_tokens);
  root.set("max_tokens", r.max_tokens);
  root.set("stop", std::move(stop));
  root.set("sampling", std::move(samp));
  root.set("cache_prompt", r.cache_prompt);
  root.set("stream", r.stream);
  return root;
}

namespace {

using Clock = std::chrono::steady_clock;

// Sleep until `t`, in slices, returning false when the sink wants us to stop.
bool pace_until(Clock::time_point t, EventSink& sink) {
  for (;;) {
    auto now = Clock::now();
    if (now >= t) return true;
    auto left = t - now;
    if (left > std::chrono::milliseconds(10)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      if (sink.cancelled()) return false;
    } else {
      std::this_thread::sleep_for(left);
    }
  }
}

}  // namespace

DummyBackend::DummyBackend(const DummyConfig& cfg) : cfg_(cfg), last_prompt_(static_cast<size_t>(std::max(cfg.slots, 1))) {}

std::string DummyBackend::render_prompt(const ChatRequest& r) {
  std::string s;
  for (const ChatMessage& m : r.messages) {
    s += role_name(m.role);
    s += ": ";
    s += m.content;
    s += m.reasoning;
    for (const ToolCall& c : m.tool_calls) s += c.name + json::dump(c.arguments);
    s += "\n";
  }
  if (r.tools.is_array()) s += json::dump(r.tools);
  return s;
}

int DummyBackend::estimate_tokens(const std::string& text) { return static_cast<int>((text.size() + 3) / 4); }

int DummyBackend::count_prompt_tokens(const ChatRequest& r) { return estimate_tokens(render_prompt(r)) + 3; }

void DummyBackend::generate(int slot, const ChatRequest& r, EventSink& sink) {
  Finish fin;
  Stats& st = fin.stats;
  std::string prompt = render_prompt(r);
  st.prompt_tokens = estimate_tokens(prompt) + 3;

  // simulated slot cache: the shared prefix with the previous prompt of this slot
  std::string& last = last_prompt_[static_cast<size_t>(slot) % last_prompt_.size()];
  if (r.cache_prompt) {
    size_t common = 0;
    size_t n = std::min(last.size(), prompt.size());
    while (common < n && last[common] == prompt[common]) ++common;
    st.cached_tokens = std::min(st.prompt_tokens - 1, static_cast<int>(common / 4));
  }
  last = prompt;

  // prompt reading
  double t0 = now_s();
  int to_read = st.prompt_tokens - st.cached_tokens;
  if (cfg_.prefill_tokens_per_second > 0 && to_read > 0) {
    auto until = Clock::now() + std::chrono::duration_cast<Clock::duration>(
                                    std::chrono::duration<double>(to_read / cfg_.prefill_tokens_per_second));
    if (!pace_until(until, sink)) {
      fin.reason = FinishReason::Cancelled;
      sink.finish(fin);
      return;
    }
  }
  st.prompt_ms = (now_s() - t0) * 1000.0;
  if (!sink.prompt_done(st.prompt_tokens, st.cached_tokens)) {
    fin.reason = FinishReason::Cancelled;
    sink.finish(fin);
    return;
  }

  // plan the answer
  const ChatMessage& last_msg = r.messages.back();
  std::string last_user;
  for (auto it = r.messages.rbegin(); it != r.messages.rend(); ++it) {
    if (it->role == Role::User) {
      last_user = it->content;
      break;
    }
  }
  std::vector<std::string> reasoning_pieces, answer_pieces;
  bool tool = false;
  ToolCall call;
  bool dump = last_user.find("[[dump]]") != std::string::npos && last_msg.role == Role::User;
  bool echo = !dump && last_msg.role == Role::User && last_user.rfind("echo: ", 0) == 0;
  // "echo-bytes: TEXT": reasoning and answer are TEXT, one byte per token (so code points are split across events)
  bool echo_bytes = !dump && !echo && last_msg.role == Role::User && last_user.rfind("echo-bytes: ", 0) == 0;

  if (r.effort != Effort::Off) {
    double f = r.effort == Effort::Low ? 0.5 : r.effort == Effort::Medium ? 1.0 : r.effort == Effort::High ? 2.0 : 3.0;
    reasoning_pieces = word_pieces(kReasoningText, static_cast<int>(std::lround(cfg_.reasoning_tokens * f)));
  }
  if (echo_bytes) {
    if (r.effort != Effort::Off) reasoning_pieces = byte_chunks(last_user.substr(12));
    answer_pieces = byte_chunks(last_user.substr(12));
  } else if (dump) {
    answer_pieces = utf8_chunks(json::dump(describe(r)), 6);
  } else if (echo) {
    answer_pieces = utf8_chunks(last_user.substr(6), 4);
  } else if (last_msg.role == Role::Tool) {
    std::string c = last_msg.content.substr(0, 60);
    answer_pieces = utf8_chunks("The tool returned: " + c, 5);
  } else {
    bool want_tool = false;
    if (r.tools.is_array() && r.tools.size() > 0 && r.tool_choice != ToolChoiceMode::None && last_msg.role == Role::User) {
      want_tool = r.tool_choice == ToolChoiceMode::Required || r.tool_choice == ToolChoiceMode::Named ||
                  lower(last_user).find("tool") != std::string::npos;
    }
    if (want_tool) {
      const Value* chosen = &r.tools.as_array()[0];
      if (r.tool_choice == ToolChoiceMode::Named) {
        for (const Value& t : r.tools.as_array()) {
          if (t["function"].get_string("name") == r.tool_choice_name) chosen = &t;
        }
      }
      const Value& fn = (*chosen)["function"];
      call.name = fn.get_string("name");
      call.arguments = make_arguments(fn["parameters"]);
      tool = true;
      answer_pieces = utf8_chunks("I will call the tool.", 5);
    } else {
      answer_pieces = word_pieces(kAnswerText, cfg_.answer_tokens);
    }
  }

  // stop strings apply to the answer text
  std::string stop_hit;
  {
    std::string full;
    for (const auto& p : answer_pieces) full += p;
    size_t best = std::string::npos;
    for (const std::string& s : r.stop) {
      size_t pos = full.find(s);
      if (pos != std::string::npos && pos < best) {
        best = pos;
        stop_hit = s;
      }
    }
    if (best != std::string::npos) {
      std::vector<std::string> cut;
      size_t off = 0;
      for (const auto& p : answer_pieces) {
        if (off + p.size() <= best) {
          cut.push_back(p);
          off += p.size();
        } else {
          if (best > off) cut.push_back(p.substr(0, best - off));
          break;
        }
      }
      answer_pieces = std::move(cut);
      tool = false;
    }
  }

  // play it
  double tps = cfg_.tokens_per_second;
  auto start = Clock::now();
  int64_t emitted = 0;
  const int64_t limit = r.max_tokens > 0 ? r.max_tokens : INT64_MAX;
  bool cancelled = false, truncated = false;
  auto emit_token = [&](bool reasoning, const std::string& text) -> bool {
    if (emitted >= limit) {
      truncated = true;
      return false;
    }
    if (tps > 0) {
      auto due = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>((emitted + 1) / tps));
      if (!pace_until(due, sink)) {
        cancelled = true;
        return false;
      }
    }
    bool ok = reasoning ? sink.reasoning(text) : sink.content(text);
    ++emitted;
    if (reasoning) ++st.reasoning_tokens;
    if (!ok) {
      cancelled = true;
      return false;
    }
    return true;
  };
  double g0 = now_s();
  bool going = true;
  for (const auto& p : reasoning_pieces) {
    if (!(going = emit_token(true, p))) break;
  }
  if (going) {
    for (const auto& p : answer_pieces) {
      if (!(going = emit_token(false, p))) break;
    }
  }
  if (going && tool) {
    int call_tokens = std::max(1, estimate_tokens(json::dump(call.arguments)) + 2);
    if (emitted + call_tokens > limit) {
      truncated = true;
    } else {
      if (tps > 0) {
        auto due = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>((emitted + call_tokens) / tps));
        if (!pace_until(due, sink)) cancelled = true;
      }
      if (!cancelled) {
        if (!sink.tool_call(call)) cancelled = true;
        emitted += call_tokens;
      }
    }
  }
  st.generation_ms = (now_s() - g0) * 1000.0;
  st.completion_tokens = static_cast<int>(emitted);
  st.draft_tokens = static_cast<int>(emitted);
  st.draft_accepted = static_cast<int>(std::floor(emitted * cfg_.draft_accept_rate));

  if (cancelled || sink.cancelled()) {
    fin.reason = FinishReason::Cancelled;
  } else if (truncated) {
    fin.reason = FinishReason::Length;
  } else if (tool) {
    fin.reason = FinishReason::ToolCalls;
  } else {
    fin.reason = FinishReason::Stop;
    fin.stop_sequence = stop_hit;
  }
  sink.finish(fin);
}

}  // namespace rue::server
