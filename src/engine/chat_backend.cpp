#include "engine/chat_backend.hpp"

#include <algorithm>
#include <climits>
#include <random>

#include "common/common.hpp"

namespace rue::engine {
namespace {

using server::EventSink;
using server::Finish;
using server::FinishReason;

// Holds back text that could be the start of a stop string; never emits the matched text.
class StopFilter {
 public:
  explicit StopFilter(const std::vector<std::string>& stops) {
    for (const auto& s : stops)
      if (!s.empty()) stops_.push_back(s);
  }
  bool active() const { return !stops_.empty(); }
  // Returns the text that is safe to emit. `hit` becomes true when a stop string completed (text before it is returned).
  std::string push(std::string_view s, bool& hit, std::string& which) {
    if (!active()) return std::string(s);
    std::string pending = std::move(held_);
    held_.clear();
    pending.append(s);
    size_t best = std::string::npos;
    for (const auto& st : stops_) {
      size_t p = pending.find(st);
      if (p != std::string::npos && (best == std::string::npos || p < best)) {
        best = p;
        which = st;
      }
    }
    if (best != std::string::npos) {
      hit = true;
      pending.resize(best);
      return pending;
    }
    size_t hold = 0;
    for (const auto& st : stops_) {
      size_t m = std::min(st.size() - 1, pending.size());
      for (; m > hold; --m)
        if (pending.compare(pending.size() - m, m, st, 0, m) == 0) break;
      hold = std::max(hold, m);
    }
    held_ = pending.substr(pending.size() - hold);
    pending.resize(pending.size() - hold);
    return pending;
  }
  std::string flush() {
    std::string r = std::move(held_);
    held_.clear();
    return r;
  }

 private:
  std::vector<std::string> stops_;
  std::string held_;
};

}  // namespace

SamplingParams resolve_sampling(const server::ChatRequest& req, bool thinking) {
  const SamplingDefaults& d = thinking ? kThinkingDefaults : kNonThinkingDefaults;
  const server::Sampling& s = req.sampling;
  SamplingParams p;
  p.temperature = s.temperature ? static_cast<float>(*s.temperature) : d.temperature;
  p.top_p = s.top_p ? static_cast<float>(*s.top_p) : d.top_p;
  p.top_k = s.top_k ? *s.top_k : d.top_k;
  p.presence_penalty = s.presence_penalty ? static_cast<float>(*s.presence_penalty) : d.presence_penalty;
  p.frequency_penalty = s.frequency_penalty ? static_cast<float>(*s.frequency_penalty) : d.frequency_penalty;
  p.repetition_penalty = d.repetition_penalty;
  if (s.seed) {
    p.seed = static_cast<uint64_t>(*s.seed);
  } else {
    std::random_device rd;
    p.seed = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  }
  return p;
}

ChatBackend::ChatBackend(Engine& engine, const tok::Tokenizer& tokenizer, ChatBackendOptions options)
    : engine_(engine), tk_(tokenizer), opt_(std::move(options)) {
  sessions_.resize(std::max(1, opt_.slots));
}

tok::ChatPrompt ChatBackend::build_prompt(const server::ChatRequest& request) const {
  tok::ChatOptions co;
  co.special_in_messages = opt_.special_in_messages;
  co.medium_is = opt_.medium_is;
  if (opt_.special_in_messages) return tok::build_chat_prompt(tk_, request, co);

  // Plain-text mode (the default): text that came from the request is tokenised without recognising control tokens, template text with.
  // That is build_chat_prompt(special_in_messages = false) with one difference: the effort word of the first line ("low", "xhigh") comes
  // from a closed set the client cannot extend, so it is template text here. (Tokenised as request text it would be a separate piece and
  // "set to low" would cost one token more than it does in llama-server's default mode and in every other engine's count.)
  tok::ChatPrompt p;
  std::vector<tok::PromptPart> parts;
  p.text = tok::render_chat_text(request, co, &parts, &p.in_reasoning, &p.prefill);
  if (parts.size() > 1 && parts[0].text == "<|im_start|>system\nReasoning effort is set to " && parts[1].from_request &&
      (parts[1].text == "low" || parts[1].text == "xhigh" || parts[1].text == "high"))
    parts[1].from_request = false;
  {
    server::Effort e = request.effort == server::Effort::Medium ? opt_.medium_is : request.effort;
    p.effort = e == server::Effort::Off ? "off" : e == server::Effort::Low ? "low" : e == server::Effort::XHigh ? "xhigh" : "high";
  }
  p.ids.reserve(p.text.size() / 3 + 16);
  std::string piece;
  for (size_t i = 0; i < parts.size(); ++i) {
    piece += parts[i].text;
    if (i + 1 == parts.size() || parts[i + 1].from_request != parts[i].from_request) {
      tk_.encode(piece, /*parse_special=*/!parts[i].from_request, p.ids);
      piece.clear();
    }
  }
  return p;
}

int ChatBackend::count_prompt_tokens(const server::ChatRequest& request) { return static_cast<int>(build_prompt(request).ids.size()); }

Session& ChatBackend::session(int slot) {
  std::lock_guard<std::mutex> lock(mu_);
  if (slot < 0) slot = 0;
  if (static_cast<size_t>(slot) >= sessions_.size()) sessions_.resize(slot + 1);
  if (!sessions_[slot]) sessions_[slot] = engine_.new_session();
  return *sessions_[slot];
}

void ChatBackend::generate(int slot, const server::ChatRequest& request, EventSink& sink) { generate_traced(slot, request, sink, nullptr); }

void ChatBackend::generate_traced(int slot, const server::ChatRequest& req, EventSink& sink, ChatTrace* trace) {
  Finish fin;
  bool finished = false;   // sink.finish() exactly once, also when an exception arrives after it
  auto error = [&](server::ErrorKind kind, const std::string& msg) {
    if (finished) return;
    finished = true;
    fin.reason = FinishReason::Error;
    fin.error_kind = kind;
    fin.error_message = msg;
    sink.finish(fin);
  };
  try {
    tok::ChatPrompt prompt;
    try {
      prompt = build_prompt(req);
    } catch (const tok::ChatError& e) {
      return error(server::ErrorKind::InvalidRequest, e.what());
    }
    const int n_prompt = static_cast<int>(prompt.ids.size());
    if (n_prompt + 1 > engine_.context_length())
      return error(server::ErrorKind::InvalidRequest,
                   strf("the prompt has %d tokens, which does not fit the context of %d tokens", n_prompt, engine_.context_length()));

    const bool thinking = req.effort != server::Effort::Off;
    SamplingParams sp = resolve_sampling(req, thinking);
    if (trace) {
      trace->prompt_ids = prompt.ids;
      trace->generated_ids.clear();
      trace->sampling = sp;
    }

    Session& s = session(slot);
    bool gone = false;
    const bool read = s.set_prompt(prompt.ids, req.cache_prompt, [&](int, int) {
      if (sink.cancelled()) gone = true;
      return !gone;
    });
    RunStats ps = s.stats();
    fin.stats.prompt_tokens = ps.prompt_tokens;
    fin.stats.cached_tokens = ps.cached_tokens;
    fin.stats.prompt_ms = ps.prompt_ms;
    if (!read || !sink.prompt_done(ps.prompt_tokens, ps.cached_tokens)) {
      fin.reason = FinishReason::Cancelled;
      finished = true;
      sink.finish(fin);
      return;
    }

    tok::ChatStreamParser parser(tk_, prompt.in_reasoning, req.tools, req.tool_choice != server::ToolChoiceMode::None);
    StopFilter filter(req.stop);
    std::vector<tok::ChatEvent> evs;
    int reasoning_tokens = 0, n_calls = 0;
    bool stop_hit = false;
    std::string stop_seq;

    // Pushes parser events to the sink through the stop filter. false = stop generating (client gone or stop string hit).
    auto emit_text = [&](std::string_view t) {
      if (t.empty()) return true;
      if (!sink.content(t)) {
        gone = true;
        return false;
      }
      return true;
    };
    auto drain = [&]() {
      for (tok::ChatEvent& ev : evs) {
        if (stop_hit || gone) break;
        if (ev.kind == tok::ChatEventKind::Content) {
          std::string out = filter.push(ev.text, stop_hit, stop_seq);
          if (!emit_text(out)) break;
        } else {
          if (!emit_text(filter.flush())) break;   // what was held back belongs before this event
          if (ev.kind == tok::ChatEventKind::Reasoning) {
            if (!ev.text.empty() && !sink.reasoning(ev.text)) gone = true;
          } else {
            ++n_calls;
            if (!sink.tool_call(std::move(ev.call))) gone = true;
          }
        }
      }
      evs.clear();
      return !(stop_hit || gone);
    };

    const int max_tokens = req.max_tokens > 0 ? req.max_tokens : INT_MAX;
    GenerateResult g = s.generate(sp, max_tokens, [&](std::span<const int32_t> toks) {
      for (int32_t t : toks) {
        if (parser.in_reasoning()) ++reasoning_tokens;
        parser.push(t, evs);
        if (trace) trace->generated_ids.push_back(t);
      }
      if (!drain()) return false;
      if (sink.cancelled()) {
        gone = true;
        return false;
      }
      return true;
    });

    RunStats gs = s.stats();
    fin.stats.completion_tokens = g.n_tokens;
    fin.stats.reasoning_tokens = reasoning_tokens;
    fin.stats.generation_ms = gs.generation_ms;
    fin.stats.draft_tokens = gs.draft_tokens;
    fin.stats.draft_accepted = gs.draft_accepted;

    if (!gone && !stop_hit) {   // the answer ended by itself: release what the parser and the stop filter still hold
      parser.finish(evs);
      drain();
      if (!gone && !stop_hit) emit_text(filter.flush());
    }
    if (gone) {
      fin.reason = FinishReason::Cancelled;
    } else if (stop_hit) {
      fin.reason = FinishReason::Stop;
      fin.stop_sequence = stop_seq;
    } else if (g.reason == StopReason::StopToken) {
      fin.reason = n_calls > 0 ? FinishReason::ToolCalls : FinishReason::Stop;
    } else if (g.reason == StopReason::Cancelled) {
      fin.reason = FinishReason::Cancelled;
    } else {
      fin.reason = FinishReason::Length;   // max_tokens or a full context
    }
    finished = true;
    sink.finish(fin);
  } catch (const std::exception& e) {
    error(server::ErrorKind::Internal, std::string("engine error: ") + e.what());
  }
}

}  // namespace rue::engine
