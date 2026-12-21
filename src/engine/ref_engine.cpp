// Radeon Ultra Engine: Engine / Session on top of the CPU reference (src/ref). Slow (5-11 tokens per second), exact, and
// the stand-in for the GPU engine while that one is being assembled.
//
// Session model. The reference consumes one token per step() and has no rollback (the recurrent state of the 30
// gated-delta-net layers cannot be rewound). A session therefore holds
//   * `live`     the reference State after consuming live.n_pos tokens (live.tokens is that history),
//   * `content`  the tokens the session logically holds: live.tokens followed by 0 or more tokens not yet consumed. After a
//                generation the last generated token is such a token: its logits are not needed, but it has not been fed.
//                Before generating, the last prompt token is likewise left unconsumed: feeding it produces the logits.
//   * `ckpt`     a copy of `live` taken at the end of the previous set_prompt() (before any generated token was consumed).
// Prefix reuse in set_prompt(tokens, reuse_prefix): the wanted state is the one that consumed tokens[0 .. T), T = size - 1.
// Candidates are `live` and `ckpt`; a candidate is usable when its whole history is a prefix of tokens[0 .. T). The one with
// the larger n_pos is taken (live is kept as it is; ckpt is copied over live), everything after it is read. When neither is
// usable the session is reset and the whole prompt read. So the typical chat continuation (previous prompt + a new turn: the
// re-rendered answer differs from the generated tokens) restores the checkpoint and reads only the new tokens, and a
// continuation that extends the exact generated tokens keeps `live`. cached_tokens = n_pos of the chosen candidate.
// The stop token that ends a generation is not stored.
//
// Sampling: serve_sampler.hpp (the exact rule). Steps are serialised by a mutex: two sessions never run a step at once
// (the reference parallelises inside a step).
#include <algorithm>
#include <cstdlib>
#include <mutex>

#include "common/common.hpp"
#include "engine/api.hpp"
#include "engine/api_impl.hpp"
#include "engine/serve_sampler.hpp"
#include "gguf/gguf.hpp"
#include "ref/ref.hpp"
#include "tok/tokenizer.hpp"

namespace rue::engine {
namespace {

class RefEngine;

class RefSession final : public Session {
 public:
  explicit RefSession(RefEngine& e);
  bool set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) override;
  GenerateResult generate(const SamplingParams& sampling, int max_tokens,
                          const std::function<bool(std::span<const int32_t>)>& on_tokens) override;
  int n_tokens() const override { return static_cast<int>(content_.size()); }
  RunStats stats() const override { return stats_; }
  void reset() override;

 private:
  static bool is_prefix(const std::vector<int32_t>& hist, std::span<const int32_t> tokens, size_t limit) {
    if (hist.size() > limit) return false;
    return std::equal(hist.begin(), hist.end(), tokens.begin());
  }
  RefEngine& e_;
  ref::State live_, ckpt_;
  std::vector<int32_t> content_;
  RunStats stats_;
};

class RefEngine final : public Engine {
 public:
  explicit RefEngine(const EngineOptions& o) : ctx_(std::max(2, o.context)) {
    std::string model = o.model.empty() ? env_str("RUE_MODEL") : o.model;
    std::string ngram = o.ngram.empty() ? env_str("RUE_NGRAM") : o.ngram;
    if (model.empty()) fail("no model file: give --model or set RUE_MODEL");
    if (ngram.empty()) fail("no n-gram file: give --ngram or set RUE_NGRAM");
    ref::Options ro;
    ro.mode = ref::parse_mode(o.ref_mode.empty() ? "ggml" : o.ref_mode);
    ro.threads = o.threads > 0 ? o.threads : static_cast<int>(env_long("RUE_REF_THREADS", ro.threads));
    mode_ = ref::mode_name(ro.mode);
    {
      gguf::File f = gguf::File::open(model);
      tk_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::load(f));
    }
    ref_ = ref::Reference::load(model, ngram, ro);
  }
  std::string name() const override { return std::string("ref-") + mode_; }
  int context_length() const override { return ctx_; }
  bool is_stop_token(int32_t t) const override { return t >= 0 && static_cast<size_t>(t) < tk_->n_vocab() && tk_->is_eog(t); }
  std::unique_ptr<Session> new_session() override { return std::make_unique<RefSession>(*this); }

  ref::Reference& ref() { return *ref_; }
  std::mutex& step_mutex() { return mu_; }

 private:
  int ctx_;
  std::string mode_;
  std::unique_ptr<tok::Tokenizer> tk_;
  std::unique_ptr<ref::Reference> ref_;
  std::mutex mu_;
};

RefSession::RefSession(RefEngine& e) : e_(e), live_(e.ref().new_state()), ckpt_(e.ref().new_state()) {}

void RefSession::reset() {
  live_ = e_.ref().new_state();
  ckpt_ = e_.ref().new_state();
  content_.clear();
  stats_ = RunStats{};
}

bool RefSession::set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) {
  const double t0 = now_s();
  const size_t n = tokens.size();
  if (n == 0) throw Error("set_prompt: empty prompt");
  if (n + 1 > static_cast<size_t>(e_.context_length()))
    throw Error(strf("prompt of %zu tokens does not fit the context of %d tokens", n, e_.context_length()));
  const size_t T = n - 1;   // tokens to consume now; the last one is consumed by generate() (its logits are needed)
  stats_ = RunStats{};
  stats_.prompt_tokens = static_cast<int>(n);

  bool use_live = false, use_ckpt = false;
  if (reuse_prefix) {
    use_live = is_prefix(live_.tokens, tokens, T);
    use_ckpt = is_prefix(ckpt_.tokens, tokens, T);
    if (use_live && use_ckpt) (ckpt_.n_pos > live_.n_pos ? use_live : use_ckpt) = false;
  }
  if (use_ckpt) {
    live_ = ckpt_;
  } else if (!use_live) {
    live_ = e_.ref().new_state();
    ckpt_ = e_.ref().new_state();
  }
  stats_.cached_tokens = live_.n_pos;
  content_.assign(tokens.begin(), tokens.begin() + live_.n_pos);   // what the state holds so far

  bool ok = true;
  {
    std::lock_guard<std::mutex> lock(e_.step_mutex());
    for (size_t i = static_cast<size_t>(live_.n_pos); i < T; ++i) {
      if (on_progress && !on_progress(static_cast<int>(i), static_cast<int>(T))) {
        ok = false;
        break;
      }
      e_.ref().step(live_, tokens[i], nullptr);
      content_.push_back(tokens[i]);
    }
  }
  if (ok) {
    content_.push_back(tokens[T]);
    if (on_progress) on_progress(static_cast<int>(T), static_cast<int>(T));
    if (ckpt_.n_pos != live_.n_pos || ckpt_.tokens != live_.tokens) ckpt_ = live_;
  }
  stats_.prompt_ms = (now_s() - t0) * 1000.0;
  return ok;
}

GenerateResult RefSession::generate(const SamplingParams& sampling, int max_tokens,
                                    const std::function<bool(std::span<const int32_t>)>& on_tokens) {
  GenerateResult r;
  if (content_.empty() || static_cast<size_t>(live_.n_pos) + 1 != content_.size())
    throw Error("generate: the session holds no prompt (call set_prompt first, and let it finish)");
  const double t0 = now_s();
  Sampler sampler(sampling);
  std::vector<float> logits(ref::kVocab);
  const int ctx = e_.context_length();
  while (r.n_tokens < max_tokens) {
    if (static_cast<int>(content_.size()) >= ctx) {
      r.reason = StopReason::ContextFull;
      break;
    }
    {
      std::lock_guard<std::mutex> lock(e_.step_mutex());
      // exactly one token is pending (the last of content_)
      e_.ref().step(live_, content_.back(), logits.data());
    }
    const int32_t t = sampler.sample(logits.data(), ref::kVocab);
    if (e_.is_stop_token(t)) {
      r.reason = StopReason::StopToken;
      r.stop_token = t;
      break;
    }
    sampler.accept(t);
    content_.push_back(t);
    ++r.n_tokens;
    if (on_tokens && !on_tokens(std::span<const int32_t>(&t, 1))) {
      r.reason = StopReason::Cancelled;
      break;
    }
    r.reason = StopReason::MaxTokens;
  }
  if (r.n_tokens >= max_tokens && r.reason != StopReason::Cancelled) r.reason = StopReason::MaxTokens;
  stats_.generated_tokens = r.n_tokens;
  stats_.generation_ms = (now_s() - t0) * 1000.0;
  return r;
}

}  // namespace

std::unique_ptr<Engine> make_qwen4_ref_engine(const EngineOptions& options) { return std::make_unique<RefEngine>(options); }

}  // namespace rue::engine
