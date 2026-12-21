#include "nc/nc.hpp"

#include "common/common.hpp"

#ifdef RUE_NC_HAVE_REF
// The CPU reference engine for nemochonk: the session model of src/engine/ref_engine.cpp on nc::Reference (src/ref/nc_ref.hpp).
// A session holds `live` (the reference state after live.n_pos tokens), `content` (live.tokens and at most one token not yet
// consumed: its logits are what the next generate() samples from) and `ckpt` (live at the end of the previous set_prompt).
// The recurrent GDP state cannot be rewound, so prefix reuse is limited to these two candidates, exactly as in ref_engine.cpp.
#include <algorithm>
#include <mutex>

#include "engine/serve_sampler.hpp"
#include "gguf/gguf.hpp"
#include "ref/nc_ref.hpp"
#include "tok/tokenizer.hpp"
#endif
#ifdef RUE_NC_HAVE_GPU
#include "nc/nc_ckpt.hpp"
#include "nc/nc_core.hpp"
#include "nc/nc_spec.hpp"
#endif

namespace rue::nc {

#ifndef RUE_NC_HAVE_GPU
std::unique_ptr<engine::Engine> make_gpu_engine(const engine::EngineOptions&) {
  fail("nemochonk (Mistral 5 Nano) on the card: this binary was built without the engine, kernels and vk components");
}
#endif

#ifndef RUE_NC_HAVE_REF
std::unique_ptr<engine::Engine> make_ref_engine(const engine::EngineOptions&) {
  fail("nemochonk (Mistral 5 Nano) on the CPU reference: this binary was built without the ref and tok components");
}
#else
namespace {

using engine::GenerateResult;
using engine::RunStats;
using engine::SamplingParams;
using engine::StopReason;

class NcRefEngine;

class NcRefSession final : public engine::Session {
 public:
  explicit NcRefSession(NcRefEngine& e);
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
  NcRefEngine& e_;
  ref::nc::State live_, ckpt_;
  std::vector<int32_t> content_;
  RunStats stats_;
};

class NcRefEngine final : public engine::Engine {
 public:
  explicit NcRefEngine(const engine::EngineOptions& o) {
    const std::string model = o.model.empty() ? env_str("RUE_MODEL") : o.model;
    if (model.empty()) fail("no model file: give --model or set RUE_MODEL");
    ref::nc::Options ro;
    ro.mode = ref::parse_mode(o.ref_mode.empty() ? "ggml" : o.ref_mode);
    ro.threads = o.threads > 0 ? o.threads : static_cast<int>(env_long("RUE_REF_THREADS", ro.threads));
    ro.attn_threads = ro.threads;
    ro.n_ctx = std::max(2, o.context);
    mode_ = ref::mode_name(ro.mode);
    {
      gguf::File f = gguf::File::open(model);
      (void)ref::nc::read_config(f);   // the model's own checks first (clear errors for a file that is not a usable nemochonk model)
      tk_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::load(f));
    }
    ref_ = ref::nc::Reference::load(model, ro);
    ctx_ = ro.n_ctx;
  }
  std::string name() const override { return std::string("ref-nc-") + mode_; }
  int context_length() const override { return ctx_; }
  bool is_stop_token(int32_t t) const override { return t >= 0 && static_cast<size_t>(t) < tk_->n_vocab() && tk_->is_eog(t); }
  std::unique_ptr<engine::Session> new_session() override { return std::make_unique<NcRefSession>(*this); }
  ref::nc::Reference& ref() { return *ref_; }
  std::mutex& step_mutex() { return mu_; }

 private:
  int ctx_ = 0;
  std::string mode_;
  std::unique_ptr<tok::Tokenizer> tk_;
  std::unique_ptr<ref::nc::Reference> ref_;
  std::mutex mu_;
};

NcRefSession::NcRefSession(NcRefEngine& e) : e_(e), live_(e.ref().new_state()), ckpt_(e.ref().new_state()) {}

void NcRefSession::reset() {
  live_ = e_.ref().new_state();
  ckpt_ = e_.ref().new_state();
  content_.clear();
  stats_ = RunStats{};
}

bool NcRefSession::set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) {
  const double t0 = now_s();
  const size_t n = tokens.size();
  if (n == 0) throw Error("set_prompt: empty prompt");
  if (n + 1 > static_cast<size_t>(e_.context_length()))
    throw Error(strf("prompt of %zu tokens does not fit the context of %d tokens", n, e_.context_length()));
  const size_t T = n - 1;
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
  content_.assign(tokens.begin(), tokens.begin() + live_.n_pos);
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

GenerateResult NcRefSession::generate(const SamplingParams& sampling, int max_tokens,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens) {
  GenerateResult r;
  if (content_.empty() || static_cast<size_t>(live_.n_pos) + 1 != content_.size())
    throw Error("generate: the session holds no prompt (call set_prompt first, and let it finish)");
  const double t0 = now_s();
  engine::Sampler sampler(sampling);
  const int V = e_.ref().config().n_vocab;
  std::vector<float> logits(V);
  const int ctx = e_.context_length();
  while (r.n_tokens < max_tokens) {
    if (static_cast<int>(content_.size()) >= ctx) {
      r.reason = StopReason::ContextFull;
      break;
    }
    {
      std::lock_guard<std::mutex> lock(e_.step_mutex());
      e_.ref().step(live_, content_.back(), logits.data());
    }
    const int32_t t = sampler.sample(logits.data(), V);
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

std::unique_ptr<engine::Engine> make_ref_engine(const engine::EngineOptions& options) {
  return std::make_unique<NcRefEngine>(options);
}

#ifdef RUE_NC_HAVE_GPU
// The card engine (nc_core.hpp). The card holds ONE sequence state (GDP state, MQA caches): the engine remembers which tokens it
// holds (fed) and which session they belong to (owner: only that session may generate). Prefix reuse (research/m5n/CACHE.md):
//  - live: the tokens the card already consumed are a prefix of the new prompt: read only the rest;
//  - checkpoint: the GDP state cannot rewind, so the engine keeps state checkpoints (NcCore::ckpt_save: GDP state + conv ring; the MQA /
//    indexer caches are addressed by position and are simply truncated): at the end of every prompt it read (the point the next turn of
//    a chat shares with this one even when the assistant turn in between is rendered differently) and every RUE_M5N_CKPT_EVERY tokens
//    (4096) while reading a long prompt (the system prompt of a new conversation). A new prompt restores the deepest checkpoint that is a
//    prefix of it. A restore to q drops every checkpoint above q (the tokens after q overwrite those cache cells).
namespace {

class NcGpuEngine;

class NcGpuSession final : public engine::Session {
 public:
  explicit NcGpuSession(NcGpuEngine& e) : e_(e) {}
  ~NcGpuSession() override;
  bool set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) override;
  GenerateResult generate(const SamplingParams& sampling, int max_tokens,
                          const std::function<bool(std::span<const int32_t>)>& on_tokens) override;
  int n_tokens() const override { return static_cast<int>(content_.size()); }
  RunStats stats() const override { return stats_; }
  void reset() override;

 private:
  NcGpuEngine& e_;
  std::vector<int32_t> content_;   // the prompt and the generated tokens; the card consumed all but the last
  RunStats stats_;
};

class NcGpuEngine final : public engine::Engine {
 public:
  explicit NcGpuEngine(const engine::EngineOptions& o) {
    const std::string model = o.model.empty() ? env_str("RUE_MODEL") : o.model;
    if (model.empty()) fail("no model file: give --model or set RUE_MODEL");
    {
      gguf::File f = gguf::File::open(model);
      (void)ref::nc::read_config(f);
      tk_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::load(f));
    }
    if (!o.kv.empty() && o.kv != "auto")
      fail("--kv %s: the cache formats q8 / q8q4 / nvfp4 belong to the qwen4 engine; the Mistral 5 Nano engine has one cache format (leave --kv out or use auto)", o.kv.c_str());
    // the card engine's MQA caches are sized for the context (1.25 GiB at 131072 tokens, taken from the expert cache); served up to
    // 131072 tokens (RUE_M5N_CTX raises or lowers the cap, at most 262144: research/m5n/CTX.md)
    const int cap = static_cast<int>(std::clamp(env_long("RUE_M5N_CTX", 131072), 2L, 262144L));
    const int ctx = std::clamp(o.context, 2, cap);
    if (ctx != o.context)
      std::fprintf(stderr, "m5n: context %d is above the cap of %d tokens (RUE_M5N_CTX sets the cap, at most 262144): using %d\n", o.context, cap, ctx);
    NcCoreOptions co = NcCoreOptions::from_env(model, ctx);
    co.threads = o.threads;
    core_ = std::make_unique<NcCore>(co);
    ck = CkptTable(core_->ckpt_slots());
    ck_every = static_cast<int>(std::clamp(env_long("RUE_M5N_CKPT_EVERY", 4096), 0L, 1L << 20));
    ck_log = env_long("RUE_M5N_CACHE_LOG", 0) != 0;
    if (co.verbose) std::fprintf(stderr, "%s\n", core_->describe().c_str());
    // drafting (--draft; research/m5n/SPEC.md): auto (default, = copy), copy, none; mtp is not built for this engine.
    // An empty --draft takes RUE_M5N_DRAFT (default auto).
    SpecOptions so = SpecOptions::from_env();
    if (!o.draft.empty()) {
      if (o.draft == "dflash2") fail("--draft dflash2: there is no DFlash2 drafter for Mistral 5 Nano (use copy or none)");
      so.draft = parse_draft(o.draft);
    }
    if (so.draft == DraftKind::Auto) so.draft = DraftKind::Copy;
    if (o.window_rows > 0) {   // --window-rows caps the drafted tokens per window (the ladder's steps included)
      so.k = std::clamp(o.window_rows, 2, 8) - 1;
      for (auto& st : so.ladder) st.second = std::min(st.second, so.k);
    }
    if (so.draft != DraftKind::None) {
      spec_ = std::make_unique<SpecDecoder>(*core_, so);
      std::fprintf(stderr, "m5n: drafting %s, up to %d drafted tokens per window, copy match >= %d tokens\n", draft_name(so.draft), spec_->options().k,
                   spec_->options().copy_min);
    }
  }
  SpecDecoder* spec() { return spec_.get(); }
  std::string name() const override { return "gpu-nc"; }
  int context_length() const override { return core_->n_ctx(); }
  bool is_stop_token(int32_t t) const override { return t >= 0 && static_cast<size_t>(t) < tk_->n_vocab() && tk_->is_eog(t); }
  std::unique_ptr<engine::Session> new_session() override { return std::make_unique<NcGpuSession>(*this); }
  NcCore& core() { return *core_; }
  std::mutex& step_mutex() { return mu_; }
  // the card state belongs to `owner` and holds `fed` (under step_mutex)
  const void* owner = nullptr;
  std::vector<int32_t> fed;
  CkptTable ck;               // the state checkpoints (slots of the core) and their positions; all of them are prefixes of `fed`
  int ck_every = 4096;        // RUE_M5N_CKPT_EVERY: a checkpoint every this many prompt tokens while reading (at chunk ends); 0 = only at the end
  bool ck_log = false;        // RUE_M5N_CACHE_LOG=1: one line per prompt about what was reused and why

 private:
  std::unique_ptr<tok::Tokenizer> tk_;
  std::unique_ptr<NcCore> core_;
  std::unique_ptr<SpecDecoder> spec_;
  std::mutex mu_;
};

NcGpuSession::~NcGpuSession() {
  std::lock_guard<std::mutex> lock(e_.step_mutex());
  if (e_.owner == this) e_.owner = nullptr;
}

void NcGpuSession::reset() {
  std::lock_guard<std::mutex> lock(e_.step_mutex());
  if (e_.owner == this) {
    e_.owner = nullptr;
    e_.fed.clear();
    e_.core().reset();
    e_.ck.clear();
  }
  content_.clear();
  stats_ = RunStats{};
}

bool NcGpuSession::set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) {
  const double t0 = now_s();
  const size_t n = tokens.size();
  if (n == 0) throw Error("set_prompt: empty prompt");
  if (n + 1 > static_cast<size_t>(e_.context_length()))
    throw Error(strf("prompt of %zu tokens does not fit the context of %d tokens", n, e_.context_length()));
  const size_t T = n - 1;
  stats_ = RunStats{};
  stats_.prompt_tokens = static_cast<int>(n);
  bool ok = true;
  std::lock_guard<std::mutex> lock(e_.step_mutex());
  NcCore& c = e_.core();
  // what the card (or a checkpoint) can give back: the first `keep` tokens of the prompt, all but the last of them (T)
  size_t keep = 0;
  const char* how = "none";
  const size_t held = e_.fed.size();
  const size_t lcp = reuse_prefix ? common_prefix(e_.fed, tokens.data(), n, T) : 0;
  if (reuse_prefix && lcp > 0) {
    if (lcp == e_.fed.size() && static_cast<size_t>(c.pos()) == e_.fed.size()) {   // the card holds a prefix of the prompt: go on from it
      keep = lcp;
      how = "live";
    } else if (const int s = e_.ck.find(static_cast<int>(lcp)); s >= 0) {          // deepest checkpoint inside the shared prefix
      c.ckpt_restore(s);
      keep = static_cast<size_t>(c.pos());
      e_.fed.resize(keep);
      e_.ck.drop_above(static_cast<int>(keep));   // the tokens after `keep` overwrite those cache cells
      how = "checkpoint";
    }
  }
  if (e_.ck_log)
    std::fprintf(stderr, "m5n cache: prompt %zu tokens, card held %zu, shared prefix %zu -> %s, reuse %zu; checkpoints %d at", n, held, lcp,
                 how, keep, e_.ck.count());
  if (keep == 0) {
    c.reset();
    e_.fed.clear();
    e_.ck.clear();
  }
  if (e_.ck_log) {
    for (int k = 0; k < e_.ck.slots(); ++k)
      if (e_.ck.pos(k) >= 0) std::fprintf(stderr, " %d", e_.ck.pos(k));
    std::fprintf(stderr, "\n");
  }
  e_.owner = this;
  stats_.cached_tokens = static_cast<int>(e_.fed.size());
  int last_ck = 0;
  for (int k = 0; k < e_.ck.slots(); ++k) last_ck = std::max(last_ck, e_.ck.pos(k));
  auto save_ck = [&]() {
    const int p = static_cast<int>(e_.fed.size());
    if (p < 1 || e_.ck.slots() == 0 || e_.ck.find_exact(p) >= 0) return;
    c.ckpt_save(e_.ck.acquire(p));
    last_ck = p;
  };
  // the prompt in chunks of up to 2048 tokens (NcCore::prefill: batched with RUE_M5N_PREFILL, the default); between chunks the
  // caller sees the progress and may cancel; a checkpoint every ck_every tokens
  for (size_t i = e_.fed.size(); i < T;) {
    if (on_progress && !on_progress(static_cast<int>(i), static_cast<int>(T))) {
      ok = false;
      break;
    }
    const size_t k = std::min<size_t>(T - i, 2048);
    c.prefill(tokens.data() + i, static_cast<int>(k));
    e_.fed.insert(e_.fed.end(), tokens.begin() + static_cast<long>(i), tokens.begin() + static_cast<long>(i + k));
    i += k;
    if (e_.ck_every > 0 && i < T && static_cast<int>(i) - last_ck >= e_.ck_every) save_ck();
  }
  if (ok) save_ck();   // the end of the prompt: what the next turn of this conversation shares with it
  content_ = e_.fed;
  if (ok) {
    content_.push_back(tokens[T]);
    if (on_progress) on_progress(static_cast<int>(T), static_cast<int>(T));
  }
  stats_.prompt_ms = (now_s() - t0) * 1000.0;
  if (e_.ck_log)
    std::fprintf(stderr, "m5n cache: read %zu tokens (%zu reused) in %.0f ms%s\n", e_.fed.size() - keep, keep, stats_.prompt_ms, ok ? "" : ", cancelled");
  return ok;
}

GenerateResult NcGpuSession::generate(const SamplingParams& sampling, int max_tokens,
                                      const std::function<bool(std::span<const int32_t>)>& on_tokens) {
  GenerateResult r;
  std::unique_lock<std::mutex> lock(e_.step_mutex());
  if (content_.empty() || e_.owner != this || e_.fed.size() + 1 != content_.size() ||
      !std::equal(e_.fed.begin(), e_.fed.end(), content_.begin()))
    throw Error("generate: the session holds no prompt on the card (call set_prompt first, and let it finish)");
  const double t0 = now_s();
  engine::Sampler sampler(sampling);
  NcCore& c = e_.core();
  const int V = c.config().n_vocab;
  std::vector<float> logits(sampler.greedy() ? 0 : V);
  const int ctx = e_.context_length();
  if (SpecDecoder* sp = e_.spec()) {   // drafting: windows of drafted tokens, the same tokens (greedy) / distribution (sampled)
    const SpecStats before = sp->stats();
    bool stopped = false;
    const int room = std::max(0, std::min(max_tokens, ctx - static_cast<int>(content_.size())));
    sp->run(content_, sampler, room, [&](int32_t t) {
      if (e_.is_stop_token(t)) {
        r.reason = StopReason::StopToken;
        r.stop_token = t;
        stopped = true;
        return SpecDecoder::Emit::Drop;
      }
      ++r.n_tokens;
      if (on_tokens && !on_tokens(std::span<const int32_t>(&t, 1))) {   // delivered, then cancelled (kept, as the plain loop does)
        r.reason = StopReason::Cancelled;
        stopped = true;
        return SpecDecoder::Emit::KeepStop;
      }
      return SpecDecoder::Emit::Keep;
    });
    // the card consumed every token of content_ but the last, or (stop token) all of them
    const int pos = c.pos();
    e_.fed.assign(content_.begin(), content_.begin() + std::min<size_t>(static_cast<size_t>(pos), content_.size()));
    if (!stopped) r.reason = static_cast<int>(content_.size()) >= ctx ? StopReason::ContextFull : StopReason::MaxTokens;
    stats_.draft_tokens += static_cast<int>(sp->stats().drafted - before.drafted);
    stats_.draft_accepted += static_cast<int>(sp->stats().accepted - before.accepted);
    stats_.generated_tokens = r.n_tokens;
    stats_.generation_ms = (now_s() - t0) * 1000.0;
    return r;
  }
  while (r.n_tokens < max_tokens) {
    if (static_cast<int>(content_.size()) >= ctx) {
      r.reason = StopReason::ContextFull;
      break;
    }
    const int32_t g = c.step(content_.back(), true, sampler.greedy() ? nullptr : logits.data());
    e_.fed.push_back(content_.back());
    const int32_t t = sampler.greedy() ? g : sampler.sample(logits.data(), V);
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

std::unique_ptr<engine::Engine> make_gpu_engine(const engine::EngineOptions& options) {
  return std::make_unique<NcGpuEngine>(options);
}
#endif
#endif

}  // namespace rue::nc
