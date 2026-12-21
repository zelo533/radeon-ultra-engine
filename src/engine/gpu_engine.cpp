// Radeon Ultra Engine: Engine / Session on the GPU decode core.
//
// Plain decode: one token per GPU step (GpuCore::step). The device holds ONE live sequence (recurrent states, KV cache and pooled keys
// are single buffers): the session that read the last prompt owns it, another session's set_prompt() takes it over (full re-read), and
// a session that lost the device must call set_prompt() again (generate() refuses with an error: verified by rue-gpuqa --mode edge, test 8).
// Inside one session the usual chat continuation is cheap:
//   * `live`  the device state after the tokens in SeqState::tokens (the last token of `content` is pending, not yet fed),
//   * `ckpt`  a device snapshot (small-state range, ~100 MiB copy, 1-4 ms) taken at the end of set_prompt(): a re-rendered answer that
//             differs from what was generated restores it and reads only the new tokens (the recurrent layers cannot be rewound).
// set_prompt() feeds the prompt through the plain decode plan WITHOUT the head for all but the last token (prompt reading is the next
// wave's batched path). Sampling: temperature <= 0 is greedy on the GPU (head_exact + head_final: the argmax of the exact logits, ties
// to the lowest id). SAMPLING ON THE CARD: temperature > 0 without penalties runs through the head as keyed Gumbel-max
// (include/head_gumbel.glsl): full vocabulary without top-k / top-p (the same cost as greedy), or, with top-k 1..32 (1..25 with penalties), the K-list head (HeadMode::KTop: nucleus of the
// kept entries, presence / frequency / repetition penalties). Everything else (top-k above those limits, top-p without top-k, penalties without top-k) reads the logits back and the CPU sampler
// of serve_sampler.hpp draws the token (top-p without top-k is decided on the card when the 20 best entries reach top_p).
// LOOK-AHEAD: without drafting, the greedy head and the whole-vocabulary keyed head (the same recorded plan) queue the next step while the
// running one executes; the card idles 7 us per token instead of 51. The other head forms (the K-list head, top-p, CPU sampling) use plain steps. RUE_LOOKAHEAD=0 turns it off.
// DRAFTING (round.hpp, round_loop.hpp): EngineOptions::draft = none | mtp | dflash2 | copy | auto ("auto" = MTP in the reasoning block, DFlash2 in the answer, copy when its match is long). With a drafter the session's generate() runs ROUNDS (anchor + drafted
// rows through a Verifier, the committed tokens delivered together); the output is the plain output (round.hpp THE RULE). The Verifier is made in make_verifier() below: the verification
// window (WindowVerifier, one pass of up to 8 rows) by default, SequentialVerifier (plain steps, the oracle, no speed-up) with RUE_VERIFIER=seq; `auto` drafts only with a window, `mtp` / `copy`
// force drafting. Sampling the verifier cannot handle (top-k above 32, or 25 with penalties; top-p without top-k; penalties without top-k; RUE_CPU_SAMPLING) runs the plain loop below (NO drafting),
// which feeds the drafters the rows it processed (so they stay in step with the card). Test hooks (environment): RUE_DRAFT_K (fixed cut, bypasses the policy), RUE_DRAFT_MTP_DEPTH, --draft all
// (both drafters forced), RUE_DRAFT_PLAIN_MS, RUE_DRAFT_ROW_MS, RUE_DRAFT_COSTS (CostTable JSON), RUE_DRAFT_NO_GATE, RUE_DRAFT_NOISE (keyed noise on the MTP candidates), RUE_ROUND_STATS=1
// (one block of round statistics on stderr per request).
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <sstream>

#include "common/common.hpp"
#include "engine/anatomy.hpp"
#include "engine/api.hpp"
#include "engine/api_impl.hpp"
#include "engine/copy_drafter.hpp"
#include "engine/dflash2_drafter.hpp"
#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"
#include "engine/mtp_drafter.hpp"
#include "engine/prefill_taps.hpp"
#include "engine/round_loop.hpp"
#include "engine/serve_sampler.hpp"
#include "engine/verify_seq.hpp"
#include "engine/window_verify.hpp"
#include "gguf/gguf.hpp"
#include "tok/tokenizer.hpp"
#include "vk/cache_policy.hpp"

namespace rue::engine {
namespace {

long env_int(const char* name, long fallback) {
  const std::string v = env_str(name);
  return v.empty() ? fallback : std::strtol(v.c_str(), nullptr, 10);
}
double env_double(const char* name, double fallback) {
  const std::string v = env_str(name);
  return v.empty() ? fallback : std::strtod(v.c_str(), nullptr);
}

class GpuEngine;

class GpuSession final : public Session {
 public:
  explicit GpuSession(GpuEngine& e) : e_(e) {}
  bool set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) override;
  GenerateResult generate(const SamplingParams& sampling, int max_tokens, const std::function<bool(std::span<const int32_t>)>& on_tokens) override;
  int n_tokens() const override { return static_cast<int>(content_.size()); }
  RunStats stats() const override { return stats_; }
  void reset() override;

 private:
  friend class GpuEngine;
  GpuEngine& e_;
  std::vector<int32_t> content_;
  Snapshot ckpt_;
  RunStats stats_;
  double tap_gather_ms_ = 0;   // RUE_PREFILL_REPORT: wall of TapGather::copy during the last set_prompt
  // Look-ahead (generate with the greedy or the whole-vocabulary keyed head, no drafting): a step is queued behind the running one, so when generate() stops
  // on a stop token or a cancel the device has already read one more token than the session accepted. kStop: it read the stop token (the live prefix is then
  // seq.tokens = content + stop, which is what the next chat turn renders anyway); kPending: it read the last delivered token and its result is kept in ahead_*
  // (the next generate() with the SAME head form and sampling parameters, ahead_sig_, starts from it without a step; any other request reads the content again).
  enum class Ahead { None, Stop, Pending } ahead_ = Ahead::None;
  uint32_t ahead_token_ = 0;
  float ahead_logit_ = 0;
  struct AheadSig {   // the head form of the pending result: greedy = {0, 0, 0}; whole-vocabulary keyed sampling = {1, temperature, seed}
    int form = 0;
    float temperature = 0;
    uint64_t seed = 0;
    bool operator==(const AheadSig& o) const { return form == o.form && temperature == o.temperature && seed == o.seed; }
  } ahead_sig_;
};

class GpuEngine final : public Engine {
 public:
  explicit GpuEngine(const EngineOptions& o) : core_(make_options(o)) {
    tk_ = std::make_unique<tok::Tokenizer>(tok::Tokenizer::load(core_.weights_file()));
    if (core_.prefill_enabled()) core_.prefill();   // batched prompt reading: workspace + pipelines at load, not at the first prompt
    if (draft_mode(o) != "none") make_kit(o);
  }
  std::string name() const override { return "gpu"; }
  int context_length() const override { return static_cast<int>(core_.capacity()); }
  bool is_stop_token(int32_t t) const override { return t >= 0 && static_cast<size_t>(t) < tk_->n_vocab() && tk_->is_eog(t); }
  std::unique_ptr<Session> new_session() override { return std::make_unique<GpuSession>(*this); }

  GpuCore& core() { return core_; }
  std::mutex& mutex() { return mu_; }
  bool lookahead() const { return lookahead_; }   // generate queues the next step behind the running one (greedy / keyed whole-vocabulary head, no drafting; RUE_LOOKAHEAD=0 turns it off)
  RoundLoop* rounds() { return rounds_.get(); }       // null: plain decode only
  MtpDrafter* mtp() { return mtp_.get(); }
  Dflash2Drafter* dflash2() { return d2_.get(); }
  // The five tap arrays of the batched prompt read as ring slots (nullptr: no DFlash2 drafter, or the prefill workspace keeps no taps)
  TapGather* tap_gather() {
    if (!d2_ || !core_.prefill_enabled() || !core_.prefill().has_taps()) return nullptr;
    if (!taps_) taps_ = std::make_unique<TapGather>(core_, core_.prefill());
    return taps_.get();
  }
  CopyDrafter* copy() { return copy_.get(); }
  const GpuSession* owner = nullptr;   // the session whose content the device state holds

 private:
  // "none" | "mtp" | "dflash2" | "copy" | "auto" (validated; "auto" with a verifier that is not a window = "none": drafting would only add cost)
  static std::string draft_mode(const EngineOptions& o) {
    const std::string d = o.draft.empty() ? "none" : o.draft;
    if (d == "none") return d;
    if (d != "mtp" && d != "dflash2" && d != "copy" && d != "auto" && d != "all") throw Error(strf("unknown --draft mode '%s' (none, mtp, dflash2, copy, auto)", d.c_str()));
    if (d == "auto" && !verifier_is_window()) {
      static bool said = false;
      if (!said) std::fprintf(stderr, "gpu: --draft auto: the verifier is not a verification window (rows cost plain steps), drafting stays off; --draft mtp|copy forces it\n"), said = true;
      return "none";
    }
    return d;
  }
  // THE SEAM: the verifier of the engine. The window (WindowVerifier: one pass of up to 8 rows, rows cost 0.8-1 ms) is the default; RUE_VERIFIER=seq selects SequentialVerifier
  // (plain steps: the oracle of the exactness tests, no speed-up). Requests whose sampling the verifier cannot serve (the window: top-k / top-p lists, penalties; both:
  // CPU-sampled forms) run the plain loop with commits to the drafters, i.e. no drafting.
  static bool verifier_is_window() { return env_str("RUE_VERIFIER", "window") != "seq"; }
  // The widest window in rows: --window-rows, else RUE_WINDOW_ROWS, else kDefaultWindowRows. Above 8 the verifier builds the wide plans (start-up time) and the drafters may offer longer runs.
  static uint32_t window_rows(const EngineOptions& o) {
    const long n = o.window_rows > 0 ? o.window_rows : env_int("RUE_WINDOW_ROWS", WindowOptions{}.max_width);
    if (n < 1 || n > static_cast<long>(kMaxCols)) throw Error(strf("window rows %ld: 1..%u are built", n, kMaxCols));
    return static_cast<uint32_t>(n);
  }
  std::unique_ptr<Verifier> make_verifier(const EngineOptions& o) {
    if (!verifier_is_window()) return std::make_unique<SequentialVerifier>(core_);
    WindowOptions wo;
    wo.max_width = window_rows(o);
    auto w = std::make_unique<WindowVerifier>(core_, wo);
    w->warm();
    return w;
  }
  static bool verifier_supports(const SamplingParams& s) { return verifier_is_window() ? window_supports(s) : SequentialVerifier::supports(s); }

  void make_kit(const EngineOptions& o) {
    const std::string mode = draft_mode(o);
    if (Anatomy* an = Anatomy::get()) an->bind(&core_.ctx());
    verifier_ = make_verifier(o);
    RoundOptions ro;
    ro.draft = mode;
    ro.mtp_depth = static_cast<int>(env_int("RUE_DRAFT_MTP_DEPTH", 0));
    ro.fixed_k = static_cast<int>(env_int("RUE_DRAFT_K", 0));
    if (!env_str("RUE_DRAFT_PLAIN_MS").empty() || !env_str("RUE_DRAFT_ROW_MS").empty()) ro.measured = false;   // the experiments price rounds with the plain + per-row model instead of the measured table
    ro.plain_ms = env_double("RUE_DRAFT_PLAIN_MS", ro.plain_ms);
    ro.per_row_ms = env_double("RUE_DRAFT_ROW_MS", ro.per_row_ms);
    ro.cost_json = env_str("RUE_DRAFT_COSTS");
    ro.model_rule = env_str("RUE_DRAFT_RULE");
    ro.d2_cut = env_double("RUE_D2_CUT", ro.d2_cut);
    if (!env_str("RUE_POLICY_LAMBDA").empty()) ro.lambda_rule = ro.lambda_rule_dflash2 = env_flag("RUE_POLICY_LAMBDA");   // 1 / 0: both drafters' offers by E - lambda ms / by the ratio E / ms
    ro.skip_idle_commit = env_flag("RUE_DRAFT_SKIP_IDLE_COMMIT");
    ro.trace_path = env_str("RUE_ROUND_TRACE");
    ro.d2_ms = env_double("RUE_DRAFT_D2_MS", ro.d2_ms);
    draft::CostTable costs = make_window_cost_table(ro);
    if (!ro.cost_json.empty()) {
      std::ifstream f(ro.cost_json);
      std::stringstream ss;
      ss << f.rdbuf();
      costs = draft::CostTable::from_json(ss.str());
    }
    if (mode == "mtp" || mode == "auto" || mode == "all") {
      MtpDrafterOptions mo;
      mo.gate = !env_flag("RUE_DRAFT_NO_GATE");
      mo.noise = env_flag("RUE_DRAFT_NOISE", true);   // keyed noise on the MTP candidates: active only with temperature > 0, the proposals follow the target draw (thinking text +7-9 % tokens per round, code +0-4 %); RUE_DRAFT_NOISE=0 turns it off
      try {
        mtp_ = std::make_unique<MtpDrafter>(core_, mo);
        mtp_->warm();
      } catch (const Error& e) {
        if (mode == "mtp") throw;   // "auto" and "all" go on without the MTP drafter when the card has no room for it
        mtp_.reset();
        std::fprintf(stderr, "gpu: --draft %s without the MTP drafter: %s\n", mode.c_str(), e.what());
      }
      if (mtp_ && core_.prefill_enabled() && core_.prefill().options().mtp) core_.prefill().attach_mtp(&mtp_->model_ref(), &mtp_->state_ref(), mtp_->h_keep_address());   // batched read writes the block's cache
    }
    if (mode == "dflash2" || mode == "auto" || mode == "all") {   // the DFlash2 block drafter: needed by "dflash2"; "auto" and "all" use it when the drafter file is there and fits the card
      Dflash2DrafterOptions d2o;
      d2o.file = o.drafter;
      try {
        if (core_.prefill_enabled() && core_.prefill().dflash2_dropped()) throw Error("the prompt-read workspace was laid out without its tap arrays: the context leaves no room for it beside the other buffers");
        if (d2o.file.empty() && dflash2_default_file().empty()) throw Error("no drafter file (--drafter, RUE_DRAFTER, or Qwen4-35B-A3B-DFlash2-Q8_0.gguf in RUE_DRAFTER_DIR)");
        d2_ = std::make_unique<Dflash2Drafter>(core_, d2o);
        d2_->warm();
      } catch (const Error& e) {
        if (mode == "dflash2") throw;
        d2_.reset();
        std::fprintf(stderr, "gpu: --draft %s without the DFlash2 drafter: %s\n", mode.c_str(), e.what());
      }
    }
    if (mode == "copy" || mode == "auto" || mode == "all") copy_ = std::make_unique<CopyDrafter>();
    RoundLoop::Hooks h;
    h.is_stop = [this](int32_t t) { return is_stop_token(t); };
    h.supports = [](const SamplingParams& s) { return verifier_supports(s); };
    h.think_open = tk_->find("<think>");
    h.think_close = tk_->find("</think>");
    std::fprintf(stderr, "gpu: drafting '%s': verifier %s, reasoning markers %d / %d%s\n", mode.c_str(), verifier_is_window() ? "window" : "sequential (plain steps)", h.think_open, h.think_close,
                 ro.fixed_k > 0 ? strf(", fixed cut %d (test hook)", ro.fixed_k).c_str() : "");
    rounds_ = std::make_unique<RoundLoop>(*verifier_, mtp_.get(), d2_.get(), copy_.get(), ro, costs, std::move(h));
  }

  static GpuCoreOptions make_options(const EngineOptions& o) {
    GpuCoreOptions c;
    c.features = draft_mode(o) != "none";
    c.prefill_mtp = draft_mode(o) == "mtp" || draft_mode(o) == "auto" || draft_mode(o) == "all";
    {
      const std::string m = draft_mode(o);
      c.prefill_taps = m == "dflash2" || m == "auto" || m == "all";   // the DFlash2 drafter needs the five taps of the prompt rows the batched read passes
    }
    if (Anatomy::get()) c.stamp_sets = 64;   // measuring: GPU timestamps around every submit
    c.model = o.model;
    c.ngram = o.ngram;
    c.kv_cells = static_cast<uint32_t>(std::max(64, o.context));
    if (c.kv_cells > 65536) {   // what the engine allocates after the prompt-read workspace: the chunk of that workspace follows (PrefillOptions::auto_chunk)
      const std::string m = draft_mode(o);
      const KvFmt kf = parse_kv_format(o.kv);
      const bool mtp = m == "mtp" || m == "auto" || m == "all";
      const bool d2 = (m == "dflash2" || m == "auto" || m == "all") && (!o.drafter.empty() || !dflash2_default_file().empty());
      const uint64_t cells = c.kv_cells;
      uint64_t after = 110ull << 20;   // the checkpoint of the session (a copy of the small state)
      if (mtp || d2) after += 220ull << 20;   // the window verifier's plans
      if (mtp) after += (950ull << 20) + kv_layer_bytes(kf.k, cells) + kv_layer_bytes(kf.v, cells) + cells / 4 * 256 + (4ull << 20);   // measured: block, shortlist, plans and state of 131,072 cells 1,200 MiB
      c.prefill_reserve_dflash2 = d2 ? (650ull << 20) : 0;
      c.prefill_reserve_after = after + c.prefill_reserve_dflash2;
    }
    c.kv = o.kv;
    // weights that do not fit the card (LoadOptions::host_weights_mib): --offload auto | off | MiB
    c.host_weights_mib = o.offload == "off" ? 0 : (o.offload.empty() || o.offload == "auto") ? -1 : std::strtol(o.offload.c_str(), nullptr, 10);
    {   // what the engine allocates on the card beside the weights, from the measured card use of the tested card (a plain server at 65,536 cells: 17.2 GiB with 14.35 GiB of weights, at 131,072
        // cells 18.5 GiB; research/q4ctx/RESULT.md section 2): the head, the step and prompt-read workspaces (1.7 GiB) and the sequence state of the context (20.2 KiB per cell, f16 upper bound). The
        // drafters asked for count only when the weights have to move anyway (LoadOptions::optional_bytes).
      const std::string m = draft_mode(o);
      const bool mtp = m == "mtp" || m == "auto" || m == "all";
      const bool d2 = (m == "dflash2" || m == "auto" || m == "all") && (!o.drafter.empty() || !dflash2_default_file().empty());
      c.rest_bytes = (1700ull << 20) + (103ull << 20) + static_cast<uint64_t>(c.kv_cells) * 20700ull;
      uint64_t optional = 0;
      if (mtp || d2) optional += 220ull << 20;
      if (mtp) optional += 1000ull << 20;
      if (d2) optional += 650ull << 20;
      c.optional_bytes = optional;
    }
    if (o.threads > 0) c.threads = static_cast<unsigned>(o.threads);
    return c;
  }
  GpuCore core_;
  std::unique_ptr<tok::Tokenizer> tk_;
  std::mutex mu_;
  std::unique_ptr<Verifier> verifier_;
  std::unique_ptr<MtpDrafter> mtp_;
  std::unique_ptr<Dflash2Drafter> d2_;
  std::unique_ptr<CopyDrafter> copy_;
  std::unique_ptr<RoundLoop> rounds_;
  std::unique_ptr<TapGather> taps_;
  bool lookahead_ = env_str("RUE_LOOKAHEAD") != "0";
};

void GpuSession::reset() {
  std::lock_guard<std::mutex> lock(e_.mutex());
  if (e_.owner == this) e_.owner = nullptr;
  content_.clear();
  ckpt_.valid = false;
  ahead_ = Ahead::None;
  stats_ = RunStats{};
}

static bool is_prefix(const std::vector<uint32_t>& hist, std::span<const int32_t> tokens, size_t limit) {
  if (hist.size() > limit) return false;
  for (size_t i = 0; i < hist.size(); ++i)
    if (static_cast<int32_t>(hist[i]) != tokens[i]) return false;
  return true;
}

bool GpuSession::set_prompt(std::span<const int32_t> tokens, bool reuse_prefix, const std::function<bool(int, int)>& on_progress) {
  const double t0 = now_s();
  const size_t n = tokens.size();
  if (n == 0) throw Error("set_prompt: empty prompt");
  if (n + 1 > static_cast<size_t>(e_.context_length())) throw Error(strf("prompt of %zu tokens does not fit the context of %d tokens", n, e_.context_length()));
  const size_t T = n - 1;   // tokens fed now; the last one is fed by generate() (its logits are needed)
  std::lock_guard<std::mutex> lock(e_.mutex());
  GpuCore& core = e_.core();
  SeqState& seq = core.seq();
  stats_ = RunStats{};
  tap_gather_ms_ = 0;
  stats_.prompt_tokens = static_cast<int>(n);

  const bool mine = e_.owner == this;
  bool use_live = false, use_ckpt = false;
  if (reuse_prefix && mine) {
    use_live = is_prefix(seq.tokens, tokens, T);
    use_ckpt = ckpt_.valid && is_prefix(ckpt_.tokens, tokens, T);
    if (use_live && e_.rounds() && e_.rounds()->idle_hole_from() < seq.pos) use_live = false;   // a drafter that skipped commits (RUE_DRAFT_SKIP_IDLE_COMMIT) holds stale cells in the live rows: read them again
    if (use_live && use_ckpt) (ckpt_.pos > seq.pos ? use_live : use_ckpt) = false;
  }
  if (use_ckpt) {
    seq.restore(ckpt_);
  } else if (!use_live) {
    core.reset_state();
    ckpt_.valid = false;
  }
  e_.owner = this;
  ahead_ = Ahead::None;   // whatever the look-ahead left on the device is part of seq.tokens now: the prefix check above and `cached` below are exact
  const int cached = static_cast<int>(seq.pos);
  stats_.cached_tokens = cached;
  content_.assign(tokens.begin(), tokens.begin() + cached);
  RoundLoop* rounds = e_.rounds();
  if (rounds) rounds->truncate(static_cast<uint32_t>(cached));   // the drafters hold the live sequence: they follow the cut

  bool ok = true;
  if (core.prefill_enabled() && T - static_cast<size_t>(cached) >= core.prefill().options().min_tokens) {
    // batched path: chunks through the matrix cores (gpu_prefill.hpp); the last prompt token is still read by generate()
    GpuPrefill& pf = core.prefill();
    core.flush_pending();   // a live prefix may hold recurrent state the window verifier has not applied yet (it is applied lazily, before the next plain step); the batched read continues from it
    if (rounds) {
      // drafting: every prompt row reaches the drafters' commit(). After each chunk the residual after the last block of its rows sits in the prefill workspace
      // (f32 [T][4][2048], the layout of a feature slot, one row = one slot): the drafters read it in place before the next chunk overwrites it.
      // DFlash2 also needs the five taps of the rows: only the last 2,048 positions of the prompt matter to it (its K / V ring), so rows older than that are committed without taps
      // (the drafter notes their tokens), the others are copied from the prefill's tap arrays into the tap ring in batches of 32 rows and committed batch by batch.
      const bool mtp_batched = e_.mtp() != nullptr && pf.mtp_attached();   // the chunk's stages write the draft block's cache (GpuPrefill::attach_mtp): the drafter only notes the rows
      if (mtp_batched) pf.mtp_next_h(e_.mtp()->prefill_begin(static_cast<uint32_t>(cached)));
      TapGather* tg = e_.tap_gather();
      constexpr uint32_t kD2Window = 2048;
      const uint32_t tap_from = static_cast<uint32_t>(T) > kD2Window ? static_cast<uint32_t>(T) - kD2Window : 0;
      // rows of the chunk inside the DFlash2 window: taken from the prefill's tap arrays in place by the batched inject when there are enough of them (a plan is 256 rows), else copied
      // into the tap ring in batches of 32 rows (TapGather) and injected by the 8-row passes
      const uint32_t batch_rows = (tg && e_.dflash2() && e_.dflash2()->has_batched_inject()) ? e_.dflash2()->batch_rows() : 0;
      pf.chunk_hook = [&, tg, tap_from, mtp_batched, batch_rows](uint32_t pos0, uint32_t n) {
        RowFeatures f;
        f.mtp_done = mtp_batched;
        f.r_final = pf.final_residual_address();
        f.r_final_stride = GpuPrefill::kFinalResidualRowBytes;
        auto ids_of = [&](uint32_t a, uint32_t b) { return std::vector<uint32_t>(tokens.begin() + pos0 + a, tokens.begin() + pos0 + b); };
        if (!tg) {
          std::vector<uint32_t> ids = ids_of(0, n);
          rounds->commit_rows(pos0, ids, f);
          return;
        }
        const uint32_t b0 = pos0 >= tap_from ? 0 : std::min(n, tap_from - pos0);   // rows before the window: committed without taps
        if (b0 > 0) {
          RowFeatures fs = f;
          fs.taps_skipped = true;
          std::vector<uint32_t> ids = ids_of(0, b0);
          rounds->commit_rows(pos0, ids, fs);
        }
        if (b0 >= n) return;
        if (batch_rows && n - b0 >= batch_rows) {
          RowFeatures fb = f;
          fb.r_final = f.r_final + uint64_t(b0) * f.r_final_stride;
          fb.taps_prefill = true;
          fb.taps_row0 = b0;
          std::vector<uint32_t> ids = ids_of(b0, n);
          rounds->commit_rows(pos0 + b0, ids, fb);
          return;
        }
        for (uint32_t b = b0; b < n; b += TapGather::kMaxRows) {
          const uint32_t m = std::min<uint32_t>(TapGather::kMaxRows, n - b);
          std::vector<uint32_t> ids = ids_of(b, b + m);
          RowFeatures fb = f;
          fb.r_final = f.r_final + uint64_t(b) * f.r_final_stride;
          const double tgt = now_s();
          tg->copy(b, m);
          tap_gather_ms_ += (now_s() - tgt) * 1000.0;
          fb.taps = e_.core().tap_address(0);
          fb.taps_stride = GpuCore::kTapSlotBytes;
          rounds->commit_rows(pos0 + b, ids, fb);
        }
      };
    }
    uint32_t reached = static_cast<uint32_t>(cached);
    // The read keeps its weights in the Infinity Cache, decoding does not (vk/cache_policy.hpp): the flag is off while the chunks run. Both changes happen with an idle card.
    struct ReadThroughCache {
      GpuCore& core;
      bool changed = false;
      double ms = 0;
      explicit ReadThroughCache(GpuCore& c) : core(c) { if (env_flag("RUE_IC_SWITCH", true)) change(false); }
      ~ReadThroughCache() { if (changed) change(true); }
      void change(bool streaming) {
        const double t = now_s();
        vkQueueWaitIdle(core.ctx().queue());
        changed = vk::icache::set_streaming(streaming);
        if (vk::icache::logging()) std::fprintf(stderr, "ic: streaming memory %s in %.2f ms\n", streaming ? "no-allocate" : "allocating", (now_s() - t) * 1000.0);
      }
    } read_mode(core);
    try {
      reached = pf.feed(tokens, static_cast<uint32_t>(cached), static_cast<uint32_t>(T), on_progress);
    } catch (...) {
      pf.chunk_hook = nullptr;
      pf.mtp_next_h(0);
      throw;
    }
    pf.chunk_hook = nullptr;
    pf.mtp_next_h(0);
    content_.insert(content_.end(), tokens.begin() + cached, tokens.begin() + reached);
    ok = reached == T;
  } else {
    std::vector<uint32_t> fed;   // rows read since the last commit to the drafters (their features sit in slots 0..fed.size() - 1)
    uint32_t fed_p0 = static_cast<uint32_t>(cached);
    auto flush = [&]() {
      if (rounds && !fed.empty()) rounds->commit_rows(fed_p0, fed);
      fed_p0 += static_cast<uint32_t>(fed.size());
      fed.clear();
    };
    for (size_t i = static_cast<size_t>(cached); i < T; ++i) {
      if (on_progress && !on_progress(static_cast<int>(i), static_cast<int>(T))) {
        ok = false;
        break;
      }
      if (rounds) core.set_feature_slot(static_cast<uint32_t>(fed.size()));
      core.step(static_cast<uint32_t>(tokens[i]), HeadMode::None);
      content_.push_back(tokens[i]);
      if (rounds) {
        fed.push_back(static_cast<uint32_t>(tokens[i]));
        if (fed.size() == 32) flush();
      }
    }
    flush();
  }
  if (ok) {
    content_.push_back(tokens[T]);
    if (on_progress) on_progress(static_cast<int>(T), static_cast<int>(T));
    if (!ckpt_.valid || ckpt_.pos != seq.pos || ckpt_.tokens != seq.tokens) seq.snapshot(ckpt_);
  }
  stats_.prompt_ms = (now_s() - t0) * 1000.0;
  if (static_cast<bool>(env_flag("RUE_PREFILL_REPORT")) && rounds) {   // what the drafters' commit() cost this read (measuring)
    std::string line = strf("prefill report: %d tokens, %.1f ms; tap gather %.2f ms;", stats_.prompt_tokens, stats_.prompt_ms, tap_gather_ms_);
    if (e_.mtp()) line += strf(" mtp commit %.2f ms (card %.2f, %llu passes);", e_.mtp()->timing().commit_us / 1000.0, e_.mtp()->timing().commit_gpu_us / 1000.0, (unsigned long long)e_.mtp()->timing().passes);
    if (e_.dflash2()) line += strf(" dflash2 commit %.2f ms (card %.2f, %llu passes);", e_.dflash2()->timing().commit_us / 1000.0, e_.dflash2()->timing().commit_gpu_us / 1000.0, (unsigned long long)e_.dflash2()->timing().passes);
    std::fprintf(stderr, "%s\n", line.c_str());
    if (e_.mtp()) e_.mtp()->reset_timing();
    if (e_.dflash2()) e_.dflash2()->reset_timing();
  }
  return ok;
}

GenerateResult GpuSession::generate(const SamplingParams& sampling, int max_tokens, const std::function<bool(std::span<const int32_t>)>& on_tokens) {
  GenerateResult r;
  std::lock_guard<std::mutex> lock(e_.mutex());
  GpuCore& core = e_.core();
  RoundLoop* rounds = e_.rounds();
  if (e_.owner != this || content_.empty()) throw Error("generate: the session holds no prompt (call set_prompt first, and let it finish)");
  if (rounds && ahead_ != Ahead::None) throw Error("generate: internal error, a drafting engine holds a look-ahead state");   // look-ahead never runs next to drafters
  if (ahead_ == Ahead::Stop) throw Error("generate: the last generation ended on a stop token and the device has read it: call set_prompt first");
  Sampler sampler(sampling);
  // which head form draws this request's tokens (the decision the verifiers take: verify_seq.cpp choose_head)
  const HeadChoice choice = choose_head(sampling);
  using Path = HeadChoice::Path;
  const Path path = choice.path;
  const HeadSampling& hs = choice.hs;
  const bool one_head = path == Path::Greedy || path == Path::GumbelFull;   // both run the same recorded plan (HeadMode::Greedy); the sampling record of the row tells them apart
  AheadSig sig;
  if (path == Path::GumbelFull) sig = AheadSig{1, sampling.temperature, sampling.seed};
  if (ahead_ == Ahead::Pending && !(one_head && ahead_sig_ == sig)) {
    // the device has already read the pending token (look-ahead) and its result was drawn under other settings (or the CPU needs the logits): read the content again
    const std::vector<int32_t> keep = content_;
    ahead_ = Ahead::None;
    core.reset_state();
    ckpt_.valid = false;
    for (size_t i = 0; i + 1 < keep.size(); ++i) core.step(static_cast<uint32_t>(keep[i]), HeadMode::None);
  }
  const size_t want_pos = content_.size() - (ahead_ == Ahead::Pending ? 0 : 1);
  if (static_cast<size_t>(core.seq().pos) != want_pos) throw Error("generate: the session holds no prompt (call set_prompt first, and let it finish)");
  const double t0 = now_s();
  if (rounds && rounds->supports(sampling)) {   // drafting: rounds through the verifier (round_loop.hpp)
    static const bool report = env_flag("RUE_ROUND_STATS");   // one block of statistics per request on stderr (measurement runs)
    if (report) rounds->reset_stats();
    core.pen_reset();
    GenerateResult rr = rounds->generate(sampling, max_tokens, content_, e_.context_length(), on_tokens);
    if (report) {
      std::fputs(rounds->stats().report(strf("rounds %d tokens", rr.n_tokens)).c_str(), stderr);
      std::fputs(rounds->verifier().report().c_str(), stderr);
    }
    if (static const bool d2prof = env_flag("RUE_D2_PROFILE"); d2prof && e_.dflash2()) std::fputs(e_.dflash2()->profile_report().c_str(), stderr);
    stats_.generated_tokens = rr.n_tokens;
    stats_.draft_tokens = rounds->last_drafted();
    stats_.draft_accepted = rounds->last_accepted();
    stats_.generation_ms = (now_s() - t0) * 1000.0;
    if (static const bool kst = env_flag("RUE_KSTATS"); kst && core.kstats().cols) std::fprintf(stderr, "[kstats] %s (slow path %llu)\n", core.kstats().report().c_str(), static_cast<unsigned long long>(core.slow_count()));
    return rr;
  }
  core.set_sampling(hs);
  core.pen_reset();
  const bool count_tokens = path == Path::GumbelK && choice.penalties;
  const int ctx = e_.context_length();
  r.reason = StopReason::MaxTokens;
  // look-ahead: the next step is queued behind the running one (greedy and whole-vocabulary keyed sampling: one recorded plan, the row of the queued step carries its
  // own sampling record with the position of the token it draws). Never next to drafters (their rows are told after the steps); the other head forms keep plain steps.
  const bool use_la = e_.lookahead() && !rounds && one_head;
  bool la = false;   // a look-ahead run is open
  // steps that can still be run after the one in flight: min(tokens still wanted, room in the context) - 1
  auto more_after_next = [&](int produced_after) { return std::min(max_tokens - produced_after, ctx - static_cast<int>(content_.size())) > 1; };
  // with drafters present the rows this loop processes are told to them in batches of 8 (their features are in slots 0..7), so they never fall behind the card
  std::vector<uint32_t> fed;
  uint32_t fed_p0 = core.pos();
  auto flush = [&]() {
    if (rounds && !fed.empty()) rounds->commit_rows(fed_p0, fed);
    fed_p0 += static_cast<uint32_t>(fed.size());
    fed.clear();
  };
  try {
    while (r.n_tokens < max_tokens) {
      if (static_cast<int>(content_.size()) >= ctx) {
        r.reason = StopReason::ContextFull;
        break;
      }
      if (rounds) {
        core.set_feature_slot(static_cast<uint32_t>(fed.size()));
        fed.push_back(static_cast<uint32_t>(content_.back()));
      }
      int32_t t;
      if (one_head) {
        StepResult sr;
        if (ahead_ == Ahead::Pending) {   // the step of the last token ran in the previous call
          ahead_ = Ahead::None;
          sr.token = ahead_token_;
          sr.logit = ahead_logit_;
        } else if (!use_la) {
          sr = core.step(static_cast<uint32_t>(content_.back()), HeadMode::Greedy);
        } else {
          if (!la) {
            core.la_begin(static_cast<uint32_t>(content_.back()), more_after_next(r.n_tokens));
            la = true;
          }
          sr = core.la_token();
        }
        t = static_cast<int32_t>(sr.token);
      } else if (path == Path::GumbelK) {
        const StepResult sr = core.step(static_cast<uint32_t>(content_.back()), HeadMode::KTop);
        core.kstats().add(sr);
        t = static_cast<int32_t>(sr.token);
        if (sr.flags & 4u) t = static_cast<int32_t>(core.slow_token(*core.last_exec()->ws, 0, hs, core.pos()));   // undecided on the card: the exact slow path
      } else if (path == Path::GumbelTopP) {
        // the full head with its log-sum-exp parts: the nucleus of the whole vocabulary is decided on the card when the 20 best entries reach top_p of the mass
        StepResult sr = core.step(static_cast<uint32_t>(content_.back()), HeadMode::Logits);
        if ((sr.flags & 4u) == 0) {
          t = static_cast<int32_t>(sr.token);
        } else {
          std::vector<float> logits = core.read_logits();
          t = sampler.sample(logits.data(), static_cast<int>(logits.size()));
        }
      } else {
        core.step(static_cast<uint32_t>(content_.back()), HeadMode::Logits);
        std::vector<float> logits = core.read_logits();
        t = sampler.sample(logits.data(), static_cast<int>(logits.size()));
      }
      if (e_.is_stop_token(t)) {
        r.reason = StopReason::StopToken;
        r.stop_token = t;
        if (la && core.la_queued()) {
          core.la_end(static_cast<uint32_t>(t));   // the queued step reads the stop token and is thrown away
          ahead_ = Ahead::Stop;
        }
        break;
      }
      sampler.accept(t);
      if (count_tokens) core.pen_add(static_cast<uint32_t>(t));
      content_.push_back(t);
      ++r.n_tokens;
      if (rounds && fed.size() == 8) flush();
      // look-ahead: the queued step starts now (it needs only t), THEN the callback runs (it may block: nothing waits for the host while it does);
      // the step after it is queued once the callback has accepted
      const bool ahead_running = la && core.la_queued();
      if (ahead_running) core.la_release(static_cast<uint32_t>(t));
      const bool go = !on_tokens || on_tokens(std::span<const int32_t>(&t, 1));
      if (!go) {
        r.reason = StopReason::Cancelled;
        if (ahead_running) {   // the step that already runs reads the last delivered token: keep its result
          const StepResult nx = core.la_wait();
          ahead_ = Ahead::Pending;
          ahead_sig_ = sig;
          ahead_token_ = nx.token;
          ahead_logit_ = nx.logit;
        }
        break;
      }
      if (ahead_running && more_after_next(r.n_tokens)) core.la_queue_next();
    }
    if (la && core.la_uncollected()) core.la_collect();
  } catch (...) {
    if (core.la_active()) core.la_abort();
    if (la) e_.owner = nullptr;   // the device state is undefined: the next set_prompt starts from scratch
    throw;
  }
  flush();
  if (r.n_tokens >= max_tokens && r.reason != StopReason::Cancelled && r.reason != StopReason::StopToken) r.reason = StopReason::MaxTokens;
  stats_.generated_tokens = r.n_tokens;
  stats_.generation_ms = (now_s() - t0) * 1000.0;
  if (static const bool kst = env_flag("RUE_KSTATS"); kst && core.kstats().cols) std::fprintf(stderr, "[kstats] %s (slow path %llu)\n", core.kstats().report().c_str(), static_cast<unsigned long long>(core.slow_count()));
  return r;
}

}  // namespace

std::unique_ptr<Engine> make_qwen4_gpu_engine(const EngineOptions& options) { return std::make_unique<GpuEngine>(options); }

// Tool access to the round loop of a GPU engine (statistics, test hooks); null / false for an engine that does not draft.
RoundLoop* gpu_engine_rounds(Engine& e) {
  GpuEngine* g = dynamic_cast<GpuEngine*>(&e);
  return g ? g->rounds() : nullptr;
}

}  // namespace rue::engine
