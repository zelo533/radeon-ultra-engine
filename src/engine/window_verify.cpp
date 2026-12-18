#include "engine/window_verify.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <mutex>
#include <cstring>
#include <thread>

#include "common/common.hpp"
#include "engine/anatomy.hpp"
#include "engine/verify_seq.hpp"

namespace rue::engine {

struct WindowVerifier::Exec {
  uint32_t w = 1;
  bool sparse = false;
  bool ktop = false;                // the K-list head (penalties, top-k <= 32, top-p of the kept entries)
  std::unique_ptr<DecodePlan> dp;
  std::unique_ptr<Workspace> ws;
  std::unique_ptr<PlanExecutor> ex;
  std::vector<uint32_t> groups;     // command buffers per chained submit (empty = one submit)
  bool profiled = false;
  // recording ahead of time (WindowVerifier::prepare): the window this executor was (or is being) recorded for, and where the helper is with it
  // kQueued: waiting for the helper; kPatching: the helper is writing the payloads; kRecording: the payloads are final and whoever is free takes the next command buffer
  // (the helper, and the verification pass when it needs the executor before the helper is done); kReady: every command buffer is recorded.
  enum : int { kIdle = 0, kQueued = 1, kPatching = 2, kRecording = 3, kReady = 4 };
  std::atomic<int> ahead{kIdle};
  std::atomic<uint32_t> next_cb{0}, done_cb{0};
  uint32_t ahead_p0 = 0, ahead_replay = 0, ahead_par = 0;
};

// The helper thread that records command buffers ahead of the verification pass (one per verifier; started by the first prepare()).
struct WindowVerifier::Ahead {
  explicit Ahead(WindowVerifier& v) : owner(v), th([this] { loop(); }) {}
  ~Ahead() {
    {
      std::lock_guard<std::mutex> l(mu);
      stop = true;
    }
    cv.notify_all();
    th.join();
  }
  void push(Exec* e) {
    {
      std::lock_guard<std::mutex> l(mu);
      jobs.push_back(e);
    }
    cv.notify_one();
  }
  void loop() {
    for (;;) {
      Exec* e = nullptr;
      {
        std::unique_lock<std::mutex> l(mu);
        cv.wait(l, [this] { return stop || !jobs.empty(); });
        if (stop) return;
        e = jobs.front();
        jobs.erase(jobs.begin());
      }
      int exp = Exec::kQueued;
      if (!e->ahead.compare_exchange_strong(exp, Exec::kPatching, std::memory_order_acq_rel)) continue;   // the verification pass took it back
      try {
        owner.set_payloads(*e, e->ahead_p0, e->ahead_replay, e->ahead_par);
      } catch (...) {   // the verification pass will meet the same error when it records the window itself
        e->ahead.store(Exec::kIdle, std::memory_order_release);
        continue;
      }
      e->next_cb.store(0, std::memory_order_relaxed);
      e->done_cb.store(0, std::memory_order_relaxed);
      e->ahead.store(Exec::kRecording, std::memory_order_release);
      WindowVerifier::record_shared(*e);
    }
  }
  WindowVerifier& owner;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<Exec*> jobs;
  bool stop = false;
  std::thread th;
};

namespace {
constexpr uint32_t kAcceptOffset = WindowVerifier::accept_offset();   // the accept record inside the result buffer (the head's columns use 48 words each: 16 columns end at 3,072; the record is 2 + 2 W words)
}

HeadSampling window_sampling(const SamplingParams& s) {
  // THE decision of choose_head() (verify_seq.cpp) and of the engine's plain loop: temperature <= 0 is greedy and looks at nothing else (penalties included: serve_sampler.hpp);
  // keyed full-vocabulary sampling; the K-list head for top-k 1..32 (penalties: <= 25) with top-p of the kept entries and penalties. Everything else is not served here.
  const HeadChoice c = choose_head(s);
  if (!c.on_card())
    fail("window verifier: this sampling (top-k above 32 / above 25 with penalties, top-p without top-k, penalties without a top-k, RUE_CPU_SAMPLING) is not served; the plain loop runs it");
  return c.hs;
}

bool window_supports(const SamplingParams& s) {
  try {
    window_sampling(s);
    return true;
  } catch (const Error&) {
    return false;
  }
}

void WindowVerifier::warm() {
  SeqState& seq = core_.seq();
  if (seq.pos != 0 || !seq.tokens.empty()) fail("WindowVerifier::warm: needs a fresh sequence state");
  for (uint32_t w = 1; w <= opts_.max_width && w <= max_rows(); ++w) {
    for (int k = 0; k < (opts_.warm_ktop && w <= kKlistRows ? 2 : 1); ++k) {
      Exec& e = exec(w, false, k == 1);
      if (opts_.profile_first && !e.profiled) {
        const std::vector<uint32_t> rows(w, 0u);
        SamplingParams sp;
        if (k == 1) { sp.temperature = 1.0f; sp.top_k = 20; sp.top_p = 0.95f; sp.presence_penalty = 0.5f; }
        write_rows(e, rows, sp);
        profile_exec(e, 0);
      }
      if (core_.capacity() > 2051) exec(w, true, k == 1);
    }
  }
}

WindowVerifier::WindowVerifier(GpuCore& core, const WindowOptions& opts) : core_(core), opts_(opts), logits_form_(opts.logits) {
  if (env_str("RUE_WARM_KTOP") == "0") opts_.warm_ktop = false;   // the K-list plans are then built at the first request that needs them
  if (opts_.split_us <= 0) opts_.split_us = core.options().split_us;
  opts_.max_width = std::min<uint32_t>(std::max<uint32_t>(opts_.max_width, 1), kMaxCols);
  vk::Arena::Options ao;
  ao.bytes = static_cast<size_t>(2 * kStoreBytes + 4096);
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = false;
  ao.name = "gdn-replay-stores";
  stores_ = std::make_unique<vk::Arena>(core.ctx(), ao);
  store_addr_[0] = stores_->alloc(static_cast<size_t>(kStoreBytes)).address;
  store_addr_[1] = stores_->alloc(static_cast<size_t>(kStoreBytes)).address;
  stores_->fill_zero(0, static_cast<size_t>(2 * kStoreBytes));
  {   // the sampler parameters of head_final (full-head form): greedy, 16 words per column: flags 0, top_k 0, inv_temp 0, top_p 1, rep 1, inv_rep 1, freq 0, pres 0
    float* pf = core.params_buffer().as<float>();
    for (uint32_t c = 0; c < kMaxCols; ++c) {
      std::memset(pf + c * 16, 0, 64);
      pf[c * 16 + 3] = 1.0f; pf[c * 16 + 4] = 1.0f; pf[c * 16 + 5] = 1.0f;
    }
  }
  // the flush plan
  PlanExternals ext;
  ext.gdn_store[0] = store_addr_[0];
  ext.gdn_store[1] = store_addr_[1];
  flush_plan_ = build_flush_plan(core.seq(), ext);
  flush_ws_ = std::make_unique<Workspace>(core.ctx(), flush_plan_->plan, false);
  flush_ex_ = std::make_unique<PlanExecutor>(core.ctx(), core.pipelines(), flush_plan_->plan, *flush_ws_, ExecOptions{});
  core.set_flush_hook([this] { flush(); });
  core.seq().commit_before = [this] { flush(); };
  core.seq().drop = [this] { reset(); };
}

WindowVerifier::~WindowVerifier() {
  ahead_.reset();   // the helper finishes the recording it is at
  core_.set_flush_hook(nullptr);
  core_.seq().commit_before = nullptr;
  core_.seq().drop = nullptr;
}

uint32_t WindowVerifier::max_rows() const {
  const uint32_t p0 = core_.seq().pos;
  uint32_t m = opts_.max_width;
  if (p0 < 2051) m = std::min(m, 2051 - p0);        // rows at p <= 2,050 are dense, from 2,051 on sparse: one plan serves one kind (header comment)
  if (p0 >= core_.capacity()) return 1;
  m = std::min(m, core_.capacity() - p0);
  return std::max<uint32_t>(m, 1);
}

uint32_t WindowVerifier::max_rows_for(const SamplingParams& sampling) const {
  const uint32_t m = max_rows();
  return window_supports(sampling) && window_sampling(sampling).klist ? std::min(m, kKlistRows) : m;
}

RowFeatures WindowVerifier::features() const {
  RowFeatures f;
  f.r_final = core_.seq().rfinal_ring.address;
  f.taps = core_.seq().tap_ring.address;
  return f;
}

uint64_t WindowVerifier::workspace_bytes(uint32_t* plans) const {
  if (plans) *plans = static_cast<uint32_t>(execs_.size());
  return (ws_arena_ ? ws_arena_->capacity() : 0) + private_ws_bytes_;
}

std::unique_ptr<DecodePlan> WindowVerifier::make_plan(uint32_t w, bool sparse, bool ktop) const {
  DecodeConfig cfg;
  cfg.kv_cells = core_.capacity();
  cfg.sparse = sparse;
  cfg.head = true;
  cfg.cols = w;
  cfg.window = true;
  cfg.head_ktop = ktop;
  cfg.two_stage_head = core_.options().two_stage_head && env_str("RUE_WIN_HEAD") != "full";   // RUE_WIN_HEAD=full: the exact head of every column + head_final (cost study)
  if (logits_form_) {
    cfg.head_kout = 0;
    cfg.head_logits = true;
  } else {
    cfg.head_kout = 1;
  }
  StepBuffer& sb = core_.step_buffer();
  PlanExternals ext;
  ext.step = sb.slot_address(slot_);
  ext.result = core_.result_buffer().address();
  ext.params = core_.params_buffer().address();
  ext.ctrl = core_.ctrl_address();
  ext.counts = core_.counts_address();
  ext.router16 = core_.router16();
  ext.gdn_store[0] = store_addr_[0];
  ext.gdn_store[1] = store_addr_[1];
  ext.accept = core_.result_buffer().address() + kAcceptOffset;
  ext.rfinal = core_.seq().rfinal_ring.address;
  ext.taps = core_.seq().tap_ring.address;
  return build_decode_plan(core_.model(), core_.seq(), core_.head(), ext, cfg);
}

WindowVerifier::Exec& WindowVerifier::exec(uint32_t w, bool sparse, bool ktop) {
  if (ktop && w > kKlistRows) fail("WindowVerifier: the K-list head is built for windows of at most %u rows (asked for %u)", kKlistRows, w);
  const uint32_t key = (w * 2 + (sparse ? 1 : 0)) * 2 + (ktop ? 1 : 0);
  auto it = execs_.find(key);
  if (it != execs_.end()) return *it->second;
  auto e = std::make_unique<Exec>();
  e->w = w;
  e->sparse = sparse;
  e->ktop = ktop;
  e->dp = make_plan(w, sparse, ktop);
  static const bool share = env_str("RUE_WS_SHARED") != "0";   // RUE_WS_SHARED=0: one arena per plan (the memory of the earlier builds, for A/B)
  if (!share) {
    e->ws = std::make_unique<Workspace>(core_.ctx(), e->dp->plan, false);
    private_ws_bytes_ += e->ws->bytes();
  } else if (!ws_arena_) {
    // ONE arena for the workspaces of every window plan (widths, dense / sparse attention, greedy / K-list head): a pass runs one plan at a time and a plan reads only what it or an
    // earlier stage wrote, so the plans can overlay each other. Sized by the widest plan of each kind (the layout grows with the width); a plan that does not fit is an error.
    uint64_t need = layout_workspace(e->dp->plan, false).total;
    for (int v = 0; v < 4; ++v) {
      const bool sp = (v & 1) != 0, kt = (v & 2) != 0;
      if (sp && core_.capacity() <= 2051) continue;
      if (kt && logits_form_) continue;   // the test form has no K-list plans
      need = std::max(need, layout_workspace(make_plan(kt ? std::min(opts_.max_width, kKlistRows) : opts_.max_width, sp, kt)->plan, false).total);
    }
    vk::Arena::Options ao;
    ao.bytes = static_cast<size_t>(std::max<uint64_t>(need, 256));
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = true;
    ao.name = "window-workspace";
    ws_arena_ = std::make_shared<vk::Arena>(core_.ctx(), ao);
  }
  if (share) e->ws = std::make_unique<Workspace>(core_.ctx(), e->dp->plan, false, ws_arena_);
  e->ex = std::make_unique<PlanExecutor>(core_.ctx(), core_.pipelines(), e->dp->plan, *e->ws, ExecOptions{});
  Exec& ref = *e;
  execs_[key] = std::move(e);
  return ref;
}

void WindowVerifier::write_rows(Exec& e, std::span<const uint32_t> rows, const SamplingParams& sampling) {
  SeqState& seq = core_.seq();
  StepBuffer& sb = core_.step_buffer();
  const uint32_t p0 = seq.pos, W = static_cast<uint32_t>(rows.size());
  const HeadSampling hs = window_sampling(sampling);
  if (seq.tokens.size() != p0) fail("WindowVerifier: the sequence holds %zu tokens at position %u", seq.tokens.size(), p0);
  sb.poison_slot(slot_);   // test mode (RUE_STEP_POISON)
  seq.tokens.insert(seq.tokens.end(), rows.begin(), rows.end());   // the n-gram rows of a row look at the two tokens before it, drafts included
  for (uint32_t r = 0; r < W; ++r) {
    core_.host().write_row(sb, slot_, r, seq.tokens.data(), p0 + r, seq.derive(p0 + r), p0 + r + 1);
    core_.write_samp_record(sb.row(slot_, r), hs, p0 + r + 1, r > 0 ? rows.subspan(1, r) : std::span<const uint32_t>());
  }
  seq.tokens.resize(p0);   // nothing is committed yet
  sb.set_rows(slot_, W);
  (void)e;
}

static void rerecord_threads(PlanExecutor& x, unsigned nt) {
  const size_t n = x.command_buffers();
  if (nt <= 1 || n < 8) {
    x.rerecord();
    return;
  }
  std::vector<std::thread> th;
  const size_t per = (n + nt - 1) / nt;
  for (unsigned t = 1; t < nt; ++t) {
    const size_t a = t * per, b = std::min(n, a + per);
    if (a < b) th.emplace_back([&x, a, b] { x.rerecord_range(a, b); });
  }
  x.rerecord_range(0, std::min(n, per));
  for (auto& t : th) t.join();
}

void WindowVerifier::set_payloads(Exec& e, uint32_t p0, uint32_t n_replay, uint32_t par) {
  PlanExecutor& x = *e.ex;
  for (const PosRef& r : e.dp->pos_refs) x.set_u32(r.stage, r.disp, r.off, p0);
  for (const GdnRef& g : e.dp->gdn_refs) {
    x.set_u32(g.stage, g.disp, kGdnPushNReplay, n_replay);
    x.set_u64(g.stage, g.disp, kGdnPushStore, store_addr_[par] + uint64_t(g.layer) * kStoreLayerBytes);
    x.set_u64(g.stage, g.disp, kGdnPushReplay, store_addr_[par ^ 1] + uint64_t(g.layer) * kStoreLayerBytes);
  }
}

// Records the command buffers of an executor whose payloads are final, one at a time, taking the next one nobody has taken; the thread that records the last one marks the executor ready.
void WindowVerifier::record_shared(Exec& e) {
  const uint32_t n = static_cast<uint32_t>(e.ex->command_buffers());
  for (;;) {
    const uint32_t i = e.next_cb.fetch_add(1, std::memory_order_acq_rel);
    if (i >= n) return;
    e.ex->rerecord_range(i, i + 1);
    if (e.done_cb.fetch_add(1, std::memory_order_acq_rel) + 1 == n) e.ahead.store(Exec::kReady, std::memory_order_release);
  }
}

void WindowVerifier::patch(Exec& e, uint32_t p0, uint32_t n_replay) {
  set_payloads(e, p0, n_replay, par_);
  rerecord_threads(*e.ex, opts_.record_threads);
}

bool WindowVerifier::take_prepared(Exec& e, uint32_t p0, uint32_t n_replay) {
  ++astat_.passes;
  int st = e.ahead.load(std::memory_order_acquire);
  if (st == Exec::kIdle) return false;
  if (st == Exec::kQueued && e.ahead.compare_exchange_strong(st, Exec::kIdle, std::memory_order_acq_rel)) {   // not started: do it here, the helper skips it
    ++astat_.taken_back;
    return false;
  }
  if (st == Exec::kReady) ++astat_.ready;
  auto pause = [] {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#endif
  };
  if (st == Exec::kPatching || st == Exec::kRecording) ++astat_.waited;
  while ((st = e.ahead.load(std::memory_order_acquire)) == Exec::kPatching) pause();   // the helper is writing the payloads (a few microseconds)
  if (st == Exec::kRecording) {   // help with the command buffers that are left, then wait for the ones another thread is at
    ++astat_.helped;
    record_shared(e);
    while ((st = e.ahead.load(std::memory_order_acquire)) == Exec::kRecording) pause();
  }
  if (st != Exec::kReady) return false;
  const bool same = e.ahead_p0 == p0 && e.ahead_replay == n_replay && e.ahead_par == par_;
  e.ahead.store(Exec::kIdle, std::memory_order_release);
  if (!same) ++astat_.stale;
  return same;
}

std::string WindowVerifier::report() {
  const AheadStats a = astat_;
  astat_ = AheadStats{};
  if (!a.passes) return {};
  return strf("[window] %llu passes: %llu found recorded by the helper (key matched %llu), %llu met the helper at work (%llu of them helped it), %llu not started (recorded by the pass), the rest not prepared\n", (unsigned long long)a.passes,
              (unsigned long long)(a.ready + a.waited), (unsigned long long)(a.ready + a.waited - a.stale), (unsigned long long)a.waited, (unsigned long long)a.helped, (unsigned long long)a.taken_back);
}

void WindowVerifier::prepare(const SamplingParams& sampling) {
  const unsigned flags = handover_flags();
  const int n_ahead = ((flags >> 8) & 15) ? static_cast<int>((flags >> 8) & 15) : 4;   // widths recorded ahead: bits 8-11 of the switches (default 4)

  if (!(flags & kHandoverRerecord) || n_ahead <= 0 || logits_form_) return;
  const uint32_t p0 = core_.seq().pos;
  const HeadChoice hc = choose_head(sampling);
  if (!hc.on_card()) return;
  const bool sparse = core_.sparse_at(p0), ktop = hc.hs.klist;
  const uint32_t maxw = std::min<uint32_t>({max_rows_for(sampling), opts_.max_width, kMaxCols});
  // the widths by how often they came: the helper starts with the likeliest
  std::array<uint32_t, kMaxCols> order;
  const uint32_t n = widths_by_use(w_hist_, maxw, order);
  if (!ahead_) ahead_ = std::make_unique<Ahead>(*this);
  int queued = 0;
  for (uint32_t i = 0; i < n && queued < n_ahead; ++i) {
    const uint32_t w = order[i];
    auto it = execs_.find((w * 2 + (sparse ? 1 : 0)) * 2 + (ktop ? 1 : 0));
    if (it == execs_.end()) continue;
    Exec& e = *it->second;
    if (opts_.profile_first && !e.profiled) continue;
    int st = e.ahead.load(std::memory_order_acquire);
    if (st == Exec::kQueued || st == Exec::kPatching || st == Exec::kRecording) continue;   // still on an earlier job (a loaded host): the key must not change under it
    e.ahead_p0 = p0;
    e.ahead_replay = pend_m_;
    e.ahead_par = par_;
    e.ahead.store(Exec::kQueued, std::memory_order_release);
    ahead_->push(&e);
    ++queued;
  }
}

void WindowVerifier::run(Exec& e) {
  const auto recs = e.ex->recorders();
  StepSubmitter& sub = core_.submitter();
  // The plain step's submit has end-of-pipe marks between its groups (GpuCore): RUE_WIN_MARKS=0 keeps the window pass on chained submits (the form its costs were measured in)
  static const bool win_marks = env_str("RUE_WIN_MARKS") != "0";
  const bool marks = sub.marks_on();
  if (marks && !win_marks) sub.set_marks(false);
  if (e.groups.empty()) sub.submit(recs, 0);
  else sub.submit_chained(recs, e.groups, 0);
  if (marks && !win_marks) sub.set_marks(true);
}

void WindowVerifier::flush() {
  if (pend_m_ == 0) return;
  PlanExecutor& x = *flush_ex_;
  for (const GdnRef& g : flush_plan_->gdn_refs) {
    x.set_u32(g.stage, g.disp, kGdnPushNReplay, pend_m_);
    x.set_u64(g.stage, g.disp, kGdnPushReplay, store_addr_[par_ ^ 1] + uint64_t(g.layer) * kStoreLayerBytes);
  }
  x.rerecord();
  core_.submitter().submit(x.recorders(), 0);
  core_.submitter().wait_poll(0);
  pend_m_ = 0;
  ++flushes_;
}

void WindowVerifier::reset() { pend_m_ = 0; }

void WindowVerifier::profile_exec(Exec& e, uint32_t p0) {
    // one pass without commit to find the chained submits: n_replay = 0 and the stores it writes are rewritten by the real pass; every other state it touches is
    // indexed by position and rewritten by the committed execution (the rule of the protocol: a pass that nobody commits leaves no trace)
    ExecOptions eo;
    eo.profile = vk::ProfileMode::Frame;
    PlanExecutor prof(core_.ctx(), core_.pipelines(), e.dp->plan, *e.ws, eo);
    for (const PosRef& r : e.dp->pos_refs) prof.set_u32(r.stage, r.disp, r.off, p0);
    for (const GdnRef& g : e.dp->gdn_refs) {
      prof.set_u32(g.stage, g.disp, kGdnPushNReplay, 0);
      prof.set_u64(g.stage, g.disp, kGdnPushStore, store_addr_[par_] + uint64_t(g.layer) * kStoreLayerBytes);
      prof.set_u64(g.stage, g.disp, kGdnPushReplay, store_addr_[par_ ^ 1] + uint64_t(g.layer) * kStoreLayerBytes);
    }
    prof.rerecord();
    std::vector<double> us(prof.command_buffers(), 1e9);
    for (int i = 0; i < 3; ++i) {
      core_.submitter().submit(prof.recorders(), 0);
      core_.submitter().wait_poll(0);
      auto v = prof.recorder_us();
      if (i >= 1)
        for (size_t k = 0; k < v.size(); ++k) us[k] = std::min(us[k], v[k]);
    }
    e.groups = StepSubmitter::split_groups(us, opts_.split_us);
    // a submit with marks holds at most marks_per_slot() + 1 groups: a pass that is slow at its calibration (a cold card, the K-list plans at width 8: about 11 groups of 1 ms) gets longer groups instead of an error
    if (core_.submitter().marks_on() && env_str("RUE_WIN_MARKS") != "0")
      for (double target = opts_.split_us; e.groups.size() > core_.submitter().marks_per_slot() + 1 && target < 1e7; target *= 1.25) e.groups = StepSubmitter::split_groups(us, target);
    if (env_flag("RUE_WIN_GROUPS")) {   // diagnostics: the chained submits (marks) of every window plan at its calibration
      double total = 0;
      for (double t : us) total += t;
      std::fprintf(stderr, "[window groups] width %u %s%s: %zu groups (marks per slot %u), %.0f us\n", e.w, e.sparse ? "sparse" : "dense", e.ktop ? " K-list" : "", e.groups.size(), core_.submitter().marks_per_slot(), total);
    }
    e.profiled = true;
}

VerifyResult WindowVerifier::verify(std::span<const uint32_t> rows, const SamplingParams& sampling) {
  const uint32_t W = static_cast<uint32_t>(rows.size());
  if (W == 0 || W > max_rows()) fail("WindowVerifier::verify: %u rows (1..%u at position %u)", W, max_rows(), core_.seq().pos);
  const double t0 = now_s();
  SeqState& seq = core_.seq();
  const uint32_t p0 = seq.pos;
  const HeadSampling hs = window_sampling(sampling);
  Exec& e = exec(W, core_.sparse_at(p0), hs.klist);
  write_rows(e, rows, sampling);
  const double t1 = now_s();
  if (opts_.profile_first && !e.profiled) profile_exec(e, p0);
  const double c_rec0 = Anatomy::get() ? thread_cpu_s() : 0.0;
  if (!take_prepared(e, p0, pend_m_)) patch(e, p0, pend_m_);
  for (double& h : w_hist_) h *= 0.98;
  w_hist_[std::min<uint32_t>(W, kMaxCols)] += 1.0;
  const double t2 = now_s();
  const double c_rec1 = Anatomy::get() ? thread_cpu_s() : 0.0;
  run(e);
  const double t3 = now_s();
  core_.submitter().wait_poll(0);
  const double t4 = now_s();

  VerifyResult res;
  uint32_t m = 1;
  if (logits_form_) {
    std::vector<uint8_t> raw = e.ws->read("logits");
    const float* lg = reinterpret_cast<const float*>(raw.data());
    res.tokens.resize(W);
    last_logits_.assign(lg, lg + size_t(W) * dims::vocab);
    for (uint32_t r = 0; r < W; ++r) {
      const float* l = lg + size_t(r) * dims::vocab;
      uint32_t best = 0;
      for (uint32_t i = 1; i < dims::vocab; ++i)
        if (l[i] > l[best]) best = i;
      res.tokens[r] = best;
    }
    for (uint32_t r = 0; r + 1 < W; ++r) {
      if (res.tokens[r] == rows[r + 1]) m = r + 2;
      else break;
    }
  } else {
    volatile const uint32_t* a = core_.result_buffer().as<volatile uint32_t>(kAcceptOffset);
    m = a[0];
    res.tokens.resize(W);
    for (uint32_t r = 0; r < W; ++r) res.tokens[r] = a[2 + r];
    if (hs.klist) {
      volatile const uint32_t* rr = core_.result_buffer().as<volatile uint32_t>();
      for (uint32_t r = 0; r < W; ++r) core_.kstats().add_col(rr[r * 48 + 2], rr[r * 48 + 3], rr[r * 48 + 6], rr[r * 48 + 7]);
      if (m == 0) {   // row 0 could not be decided on the card: the exact slow path (full logits of the column + the twin); the pass itself is valid, row 0 is committed with that token
        res.tokens[0] = core_.slow_token(*e.ws, 0, hs, p0 + 1);
        m = 1;
      }
    }
    if (m < 1 || m > W) fail("WindowVerifier: the accept walk returned %u rows of %u", m, W);
  }
  res.tokens.resize(m);
  res.committed = m;
  if (hs.klist && (hs.rep != 1.0f || hs.freq != 0.0f || hs.pres != 0.0f))
    for (uint32_t i = 0; i < m; ++i) core_.pen_add(res.tokens[i]);
  res.gpu_us = (t4 - t3) * 1e6;
  // commit: the rows are part of the sequence; the recurrent state follows lazily (the next window or the flush replays them from the store this pass wrote)
  seq.tokens.insert(seq.tokens.end(), rows.begin(), rows.begin() + m);
  seq.pos = p0 + m;
  pend_m_ = m;
  par_ ^= 1;
  last_w_ = W;
  const double t5 = now_s();
  res.wall_us = (t5 - t0) * 1e6;
  timing_ = WindowTiming{W, (t1 - t0) * 1e6, (t2 - t1) * 1e6, (t3 - t2) * 1e6, (t4 - t3) * 1e6, res.wall_us};
  if (Anatomy* an = Anatomy::get(); an && an->live()) {   // measuring: the times of the parts of this pass and its stamp set
    AnatRound& ar = an->cur();
    ar.v_t0 = t0;
    ar.v_write = t1;
    ar.v_record = t2;
    ar.v_end = t5;
    ar.c_rec0 = c_rec0;
    ar.c_rec1 = c_rec1;
    ar.c_vend = thread_cpu_s();
    ar.ver.h_prep = t0;
    ar.ver.h_sub0 = t2;
    ar.ver.h_sub1 = t3;
    ar.ver.h_done = t4;
    ar.ver.sub = &core_.submitter();
    ar.ver.used = true;
    ar.ver.set = core_.submitter().stamps_enabled() ? core_.submitter().last_stamp_set() : 0;
    const bool one = core_.submitter().marks_on() && e.groups.size() > 1;
    ar.ver.groups = !core_.submitter().stamps_enabled() || e.groups.empty() ? 0 : (one ? 1 : static_cast<uint32_t>(e.groups.size()));
  }
  return res;
}

std::vector<float> WindowVerifier::logits() const { return last_logits_; }

std::string WindowVerifier::profile(uint32_t w, std::span<const uint32_t> rows, const SamplingParams& sampling, std::vector<std::pair<std::string, double>>* groups,
                                    std::vector<std::pair<std::string, double>>* stages) {
  if (rows.size() != w) fail("profile: %zu rows for width %u", rows.size(), w);
  const uint32_t p0 = core_.seq().pos;
  Exec& e = exec(w, core_.sparse_at(p0), window_sampling(sampling).klist);
  write_rows(e, rows, sampling);
  ExecOptions eo;
  eo.profile = vk::ProfileMode::Stages;
  PlanExecutor prof(core_.ctx(), core_.pipelines(), e.dp->plan, *e.ws, eo);
  for (const PosRef& r : e.dp->pos_refs) prof.set_u32(r.stage, r.disp, r.off, p0);
  for (const GdnRef& g : e.dp->gdn_refs) {
    prof.set_u32(g.stage, g.disp, kGdnPushNReplay, 0);
    prof.set_u64(g.stage, g.disp, kGdnPushStore, store_addr_[par_] + uint64_t(g.layer) * kStoreLayerBytes);
    prof.set_u64(g.stage, g.disp, kGdnPushReplay, store_addr_[par_ ^ 1] + uint64_t(g.layer) * kStoreLayerBytes);
  }
  prof.rerecord();
  for (int i = 0; i < 4; ++i) {
    core_.submitter().submit(prof.recorders(), 0);
    core_.submitter().wait_poll(0);
  }
  std::map<std::string, double> per_stage;
  auto grp = prof.profile_groups(&per_stage);
  if (groups) {
    groups->clear();
    for (const auto& g : grp) groups->push_back({g.group, g.total_us});
  }
  if (stages) {
    stages->clear();
    for (const auto& kv : per_stage) stages->push_back({kv.first, kv.second});
  }
  return prof.profile_table();
}

}  // namespace rue::engine
