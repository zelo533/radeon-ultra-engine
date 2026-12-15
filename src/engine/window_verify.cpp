#include "engine/window_verify.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <thread>

#include "common/common.hpp"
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
};

namespace {
constexpr uint32_t kAcceptOffset = 2048;   // the accept record inside the result buffer (the head's columns use 48 words each: 8 columns end at 1,536)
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
    for (int k = 0; k < (opts_.warm_ktop ? 2 : 1); ++k) {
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
  opts_.max_width = std::min<uint32_t>(std::max<uint32_t>(opts_.max_width, 1), 8);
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
    for (uint32_t c = 0; c < 8; ++c) {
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

RowFeatures WindowVerifier::features() const {
  RowFeatures f;
  f.r_final = core_.seq().rfinal_ring.address;
  f.taps = core_.seq().tap_ring.address;
  return f;
}

WindowVerifier::Exec& WindowVerifier::exec(uint32_t w, bool sparse, bool ktop) {
  const uint32_t key = (w * 2 + (sparse ? 1 : 0)) * 2 + (ktop ? 1 : 0);
  auto it = execs_.find(key);
  if (it != execs_.end()) return *it->second;
  auto e = std::make_unique<Exec>();
  e->w = w;
  e->sparse = sparse;
  e->ktop = ktop;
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
  e->dp = build_decode_plan(core_.model(), core_.seq(), core_.head(), ext, cfg);
  e->ws = std::make_unique<Workspace>(core_.ctx(), e->dp->plan, false);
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

void WindowVerifier::patch(Exec& e, uint32_t p0, uint32_t n_replay) {
  PlanExecutor& x = *e.ex;
  for (const PosRef& r : e.dp->pos_refs) x.set_u32(r.stage, r.disp, r.off, p0);
  for (const GdnRef& g : e.dp->gdn_refs) {
    x.set_u32(g.stage, g.disp, kGdnPushNReplay, n_replay);
    x.set_u64(g.stage, g.disp, kGdnPushStore, store_addr_[par_] + uint64_t(g.layer) * kStoreLayerBytes);
    x.set_u64(g.stage, g.disp, kGdnPushReplay, store_addr_[par_ ^ 1] + uint64_t(g.layer) * kStoreLayerBytes);
  }
  rerecord_threads(x, opts_.record_threads);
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
  patch(e, p0, pend_m_);
  const double t2 = now_s();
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
