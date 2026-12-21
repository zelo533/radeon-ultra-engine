#include "engine/dflash2_drafter.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>

#include "common/common.hpp"
#include "engine/gpu_prefill.hpp"

namespace rue::engine {

namespace {
constexpr uint32_t kRopeLimit = 131072 - 16;   // the drafter's RoPE angle reduction serves positions < 131,072 (README-dflash2-gpu.md)
}

std::string dflash2_default_file() {
  namespace fs = std::filesystem;
  const std::string f = env_str("RUE_DRAFTER");
  if (!f.empty()) return fs::exists(f) ? f : std::string();
  const std::string d = env_str("RUE_DRAFTER_DIR");
  if (d.empty()) return {};
  const std::string p = d + "/Qwen4-35B-A3B-DFlash2-Q8_0.gguf";
  return fs::exists(p) ? p : std::string();
}

Dflash2Drafter::Dflash2Drafter(GpuCore& core, const Dflash2DrafterOptions& opts) : core_(core), opts_(opts) {
  const double t0 = now_s();
  if (!core_.has_features()) fail("Dflash2Drafter: the core was built without row features (GpuCoreOptions::features)");
  const std::string path = opts_.file.empty() ? dflash2_default_file() : opts_.file;
  if (path.empty()) fail("Dflash2Drafter: no drafter file (give --drafter, set RUE_DRAFTER, or put Qwen4-35B-A3B-DFlash2-Q8_0.gguf into RUE_DRAFTER_DIR)");
  core_.require_device_memory(620ull << 20, "the DFlash2 drafter");   // 584 MiB on the card (weights, selector tables, head list, ring) and its plans
  file_ = std::make_unique<gguf::File>(gguf::File::open(path));
  DrafterOptions o;
  o.shortlist = opts_.shortlist;
  if (const std::string sl = env_str("RUE_D2_SHORTLIST"); !sl.empty()) o.shortlist = static_cast<uint32_t>(std::stoul(sl));   // measuring: rows of the head list (default 32768)
  o.recent_rows = opts_.recent_rows;
  o.selector_in_vram = opts_.selector_in_vram;
  o.tap_rows = GpuCore::kFeatureSlots;   // the tap ring of the sequence state: slot r = row r of the last verify / plain step
  gpu_ = std::make_unique<DrafterGpu>(core_.ctx(), *file_, core_.weights_file(), o);
  file_.reset();                          // the weights are on the card
  taps_addr_ = core_.tap_address(0);
  DrafterPlanOptions po;
  po.taps = taps_addr_;
  po.tap_rows = GpuCore::kFeatureSlots;
  if (core_.prefill_enabled() && core_.prefill().has_taps() && env_str("RUE_D2_BATCH") != "off") {   // the batched prompt read's tap arrays: batched inject
    for (uint32_t j = 0; j < 5; ++j) po.pf_taps[j] = core_.prefill().tap_address(j);
    po.pf_tap_rows = core_.prefill().capacity();
    if (env_flag("RUE_D2_PROFILE")) po.profile = vk::ProfileMode::Stages;   // measuring: stage times of the batched inject (printed after every commit_prefill)
    if (!env_str("RUE_D2_BATCH_ROWS").empty()) po.batch_rows = static_cast<uint32_t>(std::stoul(env_str("RUE_D2_BATCH_ROWS")));   // measuring: rows per batched inject plan (default 256)
  }
  plans_ = std::make_unique<DrafterPlans>(core_.ctx(), core_.pipelines(), *gpu_, po);
  sub_ = std::make_unique<StepSubmitter>(core_.ctx(), 1);
  if (Anatomy::get()) sub_->enable_stamps(64, 1);   // measuring: GPU timestamps around every submit of the drafter
  // the merged commit / forecast submit runs without the recorders of the measurements (stamps, stage profiles)
  lazy_cap_ = !Anatomy::get() && po.profile == vk::ProfileMode::Off;
  if (opts_.verbose) std::fprintf(stderr, "dflash2 drafter: %s (%s), ready in %.2f s\n", gpu_->describe().c_str(), path.c_str(), now_s() - t0);
}

Dflash2Drafter::~Dflash2Drafter() {
  try {
    if (sub_) sub_->wait_block(0, 5.0);
  } catch (...) {
  }
}

uint64_t Dflash2Drafter::device_bytes() const { return gpu_->memory.device_total() + plans_->workspace_bytes(); }

void Dflash2Drafter::warm() {
  plans_->forecast();
  for (uint32_t m = 1; m <= dfl::kMaxInject; ++m) plans_->inject(m, 0);
  if (has_batched_inject()) plans_->inject_batch();
}

double Dflash2Drafter::run(const std::vector<const vk::Recorder*>& recs, AnatPhase* ph) {
  const double th0 = now_s();
  if (sub_->stamps_enabled()) sub_->submit_chained(recs, {static_cast<uint32_t>(recs.size())}, 0);
  else sub_->submit(recs, 0);
  const double t = now_s();
  sub_->wait_poll(0);
  const double t2 = now_s();
  if (ph) {
    ph->h_sub0 = th0;
    ph->h_sub1 = t;
    ph->h_done = t2;
    ph->sub = sub_.get();
    ph->set = sub_->stamps_enabled() ? sub_->last_stamp_set() : 0;
    ph->groups = sub_->stamps_enabled() ? 1 : 0;
    ph->used = true;
  }
  return (t2 - t) * 1e6;
}

std::string Dflash2Drafter::profile_report(bool reset) {
  std::string o;
  auto one = [&](const char* what, const std::map<std::string, double>& m, uint64_t n) {
    if (!n) return;
    std::vector<std::pair<double, std::string>> v;
    double tot = 0;
    for (const auto& kv : m) { v.push_back({kv.second / double(n), kv.first}); tot += kv.second / double(n); }
    std::sort(v.rbegin(), v.rend());
    o += strf("dflash2 %s stage groups (%llu runs, mean us per run; stage timestamps drain the card, about 1 us per stage), sum %.1f:", what, (unsigned long long)n, tot);
    for (const auto& x : v) o += strf(" %s %.1f;", x.second.c_str(), x.first);
    o += "\n";
  };
  one("forecast", prof_forecast_, prof_n_forecast_);
  one("inject", prof_inject_, prof_n_inject_);
  if (reset) {
    prof_forecast_.clear();
    prof_inject_.clear();
    prof_n_forecast_ = prof_n_inject_ = 0;
  }
  return o;
}

bool Dflash2Drafter::shadow_propose(uint32_t anchor, uint32_t pos, Anatomy::Anchor* out) {
  if (disabled_) return false;
  settle();
  const uint32_t keep = gpu_->ctl()->pos;
  gpu_->set_anchor(static_cast<int32_t>(anchor), pos);
  run(plans_->forecast_recorders());
  const volatile dfl::Out* o = gpu_->out();
  out->pos = pos;
  out->n = 0;
  for (uint32_t j = 1; j <= dfl::kProposals; ++j) {
    const int32_t t = o->token[j];
    if (t < 0 || static_cast<uint32_t>(t) >= gpu_->n_vocab) break;
    out->tok[j - 1] = t;
    const float cj = o->conf[j];
    out->conf[j - 1] = std::min(1.0f, std::max(0.0f, cj));
    const float l0 = o->logit[j][0], l1 = o->logit[j][1];
    out->margin[j - 1] = l0 - l1;
    out->choice[j - 1] = o->choice[j];
    out->n = j;
  }
  gpu_->ctl()->pos = keep;
  return true;
}

void Dflash2Drafter::truncate(uint32_t pos) {
  settle();
  if (pos >= committed_end_) return;
  committed_end_ = pos;
  gpu_->ctl()->pos = pos;
  disabled_ = pos >= kRopeLimit;
  if (pos == 0) gpu_->clear_recent();   // a new request: its tokens fill the recent ring again
}

void Dflash2Drafter::commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  if (n == 0) return;
  settle();   // rows kept back by commit_lazy() go in first: the ring is positional but the tap slots are about to be reused
  if (f.taps == 0 && f.taps_skipped) {   // rows older than the drafter's window (the ring is positional: a position more than 2,048 behind the end is never read): only the tokens
    if (p0 < committed_end_) committed_end_ = p0;
    disabled_ = p0 + n >= kRopeLimit;
    for (uint32_t t : tokens) gpu_->note_token(t);
    committed_end_ = p0 + n;
    gpu_->ctl()->pos = committed_end_;
    timing_.commits++;
    return;
  }
  if (f.taps == 0 && f.taps_prefill) {   // the batched prompt read's own tap arrays: batched inject (matrix-core products), 256 rows per plan
    commit_prefill(p0, tokens, f.taps_row0);
    return;
  }
  if (f.taps == 0) fail("Dflash2Drafter::commit: the verifier provides no tap features");
  if (f.taps != taps_addr_ || f.taps_stride != GpuCore::kTapSlotBytes) fail("Dflash2Drafter::commit: the tap ring is not the one the plans were recorded for");
  if (n > GpuCore::kFeatureSlots - 1) fail("Dflash2Drafter::commit: %u rows exceed the tap ring", n);
  const double t0 = now_s();
  Anatomy* an = Anatomy::get();
  AnatRound* ar = an && an->live() ? &an->cur() : nullptr;
  if (ar && Anatomy::shadow() && !disabled_ && p0 + n < kRopeLimit) {   // measuring: one row at a time, and after every row the forecast of the next anchor (the ring then holds exactly the positions before it)
    dfl::Ctl* c = gpu_->ctl();
    if (p0 < committed_end_) committed_end_ = p0;
    for (uint32_t i = 0; i < n; ++i) {
      gpu_->note_token(tokens[i]);
      c->inj_pos0[0] = p0 + i;
      c->inj_tap_row0[0] = i;
      AnatPhase ph;
      run(plans_->inject_recorders(1, 0), &ph);
      ar->inj.push_back(ph);
      c->pos = p0 + i + 1;
      if (i + 1 < n) {
        Anatomy::Anchor a;
        gpu_->note_token(tokens[i + 1]);
        if (shadow_propose(tokens[i + 1], p0 + i + 1, &a)) an->add_anchor(a);
      }
    }
    committed_end_ = p0 + n;
    gpu_->ctl()->pos = committed_end_;
    timing_.commits++;
    timing_.rows += n;
    return;
  }
  if (p0 < committed_end_) {   // a re-commit (cut back and read again): the new rows overwrite the cells of their positions
    committed_end_ = p0;
  }
  // a gap (positions never committed) leaves their ring cells stale: proposals get worse, the output cannot change
  disabled_ = p0 + n >= kRopeLimit;
  for (uint32_t t : tokens) gpu_->note_token(t);   // the GPU is idle here: the recent ring's head rows are written through the mapped memory
  if (ar) ar->h_note_commit = now_s();
  double gpu = 0;
  uint64_t passes = 0;
  if (!disabled_) gpu = inject_now(p0, n, ar, t0, &passes);
  committed_end_ = p0 + n;
  gpu_->ctl()->pos = committed_end_;
  timing_.commits++;
  timing_.rows += n;
  timing_.passes += passes;
  timing_.commit_gpu_us += gpu;
  timing_.commit_us += (now_s() - t0) * 1e6;
}

double Dflash2Drafter::inject_now(uint32_t p0, uint32_t n, AnatRound* ar, double t_prep, uint64_t* passes) {
  double gpu = 0;
  dfl::Ctl* c = gpu_->ctl();
  for (uint32_t r = 0; r < n; r += dfl::kMaxInject) {
    const uint32_t m = std::min<uint32_t>(dfl::kMaxInject, n - r);
    c->inj_pos0[0] = p0 + r;
    c->inj_tap_row0[0] = r;
    AnatPhase ph;
    gpu += run(plans_->inject_recorders(m, 0), ar ? &ph : nullptr);
    if (ar) {
      ph.h_prep = t_prep;
      ar->inj.push_back(ph);
    }
    if (plans_->options().profile == vk::ProfileMode::Stages) {
      for (const auto& g : plans_->inject(m, 0).ex->profile_groups()) prof_inject_[g.group] += g.total_us;
      ++prof_n_inject_;
    }
    if (passes) ++*passes;
  }
  return gpu;
}

// The host's share of a commit now, the card's share with the forecast that follows (one submit: the forecast's own barriers order its attention behind the cell writes of the inject).
void Dflash2Drafter::commit_lazy(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  if (!lazy_on() || n == 0 || n > dfl::kMaxInject || f.taps != taps_addr_ || f.taps_stride != GpuCore::kTapSlotBytes) {
    commit(p0, tokens, f);
    return;
  }
  settle();
  const double t0 = now_s();
  if (p0 < committed_end_) committed_end_ = p0;   // a re-commit: the new rows overwrite the cells of their positions
  disabled_ = p0 + n >= kRopeLimit;
  for (uint32_t t : tokens) gpu_->note_token(t);   // the GPU is idle here
  if (!disabled_) pend_ = Pending{true, p0, n};
  committed_end_ = p0 + n;
  gpu_->ctl()->pos = committed_end_;
  timing_.commits++;
  timing_.rows += n;
  timing_.commit_us += (now_s() - t0) * 1e6;
}

bool Dflash2Drafter::launch_forecast(uint32_t anchor, uint32_t pos) {
  if (disabled_ || pos != committed_end_) return false;
  gpu_->note_token(anchor);
  gpu_->set_anchor(static_cast<int32_t>(anchor), pos);
  std::vector<const vk::Recorder*> recs;
  if (pend_.on) {
    dfl::Ctl* c = gpu_->ctl();
    c->inj_pos0[0] = pend_.p0;
    c->inj_tap_row0[0] = 0;
    recs = plans_->inject_recorders(pend_.n, 0);
    timing_.passes++;
    pend_.on = false;
  }
  const std::vector<const vk::Recorder*> fc = plans_->forecast_recorders();
  recs.insert(recs.end(), fc.begin(), fc.end());
  sub_->submit(recs, 0);
  return true;
}

bool Dflash2Drafter::prelaunch(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams&) {
  if (k == 0 || !lazy_on() || fl_.on) return false;
  if (!launch_forecast(anchor, pos)) return false;
  fl_ = InFlight{true, true, anchor, pos, now_s()};
  return true;
}

void Dflash2Drafter::commit_async() {
  if (!lazy_on() || fl_.on || !pend_.on) return;
  dfl::Ctl* c = gpu_->ctl();
  c->inj_pos0[0] = pend_.p0;
  c->inj_tap_row0[0] = 0;
  sub_->submit(plans_->inject_recorders(pend_.n, 0), 0);
  timing_.passes++;
  pend_.on = false;
  fl_ = InFlight{true, false, 0, 0, now_s()};
}

void Dflash2Drafter::settle() {
  if (fl_.on) {
    sub_->wait_poll(0);
    fl_.on = false;
    return;
  }
  if (!pend_.on) return;
  const Pending p = pend_;
  pend_.on = false;
  uint64_t passes = 0;
  const double t0 = now_s();
  const double gpu = inject_now(p.p0, p.n, nullptr, t0, &passes);
  timing_.passes += passes;
  timing_.commit_gpu_us += gpu;
  timing_.commit_us += (now_s() - t0) * 1e6;
}

// Rows p0 .. p0 + n - 1 whose taps are rows row0 .. row0 + n - 1 of the prefill tap arrays: batches of batch_rows rows through the batched inject plan (the last batch is shifted
// back to end at the last row: rows injected twice get the same cells again; n >= batch_rows is the caller's rule, a shorter run goes through the tap ring).
void Dflash2Drafter::commit_prefill(uint32_t p0, std::span<const uint32_t> tokens, uint32_t row0) {
  const uint32_t n = static_cast<uint32_t>(tokens.size()), B = plans_->options().batch_rows;
  if (n < B) fail("Dflash2Drafter::commit_prefill: %u rows (a batch is %u)", n, B);
  settle();
  const double t0 = now_s();
  if (p0 < committed_end_) committed_end_ = p0;
  disabled_ = p0 + n >= kRopeLimit;
  for (uint32_t t : tokens) gpu_->note_token(t);
  double gpu = 0;
  uint64_t passes = 0;
  if (!disabled_) {
    dfl::Ctl* c = gpu_->ctl();
    for (uint32_t r = 0; r < n; r += B) {
      const uint32_t s = std::min(r, n - B);
      c->inj_pos0[0] = p0 + s;
      plans_->bind_batch(row0 + s);
      gpu += run(plans_->inject_batch().ex->recorders());
      ++passes;
    }
  }
  committed_end_ = p0 + n;
  gpu_->ctl()->pos = committed_end_;
  timing_.commits++;
  timing_.rows += n;
  timing_.passes += passes;
  timing_.commit_gpu_us += gpu;
  timing_.commit_us += (now_s() - t0) * 1e6;
  if (plans_->options().profile != vk::ProfileMode::Off && passes) {
    std::map<std::string, double> per;
    plans_->inject_batch().ex->profile_groups(&per);
    std::string line = strf("dflash2 batched inject, last batch of %u rows (profiled: stages drain the card):", plans_->options().batch_rows);
    for (const auto& kv : per) line += strf(" %s %.0f us;", kv.first.c_str(), kv.second);
    std::fprintf(stderr, "%s\n", line.c_str());
  }
}

Proposal Dflash2Drafter::propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams&) {
  Proposal out;
  if (k == 0 || disabled_ || pos != committed_end_) return out;
  const double t0 = now_s();
  Anatomy* an = Anatomy::get();
  AnatRound* ar = an && an->live() ? &an->cur() : nullptr;
  double gpu;
  if (fl_.on && fl_.forecast && fl_.anchor == anchor && fl_.pos == pos) {   // started by prelaunch(): only the wait is left
    const double tw = now_s();
    sub_->wait_poll(0);
    fl_.on = false;
    gpu = (now_s() - tw) * 1e6;
  } else {
    if (fl_.on) {   // a prelaunch for another anchor: let it finish, its result is not this one's
      sub_->wait_poll(0);
      fl_.on = false;
    }
    if (lazy_on()) {   // pending commit + forecast in one submit
      if (!launch_forecast(anchor, pos)) return out;
      const double tw = now_s();
      sub_->wait_poll(0);
      gpu = (now_s() - tw) * 1e6;
    } else {
      gpu_->note_token(anchor);
      gpu_->set_anchor(static_cast<int32_t>(anchor), pos);
      if (ar) {
        ar->h_prop0 = t0;
        ar->h_note = now_s();
      }
      gpu = run(plans_->forecast_recorders(), ar ? &ar->prop : nullptr);
    }
  }
  if (plans_->options().profile == vk::ProfileMode::Stages) {
    for (const auto& g : plans_->forecast().ex->profile_groups()) prof_forecast_[g.group] += g.total_us;
    ++prof_n_forecast_;
  }
  const volatile dfl::Out* o = gpu_->out();
  const uint32_t n = std::min<uint32_t>(k, dfl::kProposals);
  Anatomy::Anchor sh;
  sh.pos = pos;
  for (uint32_t j = 1; j <= n; ++j) {
    const int32_t t = o->token[j];
    if (t < 0 || static_cast<uint32_t>(t) >= gpu_->n_vocab) break;
    out.tokens.push_back(static_cast<uint32_t>(t));
    const float c = o->conf[j];   // volatile read
    out.confidence.push_back(std::min(1.0f, std::max(0.0f, c)));
    sh.tok[j - 1] = t;
    sh.conf[j - 1] = out.confidence.back();
    const float l0 = o->logit[j][0], l1 = o->logit[j][1];
    sh.margin[j - 1] = l0 - l1;
    sh.choice[j - 1] = o->choice[j];
    sh.n = j;
  }
  if (ar && Anatomy::shadow()) an->add_anchor(sh);   // measuring: the offer of the round itself is the table's entry of its anchor
  out.gpu_us = gpu;
  if (ar) {
    ar->h_prop1 = now_s();
    ar->c_prop1 = thread_cpu_s();
  }
  timing_.proposes++;
  timing_.propose_gpu_us += gpu;
  timing_.propose_us += (now_s() - t0) * 1e6;
  return out;
}

}  // namespace rue::engine
