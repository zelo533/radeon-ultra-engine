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
  file_ = std::make_unique<gguf::File>(gguf::File::open(path));
  DrafterOptions o;
  o.shortlist = opts_.shortlist;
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

double Dflash2Drafter::run(const std::vector<const vk::Recorder*>& recs) {
  sub_->submit(recs, 0);
  const double t = now_s();
  sub_->wait_poll(0);
  return (now_s() - t) * 1e6;
}

void Dflash2Drafter::truncate(uint32_t pos) {
  if (pos >= committed_end_) return;
  committed_end_ = pos;
  gpu_->ctl()->pos = pos;
  disabled_ = pos >= kRopeLimit;
  if (pos == 0) gpu_->clear_recent();   // a new request: its tokens fill the recent ring again
}

void Dflash2Drafter::commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  const uint32_t n = static_cast<uint32_t>(tokens.size());
  if (n == 0) return;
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
  if (p0 < committed_end_) {   // a re-commit (cut back and read again): the new rows overwrite the cells of their positions
    committed_end_ = p0;
  }
  // a gap (positions never committed) leaves their ring cells stale: proposals get worse, the output cannot change
  disabled_ = p0 + n >= kRopeLimit;
  for (uint32_t t : tokens) gpu_->note_token(t);   // the GPU is idle here: the recent ring's head rows are written through the mapped memory
  double gpu = 0;
  uint64_t passes = 0;
  if (!disabled_) {
    dfl::Ctl* c = gpu_->ctl();
    for (uint32_t r = 0; r < n; r += dfl::kMaxInject) {
      const uint32_t m = std::min<uint32_t>(dfl::kMaxInject, n - r);
      c->inj_pos0[0] = p0 + r;
      c->inj_tap_row0[0] = r;
      gpu += run(plans_->inject_recorders(m, 0));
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
}

// Rows p0 .. p0 + n - 1 whose taps are rows row0 .. row0 + n - 1 of the prefill tap arrays: batches of batch_rows rows through the batched inject plan (the last batch is shifted
// back to end at the last row: rows injected twice get the same cells again; n >= batch_rows is the caller's rule, a shorter run goes through the tap ring).
void Dflash2Drafter::commit_prefill(uint32_t p0, std::span<const uint32_t> tokens, uint32_t row0) {
  const uint32_t n = static_cast<uint32_t>(tokens.size()), B = plans_->options().batch_rows;
  if (n < B) fail("Dflash2Drafter::commit_prefill: %u rows (a batch is %u)", n, B);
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
  gpu_->note_token(anchor);
  gpu_->set_anchor(static_cast<int32_t>(anchor), pos);
  const double gpu = run(plans_->forecast_recorders());
  const volatile dfl::Out* o = gpu_->out();
  const uint32_t n = std::min<uint32_t>(k, dfl::kProposals);
  for (uint32_t j = 1; j <= n; ++j) {
    const int32_t t = o->token[j];
    if (t < 0 || static_cast<uint32_t>(t) >= gpu_->n_vocab) break;
    out.tokens.push_back(static_cast<uint32_t>(t));
    const float c = o->conf[j];   // volatile read
    out.confidence.push_back(std::min(1.0f, std::max(0.0f, c)));
  }
  out.gpu_us = gpu;
  timing_.proposes++;
  timing_.propose_gpu_us += gpu;
  timing_.propose_us += (now_s() - t0) * 1e6;
  return out;
}

}  // namespace rue::engine
