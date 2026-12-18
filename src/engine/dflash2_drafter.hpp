// Radeon Ultra Engine, engine: the DFlash2 block drafter behind the Drafter interface.
//
// Wraps DrafterGpu / DrafterPlans (dflash2_gpu.hpp, dflash2_plan.hpp, README-dflash2-gpu.md): the five-layer block drafter that reads five taps of the target's committed rows and
// proposes the next seven tokens in ONE pass (inject of the committed rows + forecast = 0.81 ms of card time). It owns its own submitter, like MtpDrafter, so it can run between
// two verification windows.
//
// Protocol:
//   commit(p0, tokens, f)   the rows p0 .. p0 + n - 1 are part of the sequence; their tap rows are slots 0 .. n - 1 of f.taps (the tap ring of the sequence state: the window writes column c to
//                           slot c, the plain steps write the slot the engine set). The drafter INJECTS them now (passes of up to 8 rows, one submit and fence each; the ring slots are
//                           overwritten by the next verify, so nothing can be deferred) into its K / V ring (the newest 2,048 positions) and notes the tokens for the head's recent-token ring.
//                           Prompt rows come in through the same call (chunks of 32). A prompt longer than 2,048 tokens needs only its last 2,048 rows' taps: the batched prompt path
//                           (not in this tree) may skip the taps of every earlier row and call commit() only for the tail (the ring is positional, positions < n - 2,048 are never read),
//                           but must note_tokens() of the whole prompt.
//   propose(anchor, pos, k) the forecast from the anchor: the block [anchor, 7 x mask] gives 7 proposals with the confidence of each (max softmax of the selector walk, calibrated by the
//                           policy per confidence bin). k <= 7 proposals are returned; the card always computes all 7 (a cut saves verification rows, not the forecast).
//   truncate(pos)           the sequence was cut back to `pos` positions: rows >= pos are dead (the ring is positional and never read at or beyond ctl.pos; cells of positions < pos that the
//                           cut-off tail had overwritten (a tail longer than 2,048 rows) hold other positions' keys until they are committed again: proposals only, never the output).
//
// Proposals are provisional: nothing here can change what the verifier returns (round.hpp THE RULE). Greedy proposals only (the walk has no keyed noise): at temperature > 0 the draft is a deterministic guess
// of a random draw.
#pragma once

#include <map>
#include <memory>
#include <string>

#include "engine/dflash2_gpu.hpp"
#include "engine/dflash2_plan.hpp"
#include "engine/gpu_core.hpp"
#include "engine/anatomy.hpp"
#include "engine/round.hpp"

namespace rue::engine {

struct Dflash2DrafterOptions {
  std::string file;                  // the drafter GGUF (Q8_0); empty = dflash2_default_file()
  uint32_t shortlist = 32768;        // rows of the head shortlist (DrafterOptions::shortlist)
  uint32_t recent_rows = 4096;       // recent-token ring rows
  bool selector_in_vram = true;
  bool verbose = true;
};

// The drafter file of this machine: $RUE_DRAFTER when it names a file, else $RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf when that exists; "" when there is none.
std::string dflash2_default_file();

class Dflash2Drafter final : public Drafter {
 public:
  Dflash2Drafter(GpuCore& core, const Dflash2DrafterOptions& opts = {});
  ~Dflash2Drafter() override;

  std::string name() const override { return "dflash2"; }
  uint32_t max_proposals() const override { return dfl::kProposals; }
  void commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) override;
  Proposal propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) override;
  void truncate(uint32_t pos) override;
  // Hand-over (round.hpp): commit_lazy() notes the rows and keeps their inject back; the propose() that follows submits inject + forecast as ONE submit (the forecast's first stages
  // do not touch the ring, its barriers order the rest behind the inject's cell writes). prelaunch() submits that merged work without waiting. settle() finishes whatever is pending.
  void commit_lazy(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) override;
  bool prelaunch(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) override;
  void commit_async() override;
  void settle() override;

  // Builds the plans every request uses (forecast, inject of 1..8 rows): the first use of a shader compiles it.
  void warm();
  // True when the batched inject exists (the prefill keeps tap arrays): `batch_rows()` is the least number of rows a commit with RowFeatures::taps_prefill needs.
  bool has_batched_inject() const { return plans_->options().pf_taps[0] != 0; }
  uint32_t batch_rows() const { return plans_->options().batch_rows; }

  struct Timing {
    uint64_t commits = 0, rows = 0, passes = 0, proposes = 0;
    double commit_us = 0, commit_gpu_us = 0;     // wall of commit() / of it waiting for the card
    double propose_us = 0, propose_gpu_us = 0;
  };
  const Timing& timing() const { return timing_; }
  void reset_timing() { timing_ = Timing{}; }
  uint32_t committed_end() const { return committed_end_; }
  DrafterGpu& drafter() { return *gpu_; }
  uint64_t device_bytes() const;
  // Measuring only (RUE_ANATOMY_SHADOW): the forecast from `anchor` at position `pos` although later positions are already injected (the ring is never read at or beyond the position
  // given): the proposals the engine would have had at this anchor. The control block is restored. false when the drafter is disabled.
  bool shadow_propose(uint32_t anchor, uint32_t pos, Anatomy::Anchor* out);
  // Measuring only (RUE_D2_PROFILE=1: stage timestamps): per stage group, the sum over all forecasts / injects since the last call, and their number.
  std::string profile_report(bool reset = true);

 private:
  double run(const std::vector<const vk::Recorder*>& recs, AnatPhase* ph = nullptr);
  void commit_prefill(uint32_t p0, std::span<const uint32_t> tokens, uint32_t row0);
  // The inject passes of rows p0 .. p0 + n - 1 (tap slots 0 .. n - 1), each its own submit; returns the card time waited.
  double inject_now(uint32_t p0, uint32_t n, AnatRound* ar, double t_prep, uint64_t* passes);
  // Notes the anchor and starts the merged inject (when one is pending) + forecast submit; false when the forecast cannot run.
  bool launch_forecast(uint32_t anchor, uint32_t pos);

  GpuCore& core_;
  Dflash2DrafterOptions opts_;
  std::unique_ptr<gguf::File> file_;
  std::unique_ptr<DrafterGpu> gpu_;
  std::unique_ptr<DrafterPlans> plans_;
  std::unique_ptr<StepSubmitter> sub_;
  uint64_t taps_addr_ = 0;
  uint32_t committed_end_ = 0;     // positions < committed_end_ are in the ring
  bool disabled_ = false;          // positions the drafter's RoPE reduction cannot serve (>= 131,072): no proposals
  // Hand-over state: rows committed but not yet injected (their taps are slots 0 .. n - 1 of the tap ring), and a merged submit that is running.
  bool lazy_cap_ = false;                // no anatomy recorder and no stage profile: the merged submit has nothing to record around
  bool lazy_on() const { return lazy_cap_ && (handover_flags() & kHandoverMerge) != 0; }   // RUE_HANDOVER bit 1
  struct Pending { bool on = false; uint32_t p0 = 0, n = 0; } pend_;
  struct InFlight { bool on = false, forecast = false; uint32_t anchor = 0, pos = 0; double t_submit = 0; } fl_;   // forecast: the submit holds a forecast (else only the inject)
  Timing timing_;
  std::map<std::string, double> prof_forecast_, prof_inject_;   // measuring (RUE_D2_PROFILE): sums of the stage-group times
  uint64_t prof_n_forecast_ = 0, prof_n_inject_ = 0;
};

}  // namespace rue::engine
