// Radeon Ultra Engine, engine: the recorded plans of the DFlash2 drafter on the card.
//
// DrafterPlans builds, from a loaded DrafterGpu (dflash2_gpu.hpp), two kinds of StepPlans and records them with the engine's PlanExecutor:
//   inject(m, pass)   m = 1..8 committed rows: act32 of the tap rows -> fc (10240 -> 2048) -> norm -> K / V projections of the 5 layers -> RoPE, f16, ring write.
//                     Which rows: the control block (inj_tap_row0[pass], inj_pos0[pass]); up to 32 rows = 4 passes of 8, each pass its own recorded buffer.
//   forecast()        the block [anchor, mask x 7]: 5 layers (dynamic convolutions, q/k/v, attention over the ring + the block, FFN), final norm, head shortlist
//                     -> top 16 per row, selector scores, greedy walk -> the Out block (dfl::Out).
// Both read everything that changes from the control block (positions, tap rows, anchor), so the command buffers are recorded ONCE and replayed (no re-recording per round).
// Several executors can be submitted back to back in one vkQueueSubmit (inject_recorders() + forecast_recorders()).
//
// The helpers `pd`, `Mat`-table filling and the push mirrors of mv_k / mv_f are copies of the small ones in decode_plan.cpp (that file is not edited).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/dflash2_gpu.hpp"
#include "engine/plan.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"

namespace rue::engine {

struct DrafterPlanOptions {
  bool parity = false;          // one command buffer per stage, every workspace buffer has its own slot (tests: stages can be run singly, buffers read and written)
  bool fuse_norm = true;        // the norm of the next layer is part of the last stage of a layer (false: its own stage; parity runs use false for per-layer isolation)
  bool single_cb = true;        // production: the whole plan in one command buffer (ignored with parity)
  vk::ProfileMode profile = vk::ProfileMode::Off;
  uint64_t taps = 0;            // device address of the tap buffer [tap_rows][5][2048] f32
  uint32_t tap_rows = 0;
  uint32_t attn_nsub = 2;       // dfl_attn: sub-chunks of 32 ring slots per workgroup (1, 2 or 4): more workgroups or fewer partials
  // The BATCHED inject of the prompt read : the five tap arrays of the prefill workspace ([pf_tap_rows][2048] f32 each; 0 = none) are read in place and
  // batch_rows rows go through the matrix-core products (pf_mm) in ONE plan, instead of the 8-row passes of the tap ring.
  uint64_t pf_taps[5] = {0, 0, 0, 0, 0};
  uint32_t pf_tap_rows = 0;
  uint32_t batch_rows = 256;
};

class DrafterPlans {
 public:
  DrafterPlans(vk::Context& ctx, vk::PipelineCache& pipes, DrafterGpu& drafter, const DrafterPlanOptions& opts);
  ~DrafterPlans();
  DrafterPlans(const DrafterPlans&) = delete;
  DrafterPlans& operator=(const DrafterPlans&) = delete;

  struct Unit {
    std::unique_ptr<StepPlan> plan;
    std::unique_ptr<Workspace> ws;
    std::unique_ptr<PlanExecutor> ex;
  };
  // Built on first use.
  Unit& forecast();
  Unit& inject(uint32_t m, uint32_t pass = 0);
  // The batched inject of options().batch_rows rows (pf_taps set): rows row0 .. row0 + batch_rows - 1 of the prefill tap arrays go to the ring positions ctl.inj_pos0[0] + r.
  Unit& inject_batch();
  void bind_batch(uint32_t row0);   // the first tap row (re-records)

  std::vector<const vk::Recorder*> forecast_recorders() { return forecast().ex->recorders(); }
  std::vector<const vk::Recorder*> inject_recorders(uint32_t m, uint32_t pass = 0) { return inject(m, pass).ex->recorders(); }

  // Workspace bytes of the recorded plans built so far (device).
  uint64_t workspace_bytes() const;
  // Stage / dispatch counts of the forecast plan and of inject(m).
  struct Counts { size_t stages = 0, dispatches = 0, barriers = 0; };
  Counts counts(const Unit& u) const;
  DrafterGpu& drafter() { return d_; }
  const DrafterPlanOptions& options() const { return o_; }

 private:
  std::unique_ptr<StepPlan> build_forecast();
  std::unique_ptr<StepPlan> build_inject(uint32_t m, uint32_t pass);
  std::unique_ptr<StepPlan> build_inject_batch();
  Unit finish(std::unique_ptr<StepPlan> p);
  vk::Context& ctx_;
  vk::PipelineCache& pipes_;
  DrafterGpu& d_;
  DrafterPlanOptions o_;
  std::unique_ptr<Unit> fc_, batch_;
  std::unique_ptr<vk::Arena> raw_;      // the batched inject's raw K / V projections (external buffers: ten matrix products write them in ONE stage)
  uint64_t raw_k_ = 0, raw_v_ = 0;
  std::map<uint32_t, std::unique_ptr<Unit>> inj_;
};

}  // namespace rue::engine
