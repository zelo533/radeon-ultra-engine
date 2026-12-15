// Radeon Ultra Engine, engine: the DFlash2 taps of a batched prompt read.
//
// The batched prompt path (GpuPrefill, PrefillOptions::taps) keeps the five tap arrays as five separate f32 [T][2048] buffers; the DFlash2 drafter reads its taps as slots of the tap ring
// of the sequence state ([slot][5][2048], the layout the window and the plain steps write). TapGather moves up to GpuCore::kFeatureSlots - 1 rows of the five arrays into ring slots
// 0 .. n - 1 (five win_copy dispatches, one submit): called from the chunk hook of the prompt read, in batches of 32 rows, right before the batch is committed to the drafter.
#pragma once

#include <memory>

#include "engine/gpu_core.hpp"
#include "engine/gpu_prefill.hpp"

namespace rue::engine {

class TapGather {
 public:
  TapGather(GpuCore& core, GpuPrefill& pf);
  ~TapGather();
  // Rows row0 .. row0 + n - 1 of the chunk that just finished (n <= 32) into slots 0 .. n - 1 of the tap ring; waits for the card.
  void copy(uint32_t row0, uint32_t n);
  static constexpr uint32_t kMaxRows = GpuCore::kFeatureSlots - 1;

 private:
  GpuCore& core_;
  GpuPrefill& pf_;
  std::unique_ptr<DecodePlan> dp_;
  std::unique_ptr<Workspace> ws_;
  std::unique_ptr<PlanExecutor> ex_;
  std::unique_ptr<StepSubmitter> sub_;
};

}  // namespace rue::engine
