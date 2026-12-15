#include "engine/prefill_taps.hpp"

#include <cstring>

#include "common/common.hpp"

namespace rue::engine {

namespace {
struct PcWinCopy { uint64_t src, dst; uint32_t n, src_cs, dst_cs, pad; };   // mirrors win_copy.comp
}

TapGather::TapGather(GpuCore& core, GpuPrefill& pf) : core_(core), pf_(pf) {
  if (!pf.has_taps()) fail("TapGather: the prefill workspace keeps no tap arrays (GpuCoreOptions::prefill_taps)");
  dp_ = std::make_unique<DecodePlan>();
  StepPlan& p = dp_->plan;
  p.declare_external("ring", core.tap_address(0), uint64_t(GpuCore::kFeatureSlots) * GpuCore::kTapSlotBytes);
  for (uint32_t j = 0; j < 5; ++j) {
    const std::string name = strf("tap%u", j);
    p.declare_external(name, pf.tap_address(j), uint64_t(pf.capacity()) * GpuPrefill::kTapRowBytes);
    PlanStage& st = p.add_stage(strf("tap_gather.%u", j), "tap_gather", "tap_gather");   // one writer of the ring per stage
    vk::PipelineDesc pd;
    pd.shader = "win_copy";
    pd.subgroup = 32;
    PlanDispatch& d = p.add(st, "win_copy", pd, (2048 + 255) / 256, 1, 1);
    d.size(sizeof(PcWinCopy));
    PcWinCopy pc{};
    pc.n = 2048;
    pc.src_cs = GpuPrefill::kTapRowBytes;
    pc.dst_cs = GpuCore::kTapSlotBytes;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcWinCopy, src), name).addr(offsetof(PcWinCopy, dst), "ring", uint64_t(j) * GpuPrefill::kTapRowBytes);
    d.rd(name).wr("ring");
  }
  auto bad = p.validate();
  if (!bad.empty()) fail("tap gather plan is invalid: %s", bad[0].c_str());
  ws_ = std::make_unique<Workspace>(core.ctx(), p, false);
  ex_ = std::make_unique<PlanExecutor>(core.ctx(), core.pipelines(), p, *ws_, ExecOptions{});
  sub_ = std::make_unique<StepSubmitter>(core.ctx(), 1);
}

TapGather::~TapGather() {
  try {
    if (sub_) sub_->wait_block(0, 5.0);
  } catch (...) {
  }
}

void TapGather::copy(uint32_t row0, uint32_t n) {
  if (n == 0 || n > kMaxRows) fail("TapGather::copy: %u rows (1 .. %u)", n, kMaxRows);
  for (uint32_t j = 0; j < 5; ++j) {
    ex_->set_u64(j, 0, offsetof(PcWinCopy, src), pf_.tap_address(j) + uint64_t(row0) * GpuPrefill::kTapRowBytes);
    ex_->set_grid(j, 0, (2048 + 255) / 256, n);
  }
  ex_->rerecord();
  sub_->submit(ex_->recorders(), 0);
  sub_->wait_poll(0);
}

}  // namespace rue::engine
