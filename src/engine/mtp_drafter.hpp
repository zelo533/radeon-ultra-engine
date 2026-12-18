// Radeon Ultra Engine, engine: the MTP drafter behind the Drafter interface.
//
// Wraps the model's own draft block on the card (mtp_state.hpp / mtp_plan.hpp): MtpModel (weights + shortlist head + recent ring),
// MtpState (the block's own K/V/index cache), the catch-up passes (m = 1..8 rows) and the draft chains (depth 1..4, dense or with the indexer plan from some
// step on). It owns its own submitter, so it can run between two steps of the trunk without touching the core's pipelined state.
//
// Protocol:
//   commit(p0, tokens, f)   the block's cache must hold the exact cell of every committed position: cell q pairs token q with h = r_final of row q - 1. Row r of the
//                           call has its h in slot r - 1 of f.r_final; row 0 needs the h of the previous call's last row, which the drafter keeps in its own device
//                           buffer `h_keep` (copied from slot n - 1 at the end of every commit, in the same submit as the last pass). Cell p0 already exists when the
//                           previous propose() chain started at the anchor (its step 0 writes the exact cell of its own position): then row 0 is skipped. More
//                           than 8 rows = several passes (a prompt chunk of 32 rows = 4 passes). Every committed token is `observe`d into the shortlist ring.
//   propose(anchor, pos, k) one chain of depth d = min(k, max_depth) from the anchor at `pos` (h = h_keep). Records -> tokens, margins, confidences. The margin
//                           gate (0.5 / 1 / 2) cuts the offer after the first step whose margin is below its limit (the chain itself always runs its depth: the
//                           card has no early exit). The chain's speculative cells beyond `pos` are overwritten by the next catch-up.
//   truncate(pos)           the sequence was cut back: cells >= pos are dead (they are rewritten before they are read), h_keep is only still valid when nothing
//                           that was committed is dropped; otherwise the first row after the cut uses h = 0 (an approximate cell: one cell of the block's cache,
//                           which changes proposals at most, never the output).
//
// Sampling noise (option `noise`): the chain's head adds the keyed Gumbel noise g(seed, pos + 1, id) of the target's draw to its logits (see mtp_plan.cpp), so that a
// proposal follows the same draw as the verification row. Off by default.
#pragma once

#include <map>
#include <memory>
#include <utility>

#include "engine/gpu_core.hpp"
#include "engine/mtp_dump.hpp"
#include "engine/mtp_plan.hpp"
#include "engine/mtp_state.hpp"
#include "engine/round.hpp"
#include "vk/recorder.hpp"

namespace rue::engine {

struct MtpDrafterOptions {
  uint32_t max_depth = 4;               // longest chain (1..4)
  bool gate = true;                     // margin gate on the offer
  float gate_margin[4] = {0.5f, 1.0f, 2.0f, 2.0f};
  uint32_t ring_slots = 8192;
  bool noise = false;                   // add the target's keyed noise to the shortlist logits (temperature > 0)
  bool two_stage_head = true;
  bool verbose = true;
};

class MtpDrafter final : public Drafter {
 public:
  MtpDrafter(GpuCore& core, const MtpDrafterOptions& opts = {});
  ~MtpDrafter() override;

  std::string name() const override { return "mtp"; }
  uint32_t max_proposals() const override { return opts_.max_depth; }
  void commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) override;
  Proposal propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) override;
  void truncate(uint32_t pos) override;
  // Hand-over (round.hpp, RUE_HANDOVER bit 8): commit_lazy() runs every catch-up pass but the last now and keeps the last one (with the copy of h) back; the propose() that follows
  // submits it together with its chain. settle() submits what is kept back on its own.
  void commit_lazy(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) override;
  bool prelaunch(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) override;
  void commit_async() override;
  void settle() override;

  // Batched prompt read : GpuPrefill appends the block's cache write to every chunk (prefill_plan.hpp PrefillMtp). `prefill_begin(p0)` aligns the drafter with a read that
  // starts at p0 (as the first commit of the old path does) and returns the device address of the h of row p0 - 1 (h_keep, or zeros when it is not known); the chunks then
  // arrive as commit() calls with RowFeatures::mtp_done. `prefill_kit` = what GpuPrefill::attach_mtp needs.
  uint64_t prefill_begin(uint32_t p0);
  const MtpModel& model_ref() const { return *model_; }
  const MtpState& state_ref() const { return *state_; }
  uint64_t h_keep_address() const { return h_keep_; }
  void download_h_keep(float* dst) const { h_keep_alloc_.download(dst, 8192 * 4); }   // test hook (after the card finished)

  // Confidence the policy bins for a step with this margin (top-2 logit gap): 1 - exp(-margin / 2). Monotone; the policy calibrates it per bin.
  static float confidence_of(float margin);

  // Builds the dense objects that every request uses (catch-up 1..8, chains of depth 1..max_depth): the first use of a shader compiles it.
  void warm();

  // Measurements (microseconds, summed over the run; `reset_timing`).
  struct Timing {
    uint64_t commits = 0, rows = 0, passes = 0, proposes = 0, steps = 0;
    double commit_us = 0;           // wall of commit(): host row writes + passes + keep copy
    double commit_gpu_us = 0;       // of which waiting for the card
    double propose_us = 0;          // wall of propose()
    double propose_gpu_us = 0;
    double propose_bind_us = 0;     // host: re-recording the chain
  };
  const Timing& timing() const { return timing_; }
  void reset_timing() { timing_ = Timing{}; }
  uint32_t committed_end() const { return committed_end_; }
  MtpModel& model() { return *model_; }
  uint64_t device_bytes() const;

  // Test hooks.
  void set_gate(bool on) { opts_.gate = on; }
  void set_noise(bool on) { opts_.noise = on; }

 private:
  struct ChainKey {
    uint32_t depth, first_sparse;
    bool noise;
    bool operator<(const ChainKey& o) const { return std::tie(depth, first_sparse, noise) < std::tie(o.depth, o.first_sparse, o.noise); }
  };
  MtpChain& chain_for(uint32_t depth, uint32_t first_sparse, bool noise = false);
  MtpCatchup& catchup_for(uint32_t rows);
  void write_emb(uint32_t slot_offset_bytes, uint32_t token);
  void record_copy(vk::Recorder& rec, uint64_t src, uint64_t dst);
  double run(const std::vector<const vk::Recorder*>& recs);
  // Measuring only (RUE_MTP_DUMP, mtp_dump.hpp): commit() one row at a time with the dump chain after each, and the dump chain itself.
  void commit_dump(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f);
  bool dump_chain(uint32_t anchor, uint32_t pos, uint64_t h_addr);   // false when the position is beyond what it covers

  GpuCore& core_;
  MtpDrafterOptions opts_;
  std::unique_ptr<MtpModel> model_;
  std::unique_ptr<MtpState> state_;
  std::unique_ptr<StepSubmitter> sub_;
  std::unique_ptr<vk::HostBuffer> in_, res_, samp_;      // in_: [8 catch-up emb rows][anchor emb row][zero h row (32 KiB)]; res_: chain records
  std::unique_ptr<vk::Arena> keep_arena_;         // h_keep
  uint64_t h_keep_ = 0;
  vk::Allocation h_keep_alloc_;
  void align(uint32_t p0);
  void commit_impl(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f, bool keep_last);
  std::vector<const vk::Recorder*> held_;   // the last catch-up pass of the last commit_lazy() (recorders with their barriers, the h copy behind them), not submitted yet
  bool held_on_ = false;
  struct Chain { bool on = false; uint32_t anchor = 0, pos = 0, depth = 0; uint64_t noise_seed = 0; double t_submit = 0; } fl_;   // a chain submitted by prelaunch() and not waited for yet
  bool begin_chain(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling);
  bool async_on_ = false;                   // the held pass was submitted by commit_async() and is not waited for yet
  std::unique_ptr<vk::Recorder> keep_rec_;
  const vk::Pipeline* copy_pipe_ = nullptr;
  std::map<ChainKey, std::unique_ptr<MtpChain>> chains_;
  std::map<uint32_t, std::unique_ptr<MtpCatchup>> catchups_;
  uint32_t committed_end_ = 0;     // positions < committed_end_ were committed to the block (cells exact, up to the cut caveat)
  uint32_t exact_upto_ = 0;        // positions < exact_upto_ hold an exact cell (a chain's step 0 wrote the anchor's)
  bool h_exact_ = true;            // h_keep holds the true h of position committed_end_ - 1 (or committed_end_ == 0: zero is the true value)
  Timing timing_;
  MtpDump* dump_ = nullptr;
  std::unique_ptr<MtpChain> dump_chain_;    // depth 4, one command buffer per stage and one workspace slot per buffer (the head input is read back after every step)
  uint32_t last_dump_tok_[4] = {0, 0, 0, 0};
  float last_dump_margin_[4] = {0, 0, 0, 0};
};

}  // namespace rue::engine
