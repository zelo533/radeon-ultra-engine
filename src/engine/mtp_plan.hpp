// Radeon Ultra Engine, engine: the MTP drafter's plans. New file; decode_plan.cpp is not touched (the small helpers it keeps in an
// anonymous namespace are copied into mtp_plan.cpp: the push-constant mirrors, the pipeline-description helper and the mat-vec dispatch builders).
//
// Two plans over the model's own draft block (blk.40, docs/MODEL.md 5):
//
//  (a) the DRAFT CHAIN, depth d = 1..4, ONE command buffer (steps back to back, no host in between). Step j (position pos0 + j):
//        in        mtp_in        h_n = rms(h) * hnorm,  e_n = rms(emb) * enorm  ->  act32 of the four eh_proj inputs [e_n ; h_n[s]]
//                                step 0: h and the BF16 embedding row come from the buffers `h_in` / `emb_in` (addresses patched per round, see bind());
//                                step j > 0: h = the previous step's residual R (before the head mixer), the embedding is GATHERED on the card from the
//                                compact BF16 table of the shortlist at the slot the previous step's mtp_pick wrote: no host
//        eh        mv_k Q4_K, COLS 4 (one matrix, four columns) -> R0 = the four streams
//        attn      hc read (hc_norm, mv_k Q4_K down, mtp_hc_up) | mv_k Q4_K q,k,v ‖ mv_f BF16 indexer k (q) | attn_prep (norm, RoPE, K/V cells, pooled keys)
//                  | [idx_score, idx_select when the position is >= 2,051] | attn_part | attn_merge | mv_k Q4_K out | hc_write
//        ffn       hc read | router (mv_f F32) ‖ shared gate/up (mv_k Q4_K) | mtp_moe_gu ‖ decode_swiglu | mtp_moe_down ‖ shared down | decode_hc_write2
//        head      the block's head mixer (hc_norm, mv_k Q4_K down, mtp_hc_up with the 256-wide lo) -> head_exact (K_OUT 2) on the shortlist -> mtp_pick
//      Outputs: record j at `result + 32 * j` (8 words, written by mtp_pick, host visible): token id, margin (float, logit1 - logit2), logit1, shortlist slot,
//      id of the second best, logit2, 0, 0. The block's own K/V/index cache (MtpState) is written at positions pos0 .. pos0 + d - 1.
//  (b) the CATCH-UP over m committed rows (m = 1..8): the cache write of the block's attention only (K, V, raw index keys, pooled keys) for rows whose inputs are
//      (h of the row before, token) = in -> eh (COLS 4 m, in chunks of 8 columns) -> hc read -> mv_k Q4_K k, v ‖ mv_f indexer k -> attn_prep, as ONE pass over m
//      columns: 7 stages whatever m is, weights read once.
//
// Per round the host calls MtpChain::bind(pos0, h, emb) / MtpCatchup::bind(pos0, h, h_stride, emb, emb_stride): that sets the position and the input addresses in
// the push constants and RE-RECORDS the command buffer (the trunk kernels take the position as a push constant: PlanExecutor::set_u32 + rerecord; about
// 30 us of host time for a depth-3 chain, measured by rue-mtpparity). Everything else (weights, cache, workspace, result buffer) is static.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "engine/decode_plan.hpp"
#include "engine/mtp_state.hpp"
#include "engine/plan.hpp"
#include "vk/pipeline.hpp"

namespace rue::engine {

struct MtpChainConfig {
  uint32_t depth = 1;                 // draft steps in the chain (1..4)
  uint32_t first_sparse = 0xFFFFFFFFu;   // steps j >= first_sparse use the indexer plan (their position is >= 2,051); the caller builds the variant
                                      // that matches pos0 (MODEL.md 4.7: below 2,051 cells dense attention is identical to the selection)
  uint32_t shortlist_rows = 0;        // rows the head reads (0 = the model's rows() now); changes through MtpChain::bind
  bool two_stage_head = true;         // the head reads the 2-high-bit "pre" array of every row (head_pre, 32 candidates per workgroup of 1,024 rows) and
                                      // rescoring the candidates exactly (head_rescore); false: head_exact reads the full Q6_K rows (2.5x the bytes)
  bool taps = false;                  // reserved
  bool noise = false;                 // mtp_pick adds the keyed Gumbel noise of the target's draw to the candidates (records at MtpChain's samp_addr, 8 words per step: see mtp_pick.comp)
};

struct MtpPosRef {
  uint32_t stage = 0, disp = 0, off = 0, step = 0;   // the u32 at `off` of the push block holds pos0 + step
};
struct MtpAddrRef {
  uint32_t stage = 0, disp = 0, off = 0;
};

struct MtpChainPlan {
  StepPlan plan;
  MtpChainConfig cfg;
  std::vector<MtpPosRef> pos_refs;
  MtpAddrRef h_in, emb_in;                 // u64 fields of step 0's mtp_in
  struct HeadRef {                         // a dispatch of the shortlist head whose row count / list count / grid follow the number of shortlist rows now
    uint32_t stage = 0, disp = 0, off_rows = 0xFFFFFFFFu, off_nwg = 0;
    bool grid = false;
  };
  std::vector<HeadRef> head_refs;
  std::vector<uint32_t> step_stage;        // first stage of each step (plus one past the last)
  int stage_index(const std::string& name) const;
};

struct MtpChainExternals {
  uint64_t h_in = 0;       // f32 [8192]: the trunk residual of the row before the first draft token (R after block 39, before the final mixer)
  uint64_t emb_in = 0;     // BF16 [2048]: the embedding row of the first draft token
  uint64_t result = 0;     // host-visible, >= 32 * depth bytes
  uint64_t samp = 0;       // cfg.noise: host-visible sampling records, >= 32 * depth bytes
};

std::unique_ptr<MtpChainPlan> build_mtp_chain_plan(const MtpModel& model, const MtpState& state, const MtpChainConfig& cfg, const MtpChainExternals& ext);

// The record of one step as mtp_pick writes it.
struct MtpStepRecord {
  uint32_t token = 0;
  float margin = 0;       // logit1 - logit2 over the shortlist rows
  float logit = 0;
  uint32_t slot = 0;      // shortlist row of the proposal
  uint32_t token2 = 0;
  float logit2 = 0;
  uint32_t pad[2] = {0, 0};
};
static_assert(sizeof(MtpStepRecord) == 32, "step record");

// The catch-up pass: rows 0..m-1 at positions pos0 .. pos0 + m - 1. Inputs: h of row r (f32 [8192]) at h + r * h_stride bytes, the BF16 embedding row of the row's token
// at emb + r * emb_stride bytes.
struct MtpCatchupPlan {
  StepPlan plan;
  uint32_t rows = 1;
  std::vector<MtpPosRef> pos_refs;         // step = row
  MtpAddrRef in;                           // the mtp_in dispatch: h (u64 at off), emb (u64 at off + 8), strides at in.off + 56 / + 60 (see bind)
};
std::unique_ptr<MtpCatchupPlan> build_mtp_catchup_plan(const MtpModel& model, const MtpState& state, uint32_t rows, const MtpChainExternals& ext);

// ---- executors ---------------------------------------------------------------------------------------------------------------------------------------
// Own the workspace and the recorded command buffer. `parity` = one command buffer per stage and one workspace slot per name (tests: read taps, run stage ranges).
class MtpChain {
 public:
  MtpChain(vk::Context& ctx, vk::PipelineCache& pipes, const MtpModel& model, const MtpState& state, const MtpChainConfig& cfg, uint64_t result_addr,
           bool parity = false, vk::ProfileMode profile = vk::ProfileMode::Off, uint64_t samp_addr = 0);
  // Sets the position of step 0 and the input addresses, re-records (the cost of the host side of a round). `h` = trunk residual of the row before token pos0,
  // `emb` = BF16 embedding row of the token at pos0. The head's row count is re-read from the model (the recent ring may have grown).
  void bind(uint32_t pos0, uint64_t h_addr, uint64_t emb_addr);
  // The command buffers to submit: [leading barrier] + the chain + [trailing barrier]. A plan's last stage has no barrier behind it (the executor puts one between stages
  // only), and a command buffer starts without one: the two tiny barrier-only buffers make the chain safe to queue right behind the trunk window that produced its h and right
  // before whatever reads its cache or its result (a compute -> compute barrier in submission order covers later command buffers of the queue). ~1 us each.
  std::vector<const vk::Recorder*> recorders() const;
  PlanExecutor& exec() { return *exec_; }
  Workspace& ws() { return *ws_; }
  const MtpChainPlan& plan() const { return *plan_; }
  const MtpModel& model() const { return model_; }
  uint32_t depth() const { return plan_->cfg.depth; }
 private:
  const MtpModel& model_;
  std::unique_ptr<MtpChainPlan> plan_;
  std::unique_ptr<Workspace> ws_;
  std::unique_ptr<PlanExecutor> exec_;
  std::unique_ptr<vk::Recorder> lead_, tail_;
};

class MtpCatchup {
 public:
  MtpCatchup(vk::Context& ctx, vk::PipelineCache& pipes, const MtpModel& model, const MtpState& state, uint32_t rows, bool parity = false,
             vk::ProfileMode profile = vk::ProfileMode::Off);
  void bind(uint32_t pos0, uint64_t h_addr, uint32_t h_stride, uint64_t emb_addr, uint32_t emb_stride);
  std::vector<const vk::Recorder*> recorders() const;   // as MtpChain::recorders (leading and trailing barrier)
  PlanExecutor& exec() { return *exec_; }
  Workspace& ws() { return *ws_; }
  const MtpCatchupPlan& plan() const { return *plan_; }
  uint32_t rows() const { return plan_->rows; }
 private:
  std::unique_ptr<MtpCatchupPlan> plan_;
  std::unique_ptr<Workspace> ws_;
  std::unique_ptr<PlanExecutor> exec_;
  std::unique_ptr<vk::Recorder> lead_, tail_;
};

// Embedded shaders needed by the plans: kernels::kernel_shaders() (mtp_* are in it) and decode_shaders() (decode_swiglu, decode_hc_write2). The caller adds both to its PipelineCache.

}  // namespace rue::engine
