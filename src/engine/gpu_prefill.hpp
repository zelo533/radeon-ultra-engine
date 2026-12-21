// Radeon Ultra Engine, engine: batched prompt reading on the GPU (GpuPrefill).
//
// Owned by GpuCore (GpuCore::prefill()), used by Session::set_prompt (gpu_engine.cpp) and by the tools (rue-prefillparity). One object holds the
// workspace laid out once for the biggest chunk, two host staging areas for the rows of the NEXT chunk (BF16 embedding rows, 16 n-gram rows per
// token), and the chunk loop:
//
//     host:  fill(chunk k+1)  ||  build plan(k+1)  ||  [wait]            host threads gather while the GPU runs chunk k
//     gpu:   chunk k          (one submit of ~45 command buffers: start + one per block)
//
// feed() continues the live sequence: tokens [from, to) are read at positions from .. to-1 (SeqState::pos == from on entry), the recurrent states,
// conv rings, K / V cells, index-key ring, pooled keys and the n-gram ring are left exactly as the plain decode steps would leave them (up to float
// summation order), so a decode step at position `to` continues. The head is not run (the caller's decode step for the last prompt token has it).
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "engine/plan.hpp"
#include "engine/prefill_plan.hpp"
#include "vk/memory.hpp"

namespace rue::engine {

class GpuCore;

// poison_pattern value: instead of one constant, every 16 KiB slice of the workspace and every staging row gets another pseudo-random 32-bit word (all bit patterns: NaN, inf, huge, denormal, any integer)
constexpr uint32_t kPoisonRandom = 0x57a1e0f1u;

struct PrefillOptions {
  uint32_t chunk = 4096;          // tokens per chunk (multiple of 16); env RUE_PREFILL_CHUNK (4,096 measured 4 % faster than 2,048 at 8K and 37K)
  bool mtp = false;               // lay the workspace out for the draft block's catch-up stages (attach_mtp); GpuCoreOptions::prefill_mtp, env RUE_PREFILL_MTP=off turns it off
  bool taps = false;              // keep the drafters' arrays (see PrefillPlan::tap_names); env RUE_PREFILL_TAPS=1
  unsigned host_threads = 4;      // gather threads
  uint32_t min_tokens = 16;       // Session::set_prompt reads fewer tokens than this with decode steps (env RUE_PREFILL_MIN); measured: 16 tokens 45 ms batched vs 61 ms in decode steps, 32: 50 vs 122
  bool enabled = true;            // env RUE_PREFILL=off disables the batched path
  bool profile = false;           // per-stage timestamps (drains the GPU between stages; env RUE_PREFILL_PROFILE=1 prints the table per feed)
  bool verbose = true;
  bool poison = false;            // test mode: before every chunk the whole workspace and the staging rows behind the chunk's T rows are filled with `poison_pattern`; env RUE_PREFILL_POISON=0xPATTERN
  uint32_t poison_pattern = 0x7fc07fc0u;   // a quiet NaN as f32, f16 pair and bf16 pair, and out of range as an index (2.1e9)
  bool stage_cbs = false;         // test mode: the production (aliased) workspace, but one command buffer per stage, so that stage_hook sees the state after every single stage (rue-pfpoison --lifetime)
  bool parity = false;            // test mode: one command buffer per stage and a workspace without aliasing (stage_hook, any buffer readable / writable between stages)
  // Contexts above 65,536 cells: the chunk is `chunk` or 2,048 (never smaller: the kernels pick other variants below 2,048 rows, which gives other floats), the first of (chunk, DFlash2), (2,048, DFlash2), (chunk, no
  // DFlash2), (2,048, no DFlash2) whose workspace still leaves room for what the engine will allocate after it (`reserve_after`: the drafters, the checkpoint) within the device-memory budget (minus
  // RUE_VRAM_RESERVE_MIB). With the last two the read is laid out without the DFlash2 tap arrays and dflash2_dropped() says so. Off (the chunk is `chunk`) when RUE_PREFILL_CHUNK is set. A context of at most
  // 65,536 cells never changes the chunk.
  bool auto_chunk = false;
  uint64_t reserve_after = 0, reserve_dflash2 = 0;
};

struct PrefillStats {
  uint32_t chunks = 0, tokens = 0;
  double total_s = 0, gpu_s = 0, host_wait_s = 0, build_s = 0;      // total wall time; sum of the waits on the GPU; time blocked on the gather threads; plan + record time
  struct Group { std::string name; uint32_t count = 0; double us = 0; };
  std::vector<Group> groups;                                        // profile mode: per stage group, summed over the chunks of the call
};

class GpuPrefill {
 public:
  GpuPrefill(GpuCore& core, const PrefillOptions& opts);
  ~GpuPrefill();
  GpuPrefill(const GpuPrefill&) = delete;
  GpuPrefill& operator=(const GpuPrefill&) = delete;

  const PrefillOptions& options() const { return opts_; }
  // Poison test mode: a correct read leaves the same sequence state whatever the workspace held before the chunk, so
  // every chunk starts with the whole workspace (every scratch buffer of the plan, aliased or not) and the staging rows behind the chunk's rows overwritten with a pattern.
  // A kernel that reads memory that neither it nor an earlier stage of the same chunk wrote then shows up as a difference between two patterns (or as NaN).
  void set_poison(bool on, uint32_t pattern = 0x7fc07fc0u) { opts_.poison = on; opts_.poison_pattern = pattern; }
  // The plan being executed (valid inside block_hook / stage_hook / chunk_hook, null outside feed()).
  const PrefillPlan* running_plan() const { return running_plan_; }
  uint32_t capacity() const { return cap_; }
  uint64_t workspace_bytes() const;
  bool dflash2_dropped() const { return d2_dropped_; }   // auto_chunk: the DFlash2 drafter does not fit beside the smallest workspace: the engine must not attach it (and the tap arrays are not kept)

  // Reads tokens[from, to) into the live sequence. Preconditions: seq.pos == from, seq.tokens == tokens[0, from), to <= kv capacity. `progress(done, total)` is
  // called before every chunk with the position reached (false = stop after the chunks already finished). Returns the position reached (== to when not cancelled).
  uint32_t feed(std::span<const int32_t> tokens, uint32_t from, uint32_t to, const std::function<bool(int, int)>& progress = {});

  // Test hook: when set, feed() runs every chunk one block at a time (unit "start" = -1, then blocks 0..39), waits, and calls the hook with the workspace
  // (R after block 0 is the buffer "R", after later blocks "R2": [T][4][2048] f32). Slower; for rue-prefillparity only.
  std::function<void(uint32_t pos0, uint32_t T, int block, Workspace& ws)> block_hook;

  // Parity mode only: called after every stage (stage name as in the plan: "L12.ffn.router"); the workspace has one slot per buffer name.
  std::function<void(uint32_t pos0, uint32_t T, const std::string& stage, Workspace& ws)> stage_hook;

  // Integration: called after every chunk of feed() has finished on the card (and before the next chunk is submitted) with the position of its first
  // row and its row count T. In the hook, final_residual_address() holds the residual streams after the last block of the T rows of THIS chunk, f32 [T][4][2048] (the
  // `h` of the MTP block, RowFeatures::r_final with a stride of kFinalResidualRowBytes); the next chunk overwrites it. Costs nothing when unset.
  std::function<void(uint32_t pos0, uint32_t T)> chunk_hook;
  static constexpr uint32_t kFinalResidualRowBytes = 4 * 2048 * 4;
  uint64_t final_residual_address() const { return ws_->address("R2"); }

  // Integration (drafting with DFlash2): with opts.taps the five tap arrays (x of the attention hyper-connection read of blocks 20, 24, 28, 32, 36, f32 [T][2048] each) are
  // workspace buffers of their own; in chunk_hook they hold the rows of the chunk that just finished (the next chunk overwrites them). tap_address(j), j = 0..4.
  bool has_taps() const { return opts_.taps; }
  uint64_t tap_address(uint32_t j) const;
  static constexpr uint32_t kTapRowBytes = 2048 * 4;

  // Integration : the draft block's own attention cache written by stages appended to every chunk (prefill_plan.hpp PrefillMtp), instead of 8-row passes of the drafter
  // after the chunk. attach_mtp(model, state, h_keep) once the drafter exists (h_keep: f32 [8192] device buffer the plans keep the last row of the chunk in); mtp_next_h(addr) before
  // a feed(): the device address of the h of the row before `from` (h_keep when exact, zeros otherwise). Without an attached drafter (or with opts.mtp off) no stage is added.
  void attach_mtp(const MtpModel* model, const MtpState* state, uint64_t h_keep);
  void detach_mtp() { mtp_.model = nullptr; }
  bool mtp_attached() const { return opts_.mtp && mtp_.model != nullptr; }
  void mtp_next_h(uint64_t addr) { mtp_h_first_ = addr; }

  const PrefillStats& stats() const { return stats_; }
  // Buffers kept for the drafters after the last chunk of a feed (empty unless opts.taps): name -> device address and bytes (layout [T][2048] f32 each; "R" = [T][4][2048]).
  struct Tap { std::string name; uint64_t address = 0, bytes = 0; uint32_t rows = 0; };
  std::vector<Tap> taps() const;
  // Test access: the workspace (read buffers by name after feed: valid until the next feed) and the plan of the last chunk.
  Workspace& workspace() { return *ws_; }
  const PrefillPlan* last_plan() const { return last_plan_.get(); }

 private:
  bool d2_dropped_ = false;
  struct Prepared;
  std::unique_ptr<Prepared> prepare(const std::vector<uint32_t>& all, uint32_t pos0, uint32_t T, uint32_t slot);
  void fill_rows(const std::vector<uint32_t>& all, uint32_t pos0, uint32_t T, uint32_t slot) const;

  GpuCore& core_;
  PrefillOptions opts_;
  PrefillConfig pcfg_;
  uint32_t cap_ = 0;
  std::unique_ptr<Workspace> ws_;
  std::unique_ptr<vk::HostBuffer> emb_[2], ple_[2];
  PrefillStats stats_;
  PrefillMtp mtp_;
  uint64_t mtp_h_first_ = 0;
  uint32_t mtp_first_pos_ = 0;
  std::unique_ptr<PrefillPlan> last_plan_;
  const PrefillPlan* running_plan_ = nullptr;
  uint32_t poison_seq_ = 0;
  uint32_t last_T_ = 0;
};

}  // namespace rue::engine
