// Radeon Ultra Engine, engine: StepPlan, stage validator, workspace allocator, executor.
//
// docs/DESIGN.md 1.1 and 8.4. A StepPlan is a list of STAGES; a stage is a set of dispatches with no barrier between them
// (they may overlap on the GPU). Between stages the executor records the narrow compute barrier. Each dispatch names its
// kernel (shader + variant = a vk::PipelineDesc), carries its push-constant payload and declares the buffers it reads and
// writes BY NAME. Names are opaque strings (the tap names of docs/TAPS.md follow later: "L12.gdn.qkv_conv" ...).
//
// Device addresses are not known when a plan is written (workspace buffers are placed after the plan exists, and aliased by
// lifetime in production), so a payload carries PATCHES: "write the 64-bit address of buffer X (+ byte offset) at push byte
// offset N". The executor fills them when it records. Buffers are
//   * external: weights, state, step buffer, result buffer (fixed addresses given to the executor; readable from stage 0),
//   * workspace: intermediates allocated from the Workspace by name; in production buffers whose lifetimes (first write ..
//     last access, in stages) do not overlap share memory; in PARITY mode each name has its own slot, any tap can be read back
//     after a stage and any tap can be overwritten between stages (injection of reference values).
#pragma once

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "vk/memory.hpp"
#include "vk/pipeline.hpp"
#include "vk/recorder.hpp"

namespace rue::engine {

struct PushPatch {
  uint32_t offset = 0;        // byte offset of a u64 inside the payload
  std::string buffer;         // buffer name
  uint64_t byte_offset = 0;   // added to the buffer's address
};

struct PlanDispatch {
  std::string kernel;                 // label shown in profiles (default: the shader name)
  vk::PipelineDesc pipe;              // shader + specialisation constants + subgroup size
  std::vector<uint8_t> push;          // payload (multiple of 4 bytes, <= 256)
  std::vector<PushPatch> patches;
  uint32_t gx = 1, gy = 1, gz = 1;
  std::vector<std::string> reads, writes;

  // Convenience builders. All return *this.
  PlanDispatch& addr(uint32_t push_offset, const std::string& buffer, uint64_t byte_offset = 0) {
    patches.push_back({push_offset, buffer, byte_offset});
    return *this;
  }
  PlanDispatch& u32(uint32_t push_offset, uint32_t v);
  PlanDispatch& f32(uint32_t push_offset, float v);
  PlanDispatch& size(uint32_t bytes) {
    if (push.size() < bytes) push.resize(bytes, 0);
    return *this;
  }
  PlanDispatch& rd(std::string n) { reads.push_back(std::move(n)); return *this; }
  PlanDispatch& wr(std::string n) { writes.push_back(std::move(n)); return *this; }
  std::string variant() const;        // "wg=128,lpr=32 w32"
};

struct PlanStage {
  std::string name;                   // unique, e.g. "L12.hc_down"
  std::string group;                  // profile aggregation key, e.g. "hc_down"
  std::string unit;                   // command-buffer unit (one command buffer per unit in production), e.g. "L12"
  std::vector<PlanDispatch> dispatches;
};

struct BufferDecl {
  std::string name;
  uint64_t bytes = 0;
  bool external = false;
  uint64_t address = 0;               // external only (the executor may override per slot, see ExecBindings)
};

class StepPlan {
 public:
  // Declares a workspace buffer (allocated by the Workspace).
  void declare(const std::string& name, uint64_t bytes);
  // Declares an external buffer: it exists before the step (weights, state, step buffer slot, result), no producer needed.
  void declare_external(const std::string& name, uint64_t address, uint64_t bytes);
  PlanStage& add_stage(const std::string& name, const std::string& group, const std::string& unit);
  PlanDispatch& add(PlanStage& s, const std::string& kernel, const vk::PipelineDesc& pipe, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);

  const std::vector<PlanStage>& stages() const { return stages_; }
  std::vector<PlanStage>& stages() { return stages_; }
  const std::map<std::string, BufferDecl>& buffers() const { return buffers_; }
  size_t dispatch_count() const;

  // The stage validator of DESIGN 1.1. Returns one message per violation (empty = valid):
  //   * a dispatch uses a buffer that was never declared;
  //   * one buffer written by two dispatches of the same stage;
  //   * one buffer written by one dispatch and read by ANOTHER dispatch of the same stage;
  //   * a workspace buffer read without a producer in an earlier stage (same-stage producer is the case above);
  //   * duplicate stage names; patches that do not fit the payload.
  std::vector<std::string> validate() const;

  // Lifetime of each workspace buffer in stage indices: [first access, last access].
  struct Life { uint32_t first = UINT32_MAX, last = 0; };
  std::map<std::string, Life> lifetimes() const;

 private:
  std::vector<PlanStage> stages_;
  std::map<std::string, BufferDecl> buffers_;
};

// ---- workspace ----------------------------------------------------------------------------------------------------------
struct WorkspaceLayout {
  std::map<std::string, std::pair<uint64_t, uint64_t>> where;   // name -> (offset, bytes)
  uint64_t total = 0;                                           // arena bytes needed
  uint64_t sum = 0;                                             // bytes without any aliasing
  uint64_t peak = 0;                                            // the most bytes alive at one stage (the lower bound of `total` for any layout)
};
// Pure function (no device): parity = one slot per name; else buffers with disjoint lifetimes share memory.
WorkspaceLayout layout_workspace(const StepPlan& plan, bool parity);

class Workspace {
 public:
  // parity = false: buffers with disjoint lifetimes share memory (first fit by decreasing size).
  // parity = true : one slot per buffer name, no aliasing.
  Workspace(vk::Context& ctx, const StepPlan& plan, bool parity);
  // The plan's buffers are laid out in `shared`, an arena that other workspaces use too (plans that never run at the same time: a plan reads only what it or an earlier stage
  // wrote, so its results do not depend on what a plan before it left there). The arena must hold layout_workspace(plan).total bytes.
  Workspace(vk::Context& ctx, const StepPlan& plan, bool parity, std::shared_ptr<vk::Arena> shared);
  uint64_t address(const std::string& name) const;
  uint64_t offset(const std::string& name) const;
  uint64_t reserved(const std::string& name) const;   // the bytes the layout set aside for the buffer
  uint64_t bytes() const { return arena_->capacity(); }
  uint64_t sum_of_buffers() const { return sum_; }     // what it would take without aliasing
  bool parity() const { return parity_; }
  // Tap access (parity mode; also works in production mode for buffers whose memory has not been reused yet).
  std::vector<uint8_t> read(const std::string& name) const;
  void write(const std::string& name, const void* data, size_t bytes) const;
  vk::Arena& arena() { return *arena_; }

 private:
  bool parity_;
  std::shared_ptr<vk::Arena> arena_;
  std::map<std::string, std::pair<uint64_t, uint64_t>> where_;   // name -> (offset, bytes)
  uint64_t sum_ = 0;
};

// ---- executor -----------------------------------------------------------------------------------------------------------
struct ExecOptions {
  bool parity = false;                              // one command buffer per stage (run ranges, inspect taps)
  vk::ProfileMode profile = vk::ProfileMode::Off;   // Off | Frame (2 timestamps per command buffer) | Stages (a timestamp per stage)
  uint32_t max_stages_per_cb = 0;                   // 0 = one command buffer per unit
  bool single_cb = false;                           // the whole plan in ONE command buffer (ignores units; not with parity)
};
// Poison test mode, process-wide: while it is on, the first command buffer of every plan RECORDED from then on starts with a fill of the plan's whole workspace arena with `pattern`
// (a transfer inside the queue: it works with look-ahead and chained submits). Executors that profile (ExecOptions::profile other than Off) do not get the fill.
// A plan reads only what it or an earlier stage wrote, so its results must not depend on the pattern; the one exception is the draft block's catch-up plan (mtp_plan.cpp), whose
// query-projection buffer is never written: its query heads are computed from whatever is there and the result is discarded.
// Decode steps and windows re-record every token, so a change takes effect with the next step; a plan recorded once keeps what it was recorded with.
// The switch starts from the environment variable RUE_PLAN_POISON=0xPATTERN (read at first use; a malformed value is an error).
void set_plan_poison(bool on, uint32_t pattern = 0);
// Whether the switch is on now; the pattern is stored in *pattern when given.
bool plan_poison_state(uint32_t* pattern = nullptr);

// One recorded copy of the plan. A plan with a ring of step-buffer slots is recorded once per slot (the address of the
// step buffer is baked into the payloads): build one PlanExecutor per slot with its own `externals` override.
class PlanExecutor {
 public:
  // `externals`: name -> address overrides for external buffers (e.g. the step buffer slot of this executor).
  PlanExecutor(vk::Context& ctx, vk::PipelineCache& pipes, const StepPlan& plan, Workspace& ws, const ExecOptions& opts = {},
               const std::map<std::string, uint64_t>& externals = {});
  size_t command_buffers() const { return recs_.size(); }
  size_t stage_count() const { return plan_.stages().size(); }
  const vk::Recorder& recorder(size_t i) const { return *recs_[i]; }
  // Recorders covering stages [first, last] (parity mode: exactly those stages; otherwise whole units that intersect).
  std::vector<const vk::Recorder*> recorders(size_t first_stage = 0, size_t last_stage = SIZE_MAX) const;
  // After a profiled run: GPU window (sum of the command buffer frame times) in microseconds (Frame or Stages mode).
  double gpu_us() const;
  std::vector<double> recorder_us() const;   // the frame time of each command buffer
  struct GroupRow { std::string group; uint32_t count = 0; double total_us = 0; };
  // After a Stages-mode run: per stage group (count, total us), sorted by total; plus per-stage times by name.
  std::vector<GroupRow> profile_groups(std::map<std::string, double>* per_stage = nullptr) const;
  std::string profile_table() const;
  const StepPlan& plan() const { return plan_; }
  uint32_t barrier_count() const;

  // ---- per-token changes ----------------------------------------------------------
  // Kernels take the position (ring slots, cache cells) as a push constant, so a token step is RE-RECORDED: the executor keeps
  // the resolved payloads and group counts of every dispatch; set_u32 / set_u64 / set_grid change them (stage and dispatch index
  // as in StepPlan::stages()) and rerecord() records every command buffer again (Recorder::begin() restarts a buffer; the caller
  // must make sure the GPU is not executing these buffers).
  void set_u32(size_t stage, size_t dispatch, uint32_t push_offset, uint32_t value);
  void set_u64(size_t stage, size_t dispatch, uint32_t push_offset, uint64_t value);
  void set_grid(size_t stage, size_t dispatch, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1);
  void rerecord();
  // Re-records only command buffers [first, last) (a thread may take a range; each recorder owns its own pool).
  void rerecord_range(size_t first_cb, size_t last_cb);

 private:
  void record_one(size_t cb);
  struct Disp {
    const vk::Pipeline* pipe = nullptr;
    std::vector<uint8_t> push;
    uint32_t gx = 1, gy = 1, gz = 1;
    const char* label = "";
  };
  const StepPlan& plan_;
  Workspace& ws_;
  ExecOptions opts_;
  std::vector<std::unique_ptr<vk::Recorder>> recs_;
  std::vector<std::pair<size_t, size_t>> rec_stages_;   // [first, last] stage per recorder
  std::vector<std::vector<Disp>> disp_;                 // [stage][dispatch]
};

// Submits recorders in ONE vkQueueSubmit2 (the shape chosen by experiment S0: chained submits cost about 0.25 ms per boundary)
// on the context's queue, with a ring of fences so a later step can be queued before an earlier one finished.
class StepSubmitter {
 public:
  StepSubmitter(vk::Context& ctx, unsigned ring = 2);
  ~StepSubmitter();
  StepSubmitter(const StepSubmitter&) = delete;
  StepSubmitter& operator=(const StepSubmitter&) = delete;
  void submit(const std::vector<const vk::Recorder*>& recs, unsigned ring_slot = 0);
  // Experiment S0: a submit whose GPU window exceeds about 1.1 ms pays a one-off step of about
  // +0.23 ms; a token of 3-4 ms is therefore cut into several submits of at most `target` microseconds each. The submits are
  // queued back to back (each ordered after the previous one by the barrier at the end of the previous command buffer),
  // only the last one signals the fence. `groups` = command buffers per submit (see split_groups).
  // `gate` >= 0 puts the gate command buffer of that gate at the head of the first submit: the command processor waits there until the host
  // calls open_gate(gate) (look-ahead, see enable_gates).
  void submit_chained(const std::vector<const vk::Recorder*>& recs, const std::vector<uint32_t>& groups, unsigned ring_slot = 0, int gate = -1);
  // Greedy partition of consecutive command buffers (frame times in microseconds) into submits of at most `target_us`.
  static std::vector<uint32_t> split_groups(const std::vector<double>& cb_us, double target_us);
  bool done(unsigned ring_slot = 0) const;
  void wait_poll(unsigned ring_slot = 0, double timeout_s = 30.0);   // busy-poll the fence
  void wait_block(unsigned ring_slot = 0, double timeout_s = 30.0);

  // ---- gates (look-ahead). A gate is a host-set VkEvent plus a tiny command buffer [barrier compute -> compute, wait for the event]:
  // the command processor itself polls the event word (measured 5.5 us from vkSetEvent to the end of a tiny kernel, no shader spin: a shader
  // that polls host-written memory never sees the write, the GPU L2 serves a stale line). A step whose chain is submitted behind a closed gate
  // sits in the queue until open_gate(); everything the host wrote into the step buffer before open_gate() is visible to it.
  // MUST be opened before the process ends or the card hangs: ~StepSubmitter, open_all_gates() and a crash handler do that.
  // kind: an event the command buffer waits on (vkCmdWaitEvents2; the validation layer objects to vkSetEvent while the wait is pending, VUID-vkSetEvent-event-09543,
  // although RADV runs it) or a timeline semaphore the SUBMIT waits on (legal; wait-before-signal).
  enum class GateKind { Event, Semaphore };
  void enable_gates(unsigned n, GateKind kind = GateKind::Event);
  GateKind gate_kind() const { return gate_kind_; }
  void open_gate(unsigned gate);        // flushes the write-combined stores, reads back one BAR word (ordering), vkSetEvent
  void reset_gate(unsigned gate);       // after the step that waited on it has completed
  void open_all_gates();                // safety: every gate opened (a step that was waiting then runs on whatever the step buffer holds)
  // Reads one dword at `flush_probe` before opening a gate (a read from the BAR pushes the posted writes before it): set by the owner of the step buffer.
  void set_flush_probe(volatile const uint32_t* p) { flush_probe_ = p; }

  // ---- marks: the token as ONE submit with a small command buffer between the groups that only writes a timestamp (an end-of-pipe
  // event inside the submit). Tests whether the one-off step of a long submit comes from the submit (then marks do not help) or from running without
  // an end-of-pipe event for about a millisecond (then marks replace the submit boundaries at a lower cost). env RUE_MARKS=1.
  enum class MarkKind { Timestamp, TimestampNoReset, Event };   // the mark: a timestamp (query reset first, as the spec wants), a timestamp without the reset (experiment), a vkCmdSetEvent2 nobody waits for
  void enable_marks(unsigned per_slot, bool full_barrier = false, MarkKind kind = MarkKind::Event);
  void set_marks(bool on) { marks_on_ = on && !mark_cbs_.empty(); }
  bool marks_on() const { return marks_on_; }
  unsigned marks_per_slot() const { return marks_per_slot_; }   // timestamp command buffers per step slot: a marked submit holds at most marks_per_slot() + 1 groups

  // ---- anatomy stamps: a GPU timestamp (own tiny command buffer) before and after every chained submit's command buffers.
  // With stamps on, submit_chained() wraps each group in [stamp, cbs..., stamp] and uses the next of `sets` stamp sets (a ring); the values
  // are read after the fact (stamp_us). Costs two tiny command buffers per submit (about 1 us each of card time): for measuring only.
  void enable_stamps(unsigned sets, unsigned max_groups);
  bool stamps_enabled() const { return stamp_pool_ != VK_NULL_HANDLE; }
  unsigned last_stamp_set() const { return stamp_last_; }
  // Timestamps of one stamp set in microseconds (card clock), 2 per group: start, end. Waits for the results.
  std::vector<double> stamp_us(unsigned set, unsigned groups) const;
  // Duration of every vkQueueSubmit2 call of the last submit_chained() (microseconds).
  const std::vector<double>& last_call_us() const { return call_us_; }

 private:
  vk::Context& ctx_;
  std::vector<VkFence> fences_;
  std::vector<bool> pending_;
  std::vector<VkCommandBufferSubmitInfo> infos_;   // reused buffer (no allocation per step)
  std::vector<VkCommandBuffer> mark_cbs_;
  VkCommandPool mark_pool_ = VK_NULL_HANDLE;
  VkQueryPool mark_queries_ = VK_NULL_HANDLE;
  bool marks_on_ = false;
  unsigned marks_per_slot_ = 0;
  bool mark_reset_ = true;
  MarkKind mark_kind_ = MarkKind::Event;
  std::vector<VkEvent> mark_ev_;
  GateKind gate_kind_ = GateKind::Event;
  std::vector<VkSemaphore> gate_sem_;
  std::vector<uint64_t> gate_next_, gate_signaled_;   // timeline values: the one the next queued step waits for / the last one signalled
  std::vector<VkEvent> gate_ev_;
  std::vector<VkCommandBuffer> gate_cb_;
  VkCommandPool gate_pool_ = VK_NULL_HANDLE;
  volatile const uint32_t* flush_probe_ = nullptr;
  VkQueryPool stamp_pool_ = VK_NULL_HANDLE;
  VkCommandPool stamp_cmd_pool_ = VK_NULL_HANDLE;
  std::vector<VkCommandBuffer> stamp_cbs_;         // [set][group][start|end]
  unsigned stamp_sets_ = 0, stamp_groups_ = 0, stamp_next_ = 0, stamp_last_ = 0;
  std::vector<double> call_us_;
};

}  // namespace rue::engine
