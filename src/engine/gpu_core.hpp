// Radeon Ultra Engine, engine: the GPU decode core.
//
// GpuCore owns the device, the loaded model, the sequence state, the step buffer and the recorded decode plans, and runs ONE token step
// at a time (plain decode, COLS = 1). The Engine / Session of gpu_engine.cpp and the parity tool (gpu_parity.cpp) sit on top of it.
//
// A step (host loop of DESIGN 8.3 (a), plus the re-recording this assembly needs because the kernels take the position as a push constant):
//   1. HostStep::write_row   control words, the embedding row, the 16 n-gram rows -> step buffer slot
//   2. executor.set_u32 / rerecord   the position of the token into every kernel that wants it, record the command buffers again
//   3. StepSubmitter::submit_chained   the token cut into submits of at most ~0.9 ms of GPU time (experiment S0: a longer submit pays a one-off step of about 0.2 ms, see plan.hpp)
//   4. poll the fence, read the result slot (greedy: token + logit) or read the logits back
// Greedy generation uses the look-ahead loop instead (la_* below): the next step is queued behind a closed gate while the running one executes, and the
// token is taken from the result word; per token the card is idle for about 7 us. Every step is ONE vkQueueSubmit2 with timestamp marks between the calibrated groups
// (StepSubmitter::enable_marks; RUE_MARKS=0 = chained submits).
#pragma once

#include <functional>
#include <span>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine/decode_plan.hpp"
#include "engine/host_step.hpp"
#include "engine/kv_cache.hpp"
#include "engine/loader.hpp"
#include "engine/plan.hpp"
#include "engine/state.hpp"
#include "gguf/gguf.hpp"
#include "kernels/head_ksample.hpp"
#include "vk/context.hpp"
#include "vk/pipeline.hpp"

namespace rue::engine {

struct GpuCoreOptions {
  std::string model, ngram;
  uint32_t kv_cells = 65536;       // context capacity in tokens (multiple of 4)
  long host_weights_mib = -1;      // weights that do not fit the card (LoadOptions::host_weights_mib): -1 auto, 0 refuse, N MiB of routed experts in system memory
  uint64_t rest_bytes = 0;         // what the engine must allocate on the card after the weights (LoadOptions::rest_bytes); 0 = not counted
  uint64_t optional_bytes = 0;     // what it would also like to allocate (the drafters; LoadOptions::optional_bytes)
  std::string kv = "auto";         // attention cache format (kv_cache.hpp parse_kv_format): f16, q8, q8q4, nvfp4 (+ -norot / -rot) or auto (env RUE_KV, else f16). kv_format() has the resolved choice
  unsigned threads = 8;            // upload threads
  bool prefault_ngram = true;      // MADV_POPULATE_READ the n-gram table after the load
  bool verbose = true;
  bool calibrate = true;           // measure the command buffers once and choose the chained submits
  bool two_stage_head = true;      // greedy steps use the two-stage head (env RUE_HEAD=full turns it off)
  bool router_bf16 = true;         // read the routers from exact BF16 copies (half the bytes)
  bool parity = false;             // parity mode: build one command buffer per stage, every buffer its own slot (tests; slow)
  double split_us = 1000.0;        // chained submit limit (microseconds of GPU time per submit; the count is the minimum for it, the groups are then evened out)
  bool marks = true;               // one submit per token with end-of-pipe marks between the groups (false: chained submits; env RUE_MARKS=0)
  unsigned stamp_sets = 0;         // > 0: anatomy stamps (GPU timestamps around every chained submit, a ring of that many steps; measuring only)
  bool prefill_taps = false;       // the batched prompt read keeps the DFlash2 tap arrays (GpuPrefill::tap_address; 160 MiB at 4,096-token chunks); env RUE_PREFILL_TAPS=1 also turns it on
  bool prefill_mtp = false;        // the batched prompt read writes the draft block's own cache (stages appended to every chunk); env RUE_PREFILL_MTP=off turns it off
  bool features = false;           // every step also copies its final residual (before the head mixer) into a feature slot (set_feature_slot); +1 stage per step
  uint64_t prefill_reserve_after = 0, prefill_reserve_dflash2 = 0;   // bytes the engine will allocate after the prompt-read workspace (the drafters, the checkpoint), of them the DFlash2 drafter: the chunk of a context above 65,536 cells follows (PrefillOptions::auto_chunk)
};

// Greedy: the fused two-stage head, K = 1: the argmax of the exact logits, or of the perturbed logits z / T + g(seed, pos, id) when HeadSampling::noise is set
// (Gumbel-max = a draw from softmax(z / T)); Top20: the 20 best exact logits through the guard, then the Gumbel rule of head_final on them (top-k <= 20, top-p
// inside the kept entries); Logits: the full head, all 248,320 logits stay in the workspace (CPU sampling).
//
// KTop: the K-list head, top-k <= 32 with presence / frequency / repetition penalties, nucleus of the kept entries, keyed Gumbel draw over the survivors, in
// plain steps and in verification windows; exact (the token is rue::ksample::keyed_token of the exact logits); a token it cannot decide is flagged (StepResult::flags bit 2) and the
// caller takes the exact slow path (GpuCore::exact_logits + the twin). Replaces Top20 for every engine path (Top20 stays for the tools).
enum class HeadMode { None, Greedy, Logits, Top20, KTop };

// What the head does with the NEXT step (written into the sampling record of the step row, state.hpp step::kSamp, by write_step_row()).
struct HeadSampling {
  bool noise = false;              // HeadMode::Greedy: token = argmax(z / T + g)  (full-vocabulary sampling at temperature T, no top-k / top-p)
  bool trunc = false;              // HeadMode::Top20: draw among the top-k / nucleus of the 20 best logits
  bool topp_whole = false;         // HeadMode::Logits: top-p over the whole vocabulary (no top-k): the denominator comes from the log-sum-exp parts of the full head; when the
                                   // nucleus is wider than the 20 best entries the result flags bit 2 is set and the caller samples this token from the logits on the CPU
  bool klist = false;              // HeadMode::KTop: top_k (1..32) / top_p of the kept entries / penalties below; token = rue::ksample::keyed_token
  float rep = 1.0f, freq = 0.0f, pres = 0.0f;   // klist: repetition / frequency / presence penalty (counts of the tokens generated so far: GpuCore::pen_add)
  float temperature = 1.0f;        // > 0 when noise or trunc
  uint64_t seed = 0;
  uint32_t top_k = 0;              // trunc: 0 = all 20 entries
  float top_p = 1.0f;              // trunc: nucleus of the kept entries on softmax at temperature 1
};

struct StepResult {
  uint32_t token = 0;              // Greedy / Top20: the chosen token
  float logit = 0;
  uint32_t flags = 0;              // result word 2 of the head (bit 1: the guard needed the fallback, bit 2: whole-vocabulary top-p could not be decided on the card)
  double host_write_us = 0, host_record_us = 0, host_submit_us = 0, wait_us = 0;
  uint32_t stamp_set = 0, n_submits = 0;   // anatomy stamps (GpuCoreOptions::stamp_sets): the set of this step and its number of chained submits
  uint32_t k_pairs = 0, k_entries = 0, k_rows = 0;   // KTop: unsafe workgroups gathered, list entries collected, rows rescored by the gather (result words 3, 6, 7)
};

// How often the K-list head needed which part (steps and window columns).
struct KStats {
  uint64_t cols = 0;            // columns (tokens) drawn by the K-list head
  uint64_t with_pairs = 0;      // columns with at least one unsafe workgroup (head_kfb ran)
  uint64_t pairs = 0;           // unsafe workgroups in total
  uint64_t entries = 0;         // list entries >= Lk collected by head_ksel in total
  uint64_t rows = 0;            // rows rescored by head_kfb in total
  uint64_t undecided = 0;       // columns the card could not decide (slow path)
  void add(const StepResult& r) { add_col(r.flags, r.k_pairs, r.k_entries, r.k_rows); }
  void add_col(uint32_t flags, uint32_t p, uint32_t e, uint32_t rw) {
    ++cols; with_pairs += p > 0; pairs += p; entries += e; rows += rw; undecided += (flags & 4u) != 0;
  }
  std::string report() const;
};

struct GpuLoadReport {
  double load_s = 0, head_s = 0, state_s = 0, prefault_s = 0, plans_s = 0, calibrate_s = 0, total_s = 0;
  uint64_t weights_bytes = 0, head_bytes = 0, state_bytes = 0, workspace_bytes = 0;
  uint64_t host_weights_bytes = 0;   // routed experts kept in system memory (LoadOptions::host_weights_mib), 0 = all weights on the card
  bool head_two_stage = false;   // the head's bound table matches this model file (head_fingerprint.hpp); false: the exact full head is used
  std::string device;
};

// One recorded decode variant.
struct DecodeExec {
  std::unique_ptr<DecodePlan> dp;
  std::unique_ptr<Workspace> ws;
  std::unique_ptr<PlanExecutor> ex;    // bound to step buffer slot 0
  std::unique_ptr<PlanExecutor> ex1;   // the same plan bound to slot 1 (production only): lets the host record the next token while the GPU runs this one
  uint32_t rec_pos[2] = {0xFFFFFFFFu, 0xFFFFFFFFu};   // the position each executor's buffers are recorded for (0xFFFFFFFF = stale)
  PlanExecutor& slot(uint32_t k) { return (k && ex1) ? *ex1 : *ex; }
  std::vector<uint32_t> groups;    // command buffers per chained submit (empty = one submit)
  HeadMode head = HeadMode::None;
  bool sparse = false;
  size_t cbs() const { return ex ? ex->command_buffers() : 0; }
};

class GpuPrefill;   // gpu_prefill.hpp: batched prompt reading

class GpuCore {
 public:
  explicit GpuCore(const GpuCoreOptions& opts);
  ~GpuCore();
  GpuCore(const GpuCore&) = delete;
  GpuCore& operator=(const GpuCore&) = delete;

  const GpuCoreOptions& options() const { return opts_; }
  const GpuLoadReport& report() const { return report_; }
  vk::Context& ctx() { return *ctx_; }
  SeqState& seq() { return *seq_; }
  DeviceModel& model() { return *dm_; }
  gguf::File& weights_file() { return *weights_; }
  HostStep& host() { return *host_; }
  StepBuffer& step_buffer() { return *sb_; }
  uint32_t capacity() const { return opts_.kv_cells; }
  // Throws rue::Error when `bytes` more device memory would leave less than the reserve (RUE_VRAM_RESERVE_MIB) free: what the drafters call before they allocate (a card that is full spills into host
  // memory without a word, and everything slows down). Only for contexts above 65,536 cells (below, nothing is checked, as in v1.2.0).
  void require_device_memory(uint64_t bytes, const char* what) const;
  // The reserve of the optional parts (a drafter, a larger prompt-read chunk): at most 256 MiB of the 512 MiB (RUE_VRAM_RESERVE_MIB) that the mandatory buffers (weights, sequence state) leave free
  static uint64_t optional_reserve();
  const KvFmt& kv_format() const { return kv_fmt_; }   // the attention cache format (resolved from GpuCoreOptions::kv)
  vk::PipelineCache& pipelines() { return *pipes_; }
  const HeadArrays& head() const { return head_store_.arrays; }
  StepSubmitter& submitter() { return *sub_; }
  vk::HostBuffer& result_buffer() { return *result_; }
  vk::HostBuffer& params_buffer() { return *params_; }

  // Sampling of the next steps (until changed): the noise key is (seed, absolute position of the token being sampled, token id).
  void set_sampling(const HeadSampling& s) { samp_ = s; }
  const HeadSampling& sampling() const { return samp_; }

  // The position the next step will process (= SeqState::pos), and the context capacity.
  uint32_t pos() const { return seq_->pos; }

  // ---- what the verification windows (window_verify.hpp) need from the core ----
  bool sparse_at(uint32_t pos) const { return use_sparse(pos); }                  // the plan that serves position `pos`: indexer (sparse) or dense attention
  uint64_t ctrl_address() const { return ctrl_->address(0); }                      // completion counters of the fused head
  const std::vector<uint64_t>& router16() const { return router16_.addr; }
  // Called at the start of every plain step (submit()): the hook of a window verifier commits the recurrent state it holds lazily. Empty = nothing pending.
  void set_flush_hook(std::function<void()> f) { flush_hook_ = std::move(f); }
  // Runs the flush hook now: whatever recurrent state a holder (the window verifier) still has pending is applied. Anything that writes the sequence state other than through
  // submit() (the batched prompt read) calls it first.
  void flush_pending() { if (flush_hook_) flush_hook_(); }
  // Writes the sampling record of a step buffer row (state.hpp step::kSamp); `sampled_pos` = absolute position of the token the row's head will sample (row position + 1).
  // `drafts_before` (K-list head with penalties inside a window): the tokens drafted before this column inside the window (rows 1 .. r of the window), whose counts the
  // device counts[] do not contain yet.
  void write_samp_record(uint8_t* row_base, const HeadSampling& hs, uint32_t sampled_pos, std::span<const uint32_t> drafts_before = {}) const;

  // ---- the K-list head: counts of the tokens generated in the current call, and the exact slow path ----------------------------------------------------------
  uint64_t counts_address() const { return counts_->address(); }
  void pen_reset();                                    // forget the tokens counted so far (a new generate() call)
  void pen_add(uint32_t token);                        // one more generated token (host mirror + device array)
  const std::vector<uint32_t>& pen_counts() const { return counts_host_; }
  // All 248,320 exact logits of column `col` of the pass whose workspace is `ws` (a K-list plan: the column's act32 activations are still in it): head_exact on a plan of its own.
  std::vector<float> exact_logits(Workspace& ws, uint32_t col);
  // The exact slow path of one column: the token rue::ksample::keyed_token gives for its logits, the counts so far (+ `drafts_before`), the parameters of `hs`, `seed`, `pos`.
  uint32_t slow_token(Workspace& ws, uint32_t col, const HeadSampling& hs, uint32_t pos, std::span<const uint32_t> drafts_before = {});
  uint64_t slow_count() const { return slow_count_; }
  KStats& kstats() { return kstats_; }
  DecodeExec* last_exec() const { return last_exec_; }

  // Runs one token step: the token is processed at position seq.pos (appended to seq.tokens, pos advances). Blocks until the GPU is done.
  // HeadMode::None skips the head (prompt reading); Greedy fills result.token / result.logit; Logits leaves the logits in the workspace
  // (read_logits()); Top20 is reserved for the GPU sampler.
  StepResult step(uint32_t token, HeadMode head);
  // The same step in two halves: submit() writes the step row and submits (returns at once); prefetch() records the NEXT position's buffers
  // while the GPU runs (the executor of the other step-buffer slot; only useful when the next step uses the same variant); wait() polls
  // the fence, reads the result and advances the position.
  void submit(uint32_t token, HeadMode head);
  void prefetch(HeadMode next_head);
  StepResult wait();
  std::vector<float> read_logits();                    // after a Logits step: 248,320 floats

  // ---- look-ahead greedy decode ----------------------------------------------------------------------------------------
  // The card never waits for the host's submit: while step n runs, step n+1 is already recorded and queued behind a CLOSED GATE (a host-set event
  // the command processor waits on, see StepSubmitter::enable_gates). When the host has read step n's token it writes the row of step n+1
  // (embedding, n-gram rows, control words) and opens the gate; then it records and queues step n+2 into the buffers step n used.
  //   la_begin(tok, more)    submits the step for `tok` (gate opened at once) and, when `more`, queues the following step behind a closed gate
  //   la_wait()              waits for the oldest step in flight, returns its result (greedy: token, logit)
  //   la_release(tok)        the queued step gets `tok` as its input and starts (the gate opens, the previous step is collected)
  //   la_queue_next()        queues one more step behind the running one. Split from la_release so that a caller can run its own (possibly blocking)
  //                          code between the two: a gate that stays closed while the host is blocked would hang the card (job timeout, driver reset);
  //                          after la_release() nothing waits for the host
  //   la_release(tok, more)  = la_release(tok) + (more ? la_queue_next() : nothing)
  //   la_end(tok)            ends a run whose last result made the host stop while a step is still queued: that step runs with `tok` (its result is
  //                          returned and meant to be discarded or kept); afterwards the device state is ONE TOKEN AHEAD of what the caller accepted
  //   la_abort()             error path: opens everything, waits, forgets (the device state is then undefined: the caller must reset it)
  // `more` must only be true when the caller will certainly want that step unless it stops (stop token, cancel): max-token and context limits are the
  // caller's to know. HeadMode::Greedy plan only: greedy, and the whole-vocabulary keyed sampling form (set_sampling with noise; the sampling record is written into the row
  // of every queued step when it is released, with the position of the token it draws).
  //   la_token()             the oldest step's token as soon as the card has written it (spins on the result word, no fence call); the step stays "to
  //                          collect": its fence, gate reset and logit are handled by the next la_release() / la_collect()
  //   la_collect()           finishes the step la_token() returned (fence, logit); returns the complete result
  //   la_wait()              = la_token() + la_collect() (tests, benchmarks)
  void la_begin(uint32_t token, bool more);
  StepResult la_token();
  StepResult la_collect();
  StepResult la_wait() {
    la_token();
    return la_collect();
  }
  void la_release(uint32_t token);                 // the queued step reads `token` and starts; its predecessor is collected
  void la_queue_next();                            // queues one more step behind the running one (gated); only when no gated step waits
  void la_release(uint32_t token, bool more) {     // both, in this order
    la_release(token);
    if (more) la_queue_next();
  }
  StepResult la_end(uint32_t token);
  void la_abort();
  bool la_queued() const { return la_active_ && la_[la_run_].queued && !la_[la_run_].released; }
  bool la_active() const { return la_active_ || la_collect_slot_ >= 0; }   // a run is open (a step queued or in flight, or one not collected)
  bool la_uncollected() const { return la_collect_slot_ >= 0; }

  // The recorded variant for (sparse, head mode); built on first use.
  DecodeExec& exec(bool sparse, HeadMode head);
  // Parity executor (one command buffer per stage, no aliasing), built on request.
  DecodeExec& parity_exec(bool sparse, HeadMode head, bool taps);

  // Writes the control words of a step for token `token` at position seq.pos into the step buffer slot (no GPU work).
  void write_step_row(uint32_t token, uint32_t slot = 0);
  // Sets the position of the token in the executor's payloads and records the buffers again.
  void set_position(DecodeExec& e, uint32_t pos, uint32_t slot = 0);
  // Submits the executor's command buffers (all, chained) and waits. Returns the wait time in microseconds.
  double run(DecodeExec& e);

  void reset_state();                                  // new sequence (zeroes the small states)

  // Batched prompt reading (gpu_prefill.hpp), built on first use. prefill_enabled() is false when RUE_PREFILL=off.
  GpuPrefill& prefill();
  bool prefill_enabled() const;

  // ---- the row features ---------------------------------------------------------------------------------------------
  // With GpuCoreOptions::features every step (any head mode) copies the residual streams after block 39 (f32 [4][2048] = 32 KiB, the `h` of the MTP block) and the five taps
  // (f32 [5][2048] = 40 KiB, the DFlash2 features) into slot `feature_slot()` of the rings of the sequence state (SeqState::rfinal_ring / tap_ring: the SAME rings the window
  // verifier fills by column, RowFeatures of round.hpp). The slot is a word of the step row, so changing it costs nothing (no re-record).
  static constexpr uint32_t kFeatureSlots = dims::ring_extra;
  static constexpr uint32_t kFeatureSlotBytes = 4 * 2048 * 4, kTapSlotBytes = 5 * 2048 * 4;
  bool has_features() const { return opts_.features; }
  uint64_t feature_address(uint32_t slot = 0) const { return seq_->rfinal_ring.address + uint64_t(slot) * kFeatureSlotBytes; }
  uint64_t tap_address(uint32_t slot = 0) const { return seq_->tap_ring.address + uint64_t(slot) * kTapSlotBytes; }
  void set_feature_slot(uint32_t slot) { feat_slot_ = slot < kFeatureSlots ? slot : kFeatureSlots - 1; }
  uint32_t feature_slot() const { return feat_slot_; }

 private:
  void build_exec(DecodeExec& e, bool sparse, HeadMode head, bool parity, bool taps);
  void calibrate(DecodeExec& e);

  GpuCoreOptions opts_;
  KvFmt kv_fmt_;
  GpuLoadReport report_;
  std::unique_ptr<vk::Context> ctx_;
  std::unique_ptr<gguf::File> weights_, ngram_;
  std::unique_ptr<DeviceModel> dm_;
  HeadStore head_store_;
  Router16 router16_;
  std::unique_ptr<SeqState> seq_;
  std::unique_ptr<StepBuffer> sb_;
  std::unique_ptr<HostStep> host_;
  std::unique_ptr<vk::HostBuffer> result_, params_;
  std::unique_ptr<vk::Arena> ctrl_;                    // completion counters of the fused head (VRAM, zero)
  std::unique_ptr<vk::HostBuffer> counts_;             // u32 [248,320] counts of the generated tokens (the K-list head's penalties; BAR VRAM)
  std::vector<uint32_t> counts_host_;                  // the same on the host
  std::vector<uint32_t> counts_touched_;
  std::unique_ptr<DecodePlan> slow_dp_;
  std::unique_ptr<Workspace> slow_ws_;
  std::unique_ptr<PlanExecutor> slow_ex_;
  uint64_t slow_count_ = 0;
  KStats kstats_;
  DecodeExec* last_exec_ = nullptr;
  uint32_t feat_slot_ = 0;
  HeadSampling samp_;
  std::unique_ptr<vk::PipelineCache> pipes_;
  std::unique_ptr<StepSubmitter> sub_;
  std::map<int, std::unique_ptr<DecodeExec>> execs_;
  std::map<int, std::unique_ptr<DecodeExec>> parity_execs_;
  DecodeExec* last_logits_exec_ = nullptr;
  bool in_ctor_ = false;
  bool host_weights_ = false;   // some weights live in system memory: the optional parts check the room before they allocate, at every context
  bool force_sparse_ = false;
  bool use_sparse(uint32_t pos) const { return force_sparse_ || pos >= 2051; }   // MODEL.md 4.7: at most 2,051 cells every block is selected, dense attention is identical
  // the step in flight
  struct Pending {
    DecodeExec* e = nullptr;
    HeadMode head = HeadMode::None;
    uint32_t slot = 0, pos = 0;
    StepResult res;
    double t_submit = 0;
    bool active = false;
  } pend_;
  uint32_t slot_ = 0;                                  // step buffer slot of the next step
  // look-ahead state: two steps at most in flight (slot = step buffer slot = executor slot = fence = gate)
  struct LaStep {
    DecodeExec* e = nullptr;
    uint32_t pos = 0;
    bool queued = false, released = false;
    StepResult res;
  } la_[2];
  bool la_active_ = false;
  uint32_t la_run_ = 0;          // slot of the oldest step in flight
  uint32_t la_next_pos_ = 0;     // position of the next step to queue
  int la_collect_slot_ = -1;     // the step la_token() returned and la_collect() has not finished (-1: none)
  void la_queue(uint32_t slot);
  void la_open(uint32_t slot, uint32_t token);
  std::function<void()> flush_hook_;
  std::unique_ptr<GpuPrefill> prefill_;                // declared last: destroyed first (it owns a workspace on ctx_)
};

}  // namespace rue::engine
