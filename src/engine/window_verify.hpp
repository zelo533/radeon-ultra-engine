// Radeon Ultra Engine, engine: the verification window on the card (docs/DESIGN-windows.md; the contract is src/engine/round.hpp).
//
// WindowVerifier implements Verifier on GpuCore: verify(rows, sampling) runs ONE pass of W = rows.size() columns of the decode plan (DecodeConfig::cols = W,
// window = true: the same Builder as the plain token), keeps the correct prefix of the drafts and commits it. THE RULE of round.hpp (bit-identical logits of every
// committed row, a rejected row leaves no trace) is built as docs/DESIGN-windows.md section 2 says, by state class:
//
//   recurrent state S (30 layers, 60 MiB)   LAZY: a window never advances S by a row that may be rejected. gdn_delta runs the window rows on S in registers and does not write
//                                           them back (flags bit 0); it writes this pass's replay inputs (k, v, beta, e of every row: 24.8 KB per row and layer) into store[par].
//                                           The NEXT window (or the flush) first replays the m committed rows of the previous window from store[par ^ 1] and writes S back
//                                           once (flags bit 1). Two stores alternate by window parity. flush() = one tiny plan (30 gdn_delta dispatches, flags 2 | 4) that does only
//                                           the replay. It runs before anything that is not a window: GpuCore::submit() (every plain step, set_prompt's steps, generate) calls it
//                                           through the flush hook, SeqState::snapshot() through SeqState::commit_before; SeqState::restore() / reset() drop what is pending
//                                           (SeqState::drop): the state they put in place is complete.
//   conv ring, raw index-key ring, n-gram ring  indexed by absolute position with history + 33 entries (state.hpp): a rejected row writes the slot of position p - ring_len,
//                                           which nobody reads again; the committed execution of a position rewrites its slot.
//   K / V cells, pooled keys                overwritten by the committed execution of the position before anything reads them.
//   routing, penalty counts, everything else  per row / not touched.
//
// Sampling: greedy (temperature 0, or top_k 1 without penalties), keyed full-vocabulary sampling (temperature > 0, top_k 0, top_p 1, no penalties) and the K-list head (top_k 1..32,
// top-p of the kept entries, presence / frequency / repetition penalties). Row r draws with the Gumbel stream of position p0 + r + 1 and counts the
// drafts before it, so the result never depends on the drafts. A row the card cannot decide ends the accept walk before it; row 0 then takes the exact slow path. Other settings
// throw (window_supports() says which).
// Width: 1..8 exact. A row at position p <= 2,050 attends all cells densely, a row at p >= 2,051 uses the indexer's selection (the sparse plan); the two are different plans and the
// sparse plan cannot serve p <= 2,050 (idx_select leaves the unused selection entries unset), so max_rows() cuts the window at position 2,051: a window starting at p0 <= 2,050
// holds at most 2,051 - p0 rows, a window starting at 2,051 or later at most 8.
#pragma once

#include <map>
#include <memory>
#include <vector>

#include "engine/gpu_core.hpp"
#include "engine/round.hpp"

namespace rue::engine {

struct WindowOptions {
  bool logits = false;       // test form: the full head writes the logits of every row ([rows][248,320] f32; logits()), the accept walk runs on the host (argmax, ties to the lowest id)
  double split_us = 0.0;     // chained-submit target in microseconds of GPU time per submit (0 = GpuCoreOptions::split_us)
  uint32_t max_width = 8;
  bool profile_first = true; // measure each (width, plan) once at its first use (a pass without commit) to choose the chained submits
  bool warm_ktop = true;     // warm() also builds the plans of the K-list head (penalties, top-k <= 32): the first request with the server's default sampling then pays nothing
  unsigned record_threads = 1;   // threads that re-record the command buffers of a window (the kernels take the position as a push constant: every window is recorded again)
};

struct WindowTiming {
  uint32_t width = 0;
  double write_us = 0, record_us = 0, submit_us = 0, wait_us = 0, total_us = 0;
};

class WindowVerifier : public Verifier {
 public:
  explicit WindowVerifier(GpuCore& core, const WindowOptions& opts = {});
  ~WindowVerifier() override;
  WindowVerifier(const WindowVerifier&) = delete;
  WindowVerifier& operator=(const WindowVerifier&) = delete;

  // ---- Verifier (round.hpp)
  uint32_t max_rows() const override;
  uint32_t position() const override { return core_.seq().pos; }
  VerifyResult verify(std::span<const uint32_t> rows, const SamplingParams& sampling) override;
  RowFeatures features() const override;

  // ---- state protocol
  // Commits the recurrent state of the last window (replay of its accepted rows). Cheap when nothing is pending. Called by GpuCore::submit() before every plain step.
  void flush();
  // Forget what is pending WITHOUT committing it: the sequence state was replaced (reset, restore of a snapshot).
  void reset();
  uint32_t pending_rows() const { return pend_m_; }

  // ---- inspection
  const WindowTiming& last_timing() const { return timing_; }
  // logits mode: the logits of the rows of the last verify() call, [rows][248,320] (one read-back of rows MB)
  std::vector<float> logits() const;
  // group (profile) table of one pass of width `w` at the current position, for the cost study: runs a profiled pass WITHOUT commit (the sequence state is not changed).
  std::string profile(uint32_t w, std::span<const uint32_t> rows, const SamplingParams& sampling, std::vector<std::pair<std::string, double>>* groups = nullptr,
                      std::vector<std::pair<std::string, double>>* stages = nullptr);
  // the window plan of width w (builds it when needed)
  struct Exec;
  Exec& exec(uint32_t w, bool sparse, bool ktop = false);
  uint32_t flush_count() const { return flushes_; }
  // Builds the dense plans of every width (and the sparse ones when the context reaches past 2,051 cells) and measures each dense width once (the chained-submit choice), so
  // that no request pays for it. Call on a fresh sequence state (position 0, before the prompt): the passes it runs commit nothing.
  void warm();

 private:
  void write_rows(Exec& e, std::span<const uint32_t> rows, const SamplingParams& sampling);
  void patch(Exec& e, uint32_t p0, uint32_t n_replay);
  void run(Exec& e);
  void profile_exec(Exec& e, uint32_t p0);   // one pass without commit to choose the chained submits (n_replay = 0; the rows are written)

  GpuCore& core_;
  WindowOptions opts_;
  std::unique_ptr<vk::Arena> stores_;           // the two replay stores
  uint64_t store_addr_[2] = {0, 0};
  std::unique_ptr<DecodePlan> flush_plan_;
  std::unique_ptr<Workspace> flush_ws_;
  std::unique_ptr<PlanExecutor> flush_ex_;
  std::map<uint32_t, std::unique_ptr<Exec>> execs_;
  uint32_t par_ = 0;           // parity of the store the NEXT window writes (it replays store[par ^ 1])
  uint32_t pend_m_ = 0;        // rows of the last window that are committed in the sequence but not yet applied to S
  uint32_t slot_ = 2;          // step buffer slot of the windows (the plain steps use 0 and 1)
  uint32_t last_w_ = 0;
  uint32_t flushes_ = 0;
  WindowTiming timing_;
  bool logits_form_ = false;
  std::vector<float> last_logits_;
};

// SamplingParams -> the head's sampling record; throws for the settings the window form does not serve.
HeadSampling window_sampling(const SamplingParams& s);
// True when the window serves these settings (greedy, keyed sampling, the K-list head); false: the engine runs plain steps for the request.
bool window_supports(const SamplingParams& s);

}  // namespace rue::engine
