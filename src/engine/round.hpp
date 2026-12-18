// Radeon Ultra Engine, engine: the contract of a drafting round (docs/DESIGN-windows.md sections 1, 2 and 5).
//
// A round verifies several tokens in one pass of the model:
//
//   rows[0]      the ANCHOR: the last token of the sequence that the model has not processed yet
//   rows[1..k]   DRAFTS: tokens a drafter proposed for the positions after the anchor
//
// Row r sits at absolute position p0 + r (p0 = tokens the model has processed so far). The result of row r is the
// model's own token for position p0 + r + 1. The drafts are accepted as long as they are what the model says:
//
//   n_acc     = the largest n with  token_of_row(r) == rows[r + 1]  for every r < n
//   committed = n_acc + 1           rows 0..n_acc become part of the sequence
//   emitted   = tokens of rows 0..n_acc        (n_acc of them equal the drafts; the last one is the model's own
//                                               continuation and is the anchor of the next round)
//
// Three parties meet here and are written by different people:
//
//   Verifier   runs the rows through the model (a window of W = k + 1 columns, or anything that gives the same
//              result) and commits the accepted prefix
//   Drafter    proposes drafts from what the model computed for the committed rows
//   the round loop (Session::generate)   picks the drafter and k per round, feeds the n-gram rows of the drafted
//              tokens, delivers the emitted tokens, keeps the statistics
//
// THE RULE that makes drafting invisible in the output: the tokens a Verifier returns are exactly the tokens plain
// decoding (rows.size() == 1, repeated) returns for the same sequence and sampling settings, bit for bit in the
// logits of every committed row, whatever the drafts were; and a rejected row leaves no trace in any state.
#pragma once

#include <atomic>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/api.hpp"

namespace rue::engine {

// Rows a window can hold at most (the policy tables and the step buffer): 1..16 exact widths are built (WindowVerifier, kMaxCols); the rest is room for wider windows.
inline constexpr uint32_t kMaxWindowRows = 32;

// Per-row features of the rows of the most recent verify() call, on the device. Feature slot r belongs to row r of
// that call; only the slots of committed rows are meaningful. Addresses are buffer device addresses (0 = this
// verifier does not provide the feature).
struct RowFeatures {
  uint64_t r_final = 0;          // f32 [kMaxWindowRows][4][2048]: the residual streams after the last block, before the head mixer
                                 //   (the MTP block reads it as h: draft row at position q pairs the token at q with r_final of q - 1)
  uint64_t taps = 0;             // f32 [kMaxWindowRows][5][2048]: x of the attention hyper-connection read of blocks 20, 24, 28, 32, 36
                                 //   (the feature the DFlash2 drafter was trained on)
  bool taps_skipped = false;     // the rows have no tap features on purpose (a prompt row older than the DFlash2 window of 2,048 positions): a drafter that needs taps notes the
                                 //   tokens and advances without injecting them; `taps` stays 0
  bool taps_prefill = false;     // the rows' taps are rows taps_row0 .. of the batched prompt read's own tap arrays (GpuPrefill::tap_address), not slots of the tap ring:
                                 //   a drafter that has a batched inject reads them in place (commit() then needs no TapGather copy); `taps` stays 0 
  uint32_t taps_row0 = 0;        // first tap row (of the prefill arrays) of the committed rows
  bool mtp_done = false;         // the batched prompt read has already written the draft block's cache cells of these rows (and left the last row's residual in the drafter's h_keep):
                                 //   the MTP drafter only notes the rows 
  uint32_t r_final_stride = 4 * 2048 * 4;   // bytes per row
  uint32_t taps_stride = 5 * 2048 * 4;
};

struct VerifyResult {
  uint32_t committed = 0;        // rows that became part of the sequence (>= 1)
  std::vector<uint32_t> tokens;  // [committed]: the model's token after row r; tokens[committed - 1] is the next anchor
  std::vector<float> margin;     // [committed] or empty: top-1 minus top-2 logit of row r (greedy), for statistics
  double gpu_us = 0.0;           // GPU time of the pass (timestamps) when measured, else 0
  double wall_us = 0.0;          // host wall time of the call
};

class Verifier {
 public:
  virtual ~Verifier() = default;
  // Largest rows.size() verify() accepts in the current state (context left, attention mode, ...); at least 1.
  virtual uint32_t max_rows() const = 0;
  // The same for a request with these sampling settings: a verifier whose wide windows do not serve every sampling form (the K-list head) says so here.
  virtual uint32_t max_rows_for(const SamplingParams& sampling) const { (void)sampling; return max_rows(); }
  // Position of the anchor of the next call (= tokens processed so far).
  virtual uint32_t position() const = 0;
  // Runs rows.size() rows (see the file comment). `sampling` selects greedy or keyed sampling; with sampling, row r
  // draws its token with the random stream of position p0 + r + 1, so the result does not depend on the drafts.
  virtual VerifyResult verify(std::span<const uint32_t> rows, const SamplingParams& sampling) = 0;
  // The features of the rows of the last verify() call.
  virtual RowFeatures features() const = 0;
  // The next verify() call will start at position() with these sampling settings, but not yet: the verifier may use the time (the host is waiting for a drafter) to get ready, e.g. record
  // command buffers. It must not touch the card, and it may not change what verify() returns.
  virtual void prepare(const SamplingParams& sampling) { (void)sampling; }
  // One line of statistics about the verifier's own work since the last call (RUE_ROUND_STATS); empty when it has none.
  virtual std::string report() { return {}; }
};

struct Proposal {
  std::vector<uint32_t> tokens;      // proposed tokens for positions pos + 1, pos + 2, ...
  std::vector<float> confidence;     // per token, in [0, 1]: the drafter's own estimate (calibrated or not; the policy bins it)
  std::vector<float> margin;         // optional, per token: top-1 minus top-2 logit of the drafter's step (MTP; statistics and the margin gate)
  uint32_t match_len = 0;            // copy drafter: length of the matched suffix that produced the proposals (the policy bins it; confidence is then left empty)
  double gpu_us = 0.0;
};

class Drafter {
 public:
  virtual ~Drafter() = default;
  virtual std::string name() const = 0;                    // "mtp", "dflash2", "copy"
  virtual uint32_t max_proposals() const = 0;
  // The model committed `tokens.size()` rows: row r held token tokens[r] at position p0 + r and its features are in
  // slot r of `f`. Called once per round, in order, without gaps (also for rows read as part of the prompt).
  virtual void commit(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) = 0;
  // Up to k proposals for the positions after `anchor` (the token that will be row 0 of the next round, at position
  // pos). Must not change what a later commit() or propose() returns (proposals are provisional).
  virtual Proposal propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) = 0;
  // The sequence was cut back or replaced: forget everything from position `pos` on (0 = everything).
  virtual void truncate(uint32_t pos) = 0;

  // ---- hand-over between a verification pass and the next forecast (the round loop's use; the defaults make a drafter behave as if none of this existed)
  // Same as commit(), but the drafter may keep the work back and do it together with the propose() that follows (one submit instead of two), as long as it has done it before
  // the next verification pass overwrites the feature slots of `f`: the round loop calls settle() before every verify() and when generate() ends.
  virtual void commit_lazy(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) { commit(p0, tokens, f); }
  // Starts, without waiting for it, the work the propose() of this anchor will need (pending commit and forecast on the card), so that the host can do its own bookkeeping meanwhile.
  // propose() with the same anchor, pos and k then only waits and reads the result. Returns true when something was started. A drafter that cannot start work early returns false.
  virtual bool prelaunch(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams& sampling) { (void)anchor; (void)pos; (void)k; (void)sampling; return false; }
  // The next round will not call this drafter's propose(): start what commit_lazy() kept back on the card without waiting for it (settle() waits). The host then overlaps its own
  // work (the callback, the other drafter's forecast) with it.
  virtual void commit_async() {}
  // Everything kept back by commit_lazy() / prelaunch() is finished (the card has stopped using the feature slots and the drafter's state is complete).
  virtual void settle() {}
};

// Switches of the hand-over between the drafter and the verifier (env RUE_HANDOVER, a sum of the bits; default kHandoverDefault, 0 = none of them):
//   1  the commit of the DFlash2 drafter (the inject of the committed rows) is submitted together with the forecast that follows it
//   2  the verification window's command buffers for the likely next widths are re-recorded on a helper thread while the forecast runs
//   4  the forecast is submitted before the round's statistics and the client's callback, so that they overlap with it
//   8  the same merge for the MTP drafter (catch-up passes and chain in one submit)
//   bits 8-11 (256 x n): how many widths the helper of bit 2 records ahead (default 4)
inline constexpr unsigned kHandoverMerge = 1, kHandoverRerecord = 2, kHandoverPrelaunch = 4, kHandoverMtp = 8;
inline constexpr unsigned kHandoverDefault = kHandoverMerge | kHandoverRerecord | kHandoverPrelaunch | kHandoverMtp;
inline std::atomic<unsigned>& handover_state() {
  static std::atomic<unsigned> v{[] {
    const std::string e = env_str("RUE_HANDOVER");
    return e.empty() ? kHandoverDefault : static_cast<unsigned>(std::stoul(e));
  }()};
  return v;
}
inline unsigned handover_flags() { return handover_state().load(std::memory_order_relaxed); }

}  // namespace rue::engine
