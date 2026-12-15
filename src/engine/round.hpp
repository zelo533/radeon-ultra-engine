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

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "engine/api.hpp"

namespace rue::engine {

// Rows a window can hold: 1..8 exact widths; wider buckets (12, 16, 24, 32) are for copy runs.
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
  // Position of the anchor of the next call (= tokens processed so far).
  virtual uint32_t position() const = 0;
  // Runs rows.size() rows (see the file comment). `sampling` selects greedy or keyed sampling; with sampling, row r
  // draws its token with the random stream of position p0 + r + 1, so the result does not depend on the drafts.
  virtual VerifyResult verify(std::span<const uint32_t> rows, const SamplingParams& sampling) = 0;
  // The features of the rows of the last verify() call.
  virtual RowFeatures features() const = 0;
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
};

}  // namespace rue::engine
