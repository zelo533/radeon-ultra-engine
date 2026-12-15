// Radeon Ultra Engine, engine: the reference Verifier.
//
// SequentialVerifier implements the Verifier interface of round.hpp with PLAIN steps: row 0 is run; row r + 1 is run only if the model's token after row r equals
// rows[r + 1]. So the committed rows and their tokens are, by construction, what plain decode gives, and nothing is ever rolled back (a row that is not run
// leaves no trace). Each row costs one plain step, so there is NO speed-up: this verifier is the ORACLE the window verifier is tested against, and the fallback.
//
// It provides RowFeatures::r_final: with GpuCoreOptions::features the plan's tail stage copies the residual streams after block 39 of every step into slot
// `feature_slot` of the core's feature buffer; verify() sets the slot to the row index, so slot r of RowFeatures::r_final belongs to row r of the call.
// RowFeatures::taps stays 0. What the plan would need for DFlash2: five more copies per row, the `x` buffer of the attention hyper-connection read (hc_up, f32 2048)
// of blocks 20, 24, 28, 32 and 36 (docs/TAPS.md), to slots [r][0..4] of a taps buffer (the same slot-word mechanism: a second copy dispatch per tapped block, +5 dispatches
// in stages that exist anyway), about 40 KB per row.
//
// Sampling: the head path is chosen like the plain loop of gpu_engine.cpp. Supported (draws that depend only on seed, position, the counts of the generated tokens and the logits
// of the row, so a draft never changes a draw): greedy, keyed Gumbel over the full vocabulary, the K-list head (HeadMode::KTop: top-k 1..32, top-p of the kept entries,
// presence / frequency / repetition penalties; with penalties top-k <= 25 so that the drafts of a window of 8 fit the 32-entry lists). NOT supported: top-k above those limits,
// top-p without top-k, penalties without a top-k (the CPU sampler's state would have to follow the rounds); `supports()` says which, the engine then runs plain decode.
#pragma once

#include "engine/gpu_core.hpp"
#include "engine/round.hpp"

namespace rue::engine {

// How the head draws the tokens of a request (the decision gpu_engine.cpp's generate() takes), and the HeadMode / HeadSampling that go with it.
struct HeadChoice {
  enum class Path { Greedy, GumbelFull, GumbelK, GumbelTopP, Cpu } path = Path::Greedy;
  HeadSampling hs;                           // for Gumbel paths
  HeadMode mode = HeadMode::Greedy;          // the head mode of a step that draws a token (Greedy / KTop / Logits)
  bool penalties = false;                    // GumbelK: counts of the generated tokens matter (GpuCore::pen_add after every emitted token)
  bool on_card() const { return path != Path::Cpu && path != Path::GumbelTopP; }   // a verifier can handle it
};
HeadChoice choose_head(const SamplingParams& sampling);

// One PLAIN step with the head of `choice` (Greedy / keyed / K-list): the token the request's sampling draws for the position after `token`, including the exact slow path when the
// K-list head cannot decide, the penalty counts and the statistics. The plain stream every exactness test compares the windows with. Not for the CPU-sampled forms (Logits mode).
// `sr`, when given, receives the step's result. The caller resets the counts (GpuCore::pen_reset) at the start of a generate() call and has set_sampling(choice.hs).
uint32_t plain_token(GpuCore& core, uint32_t token, const HeadChoice& choice, StepResult* sr = nullptr);

class SequentialVerifier final : public Verifier {
 public:
  explicit SequentialVerifier(GpuCore& core);   // core must have been built with GpuCoreOptions::features for features() to be meaningful
  // GpuCore::pen_add of every token verify() returns is done by the verifier; the CALLER resets the counts (GpuCore::pen_reset) at the start of a generate() call.

  static bool supports(const SamplingParams& sampling) { return choose_head(sampling).on_card(); }

  uint32_t max_rows() const override;
  uint32_t position() const override { return core_.pos(); }
  VerifyResult verify(std::span<const uint32_t> rows, const SamplingParams& sampling) override;
  RowFeatures features() const override;

  // Not a window: the rows cost what plain steps cost. The round loop prices rounds with this.
  bool is_window() const { return false; }
  // Per-call measurements (microseconds): the sum of the GPU waits of the rows that ran, host time of submit / record in them.
  struct Timing {
    double wait_us = 0, host_us = 0;
    uint32_t rows_run = 0;
  };
  const Timing& last_timing() const { return timing_; }

 private:
  GpuCore& core_;
  Timing timing_;
};

}  // namespace rue::engine
