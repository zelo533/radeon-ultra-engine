// Radeon Ultra Engine, engine: the round loop. Sits between Session::generate and the Verifier / Drafter interfaces of round.hpp.
//
// One round (docs/DESIGN-windows.md 1, 5, 8):
//   proposals   the drafters the policy asked for propose from the anchor (the token the model has not processed yet): MTP chain, copy automaton
//   decision    Policy::decide prices every cut k with the cost table and the calibrated acceptance (the margin gate is in the MTP offer); the cut is then limited by what
//               plain decode would still have done: max_tokens (rows <= tokens left), the context (rows <= cells left), and a draft that is a stop token is never verified
//   verify      rows = [anchor, d1 .. dk] through the Verifier; the result is the committed rows and the model's token after each
//   commit      every drafter is told the committed rows and their features (it keeps its own state exact; also when the policy did not use it)
//   deliver     the emitted tokens go to the callback in one call (nothing after a stop token); content gets them; the regime follows the token stream
//   observe     statistics, policy update
//
// THE RULE (round.hpp): drafts never change the output. The loop keeps the session state identical to what plain decode leaves behind: the stop token is neither
// delivered nor appended (the device has processed exactly the content), at most max_tokens tokens are emitted (rows <= tokens left), the context bound is the plain loop's.
//
// `fixed_k` (test hook): bypass the policy, verify up to fixed_k drafts of the first drafter that offers any (the cut still obeys the rules above).
#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "draft/policy.hpp"
#include "engine/round.hpp"

namespace rue::engine {

struct RoundOptions {
  std::string draft = "none";   // none | mtp | dflash2 | copy | auto (which drafters the policy may use); "all" = every drafter present, forced (tests and measurements)
  // Which MODEL drafter (MTP chain or DFlash2 block) proposes in a round. "" = by mode: mtp -> MTP, dflash2 -> DFlash2, auto / all -> by regime: MTP inside the reasoning block (thinking text: its acceptance
  // is what limits, the MTP chain costs 0.5 ms against 0.85), and in an answer DFlash2 or MTP by the text (AnswerSwitch in round_loop.cpp: DFlash2 while it earns its round, 4 to 6 tokens per round on code and
  // edits; MTP on prose, about 2), whichever of the two exists. Overrides (tests, measurements, env RUE_DRAFT_RULE): "mtp" | "dflash2" force one; "alternate" = DFlash2 in even rounds, MTP in odd ones
  // (exercises both in one run); "adaptive" = the policy's own rate-based choice with exploration (Policy::next_drafter); "regime-old" = the earlier default: MTP in every request that samples.
  std::string model_rule;
  bool lambda_rule = true;      // the policy's cut of MTP offers maximises E - lambda ms (PolicyConfig::lambda_rule); false selects the plain ratio E / ms per round (env RUE_POLICY_LAMBDA=0 sets both rules)
  bool lambda_rule_dflash2 = false;   // the same for DFlash2 offers: the plain ratio is the default (replay on 33 texts and the card: +1.5 to +4 %); env RUE_POLICY_LAMBDA=1 selects E - lambda ms
  // A model drafter that the rule does not use in this request is not told about the committed rows: rule "dflash2" or "mtp" with both resident, or the default rule in a request that starts in
  // the answer (reasoning off: the draft block stays idle until the model opens a reasoning block). That saves its commit (142 us of an 8.6 ms round on code: 1.2 to 1.4 % of the speed) but leaves holes in its cache;
  // the round loop records where (idle_hole_from) and the session reads those rows again instead of reusing them. Off by default (env RUE_DRAFT_SKIP_IDLE_COMMIT=1).
  bool skip_idle_commit = false;
  // Measurement: DFlash2 is not told about the rows of the reasoning block (its ring then holds stale cells when the answer starts): what its commit costs inside the block, and what the answer pays for it.
  bool skip_d2_in_think = false;
  // The default rule gives an answer to DFlash2 or MTP by the text (AnswerSwitch in round_loop.cpp): `answer_lo` / `answer_hi` = tokens per round of DFlash2 below / above which the answer goes to MTP /
  // comes back, `answer_alpha` the weight of a round in the average. answer_switch off: every answer to DFlash2.
  bool answer_switch = true;
  double answer_lo = 2.4, answer_hi = 3.0, answer_alpha = 0.05;
  double d2_cut = 0.0;          // > 0: a DFlash2 offer ends before its first proposal with a confidence below this (an experiment: the policy's own cut by cost and calibrated acceptance is the default)
  int mtp_depth = 0;            // chain depth asked of the MTP drafter; 0 = by regime (thinking 3, answer 4)
  int fixed_k = 0;              // > 0: bypass the policy (tests, acceptance measurements)
  bool gate = true;             // margin gate on MTP offers (set in the drafter; kept here for reports)
  // The cost table the policy prices rounds with. A window verifier is priced with the window model (plain step + per added row); the sequential verifier is
  // priced with it too when drafting is FORCED (draft = mtp | copy), so that the decisions are the ones a window would take; the engine never drafts with the
  // sequential verifier under `auto`.
  // `measured` (default): verify_ms[band][W] are the GPU times of the window verifier measured on the card (rue-wintest --mode cost, tools/window/cost_table.py),
  // widths 1..8, with a linear extension for the widths a window never has. Off (the experiments RUE_DRAFT_PLAIN_MS / RUE_DRAFT_ROW_MS): the model plain_ms + per_row_ms (W - 1) + band_extra_ms.
  bool measured = true;
  double plain_ms = 4.30;
  double per_row_ms = 0.75;
  double host_ms = 0.112;                              // host time of a round outside the card: rows, re-record, submit, fence (rue-wintest cost: wall - GPU, median)
  double band_extra_ms[4] = {0.0, 0.2, 0.2, 0.25};   // added to every window of the context bands < 2K, 2-16K, 16-64K, > 64K (the sparse attention path above 2,051 tokens)
  double mtp_catchup_ms = 0.102;                       // catch-up round (55 us) + the fixed part of a chain (46 us), rue-roundtest --mode cost
  double mtp_step_ms = 0.147;                          // one chain step
  double d2_ms = 0.92;                                 // DFlash2: commit (inject of the committed rows, own submit) + forecast (rue-roundtest / RUE_ROUND_STATS)
  std::string cost_json;        // a CostTable JSON file overrides the model
  uint64_t seed = 1;
  std::string trace_path;       // env RUE_ROUND_TRACE: one line per round with a model offer (regime, drafter, rows verified, n_acc, the offer's confidences and its known match length), for offline replays of cut rules
};

// The window cost model as a policy table (verify_ms[band][W] = plain + (W - 1) per_row, bands 1..3 add the sparse-attention extra of the design).
draft::CostTable make_window_cost_table(const RoundOptions& o);

struct RoundStats {
  uint64_t requests = 0, rounds = 0, tokens = 0;                // tokens = emitted (delivered + a stop token that ended a request)
  uint64_t plain_rounds = 0;                                    // rounds with no draft
  uint64_t drafts_verified = 0, drafts_accepted = 0;            // drafted tokens put to the model / accepted
  uint64_t rounds_by_drafter[draft::kNumDrafters] = {};         // rounds whose drafts came from this drafter (hybrid counts for the model drafter)
  uint64_t offered_at[34] = {}, accepted_at[34] = {};           // by 1-based depth j: rounds in which draft j was verified (all earlier accepted), and accepted
  uint64_t rows_hist[34] = {};                                  // verify calls by rows
  uint64_t rounds_by_regime[draft::kNumRegimes] = {}, tokens_by_regime[draft::kNumRegimes] = {};
  // calibration of the model drafters' confidences: per drafter and confidence bin (8 bins of 0.125) and per 1-based position, the proposals whose outcome the round knew (every offered proposal
  // up to the first one that differs from the model's token, whether it was verified or not) and how many equalled it
  uint64_t cal_seen[draft::kNumDrafters][8] = {}, cal_hit[draft::kNumDrafters][8] = {};
  uint64_t pos_seen[draft::kNumDrafters][8] = {}, pos_hit[draft::kNumDrafters][8] = {};
  uint64_t offers[draft::kNumDrafters] = {};                    // proposal sets produced (propose() calls that returned tokens)
  double verify_us = 0, verify_gpu_us = 0;                      // wall / card wait of verify()
  double commit_us[draft::kNumDrafters] = {};                   // wall of commit() per drafter (index draft::kMtp, kDflash2, kCopy)
  double propose_us[draft::kNumDrafters] = {};                  // wall of propose() per drafter
  double decide_us = 0;                                         // policy decide + observe
  double deliver_us = 0;                                        // callback and bookkeeping
  double total_us = 0;                                          // wall of the rounds
  double tokens_per_round() const { return rounds ? double(tokens) / double(rounds) : 0.0; }
  // One block of text: rounds, tokens per round, drafts accepted, acceptance by depth, rows histogram, wall time per part of a round (us per round). `tag` heads the lines.
  std::string report(const std::string& tag) const;
};

class RoundLoop {
 public:
  struct Hooks {
    std::function<bool(int32_t)> is_stop;                       // end-of-generation token
    std::function<bool(const SamplingParams&)> supports;        // this sampling can be verified in rounds (empty = yes)
    int32_t think_open = -1, think_close = -1;                  // marker token ids of the reasoning block (-1 = unknown)
  };
  // `mtp`, `dflash2`, `copy` may be null. The drafters are not owned.
  RoundLoop(Verifier& verifier, Drafter* mtp, Drafter* dflash2, Drafter* copy, const RoundOptions& opts, const draft::CostTable& costs, Hooks hooks);

  bool supports(const SamplingParams& s) const { return !hooks_.supports || hooks_.supports(s); }

  // The session holds `content` (prompt + tokens so far; the last token is the anchor: the model has processed content.size() - 1 positions, which must equal
  // verifier.position()). Emits up to max_tokens tokens, appending them to `content` (not a stop token). Same contract as Session::generate.
  GenerateResult generate(const SamplingParams& sampling, int max_tokens, std::vector<int32_t>& content, int ctx,
                          const std::function<bool(std::span<const int32_t>)>& on_tokens);

  // Tells every drafter about rows the model processed outside a round (plain steps of the engine).
  void commit_rows(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f, bool lazy = false);
  void commit_rows(uint32_t p0, std::span<const uint32_t> tokens) { commit_rows(p0, tokens, verifier_.features()); }
  // Every drafter has finished what it kept back (round.hpp: Drafter::settle).
  void settle();
  void truncate(uint32_t pos);
  // First position whose rows a drafter did not get (skip_idle_commit) and that is still part of the live sequence; UINT32_MAX = none. The session must not reuse the live sequence past it: the
  // drafter's cache holds stale cells there, so the rows are read again (a cut at or below it, truncate(), forgets the holes).
  uint32_t idle_hole_from() const { return idle_hole_from_; }
  // Measurement hook: env RUE_ROUND_OVERRIDE = a file of `key value` lines (rule, lambda, lambda_dflash2, skip_idle_commit, skip_d2_in_think, mtp_depth, answer_switch, answer_lo, answer_hi, answer_alpha) that replaces those options for every request that starts after the
  // file changed; it lets one server measure two settings alternately.
  Verifier& verifier() { return verifier_; }
  void set_drafter(int kind, Drafter* d) { drafters_[kind] = d; }   // tests: replace a slot (kMtp, kDflash2, kCopy)

  const RoundStats& stats() const { return stats_; }
  void reset_stats() { stats_ = RoundStats{}; }
  const draft::CostTable& costs() const { return costs_; }
  draft::CostTable& costs() { return costs_; }
  const RoundOptions& options() const { return opts_; }
  RoundOptions& options() { return opts_; }
  // Totals of the last generate() call.
  int last_drafted() const { return last_drafted_; }
  int last_accepted() const { return last_accepted_; }

 private:
  Verifier& verifier_;
  Drafter* drafters_[draft::kNumDrafters] = {nullptr, nullptr, nullptr};
  RoundOptions opts_;
  draft::CostTable costs_;
  Hooks hooks_;
  RoundStats stats_;
  int last_drafted_ = 0, last_accepted_ = 0;
  uint32_t idle_hole_from_ = UINT32_MAX;
  bool skip_commit_[draft::kNumDrafters] = {false, false, false};   // drafters commit_rows leaves alone for the current request (RoundOptions::skip_idle_commit)
};

// The round loop of a GPU engine made with a drafter (EngineOptions::draft != none), for tools: statistics and options. nullptr when the engine does not draft.
class Engine;
RoundLoop* gpu_engine_rounds(Engine& e);

}  // namespace rue::engine
