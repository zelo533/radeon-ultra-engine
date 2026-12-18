// The adaptive drafting policy (docs/DESIGN-windows.md section 8) as pure host code: no model, no GPU, no clock. Everything is a
// function of (offered proposals, their outcomes, a cost table), so the same code runs in the engine's round loop and in the
// offline replay (rue-policy-replay) on recorded traces.
//
//   CostTable        ms per verify window of W rows by context band, ms per drafter run; built from the design's cost model
//                    (docs/DESIGN-windows.md 10, parameters editable) or loaded from measured numbers (JSON) - the interface for
//                    dropping real GPU costs in later
//   AcceptStats      calibrated conditional acceptance P(proposal j accepted | 1..j-1 accepted) by drafter, regime, confidence bin
//                    (or copy match-length bin) and position, with decay and a prior (8.1); updated along the accepted prefix plus
//                    the first rejected proposal only
//   Policy           decide(): which drafter's proposals to verify and how many (k = 0: plain step); plain fallback with hold and
//                    probe; next_drafter(): who runs in the next submit (epsilon-greedy on tokens/ms per regime); copy-window ramp
//
// Vocabulary: a ROUND = one verify window of W = k + 1 rows (anchor + k proposals) followed (in the same GPU submit) by the model
// drafter that produces the proposals of the NEXT round. Emitted tokens of a round = n_acc + 1.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace rue::draft {

enum Drafter : int { kMtp = 0, kDflash2 = 1, kCopy = 2, kNumDrafters = 3 };
enum Regime : int { kThink = 0, kCode = 1, kProse = 2, kNumRegimes = 3 };
const char* drafter_name(int d);
const char* regime_name(int r);

constexpr int kMaxRows = 32;         // widest window
constexpr int kBands = 4;            // context bands: < 2K, 2-16K, 16-64K, > 64K tokens
int band_of(int64_t ctx_len);
// widths with their own command buffer (docs/DESIGN-windows.md 4.8): 1..8 exact, then 12, 16, 24, 32. A window of W rows runs
// (and costs) as the smallest of them that is >= W.
int width_bucket(int rows);

// ---- cost model -----------------------------------------------------------------------------------------------------------
// docs/DESIGN-windows.md 10:  t_verify(W) = plain + (W-1) m_fix + (U(W) - 8) (E_gu / rate_gu + E_dn / rate_dn)
//                                           + head_full_ms [1 - (1-p)^W - p]
// U(W) = distinct routed experts per layer among W rows: 8 + u_a (W-1)^u_b, or the measured table u_table (index W) when given.
struct CostModelParams {
  double plain_ms = 4.0;               // plain decode step (verify of 1 row)
  double m_fix = 0.37;                 // per added column, everything except the expert-union growth
  double gu_rate = 520.0, dn_rate = 480.0;   // GB/s for gate/up and down expert reads
  double expert_gu_mb = 267.5 / 8.0;   // bytes of ONE extra expert of every layer (gate + up / down), MB (docs/FORMATS.md)
  double expert_dn_mb = 165.0 / 8.0;
  double u_a = 5.5, u_b = 0.74;        // U(W) fit
  std::vector<double> u_table;         // optional measured U(W), index W (u_table[1] = 8); overrides the fit where present
  double fallback_p = 0.03, head_full_ms = 0.55;   // two-stage head fallback probability per column and cost
  double mtp_step_ms = 0.22, mtp_catchup_ms = 0.25;
  double dflash2_ms = 1.2;             // inject + forecast of one round
  double host_ms = 0.03;               // host + idle gap per round
  double band_extra_ms[kBands] = {0.0, 0.2, 0.2, 0.25};   // sparse-attention path above 2,051 tokens (review F4 item 1)
  double u_of(int w) const;
};

struct CostTable {
  double verify_ms[kBands][kMaxRows + 1] = {};      // [band][rows] verify of `rows` rows (index 0 unused)
  double draft_fixed_ms[kNumDrafters] = {};         // drafter cost independent of depth (MTP catch-up, DFlash2 whole round, copy 0)
  double draft_step_ms[kNumDrafters] = {};          // per chain step (MTP draft rows)
  double host_ms = 0.03;
  std::string name;

  double verify(int band, int rows) const { return verify_ms[band][width_bucket(rows)]; }
  double plain_ms(int band) const { return verify_ms[band][1] + host_ms; }
  double draft_ms(int drafter, double steps) const { return draft_fixed_ms[drafter] + draft_step_ms[drafter] * steps; }

  static CostTable from_model(const CostModelParams& p);
  std::string to_json() const;
  static CostTable from_json(const std::string& s);   // throws rue::Error
};

// ---- acceptance statistics -----------------------------------------------------------------------------------------------
constexpr int kConfBins = 8;
constexpr int kPosBuckets = 16;
int conf_bin(double conf);               // floor(8 conf), clamped to 0..7
int copy_len_bin(int match_len);         // 8-15 -> 0, 16-31 -> 1, 32-63 -> 2, 64+ -> 3 (shorter: -1)
int pos_bucket(int pos1);                // 1-based proposal position -> 0..15

// A table of calibrated acceptance P(proposal j accepted | 1..j-1 accepted) of one model drafter by regime, confidence bin and position (1..kPriorPos; later positions use the last column), measured
// offline on recorded texts. `set[r]` = the regime has values. Used as the PRIOR of the cell (bin, position): the live statistics move away from it with weight `weight` observations.
constexpr int kPriorPos = 8;
struct PriorTable {
  bool set[3] = {false, false, false};
  float p[3][kConfBins][kPriorPos] = {};
};

class AcceptStats {
 public:
  AcceptStats();
  // prior conditional acceptance per (drafter, regime) and for copy per length bin (design 10.1: DFlash2 code .893 think .60,
  // MTP code .925 think .72, copy .90 .95 .97 .985)
  void set_prior(int drafter, int regime, double c) { prior_[drafter][regime] = c; }
  void set_copy_prior(int bin, double c) { copy_prior_[bin] = c; }
  // A drafter whose confidences are calibrated (DFlash2: the hit rate of a proposal is close to the bin it falls in, measured on the card): the prior of a confidence bin is the
  // bin's own value instead of the (drafter, regime) constant, so that a rare low-confidence proposal is not assumed to be as good as the drafter's average one.
  void set_conf_prior(int drafter, bool on) { conf_prior_[drafter] = on; }
  static double conf_bin_prior(int bin);   // prior hit rate of confidence bin `bin`
  // A calibrated table replaces the bin's own prior and the pooling over positions for this (drafter, regime): p = (hits + weight x table) / (seen + weight) per cell.
  void set_prior_table(int drafter, const PriorTable& t, double weight);
  void set_decay(double d) { decay_ = d; }
  void set_prior_weight(double w) { w_ = w; }

  // calibrated P(accept proposal at `pos1` | all earlier accepted). `bin` = conf_bin for model drafters, copy_len_bin for copy.
  // Hierarchical shrinkage with prior weight w: cell (bin, position) -> bin (all positions) -> (drafter, regime) -> prior constant
  // (copy: the bin level shrinks to the prior of its length bin).
  double p(int drafter, int regime, int bin, int pos1) const;

  // One observed proposal: hit = accepted. The caller walks the accepted prefix plus the first rejected proposal.
  void add(int drafter, int regime, int bin, int pos1, bool hit);
  void end_round(int drafter, int regime);   // apply the decay once per round in which the drafter produced proposals

  double seen(int drafter, int regime) const { return all_s_[drafter][regime]; }

 private:
  struct Cell { float h = 0, s = 0; };
  Cell cell_[kNumDrafters][kNumRegimes][kConfBins][kPosBuckets];
  Cell bin_[kNumDrafters][kNumRegimes][kConfBins];     // pooled over positions
  double all_h_[kNumDrafters][kNumRegimes] = {}, all_s_[kNumDrafters][kNumRegimes] = {};
  double prior_[kNumDrafters][kNumRegimes];
  double copy_prior_[4];
  bool conf_prior_[kNumDrafters] = {false, false, false};
  PriorTable table_[kNumDrafters];
  double table_w_[kNumDrafters] = {0, 0, 0};
  double decay_ = 0.97, w_ = 6.0;
};

// ---- the policy --------------------------------------------------------------------------------------------------------------
struct Proposals {
  int drafter = kMtp;
  std::vector<int32_t> tok;          // proposed tokens for positions anchor+1 ...
  std::vector<float> conf;           // model drafters: confidence of each proposal in [0,1] (empty = unknown -> bin 3)
  int copy_len = 0;                  // copy drafter: match length of the match that produced them
};

struct PolicyConfig {
  double decay = 0.97, prior_weight = 6.0;
  double prior_c[kNumDrafters][kNumRegimes]   /* [drafter][regime: think, code, prose] */ = {{0.72, 0.925, 0.72}, {0.60, 0.893, 0.60}, {0.9, 0.9, 0.9}};
  double copy_prior[4] = {0.90, 0.95, 0.97, 0.985};
  bool conf_prior[kNumDrafters] = {false, true, false};   // calibrated confidences: the bin's own prior (AcceptStats::set_conf_prior); MTP's margin-derived confidence is learned per bin from the constant
  bool enabled[kNumDrafters] = {true, true, true};
  int mtp_depth = 4;                 // chain steps the MTP drafter runs per round (its cost in the rate)
  int dflash2_rows = 7;              // proposals of one DFlash2 block
  int copy_min_len = 8, copy_max = 127;
  int copy_cap_start = 16, copy_cap_max = 32;   // window cap of the first wide copy window, then after a fully accepted one
  // Windows above 8 rows only behind a match of at least this length: shorter matches break off early and the added rows are wasted (rue-copy-study on recorded agent sessions: 16 rows everywhere
  // -0.15 % over a session, from 24 tokens on +0.2 %; whole-file rewrites +17 % in both forms). No effect while the window cap is 8.
  int copy_wide_min_len = 24;
  // plain fallback (Cascade test-and-set): 8 rounds below 1.02 x plain -> 16 plain rounds -> probe
  double plain_margin = 1.02;
  int bad_rounds = 8, hold_rounds = 16;
  bool use_plain_fallback = true;
  // drafter choice
  double eps_floor = 1.0 / 64.0, eps_scale = 32.0;
  double rate_alpha = 0.05;          // EWMA weight of a round in the tokens and ms averages behind a drafter's rate
  uint64_t seed = 1;
  // skip the model drafter in the submit after `copy_streak_needed` fully accepted copy windows (saves its cost; if the next anchor
  // has no copy match the next round is a plain step)
  bool skip_model_on_copy_streak = true;
  int copy_streak_needed = 2;
  bool allow_hybrid = true;          // a copy continuation extends model proposals that agree with it
  // The cut k of MTP offers maximises E(k) - lambda ms(k), lambda = the tokens per ms the loop achieves with this model drafter (its rate EWMA): the rule that maximises the long-run rate sum(E) / sum(ms)
  // of a renewal process; false = the plain ratio E / ms of the round, which prefers shorter windows when a round starts with doubtful proposals. For DFlash2 offers the ratio measured better
  // (lambda_rule_dflash2 below), for MTP offers the two are within 0.6 % in replay.
  bool lambda_rule = true;
  // The lambda of that rule is lambda_scale x the achieved rate (1 = the renewal-reward value; smaller values cut later, 0 verifies every proposal). Ignored by the ratio rule.
  double lambda_scale = 1.0;
  // DFlash2 offers: the same rule with its own switch. The plain ratio is the default for them (replay: +1.4 % code, +2.6 % thinking, +4 % sampled code of the benchmark requests, +3 to +5 % over
  // 33 recorded texts; the card agreed in an interleaved A/B).
  bool lambda_rule_dflash2 = false;
  double ratio_scale = 1.0;          // without the lambda rule: lambda = ratio_scale x the round's best ratio E / ms (1 = the plain ratio rule)
  // Calibrated acceptance tables of the model drafters (null = the bin's own prior) and their weight in observations. Not used by the engine: on held-out texts they did not hold (replay), but rue-policy-sweep builds and tests them.
  const PriorTable* prior_table[kNumDrafters] = {nullptr, nullptr, nullptr};
  double prior_table_weight = 24.0;
};

struct Decision {
  int drafter = -1;                  // -1 = plain step
  int k = 0;                         // proposals verified (window = k + 1 rows)
  bool hybrid = false;               // model proposals extended by the copy continuation
  double exp_tokens = 1.0;           // expected tokens emitted this round
  double round_ms = 0.0;             // priced round (verify + draft of the next submit + host)
  double rate = 0.0;                 // exp_tokens / round_ms
  double plain_rate = 0.0;
  bool had_offers = false;
  bool below_plain = false;          // best k >= 1 rate < plain_margin x plain rate
  bool hold = false;                 // plain because of the fallback hold
  std::vector<int32_t> tokens;       // the proposals to verify (k of them; hybrid: the merged list)
  std::vector<float> conf;
};

class Policy {
 public:
  Policy(const PolicyConfig& cfg, const CostTable& costs);

  // Choose the drafter and the cut k for this round. `offers` = what exists at the anchor (the model drafter that ran in the previous
  // submit, and the copy drafter's query; either may be missing).
  Decision decide(const std::vector<Proposals>& offers, int64_t ctx_len, int regime);

  // Outcome of the round. `emitted` = the tokens the round emitted after the anchor (n_acc + 1 of them; the last is the verify row's own).
  // Updates acceptance statistics of EVERY offer along the part of its proposals the emitted tokens decide (the copy drafter and
  // unused offers are evaluated for free: the truth is known), the fallback counters, the copy ramp and the drafter rates.
  void observe(const std::vector<Proposals>& offers, const Decision& d, int n_acc, const std::vector<int32_t>& emitted, int64_t ctx_len,
               int regime, double measured_round_ms = -1.0);

  // The model drafter to run in the next submit: kMtp, kDflash2 or -1 (none: hold, copy streak, nothing enabled).
  int next_drafter(int regime, int64_t ctx_len);
  // True while the policy runs no model drafter at all (plain-fallback hold, or a streak of fully accepted copy windows): the caller that picks the drafter by its own rule honours it.
  bool model_suspended() const { return hold_left_ > 0 || (cfg_.skip_model_on_copy_streak && copy_streak_ >= cfg_.copy_streak_needed); }

  // Expected tokens of proposals, E(k) for k = 0..n: 1, 1 + P1, 1 + P1 + P1 P2, ... with the calibrated acceptance.
  std::vector<double> expected_tokens(const Proposals& o, int regime, int copy_len_override = -1) const;

  const AcceptStats& stats() const { return stats_; }
  const CostTable& costs() const { return costs_; }
  CostTable& costs() { return costs_; }
  int rounds() const { return rounds_; }
  int hold_left() const { return hold_left_; }
  int copy_cap() const { return copy_cap_; }
  double drafter_rate(int regime, int drafter) const { return rate_[regime][drafter]; }
  const PolicyConfig& config() const { return cfg_; }

 private:
  double model_draft_ms(int drafter) const;
  double rand01();

  PolicyConfig cfg_;
  CostTable costs_;
  AcceptStats stats_;
  int rounds_ = 0, consec_bad_ = 0, hold_left_ = 0;
  double mtp_steps_ = 4.0;                   // EWMA of the chain rows the MTP drafter actually ran (a margin gate makes it < depth)
  int copy_streak_ = 0, copy_cap_ = 16;
  double rate_[kNumRegimes][kNumDrafters];   // tokens per ms of each drafter, per regime: ratio of the two EWMAs below
  double tok_ew_[kNumRegimes][kNumDrafters], ms_ew_[kNumRegimes][kNumDrafters];
  uint64_t rng_;
};

}  // namespace rue::draft
