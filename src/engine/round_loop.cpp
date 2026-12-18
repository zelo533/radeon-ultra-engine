#include "engine/round_loop.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "common/common.hpp"
#include "draft/suffix.hpp"
#include "engine/anatomy.hpp"

namespace rue::engine {

using draft::kCode;
using draft::kCopy;
using draft::kDflash2;
using draft::kMtp;
using draft::kThink;

draft::CostTable make_window_cost_table(const RoundOptions& o) {
  draft::CostTable t;
  t.name = strf("window model: plain %.3f ms + %.3f ms per added row", o.plain_ms, o.per_row_ms);   // (replaced below when measured)
  if (o.measured) {
    // GPU time of one window pass, all rows of the previous window accepted (the dearest case), RX 7900 XT, stock clocks, greedy, widths 1..8, with the Infinity Cache flag on (its default) and
    // the routing plan of the window kernels. Band 0 = mean of 6 runs of `rue-wintest --mode cost --ctx 800 --kv 2048` in two jobs, band 1 = mean of 3 runs at 8,000 tokens (--kv 8448);
    // bands 2 and 3 repeat band 1 (not measured)
    static const double kMs[2][8] = {{3.736, 4.490, 5.074, 5.667, 6.198, 6.694, 7.258, 7.908}, {3.929, 4.757, 5.490, 6.121, 6.771, 7.461, 8.050, 8.582}};
    // Rows 9..16 (windows above the default width, WindowVerifier max_width): the measured cost of each added row over the 8-row pass, same runs and settings as the rows above
    // (`rue-wintest --mode cost --wmin 8 --wmax 16`: the 8-row pass of the same run subtracted; mean of 2 runs at 800 and at 8,000 tokens). Above 16 rows the table continues with the slope of the last four measured rows.
    static const double kWide[2][8] = {{0.979, 1.607, 2.445, 3.053, 3.921, 4.493, 5.285, 5.960}, {0.916, 1.614, 2.436, 3.192, 4.154, 4.860, 5.732, 6.459}};
    t.name = "rue window verifier, measured (rue-wintest --mode cost)";
    for (int b = 0; b < draft::kBands; ++b) {
      const double* m = kMs[b == 0 ? 0 : 1];
      const double* x = kWide[b == 0 ? 0 : 1];
      const double wide_slope = (x[7] - x[3]) / 4.0;
      for (int w = 1; w <= draft::kMaxRows; ++w) t.verify_ms[b][w] = w <= 8 ? m[w - 1] : w <= 16 ? m[7] + x[w - 9] : m[7] + x[7] + wide_slope * (w - 16);
    }
  } else {
    for (int b = 0; b < draft::kBands; ++b)
      for (int w = 1; w <= draft::kMaxRows; ++w) t.verify_ms[b][w] = o.plain_ms + o.per_row_ms * (w - 1) + o.band_extra_ms[b];
  }
  t.draft_fixed_ms[kMtp] = o.mtp_catchup_ms;
  t.draft_step_ms[kMtp] = o.mtp_step_ms;
  t.draft_fixed_ms[kDflash2] = o.d2_ms;
  t.host_ms = o.host_ms;
  return t;
}

std::string RoundStats::report(const std::string& tag) const {
  const double R = double(std::max<uint64_t>(rounds, 1));
  std::string o = strf("[%s] rounds %llu (plain %llu), tokens %llu = %.3f per round; drafts verified %llu accepted %llu (%.1f %%)\n", tag.c_str(), (unsigned long long)rounds, (unsigned long long)plain_rounds,
                       (unsigned long long)tokens, tokens_per_round(), (unsigned long long)drafts_verified, (unsigned long long)drafts_accepted,
                       drafts_verified ? 100.0 * double(drafts_accepted) / double(drafts_verified) : 0.0);
  o += strf("[%s] by depth (offered / accepted / rate):", tag.c_str());
  for (int j = 1; j <= 8; ++j)
    if (offered_at[j]) o += strf("  %d: %llu / %llu / %.3f", j, (unsigned long long)offered_at[j], (unsigned long long)accepted_at[j], double(accepted_at[j]) / double(offered_at[j]));
  o += strf("\n[%s] rows per verify:", tag.c_str());
  for (int w = 1; w <= 33; ++w)
    if (rows_hist[w]) o += strf("  %d: %llu", w, (unsigned long long)rows_hist[w]);
  o += strf("\n[%s] rounds by drafter: mtp %llu dflash2 %llu copy %llu (offers: mtp %llu dflash2 %llu copy %llu)", tag.c_str(), (unsigned long long)rounds_by_drafter[draft::kMtp],
            (unsigned long long)rounds_by_drafter[draft::kDflash2], (unsigned long long)rounds_by_drafter[draft::kCopy], (unsigned long long)offers[draft::kMtp],
            (unsigned long long)offers[draft::kDflash2], (unsigned long long)offers[draft::kCopy]);
  o += strf("\n[%s] us per round: total %.0f | verify %.0f (card %.0f) | commit mtp %.1f dflash2 %.1f copy %.1f | propose mtp %.1f dflash2 %.1f copy %.1f | decide %.1f | deliver %.1f | outside verify %.0f\n", tag.c_str(),
            total_us / R, verify_us / R, verify_gpu_us / R, commit_us[draft::kMtp] / R, commit_us[draft::kDflash2] / R, commit_us[draft::kCopy] / R, propose_us[draft::kMtp] / R, propose_us[draft::kDflash2] / R,
            propose_us[draft::kCopy] / R, decide_us / R, deliver_us / R, (total_us - verify_us) / R);
  for (int d = 0; d < draft::kNumDrafters; ++d) {
    if (d == draft::kCopy) continue;
    uint64_t tot = 0;
    for (int b = 0; b < 8; ++b) tot += cal_seen[d][b];
    if (!tot) continue;
    o += strf("[%s] calibration %s, hit rate by confidence bin (seen):", tag.c_str(), draft::drafter_name(d));
    for (int b = 0; b < 8; ++b)
      if (cal_seen[d][b]) o += strf("  %.3f-%.3f: %.3f (%llu)", b / 8.0, (b + 1) / 8.0, double(cal_hit[d][b]) / double(cal_seen[d][b]), (unsigned long long)cal_seen[d][b]);
    o += strf("\n[%s] calibration %s, hit rate by position (seen):", tag.c_str(), draft::drafter_name(d));
    for (int j = 0; j < 8; ++j)
      if (pos_seen[d][j]) o += strf("  %d: %.3f (%llu)", j + 1, double(pos_hit[d][j]) / double(pos_seen[d][j]), (unsigned long long)pos_seen[d][j]);
    o += "\n";
  }
  o += strf("[%s] by regime: code/answer %llu rounds %llu tokens; thinking %llu rounds %llu tokens\n", tag.c_str(), (unsigned long long)rounds_by_regime[draft::kCode], (unsigned long long)tokens_by_regime[draft::kCode],
            (unsigned long long)rounds_by_regime[draft::kThink], (unsigned long long)tokens_by_regime[draft::kThink]);
  return o;
}

RoundLoop::RoundLoop(Verifier& verifier, Drafter* mtp, Drafter* dflash2, Drafter* copy, const RoundOptions& opts, const draft::CostTable& costs, Hooks hooks)
    : verifier_(verifier), opts_(opts), costs_(costs), hooks_(std::move(hooks)) {
  drafters_[kMtp] = mtp;
  drafters_[kDflash2] = dflash2;
  drafters_[kCopy] = copy;
}

void RoundLoop::commit_rows(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f, bool lazy) {
  for (int d = 0; d < draft::kNumDrafters; ++d) {
    if (!drafters_[d] || skip_commit_[d]) continue;
    const double t = now_s();
    if (lazy) drafters_[d]->commit_lazy(p0, tokens, f);
    else drafters_[d]->commit(p0, tokens, f);
    stats_.commit_us[d] += (now_s() - t) * 1e6;
  }
}

void RoundLoop::settle() {
  for (int d = 0; d < draft::kNumDrafters; ++d)
    if (drafters_[d]) drafters_[d]->settle();
}

void RoundLoop::truncate(uint32_t pos) {
  if (pos <= idle_hole_from_) idle_hole_from_ = UINT32_MAX;
  for (int d = 0; d < draft::kNumDrafters; ++d)
    if (drafters_[d]) drafters_[d]->truncate(pos);
}

namespace {
// Which model drafter proposes in an answer when both exist (the default rule). DFlash2 wins on structured text (code, copy-heavy edits: 4 to 6 tokens per round, 5 to 12 % faster than MTP) and
// loses on prose and reasoning-like answers (about 2 tokens per round: MTP 5 % faster, its round costs 0.4 ms less). The text tells which: DFlash2's own tokens per round. It runs first; its
// smoothed tokens per round (rounds in which it made the offer) falling below `lo` hands the answer to MTP. The average starts at 3.6 with the weight of 4 rounds and becomes an exponential average of
// weight `alpha` once that is the smaller weight: on prose (about 2 tokens per round) the answer changes hands after about 11 rounds, on code (4 to 6) never in the texts replayed. While MTP proposes, DFlash2 is tried again for 4 rounds after `gap` rounds (32, doubling
// to 256 after a probe that stayed below `hi`), and takes over again when those 4 rounds average at least `hi`.
struct AnswerSwitch {
  int cur = kDflash2;
  double tok = 3.6;            // smoothed tokens per round of DFlash2 (starts at a code-like value)
  double n = 4.0;              // rounds the average stands for
  int until_probe = 0, gap = 32, probing = 0;
  double psum = 0;
  int pick() const { return (cur == kMtp && until_probe <= 0) ? kDflash2 : cur; }
  // `ran`: the round was proposed by `model` and (for DFlash2) its offer was the one verified; `committed` = tokens the round emitted
  void update(int model, bool ran, int committed, double alpha, double lo, double hi) {
    if (cur == kDflash2) {
      if (!ran || model != kDflash2) return;
      const double w = std::max(alpha, 1.0 / (n + 1.0));
      n += 1.0;
      tok = (1.0 - w) * tok + w * committed;
      if (tok < lo) { cur = kMtp; until_probe = gap; }
    } else if (model == kMtp) {
      --until_probe;
    } else if (ran) {   // a probe round of DFlash2
      psum += committed;
      if (++probing >= 4) {
        const double mean = psum / 4.0;
        if (mean >= hi) { cur = kDflash2; tok = mean; n = 4.0; gap = 32; }
        else { gap = std::min(gap * 2, 256); until_probe = gap; }
        probing = 0;
        psum = 0;
      }
    }
  }
};

// RUE_ROUND_OVERRIDE (a measurement hook): the file's `key value` lines replace options of the loop for the next request; read at the start of every request.
void apply_override(RoundOptions& o) {
  const std::string path = env_str("RUE_ROUND_OVERRIDE");
  if (path.empty()) return;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string k, v;
    if (!(is >> k >> v)) continue;
    if (k == "rule") o.model_rule = v == "-" ? "" : v;
    else if (k == "lambda") o.lambda_rule = v != "0";
    else if (k == "lambda_dflash2") o.lambda_rule_dflash2 = v != "0";
    else if (k == "skip_idle_commit") o.skip_idle_commit = v != "0";
    else if (k == "skip_d2_in_think") o.skip_d2_in_think = v != "0";
    else if (k == "mtp_depth") o.mtp_depth = std::atoi(v.c_str());
    else if (k == "answer_switch") o.answer_switch = v != "0";
    else if (k == "answer_lo") o.answer_lo = std::atof(v.c_str());
    else if (k == "answer_hi") o.answer_hi = std::atof(v.c_str());
    else if (k == "answer_alpha") o.answer_alpha = std::atof(v.c_str());
  }
}
}  // namespace

GenerateResult RoundLoop::generate(const SamplingParams& sampling, int max_tokens, std::vector<int32_t>& content, int ctx,
                                   const std::function<bool(std::span<const int32_t>)>& on_tokens) {
  const RoundOptions saved_opts = opts_;
  apply_override(opts_);
  struct Restore {
    RoundLoop* self;
    RoundOptions saved;
    ~Restore() {
      self->opts_ = saved;
      for (bool& b : self->skip_commit_) b = false;
    }
  } restore{this, saved_opts};
  GenerateResult r;
  r.reason = StopReason::MaxTokens;
  if (content.empty()) fail("RoundLoop::generate: empty content");
  if (!supports(sampling)) fail("RoundLoop::generate: this sampling form cannot be verified in rounds");
  const bool is_auto = opts_.draft == "auto" || opts_.draft == "all";
  const bool use_mtp = drafters_[kMtp] && (opts_.draft == "mtp" || is_auto);
  const bool use_d2 = drafters_[kDflash2] && (opts_.draft == "dflash2" || is_auto);
  const bool use_copy = drafters_[kCopy] && (opts_.draft == "copy" || is_auto);
  const std::string rule = opts_.model_rule.empty() ? (opts_.draft == "mtp" ? "mtp" : opts_.draft == "dflash2" ? "dflash2" : "regime") : opts_.model_rule;
  draft::PolicyConfig pc;
  pc.enabled[kMtp] = use_mtp;
  pc.enabled[kDflash2] = use_d2;
  pc.enabled[kCopy] = use_copy;
  pc.mtp_depth = opts_.mtp_depth > 0 ? opts_.mtp_depth : 4;
  pc.seed = opts_.seed;
  pc.lambda_rule = opts_.lambda_rule;
  pc.lambda_rule_dflash2 = opts_.lambda_rule_dflash2;
  draft::Policy policy(pc, costs_);
  // the regime follows the token stream: inside the reasoning block or in the answer
  int regime = kCode;
  if (hooks_.think_open >= 0 || hooks_.think_close >= 0) {
    for (size_t i = content.size(); i-- > 0;) {
      if (content[i] == hooks_.think_close) break;
      if (content[i] == hooks_.think_open) { regime = kThink; break; }
    }
  }
  // The drafter that this request leaves idle (RoundOptions::skip_idle_commit): the one the rule never picks. By the default rule a request that starts in the answer (reasoning is off) uses DFlash2
  // only, until the model opens a reasoning block; from then on the draft block must be current.
  if (opts_.skip_idle_commit && use_mtp && use_d2) {
    if (rule == "dflash2") skip_commit_[kMtp] = true;
    else if (rule == "mtp") skip_commit_[kDflash2] = true;
    else if (rule == "regime" && regime == kCode) skip_commit_[kMtp] = true;
    if (skip_commit_[kMtp] && rule == "regime") opts_.answer_switch = false;   // the draft block would run on a cache with holes: the answer stays with DFlash2
  }
  if (skip_commit_[kMtp] || skip_commit_[kDflash2]) idle_hole_from_ = std::min(idle_hole_from_, static_cast<uint32_t>(content.size() - 1));
  last_drafted_ = last_accepted_ = 0;
  ++stats_.requests;
  Anatomy* an = Anatomy::get();
  const size_t prompt_len = content.size();
  struct LiveGuard {
    Anatomy* a;
    ~LiveGuard() { if (a) a->set_live(false); }
  } live_guard{an};
  AnswerSwitch answer;
  std::vector<draft::Proposals> offers;
  std::vector<uint32_t> rows;
  std::vector<int32_t> emitted, deliver;
  // which model drafter runs in the round that starts now: the rule (RoundOptions::model_rule), unless the policy holds all of them (plain fallback, copy streak); fixed_k bypasses the
  // policy. `peek`: asked before the round starts (the forecast is launched early), so a rule that keeps state of its own (adaptive) answers -1 (no early launch)
  auto pick_model = [&](bool peek, bool* switched = nullptr) -> int {
    int model = -1;
    if (use_mtp || use_d2) {
      if (opts_.fixed_k <= 0 && policy.model_suspended()) {
        model = -1;
      } else if (rule == "adaptive") {
        if (peek) return -1;
        model = opts_.fixed_k > 0 ? (use_d2 ? kDflash2 : kMtp) : policy.next_drafter(regime, static_cast<int64_t>(content.size()));
      } else if (rule == "alternate") {
        model = use_mtp && use_d2 ? ((stats_.rounds & 1) ? kMtp : kDflash2) : (use_d2 ? kDflash2 : kMtp);
      } else if (rule == "mtp") {
        model = use_mtp ? kMtp : -1;
      } else if (rule == "dflash2") {
        model = use_d2 ? kDflash2 : -1;
      } else {   // by regime (the default of auto): thinking text -> MTP; an answer -> DFlash2 or MTP by AnswerSwitch (opts_.answer_switch off: always DFlash2); the one that exists when only one does.
                 // "regime-old" = the earlier rule: MTP for every request that samples (temperature > 0), DFlash2 for the other answers
        const bool sampled = sampling.temperature > 0.0f && sampling.top_k != 1;
        const bool mtp_here = regime == kThink || (rule == "regime-old" && sampled);
        if (!mtp_here && use_mtp && use_d2 && rule == "regime" && opts_.answer_switch) {
          model = answer.pick();
          if (switched) *switched = true;
        } else {
          model = mtp_here ? (use_mtp ? kMtp : kDflash2) : (use_d2 ? kDflash2 : kMtp);
        }
      }
      if (model == kMtp && !use_mtp) model = -1;
      if (model == kDflash2 && !use_d2) model = -1;
    }
    return model;
  };
  if (const std::string hf = env_str("RUE_HANDOVER_FILE"); !hf.empty()) {   // measuring: the switches are read again at the start of every request, so one server can alternate settings
    std::ifstream f(hf);
    unsigned v = 0;
    if (f >> v) handover_state().store(v, std::memory_order_relaxed);
  }
  const unsigned ho = handover_flags();
  const bool lazy = (ho & (kHandoverMerge | kHandoverMtp)) != 0 && !an;
  const bool early = lazy && (ho & kHandoverPrelaunch) != 0;
  struct SettleGuard {   // whatever the drafters kept back (rows of the last commit, a forecast in flight) is finished when generate() ends, however it ends
    RoundLoop* l;
    ~SettleGuard() {
      try { l->settle(); } catch (...) {}
    }
  } settle_guard{this};
  while (r.n_tokens < max_tokens) {
    const double tr0 = now_s();
    if (static_cast<int>(content.size()) >= ctx) {
      r.reason = StopReason::ContextFull;
      break;
    }
    AnatRound* ar = nullptr;
    if (an) {
      ar = &an->begin_round(stats_.rounds);
      an->set_live(true);
      ar->t0 = tr0;
      ar->c_t0 = thread_cpu_s();
      ar->pos = static_cast<uint32_t>(content.size() - 1);
      ar->regime = regime;
    }
    const uint32_t pos = static_cast<uint32_t>(content.size() - 1);
    if (verifier_.position() != pos) fail("RoundLoop: the model has processed %u positions, the session holds %zu tokens", verifier_.position(), content.size());
    const uint32_t anchor = static_cast<uint32_t>(content.back());
    const int remaining = max_tokens - r.n_tokens;
    const uint32_t cap_rows = std::max(1u, std::min({verifier_.max_rows_for(sampling), static_cast<uint32_t>(ctx) - static_cast<uint32_t>(content.size()), static_cast<uint32_t>(remaining), draft::kMaxRows + 0u}));
    if (ar) ar->cap_rows = cap_rows;

    // ---- proposals ---------------------------------------------------------------------------------------------------------------
    offers.clear();
    int model = -1;
    bool sw_round = false;   // this round's drafter came from the answer switch
    if (cap_rows > 1) {
      const uint32_t room = cap_rows - 1;
      model = pick_model(false, &sw_round);
      if (model == kMtp) {
        uint32_t depth = opts_.fixed_k > 0 ? static_cast<uint32_t>(opts_.fixed_k) : static_cast<uint32_t>(opts_.mtp_depth > 0 ? opts_.mtp_depth : (regime == kThink ? 3 : 4));
        depth = std::min({depth, room, drafters_[kMtp]->max_proposals()});
        const double t = now_s();
        Proposal p = drafters_[kMtp]->propose(anchor, pos, depth, sampling);
        stats_.propose_us[kMtp] += (now_s() - t) * 1e6;
        if (!p.tokens.empty()) {
          draft::Proposals o;
          o.drafter = kMtp;
          o.tok.assign(p.tokens.begin(), p.tokens.end());
          o.conf = p.confidence;
          offers.push_back(std::move(o));
          ++stats_.offers[kMtp];
        }
      } else if (model == kDflash2) {
        uint32_t depth = opts_.fixed_k > 0 ? static_cast<uint32_t>(opts_.fixed_k) : drafters_[kDflash2]->max_proposals();
        depth = std::min({depth, room, drafters_[kDflash2]->max_proposals()});
        const double t = now_s();
        Proposal p = drafters_[kDflash2]->propose(anchor, pos, depth, sampling);
        stats_.propose_us[kDflash2] += (now_s() - t) * 1e6;
        if (opts_.d2_cut > 0.0) {   // experiment: end the offer before the first proposal below the confidence cut
          size_t keep = 0;
          while (keep < p.confidence.size() && p.confidence[keep] >= static_cast<float>(opts_.d2_cut)) ++keep;
          p.tokens.resize(keep);
          p.confidence.resize(keep);
        }
        if (!p.tokens.empty()) {
          draft::Proposals o;
          o.drafter = kDflash2;
          o.tok.assign(p.tokens.begin(), p.tokens.end());
          o.conf = p.confidence;
          offers.push_back(std::move(o));
          ++stats_.offers[kDflash2];
        }
      }
      if (use_copy) {
        const double t = now_s();
        Proposal p = drafters_[kCopy]->propose(anchor, pos, std::min<uint32_t>(room, 127u), sampling);
        stats_.propose_us[kCopy] += (now_s() - t) * 1e6;
        if (!p.tokens.empty()) {
          draft::Proposals o;
          o.drafter = kCopy;
          o.tok.assign(p.tokens.begin(), p.tokens.end());
          o.copy_len = static_cast<int>(p.match_len);
          offers.push_back(std::move(o));
          ++stats_.offers[kCopy];
        }
      }
    }
    // ---- the cut -----------------------------------------------------------------------------------------------------------------
    const double td0 = now_s();
    if (ar) {
      ar->h_dec0 = td0;
      ar->room = cap_rows > 0 ? cap_rows - 1 : 0;
      for (const auto& of : offers)
        if (of.drafter != kCopy) {
          ar->n_off = static_cast<uint32_t>(of.tok.size());
          for (size_t j = 0; j < of.conf.size() && j < 7; ++j) ar->conf[j] = of.conf[j];
        }
    }
    draft::Decision dec;
    if (opts_.fixed_k > 0) {
      dec.drafter = -1;
      for (const auto& o : offers) {
        if (o.tok.empty()) continue;
        dec.drafter = o.drafter;
        dec.k = static_cast<int>(std::min<size_t>(o.tok.size(), static_cast<size_t>(opts_.fixed_k)));
        dec.tokens.assign(o.tok.begin(), o.tok.begin() + dec.k);
        break;
      }
      dec.had_offers = !offers.empty();
    } else {
      dec = policy.decide(offers, static_cast<int64_t>(content.size()), regime);
    }
    int k = std::min(dec.k, static_cast<int>(cap_rows) - 1);
    for (int j = 0; j < k; ++j)
      if (hooks_.is_stop && hooks_.is_stop(dec.tokens[static_cast<size_t>(j)])) { k = j; break; }   // a stop token is never run through the model: plain decode stops at it
    k = std::max(k, 0);
    if (k < dec.k) {
      dec.k = k;
      dec.tokens.resize(static_cast<size_t>(k));
    }
    if (k == 0) {
      dec.drafter = -1;
      dec.hybrid = false;
    }
    stats_.decide_us += (now_s() - td0) * 1e6;
    if (ar) {
      ar->h_dec1 = now_s();
      ar->k_dec = static_cast<uint32_t>(std::max(dec.k, 0));
      ar->k = static_cast<uint32_t>(k);
      ar->exp_tokens = dec.exp_tokens;
      ar->exp_ms = dec.round_ms;
      ar->hold = dec.hold;
    }

    if (opts_.skip_d2_in_think && use_mtp && use_d2) {
      skip_commit_[kDflash2] = regime == kThink;
      if (skip_commit_[kDflash2]) idle_hole_from_ = std::min(idle_hole_from_, pos);
    }
    // ---- verify ------------------------------------------------------------------------------------------------------------------
    rows.assign(1, anchor);
    for (int j = 0; j < k; ++j) rows.push_back(static_cast<uint32_t>(dec.tokens[static_cast<size_t>(j)]));
    if (lazy) settle();   // the verification pass rewrites the feature slots: the drafters have finished with them
    const double tv0 = now_s();
    VerifyResult vr = verifier_.verify(rows, sampling);
    stats_.verify_us += (now_s() - tv0) * 1e6;
    stats_.verify_gpu_us += vr.gpu_us;
    if (vr.committed < 1 || vr.committed > rows.size() || vr.tokens.size() < vr.committed) fail("RoundLoop: the verifier committed %u of %zu rows", vr.committed, rows.size());
    const int committed = static_cast<int>(vr.committed);
    const int n_acc = committed - 1;
    if (sw_round) {
      bool d2_offer = false;
      for (const auto& of : offers) d2_offer = d2_offer || of.drafter == kDflash2;
      const bool ran = model == kMtp || (d2_offer && dec.drafter != kCopy && !dec.hybrid);
      answer.update(model, ran, committed, opts_.answer_alpha, opts_.answer_lo, opts_.answer_hi);
    }
    // ---- commit ------------------------------------------------------------------------------------------------------------------
    if (ar) ar->h_commit0 = now_s();
    commit_rows(pos, std::span<const uint32_t>(rows.data(), vr.committed), verifier_.features(), lazy);
    if (ar) {
      ar->h_commit1 = now_s();
      ar->c_com1 = thread_cpu_s();
      ar->rows = static_cast<uint32_t>(rows.size());
      ar->committed = vr.committed;
      ar->n_acc = static_cast<uint32_t>(n_acc);
      ar->plain = k == 0;
    }
    // ---- deliver -----------------------------------------------------------------------------------------------------------------
    const double tl0 = now_s();
    if (ar) ar->h_obs0 = tl0;
    emitted.assign(vr.tokens.begin(), vr.tokens.begin() + committed);
    deliver.clear();
    bool stopped = false;
    for (int i = 0; i < committed; ++i) {
      if (hooks_.is_stop && hooks_.is_stop(emitted[static_cast<size_t>(i)])) {
        r.reason = StopReason::StopToken;
        r.stop_token = emitted[static_cast<size_t>(i)];
        stopped = true;
        break;
      }
      deliver.push_back(emitted[static_cast<size_t>(i)]);
    }
    for (int32_t t : deliver) {
      content.push_back(t);
      if (hooks_.think_open >= 0 && t == hooks_.think_open) {
        regime = kThink;
        if (rule == "regime") skip_commit_[kMtp] = false;
      } else if (hooks_.think_close >= 0 && t == hooks_.think_close) {
        regime = kCode;
      }
    }
    r.n_tokens += static_cast<int>(deliver.size());
    // statistics
    ++stats_.rounds;
    stats_.tokens += static_cast<uint64_t>(committed);
    ++stats_.rounds_by_regime[regime];
    stats_.tokens_by_regime[regime] += static_cast<uint64_t>(committed);
    ++stats_.rows_hist[std::min<size_t>(rows.size(), 33)];
    if (k == 0) {
      ++stats_.plain_rounds;
    } else {
      ++stats_.rounds_by_drafter[dec.drafter];
      stats_.drafts_verified += static_cast<uint64_t>(k);
      stats_.drafts_accepted += static_cast<uint64_t>(n_acc);
      last_drafted_ += k;
      last_accepted_ += n_acc;
      for (int j = 1; j <= std::min(n_acc + 1, k); ++j) {
        ++stats_.offered_at[std::min(j, 33)];
        if (j <= n_acc) ++stats_.accepted_at[std::min(j, 33)];
      }
    }
    for (const auto& of : offers) {   // calibration of the model drafters' confidences: the walk the policy's statistics use (along the emitted tokens, up to the first miss)
      if (of.drafter == kCopy) continue;
      for (size_t j = 0; j < of.tok.size() && j < emitted.size() && j < 8; ++j) {
        const bool hit = of.tok[j] == emitted[j];
        if (ar) {
          ar->n_known = static_cast<uint32_t>(std::min<size_t>(of.tok.size(), emitted.size()));
          if (hit && ar->L == j) ar->L = static_cast<uint32_t>(j + 1);
        }
        const int b = j < of.conf.size() ? draft::conf_bin(of.conf[j]) : 3;
        ++stats_.cal_seen[of.drafter][b];
        ++stats_.pos_seen[of.drafter][j];
        if (hit) { ++stats_.cal_hit[of.drafter][b]; ++stats_.pos_hit[of.drafter][j]; }
        else break;
      }
    }
    if (!opts_.trace_path.empty()) {   // one line per model offer: regime drafter position rows n_acc known_match_len n_offered conf...
      if (FILE* tf = std::fopen(opts_.trace_path.c_str(), "a")) {
        for (const auto& of : offers) {
          if (of.drafter == kCopy) continue;
          size_t L = 0;
          while (L < of.tok.size() && L < emitted.size() && of.tok[L] == emitted[L]) ++L;
          std::fprintf(tf, "%d %d %u %zu %d %zu %zu", regime, of.drafter, pos, rows.size(), n_acc, L, of.tok.size());
          for (size_t j = 0; j < of.tok.size(); ++j) std::fprintf(tf, " %.4f", j < of.conf.size() ? of.conf[j] : 0.0f);
          std::fprintf(tf, " | known %zu\n", std::min(of.tok.size(), emitted.size()));
        }
        std::fclose(tf);
      }
    }
    const double to0 = now_s();
    if (opts_.fixed_k <= 0) policy.observe(offers, dec, n_acc, emitted, static_cast<int64_t>(content.size()), regime);
    stats_.decide_us += (now_s() - to0) * 1e6;
    int next_model = -1;
    if (early && !stopped && r.n_tokens < max_tokens && static_cast<int>(content.size()) < ctx) {
      // the next round's proposals go to the card now (when that round would ask for them); the callback (JSON, socket) runs while they compute
      next_model = pick_model(true);
      const uint32_t cap_next = std::min({verifier_.max_rows_for(sampling), static_cast<uint32_t>(ctx) - static_cast<uint32_t>(content.size()), static_cast<uint32_t>(max_tokens - r.n_tokens), draft::kMaxRows + 0u});
      if (cap_next > 1 && next_model >= 0) {
        const uint32_t room = cap_next - 1;
        uint32_t depth = drafters_[next_model]->max_proposals();
        if (next_model == kMtp) depth = opts_.fixed_k > 0 ? static_cast<uint32_t>(opts_.fixed_k) : static_cast<uint32_t>(opts_.mtp_depth > 0 ? opts_.mtp_depth : (regime == kThink ? 3 : 4));
        else if (opts_.fixed_k > 0) depth = static_cast<uint32_t>(opts_.fixed_k);
        depth = std::min({depth, room, drafters_[next_model]->max_proposals()});
        drafters_[next_model]->prelaunch(static_cast<uint32_t>(content.back()), static_cast<uint32_t>(content.size() - 1), depth, sampling);
      }
    }
    if (early && !stopped) {   // the drafter that will not propose next round starts its kept-back commit now
      for (int d : {static_cast<int>(kMtp), static_cast<int>(kDflash2)})
        if (drafters_[d] && d != next_model && opts_.fixed_k <= 0 && rule != "adaptive") drafters_[d]->commit_async();
    }
    if (!stopped && (ho & kHandoverRerecord) && !an) verifier_.prepare(sampling);   // the helper records the likely next windows while the card (or the callback) is busy
    bool keep_going = true;
    if (ar) {
      ar->h_obs1 = now_s();
      ar->h_cb0 = ar->h_obs1;
      ar->emitted = static_cast<uint32_t>(deliver.size());
      ar->stopped = stopped;
    }
    if (!deliver.empty() && on_tokens) keep_going = on_tokens(std::span<const int32_t>(deliver.data(), deliver.size()));
    stats_.deliver_us += (now_s() - tl0) * 1e6;
    stats_.total_us += (now_s() - tr0) * 1e6;
    if (ar) {
      ar->h_cb1 = now_s();
      ar->t_end = ar->h_cb1;
      ar->c_end = thread_cpu_s();
      an->set_live(false);
      if ((stats_.rounds & 15) == 0) an->flush();
    }
    if (stopped) break;
    if (!keep_going) {
      r.reason = StopReason::Cancelled;
      break;
    }
  }
  if (r.n_tokens >= max_tokens && r.reason != StopReason::Cancelled && r.reason != StopReason::StopToken) r.reason = StopReason::MaxTokens;
  if (an) {
    an->set_live(false);
    // the copy drafter's proposals at the anchors of the table (statistics): a suffix automaton over the request's tokens, fed up to each anchor
    draft::SuffixAutomaton sam(content.size() + 64);
    size_t fed = 0;
    const Anatomy::CopyProbe probe = [&](uint32_t pos, int32_t* out7) {
      while (fed <= pos && fed < content.size()) sam.extend(content[fed++]);
      if (sam.match().len < 8) return 0;
      std::vector<int32_t> cp;
      sam.propose(8, 7, cp, true);
      for (size_t j = 0; j < cp.size() && j < 7; ++j) out7[j] = cp[j];
      return sam.match().len;
    };
    an->write_anchors(content, static_cast<uint32_t>(prompt_len), hooks_.think_open, hooks_.think_close, probe);
    an->end_request(strf("request %llu: draft %s rule %s tokens %d sampling temp %.2f top_k %d", static_cast<unsigned long long>(an->request_no()), opts_.draft.c_str(), rule.c_str(), r.n_tokens,
                         sampling.temperature, sampling.top_k));
  }
  return r;
}

}  // namespace rue::engine
