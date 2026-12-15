#include "engine/round_loop.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "common/common.hpp"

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
    // GPU time of one window pass, all rows of the previous window accepted (the dearest case), RX 7900 XT, greedy, widths 1..8 ):
    // the integrated tree (window + row-cost work + hc_read SPLIT 2 + experts at several columns, event marks between the groups of a pass).
    // Band 0 = mean of 3 runs of `rue-wintest --mode cost --ctx 800 --kv 2048`, band 1 = mean of 2 runs at 8,000 tokens (--kv 8448); bands 2 and 3 repeat band 1 (not measured)
    static const double kMs[2][8] = {{4.059, 4.892, 5.606, 6.340, 6.868, 7.444, 8.183, 8.812}, {4.291, 5.248, 6.005, 6.756, 7.399, 8.028, 8.830, 9.513}};
    t.name = "rue window verifier, measured (rue-wintest --mode cost)";
    for (int b = 0; b < draft::kBands; ++b) {
      const double* m = kMs[b == 0 ? 0 : 1];
      const double slope = (m[7] - m[3]) / 4.0;
      for (int w = 1; w <= draft::kMaxRows; ++w) t.verify_ms[b][w] = w <= 8 ? m[w - 1] : m[7] + slope * (w - 8);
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

void RoundLoop::commit_rows(uint32_t p0, std::span<const uint32_t> tokens, const RowFeatures& f) {
  for (int d = 0; d < draft::kNumDrafters; ++d) {
    if (!drafters_[d]) continue;
    const double t = now_s();
    drafters_[d]->commit(p0, tokens, f);
    stats_.commit_us[d] += (now_s() - t) * 1e6;
  }
}

void RoundLoop::truncate(uint32_t pos) {
  for (int d = 0; d < draft::kNumDrafters; ++d)
    if (drafters_[d]) drafters_[d]->truncate(pos);
}

GenerateResult RoundLoop::generate(const SamplingParams& sampling, int max_tokens, std::vector<int32_t>& content, int ctx,
                                   const std::function<bool(std::span<const int32_t>)>& on_tokens) {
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
  draft::Policy policy(pc, costs_);
  // the regime follows the token stream: inside the reasoning block or in the answer
  int regime = kCode;
  if (hooks_.think_open >= 0 || hooks_.think_close >= 0) {
    for (size_t i = content.size(); i-- > 0;) {
      if (content[i] == hooks_.think_close) break;
      if (content[i] == hooks_.think_open) { regime = kThink; break; }
    }
  }
  last_drafted_ = last_accepted_ = 0;
  ++stats_.requests;
  std::vector<draft::Proposals> offers;
  std::vector<uint32_t> rows;
  std::vector<int32_t> emitted, deliver;
  while (r.n_tokens < max_tokens) {
    const double tr0 = now_s();
    if (static_cast<int>(content.size()) >= ctx) {
      r.reason = StopReason::ContextFull;
      break;
    }
    const uint32_t pos = static_cast<uint32_t>(content.size() - 1);
    if (verifier_.position() != pos) fail("RoundLoop: the model has processed %u positions, the session holds %zu tokens", verifier_.position(), content.size());
    const uint32_t anchor = static_cast<uint32_t>(content.back());
    const int remaining = max_tokens - r.n_tokens;
    const uint32_t cap_rows = std::max(1u, std::min({verifier_.max_rows(), static_cast<uint32_t>(ctx) - static_cast<uint32_t>(content.size()), static_cast<uint32_t>(remaining), draft::kMaxRows + 0u}));

    // ---- proposals ---------------------------------------------------------------------------------------------------------------
    offers.clear();
    if (cap_rows > 1) {
      const uint32_t room = cap_rows - 1;
      // which model drafter runs in this round: the rule (RoundOptions::model_rule), unless the policy holds all of them (plain fallback, copy streak); fixed_k bypasses the policy
      int model = -1;
      if (use_mtp || use_d2) {
        if (opts_.fixed_k <= 0 && policy.model_suspended()) {
          model = -1;
        } else if (rule == "adaptive") {
          model = opts_.fixed_k > 0 ? (use_d2 ? kDflash2 : kMtp) : policy.next_drafter(regime, static_cast<int64_t>(content.size()));
        } else if (rule == "alternate") {
          model = use_mtp && use_d2 ? ((stats_.rounds & 1) ? kMtp : kDflash2) : (use_d2 ? kDflash2 : kMtp);
        } else if (rule == "mtp") {
          model = use_mtp ? kMtp : -1;
        } else if (rule == "dflash2") {
          model = use_d2 ? kDflash2 : -1;
        } else {   // by regime: thinking text -> MTP, answer -> DFlash2; the one that exists when only one does. Sampling (temperature > 0): MTP in both (its keyed noise follows the draw; DFlash2 proposes greedily)
          const bool sampled = sampling.temperature > 0.0f && sampling.top_k != 1;
          model = (regime == kThink || sampled) ? (use_mtp ? kMtp : kDflash2) : (use_d2 ? kDflash2 : kMtp);
        }
        if (model == kMtp && !use_mtp) model = -1;
        if (model == kDflash2 && !use_d2) model = -1;
      }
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

    // ---- verify ------------------------------------------------------------------------------------------------------------------
    rows.assign(1, anchor);
    for (int j = 0; j < k; ++j) rows.push_back(static_cast<uint32_t>(dec.tokens[static_cast<size_t>(j)]));
    const double tv0 = now_s();
    VerifyResult vr = verifier_.verify(rows, sampling);
    stats_.verify_us += (now_s() - tv0) * 1e6;
    stats_.verify_gpu_us += vr.gpu_us;
    if (vr.committed < 1 || vr.committed > rows.size() || vr.tokens.size() < vr.committed) fail("RoundLoop: the verifier committed %u of %zu rows", vr.committed, rows.size());
    const int committed = static_cast<int>(vr.committed);
    const int n_acc = committed - 1;
    // ---- commit ------------------------------------------------------------------------------------------------------------------
    commit_rows(pos, std::span<const uint32_t>(rows.data(), vr.committed), verifier_.features());
    // ---- deliver -----------------------------------------------------------------------------------------------------------------
    const double tl0 = now_s();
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
      if (hooks_.think_open >= 0 && t == hooks_.think_open) regime = kThink;
      else if (hooks_.think_close >= 0 && t == hooks_.think_close) regime = kCode;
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
    bool keep_going = true;
    if (!deliver.empty() && on_tokens) keep_going = on_tokens(std::span<const int32_t>(deliver.data(), deliver.size()));
    stats_.deliver_us += (now_s() - tl0) * 1e6;
    stats_.total_us += (now_s() - tr0) * 1e6;
    if (stopped) break;
    if (!keep_going) {
      r.reason = StopReason::Cancelled;
      break;
    }
  }
  if (r.n_tokens >= max_tokens && r.reason != StopReason::Cancelled && r.reason != StopReason::StopToken) r.reason = StopReason::MaxTokens;
  return r;
}

}  // namespace rue::engine
