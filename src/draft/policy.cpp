#include "draft/policy.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

#include "common/common.hpp"
#include "draft/policy_json.hpp"

namespace rue::draft {

const char* drafter_name(int d) {
  static const char* n[] = {"mtp", "dflash2", "copy"};
  return d >= 0 && d < kNumDrafters ? n[d] : "plain";
}
const char* regime_name(int r) {
  static const char* n[] = {"think", "code", "prose"};
  return r >= 0 && r < kNumRegimes ? n[r] : "?";
}

int band_of(int64_t ctx_len) { return ctx_len < 2048 ? 0 : ctx_len < 16384 ? 1 : ctx_len < 65536 ? 2 : 3; }

int width_bucket(int rows) {
  if (rows <= 1) return 1;
  if (rows <= 8) return rows;
  if (rows <= 12) return 12;
  if (rows <= 16) return 16;
  if (rows <= 24) return 24;
  return 32;
}

// ---- cost model ---------------------------------------------------------------------------------------------------------------
double CostModelParams::u_of(int w) const {
  if (w >= 0 && static_cast<size_t>(w) < u_table.size() && u_table[static_cast<size_t>(w)] > 0) return u_table[static_cast<size_t>(w)];
  return w <= 1 ? 8.0 : 8.0 + u_a * std::pow(static_cast<double>(w - 1), u_b);
}

CostTable CostTable::from_model(const CostModelParams& p) {
  CostTable t;
  t.name = "model";
  const double per_expert_ms = p.expert_gu_mb / p.gu_rate + p.expert_dn_mb / p.dn_rate;   // MB / (GB/s) = ms
  for (int b = 0; b < kBands; ++b) {
    for (int w = 1; w <= kMaxRows; ++w) {
      t.verify_ms[b][w] = p.plain_ms + (w - 1) * p.m_fix + (p.u_of(w) - 8.0) * per_expert_ms +
                          p.head_full_ms * (1.0 - std::pow(1.0 - p.fallback_p, w) - p.fallback_p) + p.band_extra_ms[b];
    }
  }
  t.draft_fixed_ms[kMtp] = p.mtp_catchup_ms;
  t.draft_step_ms[kMtp] = p.mtp_step_ms;
  t.draft_fixed_ms[kDflash2] = p.dflash2_ms;
  t.host_ms = p.host_ms;
  return t;
}

std::string CostTable::to_json() const {
  std::ostringstream o;
  o.precision(9);
  o << "{\"name\":\"" << name << "\",\"host_ms\":" << host_ms << ",\"verify_ms\":[";
  for (int b = 0; b < kBands; ++b) {
    o << (b ? "," : "") << "[";
    for (int w = 1; w <= kMaxRows; ++w) o << (w > 1 ? "," : "") << verify_ms[b][w];
    o << "]";
  }
  o << "],\"draft_fixed_ms\":[";
  for (int d = 0; d < kNumDrafters; ++d) o << (d ? "," : "") << draft_fixed_ms[d];
  o << "],\"draft_step_ms\":[";
  for (int d = 0; d < kNumDrafters; ++d) o << (d ? "," : "") << draft_step_ms[d];
  o << "]}";
  return o.str();
}

CostTable CostTable::from_json(const std::string& s) {
  const JV j = parse_json(s);
  CostTable t;
  if (const JV* n = j.get("name")) t.name = n->str;
  t.host_ms = j.number("host_ms", t.host_ms);
  const JV* v = j.get("verify_ms");
  if (!v || v->arr.empty()) fail("cost table: verify_ms missing");
  for (int b = 0; b < kBands; ++b) {
    // fewer bands given: the last one repeats; fewer widths given: the last width repeats with +0 (caller should give all 32)
    const JV& row = v->arr[std::min<size_t>(static_cast<size_t>(b), v->arr.size() - 1)];
    for (int w = 1; w <= kMaxRows; ++w) {
      const size_t i = std::min<size_t>(static_cast<size_t>(w - 1), row.arr.size() - 1);
      t.verify_ms[b][w] = row.arr[i].num;
    }
  }
  if (const JV* a = j.get("draft_fixed_ms"))
    for (int d = 0; d < kNumDrafters && static_cast<size_t>(d) < a->arr.size(); ++d) t.draft_fixed_ms[d] = a->arr[static_cast<size_t>(d)].num;
  if (const JV* a = j.get("draft_step_ms"))
    for (int d = 0; d < kNumDrafters && static_cast<size_t>(d) < a->arr.size(); ++d) t.draft_step_ms[d] = a->arr[static_cast<size_t>(d)].num;
  return t;
}

// ---- statistics ---------------------------------------------------------------------------------------------------------------
int conf_bin(double c) { return std::min(kConfBins - 1, std::max(0, static_cast<int>(std::floor(c * kConfBins)))); }
int copy_len_bin(int l) { return l < 8 ? -1 : l < 16 ? 0 : l < 32 ? 1 : l < 64 ? 2 : 3; }
int pos_bucket(int p) {
  if (p <= 8) return std::max(0, p - 1);
  if (p <= 12) return 8;
  if (p <= 16) return 9;
  if (p <= 24) return 10;
  if (p <= 32) return 11;
  if (p <= 48) return 12;
  if (p <= 64) return 13;
  if (p <= 96) return 14;
  return 15;
}

AcceptStats::AcceptStats() {
  PolicyConfig c;
  for (int d = 0; d < kNumDrafters; ++d)
    for (int r = 0; r < kNumRegimes; ++r) prior_[d][r] = c.prior_c[d][r];
  for (int b = 0; b < 4; ++b) copy_prior_[b] = c.copy_prior[b];
}

double AcceptStats::conf_bin_prior(int bin) { return bin >= kConfBins - 1 ? 0.95 : 0.97 * (bin + 0.5) / kConfBins; }

void AcceptStats::set_prior_table(int d, const PriorTable& t, double weight) {
  table_[d] = t;
  table_w_[d] = weight;
}

double AcceptStats::p(int d, int r, int bin, int pos1) const {
  const int pb = pos_bucket(pos1);
  bin = std::min(std::max(bin, 0), kConfBins - 1);
  if (d != kCopy && table_[d].set[r]) {
    const double t = table_[d].p[r][bin][std::min(pos1, kPriorPos) - 1];
    const Cell& c = cell_[d][r][bin][pb];
    return (c.h + table_w_[d] * t) / (c.s + table_w_[d]);
  }
  double parent = d == kCopy ? copy_prior_[std::min(bin, 3)] : prior_[d][r];
  const double all = (all_h_[d][r] + w_ * parent) / (all_s_[d][r] + w_);
  if (d != kCopy) parent = conf_prior_[d] ? conf_bin_prior(bin) : all;
  const Cell& b = bin_[d][r][bin];
  const double pbin = (b.h + w_ * parent) / (b.s + w_);
  const Cell& c = cell_[d][r][bin][pb];
  return (c.h + w_ * pbin) / (c.s + w_);
}

void AcceptStats::add(int d, int r, int bin, int pos1, bool hit) {
  const int pb = pos_bucket(pos1);
  bin = std::min(std::max(bin, 0), kConfBins - 1);
  const float h = hit ? 1.0f : 0.0f;
  cell_[d][r][bin][pb].h += h;
  cell_[d][r][bin][pb].s += 1.0f;
  bin_[d][r][bin].h += h;
  bin_[d][r][bin].s += 1.0f;
  all_h_[d][r] += h;
  all_s_[d][r] += 1.0;
}

void AcceptStats::end_round(int d, int r) {
  const float f = static_cast<float>(decay_);
  for (int b = 0; b < kConfBins; ++b) {
    for (int p = 0; p < kPosBuckets; ++p) {
      cell_[d][r][b][p].h *= f;
      cell_[d][r][b][p].s *= f;
    }
    bin_[d][r][b].h *= f;
    bin_[d][r][b].s *= f;
  }
  all_h_[d][r] *= decay_;
  all_s_[d][r] *= decay_;
}

// ---- policy -------------------------------------------------------------------------------------------------------------------
Policy::Policy(const PolicyConfig& cfg, const CostTable& costs) : cfg_(cfg), costs_(costs), rng_(cfg.seed * 0x9E3779B97F4A7C15ull + 1) {
  stats_.set_decay(cfg.decay);
  stats_.set_prior_weight(cfg.prior_weight);
  for (int d = 0; d < kNumDrafters; ++d)
    for (int r = 0; r < kNumRegimes; ++r) stats_.set_prior(d, r, cfg.prior_c[d][r]);
  for (int b = 0; b < 4; ++b) stats_.set_copy_prior(b, cfg.copy_prior[b]);
  for (int d = 0; d < kNumDrafters; ++d) stats_.set_conf_prior(d, cfg.conf_prior[d]);
  for (int d = 0; d < kNumDrafters; ++d)
    if (cfg.prior_table[d]) stats_.set_prior_table(d, *cfg.prior_table[d], cfg.prior_table_weight);
  copy_cap_ = cfg.copy_cap_start;
  mtp_steps_ = cfg.mtp_depth;
  // the initial drafter rates are the predictions under the priors (band 0): best k of the expected-tokens / round-time ratio
  for (int r = 0; r < kNumRegimes; ++r) {
    for (int d = 0; d < kNumDrafters; ++d) {
      rate_[r][d] = 0.0;
      tok_ew_[r][d] = 0.0;
      ms_ew_[r][d] = 8.0;
      if (d == kCopy) continue;
      const int n = d == kMtp ? cfg.mtp_depth : cfg.dflash2_rows;
      double e = 1.0, surv = 1.0, best = 0.0;
      for (int k = 1; k <= n; ++k) {
        surv *= cfg.prior_c[d][r];
        e += surv;
        best = std::max(best, e / (costs_.verify(0, k + 1) + model_draft_ms(d) + costs_.host_ms));
      }
      rate_[r][d] = best;
      tok_ew_[r][d] = best * 8.0;   // the prior counts as one typical 8 ms round
      ms_ew_[r][d] = 8.0;
    }
  }
}

double Policy::model_draft_ms(int d) const { return costs_.draft_ms(d, d == kMtp ? mtp_steps_ : 0.0); }

double Policy::rand01() {
  rng_ ^= rng_ >> 12;
  rng_ ^= rng_ << 25;
  rng_ ^= rng_ >> 27;
  return static_cast<double>((rng_ * 0x2545F4914F6CDD1Dull) >> 11) / 9007199254740992.0;
}

std::vector<double> Policy::expected_tokens(const Proposals& o, int regime, int copy_len_override) const {
  std::vector<double> e(o.tok.size() + 1, 1.0);
  double surv = 1.0;
  for (size_t j = 0; j < o.tok.size(); ++j) {
    int bin;
    if (o.drafter == kCopy) bin = copy_len_bin(copy_len_override >= 0 ? copy_len_override : o.copy_len);
    else bin = j < o.conf.size() ? conf_bin(o.conf[j]) : 3;
    surv *= stats_.p(o.drafter, regime, bin, static_cast<int>(j) + 1);
    e[j + 1] = e[j] + surv;
  }
  return e;
}

Decision Policy::decide(const std::vector<Proposals>& offers, int64_t ctx_len, int regime) {
  const int band = band_of(ctx_len);
  Decision best;
  best.plain_rate = 1.0 / (costs_.verify(band, 1) + costs_.host_ms);
  best.rate = best.plain_rate;
  best.round_ms = 1.0 / best.plain_rate;
  best.exp_tokens = 1.0;
  if (hold_left_ > 0) {
    best.hold = true;
    return best;
  }
  const Proposals* model = nullptr;
  const Proposals* copy = nullptr;
  for (const auto& o : offers) {
    if (o.tok.empty() || !cfg_.enabled[o.drafter]) continue;
    best.had_offers = true;
    if (o.drafter == kCopy) copy = &o;
    else if (!model) model = &o;
  }
  if (!best.had_offers) return best;

  double best_k1_rate = 0.0;
  // Value of a candidate: E - lambda ms with lambda = the achieved rate of the model drafter (tokens per ms) times lambda_scale; or, without that rule, the ratio E / ms of this round. A ratio
  // scale below 1 (ratio_scale) prices the ms at that fraction of the round's own best ratio instead: windows between the ratio rule's and verify-everything.
  const bool use_lambda = model && (model->drafter == kDflash2 ? cfg_.lambda_rule_dflash2 : cfg_.lambda_rule);
  const bool use_ratio_scale = !use_lambda && cfg_.ratio_scale != 1.0;
  const double lam = use_lambda ? cfg_.lambda_scale * rate_[regime][model->drafter] : 0.0;
  struct Cand { int drafter; bool hybrid; int k; double e, ms; const Proposals* src; };
  std::vector<Cand> cands;
  double best_ratio = best.plain_rate;
  auto score_of = [&](double e, double ms, double lam_use) { return use_lambda || use_ratio_scale ? e - lam_use * ms : e / ms; };
  auto consider = [&](int drafter, bool hybrid, const std::vector<double>& E, const Proposals& src, int kcap) {
    const double t_draft = (drafter == kCopy) ? 0.0 : model_draft_ms(drafter);
    const int kmax = std::min<int>(std::min<int>(static_cast<int>(E.size()) - 1, kcap), kMaxRows - 1);
    for (int k = 1; k <= kmax; ++k) {
      const double ms = costs_.verify(band, k + 1) + t_draft + costs_.host_ms;
      const double rate = E[static_cast<size_t>(k)] / ms;
      best_k1_rate = std::max(best_k1_rate, rate);
      best_ratio = std::max(best_ratio, rate);
      cands.push_back({drafter, hybrid, k, E[static_cast<size_t>(k)], ms, &src});
    }
  };
  if (model) consider(model->drafter, false, expected_tokens(*model, regime), *model, kMaxRows - 1);
  Proposals c;   // the copy offer, cut to copy_max; the candidates point at it, so it outlives the block
  if (copy && copy->copy_len >= cfg_.copy_min_len) {
    c = *copy;
    if (static_cast<int>(c.tok.size()) > cfg_.copy_max) c.tok.resize(static_cast<size_t>(cfg_.copy_max));
    const int kcopy = std::min({copy_cap_, cfg_.copy_max, c.copy_len >= cfg_.copy_wide_min_len ? kMaxRows - 1 : 7});
    consider(kCopy, false, expected_tokens(c, regime), c, kcopy);
    // hybrid: the copy continuation extends the model's proposals when it agrees with all of them
    if (model && cfg_.allow_hybrid && c.tok.size() > model->tok.size()) {
      size_t a = 0;
      while (a < model->tok.size() && model->tok[a] == c.tok[a]) ++a;
      if (a == model->tok.size() && a >= 1) {
        std::vector<double> E(c.tok.size() + 1, 1.0);
        double surv = 1.0;
        for (size_t j = 0; j < c.tok.size(); ++j) {
          double pc = stats_.p(kCopy, regime, copy_len_bin(c.copy_len), static_cast<int>(j) + 1);
          if (j < model->tok.size()) {
            const int bin = j < model->conf.size() ? conf_bin(model->conf[j]) : 3;
            pc = std::max(pc, stats_.p(model->drafter, regime, bin, static_cast<int>(j) + 1));
          }
          surv *= pc;
          E[j + 1] = E[j] + surv;
        }
        consider(model->drafter, true, E, c, kcopy);
      }
    }
  }
  {
    const double lam_use = use_lambda ? lam : cfg_.ratio_scale * best_ratio;
    double best_score = score_of(1.0, 1.0 / best.plain_rate, lam_use);
    for (const Cand& c : cands) {
      const double sc = score_of(c.e, c.ms, lam_use);
      if (sc > best_score) {
        best_score = sc;
        best.drafter = c.drafter;
        best.k = c.k;
        best.hybrid = c.hybrid;
        best.exp_tokens = c.e;
        best.round_ms = c.ms;
        best.rate = c.e / c.ms;
        best.tokens.assign(c.src->tok.begin(), c.src->tok.begin() + c.k);
        best.conf.clear();
        if (!c.src->conf.empty()) best.conf.assign(c.src->conf.begin(), c.src->conf.begin() + std::min<size_t>(c.src->conf.size(), static_cast<size_t>(c.k)));
      }
    }
  }
  best.below_plain = best_k1_rate < cfg_.plain_margin * best.plain_rate;
  if (best.drafter < 0) {
    best.k = 0;
    best.tokens.clear();
  }
  return best;
}

void Policy::observe(const std::vector<Proposals>& offers, const Decision& d, int n_acc, const std::vector<int32_t>& emitted, int64_t ctx_len,
                     int regime, double measured_round_ms) {
  (void)ctx_len;
  for (const auto& o : offers) {
    if (o.tok.empty()) continue;
    const size_t known = std::min(o.tok.size(), emitted.size());
    for (size_t j = 0; j < known; ++j) {
      const bool hit = o.tok[j] == emitted[j];
      const int bin = o.drafter == kCopy ? std::max(0, copy_len_bin(o.copy_len)) : (j < o.conf.size() ? conf_bin(o.conf[j]) : 3);
      stats_.add(o.drafter, regime, bin, static_cast<int>(j) + 1, hit);
      if (!hit) break;
    }
    stats_.end_round(o.drafter, regime);
    if (o.drafter == kMtp) mtp_steps_ = 0.9 * mtp_steps_ + 0.1 * static_cast<double>(o.tok.size());
  }
  ++rounds_;
  const double ms = measured_round_ms > 0 ? measured_round_ms : d.round_ms;
  if (d.drafter >= 0 && ms > 0) {
    auto upd = [&](int dr) {
      tok_ew_[regime][dr] = (1.0 - cfg_.rate_alpha) * tok_ew_[regime][dr] + cfg_.rate_alpha * (n_acc + 1);
      ms_ew_[regime][dr] = (1.0 - cfg_.rate_alpha) * ms_ew_[regime][dr] + cfg_.rate_alpha * ms;
      rate_[regime][dr] = tok_ew_[regime][dr] / ms_ew_[regime][dr];
    };
    upd(d.drafter);
    if (d.hybrid) upd(kCopy);
  }
  if (hold_left_ > 0) {
    if (--hold_left_ == 0) consec_bad_ = cfg_.bad_rounds - 1;   // the probe round that follows re-triggers the hold at once if it is bad
  } else if (d.had_offers && cfg_.use_plain_fallback) {
    if (d.below_plain) {
      if (++consec_bad_ >= cfg_.bad_rounds) {
        hold_left_ = cfg_.hold_rounds;
        consec_bad_ = 0;
      }
    } else {
      consec_bad_ = 0;
    }
  }
  if (d.drafter == kCopy || d.hybrid) {
    if (n_acc == d.k) {
      ++copy_streak_;
      copy_cap_ = cfg_.copy_cap_max;
    } else {
      copy_streak_ = 0;
      copy_cap_ = cfg_.copy_cap_start;
    }
  } else {
    copy_streak_ = 0;
    copy_cap_ = cfg_.copy_cap_start;
  }
}

int Policy::next_drafter(int regime, int64_t ctx_len) {
  (void)ctx_len;
  if (hold_left_ > 0) return -1;
  if (cfg_.skip_model_on_copy_streak && copy_streak_ >= cfg_.copy_streak_needed) return -1;
  int avail[2], n = 0;
  if (cfg_.enabled[kMtp]) avail[n++] = kMtp;
  if (cfg_.enabled[kDflash2]) avail[n++] = kDflash2;
  if (n == 0) return -1;
  if (n == 1) return avail[0];
  int best = avail[0];
  for (int i = 1; i < n; ++i)
    if (rate_[regime][avail[i]] > rate_[regime][best]) best = avail[i];
  const double eps = std::max(cfg_.eps_floor, 1.0 / (1.0 + rounds_ / cfg_.eps_scale));
  if (rand01() < eps) {
    for (int i = 0; i < n; ++i)
      if (avail[i] != best) return avail[i];
  }
  return best;
}

}  // namespace rue::draft
