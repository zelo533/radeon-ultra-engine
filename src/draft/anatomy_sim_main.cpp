// rue-anatomy-sim: replays the round loop of `--draft dflash2` on a table of the drafter's proposals at EVERY anchor of one generated text (written by the engine with
// RUE_ANATOMY_SHADOW=1: PREFIX.N.anchors.tsv) and prices the rounds with a cost model. Measuring only; CPU only.
//
// The text is fixed (greedy, or a fixed seed), and a DFlash2 proposal is a function of the committed text alone, so the table holds what every possible round would have been offered.
// A round is replayed exactly as RoundLoop::generate does it: the offer is the first min(7, room) proposals of the anchor, the cut comes from draft::Policy::decide (the real policy
// code, observed with the real outcome), the accepted prefix is what the text says. With the engine's own cut the replay reproduces the real trajectory (same rounds, same cuts).
// Other cut rules (fixed k, a confidence threshold, the best cut in hindsight of every round, the optimum over the whole text by dynamic programming) are priced with the same model.
//
//   rue-anatomy-sim --anchors FILE [--verify-us v1,..,v8] [--fixed-us X] [--band 0] [--rule policy|fixed:K|conf:T|myopic|opt] [--rounds-out FILE] [--ctx-pos0 P] [--old-cut]
//
// Time model of a round: verify_us[rows] + fixed_us (everything else: the drafter, the hand-over gaps, the host). The policy's own beliefs are the engine's cost table
// (draft::CostTable of RoundOptions defaults) unless --policy-fixed-ms / --policy-verify-us are given.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "draft/anchor_table.hpp"
#include "draft/policy.hpp"

using namespace rue::draft;

namespace {

// P(proposal j hit | 1..j-1 hit) by position and confidence bin, counted over every anchor of some tables (a cut rule that knows the drafter's calibration exactly)
struct Calib {
  double seen[7][8] = {}, hit[7][8] = {};
  void add(const Table& t) {
    for (size_t i = 0; i + 1 < t.text.size() && i < t.have.size(); ++i) {
      if (!t.have[i]) continue;
      const int l = t.L(i);
      const Anchor& a = t.anchors[i];
      for (int j = 0; j < a.n && j <= l; ++j) {
        if (i + 1 + static_cast<size_t>(j) >= t.text.size()) break;
        const int b = std::min(7, static_cast<int>(a.conf[j] * 8));
        seen[j][b] += 1;
        if (j < l) hit[j][b] += 1;
      }
    }
  }
  double p(int j, double conf) const {
    const int b = std::min(7, static_cast<int>(conf * 8));
    double hs = 0, ss = 0;
    for (int jj = 0; jj < 7; ++jj) { hs += hit[jj][b]; ss += seen[jj][b]; }
    const double pb = (hs + 0.5) / (ss + 1.0);
    return (hit[j][b] + 4.0 * pb) / (seen[j][b] + 4.0);
  }
};

std::vector<double> parse_list(const std::string& s) {
  std::vector<double> v;
  std::istringstream is(s);
  std::string x;
  while (std::getline(is, x, ',')) v.push_back(std::atof(x.c_str()));
  return v;
}

// engine defaults (RoundOptions, measured table of make_window_cost_table band 0 and 1)
const double kVerifyBand0[8] = {4059, 4892, 5606, 6340, 6868, 7444, 8183, 8812};
const double kVerifyBand1[8] = {4291, 5248, 6005, 6756, 7399, 8028, 8830, 9513};

struct Model {
  double forecast_us = 800;   // the part of fixed_us a round that reuses the old tail does not pay
  std::vector<double> verify_us = std::vector<double>(kVerifyBand0, kVerifyBand0 + 8);
  double fixed_us = 920 + 112;
  double v(int rows) const { return verify_us[static_cast<size_t>(std::min(8, std::max(1, rows)) - 1)]; }
  double round_us(int rows) const { return v(rows) + fixed_us; }
};

CostTable engine_costs(const Model& pm, double policy_fixed_ms, bool follow) {
  CostTable t;
  t.name = "sim";
  Model hi;   // bands 1..3: the engine's table of 8,000 positions
  hi.verify_us = std::vector<double>(kVerifyBand1, kVerifyBand1 + 8);
  for (int b = 0; b < kBands; ++b) {
    const Model& m = (b == 0 || follow) ? pm : hi;
    for (int w = 1; w <= kMaxRows; ++w) {
      const int r = std::min(w, 8);
      const double extra = w > 8 ? (m.v(8) - m.v(4)) / 4.0 * (w - 8) : 0.0;
      t.verify_ms[b][w] = (m.v(r) + extra) / 1000.0;
    }
  }
  t.draft_fixed_ms[kDflash2] = policy_fixed_ms;
  t.draft_fixed_ms[kMtp] = 0.102;
  t.draft_step_ms[kMtp] = 0.147;
  t.host_ms = 0.112;
  return t;
}

bool g_lambda_d2 = false;   // --old-cut: DFlash2 offers cut by E - lambda ms (the engine's rule before the ratio rule became the default)

struct RoundOut {
  uint32_t pos;
  int regime, cap_rows, n_off, k, n_acc, L, rows, hold;
  double exp_tok;
};

struct Result {
  std::string name;
  uint64_t rounds = 0, tokens = 0, verified = 0, accepted = 0, plain = 0, tail_rounds = 0, tail_verified = 0, tail_accepted = 0;
  double time_us = 0;
  uint64_t rows_hist[34] = {};
  uint64_t end_first_wrong = 0, end_all_accepted_full = 0, end_conf_cut = 0, end_cap = 0, end_plain_with_offer = 0, end_text = 0;
  std::vector<RoundOut> rr;
  double tps() const { return time_us > 0 ? 1e6 * double(tokens) / time_us : 0; }
};

// The real round loop on the table. `rule`: "policy", "fixed:K", "conf:T" (offer ends before the first proposal below T, then the policy's cut is not used: all of them), "myopic", "opt".
Result run(const Table& t, const Model& mod, const CostTable& costs, const std::string& rule, int max_tokens, double d2cut = 0.0, const Calib* cal = nullptr, double lambda = 0.0) {
  Result R;
  R.name = rule;
  PolicyConfig pc;
  pc.enabled[kMtp] = false;
  pc.enabled[kDflash2] = true;
  pc.enabled[kCopy] = false;
  pc.mtp_depth = 4;
  pc.seed = 1;
  pc.lambda_rule = true;
  pc.lambda_rule_dflash2 = g_lambda_d2;
  Policy policy(pc, costs);
  int regime = t.regime0;
  const bool tail_rule = rule.rfind("tail:", 0) == 0;
  const int tail_k = tail_rule ? std::atoi(rule.c_str() + 5) : 0;
  const bool use_policy = rule == "policy" || rule == "policyd2cut" || tail_rule;
  std::vector<int32_t> tail_tok;
  std::vector<float> tail_conf;
  const size_t N = t.text.size();   // text[0] = anchor of the first round; text[i] is at position first_pos + i
  size_t idx = 0;                   // index of the anchor in the text
  int n_tokens = 0;
  // opt: backward DP over anchors: best[i] = least time to emit everything from anchor i to the end (tokens = max_tokens in total from the first anchor)
  std::vector<double> best;
  std::vector<int> bestk;
  auto cap_for = [&](size_t i, int remaining) {
    const uint32_t p0 = t.first_pos + static_cast<uint32_t>(i);
    uint32_t m = 8;
    if (p0 < 2051) m = std::min<uint32_t>(m, 2051 - p0);
    return static_cast<int>(std::max(1u, std::min<uint32_t>(m, static_cast<uint32_t>(std::max(1, remaining)))));
  };
  const int total = max_tokens;
  if (rule == "opt") {
    // state: (anchor index i, tokens emitted so far e): tokens remaining = total - e; the anchor index is i = e (every round emits exactly the tokens that move the anchor)
    best.assign(static_cast<size_t>(total) + 1, 0.0);
    bestk.assign(static_cast<size_t>(total) + 1, 0);
    for (int e = total - 1; e >= 0; --e) {
      const size_t i = static_cast<size_t>(e);
      const int cap = cap_for(i, total - e);
      const int Li = i < t.have.size() && t.have[i] ? t.L(i) : 0;
      double b = 1e30;
      int bk = 0;
      for (int k = 0; k <= cap - 1 && k <= 7; ++k) {
        const int n_acc = std::min(Li, k);
        const int emit = std::min(n_acc + 1, total - e);
        // a round with k = 0 still pays the drafter in the engine's loop (the forecast runs before the cut): the same fixed cost
        const double c2 = mod.round_us(k + 1) + best[static_cast<size_t>(e + emit)];
        if (c2 < b) { b = c2; bk = k; }
      }
      best[static_cast<size_t>(e)] = b;
      bestk[static_cast<size_t>(e)] = bk;
    }
  }
  while (n_tokens < max_tokens) {
    const uint32_t pos = t.first_pos + static_cast<uint32_t>(idx);
    const int remaining = max_tokens - n_tokens;
    const int cap = cap_for(idx, remaining);
    const bool have = idx < t.have.size() && t.have[idx];
    const Anchor* a = have ? &t.anchors[idx] : nullptr;
    const int Lfull = have ? t.L(idx) : 0;
    int k = 0, n_off = 0;
    double exp_tok = 1;
    bool hold = false;
    std::vector<Proposals> offers;
    Decision dec;
    const int room = cap - 1;
    const bool suspended = (rule == "policy" || tail_rule) && policy.model_suspended();
    const bool use_tail = tail_rule && !tail_tok.empty() && room > 0;
    if (use_tail) {   // the old tail (the proposals after the first wrong one) is offered instead of a fresh forecast
      Proposals o;
      o.drafter = kDflash2;
      for (size_t j = 0; j < tail_tok.size() && static_cast<int>(j) < room; ++j) { o.tok.push_back(tail_tok[j]); o.conf.push_back(tail_conf[j]); }
      n_off = static_cast<int>(o.tok.size());
      k = std::min<int>(tail_k, n_off);
      int l = 0;
      while (l < n_off && idx + 1 + static_cast<size_t>(l) < N && o.tok[static_cast<size_t>(l)] == t.text[idx + 1 + static_cast<size_t>(l)]) ++l;
      tail_tok.clear();
      tail_conf.clear();
      const int n_acc_t = std::min(l, k);
      const int emit_t = std::min(n_acc_t + 1, remaining);
      R.time_us += mod.round_us(k + 1) - mod.forecast_us;
      ++R.rounds;
      R.tokens += static_cast<uint64_t>(emit_t);
      ++R.rows_hist[std::min(k + 1, 33)];
      ++R.tail_rounds;
      R.tail_verified += static_cast<uint64_t>(k);
      R.tail_accepted += static_cast<uint64_t>(n_acc_t);
      if (k == 0) ++R.plain; else { R.verified += static_cast<uint64_t>(k); R.accepted += static_cast<uint64_t>(n_acc_t); }
      R.rr.push_back({pos, regime, cap, n_off, k, n_acc_t, l, k + 1, 2, 0.0});
      for (int j = 0; j < emit_t; ++j) {
        const int32_t tk = idx + 1 + static_cast<size_t>(j) < N ? t.text[idx + 1 + static_cast<size_t>(j)] : -1;
        if (tk == t.think_open && t.think_open >= 0) regime = kThink;
        else if (tk == t.think_close && t.think_close >= 0) regime = kCode;
      }
      idx += static_cast<size_t>(emit_t);
      n_tokens += emit_t;
      if (idx >= N) break;
      continue;
    }
    if (a && room > 0 && !suspended) {
      Proposals o;
      o.drafter = kDflash2;
      const int depth = std::min(7, room);
      for (int j = 0; j < std::min(depth, a->n); ++j) {
        o.tok.push_back(a->tok[j]);
        o.conf.push_back(a->conf[j]);
      }
      n_off = static_cast<int>(o.tok.size());
      if (d2cut > 0) {
        size_t keep = 0;
        while (keep < o.conf.size() && o.conf[keep] >= static_cast<float>(d2cut)) ++keep;
        o.tok.resize(keep);
        o.conf.resize(keep);
      }
      if (!o.tok.empty()) offers.push_back(o);
    }
    if (use_policy) {
      dec = policy.decide(offers, static_cast<int64_t>(pos) + 1, regime);
      k = std::min(dec.k, cap - 1);
      k = std::max(k, 0);
      exp_tok = dec.exp_tokens;
      hold = dec.hold;
    } else if (rule.rfind("fixed:", 0) == 0) {
      const int K = std::atoi(rule.c_str() + 6);
      k = std::min<int>(K, static_cast<int>(offers.empty() ? 0 : offers[0].tok.size()));
      k = std::min(k, cap - 1);
    } else if (rule == "cal" && cal) {
      // the cut that maximises E[tokens] - lambda us with the exact calibration (lambda = the rate the loop achieves, iterated by the caller)
      double surv = 1.0, E = 1.0, bestv = 1.0 - lambda * mod.round_us(1);
      k = 0;
      for (int kk = 1; kk <= std::min(n_off, cap - 1); ++kk) {
        surv *= cal->p(kk - 1, a->conf[kk - 1]);
        E += surv;
        const double v = E - lambda * mod.round_us(kk + 1);
        if (v > bestv) { bestv = v; k = kk; }
      }
    } else if (rule == "myopic") {
      // the cut that maximises tokens per us of THIS round, knowing the outcome (L)
      double bestr = 1.0 / mod.round_us(1);
      for (int kk = 1; kk <= std::min(n_off, cap - 1); ++kk) {
        const double r = (std::min(Lfull, kk) + 1) / mod.round_us(kk + 1);
        if (r > bestr) { bestr = r; k = kk; }
      }
    } else if (rule == "opt") {
      k = bestk[static_cast<size_t>(n_tokens)];
      k = std::min<int>(k, n_off);
      k = std::min(k, cap - 1);
    }
    const int n_acc = std::min(Lfull, k);
    const int emit = std::min(n_acc + 1, remaining);
    // round time: verify of k + 1 rows + the fixed part (when the drafter did not run - suspended by the policy - it is not paid)
    R.time_us += mod.round_us(k + 1);
    ++R.rounds;
    R.tokens += static_cast<uint64_t>(emit);
    ++R.rows_hist[std::min(k + 1, 33)];
    if (k == 0) ++R.plain; else { R.verified += static_cast<uint64_t>(k); R.accepted += static_cast<uint64_t>(n_acc); }
    // where the round ended
    if (k == 0) { if (n_off > 0) ++R.end_plain_with_offer; }
    else if (n_acc < k) ++R.end_first_wrong;
    else if (k == n_off && n_off == 7) ++R.end_all_accepted_full;
    else if (k == cap - 1 && cap < 8) ++R.end_cap;
    else if (k == n_off) ++R.end_text;
    else ++R.end_conf_cut;
    R.rr.push_back({pos, regime, cap, n_off, k, n_acc, Lfull, k + 1, hold ? 1 : 0, exp_tok});
    if (tail_rule && a && k > n_acc && Lfull == n_acc && Lfull + 1 < a->n) {   // the round ended at a wrong proposal: keep what came after it
      tail_tok.assign(a->tok + Lfull + 1, a->tok + a->n);
      tail_conf.assign(a->conf + Lfull + 1, a->conf + a->n);
    }
    // the real loop updates the regime from the delivered tokens BEFORE it hands the round to Policy::observe
    for (int j = 0; j < emit; ++j) {
      const int32_t tk = idx + 1 + static_cast<size_t>(j) < N ? t.text[idx + 1 + static_cast<size_t>(j)] : -1;
      if (tk == t.think_open && t.think_open >= 0) regime = kThink;
      else if (tk == t.think_close && t.think_close >= 0) regime = kCode;
    }
    if (use_policy) {
      std::vector<int32_t> emitted;
      for (int j = 0; j <= n_acc && idx + 1 + static_cast<size_t>(j) < N; ++j) emitted.push_back(t.text[idx + 1 + static_cast<size_t>(j)]);
      policy.observe(offers, dec, n_acc, emitted, static_cast<int64_t>(pos) + 1, regime);
    }
    idx += static_cast<size_t>(emit);
    n_tokens += emit;
    if (idx >= N) break;
  }
  return R;
}

void print(const Result& r, const Model& m) {
  std::printf("%-14s rounds %5llu tokens %5llu (%.3f/round) rows/round %.3f drafts verified %llu accepted %llu (%.1f%%) plain-rounds %llu | modelled %.1f ms = %.1f tok/s\n", r.name.c_str(),
              (unsigned long long)r.rounds, (unsigned long long)r.tokens, double(r.tokens) / std::max<uint64_t>(r.rounds, 1), [&] { double s = 0; for (int w = 1; w <= 33; ++w) s += double(r.rows_hist[w]) * w; return s / std::max<uint64_t>(r.rounds, 1); }(),
              (unsigned long long)r.verified, (unsigned long long)r.accepted, r.verified ? 100.0 * double(r.accepted) / double(r.verified) : 0.0, (unsigned long long)r.plain, r.time_us / 1000.0, r.tps());
  if (r.tail_rounds) std::printf("%-14s tail rounds %llu: verified %llu accepted %llu\n", "", (unsigned long long)r.tail_rounds, (unsigned long long)r.tail_verified, (unsigned long long)r.tail_accepted);
  std::printf("%-14s ends: first-wrong %llu, all-7-accepted %llu, policy-cut(all accepted, k<offered) %llu, cap<8 rows %llu, end-of-text %llu, k=0 with an offer %llu | rows:", "", (unsigned long long)r.end_first_wrong,
              (unsigned long long)r.end_all_accepted_full, (unsigned long long)r.end_conf_cut, (unsigned long long)r.end_cap, (unsigned long long)r.end_text, (unsigned long long)r.end_plain_with_offer);
  for (int w = 1; w <= 8; ++w) std::printf(" %d:%llu", w, (unsigned long long)r.rows_hist[w]);
  std::printf("\n");
  (void)m;
}

}  // namespace

int main(int argc, char** argv) {
  std::string fn, rounds_out, rules = "policy,opt,myopic,fixed:7,fixed:3,fixed:5";
  Model mod;
  double policy_fixed_ms = 0.92;
  bool policy_follow = false;
  std::vector<double> policy_verify;
  std::vector<std::string> calfiles;
  int max_tokens = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&]() { return std::string(argv[++i]); };
    if (a == "--anchors") fn = val();
    else if (a == "--verify-us") mod.verify_us = parse_list(val());
    else if (a == "--fixed-us") mod.fixed_us = std::atof(val().c_str());
    else if (a == "--rules") rules = val();
    else if (a == "--cal-from") { std::istringstream is(val()); std::string x; while (std::getline(is, x, ',')) calfiles.push_back(x); }
    else if (a == "--forecast-us") mod.forecast_us = std::atof(val().c_str());
    else if (a == "--rounds-out") rounds_out = val();
    else if (a == "--policy-fixed-ms") policy_fixed_ms = std::atof(val().c_str());
    else if (a == "--policy-verify-us") policy_verify = parse_list(val());
    else if (a == "--policy-follow") policy_follow = true;   // the policy believes the model's own costs (fixed_us as its drafter cost)
    else if (a == "--max-tokens") max_tokens = std::atoi(val().c_str());
    else if (a == "--old-cut") g_lambda_d2 = true;
    else if (a == "--band1") mod.verify_us = std::vector<double>(kVerifyBand1, kVerifyBand1 + 8);
  }
  if (fn.empty()) { std::fprintf(stderr, "usage: rue-anatomy-sim --anchors FILE [--verify-us ..] [--fixed-us X] [--rules a,b] [--rounds-out FILE]\n"); return 2; }
  Table t;
  if (!load_anchor_table(fn, t)) { std::fprintf(stderr, "cannot read %s\n", fn.c_str()); return 1; }
  // the number of generated tokens: the text after the first anchor
  if (max_tokens <= 0) max_tokens = std::min<int>(static_cast<int>(t.text.size()) - 1, static_cast<int>(t.anchors.size()));   // the last anchors of a capture have no forecast: stop where the table ends
  int missing = 0;
  for (size_t i = 0; i + 1 < t.text.size() && i < t.have.size(); ++i) missing += t.have[i] ? 0 : 1;
  std::printf("# %s: prompt %u, text %zu tokens, anchors %zu (missing among the first %d: %d), regime0 %d\n", fn.c_str(), t.prompt_len, t.text.size(), t.anchors.size(), max_tokens, missing, t.regime0);
  // anchor statistics over ALL anchors: L distribution
  {
    uint64_t hist[8] = {};
    double sumL = 0;
    int n = 0;
    for (size_t i = 0; i + 1 < t.text.size() && i < t.have.size(); ++i) {
      if (!t.have[i]) continue;
      const int l = t.L(i);
      ++hist[l];
      sumL += l;
      ++n;
    }
    std::printf("# all anchors: mean L %.3f (accepted prefix of 7 if all were verified); L hist:", n ? sumL / n : 0.0);
    for (int l = 0; l <= 7; ++l) std::printf(" %d:%llu", l, (unsigned long long)hist[l]);
    std::printf("\n");
  }
  const double pf = policy_follow ? mod.fixed_us / 1000.0 : policy_fixed_ms;
  Model pm;   // the policy's own belief: the engine's measured table (or the follow model)
  if (policy_follow) pm = mod;
  if (!policy_verify.empty()) pm.verify_us = policy_verify;
  const CostTable costs = engine_costs(pm, pf, policy_follow);
  std::vector<std::string> rl;
  {
    std::istringstream is(rules);
    std::string x;
    while (std::getline(is, x, ',')) rl.push_back(x);
  }
  Calib cal;
  cal.add(t);   // in-sample calibration (the table's own); --cal-from adds / replaces by other tables
  if (!calfiles.empty()) {
    cal = Calib();
    for (const std::string& cf : calfiles) {
      Table ct;
      if (load_anchor_table(cf, ct)) cal.add(ct);
    }
  }
  for (const std::string& r : rl) {
    std::string rule = r;
    double d2cut = 0;
    if (r.rfind("conf:", 0) == 0) { d2cut = std::atof(r.c_str() + 5); rule = "policyd2cut"; }
    Result R;
    if (rule == "cal") {   // Dinkelbach: lambda = the achieved rate of the rule itself
      double lam = 1e-3 * 0.5;
      for (int it = 0; it < 8; ++it) {
        R = run(t, mod, costs, rule, max_tokens, 0.0, &cal, lam);
        lam = double(R.tokens) / R.time_us;
      }
    } else {
      R = run(t, mod, costs, rule, max_tokens, d2cut);
    }
    R.name = r;
    print(R, mod);
    if (r == "policy" && !rounds_out.empty()) {
      if (FILE* f = std::fopen(rounds_out.c_str(), "w")) {
        std::fprintf(f, "pos\tregime\tcap_rows\tn_off\tk\tn_acc\tL\texp_tok\thold\n");
        for (const auto& x : R.rr) std::fprintf(f, "%u\t%d\t%d\t%d\t%d\t%d\t%d\t%.4f\t%d\n", x.pos, x.regime, x.cap_rows, x.n_off, x.k, x.n_acc, x.L, x.exp_tok, x.hold);
        std::fclose(f);
      }
    }
  }
  return 0;
}
