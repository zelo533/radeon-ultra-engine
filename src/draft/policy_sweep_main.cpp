// rue-policy-sweep: replays the engine's drafting policy (draft::Policy, the code of the round loop) with DFlash2 proposals on many recorded texts and many policy settings in one process, and
// prices the rounds. CPU only (measuring only).
//
// Input: tables of the drafter's proposals at every anchor of a text (src/draft/anchor_table.hpp): the engine's own tables of a request (RUE_ANATOMY_SHADOW=1) or tables converted from a
// recorded capture and its study (--convert). A forecast depends only on the committed text, so a table is exact for ANY cut rule; the replay of the engine's rule reproduces the engine's rounds.
//
//   rue-policy-sweep --convert STUDY_DIR CAPTURE.d2cap OUT.tsv           write the table of a capture (the proposals of rue-dflash2-study, 7 per anchor)
//   rue-policy-sweep --list FILE [--table-list FILE] (--cfg 'name:key=val,key=val' ... | --cfgs FILE) [--per-text] [--threads N]
//     FILE: one text per line, `name group path-of-table`; --table-list: the texts the calibration tables are built from (default: the replayed ones; a text never calibrates itself)
//     keys: rule=lam|ratio  scale=K (lambda = K x achieved rate)  kappa=K (ratio rule: lambda = K x the round's best ratio)  belief=engine|anatomy (the cost table the policy prices with)  decay=D  w=W (prior weight of the live statistics)  table=none|loo|all|group-loo (calibrated prior table built from the other
//           texts, per regime; group-loo: from the texts of the same group only)  tw=W (weight of the table in observations)  tbin=A (shrinkage of a sparse table cell)
//           price=engine|anatomy (how a round is priced; the policy always believes the engine's table)  cap=N (window rows)  d2=ms (drafter run, priced and believed)  bd2=ms (believed only)
//           feat=cal|mg|cp|mgcp (instead of the engine's policy: a calibrated static cut, leave-one-text-out, that uses the target's margin at the row before the anchor (mg) and / or whether the copy
//           drafter proposes the same token (cp); needs tables converted with --convert)  depth=N (proposals offered, <= 7)  plain=0|1 (plain fallback)  split=1 (table of the first half of a text, replayed on the second half only: not used by default)
//   Prints, per setting and group: tokens per second (pooled over the group's texts), the mean of the texts' speeds, tokens per round, rounds.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/common.hpp"
#include "draft/anchor_table.hpp"
#include "draft/dflash2_trace.hpp"
#include "draft/policy.hpp"

using namespace rue;
using namespace rue::draft;

namespace {

template <class T> std::vector<T> slurp_bin(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) fail("cannot read %s", p.c_str());
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<T> v(static_cast<size_t>(n) / sizeof(T));
  if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) fail("read %s", p.c_str());
  std::fclose(f);
  return v;
}

int convert(const std::string& study, const std::string& cap_path, const std::string& out) {
  const Capture cap = read_capture(cap_path);
  const auto pa = slurp_bin<int32_t>(study + "/pos_anchor.bin");
  const auto tok = slurp_bin<int32_t>(study + "/tok.bin");
  const auto conf = slurp_bin<float>(study + "/conf.bin");
  std::vector<int32_t> cp;
  {
    FILE* cf = std::fopen((study + "/copy.bin").c_str(), "rb");
    if (cf) { std::fclose(cf); cp = slurp_bin<int32_t>(study + "/copy.bin"); }
  }
  const size_t n = pa.size() / 2, NP = tok.size() / n;
  if (NP < 7) fail("study holds %zu proposals per anchor, 7 needed", NP);
  int regime0 = kCode;
  for (int i = static_cast<int>(cap.n_prompt) - 1; i >= 0; --i) {
    if (cap.tokens[static_cast<size_t>(i)] == 248069) break;
    if (cap.tokens[static_cast<size_t>(i)] == 248068) { regime0 = kThink; break; }
  }
  FILE* f = std::fopen(out.c_str(), "w");
  if (!f) fail("cannot write %s", out.c_str());
  std::fprintf(f, "# prompt_len %u content_len %zu think_open 248068 think_close 248069 regime0 %d\n# text", cap.n_prompt, cap.tokens.size(), regime0);
  for (size_t i = cap.n_prompt - 1; i < cap.tokens.size(); ++i) std::fprintf(f, " %d", cap.tokens[i]);
  std::fprintf(f, "\npos\tn\tt1\tt2\tt3\tt4\tt5\tt6\tt7\tc1\tc2\tc3\tc4\tc5\tc6\tc7\tmg\tcl\tcp1\tcp2\tcp3\tcp4\tcp5\tcp6\tcp7\n");
  for (size_t i = 0; i < n; ++i) {
    std::fprintf(f, "%d\t7", pa[2 * i]);
    for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%d", tok[i * NP + static_cast<size_t>(j)]);
    for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%.5f", conf[i * NP + static_cast<size_t>(j)]);
    const int64_t prev = static_cast<int64_t>(pa[2 * i]) - 1;   // the row whose token is the anchor
    const float mg = prev >= 0 && static_cast<size_t>(prev) < cap.margin.size() ? cap.margin[static_cast<size_t>(prev)] : 0.0f;
    const int cl = cp.size() > i * 34 + 2 ? cp[i * 34] : 0, cn = cp.size() > i * 34 + 2 ? cp[i * 34 + 1] : 0;
    std::fprintf(f, "\t%.4f\t%d", mg, cl);
    for (int j = 0; j < 7; ++j) std::fprintf(f, "\t%d", j < cn ? cp[i * 34 + 2 + static_cast<size_t>(j)] : -1);
    std::fprintf(f, "\n");
  }
  std::fclose(f);
  return 0;
}

struct Text {
  std::string name, group;
  Table t;
  std::vector<int8_t> regime_at;   // regime of the round that starts at anchor index i
};

// regime of the round at every anchor: the loop follows the reasoning markers in the delivered tokens
void fill_regimes(Text& x) {
  const Table& t = x.t;
  x.regime_at.assign(t.text.size(), static_cast<int8_t>(t.regime0));
  int r = t.regime0;
  for (size_t i = 0; i < t.text.size(); ++i) {
    if (i > 0) {
      if (t.think_open >= 0 && t.text[i] == t.think_open) r = kThink;
      else if (t.think_close >= 0 && t.text[i] == t.think_close) r = kCode;
    }
    x.regime_at[i] = static_cast<int8_t>(r);
  }
}

struct Counts {
  double seen[3][kConfBins][kPriorPos] = {}, hit[3][kConfBins][kPriorPos] = {};
  void add(const Text& x) {
    const Table& t = x.t;
    for (size_t i = 0; i + 1 < t.text.size() && i < t.have.size(); ++i) {
      if (!t.have[i]) continue;
      const int l = t.L(i);
      const Anchor& a = t.anchors[i];
      const int r = x.regime_at[i];
      for (int j = 0; j < a.n && j <= l; ++j) {
        if (i + 1 + static_cast<size_t>(j) >= t.text.size()) break;
        const int b = conf_bin(a.conf[j]);
        const int jj = std::min(j + 1, kPriorPos) - 1;
        seen[r][b][jj] += 1;
        if (j < l) hit[r][b][jj] += 1;
      }
    }
  }
  PriorTable table(double a) const {
    PriorTable pt;
    for (int r = 0; r < 3; ++r) {
      double tot = 0;
      for (int b = 0; b < kConfBins; ++b)
        for (int j = 0; j < kPriorPos; ++j) tot += seen[r][b][j];
      if (tot < 50) continue;
      pt.set[r] = true;
      for (int b = 0; b < kConfBins; ++b) {
        double hs = 0, ss = 0;
        for (int j = 0; j < kPriorPos; ++j) { hs += hit[r][b][j]; ss += seen[r][b][j]; }
        const double pb = (hs + 0.5) / (ss + 1.0);
        for (int j = 0; j < kPriorPos; ++j) pt.p[r][b][j] = static_cast<float>((hit[r][b][j] + a * pb) / (seen[r][b][j] + a));
      }
    }
    return pt;
  }
};

// ---- cut features (statistics only): a calibrated static cut that may use the target's margin at the row before the anchor and whether the copy drafter proposes the same token ----------
// P(proposal j accepted | 1..j-1 accepted) by position, confidence bin and a feature state, shrunk to the same cell without the feature; the cut maximises E - lambda ms with lambda
// the rate the rule itself achieves on the text (iterated). The tables are built from the other texts (leave-one-text-out), so the settings differ in the feature only.
constexpr int kMgBins = 4, kCpStates = 3;
struct FeatCal {
  double seen[7][kConfBins][kMgBins][kCpStates] = {}, hit[7][kConfBins][kMgBins][kCpStates] = {};
  float mg_cut[kMgBins - 1] = {2.f, 5.f, 10.f};
  int mg_bin(float m) const { int b = 0; while (b < kMgBins - 1 && m >= mg_cut[b]) ++b; return b; }
  static int cp_state(const Anchor& a, int j) {
    if (a.copy_len < 8 || a.copy_tok[j] < 0) return 0;
    return a.copy_tok[j] == a.tok[j] ? 1 : 2;
  }
  void add(const Table& t, bool use_mg, bool use_cp) {
    for (size_t i = 0; i + 1 < t.text.size() && i < t.have.size(); ++i) {
      if (!t.have[i]) continue;
      const int l = t.L(i);
      const Anchor& a = t.anchors[i];
      for (int j = 0; j < a.n && j <= l; ++j) {
        if (i + 1 + static_cast<size_t>(j) >= t.text.size()) break;
        const int mb = use_mg ? mg_bin(a.margin_prev) : 0, cs = use_cp ? cp_state(a, j) : 0;
        seen[j][conf_bin(a.conf[j])][mb][cs] += 1;
        if (j < l) hit[j][conf_bin(a.conf[j])][mb][cs] += 1;
      }
    }
  }
  double p(const Anchor& a, int j, bool use_mg, bool use_cp) const {
    const int b = conf_bin(a.conf[j]);
    double hs = 0, ss = 0;
    for (int jj = 0; jj < 7; ++jj)
      for (int m = 0; m < kMgBins; ++m)
        for (int c = 0; c < kCpStates; ++c) { hs += hit[jj][b][m][c]; ss += seen[jj][b][m][c]; }
    const double pb = (hs + 0.5) / (ss + 1.0);
    double hj = 0, sj = 0;   // (position, bin) over the feature states
    for (int m = 0; m < kMgBins; ++m)
      for (int c = 0; c < kCpStates; ++c) { hj += hit[j][b][m][c]; sj += seen[j][b][m][c]; }
    const double pj = (hj + 4.0 * pb) / (sj + 4.0);
    const int mb = use_mg ? mg_bin(a.margin_prev) : 0, cs = use_cp ? cp_state(a, j) : 0;
    double hf = 0, sf = 0;
    for (int m = 0; m < kMgBins; ++m)
      for (int c = 0; c < kCpStates; ++c)
        if ((!use_mg || m == mb) && (!use_cp || c == cs)) { hf += hit[j][b][m][c]; sf += seen[j][b][m][c]; }
    return (hf + 6.0 * pj) / (sf + 6.0);
  }
};

struct Out {
  uint64_t rounds = 0, tokens = 0, verified = 0, accepted = 0, plain = 0, answer_rounds = 0, on_mtp = 0;   // on_mtp: answer rounds the drafter-switching rule (sw=1) gives to the model's own draft block
  double ms = 0;
  double tps() const { return ms > 0 ? 1000.0 * double(tokens) / ms : 0.0; }
};

struct Cfg {
  std::string name = "base";
  bool lambda = true;
  double scale = 1.0, decay = 0.97, w = 6.0, tw = 24.0, tbin = 4.0;
  std::string table = "none", price = "engine";
  int cap = 8, depth = 7;
  double d2 = 0.92, bd2 = -1.0, kappa = 1.0;
  std::string belief = "engine";
  bool sw = false;    // replay the answer-drafter switch of the round loop on the table (which share of the answer rounds it gives to MTP)
  double sw_lo = 2.4, sw_hi = 3.0, sw_alpha = 0.05, sw_init = 3.6, sw_n0 = 0;
  std::string feat;   // "" = the engine's policy; cal|mg|cp|mgcp = the calibrated static cut with those features
  bool plain = true;
};

Cfg parse_cfg(const std::string& s) {
  Cfg c;
  const size_t colon = s.find(':');
  c.name = s.substr(0, colon);
  if (colon == std::string::npos) return c;
  std::string rest = s.substr(colon + 1), item;
  size_t p = 0;
  while (p <= rest.size()) {
    size_t q = rest.find(',', p);
    if (q == std::string::npos) q = rest.size();
    item = rest.substr(p, q - p);
    p = q + 1;
    if (item.empty()) continue;
    const size_t e = item.find('=');
    if (e == std::string::npos) fail("setting '%s' needs key=value", item.c_str());
    const std::string k = item.substr(0, e), v = item.substr(e + 1);
    if (k == "rule") c.lambda = v == "lam";
    else if (k == "scale") c.scale = std::atof(v.c_str());
    else if (k == "decay") c.decay = std::atof(v.c_str());
    else if (k == "w") c.w = std::atof(v.c_str());
    else if (k == "tw") c.tw = std::atof(v.c_str());
    else if (k == "tbin") c.tbin = std::atof(v.c_str());
    else if (k == "table") c.table = v;
    else if (k == "price") c.price = v;
    else if (k == "cap") c.cap = std::atoi(v.c_str());
    else if (k == "depth") c.depth = std::min(7, std::atoi(v.c_str()));
    else if (k == "d2") c.d2 = std::atof(v.c_str());
    else if (k == "bd2") c.bd2 = std::atof(v.c_str());
    else if (k == "plain") c.plain = v != "0";
    else if (k == "kappa") c.kappa = std::atof(v.c_str());
    else if (k == "belief") c.belief = v;
    else if (k == "feat") c.feat = v;
    else if (k == "sw") c.sw = v != "0";
    else if (k == "swlo") c.sw_lo = std::atof(v.c_str());
    else if (k == "swhi") c.sw_hi = std::atof(v.c_str());
    else if (k == "swalpha") c.sw_alpha = std::atof(v.c_str());
    else if (k == "swinit") c.sw_init = std::atof(v.c_str());
    else if (k == "swn0") c.sw_n0 = std::atof(v.c_str());
    else fail("unknown setting '%s'", k.c_str());
  }
  return c;
}

// the engine's measured window table (round_loop.cpp make_window_cost_table), widths above 8 extended linearly
CostTable window_costs(const double (&m0)[8], const double (&m1)[8], double d2_ms, double host_ms) {
  CostTable t;
  t.name = "sweep";
  for (int b = 0; b < kBands; ++b) {
    const double* m = b == 0 ? m0 : m1;
    const double slope = (m[7] - m[3]) / 4.0;
    for (int w = 1; w <= kMaxRows; ++w) t.verify_ms[b][w] = (w <= 8 ? m[w - 1] : m[7] + slope * (w - 8)) / 1000.0;
  }
  t.draft_fixed_ms[kDflash2] = d2_ms;
  t.host_ms = host_ms;
  return t;
}

Out simulate(const Text& x, const Cfg& c, const PriorTable* tab) {
  static const double kEng0[8] = {4059, 4892, 5606, 6340, 6868, 7444, 8183, 8812}, kEng1[8] = {4291, 5248, 6005, 6756, 7399, 8028, 8830, 9513};
  static const double kAna0[8] = {4035, 4894, 5511, 6120, 6652, 7259, 7873, 8555};
  double ana1[8];
  for (int i = 0; i < 8; ++i) ana1[i] = kAna0[i] + (kEng1[i] - kEng0[i]);
  const double bd2 = c.bd2 >= 0 ? c.bd2 : c.d2;
  const bool ana = c.price == "anatomy";
  const CostTable belief = c.belief == "anatomy" ? window_costs(kAna0, ana1, c.bd2 >= 0 ? bd2 : 0.85, 0.20) : window_costs(kEng0, kEng1, bd2, 0.112);
  const CostTable priced = ana ? window_costs(kAna0, ana1, 0.85, 0.20) : window_costs(kEng0, kEng1, c.d2, 0.112);
  PolicyConfig pc;
  pc.enabled[kMtp] = false;
  pc.enabled[kDflash2] = true;
  pc.enabled[kCopy] = false;
  pc.seed = 1;
  pc.lambda_rule = pc.lambda_rule_dflash2 = c.lambda;
  pc.lambda_scale = c.scale;
  pc.ratio_scale = c.kappa;
  pc.decay = c.decay;
  pc.prior_weight = c.w;
  pc.use_plain_fallback = c.plain;
  pc.prior_table_weight = c.tw;
  if (tab) pc.prior_table[kDflash2] = tab;
  Policy policy(pc, belief);
  const Table& t = x.t;
  Out R;
  int regime = t.regime0;
  int sw_cur = kDflash2, sw_until = 0, sw_gap = 32, sw_probing = 0;
  double sw_tok = c.sw_init, sw_psum = 0, sw_n = 0;
  bool sw_probe_round = false;
  const size_t N = t.text.size();
  size_t idx = 0;
  int n_tokens = 0;
  const int max_tokens = std::min<int>(static_cast<int>(N) - 1, static_cast<int>(t.anchors.size()));
  while (n_tokens < max_tokens) {
    const uint32_t pos = t.first_pos + static_cast<uint32_t>(idx);
    const int remaining = max_tokens - n_tokens;
    uint32_t m = static_cast<uint32_t>(c.cap);
    if (pos < 2051) m = std::min<uint32_t>(m, 2051 - pos);
    const int cap = static_cast<int>(std::max(1u, std::min<uint32_t>(m, static_cast<uint32_t>(std::max(1, remaining)))));
    const bool have = idx < t.have.size() && t.have[idx];
    const Anchor* a = have ? &t.anchors[idx] : nullptr;
    const int Lfull = have ? t.L(idx) : 0;
    std::vector<Proposals> offers;
    const int room = cap - 1;
    const bool suspended = policy.model_suspended();
    const int regime_start = regime;
    bool ran = false;
    if (a && room > 0 && !suspended) {
      Proposals o;
      o.drafter = kDflash2;
      for (int j = 0; j < std::min({c.depth, room, a->n}); ++j) {
        o.tok.push_back(a->tok[j]);
        o.conf.push_back(a->conf[j]);
      }
      if (!o.tok.empty()) offers.push_back(std::move(o));
      ran = true;
    }
    Decision dec = policy.decide(offers, static_cast<int64_t>(pos) + 1, regime);
    int k = std::max(0, std::min(dec.k, cap - 1));
    if (k == 0) { dec.drafter = -1; dec.hybrid = false; }
    const int n_acc = std::min(Lfull, k);
    const int emit = std::min(n_acc + 1, remaining);
    R.ms += priced.verify(band_of(static_cast<int64_t>(pos) + 1), k + 1) + (ran ? priced.draft_fixed_ms[kDflash2] : 0.0) + priced.host_ms;
    ++R.rounds;
    R.tokens += static_cast<uint64_t>(emit);
    if (k == 0) ++R.plain; else { R.verified += static_cast<uint64_t>(k); R.accepted += static_cast<uint64_t>(n_acc); }
    for (int j = 0; j < emit; ++j) {
      const int32_t tk = idx + 1 + static_cast<size_t>(j) < N ? t.text[idx + 1 + static_cast<size_t>(j)] : -1;
      if (tk == t.think_open && t.think_open >= 0) regime = kThink;
      else if (tk == t.think_close && t.think_close >= 0) regime = kCode;
    }
    std::vector<int32_t> emitted;
    for (int j = 0; j <= n_acc && idx + 1 + static_cast<size_t>(j) < N; ++j) emitted.push_back(t.text[idx + 1 + static_cast<size_t>(j)]);
    dec.k = k;
    if (c.sw && ran && regime_start != kThink) {   // the answer-drafter switch (round_loop.cpp): D2's tokens per round decide who runs the answer
      ++R.answer_rounds;
      if (sw_cur == kMtp && sw_until <= 0) sw_probe_round = true;
      if (sw_cur == kMtp && !sw_probe_round) { ++R.on_mtp; --sw_until; }
      else if (offers.size() && dec.drafter != kCopy) {
        if (sw_cur == kDflash2) {
          const double al = c.sw_n0 > 0 ? std::max(c.sw_alpha, 1.0 / (c.sw_n0 + sw_n + 1.0)) : c.sw_alpha;   // the first rounds weigh like a running mean seeded with sw_n0 rounds of the starting value
          sw_n += 1.0;
          sw_tok = (1.0 - al) * sw_tok + al * (n_acc + 1);
          if (sw_tok < c.sw_lo) { sw_cur = kMtp; sw_until = sw_gap; }
        } else {
          sw_psum += n_acc + 1;
          if (++sw_probing >= 4) {
            const double mean = sw_psum / 4.0;
            if (mean >= c.sw_hi) { sw_cur = kDflash2; sw_tok = mean; sw_gap = 32; }
            else { sw_gap = std::min(sw_gap * 2, 256); sw_until = sw_gap; }
            sw_probing = 0; sw_psum = 0; sw_probe_round = false;
          }
        }
      }
    }
    policy.observe(offers, dec, n_acc, emitted, static_cast<int64_t>(pos) + 1, regime);
    idx += static_cast<size_t>(emit);
    n_tokens += emit;
    if (idx >= N) break;
  }
  return R;
}


Out simulate_cal(const Text& x, const Cfg& c, const FeatCal& cal, double lambda_per_ms) {
  static const double kEng0[8] = {4059, 4892, 5606, 6340, 6868, 7444, 8183, 8812}, kEng1[8] = {4291, 5248, 6005, 6756, 7399, 8028, 8830, 9513};
  static const double kAna0[8] = {4035, 4894, 5511, 6120, 6652, 7259, 7873, 8555};
  double ana1[8];
  for (int i = 0; i < 8; ++i) ana1[i] = kAna0[i] + (kEng1[i] - kEng0[i]);
  const bool ana = c.price == "anatomy";
  const CostTable priced = ana ? window_costs(kAna0, ana1, 0.85, 0.20) : window_costs(kEng0, kEng1, c.d2, 0.112);
  const bool use_mg = c.feat == "mg" || c.feat == "mgcp", use_cp = c.feat == "cp" || c.feat == "mgcp";
  const Table& t = x.t;
  Out R;
  const size_t N = t.text.size();
  size_t idx = 0;
  int n_tokens = 0;
  const int max_tokens = std::min<int>(static_cast<int>(N) - 1, static_cast<int>(t.anchors.size()));
  while (n_tokens < max_tokens) {
    const uint32_t pos = t.first_pos + static_cast<uint32_t>(idx);
    const int remaining = max_tokens - n_tokens;
    uint32_t m = static_cast<uint32_t>(c.cap);
    if (pos < 2051) m = std::min<uint32_t>(m, 2051 - pos);
    const int cap = static_cast<int>(std::max(1u, std::min<uint32_t>(m, static_cast<uint32_t>(std::max(1, remaining)))));
    const bool have = idx < t.have.size() && t.have[idx];
    const Anchor* a = have ? &t.anchors[idx] : nullptr;
    const int band = band_of(static_cast<int64_t>(pos) + 1);
    const double fixed_ms = priced.draft_fixed_ms[kDflash2] + priced.host_ms;
    int k = 0;
    if (a && cap > 1) {
      double surv = 1.0, E = 1.0, bestv = 1.0 - lambda_per_ms * (priced.verify(band, 1) + fixed_ms);
      for (int kk = 1; kk <= std::min({a->n, cap - 1, c.depth}); ++kk) {
        surv *= cal.p(*a, kk - 1, use_mg, use_cp);
        E += surv;
        const double v = E - lambda_per_ms * (priced.verify(band, kk + 1) + fixed_ms);
        if (v > bestv) { bestv = v; k = kk; }
      }
    }
    const int Lfull = have ? t.L(idx) : 0;
    const int n_acc = std::min(Lfull, k);
    const int emit = std::min(n_acc + 1, remaining);
    R.ms += priced.verify(band, k + 1) + fixed_ms;
    ++R.rounds;
    R.tokens += static_cast<uint64_t>(emit);
    if (k == 0) ++R.plain; else { R.verified += static_cast<uint64_t>(k); R.accepted += static_cast<uint64_t>(n_acc); }
    idx += static_cast<size_t>(emit);
    n_tokens += emit;
    if (idx >= N) break;
  }
  return R;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string list_path, cfgs_path, table_list_path;
    std::vector<std::string> cfg_args;
    bool per_text = false;
    int threads = 4;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--convert") {
        if (i + 3 >= argc) fail("--convert STUDY_DIR CAPTURE OUT");
        return convert(argv[i + 1], argv[i + 2], argv[i + 3]);
      } else if (a == "--list") list_path = need();
      else if (a == "--cfg") cfg_args.push_back(need());
      else if (a == "--cfgs") cfgs_path = need();
      else if (a == "--table-list") table_list_path = need();
      else if (a == "--per-text") per_text = true;
      else if (a == "--threads") threads = std::max(1, std::min(6, std::atoi(need().c_str())));
      else fail("unknown option %s", a.c_str());
    }
    if (list_path.empty()) fail("usage: rue-policy-sweep --list FILE --cfg 'name:key=val,...' [--cfgs FILE] [--per-text] [--threads N]  |  --convert STUDY CAPTURE OUT");
    if (!cfgs_path.empty()) {
      FILE* f = std::fopen(cfgs_path.c_str(), "r");
      if (!f) fail("cannot read %s", cfgs_path.c_str());
      char buf[1024];
      while (std::fgets(buf, sizeof buf, f)) {
        std::string s = buf;
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (!s.empty() && s[0] != '#') cfg_args.push_back(s);
      }
      std::fclose(f);
    }
    if (cfg_args.empty()) cfg_args.push_back("base");
    auto load_list = [&](const std::string& path) {
      std::vector<Text> out;
      FILE* f = std::fopen(path.c_str(), "r");
      if (!f) fail("cannot read %s", path.c_str());
      char name[256], group[256], tpath[2048];
      char line[4096];
      while (std::fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '\n') continue;
        if (std::sscanf(line, "%255s %255s %2047s", name, group, tpath) != 3) continue;
        Text x;
        x.name = name;
        x.group = group;
        if (!load_anchor_table(tpath, x.t)) fail("cannot read table %s", tpath);
        fill_regimes(x);
        out.push_back(std::move(x));
      }
      std::fclose(f);
      return out;
    };
    std::vector<Text> texts = load_list(list_path);
    std::vector<Text> source;   // the texts the calibration tables are built from: the replayed ones, or --table-list
    if (!table_list_path.empty()) source = load_list(table_list_path);
    const std::vector<Text>& src = table_list_path.empty() ? texts : source;
    std::vector<std::string> groups;
    for (const auto& x : texts)
      if (std::find(groups.begin(), groups.end(), x.group) == groups.end()) groups.push_back(x.group);
    std::printf("# %zu texts in %zu groups; threads %d\n", texts.size(), groups.size(), threads);
    std::printf("%-34s", "setting");
    for (const auto& g : groups) std::printf(" %14s", g.c_str());
    std::printf("   (tok/s pooled | mean of texts | tokens per round [| share of the answer rounds on MTP with sw=1])\n");
    for (const std::string& ca : cfg_args) {
      const Cfg c = parse_cfg(ca);
      std::vector<Out> res(texts.size());
      std::vector<PriorTable> tabs(texts.size());
      std::vector<char> has_tab(texts.size(), 0);
      if (c.table != "none") {
        for (size_t i = 0; i < texts.size(); ++i) {
          Counts cn;
          for (size_t j = 0; j < src.size(); ++j) {
            if (c.table == "all") { cn.add(src[j]); continue; }
            if (src[j].name == texts[i].name) continue;           // leave-one-text-out
            if (c.table == "group-loo" && src[j].group != texts[i].group) continue;
            cn.add(src[j]);
          }
          tabs[i] = cn.table(c.tbin);
          has_tab[i] = 1;
        }
      }
      std::atomic<size_t> next{0};
      std::vector<std::thread> pool;
      const bool cal_rule = !c.feat.empty();
      for (int th = 0; th < threads; ++th)
        pool.emplace_back([&] {
          for (size_t i; (i = next.fetch_add(1)) < texts.size();) {
            if (!cal_rule) { res[i] = simulate(texts[i], c, has_tab[i] ? &tabs[i] : nullptr); continue; }
            auto fc = std::make_unique<FeatCal>();
            const bool use_mg = c.feat == "mg" || c.feat == "mgcp", use_cp = c.feat == "cp" || c.feat == "mgcp";
            for (size_t j = 0; j < src.size(); ++j)
              if (src[j].name != texts[i].name) fc->add(src[j].t, use_mg, use_cp);
            double lam = 0.5;   // tokens per ms, iterated to the rate the rule achieves
            Out o;
            for (int it = 0; it < 8; ++it) {
              o = simulate_cal(texts[i], c, *fc, lam);
              lam = double(o.tokens) / std::max(o.ms, 1e-9);
            }
            res[i] = o;
          }
        });
      for (auto& th : pool) th.join();
      std::printf("%-34s", c.name.c_str());
      double all_ms = 0, all_tok = 0;
      for (const auto& g : groups) {
        double ms = 0, tok = 0, rounds = 0, sum = 0;
        int n = 0;
        for (size_t i = 0; i < texts.size(); ++i)
          if (texts[i].group == g) { ms += res[i].ms; tok += double(res[i].tokens); rounds += double(res[i].rounds); sum += res[i].tps(); ++n; }
        all_ms += ms;
        all_tok += tok;
        std::printf(" %5.1f|%5.1f|%4.2f", ms > 0 ? 1000.0 * tok / ms : 0.0, n ? sum / n : 0.0, rounds > 0 ? tok / rounds : 0.0);
        if (c.sw) { double ar = 0, om = 0; for (size_t i = 0; i < texts.size(); ++i) if (texts[i].group == g) { ar += double(res[i].answer_rounds); om += double(res[i].on_mtp); } std::printf("[%3.0f%%]", ar > 0 ? 100.0 * om / ar : 0.0); }
      }
      std::printf("\n");
      if (per_text)
        for (size_t i = 0; i < texts.size(); ++i)
          std::printf("    %-20s %-8s rounds %5llu tokens %5llu (%.3f/round) verified %5llu accepted %5llu plain %4llu  %.1f tok/s\n", texts[i].name.c_str(), texts[i].group.c_str(),
                      (unsigned long long)res[i].rounds, (unsigned long long)res[i].tokens, double(res[i].tokens) / std::max<uint64_t>(res[i].rounds, 1), (unsigned long long)res[i].verified,
                      (unsigned long long)res[i].accepted, (unsigned long long)res[i].plain, res[i].tps());
      (void)all_ms;
      (void)all_tok;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-policy-sweep: %s\n", e.what());
    return 1;
  }
}
