// rue-dflash2-replay: the engine's drafting policy (draft::Policy, the code of the round loop) replayed on the DFlash2 proposals recorded by rue-dflash2-study for EVERY anchor of a capture
// (a forecast depends only on the committed rows, so the table is exact for any policy). Rounds are priced as RoundLoop prices them: verify(band, rows) from the measured window table
// (widths above 8 extended linearly or by the expert-union model, --wide), + the drafter run of the same submit (d2_ms) + host_ms.
//   rue-dflash2-replay --study DIR --capture F.d2cap [--copy] [--d2-ms 0.92] [--host-ms 0.112] [--wide linear|union] [--rows-cap N (window cap in rows, default 8 = the engine today)] [--json OUT] [--limit N] [--no-lambda | --lambda]
// Prints tokens per round, offered / accepted by proposal index, rows histogram and the priced speed (tokens per second).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/dflash2_trace.hpp"
#include "draft/policy.hpp"
#include "draft/policy_json.hpp"

using namespace rue;
using namespace rue::draft;

namespace {
template <class T> std::vector<T> slurp_bin(const std::string& p) {
  FILE* f = std::fopen(p.c_str(), "rb");
  if (!f) return {};
  std::fseek(f, 0, SEEK_END);
  const long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<T> v(static_cast<size_t>(n) / sizeof(T));
  if (std::fread(v.data(), sizeof(T), v.size(), f) != v.size()) fail("read %s", p.c_str());
  std::fclose(f);
  return v;
}

// the measured window table of the engine (round_loop.cpp make_window_cost_table), widths above 8 by a rule
CostTable make_table(double d2_ms, double host_ms, const std::string& wide) {
  CostTable t;
  t.name = "engine table";
  static const double kMs[2][8] = {{3.736, 4.490, 5.074, 5.667, 6.198, 6.694, 7.258, 7.908}, {3.929, 4.757, 5.490, 6.121, 6.771, 7.461, 8.050, 8.582}};
  for (int b = 0; b < kBands; ++b) {
    const double* m = kMs[b == 0 ? 0 : 1];
    const double slope = (m[7] - m[3]) / 4.0;
    for (int w = 1; w <= kMaxRows; ++w) {
      if (w <= 8) t.verify_ms[b][w] = m[w - 1];
      else if (wide == "union") {
        // 4.06 + dense per-row + expert-union growth (DESIGN 4.5: 8 + 5.45 (W-1)^0.75 experts per layer, ~0.126 ms per added expert of all layers): calibrated so that W = 8 is the measured value
        auto U = [](int W) { return 8.0 + 5.45 * std::pow(double(W - 1), 0.75); };
        const double per_exp = 0.126;
        const double dense = (m[7] - m[0] - (U(8) - U(1)) * per_exp) / 7.0;
        t.verify_ms[b][w] = m[7] + dense * (w - 8) + (U(w) - U(8)) * per_exp;
      } else t.verify_ms[b][w] = m[7] + slope * (w - 8);
    }
  }
  t.draft_fixed_ms[kDflash2] = d2_ms;
  t.host_ms = host_ms;
  return t;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string study, cap_path, json_out, wide = "linear";
    double d2_ms = 0.92, host_ms = 0.112;
    bool copy = false;
    int lambda = -1;   // -1: the engine's defaults (E - lambda ms for MTP offers, the ratio for DFlash2 offers), 1 / 0: that rule for both
    std::string mtp_path, model_rule = "dflash2", mtp_key = "S";
    int mtp_depth_think = 3, mtp_depth_answer = 4;
    double mtp_fixed = 0.1128, mtp_step = 0.1388;
    int limit = 1 << 30, rows_cap = 8, warm = 0;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--study") study = need();
      else if (a == "--capture") cap_path = need();
      else if (a == "--copy") copy = true;
      else if (a == "--d2-ms") d2_ms = std::atof(need().c_str());
      else if (a == "--host-ms") host_ms = std::atof(need().c_str());
      else if (a == "--wide") wide = need();
      else if (a == "--json") json_out = need();
      else if (a == "--limit") limit = std::atoi(need().c_str());
      else if (a == "--rows-cap") rows_cap = std::atoi(need().c_str());
      else if (a == "--warm") warm = std::atoi(need().c_str());   // replay the text this many extra times first with the same policy object (what a learned policy would reach)
      else if (a == "--no-lambda") lambda = 0;
      else if (a == "--lambda") lambda = 1;
      else if (a == "--mtp") mtp_path = need();
      else if (a == "--model") model_rule = need();   // dflash2 | mtp | regime (think -> mtp, answer -> dflash2) | both (both run every round)
      else if (a == "--mtp-depth") { mtp_depth_think = mtp_depth_answer = std::atoi(need().c_str()); }
      else if (a == "--mtp-key") mtp_key = need();
      else fail("unknown option %s", a.c_str());
    }
    if (study.empty() || cap_path.empty()) fail("usage: rue-dflash2-replay --study DIR --capture F.d2cap");
    const Capture cap = read_capture(cap_path);
    const auto pa = slurp_bin<int32_t>(study + "/pos_anchor.bin");
    const auto tok = slurp_bin<int32_t>(study + "/tok.bin");
    const auto conf = slurp_bin<float>(study + "/conf.bin");
    const auto cp = slurp_bin<int32_t>(study + "/copy.bin");
    const size_t n = pa.size() / 2, NP = tok.size() / n;
    std::map<int64_t, size_t> at;
    for (size_t i = 0; i < n; ++i) at[pa[2 * i]] = i;
    std::map<int64_t, std::pair<std::vector<int32_t>, std::vector<float>>> mtp;   // anchor -> tokens, margins
    if (!mtp_path.empty()) {
      FILE* mf = std::fopen(mtp_path.c_str(), "r");
      if (!mf) fail("cannot read %s", mtp_path.c_str());
      std::string line;
      int ch;
      while ((ch = std::fgetc(mf)) != EOF) {
        if (ch != '\n') { line.push_back(static_cast<char>(ch)); continue; }
        const JV j = parse_json(line);
        line.clear();
        const JV* c = j.get(mtp_key);
        if (!c) continue;
        std::vector<float> m;
        for (double x : c->get("m")->doubles()) m.push_back(static_cast<float>(x));
        mtp[static_cast<int64_t>(j.number("a", -1))] = {c->get("t")->ints(), m};
      }
      std::fclose(mf);
    }
    CostTable costs = make_table(d2_ms, host_ms, wide);
    costs.draft_fixed_ms[kMtp] = mtp_fixed;
    costs.draft_step_ms[kMtp] = mtp_step;
    PolicyConfig pc;
    pc.enabled[kMtp] = model_rule != "dflash2";   // adaptive: both enabled
    pc.enabled[kDflash2] = model_rule != "mtp";
    pc.enabled[kCopy] = copy;
    if (lambda >= 0) pc.lambda_rule = pc.lambda_rule_dflash2 = lambda != 0;
    Policy policy(pc, costs);
    const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1;
    const int n_prompt = static_cast<int>(cap.n_prompt);
    int regime = kCode;
    for (int i = n_prompt - 1; i >= 0; --i) {
      if (cap.tokens[i] == 248069) break;
      if (cap.tokens[i] == 248068) { regime = kThink; break; }
    }
    const int n_pass = warm + 1;
    double ms = 0;
    long rounds = 0, tokens = 0, plain = 0, offered_rows = 0, accepted_rows = 0, model_runs = 0;
    long off_at[34] = {}, acc_at[34] = {}, rows_hist[34] = {}, by_regime_tok[3] = {}, by_regime_rounds[3] = {};
    double by_regime_ms[3] = {};
    long copy_rounds = 0, susp_rounds = 0, k0_with_offer = 0, d2_runs = 0;
    for (int pass = 0; pass < n_pass; ++pass) {
    if (pass > 0 || true) {   // statistics of the LAST pass only; the policy keeps what it learned
      ms = 0; rounds = tokens = plain = offered_rows = accepted_rows = model_runs = 0; copy_rounds = susp_rounds = k0_with_offer = d2_runs = 0;
      std::memset(off_at, 0, sizeof off_at); std::memset(acc_at, 0, sizeof acc_at); std::memset(rows_hist, 0, sizeof rows_hist);
      std::memset(by_regime_tok, 0, sizeof by_regime_tok); std::memset(by_regime_rounds, 0, sizeof by_regime_rounds); std::memset(by_regime_ms, 0, sizeof by_regime_ms);
      regime = kCode;
      for (int i = n_prompt - 1; i >= 0; --i) {
        if (cap.tokens[i] == 248069) break;
        if (cap.tokens[i] == 248068) { regime = kThink; break; }
      }
    }
    for (int64_t P = p0; at.count(P) && tokens < limit;) {
      const size_t idx = at[P];
      std::vector<Proposals> offers;
      bool ran_d2 = false, ran_mtp = false;
      const int64_t ctx_for_choice = P + 1;
      int mtp_steps = 0;
      if (!policy.model_suspended()) {
        int ad = -2;
        if (model_rule == "adaptive") ad = policy.next_drafter(regime, ctx_for_choice);
        const bool want_mtp = model_rule == "mtp" || model_rule == "both" || (model_rule == "regime" && regime == kThink) || ad == kMtp;
        const bool want_d2 = model_rule == "dflash2" || model_rule == "both" || (model_rule == "regime" && regime != kThink) || ad == kDflash2;
        if (want_d2) {
          Proposals o;
          o.drafter = kDflash2;
          const int kk = std::min<int>(NP, rows_cap - 1);
          o.tok.assign(tok.begin() + idx * NP, tok.begin() + idx * NP + kk);
          o.conf.assign(conf.begin() + idx * NP, conf.begin() + idx * NP + kk);
          offers.push_back(std::move(o));
          ran_d2 = true;
        }
        if (want_mtp && mtp.count(P)) {
          const auto& mt = mtp[P];
          const int depth = std::min<int>(std::min<int>(regime == kThink ? mtp_depth_think : mtp_depth_answer, static_cast<int>(mt.first.size())), std::max(rows_cap - 1, 0));
          static const float kGate[3] = {0.5f, 1.0f, 2.0f};
          Proposals o;
          o.drafter = kMtp;
          for (int j = 0; j < depth; ++j) {
            o.tok.push_back(mt.first[j]);
            o.conf.push_back(1.0f - std::exp(-mt.second[j] / 2.0f));
            if (mt.second[j] < kGate[std::min(j, 2)]) break;   // the margin gate ends the offer (the chain still runs its depth)
          }
          offers.push_back(std::move(o));
          ran_mtp = true;
          mtp_steps = depth;
        }
      }
      if (copy && !cp.empty() && cp[idx * 34] >= pc.copy_min_len) {
        Proposals o;
        o.drafter = kCopy;
        o.copy_len = cp[idx * 34];
        const int m = std::min(std::min(cp[idx * 34 + 1], 32), std::max(rows_cap - 1, 0));
        for (int j = 0; j < m; ++j) o.tok.push_back(cp[idx * 34 + 2 + j]);
        if (!o.tok.empty()) offers.push_back(std::move(o));
      }
      const int64_t ctx = P + 1;
      Decision dec = policy.decide(offers, ctx, regime);
      int k = std::min<int>(std::min<int>(dec.k, static_cast<int>(dec.tokens.size())), 31);
      if (P + 1 + k >= static_cast<int64_t>(cap.tokens.size())) break;
      int n_acc = 0;
      while (n_acc < k && dec.tokens[n_acc] == cap.tokens[P + 1 + n_acc]) ++n_acc;
      if (k < dec.k) { dec.k = k; dec.tokens.resize(k); }
      if (k == 0) { dec.drafter = -1; dec.hybrid = false; }
      std::vector<int32_t> emitted(cap.tokens.begin() + P + 1, cap.tokens.begin() + P + 1 + n_acc + 1);
      policy.observe(offers, dec, n_acc, emitted, ctx, regime);
      const double r_ms = costs.verify(band_of(ctx), k + 1) + (ran_d2 ? d2_ms : 0.0) + (ran_mtp ? mtp_fixed + mtp_step * mtp_steps : 0.0) + host_ms;
      ms += r_ms;
      ++rounds;
      if (!ran_d2 && !ran_mtp) ++susp_rounds;
      if (k == 0 && (ran_d2 || ran_mtp)) ++k0_with_offer;
      if (ran_d2) ++d2_runs;
      tokens += n_acc + 1;
      if (k == 0) ++plain;
      if (dec.drafter == kCopy) ++copy_rounds;
      rows_hist[std::min(k + 1, 33)]++;
      by_regime_tok[regime] += n_acc + 1;
      by_regime_rounds[regime]++;
      by_regime_ms[regime] += r_ms;
      offered_rows += k;
      accepted_rows += n_acc;
      for (int j = 1; j <= std::min(n_acc + 1, k); ++j) { ++off_at[std::min(j, 33)]; if (j <= n_acc) ++acc_at[std::min(j, 33)]; }
      for (int j = 1; j <= n_acc + 1; ++j) {
        const int t = cap.tokens[P + j];
        if (t == 248068) regime = kThink;
        else if (t == 248069) regime = kCode;
      }
      P += n_acc + 1;
    }
    }
    std::printf("rounds %ld (plain %ld, copy %ld) tokens %ld = %.3f per round; drafts verified %ld accepted %ld (%.1f %%); ms/round %.3f; **%.1f tok/s**\n", rounds, plain, copy_rounds, tokens,
                double(tokens) / std::max(rounds, 1L), offered_rows, accepted_rows, offered_rows ? 100.0 * accepted_rows / offered_rows : 0.0, ms / std::max(rounds, 1L),
                1000.0 * tokens / std::max(ms, 1e-9));
    std::printf("rounds without a model drafter run (hold / suspended): %ld; plain rounds although a drafter ran: %ld; DFlash2 runs %ld\n", susp_rounds, k0_with_offer, d2_runs);
    std::printf("by index j: offered/accepted/rate:");
    for (int j = 1; j <= 33; ++j) if (off_at[j]) std::printf("  %d: %ld/%ld/%.3f", j, off_at[j], acc_at[j], double(acc_at[j]) / off_at[j]);
    std::printf("\nrows histogram:");
    for (int r = 1; r <= 33; ++r) if (rows_hist[r]) std::printf("  %d:%ld", r, rows_hist[r]);
    std::printf("\nby regime (think/code/prose): rounds %ld/%ld/%ld tokens %ld/%ld/%ld ms %.0f/%.0f/%.0f\n", by_regime_rounds[0], by_regime_rounds[1], by_regime_rounds[2], by_regime_tok[0], by_regime_tok[1],
                by_regime_tok[2], by_regime_ms[0], by_regime_ms[1], by_regime_ms[2]);
    if (!json_out.empty()) {
      FILE* f = std::fopen(json_out.c_str(), "w");
      std::fprintf(f, "{\"rounds\":%ld,\"plain\":%ld,\"tokens\":%ld,\"tpr\":%.4f,\"verified\":%ld,\"accepted\":%ld,\"ms\":%.3f,\"toks\":%.2f,\"off_at\":[", rounds, plain, tokens, double(tokens) / std::max(rounds, 1L), offered_rows, accepted_rows, ms,
                   1000.0 * tokens / std::max(ms, 1e-9));
      for (int j = 1; j <= 33; ++j) std::fprintf(f, "%s%ld", j > 1 ? "," : "", off_at[j]);
      std::fprintf(f, "],\"acc_at\":[");
      for (int j = 1; j <= 33; ++j) std::fprintf(f, "%s%ld", j > 1 ? "," : "", acc_at[j]);
      std::fprintf(f, "],\"rows\":[");
      for (int j = 1; j <= 33; ++j) std::fprintf(f, "%s%ld", j > 1 ? "," : "", rows_hist[j]);
      std::fprintf(f, "]}\n");
      std::fclose(f);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-replay: %s\n", e.what());
    return 1;
  }
}
