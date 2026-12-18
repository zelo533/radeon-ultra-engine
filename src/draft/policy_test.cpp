// Unit tests of the cost model, the acceptance statistics and the adaptive policy (no model files).
#include <cmath>
#include <cstdio>
#include <vector>

#include "draft/policy.hpp"
#include "draft/policy_json.hpp"

using namespace rue::draft;
static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { ++g_fail; std::fprintf(stderr, "FAIL line %d: %s  ", __LINE__, #c); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); } } while (0)
static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static Proposals model_offer(int drafter, const std::vector<int32_t>& tok, float conf) {
  Proposals o;
  o.drafter = drafter;
  o.tok = tok;
  o.conf.assign(tok.size(), conf);
  return o;
}

int main() {
  // ---- widths, bands, bins
  CHECK(width_bucket(1) == 1 && width_bucket(8) == 8 && width_bucket(9) == 12 && width_bucket(12) == 12 && width_bucket(13) == 16 &&
        width_bucket(17) == 24 && width_bucket(25) == 32 && width_bucket(32) == 32, "buckets");
  CHECK(band_of(100) == 0 && band_of(2047) == 0 && band_of(2048) == 1 && band_of(20000) == 2 && band_of(100000) == 3, "bands");
  CHECK(conf_bin(0.0) == 0 && conf_bin(0.99) == 7 && conf_bin(1.0) == 7 && conf_bin(0.5) == 4, "conf bins");
  CHECK(copy_len_bin(7) == -1 && copy_len_bin(8) == 0 && copy_len_bin(31) == 1 && copy_len_bin(32) == 2 && copy_len_bin(64) == 3 && copy_len_bin(500) == 3, "copy bins");
  CHECK(pos_bucket(1) == 0 && pos_bucket(8) == 7 && pos_bucket(9) == 8 && pos_bucket(127) == 15, "pos buckets");

  // ---- calibrated confidences (DFlash2): a proposal's prior is its bin's, not the drafter's average
  {
    AcceptStats st;
    st.set_conf_prior(kDflash2, true);
    CHECK(st.p(kDflash2, kCode, 7, 1) > 0.94 && st.p(kDflash2, kCode, 7, 1) < 0.96, "top bin prior %.3f", st.p(kDflash2, kCode, 7, 1));
    CHECK(st.p(kDflash2, kCode, 3, 4) < 0.45 && st.p(kDflash2, kCode, 3, 4) > 0.3, "bin 3 prior %.3f", st.p(kDflash2, kCode, 3, 4));
    CHECK(near(st.p(kMtp, kCode, 3, 4), 0.925, 1e-9), "MTP keeps the constant prior");
    PolicyConfig cfg;
    cfg.enabled[kMtp] = false;
    cfg.enabled[kDflash2] = true;
    cfg.enabled[kCopy] = false;
    CostTable t = CostTable::from_model(CostModelParams{});
    Policy pol(cfg, t);
    Proposals o;
    o.drafter = kDflash2;
    o.tok = {1, 2, 3, 4, 5, 6, 7};
    o.conf = {0.98f, 0.98f, 0.97f, 0.96f, 0.4f, 0.4f, 0.4f};
    Decision d = pol.decide({o}, 100, kCode);
    CHECK(d.drafter == kDflash2 && d.k >= 3 && d.k <= 5, "confident head then three doubtful proposals: the cut falls after the confident ones (k = %d)", d.k);
  }

  // ---- cost model reproduces the design's section 10 numbers (scenario b: plain 4.0, m_fix 0.37, DFlash2 1.2 ms)
  CostModelParams mp;
  CostTable ct = CostTable::from_model(mp);
  CHECK(near(ct.verify_ms[0][1], 4.0, 1e-9), "plain %.4f", ct.verify_ms[0][1]);
  {
    const double v8 = ct.verify_ms[0][8];
    CHECK(near(v8, 9.18, 0.02), "verify(8) = %.3f ms (design: 4.0 + 7 x 0.37 + 2.49 + 0.10 = 9.18)", v8);
    const double round = v8 + 1.2 + 0.03;
    double c = 0.893, e = 1.0, s = 1.0;
    for (int j = 1; j <= 7; ++j) { s *= c; e += s; }
    const double tps = e / round * 1000.0;
    CHECK(tps > 530 && tps < 540, "design (b) code DFlash2 W=8: %.1f tok/s (design 535)", tps);
  }
  // JSON round trip
  {
    CostTable t2 = CostTable::from_json(ct.to_json());
    bool same = true;
    for (int b = 0; b < kBands; ++b)
      for (int w = 1; w <= kMaxRows; ++w) same = same && near(t2.verify_ms[b][w], ct.verify_ms[b][w], 1e-6);
    CHECK(same && near(t2.draft_fixed_ms[kDflash2], 1.2, 1e-9) && near(t2.draft_step_ms[kMtp], 0.22, 1e-9), "cost json round trip");
  }
  // a measured union table overrides the fit
  {
    CostModelParams q = mp;
    q.u_table.assign(33, 0.0);
    q.u_table[8] = 40.0;
    CostTable t2 = CostTable::from_model(q);
    CHECK(t2.verify_ms[0][8] > ct.verify_ms[0][8] + 0.9, "u_table raises verify(8): %.3f vs %.3f", t2.verify_ms[0][8], ct.verify_ms[0][8]);
    CHECK(near(t2.verify_ms[0][7], ct.verify_ms[0][7], 1e-9), "u_table leaves other widths");
  }
  // verify is increasing in W and bucket pricing
  for (int w = 2; w <= kMaxRows; ++w) CHECK(ct.verify_ms[0][w] > ct.verify_ms[0][w - 1], "monotone %d", w);
  CHECK(near(ct.verify(0, 10), ct.verify_ms[0][12], 1e-12), "10 rows are priced as 12");

  // ---- acceptance statistics: prior, learning, decay, positions, shrinkage
  {
    AcceptStats st;
    CHECK(near(st.p(kMtp, kCode, 5, 1), 0.925, 1e-9) && near(st.p(kDflash2, kThink, 2, 3), 0.60, 1e-9), "priors");
    CHECK(near(st.p(kCopy, kCode, 0, 1), 0.90, 1e-9) && near(st.p(kCopy, kCode, 3, 40), 0.985, 1e-9), "copy priors");
    for (int i = 0; i < 100; ++i) { st.add(kMtp, kCode, 6, 1, false); st.end_round(kMtp, kCode); }
    CHECK(st.p(kMtp, kCode, 6, 1) < 0.15, "learns bin 6 pos 1 fails: %.3f", st.p(kMtp, kCode, 6, 1));
    CHECK(st.p(kMtp, kCode, 2, 1) < 0.3 && st.p(kMtp, kCode, 2, 1) > 0.0, "other bins shrink toward the drifted (drive,regime) mean: %.3f", st.p(kMtp, kCode, 2, 1));
    CHECK(near(st.p(kMtp, kThink, 6, 1), 0.72, 1e-9), "other regime untouched");
    // decay: old evidence fades
    AcceptStats s2;
    for (int i = 0; i < 50; ++i) { s2.add(kMtp, kCode, 4, 2, false); s2.end_round(kMtp, kCode); }
    const double low = s2.p(kMtp, kCode, 4, 2);
    for (int i = 0; i < 200; ++i) { s2.add(kMtp, kCode, 4, 2, true); s2.end_round(kMtp, kCode); }
    CHECK(low < 0.2 && s2.p(kMtp, kCode, 4, 2) > 0.9, "decay: %.3f -> %.3f", low, s2.p(kMtp, kCode, 4, 2));
  }

  // ---- policy decisions
  PolicyConfig cfg;
  cfg.skip_model_on_copy_streak = false;
  {
    Policy pol(cfg, ct);
    // no offers: plain
    Decision d = pol.decide({}, 100, kCode);
    CHECK(d.drafter == -1 && d.k == 0 && !d.had_offers, "no offers -> plain");
    // strong MTP proposals (prior .925): a window with several rows beats plain
    d = pol.decide({model_offer(kMtp, {1, 2, 3, 4}, 0.9f)}, 100, kCode);
    CHECK(d.drafter == kMtp && d.k >= 2, "mtp code: k=%d", d.k);
    // hopeless proposals (learned acceptance 0): plain
    for (int i = 0; i < 200; ++i) {
      Decision dd;
      dd.drafter = kMtp; dd.k = 1;
      pol.observe({model_offer(kMtp, {1, 2, 3, 4}, 0.9f)}, dd, 0, {99}, 100, kCode);
    }
    d = pol.decide({model_offer(kMtp, {1, 2, 3, 4}, 0.9f)}, 100, kCode);
    CHECK(d.drafter == -1 && d.below_plain, "learned hopeless proposals -> plain (rate %.3f vs plain %.3f)", d.rate, d.plain_rate);
  }
  {
    // fallback: 8 bad rounds -> hold 16 plain rounds -> probe -> hold again at once when the probe is bad
    PolicyConfig c2 = cfg;
    Policy pol(c2, ct);
    Proposals o = model_offer(kMtp, {1, 2, 3, 4}, 0.9f);
    // make the stats say "hopeless" first, then count rounds
    int holds = 0, plain_in_hold = 0;
    for (int r = 0; r < 120; ++r) {
      Decision d = pol.decide({o}, 100, kCode);
      if (d.hold) ++plain_in_hold;
      pol.observe({o}, d, 0, {99}, 100, kCode);
      if (pol.hold_left() == c2.hold_rounds) ++holds;
    }
    CHECK(holds >= 2 && plain_in_hold >= 16, "fallback holds=%d plain_in_hold=%d", holds, plain_in_hold);
    CHECK(pol.next_drafter(kCode, 100) == -1 || pol.hold_left() == 0, "no drafter runs during a hold");
  }
  {
    // copy: long match with high acceptance -> wide window up to the cap (16 first, 32 after a fully accepted window)
    Policy pol(cfg, ct);
    Proposals c;
    c.drafter = kCopy;
    c.copy_len = 80;
    for (int i = 0; i < 127; ++i) c.tok.push_back(100 + i);
    Decision d = pol.decide({c}, 100, kCode);
    CHECK(d.drafter == kCopy && d.k == 15, "first copy window capped at 16 rows: k=%d", d.k);
    std::vector<int32_t> em(c.tok.begin(), c.tok.begin() + 16);   // 15 accepted + the verify row's own token (which also continues the copy)
    pol.observe({c}, d, 15, em, 100, kCode);
    CHECK(pol.copy_cap() == 32, "cap ramps to 32");
    d = pol.decide({c}, 100, kCode);
    CHECK(d.drafter == kCopy && d.k > 15 && d.k <= 31, "second copy window wider: k=%d", d.k);
    em.assign(c.tok.begin(), c.tok.begin() + 3);
    em.push_back(7);
    pol.observe({c}, d, 3, em, 100, kCode);
    CHECK(pol.copy_cap() == 16, "a failed window resets the cap");
    // a short copy match (below the minimum) is not used
    Proposals sh = c;
    sh.copy_len = 6;
    d = pol.decide({sh}, 100, kCode);
    CHECK(d.drafter == -1, "match shorter than 8 -> no copy");
  }
  {
    // shadow evaluation: an unused copy offer learns from the emitted tokens
    Policy pol(cfg, ct);
    Proposals c;
    c.drafter = kCopy; c.copy_len = 9;
    c.tok = {5, 6, 7, 8, 9, 10, 11, 12};
    const double before = pol.stats().p(kCopy, kCode, 0, 1);
    for (int i = 0; i < 60; ++i) {
      Decision plain;
      pol.observe({c}, plain, 0, {42}, 100, kCode);   // the copy's first proposal (5) was wrong every time
    }
    CHECK(pol.stats().p(kCopy, kCode, 0, 1) < before - 0.4, "copy shadow learning: %.3f -> %.3f", before, pol.stats().p(kCopy, kCode, 0, 1));
  }
  {
    // hybrid: copy extends model proposals that agree
    Policy pol(cfg, ct);
    Proposals m = model_offer(kMtp, {100, 101, 102, 103}, 0.95f);
    Proposals c;
    c.drafter = kCopy; c.copy_len = 100;
    for (int i = 0; i < 40; ++i) c.tok.push_back(100 + i);
    Decision d = pol.decide({m, c}, 100, kCode);
    CHECK(d.k >= 8, "agreeing copy continuation widens the window: k=%d hybrid=%d drafter=%d", d.k, d.hybrid, d.drafter);
    Proposals c2 = c;
    c2.tok[2] = 999;   // disagrees with the model: no hybrid
    d = pol.decide({m, c2}, 100, kCode);
    CHECK(!d.hybrid, "no hybrid when the copy contradicts the model");
  }
  {
    // next drafter: exploits the better rate, explores with eps
    PolicyConfig c3 = cfg;
    Policy pol(c3, ct);
    // priors: DFlash2 code .893 / 1.2 ms vs MTP .925 / chain: whichever the predicted rates say; then feed evidence
    for (int r = 0; r < 300; ++r) {
      Decision d;
      d.drafter = kDflash2; d.k = 7; d.round_ms = 12.0;
      pol.observe({}, d, 0, {1}, 100, kThink);      // DFlash2 yields 1 token / 12 ms in think
      Decision m;
      m.drafter = kMtp; m.k = 3; m.round_ms = 8.0;
      pol.observe({}, m, 2, {1, 2, 3}, 100, kThink); // MTP yields 3 tokens / 8 ms
    }
    int mtp = 0, d2 = 0;
    for (int i = 0; i < 400; ++i) {
      const int n = pol.next_drafter(kThink, 100);
      (n == kMtp ? mtp : d2)++;
    }
    CHECK(mtp > 300 && d2 > 0 && d2 < 60, "drafter choice mtp %d dflash2 %d (eps floor 1/64 explores)", mtp, d2);
  }
  {
    // copy streak skips the model drafter
    PolicyConfig c4 = cfg;
    c4.skip_model_on_copy_streak = true;
    Policy pol(c4, ct);
    Proposals c;
    c.drafter = kCopy; c.copy_len = 100;
    for (int i = 0; i < 40; ++i) c.tok.push_back(100 + i);
    for (int r = 0; r < 2; ++r) {
      Decision d = pol.decide({c}, 100, kCode);
      std::vector<int32_t> em(c.tok.begin(), c.tok.begin() + d.k);
      em.push_back(1);
      pol.observe({c}, d, d.k, em, 100, kCode);
    }
    CHECK(pol.next_drafter(kCode, 100) == -1, "after two fully accepted copy windows the model drafter is skipped");
  }
  // ---- the decision's tokens are the offer's proposals (a copy offer is cut to copy_max inside decide(); the chosen tokens must be copied from it, not point at the cut copy)
  {
    PolicyConfig c5;
    c5.enabled[kMtp] = false;
    c5.enabled[kDflash2] = true;
    c5.enabled[kCopy] = true;
    c5.copy_max = 20;
    Policy pol(c5, ct);
    Proposals c;
    c.drafter = kCopy;
    c.copy_len = 100;
    for (int i = 0; i < 40; ++i) c.tok.push_back(100 + i);
    Proposals m = model_offer(kDflash2, {100, 101, 102, 103}, 0.95f);
    for (int round = 0; round < 3; ++round) {
      Decision d = pol.decide({m, c}, 100, kCode);
      CHECK(d.k >= 1 && static_cast<int>(d.tokens.size()) == d.k, "copy and model offers: k %d tokens %zu", d.k, d.tokens.size());
      for (int j = 0; j < d.k && j < static_cast<int>(d.tokens.size()); ++j) CHECK(d.tokens[static_cast<size_t>(j)] == 100 + j, "token %d is %d", j, d.tokens[static_cast<size_t>(j)]);
      std::vector<int32_t> em(d.tokens.begin(), d.tokens.end());
      em.push_back(1);
      pol.observe({m, c}, d, d.k, em, 100, kCode);
    }
  }
  // ---- the cut rule: E - lambda ms with lambda 0 verifies every proposal; the ratio E / ms of a round stops before proposals that cost more than they bring
  {
    Proposals o = model_offer(kDflash2, {1, 2, 3, 4, 5, 6, 7}, 0.5f);
    PolicyConfig rc;
    rc.enabled[kMtp] = false;
    rc.enabled[kDflash2] = true;
    rc.enabled[kCopy] = false;
    rc.lambda_rule_dflash2 = true;
    rc.lambda_scale = 0.0;
    Policy all(rc, ct);
    CHECK(all.decide({o}, 100, kCode).k == 7, "lambda 0: every proposal is verified");
    rc.lambda_rule_dflash2 = false;
    Policy ratio(rc, ct);
    const int kr = ratio.decide({o}, 100, kCode).k;
    CHECK(kr >= 0 && kr < 7, "the ratio rule cuts the doubtful tail (k = %d)", kr);
    PolicyConfig def;
    CHECK(!def.lambda_rule_dflash2 && def.lambda_rule, "default: the ratio rule for DFlash2 offers, E - lambda ms for MTP offers");
  }
  // ---- a calibrated prior table is the prior of its cell; the live statistics move away from it
  {
    AcceptStats st;
    PriorTable t;
    t.set[kCode] = true;
    for (int b = 0; b < kConfBins; ++b)
      for (int j = 0; j < kPriorPos; ++j) t.p[kCode][b][j] = 0.2f + 0.05f * static_cast<float>(j);
    st.set_prior_table(kDflash2, t, 10.0);
    CHECK(near(st.p(kDflash2, kCode, 5, 3), 0.3, 1e-6), "table value %.3f", st.p(kDflash2, kCode, 5, 3));
    CHECK(near(st.p(kDflash2, kThink, 5, 3), PolicyConfig().prior_c[kDflash2][kThink], 1e-9), "a regime without a table keeps the constant prior");
    for (int i = 0; i < 10; ++i) st.add(kDflash2, kCode, 5, 3, true);
    CHECK(near(st.p(kDflash2, kCode, 5, 3), (10.0 + 10.0 * 0.3) / 20.0, 1e-6), "10 hits against weight 10: %.3f", st.p(kDflash2, kCode, 5, 3));
  }
  // json parser
  {
    JV j = parse_json("{\"a\":1,\"F\":{\"t\":[1,2,3],\"m\":[0.5,1e-2]},\"s\":\"x\",\"b\":true,\"n\":null}");
    CHECK(j.number("a", 0) == 1 && j.get("F")->get("t")->ints().size() == 3 && j.get("F")->get("m")->doubles()[1] == 0.01 && j.get("s")->str == "x", "json");
  }
  if (g_fail) { std::fprintf(stderr, "policy_test: %d failures\n", g_fail); return 1; }
  std::printf("policy_test: ok\n");
  return 0;
}
