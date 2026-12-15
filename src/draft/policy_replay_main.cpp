// rue-policy-replay: offline replay of drafting policies on recorded traces with an editable cost model (docs/DESIGN-windows.md 8.3,
// experiment W6). It walks a recorded greedy sequence like a decoder would (anchor -> proposals -> verify window -> next anchor),
// prices every round with the cost table (verify of W rows by context band + the drafter run of the same submit + host) and
// reports tokens per second per policy variant. Nothing here needs the model or the GPU.
//
//   rue-policy-replay --seq gen.json --name NAME --regime code|think|prose
//        [--mtp TRACE.jsonl --mtp-key F|S] [--dflash2 TRACE.jsonl --dflash2-key KEY | --dflash2-c C [--dflash2-decay X]]
//        cost: [--scenario a|b|c] [--cost-json FILE] [--plain-ms X] [--m-fix X] [--u-a X] [--u-b X] [--u-json W0.json --u-run NAME]
//              [--gu-rate X] [--dn-rate X] [--fallback-p X] [--dflash2-ms X] [--mtp-step-ms X] [--mtp-catchup-ms X] [--host-ms X]
//              [--band-extra a,b,c,d]
//        [--limit N: only the first N generated tokens] [--variants all|name,name,...] [--sweep TARGET [--sweep-set all|mtp|dflash2]] [--json OUT]
//        policy constants (W6 tuning): [--decay X] [--prior-w X] [--eps-floor X] [--eps-scale X] [--rate-alpha X] [--plain-margin X] [--bad-rounds N] [--hold-rounds N] [--seed N]
//
// Trace format (JSON lines, one object per ANCHOR index a = position of the last emitted token; docs in src/draft/README-policy.md):
//   {"a":120,"t":[tok...],"p":[conf...],"m":[margin...]}      or the same object nested under a key ("F", "S", ...) selected with --*-key
// "t" = proposed tokens for positions a+1, a+2, ...; "p" = confidence in [0,1] per proposal (optional), "m" = top-1 minus top-2 logit
// (optional, used by the margin gate). The sequence file is rue-policy-gen's gen.json (prompt_ids + generated_ids). Proposals of
// the copy drafter are computed here from the sequence itself (SuffixAutomaton), so they need no trace.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/policy.hpp"
#include "draft/policy_json.hpp"
#include "draft/suffix.hpp"

using namespace rue;
using namespace rue::draft;

namespace {

struct Seq {
  std::vector<int32_t> S;
  int P = 0;
};

struct ProposalTrace {
  std::map<int, JV> rows;
  std::string key;
  bool loaded() const { return !rows.empty(); }
  bool get(int a, std::vector<int32_t>& t, std::vector<float>& p, std::vector<float>& m) const {
    auto it = rows.find(a);
    if (it == rows.end()) return false;
    const JV* o = &it->second;
    if (!key.empty()) {
      o = o->get(key);
      if (!o) return false;
    }
    const JV* jt = o->get("t");
    if (!jt) return false;
    t = jt->ints();
    p.clear();
    m.clear();
    if (const JV* jp = o->get("p")) for (double x : jp->doubles()) p.push_back(static_cast<float>(x));
    if (const JV* jm = o->get("m")) for (double x : jm->doubles()) m.push_back(static_cast<float>(x));
    return true;
  }
};

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("cannot read %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

Seq load_seq(const std::string& path) {
  const JV j = parse_json(slurp(path));
  Seq s;
  s.S = j.get("prompt_ids")->ints();
  s.P = static_cast<int>(s.S.size());
  const auto g = j.get("generated_ids")->ints();
  s.S.insert(s.S.end(), g.begin(), g.end());
  return s;
}

ProposalTrace load_trace(const std::string& path, const std::string& key) {
  ProposalTrace t;
  t.key = key;
  std::ifstream f(path);
  if (!f) fail("cannot read %s", path.c_str());
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    JV j = parse_json(line);
    t.rows[static_cast<int>(j.number("a", -1))] = std::move(j);
  }
  return t;
}

// ---- the variants ---------------------------------------------------------------------------------------------------------
struct Variant {
  std::string name;
  bool adaptive = false;
  int model = -1;               // fixed model drafter (kMtp / kDflash2), -1 none; adaptive: which are enabled via mask
  bool en_mtp = false, en_d2 = false, en_copy = false;
  int depth = 4;                // fixed: proposals verified (MTP chain depth / DFlash2 rows); adaptive: drafter depth
  bool gate = false;            // MTP margin gate
  int copy_cap = 16;            // fixed copy: window rows
  bool hybrid = true;
};

struct Env {
  Seq seq;
  ProposalTrace mtp, d2;
  bool d2_synth = false;
  double d2_c = 0.893, d2_decay = 1.0;
  int regime = kCode;
  CostTable cost;
  PolicyConfig pcfg;
};

constexpr double kGates[3] = {0.5, 1.0, 2.0};

uint64_t mix64(uint64_t x) {
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}

// MTP offer at anchor a: chain truncated to `depth`, and (gate) after the first step whose margin is below the gate of that step
bool mtp_offer(const Env& e, int a, int depth, bool gate, Proposals& o, int& steps) {
  std::vector<int32_t> t;
  std::vector<float> p, m;
  if (!e.mtp.get(a, t, p, m)) return false;
  size_t n = std::min<size_t>(t.size(), static_cast<size_t>(depth));
  if (gate && !m.empty()) {
    for (size_t j = 0; j < n; ++j) {
      if (m[j] < kGates[std::min<size_t>(j, 2)]) { n = j + 1; break; }
    }
  }
  o.drafter = kMtp;
  o.tok.assign(t.begin(), t.begin() + n);
  o.conf.assign(p.begin(), p.begin() + std::min(p.size(), n));
  steps = static_cast<int>(n);
  return n > 0;
}

bool d2_offer(const Env& e, int a, int rows, Proposals& o) {
  const auto& S = e.seq.S;
  if (e.d2.loaded()) {
    std::vector<int32_t> t;
    std::vector<float> p, m;
    if (!e.d2.get(a, t, p, m)) return false;
    const size_t n = std::min<size_t>(t.size(), static_cast<size_t>(rows));
    o.drafter = kDflash2;
    o.tok.assign(t.begin(), t.begin() + n);
    o.conf.assign(p.begin(), p.begin() + std::min(p.size(), n));
    return n > 0;
  }
  // synthetic: per-position conditional acceptance c * decay^(j-1); proposals follow the truth until the first miss, then are wrong
  o.drafter = kDflash2;
  o.tok.clear();
  o.conf.clear();
  uint64_t h = mix64(static_cast<uint64_t>(a) * 7919u + 17);
  bool alive = true;
  double c = e.d2_c;
  for (int j = 1; j <= rows; ++j) {
    const int idx = a + j;
    const int32_t truth = idx < static_cast<int>(S.size()) ? S[static_cast<size_t>(idx)] : 0;
    h = mix64(h);
    const double u = static_cast<double>(h >> 11) / 9007199254740992.0;
    if (alive && u >= c) alive = false;
    o.tok.push_back(alive ? truth : truth + 1 + static_cast<int32_t>(h % 1000));
    o.conf.push_back(static_cast<float>(c));
    c *= e.d2_decay;
  }
  return true;
}

struct Result {
  std::string name;
  double tps = 0, tokens_per_round = 0, mean_rows = 0, copy_share = 0, plain_share = 0, ms_per_round = 0;
  long rounds = 0, tokens = 0;
  double draft_ms_share = 0;
};

Result simulate(const Env& e, const Variant& v) {
  const auto& S = e.seq.S;
  const int N = static_cast<int>(S.size());
  const int start = e.seq.P - 1, last = N - 2;      // anchors with a known next token
  SuffixAutomaton sam(static_cast<size_t>(N));
  for (int i = 0; i <= start; ++i) sam.extend(S[static_cast<size_t>(i)]);
  int sam_end = start;

  PolicyConfig pc = e.pcfg;
  pc.enabled[kMtp] = v.en_mtp;
  pc.enabled[kDflash2] = v.en_d2;
  pc.enabled[kCopy] = v.en_copy;
  pc.mtp_depth = v.depth;
  pc.allow_hybrid = v.hybrid;
  std::unique_ptr<Policy> pol;
  if (v.adaptive) pol.reset(new Policy(pc, e.cost));

  Result r;
  r.name = v.name;
  double t_ms = 0, draft_ms = 0;
  long rounds = 0, copy_rounds = 0, plain_rounds = 0, rows_sum = 0;
  int a = start;
  int next_model = v.adaptive ? (v.en_mtp && !v.en_d2 ? kMtp : (!v.en_mtp && v.en_d2 ? kDflash2 : (v.en_mtp ? kMtp : -1))) : v.model;
  int next_steps = 0;       // chain steps of the MTP offer that the previous submit ran (for pricing; the first round is not priced)
  bool first = true;
  while (a <= last) {
    // bring the suffix automaton to the anchor
    while (sam_end < a) sam.extend(S[static_cast<size_t>(++sam_end)]);
    const int64_t ctx = a + 1;
    const int band = band_of(ctx);
    std::vector<Proposals> offers;
    int steps_here = 0;
    if (next_model == kMtp) {
      Proposals o;
      if (mtp_offer(e, a, v.depth, v.gate, o, steps_here)) offers.push_back(std::move(o));
    } else if (next_model == kDflash2) {
      Proposals o;
      if (d2_offer(e, a, v.adaptive ? 7 : v.depth, o)) offers.push_back(std::move(o));
    }
    if (v.en_copy) {
      Proposals c;
      c.drafter = kCopy;
      c.copy_len = sam.match().len;
      std::vector<int32_t> tok;
      if (sam.propose(8, 127, tok, true) > 0) {
        c.tok = std::move(tok);
        offers.push_back(std::move(c));
      }
    }
    // ---- decide
    Decision d;
    if (v.adaptive) {
      d = pol->decide(offers, ctx, e.regime);
    } else {
      // fixed rules: copy window first (when a copy variant), else the fixed model drafter, else plain
      const Proposals* cp = nullptr;
      const Proposals* mo = nullptr;
      for (const auto& o : offers) (o.drafter == kCopy ? cp : mo) = &o;
      if (cp && cp->copy_len >= 8) {
        d.drafter = kCopy;
        d.k = std::min<int>(static_cast<int>(cp->tok.size()), v.copy_cap - 1);
        d.tokens.assign(cp->tok.begin(), cp->tok.begin() + d.k);
      } else if (mo) {
        d.drafter = mo->drafter;
        d.k = static_cast<int>(mo->tok.size());
        d.tokens = mo->tok;
      }
    }
    // ---- verify against the truth
    const int k = d.drafter >= 0 ? d.k : 0;
    int n_acc = 0;
    while (n_acc < k && a + 1 + n_acc <= N - 1 && d.tokens[static_cast<size_t>(n_acc)] == S[static_cast<size_t>(a + 1 + n_acc)]) ++n_acc;
    int n_emit = n_acc + 1;
    n_emit = std::min(n_emit, N - 1 - a);          // the sequence ends: the last window is cut
    std::vector<int32_t> emitted(S.begin() + a + 1, S.begin() + a + 1 + n_emit);
    const int a_next = a + n_emit;
    // ---- price: verify of k+1 rows, plus the model drafter of the next submit (run from the new anchor), plus host
    double ms = e.cost.verify(band, k + 1) + e.cost.host_ms;
    int nd = -1;
    if (v.adaptive) nd = pol->next_drafter(e.regime, ctx);
    else nd = v.model;
    int nsteps = 0;
    if (a_next <= last) {
      if (nd == kMtp) {
        Proposals o;
        mtp_offer(e, a_next, v.depth, v.gate, o, nsteps);   // chain rows the drafter runs from the new anchor (margin gate: fewer)
        ms += e.cost.draft_ms(kMtp, nsteps);
        draft_ms += e.cost.draft_ms(kMtp, nsteps);
      } else if (nd == kDflash2) {
        ms += e.cost.draft_ms(kDflash2, 0);
        draft_ms += e.cost.draft_ms(kDflash2, 0);
      }
    }
    if (v.adaptive) pol->observe(offers, d, n_acc, emitted, ctx, e.regime, -1.0);
    (void)first;
    first = false;
    t_ms += ms;
    ++rounds;
    rows_sum += k + 1;
    if (d.drafter == kCopy || d.hybrid) ++copy_rounds;
    if (d.drafter < 0) ++plain_rounds;
    next_model = nd;
    a = a_next;
    (void)next_steps;
  }
  r.tokens = a - start;
  r.rounds = rounds;
  r.tps = r.tokens / t_ms * 1000.0;
  r.tokens_per_round = static_cast<double>(r.tokens) / rounds;
  r.mean_rows = static_cast<double>(rows_sum) / rounds;
  r.copy_share = 100.0 * copy_rounds / rounds;
  r.plain_share = 100.0 * plain_rounds / rounds;
  r.ms_per_round = t_ms / rounds;
  r.draft_ms_share = 100.0 * draft_ms / t_ms;
  return r;
}

std::vector<Variant> all_variants(const Env& e, bool have_mtp, bool have_d2) {
  std::vector<Variant> v;
  auto add = [&](Variant x) { v.push_back(x); };
  Variant plain; plain.name = "plain"; add(plain);
  if (have_mtp) {
    for (int d = 1; d <= 4; ++d) { Variant x; x.name = "mtp-d" + std::to_string(d); x.model = kMtp; x.en_mtp = true; x.depth = d; add(x); }
    for (int d = 2; d <= 4; ++d) { Variant x; x.name = "mtp-d" + std::to_string(d) + "-gate"; x.model = kMtp; x.en_mtp = true; x.depth = d; x.gate = true; add(x); }
  }
  if (have_d2) {
    for (int k : {3, 5, 7}) { Variant x; x.name = "dflash2-k" + std::to_string(k); x.model = kDflash2; x.en_d2 = true; x.depth = k; add(x); }
  }
  for (int cap : {8, 16, 32}) { Variant x; x.name = "copy-cap" + std::to_string(cap); x.en_copy = true; x.copy_cap = cap; add(x); }
  if (have_mtp) {
    for (int cap : {16, 32}) { Variant x; x.name = "copy-cap" + std::to_string(cap) + "+mtp-d3-gate"; x.en_copy = true; x.copy_cap = cap; x.model = kMtp; x.en_mtp = true; x.depth = 3; x.gate = true; add(x); }
  }
  if (have_d2) { Variant x; x.name = "copy-cap16+dflash2-k7"; x.en_copy = true; x.copy_cap = 16; x.model = kDflash2; x.en_d2 = true; x.depth = 7; add(x); }
  if (have_mtp) {
    Variant x; x.name = "adaptive-mtp"; x.adaptive = true; x.en_mtp = true; x.depth = 4; add(x);
    Variant y = x; y.name = "adaptive-mtp-gate"; y.gate = true; add(y);
    Variant z = x; z.name = "adaptive-mtp+copy"; z.en_copy = true; add(z);
    Variant w = z; w.name = "adaptive-mtp-gate+copy"; w.gate = true; add(w);
  }
  if (have_d2) {
    Variant x; x.name = "adaptive-dflash2"; x.adaptive = true; x.en_d2 = true; x.depth = 7; add(x);
    Variant z = x; z.name = "adaptive-dflash2+copy"; z.en_copy = true; add(z);
  }
  if (have_mtp && have_d2) {
    Variant x; x.name = "adaptive-mtp+dflash2"; x.adaptive = true; x.en_mtp = true; x.en_d2 = true; x.depth = 4; x.gate = true; add(x);
    Variant z = x; z.name = "adaptive-all(mtp+dflash2+copy)"; z.en_copy = true; add(z);
  }
  { Variant x; x.name = "adaptive-copy-only"; x.adaptive = true; x.en_copy = true; add(x); }
  (void)e;
  return v;
}

void apply_scenario(CostModelParams& p, const std::string& s) {
  if (s == "a") { p.plain_ms = 5.2; p.m_fix = 0.55; p.gu_rate = 405; p.dn_rate = 450; p.dflash2_ms = 2.0; p.mtp_step_ms = 0.37; p.mtp_catchup_ms = 0.5; p.host_ms = 0.08; }
  else if (s == "b") { p.plain_ms = 4.0; p.m_fix = 0.37; p.gu_rate = 520; p.dn_rate = 480; p.dflash2_ms = 1.2; p.mtp_step_ms = 0.22; p.mtp_catchup_ms = 0.25; p.host_ms = 0.03; }
  else if (s == "c") { p.plain_ms = 3.5; p.m_fix = 0.28; p.gu_rate = 640; p.dn_rate = 600; p.dflash2_ms = 1.0; p.mtp_step_ms = 0.17; p.mtp_catchup_ms = 0.18; p.host_ms = 0.01; }
  else fail("unknown scenario %s", s.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> opt;
    for (int i = 1; i < argc; ++i) {
      std::string s = argv[i];
      if (s.rfind("--", 0) != 0) fail("unexpected argument %s", s.c_str());
      if (i + 1 >= argc) fail("%s needs a value", s.c_str());
      opt[s.substr(2)] = argv[++i];
    }
    auto get = [&](const char* k, const std::string& d = "") { return opt.count(k) ? opt[k] : d; };
    auto getd = [&](const char* k, double d) { return opt.count(k) ? std::atof(opt[k].c_str()) : d; };
    if (!opt.count("seq")) fail("usage: rue-policy-replay --seq gen.json [--mtp T.jsonl] [--dflash2 T.jsonl | --dflash2-c C] [cost options] [--variants ...]");
    Env e;
    e.seq = load_seq(get("seq"));
    if (opt.count("limit")) {   // only the first N generated tokens (the campaign generates 700 / 700 / 500 / 400)
      const size_t keep = static_cast<size_t>(e.seq.P) + static_cast<size_t>(std::atol(get("limit").c_str()));
      if (keep < e.seq.S.size()) e.seq.S.resize(keep);
    }
    const std::string rg = get("regime", "code");
    e.regime = rg == "think" ? kThink : rg == "prose" ? kProse : kCode;
    if (opt.count("mtp")) e.mtp = load_trace(get("mtp"), get("mtp-key", "F"));
    if (opt.count("dflash2")) e.d2 = load_trace(get("dflash2"), get("dflash2-key", ""));
    const bool d2_synth = !e.d2.loaded();
    e.pcfg.decay = getd("decay", e.pcfg.decay);
    e.pcfg.prior_weight = getd("prior-w", e.pcfg.prior_weight);
    e.pcfg.eps_floor = getd("eps-floor", e.pcfg.eps_floor);
    e.pcfg.eps_scale = getd("eps-scale", e.pcfg.eps_scale);
    e.pcfg.plain_margin = getd("plain-margin", e.pcfg.plain_margin);
    e.pcfg.bad_rounds = static_cast<int>(getd("bad-rounds", e.pcfg.bad_rounds));
    e.pcfg.hold_rounds = static_cast<int>(getd("hold-rounds", e.pcfg.hold_rounds));
    e.pcfg.rate_alpha = getd("rate-alpha", e.pcfg.rate_alpha);
    e.pcfg.use_plain_fallback = getd("plain-fallback", 1) != 0;
    e.pcfg.skip_model_on_copy_streak = getd("skip-model-on-copy", 1) != 0;
    e.pcfg.seed = static_cast<uint64_t>(getd("seed", 1));
    e.d2_c = getd("dflash2-c", e.regime == kCode ? 0.893 : 0.60);
    e.d2_decay = getd("dflash2-decay", 1.0);

    CostModelParams cp;
    if (opt.count("scenario")) apply_scenario(cp, get("scenario"));
    cp.plain_ms = getd("plain-ms", cp.plain_ms);
    cp.m_fix = getd("m-fix", cp.m_fix);
    cp.u_a = getd("u-a", cp.u_a);
    cp.u_b = getd("u-b", cp.u_b);
    cp.gu_rate = getd("gu-rate", cp.gu_rate);
    cp.dn_rate = getd("dn-rate", cp.dn_rate);
    cp.fallback_p = getd("fallback-p", cp.fallback_p);
    cp.dflash2_ms = getd("dflash2-ms", cp.dflash2_ms);
    cp.mtp_step_ms = getd("mtp-step-ms", cp.mtp_step_ms);
    cp.mtp_catchup_ms = getd("mtp-catchup-ms", cp.mtp_catchup_ms);
    cp.host_ms = getd("host-ms", cp.host_ms);
    if (opt.count("band-extra")) {
      std::stringstream ss(get("band-extra"));
      std::string x;
      int b = 0;
      while (std::getline(ss, x, ',') && b < kBands) cp.band_extra_ms[b++] = std::atof(x.c_str());
    }
    if (opt.count("u-json")) {       // measured union growth from tools/replay/w0_union.py (--json): mean_U of the named run
      const JV j = parse_json(slurp(get("u-json")));
      const std::string want = get("u-run", "");
      for (const JV& run : j.arr) {
        const JV* nm = run.get("name");
        if (!nm || (!want.empty() && nm->str != want)) continue;
        const JV* w = run.get("W");
        std::vector<std::pair<int, double>> pts;
        for (const auto& kv : w->obj) pts.emplace_back(std::atoi(kv.first.c_str()), kv.second.number("mean_U", 0));
        std::sort(pts.begin(), pts.end());
        cp.u_table.assign(kMaxRows + 1, 0.0);
        for (int ww = 1; ww <= kMaxRows; ++ww) {
          for (size_t i = 0; i + 1 < pts.size(); ++i)
            if (pts[i].first <= ww && ww <= pts[i + 1].first) {
              const double f = pts[i + 1].first == pts[i].first ? 0 : static_cast<double>(ww - pts[i].first) / (pts[i + 1].first - pts[i].first);
              cp.u_table[static_cast<size_t>(ww)] = pts[i].second + f * (pts[i + 1].second - pts[i].second);
            }
        }
        break;
      }
    }
    e.cost = opt.count("cost-json") ? CostTable::from_json(slurp(get("cost-json"))) : CostTable::from_model(cp);
    if (!opt.count("cost-json")) e.cost.name = "model(plain " + std::to_string(cp.plain_ms) + " m_fix " + std::to_string(cp.m_fix) + ")";

    const bool have_mtp = e.mtp.loaded();
    const bool have_d2 = true;   // real trace or synthetic
    std::vector<Variant> vars = all_variants(e, have_mtp, have_d2);
    if (get("variants", "all") != "all") {
      std::set<std::string> want;
      std::stringstream ss(get("variants"));
      std::string x;
      while (std::getline(ss, x, ',')) want.insert(x);
      std::vector<Variant> keep;
      for (auto& v : vars) if (want.count(v.name)) keep.push_back(v);
      vars = keep;
    }
    const std::string name = get("name", "run");
    std::printf("### replay %s (%s regime): %zu tokens after the prompt, cost %s, DFlash2 proposals %s\n\n", name.c_str(), regime_name(e.regime),
                e.seq.S.size() - static_cast<size_t>(e.seq.P), e.cost.name.c_str(), d2_synth ? ("SYNTHETIC c=" + std::to_string(e.d2_c)).c_str() : "from trace");
    std::printf("| variant | tok/s | tokens/round | mean rows | ms/round | rounds | copy %% | plain %% | drafter ms %% |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n");
    std::vector<Result> results;
    for (const auto& v : vars) {
      Result r = simulate(e, v);
      results.push_back(r);
      std::printf("| %s | %.1f | %.3f | %.2f | %.2f | %ld | %.1f | %.1f | %.1f |\n", r.name.c_str(), r.tps, r.tokens_per_round, r.mean_rows, r.ms_per_round, r.rounds,
                  r.copy_share, r.plain_share, r.draft_ms_share);
    }
    std::printf("\n");
    if (opt.count("json")) {
      std::ofstream f(get("json"));
      f << "{\"name\":\"" << name << "\",\"regime\":\"" << regime_name(e.regime) << "\",\"results\":[";
      for (size_t i = 0; i < results.size(); ++i)
        f << (i ? "," : "") << "{\"variant\":\"" << results[i].name << "\",\"tps\":" << results[i].tps << ",\"tokens_per_round\":" << results[i].tokens_per_round
          << ",\"mean_rows\":" << results[i].mean_rows << ",\"rounds\":" << results[i].rounds << "}";
      f << "]}\n";
    }
    if (opt.count("sweep")) {
      // best-of-variants tokens/s on a grid of plain step x per-column cost; the boundary = the largest plain step that still reaches the target
      const double target = std::atof(get("sweep").c_str());
      std::vector<std::string> sw = {"mtp-d3-gate", "mtp-d4-gate", "dflash2-k7", "dflash2-k5", "adaptive-mtp-gate", "adaptive-mtp+dflash2", "adaptive-all(mtp+dflash2+copy)"};
      if (get("sweep-set", "all") == "mtp") sw = {"mtp-d2-gate", "mtp-d3-gate", "mtp-d4-gate", "adaptive-mtp-gate", "adaptive-mtp-gate+copy"};
      else if (get("sweep-set", "all") == "dflash2") sw = {"dflash2-k5", "dflash2-k7", "adaptive-dflash2", "adaptive-dflash2+copy"};
      std::vector<Variant> sv;
      for (auto& v : all_variants(e, have_mtp, have_d2))
        for (auto& s : sw) if (v.name == s) sv.push_back(v);
      std::vector<double> plains, mfixs = {0.20, 0.25, 0.30, 0.37, 0.45, 0.55, 0.65, 0.80};
      for (double p = 3.0; p <= 6.01; p += 0.25) plains.push_back(p);
      std::printf("sweep: best tokens/s over {%zu variants}; rows = plain step ms, columns = per-added-column cost m_fix ms (expert-union growth on top); target %.0f\n\n", sv.size(), target);
      std::printf("| plain ms \\ m_fix |");
      for (double m : mfixs) std::printf(" %.2f |", m);
      std::printf("\n|---:|");
      for (size_t i = 0; i < mfixs.size(); ++i) std::printf("---:|");
      std::printf("\n");
      std::vector<std::vector<double>> grid(plains.size(), std::vector<double>(mfixs.size(), 0));
      std::vector<std::vector<std::string>> who(plains.size(), std::vector<std::string>(mfixs.size()));
      for (size_t i = 0; i < plains.size(); ++i) {
        std::printf("| %.2f |", plains[i]);
        for (size_t j = 0; j < mfixs.size(); ++j) {
          CostModelParams q = cp;
          q.plain_ms = plains[i];
          q.m_fix = mfixs[j];
          Env e2 = e;
          e2.cost = CostTable::from_model(q);
          double best = 0;
          std::string bn;
          for (auto& v : sv) {
            const Result r = simulate(e2, v);
            if (r.tps > best) { best = r.tps; bn = r.name; }
          }
          grid[i][j] = best;
          who[i][j] = bn;
          std::printf(" %.0f%s |", best, best >= target ? "*" : "");
        }
        std::printf("\n");
      }
      std::printf("\n(* = reaches %.0f). Largest plain step that reaches the target, by m_fix:\n\n| m_fix | max plain ms |\n|---:|---:|\n", target);
      for (size_t j = 0; j < mfixs.size(); ++j) {
        double bound = -1;
        for (size_t i = 0; i < plains.size(); ++i)
          if (grid[i][j] >= target) bound = plains[i];
        if (bound < 0) std::printf("| %.2f | below 3.0 |\n", mfixs[j]);
        else std::printf("| %.2f | %.2f%s |\n", mfixs[j], bound, bound >= plains.back() ? " or more" : "");
      }
      std::printf("\n");
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "rue-policy-replay: %s\n", ex.what());
    return 1;
  }
}
