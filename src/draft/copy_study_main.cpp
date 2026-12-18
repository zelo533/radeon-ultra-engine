// rue-copy-study: what the copy drafter's resume rule and a second, cleaned copy of numbered file listings are worth on recorded sessions (no model, no card).
//
//   rue-copy-study --sessions FILE [--cap ROWS] [--easy P] [--hard-code P] [--hard-think P] [--need N] [--reach N] [--clean 0|1] [--oracle 0|1] [--model 0|1] [--wide-min LEN]
//
// FILE: sessions back to back: int32 segments; per segment int32 kind (0 = context, 1.. = generated text of that kind), int32 n, int32 m (-1: none), n tokens, m tokens of the cleaned form.
// Generated segments are walked round by round with the engine's own policy and the measured cost table. The model drafter is synthetic: a token is accepted with probability `easy` when a match of
// 3 or more tokens predicts it, else `hard`; the draw belongs to the token, so every variant meets the same hard tokens.
//
// Result (2026-12-15; 78 recorded agent sessions, 2.33 M generated tokens, and 400 whole-file rewrites made from commits; easy .985, hard .885 code / .62 thinking):
//   resume rule (3 tokens within 48):   sessions 377.8 -> 376.8 tok/s, with a perfect choice of when to use it 379.0; rewrites 808.8 -> 808.6, perfect choice 808.9. Without a model drafter: 256.3 -> 262.0.
//   cleaned listings:                   edits 641.6 -> 648.2, sessions +0.03 % (an edit copies a few lines at a time).
//   windows of 16 rows instead of 8:    rewrites 808.8 -> 949.4; sessions -0.15 %, +0.2 % when only matches of 24 or more tokens get them (PolicyConfig::copy_wide_min_len).
// These are replays with the measured cost table, not card measurements.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include "common/common.hpp"
#include "draft/copy_resume.hpp"
#include "draft/policy.hpp"
#include "draft/suffix.hpp"

using namespace rue;
using namespace rue::draft;

namespace {
struct Seg { int kind; std::vector<int32_t> tok, clean; bool has_clean; };
uint64_t mix(uint64_t z) { z += 0x9e3779b97f4a7c15ull; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull; z = (z ^ (z >> 27)) * 0x94d049bb133111ebull; return z ^ (z >> 31); }
CostTable costs() {   // RX 7900 XT, release v1.0.0: make_window_cost_table and RoundOptions of the engine
  static const double ms[2][8] = {{3.736, 4.490, 5.074, 5.667, 6.198, 6.694, 7.258, 7.908}, {3.929, 4.757, 5.490, 6.121, 6.771, 7.461, 8.050, 8.582}};
  static const double wide[2][8] = {{0.686, 1.315, 2.123, 2.751, 3.167, 3.821, 4.956, 5.918}, {0.761, 1.253, 2.231, 2.769, 3.469, 4.245, 5.189, 6.456}};
  CostTable t;
  for (int b = 0; b < kBands; ++b) {
    const double *m = ms[b ? 1 : 0], *x = wide[b ? 1 : 0];
    for (int w = 1; w <= kMaxRows; ++w) t.verify_ms[b][w] = w <= 8 ? m[w - 1] : w <= 16 ? m[7] + x[w - 9] : m[7] + x[7] + (x[7] - x[3]) / 4 * (w - 16);
  }
  t.draft_fixed_ms[kMtp] = 0.102; t.draft_step_ms[kMtp] = 0.147; t.draft_fixed_ms[kDflash2] = 0.92; t.host_ms = 0.112;
  return t;
}
const char* kName[8] = {"", "think", "text", "Edit", "Write", "Bash", "other", ""};
}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> o;
  for (int i = 1; i + 1 < argc; i += 2) o[argv[i] + 2] = argv[i + 1];
  auto num = [&](const char* k, double d) { return o.count(k) ? std::atof(o[k].c_str()) : d; };
  const int cap = static_cast<int>(num("cap", 8)), need = static_cast<int>(num("need", 0)), reach = static_cast<int>(num("reach", 48));
  const bool clean = num("clean", 0) != 0, oracle = num("oracle", 0) != 0, use_model = num("model", 1) != 0;
  const int wide_min = static_cast<int>(num("wide-min", 0));
  const double easy = num("easy", 0.97), hard_code = num("hard-code", 0.80), hard_think = num("hard-think", 0.68);
  FILE* f = std::fopen(o["sessions"].c_str(), "rb");
  if (!f) { std::fprintf(stderr, "cannot read --sessions\n"); return 2; }
  const CostTable ct = costs();
  double ms_k[8] = {}; long tok_k[8] = {}, rounds_k[8] = {}, resumed = 0, res_ok = 0, res_tok = 0;
  int32_t ns;
  while (std::fread(&ns, 4, 1, f) == 1) {
    std::vector<Seg> segs(static_cast<size_t>(ns));
    size_t total = 0;
    for (Seg& s : segs) {
      int32_t h[3];
      if (std::fread(h, 4, 3, f) != 3) return 3;
      s.kind = h[0]; s.tok.resize(static_cast<size_t>(h[1])); s.has_clean = h[2] >= 0;
      if (std::fread(s.tok.data(), 4, s.tok.size(), f) != s.tok.size()) return 3;
      if (s.has_clean) { s.clean.resize(static_cast<size_t>(h[2])); if (std::fread(s.clean.data(), 4, s.clean.size(), f) != s.clean.size()) return 3; }
      total += s.tok.size();
    }
    SuffixAutomaton sam(total), aux(clean ? total : 0);
    CopyResume rs(8, need, reach), ra(8, need, reach);
    size_t i = 0;
    while (i < segs.size()) {
      if (segs[i].kind == 0) {
        sam.extend(segs[i].tok.data(), segs[i].tok.size());
        if (clean) { const auto& c = segs[i].has_clean ? segs[i].clean : segs[i].tok; aux.extend(c.data(), c.size()); }
        ++i; continue;
      }
      std::vector<int32_t> g; std::vector<uint8_t> kd;
      while (i < segs.size() && segs[i].kind) { g.insert(g.end(), segs[i].tok.begin(), segs[i].tok.end()); kd.insert(kd.end(), segs[i].tok.size(), static_cast<uint8_t>(segs[i].kind)); ++i; }
      const int N = static_cast<int>(g.size());
      if (!N) continue;
      // which tokens are easy: a match of 3+ tokens predicts them (a property of the text, not of the variant)
      std::vector<uint8_t> ez(g.size());
      {
        static std::vector<int32_t> p;
        SuffixAutomaton t = sam;
        for (int j = 0; j < N; ++j) { ez[static_cast<size_t>(j)] = t.propose(3, 1, p, true) > 0 && p[0] == g[static_cast<size_t>(j)]; t.extend(g[static_cast<size_t>(j)]); }
      }
      PolicyConfig pc;
      Policy pol(pc, ct);
      const size_t base = sam.size();
      int a = 0;   // g[0..a) emitted; g[a] comes next
      rs.reset(); ra.reset();
      while (a < N) {
        const bool th = kd[static_cast<size_t>(a)] == 1;
        const int regime = th ? 0 : 1, model = th ? kMtp : kDflash2, depth = th ? 4 : 7;
        const int64_t ctx = static_cast<int64_t>(base) + a;
        std::vector<Proposals> offers;
        int model_ok = 0;
        const bool susp = pol.model_suspended() || !use_model;
        if (!susp) {
          Proposals m; m.drafter = model; bool alive = true;
          for (int j = 0; j < std::min(depth, cap - 1); ++j) {
            const int t = a + j; const int32_t truth = t < N ? g[static_cast<size_t>(t)] : 0;
            const double c = t < N && ez[static_cast<size_t>(t)] ? easy : th ? hard_think : hard_code;
            const double u = static_cast<double>(mix((static_cast<uint64_t>(base) << 24) + static_cast<uint64_t>(t)) >> 11) / 9007199254740992.0;
            if (alive && u >= c) alive = false;
            model_ok += alive;
            m.tok.push_back(alive ? truth : -2); m.conf.push_back(static_cast<float>(c));
          }
          offers.push_back(std::move(m));
        }
        Proposals c; c.drafter = kCopy; bool is_res = false;
        {
          std::vector<int32_t> q;
          auto query = [&](SuffixAutomaton& s, CopyResume& r) {
            const int64_t at = r.next(s.text(), s.match());
            if (s.match().len >= 8) { if (s.match().len > c.copy_len || is_res) { s.propose(8, cap - 1, q, true); c.tok = q; c.copy_len = s.match().len; is_res = false; } }
            else if (at >= 0 && c.tok.empty()) {
              const auto& x = s.text();
              c.tok.assign(x.begin() + at, x.begin() + std::min<int64_t>(static_cast<int64_t>(x.size()), at + cap - 1));
              c.copy_len = 8; is_res = !c.tok.empty();
            }
          };
          query(sam, rs);
          if (clean) query(aux, ra);
        }
        if (is_res && oracle) {   // upper bound of any rule that decides when to trust the resumed copy: offered only when it is right for longer than the model drafter
          int q = 0;
          while (q < static_cast<int>(c.tok.size()) && a + q < N && c.tok[static_cast<size_t>(q)] == g[static_cast<size_t>(a + q)]) ++q;
          c.tok.resize(static_cast<size_t>(q));
          c.copy_len = 64;
          if (q <= model_ok) { c.tok.clear(); is_res = false; }
        }
        if (c.copy_len < wide_min && c.tok.size() > 7) c.tok.resize(7);   // windows above 8 rows only behind a long match
        if (!c.tok.empty()) offers.push_back(c);
        Decision d = pol.decide(offers, ctx, regime);
        const int k = std::min(d.drafter >= 0 ? d.k : 0, cap - 1);
        int acc = 0;
        while (acc < k && a + acc < N && d.tokens[static_cast<size_t>(acc)] == g[static_cast<size_t>(a + acc)]) ++acc;
        const int emit = std::min(acc + 1, N - a);
        if (is_res) { ++resumed; size_t q = 0; while (q < c.tok.size() && a + static_cast<int>(q) < N && c.tok[q] == g[static_cast<size_t>(a) + q]) ++q; res_ok += q > 0; res_tok += static_cast<long>(q); }
        const std::vector<int32_t> em(g.begin() + a, g.begin() + a + emit);
        pol.observe(offers, d, std::min(acc, emit - 1), em, ctx, regime, -1.0);
        const int nd = pol.model_suspended() || !use_model ? -1 : model;
        const double ms = ct.verify(band_of(ctx), k + 1) + ct.host_ms + (nd < 0 ? 0.0 : ct.draft_ms(nd, nd == kMtp ? 4 : 0));
        const int kk = kd[static_cast<size_t>(a)];
        ms_k[kk] += ms; tok_k[kk] += emit; ++rounds_k[kk];
        for (int j = 0; j < emit; ++j) { sam.extend(g[static_cast<size_t>(a + j)]); if (clean) aux.extend(g[static_cast<size_t>(a + j)]); }
        a += emit;
      }
    }
  }
  double T = 0; long K = 0;
  std::printf("cap %2d need %d reach %3d clean %d oracle %d model %d |", cap, need, reach, clean, oracle, use_model);
  for (int k = 1; k < 7; ++k) { if (tok_k[k]) std::printf(" %s %.1f", kName[k], 1000.0 * static_cast<double>(tok_k[k]) / ms_k[k]); T += ms_k[k]; K += tok_k[k]; }
  std::printf(" | all %.2f tok/s | resumed %ld, first right %.0f %%, %.1f tokens each\n", 1000.0 * static_cast<double>(K) / T, resumed, resumed ? 100.0 * static_cast<double>(res_ok) / static_cast<double>(resumed) : 0.0,
              resumed ? static_cast<double>(res_tok) / static_cast<double>(resumed) : 0.0);
  return 0;
}
