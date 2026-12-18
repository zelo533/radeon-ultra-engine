// rue_round_unit_test: the drafter choice of the round loop without a card. A fake model (next token = a fixed function of the last token) behind a fake Verifier, fake MTP / DFlash2 / copy
// drafters that propose the true continuation: which drafter runs in which regime, the rules (regime, mtp, dflash2, alternate, adaptive), the missing-drafter fallbacks, the confidence cut,
// and always: the delivered stream is the model's stream (THE RULE of round.hpp on a model that cannot be wrong).
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/round_loop.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

int g_fail = 0;
void check(bool ok, const std::string& what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok) ++g_fail;
}

constexpr int32_t kThinkOpen = 9000, kThinkClose = 9001;
// the model: the next token is a function of the last one; after 40 tokens of thinking it emits the close marker
int32_t model_next(int32_t last, size_t pos, size_t think_start) {
  if (pos == think_start + 40) return kThinkClose;
  return static_cast<int32_t>((static_cast<uint32_t>(last) * 7919u + 13u) % 8000u) + 1;
}

struct FakeVerifier final : Verifier {
  std::vector<int32_t> seq;       // prompt + generated
  size_t pos = 0;                 // tokens processed
  size_t think_start = 0;         // position of the think-open marker + 1
  uint32_t max = 8;
  uint32_t max_rows() const override { return max; }
  uint32_t position() const override { return static_cast<uint32_t>(pos); }
  RowFeatures features() const override { return {}; }
  VerifyResult verify(std::span<const uint32_t> rows, const SamplingParams&) override {
    VerifyResult r;
    std::vector<int32_t> truth;
    for (size_t i = 0; i < rows.size(); ++i) truth.push_back(model_next(static_cast<int32_t>(rows[i]), pos + i, think_start));
    size_t acc = 0;   // matching drafts
    while (acc + 1 < rows.size() && static_cast<int32_t>(rows[acc + 1]) == truth[acc]) ++acc;
    r.committed = static_cast<uint32_t>(acc + 1);
    for (size_t i = 0; i < r.committed; ++i) r.tokens.push_back(static_cast<uint32_t>(truth[i]));
    pos += r.committed;
    return r;
  }
};

// proposes the model's own continuation, the first `good` tokens right and the rest wrong (acceptance control); confidences `conf`
struct FakeDrafter final : Drafter {
  std::string nm;
  const FakeVerifier* v;
  size_t good;
  std::vector<float> conf;
  int proposes = 0, commits = 0;
  FakeDrafter(std::string name, const FakeVerifier* ver, size_t good_, std::vector<float> conf_) : nm(std::move(name)), v(ver), good(good_), conf(std::move(conf_)) {}
  std::string name() const override { return nm; }
  uint32_t max_proposals() const override { return nm == "mtp" ? 4 : 7; }
  void commit(uint32_t, std::span<const uint32_t>, const RowFeatures&) override { ++commits; }
  void truncate(uint32_t) override {}
  Proposal propose(uint32_t anchor, uint32_t pos, uint32_t k, const SamplingParams&) override {
    ++proposes;
    Proposal p;
    int32_t last = static_cast<int32_t>(anchor);
    for (uint32_t j = 0; j < k && j < max_proposals(); ++j) {
      int32_t t = model_next(last, pos + j, v->think_start);
      if (j >= good) t += 1;
      p.tokens.push_back(static_cast<uint32_t>(t));
      p.confidence.push_back(j < conf.size() ? conf[j] : 0.9f);
      last = t;
    }
    return p;
  }
};

struct Run {
  std::vector<int32_t> out;
  RoundStats st;
  int mtp = 0, d2 = 0;                // propose() calls
  int mtp_commits = 0, d2_commits = 0;
  uint32_t hole_from = UINT32_MAX, hole_after_cut = 0;
};

// a request: prompt of 6 tokens, optionally opening the thinking block, `n` tokens
Run run(const std::string& draft, const std::string& rule, bool thinking, bool with_mtp, bool with_d2, int n, double cut = 0.0, std::vector<float> d2conf = {}, size_t d2good = 100,
        bool answer_switch = true, bool skip_idle = false, bool skip_d2_think = false) {
  FakeVerifier v;
  std::vector<int32_t> content = {5, 17, 99, 4, 321};
  if (thinking) content.push_back(kThinkOpen);
  v.seq = content;
  v.pos = content.size() - 1;
  v.think_start = thinking ? content.size() : static_cast<size_t>(1) << 30;
  FakeDrafter mtp("mtp", &v, 100, {0.9f, 0.9f, 0.9f, 0.9f}), d2("dflash2", &v, d2good, d2conf.empty() ? std::vector<float>{0.95f, 0.95f, 0.9f, 0.9f, 0.8f, 0.7f, 0.3f} : d2conf);
  RoundOptions ro;
  ro.draft = draft;
  ro.model_rule = rule;
  ro.d2_cut = cut;
  ro.answer_switch = answer_switch;
  ro.skip_idle_commit = skip_idle;
  ro.skip_d2_in_think = skip_d2_think;
  RoundLoop::Hooks h;
  h.is_stop = [](int32_t) { return false; };
  h.think_open = kThinkOpen;
  h.think_close = kThinkClose;
  RoundLoop loop(v, with_mtp ? &mtp : nullptr, with_d2 ? &d2 : nullptr, nullptr, ro, make_window_cost_table(ro), std::move(h));
  Run r;
  const size_t n0 = content.size();
  loop.generate(SamplingParams{}, n, content, 1 << 20, [](std::span<const int32_t>) { return true; });
  r.out.assign(content.begin() + static_cast<std::ptrdiff_t>(n0), content.end());
  r.st = loop.stats();
  r.mtp = mtp.proposes;
  r.d2 = d2.proposes;
  r.hole_from = loop.idle_hole_from();
  loop.truncate(r.hole_from == UINT32_MAX ? 0 : r.hole_from);
  r.hole_after_cut = loop.idle_hole_from();
  r.mtp_commits = mtp.commits;
  r.d2_commits = d2.commits;
  return r;
}

// the model's stream from the same prompt, one token at a time
std::vector<int32_t> plain(bool thinking, int n) {
  std::vector<int32_t> content = {5, 17, 99, 4, 321};
  if (thinking) content.push_back(kThinkOpen);
  const size_t ts = thinking ? content.size() : static_cast<size_t>(1) << 30;
  std::vector<int32_t> out;
  int32_t last = content.back();
  size_t pos = content.size() - 1;
  for (int i = 0; i < n; ++i, ++pos) {
    last = model_next(last, pos, ts);
    out.push_back(last);
  }
  return out;
}

}  // namespace

int main() {
  try {
    const std::vector<int32_t> pa = plain(false, 60), pt = plain(true, 120);
    {
      std::printf("== regime rule (auto): answer -> DFlash2, thinking -> MTP, then DFlash2 after the close marker\n");
      Run a = run("auto", "", false, true, true, 60);
      check(a.out == pa, "answer: stream equals the model");
      check(a.mtp == 0 && a.d2 > 0, strf("answer: only DFlash2 proposes (mtp %d, dflash2 %d)", a.mtp, a.d2));
      Run t = run("auto", "", true, true, true, 120);
      check(t.out == pt, "thinking then answer: stream equals the model");
      check(t.mtp > 0 && t.d2 > 0, strf("both ran: mtp %d (the thinking part), dflash2 %d (after the close marker)", t.mtp, t.d2));
      check(t.st.tokens_by_regime[draft::kThink] > 0 && t.st.tokens_by_regime[draft::kCode] > 0, "both regimes saw tokens");
      Run no_d2 = run("auto", "", false, true, false, 60);
      check(no_d2.out == pa && no_d2.mtp > 0, "auto without a DFlash2 drafter: MTP in the answer");
      Run no_mtp = run("auto", "", true, false, true, 120);
      check(no_mtp.out == pt && no_mtp.d2 > 0, "auto without an MTP drafter: DFlash2 in the thinking text");
    }
    {
      std::printf("== forced modes and rules\n");
      Run m = run("mtp", "", false, true, true, 60);
      check(m.out == pa && m.mtp > 0 && m.d2 == 0, "--draft mtp: only MTP");
      Run d = run("dflash2", "", true, true, true, 120);
      check(d.out == pt && d.d2 > 0 && d.mtp == 0, "--draft dflash2: only DFlash2, also in the thinking text");
      Run alt = run("all", "alternate", false, true, true, 60);
      check(alt.out == pa && alt.mtp > 0 && alt.d2 > 0 && std::abs(alt.mtp - alt.d2) <= 1, strf("alternate: mtp %d dflash2 %d", alt.mtp, alt.d2));
      Run ada = run("auto", "adaptive", false, true, true, 60);
      check(ada.out == pa && ada.mtp + ada.d2 > 0, strf("adaptive: stream equals the model (mtp %d, dflash2 %d)", ada.mtp, ada.d2));
      Run fm = run("auto", "mtp", false, true, true, 60);
      check(fm.out == pa && fm.mtp > 0 && fm.d2 == 0, "rule mtp in auto");
      Run fd = run("auto", "dflash2", true, true, true, 120);
      check(fd.out == pt && fd.d2 > 0 && fd.mtp == 0, "rule dflash2 in auto (also in the thinking text)");
    }
    {
      std::printf("== the confidence cut\n");
      Run c0 = run("dflash2", "", false, true, true, 60);
      Run c5 = run("dflash2", "", false, true, true, 60, 0.5);
      check(c5.out == pa && c0.out == pa, "streams equal the model with and without the cut");
      // the confidence of proposal 7 is 0.3: with the cut at 0.5 no window verifies 8 rows
      check(c5.st.rows_hist[8] == 0, strf("cut 0.5: no 8-row window (c0 had %llu)", (unsigned long long)c0.st.rows_hist[8]));
      Run c9 = run("dflash2", "", false, true, true, 60, 0.99);
      check(c9.out == pa && c9.st.plain_rounds == c9.st.rounds, "cut 0.99: every offer is cut away, plain rounds only");
    }
    {
      std::printf("== the answer switch: DFlash2 runs the answer while it earns its round, MTP takes it over when it does not\n");
      const std::vector<int32_t> pl = plain(false, 400);
      Run strong = run("auto", "", false, true, true, 400);
      check(strong.out == pl && strong.mtp == 0 && strong.d2 > 0, strf("a DFlash2 that is right keeps the answer (mtp %d, dflash2 %d)", strong.mtp, strong.d2));
      Run weak = run("auto", "", false, true, true, 400, 0.0, {}, 0);
      check(weak.out == pl && weak.mtp > weak.d2 && weak.d2 > 0, strf("a DFlash2 that is always wrong hands the answer to MTP and probes it now and then (mtp %d, dflash2 %d)", weak.mtp, weak.d2));
      Run fixed = run("auto", "", false, true, true, 400, 0.0, {}, 0, false);
      check(fixed.out == pl && fixed.mtp == 0 && fixed.d2 > 0, "answer_switch off: DFlash2 keeps the answer whatever its acceptance");
      Run think = run("auto", "", true, true, true, 160, 0.0, {}, 0);
      check(think.out == plain(true, 160) && think.mtp > 0, "a weak DFlash2 and a thinking text: MTP in the reasoning block, stream equals the model");
    }
    {
      std::printf("== skipping the commit of the drafter a request leaves idle\n");
      const std::vector<int32_t> pl = plain(false, 60);
      Run keep = run("auto", "", false, true, true, 60);
      Run skip = run("auto", "", false, true, true, 60, 0.0, {}, 100, true, true);
      check(skip.out == pl && keep.mtp_commits > 0 && skip.mtp_commits == 0 && skip.d2_commits > 0, strf("answer request: MTP commits %d -> %d, DFlash2 commits %d", keep.mtp_commits, skip.mtp_commits, skip.d2_commits));
      Run think = run("auto", "", true, true, true, 120, 0.0, {}, 100, true, true);
      check(think.out == plain(true, 120) && think.mtp_commits > 0, "a request that starts in the reasoning block keeps both drafters current");
      Run fd = run("auto", "dflash2", false, true, true, 60, 0.0, {}, 100, true, true);
      check(fd.out == pl && fd.mtp_commits == 0 && fd.d2_commits > 0, "rule dflash2: MTP commits skipped");
      Run sd = run("auto", "", true, true, true, 120, 0.0, {}, 100, true, false, true);
      Run kd = run("auto", "", true, true, true, 120);
      check(sd.out == plain(true, 120) && sd.d2_commits < kd.d2_commits && sd.mtp_commits == kd.mtp_commits && sd.hole_from != UINT32_MAX,
            strf("skip_d2_in_think: DFlash2 commits %d -> %d, stream equals the model, holes recorded from %u", kd.d2_commits, sd.d2_commits, sd.hole_from));
      check(skip.hole_from == 4 && keep.hole_from == UINT32_MAX && think.hole_from == UINT32_MAX, strf("the first skipped position is recorded (%u), none without a skip (%u / %u)", skip.hole_from, keep.hole_from, think.hole_from));
      check(skip.hole_after_cut == UINT32_MAX, "a cut at the start of the holes forgets them");
    }
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue_round_unit_test: %s\n", e.what());
    return 2;
  }
}
