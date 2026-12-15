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
  int mtp = 0, d2 = 0;
};

// a request: prompt of 6 tokens, optionally opening the thinking block, `n` tokens
Run run(const std::string& draft, const std::string& rule, bool thinking, bool with_mtp, bool with_d2, int n, double cut = 0.0, std::vector<float> d2conf = {}) {
  FakeVerifier v;
  std::vector<int32_t> content = {5, 17, 99, 4, 321};
  if (thinking) content.push_back(kThinkOpen);
  v.seq = content;
  v.pos = content.size() - 1;
  v.think_start = thinking ? content.size() : static_cast<size_t>(1) << 30;
  FakeDrafter mtp("mtp", &v, 100, {0.9f, 0.9f, 0.9f, 0.9f}), d2("dflash2", &v, 100, d2conf.empty() ? std::vector<float>{0.95f, 0.95f, 0.9f, 0.9f, 0.8f, 0.7f, 0.3f} : d2conf);
  RoundOptions ro;
  ro.draft = draft;
  ro.model_rule = rule;
  ro.d2_cut = cut;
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
    std::printf("%s (%d failed)\n", g_fail ? "FAILED" : "PASSED", g_fail);
    return g_fail ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue_round_unit_test: %s\n", e.what());
    return 2;
  }
}
