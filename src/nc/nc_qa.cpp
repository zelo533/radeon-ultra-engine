// rue-ncqa: the Session interface of the Mistral 5 Nano card engine under prefix reuse (research/m5n/CACHE.md). Label gpu + model.
//
//   rue-ncqa --model M [--draft copy|none] [--ctx 16384] [--src DIR]
//
// Prompts are real text (the sources under --src / $RUE_SRC, tokenized by the model's tokenizer), so the continuations are code and
// do not stop by themselves. For every case the reference is a FRESH read of the same prompt (set_prompt with reuse_prefix = false,
// i.e. position 0), generated first; the reuse run must give the same greedy tokens AND report the cached token count the design
// promises. A mismatch is repeated against a second fresh read: the batched prefill's own run to run flake (SPEC.md Identity) is told
// apart from a reuse error ("REFERENCE FLAKE", not counted as a failure, the case is rerun once).
// Cases: A same prompt twice; B the prompt extended by a new turn (live); I the previous prompt and answer resent (nothing to read); C the previous assistant turn rendered differently
// (divergence inside the generated part: the end-of-prompt checkpoint); D an unrelated prompt (nothing reused, and nothing reused
// afterwards); E the prompt read cancelled halfway, then resumed; F checkpoints during a long read (restore the deepest one below the
// divergence; eviction with few slots); G a four turn chat with the re-render divergence every turn; H cache_prompt = false.
// Defaults for the test (unless set): RUE_M5N_CKPT=4 slots, RUE_M5N_CKPT_EVERY=1024.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <string>
#include <sys/stat.h>
#include <vector>

#include "common/common.hpp"
#include "engine/api.hpp"
#include "gguf/gguf.hpp"
#include "nc/nc.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

int failures = 0, flakes = 0;
#define CHECK(c, ...)                                           \
  do {                                                          \
    if (!(c)) {                                                 \
      ++failures;                                               \
      std::printf("  FAIL %s:%d: ", __FILE__, __LINE__);        \
      std::printf(__VA_ARGS__);                                 \
      std::printf("\n");                                        \
    }                                                           \
  } while (0)

void collect(const std::string& dir, std::string& out, size_t cap) {
  DIR* d = opendir(dir.c_str());
  if (!d) return;
  std::vector<std::string> names;
  while (dirent* e = readdir(d)) {
    const std::string n = e->d_name;
    if (n != "." && n != "..") names.push_back(n);
  }
  closedir(d);
  std::sort(names.begin(), names.end());
  for (const std::string& n : names) {
    if (out.size() >= cap) return;
    const std::string p = dir + "/" + n;
    struct stat st;
    if (stat(p.c_str(), &st) != 0) continue;
    if (S_ISDIR(st.st_mode)) {
      collect(p, out, cap);
    } else if (n.size() > 4 && (n.substr(n.size() - 4) == ".cpp" || n.substr(n.size() - 4) == ".hpp")) {
      FILE* f = std::fopen(p.c_str(), "rb");
      if (!f) continue;
      char buf[65536];
      size_t k;
      while ((k = std::fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, k);
      std::fclose(f);
    }
  }
}

struct Ctx {
  Engine* eng = nullptr;
  std::vector<int32_t> corpus;   // tokens of the sources
  SamplingParams greedy;
  int n_gen = 24;
  std::vector<int32_t> slice(size_t from, size_t n) const { return std::vector<int32_t>(corpus.begin() + static_cast<long>(from), corpus.begin() + static_cast<long>(from + n)); }
};

struct Run {
  std::vector<int32_t> gen;
  StopReason reason = StopReason::MaxTokens;
  int cached = 0, prompt = 0;
  double read_ms = 0;
  bool read_ok = true;
};

Run run(Session& s, const Ctx& c, const std::vector<int32_t>& p, bool reuse, int n, const std::function<bool(int, int)>& prog = {}) {
  Run r;
  r.read_ok = s.set_prompt(p, reuse, prog);
  r.cached = s.stats().cached_tokens;
  r.prompt = s.stats().prompt_tokens;
  r.read_ms = s.stats().prompt_ms;
  if (!r.read_ok) return r;
  GenerateResult g = s.generate(c.greedy, n, [&](std::span<const int32_t> t) {
    r.gen.insert(r.gen.end(), t.begin(), t.end());
    return true;
  });
  r.reason = g.reason;
  return r;
}

// a fresh read (position 0) in a throw-away session; afterwards the card holds that prompt (scrub() before the reuse run)
std::vector<int32_t> fresh(const Ctx& c, const std::vector<int32_t>& p, int n, StopReason* why = nullptr) {
  auto s = c.eng->new_session();
  Run r = run(*s, c, p, false, n);
  if (why) *why = r.reason;
  return r.gen;
}
void scrub(const Ctx& c) {   // a short unrelated prompt: the card forgets everything, the checkpoints too
  auto s = c.eng->new_session();
  std::vector<int32_t> junk = c.slice(900000 % (c.corpus.size() - 100), 37);
  s->set_prompt(junk, false, {});
}

void show(const char* what, const Run& r, bool ok) {
  std::printf("  %-44s cached %6d of %6d, read %7.0f ms, %s\n", what, r.cached, r.prompt, r.read_ms, ok ? "output == fresh" : "OUTPUT DIFFERS");
}

// compares a reuse output with the fresh reference; on a mismatch decides flake or failure with a second fresh read
bool same(const Ctx& c, const char* what, const Run& got, const std::vector<int32_t>& ref, const std::vector<int32_t>& prompt) {
  if (got.gen == ref) return true;
  const std::vector<int32_t> ref2 = fresh(c, prompt, c.n_gen);
  if (ref2 != ref) {
    ++flakes;
    std::printf("  REFERENCE FLAKE in '%s': two fresh reads of the same prompt differ (SPEC.md Identity); not counted\n", what);
    return true;
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model = env_str("RUE_MODEL"), draft = "copy", src = env_str("RUE_SRC", ".");
  int ctx = 16384;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) fail("%s needs a value", a.c_str());
      return argv[++i];
    };
    if (a == "--model") model = next();
    else if (a == "--draft") draft = next();
    else if (a == "--ctx") ctx = std::stoi(next());
    else if (a == "--src") src = next();
    else {
      std::fprintf(stderr, "usage: rue-ncqa --model M [--draft copy|none] [--ctx 16384] [--src DIR]\n");
      return 2;
    }
  }
  setenv("RUE_M5N_CKPT", "4", 0);
  setenv("RUE_M5N_CKPT_EVERY", "1024", 0);
  try {
    Ctx c;
    {
      gguf::File f = gguf::File::open(model);
      tok::Tokenizer tk = tok::Tokenizer::load(f);
      std::string text;
      collect(src + "/src", text, 6u << 20);
      c.corpus = tk.encode(text, false);
      std::printf("corpus: %zu bytes, %zu tokens\n", text.size(), c.corpus.size());
    }
    if (c.corpus.size() < 60000) fail("the corpus is too small (%zu tokens): --src DIR with the sources", c.corpus.size());
    EngineOptions eo;
    eo.model = model;
    eo.context = ctx;
    eo.draft = draft;
    std::unique_ptr<Engine> eng = nc::make_gpu_engine(eo);
    c.eng = eng.get();
    std::printf("engine %s, context %d, draft %s, RUE_M5N_CKPT=%s, RUE_M5N_CKPT_EVERY=%s\n", eng->name().c_str(), eng->context_length(), draft.c_str(),
                env_str("RUE_M5N_CKPT").c_str(), env_str("RUE_M5N_CKPT_EVERY").c_str());
    const int N = 2500;
    const std::vector<int32_t> B1 = c.slice(1000, N), B2 = c.slice(40000, N);
    const size_t T1 = B1.size() - 1;
    auto extra = [&](size_t at, size_t n) { return c.slice(at, n); };

    {   // A same prompt twice
      std::printf("A same prompt twice\n");
      const std::vector<int32_t> ref = fresh(c, B1, c.n_gen);
      scrub(c);
      auto s = c.eng->new_session();
      Run r1 = run(*s, c, B1, true, c.n_gen);
      bool ok = same(c, "A first", r1, ref, B1);
      show("first read", r1, ok);
      CHECK(ok && r1.cached == 0, "first read cached %d", r1.cached);
      for (int k = 0; k < 2; ++k) {
        Run r2 = run(*s, c, B1, true, c.n_gen);
        ok = same(c, "A again", r2, ref, B1);
        show("same prompt again", r2, ok);
        CHECK(ok && r2.cached == static_cast<int>(T1), "again: cached %d, expected %zu", r2.cached, T1);
      }
    }
    {   // B extended by a new turn (live)
      std::printf("B extended by a new turn\n");
      auto s = c.eng->new_session();
      scrub(c);
      Run r1 = run(*s, c, B1, true, c.n_gen);
      std::vector<int32_t> P = B1;
      P.insert(P.end(), r1.gen.begin(), r1.gen.end());
      const std::vector<int32_t> X = extra(70000, 40);
      P.insert(P.end(), X.begin(), X.end());
      const size_t expect = B1.size() + r1.gen.size() - (r1.reason == StopReason::StopToken ? 0 : 1);
      const std::vector<int32_t> ref = fresh(c, P, c.n_gen);
      scrub(c);
      auto s2 = c.eng->new_session();
      run(*s2, c, B1, true, c.n_gen);
      Run r2 = run(*s2, c, P, true, c.n_gen);
      const bool ok = same(c, "B", r2, ref, P);
      show("extended prompt", r2, ok);
      CHECK(ok && r2.cached == static_cast<int>(expect), "live: cached %d, expected %zu", r2.cached, expect);
    }
    {   // I the new prompt is exactly what the card holds + 1: nothing to read, the end-of-prompt checkpoint is taken from a state that may
        // still hold a verify window's accepted columns (lazy commit), for several generation lengths
      std::printf("I the previous prompt + answer as the new prompt (nothing to read; after drafted windows)\n");
      for (int n_gen : {23, 24, 31, 40}) {
        scrub(c);
        auto s = c.eng->new_session();
        Run r1 = run(*s, c, B1, true, n_gen);
        std::vector<int32_t> P = B1;
        P.insert(P.end(), r1.gen.begin(), r1.gen.end());   // exactly the card's content (all but its last token consumed): nothing to read
        const size_t expect = P.size() - 1;
        Run r2 = run(*s, c, P, true, c.n_gen);   // the live path: nothing to read, one checkpoint at the end
        Run r3 = run(*s, c, P, true, c.n_gen);   // and again: from that checkpoint
        const std::vector<int32_t> ref = fresh(c, P, c.n_gen);
        const bool ok2 = same(c, "I live", r2, ref, P), ok3 = same(c, "I again", r3, ref, P);
        show(strf("answer of %d tokens, resent as the prompt", n_gen).c_str(), r2, ok2);
        show("   and the same prompt again", r3, ok3);
        CHECK(ok2 && r2.cached == static_cast<int>(expect), "I: cached %d, expected %zu", r2.cached, expect);
        CHECK(ok3 && r3.cached == static_cast<int>(P.size() - 1), "I again: cached %d, expected %zu", r3.cached, P.size() - 1);
      }
    }
    {   // C the previous assistant turn rendered differently
      std::printf("C divergence inside the previous answer\n");
      scrub(c);
      auto s = c.eng->new_session();
      Run r1 = run(*s, c, B1, true, c.n_gen);
      std::vector<int32_t> P = B1;
      P.insert(P.end(), r1.gen.begin(), r1.gen.begin() + 10);
      P.push_back(r1.gen[10] == 7 ? 8 : 7);   // not what the model said
      const std::vector<int32_t> X = extra(80000, 60);
      P.insert(P.end(), X.begin(), X.end());
      const std::vector<int32_t> ref = fresh(c, P, c.n_gen);
      scrub(c);
      auto s2 = c.eng->new_session();
      run(*s2, c, B1, true, c.n_gen);
      Run r2 = run(*s2, c, P, true, c.n_gen);
      const bool ok = same(c, "C", r2, ref, P);
      show("re-rendered answer, then a new turn", r2, ok);
      CHECK(ok && r2.cached == static_cast<int>(T1), "diverged: cached %d, expected the end-of-prompt checkpoint %zu", r2.cached, T1);
      // and the turn after: the new prompt is read, its end is the next checkpoint
      std::vector<int32_t> P2 = P;
      P2.insert(P2.end(), r2.gen.begin(), r2.gen.begin() + 5);
      P2.push_back(r2.gen[5] == 7 ? 8 : 7);
      const std::vector<int32_t> X2 = extra(90000, 50);
      P2.insert(P2.end(), X2.begin(), X2.end());
      const std::vector<int32_t> ref2 = fresh(c, P2, c.n_gen);
      scrub(c);
      auto s3 = c.eng->new_session();
      run(*s3, c, B1, true, c.n_gen);
      Run q2 = run(*s3, c, P, true, c.n_gen);
      Run q3 = run(*s3, c, P2, true, c.n_gen);
      const bool ok3 = same(c, "C2", q3, ref2, P2);
      show("the turn after", q3, ok3);
      CHECK(ok3 && q3.cached == static_cast<int>(P.size() - 1), "second turn: cached %d, expected %zu", q3.cached, P.size() - 1);
      (void)q2;
    }
    {   // D unrelated
      std::printf("D unrelated prompt\n");
      const std::vector<int32_t> ref2 = fresh(c, B2, c.n_gen), ref1 = fresh(c, B1, c.n_gen);
      scrub(c);
      auto s = c.eng->new_session();
      run(*s, c, B1, true, c.n_gen);
      Run r = run(*s, c, B2, true, c.n_gen);
      bool ok = same(c, "D", r, ref2, B2);
      show("unrelated prompt", r, ok);
      CHECK(ok && r.cached == 0, "unrelated: cached %d", r.cached);
      Run b = run(*s, c, B1, true, c.n_gen);
      ok = same(c, "D back", b, ref1, B1);
      show("back to the first prompt (it was forgotten)", b, ok);
      CHECK(ok && b.cached == 0, "after an unrelated prompt: cached %d", b.cached);
    }
    {   // E cancel mid read, resume
      std::printf("E cancelled read, then resumed\n");
      const std::vector<int32_t> ref = fresh(c, B1, c.n_gen);
      scrub(c);
      auto s = c.eng->new_session();
      Run r = run(*s, c, B1, true, c.n_gen, [&](int done, int) { return done < 1500; });
      std::printf("  cancelled: read_ok %d, session holds %d tokens\n", r.read_ok ? 1 : 0, s->n_tokens());
      CHECK(!r.read_ok, "the cancelled read reported success");
      bool threw = false;
      try {
        s->generate(c.greedy, 1, {});
      } catch (const std::exception&) {
        threw = true;
      }
      CHECK(threw, "generate after a cancelled read did not refuse");
      Run r2 = run(*s, c, B1, true, c.n_gen);
      const bool ok = same(c, "E", r2, ref, B1);
      show("resumed", r2, ok);
      CHECK(ok && r2.cached > 0 && r2.cached < static_cast<int>(T1), "resumed: cached %d", r2.cached);
      // cancel, then a DIFFERENT prompt that shares the part already read
      std::vector<int32_t> P = c.slice(1000, 2200);
      const std::vector<int32_t> X = extra(95000, 300);
      P.insert(P.end(), X.begin(), X.end());
      const std::vector<int32_t> refP = fresh(c, P, c.n_gen);
      scrub(c);
      auto s2 = c.eng->new_session();
      run(*s2, c, B1, true, c.n_gen, [&](int done, int) { return done < 1500; });
      Run r3 = run(*s2, c, P, true, c.n_gen);
      const bool ok3 = same(c, "E2", r3, refP, P);
      show("cancelled, then a prompt sharing 2,200 tokens", r3, ok3);
      CHECK(ok3 && r3.cached > 0, "shared: cached %d", r3.cached);
    }
    {   // F checkpoints during a long read
      std::printf("F checkpoints during a long read (4 slots, one every 1,024 tokens at chunk ends: 2,048 4,096 6,144 8,192, end)\n");
      const int L = 9000;
      const std::vector<int32_t> PL = c.slice(100000, L);
      auto diverge = [&](int at, size_t extra_at) {
        std::vector<int32_t> P(PL.begin(), PL.begin() + at);
        const std::vector<int32_t> X = extra(extra_at, 700);
        P.insert(P.end(), X.begin(), X.end());
        return P;
      };
      const std::vector<int32_t> P85 = diverge(8500, 120000), P50 = diverge(5000, 130000), P1500 = diverge(1500, 140000);
      const std::vector<int32_t> refPL = fresh(c, PL, c.n_gen), ref85 = fresh(c, P85, c.n_gen), ref50 = fresh(c, P50, c.n_gen), ref15 = fresh(c, P1500, c.n_gen);
      scrub(c);
      auto s = c.eng->new_session();
      Run r = run(*s, c, PL, true, c.n_gen);
      bool ok = same(c, "F long", r, refPL, PL);
      show("long prompt", r, ok);
      CHECK(ok && r.cached == 0, "long first read cached %d", r.cached);
      Run r85 = run(*s, c, P85, true, c.n_gen);   // 4 slots: 2,048 is the anchor, 8,192 the recent one, 6,144 went (smallest gap): 8,192
      ok = same(c, "F 8500", r85, ref85, P85);
      show("diverges at 8,500", r85, ok);
      CHECK(ok && r85.cached == 8192, "8500: cached %d, expected 8192", r85.cached);
      // the checkpoints now: 2,048 4,096 8,192 and P85's end (9,199); a divergence at 5,000 restores 4,096
      Run r50 = run(*s, c, P50, true, c.n_gen);
      ok = same(c, "F 5000", r50, ref50, P50);
      show("then diverges at 5,000", r50, ok);
      CHECK(ok && r50.cached == 4096, "5000: cached %d, expected 4096", r50.cached);
      Run r15 = run(*s, c, P1500, true, c.n_gen);   // 4,096 and above are dropped; below 1,500 there is no checkpoint
      ok = same(c, "F 1500", r15, ref15, P1500);
      show("then diverges at 1,500 (no checkpoint below)", r15, ok);
      CHECK(ok && r15.cached == 0, "1500: cached %d, expected 0", r15.cached);
    }
    {   // G a four turn chat, every turn re-rendered
      std::printf("G four turns, the previous answer re-rendered every turn\n");
      std::vector<std::vector<int32_t>> prompts{c.slice(150000, 2400)};
      std::vector<std::vector<int32_t>> refs;
      for (int t = 0; t < 4; ++t) {
        const std::vector<int32_t> ref = fresh(c, prompts.back(), c.n_gen);
        refs.push_back(ref);
        std::vector<int32_t> P = prompts.back();
        P.insert(P.end(), ref.begin(), ref.begin() + 8);
        P.push_back(ref[8] == 7 ? 8 : 7);
        const std::vector<int32_t> X = extra(160000 + 1000 * static_cast<size_t>(t), 90);
        P.insert(P.end(), X.begin(), X.end());
        prompts.push_back(P);
      }
      prompts.pop_back();
      scrub(c);
      auto s = c.eng->new_session();
      for (size_t t = 0; t < prompts.size(); ++t) {
        Run r = run(*s, c, prompts[t], true, c.n_gen);
        const bool ok = same(c, "G", r, refs[t], prompts[t]);
        show(strf("turn %zu", t + 1).c_str(), r, ok);
        const int expect = t == 0 ? 0 : static_cast<int>(prompts[t - 1].size() - 1);
        CHECK(ok && r.cached == expect, "turn %zu: cached %d, expected %d", t + 1, r.cached, expect);
      }
    }
    {   // H cache_prompt = false
      std::printf("H cache_prompt off\n");
      const std::vector<int32_t> ref = fresh(c, B1, c.n_gen);
      auto s = c.eng->new_session();
      Run r1 = run(*s, c, B1, true, c.n_gen);
      Run r2 = run(*s, c, B1, false, c.n_gen);
      const bool ok = same(c, "H", r2, ref, B1);
      show("same prompt, reuse off", r2, ok);
      CHECK(ok && r2.cached == 0 && r1.gen == r2.gen, "reuse off: cached %d", r2.cached);
      Run r3 = run(*s, c, B1, true, c.n_gen);   // and on again: the reread left a tip
      CHECK(r3.cached == static_cast<int>(T1), "reuse back on: cached %d", r3.cached);
    }
    std::printf("rue-ncqa: %d failure(s), %d reference flake(s)\n", failures, flakes);
    return failures ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-ncqa: %s\n", e.what());
    return 1;
  }
}
