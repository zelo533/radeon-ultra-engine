// rue-gpuqa: independent verification tool of the GPU decode engine. Label gpu + model.
//
//   rue-gpuqa --mode stab  [--tokens N] [--prompt code|think] [--kv CELLS]
//        free-running greedy generation of N tokens (default 3000) through the production path (two-stage head, chained submits) AND through
//        the exact full head with the logits read back; reports finiteness, the mean top-1 probability early / late, repetition measures,
//        the first position where the two token streams differ, and prints text samples.
//   rue-gpuqa --mode det   [--tokens N] [--prompt code|think]
//        the same sequence run twice in one process (and the binary can be run twice): token + logit hashes must be identical.
//   rue-gpuqa --mode edge
//        Session interface: reset and reuse, prefix reuse (live and snapshot paths), stop tokens, cancel, context nearly full, sampling seeds,
//        a session that lost the device.
//   rue-gpuqa --mode text [--tokens N] [--prompt code|think]
//        prints N tokens of the greedy continuation as text.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/api.hpp"
#include "engine/gpu_core.hpp"
#include "gguf/gguf.hpp"
#include "tok/tokenizer.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

std::string slurp(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot read %s", path.c_str());
  std::string s;
  char buf[65536];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) s.append(buf, n);
  std::fclose(f);
  return s;
}

std::vector<long> parse_ints(const std::string& s, size_t from, size_t to) {
  std::vector<long> v;
  for (size_t i = from; i < to && i < s.size();) {
    if (s[i] >= '0' && s[i] <= '9') {
      long x = 0;
      while (i < to && s[i] >= '0' && s[i] <= '9') x = x * 10 + (s[i++] - '0');
      v.push_back(x);
    } else {
      ++i;
    }
  }
  return v;
}

std::vector<long> json_array(const std::string& s, const char* key) {
  size_t k = s.find(std::string("\"") + key + "\"");
  if (k == std::string::npos) fail("key %s not found", key);
  size_t a = s.find('[', k), b = s.find(']', a);
  return parse_ints(s, a + 1, b);
}

std::vector<int32_t> prompt_ids(const std::string& which) {
  std::string js = slurp(env_str("RUE_ORACLE") + "/gen/" + which + "/gen.json");
  std::vector<int32_t> v;
  for (long x : json_array(js, "prompt_ids")) v.push_back(static_cast<int32_t>(x));
  return v;
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct GenRun {
  std::vector<int32_t> tok;
  std::vector<double> top1p;     // Logits mode only: softmax probability of the argmax
  std::vector<float> top1logit;
  uint64_t tok_hash = 1469598103934665603ull, logit_hash = 1469598103934665603ull;
  long nonfinite = 0;
  double secs = 0;
  std::vector<double> step_us;   // wall time of every step (production path: includes the host work)
};

// free-running greedy decode through the production path (Greedy head) or through the full head with the logits read back
GenRun run_gen(GpuCore& core, const std::vector<int32_t>& prompt, int n, bool logits_mode) {
  GenRun g;
  core.reset_state();
  for (size_t i = 0; i + 1 < prompt.size(); ++i) core.step(static_cast<uint32_t>(prompt[i]), HeadMode::None);
  uint32_t cur = static_cast<uint32_t>(prompt.back());
  const double t0 = now_s();
  for (int i = 0; i < n; ++i) {
    uint32_t next;
    const double ts = now_s();
    if (logits_mode) {
      core.step(cur, HeadMode::Logits);
      std::vector<float> lg = core.read_logits();
      size_t a = 0;
      for (size_t k = 0; k < lg.size(); ++k) {
        if (!std::isfinite(lg[k])) ++g.nonfinite;
        if (lg[k] > lg[a]) a = k;
      }
      double z = 0;
      for (float x : lg) z += std::exp(double(x) - double(lg[a]));
      g.top1p.push_back(1.0 / z);
      g.top1logit.push_back(lg[a]);
      g.logit_hash = fnv(g.logit_hash, lg.data(), lg.size() * 4);
      next = static_cast<uint32_t>(a);
    } else {
      StepResult r = core.step(cur, HeadMode::Greedy);
      if (!std::isfinite(r.logit)) ++g.nonfinite;
      g.top1logit.push_back(r.logit);
      g.logit_hash = fnv(g.logit_hash, &r.logit, 4);
      next = r.token;
    }
    g.step_us.push_back((now_s() - ts) * 1e6);
    g.tok.push_back(static_cast<int32_t>(next));
    g.tok_hash = fnv(g.tok_hash, &next, 4);
    cur = next;
    if (core.pos() + 2 >= core.capacity()) break;
  }
  g.secs = now_s() - t0;
  return g;
}

double mean(const std::vector<double>& v, size_t a, size_t b) {
  b = std::min(b, v.size());
  if (a >= b) return 0;
  double s = 0;
  for (size_t i = a; i < b; ++i) s += v[i];
  return s / double(b - a);
}

// distinct n-grams / n-grams in tokens [a, b)
double distinct_ratio(const std::vector<int32_t>& t, size_t a, size_t b, size_t n) {
  b = std::min(b, t.size());
  if (b < a + n) return 1;
  std::set<std::vector<int32_t>> s;
  size_t tot = 0;
  for (size_t i = a; i + n <= b; ++i, ++tot) s.insert(std::vector<int32_t>(t.begin() + i, t.begin() + i + n));
  return double(s.size()) / double(tot);
}

// the shortest period p <= 200 such that the last `reps` periods are identical (0 = none): a repetition collapse
int tail_loop(const std::vector<int32_t>& t, int reps) {
  for (int p = 1; p <= 200; ++p) {
    if (static_cast<long>(t.size()) < long(p) * reps) break;
    bool ok = true;
    for (size_t i = t.size() - size_t(p) * size_t(reps); i + p < t.size() && ok; ++i) ok = t[i] == t[i + p];
    if (ok) return p;
  }
  return 0;
}

std::string show(const tok::Tokenizer& tk, const std::vector<int32_t>& t, size_t a, size_t b) {
  b = std::min(b, t.size());
  if (a >= b) return "";
  return tk.decode(std::vector<int32_t>(t.begin() + a, t.begin() + b));
}

#define CHECK(cond, ...)                                                                \
  do {                                                                                  \
    ++n_checks;                                                                         \
    if (!(cond)) {                                                                      \
      ++n_fail;                                                                         \
      std::printf("  FAIL %s:%d  %s  -- ", __FILE__, __LINE__, #cond);                  \
      std::printf(__VA_ARGS__);                                                         \
      std::printf("\n");                                                                \
    }                                                                                   \
  } while (0)

int n_checks = 0, n_fail = 0;

std::vector<int32_t> gen(Session& s, const SamplingParams& sp, int n, GenerateResult* out = nullptr) {
  std::vector<int32_t> v;
  GenerateResult r = s.generate(sp, n, [&](std::span<const int32_t> t) {
    v.insert(v.end(), t.begin(), t.end());
    return true;
  });
  if (out) *out = r;
  return v;
}

// Session-level decode speed: set_prompt + generate with a callback that does nothing, then with one that detokenises (what the server does first)
int run_sess(const std::string& which, int n) {
  gguf::File wf = gguf::File::open(env_str("RUE_MODEL"));
  tok::Tokenizer tk = tok::Tokenizer::load(wf);
  EngineOptions eo;
  eo.context = 4096;
  std::unique_ptr<Engine> eng = make_gpu_engine(eo);
  std::vector<int32_t> P = prompt_ids(which);
  SamplingParams greedy;
  for (int variant = 0; variant < 3; ++variant) {
    auto s = eng->new_session();
    s->set_prompt(P, false, {});
    std::string text;
    const double t0 = now_s();
    int got = 0;
    double t_first = 0;
    GenerateResult r = s->generate(greedy, n, [&](std::span<const int32_t> t) {
      if (got == 0) t_first = now_s();
      got += static_cast<int>(t.size());
      if (variant == 1) tk.decode_to(text, t[0]);
      if (variant == 2) {
        tk.decode_to(text, t[0]);
        std::fwrite("", 1, 0, stdout);
        for (volatile int k = 0; k < 20000; ++k) {}   // ~ 20-40 us of fake per-token work
      }
      return true;
    });
    const double t1 = now_s();
    std::printf("session generate, callback variant %d: %d tokens, %.1f tok/s (first token to last: %.1f tok/s), prompt %.0f ms, reason %d\n", variant, r.n_tokens, r.n_tokens / (t1 - t0),
                (r.n_tokens - 1) / (t1 - t_first), s->stats().prompt_ms, static_cast<int>(r.reason));
  }
  return 0;
}

// The dense plan and the indexer plan on the SAME device state at positions 2047..2058 of the long2100 token ids. While at most 2,051 cells are
// attended every cache block is selected, so both plans must give the same logits (up to summation order); beyond that the selection drops blocks
// and the two are allowed to differ.
int run_sparse_eq(GpuCore& core) {
  std::vector<int32_t> ids;
  {
    std::string js = slurp(env_str("RUE_ORACLE") + "/acts/long2100/ids.json");
    for (long x : parse_ints(js, 0, js.size())) ids.push_back(static_cast<int32_t>(x));
  }
  core.reset_state();
  const size_t first = 2047, last = 2059;
  for (size_t p = 0; p < first; ++p) core.step(static_cast<uint32_t>(ids[p]), HeadMode::None);
  DecodeExec& ed = core.exec(false, HeadMode::Logits);
  DecodeExec& es = core.exec(true, HeadMode::Logits);
  Snapshot snap;
  auto step_with = [&](DecodeExec& e, uint32_t tok, uint32_t pos) {
    core.write_step_row(tok);
    core.set_position(e, pos);
    core.run(e);
    std::vector<uint8_t> raw = e.ws->read("logits");
    std::vector<float> v(raw.size() / 4);
    std::memcpy(v.data(), raw.data(), raw.size());
    core.seq().pos = pos + 1;
    return v;
  };
  int bad = 0;
  std::printf("dense plan vs indexer plan on the same state (cells attended = pos + 1):\n");
  for (size_t p = first; p <= last; ++p) {
    core.seq().snapshot(snap);
    std::vector<float> a = step_with(ed, static_cast<uint32_t>(ids[p]), static_cast<uint32_t>(p));
    core.seq().restore(snap);
    std::vector<float> b = step_with(es, static_cast<uint32_t>(ids[p]), static_cast<uint32_t>(p));
    // the production greedy step (two-stage head; the indexer plan from position 2,051 on): its token is the argmax of the same plan's logits (the head is exact)
    core.seq().restore(snap);
    const StepResult gr = core.step(static_cast<uint32_t>(ids[p]), HeadMode::Greedy);
    // continue the sequence with the dense result's state: restore + dense again
    core.seq().restore(snap);
    step_with(ed, static_cast<uint32_t>(ids[p]), static_cast<uint32_t>(p));
    size_t ia = 0, ib = 0;
    double d2 = 0, n2 = 0, dm = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i] > a[ia]) ia = i;
      if (b[i] > b[ib]) ib = i;
      d2 += double(a[i] - b[i]) * double(a[i] - b[i]);
      n2 += double(a[i]) * double(a[i]);
      dm = std::max(dm, std::fabs(double(a[i]) - double(b[i])));
    }
    double za = 0, zb = 0;
    for (size_t i = 0; i < a.size(); ++i) za += std::exp(double(a[i]) - a[ia]), zb += std::exp(double(b[i]) - b[ib]);
    double kl = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      double pa = std::exp(double(a[i]) - a[ia]) / za;
      if (pa > 1e-12) kl += pa * ((double(a[i]) - a[ia] - std::log(za)) - (double(b[i]) - b[ib] - std::log(zb)));
    }
    const bool equal_expected = p + 1 <= 2051;
    std::printf("  pos %zu (%zu cells)%s: top-1 dense %zu sparse %zu, max |dlogit| %.3g, rms-rel %.3g, KL(dense||sparse) %.3g\n", p, p + 1, equal_expected ? " [all blocks selected: must match]" : " [blocks dropped]", ia, ib, dm,
                std::sqrt(d2 / n2), kl);
    if (equal_expected && (ia != ib || kl > 1e-3)) ++bad;
    {
      const size_t want = p + 1 <= 2051 ? ia : ib;
      if (gr.token != want) {
        ++bad;
        std::printf("   FAIL: production greedy token %u, argmax of the %s plan's logits %zu\n", gr.token, p + 1 <= 2051 ? "dense" : "indexer", want);
      }
    }
  }
  std::printf("sparse-vs-dense equivalence while every block is selected (and the greedy step of every plan): %s\n", bad ? "FAIL" : "OK");
  return bad ? 1 : 0;
}

int run_edge(const std::string& model_dir_unused) {
  (void)model_dir_unused;
  gguf::File wf = gguf::File::open(env_str("RUE_MODEL"));
  tok::Tokenizer tk = tok::Tokenizer::load(wf);
  EngineOptions eo;
  eo.context = 256;
  std::unique_ptr<Engine> eng = make_gpu_engine(eo);
  const int ctx = eng->context_length();
  std::printf("engine %s, context %d\n", eng->name().c_str(), ctx);
  std::vector<int32_t> P = prompt_ids("code");
  P.resize(40);
  SamplingParams greedy;
  auto fresh_gen = [&](const std::vector<int32_t>& prompt, int n, GenerateResult* r = nullptr) {
    auto s = eng->new_session();
    s->set_prompt(prompt, false, {});
    return gen(*s, greedy, n, r);
  };

  // 1. reset and reuse
  {
    auto s = eng->new_session();
    s->set_prompt(P, true, {});
    std::vector<int32_t> a = gen(*s, greedy, 24);
    // the prompt is cut mid-sentence: how long the model continues is its own business (a different but equivalent evaluation of
    // the model may end the turn early); what is tested is that a reset session reproduces the same tokens
    CHECK(!a.empty() && a.size() <= 24, "got %zu", a.size());
    s->reset();
    CHECK(s->n_tokens() == 0, "n_tokens after reset %d", s->n_tokens());
    s->set_prompt(P, true, {});
    CHECK(s->stats().cached_tokens == 0, "cached after reset %d", s->stats().cached_tokens);
    std::vector<int32_t> b = gen(*s, greedy, 24);
    CHECK(a == b, "reset + reuse changed the output");
    std::printf("1. reset/reuse: %s\n", a == b ? "same tokens" : "DIFFERENT");
  }
  // 2. prefix reuse: live path (the new prompt extends everything the session holds) and the same prompt again
  {
    auto s = eng->new_session();
    s->set_prompt(P, true, {});
    GenerateResult ra;
    std::vector<int32_t> a = gen(*s, greedy, 20, &ra);
    std::vector<int32_t> P2 = P;
    P2.insert(P2.end(), a.begin(), a.end());
    // a generation that ended on a stop token: with look-ahead the device has read the stop token already (the session's live prefix is content + stop, which is what the
    // next chat turn renders), so the follow-up prompt carries it, as a rendered conversation would
    if (ra.reason == StopReason::StopToken) P2.push_back(ra.stop_token);
    P2.push_back(tk.encode(" and then", false)[0]);
    s->set_prompt(P2, true, {});
    const int cached = s->stats().cached_tokens;
    std::vector<int32_t> b = gen(*s, greedy, 20);
    std::vector<int32_t> c = fresh_gen(P2, 20);
    CHECK(cached >= static_cast<int>(P2.size()) - 2, "live prefix reuse: cached %d of %zu", cached, P2.size());
    CHECK(b == c, "live-prefix continuation differs from a fresh session");
    std::printf("2. live prefix reuse: cached %d of %zu, continuation %s a fresh session\n", cached, P2.size(), b == c ? "==" : "!=");
    // the same prompt again (nothing new)
    s->set_prompt(P2, true, {});
    std::vector<int32_t> b2 = gen(*s, greedy, 20);
    CHECK(b2 == c, "same prompt twice: differs");
    std::printf("   same prompt again: cached %d, output %s\n", s->stats().cached_tokens, b2 == c ? "equal" : "DIFFERENT");
  }
  // 3. snapshot path: the new prompt agrees with the old one for a while and then differs (the chat re-render case)
  {
    auto s = eng->new_session();
    s->set_prompt(P, true, {});
    std::vector<int32_t> a = gen(*s, greedy, 20);
    std::vector<int32_t> P2 = P;
    P2.push_back(a[0]);
    P2.push_back(a[1]);
    P2.push_back(tk.encode(" zebra", false)[0]);   // differs from what was generated
    s->set_prompt(P2, true, {});
    const int cached = s->stats().cached_tokens;
    std::vector<int32_t> b = gen(*s, greedy, 20);
    std::vector<int32_t> c = fresh_gen(P2, 20);
    CHECK(cached == static_cast<int>(P.size()) - 1, "snapshot path cached %d, expected %zu", cached, P.size() - 1);
    CHECK(b == c, "snapshot restore continuation differs from a fresh session");
    std::printf("3. snapshot restore: cached %d of %zu, continuation %s a fresh session\n", cached, P2.size(), b == c ? "==" : "!=");
    // a prompt that shares nothing with the content
    std::vector<int32_t> P3 = prompt_ids("think");
    P3.resize(33);
    s->set_prompt(P3, true, {});
    CHECK(s->stats().cached_tokens == 0, "unrelated prompt cached %d", s->stats().cached_tokens);
    std::vector<int32_t> d = gen(*s, greedy, 16), e = fresh_gen(P3, 16);
    CHECK(d == e, "unrelated prompt after a long session differs from a fresh one");
    std::printf("   unrelated prompt: cached %d, output %s\n", s->stats().cached_tokens, d == e ? "equal to fresh" : "DIFFERENT");
  }
  // 4. stop token: a prompt that ends the assistant turn quickly; the stop token is not delivered and is reported
  {
    std::string chat = "<|im_start|>user\nReply with exactly one word: OK<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<int32_t> ids = tk.encode(chat, true);
    auto s = eng->new_session();
    s->set_prompt(ids, true, {});
    GenerateResult r;
    std::vector<int32_t> a = gen(*s, greedy, 40, &r);
    std::printf("4. stop token: %zu tokens \"%s\", reason %d (1 = StopToken), stop token %d\n", a.size(), tk.decode(a).c_str(), static_cast<int>(r.reason), r.stop_token);
    CHECK(r.reason == StopReason::StopToken, "reason %d", static_cast<int>(r.reason));
    CHECK(r.stop_token >= 0 && eng->is_stop_token(r.stop_token), "stop token %d", r.stop_token);
    CHECK(std::find(a.begin(), a.end(), r.stop_token) == a.end(), "the stop token was delivered");
    CHECK(r.n_tokens == static_cast<int>(a.size()), "n_tokens %d vs delivered %zu", r.n_tokens, a.size());
    // after a stop the session keeps working: the next user turn with prefix reuse
    std::vector<int32_t> next = ids;
    next.insert(next.end(), a.begin(), a.end());
    std::vector<int32_t> tail = tk.encode("<|im_end|>\n<|im_start|>user\nNow say YES.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", true);
    next.insert(next.end(), tail.begin(), tail.end());
    s->set_prompt(next, true, {});
    std::vector<int32_t> b = gen(*s, greedy, 20);
    std::vector<int32_t> c = fresh_gen(next, 20);
    std::printf("   second turn: cached %d of %zu, \"%s\", %s a fresh session\n", s->stats().cached_tokens, next.size(), tk.decode(b).c_str(), b == c ? "==" : "!=");
    CHECK(b == c, "second turn differs from a fresh session");
  }
  // 5. cancel: the callback returns false after 5 tokens; generation continues from the same session afterwards
  {
    auto s = eng->new_session();
    s->set_prompt(P, true, {});
    std::vector<int32_t> a;
    GenerateResult r = s->generate(greedy, 50, [&](std::span<const int32_t> t) {
      a.insert(a.end(), t.begin(), t.end());
      return a.size() < 5;
    });
    CHECK(r.reason == StopReason::Cancelled && a.size() == 5 && r.n_tokens == 5, "cancel: reason %d, %zu tokens", static_cast<int>(r.reason), a.size());
    std::vector<int32_t> more = gen(*s, greedy, 10);
    std::vector<int32_t> all = a;
    all.insert(all.end(), more.begin(), more.end());
    std::vector<int32_t> ref = fresh_gen(P, 15);
    CHECK(all == ref, "cancel + continue differs from a single run");
    std::printf("5. cancel after 5 + continue 10 == one run of 15: %s\n", all == ref ? "yes" : "NO");
    // prompt reading cancelled: the session holds a valid shorter prefix, the next set_prompt continues from it
    auto s2 = eng->new_session();
    bool ok = s2->set_prompt(P, true, [&](int done, int) { return done < 20; });
    CHECK(!ok, "set_prompt cancel returned true");
    const int held = s2->n_tokens();
    bool threw = false;
    try {
      gen(*s2, greedy, 1);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw, "generate after a cancelled prompt did not refuse");
    s2->set_prompt(P, true, {});
    std::vector<int32_t> b = gen(*s2, greedy, 15);
    std::printf("   prompt-read cancel: held %d tokens, generate %s, resumed with cached %d, output %s\n", held, threw ? "refused" : "ran", s2->stats().cached_tokens, b == ref ? "== fresh" : "DIFFERENT");
    CHECK(b == ref, "resumed prompt differs");
  }
  // 6. context nearly full
  {
    std::vector<int32_t> big = prompt_ids("think");
    while (static_cast<int>(big.size()) < ctx) big.insert(big.end(), big.begin(), big.begin() + std::min<size_t>(big.size(), ctx - big.size()));
    big.resize(ctx - 1);
    auto s = eng->new_session();
    s->set_prompt(big, true, {});
    GenerateResult r;
    std::vector<int32_t> a = gen(*s, greedy, 50, &r);
    std::printf("6. prompt of %d of %d tokens: generated %zu, reason %d (3 = ContextFull), n_tokens %d\n", ctx - 1, ctx, a.size(), static_cast<int>(r.reason), s->n_tokens());
    CHECK(r.reason == StopReason::ContextFull || r.reason == StopReason::StopToken, "reason %d", static_cast<int>(r.reason));
    CHECK(s->n_tokens() <= ctx, "n_tokens %d", s->n_tokens());
    // a 30-token margin: fills the window during generation
    std::vector<int32_t> mid(big.begin(), big.begin() + (ctx - 30));
    auto s2 = eng->new_session();
    s2->set_prompt(mid, true, {});
    std::vector<int32_t> b = gen(*s2, greedy, 100, &r);
    std::printf("   prompt %d: generated %zu, reason %d, n_tokens %d\n", ctx - 30, b.size(), static_cast<int>(r.reason), s2->n_tokens());
    CHECK(r.reason == StopReason::ContextFull || r.reason == StopReason::StopToken, "reason %d", static_cast<int>(r.reason));
    CHECK(s2->n_tokens() <= ctx, "n_tokens %d", s2->n_tokens());
    // too long
    big.push_back(1);
    bool threw = false;
    try {
      s->set_prompt(big, true, {});
    } catch (const std::exception& e) {
      threw = true;
      std::printf("   prompt of %d tokens: refused (%s)\n", ctx, e.what());
    }
    CHECK(threw, "a prompt of the full context length was accepted");
    // the engine still works afterwards
    std::vector<int32_t> a2 = fresh_gen(P, 8), a3 = fresh_gen(P, 8);
    CHECK(a2 == a3, "engine broken after ContextFull");
    // empty prompt and a one-token prompt
    threw = false;
    try {
      s->set_prompt({}, true, {});
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw, "empty prompt accepted");
    std::vector<int32_t> one = {P[0]};
    std::vector<int32_t> o = fresh_gen(one, 8);
    CHECK(o.size() == 8, "one-token prompt generated %zu", o.size());
    std::printf("   empty prompt refused: %s, one-token prompt: %zu tokens\n", threw ? "yes" : "NO", o.size());
  }
  // 7. sampling: the same seed gives the same tokens; another seed another text; top_k above 20
  {
    SamplingParams sp;
    sp.temperature = 0.8f;
    sp.top_p = 0.95f;
    sp.top_k = 40;
    sp.seed = 7;
    auto run_s = [&](uint64_t seed) {
      sp.seed = seed;
      auto s = eng->new_session();
      s->set_prompt(P, true, {});
      return gen(*s, sp, 30);
    };
    std::vector<int32_t> a = run_s(7), b = run_s(7), c = run_s(8);
    CHECK(a == b, "same seed, different tokens");
    CHECK(a != c, "different seeds, same tokens");
    std::printf("7. sampling: seed 7 twice %s, seed 8 %s\n", a == b ? "identical" : "DIFFERENT", a != c ? "differs" : "SAME");
  }
  // 8. a session that lost the device to another one
  {
    auto s1 = eng->new_session();
    auto s2 = eng->new_session();
    s1->set_prompt(P, true, {});
    std::vector<int32_t> P5 = prompt_ids("think");
    P5.resize(30);
    s2->set_prompt(P5, true, {});
    bool threw = false;
    try {
      gen(*s1, greedy, 5);
    } catch (const std::exception& e) {
      threw = true;
      std::printf("8. generate on a session that lost the device: refused (%s)\n", e.what());
    }
    if (!threw) std::printf("8. generate on a session that lost the device ran\n");
    s1->set_prompt(P, true, {});
    std::vector<int32_t> a = gen(*s1, greedy, 10), b = fresh_gen(P, 10);
    CHECK(a == b, "re-set_prompt after losing the device differs");
    std::printf("   set_prompt again: cached %d, output %s\n", s1->stats().cached_tokens, a == b ? "== fresh" : "DIFFERENT");
  }
  std::printf("edge cases: %d checks, %d failed\n", n_checks, n_fail);
  return n_fail ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (env_str("RUE_MODEL").empty() || env_str("RUE_NGRAM").empty() || env_str("RUE_ORACLE").empty()) {
      std::printf("SKIP: RUE_MODEL / RUE_NGRAM / RUE_ORACLE are not set\n");
      return 77;
    }
    std::string mode = "stab", which = "code";
    int ntok = 3000;
    uint32_t kv = 4096;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("%s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--mode") mode = val();
      else if (a == "--tokens") ntok = std::atoi(val().c_str());
      else if (a == "--prompt") which = val();
      else if (a == "--kv") kv = static_cast<uint32_t>(std::atoi(val().c_str()));
      else fail("usage: rue-gpuqa --mode stab|det|edge|text [--tokens N] [--prompt code|think] [--kv CELLS]");
    }
    if (mode == "edge") return run_edge("");
    if (mode == "ctxcheck") {   // regression check of the context limits: every refusal must come before the card is touched
      // every cache format: at most 131,072 cells. The cache format "auto" is f16 (RUE_KV overrides it).
      auto refused = [](const char* what, auto&& f) {
        bool threw = false;
        try {
          f();
        } catch (const std::exception& e) {
          threw = true;
          std::printf("%s: refused (%s)\n", what, e.what());
        }
        if (!threw) std::printf("%s: ACCEPTED\n", what);
        return threw;
      };
      bool ok = true;
      ok &= refused("GpuCore 131076 with the f16 cache", [] { GpuCoreOptions o; o.kv_cells = 131076; o.kv = "f16"; GpuCore c(o); });
      ok &= refused("GpuCore 131076 with the 8-bit cache", [] { GpuCoreOptions o; o.kv_cells = 131076; o.kv = "q8"; GpuCore c(o); });
      ok &= refused("GpuCore 1000000 with auto", [] { GpuCoreOptions o; o.kv_cells = 1000000; GpuCore c(o); });
      ok &= refused("Engine 131080 with the f16 cache", [] { EngineOptions eo; eo.context = 131080; eo.kv = "f16"; std::unique_ptr<Engine> eng = make_gpu_engine(eo); });
      ok &= refused("Engine 131073 with the 8-bit cache", [] { EngineOptions eo; eo.context = 131073; eo.kv = "q8"; std::unique_ptr<Engine> eng = make_gpu_engine(eo); });
      ok &= refused("kv format 'f32'", [] { parse_kv_format("f32"); });
      ok &= refused("kv format 'q4'", [] { parse_kv_format("q4"); });
      // the choices that must be accepted (decided without the card)
      const bool env_set = !env_str("RUE_KV").empty();
      auto check = [&](const char* what, bool cond) { std::printf("%s: %s\n", what, cond ? "ok" : "WRONG"); ok &= cond; };
      check("f16 cache is not compressed, not rotated", !parse_kv_format("f16").compressed() && !parse_kv_format("f16").rot);
      check("q8 is rotated, q8-norot is not", parse_kv_format("q8").rot && !parse_kv_format("q8-norot").rot);
      if (!env_set) check("auto is f16", !parse_kv_format("auto").compressed());
      try { kv_check_cells(65536); kv_check_cells(131072); kv_check_cells(4); std::printf("kv_check_cells accepts 65536, 131072 and 4: ok\n"); }
      catch (const std::exception& e) { std::printf("kv_check_cells refused an allowed size: %s\n", e.what()); ok = false; }
      std::printf("ctx check: %s\n", ok ? "all limits as specified" : "FAILED");
      return ok ? 0 : 1;
    }
    if (mode == "sess") return run_sess(which, ntok);
    GpuCoreOptions go;
    go.kv_cells = kv;
    GpuCore core(go);
    tok::Tokenizer tk = tok::Tokenizer::load(core.weights_file());
    std::vector<int32_t> prompt = prompt_ids(which);
    std::printf("prompt \"%s\": %zu tokens\n", which.c_str(), prompt.size());
    if (mode == "sparseeq") return run_sparse_eq(core);
    if (mode == "text") {
      GenRun g = run_gen(core, prompt, ntok, false);
      std::printf("--- %zu generated tokens (greedy, production path) ---\n%s\n--- end ---\n", g.tok.size(), tk.decode(g.tok).c_str());
      return 0;
    }
    if (mode == "det") {
      GenRun a = run_gen(core, prompt, ntok, true), b = run_gen(core, prompt, ntok, true);
      GenRun c = run_gen(core, prompt, ntok, false), d = run_gen(core, prompt, ntok, false);
      std::printf("det logits-mode  run1 tokens %016llx logits %016llx | run2 tokens %016llx logits %016llx -> %s\n", (unsigned long long)a.tok_hash, (unsigned long long)a.logit_hash,
                  (unsigned long long)b.tok_hash, (unsigned long long)b.logit_hash, (a.tok_hash == b.tok_hash && a.logit_hash == b.logit_hash) ? "IDENTICAL" : "DIFFERENT");
      std::printf("det greedy-mode  run1 tokens %016llx top-1 logits %016llx | run2 tokens %016llx logits %016llx -> %s\n", (unsigned long long)c.tok_hash, (unsigned long long)c.logit_hash,
                  (unsigned long long)d.tok_hash, (unsigned long long)d.logit_hash, (c.tok_hash == d.tok_hash && c.logit_hash == d.logit_hash) ? "IDENTICAL" : "DIFFERENT");
      std::printf("production greedy tokens vs full-logits-head tokens: %s\n", c.tok == a.tok ? "IDENTICAL" : "DIFFERENT");
      return (a.tok_hash == b.tok_hash && a.logit_hash == b.logit_hash && c.tok_hash == d.tok_hash && c.logit_hash == d.logit_hash) ? 0 : 1;
    }
    if (mode == "stab") {
      GenRun p = run_gen(core, prompt, ntok, false);
      std::printf("production greedy path: %zu tokens in %.2f s (%.1f tok/s), non-finite logits %ld, tokens hash %016llx\n", p.tok.size(), p.secs, p.tok.size() / p.secs, p.nonfinite,
                  (unsigned long long)p.tok_hash);
      {
        double a = 0, b = 0;
        long na = 0, nb = 0;
        for (size_t i = 0; i < p.step_us.size(); ++i) {
          if (prompt.size() - 1 + i < 2051) a += p.step_us[i], ++na; else b += p.step_us[i], ++nb;
        }
        std::printf("production step time: positions < 2051 (dense plan) %.1f us mean over %ld steps = %.1f tok/s; positions >= 2051 (indexer plan) %.1f us over %ld steps = %.1f tok/s\n", na ? a / na : 0, na,
                    na ? 1e6 * na / a : 0, nb ? b / nb : 0, nb, nb ? 1e6 * nb / b : 0);
      }
      GenRun q = run_gen(core, prompt, ntok, true);
      std::printf("full head + logits read-back: %zu tokens in %.2f s, non-finite logits %ld\n", q.tok.size(), q.secs, q.nonfinite);
      size_t first_diff = 0;
      while (first_diff < p.tok.size() && first_diff < q.tok.size() && p.tok[first_diff] == q.tok[first_diff]) ++first_diff;
      std::printf("token streams: production vs exact head: %s (first difference at %zu of %zu)\n", first_diff == p.tok.size() ? "IDENTICAL" : "differ", first_diff, p.tok.size());
      const size_t n = q.tok.size(), w = std::min<size_t>(500, n / 4);
      std::printf("mean top-1 probability: first %zu tokens %.4f | middle %.4f | last %zu tokens %.4f\n", w, mean(q.top1p, 0, w), mean(q.top1p, n / 2 - w / 2, n / 2 + w / 2), w, mean(q.top1p, n - w, n));
      std::vector<double> tl(q.top1logit.begin(), q.top1logit.end());
      std::printf("mean top-1 logit:       first %zu tokens %.3f | last %zu tokens %.3f\n", w, mean(tl, 0, w), w, mean(tl, n - w, n));
      std::printf("distinct 4-gram ratio:  first 500 %.3f | last 500 %.3f ; distinct 8-gram: first 500 %.3f | last 500 %.3f\n", distinct_ratio(q.tok, 0, 500, 4), distinct_ratio(q.tok, n - 500, n, 4),
                  distinct_ratio(q.tok, 0, 500, 8), distinct_ratio(q.tok, n - 500, n, 8));
      std::printf("tail loop (period <= 200 repeated 6 times at the end): %d\n", tail_loop(q.tok, 6));
      const long cross = long(2051) - long(prompt.size());
      std::printf("the sequence crosses cached cell 2,051 at generated token %ld (indexer plan after it)\n", cross);
      std::printf("--- tokens 0..200 ---\n%s\n--- tokens %zu..%zu ---\n%s\n--- last 150 tokens ---\n%s\n--- end ---\n", show(tk, q.tok, 0, 200).c_str(), size_t(std::max(0L, cross - 50)),
                  size_t(std::max(0L, cross + 100)), show(tk, q.tok, size_t(std::max(0L, cross - 50)), size_t(std::max(0L, cross + 100))).c_str(), show(tk, q.tok, n - 150, n).c_str());
      return (p.nonfinite || q.nonfinite) ? 1 : 0;
    }
    fail("unknown mode %s", mode.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-gpuqa: %s\n", e.what());
    return 1;
  }
}
