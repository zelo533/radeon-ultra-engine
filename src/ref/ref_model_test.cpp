// The reference on the real files ($RUE_MODEL, $RUE_NGRAM), CPU only. Exit 77 = skipped.
// Properties that must hold whatever the numbers are: determinism (bitwise), taps do not change the result, sequences do
// not share state, the two arithmetic modes agree on the next token on a short prompt, restart equals continue.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/common.hpp"
#include "ref/a32.hpp"
#include "ref/ggml_math.hpp"
#include "ref/ref.hpp"
#include "ref/state_io.hpp"

using namespace rue;
using namespace rue::ref;
namespace gm = rue::ref::gm;

static int g_bad = 0, g_checks = 0;
#define CHECK(cond)                                                          \
  do {                                                                       \
    ++g_checks;                                                              \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
      ++g_bad;                                                               \
    }                                                                        \
  } while (0)

static int argmax(const std::vector<float>& v) {
  int b = 0;
  for (size_t i = 1; i < v.size(); ++i)
    if (v[i] > v[b]) b = static_cast<int>(i);
  return b;
}

int main() {
  const std::string model = env_str("RUE_MODEL"), ngram = env_str("RUE_NGRAM");
  if (model.empty() || ngram.empty()) {
    std::printf("RUE_MODEL / RUE_NGRAM not set: skipped\n");
    return 77;
  }
  Options o;
  o.mode = Mode::Ggml;
  o.threads = static_cast<int>(env_long("RUE_REF_THREADS", 8));
  auto ref = Reference::load(model, ngram, o);
  // "Hello, my name is" (ids from docs/MODEL.md) and a second prompt
  const std::vector<int> a = {9419, 11, 821, 803, 369};
  const std::vector<int> b = {248045, 8678, 198, 24342, 286, 4879};
  std::vector<float> la(kVocab), lb(kVocab), tmp(kVocab);

  auto run = [&](const std::vector<int>& t, std::vector<float>& out, bool with_taps) {
    State st = ref->new_state();
    for (size_t i = 0; i < t.size(); ++i) {
      Taps taps;
      ref->step(st, t[i], out.data(), with_taps ? &taps : nullptr);
      if (with_taps && i == 0) {
        CHECK(taps.entries.size() > 500);
        bool has_logits = false, has_l39 = false;
        for (auto& e : taps.entries) {
          has_logits |= e.name == "logits";
          has_l39 |= e.name == "L39.res.after_ffn";
        }
        CHECK(has_logits && has_l39);
      }
    }
  };
  run(a, la, false);
  for (float v : la) CHECK(std::isfinite(v));
  // determinism: the same sequence twice gives identical bits
  run(a, tmp, false);
  CHECK(std::memcmp(la.data(), tmp.data(), la.size() * 4) == 0);
  // taps on or off do not change the numbers
  run(a, tmp, true);
  CHECK(std::memcmp(la.data(), tmp.data(), la.size() * 4) == 0);
  // thread count does not change the numbers (every output element is one fixed-order dot product)
  {
    Options o2 = o;
    o2.threads = 3;
    auto ref3 = Reference::load(model, ngram, o2);
    State st = ref3->new_state();
    for (int t : a) ref3->step(st, t, tmp.data());
    CHECK(std::memcmp(la.data(), tmp.data(), la.size() * 4) == 0);
  }
  // two sequences stepped alternately equal the same two sequences stepped separately
  run(b, lb, false);
  {
    State sa = ref->new_state(), sb = ref->new_state();
    std::vector<float> xa(kVocab), xb(kVocab);
    for (size_t i = 0; i < std::max(a.size(), b.size()); ++i) {
      if (i < a.size()) ref->step(sa, a[i], xa.data());
      if (i < b.size()) ref->step(sb, b[i], xb.data());
    }
    CHECK(std::memcmp(la.data(), xa.data(), la.size() * 4) == 0);
    CHECK(std::memcmp(lb.data(), xb.data(), lb.size() * 4) == 0);
  }
  // the logits of "Hello, my name is": the next token has a clear winner (llama.cpp's argmax is 2832 per docs/MODEL.md)
  std::printf("ggml mode: argmax after 'Hello, my name is' = %d\n", argmax(la));
  CHECK(argmax(la) == 2832);
  // Float mode (decodes every weight it touches: slow the first time): finite and the same winner
  if (env_flag("RUE_REF_TEST_FLOAT", true)) {
    ref->set_mode(Mode::Float);
    run(a, tmp, false);
    for (float v : tmp) CHECK(std::isfinite(v));
    double dmax = 0;
    for (size_t i = 0; i < la.size(); ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(la[i] - tmp[i])));
    std::printf("float mode: argmax %d, max |logit(float) - logit(ggml)| = %.3f, resident float weights %.1f GB\n", argmax(tmp), dmax,
                ref->resident_float_bytes() / 1e9);
    CHECK(argmax(tmp) == argmax(la));
    CHECK(dmax < 3.0);
  }
  // Act32 mode (what the GPU kernels compute): same winner, deterministic bit for bit, taps do not change it, thread count does not matter,
  // the `.a32` taps are exactly the act32 round trip of their source taps, the f16 query tap is the rounded query, snapshots resume exactly
  if (env_flag("RUE_REF_TEST_ACT32", true)) {
    ref->set_mode(Mode::Act32);
    std::vector<float> l1(kVocab), l2(kVocab);
    run(a, l1, false);
    for (float v : l1) CHECK(std::isfinite(v));
    run(a, l2, false);
    CHECK(std::memcmp(l1.data(), l2.data(), l1.size() * 4) == 0);
    run(a, l2, true);
    CHECK(std::memcmp(l1.data(), l2.data(), l1.size() * 4) == 0);
    double dmax = 0, dfl = 0;
    for (size_t i = 0; i < la.size(); ++i) dmax = std::max(dmax, static_cast<double>(std::fabs(la[i] - l1[i])));
    std::printf("act32 mode: argmax %d, max |logit(act32) - logit(ggml)| = %.3f, resident float weights %.1f GB\n", argmax(l1), dmax,
                ref->resident_float_bytes() / 1e9);
    CHECK(argmax(l1) == argmax(la));
    CHECK(dmax < 3.0);
    ref->set_mode(Mode::Float);
    run(a, tmp, false);
    for (size_t i = 0; i < la.size(); ++i) dfl = std::max(dfl, static_cast<double>(std::fabs(tmp[i] - l1[i])));
    std::printf("act32 mode: max |logit(act32) - logit(float)| = %.3f\n", dfl);
    CHECK(dfl < 3.0);
    ref->set_mode(Mode::Act32);
    {
      Options o3 = o;
      o3.mode = Mode::Act32;
      o3.threads = 3;
      auto r3 = Reference::load(model, ngram, o3);
      State st = r3->new_state();
      for (int t : a) r3->step(st, t, tmp.data());
      CHECK(std::memcmp(l1.data(), tmp.data(), l1.size() * 4) == 0);
    }
    // the BF16 rounding knobs (a32_rndbf) change the result a little (final mixer, PLE) and stay finite; 0 restores it exactly
    {
      ref->set_a32_rndbf(7);
      run(a, tmp, false);
      double dr = 0;
      bool fin = true;
      for (size_t i = 0; i < tmp.size(); ++i) {
        fin = fin && std::isfinite(tmp[i]);
        dr = std::max(dr, static_cast<double>(std::fabs(tmp[i] - l1[i])));
      }
      std::printf("act32 mode with a32_rndbf = 7: max |dlogit| = %.4f\n", dr);
      CHECK(fin && dr > 0.0 && dr < 1.0);
      ref->set_a32_rndbf(0);
      run(a, tmp, false);
      CHECK(std::memcmp(l1.data(), tmp.data(), l1.size() * 4) == 0);
    }
    // taps of the last position of `a`, with the heavy cache taps requested
    State st = ref->new_state();
    Taps taps("^(?!.*\\.state_(in|out)$).*");
    for (size_t i = 0; i < a.size(); ++i) {
      taps.clear();
      ref->step(st, a[i], l2.data(), i + 1 == a.size() ? &taps : nullptr);
    }
    auto find = [&](const std::string& n) -> const Taps::Entry* {
      for (auto& e : taps.entries)
        if (e.name == n) return &e;
      return nullptr;
    };
    auto fl = [&](const Taps::Entry* e) {
      std::vector<float> v(e->raw.size() / 4);
      std::memcpy(v.data(), e->raw.data(), e->raw.size());
      return v;
    };
    const char* pairs[][2] = {{"L0.hc_attn.xn.a32", "L0.hc_attn.xn"}, {"L5.hc_ffn.lo.a32", "L5.hc_ffn.lo"}, {"L9.hc_attn.x.a32", "L9.hc_attn.x"},
                              {"L2.gdn.final.a32", "L2.gdn.final"}, {"L3.attn.gated.a32", "L3.attn.gated"}, {"L11.ffn.swiglu.a32", "L11.ffn.swiglu"},
                              {"L11.ffn.sh_swiglu.a32", "L11.ffn.sh_swiglu"}, {"head.x.a32", "head.x"}};
    for (auto& pr : pairs) {
      const Taps::Entry *ea = find(pr[0]), *es = find(pr[1]);
      CHECK(ea && es);
      if (!ea || !es) continue;
      const auto src = fl(es);
      std::vector<float> want(src.size());
      a32::round_trip(src.data(), src.size(), want.data());
      CHECK(std::memcmp(want.data(), ea->raw.data(), ea->raw.size()) == 0);
    }
    {
      const Taps::Entry *eq = find("L3.attn.q"), *eh = find("L3.attn.q.f16");
      CHECK(eq && eh);
      if (eq && eh) {
        const auto q = fl(eq), qh = fl(eh);
        bool same = true;
        for (size_t i = 0; i < q.size(); ++i) same = same && qh[i] == gm::round_f16(q[i]);
        CHECK(same);
      }
    }
    // heavy cache taps: the state BEFORE the step, F16 values widened; present because the filter names them
    const Taps::Entry* ek = find("L3.attn.state_k");
    CHECK(ek && ek->shape.size() == 3 && ek->shape[2] == static_cast<int64_t>(a.size()) - 1);
    CHECK(find("L3.attn.state_raw") && find("ple.state_prev"));
    // snapshot round trip: write the state after 3 tokens, read it back, the next step equals the chained one bit for bit
    {
      State s1 = ref->new_state();
      for (size_t i = 0; i < 3; ++i) ref->step(s1, a[i], nullptr);
      char tmpl[] = "/tmp/rue_snap_XXXXXX";
      const char* dir = mkdtemp(tmpl);
      CHECK(dir != nullptr);
      if (dir) {
        save_state(s1, dir);
        State s2 = load_state(dir);
        std::vector<float> c1(kVocab), c2(kVocab);
        ref->step(s1, a[3], c1.data());
        ref->step(s2, a[3], c2.data());
        CHECK(std::memcmp(c1.data(), c2.data(), c1.size() * 4) == 0);
        const std::string cmd = std::string("rm -rf ") + dir;
        if (std::system(cmd.c_str()) != 0) std::fprintf(stderr, "could not remove %s\n", dir);
      }
    }
  }
  std::printf("ref_model_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
