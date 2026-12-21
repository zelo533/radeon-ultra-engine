// Unit test of the CPU sampler (no model): the rule of serve_sampler.hpp.
#include <cmath>
#include <cstdio>
#include <map>
#include <vector>

#include "engine/serve_sampler.hpp"

using namespace rue::engine;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
  const int V = 64;
  std::vector<float> base(V);
  for (int i = 0; i < V; ++i) base[i] = std::sin(i * 0.7f) * 3.0f;
  int amax = 0;
  for (int i = 1; i < V; ++i) if (base[i] > base[amax]) amax = i;

  { // greedy: argmax, lowest id on ties, ignores everything else
    SamplingParams p; p.temperature = 0; p.presence_penalty = 100; p.top_k = 3;
    Sampler s(p);
    auto z = base; z[5] = z[amax];  // tie with the maximum: lowest id wins
    CHECK(s.sample(z.data(), V) == std::min(5, amax));
  }
  { // top_k = 1 is argmax whatever the temperature
    SamplingParams p; p.temperature = 5.0f; p.top_k = 1; p.seed = 9;
    Sampler s(p);
    for (int i = 0; i < 20; ++i) { auto z = base; CHECK(s.sample(z.data(), V) == amax); }
  }
  { // same seed, same tokens; another seed differs somewhere
    auto run = [&](uint64_t seed) {
      SamplingParams p; p.temperature = 1.0f; p.seed = seed;
      Sampler s(p);
      std::vector<int> out;
      for (int i = 0; i < 50; ++i) { auto z = base; int t = s.sample(z.data(), V); s.accept(t); out.push_back(t); }
      return out;
    };
    CHECK(run(1) == run(1));
    CHECK(run(1) != run(2));
  }
  { // top_p keeps the shortest prefix: with one dominant token and top_p 0.5 only it survives
    std::vector<float> z0(V, 0.0f); z0[17] = 20.0f;
    SamplingParams p; p.temperature = 2.0f; p.top_p = 0.5f; p.seed = 3;
    Sampler s(p);
    for (int i = 0; i < 20; ++i) { auto z = z0; CHECK(s.sample(z.data(), V) == 17); }
  }
  { // distribution: at temperature 1 over 2 equal logits both come up about equally
    std::vector<float> z0(V, -50.0f); z0[3] = 1.0f; z0[40] = 1.0f;
    SamplingParams p; p.temperature = 1.0f; p.seed = 11;
    Sampler s(p);
    std::map<int, int> n;
    for (int i = 0; i < 2000; ++i) { auto z = z0; ++n[s.sample(z.data(), V)]; }
    CHECK(n.size() == 2 && n[3] > 850 && n[40] > 850);
  }
  { // presence penalty pushes away from a token that was generated; repetition penalty too
    std::vector<float> z0(V, 0.0f); z0[1] = 2.0f; z0[2] = 1.5f;
    SamplingParams p; p.temperature = 0.01f; p.top_k = 0; p.presence_penalty = 1.0f; p.seed = 1;
    Sampler s(p);
    auto z = z0; CHECK(s.sample(z.data(), V) == 1);
    s.accept(1);
    z = z0; CHECK(s.sample(z.data(), V) == 2);                   // 2.0 - 1.0 < 1.5
    SamplingParams q; q.temperature = 0.01f; q.repetition_penalty = 2.0f;
    Sampler s2(q); s2.accept(1);
    z = z0; CHECK(s2.sample(z.data(), V) == 2);                  // 2.0 / 2 = 1.0 < 1.5
    SamplingParams f; f.temperature = 0.01f; f.frequency_penalty = 0.3f;
    Sampler s3(f); s3.accept(1); s3.accept(1);
    z = z0; CHECK(s3.sample(z.data(), V) == 2);                  // 2.0 - 0.6 < 1.5
  }
  { // min_p: tokens below min_p x the top probability never come out; the ones above do
    std::vector<float> z0(V, -30.0f);
    z0[3] = 0.0f; z0[7] = std::log(0.02f); z0[9] = std::log(0.004f);   // relative to the top: 1, 0.02, 0.004
    SamplingParams p; p.temperature = 1.0f; p.min_p = 0.005f; p.seed = 3;
    Sampler s(p);
    std::map<int, int> n;
    for (int i = 0; i < 4000; ++i) { auto z = z0; ++n[s.sample(z.data(), V)]; }
    CHECK(n.size() == 2 && n.count(3) && n.count(7) && !n.count(9));
    p.min_p = 0.0f;   // off: the 0.004 token appears too
    Sampler s0(p);
    std::map<int, int> n0;
    for (int i = 0; i < 4000; ++i) { auto z = z0; ++n0[s0.sample(z.data(), V)]; }
    CHECK(n0.count(9) == 1);
  }
  { // sample_draft: greedy = argmax and whether it equals the draft
    SamplingParams p; p.temperature = 0;
    Sampler s(p);
    bool acc = false;
    auto z = base;
    CHECK(s.sample_draft(z.data(), V, amax, &acc) == amax && acc);
    z = base;
    CHECK(s.sample_draft(z.data(), V, (amax + 1) % V, &acc) == amax && !acc);
  }
  { // sample_draft keeps the distribution: drafted (any draft, also a cut one) and plain sampling give the same frequencies
    for (int draft : {0, 3, 7, 9, amax}) {
      std::vector<float> z0(V, -30.0f);
      z0[3] = 0.0f; z0[7] = std::log(0.3f); z0[9] = std::log(0.05f); z0[11] = std::log(0.6f);
      SamplingParams p; p.temperature = 0.8f; p.top_p = 0.97f; p.seed = 11;
      Sampler a(p), b(p);
      const int N = 200000;
      std::map<int, double> fa, fb;
      int nacc = 0;
      for (int i = 0; i < N; ++i) {
        auto z = z0; fa[a.sample(z.data(), V)] += 1.0 / N;
        z = z0; bool acc = false; fb[b.sample_draft(z.data(), V, draft, &acc)] += 1.0 / N; nacc += acc;
      }
      for (int t = 0; t < V; ++t) CHECK(std::fabs(fa[t] - fb[t]) < 0.006);
      CHECK(std::fabs(static_cast<double>(nacc) / N - fb[draft]) < 1e-9);   // accepted exactly when the draft came out
    }
  }
  std::puts(fails ? "sampler test FAILED" : "sampler test OK");
  return fails ? 1 : 0;
}
