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
  std::puts(fails ? "sampler test FAILED" : "sampler test OK");
  return fails ? 1 : 0;
}
