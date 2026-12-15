// head_ksample_test: the CPU twin of the keyed truncated sampler with penalties (head_ksample.hpp): the rule against an independent brute-force implementation of the same words,
// on random rows with ties, penalties, top-k and top-p. The statistical test (chi-square on recorded logit rows) is tools/headstudy/ksample_chi2.cpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels/head_ksample.hpp"

using namespace rue::ksample;

static int g_bad = 0;
#define CHECK(c) do { if (!(c)) { ++g_bad; std::printf("FAIL line %d: %s\n", __LINE__, #c); } } while (0)

int main() {
  std::mt19937_64 rng(2026);
  // exp_nonpos against the library exp
  for (int i = 0; i < 100000; ++i) {
    const float x = -float(rng() % 8700) / 100.0f;
    const double want = std::exp(double(x));
    CHECK(std::fabs(double(exp_nonpos(x)) - want) <= 2e-6 * want + 1e-37);
  }
  // penalise: the words of the rule
  {
    Params p;
    p.rep = 1.3f; p.freq = 0.25f; p.pres = 0.5f;
    CHECK(penalise(2.0f, 0, p) == 2.0f);
    const float a = 2.0f / 1.3f;
    CHECK(penalise(2.0f, 3, p) == (a - (3.0f * 0.25f + 0.5f)));
    CHECK(penalise(-2.0f, 1, p) == (-2.0f * 1.3f - (0.25f + 0.5f)));
    p.rep = 1.0f;
    CHECK(penalise(1.5f, 2, p) == 1.5f - (2.0f * 0.25f + 0.5f));
  }
  const uint32_t n = 3000;
  for (int trial = 0; trial < 300; ++trial) {
    std::vector<float> z(n);
    std::vector<uint32_t> c(n, 0);
    for (uint32_t i = 0; i < n; ++i) z[i] = std::round(float(std::normal_distribution<double>(0.0, 3.0)(rng)) * 4.0f) / 4.0f;   // quantised: many ties
    for (int k = 0; k < 60; ++k) c[rng() % n] = 1 + rng() % 4;
    Params p;
    p.inv_t = 1.0f / (0.5f + float(rng() % 20) / 10.0f);
    p.top_k = trial % 5 == 0 ? 1 : (trial % 7 == 0 ? 0 : 1 + rng() % 32);
    p.top_p = trial % 3 == 0 ? 1.0f : 0.5f + float(rng() % 50) / 100.0f;
    if (trial % 2 == 0) { p.rep = 1.1f; p.freq = 0.2f; p.pres = 0.7f; }
    if (p.top_k == 0 && p.top_p < 1.0f && trial % 4 != 0) p.top_p = 1.0f;   // whole-vocabulary nucleus only in some trials (it is slow)
    const uint64_t seed = rng();
    const uint32_t pos = uint32_t(rng() % 5000);
    const Result r = keyed_token(z.data(), n, p.penalties() ? c.data() : nullptr, p, seed, pos);
    // brute force
    std::vector<Entry> all(n);
    for (uint32_t i = 0; i < n; ++i) all[i] = {canon(p.penalties() ? penalise(z[i], c[i], p) : z[i]), i};
    std::sort(all.begin(), all.end(), before);
    uint32_t K = (p.top_k == 0 || p.top_k >= n) ? n : p.top_k;
    uint32_t keep = K;
    if (p.top_p < 1.0f) {
      if (K < n) {
        float acc = 0.0f;
        std::vector<float> cum(K);
        for (uint32_t j = 0; j < K; ++j) { acc = acc + exp_nonpos(all[j].v - all[0].v); cum[j] = acc; }
        const float thr = p.top_p * cum[K - 1];
        for (uint32_t j = 0; j < K; ++j) if (cum[j] >= thr) { keep = j + 1; break; }
      } else {
        keep = whole_nucleus(all, p.top_p);
      }
    }
    float bq = -INFINITY;
    uint32_t best = 0xFFFFFFFFu;
    for (uint32_t j = 0; j < keep; ++j) {
      const float q = rue::gumbel::perturbed(all[j].v, p.inv_t, rue::gumbel::gumbel(seed, pos, all[j].id));
      if (best == 0xFFFFFFFFu || q > bq || (q == bq && all[j].id < best)) { bq = q; best = all[j].id; }
    }
    CHECK(r.token == best);
    CHECK(r.n_keep == keep || (p.top_k == 0 && p.top_p >= 1.0f));
    // the token never depends on anything but its inputs: a second call gives the same
    CHECK(keyed_token(z.data(), n, p.penalties() ? c.data() : nullptr, p, seed, pos).token == r.token);
  }
  std::printf("%s\n", g_bad ? "head_ksample_test: FAILED" : "head_ksample_test: passed");
  return g_bad ? 1 : 0;
}
