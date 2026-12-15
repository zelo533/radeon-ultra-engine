// gumbel_chi2: chi-square test of the CPU twin of the keyed Gumbel-max sampler (src/kernels/head_gumbel.hpp) on RECORDED logit vectors.
//   gumbel_chi2 --logits FILE.f32 --n 10 [--draws 1000000] [--support 2048] [--full-draws 20000] [--threads 16]
// FILE holds n vectors of 248,320 float32 logits (head_fused_e2e --dump-logits: the exact logits of recorded positions).
// For every vector and every temperature T in {0.6, 1.0, 1.5}:
//   (a) RESTRICTED: the `support` largest logits form the vocabulary (Gumbel-max over any token set draws from the softmax over that set);
//       `draws` draws with a different seed each (and a different position); cells = tokens with expected count >= 5, the rest lumped;
//       the statistic is compared with the critical value of chi-square at p = 1e-4 (Wilson-Hilferty).
//   (b) FULL: the whole vocabulary of 248,320 tokens, `full-draws` draws (first 3 vectors), cells of the 60 largest probabilities + lump.
// Exit code 1 when any statistic exceeds its critical value.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "kernels/head_gumbel.hpp"

static double crit(int df) {
  double z = 3.719, a = 2.0 / (9.0 * std::max(1, df));
  return std::max(1, df) * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
}

int main(int argc, char** argv) {
  std::string path;
  int n = 10, threads = 16;
  long draws = 1000000, full_draws = 20000;
  uint32_t support = 2048;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
    if (a == "--logits") path = need();
    else if (a == "--n") n = std::atoi(need().c_str());
    else if (a == "--draws") draws = std::atol(need().c_str());
    else if (a == "--full-draws") full_draws = std::atol(need().c_str());
    else if (a == "--support") support = std::atoi(need().c_str());
    else if (a == "--threads") threads = std::atoi(need().c_str());
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  const uint32_t V = 248320;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 2; }
  int bad = 0;
  std::printf("%-4s %-5s %-10s %9s %9s %6s %10s %s\n", "vec", "T", "form", "draws", "chi2", "df", "critical", "");
  for (int v = 0; v < n; ++v) {
    std::vector<float> z(V);
    if (std::fread(z.data(), 4, V, f) != V) { std::fprintf(stderr, "short file at vector %d\n", v); return 2; }
    std::vector<uint32_t> order(V);
    for (uint32_t i = 0; i < V; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + support, order.end(), [&](uint32_t a, uint32_t b) { return z[a] != z[b] ? z[a] > z[b] : a < b; });
    for (float T : {0.6f, 1.0f, 1.5f}) {
      const float inv_t = 1.0f / T;
      for (int form = 0; form < 2; ++form) {
        if (form == 1 && v >= 3) continue;
        const bool full = form == 1;
        const uint32_t S = full ? V : support;
        const long N = full ? full_draws : draws;
        // probabilities over the token set
        std::vector<double> p(S);
        double zmax = z[order[0]], Z = 0;
        for (uint32_t k = 0; k < S; ++k) { uint32_t id = full ? k : order[k]; p[k] = std::exp((double(z[id]) - zmax) / T); Z += p[k]; }
        std::vector<std::vector<uint32_t>> counts(threads, std::vector<uint32_t>(S, 0));
        std::vector<std::thread> th;
        for (int t = 0; t < threads; ++t)
          th.emplace_back([&, t]() {
            for (long d = t; d < N; d += threads) {
              const uint64_t seed = 0xD1B54A32D192ED03ull * uint64_t(d + 1) + uint64_t(v) * 977;
              const uint32_t pos = uint32_t(d % 8192) + 1;
              float bq = -INFINITY;
              uint32_t bk = 0;
              for (uint32_t k = 0; k < S; ++k) {
                const uint32_t id = full ? k : order[k];
                const float q = rue::gumbel::perturbed(z[id], inv_t, rue::gumbel::gumbel(seed, pos, id));
                if (q > bq || (q == bq && id < (full ? bk : order[bk]))) { bq = q; bk = k; }
              }
              counts[t][bk]++;
            }
          });
        for (auto& x : th) x.join();
        std::vector<double> cnt(S, 0.0);
        for (int t = 0; t < threads; ++t) for (uint32_t k = 0; k < S; ++k) cnt[k] += counts[t][k];
        // cells: tokens (sorted by probability = by logit) with expected >= 5, the rest lumped; for the full vocabulary only the first 60 get their own cell
        double chi = 0, le = 0, lo = 0;
        int df = 0;
        const uint32_t own = full ? 60 : S;
        for (uint32_t k = 0; k < S; ++k) {
          double e = double(N) * p[k] / Z;
          if (k >= own || e < 5.0) { le += e; lo += cnt[k]; continue; }
          chi += (cnt[k] - e) * (cnt[k] - e) / e; ++df;
        }
        if (le >= 5.0) { chi += (lo - le) * (lo - le) / le; ++df; }
        --df;
        const double c = crit(df);
        std::printf("%-4d %-5.1f %-10s %9ld %9.1f %6d %10.1f %s\n", v, T, full ? "full vocab" : "top-set", N, chi, df, c, chi > c ? "FAIL" : "ok");
        if (chi > c) ++bad;
      }
    }
  }
  std::fclose(f);
  std::printf("%s\n", bad ? "FAIL: a chi-square statistic exceeds the critical value at p = 1e-4" : "OK: every statistic is below the critical value at p = 1e-4");
  return bad ? 1 : 0;
}
