// Unit test of the keyed Gumbel noise (src/kernels/head_gumbel.hpp): Philox known answers, the polynomial logarithms against the library,
// the distribution of g (mean, variance, Kolmogorov-Smirnov), and a chi-square test of Gumbel-max sampling from a softmax at three
// temperatures (1e6 draws each, seed varied). The GPU twin is checked bit for bit by the kernel parity tests (head_front, head_fb, head_final gum=1, head_exact noise=1).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "kernels/head_gumbel.hpp"

using namespace rue::gumbel;

static int g_bad = 0;
static void check(bool ok, const char* what) {
  if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_bad; }
}

int main() {
  // Philox4x32-10 known answers (Random123 kat_vectors)
  {
    uint32_t c[4] = {0, 0, 0, 0};
    philox4x32_10(c, 0, 0);
    check(c[0] == 0x6627e8d5u && c[1] == 0xe169c58du && c[2] == 0xbc57ac4cu && c[3] == 0x9b00dbd8u, "philox4x32-10 (0,0)");
    uint32_t d[4] = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    philox4x32_10(d, 0xffffffffu, 0xffffffffu);
    check(d[0] == 0x408f276du && d[1] == 0x41c83b0eu && d[2] == 0xa20bc7c6u && d[3] == 0x6d5451fdu, "philox4x32-10 (ones)");
    uint32_t e[4] = {0x243f6a88u, 0x85a308d3u, 0x13198a2eu, 0x03707344u};
    philox4x32_10(e, 0xa4093822u, 0x299f31d0u);
    check(e[0] == 0xd16cfe09u && e[1] == 0x94fdcce5u + 6u && e[2] == 0x5001e420u && e[3] == 0x24126ea1u, "philox4x32-10 (pi)");
  }
  // logarithms
  {
    double worst = 0, worst2 = 0;
    uint64_t s = 88172645463325252ull;
    for (int i = 0; i < 2000000; ++i) {
      s ^= s << 13; s ^= s >> 7; s ^= s << 17;
      uint32_t b = uint32_t(s >> 8) & 0x7FFFFFu;
      uint32_t eb = 100u + uint32_t(s % 60);
      float x = bits_f((eb << 23) | b);
      { double ref = std::log(double(x)); worst = std::max(worst, std::fabs(double(rue_log(x)) - ref) / (std::fabs(ref) + 1.0)); }
      float v = float(((s >> 20) % 8388607u) + 1u) * bits_f(0x33000000u);   // (0, 0.5)
      worst2 = std::max(worst2, std::fabs(double(rue_nlog1m(v)) - (-std::log1p(-double(v)))));
    }
    std::printf("rue_log max error %.3g (relative to |ln x| + 1), rue_nlog1m %.3g (absolute)\n", worst, worst2);
    check(worst < 1.2e-7, "rue_log accuracy");
    check(worst2 < 2.5e-7, "rue_nlog1m accuracy");
    // exact points
    check(rue_log(1.0f) == 0.0f, "rue_log(1) = 0");
  }
  // the extremes of g
  {
    float lo = 1e9f, hi = -1e9f;
    for (uint32_t k : {0u, 1u, 0x7FFFFFu, 0x800000u, 0xFFFFFEu, 0xFFFFFFu}) {
      float g = -rue_log(exp1_from_word(k << 8));
      lo = std::min(lo, g); hi = std::max(hi, g);
    }
    std::printf("g range over the extreme words: %.4f .. %.4f\n", lo, hi);
    check(lo > -3.0f && hi < 17.5f && std::isfinite(lo) && std::isfinite(hi), "g finite at the extreme words");
  }
  // distribution of g: mean, variance, KS against exp(-exp(-x))
  {
    const int n = 4000000;
    std::vector<float> g(n);
    double sum = 0, sum2 = 0;
    for (int i = 0; i < n; ++i) { g[i] = gumbel(0x0123456789ABCDEFull + (i >> 20), uint32_t(i & 0xFFFFF), uint32_t(i * 2654435761u >> 12)); sum += g[i]; sum2 += double(g[i]) * g[i]; }
    double mean = sum / n, var = sum2 / n - mean * mean;
    std::sort(g.begin(), g.end());
    double ks = 0;
    for (int i = 0; i < n; i += 997) ks = std::max(ks, std::fabs(double(i + 1) / n - std::exp(-std::exp(-double(g[i])))));
    std::printf("g: mean %.5f (0.57722), var %.5f (%.5f), KS %.2e (limit %.2e)\n", mean, var, 1.6449340668, ks, 1.95 / std::sqrt(double(n)));
    check(std::fabs(mean - 0.5772157) < 0.004, "g mean");
    check(std::fabs(var - 1.6449341) < 0.02, "g variance");
    check(ks < 1.95 / std::sqrt(double(n)), "g Kolmogorov-Smirnov");
  }
  // chi-square of Gumbel-max sampling from softmax(z / T), seed varied, three temperatures
  {
    const uint32_t V = 60;
    std::vector<float> z(V);
    for (uint32_t i = 0; i < V; ++i) z[i] = 6.0f - 0.35f * float(i) + ((i % 7) * 0.2f);
    for (float T : {0.6f, 1.0f, 1.5f}) {
      const float inv_t = 1.0f / T;
      double Z = 0;
      std::vector<double> p(V);
      double zmax = *std::max_element(z.begin(), z.end());
      for (uint32_t i = 0; i < V; ++i) { p[i] = std::exp((double(z[i]) - zmax) / T); Z += p[i]; }
      std::vector<double> cnt(V, 0.0);
      const int N = 1000000;
      for (int d = 0; d < N; ++d) cnt[sample_row(z.data(), V, inv_t, 0x9E3779B97F4A7C15ull * uint64_t(d + 1), uint32_t(d % 4096))] += 1;
      double chi = 0;
      int df = 0;
      double le = 0, lo = 0;
      for (uint32_t i = 0; i < V; ++i) {
        double e = N * p[i] / Z;
        if (e < 5.0) { le += e; lo += cnt[i]; continue; }
        chi += (cnt[i] - e) * (cnt[i] - e) / e; ++df;
      }
      if (le >= 5.0) { chi += (lo - le) * (lo - le) / le; ++df; }
      --df;
      double zq = 3.719, a = 2.0 / (9.0 * df), crit = df * std::pow(1.0 - a + zq * std::sqrt(a), 3.0);
      std::printf("T %.1f: chi-square %.1f (critical at p=1e-4: %.1f, df %d)\n", T, chi, crit, df);
      check(chi < crit, "chi-square of Gumbel-max sampling");
    }
  }
  // determinism and independence of the batch: g is a pure function of (seed, pos, id)
  check(gumbel(7, 100, 5) == gumbel(7, 100, 5), "g is a pure function");
  check(gumbel(7, 100, 5) != gumbel(7, 101, 5) && gumbel(7, 100, 5) != gumbel(8, 100, 5) && gumbel(7, 100, 5) != gumbel(7, 100, 6), "g depends on every key");
  if (g_bad) { std::fprintf(stderr, "%d checks failed\n", g_bad); return 1; }
  std::printf("head_gumbel_test: all checks passed\n");
  return 0;
}
