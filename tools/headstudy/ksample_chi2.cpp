// ksample_chi2: chi-square test of the CPU twin of the keyed truncated sampler with penalties (src/kernels/head_ksample.hpp) against the EXACT truncated and penalised distribution,
// on RECORDED logit vectors (head_fused_e2e --dump-logits).
//   ksample_chi2 --logits FILE.f32 --n 10 [--draws 1000000] [--threads 12]
// For every vector and every setting
//     S1  T 1.0  top_k 20  top_p 0.95                       (the server's default at reasoning effort)
//     S2  T 0.7  top_k 20  top_p 0.8   presence 1.5         (the non-reasoning default)
//     S3  T 1.0  top_p 0.9, no top_k                        (nucleus of the whole vocabulary)
//     S4  T 1.0  top_k 5
//     S5  T 1.0  top_k 20 top_p 0.9 repetition 1.2, frequency 0.4, presence 0.6 (all three penalties)
//     S6  T 1.0  top_k 32 top_p 0.999;  S7  T 1.5  top_p 0.99, no top_k;  S8  T 2.0  top_k 25, no top_p, all penalties   (wide survivor sets: the test has power)
// the survivor set is built from the rule (counts of a fixed pattern on the vector's best 40 tokens), the exact probabilities are p_j = exp(v_j / T) / sum over the survivors
// in double precision, `draws` draws are made with the twin (a different seed and position each) and the histogram is tested: cells = survivors with expected count >= 5, the rest
// lumped; the statistic is compared with the critical value of chi-square at p = 1e-4 (Wilson-Hilferty). Exit code 1 when any statistic exceeds its critical value.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "kernels/head_ksample.hpp"

using namespace rue::ksample;

static double crit(int df) {
  double z = 3.719, a = 2.0 / (9.0 * std::max(1, df));
  return std::max(1, df) * std::pow(1.0 - a + z * std::sqrt(a), 3.0);
}

int main(int argc, char** argv) {
  std::string path;
  int n = 10, threads = 12;
  long draws = 1000000;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto need = [&]() { if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", a.c_str()); std::exit(2); } return std::string(argv[++i]); };
    if (a == "--logits") path = need();
    else if (a == "--n") n = std::atoi(need().c_str());
    else if (a == "--draws") draws = std::atol(need().c_str());
    else if (a == "--threads") threads = std::atoi(need().c_str());
    else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
  }
  const uint32_t V = 248320;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return 2; }
  struct Setting { const char* name; float T; uint32_t K; float P, rep, freq, pres; };
  const Setting sets[] = {{"S1 T1.0 k20 p0.95", 1.0f, 20, 0.95f, 1, 0, 0}, {"S2 T0.7 k20 p0.8 pres1.5", 0.7f, 20, 0.8f, 1, 0, 1.5f}, {"S3 T1.0 p0.9 (no top-k)", 1.0f, 0, 0.9f, 1, 0, 0},
                          {"S4 T1.0 k5", 1.0f, 5, 1.0f, 1, 0, 0}, {"S5 T1.0 k20 p0.9 rep1.2 freq0.4 pres0.6", 1.0f, 20, 0.9f, 1.2f, 0.4f, 0.6f},
                          {"S6 T1.0 k32 p0.999", 1.0f, 32, 0.999f, 1, 0, 0}, {"S7 T1.5 p0.99 (no top-k)", 1.5f, 0, 0.99f, 1, 0, 0}, {"S8 T2.0 k25 p1.0 pres1.5 freq0.1 rep1.05", 2.0f, 25, 1.0f, 1.05f, 0.1f, 1.5f}};
  int bad = 0;
  std::printf("%-4s %-40s %8s %5s %9s %9s %6s %10s\n", "vec", "setting", "survivors", "", "draws", "chi2", "df", "critical");
  for (int v = 0; v < n; ++v) {
    std::vector<float> z(V);
    if (std::fread(z.data(), 4, V, f) != V) { std::fprintf(stderr, "short file at vector %d\n", v); return 2; }
    // counts: the best 40 raw tokens, every second one generated 1 + (i % 3) times
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 40, idx.end(), [&](uint32_t a, uint32_t b) { return z[a] != z[b] ? z[a] > z[b] : a < b; });
    std::vector<uint32_t> cnt(V, 0);
    for (uint32_t i = 0; i < 40; i += 2) cnt[idx[i]] = 1 + (i / 2) % 3;
    for (const Setting& st : sets) {
      Params p;
      p.inv_t = 1.0f / st.T; p.top_k = st.K; p.top_p = st.P; p.rep = st.rep; p.freq = st.freq; p.pres = st.pres;
      const uint32_t* cp = p.penalties() ? cnt.data() : nullptr;
      // the survivors by the rule
      std::vector<Entry> list;
      uint32_t keep;
      Params pk = p;
      if (st.K == 0) {
        std::vector<Entry> all(V);
        for (uint32_t i = 0; i < V; ++i) all[i] = {canon(cp ? penalise(z[i], cp[i], p) : z[i]), i};
        std::sort(all.begin(), all.end(), before);
        keep = whole_nucleus(all, st.P);
        list.assign(all.begin(), all.begin() + keep);
        pk.top_p = 1.0f;
      } else {
        list = penalised_topk(z.data(), V, cp, p, st.K);
        Pick pick = pick_from_list(list.data(), uint32_t(list.size()), p, 1, 1);
        keep = pick.n_keep;
        list.resize(keep);
        pk.top_p = 1.0f;
      }
      // exact probabilities
      std::vector<double> prob(keep);
      double sum = 0;
      for (uint32_t j = 0; j < keep; ++j) sum += (prob[j] = std::exp((double(list[j].v) - double(list[0].v)) / double(st.T)));
      for (double& x : prob) x /= sum;
      // draws
      std::vector<std::atomic<long>> hist(keep);
      for (auto& h : hist) h = 0;
      std::vector<std::thread> th;
      for (int t = 0; t < threads; ++t)
        th.emplace_back([&, t] {
          std::vector<long> local(keep, 0);
          for (long d = t; d < draws; d += threads) {
            const Pick r = pick_from_list(list.data(), keep, pk, 0x9E3779B97F4A7C15ull * uint64_t(d + 1) + uint64_t(v), uint32_t(1000 + d % 7919));
            ++local[r.idx];
          }
          for (uint32_t j = 0; j < keep; ++j) hist[j] += local[j];
        });
      for (auto& t : th) t.join();
      double chi = 0, lump_e = 0, lump_o = 0;
      int cells = 0;
      for (uint32_t j = 0; j < keep; ++j) {
        const double e = prob[j] * double(draws), o = double(hist[j].load());
        if (e >= 5.0) { chi += (o - e) * (o - e) / e; ++cells; }
        else { lump_e += e; lump_o += o; }
      }
      if (lump_e >= 5.0) { chi += (lump_o - lump_e) * (lump_o - lump_e) / lump_e; ++cells; }
      const int df = std::max(cells - 1, 0);
      const double c = df > 0 ? crit(df) : 0;
      const bool ok = df == 0 || chi <= c;
      if (!ok) ++bad;
      std::printf("%-4d %-40s %8u %5s %9ld %9.1f %6d %10.1f %s\n", v, st.name, keep, "", draws, chi, df, c, ok ? "" : "  EXCEEDS");
      std::fflush(stdout);
    }
  }
  std::printf("%s\n", bad ? "ksample_chi2: FAIL" : "ksample_chi2: every statistic is below its critical value");
  return bad ? 1 : 0;
}
