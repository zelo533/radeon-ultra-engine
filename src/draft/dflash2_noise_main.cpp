// rue-dflash2-noise: the noise floor of the drafter. Two copies of the reference see the same capture; the second one multiplies the
// fused context vector g of every injected row by (1 + eps u) (u uniform in [-1, 1), eps = --eps, default 1.5e-7: the size of the
// difference llama.cpp's inp_g_embeddings shows against ours). Any implementation that is not bit-identical to another one differs
// at this level somewhere, and BF16 / Q8_0 activation rounding turns it into larger differences downstream; this tool measures how large
// (hidden state, candidate logits, proposals), i.e. what "agrees with llama.cpp" can mean for this drafter.
//   rue-dflash2-noise --capture F.d2cap --drafter G.gguf --tap A|B [--eps 1.5e-7] [--anchors N] [--threads T]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/dflash2.hpp"
#include "draft/dflash2_trace.hpp"

using namespace rue;
using namespace rue::draft;

int main(int argc, char** argv) {
  try {
    std::string cap_path, drafter, tap = "A";
    double eps = 1.5e-7;
    int n_anchors = 40, threads = 16;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--capture") cap_path = need();
      else if (a == "--drafter") drafter = need();
      else if (a == "--tap") tap = need();
      else if (a == "--eps") eps = std::atof(need().c_str());
      else if (a == "--anchors") n_anchors = std::atoi(need().c_str());
      else if (a == "--threads") threads = std::atoi(need().c_str());
      else fail("unknown option %s", a.c_str());
    }
    const Capture cap = read_capture(cap_path);
    const float* taps = tap == "A" ? cap.tap_a.data() : cap.tap_b.data();
    auto w = Dflash2Weights::load(drafter, env_str("RUE_MODEL"));
    Dflash2Options o1, o2;
    o1.threads = o2.threads = threads;
    o2.noise_g = static_cast<float>(eps);
    Dflash2 d1(*w, o1), d2(*w, o2);
    auto s1 = d1.new_state(), s2 = d2.new_state();
    const int T = kTapLayers * kTapDim;
    const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1;
    d1.inject(s1, taps, static_cast<int>(p0), 0);
    d2.inject(s2, taps, static_cast<int>(p0), 0);
    long rows = 0, prop_miss = 0, set_miss = 0, n_vals = 0;
    double hn_num = 0, hn_den = 0, lg_sum = 0, lg_max = 0, lg_rel_max = 0;
    for (int k = 0; k < n_anchors; ++k) {
      const int64_t P = p0 + k * 5;
      while (s1.n_pos < P) { d1.inject(s1, taps + static_cast<size_t>(s1.n_pos) * T, 1, s1.n_pos); d2.inject(s2, taps + static_cast<size_t>(s2.n_pos) * T, 1, s2.n_pos); }
      ForecastDebug g1, g2;
      const Forecast f1 = d1.forecast(s1, cap.tokens[P], P, &g1), f2 = d2.forecast(s2, cap.tokens[P], P, &g2);
      for (size_t i = 0; i < g1.hn.size(); ++i) { const double dd = g1.hn[i] - g2.hn[i]; hn_num += dd * dd; hn_den += static_cast<double>(g1.hn[i]) * g1.hn[i]; }
      for (int r = 1; r < 8; ++r) {
        ++rows;
        prop_miss += f1.token[r] != f2.token[r];
        std::set<int> a(f1.cand[r], f1.cand[r] + 16), b(f2.cand[r], f2.cand[r] + 16);
        set_miss += a != b;
        double mx = 0;
        for (int j = 0; j < 16; ++j) mx = std::max(mx, std::fabs(static_cast<double>(f1.logit[r][j])));
        for (int j = 0; j < 16; ++j)
          for (int m = 0; m < 16; ++m)
            if (f1.cand[r][j] == f2.cand[r][m]) {
              const double dd = std::fabs(static_cast<double>(f1.logit[r][j]) - f2.logit[r][m]);
              lg_sum += dd; lg_max = std::max(lg_max, dd); lg_rel_max = std::max(lg_rel_max, dd / std::max(1.0, mx)); ++n_vals;
            }
      }
    }
    std::printf("noise floor (eps %.2g on g, tap %s, %d anchors, %ld rows): hn rms-rel %.3g; proposals different %ld (%.1f%%); candidate sets different %ld (%.1f%%); "
                "candidate logits mean |diff| %.3g, max %.3g, max/max(1,|logit|max) %.3g\n",
                eps, tap.c_str(), n_anchors, rows, std::sqrt(hn_num / hn_den), prop_miss, 100.0 * prop_miss / rows, set_miss, 100.0 * set_miss / rows, lg_sum / n_vals, lg_max, lg_rel_max);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-noise: %s\n", e.what());
    return 1;
  }
}
