// rue-dflash2-accept: the draft-verify loop on a capture file (greedy target = the CPU reference that wrote it).
//   rue-dflash2-accept --capture F.d2cap --drafter DRAFTER.gguf --tap A|B --regime NAME --out TRACE.jsonl [--threads T]
//                      [--stride S] [--max-anchors N]
// For every anchor position P (the last committed token, not yet in the context; P = n_prompt-1, n_prompt, ...) it forecasts the 7
// proposals from the committed rows 0..P-1, compares them with the target's greedy tokens P+1..P+7 (what a verification window
// accepts: the longest matching prefix) and writes one trace line per anchor. The rounds of any policy are then a walk over those
// lines (anchor P -> P + accepted + 1); the rounds of "no cutoff" and of several confidence cutoffs are replayed here and printed.
// A forecast depends only on the committed rows, so the table is exact for every policy (given an exact verification).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "draft/dflash2.hpp"
#include "draft/dflash2_trace.hpp"

using namespace rue;
using namespace rue::draft;

namespace {

constexpr int kProps = 7;
const double kBinEdge[9] = {0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001};
int conf_bin(double c) {
  for (int b = 0; b < 8; ++b)
    if (c < kBinEdge[b + 1]) return b;
  return 7;
}

struct Anchor {
  int64_t pos;
  int anchor;
  int prop[kProps + 1], top1[kProps + 1], truth[kProps + 1];
  float conf[kProps + 1];
  int32_t cand[kProps + 1][kMaxTopK];
  int match;   // longest matching prefix of the 7 proposals
};

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string cap_path, drafter, tap = "A", regime = "x", out;
    int threads = 16, stride = 1, max_anchors = 1 << 30;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--capture") cap_path = need();
      else if (a == "--drafter") drafter = need();
      else if (a == "--tap") tap = need();
      else if (a == "--regime") regime = need();
      else if (a == "--out") out = need();
      else if (a == "--threads") threads = std::atoi(need().c_str());
      else if (a == "--stride") stride = std::atoi(need().c_str());
      else if (a == "--max-anchors") max_anchors = std::atoi(need().c_str());
      else fail("unknown option %s", a.c_str());
    }
    if (cap_path.empty() || drafter.empty() || out.empty()) fail("usage: rue-dflash2-accept --capture F --drafter G --tap A|B --regime NAME --out F.jsonl");
    const Capture cap = read_capture(cap_path);
    const bool use_a = tap == "A";
    if (use_a ? !cap.has_a : !cap.has_b) fail("the capture has no tap %s", tap.c_str());
    const std::string model = env_str("RUE_MODEL");
    if (model.empty()) fail("RUE_MODEL not set");
    auto w = Dflash2Weights::load(drafter, model);
    Dflash2Options opt;
    opt.threads = threads;
    Dflash2 d(*w, opt);
    Dflash2State st = d.new_state();
    const int T = kTapLayers * kTapDim;
    const int64_t n_tok = static_cast<int64_t>(cap.tokens.size());
    const int64_t p0 = static_cast<int64_t>(cap.n_prompt) - 1;
    const int64_t p_last = n_tok - 1 - kProps;   // the last anchor whose 7 truth tokens exist
    const float* taps = use_a ? cap.tap_a.data() : cap.tap_b.data();
    if (p_last < p0) fail("capture too short");

    const double t0 = now_s();
    // the prompt rows 0 .. p0-1
    for (int64_t r = 0; r < p0; r += 64) d.inject(st, taps + static_cast<size_t>(r) * T, static_cast<int>(std::min<int64_t>(64, p0 - r)), r);
    std::vector<Anchor> rows;
    for (int64_t P = p0; P <= p_last; ++P) {
      if (((P - p0) % stride) == 0 && static_cast<int>(rows.size()) < max_anchors) {
        Forecast f = d.forecast(st, cap.tokens[P], P);
        Anchor a{};
        a.pos = P;
        a.anchor = cap.tokens[P];
        a.match = 0;
        bool prefix = true;
        for (int j = 1; j <= kProps; ++j) {
          a.prop[j] = f.token[j];
          a.top1[j] = f.cand[j][0];
          a.truth[j] = cap.tokens[P + j];
          a.conf[j] = f.conf[j];
          for (int b = 0; b < kMaxTopK; ++b) a.cand[j][b] = f.cand[j][b];
          if (prefix && a.prop[j] == a.truth[j]) ++a.match; else prefix = false;
        }
        rows.push_back(a);
        if (rows.size() % 25 == 0) std::fprintf(stderr, "accept[%s %s]: %zu anchors, %.1f s\n", regime.c_str(), tap.c_str(), rows.size(), now_s() - t0);
      } else if ((P - p0) % stride != 0) {
        // skipped anchors: no forecast, the stride only thins the table (rounds are then not replayable)
      }
      if (P < static_cast<int64_t>(cap.n_rows)) d.inject(st, taps + static_cast<size_t>(P) * T, 1, P);
      if (static_cast<int>(rows.size()) >= max_anchors) break;
    }

    // ---- trace file ----
    FILE* f = std::fopen(out.c_str(), "w");
    if (!f) fail("cannot write %s", out.c_str());
    std::fprintf(f, "{\"t\":\"hdr\",\"format\":\"d2trace-1\",\"regime\":\"%s\",\"tap\":\"%s\",\"drafter\":\"%s\",\"capture\":\"%s\",\"n_prompt\":%u,\"n_tok\":%lld,\"props\":%d,\"stride\":%d,\"bins\":[0,0.3,0.5,0.7,0.8,0.9,0.95,0.99,1]}\n",
                 regime.c_str(), tap.c_str(), drafter.c_str(), cap_path.c_str(), cap.n_prompt, static_cast<long long>(n_tok), kProps, stride);
    for (const auto& a : rows) {
      std::fprintf(f, "{\"t\":\"pos\",\"pos\":%lld,\"anchor\":%d,\"match\":%d,\"prop\":[", static_cast<long long>(a.pos), a.anchor, a.match);
      for (int j = 1; j <= kProps; ++j) std::fprintf(f, "%s%d", j > 1 ? "," : "", a.prop[j]);
      std::fprintf(f, "],\"conf\":[");
      for (int j = 1; j <= kProps; ++j) std::fprintf(f, "%s%.5g", j > 1 ? "," : "", a.conf[j]);
      std::fprintf(f, "],\"truth\":[");
      for (int j = 1; j <= kProps; ++j) std::fprintf(f, "%s%d", j > 1 ? "," : "", a.truth[j]);
      std::fprintf(f, "],\"top1\":[");
      for (int j = 1; j <= kProps; ++j) std::fprintf(f, "%s%d", j > 1 ? "," : "", a.top1[j]);
      std::fprintf(f, "],\"cand\":[");
      for (int j = 1; j <= kProps; ++j) {
        std::fprintf(f, "%s[", j > 1 ? "," : "");
        for (int b = 0; b < kMaxTopK; ++b) std::fprintf(f, "%s%d", b ? "," : "", a.cand[j][b]);
        std::fprintf(f, "]");
      }
      std::fprintf(f, "]}\n");
    }

    // ---- replay of rounds for several confidence cutoffs ----
    std::map<int64_t, const Anchor*> by_pos;
    for (const auto& a : rows) by_pos[a.pos] = &a;
    const double cuts[] = {0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95};
    std::printf("== %s tap %s drafter %s  (%zu anchors, prompt %u, %lld tokens, %.0f s)\n", regime.c_str(), tap.c_str(), drafter.c_str(), rows.size(),
                cap.n_prompt, static_cast<long long>(n_tok), now_s() - t0);
    std::printf("cutoff  rounds  tokens/round  proposals/round  accepted/proposed\n");
    std::vector<int> cut0_acc_by_pos(kProps + 2, 0), cut0_tested_by_pos(kProps + 2, 0);
    long bin_tested[8] = {}, bin_acc[8] = {};
    for (double cut : cuts) {
      long rounds = 0, tokens = 0, proposed = 0, accepted = 0;
      for (int64_t P = p0; by_pos.count(P);) {
        const Anchor& a = *by_pos[P];
        int k = 0;
        while (k < kProps && a.conf[k + 1] >= cut) ++k;
        const int acc = std::min(a.match, k);
        ++rounds; tokens += acc + 1; proposed += k; accepted += acc;
        if (cut == 0.0) {
          for (int j = 1; j <= kProps; ++j) {
            if (j - 1 > a.match) break;   // position j is tested iff positions 1..j-1 matched
            ++cut0_tested_by_pos[j];
            const bool ok = j <= a.match;
            if (ok) ++cut0_acc_by_pos[j];
            ++bin_tested[conf_bin(a.conf[j])];
            if (ok) ++bin_acc[conf_bin(a.conf[j])];
          }
        }
        std::fprintf(f, "{\"t\":\"round\",\"cutoff\":%g,\"round\":%ld,\"pos\":%lld,\"proposed\":%d,\"accepted\":%d,\"regime\":\"%s\"}\n", cut, rounds - 1,
                     static_cast<long long>(P), k, acc, regime.c_str());
        P += acc + 1;
      }
      std::printf("%5.2f  %6ld  %12.3f  %15.2f  %17.3f\n", cut, rounds, rounds ? static_cast<double>(tokens) / rounds : 0.0, rounds ? static_cast<double>(proposed) / rounds : 0.0,
                  proposed ? static_cast<double>(accepted) / proposed : 0.0);
      std::fprintf(f, "{\"t\":\"summary\",\"cutoff\":%g,\"rounds\":%ld,\"tokens_per_round\":%.4f,\"proposals_per_round\":%.4f,\"accepted_share\":%.4f}\n", cut, rounds,
                   rounds ? static_cast<double>(tokens) / rounds : 0.0, rounds ? static_cast<double>(proposed) / rounds : 0.0, proposed ? static_cast<double>(accepted) / proposed : 0.0);
    }
    // per-position conditional acceptance (no cutoff, rounds as walked) and over every anchor (all positions)
    std::printf("position:                 ");
    for (int j = 1; j <= kProps; ++j) std::printf("%7d", j);
    std::printf("\nconditional accept (rounds, cut 0):");
    for (int j = 1; j <= kProps; ++j) std::printf("%7.3f", cut0_tested_by_pos[j] ? static_cast<double>(cut0_acc_by_pos[j]) / cut0_tested_by_pos[j] : 0.0);
    std::printf("\n  tested:                 ");
    for (int j = 1; j <= kProps; ++j) std::printf("%7d", cut0_tested_by_pos[j]);
    long all_t[kProps + 2] = {}, all_a[kProps + 2] = {}, all_m[kProps + 2] = {};
    for (const auto& a : rows)
      for (int j = 1; j <= kProps; ++j) {
        if (j - 1 <= a.match) { ++all_t[j]; if (j <= a.match) ++all_a[j]; }
        if (a.prop[j] == a.truth[j]) ++all_m[j];
      }
    std::printf("\nconditional accept (every anchor):");
    for (int j = 1; j <= kProps; ++j) std::printf("%7.3f", all_t[j] ? static_cast<double>(all_a[j]) / all_t[j] : 0.0);
    std::printf("\nunconditional token match:       ");
    for (int j = 1; j <= kProps; ++j) std::printf("%7.3f", rows.empty() ? 0.0 : static_cast<double>(all_m[j]) / rows.size());
    std::printf("\nmean accepted prefix (every anchor): ");
    double ma = 0;
    for (const auto& a : rows) ma += a.match;
    std::printf("%.3f  -> %.3f tokens per round if every round used 7 proposals at every anchor\n", rows.empty() ? 0.0 : ma / rows.size(), rows.empty() ? 0.0 : ma / rows.size() + 1);
    std::printf("acceptance by confidence bin (rounds, cut 0; accepted / tested):\n  bin");
    for (int b = 0; b < 8; ++b) std::printf("  [%.2f,%.2f)", kBinEdge[b], std::min(1.0, kBinEdge[b + 1]));
    std::printf("\n  n  ");
    for (int b = 0; b < 8; ++b) std::printf("  %11ld", bin_tested[b]);
    std::printf("\n  p  ");
    for (int b = 0; b < 8; ++b) std::printf("  %11.3f", bin_tested[b] ? static_cast<double>(bin_acc[b]) / bin_tested[b] : 0.0);
    std::printf("\n");
    for (int b = 0; b < 8; ++b)
      std::fprintf(f, "{\"t\":\"bin\",\"bin\":%d,\"lo\":%g,\"hi\":%g,\"tested\":%ld,\"accepted\":%ld}\n", b, kBinEdge[b], std::min(1.0, kBinEdge[b + 1]), bin_tested[b], bin_acc[b]);
    std::fclose(f);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-accept: %s\n", e.what());
    return 1;
  }
}
