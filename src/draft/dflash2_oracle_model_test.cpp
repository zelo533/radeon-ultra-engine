// Model test: the CPU reference against llama.cpp's own DFlash2 drafting (tools/oracle/oracle_dflash2.cpp).
// Needs: RUE_MODEL (target weights: token_embd, output.weight), RUE_DRAFTER_DIR, and the oracle's output directory in
// RUE_DFLASH2_ORACLE (capture.d2cap + rounds.jsonl; made by oracle_dflash2 with the same drafter variant); RUE_DFLASH2_VARIANT = BF16
// (default) or Q8_0 selects the drafter file. Exit 77 (skipped) when one of them is missing.
// The reference is fed the very tap rows llama.cpp fed its drafter (tap B of the oracle's own capture), round by round, and is compared
// on what llama.cpp computed: proposals, candidate ids, candidate logits (result_output), selector scores, confidences.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "draft/dflash2.hpp"
#include "draft/dflash2_trace.hpp"

using namespace rue::draft;

namespace {

// numbers of the array that follows `"key":[` in a JSON line, nested arrays flattened
std::vector<double> numbers(const std::string& line, const std::string& key) {
  std::vector<double> out;
  const std::string k = "\"" + key + "\":[";
  size_t p = line.find(k);
  if (p == std::string::npos) return out;
  p += k.size() - 1;
  int depth = 0;
  for (size_t i = p; i < line.size(); ++i) {
    const char c = line[i];
    if (c == '[') ++depth;
    else if (c == ']') { if (--depth == 0) break; }
    else if (c == '-' || c == '.' || (c >= '0' && c <= '9') || c == 'n' || c == 'a') {   // number, or nan
      char* end = nullptr;
      const double v = std::strtod(line.c_str() + i, &end);
      if (end == line.c_str() + i) continue;
      out.push_back(v);
      i = static_cast<size_t>(end - line.c_str()) - 1;
    }
  }
  return out;
}
long integer(const std::string& line, const std::string& key) {
  const std::string k = "\"" + key + "\":";
  const size_t p = line.find(k);
  return p == std::string::npos ? -1 : std::strtol(line.c_str() + p + k.size(), nullptr, 10);
}

// compares a file of (name, count, floats) records written by the oracle with our debug nodes of the same names
void compare_nodes(const std::string& path, const std::map<std::string, std::vector<float>>& mine, std::map<std::string, double>* rms = nullptr) {
  std::ifstream nf(path, std::ios::binary);
  while (nf) {
    uint32_t len = 0, cnt = 0;
    nf.read(reinterpret_cast<char*>(&len), 4);
    if (!nf) break;
    std::string name(len, ' ');
    nf.read(name.data(), len);
    nf.read(reinterpret_cast<char*>(&cnt), 4);
    std::vector<float> ref(cnt);
    nf.read(reinterpret_cast<char*>(ref.data()), static_cast<std::streamsize>(cnt) * 4);
    auto it = mine.find(name);
    if (it == mine.end() || it->second.size() != cnt) continue;
    double num = 0, den = 0, mxd = 0, mxb = 0;
    for (uint32_t i = 0; i < cnt; ++i) { const double dd = it->second[i] - ref[i]; num += dd * dd; den += static_cast<double>(ref[i]) * ref[i]; mxd = std::max(mxd, std::fabs(dd)); mxb = std::max(mxb, std::fabs(static_cast<double>(ref[i]))); }
    std::printf("  node %-18s rms-rel %.3g  max|diff|/max|ref| %.3g\n", name.c_str(), std::sqrt(num / std::max(den, 1e-30)), mxd / std::max(mxb, 1e-30));
    if (rms) (*rms)[name] = std::sqrt(num / std::max(den, 1e-30));
  }
}

}  // namespace

int main() {
  const char* model = std::getenv("RUE_MODEL");
  const char* ddir = std::getenv("RUE_DRAFTER_DIR");
  const char* odir = std::getenv("RUE_DFLASH2_ORACLE");
  if (!model || !ddir || !odir) { std::printf("dflash2_oracle_model_test: RUE_MODEL / RUE_DRAFTER_DIR / RUE_DFLASH2_ORACLE not set: skipped\n"); return 77; }
  const char* var = std::getenv("RUE_DFLASH2_VARIANT");
  const std::string variant = var && *var ? var : "BF16";
  const std::string dpath = std::string(ddir) + "/Qwen4-35B-A3B-DFlash2-" + variant + ".gguf";
  try {
    const Capture cap = read_capture(std::string(odir) + "/capture.d2cap");
    if (!cap.has_b) { std::printf("capture has no tap B\n"); return 1; }
    auto w = Dflash2Weights::load(dpath, model);
    Dflash2Options opt;
    opt.threads = 16;
    if (const char* e = std::getenv("RUE_DFLASH2_BF16ACT")) opt.bf16_act = std::atoi(e) != 0;
    Dflash2 d(*w, opt);
    auto st = d.new_state();
    const int T = kTapLayers * kTapDim;
    std::ifstream in(std::string(odir) + "/rounds.jsonl");
    std::string line;
    long rounds = 0, rows = 0, prop_miss = 0, set_miss_rows = 0, cand_n = 0, score_n = 0;
    double max_logit_abs = 0, max_logit_rel = 0, max_score_abs = 0, max_conf_abs = 0, sum_logit_abs = 0;
    int64_t injected = 0;
    bool early_fail = false;
    while (std::getline(in, line)) {
      const long P = integer(line, "pos"), anchor = integer(line, "anchor");
      if (P < 0) continue;
      while (injected < P) {
        const bool first = rounds == 0 && injected == 0 && P <= 512;   // one call, like the oracle's: its injected K/V are compared
        const int n = static_cast<int>(std::min<int64_t>(first ? 512 : 64, P - injected));
        ForecastDebug idbg;
        d.inject(st, cap.tap_b.data() + static_cast<size_t>(injected) * T, n, injected, first ? &idbg : nullptr);
        if (first) {
          std::map<std::string, double> rms;
          compare_nodes(std::string(odir) + "/layers/inject_nodes.bin", idbg.nodes0, &rms);
          if (rms.count("inp_g_embeddings") && rms["inp_g_embeddings"] > 1e-6) { std::printf("  FAIL inp_g_embeddings rms-rel %.3g > 1e-6\n", rms["inp_g_embeddings"]); early_fail = true; }
        }
        injected += n;
      }
      ForecastDebug dbg;
      const Forecast f = d.forecast(st, static_cast<int>(anchor), P, &dbg);
      if (rounds == 0) {
        std::map<std::string, double> rms;
        compare_nodes(std::string(odir) + "/layers/nodes_r0.bin", dbg.nodes0, &rms);
        // everything before the first BF16 activation rounding of the block rows must agree at float level
        for (const char* nm : {"Kcur-0", "Qcur-0", "Vcur-0", "attn_conv_in-0"})
          if (rms.count(nm) && rms[nm] > 1e-6) { std::printf("  FAIL node %s rms-rel %.3g > 1e-6\n", nm, rms[nm]); early_fail = true; }
      }
      {   // hidden states of the first rounds (the oracle dumps hn then the l_out of the 5 layers: layers/rN.f32)
        std::ifstream lf(std::string(odir) + "/layers/r" + std::to_string(rounds) + ".f32", std::ios::binary);
        if (lf) {
          const size_t n = 8 * 2048;
          std::vector<float> hn(n), lo(5 * n);
          lf.read(reinterpret_cast<char*>(hn.data()), n * 4);
          lf.read(reinterpret_cast<char*>(lo.data()), 5 * n * 4);
          auto cmp = [&](const char* what, const float* a, const float* b, size_t cnt, size_t row_len) {
            double num = 0, den = 0, mxd = 0, mxb = 0;
            for (size_t i = 0; i < cnt; ++i) { const double dd = a[i] - b[i]; num += dd * dd; den += static_cast<double>(b[i]) * b[i]; mxd = std::max(mxd, std::fabs(dd)); mxb = std::max(mxb, std::fabs(static_cast<double>(b[i]))); }
            (void)row_len;
            std::printf("  round %ld %-8s rms-rel %.3g  max|diff|/max|ref| %.3g\n", rounds, what, std::sqrt(num / std::max(den, 1e-30)), mxd / std::max(mxb, 1e-30));
          };
          for (int l = 0; l < 5; ++l) cmp(("l_out-" + std::to_string(l)).c_str(), dbg.layer_out.data() + l * n, lo.data() + l * n, n, 2048);
          cmp("hn", dbg.hn.data(), hn.data(), n, 2048);
        }
      }
      const auto prop = numbers(line, "prop"), conf = numbers(line, "conf"), cand = numbers(line, "cand"), logit = numbers(line, "logit"), score = numbers(line, "score");
      if (prop.size() != 7 || cand.size() != 7 * 16 || logit.size() != 7 * 16 || score.size() != 7 * 256) { std::printf("bad round line %ld\n", rounds); return 1; }
      for (int r = 1; r <= 7; ++r) {
        ++rows;
        if (f.token[r] != static_cast<int>(prop[r - 1])) ++prop_miss;
        max_conf_abs = std::max(max_conf_abs, static_cast<double>(std::fabs(f.conf[r] - static_cast<float>(conf[r - 1]))));
        // candidate sets and logits
        std::map<int, int> mine;   // id -> index in our candidate list
        for (int b = 0; b < 16; ++b) mine[f.cand[r][b]] = b;
        std::map<int, int> theirs;
        for (int b = 0; b < 16; ++b) theirs[static_cast<int>(cand[(r - 1) * 16 + b])] = b;
        bool same_set = mine.size() == theirs.size();
        for (auto& kv : theirs) same_set = same_set && mine.count(kv.first);
        if (!same_set) ++set_miss_rows;
        double mx = 0;
        for (int b = 0; b < 16; ++b) mx = std::max(mx, std::fabs(static_cast<double>(f.logit[r][b])));
        for (auto& kv : theirs) {
          auto it = mine.find(kv.first);
          if (it == mine.end()) continue;
          const double dl = std::fabs(static_cast<double>(f.logit[r][it->second]) - logit[(r - 1) * 16 + kv.second]);
          max_logit_abs = std::max(max_logit_abs, dl);
          max_logit_rel = std::max(max_logit_rel, dl / std::max(1.0, mx));
          sum_logit_abs += dl;
          ++cand_n;
        }
        // selector scores for the pairs both sides have (their lattice index a * 16 + b is the position in their own candidate list)
        {
          std::map<int, int> prev_mine, prev_theirs;
          if (r >= 2) {
            for (int b = 0; b < 16; ++b) prev_mine[f.cand[r - 1][b]] = b;
            for (int b = 0; b < 16; ++b) prev_theirs[static_cast<int>(cand[(r - 2) * 16 + b])] = b;
          }
          for (auto& pb : theirs) {
            auto mb = mine.find(pb.first);
            if (mb == mine.end()) continue;
            if (r == 1) {
              const double dsc = std::fabs(static_cast<double>(f.score[r][0][mb->second]) - score[0 * 256 + 0 * 16 + pb.second]);
              max_score_abs = std::max(max_score_abs, dsc);
              ++score_n;
            } else {
              for (auto& pa : prev_theirs) {
                auto ma = prev_mine.find(pa.first);
                if (ma == prev_mine.end()) continue;
                const double dsc = std::fabs(static_cast<double>(f.score[r][ma->second][mb->second]) - score[(r - 1) * 256 + pa.second * 16 + pb.second]);
                max_score_abs = std::max(max_score_abs, dsc);
                ++score_n;
              }
            }
          }
        }
      }
      ++rounds;
    }
    std::printf("dflash2_oracle_model_test (%s): %ld rounds, %ld rows\n", variant.c_str(), rounds, rows);
    std::printf("  proposals different from llama.cpp: %ld of %ld\n", prop_miss, rows);
    std::printf("  rows whose candidate set differs:   %ld\n", set_miss_rows);
    std::printf("  candidate logits: max |diff| %.3g, max |diff| / max(1, max |logit| of the row) %.3g, mean |diff| %.3g (%ld values)\n", max_logit_abs, max_logit_rel,
                cand_n ? sum_logit_abs / cand_n : 0.0, cand_n);
    std::printf("  selector scores: max |diff| %.3g (%ld pairs); confidence: max |diff| %.3g\n", max_score_abs, score_n, max_conf_abs);
    // Tolerance = the noise floor measured with rue-dflash2-noise (a relative 1.5e-7 perturbation of the fused context vector g, the size of
    // the first difference to llama.cpp, inp_g_embeddings), on the same captures, tap B, 60 anchors:
    //   BF16 drafter: code 1.2 % / think 3.1 % proposals different, 22 / 20 % candidate sets different, hn rms-rel 4e-3 / 2e-3, logits mean |diff| 0.03, max 0.21
    //   Q8_0 drafter: code 4.0 % / think 9.3 %, 30 / 31 %, hn rms-rel 1.5e-2 / 6e-3, logits mean |diff| 0.06 / 0.04, max 0.38 (2.1 % of the largest logit)
    // llama.cpp against this reference gave: BF16 1.7 % / 5.4 %, Q8_0 6.0 % / 10.3 % proposals different. Thresholds: twice the noise floor.
    const bool is_q8 = variant == "Q8_0";
    const double prop_lim = is_q8 ? 0.15 : 0.08, set_lim = 0.45, logit_rel_lim = is_q8 ? 5e-2 : 2.5e-2, score_lim = is_q8 ? 1.0 : 0.5;
    const bool ok = rounds > 0 && !early_fail && prop_miss <= prop_lim * rows && set_miss_rows <= set_lim * rows && max_logit_rel < logit_rel_lim && max_score_abs < score_lim;
    std::printf("  %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  } catch (const std::exception& e) {
    std::printf("dflash2_oracle_model_test: %s\n", e.what());
    return 1;
  }
}
