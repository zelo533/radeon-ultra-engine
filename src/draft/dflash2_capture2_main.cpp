// rue-dflash2-capture2: measurement variant of rue-dflash2-capture for the acceptance studies.
// It runs the target (CPU reference, ggml mode) on a prompt, greedily or with the engine's keyed sampling rule (head_ksample.hpp, the CPU twin of the
// card's draw), or teacher-forced on a given token file, and records for every processed row
//   * tap A (hc_attn.x of blocks 20, 24, 28, 32, 36) in the usual d2cap file (tap B only with --tap-b),
//   * optionally ("--xlayers A-B --xout FILE") hc_attn.x of every block A..B and the trunk residual after block 39 (4 streams, f32 [4][2048], the engine's
//     `r_final`) in a second file (d2xtap): the inputs of the "other taps" study.
//   rue-dflash2-capture2 --tokens FILE -n N --out FILE.d2cap [--threads T] [--n-prompt N] [--stop-eos 0|1] [--tap-b]
//        [--sample T,TOPK,TOPP,PRESENCE,SEED] [--xlayers 12-39 --xout FILE.d2xtap]
// With --sample the generated token of row i is drawn by ksample::keyed_token from the exact logits of the reference, with the counts of the tokens generated in
// this call, at position i + 1 (the absolute position of the token being sampled); `greedy[i]` of the capture is still the argmax of the logits.
// d2xtap: "D2XTAP01", u32 n_rows, n_layers, first_layer, 0; then f32 [n_rows][n_layers][2048]; then f32 [n_rows][4][2048].
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/common.hpp"
#include "draft/dflash2_trace.hpp"
#include "kernels/head_ksample.hpp"
#include "ref/ref.hpp"

using namespace rue;
using namespace rue::ref;
using namespace rue::draft;

int main(int argc, char** argv) {
  try {
    std::string tokens_path, out, mode = "ggml", sample, xlayers, xout;
    int n_gen = 400, threads = 16, n_prompt_override = 0;
    bool stop_eos = true, tap_b = false;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--tokens") tokens_path = need();
      else if (a == "-n") n_gen = std::atoi(need().c_str());
      else if (a == "--out") out = need();
      else if (a == "--threads") threads = std::atoi(need().c_str());
      else if (a == "--mode") mode = need();
      else if (a == "--n-prompt") n_prompt_override = std::atoi(need().c_str());
      else if (a == "--stop-eos") stop_eos = std::atoi(need().c_str()) != 0;
      else if (a == "--tap-b") tap_b = true;
      else if (a == "--sample") sample = need();
      else if (a == "--xlayers") xlayers = need();
      else if (a == "--xout") xout = need();
      else fail("unknown option %s", a.c_str());
    }
    if (tokens_path.empty() || out.empty()) fail("usage: rue-dflash2-capture2 --tokens FILE -n N --out FILE [--threads T] [--sample T,K,P,PRES,SEED] [--xlayers A-B --xout F]");
    const std::string model = env_str("RUE_MODEL"), ngram = env_str("RUE_NGRAM");
    if (model.empty() || ngram.empty()) fail("RUE_MODEL / RUE_NGRAM not set");

    ksample::Params sp;
    uint64_t seed = 0;
    bool sampling = false;
    if (!sample.empty()) {
      double T = 1, topp = 1, pres = 0;
      long topk = 0;
      unsigned long long sd = 0;
      if (std::sscanf(sample.c_str(), "%lf,%ld,%lf,%lf,%llu", &T, &topk, &topp, &pres, &sd) != 5) fail("--sample needs T,TOPK,TOPP,PRESENCE,SEED");
      if (T > 0) {
        sampling = true;
        sp.inv_t = 1.0f / static_cast<float>(T);
        sp.top_k = static_cast<uint32_t>(topk);
        sp.top_p = static_cast<float>(topp);
        sp.pres = static_cast<float>(pres);
        seed = sd;
      }
    }
    int xl0 = 0, xl1 = -1;
    if (!xlayers.empty()) {
      if (std::sscanf(xlayers.c_str(), "%d-%d", &xl0, &xl1) != 2 || xl1 < xl0 || xl1 > 39 || xout.empty()) fail("--xlayers A-B (0..39) needs --xout");
    }
    const int n_xl = xl1 >= xl0 ? xl1 - xl0 + 1 : 0;

    Options opt;
    opt.mode = parse_mode(mode);
    opt.threads = threads;
    auto ref = Reference::load(model, ngram, opt);
    State st = ref->new_state();
    auto prompt = read_token_file(tokens_path);
    if (prompt.empty()) fail("empty prompt");

    static const int kBlocks[kTapLayers] = {20, 24, 28, 32, 36};
    std::string filter = "^(L(20|24|28|32|36)\\.hc_attn\\.x";
    if (tap_b) filter += "|L(19|23|27|31|35)\\.res\\.after_ffn";
    filter += ")$";
    if (n_xl) {
      filter = "^(L\\d+\\.hc_attn\\.x)$";   // every block's input; the five taps come out of it
      if (tap_b) filter = "^(L\\d+\\.hc_attn\\.x|L(19|23|27|31|35)\\.res\\.after_ffn)$";
    }
    Capture c;
    c.has_a = true;
    c.has_b = tap_b;
    const size_t n_forced = prompt.size();
    const size_t n_prompt_eff = n_prompt_override > 0 ? static_cast<size_t>(n_prompt_override) : n_forced;
    c.n_prompt = n_prompt_eff;
    c.tokens = prompt;
    std::vector<float> xtap, xres;
    std::vector<float> logits(kVocab), hnext(8192);
    std::vector<uint32_t> counts(kVocab, 0);
    const double t0 = now_s();
    int cur = prompt[0];
    size_t row = 0;
    for (;;) {
      const bool want_logits = row + 1 >= n_prompt_eff;
      Taps taps(filter);
      ref->step(st, cur, want_logits ? logits.data() : nullptr, &taps, n_xl ? hnext.data() : nullptr);
      c.tap_a.resize((row + 1) * kTapLayers * kTapDim);
      if (tap_b) c.tap_b.resize((row + 1) * kTapLayers * kTapDim);
      float* ta = c.tap_a.data() + row * kTapLayers * kTapDim;
      float* tb = tap_b ? c.tap_b.data() + row * kTapLayers * kTapDim : nullptr;
      float* xr = nullptr;
      if (n_xl) {
        xtap.resize((row + 1) * static_cast<size_t>(n_xl) * kTapDim);
        xr = xtap.data() + row * static_cast<size_t>(n_xl) * kTapDim;
        xres.insert(xres.end(), hnext.begin(), hnext.end());
      }
      int got = 0;
      for (const auto& e : taps.entries) {
        for (int k = 0; k < kTapLayers; ++k) {
          if (e.name == strf("L%d.hc_attn.x", kBlocks[k])) {
            std::memcpy(ta + k * kTapDim, e.raw.data(), kTapDim * 4);
            ++got;
          } else if (tb && e.name == strf("L%d.res.after_ffn", kBlocks[k] - 1)) {
            const float* r = reinterpret_cast<const float*>(e.raw.data());
            for (int j = 0; j < kTapDim; ++j) {
              float s = r[j];
              s = s + r[kTapDim + j];
              s = s + r[2 * kTapDim + j];
              s = s + r[3 * kTapDim + j];
              tb[k * kTapDim + j] = s * (1.0f / 4.0f);
            }
            ++got;
          }
        }
        if (n_xl) {
          for (int l = xl0; l <= xl1; ++l)
            if (e.name == strf("L%d.hc_attn.x", l)) { std::memcpy(xr + static_cast<size_t>(l - xl0) * kTapDim, e.raw.data(), kTapDim * 4); ++got; break; }
        }
      }
      const int want = kTapLayers + (tap_b ? kTapLayers : 0) + n_xl;
      if (got != want) fail("capture2: expected %d taps, got %d", want, got);
      int32_t g = -1;
      float margin = 0;
      int32_t pick = -1;
      if (want_logits) {
        int b = 0;
        for (int i = 1; i < kVocab; ++i) if (logits[i] > logits[b]) b = i;
        float second = -INFINITY;
        for (int i = 0; i < kVocab; ++i) if (i != b && logits[i] > second) second = logits[i];
        g = b;
        margin = logits[b] - second;
        pick = b;
        if (sampling && row + 1 >= n_forced) {
          const auto r = ksample::keyed_token(logits.data(), kVocab, counts.data(), sp, seed, static_cast<uint32_t>(row + 1));
          pick = static_cast<int32_t>(r.token);
        }
      }
      c.greedy.push_back(g);
      c.margin.push_back(margin);
      ++row;
      if (row < n_forced) {
        cur = prompt[row];
      } else {
        c.tokens.push_back(pick);
        ++counts[pick];
        cur = pick;
        const int n_done = static_cast<int>(c.tokens.size() - n_forced);
        if (n_done % 50 == 0)
          std::fprintf(stderr, "capture2: %d generated, %.1f s (%.2f rows/s)\n", n_done, now_s() - t0, (row) / (now_s() - t0));
        if (n_done >= n_gen) break;
        if (stop_eos && (pick == 248046 || pick == 248044)) { std::fprintf(stderr, "capture2: stopped at EOS token %d\n", pick); break; }
      }
    }
    c.n_rows = static_cast<uint32_t>(row);
    write_capture(out, c);
    if (n_xl) {
      FILE* f = std::fopen(xout.c_str(), "wb");
      if (!f) fail("cannot write %s", xout.c_str());
      uint32_t h[5] = {c.n_rows, static_cast<uint32_t>(n_xl), static_cast<uint32_t>(xl0), 0, 0};
      std::fwrite("D2XTAP01", 1, 8, f);
      std::fwrite(h, 4, 5, f);
      std::fwrite(xtap.data(), 4, xtap.size(), f);
      std::fwrite(xres.data(), 4, xres.size(), f);
      std::fclose(f);
    }
    std::fprintf(stderr, "capture2: %zu prompt + %zu generated tokens, %u rows, %.1f s -> %s\n", n_prompt_eff, c.tokens.size() - n_prompt_eff, c.n_rows,
                 now_s() - t0, out.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-capture2: %s\n", e.what());
    return 1;
  }
}
