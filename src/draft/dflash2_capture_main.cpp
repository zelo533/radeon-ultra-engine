// rue-dflash2-capture: run the target (CPU reference, ggml mode) greedily on a prompt and record, for every processed row, the
// DFlash2 taps of both definitions. One run per prompt; every drafter variant is then evaluated offline on the file
// (rue-dflash2-accept).
//   rue-dflash2-capture --tokens FILE -n N --out FILE.d2cap [--threads T] [--mode ggml|float|act32] [--stop-eos 0|1]
// Tap A = hc_attn.x of blocks 20,24,28,32,36 (docs/TAPS.md); tap B = the mean over the 4 streams of the residual entering the same
// blocks (= L19,23,27,31,35 res.after_ffn), what llama.cpp's trunk capture hands to the drafter.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "common/common.hpp"
#include "draft/dflash2_trace.hpp"
#include "ref/ref.hpp"

using namespace rue;
using namespace rue::ref;
using namespace rue::draft;

int main(int argc, char** argv) {
  try {
    std::string tokens_path, out, mode = "ggml";
    int n_gen = 400, threads = 16, n_prompt_override = 0;
    bool stop_eos = true;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      auto need = [&]() -> std::string { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return argv[++i]; };
      if (a == "--tokens") tokens_path = need();
      else if (a == "-n") n_gen = std::atoi(need().c_str());
      else if (a == "--out") out = need();
      else if (a == "--threads") threads = std::atoi(need().c_str());
      else if (a == "--mode") mode = need();
      else if (a == "--n-prompt") n_prompt_override = std::atoi(need().c_str());   // teacher forcing: all of --tokens is fed, only the first N count as the prompt
      else if (a == "--stop-eos") stop_eos = std::atoi(need().c_str()) != 0;
      else fail("unknown option %s", a.c_str());
    }
    if (tokens_path.empty() || out.empty()) fail("usage: rue-dflash2-capture --tokens FILE -n N --out FILE [--threads T]");
    const std::string model = env_str("RUE_MODEL"), ngram = env_str("RUE_NGRAM");
    if (model.empty() || ngram.empty()) fail("RUE_MODEL / RUE_NGRAM not set");
    Options opt;
    opt.mode = parse_mode(mode);
    opt.threads = threads;
    auto ref = Reference::load(model, ngram, opt);
    State st = ref->new_state();
    auto prompt = read_token_file(tokens_path);
    if (prompt.empty()) fail("empty prompt");

    static const int kBlocks[kTapLayers] = {20, 24, 28, 32, 36};
    const std::string filter = "^(L(20|24|28|32|36)\\.hc_attn\\.x|L(19|23|27|31|35)\\.res\\.after_ffn)$";
    Capture c;
    c.has_a = c.has_b = true;
    const size_t n_forced = prompt.size();
    const size_t n_prompt_eff = n_prompt_override > 0 ? static_cast<size_t>(n_prompt_override) : n_forced;
    c.n_prompt = n_prompt_eff;
    c.tokens = prompt;
    std::vector<float> logits(kVocab);
    const double t0 = now_s();
    int cur = prompt[0];
    size_t row = 0;
    for (;;) {
      const bool want_logits = row + 1 >= n_prompt_eff;
      Taps taps(filter);
      ref->step(st, cur, want_logits ? logits.data() : nullptr, &taps);
      // taps of this row
      c.tap_a.resize((row + 1) * kTapLayers * kTapDim);
      c.tap_b.resize((row + 1) * kTapLayers * kTapDim);
      float* ta = c.tap_a.data() + row * kTapLayers * kTapDim;
      float* tb = c.tap_b.data() + row * kTapLayers * kTapDim;
      int got = 0;
      for (const auto& e : taps.entries) {
        for (int k = 0; k < kTapLayers; ++k) {
          if (e.name == strf("L%d.hc_attn.x", kBlocks[k])) {
            std::memcpy(ta + k * kTapDim, e.raw.data(), kTapDim * 4);
            ++got;
          } else if (e.name == strf("L%d.res.after_ffn", kBlocks[k] - 1)) {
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
      }
      if (got != 2 * kTapLayers) fail("capture: expected %d taps, got %d", 2 * kTapLayers, got);
      int32_t g = -1;
      float margin = 0;
      if (want_logits) {
        int b = 0;
        for (int i = 1; i < kVocab; ++i) if (logits[i] > logits[b]) b = i;
        float second = -INFINITY;
        for (int i = 0; i < kVocab; ++i) if (i != b && logits[i] > second) second = logits[i];
        g = b;
        margin = logits[b] - second;
      }
      c.greedy.push_back(g);
      c.margin.push_back(margin);
      ++row;
      if (row < n_forced) {
        cur = prompt[row];
      } else {
        c.tokens.push_back(g);
        cur = g;
        const int n_done = static_cast<int>(c.tokens.size() - n_forced);
        if (n_done % 20 == 0)
          std::fprintf(stderr, "capture: %d generated, %.1f s (%.2f tok/s)\n", n_done, now_s() - t0, (row) / (now_s() - t0));
        if (n_done >= n_gen) break;
        if (stop_eos && (g == 248046 || g == 248044)) { std::fprintf(stderr, "capture: stopped at EOS token %d\n", g); break; }
      }
    }
    c.n_rows = static_cast<uint32_t>(row);
    write_capture(out, c);
    std::fprintf(stderr, "capture: %zu prompt + %zu generated tokens, %u rows, %.1f s -> %s\n", n_prompt_eff, c.tokens.size() - n_prompt_eff,
                 c.n_rows, now_s() - t0, out.c_str());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-dflash2-capture: %s\n", e.what());
    return 1;
  }
}
