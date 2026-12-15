// d2cap: the capture file of one greedy run of the target (taps of both definitions for every processed row), and its reader/writer.
// Written by rue-dflash2-capture (CPU reference as the target) and by oracle_dflash2 (llama.cpp as the target, tap B only);
// read by rue-dflash2-accept and the model test. Format and the meaning of every field: src/draft/README-dflash2.md.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rue::draft {

constexpr int kTapLayers = 5;   // taps per row
constexpr int kTapDim = 2048;   // floats per tap

struct Capture {
  std::vector<int32_t> tokens;     // prompt then generated tokens (n_tok)
  uint32_t n_prompt = 0;
  // row i = the target's taps while it processed tokens[i] at position i; n_rows <= n_tok (the last token is usually not processed)
  uint32_t n_rows = 0;
  bool has_a = false, has_b = false;
  std::vector<int32_t> greedy;     // [n_rows] argmax of the target's logits at row i (the token that follows tokens[i]); -1 where not computed
  std::vector<float> margin;       // [n_rows] top-1 minus top-2 logit (0 where not computed)
  std::vector<float> tap_a;        // [n_rows][5][2048]  (A) hc_attn.x of blocks 20,24,28,32,36 (the mixed input of the attention)
  std::vector<float> tap_b;        // [n_rows][5][2048]  (B) mean over the 4 streams of the residual entering blocks 20,24,28,32,36
  const float* a_row(size_t i) const { return tap_a.data() + i * kTapLayers * kTapDim; }
  const float* b_row(size_t i) const { return tap_b.data() + i * kTapLayers * kTapDim; }
};

void write_capture(const std::string& path, const Capture& c);   // throws rue::Error
Capture read_capture(const std::string& path);                    // throws rue::Error

}  // namespace rue::draft
