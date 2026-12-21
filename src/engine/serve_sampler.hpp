// Radeon Ultra Engine: the token sampler of the serving path, on the CPU, from a row of logits.
//
// THE RULE (the GPU engine must reproduce it; src/cli/README.md repeats it for users). Input: the logits z[0..V) of the next
// token, the SamplingParams, the tokens generated so far by this generate() call (NOT the prompt), and the sampler's RNG.
//
//   temperature <= 0  greedy: argmax of the raw logits, ties to the LOWEST id; nothing else is looked at (no penalties, no RNG draw).
//   otherwise, in this order (llama.cpp's default chain, penalties; top_k; top_p; temperature):
//   1. penalties, from c[t] = how often token t was generated so far in this call:
//        repetition_penalty r != 1:   z[t] = z[t] > 0 ? z[t] / r : z[t] * r      for every t with c[t] > 0
//        then  z[t] -= c[t] * frequency_penalty + (c[t] > 0 ? presence_penalty : 0)
//   2. top_k > 0: keep the k largest logits (ties: lower id first); top_k <= 0 or >= V keeps all.
//   3. top_p < 1: softmax over the kept tokens (temperature 1), sort by probability (ties: lower id first), keep the shortest
//        prefix whose cumulative probability reaches top_p (at least one token).
//   3b. min_p > 0: keep the survivors whose logit >= the largest survivor logit + ln(min_p) (llama.cpp's min_p; order kept).
//   4. temperature: softmax of z[t] / temperature over the survivors, in double precision.
//   5. draw u in [0, 1) from the RNG (one draw per sampled token); walk the survivors in order of (logit desc, id asc) when
//        step 2 or 3 sorted them, else in id order, and take the first whose cumulative probability exceeds u.
// RNG: splitmix64 seeded with `seed`; u = (next() >> 11) * 2^-53. Same seed + same logits sequence = same tokens.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "engine/api.hpp"

namespace rue::engine {

class Sampler {
 public:
  explicit Sampler(const SamplingParams& p) : p_(p), rng_(p.seed) {}
  bool greedy() const { return !(p_.temperature > 0.0f); }
  // `logits` (n values) may be modified. Does NOT record the token: call accept() with the returned id.
  int32_t sample(float* logits, int n);
  void accept(int32_t token) { ++counts_[token]; }
  // Speculative decoding with a drafted token (a point-mass proposal): returns the token at this position, distributed exactly
  // as sample() would draw it. Greedy: the argmax, *accepted = (argmax == draft). Otherwise steps 1-4 as above, then u in [0, 1)
  // (one draw): the draft when u < p(draft); else a second draw from p with the draft removed (survivor order as in step 5).
  // Does NOT record the token (call accept()). The RNG sequence differs from sample()'s (one or two draws per position).
  int32_t sample_draft(float* logits, int n, int32_t draft, bool* accepted);

 private:
  struct Cand {
    float logit;
    int32_t id;
  };
  // steps 1-4: the survivors in step-5 order and their unnormalised weights; returns the weights' sum
  double dist(float* z, int n, std::vector<Cand>& cand, std::vector<double>& w);
  uint64_t next_u64();
  SamplingParams p_;
  uint64_t rng_;
  std::unordered_map<int32_t, int> counts_;
};

}  // namespace rue::engine
