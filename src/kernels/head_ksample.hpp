// head_ksample.hpp: THE RULE of keyed truncated sampling with penalties, and its CPU twin. Header only (<algorithm>, <cmath>, <cstdint>, <vector>).
//
// What it is. The card draws a token from the logits of one position as a pure function of
//     z[0..V)     the exact logits of the row (the arithmetic of head_exact / the full head),
//     c[0..V)     counts of the tokens generated so far IN THIS CALL (not the prompt), for every id; c[t] = 0 for tokens never generated,
//     Params      temperature (as inv_t = 1/T, one float division), top_k, top_p, repetition / frequency / presence penalty,
//     seed, pos   the request's seed and the absolute position of the token being sampled (head_gumbel.hpp),
// and nothing else: not the pass width, not the drafts of a verification window, not the order of anything. This file is the definition (the cards' kernels
// head_pre KM / head_kfb / head_ksel reproduce it bit for bit) and a usable implementation from full logits (tests, the exact slow path of the engine, drafters).
//
// The rule (serve_sampler.hpp is the same chain with the CPU sampler's own random numbers; THE ORDER AND THE DEFINITIONS ARE THE SAME):
//   0. temperature <= 0: greedy = argmax of the RAW logits (ties: lowest id); no penalty, no draw. (Not done here: the engine's greedy head.)
//   1. penalties on the logits, for every token with c[t] > 0 (single precision, every operation rounded, no contraction):
//        v = z;   if (rep != 1)  v = v > 0 ? v / rep : v * rep;   t = float(c) * freq;  t = t + pres;  v = v - t
//      (the division is the IEEE one; the card does it with rue_fdiv, correctly rounded).  Tokens with c[t] = 0 keep v = z.
//   2. top_k > 0 and top_k < V: the survivors so far are the top_k largest v; ties: lower id first. top_k <= 0 or >= V keeps all.
//   3. top_p < 1: softmax over the survivors of step 2 AT TEMPERATURE 1, sorted by v (ties: lower id), the shortest prefix whose cumulative probability reaches top_p
//      (at least one entry). With a top-k list (step 2 kept k < V entries) the arithmetic is the card's, in single precision:
//          w_j = rue_exp(v_j - v_0);  cum_j = w_0 + ... + w_j (sequential, j < k);  n_keep = (first j with cum_j >= top_p * cum_{k-1}) + 1.
//      WITHOUT a top-k (all V tokens survive step 2) the denominator is the sum over the whole vocabulary: the rule is the mathematical one, evaluated in double precision
//      (keyed_token_whole_top_p below; the card decides it only when its guarded bound leaves no doubt and hands the token to the exact path otherwise).
//   4. draw (keyed Gumbel-max, head_gumbel.hpp): token = argmax over the survivors of q_j = fma(v_j, inv_t, g(seed, pos, id_j)); ties: lowest id.
//      With top_k <= 0 and top_p >= 1 the survivors are all V tokens.
//
// Why it is cheap to decide on the card: the survivors of steps 2 and 3 are a prefix of the tokens sorted by v, and K = top_k <= kList entries of it are all the
// head must deliver (exactly: values and ids). `pick_from_list` is steps 3 and 4 on such a list.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/head_gumbel.hpp"

namespace rue::ksample {

constexpr uint32_t kList = 32;   // entries of the lists the card keeps: top_k (+ the drafts of a window when penalties are on) must fit

struct Params {
  float inv_t = 1.0f;           // 1 / temperature (> 0)
  uint32_t top_k = 0;           // 0 = none
  float top_p = 1.0f;
  float rep = 1.0f, freq = 0.0f, pres = 0.0f;
  bool penalties() const { return rep != 1.0f || freq != 0.0f || pres != 0.0f; }
};

struct Entry {
  float v = 0.0f;
  uint32_t id = 0xFFFFFFFFu;
};
inline bool before(const Entry& a, const Entry& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); }

// exp(x) for x <= 0: the deterministic polynomial of the head kernels (include/head_gumbel.glsl rue_exp)
inline float exp_nonpos(float x) {
  if (x < -87.0f) return 0.0f;
  float t = std::fmaf(x, 1.44269502e+00f, 0.5f);
  float n = std::floor(t);
  float r = std::fmaf(-n, 0.693145752f, x);
  r = std::fmaf(-n, 1.42860677e-06f, r);
  float p = 1.98412701e-04f;
  p = std::fmaf(p, r, 1.38888891e-03f);
  p = std::fmaf(p, r, 8.33333377e-03f);
  p = std::fmaf(p, r, 4.16666679e-02f);
  p = std::fmaf(p, r, 1.66666672e-01f);
  p = std::fmaf(p, r, 5.00000000e-01f);
  p = std::fmaf(p, r, 1.0f);
  p = std::fmaf(p, r, 1.0f);
  const uint32_t eb = uint32_t(int(n) + 127) << 23;
  float sc;
  std::memcpy(&sc, &eb, 4);
  return p * sc;
}

// step 1 for one token. `volatile` keeps every operation separately rounded whatever the compiler flags (no fma contraction).
inline float penalise(float z, uint32_t c, const Params& p) {
  if (c == 0) return z;
  float v = z;
  if (p.rep != 1.0f) v = v > 0.0f ? v / p.rep : v * p.rep;
  volatile float t = float(c) * p.freq;
  volatile float t2 = t + p.pres;
  volatile float r = v - t2;
  return r;
}

// the preselector's penalised score (include/head_pen.glsl rue_pen_approx): the division replaced by a multiplication with inv_rep = RN(1 / rep); not part of the rule, only of the kernels'
// bit-exact reference
inline float penalise_approx(float s, uint32_t c, float rep, float inv_rep, float freq, float pres) {
  if (c == 0) return s;
  float v = s;
  if (rep != 1.0f) v = v > 0.0f ? v * inv_rep : v * rep;
  volatile float t = float(c) * freq;
  volatile float t2 = t + pres;
  volatile float r = v - t2;
  return r;
}

inline float canon(float v) { return std::isnan(v) ? -INFINITY : (v == 0.0f ? 0.0f : v); }

struct Pick {
  uint32_t token = 0;
  float v = 0.0f;          // the penalised logit of the token
  uint32_t n_keep = 0;     // survivors of the nucleus
  uint32_t idx = 0;        // index of the token in the list
};

// steps 3 (top-k list form) and 4 on the K best entries (sorted by `before`, ids distinct), K >= 1. top_p applies to the list as a whole (the list IS the top-k survivors).
inline Pick pick_from_list(const Entry* list, uint32_t K, const Params& p, uint64_t seed, uint32_t pos) {
  uint32_t nkeep = K;
  if (p.top_p < 1.0f) {
    float cum[kList * 2];
    float acc = 0.0f;
    std::vector<float> big;
    float* cp = cum;
    if (K > kList * 2) { big.resize(K); cp = big.data(); }
    for (uint32_t j = 0; j < K; ++j) {
      float d = list[j].v - list[0].v;
      acc = acc + exp_nonpos(d);
      cp[j] = acc;
    }
    const float thr = p.top_p * cp[K - 1];
    for (uint32_t j = 0; j < K; ++j)
      if (cp[j] >= thr) { nkeep = j + 1; break; }
  }
  Pick r;
  float bq = -INFINITY;
  uint32_t bj = 0;
  bool have = false;
  for (uint32_t j = 0; j < nkeep; ++j) {
    const float q = rue::gumbel::perturbed(list[j].v, p.inv_t, rue::gumbel::gumbel(seed, pos, list[j].id));
    if (!have || q > bq || (q == bq && list[j].id < list[bj].id)) { bq = q; bj = j; have = true; }
  }
  r.token = list[bj].id; r.v = list[bj].v; r.n_keep = nkeep; r.idx = bj;
  return r;
}

// the K best penalised entries of a full row (counts may be null): sorted by `before`
inline std::vector<Entry> penalised_topk(const float* z, uint32_t n, const uint32_t* counts, const Params& p, uint32_t K) {
  std::vector<Entry> all(n);
  for (uint32_t i = 0; i < n; ++i) all[i] = {canon(counts ? penalise(z[i], counts[i], p) : z[i]), i};
  K = std::min(K, n);
  std::partial_sort(all.begin(), all.begin() + K, all.end(), before);
  all.resize(K);
  return all;
}

// The whole-vocabulary nucleus (top_k <= 0, top_p < 1) in double precision: cumulative probability of the entries sorted by (v desc, id asc), the shortest prefix with
// cum >= top_p * Z, Z = sum over all tokens of exp(v - v_0) added in sorted order. Returns the survivors (their number) in `sorted` (the first `n_keep` of the sorted row).
inline uint32_t whole_nucleus(std::vector<Entry>& sorted_all, float top_p) {
  const double v0 = sorted_all.empty() ? 0.0 : double(sorted_all[0].v);
  double Z = 0.0;
  for (const Entry& e : sorted_all) Z += std::exp(double(e.v) - v0);
  double cum = 0.0;
  const double thr = double(top_p) * Z;
  uint32_t n = 0;
  for (const Entry& e : sorted_all) {
    cum += std::exp(double(e.v) - v0);
    ++n;
    if (cum >= thr) break;
  }
  return std::max(n, 1u);
}

struct Result {
  uint32_t token = 0;
  float v = 0.0f;
  uint32_t n_keep = 0;
};

// THE TWIN: the token of one position from the full logits row z[0..n), counts (n entries, or null), parameters, seed and pos. temperature <= 0 is not handled here.
inline Result keyed_token(const float* z, uint32_t n, const uint32_t* counts, const Params& p, uint64_t seed, uint32_t pos) {
  Result res;
  const bool whole = p.top_k == 0 || p.top_k >= n;
  if (p.top_k == 1) {
    std::vector<Entry> t = penalised_topk(z, n, counts, p, 1);
    res.token = t[0].id; res.v = t[0].v; res.n_keep = 1;
    return res;
  }
  if (whole && p.top_p >= 1.0f) {
    // full vocabulary: argmax over all tokens of fma(v, inv_t, g)
    float bq = -INFINITY;
    uint32_t best = 0;
    bool have = false;
    for (uint32_t i = 0; i < n; ++i) {
      const float v = canon(counts ? penalise(z[i], counts[i], p) : z[i]);
      const float q = rue::gumbel::perturbed(v, p.inv_t, rue::gumbel::gumbel(seed, pos, i));
      if (!have || q > bq) { bq = q; best = i; have = true; }
    }
    res.token = best;
    res.v = canon(counts ? penalise(z[best], counts[best], p) : z[best]);
    res.n_keep = n;
    return res;
  }
  if (whole) {
    std::vector<Entry> all(n);
    for (uint32_t i = 0; i < n; ++i) all[i] = {canon(counts ? penalise(z[i], counts[i], p) : z[i]), i};
    std::sort(all.begin(), all.end(), before);
    const uint32_t keep = whole_nucleus(all, p.top_p);
    Pick pk = pick_from_list(all.data(), keep, [&] { Params q = p; q.top_p = 1.0f; return q; }(), seed, pos);
    res.token = pk.token; res.v = pk.v; res.n_keep = keep;
    return res;
  }
  std::vector<Entry> top = penalised_topk(z, n, counts, p, p.top_k);
  Pick pk = pick_from_list(top.data(), uint32_t(top.size()), p, seed, pos);
  res.token = pk.token; res.v = pk.v; res.n_keep = pk.n_keep;
  return res;
}

}  // namespace rue::ksample
