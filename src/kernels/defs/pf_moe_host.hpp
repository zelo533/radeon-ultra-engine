// Host-side helpers of the prompt-reading routed-expert kernels (pf_moe_*): CPU reference of the bookkeeping (top-8, stable sort by
// expert, work items), router-logit generators with a skewed expert popularity, the act32 gather helpers.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#include "kernels/kernel.hpp"

namespace rue::kernels::pfmoe {

constexpr uint32_t kPart = 32;   // tokens per partition of the counting sort (pf_moe_book.comp)

struct Route {
  std::vector<uint32_t> id;   // [T*8] expert of (token, slot)
  std::vector<float> w;       // [T*8]
};

// top8.glsl semantics: descending logit, ties to the lowest index, NaN = -inf, weights = softmax over the 8 selected
// (d_j = vals[j] == vals[0] ? 0 : vals[j] - vals[0]).
inline void route_one(const float* lg, uint32_t* ids, float* w) {
  float x[256];
  for (int i = 0; i < 256; ++i) x[i] = std::isnan(lg[i]) ? -std::numeric_limits<float>::infinity() : lg[i];
  std::vector<uint32_t> idx(256);
  std::iota(idx.begin(), idx.end(), 0u);
  std::stable_sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return x[a] > x[b]; });
  double e[8], sum = 0;
  for (int j = 0; j < 8; ++j) {
    ids[j] = idx[j];
    const float d = x[idx[j]] == x[idx[0]] ? 0.0f : x[idx[j]] - x[idx[0]];
    e[j] = std::exp(static_cast<double>(d));
    sum += e[j];
  }
  for (int j = 0; j < 8; ++j) w[j] = static_cast<float>(e[j] / sum);
}

inline Route route_all(const float* logits, uint32_t T) {
  Route r;
  r.id.resize(size_t(T) * 8);
  r.w.resize(size_t(T) * 8);
  for (uint32_t t = 0; t < T; ++t) route_one(logits + size_t(t) * 256, &r.id[size_t(t) * 8], &r.w[size_t(t) * 8]);
  return r;
}

// What stage 0 / 1 / 2 of pf_moe_book produce (identical by construction: all integer, deterministic).
struct Sorted {
  uint32_t npart = 0, P = 0, n_items = 0;
  std::vector<uint32_t> cnt;      // [npart][256] after stage 1: exclusive prefix over partitions (per expert)
  std::vector<uint32_t> count;    // [256] pairs per expert
  std::vector<uint32_t> estart;   // [257]
  std::vector<uint32_t> items;    // [n_items][4] = (expert, first pair, count, 0)
  std::vector<uint32_t> pair;     // [P] token * 8 + slot
};

inline Sorted sort_cpu(const Route& r, uint32_t T, uint32_t grp) {
  Sorted s;
  s.npart = (T + kPart - 1) / kPart;
  s.P = T * 8;
  s.count.assign(256, 0);
  s.cnt.assign(size_t(s.npart) * 256, 0);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t k = 0; k < 8; ++k) {
      s.count[r.id[size_t(t) * 8 + k]]++;
      s.cnt[size_t(t / kPart) * 256 + r.id[size_t(t) * 8 + k]]++;
    }
  for (uint32_t e = 0; e < 256; ++e) {
    uint32_t run = 0;
    for (uint32_t p = 0; p < s.npart; ++p) {
      const uint32_t c = s.cnt[size_t(p) * 256 + e];
      s.cnt[size_t(p) * 256 + e] = run;
      run += c;
    }
  }
  s.estart.assign(257, 0);
  for (uint32_t e = 0; e < 256; ++e) s.estart[e + 1] = s.estart[e] + s.count[e];
  s.pair.assign(s.P, 0);
  std::vector<uint32_t> fill(256, 0);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t k = 0; k < 8; ++k) {
      const uint32_t e = r.id[size_t(t) * 8 + k];
      s.pair[s.estart[e] + fill[e]++] = t * 8 + k;
    }
  std::vector<uint32_t> order(256);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return s.count[a] > s.count[b]; });   // rank: count desc, ties lowest index
  for (uint32_t e : order)
    for (uint32_t i = 0; i * grp < s.count[e]; ++i) {
      s.items.push_back(e);
      s.items.push_back(s.estart[e] + i * grp);
      s.items.push_back(std::min(grp, s.count[e] - i * grp));
      s.items.push_back(0);
    }
  s.n_items = static_cast<uint32_t>(s.items.size() / 4);
  return s;
}

// Upper bound of the number of work items (sizes the items buffer and the grid of the expert GEMMs).
inline uint32_t max_items(uint32_t T, uint32_t grp) { return (T * 8 + grp - 1) / grp + 256; }

// Router logits with a skewed expert popularity: logit = bias[e] + noise. `sigma_b` sets the skew (0 = uniform routing).
// The bias vector is a deterministic function of (seed): the same "hot" experts for every token of a prompt, as in a real model.
inline std::vector<float> skew_logits(Rng& rng, uint32_t T, double sigma_b, uint64_t seed, uint32_t nexp = 256) {
  Rng rb(seed);
  std::vector<double> bias(256, -1e9);
  for (uint32_t e = 0; e < nexp; ++e) bias[e] = rb.normal() * sigma_b;
  std::vector<float> lg(size_t(T) * 256);
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t e = 0; e < 256; ++e) lg[size_t(t) * 256 + e] = e < nexp ? static_cast<float>(bias[e] + rng.normal()) : -1000.0f;
  return lg;
}

}  // namespace rue::kernels::pfmoe
