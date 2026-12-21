// The CPU sampler of the serving path: the exact rule is in serve_sampler.hpp.
#include "engine/serve_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace rue::engine {

uint64_t Sampler::next_u64() {
  uint64_t z = (rng_ += 0x9E3779B97F4A7C15ull);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

int32_t Sampler::sample(float* z, int n) {
  if (greedy()) {
    int best = 0;
    for (int i = 1; i < n; ++i)
      if (z[i] > z[best]) best = i;
    return best;
  }
  std::vector<Cand> cand;
  std::vector<double> w;
  const double sum = dist(z, n, cand, w);
  // 5. draw
  const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0) * sum;
  double cum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) {
    cum += w[i];
    if (cum > u) return cand[i].id;
  }
  return cand.back().id;
}

int32_t Sampler::sample_draft(float* z, int n, int32_t draft, bool* accepted) {
  if (greedy()) {
    const int32_t g = sample(z, n);
    if (accepted) *accepted = g == draft;
    return g;
  }
  std::vector<Cand> cand;
  std::vector<double> w;
  const double sum = dist(z, n, cand, w);
  double wd = 0.0;
  size_t di = cand.size();
  for (size_t i = 0; i < cand.size(); ++i)
    if (cand[i].id == draft) {
      wd = w[i];
      di = i;
      break;
    }
  // accept the draft with probability p(draft) (a point-mass proposal: min(1, p / q) with q = 1)
  const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0) * sum;
  if (di < cand.size() && u < wd) {
    if (accepted) *accepted = true;
    return draft;
  }
  if (accepted) *accepted = false;
  // rejected: draw from p with the draft removed (the residual max(0, p - q) renormalised)
  const double rest = sum - wd;
  const double u2 = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0) * rest;
  double cum = 0.0;
  size_t last = cand.size();
  for (size_t i = 0; i < cand.size(); ++i) {
    if (i == di) continue;
    last = i;
    cum += w[i];
    if (cum > u2) return cand[i].id;
  }
  return last < cand.size() ? cand[last].id : draft;   // only the draft survived the cuts: it is the only possible token
}

double Sampler::dist(float* z, int n, std::vector<Cand>& cand, std::vector<double>& w) {
  // 1. penalties
  const bool pen = p_.repetition_penalty != 1.0f || p_.frequency_penalty != 0.0f || p_.presence_penalty != 0.0f;
  if (pen) {
    for (const auto& [t, c] : counts_) {
      if (t < 0 || t >= n || c <= 0) continue;
      float v = z[t];
      if (p_.repetition_penalty != 1.0f) v = v > 0.0f ? v / p_.repetition_penalty : v * p_.repetition_penalty;
      v -= static_cast<float>(c) * p_.frequency_penalty + p_.presence_penalty;
      z[t] = v;
    }
  }
  auto before = [](const Cand& a, const Cand& b) { return a.logit > b.logit || (a.logit == b.logit && a.id < b.id); };
  cand.clear();
  bool sorted = false;
  // 2. top-k
  if (p_.top_k > 0 && p_.top_k < n) {
    cand.resize(n);
    for (int i = 0; i < n; ++i) cand[i] = {z[i], i};
    std::partial_sort(cand.begin(), cand.begin() + p_.top_k, cand.end(), before);
    cand.resize(p_.top_k);
    sorted = true;
  } else if (p_.top_p < 1.0f) {
    cand.resize(n);
    for (int i = 0; i < n; ++i) cand[i] = {z[i], i};
    std::sort(cand.begin(), cand.end(), before);
    sorted = true;
  } else if (p_.min_p > 0.0f) {   // only min_p cuts: keep its survivors straight away (the same set as step 3b, id order)
    float zmax = z[0];
    for (int i = 1; i < n; ++i) zmax = std::max(zmax, z[i]);
    const float thr = zmax + std::log(p_.min_p);
    for (int i = 0; i < n; ++i)
      if (z[i] >= thr) cand.push_back({z[i], i});
  } else {
    cand.resize(n);
    for (int i = 0; i < n; ++i) cand[i] = {z[i], i};
  }
  // 3. top-p (cand is sorted by logit, which is the probability order)
  if (p_.top_p < 1.0f && sorted) {
    const double mx = cand[0].logit;
    double sum = 0.0;
    std::vector<double> e(cand.size());
    for (size_t i = 0; i < cand.size(); ++i) sum += (e[i] = std::exp(static_cast<double>(cand[i].logit) - mx));
    double cum = 0.0;
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
      cum += e[i] / sum;
      if (cum >= p_.top_p) {
        keep = i + 1;
        break;
      }
    }
    cand.resize(keep);
  }
  // 3b. min-p (llama.cpp llama_sampler_min_p_apply on logits)
  if (p_.min_p > 0.0f) {
    float zmax = cand[0].logit;
    for (const Cand& c : cand) zmax = std::max(zmax, c.logit);
    const float thr = zmax + std::log(p_.min_p);
    size_t k = 0;
    for (size_t i = 0; i < cand.size(); ++i)
      if (cand[i].logit >= thr) cand[k++] = cand[i];
    cand.resize(k);
  }
  // 4. temperature softmax over the survivors
  double mx = cand[0].logit;
  if (!sorted)
    for (const Cand& c : cand) mx = std::max<double>(mx, c.logit);
  w.assign(cand.size(), 0.0);
  double sum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) sum += (w[i] = std::exp((static_cast<double>(cand[i].logit) - mx) / p_.temperature));
  return sum;
}

}  // namespace rue::engine
