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
  struct Cand {
    float logit;
    int32_t id;
  };
  auto before = [](const Cand& a, const Cand& b) { return a.logit > b.logit || (a.logit == b.logit && a.id < b.id); };
  std::vector<Cand> cand;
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
  // 4. temperature softmax over the survivors
  double mx = cand[0].logit;
  if (!sorted)
    for (const Cand& c : cand) mx = std::max<double>(mx, c.logit);
  std::vector<double> w(cand.size());
  double sum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) sum += (w[i] = std::exp((static_cast<double>(cand[i].logit) - mx) / p_.temperature));
  // 5. draw
  const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0) * sum;
  double cum = 0.0;
  for (size_t i = 0; i < cand.size(); ++i) {
    cum += w[i];
    if (cum > u) return cand[i].id;
  }
  return cand.back().id;
}

}  // namespace rue::engine
