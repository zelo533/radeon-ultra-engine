#include "ref/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#include "ref/ggml_math.hpp"

namespace rue::ref::ops {

void ngram_rows(const PleParams& p, int64_t tok, int64_t prev1, int64_t prev2, int32_t* rows) {
  int64_t ctx[8] = {};
  ctx[0] = tok;
  const int64_t prev[2] = {prev1, prev2};   // s = 1, 2
  bool cut = false;
  for (int s = 1; s < p.n_gram; ++s) {
    const int64_t t = (cut || s > 2) ? -1 : prev[s - 1];
    cut = cut || t < 0 || t == p.eos;
    ctx[s] = cut ? p.eos : t;
  }
  for (int n = 2; n <= p.n_gram; ++n) {
    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * p.mult[0];
    for (int j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * p.mult[j];
    const int base = (n - 2) * p.heads_per_ngram;
    for (int g = 0; g < p.heads_per_ngram; ++g) {
      const int h = base + g;
      rows[h] = static_cast<int32_t>(mixed % p.vocab[h] + p.offset[h]);
    }
  }
}

float rope_theta_scale(float freq_base, int n_dims) { return std::pow(freq_base, -2.0f / static_cast<float>(n_dims)); }

void rope_cache(int64_t pos, int n_dims, float theta_scale, float* cache) {
  float theta = static_cast<float>(pos);
  for (int i = 0; i < n_dims / 2; ++i) {
    // rope_yarn with ext_factor = 0, freq_scale = 1, mscale = 1: cos(theta), sin(theta)
    cache[2 * i + 0] = std::cos(theta);
    cache[2 * i + 1] = std::sin(theta);
    theta *= theta_scale;
  }
}

void rope_apply(float* x, int n_dims, const float* cache) {
  const int half = n_dims / 2;
  for (int i = 0; i < half; ++i) {
    const float c = cache[2 * i], s = cache[2 * i + 1];
    const float x0 = x[i], x1 = x[i + half];
    x[i] = x0 * c - x1 * s;
    x[i + half] = x0 * s + x1 * c;
  }
}

void delta_rule_step(float* S, const float* q, const float* k, const float* v, float g, float beta, float* out, int d) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  const float eg = std::exp(g);
  for (int n = 0; n < d * d; ++n) S[n] = S[n] * eg;
  std::vector<float> delta(d);
  for (int j = 0; j < d; ++j) {
    const float sum = gm::dot_f32(S + static_cast<size_t>(j) * d, k, d);
    delta[j] = (v[j] - sum) * beta;
  }
  for (int j = 0; j < d; ++j) {
    float* row = S + static_cast<size_t>(j) * d;
    for (int i = 0; i < d; ++i) row[i] = std::fmaf(k[i], delta[j], row[i]);
  }
  for (int j = 0; j < d; ++j) out[j] = gm::dot_f32(S + static_cast<size_t>(j) * d, q, d) * scale;
}

void conv4_step(float* state, const float* cur, const float* w, float* out, int channels) {
  for (int c = 0; c < channels; ++c) {
    float* s = state + static_cast<size_t>(c) * 3;
    const float* wc = w + static_cast<size_t>(c) * 4;
    float sum = 0.0f;
    sum += s[0] * wc[0];
    sum += s[1] * wc[1];
    sum += s[2] * wc[2];
    sum += cur[c] * wc[3];
    out[c] = sum;
    s[0] = s[1];
    s[1] = s[2];
    s[2] = cur[c];
  }
}

void conv_ple_step(float* hist, const float* cur, const float* w, float* out, int channels) {
  for (int c = 0; c < channels; ++c) {
    float* h = hist + static_cast<size_t>(c) * 9;
    const float* wc = w + static_cast<size_t>(c) * 4;
    float sum = 0.0f;
    sum += wc[0] * h[0];
    sum += wc[1] * h[3];
    sum += wc[2] * h[6];
    sum += wc[3] * cur[c];
    out[c] = sum;
    for (int j = 0; j < 8; ++j) h[j] = h[j + 1];
    h[8] = cur[c];
  }
}

void topk_desc(const float* x, int n, int k, int32_t* idx) {
  std::vector<int32_t> all(n);
  std::iota(all.begin(), all.end(), 0);
  auto better = [&](int32_t a, int32_t b) {
    const bool na = std::isnan(x[a]), nb = std::isnan(x[b]);
    if (na != nb) return nb;           // a real number beats NaN
    if (na && nb) return a < b;
    if (x[a] != x[b]) return x[a] > x[b];
    return a < b;
  };
  if (k > n) k = n;
  std::partial_sort(all.begin(), all.begin() + k, all.end(), better);
  for (int i = 0; i < k; ++i) idx[i] = all[i];
}

void index_scores(const float* q, const float* pool, int nv, float* score) {
  const float w = 1.0f / std::sqrt(128.0f);
  for (int b = 0; b < nv; ++b) {
    float s = 0.0f;
    for (int h = 0; h < 4; ++h) {
      const float qk = gm::dot_f32(q + h * 128, pool + static_cast<size_t>(b) * 128, 128);
      s += std::max(qk, 0.0f) * w;
    }
    score[b] = s;
  }
}

std::vector<int32_t> select_blocks(const float* score, int nv, int budget) {
  std::vector<int32_t> picks;
  if (nv <= budget) {
    picks.resize(nv);
    for (int i = 0; i < nv; ++i) picks[i] = i;
    return picks;
  }
  picks.resize(budget);
  topk_desc(score, nv, budget, picks.data());
  std::sort(picks.begin(), picks.end());
  return picks;
}

std::vector<int32_t> attended_cells(const std::vector<int32_t>& picks, int nv, int r) {
  std::vector<int32_t> cells;
  cells.reserve(picks.size() * 4 + 4);
  for (int b : picks)
    for (int j = 0; j < 4; ++j) cells.push_back(4 * b + j);
  for (int t = r; t >= 4 * nv; --t) cells.push_back(t);
  return cells;
}

void flash_head(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int kv_head, const int32_t* cells, int n_cells,
                float scale, float* out) {
  float vkq[256], kf[256];
  float S = 0.0f, M = -INFINITY;
  for (int i = 0; i < 256; ++i) vkq[i] = 0.0f;
  for (int ci = 0; ci < n_cells; ++ci) {
    const size_t cell = static_cast<size_t>(cells[ci]);
    const uint16_t* kp = k_cache + cell * 512 + static_cast<size_t>(kv_head) * 256;
    for (int i = 0; i < 256; ++i) kf[i] = gm::f16_to_f32(kp[i]);
    float s = gm::dot_f16_f32(kf, q, 256);   // q stays float32: this build's F16 vec_dot_type is F32
    s = s * scale;
    const float Mold = M;
    float ms = 1.0f, vs = 1.0f;
    if (s > M) {
      M = s;
      ms = std::exp(Mold - M);
      for (int i = 0; i < 256; ++i) vkq[i] = vkq[i] * ms;
    } else {
      vs = std::exp(s - M);
    }
    const uint16_t* vp = v_cache + cell * 512 + static_cast<size_t>(kv_head) * 256;
    for (int i = 0; i < 256; ++i) vkq[i] = std::fmaf(gm::f16_to_f32(vp[i]), vs, vkq[i]);
    S = S * ms + vs;
  }
  const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
  for (int i = 0; i < 256; ++i) out[i] = vkq[i] * S_inv;
}

}  // namespace rue::ref::ops
