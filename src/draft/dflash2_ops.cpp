// Pieces of the DFlash2 drafter reference. Arithmetic follows ggml's CPU backend (llama.cpp b344b48, MIT); see dflash2.hpp.
#pragma GCC optimize("fp-contract=off")
#include "draft/dflash2_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "common/common.hpp"
#include "ref/ggml_math.hpp"
#include "ref/ops.hpp"
#include "ref/threads.hpp"

namespace rue::draft::ops {

namespace gm = rue::ref::gm;

void matmul(const Mat& W, const float* x, int rows, float* y, rue::ref::ThreadPool* pool, bool bf16_act) {
  const int64_t k = W.k, n = W.n;
  gm::ActFmt fmt = gm::act_format(W.type);
  const bool float_act = W.type == gguf::Type::BF16 && !bf16_act;
  if (float_act) fmt = gm::ActFmt::F32;
  std::vector<gm::BlockQ8_0> q8;
  std::vector<gm::BlockQ8_K> k8;
  std::vector<uint16_t> bf;
  size_t per = 0;
  if (fmt == gm::ActFmt::Q8_0) { per = static_cast<size_t>(k / 32); q8.resize(per * rows); }
  else if (fmt == gm::ActFmt::Q8_K) { per = static_cast<size_t>(k / 256); k8.resize(per * rows); }
  else if (fmt == gm::ActFmt::BF16) { per = static_cast<size_t>(k); bf.resize(per * rows); }
  std::vector<gm::ActBufs> act(rows);
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + static_cast<size_t>(r) * k;
    act[r].x = xr;
    act[r].n = static_cast<size_t>(k);
    if (fmt == gm::ActFmt::Q8_0) { gm::quantize_q8_0(xr, q8.data() + per * r, k); act[r].q8_0 = q8.data() + per * r; }
    else if (fmt == gm::ActFmt::Q8_K) { gm::quantize_q8_K(xr, k8.data() + per * r, k); act[r].q8_k = k8.data() + per * r; }
    else if (fmt == gm::ActFmt::BF16) { gm::quantize_bf16(xr, bf.data() + per * r, k); act[r].bf16 = bf.data() + per * r; }
  }
  auto work = [&](size_t b, size_t e) {
    std::vector<float> wf(float_act ? static_cast<size_t>(k) : 0);
    for (size_t o = b; o < e; ++o) {
      const uint8_t* wrow = W.data + o * W.row_bytes;
      if (float_act) {
        for (int64_t i = 0; i < k; ++i) wf[i] = gm::bf16_to_f32(reinterpret_cast<const uint16_t*>(wrow)[i]);
        for (int r = 0; r < rows; ++r) y[static_cast<size_t>(r) * n + o] = gm::dot_f32(wf.data(), act[r].x, static_cast<size_t>(k));
        continue;
      }
      for (int r = 0; r < rows; ++r) y[static_cast<size_t>(r) * n + o] = gm::vec_dot(W.type, wrow, act[r], static_cast<size_t>(k));
    }
  };
  if (pool) {
    size_t chunk = static_cast<size_t>(std::max<int64_t>(1, std::min<int64_t>(256, n / (pool->size() * 8))));
    pool->parallel_for(static_cast<size_t>(n), chunk, work);
  } else {
    work(0, static_cast<size_t>(n));
  }
}

void rms_rows(const float* x, float* y, int rows, int n_per_row, float eps, const float* gamma) {
  for (int r = 0; r < rows; ++r)
    gm::rms_norm(x + static_cast<size_t>(r) * n_per_row, y + static_cast<size_t>(r) * n_per_row, static_cast<size_t>(n_per_row), eps, gamma);
}

void dyn_conv(const float* x, const float* dyn, const float* base, int side, int rows, int n_embd, int kernel, int group_size, float* out) {
  const int groups = n_embd / group_size;
  const int n_taps = std::min(kernel, rows);
  for (int t = 0; t < rows; ++t) {
    const float* d = dyn + static_cast<size_t>(t) * (2 * kernel * groups) + static_cast<size_t>(side) * kernel * groups;
    for (int c = 0; c < n_embd; ++c) {
      const int g = c / group_size;
      float acc = 0.0f;
      for (int tap = 0; tap < n_taps; ++tap) {
        const float w = d[tap * groups + g] + base[static_cast<size_t>(c) + static_cast<size_t>(n_embd) * (tap + kernel * side)];
        const float v = (t - tap >= 0) ? x[static_cast<size_t>(t - tap) * n_embd + c] : 0.0f;
        const float term = w * v;
        acc = tap == 0 ? term : acc + term;
      }
      out[static_cast<size_t>(t) * n_embd + c] = acc;
    }
  }
}

void rope_heads(float* x, int heads, int head_dim, int64_t pos, float base) {
  std::vector<float> cache(static_cast<size_t>(head_dim));
  rue::ref::ops::rope_cache(pos, head_dim, rue::ref::ops::rope_theta_scale(base, head_dim), cache.data());
  for (int h = 0; h < heads; ++h) rue::ref::ops::rope_apply(x + static_cast<size_t>(h) * head_dim, head_dim, cache.data());
}

void attn_head(const float* q, const float* const* k_rows, const float* const* v_rows, int n_cells, int head_dim, float scale, float* out) {
  std::vector<float> vkq(head_dim, 0.0f);
  float S = 0.0f, M = -INFINITY;
  for (int ci = 0; ci < n_cells; ++ci) {
    float s = gm::dot_f16_f32(k_rows[ci], q, static_cast<size_t>(head_dim));
    s = s * scale;
    const float Mold = M;
    float ms = 1.0f, vs = 1.0f;
    if (s > M) {
      M = s;
      ms = std::exp(Mold - M);
      for (int i = 0; i < head_dim; ++i) vkq[i] = vkq[i] * ms;
    } else {
      vs = std::exp(s - M);
    }
    const float* vp = v_rows[ci];
    for (int i = 0; i < head_dim; ++i) vkq[i] = std::fmaf(vp[i], vs, vkq[i]);
    S = S * ms + vs;
  }
  const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
  for (int i = 0; i < head_dim; ++i) out[i] = vkq[i] * S_inv;
}

void selector_walk(const int32_t* cand, const float* score, int rows, int K, int32_t* choice, int32_t* token, float* conf) {
  int pred = 0;
  for (int r = 1; r < rows; ++r) {
    const float* s = score + (static_cast<size_t>(r) * K + static_cast<size_t>(pred)) * K;
    int best = 0;
    for (int b = 1; b < K; ++b)
      if (s[b] > s[best]) best = b;
    float sum = 0.0f;
    for (int b = 0; b < K; ++b) sum += std::exp((s[b] - s[best]) / 1.0f);
    choice[r] = best;
    token[r] = cand[static_cast<size_t>(r) * K + best];
    conf[r] = 1.0f / sum;
    pred = best;
  }
}

}  // namespace rue::draft::ops
