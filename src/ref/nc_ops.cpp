// Reference math of Mistral 5 Nano (nemochonk); see nc_ops.hpp. Ported from llama.cpp 77ea610b2 (MIT licence,
// Copyright (c) 2023-2026 The ggml authors), same operation order; NOTICE.md lists it. Compiled with -ffp-contract=off:
// every fused multiply-add below is an explicit fmaf, placed where the compiled ggml-cpu of the box fuses.
#include "ref/nc_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

#include "ref/ggml_math.hpp"

namespace rue::ref::nc {

// ggml's MAX / MIN macros (a > b ? a : b): a NaN in `a` yields b, unlike std::max / std::min
static inline float gmax(float a, float b) { return a > b ? a : b; }
static inline float gmin(float a, float b) { return a < b ? a : b; }

// _mm512_reduce_add_ps as GCC implements it: halves 256, 128, then (0+2) + (1+3)
static inline float reduce16(const float* v) {
  float r8[8], r4[4];
  for (int l = 0; l < 8; ++l) r8[l] = v[l] + v[l + 8];
  for (int l = 0; l < 4; ++l) r4[l] = r8[l] + r8[l + 4];
  const float a = r4[0] + r4[2], b = r4[1] + r4[3];
  return a + b;
}

float dot_f32(const float* x, const float* y, size_t n) {
  // vec.cpp ggml_vec_dot_f32, GGML_SIMD path: GGML_F32_STEP 64, GGML_F32_ARR 4, GGML_F32_VEC_FMA
  float acc[4][16];
  std::memset(acc, 0, sizeof(acc));
  const size_t np = n & ~static_cast<size_t>(63);
  size_t i = 0;
  for (; i < np; i += 64)
    for (int j = 0; j < 4; ++j)
      for (int l = 0; l < 16; ++l) acc[j][l] = std::fmaf(x[i + j * 16 + l], y[i + j * 16 + l], acc[j][l]);
  for (int l = 0; l < 16; ++l) {   // GGML_F32_VEC_REDUCE (simd-mappings.h, AVX512): 0+2, 1+3, 0+1
    acc[0][l] = acc[0][l] + acc[2][l];
    acc[1][l] = acc[1][l] + acc[3][l];
    acc[0][l] = acc[0][l] + acc[1][l];
  }
  float sumf = reduce16(acc[0]);
  // leftovers `for (i = np; i < n; ++i) sumf += x[i]*y[i];` as GCC 16 -O3 -march=native compiled it: vector chunks of 16
  // (repeated), then at most one of 8 and one of 4, each as rounded products added in index order; the last (n - np) % 4
  // elements are scalar fused multiply-adds
  while (n - i >= 16) {
    for (int l = 0; l < 16; ++l) sumf = sumf + x[i + l] * y[i + l];
    i += 16;
  }
  if (n - i >= 8) {
    for (int l = 0; l < 8; ++l) sumf = sumf + x[i + l] * y[i + l];
    i += 8;
  }
  if (n - i >= 4) {
    for (int l = 0; l < 4; ++l) sumf = sumf + x[i + l] * y[i + l];
    i += 4;
  }
  for (; i < n; ++i) sumf = std::fmaf(x[i], y[i], sumf);
  return sumf;
}

// ---- norms -----------------------------------------------------------------------------------------------------------

void rms_norm(const float* x, float* y, size_t n, float eps, const float* gamma) { gm::rms_norm(x, y, n, eps, gamma); }

void l2_norm(const float* x, float* y, size_t n, float eps) {
  const float nf = static_cast<float>(n);
  gm::rms_norm(x, y, n, eps / nf);
  const float s = 1.0f / std::sqrt(nf);
  for (size_t i = 0; i < n; ++i) y[i] = y[i] * s;
}

void layer_norm(const float* x, float* y, size_t n, float eps, const float* gamma, const float* beta) {
  double acc = 0.0;   // ggml_vec_sum_f32
  for (size_t i = 0; i < n; ++i) acc += static_cast<double>(x[i]);
  const float sum = static_cast<float>(acc);
  const float mean = sum / static_cast<float>(n);   // float / int64 -> float division
  // ggml_vec_cvar_f32 (vec.cpp 664): 16 lanes of (x - mean)^2 reduced into a double, scalar tail
  double var = 0.0;
  size_t i = 0;
  for (; i + 15 < n; i += 16) {
    float t[16];
    for (int l = 0; l < 16; ++l) {
      const float c = x[i + l] - mean;
      y[i + l] = c;
      t[l] = c * c;
    }
    var += static_cast<double>(reduce16(t));
  }
  for (; i < n; ++i) {
    float c = x[i] - mean;
    y[i] = c;
    c = c * c;
    var += static_cast<double>(c);
  }
  const float variance = static_cast<float>(var / static_cast<double>(n));
  const float scale = 1.0f / std::sqrt(variance + eps);
  for (size_t j = 0; j < n; ++j) y[j] = y[j] * scale;
  if (gamma)
    for (size_t j = 0; j < n; ++j) y[j] = y[j] * gamma[j];
  if (beta)
    for (size_t j = 0; j < n; ++j) y[j] = y[j] + beta[j];
}

// ---- hyper-connection streams -----------------------------------------------------------------------------------------

void hc_read(const float* streams, size_t n_embd, const float read_w[3], const float* norm, float eps, float* out) {
  std::vector<float> sum(n_embd);
  for (size_t e = 0; e < n_embd; ++e) sum[e] = dot_f32(read_w, streams + e * 3, 3);   // mul_mat: src0 row . src1 column
  gm::rms_norm(sum.data(), out, n_embd, eps, norm);
}

void hc_write(float* streams, size_t n_embd, const float mix[9], const float write_w[3], const float* update) {
  for (size_t e = 0; e < n_embd; ++e) {
    float* st = streams + e * 3;
    float nw[3];
    for (int s = 0; s < 3; ++s) {
      const float a = dot_f32(mix + s * 3, st, 3);
      const float b = dot_f32(write_w + s, update + e, 1);
      nw[s] = a + b;
    }
    st[0] = nw[0];
    st[1] = nw[1];
    st[2] = nw[2];
  }
}

// ---- GDP -------------------------------------------------------------------------------------------------------------

void conv4_step(float* conv_state, const float* cur, const float* conv_w, float* out, int channels) {
  for (int c = 0; c < channels; ++c) {
    float* s = conv_state + static_cast<size_t>(c) * 3;
    const float* wc = conv_w + static_cast<size_t>(c) * 4;
    float sum = 0.0f;
    sum = sum + s[0] * wc[0];
    sum = sum + s[1] * wc[1];
    sum = sum + s[2] * wc[2];
    sum = sum + cur[c] * wc[3];
    out[c] = sum;
    s[0] = s[1];
    s[1] = s[2];
    s[2] = cur[c];
  }
}

void delta_update(float* S, const float* q, const float* k, const float* v, float g, float beta, float* out, int d,
                  int rows) {
  const float scale = 1.0f / std::sqrt(static_cast<float>(d));
  const float eg = std::exp(g);
  const size_t dd = static_cast<size_t>(d) * d;
  for (size_t n = 0; n < dd; ++n) S[n] = S[n] * eg;   // ggml_vec_scale_f32 over the whole square state
  std::vector<float> delta(rows);
  for (int j = 0; j < rows; ++j) delta[j] = (v[j] - dot_f32(S + static_cast<size_t>(j) * d, k, d)) * beta;
  for (int j = 0; j < rows; ++j) {   // ggml_vec_mad_f32: fma per element
    float* row = S + static_cast<size_t>(j) * d;
    for (int i = 0; i < d; ++i) row[i] = std::fmaf(k[i], delta[j], row[i]);
  }
  if (q)
    for (int j = 0; j < rows; ++j) out[j] = dot_f32(S + static_cast<size_t>(j) * d, q, d) * scale;
}

void gdp_step(const GdpDims& dm, const GdpWeights& w, float* conv_state, float* state, const GdpIn& in, float* out,
              GdpTrace* tr) {
  const int h = dm.h, d = dm.d, v = dm.v, r = dm.r;
  const int C = dm.channels();
  std::vector<float> conv(C), mixed(C);
  conv4_step(conv_state, in.qkv, w.conv_w, conv.data(), C);
  gm::silu_vec(conv.data(), mixed.data(), static_cast<size_t>(C));   // ggml_silu: one row of `channels` values

  std::vector<float> q(static_cast<size_t>(h) * d), k(static_cast<size_t>(r) * h * d);
  for (int hh = 0; hh < h; ++hh) l2_norm(mixed.data() + hh * d, q.data() + hh * d, d, w.l2_eps);
  const float* kin = mixed.data() + static_cast<size_t>(h) * d;
  for (int i = 0; i < r * h; ++i) l2_norm(kin + static_cast<size_t>(i) * d, k.data() + static_cast<size_t>(i) * d, d, w.l2_eps);
  const float* vin = mixed.data() + static_cast<size_t>(h) * d * (1 + r);   // [step][head][v]

  std::vector<float> beta(static_cast<size_t>(r) * h), g(h);
  for (int i = 0; i < r * h; ++i) beta[i] = gm::sigmoid_s(in.beta_in[i]);
  for (int hh = 0; hh < h; ++hh) {
    float x = gm::softplus_s(in.alpha_in[hh] + w.dt_b[hh]) * w.a[hh];
    if (w.decay_min < 0.0f) x = gmax(gmin(x, 0.0f), w.decay_min);   // ggml_clamp: MAX(MIN(x, max), min)
    g[hh] = x;
  }

  std::vector<float> core(static_cast<size_t>(h) * v), vpad(d), o(d);
  for (int hh = 0; hh < h; ++hh) {
    float* S = state + static_cast<size_t>(hh) * d * d;
    for (int s = 0; s < r; ++s) {
      std::fill(vpad.begin(), vpad.end(), 0.0f);
      std::memcpy(vpad.data(), vin + (static_cast<size_t>(s) * h + hh) * v, sizeof(float) * v);
      const bool last = (s == r - 1);
      delta_update(S, last ? q.data() + hh * d : nullptr, k.data() + (static_cast<size_t>(s) * h + hh) * d, vpad.data(),
                   s == 0 ? g[hh] : 0.0f, beta[static_cast<size_t>(s) * h + hh], o.data(), d, d);
      if (last) std::memcpy(core.data() + static_cast<size_t>(hh) * v, o.data(), sizeof(float) * v);
    }
  }

  // out = rms_norm_per_head(core * silu(wg x)) * ssm_norm
  std::vector<float> sg(static_cast<size_t>(h) * v), gated(static_cast<size_t>(h) * v);
  gm::silu_vec(in.gate_in, sg.data(), sg.size());
  for (size_t i = 0; i < gated.size(); ++i) gated[i] = core[i] * sg[i];
  for (int hh = 0; hh < h; ++hh)
    gm::rms_norm(gated.data() + hh * v, out + hh * v, v, w.rms_eps, w.ssm_norm + hh * v);

  if (tr) {
    if (tr->mixed) std::memcpy(tr->mixed, mixed.data(), sizeof(float) * C);
    if (tr->q) std::memcpy(tr->q, q.data(), sizeof(float) * q.size());
    if (tr->k) std::memcpy(tr->k, k.data(), sizeof(float) * k.size());
    if (tr->beta) std::memcpy(tr->beta, beta.data(), sizeof(float) * beta.size());
    if (tr->g) std::memcpy(tr->g, g.data(), sizeof(float) * g.size());
    if (tr->core) std::memcpy(tr->core, core.data(), sizeof(float) * core.size());
  }
}

// ---- MQA -------------------------------------------------------------------------------------------------------------

// flash_attn_ext_f16_one_chunk over cells [c0, c1) for one query head: running max M, sum S, unnormalised VKQ
void mqa_chunk(const float* q, const uint16_t* k, const uint16_t* v, size_t row_stride, int dim, const float* mask,
               int c0, int c1, float scale, float& M, float& S, float* vkq) {
  std::vector<float> kf(dim);
  M = -INFINITY;
  S = 0.0f;
  for (int i = 0; i < dim; ++i) vkq[i] = 0.0f;
  for (int ic = c0; ic < c1; ++ic) {
    const float mv = mask ? mask[ic] : 0.0f;   // * slope (1 without ALiBi)
    if (mv == -INFINITY) continue;
    const uint16_t* kp = k + static_cast<size_t>(ic) * row_stride;
    for (int i = 0; i < dim; ++i) kf[i] = gm::f16_to_f32(kp[i]);
    float s = gm::dot_f16_f32(kf.data(), q, dim);
    s = s * scale;
    s = s + mv;
    const float Mold = M;
    float ms = 1.0f, vs = 1.0f;
    if (s > M) {
      M = s;
      ms = std::exp(Mold - M);
      for (int i = 0; i < dim; ++i) vkq[i] = vkq[i] * ms;
    } else {
      vs = std::exp(s - M);
    }
    const uint16_t* vp = v + static_cast<size_t>(ic) * row_stride;
    for (int i = 0; i < dim; ++i) vkq[i] = std::fmaf(gm::f16_to_f32(vp[i]), vs, vkq[i]);   // ggml_vec_mad_f16_f32
    S = std::fmaf(S, ms, vs);   // `S = S*ms + vs`: GCC fuses it in the main loop (vfmadd132ss; only the sinks step is not)
  }
}

void mqa_head(const float* q, const uint16_t* k, const uint16_t* v, size_t row_stride, int dim, const float* mask, int n_kv,
              float scale, float* out, int n_chunks) {
  if (n_chunks <= 1) {
    float M, S;
    mqa_chunk(q, k, v, row_stride, dim, mask, 0, n_kv, scale, M, S, out);
    const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
    for (int i = 0; i < dim; ++i) out[i] = out[i] * S_inv;
    return;
  }
  // split-KV path: partials per chunk, merged in chunk order (ggml_flash_attn_ext_reduce_partials; GCC fuses the first
  // product of `a*b + c*d`: fma(a, b, c*d))
  const int chunk = (n_kv + n_chunks - 1) / n_chunks;
  std::vector<float> part(dim), fin(dim, 0.0f);
  float Mf = -INFINITY, Sf = 0.0f;
  for (int c = 0; c < n_chunks; ++c) {
    const int c0 = c * chunk;
    if (c0 >= n_kv) continue;
    const int c1 = std::min(c0 + chunk, n_kv);
    float Mc, Sc;
    mqa_chunk(q, k, v, row_stride, dim, mask, c0, c1, scale, Mc, Sc, part.data());
    if (Sc == 0.0f) continue;
    const float Mn = std::fmax(Mf, Mc);
    const float so = std::exp(Mf - Mn);
    const float sn = std::exp(Mc - Mn);
    for (int i = 0; i < dim; ++i) fin[i] = std::fmaf(fin[i], so, part[i] * sn);
    Sf = std::fmaf(Sf, so, Sc * sn);
    Mf = Mn;
  }
  if (Sf != 0.0f) {
    const float S_inv = 1.0f / Sf;
    for (int i = 0; i < dim; ++i) fin[i] = fin[i] * S_inv;
  }
  std::memcpy(out, fin.data(), sizeof(float) * dim);
}

// ---- lightning indexer ------------------------------------------------------------------------------------------------

void indexer_scores(const float* q, int heads, int dim, const float* keys, int n_kv, const float* w, const float* mask,
                    float* score) {
  for (int c = 0; c < n_kv; ++c) {
    const float* kc = keys + static_cast<size_t>(c) * dim;
    float s = 0.0f;
    for (int hh = 0; hh < heads; ++hh) {
      const float qk = dot_f32(q + static_cast<size_t>(hh) * dim, kc, dim);
      s = std::fmaf(gmax(qk, 0.0f), w[hh], s);
    }
    score[c] = s + (mask ? mask[c] : 0.0f);
  }
}

namespace {
struct CmpDesc {
  const float* data;
  bool operator()(int32_t a, int32_t b) const { return data[a] > data[b]; }
};
}  // namespace

void top_k(const float* x, int n, int k, int32_t* idx) {
  std::vector<int32_t> tmp(n);
  for (int j = 0; j < n; ++j) tmp[j] = j;
  std::partial_sort(tmp.data(), tmp.data() + k, tmp.data() + n, CmpDesc{x});
  std::copy(tmp.data(), tmp.data() + k, idx);
  if (k > 1) std::swap(idx[0], idx[1]);
}

void top_k_mask(const float* mask, int n_kv, const int32_t* picks, int n_picks, float* out) {
  for (int c = 0; c < n_kv; ++c) out[c] = -INFINITY;
  for (int j = 0; j < n_picks; ++j) {
    const int32_t p = picks[j];
    if (p >= 0 && p < n_kv) out[p] = mask ? mask[p] : 0.0f;
  }
}

// ---- router ----------------------------------------------------------------------------------------------------------

void argsort_desc(const float* x, int n, int32_t* idx) {
  for (int j = 0; j < n; ++j) idx[j] = j;
  std::sort(idx, idx + n, CmpDesc{x});
}

void route(const RouterCfg& cfg, const float* logits, const float* bias, int32_t* ids, float* weights) {
  const int n = cfg.n_expert, k = cfg.n_used;
  std::vector<float> probs(n), sel(n);
  for (int i = 0; i < n; ++i) probs[i] = gm::sigmoid_s(logits[i]);
  for (int i = 0; i < n; ++i) sel[i] = bias ? (cfg.bias_on_logits ? logits[i] : probs[i]) + bias[i] : probs[i];
  std::vector<int32_t> order(n);
  argsort_desc(sel.data(), n, order.data());
  for (int j = 0; j < k; ++j) {
    ids[j] = order[j];
    weights[j] = probs[order[j]];
  }
  if (cfg.norm_w) {
    double acc = 0.0;   // ggml_sum_rows -> ggml_vec_sum_f32
    for (int j = 0; j < k; ++j) acc += static_cast<double>(weights[j]);
    float sum = static_cast<float>(acc);
    if (cfg.norm_eps > 0.0f)
      sum = sum * 1.0f + cfg.norm_eps;   // ggml_scale_bias(sum, 1, eps)
    else
      sum = gmax(gmin(sum, INFINITY), 6.103515625e-5f);   // ggml_clamp(sum, 6.103515625e-5, INFINITY)
    for (int j = 0; j < k; ++j) weights[j] = weights[j] / sum;
  }
  if (cfg.scale != 0.0f && cfg.scale != 1.0f)
    for (int j = 0; j < k; ++j) weights[j] = weights[j] * cfg.scale;
}

// ---- FFN -------------------------------------------------------------------------------------------------------------

void relu2_clamp(const float* x, float* y, size_t n, float limit) {
  const float inv = 1.0f / limit;
  for (size_t i = 0; i < n; ++i) {
    float t = x[i];
    if (limit > 0.0f) t = std::tanh(t * inv) * limit;
    t = (t > 0.0f) ? t : 0.0f;
    y[i] = t * t;
  }
}

void DenseF32::mul(const float* x, float* y) const {
  for (int64_t i = 0; i < r; ++i) y[i] = dot_f32(w + i * c, x, static_cast<size_t>(c));
}

void DenseF32Experts::mul(int expert, const float* x, float* y) const {
  const float* we = w + static_cast<int64_t>(expert) * r * c;
  for (int64_t i = 0; i < r; ++i) y[i] = dot_f32(we + i * c, x, static_cast<size_t>(c));
}

void relu2_ffn(const MatVec& up, const MatVec& down, const float* x, float* y, float limit) {
  std::vector<float> u(up.rows());
  up.mul(x, u.data());
  relu2_clamp(u.data(), u.data(), u.size(), limit);
  down.mul(u.data(), y);
}

void latent_moe(const LatentMoe& m, const float* x, const float* routed, float* out, MoeTrace* tr) {
  const int n_used = m.router.n_used;
  std::vector<float> logits(m.gate_inp->rows()), latent(m.latent_down->rows());
  m.gate_inp->mul(routed, logits.data());
  m.latent_down->mul(routed, latent.data());
  std::vector<int32_t> ids(n_used);
  std::vector<float> wts(n_used);
  route(m.router, logits.data(), m.exp_probs_b, ids.data(), wts.data());

  const size_t L = latent.size();
  std::vector<float> up(m.up_exps->rows()), e(L), acc(L);
  for (int j = 0; j < n_used; ++j) {
    m.up_exps->mul(ids[j], latent.data(), up.data());
    relu2_clamp(up.data(), up.data(), up.size(), m.relu_limit);
    m.down_exps->mul(ids[j], up.data(), e.data());
    for (size_t i = 0; i < L; ++i) e[i] = e[i] * wts[j];
    if (j == 0)
      acc = e;
    else
      for (size_t i = 0; i < L; ++i) acc[i] = acc[i] + e[i];
  }
  std::vector<float> ln(L);
  gm::rms_norm(acc.data(), ln.data(), L, m.rms_eps, m.routed_norm);
  std::vector<float> lu(m.latent_up->rows()), sh(m.down_shexp->rows());
  m.latent_up->mul(ln.data(), lu.data());
  relu2_ffn(*m.up_shexp, *m.down_shexp, x, sh.data(), m.relu_limit);
  for (size_t i = 0; i < lu.size(); ++i) out[i] = sh[i] + lu[i];
  if (tr) {
    tr->ids = ids;
    tr->weights = wts;
    tr->latent = acc;
  }
}

}  // namespace rue::ref::nc
