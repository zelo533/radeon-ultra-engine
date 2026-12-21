// oracle_ncops: runs the CPU ggml operations of llama.cpp's nemochonk graph (Mistral 5 Nano) on seeded pseudo-random inputs
// and writes them with their results as small fixture files, the golden values of src/ref/nc_ops (unit test nc_ops).
// Needs no model: every graph below is built from ggml calls copied from src/models/nemochonk.cpp and src/llama-graph.cpp
// of the m5n llama.cpp tree (commit 77ea610b2) with small shapes, the projections replaced by input tensors.
//
//   oracle_ncops OUT_DIR        (CPU only, a few seconds; build with tools/oracle/oracle_ncops.sh)
//
// File format (little endian), one file per case: "NCF1", then records { u32 name_len, name, u32 type (0 = f32, 1 = i32,
// 2 = f16 bits), u64 count, data }. src/ref/nc_ops_test.cpp reads them.
#include "ggml.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

[[noreturn]] void die(const char* m) {
  std::fprintf(stderr, "oracle_ncops: %s\n", m);
  std::exit(2);
}

struct Writer {
  FILE* f;
  explicit Writer(const std::string& path) : f(std::fopen(path.c_str(), "wb")) {
    if (!f) die(("cannot write " + path).c_str());
    std::fwrite("NCF1", 1, 4, f);
  }
  ~Writer() { std::fclose(f); }
  void rec(const char* name, uint32_t type, const void* data, uint64_t count, size_t esize) {
    const uint32_t nl = static_cast<uint32_t>(std::strlen(name));
    std::fwrite(&nl, 4, 1, f);
    std::fwrite(name, 1, nl, f);
    std::fwrite(&type, 4, 1, f);
    std::fwrite(&count, 8, 1, f);
    std::fwrite(data, esize, count, f);
  }
  void f32(const char* n, const std::vector<float>& v) { rec(n, 0, v.data(), v.size(), 4); }
  void f32(const char* n, const ggml_tensor* t) { rec(n, 0, t->data, ggml_nelements(t), 4); }
  void i32(const char* n, const std::vector<int32_t>& v) { rec(n, 1, v.data(), v.size(), 4); }
  void i32(const char* n, const ggml_tensor* t) { rec(n, 1, t->data, ggml_nelements(t), 4); }
  void f16(const char* n, const std::vector<uint16_t>& v) { rec(n, 2, v.data(), v.size(), 2); }
  void f16(const char* n, const ggml_tensor* t) { rec(n, 2, t->data, ggml_nelements(t), 2); }
};

std::mt19937 rng(20261218);
float uni(float a, float b) { return std::uniform_real_distribution<float>(a, b)(rng); }
std::vector<float> uvec(size_t n, float a, float b) {
  std::vector<float> v(n);
  for (auto& x : v) x = uni(a, b);
  return v;
}
std::vector<uint16_t> to_f16(const std::vector<float>& v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = ggml_fp32_to_fp16(v[i]);
  return o;
}

struct Ctx {
  ggml_context* c;
  explicit Ctx(size_t mb) {
    ggml_init_params p = {mb << 20, nullptr, false};
    c = ggml_init(p);
    if (!c) die("ggml_init");
  }
  ~Ctx() { ggml_free(c); }
  ggml_tensor* in(ggml_type t, std::initializer_list<int64_t> ne, const void* data) {
    int64_t n[4] = {1, 1, 1, 1};
    int i = 0;
    for (auto x : ne) n[i++] = x;
    ggml_tensor* x = ggml_new_tensor(c, t, i, n);
    std::memcpy(x->data, data, ggml_nbytes(x));
    return x;
  }
  ggml_tensor* f32(std::initializer_list<int64_t> ne, const std::vector<float>& v) { return in(GGML_TYPE_F32, ne, v.data()); }
  ggml_tensor* f16(std::initializer_list<int64_t> ne, const std::vector<uint16_t>& v) { return in(GGML_TYPE_F16, ne, v.data()); }
  void run(std::initializer_list<ggml_tensor*> outs, int threads = 1) {
    ggml_cgraph* gf = ggml_new_graph_custom(c, 4096, false);
    for (auto* t : outs) ggml_build_forward_expand(gf, t);
    if (ggml_graph_compute_with_ctx(c, gf, threads) != GGML_STATUS_SUCCESS) die("graph compute failed");
  }
};

// ---- vec_dot_f32 through mul_mat (one column: never llamafile's sgemm, which needs n >= 2) ------------------------------
void case_dot(const std::string& dir) {
  Ctx g(64);
  const int NMAX = 130;
  std::vector<float> xs, ys, res;
  std::vector<ggml_tensor*> outs;
  for (int n = 1; n <= NMAX; ++n) {
    auto x = uvec(n, -1, 1), y = uvec(n, -1, 1);
    xs.insert(xs.end(), x.begin(), x.end());
    ys.insert(ys.end(), y.begin(), y.end());
    outs.push_back(ggml_mul_mat(g.c, g.f32({n, 1}, x), g.f32({n, 1}, y)));
  }
  ggml_cgraph* gf = ggml_new_graph_custom(g.c, 4096, false);
  for (auto* t : outs) ggml_build_forward_expand(gf, t);
  if (ggml_graph_compute_with_ctx(g.c, gf, 1) != GGML_STATUS_SUCCESS) die("dot");
  for (auto* t : outs) res.push_back(((float*) t->data)[0]);
  Writer w(dir + "/dot.bin");
  w.f32("x", xs);
  w.f32("y", ys);
  w.f32("dot", res);
}

// ---- hyper-connection read / write (nemochonk.cpp build_trunk 219-227) ----------------------------------------------------
void case_hc(const std::string& dir) {
  Ctx g(16);
  const int E = 200, T = 2;
  auto streams = uvec(3 * E * T, -2, 2);
  std::vector<float> read_w = {uni(0, 1), uni(0, 1), uni(0, 1)};
  auto norm = uvec(E, 0.5f, 1.5f);
  auto mix_a = uvec(9, -1, 1);
  std::vector<float> mix_b(9, 0.0f);
  for (int s = 0; s < 3; ++s) mix_b[s * 3 + s] = 1.0f - 0.1f * uni(0, 1);
  std::vector<float> write_w = {uni(0, 2), uni(0, 2), uni(0, 2)};
  auto update = uvec(E * T, -3, 3);

  ggml_tensor* st = g.f32({3, E * T}, streams);
  ggml_tensor* sum = ggml_mul_mat(g.c, g.f32({3}, read_w), st);
  ggml_tensor* rd = ggml_mul(g.c, ggml_rms_norm(g.c, ggml_reshape_2d(g.c, sum, E, T), 1e-5f), g.f32({E}, norm));
  ggml_tensor* wv = ggml_reshape_2d(g.c, g.f32({3}, write_w), 1, 3);
  ggml_tensor* u = ggml_reshape_2d(g.c, g.f32({E, T}, update), 1, E * T);
  ggml_tensor* wa = ggml_add(g.c, ggml_mul_mat(g.c, g.f32({3, 3}, mix_a), st), ggml_mul_mat(g.c, wv, u));
  ggml_tensor* wb = ggml_add(g.c, ggml_mul_mat(g.c, g.f32({3, 3}, mix_b), st), ggml_mul_mat(g.c, wv, u));
  g.run({rd, wa, wb});
  Writer w(dir + "/hc.bin");
  w.f32("streams", streams);
  w.f32("read_w", read_w);
  w.f32("norm", norm);
  w.f32("mix_a", mix_a);
  w.f32("mix_b", mix_b);
  w.f32("write_w", write_w);
  w.f32("update", update);
  w.f32("read_out", rd);
  w.f32("write_a", wa);
  w.f32("write_b", wb);
}

// ---- GDP mixer (nemochonk.cpp build_gdp 354-405, delta-net-base.cpp build_conv_state / build_delta_net) --------------------
void case_gdp(const std::string& dir) {
  Ctx g(64);
  const int h = 2, d = 128, v = 64, r = 3, T = 3;
  const int C = h * (d + r * (d + v));
  auto qkv = uvec(static_cast<size_t>(C) * T, -2, 2);
  auto conv_state = uvec(static_cast<size_t>(C) * 3, -2, 2);
  auto conv_w = uvec(static_cast<size_t>(C) * 4, -0.8f, 0.8f);
  auto beta_in = uvec(h * r * T, -3, 3);
  auto alpha_in = uvec(h * T, -3, 3);
  auto dt_b = uvec(h, -1, 1);
  std::vector<float> a(h);
  for (auto& x : a) x = -std::exp(uni(-1, 2));
  auto gate_in = uvec(h * v * T, -3, 3);
  auto ssm_norm = uvec(h * v, 0.5f, 1.5f);
  std::vector<float> state(static_cast<size_t>(d) * d * h, 0.0f);
  for (int hh = 0; hh < h; ++hh)
    for (int j = 0; j < v; ++j)
      for (int i = 0; i < d; ++i) state[(static_cast<size_t>(hh) * d + j) * d + i] = uni(-0.3f, 0.3f);

  // build_conv_state: concat(conv states [3, C], transpose(qkv) [T, C]) along dim 0; the new state is the last 3 columns
  ggml_tensor* tq = ggml_cont(g.c, ggml_transpose(g.c, g.f32({C, T}, qkv)));
  ggml_tensor* cx = ggml_concat(g.c, g.f32({3, C}, conv_state), tq, 0);
  ggml_tensor* new_conv = ggml_cont(g.c, ggml_view_2d(g.c, cx, 3, C, cx->nb[1], T * ggml_element_size(cx)));
  cx = ggml_reshape_3d(g.c, cx, 3 + T, C, 1);
  ggml_tensor* mixed = ggml_silu(g.c, ggml_ssm_conv(g.c, cx, g.f32({4, C}, conv_w)));
  const int64_t n_tokens = T;
  auto part = [&](int64_t offset, int64_t width, int64_t steps) {
    return ggml_view_4d(g.c, mixed, width, h, steps, n_tokens, width * mixed->nb[0], width * h * mixed->nb[0], mixed->nb[1],
                        offset * mixed->nb[0]);
  };
  auto l2 = [&](ggml_tensor* x, float eps) {   // build_gdn_l2_norm
    const float n = x->ne[0];
    return ggml_scale(g.c, ggml_rms_norm(g.c, x, eps / n), 1.0f / sqrtf(n));
  };
  ggml_tensor* q = l2(part(0, d, 1), 1e-6f);
  ggml_tensor* k = l2(part(h * d, d, r), 1e-6f);
  ggml_tensor* value = part(h * d * (1 + r), v, r);
  ggml_tensor* beta = ggml_sigmoid(g.c, g.f32({h * r, T}, beta_in));
  ggml_tensor* gg = ggml_softplus(g.c, ggml_add(g.c, g.f32({h, T}, alpha_in), g.f32({h}, dt_b)));
  gg = ggml_mul(g.c, gg, g.f32({h}, a));
  ggml_tensor* g_clamp = ggml_clamp(g.c, gg, -0.3f, 0.0f);
  ggml_tensor* qp = ggml_pad_ext(g.c, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
  ggml_tensor* gp = ggml_pad(g.c, ggml_reshape_3d(g.c, gg, h, 1, n_tokens), 0, r - 1, 0, 0);
  ggml_tensor* vp = ggml_pad(g.c, value, d - v, 0, 0, 0);
  ggml_tensor* st = g.f32({d, d, h, 1}, state);
  ggml_tensor* out = ggml_gated_delta_net_ext(g.c, ggml_reshape_4d(g.c, qp, d, h, T * r, 1), ggml_reshape_4d(g.c, k, d, h, T * r, 1),
                                              ggml_reshape_4d(g.c, vp, d, h, T * r, 1), ggml_reshape_4d(g.c, gp, 1, h, T * r, 1),
                                              ggml_reshape_4d(g.c, beta, 1, h, T * r, 1), st, nullptr, nullptr, nullptr, nullptr, false);
  ggml_tensor* attn = ggml_view_3d(g.c, out, d, h, T * r, d * sizeof(float), d * h * sizeof(float), 0);
  ggml_tensor* new_state = ggml_cont(g.c, ggml_view_1d(g.c, out, static_cast<int64_t>(d) * d * h,
                                                       static_cast<size_t>(d) * h * T * r * sizeof(float)));
  ggml_tensor* core = ggml_view_3d(g.c, attn, v, h, n_tokens, attn->nb[1], r * attn->nb[2], (r - 1) * attn->nb[2]);
  core = ggml_cont_2d(g.c, core, v * h, n_tokens);
  ggml_tensor* o = ggml_mul(g.c, core, ggml_silu(g.c, g.f32({h * v, T}, gate_in)));
  o = ggml_rms_norm(g.c, ggml_reshape_3d(g.c, o, v, h, n_tokens), 1e-5f);
  o = ggml_mul(g.c, ggml_reshape_2d(g.c, o, v * h, n_tokens), g.f32({h * v}, ssm_norm));
  g.run({new_conv, mixed, q, k, beta, gg, g_clamp, new_state, core, o});

  Writer w(dir + "/gdp.bin");
  w.f32("qkv", qkv);
  w.f32("conv_state", conv_state);
  w.f32("conv_w", conv_w);
  w.f32("beta_in", beta_in);
  w.f32("alpha_in", alpha_in);
  w.f32("dt_b", dt_b);
  w.f32("a", a);
  w.f32("gate_in", gate_in);
  w.f32("ssm_norm", ssm_norm);
  w.f32("state", state);
  w.f32("new_conv", new_conv);
  w.f32("mixed", mixed);
  w.f32("q", q);
  w.f32("k", k);
  w.f32("beta", beta);
  w.f32("g", gg);
  w.f32("g_clamp", g_clamp);
  w.f32("new_state", new_state);
  w.f32("core", core);
  w.f32("out", o);
}

// ---- lightning indexer + top-k + top-k mask (nemochonk.cpp build_indexer_mask 321-352), LayerNorm -----------------------
void case_indexer(const std::string& dir) {
  Ctx g(64);
  const int heads = 4, dim = 64, n_kv = 2300, T = 2, K = 2048;
  // correlated heads: q_h = base + noise, so about half of the cells score exactly 0 after the ReLU (ties for top-k)
  std::vector<float> q(static_cast<size_t>(heads) * dim * T);
  for (int t = 0; t < T; ++t) {
    auto base = uvec(dim, -1, 1);
    for (int hh = 0; hh < heads; ++hh)
      for (int i = 0; i < dim; ++i) q[(static_cast<size_t>(t) * heads + hh) * dim + i] = base[i] + uni(-0.15f, 0.15f);
  }
  auto keysf = uvec(static_cast<size_t>(n_kv) * dim, -1, 1);
  for (int c = 0; c < 20; ++c)   // equal rows: equal scores
    std::memcpy(&keysf[static_cast<size_t>(1000 + c) * dim], &keysf[static_cast<size_t>(10 + c) * dim], dim * sizeof(float));
  auto keys = to_f16(keysf);
  auto wraw = uvec(heads * T, 0.2f, 2.0f);
  std::vector<float> maskf(static_cast<size_t>(n_kv) * T, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int c = 2200 + 40 * t; c < n_kv; ++c) maskf[static_cast<size_t>(t) * n_kv + c] = -INFINITY;
    for (int c = 7; c < 2200; c += 97) maskf[static_cast<size_t>(t) * n_kv + c] = -INFINITY;
  }
  auto mask = to_f16(maskf);

  ggml_tensor* tq = g.f32({dim, heads, T, 1}, q);
  ggml_tensor* tk = g.f16({dim, 1, n_kv, 1}, keys);
  ggml_tensor* tw = ggml_scale(g.c, g.f32({heads, T}, wraw), 1.0f / sqrtf(float(dim * heads)));
  tw = ggml_reshape_4d(g.c, tw, heads, T, 1, 1);
  ggml_tensor* tm = g.f16({n_kv, T, 1, 1}, mask);
  ggml_tensor* scores = ggml_lightning_indexer(g.c, tq, tk, tw, tm);
  ggml_tensor* topk = ggml_top_k(g.c, scores, K);
  ggml_tensor* kmask = ggml_top_k_mask(g.c, tm, topk, nullptr, nullptr, nullptr);

  // LayerNorm (build_norm LLM_NORM: norm, mul, add) on rows of 128 (the indexer's k and q) and 77 (scalar tail of cvar)
  auto ln_a = uvec(128 * 2, -3, 3), ln_b = uvec(77 * 3, -3, 3);
  for (auto& x : ln_a) x += 1.5f;
  auto ga = uvec(128, 0.5f, 1.5f), ba = uvec(128, -0.5f, 0.5f), gb = uvec(77, 0.5f, 1.5f), bb = uvec(77, -0.5f, 0.5f);
  ggml_tensor* la = ggml_add(g.c, ggml_mul(g.c, ggml_norm(g.c, g.f32({128, 2}, ln_a), 1e-6f), g.f32({128}, ga)), g.f32({128}, ba));
  ggml_tensor* lb = ggml_add(g.c, ggml_mul(g.c, ggml_norm(g.c, g.f32({77, 3}, ln_b), 1e-6f), g.f32({77}, gb)), g.f32({77}, bb));
  g.run({tw, scores, topk, kmask, la, lb});

  Writer w(dir + "/indexer.bin");
  w.f32("q", q);
  w.f16("keys", keys);
  w.f32("w_raw", wraw);
  w.f32("w", tw);
  w.f16("mask", mask);
  w.f32("scores", scores);
  w.i32("topk", topk);
  w.f16("kmask", kmask);
  w.f32("ln_a_x", ln_a);
  w.f32("ln_a_g", ga);
  w.f32("ln_a_b", ba);
  w.f32("ln_a_y", la);
  w.f32("ln_b_x", ln_b);
  w.f32("ln_b_g", gb);
  w.f32("ln_b_b", bb);
  w.f32("ln_b_y", lb);
}

// ---- router (llama-graph.cpp build_moe_ffn: sigmoid, selection bias, argsort_top_k, get_rows, norm, scale) ----------------
void case_router(const std::string& dir) {
  Ctx g(32);
  const int NE = 512, K = 10, R = 6;
  std::vector<float> logits(static_cast<size_t>(NE) * R);
  for (auto& x : logits) x = std::normal_distribution<float>(0.0f, 2.0f)(rng);
  for (int i = 0; i < 40; ++i) logits[1 * NE + i * 7] = 4.0f;            // row 1: 40 equal leaders
  for (int i = 0; i < NE; ++i) logits[2 * NE + i] = 0.25f;               // row 2: all equal
  for (int i = 0; i < NE; ++i) logits[3 * NE + i] = -30.0f + uni(-1, 1);   // row 3: tiny weights, the sum clamp
  for (int i = 0; i < 64; ++i) logits[4 * NE + i * 8] = logits[4 * NE + 3];   // row 4: ties at random value
  auto bias_s = uvec(NE, -0.05f, 0.05f);
  auto bias_l = uvec(NE, -0.5f, 0.5f);
  for (int i = 0; i < 16; ++i) { bias_s[i * 32] = 0.0f; bias_l[i * 32] = 0.0f; }

  Writer w(dir + "/router.bin");
  w.f32("logits", logits);
  w.f32("bias_s", bias_s);
  w.f32("bias_l", bias_l);
  struct Cfg { const char* tag; bool on_logits; float eps; bool bias; };
  const Cfg cfgs[] = {{"score", false, 0.0f, true}, {"logit", true, 0.0f, true}, {"score_eps", false, 1e-6f, true},
                      {"nobias", false, 0.0f, false}};
  for (const Cfg& cfg : cfgs) {
    ggml_tensor* lg = g.f32({NE, R}, logits);
    ggml_tensor* probs = ggml_sigmoid(g.c, lg);
    ggml_tensor* sel = probs;
    if (cfg.bias) sel = ggml_add(g.c, cfg.on_logits ? lg : probs, g.f32({NE}, cfg.on_logits ? bias_l : bias_s));
    ggml_tensor* ids = ggml_argsort_top_k(g.c, sel, K);
    ggml_tensor* wts = ggml_get_rows(g.c, ggml_reshape_3d(g.c, probs, 1, NE, R), ids);
    wts = ggml_reshape_2d(g.c, wts, K, R);
    ggml_tensor* sum = ggml_sum_rows(g.c, wts);
    sum = cfg.eps > 0.0f ? ggml_scale_bias(g.c, sum, 1.0f, cfg.eps) : ggml_clamp(g.c, sum, 6.103515625e-5, INFINITY);
    wts = ggml_div(g.c, wts, sum);
    wts = ggml_scale(g.c, wts, 3.16f);
    ids = ggml_cont(g.c, ids);
    g.run({ids, wts});
    w.i32((std::string("ids_") + cfg.tag).c_str(), ids);
    w.f32((std::string("w_") + cfg.tag).c_str(), wts);
  }
}

// ---- latent MoE + shared expert + relu^2 clamp (nemochonk.cpp build_moe 296-319, llama-graph.cpp build_moe_ffn/build_ffn) -
void case_ffn(const std::string& dir) {
  const int E = 150, FS = 97, L = 70, NX = 8, FX = 45, K = 3, T = 2;
  const float lim = 16.0f;
  auto gate_inp = uvec(static_cast<size_t>(NX) * E, -0.3f, 0.3f);
  auto exp_b = uvec(NX, -0.05f, 0.05f);
  auto latent_down = uvec(static_cast<size_t>(L) * E, -0.5f, 0.5f);
  auto up_exps = uvec(static_cast<size_t>(NX) * FX * L, -0.5f, 0.5f);
  auto down_exps = uvec(static_cast<size_t>(NX) * L * FX, -0.2f, 0.2f);
  auto routed_norm = uvec(L, 0.5f, 1.5f);
  auto latent_up = uvec(static_cast<size_t>(E) * L, -0.5f, 0.5f);
  auto up_sh = uvec(static_cast<size_t>(FS) * E, -0.5f, 0.5f);
  auto down_sh = uvec(static_cast<size_t>(E) * FS, -0.2f, 0.2f);
  auto xs = uvec(static_cast<size_t>(E) * T, -4, 4), routed = uvec(static_cast<size_t>(E) * T, -4, 4);

  std::vector<float> outs, moes, shs;
  std::vector<int32_t> idss;
  std::vector<float> wss;
  auto relu2 = [&](ggml_context* c, ggml_tensor* x) {   // build_relu_clamp + ggml_sqr
    x = ggml_scale(c, ggml_tanh(c, ggml_scale(c, x, 1.0f / lim)), lim);
    return ggml_sqr(c, ggml_relu(c, x));
  };
  for (int t = 0; t < T; ++t) {   // one token per graph: one column, so mul_mat never takes llamafile's sgemm
    Ctx g(32);
    std::vector<float> x(xs.begin() + t * E, xs.begin() + (t + 1) * E), rt(routed.begin() + t * E, routed.begin() + (t + 1) * E);
    ggml_tensor* tx = g.f32({E, 1}, x);
    ggml_tensor* tr = g.f32({E, 1}, rt);
    ggml_tensor* logits = ggml_mul_mat(g.c, g.f32({E, NX}, gate_inp), tr);
    ggml_tensor* latent = ggml_mul_mat(g.c, g.f32({E, L}, latent_down), tr);
    ggml_tensor* probs = ggml_sigmoid(g.c, logits);
    ggml_tensor* sel = ggml_add(g.c, probs, g.f32({NX}, exp_b));
    ggml_tensor* ids = ggml_argsort_top_k(g.c, sel, K);
    ggml_tensor* wts = ggml_get_rows(g.c, ggml_reshape_3d(g.c, probs, 1, NX, 1), ids);
    wts = ggml_reshape_2d(g.c, wts, K, 1);
    wts = ggml_div(g.c, wts, ggml_clamp(g.c, ggml_sum_rows(g.c, wts), 6.103515625e-5, INFINITY));
    wts = ggml_reshape_3d(g.c, wts, 1, K, 1);
    wts = ggml_scale(g.c, wts, 3.16f);
    ggml_tensor* cur = ggml_reshape_3d(g.c, latent, L, 1, 1);
    ggml_tensor* up = ggml_mul_mat_id(g.c, g.f32({L, FX, NX}, up_exps), cur, ids);
    ggml_tensor* ex = ggml_mul_mat_id(g.c, g.f32({FX, L, NX}, down_exps), relu2(g.c, up), ids);
    ex = ggml_mul(g.c, ex, wts);
    ggml_tensor* moe = ggml_view_2d(g.c, ex, L, 1, ex->nb[2], 0);
    for (int i = 1; i < K; ++i) moe = ggml_add(g.c, moe, ggml_view_2d(g.c, ex, L, 1, ex->nb[2], i * ex->nb[1]));
    ggml_tensor* ln = ggml_mul(g.c, ggml_rms_norm(g.c, moe, 1e-5f), g.f32({L}, routed_norm));
    ggml_tensor* lu = ggml_mul_mat(g.c, g.f32({L, E}, latent_up), ln);
    ggml_tensor* sh = ggml_mul_mat(g.c, g.f32({FS, E}, down_sh), relu2(g.c, ggml_mul_mat(g.c, g.f32({E, FS}, up_sh), tx)));
    ggml_tensor* out = ggml_add(g.c, sh, lu);
    ids = ggml_cont(g.c, ids);
    g.run({ids, wts, moe, sh, out});
    const int32_t* ip = (const int32_t*) ids->data;
    idss.insert(idss.end(), ip, ip + K);
    const float* wp = (const float*) wts->data;
    wss.insert(wss.end(), wp, wp + K);
    const float* mp = (const float*) moe->data;
    moes.insert(moes.end(), mp, mp + L);
    const float* sp = (const float*) sh->data;
    shs.insert(shs.end(), sp, sp + E);
    const float* op = (const float*) out->data;
    outs.insert(outs.end(), op, op + E);
  }
  Writer w(dir + "/ffn.bin");
  w.f32("gate_inp", gate_inp);
  w.f32("exp_b", exp_b);
  w.f32("latent_down", latent_down);
  w.f32("up_exps", up_exps);
  w.f32("down_exps", down_exps);
  w.f32("routed_norm", routed_norm);
  w.f32("latent_up", latent_up);
  w.f32("up_sh", up_sh);
  w.f32("down_sh", down_sh);
  w.f32("x", xs);
  w.f32("routed", routed);
  w.i32("ids", idss);
  w.f32("w", wss);
  w.f32("moe", moes);
  w.f32("shared", shs);
  w.f32("out", outs);
}

// ---- MQA flash attention, one token, F16 K/V, sparse mask; 1 thread (direct) and 4 threads (split-KV path) --------------
void case_mqa(const std::string& dir) {
  const int D = 64, H = 16, NKV = 600;
  auto q = uvec(static_cast<size_t>(D) * H, -1, 1);
  auto k = to_f16(uvec(static_cast<size_t>(D) * NKV, -1, 1));
  auto v = to_f16(uvec(static_cast<size_t>(D) * NKV, -1, 1));
  std::vector<float> maskf(NKV, -INFINITY);
  for (int c = 0; c < NKV; ++c)
    if ((c < 150 || c >= 300) && uni(0, 1) < 0.5f) maskf[c] = 0.0f;   // cells 150..299 (the second of 4 chunks) all masked
  auto mask = to_f16(maskf);
  const float scale = 1.0f / sqrtf(float(D));
  Writer w(dir + "/mqa.bin");
  w.f32("q", q);
  w.f16("k", k);
  w.f16("v", v);
  w.f16("mask", mask);
  for (int threads : {1, 4}) {
    Ctx g(32);
    ggml_tensor* tq = g.f32({D, 1, H, 1}, q);
    ggml_tensor* tk = g.f16({D, NKV, 1, 1}, k);
    ggml_tensor* tv = g.f16({D, NKV, 1, 1}, v);
    ggml_tensor* tm = g.f16({NKV, 1, 1, 1}, mask);
    ggml_tensor* fa = ggml_flash_attn_ext(g.c, tq, tk, tv, tm, scale, 0.0f, 0.0f);
    g.run({fa}, threads);
    w.f32(threads == 1 ? "out_t1" : "out_t4", fa);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) die("usage: oracle_ncops OUT_DIR");
  const std::string dir = argv[1];
  case_dot(dir);
  case_hc(dir);
  case_gdp(dir);
  case_indexer(dir);
  case_router(dir);
  case_ffn(dir);
  case_mqa(dir);
  std::printf("oracle_ncops: fixtures written to %s\n", dir.c_str());
  return 0;
}
