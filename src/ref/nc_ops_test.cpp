// Unit test of src/ref/nc_ops (Mistral 5 Nano reference math): every function against the values llama.cpp's own CPU ops
// produced for the same inputs (testdata/ncops/*.bin, written by tools/oracle/oracle_ncops.cpp from the m5n llama.cpp tree,
// commit 77ea610b2), compared bit for bit; plus a few properties that need no fixture.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ref/ggml_math.hpp"
#include "ref/nc_ops.hpp"

using namespace rue::ref;

static int g_bad = 0, g_checks = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    ++g_checks;                                                          \
    if (!(c)) {                                                          \
      ++g_bad;                                                           \
      std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);           \
    }                                                                    \
  } while (0)

// ---- fixture files -------------------------------------------------------------------------------------------------------
struct Arr {
  uint32_t type = 0;   // 0 f32, 1 i32, 2 f16 bits
  std::vector<uint8_t> raw;
  size_t n = 0;
  const float* f() const { return reinterpret_cast<const float*>(raw.data()); }
  const int32_t* i() const { return reinterpret_cast<const int32_t*>(raw.data()); }
  const uint16_t* h() const { return reinterpret_cast<const uint16_t*>(raw.data()); }
  std::vector<float> widen() const {   // f16 bits -> float
    std::vector<float> o(n);
    for (size_t j = 0; j < n; ++j) o[j] = gm::f16_to_f32(h()[j]);
    return o;
  }
};
using Fix = std::map<std::string, Arr>;

static bool load(const char* name, Fix& fx) {
  const std::string path = std::string(RUE_NCOPS_TESTDATA_DIR) + "/" + name;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::printf("FAIL cannot open %s\n", path.c_str());
    ++g_bad;
    return false;
  }
  char magic[4];
  bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "NCF1", 4) == 0;
  while (ok) {
    uint32_t nl;
    if (std::fread(&nl, 4, 1, f) != 1) break;
    std::string key(nl, '\0');
    Arr a;
    uint64_t cnt;
    ok = std::fread(key.data(), 1, nl, f) == nl && std::fread(&a.type, 4, 1, f) == 1 && std::fread(&cnt, 8, 1, f) == 1;
    if (!ok) break;
    a.n = cnt;
    a.raw.resize(cnt * (a.type == 2 ? 2 : 4));
    ok = std::fread(a.raw.data(), 1, a.raw.size(), f) == a.raw.size();
    fx[key] = std::move(a);
  }
  std::fclose(f);
  if (!ok) {
    std::printf("FAIL bad fixture %s\n", path.c_str());
    ++g_bad;
  }
  return ok;
}

static const Arr& get(const Fix& fx, const char* key) {
  static const Arr empty;
  auto it = fx.find(key);
  if (it == fx.end()) {
    std::printf("FAIL fixture has no '%s'\n", key);
    ++g_bad;
    return empty;
  }
  return it->second;
}

// bit-for-bit comparison (NaNs equal to NaNs); prints the count and the largest absolute difference
static void same_f32(const char* what, const float* got, const float* want, size_t n) {
  size_t bad = 0;
  double maxd = 0.0;
  for (size_t j = 0; j < n; ++j) {
    uint32_t a, b;
    std::memcpy(&a, &got[j], 4);
    std::memcpy(&b, &want[j], 4);
    if (a == b || (std::isnan(got[j]) && std::isnan(want[j]))) continue;
    ++bad;
    const double d = std::fabs(static_cast<double>(got[j]) - static_cast<double>(want[j]));
    if (!(d <= maxd)) maxd = d;
  }
  std::printf("  %-28s %7zu values  %s", what, n, bad ? "MISMATCH" : "bit-exact");
  if (bad) std::printf(" (%zu differ, max |d| = %.3g)", bad, maxd);
  std::printf("\n");
  ++g_checks;
  if (bad) ++g_bad;
}
static void same_i32(const char* what, const int32_t* got, const int32_t* want, size_t n) {
  size_t bad = 0;
  for (size_t j = 0; j < n; ++j) bad += got[j] != want[j];
  std::printf("  %-28s %7zu values  %s\n", what, n, bad ? "MISMATCH" : "identical");
  ++g_checks;
  if (bad) ++g_bad;
}

// ---- cases -----------------------------------------------------------------------------------------------------------------

static void test_dot() {
  Fix fx;
  if (!load("dot.bin", fx)) return;
  const Arr &x = get(fx, "x"), &y = get(fx, "y"), &want = get(fx, "dot");
  std::vector<float> got;
  size_t off = 0;
  for (size_t n = 1; n <= want.n; ++n) {
    got.push_back(nc::dot_f32(x.f() + off, y.f() + off, n));
    off += n;
  }
  same_f32("vec_dot_f32 n=1..130", got.data(), want.f(), want.n);
}

static void test_hc() {
  Fix fx;
  if (!load("hc.bin", fx)) return;
  const size_t E = get(fx, "norm").n, T = get(fx, "update").n / E;
  const Arr& st = get(fx, "streams");
  std::vector<float> rd(E * T);
  for (size_t t = 0; t < T; ++t)
    nc::hc_read(st.f() + t * E * 3, E, get(fx, "read_w").f(), get(fx, "norm").f(), 1e-5f, rd.data() + t * E);
  same_f32("hc read", rd.data(), get(fx, "read_out").f(), rd.size());
  for (const char* m : {"a", "b"}) {
    std::vector<float> s(st.f(), st.f() + st.n);
    nc::hc_write(s.data(), E * T, get(fx, (std::string("mix_") + m).c_str()).f(), get(fx, "write_w").f(), get(fx, "update").f());
    same_f32(m[0] == 'a' ? "hc write (general mix)" : "hc write (diagonal mix)", s.data(),
             get(fx, (std::string("write_") + m).c_str()).f(), s.size());
  }
}

static void test_gdp() {
  Fix fx;
  if (!load("gdp.bin", fx)) return;
  nc::GdpDims dm;
  dm.h = 2;
  const int h = dm.h, d = dm.d, v = dm.v, r = dm.r, C = dm.channels(), T = 3;
  nc::GdpWeights w;
  w.conv_w = get(fx, "conv_w").f();
  w.dt_b = get(fx, "dt_b").f();
  w.a = get(fx, "a").f();
  w.ssm_norm = get(fx, "ssm_norm").f();
  const Arr &cs = get(fx, "conv_state"), &s0 = get(fx, "state");
  for (int pass = 0; pass < 2; ++pass) {   // pass 1: the same tokens with ssm_decay_min = -0.3 (only g is compared)
    std::vector<float> conv(cs.f(), cs.f() + cs.n), state(s0.f(), s0.f() + s0.n);
    std::vector<float> mixed(static_cast<size_t>(C) * T), q(static_cast<size_t>(h) * d * T), k(static_cast<size_t>(r) * h * d * T),
        beta(static_cast<size_t>(r) * h * T), g(static_cast<size_t>(h) * T), core(static_cast<size_t>(h) * v * T),
        out(static_cast<size_t>(h) * v * T);
    w.decay_min = pass ? -0.3f : 0.0f;
    for (int t = 0; t < T; ++t) {
      nc::GdpIn in;
      in.qkv = get(fx, "qkv").f() + static_cast<size_t>(t) * C;
      in.beta_in = get(fx, "beta_in").f() + t * r * h;
      in.alpha_in = get(fx, "alpha_in").f() + t * h;
      in.gate_in = get(fx, "gate_in").f() + t * h * v;
      nc::GdpTrace tr;
      tr.mixed = mixed.data() + static_cast<size_t>(t) * C;
      tr.q = q.data() + static_cast<size_t>(t) * h * d;
      tr.k = k.data() + static_cast<size_t>(t) * r * h * d;
      tr.beta = beta.data() + t * r * h;
      tr.g = g.data() + t * h;
      tr.core = core.data() + t * h * v;
      nc::gdp_step(dm, w, conv.data(), state.data(), in, out.data() + t * h * v, &tr);
    }
    if (pass) {
      same_f32("gdp g clamped (decay_min)", g.data(), get(fx, "g_clamp").f(), g.size());
      continue;
    }
    same_f32("gdp conv+silu", mixed.data(), get(fx, "mixed").f(), mixed.size());
    same_f32("gdp conv state", conv.data(), get(fx, "new_conv").f(), conv.size());
    same_f32("gdp q l2norm", q.data(), get(fx, "q").f(), q.size());
    same_f32("gdp k l2norm", k.data(), get(fx, "k").f(), k.size());
    same_f32("gdp beta", beta.data(), get(fx, "beta").f(), beta.size());
    same_f32("gdp g", g.data(), get(fx, "g").f(), g.size());
    same_f32("gdp delta-net out", core.data(), get(fx, "core").f(), core.size());
    same_f32("gdp state (3 tokens)", state.data(), get(fx, "new_state").f(), state.size());
    same_f32("gdp output (pre-wo)", out.data(), get(fx, "out").f(), out.size());
  }
}

static void test_indexer() {
  Fix fx;
  if (!load("indexer.bin", fx)) return;
  const int heads = 4, dim = 64, T = 2, K = 2048;
  const std::vector<float> keys = get(fx, "keys").widen(), mask = get(fx, "mask").widen();
  const int n_kv = static_cast<int>(keys.size() / dim);
  const Arr& wraw = get(fx, "w_raw");
  std::vector<float> w(wraw.n);
  const float s = 1.0f / std::sqrt(static_cast<float>(dim * heads));
  for (size_t j = 0; j < w.size(); ++j) w[j] = wraw.f()[j] * s;
  same_f32("indexer weights scale", w.data(), get(fx, "w").f(), w.size());
  std::vector<float> sc(static_cast<size_t>(n_kv) * T), km(static_cast<size_t>(n_kv) * T);
  std::vector<int32_t> tk(static_cast<size_t>(K) * T);
  const Arr& wantsc = get(fx, "scores");
  for (int t = 0; t < T; ++t) {
    nc::indexer_scores(get(fx, "q").f() + static_cast<size_t>(t) * heads * dim, heads, dim, keys.data(), n_kv,
                       w.data() + t * heads, mask.data() + static_cast<size_t>(t) * n_kv, sc.data() + static_cast<size_t>(t) * n_kv);
    // top-k from ggml's own scores, so a score difference cannot hide a selection difference
    nc::top_k(wantsc.f() + static_cast<size_t>(t) * n_kv, n_kv, K, tk.data() + static_cast<size_t>(t) * K);
    nc::top_k_mask(mask.data() + static_cast<size_t>(t) * n_kv, n_kv, tk.data() + static_cast<size_t>(t) * K, K,
                   km.data() + static_cast<size_t>(t) * n_kv);
  }
  same_f32("lightning_indexer scores", sc.data(), wantsc.f(), sc.size());
  same_i32("top_k 2048 (order incl. ties)", tk.data(), get(fx, "topk").i(), tk.size());
  const std::vector<float> wantkm = get(fx, "kmask").widen();
  same_f32("top_k_mask", km.data(), wantkm.data(), km.size());
  size_t zeros = 0;   // the fixture is only a tie test if many picked cells share a score
  for (int j = 0; j < K; ++j) zeros += wantsc.f()[get(fx, "topk").i()[j]] == 0.0f;
  std::printf("  (token 0: %zu of the %d picks have score 0, %d cells)\n", zeros, K, n_kv);
  CHECK(zeros > 100);

  for (const char* c : {"a", "b"}) {
    const Arr& x = get(fx, (std::string("ln_") + c + "_x").c_str());
    const Arr& gg = get(fx, (std::string("ln_") + c + "_g").c_str());
    const Arr& bb = get(fx, (std::string("ln_") + c + "_b").c_str());
    const size_t n = gg.n, rows = x.n / n;
    std::vector<float> y(x.n);
    for (size_t rr = 0; rr < rows; ++rr) nc::layer_norm(x.f() + rr * n, y.data() + rr * n, n, 1e-6f, gg.f(), bb.f());
    same_f32(c[0] == 'a' ? "layer_norm n=128" : "layer_norm n=77", y.data(), get(fx, (std::string("ln_") + c + "_y").c_str()).f(),
             y.size());
  }
}

static void test_router() {
  Fix fx;
  if (!load("router.bin", fx)) return;
  const int NE = 512, K = 10;
  const Arr& lg = get(fx, "logits");
  const int R = static_cast<int>(lg.n / NE);
  struct C { const char* tag; bool on_logits; float eps; const char* bias; };
  const C cs[] = {{"score", false, 0.0f, "bias_s"}, {"logit", true, 0.0f, "bias_l"}, {"score_eps", false, 1e-6f, "bias_s"},
                  {"nobias", false, 0.0f, nullptr}};
  for (const C& c : cs) {
    nc::RouterCfg cfg;
    cfg.n_expert = NE;
    cfg.n_used = K;
    cfg.bias_on_logits = c.on_logits;
    cfg.norm_eps = c.eps;
    std::vector<int32_t> ids(static_cast<size_t>(K) * R);
    std::vector<float> w(static_cast<size_t>(K) * R);
    for (int r = 0; r < R; ++r)
      nc::route(cfg, lg.f() + static_cast<size_t>(r) * NE, c.bias ? get(fx, c.bias).f() : nullptr, ids.data() + r * K, w.data() + r * K);
    const std::string t = c.tag;
    same_i32(("router ids " + t).c_str(), ids.data(), get(fx, ("ids_" + t).c_str()).i(), ids.size());
    same_f32(("router weights " + t).c_str(), w.data(), get(fx, ("w_" + t).c_str()).f(), w.size());
  }
}

static void test_ffn() {
  Fix fx;
  if (!load("ffn.bin", fx)) return;
  const int E = 150, FS = 97, L = 70, NX = 8, FX = 45, K = 3, T = 2;
  nc::DenseF32 gate(get(fx, "gate_inp").f(), NX, E), ld(get(fx, "latent_down").f(), L, E), lu(get(fx, "latent_up").f(), E, L),
      us(get(fx, "up_sh").f(), FS, E), ds(get(fx, "down_sh").f(), E, FS);
  nc::DenseF32Experts ue(get(fx, "up_exps").f(), FX, L), de(get(fx, "down_exps").f(), L, FX);
  nc::LatentMoe m;
  m.gate_inp = &gate;
  m.exp_probs_b = get(fx, "exp_b").f();
  m.latent_down = &ld;
  m.up_exps = &ue;
  m.down_exps = &de;
  m.routed_norm = get(fx, "routed_norm").f();
  m.latent_up = &lu;
  m.up_shexp = &us;
  m.down_shexp = &ds;
  m.router.n_expert = NX;
  m.router.n_used = K;
  std::vector<int32_t> ids;
  std::vector<float> w, moe, sh(static_cast<size_t>(E) * T), out(static_cast<size_t>(E) * T);
  for (int t = 0; t < T; ++t) {
    nc::MoeTrace tr;
    nc::latent_moe(m, get(fx, "x").f() + t * E, get(fx, "routed").f() + t * E, out.data() + t * E, &tr);
    ids.insert(ids.end(), tr.ids.begin(), tr.ids.end());
    w.insert(w.end(), tr.weights.begin(), tr.weights.end());
    moe.insert(moe.end(), tr.latent.begin(), tr.latent.end());
    nc::relu2_ffn(us, ds, get(fx, "x").f() + t * E, sh.data() + t * E, 16.0f);
  }
  same_i32("moe ids", ids.data(), get(fx, "ids").i(), ids.size());
  same_f32("moe weights", w.data(), get(fx, "w").f(), w.size());
  same_f32("moe latent sum", moe.data(), get(fx, "moe").f(), moe.size());
  same_f32("relu2 FFN (shared expert)", sh.data(), get(fx, "shared").f(), sh.size());
  same_f32("latent MoE block output", out.data(), get(fx, "out").f(), out.size());
  // the clamp was exercised: some up-projection values are beyond the 16 limit
  std::vector<float> u(FS);
  us.mul(get(fx, "x").f(), u.data());
  int beyond = 0;
  for (float x : u) beyond += std::fabs(x) > 16.0f;
  std::printf("  (token 0: %d of %d shared-expert up values beyond the clamp)\n", beyond, FS);
  CHECK(beyond > 0);
}

static void test_mqa() {
  Fix fx;
  if (!load("mqa.bin", fx)) return;
  const int D = 64, H = 16;
  const Arr &k = get(fx, "k"), &v = get(fx, "v");
  const std::vector<float> mask = get(fx, "mask").widen();
  const int n_kv = static_cast<int>(mask.size());
  const float scale = 1.0f / std::sqrt(static_cast<float>(D));
  for (int chunks : {1, 4}) {
    std::vector<float> out(static_cast<size_t>(D) * H);
    for (int hh = 0; hh < H; ++hh)
      nc::mqa_head(get(fx, "q").f() + hh * D, k.h(), v.h(), D, D, mask.data(), n_kv, scale, out.data() + hh * D, chunks);
    same_f32(chunks == 1 ? "flash MQA, 1 thread" : "flash MQA, 4 threads (split KV)", out.data(),
             get(fx, chunks == 1 ? "out_t1" : "out_t4").f(), out.size());
  }
}

// properties that need no fixture
static void test_props() {
  // top_k swaps the first two picks
  const float x[6] = {0.1f, 5.0f, 3.0f, 4.0f, -1.0f, 2.0f};
  int32_t idx[3];
  nc::top_k(x, 6, 3, idx);
  CHECK(idx[0] == 3 && idx[1] == 1 && idx[2] == 2);
  // the zero-padded value rows of the GDP state stay zero, and updating only the v real rows gives the same bits
  const int d = 128, v = 64;
  std::vector<float> S1(static_cast<size_t>(d) * d, 0.0f), q(d), k(d), vv(d, 0.0f), o1(d), o2(d);
  for (int j = 0; j < v; ++j)
    for (int i = 0; i < d; ++i) S1[static_cast<size_t>(j) * d + i] = std::sin(0.37f * (j * d + i));
  for (int i = 0; i < d; ++i) {
    q[i] = std::cos(0.11f * i) / 11.0f;
    k[i] = std::sin(0.23f * i) / 11.0f;
  }
  for (int j = 0; j < v; ++j) vv[j] = std::cos(0.7f * j);
  std::vector<float> S2 = S1;
  nc::delta_update(S1.data(), q.data(), k.data(), vv.data(), -0.4f, 0.6f, o1.data(), d, d);
  nc::delta_update(S2.data(), q.data(), k.data(), vv.data(), -0.4f, 0.6f, o2.data(), d, v);
  CHECK(std::memcmp(S1.data(), S2.data(), sizeof(float) * S1.size()) == 0);
  CHECK(std::memcmp(o1.data(), o2.data(), sizeof(float) * v) == 0);
  bool zero = true;
  for (size_t n = static_cast<size_t>(v) * d; n < S1.size(); ++n) zero = zero && S1[n] == 0.0f;
  CHECK(zero);
  // relu2 clamp: bounded by limit^2, zero for negatives
  float in[3] = {-5.0f, 1000.0f, 2.0f}, out[3];
  nc::relu2_clamp(in, out, 3, 16.0f);
  CHECK(out[0] == 0.0f && out[1] <= 256.0f && out[1] > 255.0f && std::fabs(out[2] - 4.0f) < 0.1f);
}

int main() {
  std::printf("nc_ops against ggml (llama.cpp 77ea610b2, CPU) fixtures:\n");
  test_dot();
  test_hc();
  test_gdp();
  test_indexer();
  test_router();
  test_ffn();
  test_mqa();
  test_props();
  std::printf("nc_ops_test: %d checks, %d failed\n", g_checks, g_bad);
  return g_bad ? 1 : 0;
}
