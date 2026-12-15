// rue-ref-a32check: Mode::Act32 of the reference against the kernels' own CPU emulations, WITHOUT the GPU.
//
// For a few layers and positions of a token sequence it runs the reference in Mode::Act32 (taps on), then recomputes each operation from
// the reference's own taps (its inputs) with the code the kernel tests use and compares with the reference's output tap:
//   * act32 quantiser: kernels::act32_quantize (the CPU function the GPU producer is proven against) on every `.a32` tap's source
//   * Q8_0 / Q4_K / Q5_K / Q6_K mat-vecs (hc_down, hc_up, qkv, attn q, ssm_out, attn_output, shared expert, output head):
//     kernels::mvh::emul_row, the exact integer sums + fma order of dec_k.glsl, on the real weight rows
//   * i-quant routed experts and IQ4_XS dense matrices, BF16 / F32 matrices: double precision of the CPU decoders (quant::dequantize)
//     times the (dequantised act32 | float) input; this is also what the kernel tests of moe_gu / dec_iq_mv / mv_f use as their reference
//   * dense attention: kernels::seq::partial_ref + merge_ref (double, q rounded to f16, chunks of 64, chunk-order merge) on the reference's
//     own q and its K / V cache
//   * indexer scores, GDN delta rule + state update, hyper-connection mix, residual write: independent double formulas
// Metric per operation: max |ref - emulation| / max |emulation| over the tensor ("rel"), and the worst row error relative to that row's sum
// of |terms| ("rowrel"). The target of the assignment is rel <= 1e-5.
//
//   rue-ref-a32check [--tokens FILE] [--positions 0,3] [--layers 0,1,3,...] [--threads N] [--head 1]
// Without --tokens a short built-in prompt is used (the ctest entry). Exit 0 = every family within 1e-5, 1 = not, 77 = no model files.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <sstream>

#include "common/common.hpp"
#include "gguf/gguf.hpp"
#include "kernels/defs/attn_common.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/support/act32.hpp"
#include "quant/quant.hpp"
#include "ref/a32.hpp"
#include "ref/ref.hpp"

using namespace rue;
using namespace rue::ref;
namespace kn = rue::kernels;
namespace mvh = rue::kernels::mvh;

namespace {

struct Stat {
  double rel = 0, rowrel = 0;
  int n = 0;
  std::string worst;
};
std::map<std::string, Stat> g_stats;   // key: family
std::vector<std::string> g_order;

void record(const std::string& family, const std::string& what, double rel, double rowrel) {
  auto it = g_stats.find(family);
  if (it == g_stats.end()) {
    g_order.push_back(family);
    it = g_stats.emplace(family, Stat{}).first;
  }
  Stat& s = it->second;
  ++s.n;
  s.rowrel = std::max(s.rowrel, rowrel);
  if (rel >= s.rel) {
    s.rel = rel;
    s.worst = what;
  }
}

struct TapMap {
  std::map<std::string, const Taps::Entry*> m;
  explicit TapMap(const Taps& t) {
    for (auto& e : t.entries) m[e.name] = &e;
  }
  bool has(const std::string& n) const { return m.count(n) > 0; }
  std::vector<float> f(const std::string& n) const {
    auto it = m.find(n);
    if (it == m.end() || it->second->is_int) fail("a32check: tap %s missing", n.c_str());
    std::vector<float> v(it->second->raw.size() / 4);
    std::memcpy(v.data(), it->second->raw.data(), it->second->raw.size());
    return v;
  }
  std::vector<int32_t> i(const std::string& n) const {
    auto it = m.find(n);
    if (it == m.end()) fail("a32check: tap %s missing", n.c_str());
    std::vector<int32_t> v(it->second->raw.size() / 4);
    std::memcpy(v.data(), it->second->raw.data(), it->second->raw.size());
    return v;
  }
};

// max |a-b| / max |b|
double rel_err(const std::vector<float>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) fail("a32check: size mismatch %zu vs %zu", a.size(), b.size());
  double mx = 0, ref = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    mx = std::max(mx, std::fabs(static_cast<double>(a[i]) - b[i]));
    ref = std::max(ref, std::fabs(b[i]));
  }
  return mx / std::max(ref, 1e-30);
}

const gguf::File* g_model = nullptr;

bool kernel_type(gguf::Type t, int& ty) {
  switch (t) {
    case gguf::Type::Q8_0: ty = mvh::kQ8; return true;
    case gguf::Type::Q4_K: ty = mvh::kQ4K; return true;
    case gguf::Type::Q5_K: ty = mvh::kQ5K; return true;
    case gguf::Type::Q6_K: ty = mvh::kQ6K; return true;
    default: return false;
  }
}
bool quantised(gguf::Type t) { return t != gguf::Type::F32 && t != gguf::Type::BF16 && t != gguf::Type::F16; }

// out[r] = W[row0 + r] . x for r < nrows, from the decoders in double: x is the activation as the GPU multiplies it (the dequantised
// act32 values for quantised weights, the float vector for BF16 / F32). abs[r] = sum |terms|.
void double_rows(const gguf::Tensor& t, uint64_t row0, int nrows, const std::vector<float>& x, std::vector<double>& out, std::vector<double>& abs) {
  const size_t K = t.dims[0];
  out.assign(nrows, 0.0);
  abs.assign(nrows, 0.0);
  std::vector<float> w(K);
  for (int r = 0; r < nrows; ++r) {
    quant::dequantize(t.type, t.data + (row0 + r) * t.row_bytes(), w.data(), K);
    double s = 0, a = 0;
    for (size_t k = 0; k < K; ++k) {
      const double p = static_cast<double>(w[k]) * static_cast<double>(x[k]);
      s += p;
      a += std::fabs(p);
    }
    out[r] = s;
    abs[r] = a;
  }
}

// One product: tensor `wname` rows [row0, row0 + nrows) applied to `xin` (the activation BEFORE act32 rounding); `ref_out` = what the reference
// produced (multiplied by `out_scale` to undo a scale applied after the product). Reports two comparisons when the kernel emulation exists.
void check_product(const std::string& family, const std::string& tag, const std::string& wname, uint64_t row0, int nrows, const std::vector<float>& xin,
                   const std::vector<float>& ref_out, double out_scale = 1.0) {
  const gguf::Tensor& t = g_model->get(wname);
  const size_t K = t.dims[0];
  if (xin.size() != K) fail("a32check: %s: input has %zu elements, K = %zu", wname.c_str(), xin.size(), K);
  std::vector<float> x = xin;                    // the activation the product sees
  kn::Act32 a;
  if (quantised(t.type)) {
    a = kn::act32_quantize(xin.data(), K);
    kn::act32_dequantize(a, x.data());
  }
  std::vector<double> ref(nrows);
  for (int r = 0; r < nrows; ++r) ref[r] = static_cast<double>(ref_out[r]) * out_scale;
  std::vector<double> dd, abs;
  double_rows(t, row0, nrows, x, dd, abs);
  auto rowrel = [&](const std::vector<double>& e) {
    double w = 0;
    for (int r = 0; r < nrows; ++r) w = std::max(w, std::fabs(ref[r] - e[r]) / std::max(abs[r], 1e-30));
    return w;
  };
  auto relv = [&](const std::vector<double>& e) {
    double mx = 0, mr = 0;
    for (int r = 0; r < nrows; ++r) {
      mx = std::max(mx, std::fabs(ref[r] - e[r]));
      mr = std::max(mr, std::fabs(e[r]));
    }
    return mx / std::max(mr, 1e-30);
  };
  int ty = 0;
  if (quantised(t.type) && kernel_type(t.type, ty)) {
    std::vector<double> em(nrows);
    const uint32_t lpr = K >= 8192 ? 32 : 16;
    for (int r = 0; r < nrows; ++r) em[r] = static_cast<double>(mvh::emul_row(ty, t.data + (row0 + r) * t.row_bytes(), static_cast<uint32_t>(K), a, lpr));
    record(family + " [" + gguf::type_name(t.type) + ", kernel emulation mv_k]", tag + " " + wname, relv(em), rowrel(em));
  } else {
    record(family + " [" + gguf::type_name(t.type) + ", double of the decoders]", tag + " " + wname, relv(dd), rowrel(dd));
  }
}

std::string wn(int il, const char* s) { return "blk." + std::to_string(il) + "." + s; }

// the act32 producer: every `.a32` tap equals kernels::act32_quantize of its source tap, bit for bit
void check_a32_tap(const TapMap& T, const std::string& a32name, const std::string& src, int pos) {
  if (!T.has(a32name)) return;
  const auto x = T.f(src), got = T.f(a32name);
  kn::Act32 a = kn::act32_quantize(x.data(), x.size());
  std::vector<float> want(x.size());
  kn::act32_dequantize(a, want.data());
  size_t diff = 0;
  for (size_t i = 0; i < x.size(); ++i) diff += std::memcmp(&got[i], &want[i], 4) != 0;
  record("act32 quantiser (a32::round_trip vs kernels act32_quantize)", a32name + " @ p" + std::to_string(pos), diff ? 1.0 : 0.0, 0);
  if (diff) std::fprintf(stderr, "a32check: %s differs in %zu of %zu elements\n", a32name.c_str(), diff, x.size());
}

void check_hc(const TapMap& T, int il, const char* side, const std::vector<float>& R, int pos) {
  const std::string p = "L" + std::to_string(il) + ".hc_" + side + ".";
  const std::string wdown = wn(il, (std::string("hc_") + side + "_down_inject.weight").c_str());
  const std::string wup = wn(il, (std::string("hc_") + side + "_up.weight").c_str());
  const std::string wnorm = wn(il, (std::string("hc_") + side + "_norm.weight").c_str());
  // stream norm: xn = rms(R_s) * gamma
  {
    const gguf::Tensor& g = g_model->get(wnorm);
    const float* gamma = reinterpret_cast<const float*>(g.data);
    std::vector<double> want(8192);
    for (int s = 0; s < 4; ++s) {
      double ss = 0;
      for (int i = 0; i < 2048; ++i) ss += static_cast<double>(R[s * 2048 + i]) * R[s * 2048 + i];
      const double sc = 1.0 / std::sqrt(ss / 2048.0 + 9.999999974752427e-07);
      for (int i = 0; i < 2048; ++i) want[s * 2048 + i] = R[s * 2048 + i] * sc * gamma[s * 2048 + i];
    }
    record("hc_norm: xn = rms(R) * gamma", p + "xn", rel_err(T.f(p + "xn"), want), 0);
  }
  const auto xn = T.f(p + "xn"), z = T.f(p + "z"), lo = T.f(p + "lo"), gate = T.f(p + "gate"), x = T.f(p + "x");
  check_product("hc_down (260 x 8192)", p + "z", wdown, 0, 260, xn, z, 4.0);
  // silu
  {
    std::vector<double> want(256);
    for (int i = 0; i < 256; ++i) want[i] = static_cast<double>(z[i]) / (1.0 + std::exp(-static_cast<double>(z[i])));
    record("hc_down epilogue: silu(lo_raw / 4)", p + "lo", rel_err(lo, want), 0);
  }
  check_product("hc_up (8192 x 256)", p + "gate", wup, 0, 8192, lo, gate);
  {
    std::vector<double> want(2048);
    for (int i = 0; i < 2048; ++i) {
      double s = 0;
      for (int st = 0; st < 4; ++st) s += xn[st * 2048 + i] / (1.0 + std::exp(-static_cast<double>(gate[st * 2048 + i]))) ;
      want[i] = 0.25 * s;
    }
    record("hc_up epilogue: x = 0.25 sum_s xn sigmoid(gate)", p + "x", rel_err(x, want), 0);
  }
  check_a32_tap(T, p + "xn.a32", p + "xn", pos);
  check_a32_tap(T, p + "lo.a32", p + "lo", pos);
  check_a32_tap(T, p + "x.a32", p + "x", pos);
}

void check_hc_write(const TapMap& T, int il, const char* side, const std::vector<float>& R, const std::vector<float>& y, const std::string& res_name) {
  const std::string p = "L" + std::to_string(il) + ".hc_" + side + ".";
  const auto inj = T.f(p + "inj"), out = T.f("L" + std::to_string(il) + ".res." + res_name);
  std::vector<double> want(8192);
  for (int s = 0; s < 4; ++s) {
    const double w = 2.0 / (1.0 + std::exp(-static_cast<double>(inj[s])));
    for (int i = 0; i < 2048; ++i) want[s * 2048 + i] = R[s * 2048 + i] + y[i] * w;
  }
  record("hc_write: R + y * 2 sigmoid(inj)", "L" + std::to_string(il) + ".res." + res_name, rel_err(out, want), 0);
}

void check_gdn(const TapMap& T, int il, const std::vector<float>& R, int pos) {
  const std::string L = "L" + std::to_string(il) + ".";
  const auto x = T.f(L + "hc_attn.x");
  check_product("gdn qkvz projection (12288 x 2048)", L + "gdn.qkvz", wn(il, "attn_qkv_gate.weight"), 0, 12288, x, T.f(L + "gdn.qkvz"));
  check_product("gdn beta/alpha (64 x 2048)", L + "gdn.ba", wn(il, "ssm_beta_alpha.weight"), 0, 64, x, T.f(L + "gdn.ba"));
  check_product("gdn ssm_out (2048 x 4096)", L + "gdn.out", wn(il, "ssm_out.weight"), 0, 2048, T.f(L + "gdn.final"), T.f(L + "gdn.out"));
  check_a32_tap(T, L + "gdn.final.a32", L + "gdn.final", pos);
  // delta rule + state update in double from the reference's own q, k, v, beta, g and state_in
  if (T.has(L + "gdn.state_in") && T.has(L + "gdn.state_out")) {
    const auto Sin = T.f(L + "gdn.state_in"), Sout = T.f(L + "gdn.state_out"), q = T.f(L + "gdn.q"), k = T.f(L + "gdn.k"), v = T.f(L + "gdn.v"),
               beta = T.f(L + "gdn.beta"), g = T.f(L + "gdn.g"), core = T.f(L + "gdn.core");
    std::vector<double> core_w(4096), S_w(Sin.size());
    for (int h = 0; h < 32; ++h) {
      const int kh = h % 16;
      std::vector<double> S(Sin.begin() + static_cast<size_t>(h) * 16384, Sin.begin() + static_cast<size_t>(h + 1) * 16384);
      const double eg = std::exp(static_cast<double>(g[h]));
      for (auto& e : S) e *= eg;
      std::vector<double> delta(128);
      for (int j = 0; j < 128; ++j) {
        double sum = 0;
        for (int i = 0; i < 128; ++i) sum += S[j * 128 + i] * k[kh * 128 + i];
        delta[j] = (v[h * 128 + j] - sum) * beta[h];
      }
      for (int j = 0; j < 128; ++j)
        for (int i = 0; i < 128; ++i) S[j * 128 + i] += k[kh * 128 + i] * delta[j];
      for (int j = 0; j < 128; ++j) {
        double o = 0;
        for (int i = 0; i < 128; ++i) o += S[j * 128 + i] * q[kh * 128 + i];
        core_w[h * 128 + j] = o / std::sqrt(128.0);
      }
      std::copy(S.begin(), S.end(), S_w.begin() + static_cast<size_t>(h) * 16384);
    }
    record("gdn delta rule: core = S^T q / sqrt(128)", L + "gdn.core", rel_err(core, core_w), 0);
    record("gdn delta rule: state update", L + "gdn.state_out", rel_err(Sout, S_w), 0);
  }
  (void)R;
}

void check_attn(const TapMap& T, int il, const State& st, int ai, int pos) {
  const std::string L = "L" + std::to_string(il) + ".";
  const auto x = T.f(L + "hc_attn.x");
  check_product("attn q projection (8192 x 2048)", L + "attn.qfull", wn(il, "attn_q.weight"), 0, 8192, x, T.f(L + "attn.qfull"));
  check_product("attn k projection (512 x 2048)", L + "attn.k_proj", wn(il, "attn_k.weight"), 0, 512, x, T.f(L + "attn.k_proj"));
  check_product("attn v projection (512 x 2048)", L + "attn.v", wn(il, "attn_v.weight"), 0, 512, x, T.f(L + "attn.v"));
  check_product("indexer k projection (128 x 2048)", L + "attn.idx.k_raw", wn(il, "indexer.k_proj.weight"), 0, 128, x, T.f(L + "attn.idx.k_raw"));
  check_product("attn_output (2048 x 4096)", L + "attn.out", wn(il, "attn_output.weight"), 0, 2048, T.f(L + "attn.gated"), T.f(L + "attn.out"));
  check_a32_tap(T, L + "attn.gated.a32", L + "attn.gated", pos);
  // q rounded to f16
  {
    const auto q = T.f(L + "attn.q"), qh = T.f(L + "attn.q.f16");
    std::vector<double> want(4096);
    for (int i = 0; i < 4096; ++i) want[i] = kn::seq::f16r(q[i]);
    record("attention q rounded to f16", L + "attn.q.f16", rel_err(qh, want), 0);
  }
  // dense attention: the kernels' partial / merge reference on the reference's q and its cache (all cells <= pos while nv <= 512)
  const int nv = (pos + 1) / 4;
  if (nv <= 512) {
    const AttnCache& c = st.attn[ai];
    const auto q = T.f(L + "attn.q"), pre = T.f(L + "attn.pregate");
    std::vector<double> want(4096);
    const uint32_t nch = static_cast<uint32_t>(pos) / 64 + 1;
    for (int h = 0; h < 16; ++h) {
      std::vector<kn::seq::Partial> parts;
      for (uint32_t ch = 0; ch < nch; ++ch)
        parts.push_back(kn::seq::partial_ref(q.data() + h * 256, c.k.data(), c.v.data(), static_cast<uint32_t>(h / 8), false, static_cast<uint32_t>(pos), ch, nullptr));
      const auto o = kn::seq::merge_ref(parts);
      for (int i = 0; i < 256; ++i) want[h * 256 + i] = o[i];
    }
    record("dense attention (attn_part + attn_merge reference)", L + "attn.pregate", rel_err(pre, want), 0);
  }
  // indexer scores in double
  if (nv > 0 && T.has(L + "attn.idx.score")) {
    const auto iq = T.f(L + "attn.idx.q"), pool = T.f(L + "attn.idx.pool"), score = T.f(L + "attn.idx.score");
    std::vector<double> want(nv);
    for (int b = 0; b < nv; ++b) {
      double s = 0;
      for (int h = 0; h < 4; ++h) {
        double d = 0;
        for (int i = 0; i < 128; ++i) d += static_cast<double>(iq[h * 128 + i]) * pool[static_cast<size_t>(b) * 128 + i];
        s += std::max(d, 0.0) / std::sqrt(128.0);
      }
      want[b] = s;
    }
    record("indexer block scores (idx_score)", L + "attn.idx.score", rel_err(score, want), 0);
  }
}

void check_ffn(const TapMap& T, int il, int pos) {
  const std::string L = "L" + std::to_string(il) + ".";
  const auto x = T.f(L + "hc_ffn.x");
  check_product("router (256 x 2048)", L + "ffn.router_logits", wn(il, "ffn_gate_inp.weight"), 0, 256, x, T.f(L + "ffn.router_logits"));
  check_product("shared expert gate (512 x 2048)", L + "ffn.sh_gate", wn(il, "ffn_gate_shexp.weight"), 0, 512, x, T.f(L + "ffn.sh_gate"));
  check_product("shared expert up (512 x 2048)", L + "ffn.sh_up", wn(il, "ffn_up_shexp.weight"), 0, 512, x, T.f(L + "ffn.sh_up"));
  check_product("shared expert down (2048 x 512)", L + "ffn.sh_down", wn(il, "ffn_down_shexp.weight"), 0, 2048, T.f(L + "ffn.sh_swiglu"), T.f(L + "ffn.sh_down"));
  check_product("shared expert scalar gate (1 x 2048)", L + "ffn.sh_glogit", wn(il, "ffn_gate_inp_shexp.weight"), 0, 1, x, T.f(L + "ffn.sh_glogit"));
  check_a32_tap(T, L + "ffn.sh_swiglu.a32", L + "ffn.sh_swiglu", pos);
  check_a32_tap(T, L + "ffn.swiglu.a32", L + "ffn.swiglu", pos);
  // routed experts of the layer: gate / up of the selected experts from x, down from the swiglu
  const auto top = T.i(L + "ffn.top8");
  const auto g = T.f(L + "ffn.gate"), u = T.f(L + "ffn.up"), sw = T.f(L + "ffn.swiglu"), dn = T.f(L + "ffn.down");
  const std::string gn = wn(il, "ffn_gate_exps.weight"), un = wn(il, "ffn_up_exps.weight"), dnn = wn(il, "ffn_down_exps.weight");
  for (int k = 0; k < 8; ++k) {
    const uint64_t e = static_cast<uint64_t>(top[k]);
    check_product("routed expert gate (512 x 2048)", L + "ffn.gate[" + std::to_string(k) + "]", gn, e * 512, 512, x,
                  std::vector<float>(g.begin() + k * 512, g.begin() + (k + 1) * 512));
    check_product("routed expert up (512 x 2048)", L + "ffn.up[" + std::to_string(k) + "]", un, e * 512, 512, x,
                  std::vector<float>(u.begin() + k * 512, u.begin() + (k + 1) * 512));
    check_product("routed expert down (2048 x 512)", L + "ffn.down[" + std::to_string(k) + "]", dnn, e * 2048, 2048,
                  std::vector<float>(sw.begin() + k * 512, sw.begin() + (k + 1) * 512), std::vector<float>(dn.begin() + k * 2048, dn.begin() + (k + 1) * 2048));
  }
  // swiglu in double
  {
    std::vector<double> want(8 * 512);
    for (int i = 0; i < 8 * 512; ++i) want[i] = static_cast<double>(g[i]) / (1.0 + std::exp(-static_cast<double>(g[i]))) * u[i];
    record("moe_gu epilogue: silu(gate) * up", L + "ffn.swiglu", rel_err(sw, want), 0);
  }
  // routing weights: softmax over the 8 selected logits (the GPU form) == p[sel] / sum p[sel] (the reference's form)
  {
    const auto lg = T.f(L + "ffn.router_logits"), wts = T.f(L + "ffn.wts");
    double m = -1e300;
    for (int k = 0; k < 8; ++k) m = std::max(m, static_cast<double>(lg[top[k]]));
    double sum = 0;
    std::vector<double> e(8);
    for (int k = 0; k < 8; ++k) sum += (e[k] = std::exp(static_cast<double>(lg[top[k]]) - m));
    std::vector<double> want(8);
    for (int k = 0; k < 8; ++k) want[k] = e[k] / sum;
    record("router: softmax over the 8 selected logits", L + "ffn.wts", rel_err(wts, want), 0);
  }
  // moe sum + shared expert
  {
    const auto w = T.f(L + "ffn.wts"), moe = T.f(L + "ffn.moe"), out = T.f(L + "ffn.out"), sh = T.f(L + "ffn.sh_out");
    std::vector<double> want(2048), wo(2048);
    for (int i = 0; i < 2048; ++i) {
      double s = 0;
      for (int k = 0; k < 8; ++k) s += static_cast<double>(w[k]) * dn[k * 2048 + i];
      want[i] = s;
      wo[i] = s + sh[i];
    }
    record("moe_down: sum_s w_s * down_s", L + "ffn.moe", rel_err(moe, want), 0);
    record("ffn.out = moe + shared expert", L + "ffn.out", rel_err(out, wo), 0);
  }
}

void check_head(const TapMap& T, int pos) {
  const auto R = T.f("h_nextn");
  const auto xn = T.f("head.xn"), z = T.f("head.z"), lo = T.f("head.lo"), gate = T.f("head.gate"), x = T.f("head.x");
  {
    const gguf::Tensor& gm_ = g_model->get("output_hc_norm.weight");
    const float* gamma = reinterpret_cast<const float*>(gm_.data);
    std::vector<double> want(8192);
    for (int s = 0; s < 4; ++s) {
      double ss = 0;
      for (int i = 0; i < 2048; ++i) ss += static_cast<double>(R[s * 2048 + i]) * R[s * 2048 + i];
      const double sc = 1.0 / std::sqrt(ss / 2048.0 + 9.999999974752427e-07);
      for (int i = 0; i < 2048; ++i) want[s * 2048 + i] = R[s * 2048 + i] * sc * gamma[s * 2048 + i];
    }
    record("final mixer norm (hc_norm out_xn)", "head.xn", rel_err(xn, want), 0);
  }
  check_product("final mixer hc_head_down (256 x 8192)", "head.z", "output_hc_down.weight", 0, 256, xn, z, 4.0);
  check_product("final mixer hc_head_up (8192 x 256)", "head.gate", "output_hc_up.weight", 0, 8192, lo, gate);
  {
    std::vector<double> want(2048);
    for (int i = 0; i < 2048; ++i) {
      double s = 0;
      for (int st = 0; st < 4; ++st) s += xn[st * 2048 + i] / (1.0 + std::exp(-static_cast<double>(gate[st * 2048 + i])));
      want[i] = 0.25 * s;
    }
    record("final mixer x = 0.25 sum_s xn sigmoid(gate)", "head.x", rel_err(x, want), 0);
  }
  check_a32_tap(T, "head.x.a32", "head.x", pos);
  const auto lg = T.f("logits");
  check_product("output head (248320 x 2048)", "logits", "output.weight", 0, static_cast<int>(lg.size()), x, lg);
  (void)z;
}

std::vector<int> parse_ints(const std::string& s) {
  std::vector<int> r;
  std::stringstream ss(s);
  std::string it;
  while (std::getline(ss, it, ','))
    if (!it.empty()) r.push_back(std::atoi(it.c_str()));
  return r;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::string tokens, positions = "0,3", layers = "0,1,2,3,7,19,22,39";
    int threads = static_cast<int>(env_long("RUE_REF_THREADS", 16));
    bool head = true;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto val = [&]() -> std::string {
        if (i + 1 >= argc) fail("a32check: %s needs a value", a.c_str());
        return argv[++i];
      };
      if (a == "--tokens") tokens = val();
      else if (a == "--positions") positions = val();
      else if (a == "--layers") layers = val();
      else if (a == "--threads") threads = std::atoi(val().c_str());
      else if (a == "--head") head = std::atoi(val().c_str()) != 0;
      else fail("a32check: unknown argument %s", a.c_str());
    }
    const std::string model = env_str("RUE_MODEL"), ngram = env_str("RUE_NGRAM");
    if (model.empty() || ngram.empty()) {
      std::printf("RUE_MODEL / RUE_NGRAM not set: skipped\n");
      return 77;
    }
    gguf::File mf = gguf::File::open(model);
    g_model = &mf;
    Options o;
    o.mode = Mode::Act32;
    o.threads = threads;
    auto ref = Reference::load(model, ngram, o);
    // default input (ctest): "Hello, my name is" followed by a few more ids, positions 0 and 4
    const std::vector<int32_t> toks = tokens.empty() ? std::vector<int32_t>{9419, 11, 821, 803, 369, 716, 310, 974} : read_token_file(tokens);
    if (tokens.empty() && positions == "0,3") positions = "0,4";
    const auto pos_list = parse_ints(positions), layer_list = parse_ints(layers);
    const std::set<int> want_pos(pos_list.begin(), pos_list.end());
    const int last = *std::max_element(pos_list.begin(), pos_list.end());
    if (last >= static_cast<int>(toks.size())) fail("a32check: position %d beyond the %zu tokens", last, toks.size());
    std::string filter = "^(?!.*state_).*";
    for (int il : layer_list)
      if (il % 4 != 3) filter += "|^L" + std::to_string(il) + "\\.gdn\\.state_(in|out)$";
    State st = ref->new_state();
    std::vector<float> logits(kVocab);
    for (int p = 0; p <= last; ++p) {
      const bool wanted = want_pos.count(p) > 0;
      Taps taps(filter);
      ref->step(st, toks[p], wanted ? logits.data() : nullptr, wanted ? &taps : nullptr);
      if (!wanted) continue;
      std::fprintf(stderr, "a32check: position %d recorded (%zu taps)\n", p, taps.entries.size());
      const TapMap T(taps);
      for (int il : layer_list) {
        const std::string L = "L" + std::to_string(il) + ".";
        const bool is_gdn = il % 4 != 3;
        std::vector<float> Rin = il == 0 ? T.f("hc_init") : il == 1 ? T.f("L1.res.after_ple") : T.f("L" + std::to_string(il - 1) + ".res.after_ffn");
        check_hc(T, il, "attn", Rin, p);
        const std::vector<float> y = T.f(L + (is_gdn ? "gdn.out" : "attn.out"));
        if (is_gdn) check_gdn(T, il, Rin, p);
        else check_attn(T, il, st, (il - 3) / 4, p);
        check_hc_write(T, il, "attn", Rin, y, "after_attn");
        const std::vector<float> R2 = T.f(L + "res.after_attn");
        check_hc(T, il, "ffn", R2, p);
        check_ffn(T, il, p);
        check_hc_write(T, il, "ffn", R2, T.f(L + "ffn.out"), "after_ffn");
      }
      if (head) check_head(T, p);
    }
    std::printf("\nMode::Act32 vs the kernels' CPU emulations: layers %s, positions %s (rel = max|ref - emu| / max|emu| per tensor; rowrel = worst row error / that row's sum of |terms|)\n\n",
                layers.c_str(), positions.c_str());
    std::printf("%-72s %5s %10s %10s  %s\n", "operation", "n", "rel", "rowrel", "worst");
    int bad = 0;
    for (const auto& k : g_order) {
      const Stat& s = g_stats[k];
      const bool ok = s.rel <= 1e-5;
      bad += !ok;
      std::printf("%-72s %5d %10.2e %10.2e  %s%s\n", k.c_str(), s.n, s.rel, s.rowrel, ok ? "" : "ABOVE 1e-5: ", s.worst.c_str());
    }
    std::printf("\n%d of %zu operation families above 1e-5\n", bad, g_order.size());
    return bad ? 1 : 0;
  } catch (const rue::Error& e) {
    std::fprintf(stderr, "a32check: error: %s\n", e.what());
    return 1;
  }
}
