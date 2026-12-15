// pf_mm_out: the output modes of the prefill GEMM (glsl/pf_mm.comp, PF_OUT 1..4).
//   pf_mm_res_<type>   OUT 1 residual write-back (hc_write):  R'[t][s][i] = fma(y[t][i], w[t][s], R[t][s][i]),  w = 2 sigmoid(lo_raw[t][256 + s] / 4); M = 2048
//   pf_mm_a32_<type>   OUT 2 act32 of y (the product feeds another quantised product)
//   pf_mm_swiglu       OUT 3 shared expert gate/up pair (two Q8_0 matrices), h = silu(gate) * up, act32 of h
//   pf_mm_hcup         OUT 4 hc_up (Q8_0 8192 x 256, K = 256): stream mix with sigmoid(G) * xn, x as float and act32
// Checks use the double-precision reference of the dense product on sampled tokens (all of them when T is small) and every row;
// act32 outputs are validated block by block (d within 2e-5 + the propagated error of maxabs / 127, every q within half a step + the
// propagated error of its value, the sums exactly the sums of the GPU's own q).
#include "kernels/defs/pf_mm_host.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;
using namespace rue::kernels::pfh;

namespace {

constexpr uint8_t kPoison = 0xCD;
enum Mode { kRes = 1, kA32 = 2, kSwiglu = 3, kHcUp = 4 };

struct OutCfg {
  PfCfg base;
  int mode = kRes;
  std::shared_ptr<std::vector<uint8_t>> gguf2 = std::make_shared<std::vector<uint8_t>>();   // up matrix (kSwiglu)
  std::vector<float> R, lo, rinv, gamma;   // inputs of kRes / kHcUp
};

// all rows of the sampled tokens: y[row][tsample] and sum of |terms|
struct RefY {
  std::vector<uint32_t> toks;
  std::vector<double> y, as;   // [tsample][row]
  uint32_t M = 0;
};

RefY ref_dense(int ty, const std::vector<uint8_t>& g, uint32_t M, uint32_t K, const std::vector<Act32>& acts, const std::vector<uint32_t>& toks) {
  RefY r;
  r.toks = toks;
  r.M = M;
  r.y.assign(toks.size() * M, 0.0);
  r.as.assign(toks.size() * M, 0.0);
  std::vector<std::vector<float>> xd;
  for (uint32_t t : toks) { std::vector<float> v(K); act32_dequantize(acts[t], v.data()); xd.push_back(std::move(v)); }
  std::vector<float> row(K);
  const uint32_t rb = pf_row_bytes(ty, K);
  for (uint32_t i = 0; i < M; ++i) {
    quant::dequantize(pf_gtype(ty), g.data() + static_cast<size_t>(i) * rb, row.data(), K);
    for (size_t s = 0; s < toks.size(); ++s) {
      double sum = 0, as = 0;
      for (uint32_t k = 0; k < K; ++k) { const double term = static_cast<double>(row[k]) * xd[s][k]; sum += term; as += std::fabs(term); }
      r.y[s * M + i] = sum;
      r.as[s * M + i] = as;
    }
  }
  return r;
}

std::vector<uint32_t> sample_tokens(uint32_t T) {
  std::vector<uint32_t> v;
  if (T <= 48) { for (uint32_t t = 0; t < T; ++t) v.push_back(t); return v; }
  for (uint32_t t = 0; t < 8; ++t) v.push_back(t);
  v.push_back(T / 2);
  for (uint32_t t = T - 8; t < T; ++t) v.push_back(t);
  return v;
}

// act32 block check against reference values v[0..31] with per-value error bounds eps[j]
std::string check_block(const float* v, const double* eps, const int8_t* q, float d, int32_t s0, int32_t s1) {
  double mx = 0, emax = 0;
  for (int j = 0; j < 32; ++j) { mx = std::max(mx, std::fabs(static_cast<double>(v[j]))); emax = std::max(emax, eps[j]); }
  const double dref = mx / 127.0;
  if (std::fabs(static_cast<double>(d) - dref) > emax / 127.0 + 1e-6 * dref + 1e-30) return strf("d %.9g vs maxabs/127 %.9g (eps %.3g)", d, dref, emax / 127.0);
  int32_t a = 0, b = 0;
  for (int j = 0; j < 32; ++j) {
    (j < 16 ? a : b) += q[j];
    const double dq = static_cast<double>(q[j]) * d;
    if (std::fabs(dq - v[j]) > 0.5 * std::fabs(static_cast<double>(d)) + eps[j] + 1e-6 * dref + 1e-30) return strf("q[%d]=%d (x d = %.9g) vs value %.9g (half step %.3g, eps %.3g)", j, q[j], dq, v[j], 0.5 * d, eps[j]);
    if (q[j] == -128) return "q = -128";
  }
  if (a != s0 || b != s1) return strf("sums (%d, %d) vs the q's own (%d, %d)", s0, s1, a, b);
  return "";
}

Problem build_out(const OutCfg& oc) {
  const PfCfg& c = oc.base;
  const int mode = oc.mode;
  const uint32_t M = c.M, K = c.K, T = c.T, rb = pf_row_bytes(c.ty, K);
  const uint32_t bt = static_cast<uint32_t>(cfg_tile_bt(c.cfg)), bw = static_cast<uint32_t>(cfg_tile_bw(c.cfg));
  const uint32_t Mrows = mode == kSwiglu ? 2 * M : M;   // weight rows read (kSwiglu: gate rows then up rows are two matrices of M)
  Problem p;
  auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
    BufferSpec b;
    b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
    p.bufs.push_back(std::move(b));
    return p.bufs.size() - 1;
  };
  auto bytes_of_f = [](const std::vector<float>& v) { std::vector<uint8_t> b(v.size() * 4); std::memcpy(b.data(), v.data(), b.size()); return b; };
  const size_t iw = add("w", Role::Weights, 0, {});
  p.bufs[iw].init = pf_gpu_layout(c.ty, *c.gguf, M, K);
  p.bufs[iw].bytes = p.bufs[iw].init.size();
  size_t iw2 = 0;
  if (mode == kSwiglu) {
    iw2 = add("w2", Role::Weights, 0, {});
    p.bufs[iw2].init = pf_gpu_layout(c.ty, *oc.gguf2, M, K);
    p.bufs[iw2].bytes = p.bufs[iw2].init.size();
  }
  std::vector<uint8_t> xqv(static_cast<size_t>(K) * T), xdv(static_cast<size_t>(K / 8) * T), xsv(static_cast<size_t>(K / 4) * T);
  for (uint32_t t = 0; t < T; ++t) {
    std::memcpy(xqv.data() + static_cast<size_t>(t) * K, c.acts[t].q.data(), K);
    std::memcpy(xdv.data() + static_cast<size_t>(t) * (K / 8), c.acts[t].d.data(), K / 8);
    std::memcpy(xsv.data() + static_cast<size_t>(t) * (K / 4), c.acts[t].s.data(), K / 4);
  }
  const size_t ixq = add("xq", Role::Input, xqv.size(), xqv), ixd = add("xd", Role::Input, xdv.size(), xdv), ixs = add("xs", Role::Input, xsv.size(), xsv);
  size_t ir = 0, irout = 0, ilo = 0, irinv = 0, igam = 0, ix = 0, ioq = 0, iod = 0, ios = 0;
  uint32_t aux = 0, Nout = 0;   // Nout: columns of the act32 output
  if (mode == kRes) {
    aux = 264;
    ir = add("R", Role::Input, oc.R.size() * 4, bytes_of_f(oc.R));
    ilo = add("lo", Role::Input, oc.lo.size() * 4, bytes_of_f(oc.lo));
    irout = add("Rout", Role::Output, oc.R.size() * 4);
    p.checks = {Check{irout, Elem::F32, 1e-30, 0.0}};
  } else {
    Nout = mode == kHcUp ? 2048 : M;
    if (mode == kHcUp) {
      ir = add("R", Role::Input, oc.R.size() * 4, bytes_of_f(oc.R));
      irinv = add("rinv", Role::Input, oc.rinv.size() * 4, bytes_of_f(oc.rinv));
      igam = add("gamma", Role::Input, oc.gamma.size() * 4, bytes_of_f(oc.gamma));
      ix = add("x", Role::Output, static_cast<size_t>(T) * 2048 * 4);
    }
    ioq = add("oq", Role::Output, static_cast<size_t>(T) * Nout);
    iod = add("od", Role::Output, static_cast<size_t>(T) * Nout / 8);
    ios = add("os", Role::Output, static_cast<size_t>(T) * Nout / 4);
  }
  p.weight_bytes = static_cast<uint64_t>(Mrows) * rb;
  p.note = c.note;
  const uint32_t order = c.order, ksteps = 0;
  const uint32_t gx_w = mode == kHcUp ? 64 : (mode == kSwiglu ? (2 * M + bw - 1) / bw : (M + bw - 1) / bw), gx_t = (T + bt - 1) / bt;
  const size_t i_w = iw, i_w2 = iw2, i_xq = ixq, i_xd = ixd, i_xs = ixs, i_r = ir, i_rout = irout, i_lo = ilo, i_rinv = irinv, i_gam = igam, i_x = ix, i_oq = ioq, i_od = iod, i_os = ios;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PfPC pc;
    pc.w = a[i_w]; pc.aq = a[i_xq]; pc.ad = a[i_xd]; pc.as_ = a[i_xs];
    pc.M = M; pc.K = K; pc.T = T; pc.row_bytes = rb; pc.ldy = M; pc.order = order; pc.ksteps = ksteps; pc.aux = aux;
    if (mode == kRes) { pc.p[0] = a[i_r]; pc.p[1] = a[i_rout]; pc.p[2] = a[i_lo]; }
    else if (mode == kHcUp) { pc.p[0] = a[i_r]; pc.p[1] = a[i_rinv]; pc.p[2] = a[i_gam]; pc.p[3] = a[i_x]; pc.p[4] = a[i_oq]; pc.p[5] = a[i_od]; pc.p[6] = a[i_os]; }
    else { pc.w2 = mode == kSwiglu ? a[i_w2] : 0; pc.p[0] = a[i_oq]; pc.p[1] = a[i_od]; pc.p[2] = a[i_os]; }
    return std::vector<Launch>{order ? Launch::make(pc, gx_t, gx_w) : Launch::make(pc, gx_w, gx_t)};
  };

  const std::vector<uint32_t> toks = sample_tokens(T);
  auto ref = std::make_shared<RefY>(), ref2 = std::make_shared<RefY>();
  auto ocp = std::make_shared<OutCfg>(oc);
  auto ensure_ref = [=]() {
    if (!ref->y.empty()) return;
    *ref = ref_dense(c.ty, *c.gguf, M, K, c.acts, toks);   // hc_up: M = 8192 rows
    if (mode == kSwiglu) *ref2 = ref_dense(c.ty, *oc.gguf2, M, K, c.acts, toks);
  };
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    ensure_ref();
    if (mode != kRes) return;   // act32 outputs: validate()
    const size_t n = static_cast<size_t>(T) * 4 * 2048;
    out.expected[i_rout].assign(n * 4, kPoison);
    out.tol[i_rout].assign(n, 3e38);
    float* ro = reinterpret_cast<float*>(out.expected[i_rout].data());
    for (size_t si = 0; si < toks.size(); ++si) {
      const uint32_t t = toks[si];
      for (uint32_t s4 = 0; s4 < 4; ++s4) {
        const double w = 2.0 / (1.0 + std::exp(-static_cast<double>(ocp->lo[static_cast<size_t>(t) * 264 + 256 + s4]) * 0.25));
        for (uint32_t i = 0; i < 2048; ++i) {
          const size_t at = (static_cast<size_t>(t) * 4 + s4) * 2048 + i;
          const double y = ref->y[si * M + i];
          ro[at] = static_cast<float>(ocp->R[at] + y * w);
          out.tol[i_rout][at] = 1e-5 * (std::fabs(static_cast<double>(ocp->R[at])) * 0 + std::fabs(w) * ref->as[si * M + i]) + 3e-7 * std::fabs(ro[at]);
        }
      }
    }
  };
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    if (mode == kRes) return "";
    ensure_ref();
    const uint32_t nblk = Nout / 32;
    for (size_t si = 0; si < toks.size(); ++si) {
      const uint32_t t = toks[si];
      std::vector<float> v(Nout);
      std::vector<double> eps(Nout);
      for (uint32_t i = 0; i < Nout; ++i) {
        if (mode == kA32) { v[i] = static_cast<float>(ref->y[si * M + i]); eps[i] = 1.2e-5 * ref->as[si * M + i]; }
        else if (mode == kSwiglu) {
          const double g = ref->y[si * M + i], u = ref2->y[si * M + i];
          const double sg = g / (1.0 + std::exp(-g)), sig = 1.0 / (1.0 + std::exp(-g));
          v[i] = static_cast<float>(sg * u);
          eps[i] = 1.2e-5 * (std::fabs(u) * (sig + std::fabs(g) * sig * (1 - sig)) * ref->as[si * M + i] + std::fabs(sg) * ref2->as[si * M + i]) + 1e-6 * std::fabs(v[i]);
        } else {   // hc_up
          double sum[4];
          double e = 0;
          for (uint32_t s4 = 0; s4 < 4; ++s4) {
            const size_t row = static_cast<size_t>(s4) * 2048 + i;
            const double G = ref->y[si * 8192 + row], sig = 1.0 / (1.0 + std::exp(-G));
            const double xn = (static_cast<double>(ocp->R[(static_cast<size_t>(t) * 4 + s4) * 2048 + i]) * ocp->rinv[static_cast<size_t>(t) * 4 + s4]) * ocp->gamma[row];
            sum[s4] = sig * xn;
            e += std::fabs(xn) * 0.25 * 1.2e-5 * ref->as[si * 8192 + row];
          }
          v[i] = static_cast<float>(0.25 * (sum[0] + sum[1] + sum[2] + sum[3]));
          eps[i] = 0.25 * e + 3e-7 * std::fabs(v[i]);
        }
      }
      if (mode == kHcUp) {
        const float* xg = reinterpret_cast<const float*>(got[i_x].data());
        for (uint32_t i = 0; i < Nout; ++i)
          if (std::fabs(static_cast<double>(xg[static_cast<size_t>(t) * 2048 + i]) - v[i]) > eps[i] + 1e-12) return strf("x float: token %u column %u got %.9g expected %.9g (eps %.3g)", t, i, xg[static_cast<size_t>(t) * 2048 + i], v[i], eps[i]);
      }
      const int8_t* q = reinterpret_cast<const int8_t*>(got[i_oq].data()) + static_cast<size_t>(t) * Nout;
      const float* d = reinterpret_cast<const float*>(got[i_od].data()) + static_cast<size_t>(t) * nblk;
      const int32_t* sg = reinterpret_cast<const int32_t*>(got[i_os].data()) + static_cast<size_t>(t) * nblk * 2;
      for (uint32_t b = 0; b < nblk; ++b) {
        std::string m = check_block(v.data() + b * 32, eps.data() + b * 32, q + b * 32, d[b], sg[2 * b], sg[2 * b + 1]);
        if (!m.empty()) return strf("act32 output token %u block %u: %s", t, b, m.c_str());
      }
    }
    return "";
  };
  return p;
}

OutCfg make_out(const GenCtx& c, int ty, int mode) {
  OutCfg oc;
  PfCfg& g = oc.base;
  g.ty = ty;
  g.M = c.shape.u32("m");
  g.K = c.shape.u32("k");
  g.T = c.shape.u32("t");
  g.order = static_cast<uint32_t>(c.shape.get("order", 1));
  g.cfg = c.variant.get("cfg");
  g.kind = c.kind;
  oc.mode = mode;
  Rng& rng = c.rng;
  *g.gguf = synth_weights(ty, "random", g.M, g.K, rng);
  if (mode == kSwiglu) *oc.gguf2 = synth_weights(ty, "random", g.M, g.K, rng);
  for (uint32_t t = 0; t < g.T; ++t) g.acts.push_back(make_act("random", g.K, rng));
  if (mode == kRes || mode == kHcUp) {
    oc.R.resize(static_cast<size_t>(g.T) * 4 * 2048);
    for (auto& v : oc.R) v = static_cast<float>(rng.normal() * 3.0);
  }
  if (mode == kRes) {
    oc.lo.resize(static_cast<size_t>(g.T) * 264);
    for (auto& v : oc.lo) v = static_cast<float>(rng.normal() * 2.0);
  }
  if (mode == kHcUp) {
    oc.rinv.resize(static_cast<size_t>(g.T) * 4);
    for (auto& v : oc.rinv) v = static_cast<float>(rng.uniform(0.2, 2.0));
    oc.gamma.resize(8192);
    for (auto& v : oc.gamma) v = static_cast<float>(rng.uniform(0.5, 1.5));
  }
  g.note = strf("%s %u x %u, %u tokens, output mode %d", pf_name(ty), g.M, g.K, g.T, mode);
  return oc;
}

std::vector<int64_t> out_cfgs(int ty, int mode) {
  if (mode == kRes) return {cfg_of(ty, 0, 64, 0) + 10000, cfg_of(ty, 3, 64, 0) + 10000, cfg_of(ty, 6, 64, 0) + 10000, cfg_of(ty, 7, 64, 0) + 10000};
  if (mode == kA32) return {cfg_of(ty, 0, 64, 0) + 20000};
  if (mode == kSwiglu) return {30010, 30110};
  return {40040, 40710};
}

void define_out(KernelDef& k, int ty, int mode, std::vector<int64_t> cfg_override = {}) {
  k.shader = "pf_mm";
  const char* what = mode == kRes ? "residual write-back (hc_write)" : mode == kA32 ? "act32 output" : mode == kSwiglu ? "gate/up SwiGLU + act32" : "hc_up stream mix + act32";
  k.doc = strf("prefill GEMM %s weights, epilogue: %s", pf_name(ty), what);
  const std::vector<int64_t> cfgs = cfg_override.empty() ? out_cfgs(ty, mode) : cfg_override;
  k.shader_axis("cfg", cfgs, cfgs[0]);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random"};
  k.valid = [ty](const Params& v, const Params& s) { return cfg_wave(v.get("cfg")) == v.get("wave") && s.get("k") % pf_k_multiple(ty) == 0; };
  auto S = [](int64_t m, int64_t kk, int64_t t, int64_t order = 1) { return Params{{"m", m}, {"k", kk}, {"t", t}, {"order", order}}; };
  const int64_t km = pf_k_multiple(ty);
  if (mode == kRes) {
    k.parity_shapes = {S(2048, km, 1), S(2048, 2 * km, 37), S(2048, km, 200, 0), S(2048, 4 * km, 129)};
    k.bench_shapes = {S(2048, 4096, 2048), S(2048, 4096, 512)};
  } else if (mode == kA32) {
    k.parity_shapes = {S(32, km, 1), S(96, km, 37), S(160, 2 * km, 129, 0), S(256, 2 * km, 200)};
    k.bench_shapes = {S(12288, 2048, 2048)};
  } else if (mode == kSwiglu) {
    k.parity_shapes = {S(64, 64, 1), S(96, 128, 37), S(512, 2048, 129, 0), S(160, 256, 200)};
    k.bench_shapes = {S(512, 2048, 2048)};
  } else {
    k.parity_shapes = {S(8192, 256, 1), S(8192, 256, 37), S(8192, 256, 129, 0), S(8192, 256, 200)};
    k.bench_shapes = {S(8192, 256, 2048)};
  }
  k.generate = [ty, mode](const GenCtx& c) {
    OutCfg oc = make_out(c, ty, mode);
    return build_out(oc);
  };
}

}  // namespace

RUE_KERNEL(pf_mm_res_q8) { define_out(k, kPQ8, kRes); }
RUE_KERNEL(pf_mm_res_q4) { define_out(k, kPQ4, kRes); }
RUE_KERNEL(pf_mm_res_q5) { define_out(k, kPQ5, kRes); }
RUE_KERNEL(pf_mm_res_q6) { define_out(k, kPQ6, kRes); }
RUE_KERNEL(pf_mm_res_iq4) { define_out(k, kPIQ4, kRes); }
RUE_KERNEL(pf_mm_a32_q8) { define_out(k, kPQ8, kA32); }
RUE_KERNEL(pf_mm_a32_q4) { define_out(k, kPQ4, kA32); }
RUE_KERNEL(pf_mm_a32_q5) { define_out(k, kPQ5, kA32); }
RUE_KERNEL(pf_mm_a32_q6) { define_out(k, kPQ6, kA32); }
RUE_KERNEL(pf_mm_a32_iq4) { define_out(k, kPIQ4, kA32); }
RUE_KERNEL(pf_mm_swiglu) { define_out(k, kPQ8, kSwiglu); }
RUE_KERNEL(pf_mm_hcup) { define_out(k, kPQ8, kHcUp); }
// cost attribution of the hc_up epilogue (PF_XB of pf_mm.comp: 1 no R loads, 2 no x store, 4 no act32): WRONG numbers, bench with --no-verify only
RUE_KERNEL(pf_mm_xb_hcup) { define_out(k, kPQ8, kHcUp, {40040, 140040, 240040, 440040, 740040}); }
