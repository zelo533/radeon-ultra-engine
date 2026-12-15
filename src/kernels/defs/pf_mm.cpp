// pf_mm: dense quantised GEMM of prompt reading on the matrix cores (GLSL: glsl/pf_mm.comp).
// One registration per weight type: pf_mm_q8 / pf_mm_q4 / pf_mm_q5 / pf_mm_q6 / pf_mm_iq4 (synthetic
// weights and activations, kinds random / exact / adversarial) and pf_mm_real_<type> (real tensors of the model, RUE_MODEL).
// Shapes: m (weight rows), k, t (tokens), order (0: weight tiles run fastest, 1: token tiles fastest). Variant axes: cfg (the compile-time
// tile / wave / control configuration, see the table in the .comp) and wave (required subgroup size, must match the cfg).
//
// Output: float [T][M]. Checks: (T0, kind "exact": d = 1 and small integers, every sum exact in any order) zero tolerance against a double
// reference; (T1) every checked cell within 1e-5 of the sum of |terms| of the double reference built from the CPU decoders (src/quant) and the
// dequantised act32 input; (decode agreement) for Q8_0 / Q4_K / Q5_K / Q6_K every checked cell within 1e-4 relative (+ 1e-5 of the sum of |terms|)
// of the CPU emulation of the decode kernel (mv_k, glsl/include/dec_k.glsl). Big shapes check a sample of cells (first / last tokens and rows).
#include "kernels/defs/pf_mm_host.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::mvh;
using namespace rue::kernels::pfh;

namespace {

constexpr uint8_t kPoison = 0xCD;

Problem build_pf(const PfCfg& c) {
  const uint32_t M = c.M, K = c.K, T = c.T, rb = pf_row_bytes(c.ty, K);
  const uint32_t bt = static_cast<uint32_t>(cfg_tile_bt(c.cfg)), bw = static_cast<uint32_t>(cfg_tile_bw(c.cfg));
  Problem p;
  BufferSpec w;
  w.name = "w";
  w.role = Role::Weights;
  w.init = pf_gpu_layout(c.ty, *c.gguf, M, K);
  w.bytes = w.init.size();
  p.bufs.push_back(std::move(w));
  BufferSpec xq, xd, xs;
  xq.name = "xq"; xd.name = "xd"; xs.name = "xs";
  xq.role = xd.role = xs.role = Role::Input;
  xq.bytes = static_cast<size_t>(K) * T; xd.bytes = static_cast<size_t>(K / 8) * T; xs.bytes = static_cast<size_t>(K / 4) * T;
  xq.init.resize(xq.bytes); xd.init.resize(xd.bytes); xs.init.resize(xs.bytes);
  for (uint32_t t = 0; t < T; ++t) {
    const Act32& a = c.acts[t];
    std::memcpy(xq.init.data() + static_cast<size_t>(t) * K, a.q.data(), K);
    std::memcpy(xd.init.data() + static_cast<size_t>(t) * (K / 8), a.d.data(), K / 8);
    std::memcpy(xs.init.data() + static_cast<size_t>(t) * (K / 4), a.s.data(), K / 4);
  }
  p.bufs.push_back(std::move(xq)); p.bufs.push_back(std::move(xd)); p.bufs.push_back(std::move(xs));
  BufferSpec y;
  y.name = "y";
  y.role = Role::Output;
  y.bytes = static_cast<size_t>(T) * M * 4;
  p.bufs.push_back(std::move(y));
  if (!c.control) p.checks = {Check{4, Elem::F32, 1e-30, 0.0}};
  p.weight_bytes = static_cast<uint64_t>(M) * rb;
  p.note = c.note;

  const uint32_t gx_w = (M + bw - 1) / bw, gx_t = (T + bt - 1) / bt, order = c.order;
  p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
    PfPC pc;
    pc.w = a[0]; pc.y = a[4]; pc.aq = a[1]; pc.ad = a[2]; pc.as_ = a[3];
    pc.M = M; pc.K = K; pc.T = T; pc.row_bytes = rb; pc.ldy = M; pc.order = order;
    return std::vector<Launch>{order ? Launch::make(pc, gx_t, gx_w) : Launch::make(pc, gx_w, gx_t)};
  };

  // cells that are checked: everything when small, else the first / last 16 tokens x first / last 32 rows
  const bool all = static_cast<uint64_t>(M) * T <= 400000;
  auto tok_checked = [=](uint32_t t) { return all || t < 16 || t + 16 >= T; };
  auto row_checked = [=](uint32_t r) { return all || r < 32 || r + 32 >= M; };
  auto xdeq = std::make_shared<std::vector<std::vector<float>>>();
  for (uint32_t t = 0; t < T; ++t)
    if (tok_checked(t)) {
      std::vector<float> v(K);
      act32_dequantize(c.acts[t], v.data());
      xdeq->push_back(std::move(v));
    } else xdeq->emplace_back();
  const PfCfg cc = c;
  auto g_keep = c.gguf;
  auto absum = std::make_shared<std::unordered_map<size_t, double>>();
  p.reference = [=](const Blobs&, unsigned, Reference& out) {
    if (cc.control) return;
    out.expected[4].assign(static_cast<size_t>(T) * M * 4, kPoison);
    out.tol[4].assign(static_cast<size_t>(T) * M, 0.0);
    float* yo = reinterpret_cast<float*>(out.expected[4].data());
    std::vector<float> rowdeq(K);
    for (uint32_t r = 0; r < M; ++r) {
      if (!row_checked(r)) {
        for (uint32_t t = 0; t < T; ++t) { yo[static_cast<size_t>(t) * M + r] = 0.0f; out.tol[4][static_cast<size_t>(t) * M + r] = 3e38; }
        continue;
      }
      quant::dequantize(pf_gtype(cc.ty), g_keep->data() + static_cast<size_t>(r) * rb, rowdeq.data(), K);
      for (uint32_t t = 0; t < T; ++t) {
        const size_t idx = static_cast<size_t>(t) * M + r;
        if (!tok_checked(t)) { yo[idx] = 0.0f; out.tol[4][idx] = 3e38; continue; }
        double s = 0, as = 0;
        for (uint32_t k = 0; k < K; ++k) {
          const double term = static_cast<double>(rowdeq[k]) * static_cast<double>((*xdeq)[t][k]);
          s += term;
          as += std::fabs(term);
        }
        yo[idx] = static_cast<float>(s);
        (*absum)[idx] = as;
        out.tol[4][idx] = cc.kind == "exact" ? 0.0 : 1e-5 * as;
      }
    }
  };
  // decode agreement (Q8_0 / K-quants): the CPU emulation of mv_k's arithmetic on the same row and column, 1e-4 relative
  auto acts = std::make_shared<std::vector<Act32>>(c.acts);
  p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
    if (cc.control) return "";
    if (cc.kind == "adversarial" || cfg_a0(cc.cfg) || cc.ty == kPIQ4) return "";
    const float* yg = reinterpret_cast<const float*>(got[4].data());
    double worst = 0;
    std::string msg;
    for (uint32_t r = 0; r < M; ++r) {
      if (!row_checked(r) || (!all && r >= 8 && r + 8 < M)) continue;
      for (uint32_t t = 0; t < T; ++t) {
        if (!tok_checked(t) || (!all && t >= 4 && t + 4 < T)) continue;
        if (all && ((r * 7 + t * 3) % 5 != 0)) continue;   // a sample of the cells keeps the emulation cost low
        const float e = emul_row(cc.ty, g_keep->data() + static_cast<size_t>(r) * rb, K, (*acts)[t], 32);
        const float g = yg[static_cast<size_t>(t) * M + r];
        const double ab = (*absum)[static_cast<size_t>(t) * M + r];
        const double err = std::fabs(static_cast<double>(g) - e), lim = 1e-4 * std::fabs(e) + 1e-5 * ab;
        if (cc.kind == "exact" ? err != 0.0 : err > lim) return strf("decode agreement: token %u row %u got %.9g, mv_k arithmetic %.9g (|diff| %.3g > %.3g)", t, r, g, e, err, lim);
        worst = std::max(worst, lim > 0 ? err / lim : 0.0);
      }
    }
    (void)worst;
    return "";
  };
  return p;
}

std::vector<int64_t> cfg_list(int ty, bool control) {
  std::vector<int64_t> v;
  if (control) {
    v.push_back(cfg_of(ty, 0, 64, 1));
    v.push_back(cfg_of(ty, 0, 32, 1));
    return v;
  }
  for (int tile = 0; tile < 4; ++tile)
    for (int wave : {32, 64}) v.push_back(cfg_of(ty, tile, wave, 0));
  for (int tile : {6, 7, 8, 9}) v.push_back(cfg_of(ty, tile, 64, 0));   // 6 waves of wave64 (3 per SIMD): 128 x 192 and 192 x 128 tiles
  for (int d : {2, 3, 4, 5}) v.push_back(ty * 1000 + d * 10);   // experiments: LDS padding 0 / 2, wave grids 4x1 / 1x4 (128x128, wave64)
  v.push_back(70000 + ty * 1000 + 10);   // PF_PREF: scales read before the group's matrix instructions (wave64 128x128)
  v.push_back(70000 + ty * 1000);        //                                                              (wave32 128x128)
  return v;
}

bool pf_valid(const Params& v, const Params& s, int ty) {
  const int64_t cfg = v.get("cfg");
  if (cfg_wave(cfg) != v.get("wave")) return false;
  const int64_t K = s.get("k");
  if (K % pf_k_multiple(ty) != 0) return false;
  return true;
}

void define_pf(KernelDef& k, int ty, bool control = false, std::vector<int64_t> cfgs_override = {}) {
  k.shader = "pf_mm";
  k.doc = strf("prefill GEMM %s weights x act32 tokens on cooperative-matrix int8 (A-form)%s, output float [T][M]", pf_name(ty), control ? ", CONTROL A0 (no scale epilogue, wrong numbers)" : "");
  const std::vector<int64_t> cfgs = cfgs_override.empty() ? cfg_list(ty, control) : cfgs_override;
  k.shader_axis("cfg", cfgs, cfgs_override.empty() ? cfg_of(ty, 0, 64, control ? 1 : 0) : cfgs_override[0]);
  k.subgroup_axis("wave", {32, 64}, 64);
  k.kinds = {"random", "exact", "adversarial"};
  k.valid = [ty](const Params& v, const Params& s) { return pf_valid(v, s, ty); };
}

PfCfg make_cfg(const GenCtx& c, int ty) {
  PfCfg g;
  g.ty = ty;
  g.M = c.shape.u32("m");
  g.K = c.shape.u32("k");
  g.T = c.shape.u32("t");
  g.order = static_cast<uint32_t>(c.shape.get("order", 1));
  g.cfg = c.variant.get("cfg");
  g.kind = c.kind;
  return g;
}

void define_synth(KernelDef& k, int ty, bool control = false, std::vector<int64_t> cfgs_override = {}) {
  define_pf(k, ty, control, cfgs_override);
  auto S = [](int64_t m, int64_t kk, int64_t t, int64_t order = 1) { return Params{{"m", m}, {"k", kk}, {"t", t}, {"order", order}}; };
  const int64_t km = pf_k_multiple(ty);
  k.parity_shapes = {S(1, km, 1), S(17, km, 7), S(130, 2 * km, 37), S(260, km * 2, 200, 0), S(100, km, 129), S(256, 4 * km, 256)};
  if (ty == kPQ8) k.parity_shapes.push_back(S(260, 8192, 150));      // hc_down shape (K = 8192, 260 rows)
  if (ty == kPQ8) k.parity_shapes.push_back(S(300, 256, 129));       // hc_up K = 256
  k.bench_shapes = {S(12288, 2048, 2048), S(2048, 4096, 2048), S(8192, 2048, 2048), S(512, 2048, 2048)};
  if (512 % pf_k_multiple(ty) == 0) k.bench_shapes.push_back(S(2048, 512, 2048));   // shared-expert down: K = 512 exists for Q8_0 only in the model, but K-quants with K % 256 == 0 accept it
  if (ty == kPQ8) { k.bench_shapes.push_back(S(260, 8192, 2048)); k.bench_shapes.push_back(S(8192, 256, 2048)); }
  k.generate = [ty, control](const GenCtx& c) {
    PfCfg g = make_cfg(c, ty);
    Rng& rng = c.rng;
    *g.gguf = synth_weights(ty, c.kind, g.M, g.K, rng);
    for (uint32_t t = 0; t < g.T; ++t) g.acts.push_back(make_act(c.kind, g.K, rng));
    g.note = strf("%s %u x %u, %u tokens (%s%s)", pf_name(ty), g.M, g.K, g.T, c.kind.c_str(), static_cast<uint64_t>(g.M) * pf_row_bytes(ty, g.K) > (48u << 20) ? ", tiled random weights" : "");
    if (c.kind == "adversarial" && static_cast<uint64_t>(g.M) * pf_row_bytes(ty, g.K) > (48u << 20)) g.kind = "random";
    g.control = control;
    return build_pf(g);
  };
}

}  // namespace

RUE_KERNEL(pf_mm_q8) { define_synth(k, kPQ8); }
RUE_KERNEL(pf_mm_q4) { define_synth(k, kPQ4); }
RUE_KERNEL(pf_mm_q5) { define_synth(k, kPQ5); }
RUE_KERNEL(pf_mm_q6) { define_synth(k, kPQ6); }
RUE_KERNEL(pf_mm_iq4) { define_synth(k, kPIQ4); }
RUE_KERNEL(pf_mm_a0_q8) { define_synth(k, kPQ8, true); }   // control A0: the same kernel without the scale epilogue (wrong numbers; bench with --no-verify)
RUE_KERNEL(pf_mm_a0_q5) { define_synth(k, kPQ5, true); }
RUE_KERNEL(pf_mm_a0_q4) { define_synth(k, kPQ4, true); }
// ablation kernel (Q5_K, 128x128 wave64): cfg 80010 + 1000 * mask, see PF_ABL in pf_mm.comp; WRONG numbers except mask 0 (time attribution only; bench with --no-verify)
RUE_KERNEL(pf_mm_abl_q5) {
  define_synth(k, kPQ5, true, {80010, 81010, 82010, 84010, 88010, 96010, 112010, 83010, 87010, 128010});
  k.valid = [](const Params& v, const Params& s) { return v.get("wave") == 64 && s.get("k") % 256 == 0; };
}
// cost attribution kernels (PF_XA of pf_mm.comp: 1 epilogue twice, 2 matrix products twice, 4 fragments loaded once per step; combinations 3, 5), WRONG numbers
RUE_KERNEL(pf_mm_xa_q5) {
  define_synth(k, kPQ5, true, {210010, 220010, 230010, 240010, 250010, 280010, 580010, 790010});
  k.valid = [](const Params& v, const Params& s) { return v.get("wave") == 64 && s.get("k") % 256 == 0; };
}
RUE_KERNEL(pf_mm_xa_q8) {
  define_synth(k, kPQ8, true, {310010, 320010, 330010, 340010, 350010, 380010, 680010, 890010});
  k.valid = [](const Params& v, const Params& s) { return v.get("wave") == 64 && s.get("k") % 64 == 0; };
}
// FORM C (packed dot products on the same LDS tiles, no matrix instructions; correct numbers, full parity): cfg 60000 + type * 1000 + 110
RUE_KERNEL(pf_mm_c_q8) { define_synth(k, kPQ8, false, {60110}); }
RUE_KERNEL(pf_mm_c_q4) { define_synth(k, kPQ4, false, {61110}); }
RUE_KERNEL(pf_mm_c_q5) { define_synth(k, kPQ5, false, {62110}); }
RUE_KERNEL(pf_mm_c_q6) { define_synth(k, kPQ6, false, {63110}); }
RUE_KERNEL(pf_mm_c_iq4) { define_synth(k, kPIQ4, false, {64110}); }

// ---- real tensors ---------------------------------------------------------------------------------------------------------------
namespace {

struct RealCase {
  const char* name;      // tensor name
  int ty;
  const char* act_node;  // oracle node ("%d" = block) of the real input at position 7 of acts/short24, "" = random
  int act_nth;
  int block;
};
const RealCase kReal[] = {
    {"blk.6.attn_qkv_gate.weight", kPQ5, "hc_mixed-%d", 0, 6},     // 1  qkvz Q5_K
    {"blk.2.attn_qkv_gate.weight", kPQ4, "hc_mixed-%d", 0, 2},     // 2  qkvz Q4_K
    {"blk.5.attn_qkv_gate.weight", kPQ6, "hc_mixed-%d", 0, 5},     // 3  qkvz Q6_K
    {"blk.0.attn_qkv_gate.weight", kPIQ4, "hc_mixed-%d", 0, 0},    // 4  qkvz IQ4_XS
    {"blk.2.ssm_out.weight", kPQ5, "norm-%d", 0, 2},               // 5  ssm_out Q5_K
    {"blk.6.ssm_out.weight", kPQ6, "norm-%d", 0, 6},               // 6  ssm_out Q6_K
    {"blk.1.ssm_out.weight", kPQ4, "norm-%d", 0, 1},               // 7  ssm_out Q4_K
    {"blk.14.ssm_out.weight", kPQ8, "norm-%d", 0, 14},             // 8  ssm_out Q8_0
    {"blk.0.ssm_out.weight", kPIQ4, "norm-%d", 0, 0},              // 9  ssm_out IQ4_XS
    {"blk.11.attn_q.weight", kPQ5, "hc_mixed-%d", 0, 11},          // 10 attn_q Q5_K
    {"blk.27.attn_q.weight", kPQ4, "hc_mixed-%d", 0, 27},          // 11 attn_q Q4_K
    {"blk.23.attn_q.weight", kPQ6, "hc_mixed-%d", 0, 23},          // 12 attn_q Q6_K
    {"blk.3.attn_q.weight", kPIQ4, "hc_mixed-%d", 0, 3},           // 13 attn_q IQ4_XS
    {"blk.3.attn_output.weight", kPQ8, "", 0, 3},                  // 14 attn_output Q8_0
    {"blk.11.attn_output.weight", kPQ5, "", 0, 11},                // 15 attn_output Q5_K
    {"blk.0.ffn_gate_shexp.weight", kPQ8, "hc_mixed-%d", 1, 0},    // 16 shared gate (512 x 2048 Q8_0)
    {"blk.0.ffn_down_shexp.weight", kPQ8, "ffn_swiglu-%d", 0, 0},  // 17 shared down (2048 x 512 Q8_0)
    {"blk.0.hc_attn_down_inject.weight", kPQ8, "", 0, 0},          // 18 HC down + inject (260 x 8192 Q8_0)
    {"blk.0.hc_attn_up.weight", kPQ8, "", 0, 0},                   // 19 HC up (8192 x 256 Q8_0)
};
constexpr int kNReal = static_cast<int>(sizeof(kReal) / sizeof(kReal[0]));

void define_real(KernelDef& k, int ty) {
  define_pf(k, ty);
  k.kinds = {"real"};
  k.valid = [ty](const Params& v, const Params& s) {
    const int ci = static_cast<int>(s.get("case")) - 1;
    if (ci < 0 || ci >= kNReal || kReal[ci].ty != ty) return false;
    return pf_valid(v, s, ty);
  };
  if (have_model()) {
    for (int i = 0; i < kNReal; ++i) {
      if (kReal[i].ty != ty) continue;
      const gguf::Tensor* t = model_file().find(kReal[i].name);
      if (!t) continue;
      k.parity_shapes.push_back(Params{{"case", i + 1}, {"m", static_cast<int64_t>(t->n_rows())}, {"k", static_cast<int64_t>(t->row_elems())}, {"t", 2048}, {"order", 1}});
    }
    k.bench_shapes = k.parity_shapes;
  }
  k.generate = [ty](const GenCtx& c) {
    const RealCase& rc = kReal[static_cast<int>(c.shape.get("case")) - 1];
    const gguf::Tensor& tn = model_file().get(rc.name);
    PfCfg g = make_cfg(c, ty);
    g.kind = "real";
    g.M = static_cast<uint32_t>(tn.n_rows());
    g.K = static_cast<uint32_t>(tn.row_elems());
    g.gguf->assign(tn.data, tn.data + tn.nbytes);
    // activations: column 0 = the recorded vector (oracle, position 7) when there is one, the others scaled / perturbed copies
    // (realistic distribution at any token count; the matrix instructions do not depend on the values)
    std::vector<float> xv;
    std::string src = "random activations";
    if (rc.act_node[0] != 0 && !oracle_root().empty()) {
      try {
        OracleSet set(oracle_root() + "/acts/short24");
        char node[64];
        std::snprintf(node, sizeof node, rc.act_node, rc.block);
        xv = set.load_f32(set.get(7, node, rc.act_nth));
        if (xv.size() >= g.K) { xv.resize(g.K); src = std::string("oracle ") + node + " pos 7"; } else xv.clear();
      } catch (const rue::Error&) { xv.clear(); }
    }
    for (uint32_t t = 0; t < g.T; ++t) {
      if (!xv.empty()) {
        std::vector<float> v = xv;
        const float sc = t == 0 ? 1.0f : 0.5f + static_cast<float>(c.rng.uniform());
        for (uint32_t i = 0; i < g.K; ++i) v[i] = v[i] * sc * (t == 0 ? 1.0f : 1.0f + 0.3f * static_cast<float>(c.rng.normal()));
        g.acts.push_back(act32_quantize(v.data(), g.K));
      } else g.acts.push_back(make_act("random", g.K, c.rng));
    }
    g.note = strf("%s %u x %u, %u tokens, %s", rc.name, g.M, g.K, g.T, src.c_str());
    return build_pf(g);
  };
}

}  // namespace

RUE_KERNEL(pf_mm_real_q8) { define_real(k, kPQ8); }
RUE_KERNEL(pf_mm_real_q4) { define_real(k, kPQ4); }
RUE_KERNEL(pf_mm_real_q5) { define_real(k, kPQ5); }
RUE_KERNEL(pf_mm_real_q6) { define_real(k, kPQ6); }
RUE_KERNEL(pf_mm_real_iq4) { define_real(k, kPIQ4); }
