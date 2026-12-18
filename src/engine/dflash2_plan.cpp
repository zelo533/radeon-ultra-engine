#include "engine/dflash2_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include "common/common.hpp"

namespace rue::engine {

namespace {

using dfl::kD;

// ---- push-constant mirrors (std430, 64-bit members first; PcK / PcF / PcMat copied from decode_plan.cpp, which is not edited) ------------------------------------------------
struct PcMat { uint64_t w, y; uint32_t row_begin, rows; };
struct PcK { uint64_t xq, xd, xs; uint32_t nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs; PcMat m[8]; };
struct PcF { uint64_t x; uint32_t nunits, row_bytes, pos, ring_len, ystride, x_cs, pad; PcMat m[8]; };
struct PcCproj { uint64_t xq, xd, xs, w, dyn, x, base, oq, od, os; uint32_t row_bytes, dyns; };
struct PcRowop { uint64_t x, x1, dyn, base, res, gamma, hout, nout, oq, od, os; uint32_t xs, dyns; };
struct PcSwiglu { uint64_t g, u, oq, od, os; uint32_t n_blocks, pad; };
struct PcKvwrite { uint64_t kraw, vraw, kgamma, kring, vring, ctl; uint32_t kstride, layer_rows, ring_layer, pad; };
struct PcAttn { uint64_t qraw, kraw, vraw, qnw, knw, kring, vring, part, ctl; uint32_t qstride, kvstride, pad0, pad1; };
struct PcMerge { uint64_t part, oq, od, os, ofl; };
struct PcHead { uint64_t w, xq, xd, xs, logits, ctl; uint32_t rows, strip; };
struct PcTopk1 { uint64_t logits, lv, li; uint32_t rows, nchunk; };
struct PcTopk2 { uint64_t lv, li, idmap, cand, logit; uint32_t nchunk, pad; };
struct PcSel { uint64_t pred, succ, gate, cand, logit, score, ctl; };
struct PcWalk { uint64_t score, cand, logit, out_i, out_f; };
struct PcPack { uint64_t taps, oq, od, os, ctl; uint32_t n, pad; };
struct PcPackPf { uint64_t t[5], oq, od, os; uint32_t row0, n; };
struct PfPc { uint64_t w, y, aq, ad, as_, w2, p[7]; uint32_t M, K, T, row_bytes, ldy, row0, order, ksteps, aux, pad0, pad1, pad2; };   // pf_mm (glsl/pf_mm.comp), as prefill_plan.cpp

static_assert(sizeof(PcK) == 248 && sizeof(PcF) == 232, "dense push mirrors");
static_assert(sizeof(PcCproj) == 88, "dfl_cproj push mirror");
static_assert(sizeof(PcRowop) == 96 && sizeof(PcSwiglu) == 48 && sizeof(PcKvwrite) == 64 && sizeof(PcAttn) == 88 && sizeof(PcMerge) == 40, "dfl push mirrors");
static_assert(sizeof(PcPackPf) == 72 && sizeof(PfPc) == 152, "batched inject mirrors");
static_assert(sizeof(PcHead) == 56 && sizeof(PcTopk1) == 32 && sizeof(PcTopk2) == 48 && sizeof(PcSel) == 56 && sizeof(PcWalk) == 40 && sizeof(PcPack) == 48, "dfl push mirrors");

vk::PipelineDesc pd(const char* shader, std::initializer_list<std::pair<uint32_t, uint32_t>> spec, uint32_t subgroup = 32) {
  vk::PipelineDesc d;
  d.shader = shader;
  for (auto& s : spec) d.spec.set(s.first, s.second);
  d.subgroup = subgroup;
  return d;
}

struct A32 { std::string q, d, s; };
uint32_t row_wg();   // threads per row of dfl_rowop (RUE_D2_ROWWG: 256, 512 or 1024)
int knobi(const char* name, int def) {   // measuring knobs (env), the production value when unset
  const std::string v = env_str(name);
  return v.empty() ? def : std::stoi(v);
}

// Parameters of one mv_k product (8 columns): workgroup size, lanes per row, subgroup size, units in flight per lane, activation look-ahead. The values are the best of
// `rue-kbench bench mv_k --sweep` for the shape, measured on the card; the stage group names are those of the profile.
struct MvCfg { uint32_t wg = 128, lpr = 32, sub = 32, unr = 1, actd = 0; };
MvCfg mv_cfg(uint32_t type, const char* group, uint32_t K, uint32_t cols) {
  MvCfg c;
  const std::string g = group;
  if (cols <= 2) {   // the inject of one or two committed rows: not swept, the first configuration of the plan
    c.lpr = K == 10240 ? 16 : 32;
  } else if (type == dfl::kMatQ8_0) {
    c.actd = 8;
    if (g == "gateup") { c.lpr = 32; c.actd = 4; }
    else if (g == "down") { c.wg = 256; c.lpr = 8; c.actd = 2; }
    else if (g == "fc") { if (cols < 5) { c.wg = 256; c.lpr = 8; c.actd = 2; } else { c.lpr = 16; c.actd = 0; } }   // inject of 5 to 8 rows: the first configuration of the plan is faster
    else if (g == "qkv" || g == "kv") c.wg = 256;
    else if (g == "convproj") { c.wg = 256; c.actd = 4; }
  } else {   // Q4_K / Q5_K: decode-bound at 8 columns; the activation look-ahead pays on every shape
    c.actd = 8;
    if (g == "gateup") c.lpr = 16;
    else if (g == "down" || g == "fc") { c.lpr = 16; c.actd = 4; }
    else if (g == "convproj") c.actd = 4;
  }
  // measuring override (RUE_D2_MV="group=wg,lpr,sub,unr,actd;..."): in-place trials without a rebuild
  static const std::string ov = env_str("RUE_D2_MV");
  const std::string key = std::string(group) + "=";
  const size_t at = ov.find(key);
  if (!ov.empty() && at != std::string::npos && (at == 0 || ov[at - 1] == ';')) {
    unsigned a[5] = {c.wg, c.lpr, c.sub, c.unr, c.actd};
    std::sscanf(ov.c_str() + at + key.size(), "%u,%u,%u,%u,%u", &a[0], &a[1], &a[2], &a[3], &a[4]);
    c.wg = a[0]; c.lpr = a[1]; c.sub = a[2]; c.unr = a[3]; c.actd = a[4];
  }
  return c;
}

uint32_t row_wg() {
  static const uint32_t v = static_cast<uint32_t>(knobi("RUE_D2_ROWWG", 1024));
  return v;
}

struct MatRef {
  std::string w;
  uint64_t woff = 0;
  uint32_t rows = 0;
  std::string y;
  uint64_t yoff = 0;
};

constexpr uint32_t kRows = dfl::kBlock;

class Builder {
 public:
  Builder(DrafterGpu& d, const DrafterPlanOptions& o, std::unique_ptr<StepPlan> p) : d_(d), o_(o), p_(std::move(p)) {}
  StepPlan& plan() { return *p_; }
  std::unique_ptr<StepPlan> take() { return std::move(p_); }

  void ext(const std::string& n, uint64_t addr, uint64_t bytes) {
    if (!p_->buffers().count(n)) p_->declare_external(n, addr, bytes);
  }
  std::string ws(const std::string& n, uint64_t bytes) {
    if (!p_->buffers().count(n)) p_->declare(n, bytes);
    return n;
  }
  A32 act32(const std::string& n, uint32_t count) {
    A32 a{n + ".q", n + ".d", n + ".s"};
    ws(a.q, count);
    ws(a.d, count / 8);
    ws(a.s, count / 4);
    return a;
  }
  PlanStage& stage(const std::string& name, const std::string& group, const std::string& unit) { return p_->add_stage(name, group, unit); }
  bool is_external(const std::string& n) const { return p_->buffers().at(n).external; }
  static void rdwr(PlanDispatch& d, const std::string& n, bool write) {
    if (write) d.wr(n);
    else d.rd(n);
  }

  // Q8_0 mat-vec against act32, COLS columns, up to 8 matrices of the same K (one table): copy of the use of mv_k in decode_plan.cpp (dense()).
  // xoff_*: byte offsets into the three act32 arrays (a column offset); ystride: bytes between the output columns.
  void mvk(PlanStage& st, const char* group, uint32_t K, const A32& x, const std::vector<MatRef>& mats, uint32_t cols, uint32_t ystride, uint64_t xq_off = 0, uint64_t xd_off = 0, uint64_t xs_off = 0) {
    const uint32_t type = d_.mat_type;
    const MvCfg cfg = mv_cfg(type, group, K, cols);
    const uint32_t wg = cfg.wg, lpr = cfg.lpr, rpw = wg / lpr, nmat = static_cast<uint32_t>(mats.size());
    uint32_t groups = 0;
    PcK pc{};
    pc.nunits = K / 64;
    pc.row_bytes = static_cast<uint32_t>(dfl::mat_row_bytes(type, K));
    pc.ystride = ystride;
    pc.xq_cs = K; pc.xd_cs = K / 8; pc.xs_cs = K / 4;
    for (uint32_t i = 0; i < nmat; ++i) {
      pc.m[i].rows = mats[i].rows;
      pc.m[i].row_begin = groups * rpw;
      groups += (mats[i].rows + rpw - 1) / rpw;
    }
    PlanDispatch& d = p_->add(st, "mv_k", pd("mv_k", {{0, wg}, {1, lpr}, {2, type}, {3, cols}, {4, cfg.unr}, {5, 0}, {6, nmat}, {7, 0}, {9, 0}, {16, cfg.actd}}, cfg.sub), groups, 1, 1);
    d.size(sizeof(PcK));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcK, xq), x.q, xq_off).addr(offsetof(PcK, xd), x.d, xd_off).addr(offsetof(PcK, xs), x.s, xs_off);
    d.rd(x.q).rd(x.d).rd(x.s);
    for (uint32_t i = 0; i < nmat; ++i) {
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, w), mats[i].w, mats[i].woff);
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, y), mats[i].y, mats[i].yoff);
      d.rd(mats[i].w);
      if (!is_external(mats[i].y)) d.wr(mats[i].y);
    }
  }

  // BF16 mat-vec against float rows (selector_hidden)
  void mvf(PlanStage& st, uint32_t K, const std::string& x, uint64_t x_off, const MatRef& m, uint32_t cols, uint32_t ystride) {
    PcF pc{};
    pc.nunits = K / 8;
    pc.row_bytes = K * 2;
    pc.ystride = ystride;
    pc.x_cs = K * 4;
    pc.m[0].rows = m.rows;
    PlanDispatch& d = p_->add(st, "mv_f", pd("mv_f", {{0, 128}, {1, 128}, {2, 0}, {3, cols}, {4, 1}, {6, 1}, {8, 32}}), m.rows, 1, 1);
    d.size(sizeof(PcF));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcF, x), x, x_off).rd(x);
    d.addr(offsetof(PcF, m) + offsetof(PcMat, w), m.w, m.woff);
    d.addr(offsetof(PcF, m) + offsetof(PcMat, y), m.y, m.yoff);
    d.rd(m.w).wr(m.y);
  }

  // dfl_cproj: the conv projection of one sublayer (512 rows against the act32 `xa` of the normed rows) and the side-0 convolution + act32 `out` of the float rows `xf`
  // in one stage; the side-1 rows of the projection go to `dyn` (rows 256..511 of every column), read later by the rowop of the residual convolution.
  void cproj(PlanStage& st, const A32& xa, const std::string& xf, const std::string& w, const std::string& base, const std::string& dyn, const A32& out) {
    PlanDispatch& d = p_->add(st, "dfl_cproj", pd("dfl_cproj", {{2, d_.mat_type}}, 32), 128, 1, 1);
    d.size(sizeof(PcCproj));
    PcCproj pc{};
    pc.row_bytes = static_cast<uint32_t>(dfl::mat_row_bytes(d_.mat_type, kD));
    pc.dyns = 512;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcCproj, xq), xa.q).addr(offsetof(PcCproj, xd), xa.d).addr(offsetof(PcCproj, xs), xa.s).addr(offsetof(PcCproj, w), w).addr(offsetof(PcCproj, dyn), dyn)
        .addr(offsetof(PcCproj, x), xf).addr(offsetof(PcCproj, base), base).addr(offsetof(PcCproj, oq), out.q).addr(offsetof(PcCproj, od), out.d).addr(offsetof(PcCproj, os), out.s);
    d.rd(xa.q).rd(xa.d).rd(xa.s).rd(w).rd(xf).rd(base).wr(dyn).wr(out.q).wr(out.d).wr(out.s);
  }

  struct RowOp {
    uint32_t conv = 0, side = 0, res = 0, norm = 1, w_h = 0, w_n = 0, start = 0, rnd = 0, a32 = 1;
  };
  // one dfl_rowop dispatch over `rows` rows; unused pointers must be given as "" (they patch to the first buffer; never read)
  void rowop(PlanStage& st, uint32_t rows, const RowOp& r, const std::string& x, uint64_t x_off, const std::string& x1, uint64_t x1_off, const std::string& dyn,
             const std::string& base, const std::string& res, const std::string& gamma, const std::string& hout, const std::string& nout, const A32* out) {
    PlanDispatch& d = p_->add(st, "dfl_rowop",
                              pd("dfl_rowop", {{0, row_wg()}, {1, r.conv}, {2, r.side}, {3, r.res}, {4, r.norm}, {5, r.w_h}, {6, r.w_n}, {7, r.start}, {8, r.rnd}, {9, r.a32}}), rows, 1, 1);
    d.size(sizeof(PcRowop));
    PcRowop pc{};
    pc.xs = kD;
    pc.dyns = 512;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    const std::string dummy = x;
    auto put = [&](uint32_t off, const std::string& n, uint64_t boff, bool use, bool write) {
      d.addr(off, use ? n : dummy, use ? boff : 0);
      if (use) rdwr(d, n, write);
    };
    put(offsetof(PcRowop, x), x, x_off, true, false);
    put(offsetof(PcRowop, x1), x1, x1_off, r.start != 0, false);
    put(offsetof(PcRowop, dyn), dyn, 0, r.conv != 0, false);
    put(offsetof(PcRowop, base), base, 0, r.conv != 0, false);
    put(offsetof(PcRowop, res), res, 0, r.res != 0, false);
    put(offsetof(PcRowop, gamma), gamma, 0, r.norm != 0, false);
    put(offsetof(PcRowop, hout), hout, 0, r.w_h != 0, true);
    put(offsetof(PcRowop, nout), nout, 0, r.w_n != 0, true);
    if (r.a32 != 0 && out) {
      put(offsetof(PcRowop, oq), out->q, 0, true, true);
      put(offsetof(PcRowop, od), out->d, 0, true, true);
      put(offsetof(PcRowop, os), out->s, 0, true, true);
    } else {
      d.addr(offsetof(PcRowop, oq), dummy).addr(offsetof(PcRowop, od), dummy).addr(offsetof(PcRowop, os), dummy);
    }
  }

  DrafterGpu& d_;
  DrafterPlanOptions o_;
  std::unique_ptr<StepPlan> p_;
};

}  // namespace

// ---- forecast plan ------------------------------------------------------------------------------------------------------------------------------------------------------------------
std::unique_ptr<StepPlan> DrafterPlans::build_forecast() {
  Builder B(d_, o_, std::make_unique<StepPlan>());
  StepPlan& P = B.plan();
  const DrafterGpu& D = d_;
  const uint32_t R = kRows;
  const bool attn_mm = env_str("RUE_D2_ATTN") != "f32" && ctx_.info().coop_matrix;   // block attention on the matrix cores (dfl_attn_mm; needs VK_KHR_cooperative_matrix); RUE_D2_ATTN=f32: the f32 kernel (dfl_attn)
  const bool fuse_cp = knobi("RUE_D2_CPROJ", 1) != 0;             // the conv projection and the side-0 convolution as one stage (dfl_cproj); 0: two stages (mv_k, dfl_rowop)
  const uint64_t row_b = uint64_t(kD) * 4;                       // bytes of a row of 2048 floats
  // externals
  B.ext("ctl", D.ctl_address(), sizeof(dfl::Ctl));
  B.ext("out", D.out_address(), sizeof(dfl::Out));
  B.ext("ring.k", D.kring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  B.ext("ring.v", D.vring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  const uint64_t ring_layer_bytes = uint64_t(dfl::kRing) * 512;
  const uint32_t MT = D.mat_type;
  auto mb = [&](uint32_t rows, uint32_t K) { return uint64_t(rows) * dfl::mat_row_bytes(MT, K); };   // bytes of a matrix of the file
  for (uint32_t l = 0; l < dfl::kLayers; ++l) {
    const DrafterGpu::Layer& L = D.layers[l];
    auto w = [&](const char* n, uint64_t a, uint64_t bytes) { B.ext(strf("w.L%u.%s", l, n), a, bytes); };
    w("attn_norm", L.attn_norm, 8192); w("ffn_norm", L.ffn_norm, 8192); w("q_norm", L.q_norm, 512); w("k_norm", L.k_norm, 512);
    w("attn_conv_base", L.attn_conv_base, 32768); w("ffn_conv_base", L.ffn_conv_base, 32768);
    w("wq", L.wq, mb(2048, kD)); w("wk", L.wk, mb(256, kD)); w("wv", L.wv, mb(256, kD)); w("wo", L.wo, mb(2048, kD));
    w("gate", L.gate, mb(dfl::kFf, kD)); w("up", L.up, mb(dfl::kFf, kD)); w("down", L.down, mb(kD, dfl::kFf));
    w("attn_conv_proj", L.attn_conv_proj, mb(512, kD)); w("ffn_conv_proj", L.ffn_conv_proj, mb(512, kD));
  }
  B.ext("w.out_norm", D.out_norm, 8192);
  B.ext("w.sel_hidden", D.sel_hidden, 1048576);
  B.ext("w.sel_pred", D.sel_pred, uint64_t(D.n_vocab) * dfl::sel_row_bytes(D.sel_type));
  B.ext("w.sel_succ", D.sel_succ, uint64_t(D.n_vocab) * dfl::sel_row_bytes(D.sel_type));
  B.ext("w.head", D.head_rows, uint64_t(D.head_n) * 1680);
  if (D.head_idmap) B.ext("w.idmap", D.head_idmap, uint64_t(D.head_n) * 4);

  // workspace
  const uint64_t full = uint64_t(R) * kD * 4;
  B.ws("h", full); B.ws("h1", full); B.ws("nn", full); B.ws("q", full); B.ws("k", full); B.ws("v", full); B.ws("a", full); B.ws("m", full); B.ws("f", full);
  B.ws("dyn1", uint64_t(R) * 512 * 4); B.ws("dyn2", uint64_t(R) * 512 * 4);
  B.ws("gt", uint64_t(R) * dfl::kFf * 4); B.ws("up", uint64_t(R) * dfl::kFf * 4);
  const uint32_t npart = dfl::kRing / (32 * o_.attn_nsub) + 1;
  B.ws("part", uint64_t(dfl::kKvHeads) * npart * 64 * 132 * 4);
  const A32 nn_a = B.act32("nn.a", R * kD), nc_a = B.act32("nc.a", R * kD), ao_a = B.act32("ao.a", R * kD), m_a = B.act32("m.a", R * kD), m2_a = B.act32("m2.a", R * kD),
            sw_a = B.act32("sw.a", R * dfl::kFf), hn_a = B.act32("hn.a", R * kD);
  B.ws("hn", full);
  const uint32_t NC = dfl::kProposals;
  const uint32_t S = D.head_n;
  const uint32_t nchunk = (S + 2047) / 2048;
  B.ws("gate", uint64_t(NC) * dfl::kRank * 4);
  B.ws("logits", uint64_t(NC) * S * 4);
  B.ws("tk.lv", uint64_t(NC) * nchunk * 16 * 4); B.ws("tk.li", uint64_t(NC) * nchunk * 16 * 4);
  B.ws("cand", 8 * 16 * 4); B.ws("clogit", 8 * 16 * 4); B.ws("score", 8 * 16 * 16 * 4);

  // start: the block's embeddings (row 0 anchor, rows 1..7 mask token) -> h, and the attention norm of layer 0 -> nn, nn.a
  {
    PlanStage& st = B.stage("start", "norm", "start");
    Builder::RowOp r; r.norm = 1; r.w_h = 1; r.w_n = 1; r.start = 1; r.a32 = 1;
    B.rowop(st, R, r, "ctl", 64, "ctl", 64 + 8192, "", "", "", "w.L0.attn_norm", "h", "nn", &nn_a);
  }
  for (uint32_t l = 0; l < dfl::kLayers; ++l) {
    const std::string L = strf("L%u", l), pf = strf("w.L%u.", l);
    const std::string unit = L;
    if (l > 0 && !o_.fuse_norm) {
      PlanStage& st = B.stage(L + ".norm", "norm", unit);
      Builder::RowOp r; r.norm = 1; r.w_n = 1; r.a32 = 1;
      B.rowop(st, R, r, "h", 0, "", 0, "", "", "", pf + "attn_norm", "", "nn", &nn_a);
    }
    if (fuse_cp) {
      PlanStage& st = B.stage(L + ".cproj", "cproj", unit);
      B.cproj(st, nn_a, "nn", pf + "attn_conv_proj", pf + "attn_conv_base", "dyn1", nc_a);
    } else {
      {
        PlanStage& st = B.stage(L + ".convproj", "convproj", unit);
        B.mvk(st, "convproj", kD, nn_a, {{pf + "attn_conv_proj", 0, 512, "dyn1", 0}}, R, 512 * 4);
      }
      {
        PlanStage& st = B.stage(L + ".conv", "conv", unit);
        Builder::RowOp r; r.conv = 1; r.side = 0; r.norm = 0; r.a32 = 1;
        B.rowop(st, R, r, "nn", 0, "", 0, "dyn1", pf + "attn_conv_base", "", "", "", "", &nc_a);
      }
    }
    {
      PlanStage& st = B.stage(L + ".qkv", "qkv", unit);
      B.mvk(st, "qkv", kD, nc_a, {{pf + "wq", 0, 2048, "q", 0}, {pf + "wk", 0, 256, "k", 0}, {pf + "wv", 0, 256, "v", 0}}, R, kD * 4);
    }
    {
      PlanStage& st = B.stage(L + ".attn", "attn", unit);
      PlanDispatch& d = P.add(st, attn_mm ? "dfl_attn_mm" : "dfl_attn", pd(attn_mm ? "dfl_attn_mm" : "dfl_attn", {{1, o_.attn_nsub}}), npart, dfl::kKvHeads, 1);
      d.size(sizeof(PcAttn));
      PcAttn pc{};
      pc.qstride = kD; pc.kvstride = kD;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcAttn, qraw), "q").addr(offsetof(PcAttn, kraw), "k").addr(offsetof(PcAttn, vraw), "v").addr(offsetof(PcAttn, qnw), pf + "q_norm")
          .addr(offsetof(PcAttn, knw), pf + "k_norm").addr(offsetof(PcAttn, kring), "ring.k", l * ring_layer_bytes).addr(offsetof(PcAttn, vring), "ring.v", l * ring_layer_bytes)
          .addr(offsetof(PcAttn, part), "part").addr(offsetof(PcAttn, ctl), "ctl");
      d.rd("q").rd("k").rd("v").rd(pf + "q_norm").rd(pf + "k_norm").rd("ring.k").rd("ring.v").rd("ctl").wr("part");
    }
    {
      PlanStage& st = B.stage(L + ".merge", "merge", unit);
      PlanDispatch& d = P.add(st, "dfl_attn_merge", pd("dfl_attn_merge", {{1, npart}}), dfl::kHeads, R, 1);
      d.size(sizeof(PcMerge));
      PcMerge pc{};
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcMerge, part), "part").addr(offsetof(PcMerge, oq), ao_a.q).addr(offsetof(PcMerge, od), ao_a.d).addr(offsetof(PcMerge, os), ao_a.s);
      d.rd("part").wr(ao_a.q).wr(ao_a.d).wr(ao_a.s);
    }
    {
      PlanStage& st = B.stage(L + ".wo", "wo", unit);
      B.mvk(st, "wo", kD, ao_a, {{pf + "wo", 0, 2048, "a", 0}}, R, kD * 4);
    }
    {
      PlanStage& st = B.stage(L + ".convres", "convres", unit);
      Builder::RowOp r; r.conv = 1; r.side = 1; r.res = 1; r.norm = 1; r.w_h = 1; r.w_n = 1; r.a32 = 1;
      B.rowop(st, R, r, "a", 0, "", 0, "dyn1", pf + "attn_conv_base", "h", pf + "ffn_norm", "h1", "m", &m_a);
    }
    if (fuse_cp) {
      PlanStage& st = B.stage(L + ".ffncproj", "cproj", unit);
      B.cproj(st, m_a, "m", pf + "ffn_conv_proj", pf + "ffn_conv_base", "dyn2", m2_a);
    } else {
      {
        PlanStage& st = B.stage(L + ".ffnproj", "convproj", unit);
        B.mvk(st, "convproj", kD, m_a, {{pf + "ffn_conv_proj", 0, 512, "dyn2", 0}}, R, 512 * 4);
      }
      {
        PlanStage& st = B.stage(L + ".ffnconv", "conv", unit);
        Builder::RowOp r; r.conv = 1; r.side = 0; r.norm = 0; r.a32 = 1;
        B.rowop(st, R, r, "m", 0, "", 0, "dyn2", pf + "ffn_conv_base", "", "", "", "", &m2_a);
      }
    }
    {
      PlanStage& st = B.stage(L + ".gateup", "gateup", unit);
      B.mvk(st, "gateup", kD, m2_a, {{pf + "gate", 0, dfl::kFf, "gt", 0}, {pf + "up", 0, dfl::kFf, "up", 0}}, R, dfl::kFf * 4);
    }
    {
      PlanStage& st = B.stage(L + ".swiglu", "swiglu", unit);
      PlanDispatch& d = P.add(st, "dfl_swiglu", pd("dfl_swiglu", {}), (R * dfl::kFf / 32 + 7) / 8, 1, 1);
      d.size(sizeof(PcSwiglu));
      PcSwiglu pc{};
      pc.n_blocks = R * dfl::kFf / 32;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcSwiglu, g), "gt").addr(offsetof(PcSwiglu, u), "up").addr(offsetof(PcSwiglu, oq), sw_a.q).addr(offsetof(PcSwiglu, od), sw_a.d).addr(offsetof(PcSwiglu, os), sw_a.s);
      d.rd("gt").rd("up").wr(sw_a.q).wr(sw_a.d).wr(sw_a.s);
    }
    {
      PlanStage& st = B.stage(L + ".down", "down", unit);
      B.mvk(st, "down", dfl::kFf, sw_a, {{pf + "down", 0, 2048, "f", 0}}, R, kD * 4);
    }
    {
      PlanStage& st = B.stage(L + ".resid", "convres", unit);
      Builder::RowOp r; r.conv = 1; r.side = 1; r.res = 1; r.w_h = 1;
      const bool last = l + 1 == dfl::kLayers;
      if (last) {
        r.norm = 1; r.w_n = 1; r.rnd = 1; r.a32 = 1;
        B.rowop(st, R, r, "f", 0, "", 0, "dyn2", pf + "ffn_conv_base", "h1", "w.out_norm", "h", "hn", &hn_a);
      } else if (o_.fuse_norm) {
        r.norm = 1; r.w_n = 1; r.a32 = 1;
        B.rowop(st, R, r, "f", 0, "", 0, "dyn2", pf + "ffn_conv_base", "h1", strf("w.L%u.attn_norm", l + 1), "h", "nn", &nn_a);
      } else {
        r.norm = 0; r.a32 = 0;
        B.rowop(st, R, r, "f", 0, "", 0, "dyn2", pf + "ffn_conv_base", "h1", "", "h", "", nullptr);
      }
    }
  }
  // head: logits of the shortlist rows for the block rows 1..7 || selector gate, then the candidates, the pair scores and the walk
  {
    PlanStage& st = B.stage("head", "head", "head");
    PlanDispatch& d = P.add(st, "dfl_head", pd("dfl_head", {{1, NC}, {2, 2}}, 64), 1, 1, 1);
    const uint32_t strip = 4;   // rows per wave (measured best): 16 rows per workgroup of 4 waves
    d.gx = (S + 4 * strip - 1) / (4 * strip);
    d.size(sizeof(PcHead));
    PcHead pc{};
    pc.rows = S; pc.strip = strip;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcHead, w), "w.head").addr(offsetof(PcHead, xq), hn_a.q, 2048).addr(offsetof(PcHead, xd), hn_a.d, 256).addr(offsetof(PcHead, xs), hn_a.s, 512)
        .addr(offsetof(PcHead, logits), "logits").addr(offsetof(PcHead, ctl), "ctl");
    d.rd("ctl").rd("w.head").rd(hn_a.q).rd(hn_a.d).rd(hn_a.s).wr("logits");
    B.mvf(st, kD, "hn", row_b, {"w.sel_hidden", 0, dfl::kRank, "gate", 0}, NC, dfl::kRank * 4);
  }
  {
    PlanStage& st = B.stage("topk1", "topk", "head");
    PlanDispatch& d = P.add(st, "dfl_topk1", pd("dfl_topk1", {}), nchunk, NC, 1);
    d.size(sizeof(PcTopk1));
    PcTopk1 pc{};
    pc.rows = S; pc.nchunk = nchunk;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcTopk1, logits), "logits").addr(offsetof(PcTopk1, lv), "tk.lv").addr(offsetof(PcTopk1, li), "tk.li");
    d.rd("logits").wr("tk.lv").wr("tk.li");
  }
  {
    PlanStage& st = B.stage("topk2", "topk", "head");
    PlanDispatch& d = P.add(st, "dfl_topk2", pd("dfl_topk2", {}), NC, 1, 1);
    d.size(sizeof(PcTopk2));
    PcTopk2 pc{};
    pc.nchunk = nchunk;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcTopk2, lv), "tk.lv").addr(offsetof(PcTopk2, li), "tk.li").addr(offsetof(PcTopk2, cand), "cand").addr(offsetof(PcTopk2, logit), "clogit");
    d.rd("tk.lv").rd("tk.li").wr("cand").wr("clogit");
    if (D.head_idmap) d.addr(offsetof(PcTopk2, idmap), "w.idmap").rd("w.idmap");   // else the push word stays 0: identity
  }
  {
    PlanStage& st = B.stage("selscore", "selector", "head");
    PlanDispatch& d = P.add(st, "dfl_selscore", pd("dfl_selscore", {{1, D.sel_type}}), NC, dfl::kTopK, 1);
    d.size(sizeof(PcSel));
    PcSel pc{};
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcSel, pred), "w.sel_pred").addr(offsetof(PcSel, succ), "w.sel_succ").addr(offsetof(PcSel, gate), "gate").addr(offsetof(PcSel, cand), "cand")
        .addr(offsetof(PcSel, logit), "clogit").addr(offsetof(PcSel, score), "score").addr(offsetof(PcSel, ctl), "ctl");
    d.rd("w.sel_pred").rd("w.sel_succ").rd("gate").rd("cand").rd("clogit").rd("ctl").wr("score");
  }
  {
    PlanStage& st = B.stage("walk", "selector", "head");
    PlanDispatch& d = P.add(st, "dfl_walk", pd("dfl_walk", {}), 1, 1, 1);
    d.size(sizeof(PcWalk));
    PcWalk pc{};
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcWalk, score), "score").addr(offsetof(PcWalk, cand), "cand").addr(offsetof(PcWalk, logit), "clogit").addr(offsetof(PcWalk, out_i), "out")
        .addr(offsetof(PcWalk, out_f), "out", 144 * 4);
    d.rd("score").rd("cand").rd("clogit");
  }
  return B.take();
}

// ---- inject plan ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
std::unique_ptr<StepPlan> DrafterPlans::build_inject_batch() {
  if (!o_.pf_taps[0] || !o_.pf_tap_rows) fail("dflash2 batched inject: no prefill tap arrays (DrafterPlanOptions::pf_taps)");
  const uint32_t m = o_.batch_rows;
  Builder B(d_, o_, std::make_unique<StepPlan>());
  StepPlan& P = B.plan();
  const DrafterGpu& D = d_;
  B.ext("ctl", D.ctl_address(), sizeof(dfl::Ctl));
  for (uint32_t j = 0; j < 5; ++j) B.ext(strf("pt%u", j), o_.pf_taps[j], uint64_t(o_.pf_tap_rows) * dfl::kD * 4);
  B.ext("ring.k", D.kring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  B.ext("ring.v", D.vring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  B.ext("w.fc", D.fc, uint64_t(kD) * dfl::mat_row_bytes(D.mat_type, dfl::kTapRow));
  B.ext("w.enc_norm", D.enc_norm, 8192);
  B.ext("w.k_norm_all", D.k_norm_all, dfl::kLayers * 512);
  for (uint32_t l = 0; l < dfl::kLayers; ++l) {
    B.ext(strf("w.L%u.wk", l), D.layers[l].wk, uint64_t(256) * dfl::mat_row_bytes(D.mat_type, kD));
    B.ext(strf("w.L%u.wv", l), D.layers[l].wv, uint64_t(256) * dfl::mat_row_bytes(D.mat_type, kD));
  }
  const A32 tp = B.act32("tp", m * dfl::kTapRow), g_a = B.act32("g.a", m * kD);
  B.ws("u", uint64_t(m) * kD * 4);
  const uint64_t lay = uint64_t(m) * 256 * 4;   // bytes of one layer of kraw / vraw: [layer][m rows][256]
  if (!raw_) {   // external buffers (not workspace): the ten products below are ONE stage, and a workspace buffer may be written by one dispatch of a stage only
    vk::Arena::Options ao;
    ao.bytes = 2 * uint64_t(dfl::kLayers) * lay + 4096;
    ao.kind = vk::Arena::Kind::Device;
    ao.prefer_mapped = false;
    ao.name = "dfl-inject-raw";
    raw_ = std::make_unique<vk::Arena>(ctx_, ao);
    raw_k_ = raw_->alloc(uint64_t(dfl::kLayers) * lay).address;
    raw_v_ = raw_->alloc(uint64_t(dfl::kLayers) * lay).address;
  }
  B.ext("kraw", raw_k_, uint64_t(dfl::kLayers) * lay);
  B.ext("vraw", raw_v_, uint64_t(dfl::kLayers) * lay);
  auto gemm = [&](PlanStage& st, const char* tag, int cfg, uint32_t M, uint32_t K, const std::string& w, const A32& x, const std::string& y, uint64_t yoff, uint32_t ldy) {
    // cfg = tile configuration digits of pf_mm (BT x BW from the hundreds digit, wave from the tens digit); the weight type is added as thousands (1 Q4_K, 2 Q5_K)
    const uint32_t tile = (cfg / 100) % 10;
    cfg += 1000 * static_cast<int>(D.mat_type);
    const uint32_t bt = tile == 7 ? 192u : (tile == 0 || tile == 2 || tile == 4 || tile == 6 || tile == 8 || tile == 9) ? 128u : 64u;
    const uint32_t bw = tile == 6 ? 192u : tile == 5 ? 96u : (tile == 0 || tile == 1 || tile == 7 || tile == 8 || tile == 9) ? 128u : (tile == 4 ? 32u : 64u);
    PfPc pc{};
    pc.M = M; pc.K = K; pc.T = m; pc.row_bytes = static_cast<uint32_t>(dfl::mat_row_bytes(D.mat_type, K)); pc.ldy = ldy; pc.order = 0;
    PlanDispatch& d = P.add(st, tag, pd(strf("pf_mm_cfg%d", cfg).c_str(), {}, ((cfg / 10) % 10) ? 64 : 32), (M + bw - 1) / bw, (m + bt - 1) / bt, 1);
    d.size(sizeof(PfPc));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PfPc, w), w).addr(offsetof(PfPc, y), y, yoff).addr(offsetof(PfPc, aq), x.q).addr(offsetof(PfPc, ad), x.d).addr(offsetof(PfPc, as_), x.s);
    d.rd(w).rd(x.q).rd(x.d).rd(x.s);
    if (!B.is_external(y)) d.wr(y);
  };
  {
    PlanStage& st = B.stage("pack", "pack", "inject");
    PlanDispatch& d = P.add(st, "dfl_tappack_pf", pd("dfl_tappack_pf", {}, 32), (m * dfl::kTapRow + 255) / 256, 1, 1);
    d.size(sizeof(PcPackPf));
    PcPackPf pc{};
    pc.n = m * dfl::kTapRow;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    for (uint32_t j = 0; j < 5; ++j) d.addr(offsetof(PcPackPf, t) + 8 * j, strf("pt%u", j)).rd(strf("pt%u", j));
    d.addr(offsetof(PcPackPf, oq), tp.q).addr(offsetof(PcPackPf, od), tp.d).addr(offsetof(PcPackPf, os), tp.s);
    d.wr(tp.q).wr(tp.d).wr(tp.s);
  }
  {
    PlanStage& st = B.stage("fc", "fc", "inject");
    gemm(st, "pf_mm_fc", knobi("RUE_D2_FCCFG", 310), kD, dfl::kTapRow, "w.fc", tp, "u", 0, kD);
  }
  {
    PlanStage& st = B.stage("norm", "norm", "inject");
    Builder::RowOp r; r.norm = 1; r.a32 = 1;
    B.rowop(st, m, r, "u", 0, "", 0, "", "", "", "w.enc_norm", "", "", &g_a);
  }
  {
    PlanStage& st = B.stage("kv", "kv", "inject");
    const int kcfg = knobi("RUE_D2_KVCFG", 310);
    for (uint32_t l = 0; l < dfl::kLayers; ++l) {
      gemm(st, "pf_mm_wk", kcfg, 256, kD, strf("w.L%u.wk", l), g_a, "kraw", l * lay, 256);
      gemm(st, "pf_mm_wv", kcfg, 256, kD, strf("w.L%u.wv", l), g_a, "vraw", l * lay, 256);
    }
  }
  {
    PlanStage& st = B.stage("write", "kvwrite", "inject");
    PlanDispatch& d = P.add(st, "dfl_kvwrite", pd("dfl_kvwrite", {{1, 0}}, 32), m, dfl::kLayers, 1);
    d.size(sizeof(PcKvwrite));
    PcKvwrite pc{};
    pc.kstride = 256; pc.layer_rows = m; pc.ring_layer = dfl::kRing * 256;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcKvwrite, kraw), "kraw").addr(offsetof(PcKvwrite, vraw), "vraw").addr(offsetof(PcKvwrite, kgamma), "w.k_norm_all").addr(offsetof(PcKvwrite, kring), "ring.k")
        .addr(offsetof(PcKvwrite, vring), "ring.v").addr(offsetof(PcKvwrite, ctl), "ctl");
    d.rd("kraw").rd("vraw").rd("w.k_norm_all").rd("ctl");
  }
  return B.take();
}

std::unique_ptr<StepPlan> DrafterPlans::build_inject(uint32_t m, uint32_t pass) {
  Builder B(d_, o_, std::make_unique<StepPlan>());
  StepPlan& P = B.plan();
  const DrafterGpu& D = d_;
  B.ext("ctl", D.ctl_address(), sizeof(dfl::Ctl));
  B.ext("taps", o_.taps, uint64_t(o_.tap_rows) * dfl::kTapRow * 4);
  B.ext("ring.k", D.kring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  B.ext("ring.v", D.vring, uint64_t(dfl::kLayers) * dfl::kRing * 512);
  B.ext("w.fc", D.fc, uint64_t(kD) * dfl::mat_row_bytes(D.mat_type, dfl::kTapRow));
  B.ext("w.enc_norm", D.enc_norm, 8192);
  B.ext("w.k_norm_all", D.k_norm_all, dfl::kLayers * 512);
  for (uint32_t l = 0; l < dfl::kLayers; ++l) {
    B.ext(strf("w.L%u.wk", l), D.layers[l].wk, uint64_t(256) * dfl::mat_row_bytes(D.mat_type, kD));
    B.ext(strf("w.L%u.wv", l), D.layers[l].wv, uint64_t(256) * dfl::mat_row_bytes(D.mat_type, kD));
  }
  const uint32_t R = kRows;
  const A32 tp = B.act32("tp", m * dfl::kTapRow), g_a = B.act32("g.a", m * kD);
  B.ws("u", uint64_t(R) * kD * 4);
  B.ws("kraw", uint64_t(dfl::kLayers) * R * kD * 4);
  B.ws("vraw", uint64_t(dfl::kLayers) * R * kD * 4);
  {
    PlanStage& st = B.stage("pack", "pack", "inject");
    PlanDispatch& d = P.add(st, "dfl_tappack", pd("dfl_tappack", {{1, pass}}), (m * dfl::kTapRow + 255) / 256, 1, 1);
    d.size(sizeof(PcPack));
    PcPack pc{};
    pc.n = m * dfl::kTapRow;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcPack, taps), "taps").addr(offsetof(PcPack, oq), tp.q).addr(offsetof(PcPack, od), tp.d).addr(offsetof(PcPack, os), tp.s).addr(offsetof(PcPack, ctl), "ctl");
    d.rd("taps").rd("ctl").wr(tp.q).wr(tp.d).wr(tp.s);
  }
  {
    PlanStage& st = B.stage("fc", "fc", "inject");
    B.mvk(st, "fc", dfl::kTapRow, tp, {{"w.fc", 0, kD, "u", 0}}, m, kD * 4);
  }
  {
    PlanStage& st = B.stage("norm", "norm", "inject");
    Builder::RowOp r; r.norm = 1; r.a32 = 1;
    B.rowop(st, m, r, "u", 0, "", 0, "", "", "", "w.enc_norm", "", "", &g_a);
  }
  {
    PlanStage& st = B.stage("kv", "kv", "inject");
    std::vector<MatRef> a, b;   // wk of the 5 layers -> kraw, wv of the 5 layers -> vraw (two dispatches: each output buffer is written by one)
    const uint64_t lay = uint64_t(R) * kD * 4;
    for (uint32_t l = 0; l < dfl::kLayers; ++l) a.push_back({strf("w.L%u.wk", l), 0, 256, "kraw", l * lay});
    for (uint32_t l = 0; l < dfl::kLayers; ++l) b.push_back({strf("w.L%u.wv", l), 0, 256, "vraw", l * lay});
    B.mvk(st, "kv", kD, g_a, a, m, kD * 4);
    B.mvk(st, "kv", kD, g_a, b, m, kD * 4);
  }
  {
    PlanStage& st = B.stage("write", "kvwrite", "inject");
    PlanDispatch& d = P.add(st, "dfl_kvwrite", pd("dfl_kvwrite", {{1, pass}}, 32), m, dfl::kLayers, 1);
    d.size(sizeof(PcKvwrite));
    PcKvwrite pc{};
    pc.kstride = kD; pc.layer_rows = R; pc.ring_layer = dfl::kRing * 256;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcKvwrite, kraw), "kraw").addr(offsetof(PcKvwrite, vraw), "vraw").addr(offsetof(PcKvwrite, kgamma), "w.k_norm_all").addr(offsetof(PcKvwrite, kring), "ring.k")
        .addr(offsetof(PcKvwrite, vring), "ring.v").addr(offsetof(PcKvwrite, ctl), "ctl");
    d.rd("kraw").rd("vraw").rd("w.k_norm_all").rd("ctl");
    // the ring is state, not a workspace buffer
  }
  return B.take();
}

// ---- executors ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
DrafterPlans::DrafterPlans(vk::Context& ctx, vk::PipelineCache& pipes, DrafterGpu& drafter, const DrafterPlanOptions& opts) : ctx_(ctx), pipes_(pipes), d_(drafter), o_(opts) {}
DrafterPlans::~DrafterPlans() = default;

DrafterPlans::Unit DrafterPlans::finish(std::unique_ptr<StepPlan> p) {
  const std::vector<std::string> bad = p->validate();
  if (!bad.empty()) {
    std::string msg;
    for (const auto& b : bad) msg += "\n  " + b;
    fail("dflash2 plan invalid:%s", msg.c_str());
  }
  Unit u;
  u.plan = std::move(p);
  u.ws = std::make_unique<Workspace>(ctx_, *u.plan, o_.parity);
  ExecOptions eo;
  eo.parity = o_.parity;
  eo.profile = o_.profile;
  eo.single_cb = o_.single_cb && !o_.parity;
  u.ex = std::make_unique<PlanExecutor>(ctx_, pipes_, *u.plan, *u.ws, eo);
  return u;
}

DrafterPlans::Unit& DrafterPlans::forecast() {
  if (!fc_) fc_ = std::make_unique<Unit>(finish(build_forecast()));
  return *fc_;
}

DrafterPlans::Unit& DrafterPlans::inject(uint32_t m, uint32_t pass) {
  if (m < 1 || m > dfl::kMaxInject || pass >= dfl::kMaxPasses) fail("dflash2 inject(%u, %u): rows 1..8, pass 0..3", m, pass);
  const uint32_t key = m * 16 + pass;
  auto it = inj_.find(key);
  if (it == inj_.end()) it = inj_.emplace(key, std::make_unique<Unit>(finish(build_inject(m, pass)))).first;
  return *it->second;
}

DrafterPlans::Unit& DrafterPlans::inject_batch() {
  if (!batch_) batch_ = std::make_unique<Unit>(finish(build_inject_batch()));
  return *batch_;
}

void DrafterPlans::bind_batch(uint32_t row0) {
  Unit& u = inject_batch();
  u.ex->set_u32(0, 0, static_cast<uint32_t>(offsetof(PcPackPf, row0)), row0);
  u.ex->rerecord();
}

uint64_t DrafterPlans::workspace_bytes() const {
  uint64_t b = 0;
  if (batch_) b += batch_->ws->bytes();
  if (fc_) b += fc_->ws->bytes();
  for (const auto& kv : inj_) b += kv.second->ws->bytes();
  return b;
}

DrafterPlans::Counts DrafterPlans::counts(const Unit& u) const {
  Counts c;
  c.stages = u.plan->stages().size();
  c.dispatches = u.plan->dispatch_count();
  c.barriers = u.ex->barrier_count();
  return c;
}

}  // namespace rue::engine
