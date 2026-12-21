#include "engine/mtp_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>

#include "common/common.hpp"
#include "engine/kv_cache.hpp"

namespace rue::engine {

namespace {

// ---- push-constant mirrors (copied from decode_plan.cpp, which keeps them in an anonymous namespace; std430, 64-bit members first) ----------------------------
struct PcMat { uint64_t w, y; uint32_t row_begin, rows; };
struct PcK { uint64_t xq, xd, xs; uint32_t nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs; PcMat m[8]; };
struct PcF { uint64_t x; uint32_t nunits, row_bytes, pos, ring_len, ystride, x_cs, pad; PcMat m[8]; };
struct PcHcNorm { uint64_t R, gamma, rinv, xq, xd, xs, xn; uint32_t pad; };
struct PcHcWrite { uint64_t rin, y, lo, rout; uint32_t lo_stride, pad; };
struct PcHcWrite2 { uint64_t rin, y, y2, lo, rout; uint32_t lo_stride, pad; };
struct PcAttnPrep { uint64_t qraw, kraw, vraw, ikraw, qnw, knw, iknw, qn, kc, vc, ikring, pooled, qdbg, kdbg, pdbg; uint32_t pos0, pad0; };
struct PcAttnPart { uint64_t qn, kc, vc, part, sel; uint32_t pos0, pad0; };
struct PcAttnMerge { uint64_t part, qraw, oq, od, os_, opre, ogated; uint32_t pos0, pad0; };
struct PcIdxScore { uint64_t iqraw, qnw, pooled, score, iqout; uint32_t pos0, score_stride, pad0, pad1; };
struct PcIdxSelect { uint64_t score, sel; uint32_t pos0, score_stride, pad0, pad1; };
struct PcSwiglu { uint64_t g, u, sg, oq, od, os; };
struct PcHeadExact { uint64_t pre, low, xq, xd, xs, logits, lst_id, lst_val, pairs, cnt, samp, lse; uint32_t rows, nwg, samp_stride, pad0; };   // samp = 0: no sampling noise
struct PcHeadPre { uint64_t pre, b3, xq, xd, xs, cand_id, cand_sc, low, kappa, uflag, pairs, cnt, ctrl, result, samp; uint32_t rows, nwg, samp_stride, pad0; };   // FUSE = 0 form: the fields after cand_sc are unused
static_assert(sizeof(PcHeadExact) == 112 && sizeof(PcHeadPre) == 136, "head mirrors (glsl/head_exact.comp, head_pre.comp)");
struct PcHeadRescore { uint64_t pre, low, xq, xd, xs, cand_id, lst_id, lst_val; uint32_t rows, nwg; };
// the mtp_* kernels (src/kernels/glsl/mtp_*.comp)
struct PcIn { uint64_t h, emb, idx, hnorm, enorm, xq, xd, xs; uint32_t h_stride, emb_stride; };
struct PcHcUp { uint64_t w, lo, R, rinv, gamma, x, xq, xd, xs; uint32_t lo_stride, pad; };
struct PcGu { uint64_t gate, up, xq, xd, xs, logits, ids, wts, hq, hd, hs; uint32_t stride, pad; };
struct PcDown { uint64_t down, ids, wts, hq, hd, hs, y; uint32_t stride, pad; };
struct PcPick { uint64_t lst_id, lst_val, ids, out; uint32_t nwg, step; uint64_t samp; };

static_assert(sizeof(PcK) == 248 && sizeof(PcF) == 232, "dense push mirrors");
static_assert(sizeof(PcAttnPrep) == 128 && sizeof(PcAttnPart) == 48 && sizeof(PcAttnMerge) == 64, "sequence kernel mirrors");
static_assert(sizeof(PcIdxScore) == 56 && sizeof(PcIdxSelect) == 32, "index mirrors");
static_assert(sizeof(PcHcNorm) == 64 && sizeof(PcHcWrite) == 40 && sizeof(PcIn) == 72 && sizeof(PcHcUp) == 80 && sizeof(PcGu) == 96 && sizeof(PcDown) == 64 && sizeof(PcPick) == 48,
              "mtp push mirrors");

vk::PipelineDesc pd(const char* shader, std::initializer_list<std::pair<uint32_t, uint32_t>> spec) {
  vk::PipelineDesc d;
  d.shader = shader;
  for (auto& s : spec) d.spec.set(s.first, s.second);
  d.subgroup = 32;
  return d;
}

struct A32 {
  std::string q, d, s;
};
struct Mat {
  std::string w;
  uint64_t woff = 0;
  uint32_t rows = 0;
  std::string y;
  uint64_t yoff = 0;
};

constexpr uint32_t kRowBytesK(uint32_t K) { return K / 256 * 144; }

// Common builder state shared by the chain and the catch-up plan.
class B {
 public:
  B(const MtpModel& m, const MtpState& st, StepPlan& plan) : m_(m), st_(st), p_(plan) {}

  struct St {
    PlanStage* s;
    uint32_t idx;
  };
  St stage(const std::string& name, const std::string& group) {
    PlanStage& s = p_.add_stage(name, group, "mtp");
    return St{&s, static_cast<uint32_t>(p_.stages().size() - 1)};
  }
  PlanDispatch& add(St& st, const char* kernel, const vk::PipelineDesc& pipe, uint32_t gx, uint32_t gy, uint32_t size) {
    PlanDispatch& d = p_.add(*st.s, kernel, pipe, gx, gy, 1);
    d.size(size);
    last_stage = st.idx;
    last_disp = static_cast<uint32_t>(st.s->dispatches.size() - 1);
    return d;
  }
  std::string ws(const std::string& n, uint64_t bytes) {
    p_.declare(n, bytes);
    return n;
  }
  A32 act32(const std::string& n, uint64_t count) {
    A32 a{n + ".q", n + ".d", n + ".s"};
    ws(a.q, count);
    ws(a.d, count / 8);
    ws(a.s, count / 4);
    return a;
  }
  std::string weight(const char* role) {
    const MtpTensor& t = m_.t(role);
    const std::string n = std::string("w.") + role;
    if (!p_.buffers().count(n)) p_.declare_external(n, t.address, t.bytes);
    return n;
  }
  std::string ext(const std::string& n, uint64_t addr, uint64_t bytes) {
    if (!p_.buffers().count(n)) p_.declare_external(n, addr, bytes);
    return n;
  }
  bool is_external(const std::string& n) const {
    auto it = p_.buffers().find(n);
    return it != p_.buffers().end() && it->second.external;
  }

  // Q4_K mat-vec against act32 columns [col0, col0 + cols) of `x` (all matrices share K); output rows of column c at ystride * (c - col0) from the matrix base
  void mvk(St& st, uint32_t cols, uint32_t K, const A32& x, uint32_t col0, const std::vector<Mat>& mats, uint32_t ystride, bool declare_writes = true) {
    const uint32_t lpr = K <= 512 ? 8 : 16, wg = 128, rpw = wg / lpr, nmat = static_cast<uint32_t>(mats.size());
    uint32_t groups = 0;
    PcK pc{};
    pc.nunits = K / 64;
    pc.row_bytes = kRowBytesK(K);
    pc.ystride = ystride;
    pc.xq_cs = K; pc.xd_cs = K / 8; pc.xs_cs = K / 4;
    for (uint32_t i = 0; i < nmat; ++i) {
      pc.m[i].rows = mats[i].rows;
      pc.m[i].row_begin = groups * rpw;
      groups += (mats[i].rows + rpw - 1) / rpw;
    }
    PlanDispatch& d = add(st, "mv_k", pd("mv_k", {{0, wg}, {1, lpr}, {2, 1}, {3, cols}, {4, 1}, {5, 0}, {6, nmat}, {7, 0}, {9, 0}}), groups, 1, sizeof(PcK));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcK, xq), x.q, uint64_t(col0) * K).addr(offsetof(PcK, xd), x.d, uint64_t(col0) * K / 8).addr(offsetof(PcK, xs), x.s, uint64_t(col0) * K / 4);
    d.rd(x.q).rd(x.d).rd(x.s);
    for (uint32_t i = 0; i < nmat; ++i) {
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, w), mats[i].w, mats[i].woff);
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, y), mats[i].y, mats[i].yoff + uint64_t(col0) * ystride);
      d.rd(mats[i].w);
      if (declare_writes && !is_external(mats[i].y)) d.wr(mats[i].y);
    }
  }

  // BF16 / F32 mat-vec against float columns of x
  void mvf(St& st, bool f32, uint32_t cols, uint32_t K, const std::string& x, const std::vector<Mat>& mats, uint32_t ystride) {
    const uint32_t ty = f32 ? 1 : 0;
    uint32_t wg, lpr;
    if (f32) { wg = 64; lpr = 64; }
    else if (mats[0].rows <= 64) { wg = 256; lpr = 256; }
    else { wg = 128; lpr = 128; }
    const uint32_t rpw = wg / lpr, nmat = static_cast<uint32_t>(mats.size());
    uint32_t groups = 0;
    PcF pc{};
    pc.nunits = K / 8;
    pc.row_bytes = K * (f32 ? 4 : 2);
    pc.ystride = ystride;
    pc.x_cs = K * 4;
    for (uint32_t i = 0; i < nmat; ++i) {
      pc.m[i].rows = mats[i].rows;
      pc.m[i].row_begin = groups * rpw;
      groups += (mats[i].rows + rpw - 1) / rpw;
    }
    PlanDispatch& d = add(st, "mv_f", pd("mv_f", {{0, wg}, {1, lpr}, {2, ty}, {3, cols}, {4, 1}, {6, nmat}, {8, 32}}), groups, 1, sizeof(PcF));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcF, x), x).rd(x);
    for (uint32_t i = 0; i < nmat; ++i) {
      d.addr(offsetof(PcF, m) + i * sizeof(PcMat) + offsetof(PcMat, w), mats[i].w, mats[i].woff);
      d.addr(offsetof(PcF, m) + i * sizeof(PcMat) + offsetof(PcMat, y), mats[i].y, mats[i].yoff);
      d.rd(mats[i].w);
      if (!is_external(mats[i].y)) d.wr(mats[i].y);
    }
  }

  // hyper-connection read (or the head mixer): hc_norm -> mv_k Q4_K (down) -> mtp_hc_up (Q4_K up + stream mix + act32 of x). `lo_rows` = 260 (inject rows) or 256.
  // Outputs: "hc.lo" [cols][lo_rows], "x" float [cols][2048], "x.a" act32.
  void hc_read(const std::string& P, const char* norm_role, const char* down_role, const char* up_role, uint32_t lo_rows, const std::string& R, uint32_t cols) {
    const std::string gamma = weight(norm_role), wd = weight(down_role), wu = weight(up_role);
    ws("hc.lo", uint64_t(cols) * 260 * 4);
    ws("hc.rinv", uint64_t(cols) * 16);
    ws("x", uint64_t(cols) * 2048 * 4);
    A32 xn = act32("hc.xn", uint64_t(cols) * 8192);
    A32 xa = act32("x.a", uint64_t(cols) * 2048);
    {
      St st = stage(P + ".norm", "hc_norm");
      PlanDispatch& d = add(st, "hc_norm", pd("hc_norm", {{1, cols}, {2, 1}, {3, 0}, {4, 0}}), 8, cols, sizeof(PcHcNorm));
      d.addr(offsetof(PcHcNorm, R), R).addr(offsetof(PcHcNorm, gamma), gamma).addr(offsetof(PcHcNorm, rinv), "hc.rinv").addr(offsetof(PcHcNorm, xq), xn.q)
          .addr(offsetof(PcHcNorm, xd), xn.d).addr(offsetof(PcHcNorm, xs), xn.s).addr(offsetof(PcHcNorm, xn), xn.q);   // OUT_XN = 0: any valid address
      d.rd(R).rd(gamma).wr("hc.rinv").wr(xn.q).wr(xn.d).wr(xn.s);
    }
    {
      St st = stage(P + ".down", "hc_down");
      mvk(st, cols, 8192, xn, 0, {Mat{wd, 0, lo_rows, "hc.lo", 0}}, lo_rows * 4);
    }
    {
      St st = stage(P + ".up", "hc_up");
      PlanDispatch& d = add(st, "mtp_hc_up", pd("mtp_hc_up", {{1, cols}, {5, 0}}), 64, 1, sizeof(PcHcUp));
      PcHcUp pc{};
      pc.lo_stride = lo_rows;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcUp, w), wu).addr(offsetof(PcHcUp, lo), "hc.lo").addr(offsetof(PcHcUp, R), R).addr(offsetof(PcHcUp, rinv), "hc.rinv")
          .addr(offsetof(PcHcUp, gamma), gamma).addr(offsetof(PcHcUp, x), "x").addr(offsetof(PcHcUp, xq), xa.q).addr(offsetof(PcHcUp, xd), xa.d).addr(offsetof(PcHcUp, xs), xa.s);
      d.rd(wu).rd("hc.lo").rd(R).rd("hc.rinv").rd(gamma).wr("x").wr(xa.q).wr(xa.d).wr(xa.s);
    }
  }

  void hc_write(const std::string& name, const std::string& R, const std::string& y) {
    St st = stage(name, "hc_write");
    PlanDispatch& d = add(st, "hc_write", pd("hc_write", {{0, 256}, {1, 1}}), 8, 1, sizeof(PcHcWrite));
    PcHcWrite pc{};
    pc.lo_stride = 260;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcHcWrite, rin), R).addr(offsetof(PcHcWrite, y), y).addr(offsetof(PcHcWrite, lo), "hc.lo").addr(offsetof(PcHcWrite, rout), R);
    d.rd(R).rd(y).rd("hc.lo").wr(R);
  }

  const MtpModel& m_;
  const MtpState& st_;
  StepPlan& p_;
  uint32_t last_stage = 0, last_disp = 0;
};

constexpr uint32_t kExpertStride = 512 * 1152;   // bytes of one gate / up expert (512 rows of 1152) = of one down expert (2048 rows of 288)

}  // namespace

int MtpChainPlan::stage_index(const std::string& name) const {
  const auto& st = plan.stages();
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i].name == name) return static_cast<int>(i);
  return -1;
}

// ======================================================================================================================================
// the draft chain
// ======================================================================================================================================
std::unique_ptr<MtpChainPlan> build_mtp_chain_plan(const MtpModel& model, const MtpState& state, const MtpChainConfig& cfg, const MtpChainExternals& ext) {
  if (cfg.depth < 1 || cfg.depth > 4) fail("build_mtp_chain_plan: depth %u (1..4)", cfg.depth);
  auto out = std::make_unique<MtpChainPlan>();
  out->cfg = cfg;
  StepPlan& plan = out->plan;
  B b(model, state, plan);
  const uint32_t cells = state.cells(), nblocks = cells / dims::block_tokens;
  const uint32_t rows_now = cfg.shortlist_rows ? cfg.shortlist_rows : model.rows();
  const uint32_t nwg_cap = (model.capacity_rows() + 1023) / 1024;
  if (nwg_cap > 64) fail("build_mtp_chain_plan: %u head workgroups (mtp_pick merges at most 64 lists)", nwg_cap);

  plan.declare_external("mtp.h_in", ext.h_in, 8192 * 4);
  plan.declare_external("mtp.emb_in", ext.emb_in, 4096);
  plan.declare_external("mtp.res", ext.result, 32ull * cfg.depth);
  if (cfg.noise) plan.declare_external("mtp.samp", ext.samp, 32ull * cfg.depth);
  plan.declare_external("mtp.emb_table", model.emb_table(), uint64_t(model.capacity_rows()) * 4096);
  plan.declare_external("mtp.ids", model.ids_map(), uint64_t(model.capacity_rows()) * 4);
  plan.declare_external("head.pre", model.head_pre(), uint64_t(model.capacity_rows()) * 656);
  plan.declare_external("head.low", model.head_low(), uint64_t(model.capacity_rows()) * 1024);
  plan.declare_external("st.kv_k", state.kv_k.address, state.kv_k.size);
  plan.declare_external("st.kv_v", state.kv_v.address, state.kv_v.size);
  plan.declare_external("st.idx_raw", state.idx_raw.address, state.idx_raw.size);
  plan.declare_external("st.pooled", state.pooled.address, state.pooled.size);

  b.ws("R", 4 * 2048 * 4);
  b.ws("y", 2048 * 4);
  b.ws("hd.dummy", 64);
  b.ws("hd.lst_id", uint64_t(nwg_cap) * 20 * 4);
  b.ws("hd.lst_val", uint64_t(nwg_cap) * 20 * 4);
  b.ws("hd.cand_id", uint64_t(nwg_cap) * 32 * 4);
  b.ws("hd.cand_sc", uint64_t(nwg_cap) * 32 * 4);
  A32 in = b.act32("mtp.in", 4 * 4096);
  const std::string R = "R";
  auto pos_at = [&](uint32_t off, uint32_t step) { out->pos_refs.push_back(MtpPosRef{b.last_stage, b.last_disp, off, step}); };

  for (uint32_t j = 0; j < cfg.depth; ++j) {
    const std::string P = strf("S%u", j);
    const bool sparse = j >= cfg.first_sparse;
    out->step_stage.push_back(static_cast<uint32_t>(plan.stages().size()));
    // ---- input ----
    {
      B::St st = b.stage(P + ".in", "in");
      PlanDispatch& d = b.add(st, "mtp_in", pd("mtp_in", {{1, 1}, {2, j > 0 ? 1u : 0u}}), 4, 1, sizeof(PcIn));
      PcIn pc{};
      pc.h_stride = 8192 * 4;
      pc.emb_stride = 4096;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      if (j == 0) {
        d.addr(offsetof(PcIn, h), "mtp.h_in").addr(offsetof(PcIn, emb), "mtp.emb_in").addr(offsetof(PcIn, idx), "mtp.res");
        out->h_in = MtpAddrRef{b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcIn, h))};
        out->emb_in = MtpAddrRef{b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcIn, emb))};
        d.rd("mtp.h_in").rd("mtp.emb_in");
      } else {
        d.addr(offsetof(PcIn, h), R).addr(offsetof(PcIn, emb), "mtp.emb_table").addr(offsetof(PcIn, idx), "mtp.res", uint64_t(j - 1) * 32 + 12);
        d.rd(R).rd("mtp.res").rd("mtp.emb_table");
      }
      const std::string hn = b.weight("nextn.hnorm.weight"), en = b.weight("nextn.enorm.weight");
      d.addr(offsetof(PcIn, hnorm), hn).addr(offsetof(PcIn, enorm), en).addr(offsetof(PcIn, xq), in.q).addr(offsetof(PcIn, xd), in.d).addr(offsetof(PcIn, xs), in.s);
      d.rd(hn).rd(en).wr(in.q).wr(in.d).wr(in.s);
    }
    {
      B::St st = b.stage(P + ".eh", "eh_proj");
      b.mvk(st, 4, 4096, in, 0, {Mat{b.weight("nextn.eh_proj.weight"), 0, 2048, R, 0}}, 8192);
    }
    // ---- attention half ----
    b.hc_read(P + ".attn.hc", "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", 260, R, 1);
    {
      const std::string wq = b.weight("attn_q.weight"), wk = b.weight("attn_k.weight"), wv = b.weight("attn_v.weight"), wo = b.weight("attn_output.weight"),
                        wqn = b.weight("attn_q_norm.weight"), wkn = b.weight("attn_k_norm.weight"), wiq = b.weight("indexer.q_proj.weight"),
                        wik = b.weight("indexer.k_proj.weight"), wiqn = b.weight("indexer.q_norm.weight"), wikn = b.weight("indexer.k_norm.weight");
      b.ws("qraw", 8192 * 4);
      b.ws("kraw", 512 * 4);
      b.ws("vraw", 512 * 4);
      b.ws("ikraw", 128 * 4);
      if (sparse) b.ws("iqraw", 512 * 4);
      b.ws("qn", 16 * 256 * 4);
      b.ws("attn.part", uint64_t(16) * 33 * 260 * 4);
      A32 o = b.act32("attn.o", 4096);
      A32 xa{"x.a.q", "x.a.d", "x.a.s"};
      {
        B::St st = b.stage(P + ".attn.proj", "attn_proj");
        b.mvk(st, 1, 2048, xa, 0, {Mat{wq, 0, 8192, "qraw", 0}, Mat{wk, 0, 512, "kraw", 0}, Mat{wv, 0, 512, "vraw", 0}}, 0);
        std::vector<Mat> ms = {Mat{wik, 0, 128, "ikraw", 0}};
        if (sparse) ms.push_back(Mat{wiq, 0, 512, "iqraw", 0});
        b.mvf(st, false, 1, 2048, "x", ms, 0);
      }
      {
        B::St st = b.stage(P + ".attn.prep", "attn_prep");
        PlanDispatch& d = b.add(st, "attn_prep", kv_spec(pd("attn_prep", {{1, 1}}), state.kv_format()), 19, 1, sizeof(PcAttnPrep));
        d.addr(offsetof(PcAttnPrep, qraw), "qraw").addr(offsetof(PcAttnPrep, kraw), "kraw").addr(offsetof(PcAttnPrep, vraw), "vraw").addr(offsetof(PcAttnPrep, ikraw), "ikraw")
            .addr(offsetof(PcAttnPrep, qnw), wqn).addr(offsetof(PcAttnPrep, knw), wkn).addr(offsetof(PcAttnPrep, iknw), wikn).addr(offsetof(PcAttnPrep, qn), "qn")
            .addr(offsetof(PcAttnPrep, kc), "st.kv_k").addr(offsetof(PcAttnPrep, vc), "st.kv_v").addr(offsetof(PcAttnPrep, ikring), "st.idx_raw")
            .addr(offsetof(PcAttnPrep, pooled), "st.pooled");
        d.rd("qraw").rd("kraw").rd("vraw").rd("ikraw").rd(wqn).rd(wkn).rd(wikn).wr("qn");
        pos_at(offsetof(PcAttnPrep, pos0), j);
      }
      if (sparse) {
        b.ws("idx.score", uint64_t(std::max(nblocks, 1024u * idx_select_ept(nblocks))) * 4);   // idx_select (EPT 16, or 32 above 16,384 blocks) reads 1,024 x EPT scores whatever n is: the buffer must be that large
        b.ws("idx.q", 4 * 128 * 4);
        b.ws("idx.sel", 512 * 4);
        {
          B::St st = b.stage(P + ".attn.idx_score", "idx_score");
          PlanDispatch& d = b.add(st, "idx_score", pd("idx_score", {{1, 1}, {2, 64}}), (nblocks + 63) / 64, 1, sizeof(PcIdxScore));
          PcIdxScore pc{};
          pc.score_stride = nblocks;
          std::memcpy(d.push.data(), &pc, sizeof pc);
          d.addr(offsetof(PcIdxScore, iqraw), "iqraw").addr(offsetof(PcIdxScore, qnw), wiqn).addr(offsetof(PcIdxScore, pooled), "st.pooled")
              .addr(offsetof(PcIdxScore, score), "idx.score").addr(offsetof(PcIdxScore, iqout), "idx.q");
          d.rd("iqraw").rd(wiqn).wr("idx.score").wr("idx.q");
          pos_at(offsetof(PcIdxScore, pos0), j);
        }
        {
          B::St st = b.stage(P + ".attn.idx_select", "idx_select");
          PlanDispatch& d = b.add(st, "idx_select", pd("idx_select", {{1, idx_select_ept(nblocks)}}), 1, 1, sizeof(PcIdxSelect));
          PcIdxSelect pc{};
          pc.score_stride = nblocks;
          std::memcpy(d.push.data(), &pc, sizeof pc);
          d.addr(offsetof(PcIdxSelect, score), "idx.score").addr(offsetof(PcIdxSelect, sel), "idx.sel");
          d.rd("idx.score").wr("idx.sel");
          pos_at(offsetof(PcIdxSelect, pos0), j);
        }
      }
      {
        B::St st = b.stage(P + ".attn.part", "attn_part");
        const uint32_t hpw = 2;
        PlanDispatch& d = b.add(st, "attn_part", kv_spec(pd("attn_part", {{1, 1}, {2, hpw}, {3, sparse ? 1u : 0u}}), state.kv_format()), (16 / hpw) * 33, 1, sizeof(PcAttnPart));
        d.addr(offsetof(PcAttnPart, qn), "qn").addr(offsetof(PcAttnPart, kc), "st.kv_k").addr(offsetof(PcAttnPart, vc), "st.kv_v").addr(offsetof(PcAttnPart, part), "attn.part")
            .addr(offsetof(PcAttnPart, sel), sparse ? "idx.sel" : "attn.part");
        d.rd("qn").wr("attn.part");
        if (sparse) d.rd("idx.sel");
        pos_at(offsetof(PcAttnPart, pos0), j);
      }
      {
        B::St st = b.stage(P + ".attn.merge", "attn_merge");
        PlanDispatch& d = b.add(st, "attn_merge", kv_spec_merge(pd("attn_merge", {{1, 1}, {2, sparse ? 1u : 0u}}), state.kv_format()), 16, 1, sizeof(PcAttnMerge));
        d.addr(offsetof(PcAttnMerge, part), "attn.part").addr(offsetof(PcAttnMerge, qraw), "qraw").addr(offsetof(PcAttnMerge, oq), o.q).addr(offsetof(PcAttnMerge, od), o.d)
            .addr(offsetof(PcAttnMerge, os_), o.s);
        d.rd("attn.part").rd("qraw").wr(o.q).wr(o.d).wr(o.s);
        pos_at(offsetof(PcAttnMerge, pos0), j);
      }
      {
        B::St st = b.stage(P + ".attn.out", "attn_out");
        b.mvk(st, 1, 4096, o, 0, {Mat{wo, 0, 2048, "y", 0}}, 0);
      }
      b.hc_write(P + ".attn.write", R, "y");
    }
    // ---- feed-forward half ----
    b.hc_read(P + ".ffn.hc", "hc_ffn_norm.weight", "hc_ffn_down_inject.weight", "hc_ffn_up.weight", 260, R, 1);
    {
      const std::string wrt = b.weight("ffn_gate_inp.weight"), wsg = b.weight("ffn_gate_inp_shexp.weight"), wsgate = b.weight("ffn_gate_shexp.weight"),
                        wsup = b.weight("ffn_up_shexp.weight"), wsdown = b.weight("ffn_down_shexp.weight"), wge = b.weight("ffn_gate_exps.weight"),
                        wue = b.weight("ffn_up_exps.weight"), wde = b.weight("ffn_down_exps.weight");
      b.ws("moe.logits", 256 * 4);
      b.ws("moe.sg", 16);
      b.ws("sh.g", 512 * 4);
      b.ws("sh.u", 512 * 4);
      b.ws("moe.ids", 8 * 4);
      b.ws("moe.wts", 8 * 4);
      A32 hid = b.act32("moe.hid", 8 * 512);
      A32 sh = b.act32("sh.hid", 512);
      b.ws("sh.out", 2048 * 4);
      A32 xa{"x.a.q", "x.a.d", "x.a.s"};
      {
        B::St st = b.stage(P + ".ffn.router", "router");
        b.mvf(st, true, 1, 2048, "x", {Mat{wrt, 0, 256, "moe.logits", 0}, Mat{wsg, 0, 1, "moe.sg", 0}}, 0);
        b.mvk(st, 1, 2048, xa, 0, {Mat{wsgate, 0, 512, "sh.g", 0}, Mat{wsup, 0, 512, "sh.u", 0}}, 0);
      }
      {
        B::St st = b.stage(P + ".ffn.gate_up", "moe_gu");
        PlanDispatch& d = b.add(st, "mtp_moe_gu", pd("mtp_moe_gu", {{5, 0}}), 16, 8, sizeof(PcGu));
        PcGu pc{};
        pc.stride = kExpertStride;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcGu, gate), wge).addr(offsetof(PcGu, up), wue).addr(offsetof(PcGu, xq), xa.q).addr(offsetof(PcGu, xd), xa.d).addr(offsetof(PcGu, xs), xa.s)
            .addr(offsetof(PcGu, logits), "moe.logits").addr(offsetof(PcGu, ids), "moe.ids").addr(offsetof(PcGu, wts), "moe.wts").addr(offsetof(PcGu, hq), hid.q)
            .addr(offsetof(PcGu, hd), hid.d).addr(offsetof(PcGu, hs), hid.s);
        d.rd(wge).rd(wue).rd(xa.q).rd(xa.d).rd(xa.s).rd("moe.logits").wr("moe.ids").wr("moe.wts").wr(hid.q).wr(hid.d).wr(hid.s);
        PlanDispatch& e = b.add(st, "decode_swiglu", pd("decode_swiglu", {}), 1, 1, sizeof(PcSwiglu));
        e.addr(offsetof(PcSwiglu, g), "sh.g").addr(offsetof(PcSwiglu, u), "sh.u").addr(offsetof(PcSwiglu, sg), "moe.sg").addr(offsetof(PcSwiglu, oq), sh.q)
            .addr(offsetof(PcSwiglu, od), sh.d).addr(offsetof(PcSwiglu, os), sh.s);
        e.rd("sh.g").rd("sh.u").rd("moe.sg").wr(sh.q).wr(sh.d).wr(sh.s);
      }
      {
        B::St st = b.stage(P + ".ffn.down", "moe_down");
        const uint32_t wg = 128;
        PlanDispatch& d = b.add(st, "mtp_moe_down", pd("mtp_moe_down", {{0, wg}, {5, 0}}), 2048 / (wg / 8), 1, sizeof(PcDown));
        PcDown pc{};
        pc.stride = kExpertStride;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcDown, down), wde).addr(offsetof(PcDown, ids), "moe.ids").addr(offsetof(PcDown, wts), "moe.wts").addr(offsetof(PcDown, hq), hid.q)
            .addr(offsetof(PcDown, hd), hid.d).addr(offsetof(PcDown, hs), hid.s).addr(offsetof(PcDown, y), "y");
        d.rd(wde).rd("moe.ids").rd("moe.wts").rd(hid.q).rd(hid.d).rd(hid.s).wr("y");
        b.mvk(st, 1, 512, sh, 0, {Mat{wsdown, 0, 2048, "sh.out", 0}}, 0);
      }
      {
        B::St st = b.stage(P + ".ffn.write", "hc_write");
        PlanDispatch& d = b.add(st, "decode_hc_write2", pd("decode_hc_write2", {{0, 256}}), 8, 1, sizeof(PcHcWrite2));
        PcHcWrite2 pc{};
        pc.lo_stride = 260;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcHcWrite2, rin), R).addr(offsetof(PcHcWrite2, y), "y").addr(offsetof(PcHcWrite2, y2), "sh.out").addr(offsetof(PcHcWrite2, lo), "hc.lo")
            .addr(offsetof(PcHcWrite2, rout), R);
        d.rd(R).rd("y").rd("sh.out").rd("hc.lo").wr(R);
      }
    }
    // ---- the block's head mixer, the shortlist head, the pick ----
    b.hc_read(P + ".head.hc", "nextn.hc_head_norm.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight", 256, R, 1);
    const uint32_t nwg_now = (rows_now + 1023) / 1024;
    if (cfg.two_stage_head) {
      {
        B::St st = b.stage(P + ".head.pre", "head_pre");
        PlanDispatch& d = b.add(st, "head_pre", pd("head_pre", {{1, 1}, {2, 32}, {3, 2}, {5, 4}}), nwg_now, 1, sizeof(PcHeadPre));
        PcHeadPre pc{};
        pc.rows = rows_now;
        pc.nwg = nwg_now;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcHeadPre, pre), "head.pre").addr(offsetof(PcHeadPre, b3), "hd.dummy").addr(offsetof(PcHeadPre, xq), "x.a.q").addr(offsetof(PcHeadPre, xd), "x.a.d")
            .addr(offsetof(PcHeadPre, xs), "x.a.s").addr(offsetof(PcHeadPre, cand_id), "hd.cand_id").addr(offsetof(PcHeadPre, cand_sc), "hd.cand_sc");
        d.rd("head.pre").rd("x.a.q").rd("x.a.d").rd("x.a.s").wr("hd.cand_id").wr("hd.cand_sc");
        out->head_refs.push_back({b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcHeadPre, rows)), static_cast<uint32_t>(offsetof(PcHeadPre, nwg)), true});
      }
      {
        B::St st = b.stage(P + ".head.rescore", "head_rescore");
        PlanDispatch& d = b.add(st, "head_rescore", pd("head_rescore", {{1, 1}, {2, 32}, {3, 2}}), nwg_now, 1, sizeof(PcHeadRescore));
        PcHeadRescore pc{};
        pc.rows = rows_now;
        pc.nwg = nwg_now;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcHeadRescore, pre), "head.pre").addr(offsetof(PcHeadRescore, low), "head.low").addr(offsetof(PcHeadRescore, xq), "x.a.q")
            .addr(offsetof(PcHeadRescore, xd), "x.a.d").addr(offsetof(PcHeadRescore, xs), "x.a.s").addr(offsetof(PcHeadRescore, cand_id), "hd.cand_id")
            .addr(offsetof(PcHeadRescore, lst_id), "hd.lst_id").addr(offsetof(PcHeadRescore, lst_val), "hd.lst_val");
        d.rd("head.pre").rd("head.low").rd("x.a.q").rd("x.a.d").rd("x.a.s").rd("hd.cand_id").wr("hd.lst_id").wr("hd.lst_val");
        out->head_refs.push_back({b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcHeadRescore, rows)), static_cast<uint32_t>(offsetof(PcHeadRescore, nwg)), true});
      }
    } else {
      B::St st = b.stage(P + ".head.rows", "head");
      PlanDispatch& d = b.add(st, "head_exact", pd("head_exact", {{1, 1}, {2, 2}, {3, 0}, {4, 0}, {5, 4}}), nwg_now, 1, sizeof(PcHeadExact));
      PcHeadExact pc{};
      pc.rows = rows_now;
      pc.nwg = nwg_now;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadExact, pre), "head.pre").addr(offsetof(PcHeadExact, low), "head.low").addr(offsetof(PcHeadExact, xq), "x.a.q").addr(offsetof(PcHeadExact, xd), "x.a.d")
          .addr(offsetof(PcHeadExact, xs), "x.a.s").addr(offsetof(PcHeadExact, logits), "hd.dummy").addr(offsetof(PcHeadExact, lst_id), "hd.lst_id")
          .addr(offsetof(PcHeadExact, lst_val), "hd.lst_val").addr(offsetof(PcHeadExact, pairs), "hd.dummy").addr(offsetof(PcHeadExact, cnt), "hd.dummy");
      d.rd("head.pre").rd("head.low").rd("x.a.q").rd("x.a.d").rd("x.a.s").wr("hd.lst_id").wr("hd.lst_val");
      out->head_refs.push_back({b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcHeadExact, rows)), static_cast<uint32_t>(offsetof(PcHeadExact, nwg)), true});
    }
    {
      B::St st = b.stage(P + ".head.pick", "pick");
      PlanDispatch& d = b.add(st, "mtp_pick", pd("mtp_pick", {}), 1, 1, sizeof(PcPick));
      PcPick pc{};
      pc.nwg = nwg_now;
      pc.step = j;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcPick, lst_id), "hd.lst_id").addr(offsetof(PcPick, lst_val), "hd.lst_val").addr(offsetof(PcPick, ids), "mtp.ids").addr(offsetof(PcPick, out), "mtp.res");
      d.rd("hd.lst_id").rd("hd.lst_val").rd("mtp.ids");
      if (cfg.noise) d.addr(offsetof(PcPick, samp), "mtp.samp").rd("mtp.samp");
      out->head_refs.push_back({b.last_stage, b.last_disp, 0xFFFFFFFFu, static_cast<uint32_t>(offsetof(PcPick, nwg)), false});
    }
  }
  out->step_stage.push_back(static_cast<uint32_t>(plan.stages().size()));
  auto bad = plan.validate();
  if (!bad.empty()) {
    std::string msg = strf("mtp chain plan is invalid (%zu problems):", bad.size());
    for (size_t i = 0; i < bad.size() && i < 8; ++i) msg += "\n  " + bad[i];
    fail("%s", msg.c_str());
  }
  return out;
}

// ======================================================================================================================================
// the catch-up
// ======================================================================================================================================
std::unique_ptr<MtpCatchupPlan> build_mtp_catchup_plan(const MtpModel& model, const MtpState& state, uint32_t rows, const MtpChainExternals& ext) {
  if (rows < 1 || rows > 8) fail("build_mtp_catchup_plan: %u rows (1..8)", rows);
  auto out = std::make_unique<MtpCatchupPlan>();
  out->rows = rows;
  StepPlan& plan = out->plan;
  B b(model, state, plan);
  const uint32_t cols = rows * 4;
  plan.declare_external("mtp.h_in", ext.h_in, 8192 * 4);
  plan.declare_external("mtp.emb_in", ext.emb_in, 4096);
  plan.declare_external("mtp.res", ext.result, 32);
  plan.declare_external("st.kv_k", state.kv_k.address, state.kv_k.size);
  plan.declare_external("st.kv_v", state.kv_v.address, state.kv_v.size);
  plan.declare_external("st.idx_raw", state.idx_raw.address, state.idx_raw.size);
  plan.declare_external("st.pooled", state.pooled.address, state.pooled.size);
  const std::string R = b.ws("R", uint64_t(rows) * 4 * 2048 * 4);
  A32 in = b.act32("mtp.in", uint64_t(cols) * 4096);
  {
    B::St st = b.stage("C.in", "in");
    PlanDispatch& d = b.add(st, "mtp_in", pd("mtp_in", {{1, rows}, {2, 0}}), cols, 1, sizeof(PcIn));
    PcIn pc{};
    pc.h_stride = 8192 * 4;
    pc.emb_stride = 4096;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcIn, h), "mtp.h_in").addr(offsetof(PcIn, emb), "mtp.emb_in").addr(offsetof(PcIn, idx), "mtp.res");
    out->in = MtpAddrRef{b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcIn, h))};
    const std::string hn = b.weight("nextn.hnorm.weight"), en = b.weight("nextn.enorm.weight");
    d.addr(offsetof(PcIn, hnorm), hn).addr(offsetof(PcIn, enorm), en).addr(offsetof(PcIn, xq), in.q).addr(offsetof(PcIn, xd), in.d).addr(offsetof(PcIn, xs), in.s);
    d.rd("mtp.h_in").rd("mtp.emb_in").rd(hn).rd(en).wr(in.q).wr(in.d).wr(in.s);
  }
  {
    B::St st = b.stage("C.eh", "eh_proj");
    const std::string we = b.weight("nextn.eh_proj.weight");
    for (uint32_t c0 = 0, k = 0; c0 < cols; c0 += 8, ++k)
      b.mvk(st, std::min(8u, cols - c0), 4096, in, c0, {Mat{we, 0, 2048, R, 0}}, 8192, k == 0);
  }
  b.hc_read("C.attn.hc", "hc_attn_norm.weight", "hc_attn_down_inject.weight", "hc_attn_up.weight", 260, R, rows);
  {
    const std::string wk = b.weight("attn_k.weight"), wv = b.weight("attn_v.weight"), wqn = b.weight("attn_q_norm.weight"), wkn = b.weight("attn_k_norm.weight"),
                      wik = b.weight("indexer.k_proj.weight"), wikn = b.weight("indexer.k_norm.weight");
    b.ws("qraw", uint64_t(rows) * 16 * 512 * 4);   // never written: attn_prep's query heads run on whatever is there (their results go to qn and are not read)
    b.ws("qn", uint64_t(rows) * 16 * 256 * 4);
    b.ws("kraw", uint64_t(rows) * 512 * 4);
    b.ws("vraw", uint64_t(rows) * 512 * 4);
    b.ws("ikraw", uint64_t(rows) * 128 * 4);
    A32 xa{"x.a.q", "x.a.d", "x.a.s"};
    {
      B::St st = b.stage("C.attn.kv", "attn_proj");
      b.mvk(st, rows, 2048, xa, 0, {Mat{wk, 0, 512, "kraw", 0}, Mat{wv, 0, 512, "vraw", 0}}, 512 * 4);
      b.mvf(st, false, rows, 2048, "x", {Mat{wik, 0, 128, "ikraw", 0}}, 128 * 4);
    }
    {
      B::St st = b.stage("C.attn.prep", "attn_prep");
      PlanDispatch& d = b.add(st, "attn_prep", kv_spec(pd("attn_prep", {{1, rows}}), state.kv_format()), 19, rows, sizeof(PcAttnPrep));
      d.addr(offsetof(PcAttnPrep, qraw), "qraw").addr(offsetof(PcAttnPrep, kraw), "kraw").addr(offsetof(PcAttnPrep, vraw), "vraw").addr(offsetof(PcAttnPrep, ikraw), "ikraw")
          .addr(offsetof(PcAttnPrep, qnw), wqn).addr(offsetof(PcAttnPrep, knw), wkn).addr(offsetof(PcAttnPrep, iknw), wikn).addr(offsetof(PcAttnPrep, qn), "qn")
          .addr(offsetof(PcAttnPrep, kc), "st.kv_k").addr(offsetof(PcAttnPrep, vc), "st.kv_v").addr(offsetof(PcAttnPrep, ikring), "st.idx_raw")
          .addr(offsetof(PcAttnPrep, pooled), "st.pooled");
      d.rd("kraw").rd("vraw").rd("ikraw").rd(wqn).rd(wkn).rd(wikn);
      out->pos_refs.push_back(MtpPosRef{b.last_stage, b.last_disp, static_cast<uint32_t>(offsetof(PcAttnPrep, pos0)), 0});
    }
  }
  auto bad = plan.validate();
  if (!bad.empty()) {
    std::string msg = strf("mtp catch-up plan is invalid (%zu problems):", bad.size());
    for (size_t i = 0; i < bad.size() && i < 8; ++i) msg += "\n  " + bad[i];
    fail("%s", msg.c_str());
  }
  return out;
}

// ======================================================================================================================================
// executors
// ======================================================================================================================================
namespace {
std::unique_ptr<vk::Recorder> make_barrier_recorder(vk::Context& ctx) {
  auto r = std::make_unique<vk::Recorder>(ctx);
  r->begin();
  r->barrier();
  r->end();
  return r;
}
}  // namespace

MtpChain::MtpChain(vk::Context& ctx, vk::PipelineCache& pipes, const MtpModel& model, const MtpState& state, const MtpChainConfig& cfg, uint64_t result_addr, bool parity,
                   vk::ProfileMode profile, uint64_t samp_addr)
    : model_(model) {
  MtpChainExternals ext;
  ext.h_in = result_addr;     // placeholders (valid addresses): bind() sets the real ones
  ext.emb_in = result_addr;
  ext.result = result_addr;
  ext.samp = samp_addr;
  plan_ = build_mtp_chain_plan(model, state, cfg, ext);
  ws_ = std::make_unique<Workspace>(ctx, plan_->plan, parity);
  ExecOptions eo;
  eo.parity = parity;
  eo.profile = profile;
  exec_ = std::make_unique<PlanExecutor>(ctx, pipes, plan_->plan, *ws_, eo);
  lead_ = make_barrier_recorder(ctx);
  tail_ = make_barrier_recorder(ctx);
}

std::vector<const vk::Recorder*> MtpChain::recorders() const {
  std::vector<const vk::Recorder*> v{lead_.get()};
  for (const vk::Recorder* r : exec_->recorders()) v.push_back(r);
  v.push_back(tail_.get());
  return v;
}

void MtpChain::bind(uint32_t pos0, uint64_t h_addr, uint64_t emb_addr) {
  for (const MtpPosRef& r : plan_->pos_refs) exec_->set_u32(r.stage, r.disp, r.off, pos0 + r.step);
  exec_->set_u64(plan_->h_in.stage, plan_->h_in.disp, plan_->h_in.off, h_addr);
  exec_->set_u64(plan_->emb_in.stage, plan_->emb_in.disp, plan_->emb_in.off, emb_addr);
  const uint32_t rows = plan_->cfg.shortlist_rows ? plan_->cfg.shortlist_rows : model_.rows(), nwg = (rows + 1023) / 1024;
  for (const MtpChainPlan::HeadRef& h : plan_->head_refs) {
    if (h.off_rows != 0xFFFFFFFFu) exec_->set_u32(h.stage, h.disp, h.off_rows, rows);
    exec_->set_u32(h.stage, h.disp, h.off_nwg, nwg);
    if (h.grid) exec_->set_grid(h.stage, h.disp, nwg, 1, 1);
  }
  exec_->rerecord();
}

MtpCatchup::MtpCatchup(vk::Context& ctx, vk::PipelineCache& pipes, const MtpModel& model, const MtpState& state, uint32_t rows, bool parity, vk::ProfileMode profile) {
  MtpChainExternals ext;
  // placeholders: the head rows of the state's own arena serve as valid addresses until bind()
  ext.h_in = ext.emb_in = ext.result = state.kv_k.address;
  plan_ = build_mtp_catchup_plan(model, state, rows, ext);
  ws_ = std::make_unique<Workspace>(ctx, plan_->plan, parity);
  ExecOptions eo;
  eo.parity = parity;
  eo.profile = profile;
  exec_ = std::make_unique<PlanExecutor>(ctx, pipes, plan_->plan, *ws_, eo);
  lead_ = make_barrier_recorder(ctx);
  tail_ = make_barrier_recorder(ctx);
}

std::vector<const vk::Recorder*> MtpCatchup::recorders() const {
  std::vector<const vk::Recorder*> v{lead_.get()};
  for (const vk::Recorder* r : exec_->recorders()) v.push_back(r);
  v.push_back(tail_.get());
  return v;
}

void MtpCatchup::bind(uint32_t pos0, uint64_t h_addr, uint32_t h_stride, uint64_t emb_addr, uint32_t emb_stride) {
  for (const MtpPosRef& r : plan_->pos_refs) exec_->set_u32(r.stage, r.disp, r.off, pos0 + r.step);
  const MtpAddrRef& in = plan_->in;
  exec_->set_u64(in.stage, in.disp, in.off, h_addr);
  exec_->set_u64(in.stage, in.disp, in.off + 8, emb_addr);
  exec_->set_u32(in.stage, in.disp, static_cast<uint32_t>(offsetof(PcIn, h_stride)), h_stride);
  exec_->set_u32(in.stage, in.disp, static_cast<uint32_t>(offsetof(PcIn, emb_stride)), emb_stride);
  exec_->rerecord();
}

}  // namespace rue::engine
