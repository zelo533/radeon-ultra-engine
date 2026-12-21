#include "engine/prefill_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <functional>

#include "common/common.hpp"
#include "engine/kv_cache.hpp"

namespace rue::engine {

namespace {

using gguf::Type;

// ---- push-constant mirrors of the pf_* kernels (std430, 64-bit members first); each is checked against the C++ mirror of the kernel's own test ----------
struct PfPc { uint64_t w, y, aq, ad, as_, w2, p[7]; uint32_t M, K, T, row_bytes, ldy, row0, order, ksteps, aux, pad0, pad1, pad2; };
struct PcHcNorm { uint64_t R, gamma, rinv, xq, xd, xs, xn; uint32_t T, pad; };
struct PcFin { uint64_t part, lo_raw, oq, od, os; uint32_t T, ldp, ldr, nsplit; };
struct FMat { uint64_t w, y; uint32_t rows, type, ldy, tile0; };
struct FPc { uint64_t x; FMat m[4]; uint32_t K, T, nmat, ntiles; };
struct PcGdn { uint64_t raw, ring, ba, convw, ssm_a, dtb, nrm, state, qh, kh, vh, gate, eg, of, oq, od, os_, pad_; uint32_t T, pos0, raw_stride, ring_stride, phase, ring_rows, flags, pad0; };
struct PcPle { uint64_t rows, emb, rin, key, value, g_key, g_query, g_conv, conv_w, ring, gs, rout; uint32_t T, pos0, phase, rows_stride, nrows, pad0, pad1, pad2; };
struct PcKv { uint64_t qraw, kraw, vraw, ikraw, iqraw, qnw, knw, iknw, iqnw, qn, kc, vc, ikring, pooled, iqh, iqdbg; uint32_t pos0, T; };
struct PcAttn { uint64_t qn, kc, vc, qraw, oq, od, os_, opre, ublk, umask, ucount; uint32_t pos0, T, ucap, pad0; };
struct PcIdxScore { uint64_t iqh, pooled, score; uint32_t pos0, T, trow0, stride; };
struct PcIdxSel { uint64_t score, sel; uint32_t pos0, stride, pad0, pad1; };
struct PcIdxUnion { uint64_t sel, ublk, umask, ucount; uint32_t pos0, T, trow0, ucap; };
struct PcBook { uint64_t logits, sel_id, sel_w, cnt, estart, items, ctrl, pair; uint32_t T, stage; };
struct PcGu { uint64_t w0, w1, items, ctrl, pair, xq, xd, xs, hq, hd, hs; };
struct PcDown { uint64_t w0, items, ctrl, pair, hq, hd, hs, out; };
struct PcComb { uint64_t pair, sel_w, shared_out, sgate, R, lo; uint32_t T, lo_stride; };
struct PcPackW { uint64_t w, o; uint32_t M, K, row_bytes, pad0; };
struct PcPackA { uint64_t q, d, s, o; uint32_t K, T; };
struct PcMb { uint64_t b, a, y, p[6]; uint32_t M, K, T, ldy, order, aux; };
struct PcWn { uint64_t pair, sel_w, shared_out, sgate, R, lo, gamma, rinv, xq, xd, xs; uint32_t T, lo_stride; };
struct PcEmb { uint64_t emb, tok, R; uint32_t T, emb_stride; };
struct PcInRows { uint64_t h, emb, hnorm, enorm, eq, ed, es, hq, hd, hs; uint32_t h_stride, emb_stride; };   // mtp_in_rows (glsl/mtp_in_rows.comp)

static_assert(sizeof(PfPc) == 152 && sizeof(PcHcNorm) == 64 && sizeof(PcFin) == 56 && sizeof(FPc) == 152, "gemm / hc mirrors");
static_assert(sizeof(PcGdn) == 176 && sizeof(PcPle) == 128 && sizeof(PcKv) == 136 && sizeof(PcAttn) == 104, "sequence mirrors");
static_assert(sizeof(PcIdxScore) == 40 && sizeof(PcIdxSel) == 32 && sizeof(PcIdxUnion) == 48 && sizeof(PcBook) == 72, "index / moe mirrors");
static_assert(sizeof(PcPackW) == 32 && sizeof(PcPackA) == 40 && sizeof(PcMb) == 96 && sizeof(PcWn) == 96, "pre-decoded product / fused norm mirrors");
static_assert(sizeof(PcInRows) == 88, "mtp_in_rows mirror");
static_assert(sizeof(PcGu) == 88 && sizeof(PcDown) == 64 && sizeof(PcComb) == 56 && sizeof(PcEmb) == 32, "moe mirrors");

constexpr uint32_t kUcap = 8320;   // pf_idx_union capacity per row tile (16 x 513)
constexpr uint32_t kScoreSlack = 32768;   // idx_select reads 1024 x EPT floats from the start of any row (EPT 16 up to 16,384 blocks, 32 above: 32,768 floats at most, the 131,072-cell cache)

// Tuning knobs: environment RUE_PF_<NAME> overrides the default of the measured configuration; unset = production values.
uint32_t knob(const char* name, uint32_t def) {
  const std::string v = env_str((std::string("RUE_PF_") + name).c_str());
  return v.empty() ? def : static_cast<uint32_t>(std::stoul(v));
}

uint32_t round16(uint32_t v) { return (v + 15u) & ~15u; }
uint32_t cdiv(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

vk::PipelineDesc pd(const std::string& shader, std::initializer_list<std::pair<uint32_t, uint32_t>> spec, uint32_t subgroup) {
  vk::PipelineDesc d;
  d.shader = shader;
  for (auto& s : spec) d.spec.set(s.first, s.second);
  d.subgroup = subgroup;
  return d;
}

// ---- the dense GEMM configurations ---------------------------------------------------------
int mm_type_id(Type t) {
  switch (t) {
    case Type::Q8_0: return 0;
    case Type::Q4_K: return 1;
    case Type::Q5_K: return 2;
    case Type::Q6_K: return 3;
    case Type::IQ4_XS: return 4;
    default: fail("prefill: dense weight type %s has no pf_mm kernel", gguf::type_name(t));
  }
}
uint32_t mm_row_bytes(int ty, uint32_t K) {
  switch (ty) {
    case 0: return K / 32 * 34;
    case 1: return K / 256 * 144;
    case 2: return K / 256 * 176;
    case 3: return K / 256 * 210;
    default: return K / 256 * 136;
  }
}
uint32_t cfg_wave(int cfg) { return (cfg / 10) % 10 ? 64u : 32u; }
uint32_t cfg_bt(int cfg) { const int t = (cfg / 100) % 10; return t == 7 ? 192u : (t == 0 || t == 2 || t == 4 || t == 6 || t == 8 || t == 9) ? 128u : 64u; }
uint32_t cfg_bw(int cfg) { const int t = (cfg / 100) % 10; return t == 6 ? 192u : t == 5 ? 96u : (t == 0 || t == 1 || t == 7 || t == 8 || t == 9) ? 128u : (t == 4 ? 32u : 64u); }

// float-class configurations of pf_mm_f: {BT, BW, wave}
struct FCfg { uint32_t bt, bw, wave; };
FCfg f_cfg(int c) {
  static const FCfg t[8] = {{128, 64, 64}, {64, 64, 64}, {128, 128, 64}, {64, 128, 64}, {128, 64, 32}, {64, 64, 32}, {32, 64, 64}, {64, 32, 64}};
  return t[c];
}

struct A32 {
  std::string q, d, s;
};

class Builder {
 public:
  Builder(const DeviceModel& dm, const SeqState& seq, const PrefillConfig& cfg, const ChunkSpec& ch) : dm_(dm), seq_(seq), cfg_(cfg), ch_(ch), out_(new PrefillPlan()) {
    out_->cfg = cfg;
    out_->chunk = ch;
    cap_ = cfg.cap_tokens;
    T_ = ch.T;
    if (T_ == 0 || T_ > cap_) fail("prefill plan: chunk of %u tokens (capacity %u)", T_, cap_);
    pos0_ = ch.pos0;
    nblocks_ = cfg.kv_cells / dims::block_tokens;
  }
  std::unique_ptr<PrefillPlan> build();

 private:
  StepPlan& plan() { return out_->plan; }
  const uint32_t& T() const { return T_; }

  std::string ws(const std::string& n, uint64_t bytes) {
    plan().declare(n, bytes);
    return n;
  }
  std::string pt(const std::string& n, uint64_t bytes_per_token) { return ws(n, bytes_per_token * cap_); }
  A32 act32(const std::string& n, uint32_t count) {
    A32 a{n + ".q", n + ".d", n + ".s"};
    pt(a.q, count);
    pt(a.d, count / 8);
    pt(a.s, count / 4);
    return a;
  }
  std::string weight(int layer, const char* role) {
    const DevTensor& t = layer < 0 ? dm_.get(role) : dm_.get(layer, role);
    std::string n = layer < 0 ? strf("w.%s", role) : strf("w.L%d.%s", layer, role);
    if (!plan().buffers().count(n)) plan().declare_external(n, t.address(), t.alloc.size);
    return n;
  }
  const DevTensor& tensor(int layer, const char* role) const { return layer < 0 ? dm_.get(role) : dm_.get(layer, role); }

  struct St {
    PlanStage* s;
  };
  St stage(const std::string& name, const std::string& group, const std::string& unit) { return St{&plan().add_stage(name, group, unit)}; }
  PlanDispatch& add(St& st, const char* kernel, const vk::PipelineDesc& p, uint32_t gx, uint32_t gy, uint32_t gz, const void* pc, size_t size) {
    PlanDispatch& d = plan().add(*st.s, kernel, p, gx, gy, gz);
    d.size(static_cast<uint32_t>(size));
    std::memcpy(d.push.data(), pc, size);
    return d;
  }

  // ---- GEMMs ------------------------------------------------------------------------------------------------------------------
  static int big_cfg(int ty) {   // 128 x 192 tile (6 waves of wave64, 3 per SIMD); Q6_K: 128 x 128 wave64 (its 16-weight groups make the 6-wave tile slower)
    const uint32_t tile = knob("BIGTILE", ty == 3 ? 0 : 6), wave = tile >= 6 ? 1 : knob("BIGWAVE", ty == 4 ? 0 : 1);
    return ty * 1000 + tile * 100 + wave * 10;
  }
  // dense quantised product against act32 `x` (K values per token), M rows of the tensor `wbuf` (+ woff bytes), float output y [T][ldy] (OUT 0)
  void gemm_plain(St& st, const char* tag, int ty, int cfg, uint32_t M, uint32_t K, const std::string& wbuf, uint64_t woff, const A32& x, const std::string& y, uint32_t ldy, uint32_t order,
                  uint32_t ntok = 0) {
    PfPc pc{};
    if (ntok == 0) ntok = T();   // (the draft block's eh_proj runs 4 columns per row)
    pc.M = M; pc.K = K; pc.T = ntok; pc.row_bytes = mm_row_bytes(ty, K); pc.ldy = ldy; pc.order = order;
    const uint32_t gt = cdiv(ntok, cfg_bt(cfg)), gw = cdiv(M, cfg_bw(cfg));
    PlanDispatch& d = add(st, tag, pd(strf("pf_mm_cfg%d", cfg), {}, cfg_wave(cfg)), order ? gt : gw, order ? gw : gt, 1, &pc, sizeof pc);
    d.addr(offsetof(PfPc, w), wbuf, woff).addr(offsetof(PfPc, y), y).addr(offsetof(PfPc, aq), x.q).addr(offsetof(PfPc, ad), x.d).addr(offsetof(PfPc, as_), x.s);
    d.rd(wbuf).rd(x.q).rd(x.d).rd(x.s).wr(y);
  }
  // output product with the residual write-back (OUT 1): R += y * w_s, in place; lo_raw stride 260
  void gemm_resid(St& st, const char* tag, int ty, uint32_t M, uint32_t K, const std::string& wbuf, const A32& x, const std::string& R, const std::string& lo) {
    const uint32_t rt = knob("RESTILE", 3);   // 3: 64 x 64 (production), 0: 128 x 128, 6: 128 x 192, 7: 192 x 128
    const int cfg = 10000 + ty * 1000 + int(rt) * 100 + 10;
    const uint32_t bt = cfg_bt(cfg), bw = cfg_bw(cfg);
    PfPc pc{};
    const uint32_t rord = knob("RESORD", 1);
    pc.M = M; pc.K = K; pc.T = T(); pc.row_bytes = mm_row_bytes(ty, K); pc.ldy = M; pc.order = rord; pc.aux = 260;
    PlanDispatch& d = add(st, tag, pd(strf("pf_mm_cfg%d", cfg), {}, 64), rord ? cdiv(T(), bt) : cdiv(M, bw), rord ? cdiv(M, bw) : cdiv(T(), bt), 1, &pc, sizeof pc);
    d.addr(offsetof(PfPc, w), wbuf).addr(offsetof(PfPc, aq), x.q).addr(offsetof(PfPc, ad), x.d).addr(offsetof(PfPc, as_), x.s)
        .addr(offsetof(PfPc, p), R).addr(offsetof(PfPc, p) + 8, R).addr(offsetof(PfPc, p) + 16, lo);
    d.rd(wbuf).rd(x.q).rd(x.d).rd(x.s).rd(R).rd(lo).wr(R);
  }
  // ---- products on pre-decoded operands (pf_mb): the weights of one product are decoded once per chunk into int8 fragments + float scales (scratch of the workspace, reused by
  // every block), the activations are re-laid into the same fragments; the matrix kernel then reads both from memory, without shared memory, barriers or decoding. Same float
  // operations in the same order as pf_mm: identical words.
  // RUE_PF_PRE, bit mask: 1 Q6_K projections (qkvz, attn_q), 2 the other types' projections, 4 Q6_K output products (ssm_out, attn_output), 8 the other types' output products.
  static int mb_class(int ty) { return ty == 1 || ty == 2 ? 1 : ty == 3 ? 2 : 0; }
  bool pre_on(int ty, bool out) const {
    const uint32_t bit = (ty == 3 ? 1u : 2u) << (out ? 2 : 0);
    return T_ >= knob("PREMIN", 512) && (knob("PRE", 31) & bit) != 0;
  }
  //   16 hc_up (Q8_0; the finisher writes the packed activations itself). hc_down was tried too: the product gains 0.9 us per token, the norm that writes the fragments loses 1.2.
  bool pre_hcup(int ty) const { return ty == 0 && T_ >= knob("PREMIN", 512) && knob("HCSPLIT", 1) == 1 && (knob("PRE", 31) & 16) != 0; }
  // decode of the M x K matrix into `out` ("pre.w": the projections and output products), as a side dispatch of an earlier stage that does not depend on it
  void pack_w(St& st, int ty, uint32_t M, uint32_t K, const std::string& wbuf, const std::string& out = "pre.w") {
    if (out == "pre.w") ws(out, uint64_t(12288 / 16) * (2048 / 32) * 640);      // the largest one: qkvz
    else ws(out, uint64_t(cdiv(M, 16)) * (K / 32) * 576);
    PcPackW pc{};
    pc.M = M; pc.K = K; pc.row_bytes = mm_row_bytes(ty, K);
    PlanDispatch& d = add(st, "pf_mb_packw", pd(strf("pf_mb_packw_t%d", ty), {}, 64), cdiv(M, 16), cdiv(K, 512), 1, &pc, sizeof pc);
    d.addr(offsetof(PcPackW, w), wbuf).addr(offsetof(PcPackW, o), out).rd(wbuf).wr(out);
  }
  void pack_a(const std::string& name, const std::string& L, uint32_t K, const A32& x) {
    pt("pre.a", 4096 / 32 * 640 / 16);
    St st = stage(name, "pre_pack", L);
    PcPackA pc{};
    pc.K = K; pc.T = T();
    PlanDispatch& d = add(st, "pf_mb_packa", pd("pf_mb_packa", {}, 64), cdiv(T(), 16), cdiv(K, 512), 1, &pc, sizeof pc);
    d.addr(offsetof(PcPackA, q), x.q).addr(offsetof(PcPackA, d), x.d).addr(offsetof(PcPackA, s), x.s).addr(offsetof(PcPackA, o), "pre.a");
    d.rd(x.q).rd(x.d).rd(x.s).wr("pre.a");
  }
  // The workspace is laid out from the superset plan, but chunks below PREMIN tokens run the kernels that decode for themselves: the act32 array only they use (hc.la) is entered
  // in the superset plan at the stages that write and read it, so that it gets a place with the right lifetime.
  void small_chunk_buffers(PlanDispatch& d, const std::string& n, uint32_t count, bool write) {
    if (!ch_.superset) return;
    const A32 a = act32(n, count);
    for (const std::string& b : {a.q, a.d, a.s}) { if (write) d.wr(b); else d.rd(b); }
  }
  static std::pair<uint32_t, uint32_t> mb_tile(uint32_t tile) {   // tokens x rows per workgroup (pf_mb.comp, last two digits of cfg)
    switch (tile) {
      case 0: return {64, 64};
      case 2: return {64, 96};
      case 3: return {128, 128};
      default: fail("prefill: unknown pf_mb tile %u", tile);
    }
  }
  // y = pre.w . pre.a: float output (R empty) or the residual write-back
  void gemm_pre(St& st, const char* tag, int ty, uint32_t M, uint32_t K, const std::string& y, const std::string& R, const std::string& lo) {
    const bool res = !R.empty();
    const uint32_t tile = res ? 0 : knob("PRETILE", mb_class(ty) == 0 ? 2 : 3), order = res ? knob("PRERESORD", 1) : knob("PREORDER", 0);
    const auto [bt, bw] = mb_tile(tile);
    PcMb pc{};
    pc.M = M; pc.K = K; pc.T = T(); pc.ldy = M; pc.order = order; pc.aux = 260;
    const uint32_t gt = cdiv(T(), bt), gw = cdiv(M, bw);
    PlanDispatch& d = add(st, tag, pd(strf("pf_mb_cfg%u", (res ? 1000u : 0u) + static_cast<uint32_t>(mb_class(ty)) * 100 + tile), {}, 64), order ? gt : gw, order ? gw : gt, 1, &pc, sizeof pc);
    d.addr(offsetof(PcMb, b), "pre.w").addr(offsetof(PcMb, a), "pre.a").rd("pre.w").rd("pre.a");
    if (res) d.addr(offsetof(PcMb, p), R).addr(offsetof(PcMb, p) + 8, R).addr(offsetof(PcMb, p) + 16, lo).rd(R).rd(lo).wr(R);
    else d.addr(offsetof(PcMb, y), y).wr(y);
  }
  // ---- the feed-forward block's residual write-back fused with the stream norm of the NEXT hyper-connection read (pf_hc_wn), RUE_PF_FOLD. The same behind a mixer (float output of the product, then one
  // pass over R) gained nothing on top of the pre-decoded output products.
  bool fold_ffn(int il) const { return il >= 1 && il + 1 < 40 && T_ >= knob("PREMIN", 512) && knob("FOLD", 1) != 0; }   // (block 1 changes R between its start and its first read)
  PlanDispatch& hc_wn(St& st, const std::string& R, const std::string& gamma, PcWn& pc) {
    pt("hc.rinv", 16);
    A32 xn = act32("hc.xn", 8192);
    pc.T = T(); pc.lo_stride = 260;
    PlanDispatch& d = add(st, "pf_hc_wn", pd("pf_hc_wn", {}, 32), T(), 1, 1, &pc, sizeof pc);
    d.addr(offsetof(PcWn, R), R).addr(offsetof(PcWn, lo), "hc.lo").addr(offsetof(PcWn, gamma), gamma).addr(offsetof(PcWn, rinv), "hc.rinv")
        .addr(offsetof(PcWn, xq), xn.q).addr(offsetof(PcWn, xd), xn.d).addr(offsetof(PcWn, xs), xn.s);
    d.rd(R).rd("hc.lo").rd(gamma).wr(R).wr("hc.rinv").wr(xn.q).wr(xn.d).wr(xn.s);
    norm_done_ = true;
    return d;
  }
  // a mixer's output product (2,048 x 4,096) against act32 `o` with the residual write-back; the pre-decoded weights were made by side dispatch pack_out()
  void mix_out(const std::string& L, const char* nm, const char* group, const char* tag, int il, const char* role, const A32& o, const std::string& R) {
    const int ty = mm_type_id(tensor(il, role).src->type);
    const std::string wo = weight(il, role);
    const bool pre = pre_on(ty, true);
    if (pre) pack_a(L + nm + ".pack", L, 4096, o);
    St st = stage(L + nm, group, L);
    if (pre) gemm_pre(st, tag, ty, 2048, 4096, "", R, "hc.lo");
    else gemm_resid(st, tag, ty, 2048, 4096, wo, o, R, "hc.lo");
  }
  void pack_out(St& st, int il, const char* role) {
    const int ty = mm_type_id(tensor(il, role).src->type);
    if (pre_on(ty, true)) pack_w(st, ty, 2048, 4096, weight(il, role));
  }
  struct FM {
    std::string w;      // weight buffer
    uint64_t woff;
    uint32_t rows;
    uint32_t type;      // 0 BF16, 1 F32
    std::string y;      // output buffer [T][rows]
  };
  void fgemm(St& st, const char* tag, int cfg, uint32_t K, const std::string& x, const std::vector<FM>& ms) {
    const FCfg fc = f_cfg(cfg);
    FPc pc{};
    pc.K = K; pc.T = T(); pc.nmat = static_cast<uint32_t>(ms.size());
    uint32_t ntiles = 0;
    for (size_t i = 0; i < ms.size(); ++i) {
      pc.m[i].rows = ms[i].rows; pc.m[i].type = ms[i].type; pc.m[i].ldy = ms[i].rows; pc.m[i].tile0 = ntiles;
      ntiles += cdiv(ms[i].rows, fc.bw);
    }
    pc.ntiles = ntiles;
    PlanDispatch& d = add(st, tag, pd(strf("pf_mm_f_cfg%d", cfg), {}, fc.wave), ntiles, cdiv(T(), fc.bt), 1, &pc, sizeof pc);
    d.addr(offsetof(FPc, x), x).rd(x);
    for (size_t i = 0; i < ms.size(); ++i) {
      d.addr(offsetof(FPc, m) + i * sizeof(FMat) + offsetof(FMat, w), ms[i].w, ms[i].woff);
      d.addr(offsetof(FPc, m) + i * sizeof(FMat) + offsetof(FMat, y), ms[i].y);
      d.rd(ms[i].w).wr(ms[i].y);
    }
  }

  // ---- hyper-connection read -----------------------------------------------------------------------------------------------------
  struct Hc {
    std::string x;     // float x [T][2048]
    A32 xa;            // act32 of x
  };
  Hc hc_read(const std::string& L, int il, const char* side, const std::string& R) {
    const std::string role_norm = strf("hc_%s_norm.weight", side), role_dn = strf("hc_%s_down_inject.weight", side), role_up = strf("hc_%s_up.weight", side);
    const std::string gamma = weight(il, role_norm.c_str()), wd = weight(il, role_dn.c_str()), wu = weight(il, role_up.c_str());
    if (tensor(il, role_dn.c_str()).src->type != Type::Q8_0 || tensor(il, role_up.c_str()).src->type != Type::Q8_0) fail("prefill: block %d hyper-connection matrices are not Q8_0", il);
    const bool attn_side = std::string(side) == "attn";
    const bool tap = cfg_.taps && attn_side && (il == 20 || il == 24 || il == 28 || il == 32 || il == 36);
    return hc_read_with(L, side, R, gamma, wd, wu, 0, tap ? strf("tap.x%d", il) : std::string());
  }
  // The four stages of a hyper-connection read with the weights given (buffer names): `ty` = type of the down and up matrices (0 Q8_0 as the trunk, 1 Q4_K as the draft block).
  Hc hc_read_with(const std::string& L, const char* side, const std::string& R, const std::string& gamma, const std::string& wd, const std::string& wu, int ty, const std::string& tap_name) {
    const std::string gp = ty == 1 ? "mtp_" : "";   // profile groups of the draft block's read are kept apart
    Hc h;
    h.x = tap_name.empty() ? std::string("x") : tap_name;
    pt(h.x, 2048 * 4);
    if (!tap_name.empty()) out_->tap_names.push_back(h.x);
    h.xa = act32("x.a", 2048);
    pt("hc.rinv", 16);
    const bool pup = pre_hcup(ty);      // hc_up on pre-decoded operands: the finisher writes the fragment layout of pf_mb into the one buffer hc.lp
    A32 xn = act32("hc.xn", 8192);
    pt("hc.part", 260 * 4);
    pt("hc.lo", 260 * 4);
    if (pup) pt("hc.lp", 256 / 32 * 640 / 16);
    A32 la = pup ? A32{"hc.lp", "hc.lp", "hc.lp"} : act32("hc.la", 256);
    // The four stages can run over row windows (HCSPLIT parts, each a multiple of 128 rows): with the whole chunk (T = 4096: R is 128 MiB) the residual
    // array does not fit the 80 MB Infinity Cache between hc_norm and hc_up; in two halves the window read by hc_norm is still in the cache for hc_up
    //. The default is ONE window: measured together with the grid order 0 / six-wave tile of hc_up (which reads R in contiguous
    // slabs), two windows are slower (plain chunk 4,096: hc_up 11.3 against 10.35 us per token, whole chunk 183.5 against 183.0; 37,000 tokens 190.9 against 190.3).
    const uint32_t nparts = std::max<uint32_t>(1, std::min<uint32_t>(knob("HCSPLIT", 1u), cdiv(T(), 128)));
    const uint32_t per = nparts == 1 ? T() : cdiv(cdiv(T(), nparts), 128) * 128;
    for (uint32_t part = 0; part < nparts; ++part) {
      const uint32_t r0 = part * per;
      if (r0 >= T()) break;
      const uint32_t Th = std::min(per, T() - r0);
      const std::string sfx = nparts == 1 ? "" : strf(".p%u", part);
      if (!norm_done_) {
        St st = stage(L + strf(".hc_%s.norm", side) + sfx, gp + "hc_norm", L);
        PcHcNorm pc{};
        pc.T = Th;
        PlanDispatch& d = add(st, "pf_hc_norm", pd("pf_hc_norm", {{1, 1}, {2, 1}, {3, 0}}, 32), 4, Th, 1, &pc, sizeof pc);
        d.addr(offsetof(PcHcNorm, R), R, uint64_t(r0) * 32768).addr(offsetof(PcHcNorm, gamma), gamma).addr(offsetof(PcHcNorm, rinv), "hc.rinv", uint64_t(r0) * 16)
            .addr(offsetof(PcHcNorm, xq), xn.q, uint64_t(r0) * 8192).addr(offsetof(PcHcNorm, xd), xn.d, uint64_t(r0) * 1024).addr(offsetof(PcHcNorm, xs), xn.s, uint64_t(r0) * 2048)
            .addr(offsetof(PcHcNorm, xn), xn.q, uint64_t(r0) * 8192);
        d.rd(R).rd(gamma).wr("hc.rinv").wr(xn.q).wr(xn.d).wr(xn.s);
      }
      {
        St st = stage(L + strf(".hc_%s.down", side) + sfx, gp + "hc_down", L);
        if (side_) { side_(st); side_ = nullptr; }
        if (pup) pack_w(st, 0, 8192, 256, wu, "hc.wu");
        PfPc pc{};
        const uint32_t dord = knob("HCDOWNORD", 0);   // 0: the five row tiles of a token tile run together (the activations are read once from the cache)
        pc.M = 260; pc.K = 8192; pc.T = Th; pc.row_bytes = mm_row_bytes(ty, 8192); pc.ldy = 260; pc.order = dord; pc.ksteps = 8192 / 64;
        const int hcfg = static_cast<int>(ty ? knob("MTPHCDOWN", 300) : knob("HCDOWN", 300)) + 1000 * ty;
        PlanDispatch& d = add(st, "pf_mm_hcdown", pd(strf("pf_mm_cfg%d", hcfg), {}, cfg_wave(hcfg)), dord ? cdiv(Th, cfg_bt(hcfg)) : cdiv(260, cfg_bw(hcfg)), dord ? cdiv(260, cfg_bw(hcfg)) : cdiv(Th, cfg_bt(hcfg)), 1, &pc, sizeof pc);
        d.addr(offsetof(PfPc, w), wd).addr(offsetof(PfPc, y), "hc.part", uint64_t(r0) * 1040).addr(offsetof(PfPc, aq), xn.q, uint64_t(r0) * 8192)
            .addr(offsetof(PfPc, ad), xn.d, uint64_t(r0) * 1024).addr(offsetof(PfPc, as_), xn.s, uint64_t(r0) * 2048);
        d.rd(wd).rd(xn.q).rd(xn.d).rd(xn.s).wr("hc.part");
      }
      {
        St st = stage(L + strf(".hc_%s.fin", side) + sfx, gp + "hc_fin", L);
        PcFin pc{};
        pc.T = Th; pc.ldp = 260; pc.ldr = 260; pc.nsplit = 1;
        PlanDispatch& d = add(st, "pf_mm_hcfin", pd("pf_mm_hcfin", {{0, 64}, {1, pup ? 1u : 0u}}, 64), Th, 1, 1, &pc, sizeof pc);
        d.addr(offsetof(PcFin, part), "hc.part", uint64_t(r0) * 1040).addr(offsetof(PcFin, lo_raw), "hc.lo", uint64_t(r0) * 1040).addr(offsetof(PcFin, oq), la.q, uint64_t(r0) * 256)
            .addr(offsetof(PcFin, od), la.d, uint64_t(r0) * 32).addr(offsetof(PcFin, os), la.s, uint64_t(r0) * 64);
        d.rd("hc.part").wr("hc.lo").wr(la.q);
        if (!pup) d.wr(la.d).wr(la.s);
        else small_chunk_buffers(d, "hc.la", 256, true);
      }
      {
        St st = stage(L + strf(".hc_%s.up", side) + sfx, gp + "hc_up", L);
        if (pup) {
          PcMb pc{};
          pc.M = 8192; pc.K = 256; pc.T = Th;
          PlanDispatch& d = add(st, "pf_mm_hcup", pd("pf_mb_cfg2000", {}, 64), 64, cdiv(Th, 32), 1, &pc, sizeof pc);
          d.addr(offsetof(PcMb, b), "hc.wu").addr(offsetof(PcMb, a), "hc.lp").addr(offsetof(PcMb, y), h.x).addr(offsetof(PcMb, p), R).addr(offsetof(PcMb, p) + 8, "hc.rinv").addr(offsetof(PcMb, p) + 16, gamma)
              .addr(offsetof(PcMb, p) + 24, h.xa.q).addr(offsetof(PcMb, p) + 32, h.xa.d).addr(offsetof(PcMb, p) + 40, h.xa.s);
          small_chunk_buffers(d, "hc.la", 256, false);
          d.rd("hc.wu").rd("hc.lp").rd(R).rd("hc.rinv").rd(gamma).wr(h.x).wr(h.xa.q).wr(h.xa.d).wr(h.xa.s);
          continue;
        }
        PfPc pc{};
        const uint32_t hord = knob("HCUPORD", 0);   // 0: the 64 column blocks of a token tile run together (R is read contiguously: -26 % on hc_up), 1: token tiles fastest
        pc.M = 8192; pc.K = 256; pc.T = Th; pc.row_bytes = mm_row_bytes(ty, 256); pc.ldy = 8192; pc.order = hord; pc.aux = knob("HCUPREV", 0);
        const int ucfg = static_cast<int>(knob("HCUPCFG", 40710)) + 1000 * ty;   // 40710: 192 tokens, 6 waves of wave64 (3 per SIMD; -10 % on hc_up), 40040: 128 tokens, 4 waves
        const uint32_t ubt = cfg_bt(ucfg);
        PlanDispatch& d = add(st, "pf_mm_hcup", pd(strf("pf_mm_cfg%d", ucfg), {}, 64), hord ? cdiv(Th, ubt) : 64u, hord ? 64u : cdiv(Th, ubt), 1, &pc, sizeof pc);
        d.addr(offsetof(PfPc, w), wu).addr(offsetof(PfPc, aq), la.q, uint64_t(r0) * 256).addr(offsetof(PfPc, ad), la.d, uint64_t(r0) * 32).addr(offsetof(PfPc, as_), la.s, uint64_t(r0) * 64)
            .addr(offsetof(PfPc, p), R, uint64_t(r0) * 32768).addr(offsetof(PfPc, p) + 8, "hc.rinv", uint64_t(r0) * 16).addr(offsetof(PfPc, p) + 16, gamma)
            .addr(offsetof(PfPc, p) + 24, h.x, uint64_t(r0) * 8192).addr(offsetof(PfPc, p) + 32, h.xa.q, uint64_t(r0) * 2048).addr(offsetof(PfPc, p) + 40, h.xa.d, uint64_t(r0) * 256)
            .addr(offsetof(PfPc, p) + 48, h.xa.s, uint64_t(r0) * 512);
        d.rd(wu).rd(la.q).rd(la.d).rd(la.s).rd(R).rd("hc.rinv").rd(gamma).wr(h.x).wr(h.xa.q).wr(h.xa.d).wr(h.xa.s);
      }
    }
    norm_done_ = false;
    return h;
  }

  // ---- block 1: n-gram injection ------------------------------------------------------------------------------------------------------
  void ple(const std::string& L, const std::string& Rin, const std::string& Rout) {
    const std::string wk = weight(1, "ple_key.weight"), wv = weight(1, "ple_value.weight");
    const std::string gk = weight(1, "ple_norm_key.weight"), gq = weight(1, "ple_norm_query.weight"), gc = weight(1, "ple_norm_conv.weight"), cw = weight(1, "ple_conv1d.weight");
    pt("ple.emb", 2048 * 4);
    pt("ple.key", 8192 * 4);
    pt("ple.value", 2048 * 4);
    pt("ple.gs", 8 * 4);
    const uint32_t wg = 128, nrows = std::min<uint32_t>(T(), dims::ple_conv_ring);
    auto push = [&](uint32_t phase) {
      PcPle pc{};
      pc.T = T(); pc.pos0 = pos0_; pc.phase = phase; pc.rows_stride = kPleRowBytes; pc.nrows = nrows;
      return pc;
    };
    auto patch_common = [&](PlanDispatch& d) {
      d.addr(offsetof(PcPle, rows), "stage.ple").addr(offsetof(PcPle, emb), "ple.emb").addr(offsetof(PcPle, rin), Rin).addr(offsetof(PcPle, key), "ple.key")
          .addr(offsetof(PcPle, value), "ple.value").addr(offsetof(PcPle, g_key), gk).addr(offsetof(PcPle, g_query), gq).addr(offsetof(PcPle, g_conv), gc)
          .addr(offsetof(PcPle, conv_w), cw).addr(offsetof(PcPle, ring), "st.ple_conv").addr(offsetof(PcPle, gs), "ple.gs").addr(offsetof(PcPle, rout), Rout);
    };
    const auto desc = pd("pf_ple", {{0, wg}, {1, cfg_.bf16_round ? 1u : 0u}}, 32);
    {
      St st = stage(L + ".ple.emb", "ple", L);
      PcPle pc = push(0);
      PlanDispatch& d = add(st, "pf_ple0", desc, cdiv(2048, wg), T(), 1, &pc, sizeof pc);
      patch_common(d);
      d.wr("ple.emb");
    }
    {
      St st = stage(L + ".ple.proj", "ple_proj", L);
      fgemm(st, "pf_mm_f_ple_key", 2, 2048, "ple.emb", {FM{wk, 0, 8192, 0, "ple.key"}});
      fgemm(st, "pf_mm_f_ple_value", 2, 2048, "ple.emb", {FM{wv, 0, 2048, 0, "ple.value"}});
    }
    {
      St st = stage(L + ".ple.stats", "ple", L);
      PcPle pc = push(1);
      PlanDispatch& d = add(st, "pf_ple1", desc, cdiv(T() * 4, wg / 32), 1, 1, &pc, sizeof pc);
      patch_common(d);
      d.rd(Rin).rd("ple.key").rd("ple.value").rd("ple.emb").wr("ple.gs");
    }
    {
      St st = stage(L + ".ple.mix", "ple", L);
      PcPle pc = push(2);
      PlanDispatch& d = add(st, "pf_ple2", desc, cdiv(2048, wg), T(), 1, &pc, sizeof pc);
      patch_common(d);
      d.rd(Rin).rd("ple.key").rd("ple.value").rd("ple.gs").rd(gk).rd(gq).rd(gc).rd(cw).wr(Rout);
    }
    {
      St st = stage(L + ".ple.ring", "ple", L);
      PcPle pc = push(3);
      PlanDispatch& d = add(st, "pf_ple3", desc, cdiv(nrows * 2048, wg), 1, 1, &pc, sizeof pc);
      patch_common(d);
      d.rd(Rin).rd("ple.key").rd("ple.value").rd("ple.gs");
    }
  }

  // ---- mixers ------------------------------------------------------------------------------------------------------------------------
  void gdn_layer(const std::string& L, int il, int gi, const std::string& R, const Hc& h) {
    const DevTensor& qkv = tensor(il, "attn_qkv_gate.weight");
    const std::string wq = weight(il, "attn_qkv_gate.weight");
    const std::string wba = weight(il, "ssm_beta_alpha.weight"), wconv = weight(il, "ssm_conv1d.weight"), wdt = weight(il, "ssm_dt.bias"), wa = weight(il, "ssm_a"),
                      wn = weight(il, "ssm_norm.weight");
    const int ty = mm_type_id(qkv.src->type);
    pt("gdn.raw", 12288 * 4);
    pt("gdn.ba", 64 * 4);
    pt("gdn.qh", 2048 * 4);
    pt("gdn.kh", 2048 * 4);
    const uint32_t vmode = knob("GDN_VMODE", 1);     // 1: the scan convolves the v channels itself (no vh array), 0: prep writes vh
    if (vmode == 0) pt("gdn.vh", 4096 * 4);
    pt("gdn.gate", 32 * 4 * 4);
    pt("gdn.eg", 32 * 4);
    pt("gdn.of", 4096 * 4);
    A32 o = act32("gdn.o", 4096);
    if (pre_on(ty, false)) pack_a(L + ".gdn.proj.pack", L, 2048, h.xa);
    {
      St st = stage(L + ".gdn.proj", "gdn_proj", L);
      if (pre_on(ty, false)) gemm_pre(st, "pf_mm_qkvz", ty, 12288, 2048, "gdn.raw", "", "");
      else gemm_plain(st, "pf_mm_qkvz", ty, big_cfg(ty), 12288, 2048, wq, 0, h.xa, "gdn.raw", 12288, knob("BIGORDER", 0));
      fgemm(st, "pf_mm_f_ba", static_cast<int>(knob("FSMALL", 5)), 2048, h.x, {FM{wba, 0, 64, 0, "gdn.ba"}});
    }
    const uint64_t ring_base = uint64_t(gi) * dims::gdn_conv_ring * dims::gdn_channels * 4;
    const uint64_t soff = uint64_t(gi) * dims::gdn_heads * dims::gdn_head_dim * dims::gdn_head_dim * 4;
    // scan: WG threads = (WG / LPC) columns x LPC lanes; prep and fin run with their own workgroup size (the pipelines differ in spec constant 0 only)
    const uint32_t swg = knob("GDN_WG", 256), lpc = knob("GDN_LPC", 8), tb = knob("GDN_TB", 16), tpt = knob("GDN_TPT", 16), lazy = knob("GDN_LAZY", 1), pwg = knob("GDN_PWG", 64), fwg = knob("GDN_FWG", 256),
                   cc = knob("GDN_CC", 1), unr = knob("GDN_UNR", 1);
    const auto desc_scan = pd("pf_gdn_p1", {{0, swg}, {2, lpc}, {3, tb}, {4, tpt}, {6, lazy}, {7, cc}, {8, vmode}, {9, unr}}, 32);
    const auto desc_aux = pd("pf_gdn_p0", {{0, pwg}, {2, lpc}, {3, tb}, {4, tpt}, {6, lazy}, {7, cc}, {8, vmode}, {9, unr}}, 32);
    const auto desc_fin = pd("pf_gdn_p2", {{0, fwg}, {2, lpc}, {3, tb}, {4, tpt}, {6, lazy}, {7, cc}, {8, vmode}, {9, unr}}, 32);
    auto gdn = [&](const char* nm, uint32_t phase, const vk::PipelineDesc& desc, uint32_t gx, uint32_t gy) {
      St st = stage(L + nm, "gdn_scan", L);
      if (phase == 1) pack_out(st, il, "ssm_out.weight");
      PcGdn pc{};
      pc.T = T(); pc.pos0 = pos0_; pc.raw_stride = 12288; pc.ring_stride = dims::gdn_channels; pc.phase = phase; pc.ring_rows = std::min<uint32_t>(T(), dims::gdn_conv_ring);
      PlanDispatch& d = add(st, "pf_gdn", desc, gx, gy, 1, &pc, sizeof pc);
      d.addr(offsetof(PcGdn, raw), "gdn.raw").addr(offsetof(PcGdn, ring), "st.gdn_conv", ring_base).addr(offsetof(PcGdn, ba), "gdn.ba").addr(offsetof(PcGdn, convw), wconv)
          .addr(offsetof(PcGdn, ssm_a), wa).addr(offsetof(PcGdn, dtb), wdt).addr(offsetof(PcGdn, nrm), wn).addr(offsetof(PcGdn, state), "st.gdn_state", soff)
          .addr(offsetof(PcGdn, qh), "gdn.qh").addr(offsetof(PcGdn, kh), "gdn.kh").addr(offsetof(PcGdn, vh), vmode == 0 ? "gdn.vh" : "gdn.of").addr(offsetof(PcGdn, gate), "gdn.gate")
          .addr(offsetof(PcGdn, eg), "gdn.eg").addr(offsetof(PcGdn, of), "gdn.of").addr(offsetof(PcGdn, oq), o.q).addr(offsetof(PcGdn, od), o.d).addr(offsetof(PcGdn, os_), o.s);
      d.rd("gdn.raw").rd("gdn.ba").rd(wconv).rd(wa).rd(wdt).rd(wn);
      return &d;
    };
    {
      PlanDispatch* d = gdn(".gdn.prep", 0, desc_aux, 16, cdiv(T(), tpt));
      d->wr("gdn.qh").wr("gdn.kh").wr("gdn.gate").wr("gdn.eg");
      if (vmode == 0) d->wr("gdn.vh");
    }
    {
      PlanDispatch* d = gdn(".gdn.scan", 1, desc_scan, cdiv(4096, swg / lpc * cc), 1);
      d->rd("gdn.qh").rd("gdn.kh").rd("gdn.gate").rd("gdn.eg").wr("gdn.of");
      if (vmode == 0) d->rd("gdn.vh");
    }
    {
      PlanDispatch* d = gdn(".gdn.fin", 2, desc_fin, cdiv(T() * 32, fwg / 32) + cdiv(std::min<uint32_t>(T(), dims::gdn_conv_ring) * 2048, fwg), 1);
      d->rd("gdn.of").wr(o.q).wr(o.s).wr(o.d);
    }
    mix_out(L, ".gdn.out", "gdn_out", "pf_mm_ssm_out", il, "ssm_out.weight", o, R);
  }

  void attn_layer(const std::string& L, int il, int ai, const std::string& R, const Hc& h) {
    const std::string wq = weight(il, "attn_q.weight"), wk = weight(il, "attn_k.weight"), wv = weight(il, "attn_v.weight"),
                      wqn = weight(il, "attn_q_norm.weight"), wkn = weight(il, "attn_k_norm.weight"), wiq = weight(il, "indexer.q_proj.weight"),
                      wik = weight(il, "indexer.k_proj.weight"), wiqn = weight(il, "indexer.q_norm.weight"), wikn = weight(il, "indexer.k_norm.weight");
    pt("qraw", 8192 * 4);
    pt("kraw", 512 * 4);
    pt("vraw", 512 * 4);
    pt("ikraw", 128 * 4);
    pt("iqraw", 512 * 4);
    pt("qn", 16 * 256 * 2);
    pt("iqh", 2 * 4 * 128 * 2);
    A32 o = act32("attn.o", 4096);
    const int ty = mm_type_id(tensor(il, "attn_q.weight").src->type);
    if (pre_on(ty, false)) pack_a(L + ".attn.proj.pack", L, 2048, h.xa);
    {
      St st = stage(L + ".attn.proj", "attn_proj", L);
      if (pre_on(ty, false)) gemm_pre(st, "pf_mm_attn_q", ty, 8192, 2048, "qraw", "", "");
      else gemm_plain(st, "pf_mm_attn_q", ty, big_cfg(ty), 8192, 2048, wq, 0, h.xa, "qraw", 8192, knob("BIGORDER", 0));
      fgemm(st, "pf_mm_f_kvi", static_cast<int>(knob("FKVI", 2)), 2048, h.x, {FM{wk, 0, 512, 0, "kraw"}, FM{wv, 0, 512, 0, "vraw"}, FM{wiq, 0, 512, 0, "iqraw"}, FM{wik, 0, 128, 0, "ikraw"}});
    }
    const std::string kc = strf("st.kv_k.%d", ai), vc = strf("st.kv_v.%d", ai);
    const uint64_t ik_off = uint64_t(ai) * dims::idx_ring * dims::idx_dim * 2, pool_off = uint64_t(ai) * nblocks_ * dims::idx_dim * 2;
    {
      St st = stage(L + ".attn.kv", "attn_kv", L);
      pack_out(st, il, "attn_output.weight");
      PcKv pc{};
      pc.pos0 = pos0_; pc.T = T();
      PlanDispatch& d = add(st, "pf_kv", kv_spec(pd("pf_kv", {}, 32), seq_.config().kv), T(), 1, 1, &pc, sizeof pc);
      d.addr(offsetof(PcKv, qraw), "qraw").addr(offsetof(PcKv, kraw), "kraw").addr(offsetof(PcKv, vraw), "vraw").addr(offsetof(PcKv, ikraw), "ikraw").addr(offsetof(PcKv, iqraw), "iqraw")
          .addr(offsetof(PcKv, qnw), wqn).addr(offsetof(PcKv, knw), wkn).addr(offsetof(PcKv, iknw), wikn).addr(offsetof(PcKv, iqnw), wiqn).addr(offsetof(PcKv, qn), "qn")
          .addr(offsetof(PcKv, kc), kc).addr(offsetof(PcKv, vc), vc).addr(offsetof(PcKv, ikring), "st.idx_raw", ik_off).addr(offsetof(PcKv, pooled), "st.pooled", pool_off)
          .addr(offsetof(PcKv, iqh), "iqh");
      d.rd("qraw").rd("kraw").rd("vraw").rd("ikraw").rd("iqraw").rd(wqn).rd(wkn).rd(wikn).rd(wiqn).wr("qn").wr("iqh");
    }
    const bool dense_rows = pos0_ <= 2050 || ch_.superset;
    const bool sparse_rows = pos0_ + T() - 1 >= 2051 || ch_.superset;
    const uint32_t tiles = cdiv(T(), 16);
    const uint32_t stride_cap = round16(nblocks_), G = cfg_.idx_group;
    ws("idx.score", uint64_t(G) * stride_cap * 4 + uint64_t(kScoreSlack) * 4);
    ws("idx.sel", uint64_t(G) * 512 * 4);
    pt("idx.ublk", 4 * kUcap / 16);
    pt("idx.umask", 4 * kUcap / 16);
    pt("idx.ucount", 1);   // 4 bytes per 16-token tile
    if (sparse_rows) {
      const uint32_t nvmax = (pos0_ + T()) / 4;
      const uint32_t stride = round16(std::max(nvmax, 1u));
      const uint32_t first_row = pos0_ >= 2051 ? 0 : 2051 - pos0_;
      const uint32_t r0 = first_row / 16 * 16;
      int gi = 0;
      for (uint32_t g0 = r0; g0 < T(); g0 += G, ++gi) {
        const uint32_t rows = std::min(G, T() - g0), rows_pad = round16(rows);
        const uint32_t gy = std::max(1u, cdiv(cdiv(nvmax, 16), 4 * 4));
        {
          St st = stage(L + strf(".attn.idx_score%d", gi), "idx_score", L);
          PcIdxScore pc{};
          pc.pos0 = pos0_; pc.T = T(); pc.trow0 = g0; pc.stride = stride;
          PlanDispatch& d = add(st, "pf_idx_score", pd("pf_idx_score", {{0, 256}, {1, 4}, {2, 1}, {3, 4}, {4, 64}, {5, knob("SCOREORD", 1)}}, 64), rows_pad / 16, gy, 1, &pc, sizeof pc);
          d.addr(offsetof(PcIdxScore, iqh), "iqh").addr(offsetof(PcIdxScore, pooled), "st.pooled", pool_off).addr(offsetof(PcIdxScore, score), "idx.score");
          d.rd("iqh").wr("idx.score");
        }
        {
          St st = stage(L + strf(".attn.idx_select%d", gi), "idx_select", L);
          PcIdxSel pc{};
          pc.pos0 = pos0_ + g0; pc.stride = stride;
          // pf_idx_select2 (the decode radix select with the workgroup / scores per thread chosen by the longest row and 8 histogram copies; bit-identical output): measured at 37K
          // 209 us per 2,048 rows against 351 us for idx_select (1,024 threads x 16); n <= wg x ept
          uint32_t swg = 256, sept = 16;
          if (nvmax > 16384) { swg = 1024; sept = 32; } else if (nvmax > 8192) { swg = 512; sept = 32; } else if (nvmax > 4096) { swg = 512; sept = 16; }
          const bool sel2 = knob("SEL2", 1) != 0;
          PlanDispatch& d = add(st, "idx_select", sel2 ? pd("pf_idx_select2", {{0, swg}, {1, sept}, {2, 8}}, 32) : pd("idx_select", {{1, 16}}, 32), rows, 1, 1, &pc, sizeof pc);
          d.addr(offsetof(PcIdxSel, score), "idx.score").addr(offsetof(PcIdxSel, sel), "idx.sel");
          d.rd("idx.score").wr("idx.sel");
        }
        {
          St st = stage(L + strf(".attn.idx_union%d", gi), "idx_union", L);
          PcIdxUnion pc{};
          pc.pos0 = pos0_; pc.T = T(); pc.trow0 = g0; pc.ucap = kUcap;
          PlanDispatch& d = add(st, "pf_idx_union", pd("pf_idx_union", {}, 32), cdiv(rows, 16), 1, 1, &pc, sizeof pc);
          d.addr(offsetof(PcIdxUnion, sel), "idx.sel").addr(offsetof(PcIdxUnion, ublk), "idx.ublk").addr(offsetof(PcIdxUnion, umask), "idx.umask").addr(offsetof(PcIdxUnion, ucount), "idx.ucount");
          d.rd("idx.sel").wr("idx.ublk").wr("idx.umask").wr("idx.ucount");
        }
      }
    }
    (void)tiles;
    auto attn = [&](const char* nm, bool sparse) {
      St st = stage(L + nm, sparse ? "attn_sparse" : "attn_dense", L);
      PcAttn pc{};
      pc.pos0 = pos0_; pc.T = T(); pc.ucap = kUcap;
      const bool a2 = knob("ATTN2", 1) != 0;   // pf_attn2: wave32, a head = two waves (dims split); RUE_PF_ATTN2=0: the wave64 pf_attn
      if (!a2 && (seq_.config().kv.compressed() || seq_.config().kv.rot)) fail("prefill: RUE_PF_ATTN2=0 (the wave64 pf_attn) has no reader of the compressed / rotated attention cache");
      const vk::PipelineDesc pdesc = a2 ? kv_spec(pd("pf_attn2", {{0, 512}, {1, sparse ? 1u : 0u}, {2, 32}, {3, knob("ATTN2_ABL", 0)}, {4, knob("ATTN2_PIPE", 2)}}, 32), seq_.config().kv) : pd("pf_attn", {{0, 512}, {1, sparse ? 1u : 0u}, {2, 64}, {3, 0}}, 64);
      PlanDispatch& d = add(st, sparse ? "pf_attn_sparse" : "pf_attn_dense", pdesc, cdiv(T(), 16), 2, 1, &pc, sizeof pc);
      d.addr(offsetof(PcAttn, qn), "qn").addr(offsetof(PcAttn, kc), kc).addr(offsetof(PcAttn, vc), vc).addr(offsetof(PcAttn, qraw), "qraw").addr(offsetof(PcAttn, oq), o.q)
          .addr(offsetof(PcAttn, od), o.d).addr(offsetof(PcAttn, os_), o.s);
      d.addr(offsetof(PcAttn, ublk), "idx.ublk").addr(offsetof(PcAttn, umask), "idx.umask").addr(offsetof(PcAttn, ucount), "idx.ucount");   // dense: unused but must be valid
      d.rd("qn").rd("qraw").wr(o.q).wr(o.d).wr(o.s);
      if (sparse) d.rd("idx.ublk").rd("idx.umask").rd("idx.ucount");
    };
    if (dense_rows) attn(".attn.dense", false);
    if (sparse_rows) attn(".attn.sparse", true);
    mix_out(L, ".attn.out", "attn_out", "pf_mm_attn_out", il, "attn_output.weight", o, R);
  }

  // ---- feed-forward ------------------------------------------------------------------------------------------------------------------------
  static int iq_type_id(Type t) {
    switch (t) {
      case Type::IQ3_S: return 0;
      case Type::IQ4_XS: return 1;
      case Type::IQ3_XXS: return 2;
      case Type::IQ2_S: return 3;
      case Type::IQ2_XS: return 4;
      case Type::IQ2_XXS: return 5;
      case Type::IQ1_M: return 6;
      default: fail("expert tensor type %s is not an i-quant", gguf::type_name(t));
    }
  }
  void ffn(const std::string& L, int il, const std::string& R, const Hc& h) {
    const std::string wrt = weight(il, "ffn_gate_inp.weight"), wsg = weight(il, "ffn_gate_inp_shexp.weight"), wsgate = weight(il, "ffn_gate_shexp.weight"),
                      wsup = weight(il, "ffn_up_shexp.weight"), wsdown = weight(il, "ffn_down_shexp.weight"), wge = weight(il, "ffn_gate_exps.weight"),
                      wue = weight(il, "ffn_up_exps.weight"), wde = weight(il, "ffn_down_exps.weight");
    if (tensor(il, "ffn_gate_shexp.weight").src->type != Type::Q8_0 || tensor(il, "ffn_up_shexp.weight").src->type != Type::Q8_0 || tensor(il, "ffn_down_shexp.weight").src->type != Type::Q8_0)
      fail("prefill: block %d shared-expert matrices are not Q8_0", il);
    const Type tg = tensor(il, "ffn_gate_exps.weight").src->type, td = tensor(il, "ffn_down_exps.weight").src->type;
    if (tg != tensor(il, "ffn_up_exps.weight").src->type) fail("layer %d: gate and up experts have different types", il);
    const uint32_t TN = T() >= 1024 ? knob("MOE_TN", cfg_.moe_tn) : (T() >= 256 ? 32u : 16u);   // pairs per work item (one value for book, gu and down)
    const uint32_t wg = TN <= 32 ? 64u : (TN == 64 ? 128u : 256u);   // threads of the expert GEMM workgroups (= max(64, 2 TN) up to 128 pairs; 256 beyond)
    // routed-expert kernel generation: 0 = first generation; 2 = uniform control flow; 5 = + plane-major shared layout (about 4 KB less, 6 waves per SIMD);
    // 6 = 5 with 128 weight rows per workgroup; 7 (down only) = 5 + vector stores; 8 = 5 + small planes read once per super-block (types IQ3_S, IQ4_XS, IQ3_XXS, IQ2_XXS);
    // 3 / 4 = the same as 2 with 128 rows / vector stores (kept for the record). One value for both (MOE_V) or one per kernel (MOE_VG gate/up, MOE_VD down).
    // They exist for pairs-per-item 64 or less, types 0..5 and the matrix-core form only; anything else falls back to the first generation.
    const uint32_t mvg = knob("MOE_VG", knob("MOE_V", 8)), mvd = knob("MOE_VD", knob("MOE_V", 6));      // defaults: gate/up v8, down v6
    auto moe_version = [&](uint32_t want, bool down, int t, uint32_t form) -> uint32_t {
      if (form != 1 || t > 5 || TN > 64 || want == 0) return 0u;
      if ((want == 3 || want == 6) && TN != 64) want = want == 3 ? 2u : 5u;
      if (want == 8 && !(t == 0 || t == 1 || t == 2 || t == 5)) want = 5u;
      if (!down && (want == 4 || want == 7)) want = want == 4 ? 2u : 5u;
      return want;
    };
    const uint32_t P = 8 * T(), max_items = cdiv(P, TN) + 256;
    pt("moe.logits", 256 * 4);
    pt("moe.sg", 4);
    pt("moe.sel_id", 32);
    pt("moe.sel_w", 32);
    ws("moe.cnt", uint64_t(cdiv(cap_, 32)) * 256 * 4);
    ws("moe.estart", 257 * 4 + 12);
    ws("moe.items", uint64_t(cdiv(8 * cap_, 16) + 256) * 16);
    ws("moe.ctrl", 16);
    pt("moe.pair", 32);
    pt("moe.hq", 8 * 512);
    pt("moe.hd", 8 * 64);
    pt("moe.hs", 8 * 128);
    pt("moe.out", 8 * 2048 * 4);
    A32 sh = act32("sh.hid", 512);
    pt("sh.out", 2048 * 4);
    {
      St st = stage(L + ".ffn.router", "router", L);
      fgemm(st, "pf_mm_f_router", static_cast<int>(knob("FSMALL", 5)), 2048, h.x, {FM{wrt, 0, 256, 1, "moe.logits"}, FM{wsg, 0, 1, 1, "moe.sg"}});
      PfPc pc{};   // shared gate / up with SwiGLU + act32 (OUT 3)
      pc.M = 512; pc.K = 2048; pc.T = T(); pc.row_bytes = 2048 / 32 * 34; pc.ldy = 512; pc.order = 1;
      const int sgcfg = static_cast<int>(knob("SHGU", 30010));   // 30010: 128 x 128, 30110: 64 x 128 (twice the work groups)
      PlanDispatch& d = add(st, "pf_mm_shared_gu", pd(strf("pf_mm_cfg%d", sgcfg), {}, 64), cdiv(T(), cfg_bt(sgcfg)), cdiv(2 * 512, 128), 1, &pc, sizeof pc);
      d.addr(offsetof(PfPc, w), wsgate).addr(offsetof(PfPc, w2), wsup).addr(offsetof(PfPc, aq), h.xa.q).addr(offsetof(PfPc, ad), h.xa.d).addr(offsetof(PfPc, as_), h.xa.s)
          .addr(offsetof(PfPc, p), sh.q).addr(offsetof(PfPc, p) + 8, sh.d).addr(offsetof(PfPc, p) + 16, sh.s);
      d.rd(wsgate).rd(wsup).rd(h.xa.q).rd(h.xa.d).rd(h.xa.s).wr(sh.q).wr(sh.d).wr(sh.s);
    }
    for (uint32_t s = 0; s < 3; ++s) {
      St st = stage(L + strf(".ffn.book%u", s), "moe_book", L);
      PcBook pc{};
      pc.T = T(); pc.stage = s;
      PlanDispatch& d = add(st, "pf_moe_book", pd("pf_moe_book", {{0, 256}, {1, TN}}, 32), s == 1 ? 1u : cdiv(T(), 32), 1, 1, &pc, sizeof pc);
      d.addr(offsetof(PcBook, logits), "moe.logits").addr(offsetof(PcBook, sel_id), "moe.sel_id").addr(offsetof(PcBook, sel_w), "moe.sel_w").addr(offsetof(PcBook, cnt), "moe.cnt")
          .addr(offsetof(PcBook, estart), "moe.estart").addr(offsetof(PcBook, items), "moe.items").addr(offsetof(PcBook, ctrl), "moe.ctrl").addr(offsetof(PcBook, pair), "moe.pair");
      if (s == 0) d.rd("moe.logits").wr("moe.sel_id").wr("moe.sel_w").wr("moe.cnt");
      else if (s == 1) d.rd("moe.cnt").wr("moe.cnt").wr("moe.estart").wr("moe.items").wr("moe.ctrl");
      else d.rd("moe.sel_id").rd("moe.cnt").rd("moe.estart").wr("moe.pair");
    }
    {
      St st = stage(L + ".ffn.gate_up", "moe_gu", L);
      const int t = iq_type_id(tg);
      const uint32_t form = T() >= cfg_.moe_form_min ? (t == 6 ? 2u : cfg_.moe_form) : 0u;
      PcGu pc{};
      const uint32_t gv = moe_version(mvg, false, t, form);
      PlanDispatch& d = add(st, "pf_moe_gu", pd(strf("pf_moe_gu_f%u_t%d_v%u", form, t, gv), {{0, (gv == 3 || gv == 6) ? 256u : wg}, {1, TN}}, 32), (gv == 3 || gv == 6) ? 8u : 16u, max_items, 1, &pc, sizeof pc);
      d.addr(offsetof(PcGu, w0), wge).addr(offsetof(PcGu, w1), wue).addr(offsetof(PcGu, items), "moe.items").addr(offsetof(PcGu, ctrl), "moe.ctrl").addr(offsetof(PcGu, pair), "moe.pair")
          .addr(offsetof(PcGu, xq), h.xa.q).addr(offsetof(PcGu, xd), h.xa.d).addr(offsetof(PcGu, xs), h.xa.s).addr(offsetof(PcGu, hq), "moe.hq").addr(offsetof(PcGu, hd), "moe.hd")
          .addr(offsetof(PcGu, hs), "moe.hs");
      d.rd(wge).rd(wue).rd("moe.items").rd("moe.ctrl").rd("moe.pair").rd(h.xa.q).rd(h.xa.d).rd(h.xa.s).wr("moe.hq").wr("moe.hd").wr("moe.hs");
    }
    {
      St st = stage(L + ".ffn.down", "moe_down", L);
      const int t = iq_type_id(td);
      const uint32_t form = T() >= 256 ? 1u : 0u;
      PcDown pc{};
      const uint32_t dv = moe_version(mvd, true, t, form);
      PlanDispatch& d = add(st, "pf_moe_down", pd(strf("pf_moe_down_f%u_t%d_v%u", form, t, dv), {{0, (dv == 3 || dv == 6) ? 256u : wg}, {1, TN}}, 32), (dv == 3 || dv == 6) ? 16u : 32u, max_items, 1, &pc, sizeof pc);
      d.addr(offsetof(PcDown, w0), wde).addr(offsetof(PcDown, items), "moe.items").addr(offsetof(PcDown, ctrl), "moe.ctrl").addr(offsetof(PcDown, pair), "moe.pair")
          .addr(offsetof(PcDown, hq), "moe.hq").addr(offsetof(PcDown, hd), "moe.hd").addr(offsetof(PcDown, hs), "moe.hs").addr(offsetof(PcDown, out), "moe.out");
      d.rd(wde).rd("moe.items").rd("moe.ctrl").rd("moe.pair").rd("moe.hq").rd("moe.hd").rd("moe.hs").wr("moe.out");
      gemm_plain(st, "pf_mm_shared_down", 0, static_cast<int>(knob("SHDOWN", 300)), 2048, 512, wsdown, 0, sh, "sh.out", 2048, 1);
    }
    if (fold_ffn(il)) {
      St st = stage(L + ".ffn.write", "hc_wn_ffn", L);
      PcWn pc{};
      PlanDispatch& d = hc_wn(st, R, weight(il + 1, "hc_attn_norm.weight"), pc);
      d.addr(offsetof(PcWn, pair), "moe.out").addr(offsetof(PcWn, sel_w), "moe.sel_w").addr(offsetof(PcWn, shared_out), "sh.out").addr(offsetof(PcWn, sgate), "moe.sg");
      d.rd("moe.out").rd("moe.sel_w").rd("sh.out").rd("moe.sg");
    } else {
      St st = stage(L + ".ffn.write", "moe_combine", L);
      PcComb pc{};
      pc.T = T(); pc.lo_stride = 260;
      PlanDispatch& d = add(st, "pf_moe_combine", pd("pf_moe_combine", {{0, 128}, {1, 1}}, 32), 4, T(), 1, &pc, sizeof pc);
      d.addr(offsetof(PcComb, pair), "moe.out").addr(offsetof(PcComb, sel_w), "moe.sel_w").addr(offsetof(PcComb, shared_out), "sh.out").addr(offsetof(PcComb, sgate), "moe.sg")
          .addr(offsetof(PcComb, R), R).addr(offsetof(PcComb, lo), "hc.lo");
      d.rd("moe.out").rd("moe.sel_w").rd("sh.out").rd("moe.sg").rd(R).rd("hc.lo").wr(R);
    }
  }

  // ---- the draft block's catch-up (unit "L40"): its attention cache for every row of the chunk, right behind the chunk's last block ---------------------------------
  // Row t (position p = pos0 + t) pairs the token at p with h = the residual after the last block of row t - 1 (R2[t - 1]; row 0: h_prev). The stages are the batched forms
  // of the 7 stages of the 8-row pass MtpCatchup (mtp_plan.cpp): mtp_in (4 act32 columns per row: [e_n ; h_n[s]]) -> eh_proj (Q4_K, 4T columns, the four streams of the
  // block's residual R0) -> hyper-connection read of the attention side (Q4_K down and up) -> k, v (Q4_K) and the indexer key (BF16) -> pf_kv (K / V cells, raw index-key
  // ring, pooled keys; KVONLY: no q heads) -> the last row of R2 into h_keep. Nothing waits on the host: the stages are part of the chunk's submit.
  void mtp_catchup() {
    const PrefillMtp* m = ch_.mtp && ch_.mtp->model ? ch_.mtp : nullptr;
    const uint64_t ph = seq_.gdn_state.address;   // placeholder address of the layout plan (recorded, never run)
    auto W = [&](const char* role) {
      const std::string n = std::string("w.mtp.") + role;
      if (!plan().buffers().count(n)) {
        if (m) plan().declare_external(n, m->model->t(role).address, m->model->t(role).bytes);
        else plan().declare_external(n, ph, 1 << 20);
      }
      return n;
    };
    if (m) {
      plan().declare_external("mtp.kv_k", m->state->kv_k.address, m->state->kv_k.size);
      plan().declare_external("mtp.kv_v", m->state->kv_v.address, m->state->kv_v.size);
      plan().declare_external("mtp.idx_raw", m->state->idx_raw.address, m->state->idx_raw.size);
      plan().declare_external("mtp.pooled", m->state->pooled.address, m->state->pooled.size);
      plan().declare_external("mtp.h_prev", m->h_prev, 8192 * 4);
      plan().declare_external("mtp.h_keep", m->h_keep, 8192 * 4);
    } else {
      for (const char* n : {"mtp.kv_k", "mtp.kv_v", "mtp.idx_raw", "mtp.pooled", "mtp.h_prev", "mtp.h_keep"}) plan().declare_external(n, ph, 1 << 20);
    }
    const uint32_t ncol = 4 * T();
    const uint32_t stop = knob("MTPSTOP", 99);   // debugging: only the first `stop` of the 6 groups (in, eh, hc read, projections, kv, keep)
    const std::string R0 = pt("mtp.R0", 4 * 2048 * 4);
    A32 ea = act32("mtp.e", 2048), ha = act32("mtp.h", 4 * 2048);   // the eh_proj input [e_n ; h_n[s]] as two arrays (K split: see mtp_in_rows.comp)
    {
      const std::string hn = W("nextn.hnorm.weight"), en = W("nextn.enorm.weight");
      for (int part = 0; part < 2; ++part) {   // part 0: row 0 (h_prev), part 1: rows 1 .. T - 1 (h = R2 rows 0 .. T - 2); two stages (one writer of the arrays per stage)
        const uint32_t n = part == 0 ? 1 : T() - 1;
        if (n == 0) continue;
        St st = stage(part == 0 ? "L40.mtp.in0" : "L40.mtp.in", "mtp_in", "L40");
        PcInRows pc{};
        pc.h_stride = 8192 * 4;
        pc.emb_stride = kEmbRowBytes;
        PlanDispatch& d = add(st, "mtp_in_rows", pd("mtp_in_rows", {}, 32), n, 1, 1, &pc, sizeof pc);
        const uint64_t r0 = part == 0 ? 0 : 1;   // first row
        d.addr(offsetof(PcInRows, h), part == 0 ? "mtp.h_prev" : "R2").addr(offsetof(PcInRows, emb), "stage.emb", r0 * kEmbRowBytes)
            .addr(offsetof(PcInRows, hnorm), hn).addr(offsetof(PcInRows, enorm), en)
            .addr(offsetof(PcInRows, eq), ea.q, r0 * 2048).addr(offsetof(PcInRows, ed), ea.d, r0 * 256).addr(offsetof(PcInRows, es), ea.s, r0 * 512)
            .addr(offsetof(PcInRows, hq), ha.q, r0 * 4 * 2048).addr(offsetof(PcInRows, hd), ha.d, r0 * 4 * 256).addr(offsetof(PcInRows, hs), ha.s, r0 * 4 * 512);
        d.rd(part == 0 ? "mtp.h_prev" : "R2").rd("stage.emb").rd(hn).rd(en).wr(ea.q).wr(ea.d).wr(ea.s).wr(ha.q).wr(ha.d).wr(ha.s);
      }
    }
    if (stop < 2) return;
    {
      // eh_proj . [e_n ; h_n[s]] = W_e . e_n + W_h . h_n[s]: W_e = the first 2,048 of the 4,096 columns of every row (8 of the 16 super-blocks of 144 bytes), W_h the second half.
      // E = W_e . e (T columns) into mtp.E, then R0[4t + s] = W_h . h_n[s] + E[t] (pf_mm OUT 5): 5 T x 2048 column-products instead of 4 T x 4096.
      const std::string we = W("nextn.eh_proj.weight");
      const std::string E = pt("mtp.E", 2048 * 4);
      const int ecfg = static_cast<int>(knob("MTPEHCFG", 1610));
      {
        St st = stage("L40.mtp.eh_e", "mtp_eh", "L40");
        PfPc pc{};
        pc.M = 2048; pc.K = 2048; pc.T = T(); pc.row_bytes = 2304; pc.ldy = 2048; pc.order = knob("BIGORDER", 0);
        const uint32_t gt = cdiv(T(), cfg_bt(ecfg)), gw = cdiv(2048, cfg_bw(ecfg));
        PlanDispatch& d = add(st, "pf_mm_mtp_eh_e", pd(strf("pf_mm_cfg%d", ecfg), {}, cfg_wave(ecfg)), pc.order ? gt : gw, pc.order ? gw : gt, 1, &pc, sizeof pc);
        d.addr(offsetof(PfPc, w), we).addr(offsetof(PfPc, y), E).addr(offsetof(PfPc, aq), ea.q).addr(offsetof(PfPc, ad), ea.d).addr(offsetof(PfPc, as_), ea.s);
        d.rd(we).rd(ea.q).rd(ea.d).rd(ea.s).wr(E);
      }
      {
        St st = stage("L40.mtp.eh_h", "mtp_eh", "L40");
        const int hcfg = ecfg + 50000;
        PfPc pc{};
        pc.M = 2048; pc.K = 2048; pc.T = ncol; pc.row_bytes = 2304; pc.ldy = 2048; pc.order = knob("BIGORDER", 0);
        const uint32_t gt = cdiv(ncol, cfg_bt(hcfg)), gw = cdiv(2048, cfg_bw(hcfg));
        PlanDispatch& d = add(st, "pf_mm_mtp_eh_h", pd(strf("pf_mm_cfg%d", hcfg), {}, cfg_wave(hcfg)), pc.order ? gt : gw, pc.order ? gw : gt, 1, &pc, sizeof pc);
        d.addr(offsetof(PfPc, w), we, 1152).addr(offsetof(PfPc, y), R0).addr(offsetof(PfPc, aq), ha.q).addr(offsetof(PfPc, ad), ha.d).addr(offsetof(PfPc, as_), ha.s)
            .addr(offsetof(PfPc, p), E);
        d.rd(we).rd(ha.q).rd(ha.d).rd(ha.s).rd(E).wr(R0);
      }
    }
    if (stop < 3) return;
    const Hc h = hc_read_with("L40", "mtp", R0, W("hc_attn_norm.weight"), W("hc_attn_down_inject.weight"), W("hc_attn_up.weight"), 1, std::string());
    if (stop < 4) return;
    pt("kraw", 512 * 4);
    pt("vraw", 512 * 4);
    pt("ikraw", 128 * 4);
    {
      St st = stage("L40.mtp.proj", "mtp_proj", "L40");
      const std::string wk = W("attn_k.weight"), wv = W("attn_v.weight"), wik = W("indexer.k_proj.weight");
      const int kcfg = static_cast<int>(knob("MTPKVCFG", 1010));
      gemm_plain(st, "pf_mm_mtp_k", 1, kcfg, 512, 2048, wk, 0, h.xa, "kraw", 512, 0);
      gemm_plain(st, "pf_mm_mtp_v", 1, kcfg, 512, 2048, wv, 0, h.xa, "vraw", 512, 0);
      fgemm(st, "pf_mm_f_mtp_ik", static_cast<int>(knob("FKVI", 2)), 2048, h.x, {FM{wik, 0, 128, 0, "ikraw"}});
    }
    if (stop < 5) return;
    {
      St st = stage("L40.mtp.kv", "mtp_kv", "L40");
      const std::string wqn = W("attn_q_norm.weight"), wkn = W("attn_k_norm.weight"), wikn = W("indexer.k_norm.weight"), wiqn = W("indexer.q_norm.weight");
      PcKv pc{};
      pc.pos0 = pos0_; pc.T = T();
      PlanDispatch& d = add(st, "pf_kv", kv_spec(pd("pf_kv", {{0, 1}}, 32), m ? m->state->kv_format() : KvFmt{}), T(), 1, 1, &pc, sizeof pc);
      // (KVONLY: the q and indexer-query inputs / outputs are never touched; any valid address stands in for them)
      d.addr(offsetof(PcKv, qraw), "kraw").addr(offsetof(PcKv, kraw), "kraw").addr(offsetof(PcKv, vraw), "vraw").addr(offsetof(PcKv, ikraw), "ikraw").addr(offsetof(PcKv, iqraw), "kraw")
          .addr(offsetof(PcKv, qnw), wqn).addr(offsetof(PcKv, knw), wkn).addr(offsetof(PcKv, iknw), wikn).addr(offsetof(PcKv, iqnw), wiqn).addr(offsetof(PcKv, qn), "mtp.kv_k")
          .addr(offsetof(PcKv, kc), "mtp.kv_k").addr(offsetof(PcKv, vc), "mtp.kv_v").addr(offsetof(PcKv, ikring), "mtp.idx_raw").addr(offsetof(PcKv, pooled), "mtp.pooled")
          .addr(offsetof(PcKv, iqh), "mtp.kv_k");
      d.rd("kraw").rd("vraw").rd("ikraw").rd(wqn).rd(wkn).rd(wikn).rd(wiqn);
    }
    if (stop < 6) return;
    {
      St st = stage("L40.mtp.keep", "mtp_keep", "L40");   // the h of the next chunk's row 0 (also keeps R2 alive to the end of the plan: the drafters read it after the chunk)
      struct PcCopy { uint64_t src, dst, step; uint32_t n, slot_words, pad0, pad1; } pc{};
      pc.n = 8192;
      pc.slot_words = 8192;
      PlanDispatch& d = add(st, "decode_copy", pd("decode_copy", {{0, 0}}, 32), 32, 1, 1, &pc, sizeof pc);
      d.addr(offsetof(PcCopy, src), "R2", uint64_t(T() - 1) * 32768).addr(offsetof(PcCopy, dst), "mtp.h_keep").addr(offsetof(PcCopy, step), "mtp.h_keep");
      d.rd("R2");
    }
  }

  const DeviceModel& dm_;
  const SeqState& seq_;
  PrefillConfig cfg_;
  ChunkSpec ch_;
  std::unique_ptr<PrefillPlan> out_;
  uint32_t cap_ = 0, T_ = 0, pos0_ = 0, nblocks_ = 0;
  bool norm_done_ = false;                 // the stage before wrote hc.rinv and hc.xn for the next hyper-connection read (pf_hc_wn)
  std::function<void(St&)> side_;          // dispatch to put beside the next hc_down (decode of the weights of the block's big projection)
};

std::unique_ptr<PrefillPlan> Builder::build() {
  StepPlan& p = plan();
  p.declare_external("st.gdn_state", seq_.gdn_state.address, seq_.gdn_state.size);
  p.declare_external("st.gdn_conv", seq_.gdn_conv.address, seq_.gdn_conv.size);
  p.declare_external("st.ple_conv", seq_.ple_conv.address, seq_.ple_conv.size);
  p.declare_external("st.idx_raw", seq_.idx_raw.address, seq_.idx_raw.size);
  p.declare_external("st.pooled", seq_.pooled_keys.address, seq_.pooled_keys.size);
  for (size_t i = 0; i < seq_.kv_k.size(); ++i) {
    p.declare_external(strf("st.kv_k.%zu", i), seq_.kv_k[i].address, seq_.kv_k[i].size);
    p.declare_external(strf("st.kv_v.%zu", i), seq_.kv_v[i].address, seq_.kv_v[i].size);
  }
  p.declare_external("stage.emb", ch_.emb_rows ? ch_.emb_rows : seq_.gdn_state.address, uint64_t(cap_) * kEmbRowBytes);
  p.declare_external("stage.ple", ch_.ple_rows ? ch_.ple_rows : seq_.gdn_state.address, uint64_t(cap_) * kPleRowBytes);
  std::string R = pt("R", 4 * 2048 * 4);
  pt("R2", 4 * 2048 * 4);
  {
    St st = stage("start.emb", "embed", "start");
    PcEmb pc{};
    pc.T = T(); pc.emb_stride = kEmbRowBytes;
    PlanDispatch& d = add(st, "pf_emb", pd("pf_emb", {{0, 128}, {1, 0}, {2, 1}}, 32), cdiv(512, 128), T(), 1, &pc, sizeof pc);
    d.addr(offsetof(PcEmb, emb), "stage.emb").addr(offsetof(PcEmb, tok), "R").addr(offsetof(PcEmb, R), R);
    d.wr(R);
  }
  int gdn_idx = 0, attn_idx = 0;
  for (int il = 0; il < 40; ++il) {
    const std::string L = strf("L%d", il);
    const bool is_gdn = dm_.find(strf("blk.%d.ssm_out.weight", il)) != nullptr;
    if (il == 1) {
      ple(L, "R", "R2");
      R = "R2";
    }
    {
      const char* role = is_gdn ? "attn_qkv_gate.weight" : "attn_q.weight";
      const int ty = mm_type_id(tensor(il, role).src->type);
      if (pre_on(ty, false)) side_ = [this, il, role, ty, is_gdn](St& st) { pack_w(st, ty, is_gdn ? 12288 : 8192, 2048, weight(il, role)); };
    }
    Hc ha = hc_read(L, il, "attn", R);
    if (is_gdn) gdn_layer(L, il, gdn_idx++, R, ha);
    else attn_layer(L, il, attn_idx++, R, ha);
    Hc hf = hc_read(L, il, "ffn", R);
    ffn(L, il, R, hf);
  }
  if (cfg_.mtp && (ch_.mtp || ch_.superset)) mtp_catchup();
  if (!out_->tap_names.empty()) {   // keep the kept arrays alive to the end of the plan (workspace aliasing)
    PlanStage& last = p.stages().back();
    for (const std::string& n : out_->tap_names) last.dispatches[0].rd(n);
  }
  auto bad = p.validate();
  if (!bad.empty()) {
    std::string msg = strf("prefill plan is invalid (%zu problems):", bad.size());
    for (size_t i = 0; i < bad.size() && i < 8; ++i) msg += "\n  " + bad[i];
    fail("%s", msg.c_str());
  }
  return std::move(out_);
}

}  // namespace

std::unique_ptr<PrefillPlan> build_prefill_plan(const DeviceModel& dm, const SeqState& seq, const PrefillConfig& cfg, const ChunkSpec& chunk) {
  Builder b(dm, seq, cfg, chunk);
  return b.build();
}

}  // namespace rue::engine
