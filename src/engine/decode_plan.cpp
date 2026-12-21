#include "engine/decode_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <thread>

#include "common/common.hpp"
#include "engine/head_fingerprint.hpp"
#include "engine/head_kappa.hpp"
#include "engine/kv_cache.hpp"
#include "quant/ltl.hpp"

namespace rue::engine {

namespace {

using gguf::Type;

// the split head layout of output.weight (kernels/defs/head_common.hpp: Split, split_q6k)
namespace head {
constexpr uint32_t kSb = 8, kPreRow = 656, kLowRow = 1024;
}

// ---- push-constant mirrors (std430, 64-bit members first; every one is checked against the GLSL block it mirrors) -----------------
struct PcMat { uint64_t w, y; uint32_t row_begin, rows; };
struct PcK { uint64_t xq, xd, xs; uint32_t nunits, row_bytes, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs; PcMat m[8]; };
struct PcF { uint64_t x; uint32_t nunits, row_bytes, pos, ring_len, ystride, x_cs, pad; PcMat m[8]; };
struct PcIq { uint64_t w, xq, xd, xs, y, R, Rout, lo; uint32_t rows, pos, ring_len, ystride, xq_cs, xd_cs, xs_cs, pad; };
struct PcStepBegin { uint64_t emb, tok, R; uint32_t emb_stride, pad; };
struct PcPleProj { uint64_t wk, wv, rows, key, value; uint32_t rows_stride, pad; };
struct PcPleEmb { uint64_t rows, emb; uint32_t rows_stride, pad; };
struct PcPleMix { uint64_t rin, key, value, g_key, g_query, g_conv, conv_w, ring, pos0, rout, gate_out, cin_out; };
struct PcHcNorm { uint64_t R, gamma, rinv, xq, xd, xs, xn; uint32_t pad; };
struct PcHcDown { uint64_t w, R, gamma, lo, rinv, xq, xd; uint32_t rows, pad; };
struct PcHcRead { uint64_t wd, wu, R, gamma, lo, scr, x, xq, xd, xs; };
struct PcHcZero { uint64_t p; uint32_t n, pad; };
struct PcHcUp { uint64_t w, lo, R, rinv, gamma, x, xq, xd, xs; uint32_t lo_stride, pad; };
struct PcHcWrite { uint64_t rin, y, lo, rout; uint32_t lo_stride, pad; };
struct PcHcHeadDown { uint64_t w, xn, lo; uint32_t rows, pad; };
struct PcGdn {
  uint64_t ring, z, ba, convw, ssm_a, dtb, nrm, state, sout, oq, od, os_, ofl, oraw, store, replay, dbg;
  uint32_t pos0, ring_stride, z_stride, n_replay, phase, flags, pad0, pad1;
};
struct PcAttnPrep { uint64_t qraw, kraw, vraw, ikraw, qnw, knw, iknw, qn, kc, vc, ikring, pooled, qdbg, kdbg, pdbg; uint32_t pos0, pad0; };
struct PcAttnPart { uint64_t qn, kc, vc, part, sel; uint32_t pos0, pad0; };
struct PcAttnMerge { uint64_t part, qraw, oq, od, os_, opre, ogated; uint32_t pos0, pad0; };
struct PcIdxScore { uint64_t iqraw, qnw, pooled, score, iqout; uint32_t pos0, score_stride, pad0, pad1; };
struct PcIdxSelect { uint64_t score, sel; uint32_t pos0, score_stride, pad0, pad1; };
struct PcMoePlan { uint64_t logits, ids, wts, plan; };
struct PcMoeGu { uint64_t gate, up, xq, xd, xs, logits, ids, wts, hq, hd, hs, dbg_i, dbg_f, ctr; uint32_t stride, pad; };
struct PcMoeDown { uint64_t down, ids, wts, hq, hd, hs, y, sh, dbg_i, rin, rout, lo, ctr; uint32_t stride, lo_stride, gu_n, shd_n; };
struct PcMoeShd { uint64_t g, u, sg, w, y, dbg, ctr; };
struct PcMoeCtr { uint64_t ctr, logits, sg, g, u; };
struct PcWinCopy { uint64_t src, dst; uint32_t n, src_cs, dst_cs, pad; };
struct PcWinAccept { uint64_t result, step, out; uint32_t row_stride, token_off, pad0, pad1; };
struct PcHeadExact { uint64_t pre, low, xq, xd, xs, logits, lst_id, lst_val, pairs, cnt, samp, lse; uint32_t rows, nwg, samp_stride, pad0; };
struct PcHeadPre { uint64_t pre, b3, xq, xd, xs, cand_id, cand_sc, low, kappa, uflag, pairs, cnt, ctrl, result, samp; uint32_t rows, nwg, samp_stride, pad0; };
struct PcHeadPreK { uint64_t pre, b3, xq, xd, xs, cand_id, cand_sc, low, kappa, uflag, pairs, cnt, ctrl, result, samp; uint32_t rows, nwg, samp_stride, pad0; uint64_t counts, sq, wl, kthr; };
struct PcHeadKfb { uint64_t pre, low, xq, xd, xs, sq, counts, kappa, pairs, cnt, kthr, tau, rl, samp, rowcnt; uint32_t rows, nwg, samp_stride, pad0; };
struct PcHeadKsel { uint64_t pre, low, xq, xd, xs, counts, wl, rl, kthr, cnt, result, samp, rowcnt; uint32_t rows, nwg, samp_stride, pad0; };
struct PcHeadFb { uint64_t pre, low, xq, xd, xs, wgtop, pairs, cnt, subtop, done, result, samp; uint32_t rows, nwg, samp_stride, pad0; };
struct PcHeadRescore { uint64_t pre, low, xq, xd, xs, cand_id, lst_id, lst_val; uint32_t rows, nwg; };
struct PcHeadGuard { uint64_t lst_id, lst_val, cand_sc, xq, xd, kappa, uflag, ucount, lstar; uint32_t nwg, k_guard; };
struct PcHeadPlan { uint64_t uflag, pairs, pair_of, cnt, args; uint32_t nwg, ncols; };
struct PcCopy { uint64_t src, dst, step; uint32_t n, slot_words, pad0, pad1; };
struct PcHeadFinal { uint64_t lst_id, lst_val, full_id, full_val, pair_of, ucount, counts, params, result, samp, lse; uint32_t nwg, kmerge, samp_stride, pad0; };

static_assert(offsetof(PcGdn, store) == kGdnPushStore && offsetof(PcGdn, replay) == kGdnPushReplay && offsetof(PcGdn, n_replay) == kGdnPushNReplay, "gdn_delta push offsets of decode_plan.hpp");
static_assert(sizeof(PcK) == 248 && sizeof(PcF) == 232 && sizeof(PcIq) == 96, "dense push mirrors");
static_assert(sizeof(PcGdn) == 168 && sizeof(PcAttnPrep) == 128 && sizeof(PcAttnPart) == 48 && sizeof(PcAttnMerge) == 64, "sequence kernel mirrors");
static_assert(sizeof(PcIdxScore) == 56 && sizeof(PcIdxSelect) == 32 && sizeof(PcMoeGu) == 120 && sizeof(PcMoeDown) == 120 && sizeof(PcMoeShd) == 56, "moe / index mirrors");
static_assert(sizeof(PcHeadPreK) == 168 && sizeof(PcHeadKfb) == 136 && sizeof(PcHeadKsel) == 120, "K-list head mirrors (glsl/head_pre.comp KM_BUILD, head_kfb.comp, head_ksel.comp)");
static_assert(sizeof(PcHeadExact) == 112 && sizeof(PcHeadPre) == 136 && sizeof(PcHeadFb) == 112 && sizeof(PcHeadFinal) == 104, "head mirrors (glsl/head_*.comp)");
static_assert(sizeof(PcHcNorm) == 64 && sizeof(PcHcDown) == 64 && sizeof(PcHcUp) == 80 && sizeof(PcHcWrite) == 40 && sizeof(PcHcRead) == 80 && sizeof(PcHcZero) == 16, "hc mirrors");

vk::PipelineDesc pd(const char* shader, std::initializer_list<std::pair<uint32_t, uint32_t>> spec) {
  vk::PipelineDesc d;
  d.shader = shader;
  for (auto& s : spec) d.spec.set(s.first, s.second);
  d.subgroup = 32;
  return d;
}

int envi(const char* name, int def) {
  const char* v = std::getenv(name);
  return v ? std::atoi(v) : def;
}

constexpr uint32_t align256(uint32_t v) { return (v + 255u) & ~255u; }

// the three arrays of an act32 vector of n values
struct A32 {
  std::string q, d, s;
};

struct Mat {
  std::string w;          // weight buffer name
  uint64_t woff = 0;      // byte offset inside it
  uint32_t rows = 0;
  std::string y;          // output buffer name
  uint64_t yoff = 0;
};
struct Ring {            // ring-slot output: column 0 goes to slot (pos mod len) of the output; len = 0: column c goes to c * stride_bytes
  uint32_t len = 0, stride_bytes = 0;
};
struct Epi {             // residual write-back epilogue of a dense product (mv_k / dec_iq_mv spec EPI = 1): R += y * w, the arithmetic of hc_write
  std::string R;         // the residual streams [4][2048] (updated in place)
  std::string lo;        // lo_raw [260] of the hyper-connection read (the stream weights are lo[256 + s])
};

class Builder {
 public:
  Builder(const DeviceModel& dm, const SeqState& seq, const HeadArrays& head, const PlanExternals& ext, const DecodeConfig& cfg)
      : dm_(dm), seq_(seq), head_(head), ext_(ext), cfg_(cfg), W(cfg.cols), out_(new DecodePlan()) {
    if (W < 1 || W > kMaxCols) fail("build_decode_plan: cols %u (1..%u are built)", W, kMaxCols);
    out_->cfg = cfg;
  }

  std::unique_ptr<DecodePlan> build();

 private:
  // ---- buffers --------------------------------------------------------------------------------------------------------------
  StepPlan& plan() { return out_->plan; }
  std::string ws(const std::string& n, uint64_t bytes) {
    plan().declare(n, bytes);
    return n;
  }
  A32 act32(const std::string& n, uint32_t count) {
    A32 a{n + ".q", n + ".d", n + ".s"};
    ws(a.q, count);
    ws(a.d, count / 8);
    ws(a.s, count / 4);
    return a;
  }
  // an external buffer for a weight tensor (declared once)
  std::string weight(int layer, const char* role) {
    const DevTensor& t = layer < 0 ? dm_.get(role) : dm_.get(layer, role);
    std::string n = layer < 0 ? strf("w.%s", role) : strf("w.L%d.%s", layer, role);
    if (!plan().buffers().count(n)) plan().declare_external(n, t.address(), t.alloc.size);
    return n;
  }
  const DevTensor& tensor(int layer, const char* role) const { return layer < 0 ? dm_.get(role) : dm_.get(layer, role); }
  std::string ext_buf(const std::string& name, uint64_t address, uint64_t bytes) {
    if (!plan().buffers().count(name)) plan().declare_external(name, address, bytes);
    return name;
  }

  // ---- stage helpers --------------------------------------------------------------------------------------------------------
  struct St {
    PlanStage* s;
    uint32_t idx;
  };
  St stage(const std::string& name, const std::string& group, const std::string& unit) {
    PlanStage& s = plan().add_stage(name, group, unit);
    return St{&s, static_cast<uint32_t>(plan().stages().size() - 1)};
  }
  // RUE_PROJ_GROUPS=1: the profile groups of the dense projection stages carry the weight type ("gdn_proj.Q5_K"), for per-type in-situ times
  static std::string pgroup(const char* base, Type t) {
    static const int typed = envi("RUE_PROJ_GROUPS", 0);
    return typed ? std::string(base) + "." + gguf::type_name(t) : std::string(base);
  }
  PlanDispatch& add(St& st, const char* kernel, const vk::PipelineDesc& p, uint32_t gx, uint32_t gy, uint32_t size) {
    PlanDispatch& d = plan().add(*st.s, kernel, p, gx, gy, 1);
    d.size(size);
    last_stage_ = st.idx;
    last_disp_ = static_cast<uint32_t>(st.s->dispatches.size() - 1);
    return d;
  }
  void pos_at(uint32_t off) { out_->pos_refs.push_back(PosRef{last_stage_, last_disp_, off}); }

  static void strip_writes(St& st, size_t from, const char* buf) {
    for (size_t i = from; i < st.s->dispatches.size(); ++i) {
      auto& w = st.s->dispatches[i].writes;
      w.erase(std::remove(w.begin(), w.end(), std::string(buf)), w.end());
    }
  }

  // ---- kernels ----------------------------------------------------------------------------------------------------------------

  // dense mat-vec of K-quant / Q8_0 / IQ4_XS tensors against act32 (all matrices share type and K), float rows out
  // epi (optional): instead of storing the rows, update the residual streams (one matrix; the Mat's y is ignored)
  void dense(St& st, const char* tag, Type type, uint32_t K, const A32& x, const std::vector<Mat>& mats, Ring ring = {}, const Epi* epi = nullptr) {
    if (type == Type::IQ4_XS) {
      for (const Mat& m : mats) {
        const bool k4096 = K == 4096;
        const uint32_t wg = k4096 ? 64 : 128, rw = (m.rows == 8192 && !k4096) ? 2 : 1;   // attn_q 8192 rows: rw 2; qkv: rw 1
        const uint32_t rpg = wg / 32 * rw;
        PlanDispatch& d = add(st, "dec_iq_mv", pd("dec_iq_mv_t1_tbl1", {{0, wg}, {1, W}, {2, rw}, {3, K / 1024}, {4, epi ? 1u : 0u}}), (m.rows + rpg - 1) / rpg, 1, sizeof(PcIq));
        PcIq pc{};
        pc.rows = m.rows;
        pc.ring_len = ring.len;
        pc.ystride = epi ? 260 * 4 : ring.stride_bytes;   // epilogue: bytes between the lo_raw columns
        pc.xq_cs = K; pc.xd_cs = K / 8; pc.xs_cs = K / 4;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcIq, w), m.w, m.woff).addr(offsetof(PcIq, xq), x.q).addr(offsetof(PcIq, xd), x.d).addr(offsetof(PcIq, xs), x.s);
        d.rd(m.w).rd(x.q).rd(x.d).rd(x.s);
        if (epi) {
          d.addr(offsetof(PcIq, R), epi->R).addr(offsetof(PcIq, Rout), epi->R).addr(offsetof(PcIq, lo), epi->lo);
          d.rd(epi->R).rd(epi->lo).wr(epi->R);
        } else {
          d.addr(offsetof(PcIq, y), m.y, m.yoff);
          if (!is_external(m.y)) d.wr(m.y);
        }
        if (ring.len) pos_at(offsetof(PcIq, pos));
      }
      (void)tag;
      return;
    }
    uint32_t ty, wg = 128, lpr = 16, layout = 0;
    switch (type) {
      case Type::Q8_0: ty = 0; lpr = (K == 4096) ? 32 : (K <= 512 ? 8 : 16); break;
      case Type::Q4_K: ty = 1; break;
      case Type::Q5_K: ty = 2; break;
      case Type::Q6_K: ty = 3; layout = 1; if (K == 2048) wg = 256; lpr = (K == 4096) ? 32 : 16; break;
      default: fail("dense(): unsupported weight type %s", gguf::type_name(type));
    }
    // window passes (W >= 3 columns): the activations of the next columns are requested while one column is computed (spec ACTD of mv_k.comp, the products
    // are bound by waiting for the activation loads). Q6_K runs out of registers beyond 2 columns ahead at K = 2048 and gains
    // nothing at K = 4096, Q8_0 gains nothing. The plain token and W = 2 have no look-ahead (the kernel's old code path, unchanged).
    uint32_t actd = 0;
    if (W >= 3) {
      if (ty == 1 || ty == 2) actd = (K <= 2048) ? 8u : 4u;
      else if (ty == 3) actd = (K <= 2048) ? 2u : 0u;
      if (env_long("RUE_DN_ACTD", -1) >= 0) actd = static_cast<uint32_t>(env_long("RUE_DN_ACTD", 0));   // experiment knob
    }
    // RUE_DN_VL (default 1): the Q4_K / Q5_K products of K = 2048 (qkv, z, attention q) of the plain token run with VIRTUAL lanes: 32 lanes per row, one unit and
    // one round of loads per lane, the bits of 16 lanes per row (spec VL of mv_k.comp).
    static const int vl_on = envi("RUE_DN_VL", 1);   // on by default (bit-identical output, about 0.5 % of a plain token); 0 = the form with 16 lanes per row
    const uint32_t vl = (vl_on && W == 1 && K == 2048 && lpr == 16 && !epi && (ty == 1 || ty == 2)) ? 16u : 0u;
    if (vl) lpr = 32;
    const uint32_t rpw = wg / lpr, nmat = static_cast<uint32_t>(mats.size());
    uint32_t groups = 0;
    PcK pc{};
    pc.nunits = ty == 3 ? K / 128 : K / 64;
    pc.ring_len = ring.len;
    pc.ystride = ring.stride_bytes;
    pc.xq_cs = K; pc.xd_cs = K / 8; pc.xs_cs = K / 4;
    // row_bytes: K-quants and Q8_0 rows of K weights
    const uint32_t row_bytes = ty == 0 ? K / 32 * 34 : (ty == 1 ? K / 256 * 144 : (ty == 2 ? K / 256 * 176 : K / 256 * 210));
    pc.row_bytes = row_bytes;
    for (uint32_t i = 0; i < nmat; ++i) {
      pc.m[i].rows = mats[i].rows;
      pc.m[i].row_begin = groups * rpw;
      groups += (mats[i].rows + rpw - 1) / rpw;
    }
    if (epi) {   // unused table entries 6 / 7 carry the epilogue operands (see mv_k.comp, spec EPI)
      if (nmat != 1) fail("dense(): the residual epilogue takes one matrix");
      pc.ystride = 260 * 4;
      pc.m[6].row_begin = pc.m[7].row_begin = ~0u;
    }
    PlanDispatch& d = add(st, "mv_k", pd("mv_k", {{0, wg}, {1, lpr}, {2, ty}, {3, W}, {4, 1}, {5, layout}, {6, nmat}, {7, 0}, {9, 0}, {10, epi ? 1u : 0u}, {16, actd}, {17, vl}}), groups, 1, sizeof(PcK));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcK, xq), x.q).addr(offsetof(PcK, xd), x.d).addr(offsetof(PcK, xs), x.s);
    d.rd(x.q).rd(x.d).rd(x.s);
    for (uint32_t i = 0; i < nmat; ++i) {
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, w), mats[i].w, mats[i].woff);
      d.rd(mats[i].w);
      if (epi) continue;
      d.addr(offsetof(PcK, m) + i * sizeof(PcMat) + offsetof(PcMat, y), mats[i].y, mats[i].yoff);
      if (!is_external(mats[i].y)) d.wr(mats[i].y);
    }
    if (epi) {
      d.addr(offsetof(PcK, m) + 7 * sizeof(PcMat) + offsetof(PcMat, w), epi->R).addr(offsetof(PcK, m) + 6 * sizeof(PcMat) + offsetof(PcMat, w), epi->R)
          .addr(offsetof(PcK, m) + 7 * sizeof(PcMat) + offsetof(PcMat, y), epi->lo);
      d.rd(epi->R).rd(epi->lo).wr(epi->R);
    }
    if (ring.len) pos_at(offsetof(PcK, pos));
    (void)tag;
  }

  // BF16 / F32 mat-vec against a float activation (all matrices share type and K)
  void fdense(St& st, Type type, uint32_t K, const std::string& x, const std::vector<Mat>& mats, uint32_t ystride = 0) {
    uint32_t wg, lpr;
    uint32_t ty = type == Type::BF16 ? 0 : 1;
    if (type != Type::BF16 && type != Type::F32) fail("fdense(): unsupported weight type %s", gguf::type_name(type));
    // lanes per row: small BF16 projections 128 (512 rows) / 256 (64 rows), the F32 router 64
    uint32_t rows0 = mats[0].rows;
    if (ty == 1) { wg = 64; lpr = 64; }
    else if (rows0 <= 64) { wg = 256; lpr = 256; }
    else { wg = 128; lpr = 128; }
    const uint32_t rpw = wg / lpr, nmat = static_cast<uint32_t>(mats.size());
    uint32_t groups = 0;
    PcF pc{};
    pc.nunits = K / 8;
    pc.row_bytes = K * (ty == 0 ? 2 : 4);
    pc.x_cs = K * 4;
    pc.ystride = ystride;
    for (uint32_t i = 0; i < nmat; ++i) {
      pc.m[i].rows = mats[i].rows;
      pc.m[i].row_begin = groups * rpw;
      groups += (mats[i].rows + rpw - 1) / rpw;
    }
    PlanDispatch& d = add(st, "mv_f", pd("mv_f", {{0, wg}, {1, lpr}, {2, ty}, {3, W}, {4, 1}, {6, nmat}, {8, 32}}), groups, 1, sizeof(PcF));
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcF, x), x).rd(x);
    for (uint32_t i = 0; i < nmat; ++i) {
      d.addr(offsetof(PcF, m) + i * sizeof(PcMat) + offsetof(PcMat, w), mats[i].w, mats[i].woff);
      d.addr(offsetof(PcF, m) + i * sizeof(PcMat) + offsetof(PcMat, y), mats[i].y, mats[i].yoff);
      d.rd(mats[i].w);
      if (!is_external(mats[i].y)) d.wr(mats[i].y);
    }
  }

  bool is_external(const std::string& n) const {
    auto it = out_->plan.buffers().find(n);
    return it != out_->plan.buffers().end() && it->second.external;
  }

  // ---- hyper-connection read: hc_norm, hc_down, hc_up (three stages; the unfused form measured as faster) --------
  struct Hc {
    std::string lo, rinv, x;   // lo_raw[260], rinv[4], x float [2048]
    A32 xa;                    // act32 of x
  };
  Hc hc_read(const std::string& L, const std::string& unit, int il, const char* side /* "attn" | "ffn" */, const std::string& R, bool with_ple = false) {
    const std::string role_norm = strf("hc_%s_norm.weight", side), role_dn = strf("hc_%s_down_inject.weight", side), role_up = strf("hc_%s_up.weight", side);
    const std::string gamma = weight(il, role_norm.c_str()), wd = weight(il, role_dn.c_str()), wu = weight(il, role_up.c_str());
    Hc h;
    h.lo = ws("hc.lo", 260 * 4 * W);
    h.x = ws("x", 2048 * 4 * W);
    h.xa = act32("x.a", 2048 * W);
    if (hc_fused_) {
      // one dispatch for the whole read (kernels/glsl/hc_read.comp): N (norm + act32), D (down), U (up) roles hand over through flags in hc.scr.
      // W > 1: the columns go in CHUNKS, one dispatch of the kernel per chunk (COLS = chunk, its own scratch region, its columns' slices of every buffer); the dispatches of a stage run
      // side by side. Every column runs the same float operations in the same order whatever the chunk (the kernel's columns are row-exact: rue-kbench parity hc_read, rue-wintest cases).
      // Two forms of the kernel (hc_read.comp): SPLIT 1 (the plain token's form: every down wave norms and quantises its stream for every column one after the other: COLS = 8 costs 37 us per read
      // against 8 for COLS = 1, a cliff between 3 and 5 columns) and SPLIT 2 (PRE, the same bits: the norm + act32 of every column in a role of its own, the down waves only load the codes: COLS = 4 costs
      // 10.6 us, COLS = 8 13 us stand-alone). W = 1 and a chunk of one column use SPLIT 1. Chunks: RUE_HC_CHUNK columns per dispatch (default 4 for SPLIT 2: verify(8) 10.85 ms with two dispatches of
      // 4 against 11.0 with one of 8; default 2 for RUE_HC_PRE=0, the earlier form); RUE_HC_BAL (default 1) spreads the columns evenly over the
      // dispatches (5 = 3 + 2 instead of 4 + 1: verify(5) 7.96 against 8.00 ms, verify(6) 8.90 against 8.95; RUE_HC_BAL=0 = chunks of RUE_HC_CHUNK and the rest); RUE_HC_NCW control waves per workgroup, RUE_HC_LA code loads ahead, RUE_HC_COH coherent code loads (experiment knobs).
      static const bool pre_on = envi("RUE_HC_PRE", 1) != 0;
      const bool pre = pre_on && W > 1 && hc_mode_ == "split";
      static const uint32_t chunk_pre = static_cast<uint32_t>(std::max(1, std::min(8, envi("RUE_HC_CHUNK", 4))));
      static const uint32_t chunk_old = static_cast<uint32_t>(std::max(1, std::min(8, envi("RUE_HC_CHUNK", 2))));
      static const uint32_t la = static_cast<uint32_t>(std::max(1, std::min(8, envi("RUE_HC_LA", 2))));
      static const uint32_t ncw_env = static_cast<uint32_t>(std::max(1, std::min(8, envi("RUE_HC_NCW", 2))));   // control waves per workgroup (columns shared among them)
      static const uint32_t coh = static_cast<uint32_t>(envi("RUE_HC_COH", 0) != 0);
      static const bool balanced = envi("RUE_HC_BAL", 1) != 0;
      const uint32_t chunk = pre ? chunk_pre : chunk_old;
      static const std::string nch_env = env_str("RUE_HC_NCH", "");   // "n1,..,n8": the number of dispatches for W = 1 .. 8 (columns spread evenly), overrides RUE_HC_CHUNK
      uint32_t nch = 0;
      if (!nch_env.empty()) {
        uint32_t idx = 1;
        for (size_t pos = 0; pos <= nch_env.size() && idx <= W; ++idx) {
          const size_t q = nch_env.find(',', pos);
          nch = static_cast<uint32_t>(std::atoi(nch_env.substr(pos, q == std::string::npos ? std::string::npos : q - pos).c_str()));
          if (q == std::string::npos) break;
          pos = q + 1;
        }
        nch = std::max(1u, std::min(nch, W));
      }
      std::vector<uint32_t> sizes;   // columns of every dispatch
      if (nch > 0 || balanced) {
        const uint32_t k = nch > 0 ? nch : (W + chunk - 1) / chunk;
        for (uint32_t i = 0; i < k; ++i) sizes.push_back(W / k + (i < W % k ? 1 : 0));
      } else {
        for (uint32_t c0 = 0; c0 < W; c0 += chunk) sizes.push_back(std::min(chunk, W - c0));
      }
      auto scr_bytes = [](uint32_t n) { return align256(256 + 13376 * n); };   // hc_read_scratch_bytes(n), rounded
      uint64_t scr_total = 0;
      for (uint32_t n : sizes) scr_total += scr_bytes(n);
      const std::string scr = ws("hc.scr", scr_total);
      const uint32_t split_all = hc_mode_ == "split" ? 1 : 0;
      if (with_ple) {   // the counters are cleared at the start of every token, in the stage in front of the first read (each read leaves them at zero)
        PlanStage& prev = plan().stages().back();
        St ps{&prev, static_cast<uint32_t>(plan().stages().size() - 1)};
        uint64_t off = 0;
        for (size_t i = 0; i < sizes.size(); ++i) {
          PlanDispatch& z = add(ps, "hc_zero", pd("hc_zero", {}), 1, 1, sizeof(PcHcZero));
          PcHcZero zc{};
          zc.n = 16;
          std::memcpy(z.push.data(), &zc, sizeof zc);
          z.addr(offsetof(PcHcZero, p), scr, off);
          if (i == 0) z.wr(scr);   // the plan validator takes one writer per buffer and stage; the chunks write disjoint regions
          off += scr_bytes(sizes[i]);
        }
      }
      // RUE_HC_MODE (timing studies, wrong output). With role D off nothing releases the waiting U role: every wait would spin to its bound (about 100 ms), 80 reads
      // per token, long enough for the kernel driver's ring timeout. Such a mode therefore also switches the waits off.
      uint32_t hc_mode = static_cast<uint32_t>(env_long("RUE_HC_MODE", 0));
      if ((hc_mode & 4u) != 0u) hc_mode |= 1u;
      St st = stage(L + strf(".hc_%s.norm", side), "hc_read", unit);   // the stage keeps the name of the first of the three stages it replaces (tests look it up)
      uint64_t off = 0;
      uint32_t c0 = 0;
      for (size_t i = 0; i < sizes.size(); ++i) {
        const uint32_t n = sizes[i];
        const uint32_t split = (pre && n > 1) ? 2 : split_all;
        PlanDispatch& d = add(st, "hc_read", pd("hc_read", {{0, 32 * (4 + (split == 2 ? std::min(ncw_env, n) : n))}, {1, n}, {2, hc_mode}, {3, split}, {4, la}, {5, coh}}), (split == 1 ? 0 : split == 2 ? n : 2 * n) + 65 + 64, 1, sizeof(PcHcRead));
        d.addr(offsetof(PcHcRead, wd), wd).addr(offsetof(PcHcRead, wu), wu).addr(offsetof(PcHcRead, R), R, uint64_t(c0) * 4 * 2048 * 4).addr(offsetof(PcHcRead, gamma), gamma)
            .addr(offsetof(PcHcRead, lo), h.lo, uint64_t(c0) * 260 * 4).addr(offsetof(PcHcRead, scr), scr, off).addr(offsetof(PcHcRead, x), h.x, uint64_t(c0) * 2048 * 4)
            .addr(offsetof(PcHcRead, xq), h.xa.q, uint64_t(c0) * 2048).addr(offsetof(PcHcRead, xd), h.xa.d, uint64_t(c0) * 64 * 4).addr(offsetof(PcHcRead, xs), h.xa.s, uint64_t(c0) * 128 * 4);
        d.rd(wd).rd(wu).rd(R).rd(gamma);
        if (i == 0) d.wr(h.lo).rd(scr).wr(scr).wr(h.x).wr(h.xa.q).wr(h.xa.d).wr(h.xa.s);   // (one writer per buffer and stage for the validator; the chunks write disjoint slices)
        if (i == 0 && with_ple) add_ple_proj(st);
        off += scr_bytes(n);
        c0 += n;
      }
      note_tap(il, side);
      return h;
    }
    h.rinv = ws("hc.rinv", 16 * W);
    if (hc_mode_ == "act0") {   // two stages: hc_down with the norm and the act32 of xn in its prologue (the fused form of experiment M3), then hc_up
      if (W != 1) fail("RUE_HC=act0 is a single-row form (window plans use split, fused or chain)");
      St st = stage(L + strf(".hc_%s.norm", side), "hc_down", unit);
      PlanDispatch& d = add(st, "hc_down", pd("hc_down", {{0, 128}, {1, 1}, {2, 0}, {3, 1}}), 65, 1, sizeof(PcHcDown));
      PcHcDown pc{};
      pc.rows = 260;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcDown, w), wd).addr(offsetof(PcHcDown, R), R).addr(offsetof(PcHcDown, gamma), gamma).addr(offsetof(PcHcDown, lo), h.lo)
          .addr(offsetof(PcHcDown, rinv), h.rinv).addr(offsetof(PcHcDown, xq), h.x).addr(offsetof(PcHcDown, xd), h.x);   // xq / xd are not read with ACT 0: any valid address
      d.rd(wd).rd(R).rd(gamma).wr(h.lo).wr(h.rinv);
      if (with_ple) add_ple_proj(st);
    }
    A32 xn = act32("hc.xn", 8192 * W);
    if (hc_mode_ != "act0") {
      St st = stage(L + strf(".hc_%s.norm", side), "hc_norm", unit);
      PlanDispatch& d = add(st, "hc_norm", pd("hc_norm", {{1, W}, {2, 1}, {3, 0}, {4, 0}}), 8, W, sizeof(PcHcNorm));
      d.addr(offsetof(PcHcNorm, R), R).addr(offsetof(PcHcNorm, gamma), gamma).addr(offsetof(PcHcNorm, rinv), h.rinv).addr(offsetof(PcHcNorm, xq), xn.q)
          .addr(offsetof(PcHcNorm, xd), xn.d).addr(offsetof(PcHcNorm, xs), xn.s).addr(offsetof(PcHcNorm, xn), xn.q);   // xn float output unused (OUT_XN = 0): any valid address
      d.rd(R).rd(gamma).wr(h.rinv).wr(xn.q).wr(xn.d).wr(xn.s);
      if (with_ple) add_ple_proj(st);
    }
    if (hc_mode_ != "act0") {
      St st = stage(L + strf(".hc_%s.down", side), "hc_down", unit);
      PlanDispatch& d = add(st, "hc_down", pd("hc_down", {{0, 128}, {1, W}, {2, 1}, {3, 1}}), 65, 1, sizeof(PcHcDown));
      PcHcDown pc{};
      pc.rows = 260;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcDown, w), wd).addr(offsetof(PcHcDown, R), R).addr(offsetof(PcHcDown, gamma), gamma).addr(offsetof(PcHcDown, lo), h.lo)
          .addr(offsetof(PcHcDown, rinv), h.rinv).addr(offsetof(PcHcDown, xq), xn.q).addr(offsetof(PcHcDown, xd), xn.d);
      d.rd(wd).rd(xn.q).rd(xn.d).wr(h.lo);
    }
    {
      St st = stage(L + strf(".hc_%s.up", side), "hc_up", unit);
      PlanDispatch& d = add(st, "hc_up", pd("hc_up", {{0, 512}, {1, W}, {2, 0}, {3, 0}}), 64, 1, sizeof(PcHcUp));
      PcHcUp pc{};
      pc.lo_stride = 260;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcUp, w), wu).addr(offsetof(PcHcUp, lo), h.lo).addr(offsetof(PcHcUp, R), R).addr(offsetof(PcHcUp, rinv), h.rinv)
          .addr(offsetof(PcHcUp, gamma), gamma).addr(offsetof(PcHcUp, x), h.x).addr(offsetof(PcHcUp, xq), h.xa.q).addr(offsetof(PcHcUp, xd), h.xa.d)
          .addr(offsetof(PcHcUp, xs), h.xa.s);
      d.rd(wu).rd(h.lo).rd(R).rd(h.rinv).rd(gamma).wr(h.x).wr(h.xa.q).wr(h.xa.d).wr(h.xa.s);
    }
    note_tap(il, side);
    return h;
  }

  // The row features (round.hpp RowFeatures), ONE mechanism for every plan: a copy of an f32 vector into a ring of the sequence state (SeqState::rfinal_ring, tap_ring), inside a
  // stage that exists anyway. A window plan (cols = W) writes column c to slot c (win_copy, grid y = column); a plain plan writes slot step[kFeatSlot] (decode_copy, the slot
  // is a word of the step row: nothing is re-recorded), which is how the sequential verifier gives row r of its call slot r.
  bool tap_on() const { return cfg_.window ? ext_.taps != 0 : cfg_.taps_dst != 0; }
  bool rfinal_on() const { return cfg_.window ? ext_.rfinal != 0 : cfg_.rfinal_dst != 0; }
  void feature_copy(St& st, const std::string& src, const char* ring_name, uint64_t ring_addr, uint32_t n_ring_slots, uint64_t offset_bytes, uint32_t n, uint32_t slot_floats) {
    ext_buf(ring_name, ring_addr, uint64_t(n_ring_slots) * slot_floats * 4);
    if (cfg_.window) {
      PlanDispatch& d = add(st, "win_copy", pd("win_copy", {}), (n + 255) / 256, W, sizeof(PcWinCopy));
      PcWinCopy pc{};
      pc.n = n;
      pc.src_cs = n * 4;
      pc.dst_cs = slot_floats * 4;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcWinCopy, src), src).addr(offsetof(PcWinCopy, dst), ring_name, offset_bytes);
      d.rd(src).wr(ring_name);
    } else {
      PlanDispatch& d = add(st, "decode_copy", pd("decode_copy", {{0, 1}}), (n + 255) / 256, 1, sizeof(PcCopy));
      PcCopy pc{};
      pc.n = n;
      pc.slot_words = slot_floats;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcCopy, src), src).addr(offsetof(PcCopy, dst), ring_name, offset_bytes).addr(offsetof(PcCopy, step), "step", step::kFeatSlot);
      d.rd(src).rd("step").wr(ring_name);
    }
  }

  // the attention-side read of blocks 20 / 24 / 28 / 32 / 36 asks for a copy of its x (the DFlash2 taps); the next mixer stage carries it (flush_tap)
  void note_tap(int il, const char* side) {
    if (tap_on() && std::string(side) == "attn") {
      static const int tapped[5] = {20, 24, 28, 32, 36};
      for (int t = 0; t < 5; ++t)
        if (tapped[t] == il) pending_tap_ = t;
    }
  }

  // the copy of the tap requested by hc_read(): a dispatch inside the next stage (it reads x like the mixer's projections do; nothing writes x there)
  void flush_tap(St& st, const Hc& h) {
    if (pending_tap_ < 0) return;
    feature_copy(st, h.x, "feat.taps", cfg_.window ? ext_.taps : cfg_.taps_dst, 33, uint64_t(pending_tap_) * 2048 * 4, 2048, 5 * 2048);
    pending_tap_ = -1;
  }

  void hc_write(const std::string& L, const std::string& unit, const char* what, const std::string& R, const std::string& y, const Hc& h) {
    St st = stage(L + "." + what, "hc_write", unit);
    PlanDispatch& d = add(st, "hc_write", pd("hc_write", {{0, 256}, {1, W}}), 8, W, sizeof(PcHcWrite));
    PcHcWrite pc{};
    pc.lo_stride = 260;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcHcWrite, rin), R).addr(offsetof(PcHcWrite, y), y).addr(offsetof(PcHcWrite, lo), h.lo).addr(offsetof(PcHcWrite, rout), R);
    d.rd(R).rd(y).rd(h.lo).wr(R);
  }

  // ---- the n-gram injection ---------------------------------------------------------------------------------------------------------
  bool ple_pre() const { return env_long("RUE_PLE_PRE", 1) != 0; }   // the n-gram rows are decoded once per column (ple_emb) instead of in every workgroup of ple_proj

  void add_ple_proj(St& st) {
    const std::string wk = weight(1, "ple_key.weight"), wv = weight(1, "ple_value.weight");
    ws("ple.key", 8192 * 4 * W);
    ws("ple.value", 2048 * 4 * W);
    // workgroup size: 256 (8 rows per workgroup); with the raw rows every workgroup decodes the n-gram rows of every column again (14 us per column), so wider workgroups cost fewer decodes
    const uint32_t ple_wg = (W > 1 && env_long("RUE_PLE_WG", 0) > 0) ? static_cast<uint32_t>(env_long("RUE_PLE_WG", 0)) : (W >= 4 && !ple_pre() ? 512u : 256u);
    const bool pre = ple_pre();
    const uint32_t ple_rr = static_cast<uint32_t>(env_long("RUE_PLE_RR", W > 1 ? 2 : 1));   // rows per wave of ple_proj (LDS traffic of the embedding / rr)
    PlanDispatch& d = add(st, "ple_proj", pd("ple_proj", {{0, ple_wg}, {1, W}, {2, cfg_.bf16_round ? 1u : 0u}, {3, 4}, {4, pre ? 1u : 0u}, {5, ple_rr}}), 10240 / ((ple_wg / 32) * ple_rr), 1, sizeof(PcPleProj));
    PcPleProj pc{};
    pc.rows_stride = pre ? 2048u * 4u : step::kRowStride;   // the 16 rows of column c are at c * kRowStride of the step buffer slot / the decoded embedding of column c at c * 8 KB
    std::memcpy(d.push.data(), &pc, sizeof pc);
    if (pre) d.addr(offsetof(PcPleProj, rows), "ple.emb");
    else d.addr(offsetof(PcPleProj, rows), "step", step::kPleRows);
    d.addr(offsetof(PcPleProj, wk), wk).addr(offsetof(PcPleProj, wv), wv).addr(offsetof(PcPleProj, key), "ple.key").addr(offsetof(PcPleProj, value), "ple.value");
    d.rd(wk).rd(wv).wr("ple.key").wr("ple.value");
    if (pre) d.rd("ple.emb");
  }

  void ple_mix(const std::string& L, const std::string& unit, const std::string& Rin, const std::string& Rout) {
    St st = stage(L + ".ple_mix", "ple_mix", unit);
    const std::string gk = weight(1, "ple_norm_key.weight"), gq = weight(1, "ple_norm_query.weight"), gc = weight(1, "ple_norm_conv.weight"), cw = weight(1, "ple_conv1d.weight");
    ws("ple.gate", 16 * W);
    ws("ple.cin", 8192 * 4 * W);
    PlanDispatch& d = add(st, "ple_mix", pd("ple_mix", {{0, 256}, {1, W}, {2, cfg_.taps ? 1u : 0u}}), 8192 / 256, 1, sizeof(PcPleMix));
    d.addr(offsetof(PcPleMix, rin), Rin).addr(offsetof(PcPleMix, key), "ple.key").addr(offsetof(PcPleMix, value), "ple.value").addr(offsetof(PcPleMix, g_key), gk)
        .addr(offsetof(PcPleMix, g_query), gq).addr(offsetof(PcPleMix, g_conv), gc).addr(offsetof(PcPleMix, conv_w), cw).addr(offsetof(PcPleMix, ring), "st.ple_conv")
        .addr(offsetof(PcPleMix, pos0), "step", step::kPos).addr(offsetof(PcPleMix, rout), Rout).addr(offsetof(PcPleMix, gate_out), "ple.gate")
        .addr(offsetof(PcPleMix, cin_out), "ple.cin");
    d.rd(Rin).rd("ple.key").rd("ple.value").rd(gk).rd(gq).rd(gc).rd(cw).wr(Rout).wr("ple.gate").wr("ple.cin");
  }

  // ---- mixers -----------------------------------------------------------------------------------------------------------------------
  void gdn_layer(const std::string& L, const std::string& unit, int il, int gdn_index, const std::string& R, const Hc& h) {
    const DevTensor& qkv = tensor(il, "attn_qkv_gate.weight");
    const std::string wq = weight(il, "attn_qkv_gate.weight");
    const std::string wba = weight(il, "ssm_beta_alpha.weight"), wconv = weight(il, "ssm_conv1d.weight"), wdt = weight(il, "ssm_dt.bias"), wa = weight(il, "ssm_a"),
                      wn = weight(il, "ssm_norm.weight"), wo = weight(il, "ssm_out.weight");
    const Type tq = qkv.src->type;
    const uint64_t rowb = qkv.src->row_bytes();
    ws("z", 4096 * 4 * W);
    ws("ba", 64 * 4 * W);
    A32 o = act32("gdn.o", 4096 * W);
    const uint64_t ring_stride = uint64_t(dims::gdn_channels) * 4;
    const uint64_t ring_base = uint64_t(gdn_index) * dims::gdn_conv_ring * ring_stride;
    {
      St st = stage(L + ".gdn.proj", pgroup("gdn_proj", tq), unit);
      std::string ringbuf = "st.gdn_conv";
      Ring ring{dims::gdn_conv_ring, static_cast<uint32_t>(ring_stride)};
      dense(st, "qkv", tq, 2048, h.xa, {Mat{wq, 0, 8192, ringbuf, ring_base}}, ring);
      dense(st, "z", tq, 2048, h.xa, {Mat{wq, 8192 * rowb, 4096, "z", 0}}, Ring{0, 4096 * 4});
      fdense(st, Type::BF16, 2048, h.x, {Mat{wba, 0, 64, "ba", 0}}, 64 * 4);
      flush_tap(st, h);
    }
    {
      St st = stage(L + ".gdn.delta", "gdn_delta", unit);
      // geometry: the plain step is memory bound (one 1024-thread workgroup per head); a window pass is bound by the instruction issue of the CU that holds the workgroup
      // (RADV runs a compute workgroup on ONE CU: 32 of 96 CUs), so a window spreads each head over WGPH workgroups; the last one to finish a head does its gated norm
      // (exact tree for every WGPH, kernel header). Experiment switches: RUE_GDN_WG / RUE_GDN_WGPH / RUE_GDN_CPW.
      uint32_t gwg = 1024, gwgph = 1, gcpw = 4, gnpre = 0;
      if (cfg_.window) { gwg = 512; gwgph = 2; gnpre = 8; }
      if (const char* e = std::getenv("RUE_GDN_WG")) gwg = static_cast<uint32_t>(std::atoi(e));
      if (const char* e = std::getenv("RUE_GDN_WGPH")) gwgph = static_cast<uint32_t>(std::atoi(e));
      if (const char* e = std::getenv("RUE_GDN_CPW")) gcpw = static_cast<uint32_t>(std::atoi(e));
      if (gwgph > 1) ws("gdn.oraw", (uint64_t(W) * 4096 + uint64_t(W) * 32 * gwgph) * 4);
      uint32_t grs = 1;   // the four lane sums of a step reduced together (same tree, fewer instructions)
      if (const char* e = std::getenv("RUE_GDN_RS")) grs = static_cast<uint32_t>(std::atoi(e));
      PlanDispatch& d = add(st, "gdn_delta", pd("gdn_delta", {{0, gwg}, {1, W}, {2, gwgph}, {3, gcpw}, {4, gnpre}, {6, grs}}), 32 * gwgph, 1, sizeof(PcGdn));
      PcGdn pc{};
      pc.ring_stride = dims::gdn_channels;
      pc.z_stride = 4096;
      if (cfg_.window) pc.flags = 3;   // the window never commits its own rows (bit 0); the replayed rows of the previous window are written back first (bit 1)
      else if (envi("RUE_GDN_NOWB", 0) != 0) pc.flags = 1;   // timing experiment: the plain token does not write the recurrent state back (the output is wrong from the second token on)
      std::memcpy(d.push.data(), &pc, sizeof pc);
      const uint64_t soff = uint64_t(gdn_index) * dims::gdn_heads * dims::gdn_head_dim * dims::gdn_head_dim * 4;
      d.addr(offsetof(PcGdn, ring), ringbuf_name(), ring_base).addr(offsetof(PcGdn, z), "z").addr(offsetof(PcGdn, ba), "ba").addr(offsetof(PcGdn, convw), wconv)
          .addr(offsetof(PcGdn, ssm_a), wa).addr(offsetof(PcGdn, dtb), wdt).addr(offsetof(PcGdn, nrm), wn).addr(offsetof(PcGdn, state), "st.gdn_state", soff)
          .addr(offsetof(PcGdn, sout), "st.gdn_state", soff).addr(offsetof(PcGdn, oq), o.q).addr(offsetof(PcGdn, od), o.d).addr(offsetof(PcGdn, os_), o.s);
      d.rd("z").rd("ba").rd(wconv).rd(wa).rd(wdt).rd(wn).wr(o.q).wr(o.d).wr(o.s);
      if (gwgph > 1) {
        d.addr(offsetof(PcGdn, oraw), "gdn.oraw").addr(offsetof(PcGdn, pad0), ext_buf("gdn.ctrl", ext_.ctrl + 64, 30 * 128), uint64_t(gdn_index) * 128).wr("gdn.oraw");   // pad0/pad1 = the u64 `ctrl`
      }
      pos_at(offsetof(PcGdn, pos0));
      if (cfg_.window) {
        // the replay stores (external, two parities, a slice per layer): this window writes `store`, replays `replay` (the other one); the verifier re-points both per window
        const uint64_t loff = uint64_t(gdn_index) * kStoreLayerBytes;
        const std::string s0 = ext_buf("gdn.store0", ext_.gdn_store[0], kStoreBytes), s1 = ext_buf("gdn.store1", ext_.gdn_store[1], kStoreBytes);
        d.addr(offsetof(PcGdn, store), s0, loff).addr(offsetof(PcGdn, replay), s1, loff);
        d.rd(s1).wr(s0);
        out_->gdn_refs.push_back(GdnRef{last_stage_, last_disp_, static_cast<uint32_t>(gdn_index)});
      }
    }
    {
      // the output projection with the residual write (hc_write) as its epilogue; the stage keeps the name of the old write stage (the parity tool ends the attention half there)
      St st = stage(L + ".gdn.write", pgroup("gdn_out", tensor(il, "ssm_out.weight").src->type), unit);
      const Epi epi{R, h.lo};
      dense(st, "out", tensor(il, "ssm_out.weight").src->type, 4096, o, {Mat{wo, 0, 2048, "y", 0}}, {}, &epi);
    }
  }
  static const char* ringbuf_name() { return "st.gdn_conv"; }

  void attn_layer(const std::string& L, const std::string& unit, int il, int attn_index, const std::string& R, const Hc& h) {
    const std::string wq = weight(il, "attn_q.weight"), wk = weight(il, "attn_k.weight"), wv = weight(il, "attn_v.weight"), wo = weight(il, "attn_output.weight"),
                      wqn = weight(il, "attn_q_norm.weight"), wkn = weight(il, "attn_k_norm.weight"), wiq = weight(il, "indexer.q_proj.weight"),
                      wik = weight(il, "indexer.k_proj.weight"), wiqn = weight(il, "indexer.q_norm.weight"), wikn = weight(il, "indexer.k_norm.weight");
    const bool sparse = cfg_.sparse;
    // RUE_R3_GATE 1: the gate rows of attn_q (half of the matrix) are read only by attn_merge, behind the prep and part stages; they are computed by two extra dense dispatches of the attn_part stage instead
    // of the projection stage (same products, same order: bit-identical). x.a lives for the whole plan, and qraw is written by the part stage and read by the merge stage after its barrier. 1 is the default, 0 = one projection.
    static const int gate_move = envi("RUE_R3_GATE", 1);
    const uint32_t nblocks = cfg_.kv_cells / dims::block_tokens;
    const KvFmt kv_fmt = seq_.config().kv;   // the attention cache format (kv_cache.hpp): attn_prep / attn_part / attn_merge specialisation 16, 17, 18
    const uint32_t ept = idx_select_ept(nblocks);           // idx_select: scores per thread (16 up to 16,384 blocks, as always; 32 above)
    ws("qraw", 8192 * 4 * W);
    ws("kraw", 512 * 4 * W);
    ws("vraw", 512 * 4 * W);
    ws("ikraw", 128 * 4 * W);
    if (sparse) ws("iqraw", 512 * 4 * W);
    ws("qn", 16 * 256 * 4 * W);
    ws("attn.part", uint64_t(16) * 33 * 260 * 4 * W);
    A32 o = act32("attn.o", 4096 * W);
    {
      St st = stage(L + ".attn.proj", pgroup("attn_proj", tensor(il, "attn_q.weight").src->type), unit);
      if (gate_move == 0) {
        dense(st, "q", tensor(il, "attn_q.weight").src->type, 2048, h.xa, {Mat{wq, 0, 8192, "qraw", 0}}, Ring{0, 8192 * 4});
      } else {   // the q rows of the 16 heads only (256 of every 512 rows); the gate rows are read only by attn_merge and are computed in the attn_part stage
        const uint64_t rb = tensor(il, "attn_q.weight").src->row_bytes();
        const size_t base = st.s->dispatches.size();
        for (uint32_t h0 = 0; h0 < 16; h0 += 8) {
          std::vector<Mat> mq;
          for (uint32_t hh = h0; hh < h0 + 8; ++hh) mq.push_back(Mat{wq, uint64_t(hh) * 512 * rb, 256, "qraw", uint64_t(hh) * 512 * 4});
          dense(st, "q", tensor(il, "attn_q.weight").src->type, 2048, h.xa, mq, Ring{0, 8192 * 4});
        }
        strip_writes(st, base + 1, "qraw");   // the validator takes one writer per buffer and stage; these write disjoint rows
      }
      if (W == 1) {
        std::vector<Mat> ms = {Mat{wk, 0, 512, "kraw", 0}, Mat{wv, 0, 512, "vraw", 0}, Mat{wik, 0, 128, "ikraw", 0}};
        if (sparse) ms.push_back(Mat{wiq, 0, 512, "iqraw", 0});
        fdense(st, Type::BF16, 2048, h.x, ms);
      } else {
        // the products of one dispatch share the column stride of their outputs: k, v and the indexer query have 512 rows, the index key 128
        std::vector<Mat> ms = {Mat{wk, 0, 512, "kraw", 0}, Mat{wv, 0, 512, "vraw", 0}};
        if (sparse) ms.push_back(Mat{wiq, 0, 512, "iqraw", 0});
        fdense(st, Type::BF16, 2048, h.x, ms, 512 * 4);
        fdense(st, Type::BF16, 2048, h.x, {Mat{wik, 0, 128, "ikraw", 0}}, 128 * 4);
      }
      flush_tap(st, h);
    }
    const std::string kc = strf("st.kv_k.%d", attn_index), vc = strf("st.kv_v.%d", attn_index);
    const uint64_t ik_off = uint64_t(attn_index) * dims::idx_ring * dims::idx_dim * 2, pool_off = uint64_t(attn_index) * nblocks * dims::idx_dim * 2;
    {
      St st = stage(L + ".attn.prep", "attn_prep", unit);
      PlanDispatch& d = add(st, "attn_prep", kv_spec(pd("attn_prep", {{1, W}}), kv_fmt), 19, W, sizeof(PcAttnPrep));
      d.addr(offsetof(PcAttnPrep, qraw), "qraw").addr(offsetof(PcAttnPrep, kraw), "kraw").addr(offsetof(PcAttnPrep, vraw), "vraw").addr(offsetof(PcAttnPrep, ikraw), "ikraw")
          .addr(offsetof(PcAttnPrep, qnw), wqn).addr(offsetof(PcAttnPrep, knw), wkn).addr(offsetof(PcAttnPrep, iknw), wikn).addr(offsetof(PcAttnPrep, qn), "qn")
          .addr(offsetof(PcAttnPrep, kc), kc).addr(offsetof(PcAttnPrep, vc), vc).addr(offsetof(PcAttnPrep, ikring), "st.idx_raw", ik_off)
          .addr(offsetof(PcAttnPrep, pooled), "st.pooled", pool_off);
      d.rd("qraw").rd("kraw").rd("vraw").rd("ikraw").rd(wqn).rd(wkn).rd(wikn).wr("qn");
      pos_at(offsetof(PcAttnPrep, pos0));
    }
    if (sparse) {
      // idx_select (EPT 16) runs 1,024 threads x 16 entries over the score row whatever the context is: the row must hold 16,384 entries even when the cache has fewer blocks
      // (a context below 65,536 cells declared nblocks * 4 bytes here and the kernel read past the buffer: a GPU page fault when the buffer sat at the end of its arena);
      // column c's row starts at c * nblocks, so the last column's row ends at (W - 1) * nblocks + 1,024 * EPT entries (EPT 32 above 16,384 blocks: contexts above 65,536 cells)
      ws("idx.score", uint64_t(std::max<uint64_t>(uint64_t(nblocks) * W, uint64_t(nblocks) * (W - 1) + 1024u * ept)) * 4);
      ws("idx.q", 4 * 128 * 4 * W);
      ws("idx.sel", 512 * 4 * W);
      {
        St st = stage(L + ".attn.idx_score", "idx_score", unit);
        uint32_t ibpw = 32;   // blocks per workgroup (32 is the fastest at every W, the scores do not depend on it)
        if (const char* e = std::getenv("RUE_IDX_BPW")) ibpw = static_cast<uint32_t>(std::atoi(e));
        PlanDispatch& d = add(st, "idx_score", pd("idx_score", {{1, W}, {2, ibpw}}), (nblocks + ibpw - 1) / ibpw, 1, sizeof(PcIdxScore));
        PcIdxScore pc{};
        pc.score_stride = nblocks;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcIdxScore, iqraw), "iqraw").addr(offsetof(PcIdxScore, qnw), wiqn).addr(offsetof(PcIdxScore, pooled), "st.pooled", pool_off)
            .addr(offsetof(PcIdxScore, score), "idx.score").addr(offsetof(PcIdxScore, iqout), "idx.q");
        d.rd("iqraw").rd(wiqn).wr("idx.score").wr("idx.q");
        pos_at(offsetof(PcIdxScore, pos0));
      }
      {
        St st = stage(L + ".attn.idx_select", "idx_select", unit);
        PlanDispatch& d = add(st, "idx_select", pd("idx_select", {{1, ept}}), W, 1, sizeof(PcIdxSelect));
        PcIdxSelect pc{};
        pc.score_stride = nblocks;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcIdxSelect, score), "idx.score").addr(offsetof(PcIdxSelect, sel), "idx.sel");
        d.rd("idx.score").wr("idx.sel");
        pos_at(offsetof(PcIdxSelect, pos0));
      }
    }
    {
      St st = stage(L + ".attn.part", "attn_part", unit);
      // dense window: one workgroup serves (HPW heads x CE columns) = at most 8 query rows (R > 8 runs the weighted-values phase in several row groups: 2x slower);
      // from 5 columns on one column per workgroup and 4 heads (the K/V chunk is read from L2 once per workgroup, so more rows per workgroup = less traffic)
      uint32_t hpw = 2;
      uint32_t acg = 0, arsc = 1;
      if (!sparse && W >= 5) { hpw = 4; acg = 1; }
      if (sparse) hpw = 8;   // the selected K/V cells are read once per kv group (8 heads), not 4 times
      if (const char* e = std::getenv("RUE_ATTN_HPW")) hpw = static_cast<uint32_t>(std::atoi(e));
      if (const char* e = std::getenv("RUE_ATTN_CG")) acg = static_cast<uint32_t>(std::atoi(e));
      if (const char* e = std::getenv("RUE_ATTN_RSC")) arsc = static_cast<uint32_t>(std::atoi(e));
      const uint32_t cey = sparse ? W : ((acg == 0 || acg >= W) ? 1u : (W + acg - 1) / acg);
      PlanDispatch& d = add(st, "attn_part", kv_spec(pd("attn_part", {{1, W}, {2, hpw}, {3, sparse ? 1u : 0u}, {4, acg}, {5, arsc}}), kv_fmt), (16 / hpw) * 33, cey, sizeof(PcAttnPart));
      d.addr(offsetof(PcAttnPart, qn), "qn").addr(offsetof(PcAttnPart, kc), kc).addr(offsetof(PcAttnPart, vc), vc).addr(offsetof(PcAttnPart, part), "attn.part")
          .addr(offsetof(PcAttnPart, sel), sparse ? "idx.sel" : "attn.part");   // dense mode never reads sel
      d.rd("qn").wr("attn.part");
      if (sparse) d.rd("idx.sel");
      pos_at(offsetof(PcAttnPart, pos0));
      if (gate_move != 0) {   // the gate rows of attn_q: independent of everything this stage does, read by attn_merge in the next stage
        const uint64_t rb = tensor(il, "attn_q.weight").src->row_bytes();
        const size_t base = st.s->dispatches.size();
        for (uint32_t h0 = 0; h0 < 16; h0 += 8) {
          std::vector<Mat> mg;
          for (uint32_t hh = h0; hh < h0 + 8; ++hh) mg.push_back(Mat{wq, (uint64_t(hh) * 512 + 256) * rb, 256, "qraw", (uint64_t(hh) * 512 + 256) * 4});
          dense(st, "qgate", tensor(il, "attn_q.weight").src->type, 2048, h.xa, mg, Ring{0, 8192 * 4});
        }
        strip_writes(st, base + 1, "qraw");
      }
    }
    {
      St st = stage(L + ".attn.merge", "attn_merge", unit);
      PlanDispatch& d = add(st, "attn_merge", kv_spec_merge(pd("attn_merge", {{1, W}, {2, sparse ? 1u : 0u}}), kv_fmt), 16, W, sizeof(PcAttnMerge));
      d.addr(offsetof(PcAttnMerge, part), "attn.part").addr(offsetof(PcAttnMerge, qraw), "qraw").addr(offsetof(PcAttnMerge, oq), o.q).addr(offsetof(PcAttnMerge, od), o.d)
          .addr(offsetof(PcAttnMerge, os_), o.s);
      d.rd("attn.part").rd("qraw").wr(o.q).wr(o.d).wr(o.s);
      pos_at(offsetof(PcAttnMerge, pos0));
    }
    {
      St st = stage(L + ".attn.write", pgroup("attn_out", tensor(il, "attn_output.weight").src->type), unit);   // output projection + residual write (epilogue); named like the old write stage (parity tool)
      const Epi epi{R, h.lo};
      dense(st, "out", tensor(il, "attn_output.weight").src->type, 4096, o, {Mat{wo, 0, 2048, "y", 0}}, {}, &epi);
    }
  }

  // ---- feed-forward ------------------------------------------------------------------------------------------------------------------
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

  void ffn(const std::string& L, const std::string& unit, int il, const std::string& R, const Hc& h) {
    const std::string wrt = weight(il, "ffn_gate_inp.weight"), wsg = weight(il, "ffn_gate_inp_shexp.weight"), wsgate = weight(il, "ffn_gate_shexp.weight"),
                      wsup = weight(il, "ffn_up_shexp.weight"), wsdown = weight(il, "ffn_down_shexp.weight"), wge = weight(il, "ffn_gate_exps.weight"),
                      wue = weight(il, "ffn_up_exps.weight"), wde = weight(il, "ffn_down_exps.weight");
    const DevTensor& tg = tensor(il, "ffn_gate_exps.weight");
    const DevTensor& tu = tensor(il, "ffn_up_exps.weight");
    const DevTensor& td = tensor(il, "ffn_down_exps.weight");
    if (tg.src->type != tu.src->type) fail("layer %d: gate and up experts have different types", il);
    ws("moe.logits", 256 * 4 * W);
    ws("moe.sg", W == 1 ? 16 : 1024 * W);       // the gate logit of column c is at c * 1024 BYTES: the router stage writes it with the column stride of the logits
    ws("sh.g", 512 * 4 * W);
    ws("sh.u", 512 * 4 * W);
    ws("moe.ids", 8 * 4 * W);
    if (W > 1) ws("moe.plan", 2048);   // the window plan: 8 W entries of 16 bytes (glsl/include/moe_plan.glsl, read by moe_gu PLAN and moe_down WIN 3), or: moe_gu publishes the distinct experts of the window and the (column, slot) pairs that chose each, moe_down reads it (up to 8 columns)
    ws("moe.wts", 8 * 4 * W);
    A32 hid = act32("moe.hid", 8 * 512 * W);
    ws("sh.out", 2048 * 4 * W);
    // The FFN is three stages (RUE_FFN_MERGE = 0, the default). Experiments, both bit-identical in output but SLOWER:
    // 1 = stages 2 and 3 are one stage, moe_down waits for moe_gu / moe_shd through counters; 2 = all three are one stage (moe_gu / moe_shd also poll the
    // router's and the shared gate/up's outputs for a sentinel). The synchronisation is in include/moe_sync.glsl.
    static const int merge = envi("RUE_FFN_MERGE", 0);
    // RUE_FFN_GROUPS=1: profile groups named by the expert types of the layer (per-type in-situ times: moe_gu.t<gate/up type>, moe_down.t<down type>)
    static const int typed_groups = envi("RUE_FFN_GROUPS", 0);
    const std::string tsfx_gu = typed_groups ? strf(".t%d", iq_type_id(tg.src->type)) : "", tsfx_dn = typed_groups ? strf(".t%d", iq_type_id(td.src->type)) : "";
    if (merge >= 1 && W != 1) fail("RUE_FFN_MERGE is a single-row experiment");
    if (merge >= 1) {   // the stage BEFORE this FFN (whatever it is) zeroes the counters and writes the sentinels the merged stage polls
      ws("moe.ctr", 64);
      St prev{&plan().stages().back(), static_cast<uint32_t>(plan().stages().size() - 1)};
      PlanDispatch& c0 = add(prev, "moe_ctr", pd("moe_ctr", {{0, merge >= 2 ? 1u : 0u}}), 1, 1, sizeof(PcMoeCtr));
      c0.addr(offsetof(PcMoeCtr, ctr), "moe.ctr").addr(offsetof(PcMoeCtr, logits), "moe.logits").addr(offsetof(PcMoeCtr, sg), "moe.sg")
          .addr(offsetof(PcMoeCtr, g), "sh.g").addr(offsetof(PcMoeCtr, u), "sh.u").wr("moe.ctr");
      if (merge >= 2) c0.wr("moe.logits").wr("moe.sg").wr("sh.g").wr("sh.u");
    }
    // The routing of a window (the top-8 of every column and the list of the distinct experts, glsl/include/moe_plan.glsl). moe_gu computes it in every one of its 128 W workgroups unless
    // a plan is made once per layer: RUE_FFN_PLAN = 3: by the last workgroup of the router product, inside the router stage (beside the shared expert's gate/up product); 1: windows of
    // more than 8 columns, by the kernel moe_plan in a stage of its own; 2: the same for every window; 0: never. The same selection (top8.glsl) and the same arithmetic after it: bit-identical.
    static const int plan_env = envi("RUE_FFN_PLAN", 3);
    const bool plan_router = W > 1 && plan_env == 3 && merge == 0;
    const bool plan_stage = W > 1 && !plan_router && (W > 8 ? plan_env != 0 : plan_env == 2) && merge == 0;
    const bool use_plan = plan_router || plan_stage;
    St merged{nullptr, 0};
    // stage 1: the router (BF16 rows) and the shared expert's gate/up products, independent of each other
    {
      St st = stage(L + (merge >= 2 ? ".ffn" : ".ffn.router"), merge >= 2 ? "ffn" + tsfx_gu + tsfx_dn : "router", unit);
      merged = st;
      if (il < static_cast<int>(ext_.router16.size()) && ext_.router16[il]) {
        // router (256 rows) and the shared-expert gate row (1 row) as one exact BF16 array of 257 rows (GpuCore::build_router16)
        const std::string r16 = ext_buf(strf("w.L%d.router16", il), ext_.router16[il], 257ull * 4096);
        fdense(st, Type::BF16, 2048, h.x, {Mat{r16, 0, 256, "moe.logits", 0}, Mat{r16, 256ull * 4096, 1, "moe.sg", 0}}, 1024);
      } else {
        fdense(st, Type::F32, 2048, h.x, {Mat{wrt, 0, 256, "moe.logits", 0}, Mat{wsg, 0, 1, "moe.sg", 0}}, 1024);
      }
      if (plan_router) {
        PlanDispatch& d = st.s->dispatches.back();   // the router product: its last workgroup makes the plan (mv_f.comp PLAN)
        d.pipe.spec.set(9, 1);
        const uint32_t m5 = offsetof(PcF, m) + 5 * sizeof(PcMat), m6 = offsetof(PcF, m) + 6 * sizeof(PcMat);
        d.addr(m5 + offsetof(PcMat, w), "moe.ids").addr(m5 + offsetof(PcMat, y), "moe.wts").addr(m6 + offsetof(PcMat, w), "moe.plan")
            .addr(m6 + offsetof(PcMat, y), ext_buf("moe.rctr", ext_.ctrl + 4096, 64));
        d.wr("moe.ids").wr("moe.wts").wr("moe.plan");
      }
      dense(st, "shared_gu", Type::Q8_0, 2048, h.xa, {Mat{wsgate, 0, 512, "sh.g", 0}, Mat{wsup, 0, 512, "sh.u", 0}}, Ring{0, 512 * 4});
    }
    if (plan_stage) {
      St st = stage(L + ".ffn.plan", "moe_plan", unit);
      PlanDispatch& d = add(st, "moe_plan", pd("moe_plan", {{0, W > 8 ? 512u : 256u}, {1, W}}), 1, 1, sizeof(PcMoePlan));
      d.addr(offsetof(PcMoePlan, logits), "moe.logits").addr(offsetof(PcMoePlan, ids), "moe.ids").addr(offsetof(PcMoePlan, wts), "moe.wts").addr(offsetof(PcMoePlan, plan), "moe.plan");
      d.rd("moe.logits").wr("moe.ids").wr("moe.wts").wr("moe.plan");
    }
    // stage 2: the routed gate/up (top-8 prologue inside) beside the shared expert's SwiGLU + act32 + down projection (moe_shd)
    {
      St st = merge >= 2 ? merged : stage(L + ".ffn.gate_up", "moe_gu" + tsfx_gu + (merge >= 1 ? tsfx_dn : ""), unit);
      merged = st;
      // the shared expert's hidden vector (SwiGLU x sigmoid(gate), act32 in shared memory) and its Q8_0 down projection: independent of the routed experts.
      // Window plans (W > 1): its prologue quantises 16 * W blocks in every workgroup; dispatched AFTER moe_gu's 8 W * 16 workgroups it would start in the tail of the stage,
      // so it goes FIRST (RUE_FFN_SHDFIRST=0: after), with BATCH blocks' inputs loaded before the first is quantised (RUE_FFN_SHDBATCH)
      static const int shd_first_env = envi("RUE_FFN_SHDFIRST", 1);
      const bool shd_first = W > 1 && shd_first_env != 0;
      static const uint32_t shd_wg = static_cast<uint32_t>(envi("RUE_FFN_SHDWG", 512));
      static const uint32_t shd_batch = static_cast<uint32_t>(envi("RUE_FFN_SHDBATCH", 4));
      static const uint32_t shd_nop = static_cast<uint32_t>(envi("RUE_FFN_NOPSHD", 0));   // timing experiment: the kernel returns at once
      auto add_shd = [&]() {
        const uint32_t swg = W > 1 ? shd_wg : 128u;   // workgroup size: every workgroup quantises all 16 * W blocks, so fewer, larger workgroups do less redundant work
        PlanDispatch& e = add(st, "moe_shd", pd("moe_shd", {{0, swg}, {1, W}, {2, 0}, {3, static_cast<uint32_t>(merge)}, {4, W == 1 ? 1u : 256u}, {5, shd_nop}, {6, W > 1 ? shd_batch : 1u}}), 2048 / (swg / 8), 1, sizeof(PcMoeShd));
        e.addr(offsetof(PcMoeShd, g), "sh.g").addr(offsetof(PcMoeShd, u), "sh.u").addr(offsetof(PcMoeShd, sg), "moe.sg").addr(offsetof(PcMoeShd, w), wsdown)
            .addr(offsetof(PcMoeShd, y), "sh.out").addr(offsetof(PcMoeShd, dbg), "moe.ids");   // dbg off (DBG = 0): any valid address
        e.rd(wsdown).wr("sh.out");
        if (merge >= 1) e.addr(offsetof(PcMoeShd, ctr), "moe.ctr").rd("moe.ctr");
        if (merge < 2) e.rd("sh.g").rd("sh.u").rd("moe.sg");
      };
      if (shd_first) add_shd();
      const int t = iq_type_id(tg.src->type);
      const bool m1 = t == 6;
      // IQ1_M (one layer): the grid in shared memory from the second column on; as a constant table the multi-column loops copy it to scratch (measured: +9 ms per added column)
      static const int gu_sign8 = envi("RUE_GU_SIGN8", 1);
      const bool gu_s8 = W > 1 && gu_sign8 != 0 && (t == 0 || t == 2 || t == 3 || t == 4 || t == 5) && envi("RUE_GU_DEC1", 1) != 0;
      const std::string shader = strf("moe_gu_t%d_tbl%d", t, m1 ? (W > 1 ? 1 : 0) : gu_s8 ? 6 : 4);
      // one wave per column: 128 threads up to 4 columns, 256 up to 8, 512 beyond (the kernel returns at once when WG / 32 < COLS)
      const uint32_t gu_wg = W > 8 ? 512u : (m1 || W > 4 || (W > 1 && env_long("RUE_GU_WG", 0) == 256)) ? 256u : 128u;
      // window kernels (W > 1; each switch is bit-exact by construction, the switches exist for A/B timing): decode a tile once and dot it with every column that chose the expert (DEC1),
      // the act32 of all columns staged in shared memory (ACTL)
      static const uint32_t gu_dec1 = static_cast<uint32_t>(envi("RUE_GU_DEC1", 1)), gu_actl = static_cast<uint32_t>(envi("RUE_GU_ACTL", 0)), gu_late = static_cast<uint32_t>(envi("RUE_GU_LATE", 1));
      const bool wdec = W > 1 && !m1 && gu_dec1 != 0;
      // RUE_MOE_PRO 1: the plain token's routed-expert kernels request the codebook words first and store them to shared memory behind the first weight loads (one memory round trip fewer
      // before the first weight request; the same numbers). 1 is the default, 0 = copy the codebook first.
      static const int moe_pro = envi("RUE_MOE_PRO", 1);
      const bool gu_pro = moe_pro != 0 && W == 1 && !m1 && gu_wg == 128;
      PlanDispatch& d = add(st, "moe_gu", pd(shader.c_str(), {{0, gu_wg}, {1, W}, {2, 0}, {3, m1 ? 0u : 1u}, {4, W > 1 && !m1 ? gu_actl : 0u}, {5, static_cast<uint32_t>(merge)}, {6, wdec ? 1u : 0u}, {7, W > 1 ? gu_late : 0u}, {8, gu_pro ? 1u : 0u}, {9, use_plan ? 1u : 0u}}), 16, 8 * W, sizeof(PcMoeGu));
      PcMoeGu pc{};
      pc.stride = static_cast<uint32_t>(tg.alloc.size / 256);
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcMoeGu, gate), wge).addr(offsetof(PcMoeGu, up), wue).addr(offsetof(PcMoeGu, xq), h.xa.q).addr(offsetof(PcMoeGu, xd), h.xa.d)
          .addr(offsetof(PcMoeGu, xs), h.xa.s).addr(offsetof(PcMoeGu, logits), "moe.logits").addr(offsetof(PcMoeGu, ids), "moe.ids").addr(offsetof(PcMoeGu, wts), "moe.wts")
          .addr(offsetof(PcMoeGu, hq), hid.q).addr(offsetof(PcMoeGu, hd), hid.d).addr(offsetof(PcMoeGu, hs), hid.s)
          .addr(offsetof(PcMoeGu, dbg_i), "moe.ids").addr(offsetof(PcMoeGu, dbg_f), "moe.ids");   // debug outputs off (DBG = 0): any valid address
      d.rd(wge).rd(wue).rd(h.xa.q).rd(h.xa.d).rd(h.xa.s).wr(hid.q).wr(hid.d).wr(hid.s);
      if (!use_plan) d.wr("moe.ids").wr("moe.wts");
      if (merge >= 1) d.addr(offsetof(PcMoeGu, ctr), "moe.ctr").rd("moe.ctr");
      if (W > 1) {
        d.addr(offsetof(PcMoeGu, ctr), "moe.plan");
        if (use_plan) d.rd("moe.plan");
        else d.wr("moe.plan");
      }
      if (merge < 2) d.rd("moe.logits");   // merge 2: written by the router of this stage, polled for the sentinel
      if (!shd_first) add_shd();
    }
    // stage 3: the routed down projection + the shared expert's output + the residual write (R += (y + sh.out) * w), all in the epilogue. SPS 2: a workgroup of
    // 4 waves takes one row pair and every wave two of the 8 slots (glsl/moe_down.comp: the loads of a wave come back in order, so with all 8 slots in one wave
    // every wave waits for its slowest tile and the decode of all waves bunches up at the end of the stage; measured -1.85 us per layer)
    {
      St st = merge >= 1 ? merged : stage(L + ".ffn.down", "moe_down" + tsfx_dn, unit);   // merge: the SAME stage as moe_gu / moe_shd
      const int t = iq_type_id(td.src->type);
      const std::string shader = strf("moe_down_t%d_tbl1", t);
      static const int moe_pro = envi("RUE_MOE_PRO", 1);   // see the routed gate/up stage
      const uint32_t sps = static_cast<uint32_t>(envi("RUE_FFN_DNSPS", 2));   // slots per wave of moe_down (8 = one wave takes all 8 slots of its row pair)
      // window form (W > 1): every distinct expert of the window decoded once per row pair, the (column, slot) terms summed in slot order afterwards (glsl/moe_down.comp WIN)
      static const uint32_t dn_win = static_cast<uint32_t>(envi("RUE_FFN_WIN", 3)), dn_winwg = static_cast<uint32_t>(envi("RUE_FFN_WINWG", dn_win == 3 ? 128 : 256)), dn_g = static_cast<uint32_t>(envi("RUE_FFN_WING", 4));
      const uint32_t dn_w = dn_win == 3 && (!use_plan || W < 3) ? 0u : dn_win != 3 && use_plan ? 0u : dn_win;   // 3 reads the plan of moe_plan.glsl, 1 and 2 the list moe_gu writes when it routes by itself
      const bool wwin = W > 1 && td.src->type != Type::IQ1_M && dn_w != 0 && (W <= 8 || dn_w == 3);
      const uint32_t dn_rpg = wwin && dn_w == 3 ? static_cast<uint32_t>(std::max(1L, env_long("RUE_FFN_WINRP", 1))) : 1u;   // WIN 3: row pairs per workgroup
      // columns per barrier phase of the slot-split form (kernel spec CB): a window of more than 8 columns runs 4 columns between two barriers and shares their epilogues over the waves
      // (RUE_FFN_DNCB: 0 = the one-column-at-a-time form, n = n columns; the default is 4 for W > 8 and the old form up to 8 columns)
      const int dn_cb_env = envi("RUE_FFN_DNCB", -1);
      const uint32_t dn_cb = (merge >= 1 || sps >= 8 || wwin || W == 1) ? 1u : (dn_cb_env >= 0 ? std::max(1u, static_cast<uint32_t>(dn_cb_env)) : (W > 8 ? 4u : 1u));
      const uint32_t wg = wwin ? dn_winwg : sps < 8 ? 32 * 8 / sps : 64;
      PlanDispatch& d = add(st, "moe_down", pd(shader.c_str(), {{0, wg}, {1, W}, {2, 0}, {3, 1}, {4, 1}, {5, merge >= 1 ? 1u : 0u}, {7, sps}, {8, wwin ? dn_w : 0u}, {9, dn_g}, {10, (moe_pro != 0 && W == 1 && !wwin && sps < 8 && wg == 128) ? 1u : 0u}, {12, dn_cb}, {13, dn_rpg}}), wwin || sps < 8 ? 1024u / dn_rpg : 1024 / (wg / 32), 1, sizeof(PcMoeDown));
      PcMoeDown pc{};
      pc.stride = static_cast<uint32_t>(td.alloc.size / 256);
      pc.lo_stride = 260;
      pc.gu_n = 16 * 8;           // workgroups of moe_gu and of moe_shd (COLS 1) that signal (SYNC only)
      pc.shd_n = 2048 / (128 / 8);
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcMoeDown, down), wde).addr(offsetof(PcMoeDown, ids), "moe.ids").addr(offsetof(PcMoeDown, wts), "moe.wts").addr(offsetof(PcMoeDown, hq), hid.q)
          .addr(offsetof(PcMoeDown, hd), hid.d).addr(offsetof(PcMoeDown, hs), hid.s).addr(offsetof(PcMoeDown, y), "sh.out").addr(offsetof(PcMoeDown, sh), "sh.out")
          .addr(offsetof(PcMoeDown, dbg_i), "moe.ids").addr(offsetof(PcMoeDown, rin), R).addr(offsetof(PcMoeDown, rout), R).addr(offsetof(PcMoeDown, lo), h.lo);
      d.rd(wde).rd(h.lo).rd(R).wr(R);
      if (merge >= 1) d.addr(offsetof(PcMoeDown, ctr), "moe.ctr").rd("moe.ctr");
      if (W > 1) d.addr(offsetof(PcMoeDown, ctr), "moe.plan").rd("moe.plan");
      if (merge < 1) d.rd("moe.ids").rd("moe.wts").rd(hid.q).rd(hid.d).rd(hid.s).rd("sh.out");   // merged: produced by this stage, synchronised by the counters
    }
  }

  // the fused two-stage head (greedy and Gumbel-max sampling, K = 1): TWO stages.
  //   head.pre  head_pre FUSE = 1: preselector on the 2 high bits of every quant (packed-key selection, the sampling noise of the step buffer's record),
  //             exact rescoring of the 32 candidates of every workgroup of 1,024 rows, and, in the LAST workgroup to finish, the guard (L*, ||x'||, which
  //             workgroups could hide a better row, the compacted list of those); with nothing unsafe the result is written there
  //   head.fb   head_fb: the exact rows of the unsafe workgroups (8 blocks of 128 rows each) and the final merge by the last block; returns at once when
  //             nothing is unsafe (the stage remains: no indirect dispatch)
  void two_stage_head(const A32& xa, uint32_t nwg) {
    // candidates per workgroup (NC) and per wave (NCW): the exact rescoring reads NC rows of 1,680 bytes per workgroup and column (a window of 8 columns: 104 MB at NC = 32), the bound
    // of the guard gets weaker with fewer candidates (more fallbacks: unsafe workgroups per column 0.43 / 0.86 / 1.6 at NC 32 / 16 / 8); the token is exact for every
    // NC <= 8 NCW (RUE_HEAD_NC / RUE_HEAD_NCW: experiments)
    const uint32_t NC = static_cast<uint32_t>(env_long("RUE_HEAD_NC", 16)), NCW = static_cast<uint32_t>(env_long("RUE_HEAD_NCW", 8)), SUBS = 8;
    if (NC < 1 || NC > 32 || NCW < 1 || NCW > 16 || NC > 8 * NCW) fail("head: invalid candidate counts NC %u NCW %u", NC, NCW);
    ws("hd.wgtop", uint64_t(nwg) * 8 * W);
    ws("hd.tau", uint64_t(nwg) * 4 * W);
    ws("hd.uflag", uint64_t(nwg) * 4 * W);
    ws("hd.pairs", uint64_t(nwg) * 4 * W);
    ws("hd.cnt", 16 * W);
    ws("hd.subtop", uint64_t(nwg) * SUBS * 8 * W);
    ext_buf("head.kappa", head_.kappa, uint64_t(nwg) * 4);
    ext_buf("hd.ctrl", ext_.ctrl, 64);
    // head_fb counts on one word per column. Up to 8 columns they are the second half of hd.ctrl; a wider window has its own block of 16 words (the words behind hd.ctrl belong to gdn.ctrl)
    if (W > 8) ext_buf("hd.fbctr", ext_.ctrl + 4032, 64);
    ext_buf("res.result", ext_.result, 48 * 4 * W);
    ext_buf("step", ext_.step, 0);
    {
      // head_pre takes at most 8 columns (the activation slices of the columns live in shared memory and the reduction groups pad to 8): a window of more columns runs it as one dispatch
      // per group of 8 columns, side by side in the stage. Every column keeps its own slices of every buffer (the column strides are fixed), the last workgroup of each dispatch
      // counts on its own word of the control block, and the kernel code is the one of the 8-column window: the words of a column do not depend on the group.
      St st = stage("head.pre", "head_pre", "head");
      const uint32_t groups = (W + 7) / 8;   // the columns are spread evenly over the dispatches (they run side by side: 9 columns = 5 + 4)
      if (groups > 2) fail("head: windows of more than 16 columns need more counter words in the control block");
      for (uint32_t gi = 0, c0 = 0; gi < groups; ++gi) {
        const uint32_t n = W / groups + (gi < W % groups ? 1 : 0);
        PlanDispatch& d = add(st, "head_pre", pd("head_pre", {{1, n}, {2, NC}, {3, 2}, {5, 4}, {6, 1}, {7, NCW}, {11, 1}, {12, static_cast<uint32_t>(env_long("RUE_HEAD_RED", 1))}}), nwg, 1, sizeof(PcHeadPre));
        PcHeadPre pc{};
        pc.rows = head_.rows;
        pc.nwg = nwg;
        pc.samp_stride = step::kRowStride;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcHeadPre, pre), "head.pre").addr(offsetof(PcHeadPre, b3), "hd.dummy").addr(offsetof(PcHeadPre, xq), xa.q, uint64_t(c0) * 2048)
            .addr(offsetof(PcHeadPre, xd), xa.d, uint64_t(c0) * 256).addr(offsetof(PcHeadPre, xs), xa.s, uint64_t(c0) * 512)
            .addr(offsetof(PcHeadPre, cand_id), "hd.wgtop", uint64_t(c0) * nwg * 8).addr(offsetof(PcHeadPre, cand_sc), "hd.tau", uint64_t(c0) * nwg * 4)
            .addr(offsetof(PcHeadPre, low), "head.low").addr(offsetof(PcHeadPre, kappa), "head.kappa").addr(offsetof(PcHeadPre, uflag), "hd.uflag", uint64_t(c0) * nwg * 4)
            .addr(offsetof(PcHeadPre, pairs), "hd.pairs", uint64_t(c0) * nwg * 4).addr(offsetof(PcHeadPre, cnt), "hd.cnt", uint64_t(c0) * 4)
            .addr(offsetof(PcHeadPre, ctrl), "hd.ctrl", uint64_t(gi) * 16).addr(offsetof(PcHeadPre, result), "res.result", uint64_t(c0) * 192)
            .addr(offsetof(PcHeadPre, samp), "step", step::kSamp + uint64_t(c0) * step::kRowStride);
        d.rd("head.pre").rd("head.low").rd("head.kappa").rd(xa.q).rd(xa.d).rd(xa.s).rd("step");
        if (gi == 0) d.wr("hd.wgtop").wr("hd.tau").wr("hd.uflag").wr("hd.pairs").wr("hd.cnt");   // (one writer per buffer and stage for the validator; the groups write disjoint slices)
        c0 += n;
      }
    }
    {
      const uint32_t fb_gp = static_cast<uint32_t>(env_long("RUE_FB_GP", 16));   // unsafe workgroups of a column in flight (the rest are walked by the same workgroups)
      St st = stage("head.fb", "head_fb", "head");
      PlanDispatch& d = add(st, "head_fb", pd("head_fb", {{1, 1}, {5, 4}, {9, SUBS}, {13, fb_gp}}), std::min(nwg, fb_gp) * SUBS, W, sizeof(PcHeadFb));
      PcHeadFb pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadFb, pre), "head.pre").addr(offsetof(PcHeadFb, low), "head.low").addr(offsetof(PcHeadFb, xq), xa.q).addr(offsetof(PcHeadFb, xd), xa.d)
          .addr(offsetof(PcHeadFb, xs), xa.s).addr(offsetof(PcHeadFb, wgtop), "hd.wgtop").addr(offsetof(PcHeadFb, pairs), "hd.pairs").addr(offsetof(PcHeadFb, cnt), "hd.cnt")
          .addr(offsetof(PcHeadFb, subtop), "hd.subtop").addr(offsetof(PcHeadFb, done), W > 8 ? "hd.fbctr" : "hd.ctrl", W > 8 ? 0 : 32).addr(offsetof(PcHeadFb, result), "res.result")
          .addr(offsetof(PcHeadFb, samp), "step", step::kSamp);
      d.rd("head.pre").rd("head.low").rd(xa.q).rd(xa.d).rd(xa.s).rd("hd.wgtop").rd("hd.pairs").rd("hd.cnt").rd("step").wr("hd.subtop");
    }
  }

  // the unfused two-stage head with 20-entry lists (truncated sampling: top-k <= 20, top-p inside the k kept entries; exact logits, K = 20): head_pre (FUSE 0),
  // head_rescore, head_guard (k_guard 20), head_plan, head_exact MODE 1 (the fallback pairs), head_final (merge + the Gumbel rule of the step buffer's record)
  void two_stage_head_k20(const A32& xa, uint32_t nwg) {
    const uint32_t NC = 32;
    ws("hd.cand_id", uint64_t(nwg) * NC * 4);
    ws("hd.cand_sc", uint64_t(nwg) * NC * 4);
    ws("hd.uflag", uint64_t(nwg) * 4);
    ws("hd.ucount", 16);
    ws("hd.lstar", 16);
    ws("hd.pairs", uint64_t(nwg) * 4);
    ws("hd.pair_of", uint64_t(nwg) * 4);
    ws("hd.cnt", 16);
    ws("hd.args", 16);
    ws("hd.full_id", uint64_t(nwg) * 20 * 4);
    ws("hd.full_val", uint64_t(nwg) * 20 * 4);
    ext_buf("head.kappa", head_.kappa, uint64_t(nwg) * 4);
    ext_buf("step", ext_.step, 0);
    {
      St st = stage("head.pre", "head_pre", "head");
      PlanDispatch& d = add(st, "head_pre", pd("head_pre", {{1, 1}, {2, NC}, {3, 2}, {5, 4}, {6, 0}}), nwg, 1, sizeof(PcHeadPre));
      PcHeadPre pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadPre, pre), "head.pre").addr(offsetof(PcHeadPre, b3), "hd.dummy").addr(offsetof(PcHeadPre, xq), xa.q).addr(offsetof(PcHeadPre, xd), xa.d)
          .addr(offsetof(PcHeadPre, xs), xa.s).addr(offsetof(PcHeadPre, cand_id), "hd.cand_id").addr(offsetof(PcHeadPre, cand_sc), "hd.cand_sc");
      d.rd("head.pre").rd(xa.q).rd(xa.d).rd(xa.s).wr("hd.cand_id").wr("hd.cand_sc");
    }
    {
      St st = stage("head.rescore", "head_rescore", "head");
      PlanDispatch& d = add(st, "head_rescore", pd("head_rescore", {{1, 1}, {2, NC}, {3, 20}}), nwg, 1, sizeof(PcHeadRescore));
      PcHeadRescore pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadRescore, pre), "head.pre").addr(offsetof(PcHeadRescore, low), "head.low").addr(offsetof(PcHeadRescore, xq), xa.q)
          .addr(offsetof(PcHeadRescore, xd), xa.d).addr(offsetof(PcHeadRescore, xs), xa.s).addr(offsetof(PcHeadRescore, cand_id), "hd.cand_id")
          .addr(offsetof(PcHeadRescore, lst_id), "hd.lst_id").addr(offsetof(PcHeadRescore, lst_val), "hd.lst_val");
      d.rd("head.pre").rd("head.low").rd(xa.q).rd(xa.d).rd(xa.s).rd("hd.cand_id").wr("hd.lst_id").wr("hd.lst_val");
    }
    {
      St st = stage("head.guard", "head_guard", "head");
      PlanDispatch& d = add(st, "head_guard", pd("head_guard", {{1, NC}}), 1, 1, sizeof(PcHeadGuard));
      PcHeadGuard pc{};
      pc.nwg = nwg;
      pc.k_guard = 20;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadGuard, lst_id), "hd.lst_id").addr(offsetof(PcHeadGuard, lst_val), "hd.lst_val").addr(offsetof(PcHeadGuard, cand_sc), "hd.cand_sc")
          .addr(offsetof(PcHeadGuard, xq), xa.q).addr(offsetof(PcHeadGuard, xd), xa.d).addr(offsetof(PcHeadGuard, kappa), "head.kappa")
          .addr(offsetof(PcHeadGuard, uflag), "hd.uflag").addr(offsetof(PcHeadGuard, ucount), "hd.ucount").addr(offsetof(PcHeadGuard, lstar), "hd.lstar");
      d.rd("hd.lst_id").rd("hd.lst_val").rd("hd.cand_sc").rd(xa.q).rd(xa.d).wr("hd.uflag").wr("hd.ucount").wr("hd.lstar");
    }
    {
      St st = stage("head.plan", "head_plan", "head");
      PlanDispatch& d = add(st, "head_plan", pd("head_plan", {}), 1, 1, sizeof(PcHeadPlan));
      PcHeadPlan pc{};
      pc.nwg = nwg;
      pc.ncols = 1;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadPlan, uflag), "hd.uflag").addr(offsetof(PcHeadPlan, pairs), "hd.pairs").addr(offsetof(PcHeadPlan, pair_of), "hd.pair_of")
          .addr(offsetof(PcHeadPlan, cnt), "hd.cnt").addr(offsetof(PcHeadPlan, args), "hd.args");
      d.rd("hd.uflag").wr("hd.pairs").wr("hd.pair_of").wr("hd.cnt").wr("hd.args");
    }
    {
      St st = stage("head.fallback", "head_exact", "head");
      PlanDispatch& d = add(st, "head_exact", pd("head_exact", {{1, 1}, {2, 20}, {3, 1}, {4, 0}, {5, 4}}), nwg, 1, sizeof(PcHeadExact));
      PcHeadExact pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadExact, pre), "head.pre").addr(offsetof(PcHeadExact, low), "head.low").addr(offsetof(PcHeadExact, xq), xa.q).addr(offsetof(PcHeadExact, xd), xa.d)
          .addr(offsetof(PcHeadExact, xs), xa.s).addr(offsetof(PcHeadExact, logits), "hd.dummy").addr(offsetof(PcHeadExact, lst_id), "hd.full_id")
          .addr(offsetof(PcHeadExact, lst_val), "hd.full_val").addr(offsetof(PcHeadExact, pairs), "hd.pairs").addr(offsetof(PcHeadExact, cnt), "hd.cnt");
      d.rd("head.pre").rd("head.low").rd(xa.q).rd(xa.d).rd(xa.s).rd("hd.pairs").rd("hd.cnt").wr("hd.full_id").wr("hd.full_val");
    }
    {
      ext_buf("res.result", ext_.result, 48 * 4);
      ext_buf("res.params", ext_.params, 16 * 4);
      St st = stage("head.final", "head_final", "head");
      PlanDispatch& d = add(st, "head_final", pd("head_final", {}), 1, 1, sizeof(PcHeadFinal));
      PcHeadFinal pc{};
      pc.nwg = nwg;
      pc.kmerge = 20;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadFinal, lst_id), "hd.lst_id").addr(offsetof(PcHeadFinal, lst_val), "hd.lst_val").addr(offsetof(PcHeadFinal, full_id), "hd.full_id")
          .addr(offsetof(PcHeadFinal, full_val), "hd.full_val").addr(offsetof(PcHeadFinal, pair_of), "hd.pair_of").addr(offsetof(PcHeadFinal, ucount), "hd.ucount")
          .addr(offsetof(PcHeadFinal, counts), "st.penalty").addr(offsetof(PcHeadFinal, params), "res.params").addr(offsetof(PcHeadFinal, result), "res.result")
          .addr(offsetof(PcHeadFinal, samp), "step", step::kSamp);
      d.rd("hd.lst_id").rd("hd.lst_val").rd("hd.full_id").rd("hd.full_val").rd("hd.pair_of").rd("hd.ucount").rd("step");
    }
  }

  // the K-list head: THREE stages, exact for top-k <= 32 (Kp = k + the distinct drafts of the window <= 32), penalties, top-p of the kept entries, keyed draw.
  //   head.pre   head_pre_k (head_pre KM_BUILD): preselector on the penalised approximate scores (stored: hd.sq), exact rescoring + penalties of the 16 candidates of every
  //              workgroup, their sorted lists (hd.wl), and in the last workgroup the threshold Lk of every column and the unsafe workgroups (pairs)
  //   head.kfb   head_kfb: for every unsafe pair the rows whose approximate score can still reach Lk (a few), exact + penalised, sorted lists (hd.rl); returns at once with no pairs
  //   head.ksel  head_ksel: merge of the lists (+ the drafted tokens' exact values), the rule (top-k, nucleus, keyed Gumbel draw), the result record of the column
  void two_stage_head_ktop(const A32& xa, uint32_t nwg) {
    const uint32_t NC = static_cast<uint32_t>(env_long("RUE_KHEAD_NC", 16)), NCW = static_cast<uint32_t>(env_long("RUE_KHEAD_NCW", 8)), KL = 32;
    if (NC < 1 || NC > 32 || NCW < 1 || NCW > 16 || NC > 8 * NCW) fail("khead: invalid candidate counts NC %u NCW %u", NC, NCW);
    ws("hd.wgtop", uint64_t(nwg) * 8 * W);
    ws("hd.tau", uint64_t(nwg) * 4 * W);
    ws("hd.uflag", uint64_t(nwg) * 4 * W);
    ws("hd.pairs", uint64_t(nwg) * 4 * W);
    ws("hd.cnt", 16 * W);
    ws("hd.sq", uint64_t(nwg) * 1024 * 4 * W);
    ws("hd.wl", uint64_t(nwg) * NC * 8 * W);
    ws("hd.rl", uint64_t(nwg) * KL * 8 * W);
    ws("hd.kthr", 16 * W);
    ext_buf("head.kappa", head_.kappa, uint64_t(nwg) * 4);
    ext_buf("hd.ctrl", ext_.ctrl, 64);
    ext_buf("hd.rowc", ext_.ctrl + 3968, 64);
    ext_buf("hd.counts", ext_.counts, uint64_t(head_.rows) * 4);
    ext_buf("res.result", ext_.result, 48 * 4 * W);
    ext_buf("step", ext_.step, 0);
    {
      St st = stage("head.pre", "head_pre", "head");
      const uint32_t groups = (W + 7) / 8;   // as in two_stage_head
      if (groups > 2) fail("khead: windows of more than 16 columns need more counter words in the control block");
      for (uint32_t gi = 0, c0 = 0; gi < groups; ++gi) {
        const uint32_t n = W / groups + (gi < W % groups ? 1 : 0);
        PlanDispatch& d = add(st, "head_pre", pd("head_pre_k", {{1, n}, {2, NC}, {3, 2}, {5, 4}, {6, 1}, {7, NCW}, {11, 1}, {12, static_cast<uint32_t>(env_long("RUE_HEAD_RED", 1))}}), nwg, 1, sizeof(PcHeadPreK));
        PcHeadPreK pc{};
        pc.rows = head_.rows;
        pc.nwg = nwg;
        pc.samp_stride = step::kRowStride;
        std::memcpy(d.push.data(), &pc, sizeof pc);
        d.addr(offsetof(PcHeadPreK, pre), "head.pre").addr(offsetof(PcHeadPreK, b3), "hd.dummy").addr(offsetof(PcHeadPreK, xq), xa.q, uint64_t(c0) * 2048)
            .addr(offsetof(PcHeadPreK, xd), xa.d, uint64_t(c0) * 256).addr(offsetof(PcHeadPreK, xs), xa.s, uint64_t(c0) * 512)
            .addr(offsetof(PcHeadPreK, cand_id), "hd.wgtop", uint64_t(c0) * nwg * 8).addr(offsetof(PcHeadPreK, cand_sc), "hd.tau", uint64_t(c0) * nwg * 4)
            .addr(offsetof(PcHeadPreK, low), "head.low").addr(offsetof(PcHeadPreK, kappa), "head.kappa").addr(offsetof(PcHeadPreK, uflag), "hd.uflag", uint64_t(c0) * nwg * 4)
            .addr(offsetof(PcHeadPreK, pairs), "hd.pairs", uint64_t(c0) * nwg * 4).addr(offsetof(PcHeadPreK, cnt), "hd.cnt", uint64_t(c0) * 4)
            .addr(offsetof(PcHeadPreK, ctrl), "hd.ctrl", uint64_t(gi) * 16).addr(offsetof(PcHeadPreK, result), "res.result", uint64_t(c0) * 192)
            .addr(offsetof(PcHeadPreK, samp), "step", step::kSamp + uint64_t(c0) * step::kRowStride).addr(offsetof(PcHeadPreK, counts), "hd.counts")
            .addr(offsetof(PcHeadPreK, sq), "hd.sq", uint64_t(c0) * nwg * 1024 * 4).addr(offsetof(PcHeadPreK, wl), "hd.wl", uint64_t(c0) * nwg * NC * 8)
            .addr(offsetof(PcHeadPreK, kthr), "hd.kthr", uint64_t(c0) * 16);
        d.rd("head.pre").rd("head.low").rd("head.kappa").rd(xa.q).rd(xa.d).rd(xa.s).rd("step").rd("hd.counts");
        if (gi == 0) d.wr("hd.wgtop").wr("hd.tau").wr("hd.uflag").wr("hd.pairs").wr("hd.cnt").wr("hd.sq").wr("hd.wl").wr("hd.kthr");
        c0 += n;
      }
    }
    {
      const uint32_t gp = static_cast<uint32_t>(env_long("RUE_KFB_GP", 128));   // unsafe workgroups of a column in flight (the rest are walked by the same workgroups)
      St st = stage("head.kfb", "head_fb", "head");
      PlanDispatch& d = add(st, "head_kfb", pd("head_kfb", {{1, 1}, {5, static_cast<uint32_t>(env_long("RUE_KFB_RPW", 4))}, {13, gp}, {15, KL}}), std::min(nwg, gp), W, sizeof(PcHeadKfb));
      PcHeadKfb pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadKfb, pre), "head.pre").addr(offsetof(PcHeadKfb, low), "head.low").addr(offsetof(PcHeadKfb, xq), xa.q).addr(offsetof(PcHeadKfb, xd), xa.d)
          .addr(offsetof(PcHeadKfb, xs), xa.s).addr(offsetof(PcHeadKfb, sq), "hd.sq").addr(offsetof(PcHeadKfb, counts), "hd.counts").addr(offsetof(PcHeadKfb, kappa), "head.kappa")
          .addr(offsetof(PcHeadKfb, pairs), "hd.pairs").addr(offsetof(PcHeadKfb, cnt), "hd.cnt").addr(offsetof(PcHeadKfb, kthr), "hd.kthr").addr(offsetof(PcHeadKfb, tau), "hd.tau")
          .addr(offsetof(PcHeadKfb, rl), "hd.rl").addr(offsetof(PcHeadKfb, samp), "step", step::kSamp).addr(offsetof(PcHeadKfb, rowcnt), "hd.rowc");
      d.rd("head.pre").rd("head.low").rd("head.kappa").rd(xa.q).rd(xa.d).rd(xa.s).rd("hd.sq").rd("hd.counts").rd("hd.pairs").rd("hd.cnt").rd("hd.kthr").rd("hd.tau").rd("step").wr("hd.rl");
    }
    {
      St st = stage("head.ksel", "head_fb", "head");
      PlanDispatch& d = add(st, "head_ksel", pd("head_ksel", {{1, 1}, {2, NC}, {15, KL}, {16, 1024}, {17, static_cast<uint32_t>(env_long("RUE_KHEAD_FORCE", 0))}}), W, 1, sizeof(PcHeadKsel));
      PcHeadKsel pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadKsel, pre), "head.pre").addr(offsetof(PcHeadKsel, low), "head.low").addr(offsetof(PcHeadKsel, xq), xa.q).addr(offsetof(PcHeadKsel, xd), xa.d)
          .addr(offsetof(PcHeadKsel, xs), xa.s).addr(offsetof(PcHeadKsel, counts), "hd.counts").addr(offsetof(PcHeadKsel, wl), "hd.wl").addr(offsetof(PcHeadKsel, rl), "hd.rl")
          .addr(offsetof(PcHeadKsel, kthr), "hd.kthr").addr(offsetof(PcHeadKsel, cnt), "hd.cnt").addr(offsetof(PcHeadKsel, result), "res.result")
          .addr(offsetof(PcHeadKsel, samp), "step", step::kSamp).addr(offsetof(PcHeadKsel, rowcnt), "hd.rowc");
      d.rd("head.pre").rd("head.low").rd(xa.q).rd(xa.d).rd(xa.s).rd("hd.counts").rd("hd.wl").rd("hd.rl").rd("hd.kthr").rd("hd.cnt").rd("step");
    }
  }

  // the exact slow path (DecodeConfig::slow_head): all 248,320 logits of ONE column of act32 activations, for the token the K-list head could not decide. The three act32
  // addresses are push fields that the engine patches (DecodePlan::addr_refs: xq, xd, xs) before it re-records the command buffer.
  void slow_head_stage() {
    const uint32_t nwg = head_.nwg();
    ws("hd.lst_id", uint64_t(nwg) * 20 * 4);
    ws("hd.lst_val", uint64_t(nwg) * 20 * 4);
    ws("hd.dummy", 64);
    ws("logits", uint64_t(head_.rows) * 4);
    ext_buf("head.pre", head_.pre, uint64_t(head_.rows) * 656);
    ext_buf("head.low", head_.low, uint64_t(head_.rows) * 1024);
    ext_buf("x.q", ext_.step, 2048);
    ext_buf("x.d", ext_.step, 256);
    ext_buf("x.s", ext_.step, 512);
    St st = stage("head.slow", "head", "head");
    PlanDispatch& d = add(st, "head_exact", pd("head_exact", {{1, 1}, {2, 1}, {3, 0}, {4, 1}, {5, 4}, {6, 0}}), nwg, 1, sizeof(PcHeadExact));
    PcHeadExact pc{};
    pc.rows = head_.rows;
    pc.nwg = nwg;
    pc.samp_stride = step::kRowStride;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcHeadExact, pre), "head.pre").addr(offsetof(PcHeadExact, low), "head.low").addr(offsetof(PcHeadExact, xq), "x.q").addr(offsetof(PcHeadExact, xd), "x.d")
        .addr(offsetof(PcHeadExact, xs), "x.s").addr(offsetof(PcHeadExact, logits), "logits").addr(offsetof(PcHeadExact, lst_id), "hd.lst_id")
        .addr(offsetof(PcHeadExact, lst_val), "hd.lst_val").addr(offsetof(PcHeadExact, pairs), "hd.dummy").addr(offsetof(PcHeadExact, cnt), "hd.dummy");
    d.rd("head.pre").rd("head.low").wr("hd.lst_id").wr("hd.lst_val").wr("logits");
    out_->addr_refs.push_back(PosRef{last_stage_, last_disp_, static_cast<uint32_t>(offsetof(PcHeadExact, xq))});
    out_->addr_refs.push_back(PosRef{last_stage_, last_disp_, static_cast<uint32_t>(offsetof(PcHeadExact, xd))});
    out_->addr_refs.push_back(PosRef{last_stage_, last_disp_, static_cast<uint32_t>(offsetof(PcHeadExact, xs))});
  }

  // ---- start and head -------------------------------------------------------------------------------------------------------------
  void start_stage(const std::string& R) {
    St st = stage("start.begin", "step_begin", "start");
    PlanDispatch& d = add(st, "step_begin", pd("step_begin", {{0, 128}, {1, 0}}), 4, W, sizeof(PcStepBegin));
    PcStepBegin pc{};
    pc.emb_stride = step::kRowStride;   // the embedding row of column c is at c * kRowStride of the step buffer slot
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcStepBegin, emb), "step", step::kEmb).addr(offsetof(PcStepBegin, tok), "step", step::kTokenIn).addr(offsetof(PcStepBegin, R), R);
    d.wr(R);
    if (ple_pre() && dm_.find("blk.1.ple_key.weight") != nullptr) {   // the n-gram embedding of every column, decoded once (independent of step_begin: same stage)
      ws("ple.emb", 2048 * 4 * W);
      PlanDispatch& e = add(st, "ple_emb", pd("ple_emb", {{2, cfg_.bf16_round ? 1u : 0u}}), 8, W, sizeof(PcPleEmb));
      PcPleEmb pe{};
      pe.rows_stride = step::kRowStride;
      std::memcpy(e.push.data(), &pe, sizeof pe);
      e.addr(offsetof(PcPleEmb, rows), "step", step::kPleRows).addr(offsetof(PcPleEmb, emb), "ple.emb");
      e.wr("ple.emb");
    }
  }

  void head_stages(const std::string& R) {
    const std::string gam = weight(-1, "output_hc_norm.weight"), wd = weight(-1, "output_hc_down.weight"), wu = weight(-1, "output_hc_up.weight");
    ws("hd.rinv", 16 * W);
    ws("hd.xn", 8192 * 4 * W);
    ws("hd.lo", 256 * 4 * W);
    ws("hd.x", 2048 * 4 * W);
    A32 xa = act32("hd.xa", 2048 * W);
    {
      St st = stage("head.norm", "head_hc", "head");
      PlanDispatch& d = add(st, "hc_norm", pd("hc_norm", {{1, W}, {2, 0}, {3, 1}, {4, cfg_.bf16_round ? 1u : 0u}}), 8, W, sizeof(PcHcNorm));
      d.addr(offsetof(PcHcNorm, R), R).addr(offsetof(PcHcNorm, gamma), gam).addr(offsetof(PcHcNorm, rinv), "hd.rinv").addr(offsetof(PcHcNorm, xq), "hd.xn")
          .addr(offsetof(PcHcNorm, xd), "hd.xn").addr(offsetof(PcHcNorm, xs), "hd.xn").addr(offsetof(PcHcNorm, xn), "hd.xn");
      d.rd(R).rd(gam).wr("hd.rinv").wr("hd.xn");
      if (rfinal_on()) feature_copy(st, R, "feat.rfinal", cfg_.window ? ext_.rfinal : cfg_.rfinal_dst, 33, 0, 4 * 2048, 4 * 2048);   // r_final: the residual streams after the last block, before the head mixer
    }
    {
      St st = stage("head.down", "head_hc", "head");
      PlanDispatch& d = add(st, "hc_head_down", pd("hc_head_down", {{0, 128}, {1, W}}), 256 / 4, 1, sizeof(PcHcHeadDown));
      PcHcHeadDown pc{};
      pc.rows = 256;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcHeadDown, w), wd).addr(offsetof(PcHcHeadDown, xn), "hd.xn").addr(offsetof(PcHcHeadDown, lo), "hd.lo");
      d.rd(wd).rd("hd.xn").wr("hd.lo");
    }
    {
      St st = stage("head.up", "head_hc", "head");
      PlanDispatch& d = add(st, "hc_up", pd("hc_up", {{0, 512}, {1, W}, {2, 1}, {3, cfg_.bf16_round ? 1u : 0u}}), 64, 1, sizeof(PcHcUp));
      PcHcUp pc{};
      pc.lo_stride = 256;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHcUp, w), wu).addr(offsetof(PcHcUp, lo), "hd.lo").addr(offsetof(PcHcUp, R), R).addr(offsetof(PcHcUp, rinv), "hd.rinv")
          .addr(offsetof(PcHcUp, gamma), gam).addr(offsetof(PcHcUp, x), "hd.x").addr(offsetof(PcHcUp, xq), xa.q).addr(offsetof(PcHcUp, xd), xa.d).addr(offsetof(PcHcUp, xs), xa.s);
      d.rd(wu).rd("hd.lo").rd(R).rd("hd.rinv").rd(gam).wr("hd.x").wr(xa.q).wr(xa.d).wr(xa.s);
    }
    if (cfg_.head_kout == 0 && !cfg_.head_logits) return;
    const uint32_t nwg = head_.nwg();
    const uint32_t kout = cfg_.head_kout == 0 ? 1 : cfg_.head_kout;
    ws("hd.lst_id", uint64_t(nwg) * 20 * 4 * W);
    ws("hd.lst_val", uint64_t(nwg) * 20 * 4 * W);
    ws("hd.dummy", 64);
    if (cfg_.head_lse) ws("hd.lse", uint64_t(nwg) * 8 * W);
    if (cfg_.head_logits) ws("logits", uint64_t(head_.rows) * 4 * W);
    ext_buf("head.pre", head_.pre, uint64_t(head_.rows) * 656);
    ext_buf("head.low", head_.low, uint64_t(head_.rows) * 1024);
    if (cfg_.head_ktop) {
      if (!cfg_.two_stage_head || head_.kappa == 0 || cfg_.head_kout != 1 || cfg_.head_logits) fail("the K-list head needs the two-stage head, head_kout 1 and no logits output");
      two_stage_head_ktop(xa, nwg);
      return;
    }
    const bool two = cfg_.two_stage_head && (cfg_.head_kout == 1 || cfg_.head_kout == 20) && !cfg_.head_logits && head_.kappa != 0;
    if ((W > 1 || cfg_.window) && !((two && cfg_.head_kout == 1) || (cfg_.head_logits && cfg_.head_kout == 0) || (!cfg_.head_logits && cfg_.head_kout == 1)))
      fail("window plans take the greedy head (the fused two-stage head, or the full head with K = 1) or the logits-only head (head_logits, K = 0)");
    if (two) {
      if (cfg_.head_kout == 1) two_stage_head(xa, nwg);
      else two_stage_head_k20(xa, nwg);
      return;
    }
    if (!cfg_.head_logits) ext_buf("step", ext_.step, 0);
    {
      St st = stage("head.exact", "head_exact", "head");
      PlanDispatch& d = add(st, "head_exact", pd("head_exact", {{1, W}, {2, kout}, {3, 0}, {4, cfg_.head_logits ? 1u : 0u}, {5, 4}, {6, cfg_.head_lse ? 1u : 0u}}), nwg, 1, sizeof(PcHeadExact));
      PcHeadExact pc{};
      pc.rows = head_.rows;
      pc.nwg = nwg;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadExact, pre), "head.pre").addr(offsetof(PcHeadExact, low), "head.low").addr(offsetof(PcHeadExact, xq), xa.q).addr(offsetof(PcHeadExact, xd), xa.d)
          .addr(offsetof(PcHeadExact, xs), xa.s).addr(offsetof(PcHeadExact, logits), cfg_.head_logits ? "logits" : "hd.dummy").addr(offsetof(PcHeadExact, lst_id), "hd.lst_id")
          .addr(offsetof(PcHeadExact, lst_val), "hd.lst_val").addr(offsetof(PcHeadExact, pairs), "hd.dummy").addr(offsetof(PcHeadExact, cnt), "hd.dummy");
      if (!cfg_.head_logits) d.addr(offsetof(PcHeadExact, samp), "step", step::kSamp).rd("step");   // sampling noise on the ranked values (the logits form stays raw)
      if (cfg_.head_lse) { d.addr(offsetof(PcHeadExact, lse), "hd.lse"); d.wr("hd.lse"); }
      d.rd("head.pre").rd("head.low").rd(xa.q).rd(xa.d).rd(xa.s).wr("hd.lst_id").wr("hd.lst_val");
      if (cfg_.head_logits) d.wr("logits");
    }
    if (cfg_.head_kout != 0) {
      ext_buf("res.result", ext_.result, 48 * 4 * W);
      ext_buf("res.params", ext_.params, 16 * 4 * W);
      St st = stage("head.final", "head_final", "head");
      PlanDispatch& d = add(st, "head_final", pd("head_final", {}), W, 1, sizeof(PcHeadFinal));
      PcHeadFinal pc{};
      pc.nwg = nwg;
      pc.kmerge = kout;
      pc.samp_stride = step::kRowStride;
      std::memcpy(d.push.data(), &pc, sizeof pc);
      d.addr(offsetof(PcHeadFinal, lst_id), "hd.lst_id").addr(offsetof(PcHeadFinal, lst_val), "hd.lst_val").addr(offsetof(PcHeadFinal, counts), "st.penalty")
          .addr(offsetof(PcHeadFinal, params), "res.params").addr(offsetof(PcHeadFinal, result), "res.result");
      if (kout > 1) d.addr(offsetof(PcHeadFinal, samp), "step", step::kSamp).rd("step");
      if (cfg_.head_lse) { d.addr(offsetof(PcHeadFinal, lse), "hd.lse"); d.rd("hd.lse"); }
      d.rd("hd.lst_id").rd("hd.lst_val");
    }
    (void)kout;
  }

  const DeviceModel& dm_;
  const SeqState& seq_;
  HeadArrays head_;
  PlanExternals ext_;
  DecodeConfig cfg_;
  // RUE_HC: "split" (default) = the whole hyper-connection read in one dispatch, the norm inside the down waves (kernels/glsl/hc_read.comp);
  // "fused" = one dispatch with a norm role (bit-identical to the chain); "chain" = the three stages hc_norm, hc_down, hc_up of the first assembly;
  // "act0" = two stages, hc_down with the norm in its prologue + hc_up (the form of experiment M3, kept for measurements)
  const std::string hc_mode_ = env_str("RUE_HC", "split");
  const bool hc_fused_ = hc_mode_ != "chain" && hc_mode_ != "act0";
  const uint32_t W;                 // rows of the pass (DecodeConfig::cols)
  std::unique_ptr<DecodePlan> out_;
  uint32_t last_stage_ = 0, last_disp_ = 0;
  int pending_tap_ = -1;            // window plans: the tap (0..4) whose copy goes into the next mixer stage (x of the attention hyper-connection read)
};

std::unique_ptr<DecodePlan> Builder::build() {
  StepPlan& p = plan();
  if (cfg_.slow_head) {
    slow_head_stage();
    out_->cfg = cfg_;
    auto bad0 = p.validate();
    if (!bad0.empty()) fail("slow head plan is invalid: %s", bad0[0].c_str());
    return std::move(out_);
  }
  // externals: the step buffer slot, the sequence state
  const SmallLayout& sl = seq_.small();
  (void)sl;
  p.declare_external("step", ext_.step, 256 * 1024);
  p.declare_external("st.gdn_state", seq_.gdn_state.address, seq_.gdn_state.size);
  p.declare_external("st.gdn_conv", seq_.gdn_conv.address, seq_.gdn_conv.size);
  p.declare_external("st.ple_conv", seq_.ple_conv.address, seq_.ple_conv.size);
  p.declare_external("st.idx_raw", seq_.idx_raw.address, seq_.idx_raw.size);
  p.declare_external("st.penalty", seq_.penalty.address, seq_.penalty.size);
  p.declare_external("st.pooled", seq_.pooled_keys.address, seq_.pooled_keys.size);
  for (size_t i = 0; i < seq_.kv_k.size(); ++i) {
    p.declare_external(strf("st.kv_k.%zu", i), seq_.kv_k[i].address, seq_.kv_k[i].size);
    p.declare_external(strf("st.kv_v.%zu", i), seq_.kv_v[i].address, seq_.kv_v[i].size);
  }
  if (cfg_.first_block != 0) fail("build_decode_plan: first_block != 0 is not supported yet (blocks start at the embedding)");
  std::string R = ws("R", 4 * 2048 * 4 * W);
  ws("R2", 4 * 2048 * 4 * W);
  start_stage(R);
  int gdn_idx = 0, attn_idx = 0;
  const int last = std::min(cfg_.last_block, 39);
  for (int il = 0; il <= last; ++il) {
    const std::string L = strf("L%d", il);
    const bool is_gdn = dm_.find(strf("blk.%d.ssm_out.weight", il)) != nullptr;
    if (il == 1) {
      ple_mix(L, L, "R", "R2");
      R = "R2";
    }
    Hc ha = hc_read(L, L, il, "attn", R, il == 0);
    if (is_gdn) gdn_layer(L, L, il, gdn_idx++, R, ha);
    else attn_layer(L, L, il, attn_idx++, R, ha);
    Hc hf = hc_read(L, L, il, "ffn", R);
    ffn(L, L, il, R, hf);
  }
  const bool head_carries_rfinal = cfg_.head && cfg_.final_mixer;   // the copy of r_final then sits in the head's first stage (hc_norm of the mixer)
  if (rfinal_on() && last == 39 && !head_carries_rfinal) {   // no head in this plan: the residual after the last block is copied in a stage of its own (same command buffer as block 39)
    St st = stage("L39.rfinal", "rfinal", "L39");
    feature_copy(st, R, "feat.rfinal", cfg_.window ? ext_.rfinal : cfg_.rfinal_dst, 33, 0, 4 * 2048, 4 * 2048);
  }
  if (cfg_.head && cfg_.final_mixer) head_stages(R);
  if (cfg_.window && cfg_.head && cfg_.final_mixer && cfg_.head_kout == 1 && ext_.accept != 0) {
    // the accept walk (docs/DESIGN-windows.md 5.1): one workgroup after the head's last stage
    ext_buf("res.result", ext_.result, 48 * 4 * W);
    ext_buf("win.accept", ext_.accept, uint64_t(2 + 2 * W) * 4);
    St st = stage("win.accept", "win_accept", "head");
    PlanDispatch& d = add(st, "win_accept", pd("win_accept", {{1, W}}), 1, 1, sizeof(PcWinAccept));
    PcWinAccept pc{};
    pc.row_stride = step::kRowStride;
    pc.token_off = step::kTokenIn;
    std::memcpy(d.push.data(), &pc, sizeof pc);
    d.addr(offsetof(PcWinAccept, result), "res.result").addr(offsetof(PcWinAccept, step), "step").addr(offsetof(PcWinAccept, out), "win.accept");
    d.rd("res.result").rd("step").wr("win.accept");
  }
  out_->cfg = cfg_;
  auto bad = p.validate();
  if (!bad.empty()) {
    std::string msg = strf("decode plan is invalid (%zu problems):", bad.size());
    for (size_t i = 0; i < bad.size() && i < 8; ++i) msg += "\n  " + bad[i];
    fail("%s", msg.c_str());
  }
  return std::move(out_);
}

}  // namespace

int DecodePlan::stage_index(const std::string& name) const {
  const auto& st = plan.stages();
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i].name == name) return static_cast<int>(i);
  return -1;
}

std::pair<int, int> DecodePlan::stage_range(const std::string& prefix) const {
  const auto& st = plan.stages();
  int a = -1, b = -1;
  for (size_t i = 0; i < st.size(); ++i)
    if (st[i].name.rfind(prefix, 0) == 0) {
      if (a < 0) a = static_cast<int>(i);
      b = static_cast<int>(i);
    }
  return {a, b};
}

std::unique_ptr<DecodePlan> build_decode_plan(const DeviceModel& dm, const SeqState& seq, const HeadArrays& head, const PlanExternals& ext, const DecodeConfig& cfg) {
  Builder b(dm, seq, head, ext, cfg);
  return b.build();
}

std::unique_ptr<DecodePlan> build_flush_plan(const SeqState& seq, const PlanExternals& ext) {
  auto out = std::make_unique<DecodePlan>();
  StepPlan& p = out->plan;
  p.declare_external("st.gdn_state", seq.gdn_state.address, seq.gdn_state.size);
  p.declare_external("gdn.store0", ext.gdn_store[0], kStoreBytes);
  p.declare_external("gdn.store1", ext.gdn_store[1], kStoreBytes);
  PlanStage& st = p.add_stage("flush.gdn", "gdn_flush", "flush");
  for (uint32_t g = 0; g < dims::n_gdn; ++g) {
    vk::PipelineDesc pdsc;
    pdsc.shader = "gdn_delta";
    pdsc.spec.set(0, 256);
    pdsc.spec.set(1, 1);
    pdsc.spec.set(2, 4);   // 4 workgroups of 8 waves per head (no prologue, no norm: the replay is the whole job)
    pdsc.spec.set(3, 4);
    pdsc.spec.set(4, 8);
    pdsc.subgroup = 32;
    PlanDispatch& d = p.add(st, "gdn_flush", pdsc, 32 * 4, 1, 1);
    d.size(sizeof(PcGdn));
    PcGdn pc{};
    pc.flags = 6;   // bit 1: write the state after the replay, bit 2: and stop (no prologue, no columns)
    std::memcpy(d.push.data(), &pc, sizeof pc);
    const uint64_t soff = uint64_t(g) * dims::gdn_heads * dims::gdn_head_dim * dims::gdn_head_dim * 4;
    // the pointers a flush never dereferences are pointed at the state buffer (valid addresses)
    for (uint32_t off : {offsetof(PcGdn, ring), offsetof(PcGdn, z), offsetof(PcGdn, ba), offsetof(PcGdn, convw), offsetof(PcGdn, ssm_a), offsetof(PcGdn, dtb), offsetof(PcGdn, nrm), offsetof(PcGdn, oq),
                         offsetof(PcGdn, od), offsetof(PcGdn, os_), offsetof(PcGdn, store)})
      d.addr(off, "st.gdn_state", soff);
    d.addr(offsetof(PcGdn, state), "st.gdn_state", soff).addr(offsetof(PcGdn, sout), "st.gdn_state", soff).addr(offsetof(PcGdn, replay), "gdn.store1", uint64_t(g) * kStoreLayerBytes);
    d.rd("gdn.store1");
    out->gdn_refs.push_back(GdnRef{0, g, g});
  }
  out->cfg.cols = 1;
  out->cfg.window = true;
  auto bad = p.validate();
  if (!bad.empty()) fail("flush plan is invalid: %s", bad[0].c_str());
  return out;
}

HeadStore build_head_store(vk::Context& ctx, const gguf::File& model, unsigned threads) {
  const gguf::Tensor* t = model.find("output.weight");
  if (!t || t->type != Type::Q6_K) fail("output.weight is not a Q6_K tensor");
  const uint32_t rows = static_cast<uint32_t>(t->dims[1]);
  if (t->dims[0] != 2048 || t->row_bytes() != 1680) fail("output.weight: unexpected shape");
  HeadStore hs;
  vk::Arena::Options ao;
  ao.bytes = static_cast<size_t>(uint64_t(rows) * (head::kPreRow + head::kLowRow) + 4096);
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = true;
  ao.name = "head";
  ao.stream = true;   // 400 MiB read in full every token: streaming memory
  hs.arena = std::make_unique<vk::Arena>(ctx, ao);
  vk::Allocation pre = hs.arena->alloc(static_cast<size_t>(uint64_t(rows) * head::kPreRow));
  vk::Allocation low = hs.arena->alloc(static_cast<size_t>(uint64_t(rows) * head::kLowRow));
  const uint8_t* src = t->data;
  const bool direct = hs.arena->host_visible();
  const uint32_t chunk = kHeadFpChunkRows;   // rows per work item (also the unit of the fingerprint)
  std::vector<uint64_t> chunk_fp((rows + chunk - 1) / chunk);
  std::vector<double> fp_cpu_s(std::max(1u, threads), 0.0);
  std::atomic<uint32_t> next{0};
  auto work = [&](unsigned tid) {
    std::vector<uint8_t> bp, bl;
    for (;;) {
      uint32_t r0 = next.fetch_add(chunk);
      if (r0 >= rows) break;
      const uint32_t n = std::min(chunk, rows - r0);
      {   // fingerprint of this block of the file's bytes (the loop below reads them anyway)
        const double t_fp = now_s();
        chunk_fp[r0 / chunk] = checksum64(src + size_t(r0) * 1680, size_t(n) * 1680);
        fp_cpu_s[tid] += now_s() - t_fp;
      }
      uint8_t* dp;
      uint8_t* dl;
      if (direct) {
        dp = hs.arena->host(pre.offset) + size_t(r0) * head::kPreRow;
        dl = hs.arena->host(low.offset) + size_t(r0) * head::kLowRow;
      } else {
        bp.assign(size_t(n) * head::kPreRow, 0);
        bl.assign(size_t(n) * head::kLowRow, 0);
        dp = bp.data();
        dl = bl.data();
      }
      for (uint32_t r = 0; r < n; ++r) {
        const uint8_t* row = src + size_t(r0 + r) * 1680;
        for (uint32_t sb = 0; sb < head::kSb; ++sb) {
          const uint8_t* blk = row + sb * 210;
          std::memcpy(dl + size_t(r) * head::kLowRow + sb * 128, blk, 128);
          std::memcpy(dp + size_t(r) * head::kPreRow + sb * 64, blk + 128, 64);
          std::memcpy(dp + size_t(r) * head::kPreRow + 512 + sb * 16, blk + 192, 16);
          std::memcpy(dp + size_t(r) * head::kPreRow + 640 + sb * 2, blk + 208, 2);
        }
      }
      if (!direct) {
        hs.arena->upload(pre.offset + size_t(r0) * head::kPreRow, bp.data(), bp.size());
        hs.arena->upload(low.offset + size_t(r0) * head::kLowRow, bl.data(), bl.size());
      }
    }
  };
  std::vector<std::thread> ts;
  for (unsigned i = 1; i < std::max(1u, threads); ++i) ts.emplace_back(work, i);
  work(0);
  for (auto& th : ts) th.join();
  hs.fingerprint = head_fingerprint_combine(chunk_fp, rows, 1680);
  for (double s : fp_cpu_s) hs.fingerprint_cpu_s += s;
  {   // the per-workgroup bound of the two-stage head, x 1.5 (docs/ARCHITECTURE.md, "The output head")
    const uint32_t nwg = (rows + 1023) / 1024;
    const uint64_t computed = env_flag("RUE_HEAD_FP_WRONG") ? hs.fingerprint ^ 1 : hs.fingerprint;   // the switch is a test of the fallback
    const HeadTableDecision dec = decide_head_table(computed, kHeadKappaFingerprint, nwg, kHeadKappaCount);
    hs.two_stage = dec.two_stage;
    hs.message = dec.message;
    if (!dec.two_stage) {
      RUE_WARN("%s", dec.message.c_str());
    } else {
      std::vector<float> kap(kHeadKappaCount);
      for (uint32_t i = 0; i < kHeadKappaCount; ++i) kap[i] = kHeadKappaHi2[i] * 1.5f;
      vk::Allocation ka = hs.arena->alloc(kap.size() * 4);
      hs.arena->upload(ka.offset, kap.data(), kap.size() * 4);
      hs.arrays.kappa = ka.address;
    }
  }
  hs.arrays.pre = pre.address;
  hs.arrays.low = low.address;
  hs.arrays.rows = rows;
  return hs;
}

Router16 build_router16(vk::Context& ctx, const gguf::File& model) {
  Router16 r;
  r.addr.assign(40, 0);
  vk::Arena::Options ao;
  ao.bytes = 40ull * 257 * 4096 + 4096;
  ao.kind = vk::Arena::Kind::Device;
  ao.prefer_mapped = true;
  ao.name = "router16";
  r.arena = std::make_unique<vk::Arena>(ctx, ao);
  std::vector<uint16_t> buf(257ull * 2048);
  for (int il = 0; il < 40; ++il) {
    const gguf::Tensor* rt = model.find(strf("blk.%d.ffn_gate_inp.weight", il));
    const gguf::Tensor* st = model.find(strf("blk.%d.ffn_gate_inp_shexp.weight", il));
    if (!rt || !st || rt->type != Type::F32 || st->type != Type::F32 || rt->n_elements() != 256ull * 2048 || st->n_elements() != 2048) continue;
    bool exact = true;
    auto conv = [&](const float* src, size_t n, uint16_t* dst) {
      for (size_t i = 0; i < n; ++i) {
        uint32_t b;
        std::memcpy(&b, src + i, 4);
        if (b & 0xFFFFu) exact = false;
        dst[i] = static_cast<uint16_t>(b >> 16);
      }
    };
    conv(reinterpret_cast<const float*>(rt->data), 256ull * 2048, buf.data());
    conv(reinterpret_cast<const float*>(st->data), 2048, buf.data() + 256ull * 2048);
    if (!exact) continue;
    vk::Allocation a = r.arena->alloc(257ull * 4096);
    r.arena->upload(a.offset, buf.data(), 257ull * 4096);
    r.addr[static_cast<size_t>(il)] = a.address;
    ++r.exact_blocks;
  }
  return r;
}

}  // namespace rue::engine
