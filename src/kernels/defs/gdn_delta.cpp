// gdn_delta: Gated DeltaNet token mixer (GLSL: glsl/gdn_delta.comp; maths: docs/MODEL.md 4.6; design: docs/DESIGN.md 5.2, 9.1 K2, M4).
//
// Inputs: the merged projection ring [36][8192] (slot = position mod 36), z [ncols][4096], beta/alpha raw [ncols][64], the layer's
// ssm_conv1d / ssm_a / ssm_dt.bias / ssm_norm, the state S [32][128][128]. Outputs: act32 [ncols][4096] of the gated-normed
// output (the input of ssm_out), the same values as floats, the new state, and test taps (qhat, khat, v, o, beta, e per head).
//
// Tests (all in p.checks / p.validate):
//   * CPU reference in double (conv, silu, L2 norm, gates, delta rule, gated norm) for synthetic data: kinds random (bulk),
//     adversarial (huge projections, saturated gates, zero vectors, e = 0), indep (e = 0 exactly: the columns do not depend on the
//     state, so logical column c has the same output words whatever COLS and offset: recorded and compared across variants);
//   * act32 outputs validated with act32_valid against the GPU's own float outputs;
//   * chain: `chain` consecutive dispatches of the same kernel on the same buffers (state advances in place);
//   * real: layers of the model file with the llama.cpp oracle dumps (acts/short24): positions 0..3 as ONE pass of 4 columns from the
//     zero state (every intermediate and the new state are compared with the oracle), positions 7 and 23 as a single column
//     (oracle conv history; q/k/v/gates compared, the state is not known there so the output is only compared with the reference);
//   * window modes: nocommit (state untouched), store (replay inputs written), replay (apply a stored window, then the next one).
// Shape keys: ncols (must equal the cols variant), pos (position of logical column 0 + off), off, chain, inplace, cold, nocommit,
// store, nrep (replay: a first nocommit+store dispatch of nrep columns is applied by a second dispatch), real, layer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"
#include "kernels/defs/attn_common.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t ring, z, ba, convw, ssm_a, dtb, nrm, state, sout, oq, od, os, ofl, oraw, store, replay, dbg;
  uint32_t pos0, ring_stride, z_stride, n_replay, phase, flags;
  uint64_t ctrl;
};

constexpr uint32_t kRing = 36, kStoreCol = 6208, kDbg = 516;
constexpr size_t kStateFloats = 32 * 128 * 128;

// buffer indices
enum { B_RING, B_Z, B_BA, B_W, B_STATE, B_SOUT, B_OQ, B_OD, B_OS, B_OFL, B_ORAW, B_STORE, B_REPLAY, B_DBG, B_CTRL, B_N };
constexpr size_t kOffA = 131072, kOffDtb = 131072 + 256, kOffNrm = 131072 + 512, kWBytes = 131072 + 1024;

struct Inputs {
  std::vector<float> ring;            // 36 * 8192
  std::vector<float> z, ba;           // [n][4096], [n][64] for n logical columns starting at logical index `lo`
  std::vector<float> convw, a, dtb, nrm;
  std::vector<float> state;           // initial state
  uint32_t pos0 = 0;                  // position of the first processed column
  uint32_t ncols = 1;
};

struct RefOut {
  std::vector<float> u;               // [ncols][4096]
  std::vector<float> state;           // [32*128*128]
  std::vector<float> dbg;             // [ncols][32][516]
  std::vector<double> utol;           // per element tolerance
  std::vector<double> dtol;           // tolerance of the dbg taps
};

// ---- the CPU reference, in double ------------------------------------------------------------------------------------------
// col_z / col_ba are indexed by the processed column; `replay_cols` lists extra columns (position, z/ba not needed) applied to the
// state only, BEFORE the processed ones (their ring data comes from the same ring by position).
double ring_at(const std::vector<float>& ring, int64_t p, size_t ch) {
  return p < 0 ? 0.0 : static_cast<double>(ring[(static_cast<size_t>(p) % kRing) * 8192 + ch]);
}

struct ColVals {
  std::vector<double> q, k, v;     // q,k: [2048] normalised only after norm; v: [4096]
  std::vector<double> vabs;        // sum |w x| of the conv of each v channel (cancellation scale)
  double beta[32], e[32];
};

void conv_column(const Inputs& in, const std::vector<float>& ba, int64_t p, ColVals& cv) {
  std::vector<double> x(8192);
  cv.vabs.assign(4096, 0.0);
  for (size_t ch = 0; ch < 8192; ++ch) {
    double acc = 0, aa = 0;
    for (int k = 0; k < 4; ++k) { const double t = static_cast<double>(in.convw[ch * 4 + k]) * ring_at(in.ring, p - 3 + k, ch); acc += t; aa += std::fabs(t); }
    x[ch] = silu_d(acc);
    if (ch >= 4096) cv.vabs[ch - 4096] = aa;
  }
  cv.q.assign(x.begin(), x.begin() + 2048);
  cv.k.assign(x.begin() + 2048, x.begin() + 4096);
  cv.v.assign(x.begin() + 4096, x.end());
  for (int g = 0; g < 16; ++g) {
    double sq = 0, sk = 0;
    for (int i = 0; i < 128; ++i) { sq += cv.q[g * 128 + i] * cv.q[g * 128 + i]; sk += cv.k[g * 128 + i] * cv.k[g * 128 + i]; }
    const double iq = 1.0 / std::sqrt(sq + 1e-6), ik = 1.0 / std::sqrt(sk + 1e-6);
    for (int i = 0; i < 128; ++i) { cv.q[g * 128 + i] *= iq; cv.k[g * 128 + i] *= ik; }
  }
  for (int h = 0; h < 32; ++h) {
    cv.beta[h] = sigmoid_d(static_cast<double>(ba[h]));
    const double a = static_cast<double>(ba[32 + h]) + static_cast<double>(in.dtb[h]);
    const double sp = a > 20.0 ? a : std::log1p(std::exp(a));
    cv.e[h] = std::exp(sp * static_cast<double>(in.a[h]));
  }
}

RefOut gdn_reference(const Inputs& in, const std::vector<std::vector<float>>& ba_cols, const std::vector<std::vector<float>>& z_cols,
                     const std::vector<std::pair<int64_t, std::vector<float>>>& replay /* (position, ba) */) {
  RefOut r;
  std::vector<double> S(in.state.begin(), in.state.end());
  for (const auto& rp : replay) {
    ColVals cv;
    conv_column(in, rp.second, rp.first, cv);
    for (int h = 0; h < 32; ++h) {
      const int kh = h & 15;
      for (int j = 0; j < 128; ++j) {
        double* s = &S[(static_cast<size_t>(h) * 128 + j) * 128];
        double kv = 0;
        for (int i = 0; i < 128; ++i) { s[i] *= cv.e[h]; kv += s[i] * cv.k[kh * 128 + i]; }
        const double d = (cv.v[h * 128 + j] - kv) * cv.beta[h];
        for (int i = 0; i < 128; ++i) s[i] += cv.k[kh * 128 + i] * d;
      }
    }
  }
  r.u.assign(static_cast<size_t>(in.ncols) * 4096, 0.f);
  r.utol.assign(r.u.size(), 0.0);
  r.dbg.assign(static_cast<size_t>(in.ncols) * 32 * kDbg, 0.f);
  r.dtol.assign(r.dbg.size(), 0.0);
  for (uint32_t c = 0; c < in.ncols; ++c) {
    ColVals cv;
    conv_column(in, ba_cols[c], static_cast<int64_t>(in.pos0) + c, cv);
    for (int h = 0; h < 32; ++h) {
      const int kh = h & 15;
      std::vector<double> o(128);
      std::vector<double> oabs(128);
      for (int j = 0; j < 128; ++j) {
        double* s = &S[(static_cast<size_t>(h) * 128 + j) * 128];
        double kv = 0;
        for (int i = 0; i < 128; ++i) { s[i] *= cv.e[h]; kv += s[i] * cv.k[kh * 128 + i]; }
        const double d = (cv.v[h * 128 + j] - kv) * cv.beta[h];
        double ov = 0, oa = 0;
        for (int i = 0; i < 128; ++i) {
          s[i] += cv.k[kh * 128 + i] * d;
          ov += s[i] * cv.q[kh * 128 + i];
          oa += std::fabs(s[i] * cv.q[kh * 128 + i]);
        }
        o[j] = ov * 0.08838834764831845;
        oabs[j] = oa * 0.08838834764831845;
      }
      double ss = 0;
      for (int j = 0; j < 128; ++j) ss += o[j] * o[j];
      const double scale = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
      double umax = 0;
      std::vector<double> u(128);
      for (int j = 0; j < 128; ++j) {
        const double zz = static_cast<double>(z_cols[c][h * 128 + j]);
        u[j] = o[j] * scale * static_cast<double>(in.nrm[j]) * sigmoid_d(zz);
        umax = std::max(umax, std::fabs(u[j]));
      }
      for (int j = 0; j < 128; ++j) {
        r.u[c * 4096 + h * 128 + j] = static_cast<float>(u[j]);
        // the output error is made of the error of o (relative to its absolute terms) seen through the norm
        r.utol[c * 4096 + h * 128 + j] = 1.5e-5 * (std::fabs(u[j]) + 0.2 * umax) + 3e-6 * oabs[j] * scale * std::fabs(static_cast<double>(in.nrm[j]));
      }
      float* d = &r.dbg[(static_cast<size_t>(c) * 32 + h) * kDbg];
      for (int i = 0; i < 128; ++i) { d[i] = static_cast<float>(cv.q[kh * 128 + i]); d[128 + i] = static_cast<float>(cv.k[kh * 128 + i]); d[256 + i] = static_cast<float>(cv.v[h * 128 + i]); d[384 + i] = static_cast<float>(o[i]); }
      double* dt = &r.dtol[(static_cast<size_t>(c) * 32 + h) * kDbg];
      for (int i = 0; i < 128; ++i) {
        dt[i] = 3e-6 * (std::fabs(d[i]) + 0.02); dt[128 + i] = 3e-6 * (std::fabs(d[128 + i]) + 0.02); dt[256 + i] = 3e-6 * (std::fabs(d[256 + i]) + 0.02) + 4e-7 * cv.vabs[h * 128 + i];
        dt[384 + i] = 2e-5 * std::fabs(o[i]) + 5e-6 * oabs[i] + 1e-7;
      }
      // e = exp(softplus * ssm_a): the 1-2 ulp errors of the exp/log intrinsics are amplified by |g| = |softplus * ssm_a| (up to 40)
      dt[512] = 3e-6 * std::fabs(cv.beta[h]); dt[513] = (3e-6 + 2e-6 * std::fabs(std::log(std::max(cv.e[h], 1e-300)))) * cv.e[h] + 1e-30;
      d[512] = static_cast<float>(cv.beta[h]);
      d[513] = static_cast<float>(cv.e[h]);
    }
  }
  r.state.assign(S.size(), 0.f);
  for (size_t i = 0; i < S.size(); ++i) r.state[i] = static_cast<float>(S[i]);
  return r;
}

// ---- data generation, keyed by logical position so that a logical column holds the same data whatever COLS/offset is -----------------
struct Weights {
  std::vector<float> convw, a, dtb, nrm;
};

Weights make_weights(uint64_t seed, bool adv) {
  Weights w;
  Rng rng(mix(seed, 0x57));
  w.convw.resize(8192 * 4);
  for (auto& x : w.convw) x = static_cast<float>(rng.normal() * (adv ? 1.5 : 0.6));
  w.a.resize(32);
  w.dtb.resize(32);
  for (int h = 0; h < 32; ++h) {
    w.a[h] = -static_cast<float>(std::exp(rng.uniform(-2.0, 2.7)));
    w.dtb[h] = static_cast<float>(rng.normal() * 0.5);
  }
  w.nrm.resize(128);
  for (auto& x : w.nrm) x = static_cast<float>(std::fabs(1.0 + 0.3 * rng.normal()));
  return w;
}

void make_ring_slot(uint64_t seed, int64_t p, bool adv, float* dst) {
  Rng rng(mix(mix(seed, 0x11), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 8192; ++i) {
    double x = rng.normal() * 1.2;
    if (adv && (rng.u32() & 15) == 0) x *= 25.0;
    if (adv && (rng.u32() % 97) == 0) x = 0;
    dst[i] = static_cast<float>(x);
  }
  if (adv && (p % 5) == 2) std::fill(dst, dst + 2048, 0.f);     // an all-zero q: the L2 norm of 0 must stay 0
}

void make_z(uint64_t seed, int64_t p, bool adv, float* dst) {
  Rng rng(mix(mix(seed, 0x22), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 4096; ++i) dst[i] = static_cast<float>(rng.normal() * (adv ? 12.0 : 2.0));
}

void make_ba(uint64_t seed, int64_t p, const std::string& kind, float* dst) {
  Rng rng(mix(mix(seed, 0x33), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 64; ++i) dst[i] = static_cast<float>(rng.normal() * 2.0);
  if (kind == "adversarial") {
    for (int h = 0; h < 32; ++h) {
      switch ((h + p) % 6) {
        case 0: dst[h] = 40.f; dst[32 + h] = -40.f; break;      // beta 1, softplus ~ 0
        case 1: dst[h] = -40.f; dst[32 + h] = 60.f; break;      // beta 0, g very negative: e = 0
        case 2: dst[32 + h] = 25.f; break;                      // softplus linear branch
        case 3: dst[32 + h] = -100.f; break;                    // exp(a) underflow
        default: break;
      }
    }
  } else if (kind == "indep") {
    for (int h = 0; h < 32; ++h) dst[32 + h] = 1000.f;           // g <= -1000 * 0.135: exp(g) underflows to exactly 0: the columns do not depend on the state
  }
}

struct Cfg {
  uint32_t ncols, pos, off, chain, inplace, cold, nocommit, store, nrep, real, layer, rpos, wgph, win;
};
}  // namespace

RUE_KERNEL(gdn_delta) {
  k.doc = "Gated DeltaNet recurrence for 30 layers: conv+silu, L2 norm, gates, delta rule on S[32][128][128], gated norm -> act32 (COLS columns, window modes)";
  k.spec_axis("wg", 0, {64, 128, 256, 512, 1024}, 1024);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, 1);
  k.spec_axis("wgph", 2, {1, 2, 4, 8}, 1);
  k.spec_axis("cpw", 3, {1, 2, 4, 8}, 4);
  k.spec_axis("rs", 6, {0, 1}, 0);             // CPW 4: the four lane sums of a step reduced together (same tree)
  k.spec_axis("npre", 4, {8, 0}, 8);           // replay rows loaded up front (the plain step has no replay: 0)
  k.spec_axis("dbg", 15, {0, 1, 2, 4, 8, 16, 32, 3, 6, 7, 31}, 0);   // PROFILING ONLY: parts of the kernel switched off (see the shader); only the variant equal to the shape's dbg runs
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) {
    const int64_t wg = v.get("wg"), wgph = v.get("wgph"), cpw = v.get("cpw");
    if ((wg / 32) * cpw * wgph != 128) return false;
    if (v.get("dbg") != s.get("dbg", 0)) return false;
    if (v.get("cols") != s.get("ncols", 1) && v.get("cols") != 1) return false;   // cols = 1 is the default variant: it must be valid for every shape (it then runs one column)
    return true;
  };
  auto shp = [](int64_t ncols, int64_t pos, int64_t off, int64_t chain) {
    return Params{{"ncols", ncols}, {"pos", pos}, {"off", off}, {"chain", chain}};
  };
  for (int n : {1, 2, 3, 4, 5, 8, 12, 16}) k.parity_shapes.push_back(shp(n, 100, 0, 1));
  for (int n : {1, 4, 8, 16}) k.parity_shapes.push_back(shp(n, 0, 0, 1));     // sequence start: negative history positions read 0
  k.parity_shapes.push_back(shp(3, 1, 0, 1));
  k.parity_shapes.push_back(shp(2, 2, 0, 1));
  for (int off : {1, 3, 5, 7}) k.parity_shapes.push_back(shp(1, 100, off, 1));
  k.parity_shapes.push_back(shp(3, 100, 4, 1));
  k.parity_shapes.push_back(shp(4, 100, 0, 40));                         // 40 dispatches in a row: the state recurrence
  { Params s = shp(5, 100, 0, 1); s.set("nocommit", 1); k.parity_shapes.push_back(s); }
  { Params s = shp(4, 100, 0, 1); s.set("store", 1); k.parity_shapes.push_back(s); }
  for (int m : {1, 3, 4}) { Params s = shp(4, 100, 0, 1); s.set("nrep", m); k.parity_shapes.push_back(s); }
  { Params s = shp(3, 34, 0, 1); s.set("nrep", 3); k.parity_shapes.push_back(s); }    // the ring wraps (slots 34, 35, 0, 1)
  for (int m : {9, 12, 16}) { Params s = shp(16, 100, 0, 1); s.set("nrep", m); k.parity_shapes.push_back(s); }   // wide windows replaying more rows than the 8 loaded up front
  { Params s = shp(12, 100, 0, 1); s.set("nrep", 9); k.parity_shapes.push_back(s); }
  if (have_real()) {
    for (int layer : {0, 1, 2, 4, 5, 6, 8, 12, 17, 22, 29, 33, 38}) {
      Params s{{"ncols", 4}, {"pos", 0}, {"off", 0}, {"chain", 1}, {"real", 1}, {"layer", layer}, {"rpos", 0}};
      k.parity_shapes.push_back(s);
    }
    for (int layer : {0, 1, 2, 12, 38})
      for (int rp : {7, 23}) k.parity_shapes.push_back(Params{{"ncols", 1}, {"pos", rp}, {"off", 0}, {"chain", 1}, {"real", 1}, {"layer", layer}, {"rpos", rp}});
  }
  // production: one token, a cold state (30 distinct 2 MiB copies' worth), four geometries are swept; plus 4 and 8 columns
  k.bench_shapes = {Params{{"ncols", 1}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 1}},
                    Params{{"ncols", 1}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 0}},
                    Params{{"ncols", 4}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 1}},
                    Params{{"ncols", 8}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 1}},
                    Params{{"ncols", 1}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 1}, {"nocommit", 1}}};
  // bench-only production window passes (win=1: flags 3, store, replay of `rep` columns); select with --shape ncols=W,rep=M,win=1,... (not run by parity)
  for (int n : {2, 4, 8})
    k.bench_shapes.push_back(Params{{"ncols", n}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 1}, {"cold", 1}, {"win", 1}, {"rep", n}});
  k.kinds = {"random", "adversarial", "indep"};

  k.generate = [](const GenCtx& c) {
    Cfg g{};
    g.ncols = c.variant.u32("cols");   // the column count comes from the variant (the shape's ncols only selects which variants run)
    g.pos = c.shape.u32("pos");
    g.off = c.shape.u32("off");
    g.chain = c.shape.u32("chain");
    g.inplace = static_cast<uint32_t>(c.shape.get("inplace", 0)) ? 1 : 0;
    g.cold = static_cast<uint32_t>(c.shape.get("cold", 0)) ? 1 : 0;
    g.nocommit = static_cast<uint32_t>(c.shape.get("nocommit", 0)) ? 1 : 0;
    g.store = static_cast<uint32_t>(c.shape.get("store", 0)) ? 1 : 0;
    g.nrep = std::min<uint32_t>(static_cast<uint32_t>(c.shape.get("nrep", 0)), g.ncols);
    g.real = static_cast<uint32_t>(c.shape.get("real", 0));
    g.layer = static_cast<uint32_t>(c.shape.get("layer", 0));
    g.rpos = static_cast<uint32_t>(c.shape.get("rpos", 0));
    g.wgph = c.variant.u32("wgph");
    g.win = static_cast<uint32_t>(c.shape.get("win", 0)) ? 1 : 0;   // bench only: the production window pass (flags 3, store, replay of `rep` columns from a second store), one dispatch
    const uint32_t winrep = g.win ? static_cast<uint32_t>(c.shape.get("rep", 0)) : 0;
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0xA5A5;
    const uint32_t ncols = g.ncols;
    // synthetic data is generated per logical position; the processed columns are positions pos+off .. pos+off+ncols-1
    const int64_t p0 = static_cast<int64_t>(g.pos) + g.off;
    const int64_t pw1 = p0 - static_cast<int64_t>(g.nrep);    // first position of the replayed window (nrep > 0): window 1 = [pw1, p0)
    const int64_t first_pos = g.nrep ? pw1 : p0;

    Inputs in;
    in.ncols = ncols;
    in.pos0 = static_cast<uint32_t>(p0);
    std::vector<std::vector<float>> ba_cols(ncols + g.nrep + g.chain), z_cols(ncols + g.nrep + g.chain);
    Weights w = make_weights(seed, adv);
    in.convw = w.convw; in.a = w.a; in.dtb = w.dtb; in.nrm = w.nrm;
    in.ring.assign(static_cast<size_t>(kRing) * 8192, 0.f);
    std::vector<std::vector<float>> real_o, real_q, real_k, real_v, real_final;
    std::vector<float> real_betas, real_gs, real_state_after;
    std::vector<std::vector<float>> real_beta_c, real_g_c;
    std::vector<std::vector<float>> zc, bac;   // data of the processed columns
    // ---- synthetic ----
    if (!g.real) {
      const int64_t lo = std::min<int64_t>(first_pos - 3, p0 - 3), hi0 = p0 + ncols + g.chain + 3;
      const int64_t hi = g.nrep ? std::min<int64_t>(hi0, lo + kRing) : hi0;   // a replay test: the slack beyond the last column must not wrap over the history rows of the first window
      for (int64_t p = std::max<int64_t>(lo, 0); p < hi; ++p) make_ring_slot(seed, p, adv, &in.ring[(static_cast<size_t>(p) % kRing) * 8192]);
      // chain dispatches reuse pos0 + call so that the ring content cycles: the ring slots written above are for positions lo..hi only,
      // positions beyond hi would alias; chain therefore re-generates slots for every call position (see below).
      for (uint32_t i = 0; i < ncols + g.nrep + g.chain; ++i) {
        const int64_t p = first_pos + i;
        z_cols[i].resize(4096);
        ba_cols[i].resize(64);
        make_z(seed, p, adv, z_cols[i].data());
        make_ba(seed, p, c.kind, ba_cols[i].data());
      }
      in.state.resize(kStateFloats);
      Rng sr(mix(seed, 0x44));
      for (auto& x : in.state) x = static_cast<float>(sr.normal() * 0.3);
      if (adv) for (size_t i = 0; i < in.state.size(); i += 97) in.state[i] = (i & 1) ? 50.f : -50.f;
    } else {
      // ---- real: weights of the layer and the oracle's inputs ----
      const auto& mf = model_file();
      auto tf = [&](const char* nm, size_t n) {
        const auto& t = mf.get(strf("blk.%u.%s", g.layer, nm));
        if (t.type != gguf::Type::F32 || t.n_elements() != n) fail("blk.%u.%s: not F32 x %zu", g.layer, nm, n);
        std::vector<float> v(n);
        std::memcpy(v.data(), t.data, n * 4);
        return v;
      };
      in.convw = tf("ssm_conv1d.weight", 8192 * 4);
      in.a = tf("ssm_a", 32);
      in.dtb = tf("ssm_dt.bias", 32);
      in.nrm = tf("ssm_norm.weight", 128);
      OracleSet os(oracle_root() + "/acts/short24");
      const std::string L = strf("-%u", g.layer);
      std::fill(in.ring.begin(), in.ring.end(), 0.f);
      for (uint32_t i = 0; i < ncols; ++i) {
        const int pos = static_cast<int>(g.rpos) + static_cast<int>(i);
        std::vector<float> qkvz = os.load_f32(os.get(pos, "linear_attn_qkvz" + L));
        std::memcpy(&in.ring[(static_cast<size_t>(pos) % kRing) * 8192], qkvz.data(), 8192 * 4);
        z_cols[i].assign(qkvz.begin() + 8192, qkvz.end());
        ba_cols[i] = os.load_f32(os.get(pos, "beta_alpha" + L));
      }
      if (g.rpos != 0) {
        const OracleNode& q0 = os.get(g.rpos, "linear_attn_qkvz" + L);
        const OracleNode& cr = os.get(g.rpos, "conv_output_raw" + L);
        const OracleNode* cc = nullptr;
        for (const OracleNode& n : os.nodes())
          if (n.pos == static_cast<int>(g.rpos) && n.op == "CONCAT" && n.shape.size() >= 2 && n.shape[0] == 4 && n.shape[1] == 8192 && n.ord > q0.ord && n.ord < cr.ord) cc = &n;
        if (!cc) fail("oracle: no conv input CONCAT node for layer %u position %u", g.layer, g.rpos);
        std::vector<float> cat = os.load_f32(*cc);
        for (int kk = 0; kk < 3; ++kk) {
          float* slot = &in.ring[(static_cast<size_t>(g.rpos - 3 + kk) % kRing) * 8192];
          for (int ch = 0; ch < 8192; ++ch) slot[ch] = cat[static_cast<size_t>(ch) * 4 + kk];
        }
      }
      in.state.assign(kStateFloats, 0.f);   // sequence start (position 0); unknown for positions 7 and 23
      // oracle reference data
      for (uint32_t i = 0; i < ncols; ++i) {
        const int pos = static_cast<int>(g.rpos) + static_cast<int>(i);
        real_q.push_back(os.load_f32(os.get(pos, "q_conv_predelta" + L)));
        real_k.push_back(os.load_f32(os.get(pos, "k_conv_predelta" + L)));
        real_v.push_back(os.load_f32(os.get(pos, "v_conv_predelta" + L)));
        real_beta_c.push_back(os.load_f32(os.get(pos, "beta_sigmoid" + L)));
        real_g_c.push_back(os.load_f32(os.get(pos, "gate" + L)));
        if (g.rpos == 0) {
          real_o.push_back(os.load_f32(os.get(pos, "attn_output" + L)));
          real_final.push_back(os.load_f32(os.get(pos, "final_output" + L)));
        }
      }
      if (g.rpos == 0) {
        const int pos = static_cast<int>(g.rpos) + static_cast<int>(ncols) - 1;
        const OracleNode& q0 = os.get(pos, "linear_attn_qkvz" + L);
        const OracleNode& fo = os.get(pos, "final_output" + L);
        const OracleNode* gdn = nullptr;
        for (const OracleNode& n : os.nodes())
          if (n.pos == pos && n.op == "GATED_DELTA_NET" && n.ord > q0.ord && n.ord < fo.ord) gdn = &n;
        if (!gdn) fail("oracle: no GATED_DELTA_NET node for layer %u", g.layer);
        std::vector<float> all = os.load_f32(*gdn);
        real_state_after.assign(all.begin() + 4096, all.end());
      }
    }
    // chain: per-call ring content. The ring only has 36 slots, call i processes positions p0+i .. p0+i+ncols-1; to give every call
    // fresh and consistent data the generator makes the ring hold, for each slot, the data of the position that call i needs most
    // recently: calls are executed in order so the data of position p is whatever slot p mod 36 holds. (Cycling is fine for a
    // stability test: the reference does exactly the same reads.)
    in.z.assign(static_cast<size_t>(ncols + g.chain + g.nrep) * 4096, 0.f);
    in.ba.assign(static_cast<size_t>(ncols + g.chain + g.nrep) * 64, 0.f);
    for (size_t i = 0; i < z_cols.size(); ++i) {
      if (z_cols[i].size() == 4096) std::copy(z_cols[i].begin(), z_cols[i].end(), in.z.begin() + i * 4096);
      if (ba_cols[i].size() == 64) std::copy(ba_cols[i].begin(), ba_cols[i].end(), in.ba.begin() + i * 64);
    }

    // ---- the Problem ----
    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name;
      b.role = role;
      b.bytes = bytes;
      b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("ring", Role::Input, kRing * 8192 * 4, bytes_of(in.ring));
    add("z", Role::Input, in.z.size() * 4, bytes_of(in.z));
    add("ba", Role::Input, in.ba.size() * 4, bytes_of(in.ba));
    {
      std::vector<uint8_t> wb(kWBytes, 0);
      put(wb, 0, in.convw.data(), in.convw.size());
      put(wb, kOffA, in.a.data(), 32);
      put(wb, kOffDtb, in.dtb.data(), 32);
      put(wb, kOffNrm, in.nrm.data(), 128);
      add("wts", Role::Input, kWBytes, wb);
    }
    add("state", g.cold ? Role::Weights : Role::Input, kStateFloats * 4, bytes_of(in.state));
    add("sout", Role::Output, kStateFloats * 4);
    add("oq", Role::Output, static_cast<size_t>(ncols) * 4096);
    add("od", Role::Output, static_cast<size_t>(ncols) * 128 * 4);
    add("os", Role::Output, static_cast<size_t>(ncols) * 256 * 4);
    add("ofl", Role::Output, static_cast<size_t>(ncols) * 4096 * 4);
    add("oraw", Role::Output, (static_cast<size_t>(ncols) * 4096 + static_cast<size_t>(ncols) * 32 * 8) * 4);
    add("store", Role::Output, static_cast<size_t>(std::max<uint32_t>(ncols, g.nrep)) * kStoreCol * 4);
    if (g.win) {
      std::vector<float> rp(static_cast<size_t>(std::max<uint32_t>(winrep, 1)) * kStoreCol, 0.0f);
      for (size_t i = 0; i < rp.size(); ++i) rp[i] = 0.02f * static_cast<float>(static_cast<int>(i % 13) - 6) + 0.01f;
      add("replay", Role::Weights, rp.size() * 4, bytes_of(rp));
    } else
      add("replay", Role::Input, 256);   // unused placeholder (the replay store is the 'store' buffer of the first dispatch)
    add("dbg", Role::Output, static_cast<size_t>(ncols) * 32 * kDbg * 4);
    add("ctrl", Role::Input, 4096, std::vector<uint8_t>(4096, 0));   // completion counters of the heads (WGPH > 1): the kernel leaves them at 0

    const uint32_t wg = c.variant.u32("wg"), wgph = g.wgph;
    const bool dbgon = !adv || true;
    const uint32_t chain = g.chain;
    p.parity_calls = 1;
    p.barrier_between_launches = true;
    const uint32_t z_stride = 4096;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned call) {
      std::vector<Launch> out;
      PC pc{};
      pc.ring = a[B_RING]; pc.z = a[B_Z]; pc.ba = a[B_BA];
      pc.convw = a[B_W]; pc.ssm_a = a[B_W] + kOffA; pc.dtb = a[B_W] + kOffDtb; pc.nrm = a[B_W] + kOffNrm;
      pc.state = a[B_STATE];
      pc.sout = g.inplace ? a[B_STATE] : a[B_SOUT];
      pc.oq = a[B_OQ]; pc.od = a[B_OD]; pc.os = a[B_OS]; pc.ofl = a[B_OFL]; pc.oraw = a[B_ORAW];
      pc.store = 0; pc.replay = 0; pc.ctrl = a[B_CTRL];
      pc.dbg = dbgon ? a[B_DBG] : 0;
      pc.ring_stride = 8192; pc.z_stride = z_stride;
      (void)call;
      if (g.nrep) {
        // dispatch 1: window of nrep columns, state untouched, replay inputs stored; it uses the first nrep logical columns
        // with the kernel's COLS... the kernel is built for `ncols` columns, so the first window is ncols wide as well and only
        // its first nrep columns are "accepted".
        PC w1 = pc;
        w1.pos0 = static_cast<uint32_t>(first_pos);
        w1.flags = 1;
        w1.store = a[B_STORE];
        w1.dbg = 0;
        out.push_back(Launch::make(w1, 32 * wgph));
        // dispatch 2: replay the accepted nrep columns, then run the next ncols columns (positions p0 .. ) and commit
        PC w2 = pc;
        w2.pos0 = static_cast<uint32_t>(p0);
        w2.replay = a[B_STORE];
        w2.n_replay = g.nrep;
        w2.z = a[B_Z] + static_cast<uint64_t>(g.nrep) * z_stride * 4;
        w2.ba = a[B_BA] + static_cast<uint64_t>(g.nrep) * 64 * 4;
        w2.flags = 0;
        out.push_back(Launch::make(w2, 32 * wgph));
        return out;
      }
      if (g.win) {   // bench: one production window dispatch
        PC d = pc;
        d.pos0 = static_cast<uint32_t>(p0);
        d.flags = 3u; d.store = a[B_STORE]; d.replay = a[B_REPLAY]; d.n_replay = winrep; d.dbg = 0;
        out.push_back(Launch::make(d, 32 * wgph));
        return out;
      }
      for (uint32_t i = 0; i < chain; ++i) {
        PC d = pc;
        d.pos0 = static_cast<uint32_t>(p0) + i;
        d.z = a[B_Z] + static_cast<uint64_t>(i) * z_stride * 4;
        d.ba = a[B_BA] + static_cast<uint64_t>(i) * 64 * 4;
        d.flags = g.nocommit ? 1u : 0u;
        if (i + 1 < chain) d.sout = a[B_STATE];        // intermediate dispatches advance the state in place; the last one writes `sout`
        d.store = g.store ? a[B_STORE] : 0;
        out.push_back(Launch::make(d, 32 * wgph));
      }
      (void)wg;
      return out;
    };

    // ---- reference ----
    auto ring_final = std::make_shared<std::vector<float>>(in.ring);
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      Inputs r = in;
      r.ring = floats_of(host[B_RING]);
      r.state = floats_of(host[B_STATE]);
      std::vector<std::pair<int64_t, std::vector<float>>> replay;
      std::vector<std::vector<float>> bac2, zc2;
      RefOut ro;
      uint32_t total_calls = g.nrep ? 1 : chain;
      std::vector<float> last_state = r.state;
      if (g.nrep) {
        for (uint32_t i = 0; i < g.nrep; ++i) replay.push_back({first_pos + i, ba_cols[i]});
        for (uint32_t i = 0; i < ncols; ++i) { bac2.push_back(ba_cols[g.nrep + i]); zc2.push_back(z_cols[g.nrep + i]); }
        r.pos0 = static_cast<uint32_t>(p0);
        ro = gdn_reference(r, bac2, zc2, replay);
      } else {
        for (uint32_t call = 0; call < total_calls; ++call) {
          r.pos0 = static_cast<uint32_t>(p0) + call;
          bac2.clear(); zc2.clear();
          for (uint32_t i = 0; i < ncols; ++i) {
            const size_t col = call + i - 0;   // z/ba for call 'call' start at column 'call' of the buffer (pointer offset in the launch)
            (void)col;
          }
          // call 'call' reads z/ba columns [0 .. ncols) of the buffer shifted by `call` columns
          for (uint32_t i = 0; i < ncols; ++i) {
            const size_t col = call + i;
            std::vector<float> zz(in.z.begin() + col * 4096, in.z.begin() + (col + 1) * 4096);
            std::vector<float> bb(in.ba.begin() + col * 64, in.ba.begin() + (col + 1) * 64);
            zc2.push_back(zz);
            bac2.push_back(bb);
          }
          ro = gdn_reference(r, bac2, zc2, {});
          if (!g.nocommit) r.state = ro.state;
        }
        if (g.nocommit) ro.state = last_state;
      }
      // outputs of the LAST call
      if (!g.inplace) {
        if (g.nocommit) { out.expected[B_SOUT].assign(kStateFloats * 4, 0xCD); }
        else out.expected[B_SOUT] = bytes_of(ro.state);
      }
      out.expected[B_OFL] = bytes_of(ro.u);
      out.tol[B_OFL] = ro.utol;
      out.expected[B_DBG] = bytes_of(ro.dbg);
      out.tol[B_DBG] = ro.dtol;
      // elements of dbg that the kernel does not write (the 2 pad floats at 514, 515) hold poison: the expectation is poison
      for (size_t i = 0; i < ro.dbg.size(); i += kDbg) { std::memset(out.expected[B_DBG].data() + (i + 514) * 4, 0xCD, 8); out.tol[B_DBG][i + 514] = 0; out.tol[B_DBG][i + 515] = 0; }
      if (!g.inplace) {
        out.tol[B_SOUT].assign(kStateFloats, 0.0);
        if (!g.nocommit)
          for (size_t i = 0; i < kStateFloats; ++i) out.tol[B_SOUT][i] = 2e-5 * (std::fabs(ro.state[i]) + 0.02);
      }
    };
    if (!g.inplace) p.checks.push_back(Check{B_SOUT, Elem::F32, g.nocommit ? 1e30 : 1e-6, 0.0});
    p.checks.push_back(Check{B_OFL, Elem::F32, 1e-7, 0.0});
    p.checks.push_back(Check{B_DBG, Elem::F32, 1e-7, 0.0});
    // act32 validity against the GPU's own floats + row-exactness hash + oracle comparison
    auto real_data = std::make_shared<std::array<std::vector<std::vector<float>>, 7>>();
    (*real_data)[0] = real_q; (*real_data)[1] = real_k; (*real_data)[2] = real_v; (*real_data)[3] = real_beta_c; (*real_data)[4] = real_g_c;
    (*real_data)[5] = real_o; (*real_data)[6] = real_final;
    auto real_state = std::make_shared<std::vector<float>>(real_state_after);
    const std::string kind = c.kind;
    const std::string hash_label = strf("gdn_hash cols=%u wg=%u wgph=%u cpw=%u kind=%s pos=%u off=%u chain=%u nrep=%u store=%u nocommit=%u inplace=%u win=%u real=%u", g.ncols,
                                        c.variant.u32("wg"), g.wgph, c.variant.u32("cpw"), c.kind.c_str(), g.pos, g.off, g.chain, g.nrep, g.store, g.nocommit, g.inplace, g.win, g.real);
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      (void)host;
      std::string msg;
      if (std::getenv("RUE_GDN_HASH") != nullptr) {   // bit-exactness A/B between two builds of the kernel: one hash line per run over every output word
        uint64_t hh = 0xcbf29ce484222325ull;
        for (size_t b : {size_t(B_STATE), size_t(B_SOUT), size_t(B_OQ), size_t(B_OD), size_t(B_OS), size_t(B_OFL), size_t(B_STORE), size_t(B_DBG)}) hh = fnv(got[b].data(), got[b].size(), hh);
        std::fprintf(stderr, "%s hash=%016llx\n", hash_label.c_str(), static_cast<unsigned long long>(hh));
      }
      const std::vector<float> fl = floats_of(got[B_OFL]);
      const std::vector<float> dbg = floats_of(got[B_DBG]);
      const int8_t* q = reinterpret_cast<const int8_t*>(got[B_OQ].data());
      const float* d = reinterpret_cast<const float*>(got[B_OD].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[B_OS].data());
      for (uint32_t cidx = 0; cidx < ncols; ++cidx) {
        std::string why;
        if (!act32_valid(&fl[static_cast<size_t>(cidx) * 4096], 4096, q + static_cast<size_t>(cidx) * 4096, d + static_cast<size_t>(cidx) * 128, s + static_cast<size_t>(cidx) * 256, &why))
          return strf("act32 of column %u: %s", cidx, why.c_str());
      }
      if (kind == "indep" && !g.real && chain == 1 && !g.nrep) {
        for (uint32_t cidx = 0; cidx < ncols; ++cidx) {
          uint64_t h = fnv(&q[static_cast<size_t>(cidx) * 4096], 4096);
          h = fnv(&d[static_cast<size_t>(cidx) * 128], 128 * 4, h);
          h = fnv(&s[static_cast<size_t>(cidx) * 256], 256 * 4, h);
          h = fnv(&fl[static_cast<size_t>(cidx) * 4096], 4096 * 4, h);
          const std::string m = xcheck(strf("gdn_delta indep wgph=%u logical position %lld", wgph, static_cast<long long>(p0 + cidx)), h);
          if (!m.empty()) return m;
        }
      }
      if (g.nocommit && !g.inplace) {
        for (uint8_t bb : got[B_SOUT])
          if (bb != 0xCD) return "nocommit: the state output was written";
      }
      if (g.real) {
        double worst = 0;
        auto cmp = [&](const char* nm, const float* a, const float* b, size_t n, double rel, double scale_floor) -> std::string {
          double mx = 0;
          for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(static_cast<double>(b[i])));
          for (size_t i = 0; i < n; ++i) {
            const double err = std::fabs(static_cast<double>(a[i]) - b[i]);
            worst = std::max(worst, err / (mx + scale_floor));
            if (err > rel * (mx + scale_floor)) return strf("oracle %s[%zu]: got %.9g oracle %.9g (max |oracle| %.4g, tolerance %.2g of max)", nm, i, static_cast<double>(a[i]), static_cast<double>(b[i]), mx, rel);
          }
          return {};
        };
        for (uint32_t cidx = 0; cidx < ncols; ++cidx) {
          std::vector<float> qq(16 * 128), kk(16 * 128), vv(32 * 128), be(32), ee(32), oo(32 * 128);
          for (int h = 0; h < 32; ++h) {
            const float* dp = &dbg[(static_cast<size_t>(cidx) * 32 + h) * kDbg];
            if (h < 16) { std::copy(dp, dp + 128, qq.begin() + h * 128); std::copy(dp + 128, dp + 256, kk.begin() + h * 128); }
            std::copy(dp + 256, dp + 384, vv.begin() + h * 128);
            std::copy(dp + 384, dp + 512, oo.begin() + h * 128);
            be[h] = dp[512];
            ee[h] = dp[513];
          }
          std::vector<float> eo(32);
          for (int h = 0; h < 32; ++h) eo[h] = std::exp((*real_data)[4][cidx][h]);
          // tolerances: the oracle's own silu/exp are SIMD polynomials (ulp level); 1e-5 of the largest value is generous for those
          if (std::string m = cmp("q_conv_predelta", qq.data(), (*real_data)[0][cidx].data(), qq.size(), 1e-5, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          if (std::string m = cmp("k_conv_predelta", kk.data(), (*real_data)[1][cidx].data(), kk.size(), 1e-5, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          if (std::string m = cmp("v_conv_predelta", vv.data(), (*real_data)[2][cidx].data(), vv.size(), 1e-5, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          if (std::string m = cmp("beta_sigmoid", be.data(), (*real_data)[3][cidx].data(), 32, 1e-5, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          if (std::string m = cmp("exp(gate)", ee.data(), eo.data(), 32, 1e-5, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          if (!(*real_data)[5].empty()) {
            if (std::string m = cmp("attn_output", oo.data(), (*real_data)[5][cidx].data(), oo.size(), 2e-4, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
            if (std::string m = cmp("final_output", &fl[static_cast<size_t>(cidx) * 4096], (*real_data)[6][cidx].data(), 4096, 2e-4, 0); !m.empty()) return strf("column %u: %s", cidx, m.c_str());
          }
        }
        if (!real_state->empty() && !g.inplace) {
          const std::vector<float> st = floats_of(got[B_SOUT]);
          if (std::string m = cmp("new_state", st.data(), real_state->data(), st.size(), 2e-4, 0); !m.empty()) return m;
        }
        std::fprintf(stderr, "gdn_delta real layer %u pos %u: worst oracle difference %.3g of the largest value\n", g.layer, g.rpos, worst);
      }
      return msg;
    };
    p.weight_bytes = 2ull * kStateFloats * 4;
    p.note = strf("%u column(s) at position %lld, %u dispatch(es), %u wg/head", ncols, static_cast<long long>(p0), chain, wgph);
    return p;
  };
}
