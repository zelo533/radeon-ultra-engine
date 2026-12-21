// nc_gdp_delta: the gated delta product (GDP) token mixer of Mistral 5 Nano (nemochonk) (GLSL: glsl/nc_gdp_delta.comp; derived from
// gdn_delta, whose files are not changed).
//
// CPU reference: rue::ref::nc::gdp_step (src/ref/nc_ops.cpp), the same function the CPU reference forward pass uses, which matches
// ggml's CPU ops bit for bit; this file only moves data between the kernel's layouts and that function's and judges the differences.
// Kernel layouts: projection ring [36][ring_stride] (slot = position mod 36, 16896 raw channels q | k x3 | v x3 first), gate input
// z [ncols][1536], beta|alpha [ncols][96] (beta [3][24], alpha [24]), state [24][64][128] (nc_ops keeps llama.cpp's square
// [24][128][128] whose padded rows 64..127 stay zero; the reference checks that they do). Outputs: act32 [ncols][1536] of
// rms_norm_per_head(core * silu(z)) * ssm_norm (the input of wo), the same values as floats, the new state, test taps (q, k x3,
// v x3, core, beta x3, e per column and head) and the replay store.
//
// Tests (p.checks / p.validate):
//   * kinds random (bulk), adversarial (huge projections, saturated betas, e = 0 and e = 1, softplus branches, a clamped decay
//     (decay_min -3), all-zero q of head 5 and k_1 of head 7, large state entries), indep (e = 0 exactly: a column does not depend on
//     the state, so logical position p has the same output words whatever COLS, offset or workgroup shape: recorded and compared
//     across variants);
//   * act32 outputs validated with act32_valid against the GPU's own floats;
//   * chain: `chain` consecutive dispatches on the same buffers (state advances in place);
//   * window modes: nocommit (state untouched), store (replay inputs written), nrep (a first nocommit+store dispatch whose first nrep
//     columns a second dispatch replays before its own columns);
//   * tolerances per element from the magnitudes of the terms (sums of |products| of the conv and of the read, the row norm of the
//     state), not from the result alone; RUE_NCGDP_STATS=1 prints per buffer the worst |error| / tolerance and the largest error.
// No real-weight case yet: there is no nemochonk model file or oracle dump on the test machines (DESIGN W1-k-gdp).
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
#include "ref/nc_ops.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;
namespace nco = rue::ref::nc;

namespace {
struct PC {
  uint64_t ring, z, ba, convw, ssm_a, dtb, nrm, state, sout, oq, od, os, ofl, oraw, store, replay, dbg, ctrl;
  uint32_t pos0, ring_len, ring_stride, z_stride, ba_stride, n_replay, flags;
  float decay_min, l2_eps, rms_eps;
};
static_assert(sizeof(PC) == 184, "push block of nc_gdp_delta.comp");

constexpr int kH = 24, kDk = 128, kDv = 64, kR = 3;
constexpr int kCh = kH * (kDk + kR * (kDk + kDv));   // 16896
constexpr int kOut = kH * kDv;                       // 1536
constexpr uint32_t kRingLen = 36, kStoreCol = 13920, kDbg = 772, kBa = 96, kZ = kOut;
constexpr size_t kStateFloats = size_t(kH) * kDv * kDk;          // the kernel's state: 24 x 64 x 128
constexpr size_t kNcStateFloats = size_t(kH) * kDk * kDk;        // nc_ops' square state: 24 x 128 x 128
constexpr float kL2Eps = 1e-6f, kRmsEps = 1e-5f;
constexpr double kOScale = 0.08838834764831845;
static_assert(kCh == 16896, "GDP channel count");

// buffer indices
enum { B_RING, B_Z, B_BA, B_W, B_STATE, B_SOUT, B_OQ, B_OD, B_OS, B_OFL, B_ORAW, B_STORE, B_REPLAY, B_DBG, B_CTRL, B_N };
constexpr size_t kOffA = size_t(kCh) * 16, kOffDtb = kOffA + 256, kOffNrm = kOffA + 512, kWBytes = kOffNrm + size_t(kOut) * 4;

struct Inputs {
  std::vector<float> ring;            // kRingLen * ring_stride
  std::vector<float> z, ba;           // [n][1536], [n][96] for the logical columns of the problem
  std::vector<float> convw, a, dtb, nrm;
  std::vector<float> state;           // initial state, kernel layout
  uint32_t ring_stride = kCh;
  float decay_min = 0.0f;
};

// kernel layout [h][j < 64][i] <-> nc_ops layout [h][j < 128][i] (rows 64..127 zero)
std::vector<float> to_nc(const std::vector<float>& s) {
  std::vector<float> o(kNcStateFloats, 0.0f);
  for (int h = 0; h < kH; ++h) std::memcpy(&o[size_t(h) * kDk * kDk], &s[size_t(h) * kDv * kDk], sizeof(float) * kDv * kDk);
  return o;
}
std::vector<float> from_nc(const std::vector<float>& s) {
  std::vector<float> o(kStateFloats);
  for (int h = 0; h < kH; ++h) {
    std::memcpy(&o[size_t(h) * kDv * kDk], &s[size_t(h) * kDk * kDk], sizeof(float) * kDv * kDk);
    for (size_t n = size_t(kDv) * kDk; n < size_t(kDk) * kDk; ++n)
      if (s[size_t(h) * kDk * kDk + n] != 0.0f) fail("nc_gdp_delta reference: padded state row of head %d is not zero", h);
  }
  return o;
}

// One column (token at position p) through nc_ops::gdp_step on the nc-layout state S; the conv history comes from the ring.
struct ColRef {
  std::vector<float> out, mixed, q, k, beta, g, core;
  std::vector<double> cabs;           // sum |w x| of the conv of every channel (the cancellation scale of `mixed`)
};
void ref_column(const Inputs& in, int64_t p, const float* z, const float* ba, std::vector<float>& S, ColRef& co) {
  auto ring_at = [&](int64_t pos, int ch) -> float { return pos < 0 ? 0.0f : in.ring[(size_t(pos) % kRingLen) * in.ring_stride + ch]; };
  std::vector<float> conv_state(size_t(kCh) * 3), cur(kCh);
  co.cabs.assign(kCh, 0.0);
  for (int ch = 0; ch < kCh; ++ch) {
    for (int t = 0; t < 3; ++t) conv_state[size_t(ch) * 3 + t] = ring_at(p - 3 + t, ch);
    cur[ch] = ring_at(p, ch);
    for (int t = 0; t < 4; ++t) co.cabs[ch] += std::fabs(double(in.convw[size_t(ch) * 4 + t]) * double(ring_at(p - 3 + t, ch)));
  }
  nco::GdpDims dm;
  nco::GdpWeights w;
  w.conv_w = in.convw.data(); w.dt_b = in.dtb.data(); w.a = in.a.data(); w.ssm_norm = in.nrm.data();
  w.decay_min = in.decay_min; w.rms_eps = kRmsEps; w.l2_eps = kL2Eps;
  nco::GdpIn gi;
  gi.qkv = cur.data(); gi.beta_in = ba; gi.alpha_in = ba + kR * kH; gi.gate_in = z;
  co.out.assign(kOut, 0.f); co.mixed.assign(kCh, 0.f); co.q.assign(size_t(kH) * kDk, 0.f); co.k.assign(size_t(kR) * kH * kDk, 0.f);
  co.beta.assign(size_t(kR) * kH, 0.f); co.g.assign(kH, 0.f); co.core.assign(kOut, 0.f);
  nco::GdpTrace tr;
  tr.mixed = co.mixed.data(); tr.q = co.q.data(); tr.k = co.k.data(); tr.beta = co.beta.data(); tr.g = co.g.data(); tr.core = co.core.data();
  nco::gdp_step(dm, w, conv_state.data(), S.data(), gi, co.out.data(), &tr);
}

struct RefOut {
  std::vector<float> u, dbg, state;   // [ncols][1536], [ncols][24][772], kernel layout
  std::vector<double> utol, dtol, stol;
};

// Tolerances of one processed column, from the reference values and the magnitudes of their terms. S = the nc-layout state after
// the column (the read uses it). Error model: a sum over n terms carries a few float roundings of the sum of |terms| (conv, dot products);
// a delta update adds an error of the order of |k_i| * beta * (error of S_j . k), bounded by a fraction of the row norm ||S_j|| (|k| = 1).
void column_tols(const Inputs& in, const ColRef& co, const std::vector<float>& S, const float* z, uint32_t c, RefOut& r) {
  for (int h = 0; h < kH; ++h) {
    float* d = &r.dbg[(size_t(c) * kH + h) * kDbg];
    double* dt = &r.dtol[(size_t(c) * kH + h) * kDbg];
    // q and k: the conv error (cabs) seen through the L2 norm (divided by the vector's norm) plus a relative part
    auto qk = [&](const float* x, const float* mixed, const double* cabs, float* dd, double* tt) {
      double nrm2 = 0;
      for (int i = 0; i < kDk; ++i) nrm2 += double(mixed[i]) * mixed[i];
      const double inv = 1.0 / std::sqrt(nrm2 + 1e-6);
      for (int i = 0; i < kDk; ++i) {
        dd[i] = x[i];
        tt[i] = 3e-6 * (std::fabs(x[i]) + 0.02) + 4e-7 * cabs[i] * inv;
      }
    };
    qk(&co.q[size_t(h) * kDk], &co.mixed[size_t(h) * kDk], &co.cabs[size_t(h) * kDk], d, dt);
    for (int s = 0; s < kR; ++s) {
      const size_t kc = size_t(kH) * kDk + (size_t(s) * kH + h) * kDk;
      qk(&co.k[(size_t(s) * kH + h) * kDk], &co.mixed[kc], &co.cabs[kc], d + 128 + s * 128, dt + 128 + s * 128);
      const size_t vc = size_t(kH) * kDk * (1 + kR) + (size_t(s) * kH + h) * kDv;
      for (int j = 0; j < kDv; ++j) {
        d[512 + s * 64 + j] = co.mixed[vc + j];
        dt[512 + s * 64 + j] = 3e-6 * (std::fabs(co.mixed[vc + j]) + 0.02) + 4e-7 * co.cabs[vc + j];
      }
      d[768 + s] = co.beta[size_t(s) * kH + h];
      dt[768 + s] = 3e-6 * std::fabs(d[768 + s]) + 1e-12;
    }
    // e = exp(g): the ulp errors of the exp/log intrinsics are amplified by |g|
    const double e = std::exp(double(co.g[h]));
    d[771] = std::exp(co.g[h]);
    dt[771] = (3e-6 + 2e-6 * std::fabs(double(co.g[h]))) * e + 1e-30;
    // core: the read's rounding (sum of |S_j,i q_i|) plus the state's own error (a fraction of the row norm, |q| = 1)
    const float* Sh = &S[size_t(h) * kDk * kDk];
    const float* q = &co.q[size_t(h) * kDk];
    std::array<double, kDv> ecore{}, sz{}, gated{};
    double umax = 0, sumsq = 0;
    for (int j = 0; j < kDv; ++j) {
      double oabs = 0, rn = 0;
      for (int i = 0; i < kDk; ++i) { oabs += std::fabs(double(Sh[size_t(j) * kDk + i]) * q[i]); rn += double(Sh[size_t(j) * kDk + i]) * Sh[size_t(j) * kDk + i]; }
      const double o = co.core[size_t(h) * kDv + j];
      ecore[j] = 2e-6 * oabs * kOScale + 1e-6 * std::sqrt(rn) * kOScale + 4e-6 * std::fabs(o) + 1e-12;
      d[704 + j] = co.core[size_t(h) * kDv + j];
      dt[704 + j] = ecore[j];
      const double zz = z[h * kDv + j];
      sz[j] = zz / (1.0 + std::exp(-zz));
      gated[j] = o * sz[j];
      sumsq += gated[j] * gated[j];
      umax = std::max(umax, std::fabs(double(co.out[size_t(h) * kDv + j])));
    }
    // u = gated * scale * w: the error of gated through the scale, plus the relative error of the scale (from the errors of all 64)
    const double scale = 1.0 / std::sqrt(sumsq / kDv + kRmsEps);
    double eg = 0;
    for (int j = 0; j < kDv; ++j) eg += std::fabs(gated[j]) * ecore[j] * std::fabs(sz[j]);
    const double rel_scale = eg / (sumsq + kDv * kRmsEps);
    for (int j = 0; j < kDv; ++j) {
      const size_t oi = size_t(c) * kOut + size_t(h) * kDv + j;
      const double u = co.out[size_t(h) * kDv + j];
      r.u[oi] = co.out[size_t(h) * kDv + j];
      r.utol[oi] = 3e-6 * (std::fabs(u) + 0.05 * umax) + (ecore[j] * std::fabs(sz[j]) * scale + 3e-7 * std::fabs(gated[j]) * scale) * std::fabs(double(in.nrm[size_t(h) * kDv + j])) +
                   rel_scale * std::fabs(u);
    }
  }
}

RefOut gdp_reference(const Inputs& in, int64_t pos0, uint32_t ncols, const std::vector<const float*>& zc, const std::vector<const float*>& bac,
                     const std::vector<std::pair<int64_t, std::pair<const float*, const float*>>>& replay /* (position, (z, ba)) */) {
  RefOut r;
  std::vector<float> S = to_nc(in.state);
  for (const auto& rp : replay) {
    ColRef co;
    ref_column(in, rp.first, rp.second.first, rp.second.second, S, co);
  }
  r.u.assign(size_t(ncols) * kOut, 0.f);
  r.utol.assign(r.u.size(), 0.0);
  r.dbg.assign(size_t(ncols) * kH * kDbg, 0.f);
  r.dtol.assign(r.dbg.size(), 0.0);
  for (uint32_t c = 0; c < ncols; ++c) {
    ColRef co;
    ref_column(in, pos0 + c, zc[c], bac[c], S, co);
    column_tols(in, co, S, zc[c], c, r);
  }
  r.state = from_nc(S);
  r.stol.assign(kStateFloats, 0.0);
  for (size_t row = 0; row < size_t(kH) * kDv; ++row) {
    double rn = 0;
    for (int i = 0; i < kDk; ++i) rn += double(r.state[row * kDk + i]) * r.state[row * kDk + i];
    rn = std::sqrt(rn);
    for (int i = 0; i < kDk; ++i) r.stol[row * kDk + i] = 4e-6 * (std::fabs(r.state[row * kDk + i]) + 0.02) + 4e-7 * rn;
  }
  return r;
}

// ---- data generation, keyed by logical position so that a logical column holds the same data whatever COLS / offset is ----------
struct Weights {
  std::vector<float> convw, a, dtb, nrm;
};

Weights make_weights(uint64_t seed, bool adv) {
  Weights w;
  Rng rng(mix(seed, 0x57));
  w.convw.resize(size_t(kCh) * 4);
  for (auto& x : w.convw) x = static_cast<float>(rng.normal() * (adv ? 1.5 : 0.6));
  if (adv) {
    std::fill(w.convw.begin() + 5 * kDk * 4, w.convw.begin() + 6 * kDk * 4, 0.f);                  // q of head 5 is all zero: L2 norm of 0
    const size_t k1h7 = size_t(kH) * kDk + (size_t(1) * kH + 7) * kDk;
    std::fill(w.convw.begin() + k1h7 * 4, w.convw.begin() + (k1h7 + kDk) * 4, 0.f);              // k of update 1, head 7: zero key
  }
  w.a.resize(kH);
  w.dtb.resize(kH);
  for (int h = 0; h < kH; ++h) {
    w.a[h] = -static_cast<float>(std::exp(rng.uniform(-2.0, 2.7)));
    w.dtb[h] = static_cast<float>(rng.normal() * 0.5);
  }
  w.nrm.resize(kOut);
  for (auto& x : w.nrm) x = static_cast<float>(std::fabs(1.0 + 0.3 * rng.normal()));
  return w;
}

void make_ring_slot(uint64_t seed, int64_t p, bool adv, float* dst) {
  Rng rng(mix(mix(seed, 0x11), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < kCh; ++i) {
    double x = rng.normal() * 1.2;
    if (adv && (rng.u32() & 15) == 0) x *= 25.0;
    if (adv && (rng.u32() % 97) == 0) x = 0;
    dst[i] = static_cast<float>(x);
  }
}

void make_z(uint64_t seed, int64_t p, bool adv, float* dst) {
  Rng rng(mix(mix(seed, 0x22), static_cast<uint64_t>(p + 1000)));
  for (uint32_t i = 0; i < kZ; ++i) dst[i] = static_cast<float>(rng.normal() * (adv ? 12.0 : 2.0));
}

void make_ba(uint64_t seed, int64_t p, const std::string& kind, float* dst) {
  Rng rng(mix(mix(seed, 0x33), static_cast<uint64_t>(p + 1000)));
  for (uint32_t i = 0; i < kBa; ++i) dst[i] = static_cast<float>(rng.normal() * 2.0);
  float* beta = dst;            // [3][24]
  float* alpha = dst + kR * kH; // [24]
  if (kind == "adversarial") {
    for (int h = 0; h < kH; ++h) {
      switch ((h + p) % 7) {
        case 0: for (int s = 0; s < kR; ++s) beta[s * kH + h] = 40.f; alpha[h] = -40.f; break;    // beta 1, softplus ~ 0: e = 1
        case 1: for (int s = 0; s < kR; ++s) beta[s * kH + h] = -40.f; alpha[h] = 60.f; break;    // beta 0, g very negative (clamped by decay_min)
        case 2: alpha[h] = 25.f; break;                                                            // softplus linear branch
        case 3: alpha[h] = -100.f; break;                                                          // exp(a) underflow
        case 4: beta[0 * kH + h] = 40.f; beta[1 * kH + h] = -40.f; beta[2 * kH + h] = 40.f; break; // mixed saturated betas
        default: break;
      }
    }
  } else if (kind == "indep") {
    for (int h = 0; h < kH; ++h) alpha[h] = 1000.f;   // g <= -1000 * 0.135: exp(g) underflows to exactly 0: the column does not depend on the state
  }
}

struct Cfg {
  uint32_t ncols, pos, off, chain, inplace, cold, nocommit, store, nrep, wgph, rstride;
};
}  // namespace

RUE_KERNEL(nc_gdp_delta) {
  k.doc = "Mistral 5 Nano GDP mixer: conv+silu, L2 norm, 3 delta updates per token on S[24][64][128], read, silu gate, per-head RMS norm, ssm_norm -> act32 (COLS columns, window modes)";
  k.spec_axis("wg", 0, {128, 256, 512, 1024}, 512);
  k.spec_axis("cols", 1, {1, 2, 3, 4, 5, 6, 7, 8}, 1);
  k.spec_axis("wgph", 2, {1, 2, 4}, 1);
  k.spec_axis("cpw", 3, {1, 2, 4}, 4);
  k.spec_axis("rs", 6, {1, 0}, 1);             // CPW 4: the four lane sums of a step reduced together (same tree)
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params& s) {
    const int64_t wg = v.get("wg"), wgph = v.get("wgph"), cpw = v.get("cpw");
    if ((wg / 32) * cpw * wgph != 64) return false;
    if (v.get("rs") != 0 && cpw != 4) return false;
    if (v.get("cols") != s.get("ncols", 1) && v.get("cols") != 1) return false;   // cols = 1 is the default variant: valid for every shape (it then runs one column)
    return true;
  };
  auto shp = [](int64_t ncols, int64_t pos, int64_t off, int64_t chain) {
    return Params{{"ncols", ncols}, {"pos", pos}, {"off", off}, {"chain", chain}};
  };
  for (int n : {1, 2, 3, 4, 5, 8}) k.parity_shapes.push_back(shp(n, 100, 0, 1));
  for (int n : {1, 4, 8}) k.parity_shapes.push_back(shp(n, 0, 0, 1));         // sequence start: negative history positions read 0
  k.parity_shapes.push_back(shp(3, 1, 0, 1));
  k.parity_shapes.push_back(shp(2, 2, 0, 1));
  for (int off : {1, 3, 5, 7}) k.parity_shapes.push_back(shp(1, 100, off, 1));
  k.parity_shapes.push_back(shp(3, 100, 4, 1));
  k.parity_shapes.push_back(shp(1, 100, 0, 40));                         // 40 dispatches in a row: the state recurrence (decode)
  k.parity_shapes.push_back(shp(4, 100, 0, 40));
  { Params s = shp(1, 100, 0, 1); s.set("rstride", 18528); k.parity_shapes.push_back(s); }   // a ring row wider than the 16896 channels
  { Params s = shp(5, 100, 0, 1); s.set("nocommit", 1); k.parity_shapes.push_back(s); }
  { Params s = shp(4, 100, 0, 1); s.set("store", 1); k.parity_shapes.push_back(s); }
  for (int m : {1, 3, 4}) { Params s = shp(4, 100, 0, 1); s.set("nrep", m); k.parity_shapes.push_back(s); }
  { Params s = shp(3, 34, 0, 1); s.set("nrep", 3); k.parity_shapes.push_back(s); }    // the ring wraps (slots 34, 35, 0, 1)
  { Params s = shp(8, 100, 0, 1); s.set("nrep", 8); k.parity_shapes.push_back(s); }
  // production: one token, a cold state (copies of the 768 KiB state in the pool), plus 4 and 8 columns. The new state goes to `sout`
  // (the same bytes as the in-place update the plan uses) so that the bench's verification after the timed chain still has the input
  // state it started from (an in-place state in the pool is advanced by every timed call: gdn_delta's in-place bench cannot verify)
  k.bench_shapes = {Params{{"ncols", 1}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 0}, {"cold", 1}},
                    Params{{"ncols", 1}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 0}, {"cold", 0}},
                    Params{{"ncols", 4}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 0}, {"cold", 1}},
                    Params{{"ncols", 8}, {"pos", 100}, {"off", 0}, {"chain", 1}, {"inplace", 0}, {"cold", 1}}};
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
    g.wgph = c.variant.u32("wgph");
    g.rstride = static_cast<uint32_t>(c.shape.get("rstride", kCh));
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0x6D35;
    const uint32_t ncols = g.ncols;
    const int64_t p0 = static_cast<int64_t>(g.pos) + g.off;     // processed columns: positions p0 .. p0 + ncols - 1
    const int64_t pw1 = p0 - static_cast<int64_t>(g.nrep);      // nrep > 0: the replayed window is [pw1, p0)
    const int64_t first_pos = g.nrep ? pw1 : p0;
    const uint32_t ncz = ncols + g.nrep + g.chain;              // z / ba columns provided, from first_pos on

    Inputs in;
    in.ring_stride = g.rstride;
    in.decay_min = adv ? -3.0f : 0.0f;
    Weights w = make_weights(seed, adv);
    in.convw = w.convw; in.a = w.a; in.dtb = w.dtb; in.nrm = w.nrm;
    in.ring.assign(size_t(kRingLen) * in.ring_stride, 0.f);
    {
      // positions lo .. hi of the ring; a chain re-reads slots of later positions (cycling is fine: the reference reads the same ring)
      const int64_t lo = first_pos - 3, hi0 = p0 + ncols + g.chain + 3;
      const int64_t hi = g.nrep ? std::min<int64_t>(hi0, lo + kRingLen) : hi0;   // a replay test: the slack must not wrap over the first window's history
      std::vector<float> slot(kCh);
      for (int64_t p = std::max<int64_t>(lo, 0); p < hi; ++p) {
        make_ring_slot(seed, p, adv, slot.data());
        std::copy(slot.begin(), slot.end(), in.ring.begin() + (size_t(p) % kRingLen) * in.ring_stride);
        // the extra lanes of a wide row hold garbage the kernel must not read
        for (uint32_t x = kCh; x < in.ring_stride; ++x) in.ring[(size_t(p) % kRingLen) * in.ring_stride + x] = std::nanf("");
      }
    }
    in.z.assign(size_t(ncz) * kZ, 0.f);
    in.ba.assign(size_t(ncz) * kBa, 0.f);
    for (uint32_t i = 0; i < ncz; ++i) {
      make_z(seed, first_pos + i, adv, &in.z[size_t(i) * kZ]);
      make_ba(seed, first_pos + i, c.kind, &in.ba[size_t(i) * kBa]);
    }
    in.state.resize(kStateFloats);
    {
      Rng sr(mix(seed, 0x44));
      for (auto& x : in.state) x = static_cast<float>(sr.normal() * 0.3);
      if (adv) for (size_t i = 0; i < in.state.size(); i += 97) in.state[i] = (i & 1) ? 50.f : -50.f;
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
    add("ring", Role::Input, in.ring.size() * 4, bytes_of(in.ring));
    add("z", Role::Input, in.z.size() * 4, bytes_of(in.z));
    add("ba", Role::Input, in.ba.size() * 4, bytes_of(in.ba));
    {
      std::vector<uint8_t> wb(kWBytes, 0);
      put(wb, 0, in.convw.data(), in.convw.size());
      put(wb, kOffA, in.a.data(), kH);
      put(wb, kOffDtb, in.dtb.data(), kH);
      put(wb, kOffNrm, in.nrm.data(), kOut);
      add("wts", Role::Input, kWBytes, wb);
    }
    add("state", g.cold ? Role::Weights : Role::Input, kStateFloats * 4, bytes_of(in.state));
    add("sout", Role::Output, kStateFloats * 4);
    add("oq", Role::Output, size_t(ncols) * kOut);
    add("od", Role::Output, size_t(ncols) * (kOut / 32) * 4);
    add("os", Role::Output, size_t(ncols) * (kOut / 16) * 4);
    add("ofl", Role::Output, size_t(ncols) * kOut * 4);
    add("oraw", Role::Output, (size_t(ncols) * kOut + size_t(ncols) * kH * 4) * 4);
    add("store", Role::Output, size_t(std::max<uint32_t>(ncols, g.nrep)) * kStoreCol * 4);
    add("replay", Role::Input, 256);   // unused placeholder (the replay store is the 'store' buffer of the first dispatch)
    add("dbg", Role::Output, size_t(ncols) * kH * kDbg * 4);
    add("ctrl", Role::Input, 256, std::vector<uint8_t>(256, 0));   // completion counters of the heads (WGPH > 1): the kernel leaves them at 0

    const uint32_t wgph = g.wgph, chain = g.chain;
    p.parity_calls = 1;
    p.barrier_between_launches = true;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned call) {
      (void)call;
      std::vector<Launch> out;
      PC pc{};
      pc.ring = a[B_RING]; pc.z = a[B_Z]; pc.ba = a[B_BA];
      pc.convw = a[B_W]; pc.ssm_a = a[B_W] + kOffA; pc.dtb = a[B_W] + kOffDtb; pc.nrm = a[B_W] + kOffNrm;
      pc.state = a[B_STATE];
      pc.sout = g.inplace ? a[B_STATE] : a[B_SOUT];
      pc.oq = a[B_OQ]; pc.od = a[B_OD]; pc.os = a[B_OS]; pc.ofl = a[B_OFL]; pc.oraw = a[B_ORAW];
      pc.store = 0; pc.replay = 0; pc.ctrl = a[B_CTRL];
      pc.dbg = a[B_DBG];
      pc.ring_len = kRingLen; pc.ring_stride = g.rstride; pc.z_stride = kZ; pc.ba_stride = kBa;
      pc.decay_min = in.decay_min; pc.l2_eps = kL2Eps; pc.rms_eps = kRmsEps;
      const uint64_t nz = g.nrep ? g.nrep : 0;
      if (g.nrep) {
        // dispatch 1: a window of ncols columns from pw1, state untouched, replay inputs stored; its first nrep columns are "accepted"
        PC w1 = pc;
        w1.pos0 = static_cast<uint32_t>(first_pos);
        w1.flags = 1;
        w1.store = a[B_STORE];
        w1.dbg = 0;
        out.push_back(Launch::make(w1, kH * wgph));
        // dispatch 2: replay the accepted nrep columns, then run the next ncols columns (positions p0 ..) and commit
        PC w2 = pc;
        w2.pos0 = static_cast<uint32_t>(p0);
        w2.replay = a[B_STORE];
        w2.n_replay = g.nrep;
        w2.z = a[B_Z] + nz * kZ * 4;
        w2.ba = a[B_BA] + nz * kBa * 4;
        w2.flags = 0;
        out.push_back(Launch::make(w2, kH * wgph));
        return out;
      }
      for (uint32_t i = 0; i < chain; ++i) {
        PC d = pc;
        d.pos0 = static_cast<uint32_t>(p0) + i;
        d.z = a[B_Z] + uint64_t(i) * kZ * 4;
        d.ba = a[B_BA] + uint64_t(i) * kBa * 4;
        d.flags = g.nocommit ? 1u : 0u;
        if (i + 1 < chain) d.sout = a[B_STATE];        // intermediate dispatches advance the state in place; the last one writes `sout`
        d.store = g.store ? a[B_STORE] : 0;
        out.push_back(Launch::make(d, kH * wgph));
      }
      return out;
    };

    // ---- reference ----
    struct Stash { Blobs expected; std::vector<std::vector<double>> tol; };
    auto stash = std::make_shared<Stash>();
    p.reference = [=](const Blobs& host, unsigned, Reference& out) {
      Inputs r = in;
      r.ring = floats_of(host[B_RING]);
      r.state = floats_of(host[B_STATE]);
      const std::vector<float> zall = floats_of(host[B_Z]), baall = floats_of(host[B_BA]);
      auto zcol = [&](size_t i) { return &zall[i * kZ]; };
      auto bacol = [&](size_t i) { return &baall[i * kBa]; };
      RefOut ro;
      std::vector<const float*> zc, bc;
      if (g.nrep) {
        std::vector<std::pair<int64_t, std::pair<const float*, const float*>>> replay;
        for (uint32_t i = 0; i < g.nrep; ++i) replay.push_back({first_pos + i, {zcol(i), bacol(i)}});
        for (uint32_t i = 0; i < ncols; ++i) { zc.push_back(zcol(g.nrep + i)); bc.push_back(bacol(g.nrep + i)); }
        ro = gdp_reference(r, p0, ncols, zc, bc, replay);
      } else {
        for (uint32_t call = 0; call < chain; ++call) {
          zc.clear(); bc.clear();
          for (uint32_t i = 0; i < ncols; ++i) { zc.push_back(zcol(call + i)); bc.push_back(bacol(call + i)); }   // call `call` reads columns shifted by `call`
          ro = gdp_reference(r, p0 + call, ncols, zc, bc, {});
          if (!g.nocommit) r.state = ro.state;
        }
      }
      if (!g.inplace) {
        if (g.nocommit) out.expected[B_SOUT].assign(kStateFloats * 4, 0xCD);
        else out.expected[B_SOUT] = bytes_of(ro.state);
        out.tol[B_SOUT] = g.nocommit ? std::vector<double>(kStateFloats, 0.0) : ro.stol;
      }
      out.expected[B_OFL] = bytes_of(ro.u);
      out.tol[B_OFL] = ro.utol;
      out.expected[B_DBG] = bytes_of(ro.dbg);
      out.tol[B_DBG] = ro.dtol;
      stash->expected = out.expected;
      stash->tol = out.tol;
    };
    if (!g.inplace) p.checks.push_back(Check{B_SOUT, Elem::F32, g.nocommit ? 1e30 : 1e-6, 0.0});
    p.checks.push_back(Check{B_OFL, Elem::F32, 1e-7, 0.0});
    p.checks.push_back(Check{B_DBG, Elem::F32, 1e-7, 0.0});
    const std::string kind = c.kind;
    p.validate = [=](const Blobs& host, const Blobs& got, unsigned) -> std::string {
      (void)host;
      if (std::getenv("RUE_NCGDP_STATS") != nullptr && !stash->expected.empty()) {
        // per checked buffer: the worst |error| / allowed and the largest |error| (what the report quotes)
        std::string line = strf("nc_gdp_delta stats cols=%u wgph=%u kind=%s pos=%u off=%u chain=%u nrep=%u:", ncols, wgph, kind.c_str(), g.pos, g.off, chain, g.nrep);
        for (size_t b : {size_t(B_SOUT), size_t(B_OFL), size_t(B_DBG)}) {
          if (stash->expected[b].empty() || (b == B_SOUT && g.nocommit)) continue;
          const std::vector<float> e = floats_of(stash->expected[b]), gv = floats_of(got[b]);
          const double abs_tol = b == B_SOUT ? 1e-6 : 1e-7;
          double worst = 0, maxerr = 0;
          for (size_t i = 0; i < e.size(); ++i) {
            const double err = std::fabs(double(gv[i]) - e[i]);
            worst = std::max(worst, err / (abs_tol + stash->tol[b][i]));
            maxerr = std::max(maxerr, err);
          }
          line += strf(" %s worst/tol %.3g maxerr %.3g;", b == B_SOUT ? "state" : (b == B_OFL ? "u" : "taps"), worst, maxerr);
        }
        std::fprintf(stderr, "%s\n", line.c_str());
      }
      const std::vector<float> fl = floats_of(got[B_OFL]);
      const int8_t* q = reinterpret_cast<const int8_t*>(got[B_OQ].data());
      const float* d = reinterpret_cast<const float*>(got[B_OD].data());
      const int32_t* s = reinterpret_cast<const int32_t*>(got[B_OS].data());
      for (uint32_t cidx = 0; cidx < ncols; ++cidx) {
        std::string why;
        if (!act32_valid(&fl[size_t(cidx) * kOut], kOut, q + size_t(cidx) * kOut, d + size_t(cidx) * (kOut / 32), s + size_t(cidx) * (kOut / 16), &why))
          return strf("act32 of column %u: %s", cidx, why.c_str());
      }
      if (kind == "indep" && chain == 1 && !g.nrep) {
        for (uint32_t cidx = 0; cidx < ncols; ++cidx) {
          uint64_t hh = fnv(&q[size_t(cidx) * kOut], kOut);
          hh = fnv(&d[size_t(cidx) * (kOut / 32)], (kOut / 32) * 4, hh);
          hh = fnv(&s[size_t(cidx) * (kOut / 16)], (kOut / 16) * 4, hh);
          hh = fnv(&fl[size_t(cidx) * kOut], size_t(kOut) * 4, hh);
          const std::string m = xcheck(strf("nc_gdp_delta indep wgph=%u rstride=%u logical position %lld", wgph, g.rstride, static_cast<long long>(p0 + cidx)), hh);
          if (!m.empty()) return m;
        }
      }
      if (g.nocommit && !g.inplace) {
        for (uint8_t bb : got[B_SOUT])
          if (bb != 0xCD) return "nocommit: the state output was written";
      }
      return {};
    };
    p.weight_bytes = 2ull * kStateFloats * 4;
    p.note = strf("%u column(s) at position %lld, %u dispatch(es), %u wg/head", ncols, static_cast<long long>(p0), chain, wgph);
    return p;
  };
}
