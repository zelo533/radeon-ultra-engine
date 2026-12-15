// pf_gdn: the Gated DeltaNet layer of a prefill chunk (GLSL: glsl/pf_gdn.comp; maths docs/MODEL.md 4.6; design docs/DESIGN-prefill.md 5).  Three phases in one shader (prep, scan, fin) run as one chain of dispatches per chunk.
//
// Test data: a SEQUENCE of T tokens at absolute positions pos0 .. pos0+T-1: raw merged projection rows [T][12288] (q|k|v 8192, z 4096),
// beta/alpha [T][64], the layer constants, a conv ring with the history before pos0, a state S. `chunk` splits the sequence into
// consecutive chunks of that many tokens (the last one is the tail): the kernels are dispatched chunk by chunk on the same buffers, so
// chunk-size invariance and the state / ring hand-over between chunks are tested by the same reference (the sequential f32 recurrence,
// computed in double, parallel over the 32 heads).
//
// Checks: ring (exact: the raw rows of the last min(T,36) positions, other slots untouched), state, qh, kh, vh, e, beta, kq (the
// scratch the scan consumes; the running products A, IA show in o and the state), o (raw scan output), act32 of the gated norm (custom
// validator: q, d, s against the double reference).
// Shape keys: T, pos0, chunk (0 = T), ph (bit mask 1 prep, 2 scan, 4 fin; default 7 = everything), tap (unused: o is always written and checked),
// cold (raw input is a Weights buffer: cold pool in bench), real (oracle data), layer.
// Big shapes (T = 2048, 4096 + 37) exist only when RUE_PF_BIG is set in the environment: the CPU-only unit test never builds them.
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>

#include "kernels/kernel.hpp"
#include "kernels/support/act32.hpp"
#include "kernels/support/fixtures.hpp"
#include "kernels/defs/attn_common.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;

namespace {
struct PC {
  uint64_t raw, ring, ba, convw, ssm_a, dtb, nrm, state, qh, kh, vh, gate, eg, of, oq, od, os, pad_;
  uint32_t T, pos0, raw_stride, ring_stride, phase, ring_rows, flags, pad0;
};
constexpr uint32_t kRing = 36, kRaw = 12288, kRingStride = 8192;
constexpr size_t kStateFloats = 32 * 128 * 128;
constexpr size_t kOffA = 131072, kOffDtb = 131072 + 256, kOffNrm = 131072 + 512, kWBytes = 131072 + 1024;

enum { B_RAW, B_RING, B_BA, B_W, B_STATE, B_QH, B_KH, B_VH, B_GATE, B_EG, B_OF, B_OQ, B_OD, B_OS, B_N };

struct Seq {
  uint32_t T = 0, pos0 = 0;
  std::vector<float> ring0;      // [36][8192]
  std::vector<float> raw;        // [T][12288]
  std::vector<float> ba;         // [T][64]
  std::vector<float> convw, a, dtb, nrm;
  std::vector<float> state0;
};

struct Prep {                    // double precision conv outputs
  std::vector<double> q, k;      // [T][2048] normalised
  std::vector<double> v;         // [T][4096]
  std::vector<double> vabs;      // [T][4096] sum |w x| (cancellation scale)
  std::vector<double> beta, e;   // [T][32]
  std::vector<float> qh, kh, vh, gate, kq, eg;   // gate: [T][32][2] (beta, e) as floats; kq [T][16]; eg [T][32] (e)
};

struct SeqRef {
  std::vector<float> o, u, umax;       // [T][4096], [T][4096], [T][128] (max |u| of the block)
  std::vector<double> otol, utol, umtol;
  std::vector<float> state, ring;
};

double ring_at(const Seq& s, int64_t p, size_t ch) {
  return p < 0 ? 0.0 : static_cast<double>(s.ring0[(static_cast<size_t>(p) % kRing) * kRingStride + ch]);
}
double raw_at(const Seq& s, int64_t t, size_t ch) {   // chunk-relative token t (negative: ring)
  return t >= 0 ? static_cast<double>(s.raw[static_cast<size_t>(t) * kRaw + ch]) : ring_at(s, static_cast<int64_t>(s.pos0) + t, ch);
}

void parallel_for(size_t n, const std::function<void(size_t)>& f) {
  const size_t nt = std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), n);
  std::vector<std::thread> th;
  std::atomic<size_t> next{0};
  for (size_t i = 0; i < nt; ++i)
    th.emplace_back([&] {
      for (size_t j; (j = next.fetch_add(1)) < n;) f(j);
    });
  for (auto& t : th) t.join();
}

Prep prep_ref(const Seq& s) {
  Prep p;
  const size_t T = s.T;
  p.q.assign(T * 2048, 0); p.k.assign(T * 2048, 0); p.v.assign(T * 4096, 0); p.vabs.assign(T * 4096, 0);
  p.beta.assign(T * 32, 0); p.e.assign(T * 32, 0);
  p.qh.assign(T * 2048, 0); p.kh.assign(T * 2048, 0); p.vh.assign(T * 4096, 0); p.gate.assign(T * 64, 0); p.kq.assign(T * 16, 0); p.eg.assign(T * 32, 0);
  parallel_for(T, [&](size_t t) {
    std::vector<double> x(8192);
    for (size_t ch = 0; ch < 8192; ++ch) {
      double acc = 0, aa = 0;
      for (int k = 0; k < 4; ++k) {
        const double w = static_cast<double>(s.convw[ch * 4 + k]) * raw_at(s, static_cast<int64_t>(t) - 3 + k, ch);
        acc += w; aa += std::fabs(w);
      }
      x[ch] = silu_d(acc);
      if (ch >= 4096) { p.v[t * 4096 + ch - 4096] = x[ch]; p.vabs[t * 4096 + ch - 4096] = aa; p.vh[t * 4096 + ch - 4096] = static_cast<float>(x[ch]); }
    }
    for (int g = 0; g < 16; ++g) {
      double sq = 0, sk = 0;
      for (int i = 0; i < 128; ++i) { sq += x[g * 128 + i] * x[g * 128 + i]; sk += x[2048 + g * 128 + i] * x[2048 + g * 128 + i]; }
      const double iq = 1.0 / std::sqrt(sq + 1e-6), ik = 1.0 / std::sqrt(sk + 1e-6);
      double kqd = 0;
      for (int i = 0; i < 128; ++i) {
        const double qv = x[g * 128 + i] * iq, kv = x[2048 + g * 128 + i] * ik;
        p.q[t * 2048 + g * 128 + i] = qv; p.k[t * 2048 + g * 128 + i] = kv;
        p.qh[t * 2048 + g * 128 + i] = static_cast<float>(qv); p.kh[t * 2048 + g * 128 + i] = static_cast<float>(kv);
        kqd += qv * kv;
      }
      p.kq[t * 16 + g] = static_cast<float>(kqd);
    }
    for (int h = 0; h < 32; ++h) {
      const double beta = sigmoid_d(static_cast<double>(s.ba[t * 64 + h]));
      const double a = static_cast<double>(s.ba[t * 64 + 32 + h]) + static_cast<double>(s.dtb[h]);
      const double sp = a > 20.0 ? a : std::log1p(std::exp(a));
      const double e = std::exp(sp * static_cast<double>(s.a[h]));
      p.beta[t * 32 + h] = beta; p.e[t * 32 + h] = e;
      p.gate[t * 64 + h * 2] = static_cast<float>(beta); p.gate[t * 64 + h * 2 + 1] = static_cast<float>(e); p.eg[t * 32 + h] = static_cast<float>(e);
    }
  });
  return p;
}

SeqRef scan_ref(const Seq& s, const Prep& p) {
  SeqRef r;
  const size_t T = s.T;
  r.o.assign(T * 4096, 0); r.u.assign(T * 4096, 0); r.umax.assign(T * 128, 0);
  r.otol.assign(T * 4096, 0); r.utol.assign(T * 4096, 0); r.umtol.assign(T * 128, 0);
  r.state.assign(kStateFloats, 0);
  std::vector<double> oabs(T * 4096, 0.0);
  parallel_for(32, [&](size_t h) {
    const size_t kh = h & 15;
    std::vector<double> S(128 * 128);
    for (size_t i = 0; i < S.size(); ++i) S[i] = static_cast<double>(s.state0[h * 128 * 128 + i]);
    for (size_t t = 0; t < T; ++t) {
      const double e = p.e[t * 32 + h], beta = p.beta[t * 32 + h];
      const double* kk = &p.k[t * 2048 + kh * 128];
      const double* qq = &p.q[t * 2048 + kh * 128];
      for (int j = 0; j < 128; ++j) {
        double* sj = &S[static_cast<size_t>(j) * 128];
        double kv = 0;
        for (int i = 0; i < 128; ++i) { sj[i] *= e; kv += sj[i] * kk[i]; }
        const double d = (p.v[t * 4096 + h * 128 + j] - kv) * beta;
        double ov = 0, oa = 0;
        for (int i = 0; i < 128; ++i) { sj[i] += kk[i] * d; ov += sj[i] * qq[i]; oa += std::fabs(sj[i] * qq[i]); }
        r.o[t * 4096 + h * 128 + j] = static_cast<float>(ov * 0.08838834764831845);
        oabs[t * 4096 + h * 128 + j] = oa * 0.08838834764831845;
      }
    }
    for (size_t i = 0; i < S.size(); ++i) r.state[h * 128 * 128 + i] = static_cast<float>(S[i]);
  });
  // gated norm in double from the double o (recomputed values are stored as floats; the double copy is what the norm uses)
  parallel_for(T * 32, [&](size_t th) {
    const size_t t = th / 32, h = th % 32;
    double ss = 0;
    for (int j = 0; j < 128; ++j) { const double o = static_cast<double>(r.o[t * 4096 + h * 128 + j]); ss += o * o; }
    const double scale = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
    double u[128];
    double umaxh[4] = {0, 0, 0, 0};
    for (int j = 0; j < 128; ++j) {
      const double zz = static_cast<double>(s.raw[t * kRaw + 8192 + h * 128 + j]);
      u[j] = static_cast<double>(r.o[t * 4096 + h * 128 + j]) * scale * static_cast<double>(s.nrm[j]) * sigmoid_d(zz);
      umaxh[j / 32] = std::max(umaxh[j / 32], std::fabs(u[j]));
    }
    double ummax = 0;
    for (int b = 0; b < 4; ++b) ummax = std::max(ummax, umaxh[b]);
    for (int j = 0; j < 128; ++j) {
      r.u[t * 4096 + h * 128 + j] = static_cast<float>(u[j]);
      r.otol[t * 4096 + h * 128 + j] = 2e-5 * std::fabs(static_cast<double>(r.o[t * 4096 + h * 128 + j])) + 5e-6 * oabs[t * 4096 + h * 128 + j] + 1e-7;
      r.utol[t * 4096 + h * 128 + j] = 1.5e-5 * (std::fabs(u[j]) + 0.2 * ummax) + 3e-6 * oabs[t * 4096 + h * 128 + j] * scale * std::fabs(static_cast<double>(s.nrm[j]));
    }
    for (int b = 0; b < 4; ++b) {
      r.umax[t * 128 + h * 4 + b] = static_cast<float>(umaxh[b]);
      double mt = 0;
      for (int i = 0; i < 32; ++i) mt = std::max(mt, r.utol[t * 4096 + h * 128 + b * 32 + i]);
      r.umtol[t * 128 + h * 4 + b] = mt;
    }
  });
  // the ring after the sequence
  r.ring = s.ring0;
  const uint32_t rows = std::min<uint32_t>(s.T, kRing);
  for (uint32_t i = 0; i < rows; ++i) {
    const uint32_t tt = s.T - rows + i;
    const uint32_t slot = (s.pos0 + tt) % kRing;
    std::memcpy(&r.ring[static_cast<size_t>(slot) * kRingStride], &s.raw[static_cast<size_t>(tt) * kRaw], kRingStride * 4);
  }
  return r;
}

// ---- data generation (keyed by absolute position, like gdn_delta) ----
void make_raw_row(uint64_t seed, int64_t p, bool adv, float* dst) {     // 12288 floats: q|k|v then z
  Rng rng(mix(mix(seed, 0x11), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 8192; ++i) {
    double x = rng.normal() * 1.2;
    if (adv && (rng.u32() & 15) == 0) x *= 25.0;
    if (adv && (rng.u32() % 97) == 0) x = 0;
    dst[i] = static_cast<float>(x);
  }
  if (adv && (p % 5) == 2) std::fill(dst, dst + 2048, 0.f);
  Rng rz(mix(mix(seed, 0x22), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 4096; ++i) dst[8192 + i] = static_cast<float>(rz.normal() * (adv ? 12.0 : 2.0));
}
void make_ba(uint64_t seed, int64_t p, bool adv, float* dst) {
  Rng rng(mix(mix(seed, 0x33), static_cast<uint64_t>(p + 1000)));
  for (int i = 0; i < 64; ++i) dst[i] = static_cast<float>(rng.normal() * 2.0);
  if (adv)
    for (int h = 0; h < 32; ++h) {
      switch ((h + p) % 6) {
        case 0: dst[h] = 40.f; dst[32 + h] = -40.f; break;
        case 1: dst[h] = -40.f; dst[32 + h] = 60.f; break;
        case 2: dst[32 + h] = 25.f; break;
        case 3: dst[32 + h] = -100.f; break;
        default: break;
      }
    }
}

Seq make_seq(uint32_t T, uint32_t pos0, bool adv, uint64_t seed) {
  Seq s;
  s.T = T; s.pos0 = pos0;
  Rng wr(mix(seed, 0x57));
  s.convw.resize(8192 * 4);
  for (auto& x : s.convw) x = static_cast<float>(wr.normal() * (adv ? 1.5 : 0.6));
  s.a.resize(32); s.dtb.resize(32);
  for (int h = 0; h < 32; ++h) {
    s.a[h] = -static_cast<float>(std::exp(wr.uniform(-2.0, 2.7)));
    s.dtb[h] = static_cast<float>(wr.normal() * 0.5);
  }
  s.nrm.resize(128);
  for (auto& x : s.nrm) x = static_cast<float>(std::fabs(1.0 + 0.3 * wr.normal()));
  s.ring0.assign(static_cast<size_t>(kRing) * kRingStride, 0.f);
  std::vector<float> row(kRaw);
  for (int64_t p = std::max<int64_t>(0, static_cast<int64_t>(pos0) - 36); p < pos0; ++p) {
    make_raw_row(seed, p, adv, row.data());
    std::memcpy(&s.ring0[(static_cast<size_t>(p) % kRing) * kRingStride], row.data(), kRingStride * 4);
  }
  s.raw.resize(static_cast<size_t>(T) * kRaw);
  s.ba.resize(static_cast<size_t>(T) * 64);
  for (uint32_t t = 0; t < T; ++t) {
    make_raw_row(seed, static_cast<int64_t>(pos0) + t, adv, &s.raw[static_cast<size_t>(t) * kRaw]);
    make_ba(seed, static_cast<int64_t>(pos0) + t, adv, &s.ba[static_cast<size_t>(t) * 64]);
  }
  s.state0.resize(kStateFloats);
  Rng sr(mix(seed, 0x44));
  for (auto& x : s.state0) x = static_cast<float>(sr.normal() * 0.3);
  if (adv) for (size_t i = 0; i < s.state0.size(); i += 97) s.state0[i] = (i & 1) ? 50.f : -50.f;
  return s;
}

struct Cached {
  Seq seq;
  Prep prep;
  SeqRef ref;
  bool have_ref = false;
};
std::mutex g_mu;
std::map<std::string, std::shared_ptr<Cached>> g_cache;
std::shared_ptr<Cached> get_seq(const std::string& key, const std::function<Seq()>& mk) {
  std::lock_guard<std::mutex> lk(g_mu);
  auto it = g_cache.find(key);
  if (it != g_cache.end()) return it->second;
  auto c = std::make_shared<Cached>();
  c->seq = mk();
  c->prep = prep_ref(c->seq);
  if (g_cache.size() > 3) g_cache.clear();      // keep memory bounded (big shapes are hundreds of MB)
  g_cache[key] = c;
  return c;
}
const SeqRef& get_ref(const std::shared_ptr<Cached>& c) {
  std::lock_guard<std::mutex> lk(g_mu);
  if (!c->have_ref) { c->ref = scan_ref(c->seq, c->prep); c->have_ref = true; }
  return c->ref;
}
}  // namespace

RUE_KERNEL(pf_gdn) {
  k.doc = "prefill Gated DeltaNet chunk: conv+L2+gates+running decay products (prep), sequential delta rule with state in registers, lazy scaling (scan), gated norm -> act32 + conv ring (fin)";
  k.spec_axis("wg", 0, {32, 64, 128, 256, 288, 320, 352, 384, 416, 448, 480, 512}, 256);
  k.spec_axis("lpc", 2, {2, 4, 8, 16}, 8);
  k.spec_axis("tb", 3, {8, 16}, 16);
  k.spec_axis("tpt", 4, {16, 32}, 16);
  k.spec_axis("lazy", 6, {0, 1}, 1);
  k.spec_axis("cc", 7, {1, 2, 4}, 1);
  k.spec_axis("vmode", 8, {0, 1}, 1);
  k.spec_axis("unr", 9, {1, 2, 4}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) {
    const int64_t wg = v.get("wg"), lpc = v.get("lpc"), cpg = wg / lpc * v.get("cc");
    return wg % lpc == 0 && cpg % 4 == 0 && cpg <= 128 && v.get("tpt") % v.get("tb") == 0 && (128 % cpg == 0 || v.get("cc") == 1);
  };
  auto shp = [](int64_t T, int64_t pos0, int64_t chunk) { return Params{{"T", T}, {"pos0", pos0}, {"chunk", chunk}, {"ph", 7}, {"tap", 1}}; };
  for (int T : {1, 2, 3, 5, 17}) k.parity_shapes.push_back(shp(T, 0, 0));
  for (int T : {1, 4, 16, 37, 70}) k.parity_shapes.push_back(shp(T, 100, 0));
  k.parity_shapes.push_back(shp(70, 100, 16));      // 16,16,16,16,6: hand-over between chunks, a tail
  k.parity_shapes.push_back(shp(70, 100, 37));      // 37-token first chunk, 33-token tail
  k.parity_shapes.push_back(shp(40, 0, 32));
  if (std::getenv("RUE_PF_BIG")) {
    k.parity_shapes.push_back(shp(2048, 100, 0));
    k.parity_shapes.push_back(shp(2048, 100, 512));
    k.parity_shapes.push_back(shp(2048, 0, 512));
    k.parity_shapes.push_back(shp(4096 + 37, 100, 0));
    k.parity_shapes.push_back(shp(4096 + 37, 100, 2048));
    k.parity_shapes.push_back(shp(4096 + 37, 100, 1024));
    k.parity_shapes.push_back(shp(4096 + 37, 100, 512));
  }
  if (have_real())
    for (int layer : {0, 1, 2, 4, 5, 6, 8, 12, 17, 22, 29, 33, 38}) {
      Params s = shp(4, 0, 0);
      s.set("real", 1).set("layer", layer);
      k.parity_shapes.push_back(s);
    }
  auto bshp = [](int64_t T, int64_t ph, int64_t cold, int64_t chunk) { return Params{{"T", T}, {"pos0", 100}, {"chunk", chunk}, {"ph", ph}, {"tap", 0}, {"cold", cold}}; };
  k.bench_shapes = {bshp(2048, 7, 1, 0), bshp(2048, 1, 1, 0), bshp(2048, 2, 1, 0), bshp(2048, 4, 1, 0), bshp(512, 7, 1, 0), bshp(4096, 7, 1, 0)};
  k.kinds = {"random", "adversarial"};

  k.generate = [](const GenCtx& c) {
    const uint32_t T = c.shape.u32("T"), pos0 = c.shape.u32("pos0");
    const uint32_t chunk = c.shape.get("chunk", 0) ? c.shape.u32("chunk") : T;
    const uint32_t ph = static_cast<uint32_t>(c.shape.get("ph", 7));
    const bool cold = c.shape.get("cold", 0) != 0;
    const uint32_t wgs_override = static_cast<uint32_t>(c.shape.get("wgs", 0));   // bench only: launch this many scan workgroups (a partial result)
    const bool real = c.shape.get("real", 0) != 0;
    const uint32_t dbgflags = static_cast<uint32_t>(c.shape.get("dbg", 0));   // bench only: 1 skip the act32 epilogue, 2 skip the batch prologue, 4 skip the token loop
    const uint32_t layer = static_cast<uint32_t>(c.shape.get("layer", 0));
    const bool adv = c.kind == "adversarial";
    const uint64_t seed = hash_str(c.kind) ^ 0xB7B7;
    const uint32_t wg = c.variant.u32("wg"), lpc = c.variant.u32("lpc"), cpg = wg / lpc * c.variant.u32("cc"), tpt = c.variant.u32("tpt"), tbv = c.variant.u32("tb");
    const std::string key = strf("%s|%u|%u|%d|%u", c.kind.c_str(), T, pos0, real ? 1 : 0, layer);
    std::vector<std::vector<float>> real_q, real_k, real_beta, real_g, real_o, real_final;
    std::vector<float> real_state;
    auto cs = get_seq(key, [&]() {
      Seq s = make_seq(T, pos0, adv, seed);
      if (real) {
        const auto& mf = model_file();
        auto tf = [&](const char* nm, size_t n) {
          const auto& t = mf.get(strf("blk.%u.%s", layer, nm));
          if (t.type != gguf::Type::F32 || t.n_elements() != n) fail("blk.%u.%s: not F32 x %zu", layer, nm, n);
          std::vector<float> v(n);
          std::memcpy(v.data(), t.data, n * 4);
          return v;
        };
        s.convw = tf("ssm_conv1d.weight", 8192 * 4); s.a = tf("ssm_a", 32); s.dtb = tf("ssm_dt.bias", 32); s.nrm = tf("ssm_norm.weight", 128);
        OracleSet os(oracle_root() + "/acts/short24");
        const std::string L = strf("-%u", layer);
        for (uint32_t i = 0; i < T; ++i) {
          std::vector<float> qkvz = os.load_f32(os.get(static_cast<int>(i), "linear_attn_qkvz" + L));
          std::memcpy(&s.raw[static_cast<size_t>(i) * kRaw], qkvz.data(), kRaw * 4);
          std::vector<float> ba = os.load_f32(os.get(static_cast<int>(i), "beta_alpha" + L));
          std::memcpy(&s.ba[static_cast<size_t>(i) * 64], ba.data(), 64 * 4);
        }
        std::fill(s.state0.begin(), s.state0.end(), 0.f);
      }
      return s;
    });
    if (real) {
      OracleSet os(oracle_root() + "/acts/short24");
      const std::string L = strf("-%u", layer);
      for (uint32_t i = 0; i < T; ++i) {
        const int pos = static_cast<int>(i);
        real_q.push_back(os.load_f32(os.get(pos, "q_conv_predelta" + L)));
        real_k.push_back(os.load_f32(os.get(pos, "k_conv_predelta" + L)));
        real_beta.push_back(os.load_f32(os.get(pos, "beta_sigmoid" + L)));
        real_g.push_back(os.load_f32(os.get(pos, "gate" + L)));
        real_o.push_back(os.load_f32(os.get(pos, "attn_output" + L)));
        real_final.push_back(os.load_f32(os.get(pos, "final_output" + L)));
      }
      const int pos = static_cast<int>(T) - 1;
      const OracleNode& q0 = os.get(pos, "linear_attn_qkvz" + L);
      const OracleNode& fo = os.get(pos, "final_output" + L);
      const OracleNode* gdn = nullptr;
      for (const OracleNode& n : os.nodes())
        if (n.pos == pos && n.op == "GATED_DELTA_NET" && n.ord > q0.ord && n.ord < fo.ord) gdn = &n;
      if (!gdn) fail("oracle: no GATED_DELTA_NET node for layer %u", layer);
      std::vector<float> all = os.load_f32(*gdn);
      real_state.assign(all.begin() + 4096, all.end());
    }
    const Seq& s = cs->seq;

    Problem p;
    auto add = [&](const char* name, Role role, size_t bytes, std::vector<uint8_t> init = {}) {
      BufferSpec b;
      b.name = name; b.role = role; b.bytes = bytes; b.init = std::move(init);
      p.bufs.push_back(std::move(b));
    };
    add("raw", cold ? Role::Weights : Role::Input, static_cast<size_t>(T) * kRaw * 4, bytes_of(s.raw));
    add("ring", Role::Output, static_cast<size_t>(kRing) * kRingStride * 4, bytes_of(s.ring0));
    add("ba", Role::Input, static_cast<size_t>(T) * 64 * 4, bytes_of(s.ba));
    {
      std::vector<uint8_t> wb(kWBytes, 0);
      put(wb, 0, s.convw.data(), s.convw.size());
      put(wb, kOffA, s.a.data(), 32);
      put(wb, kOffDtb, s.dtb.data(), 32);
      put(wb, kOffNrm, s.nrm.data(), 128);
      add("wts", Role::Input, kWBytes, wb);
    }
    add("state", Role::Output, kStateFloats * 4, bytes_of(s.state0));
    const bool havep = (ph & 1) != 0;
    // gate4 [T][32][4] = (beta, A, IA, kq) for a run without the prep phase: the running products of e in groups of TB tokens (chunk relative)
    std::vector<float> gate4;
    if (!havep) {
      gate4.assign(static_cast<size_t>(T) * 128, 0.f);
      for (uint32_t c0 = 0; c0 < T; c0 += chunk) {
        const uint32_t n = std::min(chunk, T - c0);
        for (uint32_t h = 0; h < 32; ++h) {
          float A = 1.f;
          for (uint32_t i = 0; i < n; ++i) {
            const size_t t = c0 + i;
            if (i % tbv == 0) A = 1.f;
            A *= cs->prep.eg[t * 32 + h];
            gate4[(t * 32 + h) * 4 + 0] = cs->prep.gate[t * 64 + h * 2];
            gate4[(t * 32 + h) * 4 + 1] = A;
            gate4[(t * 32 + h) * 4 + 2] = 1.0f / A;
            gate4[(t * 32 + h) * 4 + 3] = cs->prep.kq[t * 16 + (h & 15)];
          }
        }
      }
    }
    add("qh", Role::Output, static_cast<size_t>(T) * 2048 * 4, havep ? std::vector<uint8_t>{} : bytes_of(cs->prep.qh));
    add("kh", Role::Output, static_cast<size_t>(T) * 2048 * 4, havep ? std::vector<uint8_t>{} : bytes_of(cs->prep.kh));
    add("vh", Role::Output, static_cast<size_t>(T) * 4096 * 4, havep ? std::vector<uint8_t>{} : bytes_of(cs->prep.vh));
    add("gate", Role::Output, static_cast<size_t>(T) * 128 * 4, havep ? std::vector<uint8_t>{} : bytes_of(gate4));
    add("eg", Role::Output, static_cast<size_t>(T) * 32 * 4, havep ? std::vector<uint8_t>{} : bytes_of(cs->prep.eg));
    {
      std::vector<uint8_t> oinit;
      if ((ph & 2) == 0) {        // fin alone: a plausible o
        std::vector<float> of(static_cast<size_t>(T) * 4096);
        Rng orng(mix(seed, 0x99));
        for (auto& x : of) x = static_cast<float>(orng.normal() * 0.7);
        oinit = bytes_of(of);
      }
      add("of", Role::Output, static_cast<size_t>(T) * 4096 * 4, oinit);
    }
    add("oq", Role::Output, static_cast<size_t>(T) * 4096);
    add("od", Role::Output, static_cast<size_t>(T) * 128 * 4);
    add("os", Role::Output, static_cast<size_t>(T) * 256 * 4);

    const uint32_t cwg = wg;
    p.barrier_between_launches = true;
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      std::vector<Launch> out;
      for (uint32_t c0 = 0; c0 < T; c0 += chunk) {
        const uint32_t n = std::min(chunk, T - c0);
        PC pc{};
        pc.raw = a[B_RAW] + static_cast<uint64_t>(c0) * kRaw * 4;
        pc.ring = a[B_RING];
        pc.ba = a[B_BA] + static_cast<uint64_t>(c0) * 64 * 4;
        pc.convw = a[B_W]; pc.ssm_a = a[B_W] + kOffA; pc.dtb = a[B_W] + kOffDtb; pc.nrm = a[B_W] + kOffNrm;
        pc.state = a[B_STATE];
        pc.qh = a[B_QH] + static_cast<uint64_t>(c0) * 2048 * 4;
        pc.kh = a[B_KH] + static_cast<uint64_t>(c0) * 2048 * 4;
        pc.vh = a[B_VH] + static_cast<uint64_t>(c0) * 4096 * 4;
        pc.gate = a[B_GATE] + static_cast<uint64_t>(c0) * 128 * 4;
        pc.eg = a[B_EG] + static_cast<uint64_t>(c0) * 32 * 4;
        pc.of = a[B_OF] + static_cast<uint64_t>(c0) * 4096 * 4;
        pc.oq = a[B_OQ] + static_cast<uint64_t>(c0) * 4096;
        pc.od = a[B_OD] + static_cast<uint64_t>(c0) * 128 * 4;
        pc.os = a[B_OS] + static_cast<uint64_t>(c0) * 256 * 4;
        pc.T = n; pc.pos0 = pos0 + c0; pc.raw_stride = kRaw; pc.ring_stride = kRingStride;
        pc.ring_rows = std::min<uint32_t>(n, kRing);
        pc.flags = dbgflags;
        if (ph & 1) { pc.phase = 0; out.push_back(Launch::make(pc, 16, (n + tpt - 1) / tpt)); }
        if (ph & 2) { pc.phase = 1; out.push_back(Launch::make(pc, wgs_override ? wgs_override : (4096 + cpg - 1) / cpg)); }
        if (ph & 4) { pc.phase = 2; out.push_back(Launch::make(pc, (n * 32 + cwg / 32 - 1) / (cwg / 32) + (pc.ring_rows * 2048 + cwg - 1) / cwg)); }
      }
      return out;
    };

    if (ph == 7) {
      p.reference = [=](const Blobs&, unsigned, Reference& out) {
        const SeqRef& r = get_ref(cs);
        const Prep& pr = cs->prep;
        out.expected[B_RING] = bytes_of(r.ring);
        out.tol[B_RING].assign(r.ring.size(), 0.0);
        out.expected[B_STATE] = bytes_of(r.state);
        out.tol[B_STATE].resize(kStateFloats);
        // the state error scales with the largest value of its head column (float rounding of a long recurrence)
        for (size_t i = 0; i < kStateFloats; ++i) out.tol[B_STATE][i] = 2e-5 * (std::fabs(static_cast<double>(r.state[i])) + 0.02);
        out.expected[B_QH] = bytes_of(pr.qh);
        out.expected[B_KH] = bytes_of(pr.kh);
        out.expected[B_VH] = bytes_of(pr.vh);
        out.expected[B_EG] = bytes_of(pr.eg);
        out.tol[B_QH].resize(pr.qh.size()); out.tol[B_KH].resize(pr.kh.size());
        for (size_t i = 0; i < pr.qh.size(); ++i) { out.tol[B_QH][i] = 3e-6 * (std::fabs(static_cast<double>(pr.qh[i])) + 0.02); out.tol[B_KH][i] = 3e-6 * (std::fabs(static_cast<double>(pr.kh[i])) + 0.02); }
        out.tol[B_VH].resize(pr.vh.size());
        for (size_t i = 0; i < pr.vh.size(); ++i) out.tol[B_VH][i] = 3e-6 * std::fabs(static_cast<double>(pr.vh[i])) + 2e-6 * pr.vabs[i] + 1e-30;
        out.tol[B_EG].resize(pr.eg.size());
        for (size_t i = 0; i < pr.eg.size(); ++i) {
          const double e = static_cast<double>(pr.eg[i]);
          out.tol[B_EG][i] = (3e-6 + 2e-6 * std::fabs(std::log(std::max(e, 1e-300)))) * e + 1e-30;
        }
        out.expected[B_OF] = bytes_of(r.o); out.tol[B_OF] = r.otol;
      };
      p.checks = {Check{B_RING, Elem::F32, 0.0, 0.0}, Check{B_STATE, Elem::F32, 1e-6, 0.0}, Check{B_QH, Elem::F32, 1e-7, 0.0}, Check{B_KH, Elem::F32, 1e-7, 0.0},
                  Check{B_EG, Elem::F32, 1e-30, 0.0}, Check{B_OF, Elem::F32, 1e-7, 0.0}};
      if (c.variant.u32("vmode") == 0) p.checks.push_back(Check{B_VH, Elem::F32, 1e-7, 0.0});     // vmode 1: the scan convolves v itself, vh is not written
      const bool tag_real = real;
      const bool tag_real_unused = real;
      const std::string vkey = c.variant.str();
      p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
        // chunk-size invariance, bit for bit: the same sequence (kind, T, pos0, variant) cut into different chunks must give identical words
        // (act32 words, d, s, raw o, final state, ring). The scan is sequential per token and every reduction is per token, so the chunking cannot change a bit.
        // (with lazy scaling the batches are chunk relative: the claim holds when the chunk is a multiple of TB)
        if (!tag_real_unused && chunk % tbv == 0) {
          uint64_t hh = fnv(got[B_OQ].data(), got[B_OQ].size());
          hh = fnv(got[B_OD].data(), got[B_OD].size(), hh);
          hh = fnv(got[B_OS].data(), got[B_OS].size(), hh);
          hh = fnv(got[B_STATE].data(), got[B_STATE].size(), hh);
          hh = fnv(got[B_RING].data(), got[B_RING].size(), hh);
          hh = fnv(got[B_OF].data(), got[B_OF].size(), hh);
          const std::string m = xcheck(strf("pf_gdn %s T=%u pos0=%u %s", c.kind.c_str(), T, pos0, vkey.c_str()), hh);
          if (!m.empty()) return m + strf(" (chunk %u)", chunk);
        }
        const SeqRef& r = get_ref(cs);
        {   // beta and kq of the gate array (A and IA are internal: they show in o and the state)
          const std::vector<float> gt = floats_of(got[B_GATE]);
          for (uint32_t t = 0; t < T; ++t)
            for (uint32_t h = 0; h < 32; ++h) {
              const double be = cs->prep.gate[static_cast<size_t>(t) * 64 + h * 2], kqe = cs->prep.kq[static_cast<size_t>(t) * 16 + (h & 15)];
              const double gb = gt[(static_cast<size_t>(t) * 32 + h) * 4], gk = gt[(static_cast<size_t>(t) * 32 + h) * 4 + 3];
              if (std::fabs(gb - be) > 3e-6 * std::fabs(be) + 1e-30) return strf("token %u head %u: beta %.9g vs %.9g", t, h, gb, be);
              if (std::fabs(gk - kqe) > 5e-6) return strf("token %u head %u: kq %.9g vs %.9g", t, h, gk, kqe);
            }
        }
        const int8_t* q = reinterpret_cast<const int8_t*>(got[B_OQ].data());
        const float* d = reinterpret_cast<const float*>(got[B_OD].data());
        const int32_t* sm = reinterpret_cast<const int32_t*>(got[B_OS].data());
        double worst_q = 0, worst_d = 0;
        for (uint32_t t = 0; t < T; ++t)
          for (uint32_t hb = 0; hb < 128; ++hb) {
            const size_t fb = static_cast<size_t>(t) * 128 + hb;
            const double dd = d[fb];
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[fb * 32 + i];
            if (sm[2 * fb] != s0 || sm[2 * fb + 1] != s1) return strf("token %u block %u: half sums do not match q", t, hb);
            const double um = r.umax[fb], tolm = r.umtol[fb];
            const double derr = std::fabs(dd * 127.0 - um);
            worst_d = std::max(worst_d, derr / (um + 1e-30));
            if (derr > tolm + 2e-5 * um) return strf("token %u block %u: d*127 = %.9g, reference max |u| = %.9g (tolerance %.3g)", t, hb, dd * 127.0, um, tolm + 2e-5 * um);
            for (int i = 0; i < 32; ++i) {
              const size_t e = static_cast<size_t>(t) * 4096 + hb * 32 + i;
              const double err = std::fabs(static_cast<double>(q[fb * 32 + i]) * dd - static_cast<double>(r.u[e]));
              const double allow = 0.5 * dd * 1.002 + r.utol[e] + 1e-30;
              worst_q = std::max(worst_q, (err - 0.5 * dd) / (um + 1e-30));
              if (err > allow) return strf("token %u block %u element %d: q = %d * d = %.9g vs reference u = %.9g (allowed %.3g)", t, hb, i, q[fb * 32 + i], err, static_cast<double>(r.u[e]), allow);
            }
          }
        (void)worst_q; (void)worst_d;
        if (tag_real) {
          auto cmp = [&](const char* nm, const float* a, const float* b, size_t n, double rel) -> std::string {
            double mx = 0;
            for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(static_cast<double>(b[i])));
            for (size_t i = 0; i < n; ++i)
              if (std::fabs(static_cast<double>(a[i]) - b[i]) > rel * mx) return strf("oracle %s[%zu]: got %.9g oracle %.9g (max |oracle| %.4g, tolerance %.2g of max)", nm, i, static_cast<double>(a[i]), static_cast<double>(b[i]), mx, rel);
            return {};
          };
          const std::vector<float> qh = floats_of(got[B_QH]), kh = floats_of(got[B_KH]), gt = floats_of(got[B_GATE]), egv = floats_of(got[B_EG]), ob = floats_of(got[B_OF]), st = floats_of(got[B_STATE]);
          for (uint32_t t = 0; t < T; ++t) {
            std::vector<float> be(32), ee(32), eo(32);
            for (int h = 0; h < 32; ++h) { be[h] = gt[(static_cast<size_t>(t) * 32 + h) * 4]; ee[h] = egv[static_cast<size_t>(t) * 32 + h]; eo[h] = std::exp(real_g[t][h]); }
            if (auto m = cmp("q_conv_predelta", &qh[t * 2048], real_q[t].data(), 2048, 1e-5); !m.empty()) return strf("token %u: %s", t, m.c_str());
            if (auto m = cmp("k_conv_predelta", &kh[t * 2048], real_k[t].data(), 2048, 1e-5); !m.empty()) return strf("token %u: %s", t, m.c_str());
            if (auto m = cmp("beta_sigmoid", be.data(), real_beta[t].data(), 32, 1e-5); !m.empty()) return strf("token %u: %s", t, m.c_str());
            if (auto m = cmp("exp(gate)", ee.data(), eo.data(), 32, 1e-5); !m.empty()) return strf("token %u: %s", t, m.c_str());
            if (auto m = cmp("attn_output", &ob[t * 4096], real_o[t].data(), 4096, 2e-4); !m.empty()) return strf("token %u: %s", t, m.c_str());
            std::vector<float> dq(4096);
            for (int b = 0; b < 128; ++b)
              for (int i = 0; i < 32; ++i) dq[b * 32 + i] = static_cast<float>(q[(static_cast<size_t>(t) * 128 + b) * 32 + i] * static_cast<double>(d[static_cast<size_t>(t) * 128 + b]));
            // the act32 output has 1/127 resolution: compare against the oracle's final_output with that slack
            double mx = 0;
            for (float x : real_final[t]) mx = std::max(mx, std::fabs(static_cast<double>(x)));
            for (int i = 0; i < 4096; ++i)
              if (std::fabs(static_cast<double>(dq[i]) - real_final[t][i]) > 0.5 * mx / 127.0 * 1.05 + 2e-4 * mx) return strf("oracle final_output token %u [%d]: act32 %.6g vs %.6g", t, i, static_cast<double>(dq[i]), static_cast<double>(real_final[t][i]));
          }
          if (!real_state.empty())
            if (auto m = cmp("new_state", st.data(), real_state.data(), st.size(), 2e-4); !m.empty()) return m;
        }
        return "";
      };
    } else {
      p.reference = [](const Blobs&, unsigned, Reference&) {};
      p.validate = [](const Blobs&, const Blobs&, unsigned) -> std::string { return ""; };
    }
    p.note = strf("T %u pos0 %u chunk %u ph %u", T, pos0, chunk, ph);
    return p;
  };
}
