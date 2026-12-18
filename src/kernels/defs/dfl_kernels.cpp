// Registrations and CPU references of the DFlash2 drafter kernels (glsl/dfl_*.comp). Docs: src/draft/README-dflash2.md, src/engine/dflash2_gpu.hpp.
//   dfl_rowop      conv / residual / rms norm / act32 glue (one workgroup per row)          dfl_swiglu   act32(silu(gate) * up)
//   dfl_kvwrite    inject: norm + RoPE + f16 of the K / V projections -> ring cells         dfl_tappack  tap rows (a ring) -> act32 of the context rows
//   dfl_attn       block attention partials (ring + provisional rows, causal, window)       dfl_attn_merge  partials -> act32 of the attention output
//   dfl_head       Q6_K shortlist head, lane layout, COLS columns, wave64                   dfl_topk1 / dfl_topk2  top-16 candidates in two levels
//   dfl_selscore   selector pair scores (BF16 tables)                                       dfl_walk   the greedy walk + export
// References are written in double from the definition (not from the shader); tolerances are stated at every check. The act32 outputs are checked by
// dequantisation against the reference values (|q d - v| <= 0.51 d + 1e-6 maxabs, the half sums must equal the sums of q): act32_valid() is too strict
// about d for values the GPU computes in float (3e-7 relative).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

#include "common/common.hpp"
#include "kernels/kernel.hpp"
#include "kernels/defs/mv_host.hpp"
#include "kernels/support/act32.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {

template <class T>
std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
  std::vector<uint8_t> b(v.size() * sizeof(T));
  if (!b.empty()) std::memcpy(b.data(), v.data(), b.size());
  return b;
}
BufferSpec in_buf(const char* name, std::vector<uint8_t> init, Role role = Role::Input) {
  BufferSpec b;
  b.name = name;
  b.role = role;
  b.bytes = init.size();
  b.init = std::move(init);
  return b;
}
BufferSpec out_buf(const char* name, size_t bytes) {
  BufferSpec b;
  b.name = name;
  b.role = Role::Output;
  b.bytes = bytes;
  return b;
}
std::vector<float> normals(Rng& r, size_t n, double scale, double shift = 0) {
  std::vector<float> v(n);
  for (auto& e : v) e = static_cast<float>(r.normal() * scale + shift);
  return v;
}
float f16r(double x) { return f16_to_f32(f32_to_f16(static_cast<float>(x))); }
float bf16_to_f(uint16_t h) { uint32_t b = uint32_t(h) << 16; float f; std::memcpy(&f, &b, 4); return f; }
uint16_t f_to_bf16(float x) { uint32_t b; std::memcpy(&b, &x, 4); b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u; return static_cast<uint16_t>(b >> 16); }

// act32 [n] against reference values: dequantisation error within half a step (+1 % of the step for the GPU's float rounding), sums consistent.
std::string a32_close(const float* v, size_t n, const int8_t* q, const float* d, const int32_t* s, const char* what) {
  for (size_t b = 0; b < n / 32; ++b) {
    double m = 0;
    for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(double(v[32 * b + i])));
    int32_t s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) (i < 16 ? s0 : s1) += q[32 * b + i];
    if (s[2 * b] != s0 || s[2 * b + 1] != s1) return strf("%s: block %zu half sums do not match q", what, b);
    if (m == 0) {
      if (d[b] != 0.0f) return strf("%s: block %zu all zero but d = %g", what, b, double(d[b]));
      continue;
    }
    if (std::fabs(double(d[b]) - m / 127.0) > 1e-5 * m / 127.0 + 1e-30) return strf("%s: block %zu d = %.9g, maxabs / 127 = %.9g", what, b, double(d[b]), m / 127.0);
    for (int i = 0; i < 32; ++i) {
      const double err = std::fabs(double(q[32 * b + i]) * double(d[b]) - double(v[32 * b + i]));
      if (err > 0.51 * double(d[b]) + 1e-6 * m) return strf("%s: block %zu element %d: q %d d %.6g value %.9g (error %.3g steps)", what, b, i, q[32 * b + i], double(d[b]), double(v[32 * b + i]), err / d[b]);
    }
  }
  return "";
}
std::vector<float> to_f(const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); }
const float* fp(const std::vector<uint8_t>& b) { return reinterpret_cast<const float*>(b.data()); }
const uint32_t* up(const std::vector<uint8_t>& b) { return reinterpret_cast<const uint32_t*>(b.data()); }

// ---- ring helpers -------------------------------------------------------------------------------------------------------
// the double RoPE of the drafter (NEOX pairs (i, i + 64), theta = pos * 1e7^(-i/64)) on a 128 vector, in place
void rope128(std::vector<double>& x, int64_t pos) {
  for (int i = 0; i < 64; ++i) {
    const double th = double(pos) * std::pow(1e7, -double(i) / 64.0);
    const double c = std::cos(th), s = std::sin(th);
    const double a = x[i], b = x[i + 64];
    x[i] = a * c - b * s;
    x[i + 64] = a * s + b * c;
  }
}
std::vector<double> rms128(const float* x, const float* gamma) {
  double ss = 0;
  for (int i = 0; i < 128; ++i) ss += double(x[i]) * x[i];
  const double sc = 1.0 / std::sqrt(ss / 128.0 + 1e-6);
  std::vector<double> o(128);
  for (int i = 0; i < 128; ++i) o[i] = double(x[i]) * sc * gamma[i];
  return o;
}

// =============================================================================================================================================================
// dfl_rowop
struct PcRow { uint64_t x, x1, dyn, base, res, gamma, hout, nout, oq, od, os; uint32_t xs, dyns; };
}  // namespace

RUE_KERNEL(dfl_rowop) {
  k.doc = "drafter row glue: [conv(dyn) +] [residual] [rms norm * gamma] -> float rows and / or act32 (one workgroup per row)";
  k.spec_axis("wg", 0, {256, 512, 1024}, 256);   // threads per row: 8, 4 or 2 values each
  k.spec_axis("conv", 1, {0, 1}, 1);
  k.spec_axis("side", 2, {0, 1}, 0);
  k.spec_axis("res", 3, {0, 1}, 0);
  k.spec_axis("norm", 4, {0, 1}, 1);
  k.spec_axis("w_h", 5, {0, 1}, 0);
  k.spec_axis("w_n", 6, {0, 1}, 0);
  k.spec_axis("start", 7, {0, 1}, 0);
  k.spec_axis("rnd", 8, {0, 1}, 0);
  k.spec_axis("a32", 9, {0, 1}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.valid = [](const Params& v, const Params&) {
    const bool conv = v.get("conv"), res = v.get("res"), norm = v.get("norm"), w_h = v.get("w_h"), w_n = v.get("w_n"), start = v.get("start"), rnd = v.get("rnd"), a32 = v.get("a32");
    if (!conv && v.get("side")) return false;
    if (!norm && (w_n || rnd)) return false;
    if (rnd && !w_n) return false;
    if (start && (conv || res)) return false;
    if (!w_h && !w_n && !a32) return false;
    if (!conv && !start && !norm) return false;   // nothing to do
    return true;
  };
  k.parity_shapes = {Params{{"rows", 1}}, Params{{"rows", 3}}, Params{{"rows", 8}}};
  k.bench_shapes = {Params{{"rows", 8}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows");
    const bool conv = c.variant.get("conv"), res = c.variant.get("res"), norm = c.variant.get("norm"), w_h = c.variant.get("w_h"), w_n = c.variant.get("w_n"),
               start = c.variant.get("start"), rnd = c.variant.get("rnd"), a32 = c.variant.get("a32");
    const uint32_t side = c.variant.u32("side");
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    const size_t RD = size_t(rows) * 2048;
    std::vector<float> x = normals(r, RD, adv ? 40.0 : 1.5), x1 = normals(r, 2048, adv ? 40.0 : 1.5), dyn = normals(r, size_t(rows) * 512, 0.4), base = normals(r, 8192, 0.7, 0.3),
                       resv = normals(r, RD, adv ? 30.0 : 1.0), gamma = normals(r, 2048, 0.5, 1.0);
    if (adv) for (size_t i = 0; i < RD; i += 97) x[i] *= 1e4f;
    Problem p;
    p.bufs.push_back(in_buf("x", bytes_of(x)));      // 0
    p.bufs.push_back(in_buf("x1", bytes_of(x1)));    // 1
    p.bufs.push_back(in_buf("dyn", bytes_of(dyn)));  // 2
    p.bufs.push_back(in_buf("base", bytes_of(base)));// 3
    p.bufs.push_back(in_buf("res", bytes_of(resv))); // 4
    p.bufs.push_back(in_buf("gamma", bytes_of(gamma)));   // 5
    p.bufs.push_back(out_buf("hout", RD * 4));       // 6
    p.bufs.push_back(out_buf("nout", RD * 4));       // 7
    p.bufs.push_back(out_buf("oq", RD));             // 8
    p.bufs.push_back(out_buf("od", RD / 8));         // 9
    p.bufs.push_back(out_buf("os", RD / 4));         // 10
    if (w_h) p.checks.push_back(Check{6, Elem::F32, 1e-5, 1e-5});
    if (w_n) p.checks.push_back(Check{7, Elem::F32, 1e-5, rnd ? 9e-3 : 3e-5});
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PcRow pc{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], 2048, 512};
      return std::vector<Launch>{Launch::make(pc, rows)};
    };
    // reference values: v (after conv / residual) and n (after the norm), double
    auto compute = [=](const Blobs& h, std::vector<double>& vv, std::vector<double>& nn) {
      const float* X = fp(h[0]); const float* X1 = fp(h[1]); const float* DY = fp(h[2]); const float* BA = fp(h[3]); const float* RE = fp(h[4]); const float* G = fp(h[5]);
      vv.assign(RD, 0);
      nn.assign(RD, 0);
      for (uint32_t t = 0; t < rows; ++t) {
        for (int i = 0; i < 2048; ++i) {
          double y = start ? (t == 0 ? X[i] : X1[i]) : X[size_t(t) * 2048 + i];
          if (conv) {
            const double w0 = double(DY[size_t(t) * 512 + side * 256 + i / 16]) + BA[i + 2048 * (2 * side)];
            const double w1 = double(DY[size_t(t) * 512 + side * 256 + 128 + i / 16]) + BA[i + 2048 * (1 + 2 * side)];
            y = w0 * X[size_t(t) * 2048 + i] + (t > 0 ? w1 * X[size_t(t - 1) * 2048 + i] : 0.0);
          }
          if (res) y += RE[size_t(t) * 2048 + i];
          vv[size_t(t) * 2048 + i] = y;
        }
        double ss = 0;
        for (int i = 0; i < 2048; ++i) ss += vv[size_t(t) * 2048 + i] * vv[size_t(t) * 2048 + i];
        const double sc = 1.0 / std::sqrt(ss / 2048.0 + 1e-6);
        for (int i = 0; i < 2048; ++i) nn[size_t(t) * 2048 + i] = norm ? vv[size_t(t) * 2048 + i] * sc * G[i] : vv[size_t(t) * 2048 + i];
      }
    };
    p.reference = [=](const Blobs& h, unsigned, Reference& out) {
      std::vector<double> vv, nn;
      compute(h, vv, nn);
      if (w_h) out.expected[6] = bytes_of(to_f(vv));
      if (w_n) {
        std::vector<float> f = to_f(nn);
        if (rnd) for (auto& e : f) e = bf16_to_f(f_to_bf16(e));
        out.expected[7] = bytes_of(f);
      }
    };
    if (a32) {
      p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
        std::vector<double> vv, nn;
        compute(h, vv, nn);
        return a32_close(to_f(nn).data(), RD, reinterpret_cast<const int8_t*>(got[8].data()), fp(got[9]), reinterpret_cast<const int32_t*>(got[10].data()), "act32 of the row result");
      };
    }
    p.weight_bytes = 0;
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcSwi { uint64_t g, u, oq, od, os; uint32_t n_blocks, pad; };
}
RUE_KERNEL(dfl_swiglu) {
  k.doc = "drafter FFN: act32( silu(gate) * up ), COLS rows of 6144";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"cols", 1}}, Params{{"cols", 3}}, Params{{"cols", 8}}};
  k.bench_shapes = {Params{{"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t cols = c.shape.u32("cols"), n = cols * 6144, nb = n / 32;
    const bool adv = c.kind == "adversarial";
    std::vector<float> g = normals(c.rng, n, adv ? 12.0 : 2.5), u = normals(c.rng, n, adv ? 100.0 : 1.0);
    if (adv) for (size_t i = 0; i < n; i += 61) g[i] = -80.0f;   // exp(80) overflows nothing, but x / (1 + e^80) ~ -0
    Problem p;
    p.bufs.push_back(in_buf("g", bytes_of(g)));
    p.bufs.push_back(in_buf("u", bytes_of(u)));
    p.bufs.push_back(out_buf("oq", n));
    p.bufs.push_back(out_buf("od", n / 8));
    p.bufs.push_back(out_buf("os", n / 4));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcSwi{a[0], a[1], a[2], a[3], a[4], nb, 0}, (nb + 7) / 8)}; };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      std::vector<float> v(n);
      for (uint32_t i = 0; i < n; ++i) { const double gv = fp(h[0])[i]; v[i] = static_cast<float>(gv / (1.0 + std::exp(-gv)) * double(fp(h[1])[i])); }
      return a32_close(v.data(), n, reinterpret_cast<const int8_t*>(got[2].data()), fp(got[3]), reinterpret_cast<const int32_t*>(got[4].data()), "act32 of silu(g) * u");
    };
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcKv { uint64_t kraw, vraw, kgamma, kring, vring, ctl; uint32_t kstride, layer_rows, ring_layer, pad; };
}
RUE_KERNEL(dfl_kvwrite) {
  k.doc = "drafter inject, second half: norm * k_norm + RoPE + f16 of K, f16 of V -> ring cells (slot = position mod 2048) for 5 layers";
  k.spec_axis("pass", 1, {0, 1, 2, 3}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"m", 1}, {"pos0", 0}}, Params{{"m", 8}, {"pos0", 5}}, Params{{"m", 8}, {"pos0", 2044}}, Params{{"m", 3}, {"pos0", 70000}}};
  k.bench_shapes = {Params{{"m", 8}, {"pos0", 400}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t m = c.shape.u32("m"), pos0 = c.shape.u32("pos0"), pass = c.variant.u32("pass");
    const size_t layer_halves = size_t(2048) * 256;
    std::vector<float> kraw = normals(c.rng, size_t(5) * 8 * 2048, 2.0), vraw = normals(c.rng, size_t(5) * 8 * 2048, 1.0), gam = normals(c.rng, 5 * 128, 0.4, 1.0);
    std::vector<uint32_t> ctl(16, 0);
    ctl[pass] = pos0;
    Problem p;
    p.bufs.push_back(in_buf("kraw", bytes_of(kraw)));
    p.bufs.push_back(in_buf("vraw", bytes_of(vraw)));
    p.bufs.push_back(in_buf("gamma", bytes_of(gam)));
    p.bufs.push_back(out_buf("kring", 5 * layer_halves * 2));
    p.bufs.push_back(out_buf("vring", 5 * layer_halves * 2));
    p.bufs.push_back(in_buf("ctl", bytes_of(ctl)));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcKv{a[0], a[1], a[2], a[3], a[4], a[5], 2048, 8, 2048 * 256, 0}, m, 5)};
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      const float* KR = fp(h[0]); const float* VR = fp(h[1]); const float* G = fp(h[2]);
      const uint16_t* kr = reinterpret_cast<const uint16_t*>(got[3].data());
      const uint16_t* vr = reinterpret_cast<const uint16_t*>(got[4].data());
      for (uint32_t l = 0; l < 5; ++l)
        for (uint32_t j = 0; j < m; ++j)
          for (uint32_t g = 0; g < 2; ++g) {
            const int64_t pos = int64_t(pos0) + j;
            const size_t src = (size_t(l) * 8 + j) * 2048 + g * 128, dst = l * layer_halves + size_t(pos % 2048) * 256 + g * 128;
            std::vector<double> kk = rms128(KR + src, G + l * 128);
            rope128(kk, pos);
            for (int i = 0; i < 128; ++i) {
              const double got_k = f16_to_f32(kr[dst + i]), got_v = f16_to_f32(vr[dst + i]);
              if (std::fabs(got_k - kk[i]) > 1.2e-3 * std::fabs(kk[i]) + 2e-4) return strf("K layer %u row %u head %u dim %d: got %.6g want %.6g (position %lld)", l, j, g, i, got_k, kk[i], (long long)pos);
              if (std::fabs(got_v - double(f16r(VR[src + i]))) > 1e-7 + 1e-4 * std::fabs(VR[src + i])) return strf("V layer %u row %u head %u dim %d: got %.6g want %.6g", l, j, g, i, got_v, double(f16r(VR[src + i])));
            }
          }
      return "";
    };
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcPack { uint64_t taps, oq, od, os, ctl; uint32_t n, pad; };
}
RUE_KERNEL(dfl_tappack) {
  k.doc = "drafter inject, first half: tap rows [ring][5][2048] f32 (row = (ctl row0 + j) mod ring) -> act32 [m][10240]";
  k.spec_axis("pass", 1, {0, 1, 2, 3}, 0);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"m", 1}, {"ring", 5}, {"row0", 2}}, Params{{"m", 8}, {"ring", 11}, {"row0", 9}}, Params{{"m", 5}, {"ring", 64}, {"row0", 0}}};
  k.bench_shapes = {Params{{"m", 8}, {"ring", 512}, {"row0", 7}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t m = c.shape.u32("m"), ring = c.shape.u32("ring"), row0 = c.shape.u32("row0"), pass = c.variant.u32("pass");
    const bool adv = c.kind == "adversarial";
    std::vector<float> taps = normals(c.rng, size_t(ring) * 10240, adv ? 50.0 : 3.0);
    std::vector<uint32_t> ctl(16, 0);
    ctl[4 + pass] = row0;
    ctl[10] = ring;
    const size_t n = size_t(m) * 10240;
    Problem p;
    p.bufs.push_back(in_buf("taps", bytes_of(taps)));
    p.bufs.push_back(out_buf("oq", n));
    p.bufs.push_back(out_buf("od", n / 8));
    p.bufs.push_back(out_buf("os", n / 4));
    p.bufs.push_back(in_buf("ctl", bytes_of(ctl)));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcPack{a[0], a[1], a[2], a[3], a[4], uint32_t(n), 0}, uint32_t((n + 255) / 256))}; };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      std::vector<float> v(n);
      for (uint32_t j = 0; j < m; ++j) std::memcpy(v.data() + size_t(j) * 10240, fp(h[0]) + size_t((row0 + j) % ring) * 10240, 10240 * 4);
      return a32_close(v.data(), n, reinterpret_cast<const int8_t*>(got[1].data()), fp(got[2]), reinterpret_cast<const int32_t*>(got[3].data()), "act32 of the tap rows");
    };
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcAt { uint64_t qraw, kraw, vraw, qnw, knw, kring, vring, part, ctl; uint32_t qstride, kvstride, pad0, pad1; };
}
namespace {
Problem gen_attn(const GenCtx& c, double ts) {   // ts: tolerance scale (1 for the f32 kernel, more for the matrix-core one: queries and weights are rounded to f16)
    const int64_t pos = c.shape.get("pos");
    const uint32_t nsub = c.variant.u32("nsub"), kNrc = 64 / nsub, chunk = 32 * nsub;
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    std::vector<float> q = normals(r, size_t(8) * 2048, adv ? 6.0 : 1.5), kr = normals(r, size_t(8) * 2048, 2.0), vr = normals(r, size_t(8) * 2048, 1.0), qn = normals(r, 128, 0.3, 1.0), kn = normals(r, 128, 0.3, 1.0);
    std::vector<uint16_t> kring(2048 * 256), vring(2048 * 256);
    for (auto& e : kring) e = f32_to_f16(static_cast<float>(r.normal() * (adv ? 8.0 : 1.5)));
    for (auto& e : vring) e = f32_to_f16(static_cast<float>(r.normal()));
    std::vector<uint32_t> ctl(16, 0);
    ctl[9] = static_cast<uint32_t>(pos);
    const size_t psz = size_t(2) * (kNrc + 1) * 64 * 132;
    Problem p;
    p.bufs.push_back(in_buf("q", bytes_of(q)));
    p.bufs.push_back(in_buf("k", bytes_of(kr)));
    p.bufs.push_back(in_buf("v", bytes_of(vr)));
    p.bufs.push_back(in_buf("qn", bytes_of(qn)));
    p.bufs.push_back(in_buf("kn", bytes_of(kn)));
    p.bufs.push_back(in_buf("kring", bytes_of(kring), Role::Weights));
    p.bufs.push_back(in_buf("vring", bytes_of(vring), Role::Weights));
    p.bufs.push_back(out_buf("part", psz * 4));
    p.bufs.push_back(in_buf("ctl", bytes_of(ctl)));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PcAt{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], 2048, 2048, 0, 0}, kNrc + 1, 2)};
    };
    p.weight_bytes = 0;
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      const float* Q = fp(h[0]); const float* K = fp(h[1]); const float* V = fp(h[2]); const float* QN = fp(h[3]); const float* KN = fp(h[4]);
      const uint16_t* KR = reinterpret_cast<const uint16_t*>(h[5].data());
      const uint16_t* VRg = reinterpret_cast<const uint16_t*>(h[6].data());
      const float* part = fp(got[7]);
      // queries and block keys / values in double (K and V f16 rounded as the cache holds them)
      std::vector<std::vector<double>> qq(2 * 64), bk(2 * 8), bv(2 * 8);
      for (int g = 0; g < 2; ++g) {
        for (int row = 0; row < 8; ++row)
          for (int hq = 0; hq < 8; ++hq) {
            auto x = rms128(Q + size_t(row) * 2048 + (g * 8 + hq) * 128, QN);
            rope128(x, pos + row);
            qq[g * 64 + row * 8 + hq] = x;
          }
        for (int j = 0; j < 8; ++j) {
          auto x = rms128(K + size_t(j) * 2048 + g * 128, KN);
          rope128(x, pos + j);
          for (auto& e : x) e = f16r(e);
          bk[g * 8 + j] = x;
          std::vector<double> v(128);
          for (int i = 0; i < 128; ++i) v[i] = f16r(V[size_t(j) * 2048 + g * 128 + i]);
          bv[g * 8 + j] = v;
        }
      }
      const double scale = 1.0 / std::sqrt(128.0);
      for (int g = 0; g < 2; ++g)
        for (uint32_t ch = 0; ch <= kNrc; ++ch)
          for (int qi = 0; qi < 64; ++qi) {
            const int row = qi / 8;
            std::vector<double> sc, o(128, 0.0);
            std::vector<const double*> vv;
            std::vector<std::vector<double>> vtmp;
            if (ch < kNrc) {
              for (uint32_t s = ch * chunk; s < ch * chunk + chunk; ++s) {
                if (pos == 0) continue;
                const int64_t last = pos - 1, p = last - (((last - int64_t(s)) % 2048) + 2048) % 2048;
                if (p < 0 || p < pos + row - 2047) continue;
                double dot = 0;
                std::vector<double> v(128);
                for (int i = 0; i < 128; ++i) { dot += qq[g * 64 + qi][i] * f16_to_f32(KR[(size_t(s) * 2 + g) * 128 + i]); v[i] = f16_to_f32(VRg[(size_t(s) * 2 + g) * 128 + i]); }
                sc.push_back(dot * scale);
                vtmp.push_back(v);
              }
            } else {
              for (int j = 0; j <= row; ++j) {
                double dot = 0;
                for (int i = 0; i < 128; ++i) dot += qq[g * 64 + qi][i] * bk[g * 8 + j][i];
                sc.push_back(dot * scale);
                vtmp.push_back(bv[g * 8 + j]);
              }
            }
            const float* pp = part + ((size_t(g) * (kNrc + 1) + ch) * 64 + qi) * 132;
            if (sc.empty()) {
              if (!(pp[129] == 0.0f) || !(pp[128] < -1e30f)) return strf("empty chunk (g %d chunk %u query %d): m = %g l = %g, expected -inf and 0", g, ch, qi, pp[128], pp[129]);
              continue;
            }
            double m = *std::max_element(sc.begin(), sc.end()), l = 0;
            for (size_t j = 0; j < sc.size(); ++j) { const double e = std::exp(sc[j] - m); l += e; for (int i = 0; i < 128; ++i) o[i] += e * vtmp[j][i]; }
            // the m of the shader is the max over the same keys; tolerance: scores carry f32 rounding of a 128-term dot of size up to ~100
            if (std::fabs(double(pp[128]) - m) > 3e-3 * ts * (1 + std::fabs(m))) return strf("g %d chunk %u query %d: m = %.6g want %.6g", g, ch, qi, double(pp[128]), m);
            if (std::fabs(double(pp[129]) - l) > 2e-3 * ts * l + 1e-6) return strf("g %d chunk %u query %d: l = %.6g want %.6g", g, ch, qi, double(pp[129]), l);
            double mo = 0;
            for (int i = 0; i < 128; ++i) mo = std::max(mo, std::fabs(o[i]));
            for (int i = 0; i < 128; ++i)
              if (std::fabs(double(pp[i]) - o[i]) > 2e-3 * ts * mo + 1e-5) return strf("g %d chunk %u query %d dim %d: o = %.6g want %.6g (max |o| %.3g)", g, ch, qi, i, double(pp[i]), o[i], mo);
          }
      return "";
    };
    p.note = strf("pos %lld", (long long)pos);
    return p;
}
}  // namespace

RUE_KERNEL(dfl_attn) {
  k.doc = "drafter block attention partials: 64 queries per kv head over a ring chunk (window 2048) or the block's own 8 rows (causal)";
  k.spec_axis("nsub", 1, {1, 2, 4}, 2);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"pos", 0}}, Params{{"pos", 3}}, Params{{"pos", 100}}, Params{{"pos", 2047}}, Params{{"pos", 2048}}, Params{{"pos", 2051}}, Params{{"pos", 5000}}};
  k.bench_shapes = {Params{{"pos", 400}}, Params{{"pos", 2048}}};
  k.generate = [](const GenCtx& c) { return gen_attn(c, 1.0); };
}

// dfl_attn_mm: the same on the matrix cores (queries and softmax weights rounded to f16): same problems and references, wider tolerances
RUE_KERNEL(dfl_attn_mm) {
  k.doc = "drafter block attention partials on the matrix cores (WMMA): as dfl_attn, queries and softmax weights rounded to f16: 4 x the tolerances (8 x on the extreme data)";
  k.spec_axis("nsub", 1, {1, 2, 4}, 2);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"pos", 0}}, Params{{"pos", 3}}, Params{{"pos", 100}}, Params{{"pos", 2047}}, Params{{"pos", 2048}}, Params{{"pos", 2051}}, Params{{"pos", 5000}}};
  k.bench_shapes = {Params{{"pos", 400}}, Params{{"pos", 2048}}};
  k.generate = [](const GenCtx& c) { return gen_attn(c, c.kind == "adversarial" ? 8.0 : 4.0); };
}

// =============================================================================================================================================================
namespace {
struct PcMg { uint64_t part, oq, od, os, ofl; };
}
RUE_KERNEL(dfl_attn_merge) {
  k.doc = "drafter attention: merge of the chunk partials per (row, head) -> act32 of the attention output (+ float copy)";
  k.spec_axis("npart", 1, {17, 33, 65}, 17);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"empty", 0}}, Params{{"empty", 1}}, Params{{"empty", 2}}};
  k.bench_shapes = {Params{{"empty", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t empty = c.shape.u32("empty");   // 0: all chunks valid, 1: the ring chunks empty, 2: half of them
    const uint32_t NP = c.variant.u32("npart");
    Rng& r = c.rng;
    std::vector<float> part(size_t(2) * NP * 64 * 132, 0.0f);
    for (uint32_t g = 0; g < 2; ++g)
      for (uint32_t ch = 0; ch < NP; ++ch)
        for (uint32_t qi = 0; qi < 64; ++qi) {
          float* pp = part.data() + ((size_t(g) * NP + ch) * 64 + qi) * 132;
          const bool e = ch < NP - 1 && (empty == 1 || (empty == 2 && ch % 2 == 1));
          if (e) { pp[128] = -INFINITY; pp[129] = 0.0f; continue; }
          const double m = r.normal() * 3, l = 1.0 + r.uniform() * 40;
          pp[128] = static_cast<float>(m);
          pp[129] = static_cast<float>(l);
          for (int i = 0; i < 128; ++i) pp[i] = static_cast<float>(r.normal() * l);
        }
    Problem p;
    p.bufs.push_back(in_buf("part", bytes_of(part)));
    p.bufs.push_back(out_buf("oq", 16384));
    p.bufs.push_back(out_buf("od", 2048));
    p.bufs.push_back(out_buf("os", 4096));
    p.bufs.push_back(out_buf("ofl", 16384 * 4));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcMg{a[0], a[1], a[2], a[3], a[4]}, 16, 8)}; };
    auto compute = [=](const Blobs& h) {
      const float* P = fp(h[0]);
      std::vector<double> o(16384);
      for (uint32_t row = 0; row < 8; ++row)
        for (uint32_t hh = 0; hh < 16; ++hh) {
          const uint32_t g = hh / 8, qi = row * 8 + hh % 8;
          double M = -INFINITY;
          for (uint32_t ch = 0; ch < NP; ++ch) { const float* pp = P + ((size_t(g) * NP + ch) * 64 + qi) * 132; if (pp[129] > 0) M = std::max(M, double(pp[128])); }
          double L = 0;
          std::vector<double> acc(128, 0.0);
          for (uint32_t ch = 0; ch < NP; ++ch) {
            const float* pp = P + ((size_t(g) * NP + ch) * 64 + qi) * 132;
            if (!(pp[129] > 0)) continue;
            const double w = std::exp(double(pp[128]) - M);
            L += pp[129] * w;
            for (int i = 0; i < 128; ++i) acc[i] += pp[i] * w;
          }
          for (int i = 0; i < 128; ++i) o[size_t(row) * 2048 + hh * 128 + i] = acc[i] / L;
        }
      return o;
    };
    p.reference = [=](const Blobs& h, unsigned, Reference& out) { out.expected[4] = bytes_of(to_f(compute(h))); };
    p.checks = {Check{4, Elem::F32, 1e-5, 2e-5}};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      return a32_close(to_f(compute(h)).data(), 16384, reinterpret_cast<const int8_t*>(got[1].data()), fp(got[2]), reinterpret_cast<const int32_t*>(got[3].data()), "act32 of the attention output");
    };
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcHd { uint64_t w, xq, xd, xs, logits, ctl; uint32_t rows, strip; };

// a GGUF Q6_K row (210-byte super-blocks) -> the lane layout of dfl_head (the same function as engine/dflash2_gpu.cpp dfl_repack_q6k_row)
void repack_row(const uint8_t* src, uint8_t* dst) {
  std::memset(dst, 0, 1680);
  for (int sb = 0; sb < 8; ++sb) {
    const uint8_t* blk = src + sb * 210;
    std::memcpy(dst + 1536 + sb * 16, blk + 192, 16);
    std::memcpy(dst + 1664 + sb * 2, blk + 208, 2);
    for (int jb = 0; jb < 8; ++jb) {
      const int b = sb * 8 + jb, h = jb >> 2, jj = jb & 3;
      for (int t = 0; t < 32; ++t) {
        const uint8_t lo = (blk[64 * h + 32 * (jj & 1) + t] >> (4 * (jj >> 1))) & 0xF;
        const uint8_t hi = (blk[128 + 32 * h + t] >> (2 * jj)) & 3;
        dst[b * 16 + (t & 15)] |= static_cast<uint8_t>(lo << (4 * (t >> 4)));
        dst[1024 + b * 8 + (t & 7)] |= static_cast<uint8_t>(hi << (2 * (t >> 3)));
      }
    }
  }
}
// dequantised weights of a GGUF Q6_K row (ggml's layout), double
void dequant_row(const uint8_t* src, double* w) {
  for (int sb = 0; sb < 8; ++sb) {
    const uint8_t* blk = src + sb * 210;
    const double d = f16_to_f32(uint16_t(blk[208] | (blk[209] << 8)));
    for (int idx = 0; idx < 256; ++idx) {
      const int h = idx / 128, r = idx % 128, m = r / 32, l = r % 32;
      const int lo = (blk[64 * h + 32 * (m & 1) + l] >> (4 * (m >> 1))) & 0xF, hi = (blk[128 + 32 * h + l] >> (2 * m)) & 3;
      w[sb * 256 + idx] = d * double(int8_t(blk[192 + idx / 16])) * double((lo | (hi << 4)) - 32);
    }
  }
}
}  // namespace

RUE_KERNEL(dfl_head) {
  k.doc = "drafter head: logits of shortlist rows of a Q6_K output head (lane layout) for COLS act32 columns, wave64, activation in registers";
  k.spec_axis("cols", 1, {1, 2, 3, 5, 7, 8}, 7);
  k.spec_axis("rpw", 2, {1, 2, 4}, 2);
  k.info_axis("strip", {4, 8, 16}, 8);
  k.subgroup_axis("wave", {64}, 64);
  k.valid = [](const Params& v, const Params&) { return v.get("strip") % v.get("rpw") == 0; };
  k.parity_shapes = {Params{{"rows", 1}, {"limit", 0}}, Params{{"rows", 7}, {"limit", 0}}, Params{{"rows", 100}, {"limit", 61}}, Params{{"rows", 1025}, {"limit", 0}}, Params{{"rows", 1025}, {"limit", 700}}};
  k.bench_shapes = {Params{{"rows", 32768}, {"limit", 0}}, Params{{"rows", 65536}, {"limit", 0}}, Params{{"rows", 248320}, {"limit", 0}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), cols = c.variant.u32("cols"), strip = c.variant.u32("strip"), limit = c.shape.u32("limit");   // limit 0 = no ctl block (all rows valid)
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    std::vector<uint8_t> gg(size_t(rows) * 1680), lane(size_t(rows) * 1680);
    r.fill(gg.data(), gg.size());
    for (uint32_t row = 0; row < rows; ++row)
      for (int sb = 0; sb < 8; ++sb) {
        uint8_t* blk = gg.data() + size_t(row) * 1680 + sb * 210;
        for (int i = 0; i < 16; ++i) blk[192 + i] = static_cast<uint8_t>(int8_t(r.range(-40, 40)));
        const float d = static_cast<float>(adv ? 0.02 : 0.003 * (0.5 + r.uniform()));
        const uint16_t dh = f32_to_f16(d);
        blk[208] = dh & 0xFF;
        blk[209] = dh >> 8;
      }
    for (uint32_t row = 0; row < rows; ++row) repack_row(gg.data() + size_t(row) * 1680, lane.data() + size_t(row) * 1680);
    // activations: cols columns of 2048 random values -> act32 (CPU quantiser)
    std::vector<int8_t> xq(size_t(cols) * 2048);
    std::vector<float> xd(size_t(cols) * 64);
    std::vector<int32_t> xs(size_t(cols) * 128);
    for (uint32_t col = 0; col < cols; ++col) {
      std::vector<float> v = normals(r, 2048, adv ? 30.0 : 1.2);
      Act32 a = act32_quantize(v.data(), 2048);
      std::memcpy(xq.data() + size_t(col) * 2048, a.q.data(), 2048);
      std::memcpy(xd.data() + size_t(col) * 64, a.d.data(), 64 * 4);
      std::memcpy(xs.data() + size_t(col) * 128, a.s.data(), 128 * 4);
    }
    Problem p;
    p.bufs.push_back(in_buf("w", lane, Role::Weights));
    p.bufs.push_back(in_buf("xq", bytes_of(xq)));
    p.bufs.push_back(in_buf("xd", bytes_of(xd)));
    p.bufs.push_back(in_buf("xs", bytes_of(xs)));
    p.bufs.push_back(out_buf("logits", size_t(cols) * rows * 4));
    std::vector<uint32_t> ctlw(16, 0);
    ctlw[11] = limit;
    p.bufs.push_back(in_buf("ctl", bytes_of(ctlw)));
    p.weight_bytes = size_t(rows) * 1680;
    const uint32_t gx = (rows + 4 * strip - 1) / (4 * strip);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcHd{a[0], a[1], a[2], a[3], a[4], limit ? a[5] : 0, rows, strip}, gx)}; };
    p.checks = {Check{4, Elem::F32, 0.0, 0.0}};
    p.reference = [=, ggv = std::move(gg)](const Blobs& h, unsigned, Reference& out) {
      std::vector<float> lg(size_t(cols) * rows);
      out.tol.assign(h.size(), {});
      out.tol[4].assign(lg.size(), 0.0);
      std::vector<double> w(2048);
      const int8_t* XQ = reinterpret_cast<const int8_t*>(h[1].data());
      const float* XD = fp(h[2]);
      for (uint32_t row = 0; row < rows; ++row) {
        dequant_row(ggv.data() + size_t(row) * 1680, w.data());
        for (uint32_t col = 0; col < cols; ++col) {
          double s = 0, a = 0;
          for (int i = 0; i < 2048; ++i) {
            const double x = double(XQ[size_t(col) * 2048 + i]) * double(XD[size_t(col) * 64 + i / 32]);
            s += w[i] * x;
            a += std::fabs(w[i] * x);
          }
          if (limit && row >= limit) { lg[size_t(col) * rows + row] = -INFINITY; continue; }
          lg[size_t(col) * rows + row] = static_cast<float>(s);
          out.tol[4][size_t(col) * rows + row] = 2e-5 * a + 1e-6;
        }
      }
      out.expected[4] = bytes_of(lg);
    };
    p.note = strf("%u rows x %u columns, strip %u, limit %u", rows, cols, strip, limit);
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcT1 { uint64_t logits, lv, li; uint32_t rows, nchunk; };
struct PcT2 { uint64_t lv, li, idmap, cand, logit; uint32_t nchunk, pad; };
// top 16 (value descending, ties lower index), unused entries (-inf, 0xFFFFFFFF)
void top16(const std::vector<std::pair<float, uint32_t>>& e, float* v, uint32_t* id) {
  std::vector<std::pair<float, uint32_t>> s;
  for (auto& x : e) if (x.first > -INFINITY && !std::isnan(x.first)) s.push_back(x);
  std::sort(s.begin(), s.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  for (int i = 0; i < 16; ++i) {
    v[i] = i < int(s.size()) ? s[i].first : -INFINITY;
    id[i] = i < int(s.size()) ? s[i].second : 0xFFFFFFFFu;
  }
}
}  // namespace

RUE_KERNEL(dfl_topk1) {
  k.doc = "drafter candidates, level 1: top 16 of every chunk of 2048 logits, per column";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"rows", 1}, {"cols", 1}}, Params{{"rows", 100}, {"cols", 2}}, Params{{"rows", 2048}, {"cols", 3}}, Params{{"rows", 5000}, {"cols", 7}}, Params{{"rows", 32768}, {"cols", 7}}};
  k.bench_shapes = {Params{{"rows", 32768}, {"cols", 7}}, Params{{"rows", 65536}, {"cols", 7}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t rows = c.shape.u32("rows"), cols = c.shape.u32("cols"), nch = (rows + 2047) / 2048;
    const bool adv = c.kind == "adversarial";
    std::vector<float> lg(size_t(cols) * rows);
    for (auto& e : lg) e = adv ? static_cast<float>(c.rng.range(-3, 3)) : static_cast<float>(c.rng.normal() * 2.0);   // adversarial: lots of exact ties
    Problem p;
    p.bufs.push_back(in_buf("logits", bytes_of(lg)));
    p.bufs.push_back(out_buf("lv", size_t(cols) * nch * 16 * 4));
    p.bufs.push_back(out_buf("li", size_t(cols) * nch * 16 * 4));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcT1{a[0], a[1], a[2], rows, nch}, nch, cols)}; };
    p.checks = {Check{1, Elem::F32, 0, 0}, Check{2, Elem::U32, 0, 0}};
    p.reference = [=](const Blobs& h, unsigned, Reference& out) {
      std::vector<float> lv(size_t(cols) * nch * 16);
      std::vector<uint32_t> li(lv.size());
      for (uint32_t col = 0; col < cols; ++col)
        for (uint32_t ch = 0; ch < nch; ++ch) {
          std::vector<std::pair<float, uint32_t>> e;
          for (uint32_t i = ch * 2048; i < std::min(rows, (ch + 1) * 2048); ++i) e.push_back({fp(h[0])[size_t(col) * rows + i], i});
          top16(e, lv.data() + (size_t(col) * nch + ch) * 16, li.data() + (size_t(col) * nch + ch) * 16);
        }
      out.expected[1] = bytes_of(lv);
      out.expected[2] = bytes_of(li);
    };
    p.weight_bytes = size_t(cols) * rows * 4;
    return p;
  };
}

RUE_KERNEL(dfl_topk2) {
  k.doc = "drafter candidates, level 2: merge of the chunk lists into the final top 16 per column (ids through the shortlist map)";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"nchunk", 1}, {"idmap", 0}}, Params{{"nchunk", 3}, {"idmap", 1}}, Params{{"nchunk", 16}, {"idmap", 1}}, Params{{"nchunk", 32}, {"idmap", 0}}, Params{{"nchunk", 122}, {"idmap", 1}}};
  k.bench_shapes = {Params{{"nchunk", 32}, {"idmap", 1}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t nch = c.shape.u32("nchunk"), im = c.shape.u32("idmap"), cols = 7;
    const bool adv = c.kind == "adversarial";
    std::vector<float> lv(size_t(cols) * nch * 16);
    std::vector<uint32_t> li(lv.size()), map(size_t(nch) * 2048);
    uint32_t acc = 0;
    for (auto& m : map) { acc += 1 + c.rng.below(5); m = acc; }   // ascending token ids
    for (uint32_t col = 0; col < cols; ++col)
      for (uint32_t ch = 0; ch < nch; ++ch) {
        std::vector<std::pair<float, uint32_t>> e;
        const uint32_t n = c.rng.below(17);   // some chunks have fewer than 16 entries
        for (uint32_t i = 0; i < n; ++i) e.push_back({adv ? static_cast<float>(c.rng.range(-3, 3)) : static_cast<float>(c.rng.normal() * 2.0), ch * 2048 + c.rng.below(2048)});
        std::sort(e.begin(), e.end());
        e.erase(std::unique(e.begin(), e.end(), [](auto& a, auto& b) { return a.second == b.second; }), e.end());   // distinct rows
        top16(e, lv.data() + (size_t(col) * nch + ch) * 16, li.data() + (size_t(col) * nch + ch) * 16);
      }
    Problem p;
    p.bufs.push_back(in_buf("lv", bytes_of(lv)));
    p.bufs.push_back(in_buf("li", bytes_of(li)));
    p.bufs.push_back(in_buf("idmap", bytes_of(map)));
    p.bufs.push_back(out_buf("cand", 8 * 16 * 4));
    p.bufs.push_back(out_buf("logit", 8 * 16 * 4));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcT2{a[0], a[1], im ? a[2] : 0, a[3], a[4], nch, 0}, cols)}; };
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      const uint32_t* C = reinterpret_cast<const uint32_t*>(got[3].data());
      const float* L = fp(got[4]);
      for (uint32_t col = 0; col < cols; ++col) {
        std::vector<std::pair<float, uint32_t>> e;
        for (size_t i = 0; i < size_t(nch) * 16; ++i) { const float v = fp(h[0])[size_t(col) * nch * 16 + i]; const uint32_t id = up(h[1])[size_t(col) * nch * 16 + i]; if (v > -INFINITY) e.push_back({v, id}); }
        float wv[16]; uint32_t wi[16];
        top16(e, wv, wi);
        for (int i = 0; i < 16; ++i) {
          const uint32_t want_id = wv[i] > -INFINITY ? (im ? up(h[2])[wi[i]] : wi[i]) : 0;
          if (wv[i] == -INFINITY ? !(L[(col + 1) * 16 + i] == -INFINITY) : (L[(col + 1) * 16 + i] != wv[i] || C[(col + 1) * 16 + i] != want_id))
            return strf("column %u rank %d: got (%u, %g) want (%u, %g)", col, i, C[(col + 1) * 16 + i], double(L[(col + 1) * 16 + i]), want_id, double(wv[i]));
        }
      }
      return "";
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    return p;
  };
}

// =============================================================================================================================================================
namespace {
struct PcSl { uint64_t pred, succ, gate, cand, logit, score, ctl; };
struct PcWk { uint64_t score, cand, logit, out_i, out_f; };
}
RUE_KERNEL(dfl_selscore) {
  k.doc = "drafter selector: pair scores score[r][a][b] = dot(succ[cand[r][b]], pred[pid] .* gate_r) + logit[r][b] (tables BF16 or Q8_0)";
  k.spec_axis("tab", 1, {0, 1}, 0);   // 0 BF16 tables, 1 Q8_0 tables
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"vocab", 64}}, Params{{"vocab", 5000}}};
  k.bench_shapes = {Params{{"vocab", 248320}}};
  k.generate = [](const GenCtx& c) {
    const uint32_t V = c.shape.u32("vocab");
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    const bool q8 = c.variant.get("tab") != 0;
    std::vector<uint16_t> pred(size_t(V) * 256), succ(size_t(V) * 256);
    for (auto& e : pred) e = f_to_bf16(static_cast<float>(r.normal() * (adv ? 4.0 : 0.3)));
    for (auto& e : succ) e = f_to_bf16(static_cast<float>(r.normal() * (adv ? 4.0 : 0.3)));
    // the tables as the reference sees them: the BF16 values, or the Q8_0 blocks (34 bytes: f16 scale, 32 int8) made from them and dequantised
    std::vector<float> PRF(size_t(V) * 256), SUF(size_t(V) * 256);
    std::vector<uint8_t> prb, sub8;
    auto make_q8 = [&](const std::vector<uint16_t>& src, std::vector<float>& deq, std::vector<uint8_t>& blocks) {
      for (size_t b = 0; b < size_t(V) * 8; ++b) {
        float m = 0;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(bf16_to_f(src[b * 32 + i])));
        const uint16_t dh = f32_to_f16(m / 127.0f);
        const float d = f16_to_f32(dh);
        blocks.push_back(uint8_t(dh & 255)); blocks.push_back(uint8_t(dh >> 8));
        for (int i = 0; i < 32; ++i) {
          const int q = d == 0.0f ? 0 : std::max(-127, std::min(127, int(std::lrintf(bf16_to_f(src[b * 32 + i]) / d))));
          blocks.push_back(uint8_t(int8_t(q)));
          deq[b * 32 + i] = d * float(q);
        }
      }
    };
    if (q8) { make_q8(pred, PRF, prb); make_q8(succ, SUF, sub8); }
    else {
      for (size_t i = 0; i < pred.size(); ++i) { PRF[i] = bf16_to_f(pred[i]); SUF[i] = bf16_to_f(succ[i]); }
    }
    std::vector<float> gate = normals(r, 7 * 256, adv ? 5.0 : 1.0), logit(8 * 16);
    std::vector<uint32_t> cand(8 * 16), ctl(16, 0);
    for (auto& e : cand) e = r.below(V);
    for (auto& e : logit) e = static_cast<float>(r.normal() * 3 + 12);
    ctl[8] = r.below(V);
    Problem p;
    p.bufs.push_back(in_buf("pred", q8 ? prb : bytes_of(pred), Role::Weights));
    p.bufs.push_back(in_buf("succ", q8 ? sub8 : bytes_of(succ), Role::Weights));
    p.bufs.push_back(in_buf("gate", bytes_of(gate)));
    p.bufs.push_back(in_buf("cand", bytes_of(cand)));
    p.bufs.push_back(in_buf("logit", bytes_of(logit)));
    p.bufs.push_back(out_buf("score", 8 * 16 * 16 * 4));
    p.bufs.push_back(in_buf("ctl", bytes_of(ctl)));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcSl{a[0], a[1], a[2], a[3], a[4], a[5], a[6]}, 7, 16)}; };
    p.weight_bytes = 0;
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      const float* G = fp(h[2]); const uint32_t* CA = up(h[3]); const float* LO = fp(h[4]); const float* S = fp(got[5]);
      for (uint32_t row = 1; row <= 7; ++row)
        for (uint32_t a = 0; a < 16; ++a)
          for (uint32_t b = 0; b < 16; ++b) {
            const uint32_t pid = row == 1 ? up(h[6])[8] : CA[(row - 1) * 16 + a], sid = CA[row * 16 + b];
            double s = 0, ab = 0;
            for (int i = 0; i < 256; ++i) {
              const double t = double(SUF[size_t(sid) * 256 + i]) * double(PRF[size_t(pid) * 256 + i] * G[(row - 1) * 256 + i]);
              s += t; ab += std::fabs(t);
            }
            const double want = s + LO[row * 16 + b], got_v = S[(row * 16 + a) * 16 + b];
            if (std::fabs(got_v - want) > 2e-5 * ab + 1e-4 + 1e-6 * std::fabs(want)) return strf("score[%u][%u][%u] = %.7g want %.7g", row, a, b, got_v, want);
          }
      return "";
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    return p;
  };
}

RUE_KERNEL(dfl_walk) {
  k.doc = "drafter selector walk: greedy pass over the pair scores (rows 1..7), confidence = max softmax, export of tokens / candidates";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"tie", 0}}, Params{{"tie", 1}}};
  k.bench_shapes = {Params{{"tie", 0}}};
  k.generate = [](const GenCtx& c) {
    const bool tie = c.shape.get("tie") != 0;
    Rng& r = c.rng;
    std::vector<float> score(8 * 256), logit(8 * 16);
    for (auto& e : score) e = tie ? static_cast<float>(r.range(-2, 2)) : static_cast<float>(r.normal() * 4 + 10);
    for (auto& e : logit) e = static_cast<float>(r.normal());
    std::vector<uint32_t> cand(8 * 16);
    for (auto& e : cand) e = r.below(248320);
    Problem p;
    p.bufs.push_back(in_buf("score", bytes_of(score)));
    p.bufs.push_back(in_buf("cand", bytes_of(cand)));
    p.bufs.push_back(in_buf("logit", bytes_of(logit)));
    p.bufs.push_back(out_buf("out_i", 144 * 4));
    p.bufs.push_back(out_buf("out_f", 136 * 4));
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PcWk{a[0], a[1], a[2], a[3], a[4]}, 1)}; };
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      const float* S = fp(h[0]); const uint32_t* CA = up(h[1]);
      const int32_t* OI = reinterpret_cast<const int32_t*>(got[3].data()); const float* OF = fp(got[4]);
      int a = 0;
      for (int row = 1; row < 8; ++row) {
        const float* s = S + (size_t(row) * 16 + a) * 16;
        int best = 0;
        for (int b = 1; b < 16; ++b) if (s[b] > s[best]) best = b;
        double sum = 0;
        for (int b = 0; b < 16; ++b) sum += std::exp(double(s[b]) - double(s[best]));
        if (OI[8 + row] != best || OI[row] != int(CA[row * 16 + best])) return strf("row %d: choice %d token %d, want %d / %u", row, OI[8 + row], OI[row], best, CA[row * 16 + best]);
        if (std::fabs(OF[row] - 1.0 / sum) > 2e-6) return strf("row %d: conf %.7g want %.7g", row, double(OF[row]), 1.0 / sum);
        a = best;
      }
      for (int i = 0; i < 128; ++i) {
        if (OI[16 + i] != int(CA[i])) return strf("candidate copy %d differs", i);
        if (OF[8 + i] != fp(h[2])[i]) return strf("logit copy %d differs", i);
      }
      return "";
    };
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    return p;
  };
}

// =============================================================================================================================================================
// dfl_cproj: 512-row projection (mv_k arithmetic, 8 columns, K = 2048) + the side-0 convolution and its act32, one stage
namespace {
struct PcCp { uint64_t xq, xd, xs, w, dyn, x, base, oq, od, os; uint32_t row_bytes, dyns; };
static_assert(sizeof(PcCp) == 88, "dfl_cproj push constants");
}
RUE_KERNEL(dfl_cproj) {
  k.doc = "drafter conv glue in one stage: 512-row projection of the 8 normed rows (Q8_0 / Q4_K / Q5_K, mv_k arithmetic) + side-0 dynamic convolution + act32; rows 256..511 stored as floats";
  k.spec_axis("type", 2, {0, 1, 2}, 0);   // 0 Q8_0, 1 Q4_K, 2 Q5_K
  k.subgroup_axis("wave", {32}, 32);
  k.kinds = {"random", "adversarial"};
  k.parity_shapes = {Params{{"cols", 8}}};
  k.bench_shapes = {Params{{"cols", 8}}};
  k.generate = [](const GenCtx& c) {
    const int ty = static_cast<int>(c.variant.get("type"));
    const bool adv = c.kind == "adversarial";
    Rng& r = c.rng;
    const uint32_t K = 2048, rb = mvh::row_bytes_of(ty, K);
    std::shared_ptr<std::vector<uint8_t>> W = std::make_shared<std::vector<uint8_t>>(mvh::gen_blocks(ty, c.kind, 512, K, r));
    std::shared_ptr<std::vector<Act32>> A = std::make_shared<std::vector<Act32>>();
    std::vector<uint8_t> xq(8 * K), xdb(8 * K / 8), xsb(8 * K / 4);
    for (uint32_t col = 0; col < 8; ++col) {
      A->push_back(mvh::make_act(c.kind, K, r));
      std::memcpy(xq.data() + col * K, (*A)[col].q.data(), K);
      std::memcpy(xdb.data() + col * (K / 8), (*A)[col].d.data(), K / 8);
      std::memcpy(xsb.data() + col * (K / 4), (*A)[col].s.data(), K / 4);
    }
    std::vector<float> x = normals(r, 8 * K, adv ? 30.0 : 1.5), base = normals(r, 4 * K, 0.7, 0.3);
    Problem p;
    p.bufs.push_back(in_buf("xq", xq));                                  // 0
    p.bufs.push_back(in_buf("xd", xdb));                                 // 1
    p.bufs.push_back(in_buf("xs", xsb));                                 // 2
    p.bufs.push_back(in_buf("w", *W, Role::Weights));                    // 3
    p.bufs.push_back(out_buf("dyn", 8 * 512 * 4));                       // 4
    p.bufs.push_back(in_buf("x", bytes_of(x)));                          // 5
    p.bufs.push_back(in_buf("base", bytes_of(base)));                    // 6
    p.bufs.push_back(out_buf("oq", 8 * K));                              // 7
    p.bufs.push_back(out_buf("od", 8 * K / 8));                          // 8
    p.bufs.push_back(out_buf("os", 8 * K / 4));                          // 9
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) {
      PcCp pc{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], rb, 512};
      return std::vector<Launch>{Launch::make(pc, 128)};
    };
    p.weight_bytes = uint64_t(512) * rb;
    p.reference = [=](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs& h, const Blobs& got, unsigned) -> std::string {
      // projection of every row and column with the emulation of mv_k's float order (WG 128, LPR 32: one unit per lane, butterfly)
      std::vector<float> P(8 * 512);
      for (uint32_t col = 0; col < 8; ++col)
        for (uint32_t row = 0; row < 512; ++row) P[col * 512 + row] = mvh::emul_row(ty, W->data() + size_t(row) * rb, K, (*A)[col], 32);
      const float* DY = fp(got[4]);
      for (uint32_t col = 0; col < 8; ++col)
        for (uint32_t row = 256; row < 512; ++row)
          if (std::memcmp(&DY[col * 512 + row], &P[col * 512 + row], 4) != 0) return strf("dyn[%u][%u] = %.9g want %.9g (side 1 rows are the mv_k words)", col, row, DY[col * 512 + row], P[col * 512 + row]);
      const float* X = fp(h[5]); const float* BA = fp(h[6]);
      std::vector<float> y(8 * K);
      for (uint32_t t = 0; t < 8; ++t)
        for (uint32_t ch = 0; ch < K; ++ch) {
          const float w0 = P[t * 512 + ch / 16] + BA[ch], w1 = P[t * 512 + 128 + ch / 16] + BA[ch + K];
          y[t * K + ch] = std::fma(w1, t > 0 ? X[(t - 1) * K + ch] : 0.0f, w0 * X[t * K + ch]);
        }
      return a32_close(y.data(), 8 * K, reinterpret_cast<const int8_t*>(got[7].data()), fp(got[8]), reinterpret_cast<const int32_t*>(got[9].data()), "act32 of the convolved rows");
    };
    return p;
  };
}
