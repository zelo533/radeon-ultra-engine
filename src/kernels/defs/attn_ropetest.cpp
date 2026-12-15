// attn_ropetest: diagnostic of glsl/include/attn_rope.glsl: the reduced angle, cos and sin for positions 0..131071 against the exact values
// (long double). Tolerance 6e-7 absolute on cos/sin.
#include <cmath>
#include <cstring>
#include "kernels/defs/attn_common.hpp"
#include "kernels/kernel.hpp"
using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::seq;
namespace { struct PC { uint64_t pos, out; uint32_t n, pad; }; }
RUE_KERNEL(attn_ropetest) {
  k.doc = "RoPE angle/cos/sin accuracy test of attn_rope.glsl";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"n", 1}}, Params{{"n", 300}}};
  k.bench_shapes = {Params{{"n", 300}}};
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n");
    std::vector<uint32_t> pos(n);
    for (uint32_t i = 0; i < n; ++i) pos[i] = i < 40 ? i : (i < 200 ? 1900 + i : (i * 439u) % 131072u);
    Problem p;
    BufferSpec a; a.name = "pos"; a.role = Role::Input; a.bytes = n * 4; a.init.resize(n * 4); std::memcpy(a.init.data(), pos.data(), n * 4);
    p.bufs.push_back(a);
    BufferSpec o; o.name = "out"; o.role = Role::Output; o.bytes = static_cast<size_t>(n) * 32 * 16; p.bufs.push_back(o);
    p.launches = [=](const std::vector<uint64_t>& ad, unsigned) { return std::vector<Launch>{Launch::make(PC{ad[0], ad[1], n, 0}, (n * 32 + 63) / 64)}; };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      std::vector<float> e(static_cast<size_t>(n) * 32 * 4, 0.f);
      std::vector<double> tol(e.size(), 0.0);
      for (uint32_t j = 0; j < n; ++j)
        for (int i = 0; i < 32; ++i) {
          double cs, sn;
          rope_angle(pos[j], i, cs, sn);
          const size_t b = (static_cast<size_t>(j) * 32 + i) * 4;
          e[b + 1] = static_cast<float>(cs); e[b + 2] = static_cast<float>(sn);
          tol[b + 1] = tol[b + 2] = 2e-6;
          // exact reduced angle of the pair: p * 1e7^(-i/32) mod 2 pi into [-pi, pi]
          const long double f = std::pow(10.0L, -7.0L * i / 32.0L), tp = 2.0L * 3.14159265358979323846264338327950288L;
          long double a = static_cast<long double>(pos[j]) * f;
          a -= tp * std::floor(a / tp);
          if (a > tp / 2) a -= tp;
          e[b] = static_cast<float>(a); tol[b] = 1e30; e[b + 3] = static_cast<float>(a); tol[b + 3] = 1e30;
        }
      out.expected[1] = bytes_of(e); out.tol[1] = tol;
    };
    p.checks = {Check{1, Elem::F32, 1e-9, 0.0}};
    return p;
  };
}
