// nc_exact_check: parity of the bit-exact float helpers of glsl/include/nc_exact.glsl (used by the nc_attn_* and nc_idx_score
// kernels) against the CPU: nc_expf == std::exp(float) (glibc expf) for x <= 0, nc_rcp_rn == 1.0f / x, nc_sqrt_rn == sqrtf.
// f32 -> f16 bits: the hardware conversion of a loaded float (op 3) and nc_f16_rne (op 4) == f32_to_f16 (RNE, ties included).
// Every element must match bit for bit. Inputs: random exponents over the whole range the attention uses (x in [-110, 0],
// denormal results included), and for rcp / sqrt random positive normal floats of every exponent the kernels can meet.
#include <cmath>
#include <cstring>
#include <memory>

#include "kernels/defs/nc_attn_common.hpp"
#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace rue::kernels::ncattn;

namespace {
struct PC {
  uint64_t x, y;
  uint32_t n, op;
};
}  // namespace

RUE_KERNEL(nc_exact_check) {
  k.doc = "test of the nc_exact.glsl helpers: expf (glibc's, x <= 0), correctly rounded 1/x and sqrtf, bit for bit";
  k.subgroup_axis("wave", {32}, 32);
  for (int op : {0, 1, 2, 3, 4}) k.parity_shapes.push_back(Params{{"op", op}, {"n", 1 << 22}});
  k.bench_shapes = {Params{{"op", 0}, {"n", 1 << 22}}};
  k.kinds = {"random", "adversarial"};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n"), op = c.shape.u32("op");
    std::vector<float> x(n);
    Rng r(hash_str(c.kind) ^ (op * 77 + 5));
    for (uint32_t i = 0; i < n; ++i) {
      if (op == 0) {
        if (c.kind == "adversarial") {   // dense walk over the float bits of [-104, 0] near the edges and around 0
          const uint32_t base = (i & 1) ? 0x80000000u + (i >> 1) : 0xc2cff1b4u - (i >> 1) % 0x40000u;
          std::memcpy(&x[i], &base, 4);
        } else {
          x[i] = static_cast<float>(-110.0 * r.uniform());
        }
        if (i == 0) x[i] = -INFINITY;
      } else if (op >= 3) {   // f16 conversion: every exponent of the f16 range and around it; adversarial: exact ties
        uint32_t u = (r.u32() & 0x80000000u) | ((96u + r.below(52)) << 23) | (r.u32() & 0x7fffffu);
        if (c.kind == "adversarial") u = (u & ~0x1fffu) | 0x1000u | ((i & 1) ? 0x2000u : 0u);   // ties to an odd / even neighbour
        const uint32_t e = u >> 23 & 0xffu;
        if (c.kind == "adversarial" && e < 113u) {   // subnormal f16 results: the tie bit sits at 2^(sh-1) of the 24-bit mantissa
          const uint32_t sh = 126u - e;
          uint32_t frac = u & 0x7fffffu;
          frac = sh <= 23u ? (frac & ~((1u << sh) - 1u)) | (1u << (sh - 1u)) : 0u;
          u = (u & 0xff800000u) | frac;
        }
        std::memcpy(&x[i], &u, 4);
      } else {
        const int e = c.kind == "adversarial" ? static_cast<int>(r.below(200)) - 100 : static_cast<int>(r.below(60)) - 30;
        x[i] = std::ldexp(static_cast<float>(1.0 + r.uniform()), e);
        if (c.kind == "adversarial" && (i & 7) == 0) x[i] = std::ldexp(1.0f, e);   // exact powers of two
      }
    }
    Problem p;
    BufferSpec bx;
    bx.name = "x"; bx.role = Role::Input; bx.bytes = n * 4u; bx.init = bytes_of(x);
    BufferSpec by;
    by.name = "y"; by.role = Role::Output; by.bytes = n * 4u;
    p.bufs = {bx, by};
    p.launches = [n, op](const std::vector<uint64_t>& a, unsigned) {
      PC pc{a[0], a[1], n, op};
      return std::vector<Launch>{Launch::make(pc, (n + 255) / 256)};
    };
    auto want = std::make_shared<std::vector<float>>(n);
    for (uint32_t i = 0; i < n; ++i) {
      if (op >= 3) {
        const uint32_t h = f32_to_f16(x[i]);
        std::memcpy(&(*want)[i], &h, 4);
      } else {
        (*want)[i] = op == 0 ? std::exp(x[i]) : op == 1 ? 1.0f / x[i] : std::sqrt(x[i]);
      }
    }
    p.reference = [want](const Blobs&, unsigned, Reference& out) { out.expected[1] = bytes_of(*want); };
    p.checks = {Check{1, Elem::F32, 0.0, 0.0}};
    p.validate = [want, x](const Blobs&, const Blobs& got, unsigned) -> std::string {
      size_t first = 0;
      const size_t nd = bit_diffs(got[1].data(), reinterpret_cast<const uint8_t*>(want->data()), want->size() * 4, &first);
      if (!nd) return {};
      uint32_t g, w;
      std::memcpy(&g, got[1].data() + first * 4, 4);
      std::memcpy(&w, &(*want)[first], 4);
      return strf("%zu results differ in their bits; first x = %a: got 0x%08x want 0x%08x", nd, static_cast<double>(x[first]), g, w);
    };
    p.note = op == 0 ? "expf" : op == 1 ? "1/x" : op == 2 ? "sqrtf" : op == 3 ? "float16_t(x) bits" : "nc_f16_rne(x)";
    return p;
  };
}
