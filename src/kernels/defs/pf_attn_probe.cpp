// pf_attn_probe: layout of 16x16 cooperative matrices (A, B f16; accumulator f32) in registers, per subgroup size (GLSL: glsl/pf_attn_probe.comp).
// "Parity" asserts the layout the prefill flash kernels rely on (accumulator element e of lane l = row 2e + l/16, col l%16 in wave32;
// the wave64 layout is printed and checked against the hypothesis row 4e + l/16 ... see the failure text). Print with -v.
#include <cstdio>
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC { uint64_t out; };
}

RUE_KERNEL(pf_attn_probe) {
  k.doc = "prefill: register layout of 16x16 f16 / f32 cooperative matrices (diagnostic + assertion of the layout the flash kernels use)";
  k.spec_axis("wg", 0, {32, 64}, 32);
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params&) { return v.get("wg") == v.get("wave"); };
  k.parity_shapes = {Params{{"n", 1}}};
  k.bench_shapes = {Params{{"n", 1}}};
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    const uint32_t wave = c.variant.u32("wave");
    Problem p;
    BufferSpec o;
    o.name = "out"; o.role = Role::Output; o.bytes = 64 * 3 * 16 * 4;
    p.bufs.push_back(o);
    p.launches = [](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0]}, 1)}; };
    p.reference = [](const Blobs&, unsigned, Reference&) {};
    p.validate = [=](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const float* f = reinterpret_cast<const float*>(got[0].data());
      auto at = [&](uint32_t lane, uint32_t m, uint32_t e) { return f[(lane * 3 + m) * 16 + e]; };
      // accumulator hypothesis (RDNA3 WMMA): wave32 lane l, element e (0..7): row 2e + l/16, col l%16
      std::string dump;
      for (uint32_t l : {0u, 1u, 15u, 16u, 31u, 32u, 48u}) {
        if (l >= wave) continue;
        dump += strf("  lane %2u acc:", l);
        for (uint32_t e = 0; e < 16 && at(l, 2, e) >= 0; ++e) dump += strf(" %g", at(l, 2, e));
        dump += "   A:";
        for (uint32_t e = 0; e < 16 && at(l, 0, e) >= 0; ++e) dump += strf(" %g", at(l, 0, e));
        dump += "   B:";
        for (uint32_t e = 0; e < 16 && at(l, 1, e) >= 0; ++e) dump += strf(" %g", at(l, 1, e));
        dump += "\n";
      }
      std::fprintf(stderr, "pf_attn_probe wave%u layout:\n%s", wave, dump.c_str());
      const uint32_t ne = 256 / wave;
      for (uint32_t l = 0; l < wave; ++l)
        for (uint32_t e = 0; e < ne; ++e) {
          const uint32_t row = wave == 32 ? 2 * e + l / 16 : 4 * e + l / 16, col = l % 16;
          if (at(l, 2, e) != static_cast<float>(row * 16 + col))
            return strf("accumulator layout hypothesis (row = %s, col = lane %% 16) fails at lane %u element %u: got %g want %u", wave == 32 ? "2e + lane/16" : "4e + lane/16", l, e, at(l, 2, e), row * 16 + col);
        }
      return {};
    };
    p.note = strf("wave%u", wave);
    return p;
  };
}
