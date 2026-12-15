// pf_mm_probe: layout probe of the int32 accumulator of a 16x16x16 cooperative matrix (wave32 / wave64). Prints the observed
// (lane, element) -> (row, col) mapping through the validator message ("failure" = the mapping differs from the guess
// row = e * (wave/16) + lane/16, col = lane % 16, and the message shows what it is).
#include <cstdio>
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC { uint64_t out; };
}

RUE_KERNEL(pf_mm_probe) {
  k.doc = "cooperative-matrix accumulator layout probe (which C element does lane l hold as element e)";
  k.subgroup_axis("wave", {32, 64}, 64);
  k.parity_shapes = {Params{{"x", 1}}};
  k.bench_shapes = {Params{{"x", 1}}};
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    Problem p;
    BufferSpec o;
    o.name = "out";
    o.role = Role::Output;
    o.bytes = 64 * 8 * 4;
    p.bufs.push_back(o);
    const uint32_t wave = c.variant.u32("wave");
    p.launches = [](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0]}, 1)}; };
    p.reference = [](const Blobs&, unsigned, Reference& out) { out.expected[0].assign(64 * 8 * 4, 0); };
    p.validate = [wave](const Blobs&, const Blobs& got, unsigned) -> std::string {
      const uint32_t* g = reinterpret_cast<const uint32_t*>(got[0].data());
      const uint32_t elems = 256 / wave, per = wave / 16;
      std::string msg = strf("wave %u: ", wave);
      bool guess_ok = true;
      for (uint32_t l = 0; l < wave; ++l)
        for (uint32_t e = 0; e < elems; ++e) {
          const uint32_t v = g[l * 8 + e], row = v & 15, col = v >> 4;
          if (row != e * per + l / 16 || col != (l % 16)) guess_ok = false;
        }
      msg += guess_ok ? "MAPPING row = e*(wave/16) + lane/16, col = lane%16 CONFIRMED" : "MAPPING DIFFERS; ";
      if (!guess_ok)
        for (uint32_t l : {0u, 1u, 15u, 16u, 17u, 32u, 48u})
          if (l < wave) {
            msg += strf("[lane %u:", l);
            for (uint32_t e = 0; e < elems; ++e) msg += strf(" (%u,%u)", g[l * 8 + e] & 15, g[l * 8 + e] >> 4);
            msg += "] ";
          }
      return guess_ok ? "" : msg;   // empty = pass; a failure prints the mapping
    };
    return p;
  };
}
