// chain: a chain of dependent one-workgroup dispatches, each separated from the next by the narrowest compute barrier
// (GLSL: glsl/chain_inc.comp). `rue-kbench bench chain` prints the cost of one dependent dispatch + barrier in
// microseconds (spike/gap, gfx queue: 0.68 us with descriptors, 0.53 us with device addresses and ping-pong buffers).
// The result is checked: after N links the counter must read exactly N, so a missing or too-weak barrier fails parity.
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t src, dst;
};
}  // namespace

RUE_KERNEL(chain) {
  k.shader = "chain_inc";
  k.doc = "chain of dependent dispatches + barrier: us per link (no weights); verifies the count";
  k.spec_axis("wg", 0, {32, 64}, 32);
  k.subgroup_axis("wave", {32, 64}, 32);
  k.info_axis("mode", {0, 1}, 1);   // 0 in place (src == dst), 1 ping-pong between two buffers
  k.valid = [](const Params& v, const Params&) { return v.get("wg") % v.get("wave") == 0; };
  k.parity_shapes = {Params{{"links", 257}}};   // odd on purpose: ping-pong ends in the other buffer
  k.bench_shapes = {Params{{"links", 0}}};      // 0: the bench picks the chain length; the harness' reps are the links
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    const bool pingpong = c.variant.get("mode") == 1;
    Problem p;
    for (const char* n : {"a", "b"}) {
      BufferSpec b;
      b.name = n;
      b.role = Role::Output;
      b.bytes = 256;
      b.init.assign(256, 0);
      p.bufs.push_back(std::move(b));
    }
    p.checks = {Check{0, Elem::U32}, Check{1, Elem::U32}};
    p.parity_calls = static_cast<unsigned>(c.shape.get("links", 257));
    if (p.parity_calls == 0) p.parity_calls = 257;
    p.note = pingpong ? "ping-pong between two buffers" : "in place";
    p.launches = [pingpong](const std::vector<uint64_t>& a, unsigned call) {
      uint64_t src = a[0], dst = a[0];
      if (pingpong) {
        src = (call & 1) ? a[1] : a[0];
        dst = (call & 1) ? a[0] : a[1];
      }
      return std::vector<Launch>{Launch::make(PC{src, dst}, 1)};
    };
    p.reference = [pingpong](const Blobs&, unsigned calls, Reference& out) {
      uint32_t a = 0, b = 0;
      for (unsigned n = 0; n < calls; ++n) {
        if (!pingpong) a += 1;
        else if (n & 1) a = b + 1;
        else b = a + 1;
      }
      out.expected[0].assign(256, 0);
      out.expected[1].assign(256, 0);
      std::memcpy(out.expected[0].data(), &a, 4);
      std::memcpy(out.expected[1].data(), &b, 4);
    };
    return p;
  };
}
