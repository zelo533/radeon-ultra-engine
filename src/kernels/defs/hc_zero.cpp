// hc_zero: clears n 32-bit words (GLSL: glsl/hc_zero.comp). The start-of-token clear of hc_read's counters.
#include "kernels/defs/hc_ref.hpp"

using namespace rue;
using namespace rue::kernels;
using namespace hcref;

namespace {
struct PC {
  uint64_t p;
  uint32_t n, pad;
};
}  // namespace

RUE_KERNEL(hc_zero) {
  k.doc = "clears n 32-bit words";
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"n", 1}}, Params{{"n", 16}}, Params{{"n", 100}}, Params{{"n", 4096}}};
  k.bench_shapes = {Params{{"n", 16}}};
  k.kinds = {"random"};
  k.generate = [](const GenCtx& c) {
    const uint32_t n = c.shape.u32("n");
    Problem p;
    BufferSpec b;
    b.name = "p"; b.role = Role::Output; b.bytes = 4096 * 4;
    b.init.assign(4096 * 4, 0xA5);
    p.bufs.push_back(std::move(b));
    p.checks = {Check{0, Elem::U32}};
    p.note = strf("n %u", n);
    p.launches = [=](const std::vector<uint64_t>& a, unsigned) { return std::vector<Launch>{Launch::make(PC{a[0], n, 0}, 1)}; };
    p.reference = [=](const Blobs&, unsigned, Reference& out) {
      out.expected[0].assign(4096 * 4, 0xA5);
      std::memset(out.expected[0].data(), 0, static_cast<size_t>(n) * 4);
    };
    return p;
  };
}
