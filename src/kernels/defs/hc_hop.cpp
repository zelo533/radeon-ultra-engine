// hc_hop: experiment, hand-over latency between two workgroups of one dispatch (GLSL: glsl/hc_hop.comp). Per-call time / hops = one hand-over.
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t flag, data;
  uint32_t hops, base;
};
constexpr uint32_t kHops = 1000;
}  // namespace

RUE_KERNEL(hc_hop) {
  k.doc = "experiment: ping-pong hand-over between two workgroups of one dispatch (us per call / 1000 = one hand-over)";
  k.spec_axis("ppl", 1, {1, 4}, 1);
  k.subgroup_axis("wave", {32}, 32);
  k.parity_shapes = {Params{{"x", 0}}};
  k.bench_shapes = {Params{{"x", 0}}};
  k.kinds = {"random"};
  k.generate = [](const GenCtx&) {
    Problem p;
    BufferSpec f;
    f.name = "flag";
    f.role = Role::Output;
    f.bytes = 256;
    f.init.assign(256, 0);
    p.bufs.push_back(std::move(f));
    BufferSpec d;
    d.name = "data";
    d.role = Role::Output;
    d.bytes = 8192;
    d.init.assign(8192, 0);
    p.bufs.push_back(std::move(d));
    p.checks = {Check{0, Elem::U32}};
    p.parity_calls = 3;
    p.note = "two workgroups, 1000 hand-overs per call";
    p.launches = [](const std::vector<uint64_t>& a, unsigned call) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1], kHops, call * kHops}, 2)};
    };
    p.reference = [](const Blobs&, unsigned calls, Reference& out) {
      out.expected[0].assign(256, 0);
      uint32_t v = calls * kHops;
      std::memcpy(out.expected[0].data(), &v, 4);
    };
    return p;
  };
}
