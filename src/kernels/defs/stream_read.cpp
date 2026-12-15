// stream_read: the streaming-read roofline kernel (GLSL: glsl/stream_read.comp). Reads a buffer once and xor-reduces it;
// the number to look at is GB/s from `rue-kbench bench stream_read`: 791 GB/s = 98.9 % of the 800 GB/s peak on the
// RX 7900 XT (spike/bw). Every Q8/IQ kernel is judged against this.
#include <cstring>

#include "kernels/kernel.hpp"

using namespace rue;
using namespace rue::kernels;

namespace {
struct PC {
  uint64_t src, dst;
};

// bytes one workgroup reads
uint64_t tile_bytes(const Params& v) { return static_cast<uint64_t>(v.get("iters")) * v.get("unroll") * v.get("wg") * v.get("vec") * 4; }
}  // namespace

RUE_KERNEL(stream_read) {
  k.doc = "streaming read + xor reduction of a buffer: the bandwidth roofline (cold pool, GB/s)";
  // The default variant is the best one of the 584 configurations the spike measured: 64-bit loads, 1024 threads,
  // one load in flight, 16 KiB per workgroup, wave32.
  k.shader_axis("vec", {1, 2, 4}, 2);                 // load width in dwords: shader stream_read_vec1/2/4
  k.spec_axis("wg", 0, {128, 256, 512, 1024}, 1024);   // workgroup size
  k.spec_axis("unroll", 1, {1, 2, 4}, 1);              // loads in flight per thread
  k.spec_axis("iters", 2, {1, 2, 4, 8}, 2);            // loop iterations per workgroup
  k.spec_axis("pattern", 3, {0, 1}, 0);                // 0 lane-interleaved, 1 thread-contiguous
  k.subgroup_axis("wave", {32, 64}, 32);
  k.valid = [](const Params& v, const Params& shape) {
    uint64_t tile = tile_bytes(v);
    if (tile < 8192 || tile > 262144) return false;                       // 8 KiB .. 256 KiB per workgroup
    if (v.get("wg") % v.get("wave") != 0) return false;
    return (static_cast<uint64_t>(shape.get("kib")) * 1024) % tile == 0;   // whole tiles only
  };
  k.parity_shapes = {Params{{"kib", 512}}, Params{{"kib", 3072}}};
  k.bench_shapes = {Params{{"kib", 1024 * 1024}}, Params{{"kib", 256 * 1024}}, Params{{"kib", 16 * 1024}}, Params{{"kib", 4 * 1024}}};
  k.generate = [](const GenCtx& c) {
    const size_t bytes = static_cast<size_t>(c.shape.get("kib")) * 1024;
    const size_t words = bytes / 4;
    const uint64_t tile = tile_bytes(c.variant);
    const size_t ntiles = bytes / tile;
    Problem p;
    BufferSpec src;
    src.name = "src";
    src.role = Role::Weights;
    src.bytes = bytes;
    src.init.resize(bytes);
    uint32_t* w = reinterpret_cast<uint32_t*>(src.init.data());
    if (c.kind == "adversarial") {   // one distinct bit per position: a mis-indexed load changes the xor
      for (size_t i = 0; i < words; ++i) w[i] = (1u << (i % 32)) ^ (i % 7 == 0 ? 0xFFFFFFFFu : 0u);
    } else {
      c.rng.fill(src.init.data(), bytes);
    }
    p.bufs.push_back(std::move(src));
    BufferSpec dst;
    dst.name = "dst";
    dst.role = Role::Output;
    dst.bytes = ntiles * 4;
    p.bufs.push_back(std::move(dst));
    p.checks = {Check{1, Elem::U32}};
    p.weight_bytes = bytes;
    p.note = strf("%zu MiB, %zu tiles of %llu KiB", bytes >> 20, ntiles, static_cast<unsigned long long>(tile >> 10));
    p.launches = [ntiles](const std::vector<uint64_t>& a, unsigned) {
      return std::vector<Launch>{Launch::make(PC{a[0], a[1]}, static_cast<uint32_t>(ntiles))};
    };
    p.reference = [ntiles, tile](const Blobs& host, unsigned, Reference& out) {
      const uint32_t* w = reinterpret_cast<const uint32_t*>(host[0].data());
      const size_t tw = tile / 4;
      out.expected[1].resize(ntiles * 4);
      uint32_t* o = reinterpret_cast<uint32_t*>(out.expected[1].data());
      for (size_t t = 0; t < ntiles; ++t) {
        uint32_t x = 0;
        for (size_t i = 0; i < tw; ++i) x ^= w[t * tw + i];
        o[t] = x;
      }
    };
    return p;
  };
}
