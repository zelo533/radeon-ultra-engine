#include "vk/probe.hpp"

#include <vector>

#include "vk/recorder.hpp"

namespace rue::vk {

namespace {
struct XorPC {
  uint64_t src, dst;
  uint32_t n, seed;
};
struct FillPC {
  uint64_t dst;
  uint32_t n, seed;
};
constexpr uint32_t kSeed = 0x1234567u;
}  // namespace

std::string MemoryProbe::summary() const {
  return strf("%s memory type %u (flags 0x%x%s%s), %.0f MiB: upload %.2f GB/s, download %.2f GB/s; shader reads CPU data: %llu mismatches; "
              "CPU reads shader data: %llu mismatches => %s",
              host_visible ? (device_local ? "directly mapped VRAM:" : "host memory:") : "plain VRAM (staged):", memory_type, static_cast<unsigned>(flags),
              device_local ? " device-local" : "", host_visible ? " host-visible" : "", bytes / 1048576.0, upload_gbps, download_gbps,
              static_cast<unsigned long long>(cpu_to_gpu_mismatches), static_cast<unsigned long long>(gpu_to_cpu_mismatches), ok() ? "PASS" : "FAIL");
}

MemoryProbe run_memory_probe(Context& ctx, PipelineCache& pcache, size_t bytes, bool prefer_mapped) {
  MemoryProbe r;
  r.requested_mapped = prefer_mapped;
  bytes = align_up(bytes, 4096);
  r.bytes = bytes;
  const uint32_t n = static_cast<uint32_t>(bytes / 4);

  Arena::Options ao;
  ao.bytes = bytes;
  ao.kind = Arena::Kind::Device;
  ao.prefer_mapped = prefer_mapped;
  ao.name = "probe-src";
  Arena src(ctx, ao);
  ao.name = "probe-dst";
  Arena dst(ctx, ao);
  HostBuffer out(ctx, bytes, HostBuffer::Use::FromDevice, "probe-out");
  r.host_visible = src.host_visible();
  r.device_local = (src.memory_flags() & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
  r.memory_type = src.memory_type();
  r.flags = src.memory_flags();

  Allocation s = src.alloc(bytes), d = dst.alloc(bytes);
  std::vector<uint32_t> host(n);
  for (uint32_t i = 0; i < n; ++i) host[i] = i * 0x9E3779B1u + 12345u;

  double t0 = now_s();
  s.upload(host.data(), bytes);
  r.upload_gbps = bytes / (now_s() - t0) / 1e9;

  // (1) shader reads what the CPU wrote, writes a transform into the host buffer
  const Pipeline& px = pcache.get("probe_xor", {}, 32);
  const Pipeline& pf = pcache.get("fill_index", {}, 32);
  Recorder rec(ctx);
  Submitter sub(ctx);
  rec.begin();
  rec.dispatch(px, XorPC{s.address, out.address(), n, kSeed}, (n + 255) / 256);
  rec.end();
  sub.submit(rec);
  sub.wait();
  const uint32_t* o = out.as<uint32_t>();
  for (uint32_t i = 0; i < n; ++i)
    if (o[i] != host[i] * 2654435761u + i + kSeed) ++r.cpu_to_gpu_mismatches;

  // (2) shader writes into the arena, the CPU reads it back
  rec.begin();
  rec.dispatch(pf, FillPC{d.address, n, kSeed}, (n + 255) / 256);
  rec.end();
  sub.submit(rec);
  sub.wait();
  std::vector<uint32_t> back(n);
  t0 = now_s();
  d.download(back.data(), bytes);
  r.download_gbps = bytes / (now_s() - t0) / 1e9;
  for (uint32_t i = 0; i < n; ++i)
    if (back[i] != i * 40503u + kSeed) ++r.gpu_to_cpu_mismatches;
  return r;
}

}  // namespace rue::vk
