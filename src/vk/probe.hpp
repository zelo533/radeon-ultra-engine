// Radeon Ultra Engine, Vulkan core: end-to-end memory probe used by rue-vkinfo and the GPU tests.
// Proves, with a real shader, that (1) what the CPU wrote into an arena is what a kernel reads, and (2) what a kernel
// wrote into an arena is what the CPU reads back, for directly mapped VRAM and for plain VRAM behind the staging path.
#pragma once

#include <string>

#include "vk/memory.hpp"
#include "vk/pipeline.hpp"

namespace rue::vk {

struct MemoryProbe {
  bool requested_mapped = false;
  bool host_visible = false;        // the arena really was directly mapped
  bool device_local = false;
  uint32_t memory_type = 0;
  VkMemoryPropertyFlags flags = 0;
  size_t bytes = 0;
  double upload_gbps = 0;           // CPU -> arena (memcpy through the mapping, or staged copies)
  double download_gbps = 0;         // arena -> CPU
  uint64_t cpu_to_gpu_mismatches = 0;   // shader reads CPU-written data and writes a transform into a host buffer
  uint64_t gpu_to_cpu_mismatches = 0;   // shader writes into the arena, CPU reads it back
  bool ok() const { return cpu_to_gpu_mismatches == 0 && gpu_to_cpu_mismatches == 0; }
  std::string summary() const;
};

// `pc` must contain the context's builtin shaders (PipelineCache::add_shaders(builtin_shaders())).
MemoryProbe run_memory_probe(Context& ctx, PipelineCache& pc, size_t bytes, bool prefer_mapped);

}  // namespace rue::vk
