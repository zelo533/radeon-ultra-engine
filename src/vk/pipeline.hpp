// Radeon Ultra Engine, Vulkan core: compute pipelines from embedded SPIR-V.
//
//
// Conventions every kernel follows (GLSL side: src/vk/glsl/include/rue_bda.glsl):
//  * no descriptor sets: buffers are reached through buffer_reference pointers that arrive in the push-constant block
//    (at most 256 bytes, std430 layout; 64-bit members first to avoid padding questions);
//  * one pipeline layout for everything (Context::pipeline_layout());
//  * a pipeline is identified by (shader name, specialization constants, required subgroup size): wave32 is the default,
//    64 is selectable, 0 leaves the driver default (64 on RADV compute).
#pragma once

#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "vk/context.hpp"
#include "vk/shader_blob.hpp"

namespace rue::vk {

// Specialization constants by id. All values are 32-bit (uint, int or a float's bits).
struct SpecConsts {
  std::vector<std::pair<uint32_t, uint32_t>> items;   // (constant_id, value), kept sorted by id
  SpecConsts& set(uint32_t id, uint32_t value);
  SpecConsts& set_i(uint32_t id, int32_t value) { return set(id, static_cast<uint32_t>(value)); }
  SpecConsts& set_f(uint32_t id, float value) {
    uint32_t u;
    std::memcpy(&u, &value, 4);
    return set(id, u);
  }
  bool operator==(const SpecConsts& o) const { return items == o.items; }
  std::string str() const;   // "0=128,1=32"
};

struct PipelineDesc {
  std::string shader;          // name in a registered ShaderSet
  SpecConsts spec;
  uint32_t subgroup = 32;      // required subgroup size (32 or 64); 0 = driver default
  bool full_subgroups = true;  // REQUIRE_FULL_SUBGROUPS (needs local_size_x to be a multiple of `subgroup`); ignored when subgroup == 0
  std::string key() const;     // "shader|0=128,1=32|w32"
};

class Pipeline {
 public:
  VkPipeline handle() const { return handle_; }
  const PipelineDesc& desc() const { return desc_; }
  const std::string& name() const { return desc_.shader; }
 private:
  friend class PipelineCache;
  VkPipeline handle_ = VK_NULL_HANDLE;
  PipelineDesc desc_;
};

class PipelineCache {
 public:
  explicit PipelineCache(Context& ctx);
  ~PipelineCache();
  PipelineCache(const PipelineCache&) = delete;
  PipelineCache& operator=(const PipelineCache&) = delete;

  // Registers a table of embedded shaders (the set must outlive the cache: they are static data).
  void add_shaders(const ShaderSet& set);
  bool has_shader(const std::string& name) const;
  std::vector<std::string> shader_names() const;

  // Returns the pipeline for `desc`, creating it on first use. References stay valid until the cache is destroyed.
  // Throws rue::Error (unknown shader name, bad subgroup size, driver failure) with the key in the message.
  const Pipeline& get(const PipelineDesc& desc);
  const Pipeline& get(const std::string& shader, const SpecConsts& spec = {}, uint32_t subgroup = 32);

  size_t pipeline_count() const { return pipelines_.size(); }
  double total_create_ms() const { return create_ms_; }

  // Writes the driver's pipeline-cache blob (VkPipelineCache). It is read back at the next start when
  // Context::Options::pipeline_cache_file (or RUE_PIPELINE_CACHE) names the same file. Errors are warnings.
  void save_driver_cache(const std::string& path) const;

 private:
  Context& ctx_;
  std::map<std::string, const ShaderBlob*> blobs_;
  std::map<std::string, VkShaderModule> modules_;
  std::map<std::string, std::unique_ptr<Pipeline>> pipelines_;
  double create_ms_ = 0;
};

}  // namespace rue::vk
