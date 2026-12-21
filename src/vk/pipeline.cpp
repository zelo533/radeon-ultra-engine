#include "vk/pipeline.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <fstream>

namespace rue::vk {

SpecConsts& SpecConsts::set(uint32_t id, uint32_t value) {
  for (auto& it : items)
    if (it.first == id) {
      it.second = value;
      return *this;
    }
  items.emplace_back(id, value);
  std::sort(items.begin(), items.end());
  return *this;
}

std::string SpecConsts::str() const {
  std::string s;
  for (auto& it : items) s += (s.empty() ? "" : ",") + strf("%u=%u", it.first, it.second);
  return s;
}

std::string PipelineDesc::key() const { return strf("%s|%s|w%u%s", shader.c_str(), spec.str().c_str(), subgroup, full_subgroups ? "" : "n"); }

PipelineCache::PipelineCache(Context& ctx) : ctx_(ctx) {}

PipelineCache::~PipelineCache() {
  VkDevice dev = ctx_.device();
  vkDeviceWaitIdle(dev);
  for (auto& p : pipelines_) vkDestroyPipeline(dev, p.second->handle_, nullptr);
  for (auto& m : modules_) vkDestroyShaderModule(dev, m.second, nullptr);
}

void PipelineCache::add_shaders(const ShaderSet& set) {
  for (const ShaderBlob& b : set) {
    auto it = blobs_.find(b.name);
    if (it != blobs_.end() && it->second != &b) fail("shader '%s' is registered twice", b.name);
    blobs_[b.name] = &b;
  }
}

bool PipelineCache::has_shader(const std::string& name) const { return blobs_.count(name) != 0; }

std::vector<std::string> PipelineCache::shader_names() const {
  std::vector<std::string> v;
  for (auto& b : blobs_) v.push_back(b.first);
  return v;
}

const Pipeline& PipelineCache::get(const std::string& shader, const SpecConsts& spec, uint32_t subgroup) {
  PipelineDesc d;
  d.shader = shader;
  d.spec = spec;
  d.subgroup = subgroup;
  return get(d);
}

const Pipeline& PipelineCache::get(const PipelineDesc& desc) {
  const std::string key = desc.key();
  auto it = pipelines_.find(key);
  if (it != pipelines_.end()) return *it->second;

  auto bi = blobs_.find(desc.shader);
  if (bi == blobs_.end()) fail("pipeline '%s': no embedded shader named '%s'", key.c_str(), desc.shader.c_str());
  const DeviceInfo& di = ctx_.info();
  if (desc.subgroup != 0 && (desc.subgroup < di.subgroup_min || desc.subgroup > di.subgroup_max || (desc.subgroup & (desc.subgroup - 1))))
    fail("pipeline '%s': required subgroup size %u not supported (device %u..%u)", key.c_str(), desc.subgroup, di.subgroup_min, di.subgroup_max);

  double t0 = now_s();
  VkDevice dev = ctx_.device();
  VkShaderModule mod;
  auto mi = modules_.find(desc.shader);
  if (mi != modules_.end()) {
    mod = mi->second;
  } else {
    VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    mci.codeSize = bi->second->bytes;
    mci.pCode = bi->second->code;
    VkResult r = vkCreateShaderModule(dev, &mci, nullptr, &mod);
    if (r != VK_SUCCESS) fail("shader module '%s': %s", desc.shader.c_str(), result_name(r));
    modules_[desc.shader] = mod;
  }

  std::vector<VkSpecializationMapEntry> entries;
  std::vector<uint32_t> data;
  for (auto& s : desc.spec.items) {
    entries.push_back({s.first, static_cast<uint32_t>(data.size() * 4), 4});
    data.push_back(s.second);
  }
  VkSpecializationInfo si{};
  si.mapEntryCount = static_cast<uint32_t>(entries.size());
  si.pMapEntries = entries.data();
  si.dataSize = data.size() * 4;
  si.pData = data.data();

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  rs.requiredSubgroupSize = desc.subgroup;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = ctx_.pipeline_layout();
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.pNext = desc.subgroup ? &rs : nullptr;
  ci.stage.flags = (desc.subgroup && desc.full_subgroups) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = mod;
  ci.stage.pName = "main";
  ci.stage.pSpecializationInfo = entries.empty() ? nullptr : &si;
  VkPipeline pl;
  static const bool trace = std::getenv("RUE_PIPE_TRACE") != nullptr;   // diagnostics: name every pipeline before the driver compiles it (a compiler crash then has a culprit)
  if (trace) std::fprintf(stderr, "pipeline: %s\n", key.c_str());
  VkResult r = vkCreateComputePipelines(dev, ctx_.driver_pipeline_cache(), 1, &ci, nullptr, &pl);
  if (r != VK_SUCCESS) fail("pipeline '%s' creation failed: %s", key.c_str(), result_name(r));

  auto p = std::make_unique<Pipeline>();
  p->handle_ = pl;
  p->desc_ = desc;
  const Pipeline& ref = *p;
  pipelines_[key] = std::move(p);
  create_ms_ += (now_s() - t0) * 1e3;
  return ref;
}

void PipelineCache::save_driver_cache(const std::string& path) const {
  VkDevice dev = ctx_.device();
  size_t n = 0;
  if (vkGetPipelineCacheData(dev, ctx_.driver_pipeline_cache(), &n, nullptr) != VK_SUCCESS || n == 0) {
    RUE_WARN("pipeline cache: nothing to save");
    return;
  }
  std::vector<char> buf(n);
  if (vkGetPipelineCacheData(dev, ctx_.driver_pipeline_cache(), &n, buf.data()) < 0) {
    RUE_WARN("pipeline cache: vkGetPipelineCacheData failed");
    return;
  }
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  if (!f) {
    RUE_WARN("pipeline cache: cannot write %s", path.c_str());
    return;
  }
  f.write(buf.data(), static_cast<std::streamsize>(n));
}

}  // namespace rue::vk
