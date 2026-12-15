// Radeon Ultra Engine, Vulkan core: embedded SPIR-V tables (header only, no Vulkan dependency).
// cmake/RueShaders.cmake compiles GLSL to SPIR-V and generates a .cpp that defines one function returning a ShaderSet
// (a lookup-by-name table over the embedded blobs). The pipeline cache (vk/pipeline.hpp) takes any number of sets.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rue::vk {

struct ShaderBlob {
  const char* name;       // file stem of the GLSL source, or the name of a "rue:variant" / VARIANT
  const uint32_t* code;   // SPIR-V words (4-byte aligned)
  size_t bytes;           // size in bytes (multiple of 4)
};

class ShaderSet {
 public:
  ShaderSet() = default;
  ShaderSet(const ShaderBlob* blobs, size_t count) : blobs_(blobs), count_(count) {}
  const ShaderBlob* begin() const { return blobs_; }
  const ShaderBlob* end() const { return blobs_ + count_; }
  size_t size() const { return count_; }
  const ShaderBlob* find(const char* name) const {
    for (size_t i = 0; i < count_; ++i)
      if (std::strcmp(blobs_[i].name, name) == 0) return &blobs_[i];
    return nullptr;
  }

 private:
  const ShaderBlob* blobs_ = nullptr;
  size_t count_ = 0;
};

}  // namespace rue::vk
