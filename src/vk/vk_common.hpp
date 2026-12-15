// Radeon Ultra Engine, Vulkan core: shared definitions (Vulkan include, error checking, small helpers).
// Everything in src/vk/ is built on this; no global state anywhere in the component.
#pragma once

#include <vulkan/vulkan.h>

#include <cstddef>
#include <cstdint>
#include <string>

#include "common/common.hpp"

namespace rue::vk {

// Largest push-constant block every kernel may use. ONE pipeline layout (no descriptor sets, one push-constant
// range of this size) is shared by every pipeline; kernels reach their data through 64-bit buffer device addresses.
constexpr uint32_t kPushConstantBytes = 256;

// Largest arena (one VkBuffer + one VkDeviceMemory). Tensors are sub-allocated inside arenas, 256-byte aligned.
constexpr uint64_t kMaxArenaBytes = 2ull << 30;

// Default alignment of every sub-allocation (also what kernels may assume for 128-bit loads).
constexpr size_t kAllocAlign = 256;

inline constexpr size_t align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

const char* result_name(VkResult r);                     // "VK_ERROR_DEVICE_LOST" etc.
[[noreturn]] void vk_fail(VkResult r, const char* what, const char* file, int line);

}  // namespace rue::vk

// Throws rue::Error with the call text, the VkResult name and the source line when `call` does not return VK_SUCCESS.
#define RUE_VK(call)                                                                     \
  do {                                                                                   \
    VkResult rue_vk_r_ = (call);                                                         \
    if (rue_vk_r_ != VK_SUCCESS) ::rue::vk::vk_fail(rue_vk_r_, #call, __FILE__, __LINE__); \
  } while (0)
