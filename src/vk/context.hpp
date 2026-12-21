// Radeon Ultra Engine, Vulkan core: instance, device, queue, feature checks, memory-type policy.
//
//
// Decisions (all measured on the RX 7900 XT, see docs/DEV.md and spike/):
//  * one device: the first RDNA3 desktop card (gpu_family.hpp; RUE_DEVICE overrides: an index, "0x<pci id>", or a name substring);
//  * one graphics+compute queue (the compute-only family is 20 % slower per dependent dispatch);
//  * no descriptor sets: kernels get 64-bit buffer device addresses in push constants (see vk/pipeline.hpp);
//  * everything the engine relies on is checked at start-up and a missing item is reported by name.
#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "vk/gpu_family.hpp"
#include "vk/vk_common.hpp"

namespace rue::vk {

class HostBuffer;

// One memory heap with its live budget (VK_EXT_memory_budget when available, else size minus what we allocated).
struct HeapInfo {
  uint32_t index = 0;
  uint64_t size = 0;
  uint64_t budget = 0;    // what this process may use in total
  uint64_t usage = 0;     // what this process uses now (driver view)
  bool device_local = false;
};

struct MemoryTypeInfo {
  uint32_t index = 0;
  uint32_t heap = 0;
  VkMemoryPropertyFlags flags = 0;
  bool usable = true;   // false for types the engine never uses (AMD device-coherent / uncached types)
};

struct CoopMatrixProps {   // one VkCooperativeMatrixPropertiesKHR row
  uint32_t m = 0, n = 0, k = 0;
  VkComponentTypeKHR a = VK_COMPONENT_TYPE_FLOAT16_KHR, b = a, c = a, result = a;
  bool saturating = false;
  VkScopeKHR scope = VK_SCOPE_SUBGROUP_KHR;
};

struct DeviceInfo {
  std::string name;
  std::string driver_name, driver_info;   // e.g. "radv", "Mesa 26.3.1"
  uint32_t vendor_id = 0, device_id = 0, api_version = 0, driver_version = 0;
  VkPhysicalDeviceType type = VK_PHYSICAL_DEVICE_TYPE_OTHER;
  uint32_t physical_index = 0;            // index in the enumeration order of the instance
  GpuFamily family = GpuFamily::Unknown;  // RDNA3 chip (gpu_family.hpp); Unknown = not a supported card (the user named it with RUE_DEVICE)
  uint32_t compute_units = 0;             // VK_AMD_shader_core_properties: engines x arrays x CUs per array (0 = not reported); information only
  uint64_t vram_limit = 0;                // RUE_VRAM_LIMIT_MIB in bytes (0 = none): emulates a smaller card, see Context::vram_limit_bytes

  uint32_t queue_family = 0;
  VkQueueFlags queue_flags = 0;
  uint32_t queue_family_count = 0;
  uint32_t timestamp_valid_bits = 0;
  double timestamp_period_ns = 0;

  uint32_t subgroup_default = 0, subgroup_min = 0, subgroup_max = 0;
  VkSubgroupFeatureFlags subgroup_ops = 0;
  uint32_t max_push_constants = 0;
  uint64_t max_buffer_size = 0, max_alloc_size = 0;
  uint32_t max_workgroup_size[3] = {}, max_workgroup_invocations = 0, max_workgroup_count[3] = {};
  uint32_t max_shared_memory = 0;
  bool dot8_signed_accelerated = false;   // integerDotProduct4x8BitPackedSignedAccelerated

  bool memory_budget_ext = false;
  bool coop_matrix = false;               // VK_KHR_cooperative_matrix enabled
  std::vector<CoopMatrixProps> coop_props;

  std::vector<HeapInfo> heaps;
  std::vector<MemoryTypeInfo> types;
  // Memory-type policy results (indices into types, UINT32_MAX = none):
  uint32_t type_device_local = UINT32_MAX;   // DEVICE_LOCAL only, not host visible
  uint32_t type_device_mapped = UINT32_MAX;  // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (BAR memory)
  uint32_t type_host_cached = UINT32_MAX;    // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED, not device local
  uint32_t type_host_coherent = UINT32_MAX;  // HOST_VISIBLE | HOST_COHERENT, not device local
  uint32_t type_host_mail = UINT32_MAX;      // MemClass::HostMail (only with Options::device_coherent and the extension)
  bool device_coherent = false;              // VK_AMD_device_coherent_memory enabled
  bool full_bar = false;                     // the mapped type lives in a heap as large as the largest device-local heap
};

class Context {
 public:
  struct Options {
    std::string device;          // "" = RUE_DEVICE or the default (the first RDNA3 desktop card)
    bool validation = false;     // also RUE_VK_VALIDATION=1: VK_LAYER_KHRONOS_validation when installed
    bool cooperative_matrix = true;   // enable VK_KHR_cooperative_matrix when the device has it (optional feature)
    std::string pipeline_cache_file;  // "" = RUE_PIPELINE_CACHE; initial data of the driver pipeline cache (optional)
    // Optional second queue for copies that run beside the main queue (the Mistral 5 Nano expert fills): a transfer-only family
    // when the device has one (on RADV: sets radv_enable_transfer_queue=true unless the environment has it, so the SDMA engine is
    // exposed), else a queue of another compute family. Off by default: the main queue is unchanged either way.
    bool copy_queue = false;
    // Optional VK_AMD_device_coherent_memory (when the device has it): enables MemClass::HostMail, host memory the card writes
    // past its L2 (DEVICE_COHERENT | DEVICE_UNCACHED_AMD | HOST_CACHED), for mails the host polls inside a submit. Off by default.
    bool device_coherent = false;
  };

  // Throws rue::Error when no device matches or when the device lacks something the engine needs; the message lists
  // every missing item.
  Context();
  explicit Context(const Options& opts);
  ~Context();
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;

  VkInstance instance() const { return instance_; }
  VkPhysicalDevice physical_device() const { return phys_; }
  VkDevice device() const { return dev_; }
  VkQueue queue() const { return queue_; }
  uint32_t queue_family() const { return info_.queue_family; }
  // The second queue of Options::copy_queue (VK_NULL_HANDLE / UINT32_MAX when not asked for or the device has no other family).
  // Buffers it touches must be created with Arena::Options::concurrent (sharing between the two families).
  VkQueue copy_queue() const { return copy_queue_; }
  uint32_t copy_queue_family() const { return copy_family_; }
  const DeviceInfo& info() const { return info_; }
  // Measuring only (env RUE_CALIB_TS=1 and VK_EXT_calibrated_timestamps present): one reading of the card's timestamp clock (microseconds, the unit of
  // StepSubmitter::stamp_us) next to the host's CLOCK_MONOTONIC (seconds, now_s()), taken together; the pair with the smallest deviation of `tries` is returned.
  // false when the extension is not enabled. *dev_us_out is in the same scale as stamp_us values.
  bool calibrated_now(double* host_s, double* dev_us, double* deviation_us = nullptr, int tries = 8) const;

  // The one pipeline layout every pipeline shares: no descriptor sets, push constants [0, 256) for the compute stage.
  VkPipelineLayout pipeline_layout() const { return layout_; }
  // Driver-side pipeline cache (VkPipelineCache) shared by the PipelineCache of this context.
  VkPipelineCache driver_pipeline_cache() const { return driver_cache_; }

  // ---- memory -------------------------------------------------------------------------------------------------
  enum class MemClass {
    DeviceLocal,    // DEVICE_LOCAL, not host visible: plain VRAM
    DeviceMapped,   // DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT: VRAM the CPU can write through the BAR
    HostCached,     // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED in system memory (fast CPU reads)
    HostCoherent,   // HOST_VISIBLE | HOST_COHERENT in system memory
    HostMail,       // HOST_VISIBLE | HOST_COHERENT | HOST_CACHED | DEVICE_COHERENT_AMD | DEVICE_UNCACHED_AMD (Options::device_coherent only)
  };
  // Memory type index for `cls` among `type_bits` (from VkMemoryRequirements), or UINT32_MAX. With the environment
  // variable RUE_NO_DIRECT_MAP=1, DeviceMapped is never offered (used to test the staging fall-back).
  uint32_t find_memory_type(uint32_t type_bits, MemClass cls) const;
  // True when weights can be written straight into VRAM through a mapping (a mapped type exists in a full-size BAR).
  bool direct_map_available() const;

  // Heap sizes with budget and usage, refreshed on every call.
  std::vector<HeapInfo> heap_budgets() const;
  // Bytes still allocatable in the device-local heap that holds our arenas, per the driver budget (VK_EXT_memory_budget)
  // minus `reserve`. Never negative. `reserve` default: RUE_VRAM_RESERVE_MIB (env) or 512 MiB.
  uint64_t device_memory_available(uint64_t reserve = default_reserve()) const;
  static uint64_t default_reserve();
  // RUE_VRAM_LIMIT_MIB (default: no limit, 0): the card pretends to have this much device-local memory. The heap size and budget this class reports
  // are capped to it and an allocation of the engine that would take the device-local heap past it fails with "out of device memory", as it would
  // on a smaller card. For measuring what a 16 GB or 12 GB card would do on a larger one (the weights, caches and workspaces are allocated
  // against the cap; the speed of the smaller card's memory and its CU count are not emulated).
  static uint64_t vram_limit_bytes();
  // Our own allocation counters (Arena constructors/destructors update them).
  void note_alloc(uint32_t heap, int64_t delta_bytes);
  uint64_t allocated_bytes(uint32_t heap) const;

  // ---- one-shot work and host/device copies (not for the hot path) -------------------------------------------------
  // Records into a fresh command buffer, submits it and waits for completion.
  void one_shot(const std::function<void(VkCommandBuffer)>& record);
  // Copies through a staging buffer (used by Arena::upload/download when the memory is not host visible).
  void staged_write(VkBuffer dst, uint64_t dst_offset, const void* src, size_t bytes);
  void staged_read(VkBuffer src, uint64_t src_offset, void* dst, size_t bytes);
  // Device-side copy between two buffers (one-shot, waits).
  void copy_buffer(VkBuffer src, uint64_t src_offset, VkBuffer dst, uint64_t dst_offset, size_t bytes);

  // Human readable report: device, driver, features and limits relied on, heaps and memory types.
  std::string describe() const;

 private:
  void create_instance(const Options& opts);
  void pick_device(const Options& opts);
  void check_and_create_device(const Options& opts);
  void query_memory();
  HostBuffer& staging(size_t min_bytes);

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice phys_ = VK_NULL_HANDLE;
  VkDevice dev_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkQueue copy_queue_ = VK_NULL_HANDLE;
  uint32_t copy_family_ = UINT32_MAX;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkPipelineCache driver_cache_ = VK_NULL_HANDLE;
  VkCommandPool oneshot_pool_ = VK_NULL_HANDLE;
  VkFence oneshot_fence_ = VK_NULL_HANDLE;
  void* fn_calibrated_ = nullptr;   // PFN_vkGetCalibratedTimestampsEXT (measuring only)
  DeviceInfo info_;
  VkPhysicalDeviceMemoryProperties mem_props_{};
  bool no_direct_map_ = false;
  std::vector<int64_t> allocated_;   // per heap
  std::unique_ptr<HostBuffer> staging_;
};

}  // namespace rue::vk
