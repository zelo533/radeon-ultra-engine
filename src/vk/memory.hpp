// Radeon Ultra Engine, Vulkan core: arenas (device memory), the step buffer (host-visible), and an arena set.
//
//
// Memory lives in arenas: one VkBuffer (<= 2 GiB, SHADER_DEVICE_ADDRESS) bound to one VkDeviceMemory. Tensors are
// sub-allocated inside an arena, 256-byte aligned, and handed to kernels as 64-bit device addresses. The card has a
// full-size BAR: the device-local heap offers DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT types, so an arena created with
// prefer_mapped writes weights straight into VRAM through its mapping (no staging copy). Where no such type exists the
// arena is plain VRAM and upload() goes through a staging buffer and vkCmdCopyBuffer: same API, slower.
#pragma once

#include <string>
#include <vector>

#include "vk/context.hpp"

namespace rue::vk {

class Arena;

// A sub-allocation. Plain value; valid while its arena lives.
struct Allocation {
  Arena* arena = nullptr;
  size_t offset = 0;      // from the start of the arena's buffer
  size_t size = 0;        // requested size (the reserved range is rounded up to the alignment)
  uint64_t address = 0;   // device address of the first byte
  bool valid() const { return arena != nullptr; }
  // Host pointer when the arena is host visible (direct mapped VRAM or host memory), else nullptr.
  uint8_t* host() const;
  void upload(const void* src, size_t bytes, size_t at = 0) const;   // direct memcpy or staged copy
  void download(void* dst, size_t bytes, size_t at = 0) const;       // after the GPU work finished
};

class Arena {
 public:
  enum class Kind {
    Device,         // weights, activations, scratch: VRAM; mapped through the BAR when prefer_mapped and available
    HostToDevice,   // CPU writes, GPU reads: BAR VRAM when available (the GPU reads at VRAM speed), else host memory
    DeviceToHost,   // GPU writes, CPU reads: cached host memory
    Mail,           // GPU writes, CPU polls inside a submit: Context::MemClass::HostMail when enabled, else as DeviceToHost
  };
  struct Options {
    size_t bytes = 0;               // capacity, at most kMaxArenaBytes
    Kind kind = Kind::Device;
    bool prefer_mapped = true;      // Kind::Device only: use the BAR (DeviceMapped) type when direct_map_available()
    std::string name = "arena";
    bool concurrent = false;        // shared between the main queue and Context::copy_queue (VK_SHARING_MODE_CONCURRENT; no effect without a copy queue)
    bool stream = false;            // streaming memory: read once per pass, never worth a place in the Infinity Cache (see vk/cache_policy.hpp); only device-local AMD memory is affected
  };

  Arena(Context& ctx, const Options& opts);   // throws rue::Error (size, budget, driver failure)
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&&) = delete;                    // Allocation holds Arena*: arenas do not move

  size_t capacity() const { return capacity_; }
  size_t used() const { return used_; }
  size_t free_bytes() const { return capacity_ - used_; }
  const std::string& name() const { return name_; }
  VkBuffer buffer() const { return buffer_; }
  uint64_t address(size_t offset = 0) const { return base_address_ + offset; }
  bool host_visible() const { return host_ != nullptr; }
  bool no_allocate() const { return no_allocate_; }   // the memory is mapped so that reading it does not allocate in the Infinity Cache
  bool direct_mapped_vram() const { return direct_vram_; }   // host_visible AND the memory is device local
  VkMemoryPropertyFlags memory_flags() const { return flags_; }
  uint32_t memory_type() const { return memory_type_; }
  uint8_t* host(size_t offset = 0) const;   // throws Error when not host visible

  // Bump allocation (throws rue::Error with the numbers when full). `align` must be a power of two.
  Allocation alloc(size_t bytes, size_t align = kAllocAlign);
  size_t mark() const { return used_; }                 // release(mark) frees everything allocated after it
  void release(size_t mark) { used_ = mark < used_ ? mark : used_; }
  void reset() { used_ = 0; }

  // Raw range access (offset from the start of the buffer).
  void upload(size_t offset, const void* src, size_t bytes);     // memcpy through the mapping, else staged
  void download(size_t offset, void* dst, size_t bytes);         // read back; caller waited for the GPU (large reads of mapped VRAM are staged: uncached BAR reads are ~300x slower)
  void fill_zero(size_t offset, size_t bytes);                   // host-side or via vkCmdFillBuffer (one-shot)
  void fill_hash(size_t offset, size_t bytes, uint32_t seed, size_t slice = 16384);   // slices of `slice` bytes, each filled with another pseudo-random 32-bit word (every bit pattern: NaN, inf, huge, denormal, any integer)
  void fill_u32(size_t offset, size_t bytes, uint32_t pattern);  // the same with a 32-bit pattern (poison tests: GpuPrefill::set_poison); 4-byte aligned range

 private:
  Context& ctx_;
  std::string name_;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  uint8_t* host_ = nullptr;
  uint64_t base_address_ = 0;
  size_t capacity_ = 0, used_ = 0;
  VkMemoryPropertyFlags flags_ = 0;
  uint32_t memory_type_ = 0, heap_ = 0;
  uint64_t alloc_bytes_ = 0;
  bool direct_vram_ = false;
  bool no_allocate_ = false;
};

// The "step buffer" and friends: a persistently mapped, host-visible buffer addressed by kernels like any other memory.
// Per-token inputs (token ids, positions, drafted tokens) are written here so the recorded command buffers never change.
class HostBuffer {
 public:
  enum class Use {
    ToDevice,     // the CPU writes it, kernels read it: BAR VRAM when the BAR is full-size, else host memory
    FromDevice,   // kernels write it, the CPU reads it: cached host memory
    Both,         // cached host memory
  };
  HostBuffer(Context& ctx, size_t bytes, Use use, const std::string& name = "host");
  size_t size() const { return arena_.capacity(); }
  uint8_t* data() const { return arena_.host(); }
  template <class T>
  T* as(size_t byte_offset = 0) const { return reinterpret_cast<T*>(arena_.host(byte_offset)); }
  uint64_t address(size_t byte_offset = 0) const { return arena_.address(byte_offset); }
  VkBuffer buffer() const { return arena_.buffer(); }
  bool in_vram() const { return arena_.direct_mapped_vram(); }
  VkMemoryPropertyFlags memory_flags() const { return arena_.memory_flags(); }
  Arena& arena() { return arena_; }

 private:
  Arena arena_;
};

// Many arenas behind one allocate() call: the model does not fit in one 2 GiB buffer. New arenas are created on demand,
// each at most `chunk` bytes, and the device-memory budget (minus a reserve) is checked before every one.
class ArenaSet {
 public:
  struct Options {
    size_t chunk = kMaxArenaBytes;      // size of each new arena (grows to fit one big request)
    size_t expect = 0;                  // 0 = unknown. Else the bytes the caller will allocate in all (with the alignment slack): a new arena is no larger than what is still expected
                                        // (a set that needs 2.6 GiB then holds 2 GiB + 0.6 GiB, not 2 GiB + 2 GiB: the last arena of v1.2.0's sequence state was allocated whole)
    uint64_t reserve = Context::default_reserve();   // VRAM left alone (other processes, the desktop)
    bool prefer_mapped = true;
    std::string name = "weights";
    bool stream = false;                // every new arena is streaming memory (Arena::Options::stream)
  };
  explicit ArenaSet(Context& ctx);
  ArenaSet(Context& ctx, const Options& opts);
  // Throws rue::Error when `bytes` exceeds one arena, or when the budget (minus reserve) cannot hold it.
  Allocation alloc(size_t bytes, size_t align = kAllocAlign);
  size_t arena_count() const { return arenas_.size(); }
  size_t capacity() const;
  size_t used() const;                  // sum of the bumped bytes (including alignment padding)
  Arena& arena(size_t i) { return *arenas_[i]; }
  void clear();                         // frees every arena (all Allocations become invalid)

 private:
  Context& ctx_;
  Options opts_;
  std::vector<std::unique_ptr<Arena>> arenas_;
};

}  // namespace rue::vk
