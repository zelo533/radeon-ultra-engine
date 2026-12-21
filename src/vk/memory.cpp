#include "vk/memory.hpp"

#include "vk/cache_policy.hpp"

#include <algorithm>
#include <cstring>

namespace rue::vk {

uint8_t* Allocation::host() const { return arena && arena->host_visible() ? arena->host(offset) : nullptr; }
void Allocation::upload(const void* src, size_t bytes, size_t at) const {
  if (!arena) fail("upload into an invalid allocation");
  if (at + bytes > size) fail("upload of %zu bytes at +%zu exceeds the allocation (%zu bytes) in arena '%s'", bytes, at, size, arena->name().c_str());
  arena->upload(offset + at, src, bytes);
}
void Allocation::download(void* dst, size_t bytes, size_t at) const {
  if (!arena) fail("download from an invalid allocation");
  if (at + bytes > size) fail("download of %zu bytes at +%zu exceeds the allocation (%zu bytes) in arena '%s'", bytes, at, size, arena->name().c_str());
  arena->download(offset + at, dst, bytes);
}

Arena::Arena(Context& ctx, const Options& opts) : ctx_(ctx), name_(opts.name) {
  if (opts.bytes == 0) fail("arena '%s': size 0", name_.c_str());
  if (opts.bytes > kMaxArenaBytes) fail("arena '%s': %zu bytes exceeds the %llu byte arena limit", name_.c_str(), opts.bytes,
                                        static_cast<unsigned long long>(kMaxArenaBytes));
  capacity_ = align_up(opts.bytes, kAllocAlign);
  VkDevice dev = ctx.device();

  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = capacity_;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
             VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  const uint32_t fams[2] = {ctx.queue_family(), ctx.copy_queue_family()};
  if (opts.concurrent && fams[1] != UINT32_MAX && fams[1] != fams[0]) {
    bi.sharingMode = VK_SHARING_MODE_CONCURRENT;
    bi.queueFamilyIndexCount = 2;
    bi.pQueueFamilyIndices = fams;
  }
  RUE_VK(vkCreateBuffer(dev, &bi, nullptr, &buffer_));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(dev, buffer_, &mr);

  // Memory-type preference order per kind.
  std::vector<Context::MemClass> order;
  switch (opts.kind) {
    case Kind::Device:
      if (opts.prefer_mapped) order.push_back(Context::MemClass::DeviceMapped);
      order.push_back(Context::MemClass::DeviceLocal);
      break;
    case Kind::HostToDevice:
      order = {Context::MemClass::DeviceMapped, Context::MemClass::HostCoherent, Context::MemClass::HostCached};
      break;
    case Kind::DeviceToHost:
      order = {Context::MemClass::HostCached, Context::MemClass::HostCoherent};
      break;
    case Kind::Mail:
      order = {Context::MemClass::HostMail, Context::MemClass::HostCached, Context::MemClass::HostCoherent};
      break;
  }
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkResult last = VK_ERROR_OUT_OF_DEVICE_MEMORY;
  bool allocated = false;
  const bool wants_stream = icache::wants_stream(name_, opts.stream);
  for (Context::MemClass cls : order) {
    uint32_t t = ctx.find_memory_type(mr.memoryTypeBits, cls);
    if (t == UINT32_MAX) continue;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.pNext = &fi;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = t;
    // RUE_VRAM_LIMIT_MIB: a card of that size has no room for this device-local allocation
    if (const uint64_t lim = ctx.info().vram_limit; lim && (ctx.info().types[t].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
                                                   ctx.info().heaps[ctx.info().types[t].heap].size >= lim &&
                                                   ctx.allocated_bytes(ctx.info().types[t].heap) + mr.size > lim) {
      last = VK_ERROR_OUT_OF_DEVICE_MEMORY;
      continue;
    }
    // streaming memory: the map call made inside vkAllocateMemory carries the no-allocate flag (device-local AMD memory only)
    const bool ask = wants_stream && (ctx.info().types[t].flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && ctx.info().vendor_id == 0x1002;
    {
      icache::ScopedMark mark(mr.size, ask);
      last = vkAllocateMemory(dev, &ai, nullptr, &memory_);
      no_allocate_ = last == VK_SUCCESS && mark.applied();
      if (last == VK_SUCCESS) icache::log_allocation(name_, mr.size, ask, no_allocate_);
    }
    if (last == VK_SUCCESS) {
      memory_type_ = t;
      allocated = true;
      break;
    }
    memory_ = VK_NULL_HANDLE;
  }
  if (!allocated) {
    vkDestroyBuffer(dev, buffer_, nullptr);
    buffer_ = VK_NULL_HANDLE;
    fail("arena '%s': cannot allocate %.1f MiB (%s)%s", name_.c_str(), capacity_ / 1048576.0, result_name(last),
         last == VK_ERROR_OUT_OF_DEVICE_MEMORY ? ": out of device memory" : "");
  }
  const MemoryTypeInfo& ti = ctx.info().types[memory_type_];
  flags_ = ti.flags;
  heap_ = ti.heap;
  alloc_bytes_ = mr.size;
  ctx.note_alloc(heap_, static_cast<int64_t>(alloc_bytes_));
  try {
    RUE_VK(vkBindBufferMemory(dev, buffer_, memory_, 0));
    VkBufferDeviceAddressInfo ai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    ai.buffer = buffer_;
    base_address_ = vkGetBufferDeviceAddress(dev, &ai);
    if (flags_ & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
      void* p = nullptr;
      RUE_VK(vkMapMemory(dev, memory_, 0, VK_WHOLE_SIZE, 0, &p));
      host_ = static_cast<uint8_t*>(p);
    }
  } catch (...) {
    ctx.note_alloc(heap_, -static_cast<int64_t>(alloc_bytes_));
    vkFreeMemory(dev, memory_, nullptr);
    vkDestroyBuffer(dev, buffer_, nullptr);
    throw;
  }
  direct_vram_ = host_ && (flags_ & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
}

Arena::~Arena() {
  VkDevice dev = ctx_.device();
  if (host_) vkUnmapMemory(dev, memory_);
  if (buffer_) vkDestroyBuffer(dev, buffer_, nullptr);
  if (memory_) {
    vkFreeMemory(dev, memory_, nullptr);
    ctx_.note_alloc(heap_, -static_cast<int64_t>(alloc_bytes_));
  }
}

uint8_t* Arena::host(size_t offset) const {
  if (!host_) fail("arena '%s' is not host visible (plain VRAM): use upload()/download()", name_.c_str());
  return host_ + offset;
}

Allocation Arena::alloc(size_t bytes, size_t align) {
  if (align == 0 || (align & (align - 1))) fail("arena '%s': alignment %zu is not a power of two", name_.c_str(), align);
  size_t start = align_up(used_, align);
  size_t end = start + std::max<size_t>(bytes, 1);
  if (end > capacity_)
    fail("arena '%s' is full: %zu bytes requested (align %zu), %zu of %zu used", name_.c_str(), bytes, align, used_, capacity_);
  used_ = align_up(end, kAllocAlign);
  if (used_ > capacity_) used_ = capacity_;
  Allocation a;
  a.arena = this;
  a.offset = start;
  a.size = bytes;
  a.address = base_address_ + start;
  return a;
}

void Arena::upload(size_t offset, const void* src, size_t bytes) {
  if (offset + bytes > capacity_) fail("arena '%s': upload of %zu bytes at %zu exceeds capacity %zu", name_.c_str(), bytes, offset, capacity_);
  if (host_) {
    std::memcpy(host_ + offset, src, bytes);
    return;
  }
  ctx_.staged_write(buffer_, offset, src, bytes);
}

void Arena::download(size_t offset, void* dst, size_t bytes) {
  if (offset + bytes > capacity_) fail("arena '%s': download of %zu bytes at %zu exceeds capacity %zu", name_.c_str(), bytes, offset, capacity_);
  // CPU reads from BAR-mapped VRAM are uncached PCIe reads (measured 0.03 GB/s on the 7900 XT): anything beyond a few
  // words goes through a staging copy instead (about 9 GB/s).
  if (host_ && !(direct_vram_ && bytes > 4096)) {
    std::memcpy(dst, host_ + offset, bytes);
    return;
  }
  ctx_.staged_read(buffer_, offset, dst, bytes);
}

void Arena::fill_zero(size_t offset, size_t bytes) {
  if (offset + bytes > capacity_) fail("arena '%s': fill of %zu bytes at %zu exceeds capacity %zu", name_.c_str(), bytes, offset, capacity_);
  // vkCmdFillBuffer needs 4-byte alignment; handle the ragged ends on the host side only when mapped.
  if (host_ && (offset % 4 || bytes % 4)) {
    std::memset(host_ + offset, 0, bytes);
    return;
  }
  if (offset % 4 || bytes % 4) fail("arena '%s': fill_zero range must be 4-byte aligned", name_.c_str());
  fill_u32(offset, bytes, 0);
}

void Arena::fill_hash(size_t offset, size_t bytes, uint32_t seed, size_t slice) {
  if (offset + bytes > capacity_) fail("arena '%s': fill of %zu bytes at %zu exceeds capacity %zu", name_.c_str(), bytes, offset, capacity_);
  if (offset % 4 || bytes % 4 || slice % 4 || slice == 0) fail("arena '%s': fill_hash range must be 4-byte aligned", name_.c_str());
  VkBuffer b = buffer_;
  ctx_.one_shot([&](VkCommandBuffer cb) {
    uint64_t x = 0x9e3779b97f4a7c15ull ^ seed;
    for (size_t o = 0; o < bytes; o += slice) {
      x ^= x << 13; x ^= x >> 7; x ^= x << 17;
      vkCmdFillBuffer(cb, b, offset + o, std::min(slice, bytes - o), static_cast<uint32_t>(x >> 16));
    }
  });
}

void Arena::fill_u32(size_t offset, size_t bytes, uint32_t pattern) {
  if (offset + bytes > capacity_) fail("arena '%s': fill of %zu bytes at %zu exceeds capacity %zu", name_.c_str(), bytes, offset, capacity_);
  if (offset % 4 || bytes % 4) fail("arena '%s': fill_u32 range must be 4-byte aligned", name_.c_str());
  VkBuffer b = buffer_;
  ctx_.one_shot([&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, b, offset, bytes, pattern); });
}

// ---------------------------------------------------------------------------------------------------------------------

static Arena::Kind arena_kind(HostBuffer::Use u) {
  return u == HostBuffer::Use::ToDevice ? Arena::Kind::HostToDevice : Arena::Kind::DeviceToHost;
}

HostBuffer::HostBuffer(Context& ctx, size_t bytes, Use use, const std::string& name)
    : arena_(ctx, Arena::Options{bytes, arena_kind(use), true, name}) {
  if (!arena_.host_visible()) fail("host buffer '%s' is not host visible", name.c_str());
}

// ---------------------------------------------------------------------------------------------------------------------

ArenaSet::ArenaSet(Context& ctx) : ArenaSet(ctx, Options{}) {}
ArenaSet::ArenaSet(Context& ctx, const Options& opts) : ctx_(ctx), opts_(opts) {}

Allocation ArenaSet::alloc(size_t bytes, size_t align) {
  if (bytes > kMaxArenaBytes - kAllocAlign)
    fail("arena set '%s': one allocation of %.1f MiB does not fit in an arena (limit %.0f MiB)", opts_.name.c_str(), bytes / 1048576.0,
         (kMaxArenaBytes - kAllocAlign) / 1048576.0);
  // try the newest arena first (older ones are normally full), then older ones that still have room
  for (size_t i = arenas_.size(); i-- > 0;) {
    Arena& a = *arenas_[i];
    size_t start = align_up(a.used(), align);
    if (start + std::max<size_t>(bytes, 1) <= a.capacity()) return a.alloc(bytes, align);
  }
  size_t chunk = opts_.chunk;
  if (opts_.expect > 0) {   // the last arena of a set whose total is known: only what is still to come (never less than this request)
    const size_t have = capacity();
    chunk = std::min<size_t>(chunk, align_up(opts_.expect > have ? opts_.expect - have : 0, kAllocAlign));
  }
  size_t want = std::min<size_t>(std::max<size_t>(chunk, bytes + align), kMaxArenaBytes);
  want = std::max(want, align_up(bytes + align, kAllocAlign));
  uint64_t avail = ctx_.device_memory_available(opts_.reserve);
  if (want > avail) {
    // the last arena may be smaller than a chunk: shrink to what is left when the request itself fits
    size_t need = align_up(bytes + align, kAllocAlign);
    if (need > avail)
      fail("arena set '%s': %.1f MiB requested but only %.1f MiB of device memory are available (reserve %.0f MiB kept free; "
           "budget-based, RUE_VRAM_RESERVE_MIB changes the reserve)",
           opts_.name.c_str(), need / 1048576.0, avail / 1048576.0, opts_.reserve / 1048576.0);
    want = need;
  }
  Arena::Options ao;
  ao.bytes = want;
  ao.kind = Arena::Kind::Device;
  ao.prefer_mapped = opts_.prefer_mapped;
  ao.name = opts_.name + "#" + std::to_string(arenas_.size());
  ao.stream = opts_.stream;
  arenas_.push_back(std::make_unique<Arena>(ctx_, ao));
  return arenas_.back()->alloc(bytes, align);
}

size_t ArenaSet::capacity() const {
  size_t s = 0;
  for (auto& a : arenas_) s += a->capacity();
  return s;
}
size_t ArenaSet::used() const {
  size_t s = 0;
  for (auto& a : arenas_) s += a->used();
  return s;
}
void ArenaSet::clear() { arenas_.clear(); }

}  // namespace rue::vk
