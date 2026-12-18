#include "vk/cache_policy.hpp"

#include <dlfcn.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#include <cstdarg>
#include <linux/ioctl.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#include "common/common.hpp"

// The pieces of the kernel's public header include/uapi/drm/amdgpu_drm.h that this file needs (copied, so that the build
// does not depend on a header package): the GEM_VA command, the first fields of its argument, the map operation and the
// no-allocate flag.
namespace {
constexpr unsigned kDrmCommandBase = 0x40;                       // DRM_COMMAND_BASE (include/uapi/drm/drm.h)
constexpr unsigned kAmdgpuGemVa = 0x08;                          // DRM_AMDGPU_GEM_VA
constexpr uint32_t kVaOpMap = 1;                                 // AMDGPU_VA_OP_MAP
constexpr uint32_t kVaOpUnmap = 2;                               // AMDGPU_VA_OP_UNMAP
constexpr uint32_t kVaOpReplace = 4;                             // AMDGPU_VA_OP_REPLACE
constexpr uint32_t kVmPageNoAlloc = 1u << 9;                     // AMDGPU_VM_PAGE_NOALLOC
struct GemVa {                                                   // struct drm_amdgpu_gem_va
  uint32_t handle, pad, operation, flags;
  uint64_t va_address, offset_in_bo, map_size;
};
static_assert(sizeof(GemVa) == 40, "drm_amdgpu_gem_va layout");
// Newer kernels append fields to the argument (the timeline syncobjs: 64 bytes in all); the head of the structure is never changed,
// so a request whose argument is at least sizeof(GemVa) bytes starts with these fields.

struct ThreadMark {
  bool armed = false;
  uint64_t bytes = 0;      // the map call must cover at least this much
  bool consumed = false;   // a map call carried the flag
};
thread_local ThreadMark t_mark;

std::atomic<int> g_enabled{-1};       // -1 not read yet
std::atomic<bool> g_refused{false};
std::atomic<uint32_t> g_asked{0}, g_flagged{0}, g_refused_n{0};
std::atomic<uint64_t> g_flagged_bytes{0};
std::once_flag g_refused_logged;

// The maps that carry the flag, for set_streaming(): what the driver asked for, so that the same range can be mapped again with other flags.
struct FlaggedMap { int fd; unsigned long request; GemVa va; };
std::mutex g_maps_mutex;
std::vector<FlaggedMap> g_maps;
bool g_streaming = true;   // the flagged maps carry the flag now
using IoctlFn = int (*)(int, unsigned long, ...);
std::atomic<IoctlFn> g_test_real{nullptr};   // unit tests: stands in for the C library's ioctl
}  // namespace

// The C library's ioctl() is reached through here for every call of the process (the executable's definition comes first
// in the lookup order). The call is passed on unchanged except for one map call per armed allocation.
extern "C" __attribute__((visibility("default"))) int ioctl(int fd, unsigned long request, ...) {
  static const IoctlFn libc_ioctl = reinterpret_cast<IoctlFn>(dlsym(RTLD_NEXT, "ioctl"));
  const IoctlFn test_real = g_test_real.load(std::memory_order_relaxed);
  const IoctlFn real = test_real ? test_real : libc_ioctl;
  va_list ap;
  va_start(ap, request);
  void* arg = va_arg(ap, void*);
  va_end(ap);
  static const bool trace_maps = [] { const char* v = std::getenv("RUE_IC_LOG"); return v && v[0] == '2'; }();
  const bool is_gem_va = arg && _IOC_TYPE(request) == 'd' && _IOC_NR(request) == kDrmCommandBase + kAmdgpuGemVa && _IOC_SIZE(request) >= sizeof(GemVa);
  ThreadMark& mark = t_mark;
  const bool armed = mark.armed;
  if (trace_maps && is_gem_va) {
    const GemVa* a = static_cast<const GemVa*>(arg);
    if (a->operation == kVaOpMap && a->map_size >= (4u << 20)) {
      Dl_info di{};
      dladdr(__builtin_return_address(0), &di);
      std::fprintf(stderr, "ic: map %9.2f MiB op %u flags 0x%x tid %ld from %s%s (mark %llu bytes)\n", a->map_size / 1048576.0, a->operation, a->flags, static_cast<long>(syscall(SYS_gettid)),
                   di.dli_fname ? di.dli_fname : "?", armed ? " ARMED" : "", static_cast<unsigned long long>(mark.bytes));
    }
  }
  if (armed && !mark.consumed && is_gem_va && !g_refused.load(std::memory_order_relaxed)) {
    GemVa* a = static_cast<GemVa*>(arg);
    if (a->operation == kVaOpMap && a->map_size >= mark.bytes && !(a->flags & kVmPageNoAlloc)) {
      const uint32_t before = a->flags;
      // RUE_IC_TEST_REFUSE=1 (tests): also set a flag bit the kernel does not know, so that the kernel really refuses the call
      static const bool test_refuse = std::getenv("RUE_IC_TEST_REFUSE") != nullptr;
      a->flags |= kVmPageNoAlloc | (test_refuse ? (1u << 31) : 0u);
      int r = real(fd, request, arg);
      if (r == 0) {
        mark.consumed = true;
        g_flagged.fetch_add(1);
        g_flagged_bytes.fetch_add(a->map_size);
        std::lock_guard<std::mutex> lock(g_maps_mutex);
        g_maps.push_back({fd, request, *a});
        return 0;
      }
      // failed: the same call without the flag. When that works, the flag was the reason: it is not tried again.
      const int err = errno;
      a->flags = before;
      const int r2 = real(fd, request, arg);
      if (r2 == 0) {
        g_refused_n.fetch_add(1);
        g_refused.store(true);
        std::call_once(g_refused_logged, [&] {
          std::fprintf(stderr, "rue: the kernel refused the no-allocate cache flag on a memory map (errno %d); the engine runs without it\n", err);
        });
      }
      return r2;
    }
  }
  if (is_gem_va && static_cast<const GemVa*>(arg)->operation == kVaOpUnmap) {   // the memory is being freed: its range must not be mapped again
    const uint64_t va = static_cast<const GemVa*>(arg)->va_address;
    std::lock_guard<std::mutex> lock(g_maps_mutex);
    std::erase_if(g_maps, [va](const FlaggedMap& m) { return m.va.va_address == va; });
  }
  return real(fd, request, arg);
}

namespace rue::vk::icache {

// What an unset RUE_INFINITY_CACHE means. On: measured in every configuration the engine runs in (plain decode, windows, drafted rounds, greedy and sampled, contexts up to 60,000 tokens:
// +1.8 to +7 % decode, the same text), together with set_streaming() around the batched prompt read, which would lose 7 to 30 % with the flag.
static constexpr bool kDefaultOn = true;

static bool off_word(const std::string& v) { return v == "0" || v == "off" || v == "no" || v == "false"; }
static bool on_word(const std::string& v) { return v == "1" || v == "on" || v == "yes" || v == "true"; }

static void read_enabled() {
  if (g_enabled.load() >= 0) return;
  const std::string v = env_str("RUE_INFINITY_CACHE");
  int expected = -1;
  g_enabled.compare_exchange_strong(expected, off_word(v) ? 0 : on_word(v) ? 1 : kDefaultOn ? 1 : 0);
}
void set_enabled(bool on) { g_enabled.store(on ? 1 : 0); }
bool enabled() {
  read_enabled();
  return g_enabled.load() == 1;
}

namespace {
struct Override {
  bool present = false;
  std::vector<std::string> add, sub;
  bool all = false, none = false;
};
const Override& override_list() {
  static const Override o = [] {
    Override r;
    const std::string v = env_str("RUE_IC_ARENAS");
    if (v.empty()) return r;
    r.present = true;
    size_t i = 0;
    while (i <= v.size()) {
      size_t j = v.find(',', i);
      if (j == std::string::npos) j = v.size();
      std::string t = v.substr(i, j - i);
      i = j + 1;
      if (t.empty()) continue;
      if (t == "all") r.all = true;
      else if (t == "none") r.none = true;
      else if (t[0] == '-') r.sub.push_back(t.substr(1));
      else r.add.push_back(t);
    }
    return r;
  }();
  return o;
}
bool has_prefix(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
}  // namespace

bool wants_stream(const std::string& name, bool engine_choice) {
  if (!enabled()) return false;
  const Override& o = override_list();
  if (!o.present) return engine_choice;
  bool want = o.all;
  for (const auto& p : o.add) if (has_prefix(name, p)) want = true;
  for (const auto& p : o.sub) if (has_prefix(name, p)) want = false;
  return want;
}

ScopedMark::ScopedMark(uint64_t bytes, bool stream) {
  if (!stream || !enabled() || g_refused.load()) return;
  t_mark = ThreadMark{true, bytes, false};
  armed_ = true;
  g_asked.fetch_add(1);
}
ScopedMark::~ScopedMark() {
  if (armed_) t_mark = ThreadMark{};
}
bool ScopedMark::applied() const { return armed_ && t_mark.consumed; }

bool set_streaming(bool on) {
  std::lock_guard<std::mutex> lock(g_maps_mutex);
  if (g_maps.empty() || on == g_streaming) return false;
  for (size_t i = 0; i < g_maps.size(); ++i) {
    auto call = [&](const FlaggedMap& m, bool flag) {
      alignas(8) unsigned char arg[256] = {};   // the fields newer kernels append stay zero (no sync objects: the kernel updates the page tables before it returns)
      if (_IOC_SIZE(m.request) > sizeof arg) return -1;
      GemVa va = m.va;
      va.operation = kVaOpReplace;
      va.flags = flag ? (va.flags | kVmPageNoAlloc) : (va.flags & ~kVmPageNoAlloc);
      std::memcpy(arg, &va, sizeof va);
      return ::ioctl(m.fd, m.request, arg);
    };
    if (call(g_maps[i], on) != 0) {   // put back what was changed and stay with the present form for good
      for (size_t j = 0; j < i; ++j) (void)call(g_maps[j], !on);
      std::fprintf(stderr, "rue: the kernel refused to change the cache flag of a memory map (errno %d); it stays as it is\n", errno);
      g_maps.clear();
      return false;
    }
  }
  g_streaming = on;
  return true;
}

Stats stats() {
  Stats s;
  s.asked = g_asked.load();
  s.flagged = g_flagged.load();
  s.refused = g_refused_n.load();
  s.flagged_bytes = g_flagged_bytes.load();
  s.refused_once = g_refused.load();
  return s;
}

std::string summary() {
  if (!enabled()) return "";
  const Stats s = stats();
  if (s.asked == 0) return "";
  if (s.flagged == 0)
    return strf("infinity cache: no allocation could be mapped no-allocate (%u asked%s); streaming memory competes with everything else for the cache",
                s.asked, s.refused_once ? ", the kernel refused the flag" : ", the driver's map call does not go through this program's ioctl");
  return strf("infinity cache: %u of %u streaming allocations (%.0f MiB) mapped no-allocate%s", s.flagged, s.asked, s.flagged_bytes / 1048576.0,
              s.refused_once ? " (then the kernel refused the flag)" : "");
}

namespace testing {
void set_real_ioctl(int (*fn)(int, unsigned long, ...)) { g_test_real.store(fn); }
void reset() {
  g_refused.store(false);
  g_asked.store(0);
  g_flagged.store(0);
  g_refused_n.store(0);
  g_flagged_bytes.store(0);
  std::lock_guard<std::mutex> lock(g_maps_mutex);
  g_maps.clear();
  g_streaming = true;
}
}  // namespace testing

bool logging() {
  static const bool on = env_flag("RUE_IC_LOG") || env_str("RUE_IC_LOG") == "2";
  return on;
}
void log_allocation(const std::string& name, uint64_t bytes, bool asked, bool applied) {
  if (!logging()) return;
  std::fprintf(stderr, "ic: %-22s %9.2f MiB  %s\n", name.c_str(), bytes / 1048576.0, applied ? "no-allocate" : asked ? "asked, not applied" : "allocating");
}

}  // namespace rue::vk::icache
