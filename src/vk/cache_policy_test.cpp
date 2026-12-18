// CPU-only checks of the no-allocate cache policy (vk/cache_policy.hpp): the interposed ioctl adds the flag to one map call of an
// armed allocation, passes everything else through unchanged, falls back when the kernel refuses the flag, and is switched off
// by set_enabled(false). The C library's ioctl is replaced by a recording stand-in; no device is touched.
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include <linux/ioctl.h>
#include <sys/ioctl.h>

#include "vk/cache_policy.hpp"

using namespace rue::vk::icache;

namespace {
struct GemVa {
  uint32_t handle, pad, operation, flags;
  uint64_t va_address, offset_in_bo, map_size;
};
struct GemVaNew {   // the same command in a newer kernel: the head is the same, fields for timeline syncobjs follow (64 bytes)
  GemVa head;
  uint64_t timeline_point;
  uint32_t syncobj_out, num_syncobjs;
  uint64_t input_syncobjs;
};
constexpr uint32_t kMap = 1, kUnmap = 2, kNoAlloc = 1u << 9;
const unsigned long kGemVa = _IOC(_IOC_WRITE, 'd', 0x48, sizeof(GemVa));
const unsigned long kGemVaNew = _IOC(_IOC_WRITE, 'd', 0x48, sizeof(GemVaNew));
const unsigned long kOther = _IOC(_IOC_WRITE, 'd', 0x49, sizeof(GemVa));

std::vector<uint32_t> g_seen;   // the flags each call arrived with
std::vector<GemVa> g_calls;     // the whole head of each call
int g_fail_from = -1;           // fail every call from this index of g_calls on
bool g_refuse_flag = false, g_fail_all = false;

int fake_ioctl(int, unsigned long, ...);
int fake_ioctl(int, unsigned long request, ...) {
  va_list ap;
  va_start(ap, request);
  void* arg = va_arg(ap, void*);
  va_end(ap);
  GemVa* a = static_cast<GemVa*>(arg);
  g_seen.push_back(a->flags);
  g_calls.push_back(*a);
  if (g_fail_from >= 0 && static_cast<int>(g_calls.size()) > g_fail_from && g_calls.size() <= static_cast<size_t>(g_fail_from) + 1) {
    errno = EINVAL;
    return -1;
  }
  if (g_fail_all || (g_refuse_flag && (a->flags & kNoAlloc))) {
    errno = EINVAL;
    return -1;
  }
  return 0;
}
}  // namespace

int main() {
  setenv("RUE_IC_ARENAS", "weights,head,-weights-skip", 1);
  int bad = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      ++bad;
    }
  };
  set_enabled(true);
  testing::set_real_ioctl(fake_ioctl);
  auto map = [&](uint64_t bytes, uint32_t op = kMap, unsigned long req = kGemVa) {
    GemVa a{};
    a.operation = op;
    a.map_size = bytes;
    g_seen.clear();
    int r = ioctl(3, req, &a);
    return std::make_pair(r, a);
  };

  // not armed: unchanged
  auto r0 = map(1 << 20);
  check(r0.first == 0 && g_seen.size() == 1 && g_seen[0] == 0 && r0.second.flags == 0, "no mark: the call is passed on unchanged");

  // armed: one map call of at least the size carries the flag, the second does not
  {
    ScopedMark m(1 << 20, true);
    map(4096);
    check(g_seen.size() == 1 && g_seen[0] == 0, "a map smaller than the mark is not flagged");
    map(1 << 20, kUnmap);
    check(g_seen[0] == 0, "an unmap is not flagged");
    map(1 << 20, kMap, kOther);
    check(g_seen[0] == 0, "another command is not touched");
    auto big = map(2 << 20);
    check(big.first == 0 && g_seen.size() == 1 && (g_seen[0] & kNoAlloc), "the map of the armed allocation carries the flag");
    check(m.applied(), "applied() after a flagged map");
    map(2 << 20);
    check(g_seen[0] == 0, "only one map per mark is flagged");
  }
  Stats s = stats();
  check(s.asked == 1 && s.flagged == 1 && s.flagged_bytes == (2u << 20) && !s.refused_once, "counters after one flagged map");
  map(2 << 20);
  check(g_seen[0] == 0, "the mark is gone with its scope");

  // the 64-byte form of the argument of newer kernels
  {
    ScopedMark m(1 << 20, true);
    GemVaNew a{};
    a.head.operation = kMap;
    a.head.map_size = 2 << 20;
    g_seen.clear();
    ioctl(3, kGemVaNew, &a);
    check(g_seen.size() == 1 && (g_seen[0] & kNoAlloc) && m.applied(), "the longer argument of newer kernels is recognised");
  }

  // set_streaming: the flagged ranges are mapped again (replace) without and with the flag; a range that was unmapped is left alone
  {
    testing::reset();
    auto flagged = [&](uint64_t va, uint32_t handle) {
      ScopedMark m(1 << 20, true);
      GemVaNew a{};
      a.head.handle = handle; a.head.operation = kMap; a.head.flags = 0xE; a.head.va_address = va; a.head.offset_in_bo = 4096; a.head.map_size = 2 << 20; a.timeline_point = 77; a.num_syncobjs = 3;
      ioctl(3, kGemVaNew, &a);
    };
    constexpr uint32_t kReplace = 4;
    g_calls.clear();
    check(!set_streaming(false) && g_calls.empty(), "set_streaming without a flagged map does nothing");
    flagged(0x100000000ull, 7); flagged(0x200000000ull, 8); flagged(0x300000000ull, 9);
    GemVa u{}; u.handle = 8; u.operation = kUnmap; u.va_address = 0x200000000ull; u.map_size = 2 << 20;
    ioctl(3, kGemVa, &u);
    g_calls.clear();
    check(!set_streaming(true) && g_calls.empty(), "already streaming: nothing to do");
    check(set_streaming(false) && g_calls.size() == 2, "off: every live flagged range is mapped again, the freed one is not");
    check(g_calls[0].handle == 7 && g_calls[1].handle == 9 && g_calls[0].operation == kReplace && g_calls[0].flags == 0xE && g_calls[0].va_address == 0x100000000ull && g_calls[0].offset_in_bo == 4096 &&
              g_calls[0].map_size == (2u << 20), "off: same range and protection, without the flag");
    g_calls.clear();
    check(set_streaming(true) && g_calls.size() == 2 && g_calls[0].flags == (0xEu | kNoAlloc) && g_calls[1].operation == kReplace, "on: the flag is back");
    g_calls.clear();
    g_fail_from = 1;   // the second range is refused: the first is put back and nothing is tried again
    check(!set_streaming(false) && g_calls.size() == 3 && g_calls[2].handle == 7 && (g_calls[2].flags & kNoAlloc), "a refusal puts the earlier ranges back");
    g_fail_from = -1;
    g_calls.clear();
    check(!set_streaming(false) && g_calls.empty(), "after a refusal the maps stay as they are");
    testing::reset();
  }

  // a mark without streaming asks for nothing
  {
    ScopedMark m(1 << 20, false);
    map(2 << 20);
    check(g_seen[0] == 0 && !m.applied(), "stream=false arms nothing");
  }

  // another thread is not affected
  {
    ScopedMark m(1 << 20, true);
    uint32_t seen_other = 99;
    std::thread t([&] {
      GemVa a{};
      a.operation = kMap;
      a.map_size = 4 << 20;
      ioctl(3, kGemVa, &a);
      seen_other = a.flags;
    });
    t.join();
    check(seen_other == 0, "the mark belongs to its thread");
    map(2 << 20);
    check(m.applied(), "the owning thread still gets the flag");
  }

  // refused: the same call again without the flag, one try only
  testing::reset();
  g_refuse_flag = true;
  {
    ScopedMark m(1 << 20, true);
    auto r = map(2 << 20);
    check(r.first == 0, "a refused flag is retried and the call succeeds");
    check(g_seen.size() == 2 && (g_seen[0] & kNoAlloc) && g_seen[1] == 0, "first the flag, then the same call without it");
    check(r.second.flags == 0, "the caller's structure is restored");
    check(!m.applied(), "applied() is false after a refusal");
  }
  s = stats();
  check(s.refused == 1 && s.refused_once && s.flagged == 0, "refusal is counted");
  {
    ScopedMark m(1 << 20, true);
    map(2 << 20);
    check(g_seen.size() == 1 && g_seen[0] == 0, "after a refusal the flag is not tried again");
  }
  check(!summary().empty(), "a summary line says what happened");

  // a call that fails whatever the flags (no memory, say) is not a refusal of the flag: it is passed on as it is, and the flag is tried again later
  testing::reset();
  g_refuse_flag = false;
  g_fail_all = true;
  {
    ScopedMark m(1 << 20, true);
    auto r = map(2 << 20);
    check(r.first == -1 && errno == EINVAL && g_seen.size() == 2, "a failing map is repeated once and its error is passed on");
    check(!stats().refused_once, "a failure that does not depend on the flag is not counted as a refusal");
  }
  g_fail_all = false;
  {
    ScopedMark m(1 << 20, true);
    map(2 << 20);
    check(g_seen.size() == 1 && (g_seen[0] & kNoAlloc), "the flag is tried again after such a failure");
  }

  // switched off
  testing::reset();
  g_refuse_flag = false;
  set_enabled(false);
  {
    ScopedMark m(1 << 20, true);
    map(2 << 20);
    check(g_seen[0] == 0 && !m.applied(), "set_enabled(false): nothing is flagged");
  }
  check(!wants_stream("weights0", true), "off: no arena asks for streaming memory");
  set_enabled(true);

  // the study override replaces the engine's choice by name prefix
  check(wants_stream("weights3", false), "override: a listed prefix streams although the engine did not ask");
  check(wants_stream("head", false), "override: head");
  check(!wants_stream("weights-skip", true), "override: a removed prefix does not stream although the engine asked");
  check(!wants_stream("seq-small", true), "override: an unlisted name does not stream");

  if (bad) return 1;
  std::puts("cache_policy unit: ok");
  return 0;
}
