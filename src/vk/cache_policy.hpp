// Radeon Ultra Engine, Vulkan core: which device memory may allocate in the card's memory-attached last-level cache.
//
// The kernel's amdgpu driver takes a per-mapping flag, AMDGPU_VM_PAGE_NOALLOC ("do not allocate in the MALL": the
// Infinity Cache of an RDNA3 card), in the GPU virtual-address map call. Vulkan has no way to ask for it and RADV never
// sets it, so a stream of weights that is read once per token evicts everything else the cache could hold. This module
// lets the engine mark the allocations it chooses ("streaming memory"): while a mark is armed on the calling thread, the
// map call of the device allocation made under it carries the flag.
//
// How: the map call is the libc function ioctl(), reached from the driver (libdrm) through the dynamic symbol table. This
// library defines ioctl() itself (cache_policy.cpp); the executable's definition is found before the C library's, passes
// every call on unchanged, and only adds the flag to one map call per armed allocation. Nothing else in the process is
// changed. A kernel or driver that refuses the flag gets the same call again without it (one line in the log, never again
// tried), so the engine then runs as before.
//
// Switches: RUE_INFINITY_CACHE=1 / 0 (or --infinity-cache / --no-infinity-cache of rue serve and rue generate, which call
// set_enabled) turn all of it on or off; RUE_IC_ARENAS overrides the engine's choice per arena name (a study switch); RUE_IC_LOG=1 prints every device
// allocation with its size and whether it was mapped no-allocate (RUE_IC_LOG=2 also prints every
// map call of 4 MiB or more with the flags it reached the kernel with, for a driver that reuses memory it mapped before).
#pragma once

#include <cstdint>
#include <string>

namespace rue::vk::icache {

// The master switch. RUE_INFINITY_CACHE=1 turns it on, =0 off; unset means the built-in default (kDefaultOn in cache_policy.cpp,
// currently on). set_enabled() is for command lines (call it before the first device allocation).
void set_enabled(bool on);
bool enabled();

// What the engine decides for an arena named `name` when it asked for streaming memory (`engine_choice`), after the study
// override RUE_IC_ARENAS (a comma list of name prefixes: "all", "none", "weights", "-seq-small" removes a prefix again;
// the list replaces the engine's choice). Always false while the whole thing is off.
bool wants_stream(const std::string& name, bool engine_choice);

// Arms the calling thread for the device allocation that follows (until the object is destroyed): the next map call of at
// least `bytes` bytes gets the flag. `applied()` tells afterwards whether a map call carried it (it does not when the
// flag was refused or the interposed ioctl is not the one the driver calls).
class ScopedMark {
 public:
  ScopedMark(uint64_t bytes, bool stream);
  ~ScopedMark();
  ScopedMark(const ScopedMark&) = delete;
  ScopedMark& operator=(const ScopedMark&) = delete;
  bool applied() const;
 private:
  bool armed_ = false;
};

// Counters over the whole process.
struct Stats {
  uint32_t asked = 0;          // allocations made under a mark
  uint32_t flagged = 0;        // map calls that carried the flag and were accepted
  uint32_t refused = 0;        // map calls the kernel refused with the flag (then repeated without it)
  uint64_t flagged_bytes = 0;
  bool refused_once = false;   // the flag is no longer tried
};
Stats stats();

// Maps every flagged range again, with (true: the state after the allocation) or without (false) the no-allocate flag; contents and addresses stay. The caller makes sure that the card
// runs nothing of this process. Reading a prompt goes over the same weights several times in a row and wants them in the cache; a decode step reads each weight once and does not.
// Returns whether anything was changed (false: no flagged map, already in that state, or the kernel refused: then everything is as before).
bool set_streaming(bool on);

// One line for the log ("" when nothing was asked): how many arenas, how many bytes, and whether the flag was refused.
std::string summary();

// For the allocation log (RUE_IC_LOG=1): prints "ic: <name> <MiB> MiB <state>" to stderr when logging is on.
bool logging();
void log_allocation(const std::string& name, uint64_t bytes, bool asked, bool applied);

// Unit tests only: replace the C library's ioctl behind the interposed one, and clear the counters and the "refused" state.
namespace testing {
void set_real_ioctl(int (*fn)(int, unsigned long, ...));
void reset();
}  // namespace testing

}  // namespace rue::vk::icache
