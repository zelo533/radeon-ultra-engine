// Radeon Ultra Engine, Vulkan core: command recording, replay, profiling and submission.
//
//
// A token step is RECORDED once into command buffers and REPLAYED every token: the push constants and the group counts
// are baked in, small per-step inputs and outputs travel through a host-visible HostBuffer that kernels read.
//
//   Recorder rec(ctx);                       // owns a command pool and one primary command buffer
//   rec.begin();
//   rec.dispatch(pipe_a, push_a, groups);    // push constants: a trivially copyable struct of <= 256 bytes
//   rec.barrier();                           // compute -> compute, the narrowest memory barrier (0.68 us measured)
//   rec.dispatch(pipe_b, push_b, groups);    // dispatches WITHOUT a barrier between them may overlap (about 6 ns each)
//   rec.end();
//   Submitter sub(ctx);
//   sub.submit({&rec});                      // several recorders in ONE vkQueueSubmit2 is free (measured)
//   sub.wait(Submitter::Wait::Poll);         // busy-poll the fence; Block and QueueIdle are the alternatives
//
// Profiling modes: Frame = one timestamp pair around the buffer (what rue-kbench uses); Dispatches = a timestamp before
// every dispatch and one at the end, giving a per-kernel microseconds table; Stages = a timestamp at every stage()
// marker. Timestamps are written with ALL_COMMANDS and therefore drain the pipeline: a profiled buffer is slower than the
// plain one, independent dispatches no longer overlap, and a dispatch's time includes the barrier that follows it.
#pragma once

#include <initializer_list>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "vk/context.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"

namespace rue::vk {

enum class ProfileMode { Off, Frame, Dispatches, Stages };

struct ProfileEntry {
  std::string name;       // kernel (shader) name, the dispatch label, or the stage name
  uint32_t calls = 0;
  double total_us = 0, min_us = 0, max_us = 0;
  double mean_us() const { return calls ? total_us / calls : 0; }
};

struct RecorderStats {
  uint32_t dispatches = 0, barriers = 0, copies = 0;
};

class Recorder {
 public:
  struct Options {
    ProfileMode profile = ProfileMode::Off;
    uint32_t max_timestamps = 16384;   // query pool size for Dispatches / Stages
    std::string name = "rec";
  };
  explicit Recorder(Context& ctx);
  Recorder(Context& ctx, const Options& opts);
  ~Recorder();
  Recorder(const Recorder&) = delete;
  Recorder& operator=(const Recorder&) = delete;

  // Starts (or restarts) recording; the previous contents are discarded.
  void begin();
  // `push` points at push_bytes bytes (multiple of 4, <= 256) laid out as the shader's std430 push_constant block.
  // `label` overrides the kernel name in the profile table.
  void dispatch(const Pipeline& p, const void* push, uint32_t push_bytes, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                const char* label = nullptr);
  template <class PC>
  void dispatch(const Pipeline& p, const PC& pc, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1, const char* label = nullptr) {
    static_assert(std::is_trivially_copyable_v<PC>, "push constants must be trivially copyable");
    static_assert(sizeof(PC) <= kPushConstantBytes && sizeof(PC) % 4 == 0, "push constants: multiple of 4, at most 256 bytes");
    dispatch(p, &pc, static_cast<uint32_t>(sizeof(PC)), gx, gy, gz, label);
  }
  // Memory barrier: shader writes of everything recorded so far -> shader reads/writes of everything after it.
  void barrier();
  // Compute <-> transfer barrier (before/after copy() and fill_zero()).
  void barrier_transfer();
  // Device-side copy / zero fill recorded into the buffer (ranges are in bytes).
  void copy(const Arena& src, size_t src_off, const Arena& dst, size_t dst_off, size_t bytes);
  void fill_zero(const Arena& dst, size_t off, size_t bytes);
  void fill_u32(const Arena& dst, size_t off, size_t bytes, uint32_t pattern);   // the same with a 32-bit pattern (poison tests)
  // The card waits here until the host sets `ev` (vkSetEvent); host writes made before vkSetEvent are visible to the shaders
  // after it. Do not put a barrier directly before this (RADV emits its cache flush after the wait: spike/hetero/README.md),
  // and keep at most 40 such waits in one command buffer.
  void wait_host_event(VkEvent ev);
  // Profile marker for ProfileMode::Stages (a no-op in other modes): time from here to the next marker or end().
  void stage(const char* name);
  void end();

  bool recorded() const { return recorded_; }
  VkCommandBuffer handle() const { return cb_; }
  const RecorderStats& stats() const { return stats_; }
  ProfileMode profile_mode() const { return opts_.profile; }

  // ---- after the submission completed (Submitter::wait returned) ----------------------------------------------------
  // Frame time of the last execution in microseconds (any profile mode except Off).
  double frame_us() const;
  // Per-label table, in order of first appearance (Dispatches / Stages).
  std::vector<ProfileEntry> profile() const;
  // The same as aligned text: name, calls, total, mean, min, max, share.
  std::string profile_table() const;

 private:
  void write_ts(const std::string& label);
  std::vector<uint64_t> read_ticks() const;

  Context& ctx_;
  Options opts_;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkCommandBuffer cb_ = VK_NULL_HANDLE;
  VkQueryPool queries_ = VK_NULL_HANDLE;
  uint32_t ts_count_ = 0;
  std::vector<std::string> ts_labels_;   // label of the segment that STARTS at timestamp i
  const Pipeline* bound_ = nullptr;
  bool recording_ = false, recorded_ = false;
  RecorderStats stats_;
};

// Queue submission with a fence and a choice of how to wait.
class Submitter {
 public:
  enum class Wait {
    Poll,        // spin on vkGetFenceStatus: lowest latency, burns one core
    Block,       // vkWaitForFences
    QueueIdle,   // vkQueueWaitIdle
  };
  explicit Submitter(Context& ctx);
  ~Submitter();
  Submitter(const Submitter&) = delete;
  Submitter& operator=(const Submitter&) = delete;

  // One vkQueueSubmit2 with all buffers in order. The previous submission must have been waited for.
  void submit(std::span<const Recorder* const> recorders);
  void submit(std::initializer_list<const Recorder*> recorders);
  void submit(const Recorder& r) { submit({&r}); }
  // The same, but the buffers start only when the timeline semaphore `wait` reaches `value` (work of another queue, e.g. the
  // expert fills on Context::copy_queue). wait == VK_NULL_HANDLE or value == 0: a plain submit.
  void submit_after(const Recorder& r, VkSemaphore wait, uint64_t value);
  // Waits until the last submission finished; returns the seconds spent waiting. Throws on timeout or device loss.
  double wait(Wait mode = Wait::Poll, double timeout_s = 60.0);
  bool done() const;   // non-blocking

 private:
  Context& ctx_;
  VkFence fence_ = VK_NULL_HANDLE;
  bool pending_ = false;
};

// Debug helper: copies `bytes` from an allocation back to the host (waits for nothing: call it after the GPU is idle).
std::vector<uint8_t> read_back(const Allocation& a, size_t bytes, size_t at = 0);
template <class T>
std::vector<T> read_back_as(const Allocation& a, size_t count, size_t at_bytes = 0) {
  std::vector<T> v(count);
  a.download(v.data(), count * sizeof(T), at_bytes);
  return v;
}

}  // namespace rue::vk
