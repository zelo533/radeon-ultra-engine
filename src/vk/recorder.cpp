#include "vk/recorder.hpp"

#include <algorithm>
#include <cstring>

namespace rue::vk {

Recorder::Recorder(Context& ctx) : Recorder(ctx, Options{}) {}

Recorder::Recorder(Context& ctx, const Options& opts) : ctx_(ctx), opts_(opts) {
  VkDevice dev = ctx.device();
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = ctx.queue_family();
  RUE_VK(vkCreateCommandPool(dev, &pi, nullptr, &pool_));
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool_;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkResult r = vkAllocateCommandBuffers(dev, &ai, &cb_);
  if (r != VK_SUCCESS) {
    vkDestroyCommandPool(dev, pool_, nullptr);
    fail("recorder '%s': cannot allocate a command buffer: %s", opts.name.c_str(), result_name(r));
  }
  if (opts.profile != ProfileMode::Off) {
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = opts.profile == ProfileMode::Frame ? 2 : std::max<uint32_t>(opts.max_timestamps, 4);
    r = vkCreateQueryPool(dev, &qi, nullptr, &queries_);
    if (r != VK_SUCCESS) {
      vkDestroyCommandPool(dev, pool_, nullptr);
      fail("recorder '%s': cannot create the timestamp pool: %s", opts.name.c_str(), result_name(r));
    }
  }
}

Recorder::~Recorder() {
  VkDevice dev = ctx_.device();
  if (queries_) vkDestroyQueryPool(dev, queries_, nullptr);
  vkDestroyCommandPool(dev, pool_, nullptr);   // frees the command buffer
}

void Recorder::write_ts(const std::string& label) {
  uint32_t cap = opts_.profile == ProfileMode::Frame ? 2 : std::max<uint32_t>(opts_.max_timestamps, 4);
  if (ts_count_ >= cap) fail("recorder '%s': more than %u timestamps (raise Options::max_timestamps)", opts_.name.c_str(), cap);
  vkCmdWriteTimestamp2(cb_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, queries_, ts_count_);
  ts_labels_.push_back(label);
  ++ts_count_;
}

void Recorder::begin() {
  if (recording_) fail("recorder '%s': begin() while recording", opts_.name.c_str());
  RUE_VK(vkResetCommandBuffer(cb_, 0));
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};   // replayable: no ONE_TIME_SUBMIT
  RUE_VK(vkBeginCommandBuffer(cb_, &bi));
  recording_ = true;
  recorded_ = false;
  bound_ = nullptr;
  stats_ = {};
  ts_count_ = 0;
  ts_labels_.clear();
  if (opts_.profile != ProfileMode::Off) {
    uint32_t cap = opts_.profile == ProfileMode::Frame ? 2 : std::max<uint32_t>(opts_.max_timestamps, 4);
    vkCmdResetQueryPool(cb_, queries_, 0, cap);
    if (opts_.profile == ProfileMode::Frame || opts_.profile == ProfileMode::Stages) write_ts("");
  }
}

void Recorder::dispatch(const Pipeline& p, const void* push, uint32_t push_bytes, uint32_t gx, uint32_t gy, uint32_t gz, const char* label) {
  if (!recording_) fail("recorder '%s': dispatch() outside begin()/end()", opts_.name.c_str());
  if (push_bytes > kPushConstantBytes || push_bytes % 4) fail("dispatch '%s': push constants %u bytes (multiple of 4, at most %u)", p.name().c_str(), push_bytes, kPushConstantBytes);
  const DeviceInfo& di = ctx_.info();
  if (gx > di.max_workgroup_count[0] || gy > di.max_workgroup_count[1] || gz > di.max_workgroup_count[2])
    fail("dispatch '%s': group counts %u x %u x %u exceed the device limit %u x %u x %u", p.name().c_str(), gx, gy, gz, di.max_workgroup_count[0],
         di.max_workgroup_count[1], di.max_workgroup_count[2]);
  if (opts_.profile == ProfileMode::Dispatches) write_ts(label ? label : p.name());
  if (bound_ != &p) {
    vkCmdBindPipeline(cb_, VK_PIPELINE_BIND_POINT_COMPUTE, p.handle());
    bound_ = &p;
  }
  if (push_bytes) vkCmdPushConstants(cb_, ctx_.pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes, push);
  vkCmdDispatch(cb_, gx, gy, gz);
  ++stats_.dispatches;
}

void Recorder::barrier() {
  if (!recording_) fail("recorder '%s': barrier() outside begin()/end()", opts_.name.c_str());
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cb_, &di);
  ++stats_.barriers;
}

void Recorder::barrier_transfer() {
  if (!recording_) fail("recorder '%s': barrier_transfer() outside begin()/end()", opts_.name.c_str());
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT |
                     VK_ACCESS_2_TRANSFER_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cb_, &di);
  ++stats_.barriers;
}

void Recorder::wait_host_event(VkEvent ev) {
  if (!recording_) fail("recorder '%s': wait_host_event() outside begin()/end()", opts_.name.c_str());
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
  mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdWaitEvents2(cb_, 1, &ev, &di);
  ++stats_.barriers;
}

void Recorder::copy(const Arena& src, size_t src_off, const Arena& dst, size_t dst_off, size_t bytes) {
  if (!recording_) fail("recorder '%s': copy() outside begin()/end()", opts_.name.c_str());
  VkBufferCopy c{src_off, dst_off, bytes};
  vkCmdCopyBuffer(cb_, src.buffer(), dst.buffer(), 1, &c);
  ++stats_.copies;
}

void Recorder::fill_zero(const Arena& dst, size_t off, size_t bytes) {
  if (!recording_) fail("recorder '%s': fill_zero() outside begin()/end()", opts_.name.c_str());
  if (off % 4 || bytes % 4) fail("fill_zero: range must be 4-byte aligned");
  vkCmdFillBuffer(cb_, dst.buffer(), off, bytes, 0);
  ++stats_.copies;
}

void Recorder::fill_u32(const Arena& dst, size_t off, size_t bytes, uint32_t pattern) {
  if (!recording_) fail("recorder '%s': fill_u32() outside begin()/end()", opts_.name.c_str());
  if (off % 4 || bytes % 4) fail("fill_u32: range must be 4-byte aligned");
  vkCmdFillBuffer(cb_, dst.buffer(), off, bytes, pattern);
  ++stats_.copies;
}

void Recorder::stage(const char* name) {
  if (opts_.profile == ProfileMode::Stages && recording_) write_ts(name);
}

void Recorder::end() {
  if (!recording_) fail("recorder '%s': end() without begin()", opts_.name.c_str());
  if (opts_.profile != ProfileMode::Off) write_ts("");
  RUE_VK(vkEndCommandBuffer(cb_));
  recording_ = false;
  recorded_ = true;
}

std::vector<uint64_t> Recorder::read_ticks() const {
  if (!queries_ || ts_count_ < 2) fail("recorder '%s': no timestamps recorded (profile mode Off, or nothing recorded)", opts_.name.c_str());
  std::vector<uint64_t> t(ts_count_);
  RUE_VK(vkGetQueryPoolResults(ctx_.device(), queries_, 0, ts_count_, t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
  const uint32_t bits = ctx_.info().timestamp_valid_bits;
  if (bits < 64) {
    uint64_t mask = (1ull << bits) - 1;
    for (auto& x : t) x &= mask;
  }
  return t;
}

double Recorder::frame_us() const {
  auto t = read_ticks();
  return static_cast<double>(t.back() - t.front()) * ctx_.info().timestamp_period_ns / 1000.0;
}

std::vector<ProfileEntry> Recorder::profile() const {
  if (opts_.profile != ProfileMode::Dispatches && opts_.profile != ProfileMode::Stages) fail("recorder '%s': profile() needs ProfileMode::Dispatches or Stages", opts_.name.c_str());
  auto t = read_ticks();
  const double us = ctx_.info().timestamp_period_ns / 1000.0;
  std::vector<ProfileEntry> out;
  for (size_t i = 0; i + 1 < t.size(); ++i) {
    const std::string& label = ts_labels_[i];
    if (label.empty()) continue;
    double d = static_cast<double>(t[i + 1] - t[i]) * us;
    auto it = std::find_if(out.begin(), out.end(), [&](const ProfileEntry& e) { return e.name == label; });
    if (it == out.end()) {
      out.push_back(ProfileEntry{label, 0, 0, d, d});
      it = out.end() - 1;
    }
    it->calls++;
    it->total_us += d;
    it->min_us = std::min(it->min_us, d);
    it->max_us = std::max(it->max_us, d);
  }
  return out;
}

std::string Recorder::profile_table() const {
  auto e = profile();
  double total = 0;
  for (auto& x : e) total += x.total_us;
  std::string s = strf("%-34s %7s %11s %9s %9s %9s %6s\n", "kernel", "calls", "total us", "mean us", "min us", "max us", "share");
  for (auto& x : e)
    s += strf("%-34s %7u %11.2f %9.3f %9.3f %9.3f %5.1f%%\n", x.name.c_str(), x.calls, x.total_us, x.mean_us(), x.min_us, x.max_us,
              total > 0 ? 100.0 * x.total_us / total : 0.0);
  s += strf("%-34s %7s %11.2f\n", "(sum of segments)", "", total);
  return s;
}

// ---------------------------------------------------------------------------------------------------------------------

Submitter::Submitter(Context& ctx) : ctx_(ctx) {
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  RUE_VK(vkCreateFence(ctx.device(), &fi, nullptr, &fence_));
}

Submitter::~Submitter() {
  if (pending_) vkWaitForFences(ctx_.device(), 1, &fence_, VK_TRUE, 10ull * 1000000000ull);
  vkDestroyFence(ctx_.device(), fence_, nullptr);
}

void Submitter::submit(std::initializer_list<const Recorder*> recorders) {
  std::vector<const Recorder*> v(recorders);
  submit(std::span<const Recorder* const>(v.data(), v.size()));
}

void Submitter::submit_after(const Recorder& r, VkSemaphore wait, uint64_t value) {
  if (wait == VK_NULL_HANDLE || value == 0) return submit(r);
  if (pending_) fail("Submitter: submit() while the previous submission was not waited for");
  if (!r.recorded()) fail("Submitter: recorder was not recorded (begin()/end())");
  VkCommandBufferSubmitInfo cb{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  cb.commandBuffer = r.handle();
  VkSemaphoreSubmitInfo w{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
  w.semaphore = wait;
  w.value = value;
  w.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.waitSemaphoreInfoCount = 1;
  si.pWaitSemaphoreInfos = &w;
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &cb;
  RUE_VK(vkResetFences(ctx_.device(), 1, &fence_));
  RUE_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, fence_));
  pending_ = true;
}

void Submitter::submit(std::span<const Recorder* const> recorders) {
  if (pending_) fail("Submitter: submit() while the previous submission was not waited for");
  if (recorders.empty()) fail("Submitter: nothing to submit");
  std::vector<VkCommandBufferSubmitInfo> cbs(recorders.size());
  for (size_t i = 0; i < recorders.size(); ++i) {
    if (!recorders[i]->recorded()) fail("Submitter: recorder %zu was not recorded (begin()/end())", i);
    cbs[i] = VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbs[i].commandBuffer = recorders[i]->handle();
  }
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = static_cast<uint32_t>(cbs.size());
  si.pCommandBufferInfos = cbs.data();
  RUE_VK(vkResetFences(ctx_.device(), 1, &fence_));
  RUE_VK(vkQueueSubmit2(ctx_.queue(), 1, &si, fence_));
  pending_ = true;
}

bool Submitter::done() const {
  if (!pending_) return true;
  VkResult r = vkGetFenceStatus(ctx_.device(), fence_);
  if (r == VK_SUCCESS) return true;
  if (r == VK_NOT_READY) return false;
  vk_fail(r, "vkGetFenceStatus", __FILE__, __LINE__);
}

double Submitter::wait(Wait mode, double timeout_s) {
  if (!pending_) return 0;
  const double t0 = now_s();
  VkDevice dev = ctx_.device();
  switch (mode) {
    case Wait::Poll: {
      unsigned spins = 0;
      for (;;) {
        VkResult r = vkGetFenceStatus(dev, fence_);
        if (r == VK_SUCCESS) break;
        if (r != VK_NOT_READY) vk_fail(r, "vkGetFenceStatus", __FILE__, __LINE__);
        if ((++spins & 1023u) == 0 && now_s() - t0 > timeout_s) fail("GPU did not finish within %.1f s (poll)", timeout_s);
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
      break;
    }
    case Wait::Block: {
      VkResult r = vkWaitForFences(dev, 1, &fence_, VK_TRUE, static_cast<uint64_t>(timeout_s * 1e9));
      if (r == VK_TIMEOUT) fail("GPU did not finish within %.1f s", timeout_s);
      if (r != VK_SUCCESS) vk_fail(r, "vkWaitForFences", __FILE__, __LINE__);
      break;
    }
    case Wait::QueueIdle:
      RUE_VK(vkQueueWaitIdle(ctx_.queue()));
      break;
  }
  pending_ = false;
  return now_s() - t0;
}

std::vector<uint8_t> read_back(const Allocation& a, size_t bytes, size_t at) {
  std::vector<uint8_t> v(bytes);
  a.download(v.data(), bytes, at);
  return v;
}

}  // namespace rue::vk
