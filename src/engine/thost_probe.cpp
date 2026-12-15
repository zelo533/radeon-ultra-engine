// rue-thost: experiments of the host-side work. Own tool, no model needed.
//   rue-thost rt   [--iters N] [--poll 0|1|2] [--store 0|1|2] [--flagmem bar|host] [--delay US]
//       Round trip host -> GPU -> host through the real mechanism of a look-ahead step: a kernel announces itself in host memory, spins on a
//       word of a BAR-VRAM (or host) buffer until the host raises it with a new serial number, then publishes the serial back.
//       Reports: submit-to-visible-start, flag write -> GPU saw it -> host saw the mail (round trip), fence delay after the mail, stale/timeouts.
#include <immintrin.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/common.hpp"
#include "engine/decode_plan.hpp"
#include "engine/plan.hpp"
#include "vk/context.hpp"
#include "vk/memory.hpp"
#include "vk/pipeline.hpp"
#include "vk/recorder.hpp"

using namespace rue;
using namespace rue::engine;

namespace {

struct PC {
  uint64_t flag, mail, out;
  uint32_t want, cap, tag, pad;
};

double pct(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, static_cast<size_t>(p * v.size()))];
}

int exp_rt(int argc, char** argv) {
  int iters = 2000, poll = 0, store = 0;
  double delay_us = 1500;
  std::string flagmem = "bar";
  int pre = 0;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return std::string(argv[++i]); };
    if (a == "--iters") iters = std::atoi(val().c_str());
    else if (a == "--poll") poll = std::atoi(val().c_str());
    else if (a == "--store") store = std::atoi(val().c_str());
    else if (a == "--flagmem") flagmem = val();
    else if (a == "--pre") pre = std::atoi(val().c_str());
    else if (a == "--delay") delay_us = std::atof(val().c_str());
    else fail("rt: unknown option %s", a.c_str());
  }
  vk::Context ctx;
  vk::PipelineCache pipes(ctx);
  pipes.add_shaders(decode_shaders());
  vk::HostBuffer flag(ctx, 4096, flagmem == "bar" ? vk::HostBuffer::Use::ToDevice : vk::HostBuffer::Use::Both, "flag");
  vk::HostBuffer mail(ctx, 4096, vk::HostBuffer::Use::FromDevice, "mail");
  vk::HostBuffer out(ctx, 4096, vk::HostBuffer::Use::FromDevice, "out");
  std::printf("flag buffer: %s (in_vram %d), mail buffer in_vram %d\n", flagmem.c_str(), flag.in_vram(), mail.in_vram());
  std::memset(flag.data(), 0, 4096);
  const vk::Pipeline& pipe = pipes.get("thost_probe", vk::SpecConsts().set(0, poll).set(1, store), 32);
  vk::Recorder rec(ctx);
  StepSubmitter sub(ctx, 1);
  volatile uint32_t* f = flag.as<volatile uint32_t>();
  volatile uint32_t* m = mail.as<volatile uint32_t>();
  volatile uint32_t* o = out.as<volatile uint32_t>();
  std::vector<double> t_start, t_rt, t_fence, t_iters;
  int timeouts = 0;
  const uint32_t tag = 0xA5A50001u;
  for (int it = 0; it < iters + 50; ++it) {
    const uint32_t serial = 1000u + static_cast<uint32_t>(it);
    m[0] = 0; m[1] = 0; o[0] = 0; o[1] = 0; o[2] = 0;
    PC pc{flag.address(), mail.address(), out.address(), serial, 50000000u, tag, 0};
    rec.begin();
    rec.dispatch(pipe, pc, 1, 1, 1);
    rec.end();
    if (pre) { *f = serial; _mm_sfence(); }
    const double t0 = now_s();
    sub.submit({&rec}, 0);
    while (now_s() < t0 + delay_us * 1e-6) _mm_pause();   // the kernel is spinning by now (or, with --pre, finished)
    const double tw = now_s();
    if (!pre) { *f = serial; _mm_sfence(); }
    bool to = false;
    double tf;
    for (;;) {
      if (sub.done(0)) { tf = now_s(); break; }
      if (now_s() - tw > 2.0) { to = true; tf = now_s(); break; }
    }
    double tm = 0;
    if (!to) { tm = m[1] == serial ? tf : -1; sub.wait_poll(0); }
    else { std::printf("  iteration %d: the kernel did not see the flag within 2 s (stale read)\n", it); }
    if (it < 50) continue;
    if (to || o[2]) { ++timeouts; continue; }
    t_rt.push_back((tf - tw) * 1e6);
    t_start.push_back(tm < 0 ? 0 : 1);   // 1 = the mail word was already visible when the fence was seen
    t_iters.push_back(o[1]);
  }
  std::printf("rt poll %d store %d flag %s delay %.0f us: %d samples, %d timeouts/stale\n", poll, store, flagmem.c_str(), delay_us, static_cast<int>(t_rt.size()), timeouts);
  auto row = [](const char* n, const std::vector<double>& v) { std::printf("  %-34s median %8.1f  p10 %8.1f  p90 %8.1f  p99 %8.1f  max %8.1f us\n", n, pct(v, .5), pct(v, .1), pct(v, .9), pct(v, .99), pct(v, 1.0)); };
  row("flag write -> fence seen (spin kernel)", t_rt);
  row("mail word visible at the fence (1 = yes)", t_start);
  row("spin iterations (GPU)", t_iters);
  return timeouts ? 1 : 0;
}


// Host-set event wait in the command buffer (the CP polls the event word itself, no shader spin): host vkSetEvent -> tiny kernel -> fence.
// --plain 1: no event, the host submits at the moment it would have set the event (the simple loop's path), for the baseline.
int exp_ev(int argc, char** argv) {
  int iters = 2000, plain = 0, nodisp = 0;
  double delay_us = 1500;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return std::string(argv[++i]); };
    if (a == "--iters") iters = std::atoi(val().c_str());
    else if (a == "--plain") plain = std::atoi(val().c_str());
    else if (a == "--delay") delay_us = std::atof(val().c_str());
    else if (a == "--nodisp") nodisp = std::atoi(val().c_str());
    else fail("ev: unknown option %s", a.c_str());
  }
  vk::Context ctx;
  vk::PipelineCache pipes(ctx);
  pipes.add_shaders(decode_shaders());
  vk::HostBuffer flag(ctx, 4096, vk::HostBuffer::Use::ToDevice, "flag");
  vk::HostBuffer mail(ctx, 4096, vk::HostBuffer::Use::FromDevice, "mail");
  vk::HostBuffer out(ctx, 4096, vk::HostBuffer::Use::FromDevice, "out");
  const vk::Pipeline& pipe = pipes.get("thost_probe", vk::SpecConsts().set(0, 0).set(1, 0), 32);
  VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
  VkEvent ev;
  RUE_VK(vkCreateEvent(ctx.device(), &eci, nullptr, &ev));
  // the kernel needs the flag to be set already: it is the trivial payload
  volatile uint32_t* f = flag.as<volatile uint32_t>();
  *f = 77;
  // the command buffer: [waitEvents2(ev)] [dispatch] ; own pool
  VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pi.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  pi.queueFamilyIndex = ctx.queue_family();
  VkCommandPool pool;
  RUE_VK(vkCreateCommandPool(ctx.device(), &pi, nullptr, &pool));
  VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  ai.commandPool = pool;
  ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  ai.commandBufferCount = 1;
  VkCommandBuffer cb;
  RUE_VK(vkAllocateCommandBuffers(ctx.device(), &ai, &cb));
  PC pc{flag.address(), mail.address(), out.address(), 77, 1000, 1, 0};
  VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  RUE_VK(vkBeginCommandBuffer(cb, &bi));
  if (!plain) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdWaitEvents2(cb, 1, &ev, &di);
    VkMemoryBarrier2 nb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    (void)nb;
    vkCmdResetEvent2(cb, ev, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
  }
  if (!nodisp) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe.handle());
    vkCmdPushConstants(cb, ctx.pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, 1, 1, 1);
  }
  RUE_VK(vkEndCommandBuffer(cb));
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  RUE_VK(vkCreateFence(ctx.device(), &fi, nullptr, &fence));
  VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
  ci.commandBuffer = cb;
  VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
  si.commandBufferInfoCount = 1;
  si.pCommandBufferInfos = &ci;
  std::vector<double> t_sig, t_sub;
  for (int it = 0; it < iters + 50; ++it) {
    RUE_VK(vkResetFences(ctx.device(), 1, &fence));
    double t0 = now_s();
    if (!plain) {
      RUE_VK(vkQueueSubmit2(ctx.queue(), 1, &si, fence));
      const double t1 = now_s();
      if (it >= 50) t_sub.push_back((t1 - t0) * 1e6);
      while (now_s() < t0 + delay_us * 1e-6) _mm_pause();
      const double tw = now_s();
      RUE_VK(vkSetEvent(ctx.device(), ev));
      for (;;) {
        VkResult r = vkGetFenceStatus(ctx.device(), fence);
        if (r == VK_SUCCESS) break;
        if (now_s() - tw > 2.0) fail("ev: the fence did not signal within 2 s after vkSetEvent (iteration %d)", it);
      }
      if (it >= 50) t_sig.push_back((now_s() - tw) * 1e6);
    } else {
      while (now_s() < t0 + delay_us * 1e-6) _mm_pause();
      const double tw = now_s();
      RUE_VK(vkQueueSubmit2(ctx.queue(), 1, &si, fence));
      const double t1 = now_s();
      if (it >= 50) t_sub.push_back((t1 - tw) * 1e6);
      for (;;) {
        VkResult r = vkGetFenceStatus(ctx.device(), fence);
        if (r == VK_SUCCESS) break;
        if (now_s() - tw > 2.0) fail("ev: plain: fence timeout");
      }
      if (it >= 50) t_sig.push_back((now_s() - tw) * 1e6);
    }
  }
  std::printf("ev %s%s: %zu samples\n", plain ? "plain submit (baseline)" : "host-set event", nodisp ? ", no dispatch" : "", t_sig.size());
  auto row = [](const char* n, const std::vector<double>& v) { std::printf("  %-44s median %8.1f  p10 %8.1f  p90 %8.1f  p99 %8.1f  max %8.1f us\n", n, pct(v, .5), pct(v, .1), pct(v, .9), pct(v, .99), pct(v, 1.0)); };
  row(plain ? "submit call + run + fence seen (from submit)" : "vkSetEvent -> fence seen", t_sig);
  row("vkQueueSubmit2 call duration", t_sub);
  vkDestroyFence(ctx.device(), fence, nullptr);
  vkDestroyEvent(ctx.device(), ev, nullptr);
  vkDestroyCommandPool(ctx.device(), pool, nullptr);
  return 0;
}

// Timeline semaphore signalled by the host (the legal form of "host releases a queued step"): host vkSignalSemaphore -> tiny kernel -> fence.
int exp_sem(int argc, char** argv) {
  int iters = 2000;
  double delay_us = 1500;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() { if (i + 1 >= argc) fail("%s needs a value", a.c_str()); return std::string(argv[++i]); };
    if (a == "--iters") iters = std::atoi(val().c_str());
    else if (a == "--delay") delay_us = std::atof(val().c_str());
    else fail("sem: unknown option %s", a.c_str());
  }
  vk::Context ctx;
  vk::PipelineCache pipes(ctx);
  pipes.add_shaders(decode_shaders());
  vk::HostBuffer flag(ctx, 4096, vk::HostBuffer::Use::ToDevice, "flag");
  vk::HostBuffer mail(ctx, 4096, vk::HostBuffer::Use::FromDevice, "mail");
  vk::HostBuffer out(ctx, 4096, vk::HostBuffer::Use::FromDevice, "out");
  const vk::Pipeline& pipe = pipes.get("thost_probe", vk::SpecConsts().set(0, 0).set(1, 0), 32);
  *flag.as<volatile uint32_t>() = 77;
  VkSemaphoreTypeCreateInfo ti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
  ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
  VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
  sci.pNext = &ti;
  VkSemaphore sem;
  RUE_VK(vkCreateSemaphore(ctx.device(), &sci, nullptr, &sem));
  vk::Recorder rec(ctx);
  PC pc{flag.address(), mail.address(), out.address(), 77, 1000, 1, 0};
  rec.begin();
  rec.dispatch(pipe, pc, 1, 1, 1);
  rec.end();
  VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence;
  RUE_VK(vkCreateFence(ctx.device(), &fi, nullptr, &fence));
  std::vector<double> t_sig, t_sub, t_signal_call;
  for (int it = 0; it < iters + 50; ++it) {
    RUE_VK(vkResetFences(ctx.device(), 1, &fence));
    VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    wi.semaphore = sem;
    wi.value = static_cast<uint64_t>(it) + 1;
    wi.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = rec.handle();
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.waitSemaphoreInfoCount = 1;
    si.pWaitSemaphoreInfos = &wi;
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    const double t0 = now_s();
    RUE_VK(vkQueueSubmit2(ctx.queue(), 1, &si, fence));
    const double t1 = now_s();
    while (now_s() < t0 + delay_us * 1e-6) _mm_pause();
    const double tw = now_s();
    VkSemaphoreSignalInfo sg{VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO};
    sg.semaphore = sem;
    sg.value = wi.value;
    RUE_VK(vkSignalSemaphore(ctx.device(), &sg));
    const double ts = now_s();
    for (;;) {
      if (vkGetFenceStatus(ctx.device(), fence) == VK_SUCCESS) break;
      if (now_s() - tw > 2.0) fail("sem: the fence did not signal within 2 s after vkSignalSemaphore (iteration %d)", it);
    }
    if (it >= 50) {
      t_sig.push_back((now_s() - tw) * 1e6);
      t_sub.push_back((t1 - t0) * 1e6);
      t_signal_call.push_back((ts - tw) * 1e6);
    }
  }
  std::printf("sem (timeline semaphore signalled by the host): %zu samples\n", t_sig.size());
  auto row = [](const char* n, const std::vector<double>& v) { std::printf("  %-44s median %8.1f  p10 %8.1f  p90 %8.1f  p99 %8.1f  max %8.1f us\n", n, pct(v, .5), pct(v, .1), pct(v, .9), pct(v, .99), pct(v, 1.0)); };
  row("vkSignalSemaphore -> fence seen", t_sig);
  row("vkSignalSemaphore call duration", t_signal_call);
  row("vkQueueSubmit2 call duration (wait-before-signal)", t_sub);
  vkDestroyFence(ctx.device(), fence, nullptr);
  vkDestroySemaphore(ctx.device(), sem, nullptr);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) fail("usage: rue-thost rt [options]");
    const std::string cmd = argv[1];
    if (cmd == "rt") return exp_rt(argc, argv);
    if (cmd == "ev") return exp_ev(argc, argv);
    if (cmd == "sem") return exp_sem(argc, argv);
    fail("unknown experiment '%s'", cmd.c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rue-thost: %s\n", e.what());
    return 1;
  }
}
