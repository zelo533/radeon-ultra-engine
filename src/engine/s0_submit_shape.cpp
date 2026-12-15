// rue-s0: experiment S0 of docs/DESIGN-review.md F2 -- which submit shape does one token step take?
//
// A measured +0.25 ms tail was seen on long submits on the graphics+compute queue family 0 (spike-gap section 6, tiny
// one-workgroup dispatches). This tool repeats the measurement with REAL streaming work: a chain of N dependent Q8_0
// mat-vec dispatches (the harness kernel mv_q8, 4096 x 1408, 6.1 MB each, a different matrix every time, 400 of them =
// 2.45 GB = about 3.5-4 ms, cold: the pool is 30x the infinity cache), a narrow compute barrier between dispatches and a
// last `chain_inc` dispatch that increments a word in HOST-VISIBLE memory (the end marker). Per token it records
//   gpu     GPU window (timestamp at the head of the first command buffer .. after the marker dispatch)
//   marker  host wall time from just before the first vkQueueSubmit2 until the host sees the marker word
//   fence   the same until the fence of the last submit signals
//   tail    marker - gpu (what the host pays beyond the GPU window), tail_f = fence - gpu
//   gap     GPU idle time between the end of token n-1 and the start of token n (timestamps), "tokens in a loop"
//   period  host time between two consecutive token starts (submit calls) in the loop
// Shapes: (i) family 0, 1 command buffer, 1 submit; (ii) compute-only family 1, same; (iii) family 0, the same work in 3 command
// buffers in ONE submit, and as 3 chained submits (3 vkQueueSubmit2); the same on family 1; (iv) the next token's submit
// queued before the previous one finished (depth 2), on both families.
// This program creates its own VkDevice with one queue of each family (src/vk opens family 0 only): it is the prototype for
// "what must change in src/vk" (Context::Options::queue_family).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels/kernels.hpp"
#include "vk/context.hpp"

using namespace rue;
using namespace rue::vk;

namespace {

struct Dev {
  VkDevice dev = VK_NULL_HANDLE;
  uint32_t fam[2] = {UINT32_MAX, UINT32_MAX};
  VkQueue q[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
  uint32_t ts_bits[2] = {0, 0};
  double period_ns = 1;
};

struct Buf {
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  uint64_t addr = 0;
  void* host = nullptr;
  size_t bytes = 0;
};

Buf make_buf(Context& ctx, Dev& d, size_t bytes, Context::MemClass cls) {
  Buf b;
  b.bytes = bytes;
  uint32_t fams[2] = {d.fam[0], d.fam[1]};
  VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
  bi.size = bytes;
  bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
  bi.sharingMode = fams[1] != UINT32_MAX ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE;
  bi.queueFamilyIndexCount = fams[1] != UINT32_MAX ? 2 : 1;
  bi.pQueueFamilyIndices = fams;
  RUE_VK(vkCreateBuffer(d.dev, &bi, nullptr, &b.buf));
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(d.dev, b.buf, &mr);
  uint32_t t = ctx.find_memory_type(mr.memoryTypeBits, cls);
  if (t == UINT32_MAX) fail("no memory type for the S0 buffer");
  VkMemoryAllocateFlagsInfo fi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
  fi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
  ai.pNext = &fi;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = t;
  RUE_VK(vkAllocateMemory(d.dev, &ai, nullptr, &b.mem));
  RUE_VK(vkBindBufferMemory(d.dev, b.buf, b.mem, 0));
  VkBufferDeviceAddressInfo da{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
  da.buffer = b.buf;
  b.addr = vkGetBufferDeviceAddress(d.dev, &da);
  if (cls == Context::MemClass::HostCached || cls == Context::MemClass::HostCoherent) RUE_VK(vkMapMemory(d.dev, b.mem, 0, VK_WHOLE_SIZE, 0, &b.host));
  return b;
}

Dev make_device(Context& ctx) {
  Dev d;
  VkPhysicalDevice pd = ctx.physical_device();
  uint32_t nq = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, nullptr);
  std::vector<VkQueueFamilyProperties> qf(nq);
  vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf.data());
  for (uint32_t i = 0; i < nq; ++i) {
    bool g = qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT, c = qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT;
    printf("queue family %u: flags 0x%x count %u timestamp bits %u%s\n", i, qf[i].queueFlags, qf[i].queueCount, qf[i].timestampValidBits,
           g && c ? "  <- graphics+compute" : (c ? "  <- compute only" : ""));
    if (g && c && d.fam[0] == UINT32_MAX) d.fam[0] = i;
    if (!g && c && d.fam[1] == UINT32_MAX) d.fam[1] = i;
  }
  if (d.fam[0] == UINT32_MAX) fail("no graphics+compute family");
  if (d.fam[1] == UINT32_MAX) RUE_WARN("no compute-only family: shapes (ii) are skipped");
  d.ts_bits[0] = qf[d.fam[0]].timestampValidBits;
  if (d.fam[1] != UINT32_MAX) d.ts_bits[1] = qf[d.fam[1]].timestampValidBits;
  d.period_ns = ctx.info().timestamp_period_ns;

  VkPhysicalDeviceVulkan13Features e13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
  e13.subgroupSizeControl = e13.computeFullSubgroups = e13.shaderIntegerDotProduct = e13.synchronization2 = VK_TRUE;
  VkPhysicalDeviceVulkan12Features e12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
  e12.bufferDeviceAddress = e12.shaderInt8 = e12.shaderFloat16 = e12.storageBuffer8BitAccess = e12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
  e12.scalarBlockLayout = e12.shaderSubgroupExtendedTypes = VK_TRUE;
  VkPhysicalDeviceVulkan11Features e11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
  e11.storageBuffer16BitAccess = e11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 e2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
  e2.features.shaderInt16 = e2.features.shaderInt64 = VK_TRUE;
  e2.pNext = &e11;
  e11.pNext = &e12;
  e12.pNext = &e13;
  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci[2]{{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}, {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}};
  uint32_t nqci = 0;
  for (int k = 0; k < 2; ++k)
    if (d.fam[k] != UINT32_MAX) {
      qci[nqci].queueFamilyIndex = d.fam[k];
      qci[nqci].queueCount = 1;
      qci[nqci].pQueuePriorities = &prio;
      ++nqci;
    }
  VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
  dci.pNext = &e2;
  dci.queueCreateInfoCount = nqci;
  dci.pQueueCreateInfos = qci;
  RUE_VK(vkCreateDevice(pd, &dci, nullptr, &d.dev));
  for (int k = 0; k < 2; ++k)
    if (d.fam[k] != UINT32_MAX) vkGetDeviceQueue(d.dev, d.fam[k], 0, &d.q[k]);
  return d;
}

struct Pipe {
  VkPipeline p = VK_NULL_HANDLE;
};

Pipe make_pipeline(Dev& d, VkPipelineLayout layout, const vk::ShaderBlob& blob, std::vector<std::pair<uint32_t, uint32_t>> spec) {
  VkShaderModuleCreateInfo mci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  mci.codeSize = blob.bytes;
  mci.pCode = blob.code;
  VkShaderModule mod;
  RUE_VK(vkCreateShaderModule(d.dev, &mci, nullptr, &mod));
  std::vector<VkSpecializationMapEntry> ent;
  std::vector<uint32_t> data;
  for (auto& s : spec) {
    ent.push_back({s.first, static_cast<uint32_t>(data.size() * 4), 4});
    data.push_back(s.second);
  }
  VkSpecializationInfo si{static_cast<uint32_t>(ent.size()), ent.data(), data.size() * 4, data.data()};
  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
  rs.requiredSubgroupSize = 32;
  VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
  ci.layout = layout;
  ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  ci.stage.pNext = &rs;
  ci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
  ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  ci.stage.module = mod;
  ci.stage.pName = "main";
  ci.stage.pSpecializationInfo = ent.empty() ? nullptr : &si;
  Pipe p;
  RUE_VK(vkCreateComputePipelines(d.dev, VK_NULL_HANDLE, 1, &ci, nullptr, &p.p));
  return p;
}

struct McPush {
  uint64_t w, xq, xd, y;
  uint32_t rows, nb, mat_dw;
};
struct ChPush {
  uint64_t src, dst;
};

enum class Shape { OneCb, ThreeCbOneSubmit, ThreeSubmits };

struct Token {   // everything one in-flight token needs
  VkCommandPool pool = VK_NULL_HANDLE;
  std::vector<VkCommandBuffer> cbs;
  VkQueryPool qp = VK_NULL_HANDLE;
  VkFence fence = VK_NULL_HANDLE;
};

struct Sample {
  double gpu, marker, fence, submit_call, gap, period;
};

double median(std::vector<double> v) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

void barrier(VkCommandBuffer cb) {
  VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
  mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
  mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
  VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
  di.memoryBarrierCount = 1;
  di.pMemoryBarriers = &mb;
  vkCmdPipelineBarrier2(cb, &di);
}

struct Rig {
  Context& ctx;
  Dev d;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  Pipe mv, inc;
  std::vector<Buf> wbufs;
  Buf aux, marker;
  uint32_t rows = 4096, k = 1408, nb = 44;
  uint64_t mat_bytes = 0;
  uint32_t per_buf = 200;
  uint32_t marker_value = 0;
  int split = 3;       // command buffers per token in the multi-cb shapes
  bool tiny = false;   // chain of one-workgroup chain_inc dispatches (the spike's shape) instead of streaming mat-vecs

  explicit Rig(Context& c) : ctx(c) {}

  void init() {
    d = make_device(ctx);
    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 256};
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pli.pushConstantRangeCount = 1;
    pli.pPushConstantRanges = &pcr;
    RUE_VK(vkCreatePipelineLayout(d.dev, &pli, nullptr, &layout));
    auto shaders = kernels::kernel_shaders();
    const vk::ShaderBlob* bmv = shaders.find("mv_q8");
    const vk::ShaderBlob* binc = shaders.find("chain_inc");
    if (!bmv || !binc) fail("mv_q8 / chain_inc not in the embedded shader table");
    mv = make_pipeline(d, layout, *bmv, {{0, 128}, {1, 32}, {2, 0}});
    inc = make_pipeline(d, layout, *binc, {{0, 32}});
    mat_bytes = static_cast<uint64_t>(rows) * nb * 34;
    // 2 x 200 matrices; each buffer well below 2 GiB
    for (int i = 0; i < 2; ++i) wbufs.push_back(make_buf(ctx, d, mat_bytes * per_buf, Context::MemClass::DeviceLocal));
    aux = make_buf(ctx, d, 1 << 20, Context::MemClass::DeviceLocal);
    marker = make_buf(ctx, d, 4096, Context::MemClass::HostCached);
    std::memset(marker.host, 0, 4096);
    // fill: weights with a finite Q8_0 pattern (d = 0x2020 = tiny normal, q = 0x20), x = int8 1 with scale 1.0
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = d.fam[0];
    VkCommandPool pool;
    RUE_VK(vkCreateCommandPool(d.dev, &pi, nullptr, &pool));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VkCommandBuffer cb;
    RUE_VK(vkAllocateCommandBuffers(d.dev, &ai, &cb));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    RUE_VK(vkBeginCommandBuffer(cb, &bi));
    for (auto& b : wbufs) vkCmdFillBuffer(cb, b.buf, 0, mat_bytes * per_buf, 0x20202020u);
    vkCmdFillBuffer(cb, aux.buf, 0, 8192, 0x01010101u);          // xq
    vkCmdFillBuffer(cb, aux.buf, 8192, 4096, 0x3f800000u);       // xd (1.0f)
    vkCmdFillBuffer(cb, aux.buf, 16384, 1 << 19, 0);             // y
    RUE_VK(vkEndCommandBuffer(cb));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    RUE_VK(vkQueueSubmit(d.q[0], 1, &si, VK_NULL_HANDLE));
    RUE_VK(vkQueueWaitIdle(d.q[0]));
    vkDestroyCommandPool(d.dev, pool, nullptr);
  }

  // Records one token: n_disp mat-vecs split over `ncb` command buffers, then the marker dispatch.
  void record(Token& t, int fam_idx, uint32_t n_disp, int ncb, bool hb) {
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pi.queueFamilyIndex = d.fam[fam_idx];
    RUE_VK(vkCreateCommandPool(d.dev, &pi, nullptr, &t.pool));
    t.cbs.resize(static_cast<size_t>(ncb));
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = t.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = static_cast<uint32_t>(ncb);
    RUE_VK(vkAllocateCommandBuffers(d.dev, &ai, t.cbs.data()));
    VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qi.queryCount = 2;
    RUE_VK(vkCreateQueryPool(d.dev, &qi, nullptr, &t.qp));
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    RUE_VK(vkCreateFence(d.dev, &fi, nullptr, &t.fence));
    const uint32_t groups = rows / 4;   // wg 128 / lpr 32 = 4 rows per workgroup
    for (int c = 0; c < ncb; ++c) {
      VkCommandBuffer cb = t.cbs[static_cast<size_t>(c)];
      VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
      RUE_VK(vkBeginCommandBuffer(cb, &bi));
      if (c == 0) {
        vkCmdResetQueryPool(cb, t.qp, 0, 2);
        if (hb) barrier(cb);   // head barrier: orders this token against the previous one (look-ahead submit)
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t.qp, 0);
      } else if (hb) {
        barrier(cb);   // chained command buffers / submits: order against everything submitted before
      }
      uint32_t lo = n_disp * static_cast<uint32_t>(c) / static_cast<uint32_t>(ncb), hi = n_disp * static_cast<uint32_t>(c + 1) / static_cast<uint32_t>(ncb);
      vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, tiny ? inc.p : mv.p);
      for (uint32_t i = lo; i < hi && tiny; ++i) {
        ChPush cp{aux.addr + 65536 + uint64_t(i & 1) * 256, aux.addr + 65536 + uint64_t((i + 1) & 1) * 256};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
        vkCmdDispatch(cb, 1, 1, 1);
        barrier(cb);
      }
      for (uint32_t i = lo; i < hi && !tiny; ++i) {
        const Buf& wb = wbufs[i / per_buf];
        McPush pc{wb.addr + static_cast<uint64_t>(i % per_buf) * mat_bytes, aux.addr, aux.addr + 8192, aux.addr + 16384, rows, nb,
                  static_cast<uint32_t>(mat_bytes / 4)};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cb, groups, 1, 1);
        barrier(cb);
      }
      if (c == ncb - 1) {
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, inc.p);
        ChPush cp{marker.addr, marker.addr};
        vkCmdPushConstants(cb, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cp), &cp);
        vkCmdDispatch(cb, 1, 1, 1);
        barrier(cb);
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, t.qp, 1);
      }
      RUE_VK(vkEndCommandBuffer(cb));
    }
  }

  void destroy(Token& t) {
    vkDestroyFence(d.dev, t.fence, nullptr);
    vkDestroyQueryPool(d.dev, t.qp, nullptr);
    vkDestroyCommandPool(d.dev, t.pool, nullptr);
  }

  // Submits a token. nsub = 1: all command buffers in one vkQueueSubmit2; nsub = ncb: one submit per command buffer.
  void submit(Token& t, int fam_idx, bool chained) {
    RUE_VK(vkResetFences(d.dev, 1, &t.fence));
    const size_t n = t.cbs.size();
    if (!chained) {
      std::vector<VkCommandBufferSubmitInfo> ci(n, VkCommandBufferSubmitInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO});
      for (size_t i = 0; i < n; ++i) ci[i].commandBuffer = t.cbs[i];
      VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
      si.commandBufferInfoCount = static_cast<uint32_t>(n);
      si.pCommandBufferInfos = ci.data();
      RUE_VK(vkQueueSubmit2(d.q[fam_idx], 1, &si, t.fence));
    } else {
      for (size_t i = 0; i < n; ++i) {
        VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
        ci.commandBuffer = t.cbs[i];
        VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
        si.commandBufferInfoCount = 1;
        si.pCommandBufferInfos = &ci;
        RUE_VK(vkQueueSubmit2(d.q[fam_idx], 1, &si, i + 1 == n ? t.fence : VK_NULL_HANDLE));
      }
    }
  }

  void wait_marker(uint32_t value) {
    volatile uint32_t* m = static_cast<volatile uint32_t*>(marker.host);
    double t0 = now_s();
    unsigned spins = 0;
    while (*m < value) {
      if ((++spins & 4095u) == 0 && now_s() - t0 > 20.0) fail("S0: marker %u not reached after 20 s (is %u)", value, *m);
#if defined(__x86_64__)
      __builtin_ia32_pause();
#endif
    }
  }
  void wait_fence(Token& t) {
    unsigned spins = 0;
    double t0 = now_s();
    for (;;) {
      VkResult r = vkGetFenceStatus(d.dev, t.fence);
      if (r == VK_SUCCESS) return;
      if (r != VK_NOT_READY) vk_fail(r, "vkGetFenceStatus", __FILE__, __LINE__);
      if ((++spins & 4095u) == 0 && now_s() - t0 > 20.0) fail("S0: fence not signalled after 20 s");
    }
  }
  void ts(Token& t, int fam_idx, uint64_t out[2]) {
    uint64_t v[2];
    RUE_VK(vkGetQueryPoolResults(d.dev, t.qp, 0, 2, sizeof(v), v, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    uint64_t mask = d.ts_bits[fam_idx] >= 64 ? ~0ull : ((1ull << d.ts_bits[fam_idx]) - 1);
    out[0] = v[0] & mask;
    out[1] = v[1] & mask;
  }

  // Runs `reps` tokens (after a warm-up) with the given shape; depth 1 = submit, wait for the marker, next; depth 2 = the
  // next token is submitted before the previous one finished.
  std::vector<Sample> run(int fam_idx, uint32_t n_disp, Shape shape, int depth, int reps, bool hb) {
    const int ncb = shape == Shape::OneCb ? 1 : split;
    const bool chained = shape == Shape::ThreeSubmits;
    Token tok[2];
    for (auto& t : tok) record(t, fam_idx, n_disp, ncb, hb);
    const int warm = 40;
    std::vector<Sample> out;
    uint64_t prev_end = 0;
    double prev_submit = 0;
    bool have_prev = false;
    // in-flight ring of 2 tokens
    struct Fl {
      double t_submit = 0, t_call = 0;
      uint32_t target = 0;
      int slot = 0;
    };
    std::vector<Fl> fl;
    auto issue = [&](int n) {
      Token& t = tok[n & 1];
      double t0 = now_s();
      submit(t, fam_idx, chained);
      double t1 = now_s();
      Fl f;
      f.t_submit = t0;
      f.t_call = (t1 - t0) * 1e6;
      f.target = ++marker_value;
      f.slot = n & 1;
      fl.push_back(f);
    };
    auto retire = [&](int n) {
      Fl f = fl.front();
      fl.erase(fl.begin());
      Token& t = tok[f.slot];
      wait_marker(f.target);
      double tm = now_s();
      wait_fence(t);
      double tf = now_s();
      uint64_t v[2];
      ts(t, fam_idx, v);
      double gpu = static_cast<double>(v[1] - v[0]) * d.period_ns / 1000.0;
      if (n >= warm) {
        Sample s;
        s.gpu = gpu;
        s.marker = (tm - f.t_submit) * 1e6;
        s.fence = (tf - f.t_submit) * 1e6;
        s.submit_call = f.t_call;
        s.gap = have_prev ? static_cast<double>(static_cast<int64_t>(v[0]) - static_cast<int64_t>(prev_end)) * d.period_ns / 1000.0 : 0;
        s.period = have_prev ? (f.t_submit - prev_submit) * 1e6 : 0;
        out.push_back(s);
      }
      prev_end = v[1];
      prev_submit = f.t_submit;
      have_prev = true;
    };
    const int total = warm + reps;
    if (depth == 1) {
      for (int n = 0; n < total; ++n) {
        issue(n);
        retire(n);
      }
    } else {
      issue(0);
      for (int n = 1; n < total; ++n) {
        issue(n);
        retire(n - 1);
      }
      retire(total - 1);
    }
    for (auto& t : tok) destroy(t);
    if (!out.empty()) out.erase(out.begin());   // first sample has no predecessor
    return out;
  }
};

void report(const char* name, int fam, uint32_t n, int depth, const std::vector<Sample>& s) {
  auto col = [&](auto f) {
    std::vector<double> v;
    for (auto& x : s) v.push_back(f(x));
    return v;
  };
  auto g = col([](const Sample& x) { return x.gpu; });
  auto m = col([](const Sample& x) { return x.marker; });
  auto f = col([](const Sample& x) { return x.fence; });
  std::vector<double> tail, tailf;
  for (auto& x : s) {
    tail.push_back(x.marker - x.gpu);
    tailf.push_back(x.fence - x.gpu);
  }
  auto sc = col([](const Sample& x) { return x.submit_call; });
  auto gap = col([](const Sample& x) { return x.gap; });
  auto per = col([](const Sample& x) { return x.period; });
  auto mn = [](std::vector<double> v) { return *std::min_element(v.begin(), v.end()); };
  auto mx = [](std::vector<double> v) { return *std::max_element(v.begin(), v.end()); };
  auto p90 = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() * 9 / 10]; };
  size_t out200 = 0;
  for (double t : tail) out200 += t > 200.0;
  printf("%-30s f%d n=%-3u d%d | gpu %7.1f | marker %7.1f fence %7.1f | tail med %6.1f p90 %6.1f max %7.1f >200us:%zu | tail_f %6.1f | submit %5.1f | gap %6.1f | period %7.1f | n=%zu\n", name, fam, n,
         depth, median(g), median(m), median(f), median(tail), p90(tail), mx(tail), out200, median(tailf), median(sc), median(gap), median(per), s.size());
  (void)mn;
  fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  try {
    int reps = 30, rounds = 2;
    std::vector<uint32_t> ns = {400, 100};
    bool tiny = false, quick = false;
    int split = 3;
    for (int i = 1; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
      else if (a == "--rounds" && i + 1 < argc) rounds = std::atoi(argv[++i]);
      else if (a == "--tiny") tiny = true;
      else if (a == "--split" && i + 1 < argc) split = std::atoi(argv[++i]);
      else if (a == "--quick") quick = true;   // only family 0: one submit and three chained submits (for sweeping the chain length)
      else if (a == "--n" && i + 1 < argc) {
        ns.clear();
        for (char* p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) ns.push_back(static_cast<uint32_t>(std::atoi(p)));
      } else {
        fprintf(stderr, "usage: rue-s0 [--reps N] [--rounds R] [--n 400,100] [--tiny]   (--tiny: chains of one-workgroup dispatches, e.g. --tiny --n 2000,1000)\n");
        return 2;
      }
    }
    Context ctx;
    Rig rig(ctx);
    rig.init();
    rig.tiny = tiny;
    rig.split = split;
    if (tiny && ns[0] == 400) ns = {2000, 1000};
    printf("S0: %u x %u Q8_0 matrices, %.2f MB each; reps %d (after 40 warm-up tokens), %d rounds; times in microseconds (medians)\n", rig.rows, rig.k,
           static_cast<double>(rig.mat_bytes) / 1e6, reps, rounds);
    struct Cfg {
      const char* name;
      int fam;
      Shape shape;
      int depth;
      bool hb;   // barrier at the head of every command buffer (also the first one: orders a queued-ahead token)
    };
    std::vector<Cfg> cfgs = {{"1cb 1submit", 0, Shape::OneCb, 1, false},          {"1cb 1submit", 1, Shape::OneCb, 1, false},
                             {"3cb 1submit hb", 0, Shape::ThreeCbOneSubmit, 1, true}, {"3cb 3chained hb", 0, Shape::ThreeSubmits, 1, true},
                             {"3cb 3chained NO hb", 0, Shape::ThreeSubmits, 1, false},
                             {"3cb 1submit hb", 1, Shape::ThreeCbOneSubmit, 1, true}, {"3cb 3chained hb", 1, Shape::ThreeSubmits, 1, true},
                             {"1cb next-queued", 0, Shape::OneCb, 2, false},          {"1cb next-queued hb", 0, Shape::OneCb, 2, true},
                             {"1cb next-queued", 1, Shape::OneCb, 2, false},          {"1cb next-queued hb", 1, Shape::OneCb, 2, true},
                             {"3cb 1submit hb next-queued", 0, Shape::ThreeCbOneSubmit, 2, true}};
    for (int r = 0; r < rounds; ++r) {
      printf("--- round %d\n", r);
      for (uint32_t n : ns)
        for (auto& c : cfgs) {
          if (c.fam == 1 && rig.d.fam[1] == UINT32_MAX) continue;
          if (quick && !(c.fam == 0 && c.depth == 1 && (c.shape == Shape::OneCb || (c.shape == Shape::ThreeSubmits && c.hb)))) continue;
          // a 200 ms spin-up of the chosen shape keeps the clocks up for every configuration
          report(c.name, c.fam, n, c.depth, rig.run(c.fam, n, c.shape, c.depth, reps, c.hb));
        }
    }
    return 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "rue-s0: %s\n", e.what());
    return 1;
  }
}
