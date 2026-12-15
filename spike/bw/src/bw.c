// rue-bw: Vulkan memory-bandwidth roofline and mat-vec kernel measurements for one AMD card (RX 7900 XT, 0x744c).
// Subcommands: info | stream | mv <q8|f16|q4|q4n> <rows> <K> | small <q8|f16> <rows> <K> | coop
// Everything is timed with GPU timestamps around a command buffer that repeats the work; every kernel is
// checked against a CPU reference (the weights are a hash of their index, so no read-back of weights is needed).
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>

#define DEVICE_ID 0x744c
static uint32_t g_devid = DEVICE_ID;   // BW_DEVICE_ID=<hex> overrides (e.g. to debug on llvmpipe, never used for measurements)
#define VKC(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
static void die(const char *m) { fprintf(stderr, "fatal: %s\n", m); exit(2); }

// ---------------------------------------------------------------- hash (must equal shaders/common.glsl)
static uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static uint32_t sane_half(uint32_t h) { return ((h >> 31) << 15) | ((12u + ((h >> 10) & 3u)) << 10) | (h & 0x3ffu); }
static float half_f(uint32_t bits) { uint16_t b = (uint16_t)bits; _Float16 h; memcpy(&h, &b, 2); return (float)h; }
enum { SEED_STREAM = 0x1234ABCD, SEED_F16_LO = 0x68E31DA4, SEED_F16_HI = 0xB5297A4D, SEED_Q8 = 0x2545F491,
       SEED_Q4 = 0x7F4A7C15, SEED_SCALE = 0x3779B97F };

// ---------------------------------------------------------------- small utils
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
typedef struct { double med, min, max; } Stat;
static Stat stat_of(double *v, int n) {
    qsort(v, n, sizeof(double), cmp_d);
    Stat s = { v[n / 2], v[0], v[n - 1] };
    if (n % 2 == 0) s.med = 0.5 * (v[n / 2 - 1] + v[n / 2]);
    return s;
}
static uint32_t rup(uint64_t v, uint64_t a) { return (uint32_t)((v + a - 1) / a * a); }
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

// ---------------------------------------------------------------- Vulkan setup
static VkInstance g_inst; static VkPhysicalDevice g_pd; static VkDevice g_dev; static VkQueue g_q; static uint32_t g_qf;
static VkPhysicalDeviceMemoryProperties g_mem;
static VkPhysicalDeviceProperties g_props;
static VkPhysicalDeviceVulkan11Properties g_p11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
static VkPhysicalDeviceVulkan13Properties g_p13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
static double g_tsPeriod; static bool g_coop;
static bool g_vmm;   // request the Vulkan memory model feature (only `bw icpin` needs it: its non-temporal shader variant uses it)
static VkCommandPool g_cpool; static VkDescriptorSetLayout g_dsl; static VkPipelineLayout g_pl;
static VkDescriptorPool g_dpool; static VkDescriptorSet g_ds; static VkQueryPool g_qp; static VkFence g_fence;
static uint32_t g_maxGroupsX;

static void vk_init(void) {
    if (getenv("BW_DEVICE_ID")) g_devid = (uint32_t)strtoul(getenv("BW_DEVICE_ID"), NULL, 16);
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "rue-bw", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VKC(vkCreateInstance(&ici, NULL, &g_inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(g_inst, &n, NULL);
    VkPhysicalDevice pds[16]; if (n > 16) n = 16;
    VKC(vkEnumeratePhysicalDevices(g_inst, &n, pds));
    g_pd = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        printf("# vulkan device %u: %s vendor 0x%x id 0x%x\n", i, p.deviceName, p.vendorID, p.deviceID);
        if (p.deviceID == g_devid && (g_devid != DEVICE_ID || p.vendorID == 0x1002) && !g_pd) g_pd = pds[i];
    }
    if (!g_pd) die("no Vulkan device with PCI device id 0x744c");
    g_p11.pNext = &g_p13;
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &g_p11 };
    vkGetPhysicalDeviceProperties2(g_pd, &p2);
    g_props = p2.properties; g_tsPeriod = g_props.limits.timestampPeriod;
    g_maxGroupsX = g_props.limits.maxComputeWorkGroupCount[0];
    vkGetPhysicalDeviceMemoryProperties(g_pd, &g_mem);
    printf("# using: %s | driver %s | timestampPeriod %.2f ns | maxGroupsX %u | subgroup default %u min %u max %u\n",
           g_props.deviceName, g_p13.minSubgroupSize ? "(see info)" : "", g_tsPeriod, g_maxGroupsX,
           g_p11.subgroupSize, g_p13.minSubgroupSize, g_p13.maxSubgroupSize);

    uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(g_pd, NULL, &ne, NULL);
    VkExtensionProperties *ex = calloc(ne, sizeof *ex); vkEnumerateDeviceExtensionProperties(g_pd, NULL, &ne, ex);
    for (uint32_t i = 0; i < ne; i++) if (!strcmp(ex[i].extensionName, "VK_KHR_cooperative_matrix")) g_coop = true;
    free(ex);

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, NULL);
    VkQueueFamilyProperties qf[8]; if (nq > 8) nq = 8; vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, qf);
    g_qf = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)   // universal (graphics + compute) queue, the one a decode engine would normally use
        if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qf[i].timestampValidBits) { g_qf = i; break; }
    if (g_qf == UINT32_MAX) die("no compute queue with timestamps");

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g_qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR fcm = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, .cooperativeMatrix = VK_TRUE };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = g_coop ? &fcm : NULL,
        .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE, .shaderIntegerDotProduct = VK_TRUE, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13,
        .scalarBlockLayout = VK_TRUE, .vulkanMemoryModel = g_vmm, .shaderInt8 = VK_TRUE, .storageBuffer8BitAccess = VK_TRUE, .uniformAndStorageBuffer8BitAccess = VK_TRUE };
    VkPhysicalDeviceVulkan11Features f11 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, .pNext = &f12, .storageBuffer16BitAccess = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f11, .features.shaderInt16 = VK_TRUE };
    const char *exts[] = { "VK_KHR_cooperative_matrix", "VK_AMD_device_coherent_memory" };
    VkPhysicalDeviceCoherentMemoryFeaturesAMD fcoh = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD, .pNext = &f11, .deviceCoherentMemory = VK_TRUE };
    uint32_t nexts = g_coop ? 1 : 0;
    if (getenv("BW_COHERENT")) { f2.pNext = &fcoh; if (!g_coop) { exts[0] = exts[1]; nexts = 1; } else nexts = 2; }   // mall mode: uncached device memory types
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = nexts, .ppEnabledExtensionNames = exts };
    VKC(vkCreateDevice(g_pd, &dci, NULL, &g_dev));
    vkGetDeviceQueue(g_dev, g_qf, 0, &g_q);

    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g_qf };
    VKC(vkCreateCommandPool(g_dev, &cpi, NULL, &g_cpool));
    VkDescriptorSetLayoutBinding b[6];
    for (int i = 0; i < 6; i++) b[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 6, .pBindings = b };
    VKC(vkCreateDescriptorSetLayout(g_dev, &dli, NULL, &g_dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 32 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VKC(vkCreatePipelineLayout(g_dev, &pli, NULL, &g_pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VKC(vkCreateDescriptorPool(g_dev, &dpi, NULL, &g_dpool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g_dpool, .descriptorSetCount = 1, .pSetLayouts = &g_dsl };
    VKC(vkAllocateDescriptorSets(g_dev, &dai, &g_ds));
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    VKC(vkCreateQueryPool(g_dev, &qpi, NULL, &g_qp));
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VKC(vkCreateFence(g_dev, &fi, NULL, &g_fence));
}

// ---------------------------------------------------------------- buffers
typedef struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; void *map; } Buf;
static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (g_mem.memoryTypes[i].propertyFlags & want) == want && !(g_mem.memoryTypes[i].propertyFlags & avoid)) return i;
    return UINT32_MAX;
}
static Buf buf_new(VkDeviceSize size, bool host) {
    Buf r = { .size = size };
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VKC(vkCreateBuffer(g_dev, &bi, NULL, &r.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, r.b, &mr);
    uint32_t t;
    if (host) {
        t = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (t == UINT32_MAX) t = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (t == UINT32_MAX) t = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);   // CPU devices (debug only)
    } else {
        t = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (t == UINT32_MAX) t = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (t == UINT32_MAX) t = find_mem(mr.memoryTypeBits, 0, 0);   // CPU devices (debug only)
    }
    if (t == UINT32_MAX) die("no suitable memory type");
    VkMemoryAllocateInfo ma = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t };
    VKC(vkAllocateMemory(g_dev, &ma, NULL, &r.m));
    VKC(vkBindBufferMemory(g_dev, r.b, r.m, 0));
    if (host) VKC(vkMapMemory(g_dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
    return r;
}
static void buf_free(Buf *b) { if (b->b) { vkDestroyBuffer(g_dev, b->b, NULL); vkFreeMemory(g_dev, b->m, NULL); } memset(b, 0, sizeof *b); }

static void bind_buffers(Buf *const *bs) {   // bs[0..5]; NULL entries are bound to a dummy buffer
    static Buf dummy; if (!dummy.b) dummy = buf_new(256, false);
    VkDescriptorBufferInfo di[6]; VkWriteDescriptorSet w[6];
    for (int i = 0; i < 6; i++) {
        const Buf *b = bs[i] ? bs[i] : &dummy;
        di[i] = (VkDescriptorBufferInfo){ b->b, 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_ds, .dstBinding = i, .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &di[i] };
    }
    vkUpdateDescriptorSets(g_dev, 6, w, 0, NULL);
}

// ---------------------------------------------------------------- command helpers, pipelines
static VkCommandBuffer cb_begin(void) {
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VKC(vkAllocateCommandBuffers(g_dev, &ai, &cb));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VKC(vkBeginCommandBuffer(cb, &bi));
    return cb;
}
static void cb_submit_wait(VkCommandBuffer cb) {
    VKC(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    VKC(vkResetFences(g_dev, 1, &g_fence));
    VKC(vkQueueSubmit(g_q, 1, &si, g_fence));
    VKC(vkWaitForFences(g_dev, 1, &g_fence, VK_TRUE, 60ull * 1000000000ull));
}
static void cb_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_COPY_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
static VkShaderModule load_mod(const char *name) {
    static struct { char n[64]; VkShaderModule m; } cache[64]; static int nc;
    for (int i = 0; i < nc; i++) if (!strcmp(cache[i].n, name)) return cache[i].m;
    char path[256]; snprintf(path, sizeof path, "build/%s.spv", name);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) die("read spv");
    fclose(f);
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule m; VKC(vkCreateShaderModule(g_dev, &ci, NULL, &m)); free(code);
    if (nc < 64) { snprintf(cache[nc].n, 64, "%s", name); cache[nc++].m = m; }
    return m;
}
// spec[i] is the value of specialisation constant id i. reqsg 0 = driver default, else required subgroup size.
static VkPipeline make_pipe(const char *name, const uint32_t *spec, int nspec, uint32_t reqsg, uint32_t wg) {
    if (getenv("BW_NOSG")) reqsg = 0;   // debug on a CPU Vulkan device only
    VkSpecializationMapEntry me[8];
    for (int i = 0; i < nspec; i++) me[i] = (VkSpecializationMapEntry){ (uint32_t)i, (uint32_t)i * 4, 4 };
    VkSpecializationInfo si = { (uint32_t)nspec, me, (size_t)nspec * 4, spec };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = reqsg };
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = g_pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = reqsg ? &rs : NULL,
                   .flags = (reqsg && wg % reqsg == 0) ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = load_mod(name), .pName = "main", .pSpecializationInfo = nspec ? &si : NULL } };
    VkPipeline p; VKC(vkCreateComputePipelines(g_dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    return p;
}
static void cmd_bind(VkCommandBuffer cb, VkPipeline p) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &g_ds, 0, NULL);
}
static void cmd_dispatch(VkCommandBuffer cb, const uint32_t *pc, int npc, uint32_t gx, uint32_t gy) {
    if (npc) vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, npc * 4, pc);
    vkCmdDispatch(cb, gx, gy, 1);
}

// ---------------------------------------------------------------- timing with GPU timestamps
typedef void (*RecFn)(VkCommandBuffer cb, int rep, void *ctx);
static double g_wall_us;   // CPU wall-clock per repeat of the last time_chain (median of runs) = cross-check of the GPU timestamps
static double read_ts_ns(void) {
    uint64_t t[2];
    VKC(vkGetQueryPoolResults(g_dev, g_qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return (double)(t[1] - t[0]) * g_tsPeriod;
}
static void ts_write(VkCommandBuffer cb, uint32_t q) { vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_qp, q); }
// One command buffer with `reps` repeats of rec(); optional memory barrier between repeats. Returns per-repeat
// microseconds (median/min/max over nruns, after one warm-up submission).
static Stat time_chain(RecFn rec, void *ctx, int reps, int nruns, bool barrier) {
    VkCommandBuffer cb = cb_begin();
    vkCmdResetQueryPool(cb, g_qp, 0, 2);
    ts_write(cb, 0);
    for (int i = 0; i < reps; i++) { rec(cb, i, ctx); if (barrier) cb_barrier(cb); }
    ts_write(cb, 1);
    VKC(vkEndCommandBuffer(cb));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    double v[64], w[64]; if (nruns > 63) nruns = 63;
    for (int r = -1; r < nruns; r++) {
        double t0 = now_s();
        VKC(vkResetFences(g_dev, 1, &g_fence)); VKC(vkQueueSubmit(g_q, 1, &si, g_fence));
        VKC(vkWaitForFences(g_dev, 1, &g_fence, VK_TRUE, 60ull * 1000000000ull));
        if (r >= 0) { w[r] = (now_s() - t0) * 1e6 / reps; v[r] = read_ts_ns() / 1000.0 / reps; }
    }
    g_wall_us = stat_of(w, nruns).med;
    vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    return stat_of(v, nruns);
}
// A single execution of rec() between two timestamps, in its own submission (queue idle before it); nsub samples.
static Stat time_isolated(RecFn rec, void *ctx, int nsub) {
    double *v = malloc(nsub * sizeof *v);
    for (int s = -2; s < nsub; s++) {
        VkCommandBuffer cb = cb_begin();
        vkCmdResetQueryPool(cb, g_qp, 0, 2);
        ts_write(cb, 0); rec(cb, s < 0 ? 0 : s, ctx); ts_write(cb, 1);
        cb_submit_wait(cb);
        if (s >= 0) v[s] = read_ts_ns() / 1000.0;
        vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    }
    Stat st = stat_of(v, nsub); free(v); return st;
}
// choose a repeat count so that a chain lasts about target_us
static int pick_reps(RecFn rec, void *ctx, double target_us, int lo, int hi, bool barrier) {
    Stat s = time_chain(rec, ctx, 4, 1, barrier);
    int r = (int)(target_us / (s.med > 0.1 ? s.med : 0.1));
    return r < lo ? lo : r > hi ? hi : r;
}

// ---------------------------------------------------------------- generic fill / upload / readback helpers
static void fill_words(Buf *b, uint32_t nwords, uint32_t mode) {
    uint32_t spec[2] = { 0, mode };
    VkPipeline p = make_pipe("fill_words", spec, 2, 0, 256);
    Buf *bs[6] = { b }; bind_buffers(bs);
    VkCommandBuffer cb = cb_begin(); cmd_bind(cb, p);
    uint32_t pc[1] = { nwords };
    uint64_t groups = ((uint64_t)nwords + 255) / 256;
    uint32_t gx = groups > 16384 ? 16384 : (uint32_t)groups, gy = (uint32_t)((groups + gx - 1) / gx);   // 2D so that CPU test devices work too
    cmd_dispatch(cb, pc, 1, gx, gy);
    cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb); vkDestroyPipeline(g_dev, p, NULL);
}
static void upload(Buf *dst, const void *src, size_t n) {
    Buf st = buf_new(n, true); memcpy(st.map, src, n);
    VkCommandBuffer cb = cb_begin();
    VkBufferCopy c = { 0, 0, n }; vkCmdCopyBuffer(cb, st.b, dst->b, 1, &c);
    cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb); buf_free(&st);
}
static void print_card_hint(void) { printf("# (card clocks/power/temperature are sampled by the job script, see results/*.card)\n"); }

// ---------------------------------------------------------------- info: subgroup size probe
static void cmd_info(void) {
    printf("device: %s\n", g_props.deviceName);
    printf("apiVersion %u.%u.%u driverVersion 0x%x\n", VK_VERSION_MAJOR(g_props.apiVersion), VK_VERSION_MINOR(g_props.apiVersion), VK_VERSION_PATCH(g_props.apiVersion), g_props.driverVersion);
    VkPhysicalDeviceVulkan12Properties p12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &p12 };
    vkGetPhysicalDeviceProperties2(g_pd, &p2);
    printf("driver: %s %s\n", p12.driverName, p12.driverInfo);
    printf("limits: maxStorageBufferRange %u maxComputeSharedMemorySize %u maxWorkGroupInvocations %u maxGroupsX %u\n", g_props.limits.maxStorageBufferRange,
           g_props.limits.maxComputeSharedMemorySize, g_props.limits.maxComputeWorkGroupInvocations, g_maxGroupsX);
    printf("subgroup: default %u min %u max %u; dot4x8 signed accel %d, mixed accel %d; cooperative_matrix ext %d\n", g_p11.subgroupSize, g_p13.minSubgroupSize, g_p13.maxSubgroupSize,
           (int)g_p13.integerDotProduct4x8BitPackedSignedAccelerated, (int)g_p13.integerDotProduct4x8BitPackedMixedSignednessAccelerated, (int)g_coop);
    for (int i = 0; i < (int)g_mem.memoryHeapCount; i++) printf("heap %d: %.2f GiB flags 0x%x\n", i, g_mem.memoryHeaps[i].size / 1073741824.0, g_mem.memoryHeaps[i].flags);
    Buf o = buf_new(64, true); memset(o.map, 0, 64);
    Buf *bs[6] = { &o }; bind_buffers(bs);
    uint32_t reqs[3] = { 0, 32, 64 };
    for (int i = 0; i < 3; i++) {
        memset(o.map, 0, 64);
        VkPipeline p = make_pipe("sgprobe", NULL, 0, reqs[i], 128);
        VkCommandBuffer cb = cb_begin(); cmd_bind(cb, p); cmd_dispatch(cb, NULL, 0, 1, 1); cb_submit_wait(cb);
        printf("sgprobe required=%u -> gl_SubgroupSize=%u gl_NumSubgroups=%u (workgroup 128)\n", reqs[i], ((uint32_t *)o.map)[0], ((uint32_t *)o.map)[1]);
        vkDestroyPipeline(g_dev, p, NULL);
    }
}

// ---------------------------------------------------------------- 1. streaming-read roofline
typedef struct { int vec, wg, unroll, iters, pattern, sg; } SCfg;     // vec = dwords per load (1,2,4)
static uint32_t scfg_tile_bytes(const SCfg *c) { return (uint32_t)c->iters * c->unroll * c->wg * c->vec * 4; }
typedef struct { VkPipeline p; uint32_t groups, nslots; bool hot; } StreamCtx;
static void stream_rec(VkCommandBuffer cb, int rep, void *vctx) {
    StreamCtx *c = vctx;
    if (rep == 0) cmd_bind(cb, c->p);
    uint32_t pc[1] = { c->hot ? 0 : (uint32_t)(rep % c->nslots) * c->groups };
    cmd_dispatch(cb, pc, 1, c->groups, 1);
}
static VkPipeline stream_pipe(const SCfg *c) {
    uint32_t spec[4] = { (uint32_t)c->wg, (uint32_t)c->unroll, (uint32_t)c->iters, (uint32_t)c->pattern };
    char n[32]; snprintf(n, sizeof n, "stream_v%d", c->vec);
    return make_pipe(n, spec, 4, c->sg, c->wg);
}
static Buf g_sd, g_so;            // data (N bytes) and output buffers of the stream test
static uint64_t g_sN;
static uint32_t g_sExpectXor;     // xor of the first 64 MiB of words
#define VERIFY_BYTES (64u << 20)
static bool stream_verify(const SCfg *c, VkPipeline p) {
    uint32_t tile = scfg_tile_bytes(c), groups = VERIFY_BYTES / tile, nout = groups * (c->wg / 8);
    for (uint32_t i = 0; i < nout; i++) ((uint32_t *)g_so.map)[i] = 0;
    StreamCtx ctx = { p, groups, 1, true };
    Buf *bs[6] = { &g_sd, &g_so }; bind_buffers(bs);
    VkCommandBuffer cb = cb_begin(); stream_rec(cb, 0, &ctx); cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    uint32_t x = 0; for (uint32_t i = 0; i < nout; i++) x ^= ((uint32_t *)g_so.map)[i];
    return x == g_sExpectXor;
}
static double stream_measure(const SCfg *c, VkPipeline p, int reps, int nruns, bool barrier, bool hot, Stat *st, uint64_t bytes) {
    uint32_t tile = scfg_tile_bytes(c);
    StreamCtx ctx = { p, (uint32_t)(bytes / tile), 0, hot };
    ctx.nslots = (uint32_t)(g_sN / bytes); if (!ctx.nslots) ctx.nslots = 1;
    Buf *bs[6] = { &g_sd, &g_so }; bind_buffers(bs);
    if (reps <= 0) reps = pick_reps(stream_rec, &ctx, 8000, 3, 400, barrier);
    *st = time_chain(stream_rec, &ctx, reps, nruns, barrier);
    return (double)bytes / (st->med * 1e3);   // GB/s (1e9 bytes)
}
typedef struct { SCfg c; double gbps; bool ok; } SRes;
static int cmp_sres(const void *a, const void *b) { double x = ((const SRes *)a)->gbps, y = ((const SRes *)b)->gbps; return (x < y) - (x > y); }

static void cmd_stream(double gib) {
    g_sN = (uint64_t)(gib * 1073741824.0) / VERIFY_BYTES * VERIFY_BYTES;
    printf("# STREAM roofline: buffer %.3f GiB, read once per repeat, xor-reduce\n", g_sN / 1073741824.0);
    g_sd = buf_new(g_sN, false); g_so = buf_new(160u << 20, true);
    double t0 = now_s();
    fill_words(&g_sd, (uint32_t)(g_sN / 4), 0);   // g_sN/4 < 2^30 words
    g_sExpectXor = 0; for (uint32_t i = 0; i < VERIFY_BYTES / 4; i++) g_sExpectXor ^= hash32(i + SEED_STREAM);
    printf("# fill+expect %.2f s\n", now_s() - t0);
    static SRes res[2000]; int nres = 0;
    int wgs[] = { 64, 128, 256, 512, 1024 }, vecs[] = { 1, 2, 4 }, unr[] = { 1, 2, 4, 8 }, sgs[] = { 32, 64 };
    uint32_t tiles[] = { 16384, 65536, 262144 };
    for (int a = 0; a < 5; a++) for (int b = 0; b < 3; b++) for (int c = 0; c < 4; c++) for (int d = 0; d < 3; d++)
    for (int e = 0; e < 2; e++) for (int f = 0; f < 2; f++) {
        SCfg cf = { vecs[b], wgs[a], unr[c], 0, e, sgs[f] };
        uint32_t per = (uint32_t)cf.wg * cf.unroll * cf.vec * 4;
        if (tiles[d] % per || tiles[d] / per < 1 || tiles[d] / per > 64) continue;
        if (cf.wg < cf.sg) continue;
        cf.iters = tiles[d] / per;
        VkPipeline p = stream_pipe(&cf);
        bool ok = stream_verify(&cf, p);
        Stat st; double g = ok ? stream_measure(&cf, p, 3, 3, true, false, &st, g_sN) : 0;
        printf("S|vec=%d|wg=%d|unroll=%d|tileKiB=%u|pattern=%d|sg=%d|ok=%d|GBps=%.1f\n", cf.vec * 4 * 8, cf.wg, cf.unroll, tiles[d] / 1024, cf.pattern, cf.sg, ok, g);
        fflush(stdout);
        res[nres++] = (SRes){ cf, g, ok };
        vkDestroyPipeline(g_dev, p, NULL);
    }
    qsort(res, nres, sizeof res[0], cmp_sres);
    printf("# --- top configurations re-measured: 50..200 repeats, 7 runs, median [min..max] GB/s\n");
    double best = 0; SCfg bestc = res[0].c;
    for (int i = 0; i < 8 && i < nres; i++) {
        SCfg cf = res[i].c; VkPipeline p = stream_pipe(&cf); Stat st;
        double g1 = stream_measure(&cf, p, 50, 7, true, false, &st, g_sN);
        printf("TOP|rank=%d|loadbits=%d|wg=%d|unroll=%d|tileKiB=%u|pattern=%d|sg=%d|barrier=1|GBps=%.1f [%.1f..%.1f]|us=%.1f|CPU-wall us=%.1f (%.1f GBps)\n", i, cf.vec * 32, cf.wg, cf.unroll, scfg_tile_bytes(&cf) / 1024, cf.pattern, cf.sg,
               g1, g_sN / (st.max * 1e3), g_sN / (st.min * 1e3), st.med, g_wall_us, g_sN / (g_wall_us * 1e3));
        Stat s2; double g2 = stream_measure(&cf, p, 50, 7, false, false, &s2, g_sN);
        printf("TOP|rank=%d|same config without barriers between repeats|GBps=%.1f [%.1f..%.1f]\n", i, g2, g_sN / (s2.max * 1e3), g_sN / (s2.min * 1e3));
        if (g1 > best) { best = g1; bestc = cf; }
        vkDestroyPipeline(g_dev, p, NULL); fflush(stdout);
    }
    printf("ROOFLINE|best barrier GBps=%.1f|loadbits=%d wg=%d unroll=%d tileKiB=%u pattern=%d sg=%d|of 800 GB/s peak = %.1f%%\n", best, bestc.vec * 32, bestc.wg, bestc.unroll,
           scfg_tile_bytes(&bestc) / 1024, bestc.pattern, bestc.sg, best / 8.0);
    // best by load width and by subgroup size, for the report
    for (int v = 0; v < 3; v++) for (int sgi = 0; sgi < 2; sgi++) {
        for (int i = 0; i < nres; i++) if (res[i].c.vec == vecs[v] && res[i].c.sg == sgs[sgi] && res[i].ok) {
            SCfg cf = res[i].c; VkPipeline p = stream_pipe(&cf); Stat st;
            double g = stream_measure(&cf, p, 50, 7, true, false, &st, g_sN);
            printf("BYWIDTH|loadbits=%d|sg=%d|best coarse cfg wg=%d unroll=%d tileKiB=%u pattern=%d|GBps=%.1f [%.1f..%.1f]\n", vecs[v] * 32, sgs[sgi], cf.wg, cf.unroll,
                   scfg_tile_bytes(&cf) / 1024, cf.pattern, g, g_sN / (st.max * 1e3), g_sN / (st.min * 1e3));
            vkDestroyPipeline(g_dev, p, NULL); break;
        }
    }
    // read-size scan with the best config: how many GB/s does a read of this size get (cold = rotating regions, hot = same region)
    printf("# --- read-size scan with the best config (cold: each repeat reads a different part of the %.1f GiB buffer; hot: same part)\n", g_sN / 1073741824.0);
    VkPipeline p = stream_pipe(&bestc); uint32_t tile = scfg_tile_bytes(&bestc);
    for (uint64_t bytes = tile; bytes <= g_sN; bytes *= 2) {
        if (bytes % tile) continue;
        Stat sc, sh, sn; double gc = stream_measure(&bestc, p, 100, 7, true, false, &sc, bytes), gh = stream_measure(&bestc, p, 100, 7, true, true, &sh, bytes);
        stream_measure(&bestc, p, 100, 7, false, false, &sn, bytes);
        printf("SIZE|bytes=%llu|cold us=%.2f GBps=%.1f|hot us=%.2f GBps=%.1f|cold, no barrier between repeats: us=%.2f GBps=%.1f\n", (unsigned long long)bytes, sc.med, gc, sh.med, gh, sn.med, bytes / (sn.med * 1e3));
        fflush(stdout);
    }
    vkDestroyPipeline(g_dev, p, NULL);
    buf_free(&g_sd); buf_free(&g_so);
}

// ---------------------------------------------------------------- mat-vec problems
enum { K_Q8, K_F16, K_Q4, K_Q4N };       // Q4N = 4-bit format read without unpacking (control, result is not checked)
static const char *kind_name[] = { "q8", "f16", "q4", "q4n" };
#define IDXN 4160
typedef struct {
    int kind, layout;                    // layout: q8 only (0 gguf34 u16 loads, 1 gguf34 dword pairs, 2 repacked)
    uint32_t rows, K, nb;                // nb: 32-blocks per row (q8,q4) or 16-byte chunks per row (f16)
    uint64_t bytes;                      // bytes of weights read per call
    uint32_t matBytes, copies;           // stride between matrices in the pool, number of matrices
    Buf W, XQ, XD, XS, XF, IDX, Y, YR;
    int8_t *xq; float *xd; int32_t *xs; float *xf;
    uint32_t idx[IDXN];
    uint32_t chk[96]; int nchk;
    double refy[8][96], refab[8][96]; uint8_t refok[8][96];   // lazily computed CPU reference
} MV;

static void mv_setup(MV *m, int kind, int layout, uint32_t rows, uint32_t K, double pool_mib) {
    memset(m, 0, sizeof *m);
    m->kind = kind; m->layout = (kind == K_Q8) ? layout : 0; m->rows = rows; m->K = K;
    if (K % 64) die("K must be a multiple of 64");
    m->nb = (kind == K_F16) ? K / 8 : K / 32;
    uint32_t bb = (kind == K_Q8) ? 34 : 18;
    m->bytes = (kind == K_F16) ? (uint64_t)rows * K * 2 : (uint64_t)rows * m->nb * bb;
    m->matBytes = rup(m->bytes, 256);
    uint64_t pool = (uint64_t)(pool_mib * 1048576.0);
    uint64_t cp = pool / m->matBytes; if (cp < 1) cp = 1; if (cp > 8192) cp = 8192;
    if (cp * m->matBytes > 0xfffffff0ull) cp = 0xfffffff0ull / m->matBytes;
    if (!cp) die("matrix larger than 4 GiB");
    m->copies = (uint32_t)cp;
    m->W = buf_new((uint64_t)m->copies * m->matBytes, false);
    uint64_t total_blocks = (uint64_t)m->copies * rows * m->nb;
    if (kind == K_F16) fill_words(&m->W, (uint32_t)(m->W.size / 4), 1);
    else {
        if (total_blocks >= 0xffffffffull / 8) die("too many blocks");
        uint32_t spec[2] = { 0, (uint32_t)(m->layout == 2 ? 2 : 0) };
        VkPipeline p = make_pipe(kind == K_Q8 ? "fill_q8" : "fill_q4", spec, 2, 0, 256);
        Buf *bs[6] = { &m->W }; bind_buffers(bs);
        VkCommandBuffer cb = cb_begin(); cmd_bind(cb, p);
        uint32_t pc[4] = { rows, m->nb, m->matBytes, (uint32_t)total_blocks };
        cmd_dispatch(cb, pc, 4, (uint32_t)((total_blocks + 255) / 256), 1);
        cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb); vkDestroyPipeline(g_dev, p, NULL);
    }
    // activations
    m->xq = malloc(K); m->xd = malloc(4 * K / 32); m->xs = malloc(4 * K / 32); m->xf = malloc(4 * K);
    for (uint32_t i = 0; i < K; i++) { m->xq[i] = (int8_t)(hash32(i + 0xA5A5u) >> 24); m->xf[i] = ((int32_t)(hash32(i + 99u) >> 8) - (1 << 23)) / (float)(1 << 23); }
    for (uint32_t b = 0; b < K / 32; b++) {
        m->xd[b] = 0.002f + (hash32(b + 7u) & 0xff) * 1e-5f;
        int s = 0; for (int i = 0; i < 32; i++) s += m->xq[b * 32 + i];
        m->xs[b] = s;
    }
    bool f = kind == K_F16;
    m->XQ = buf_new(f ? 4 * K : K, false); upload(&m->XQ, f ? (void *)m->xf : (void *)m->xq, f ? 4 * K : K);
    m->XD = buf_new(4 * K / 32, false); upload(&m->XD, m->xd, 4 * K / 32);
    m->XS = buf_new(4 * K / 32, false); upload(&m->XS, m->xs, 4 * K / 32);
    for (int i = 0; i < IDXN; i++) m->idx[i] = m->copies >= 64 ? hash32(i + 12345u) % m->copies : (uint32_t)i % m->copies;
    m->IDX = buf_new(IDXN * 4, false); upload(&m->IDX, m->idx, IDXN * 4);
    m->Y = buf_new((uint64_t)8 * rows * 4, false);
    m->YR = buf_new((uint64_t)8 * rows * 4, true);
    // rows that are compared with the CPU reference: first 32, last 32, 32 pseudo-random
    int n = 0;
    for (uint32_t i = 0; i < 32 && i < rows; i++) m->chk[n++] = i;
    for (uint32_t i = 0; i < 32 && i < rows; i++) m->chk[n++] = rows - 1 - i;
    for (uint32_t i = 0; i < 32; i++) m->chk[n++] = hash32(i + 555u) % rows;
    m->nchk = n;
}
static void mv_free(MV *m) {
    buf_free(&m->W); buf_free(&m->XQ); buf_free(&m->XD); buf_free(&m->XS); buf_free(&m->IDX); buf_free(&m->Y); buf_free(&m->YR);
    free(m->xq); free(m->xd); free(m->xs); free(m->xf);
}
static void mv_bind(MV *m) { Buf *bs[6] = { &m->W, &m->XQ, &m->XD, &m->IDX, &m->Y, &m->XS }; bind_buffers(bs); }

// CPU reference in double precision; *absum = sum of |terms| (scale for the tolerance)
static double ref_row(const MV *m, uint32_t mat, uint32_t row, double *absum) {
    double y = 0, ab = 0; uint32_t nb = m->nb;
    if (m->kind == K_F16) {
        uint64_t w0 = (uint64_t)mat * (m->matBytes / 4) + (uint64_t)row * (m->K / 2);
        for (uint32_t k = 0; k < m->K; k += 2) {
            uint32_t wi = (uint32_t)(w0 + k / 2);
            double a = half_f(sane_half(hash32(wi + SEED_F16_LO))), b = half_f(sane_half(hash32(wi + SEED_F16_HI)));
            y += a * m->xf[k] + b * m->xf[k + 1]; ab += fabs(a * m->xf[k]) + fabs(b * m->xf[k + 1]);
        }
    } else if (m->kind == K_Q8) {
        for (uint32_t b = 0; b < nb; b++) {
            uint32_t gb = (mat * m->rows + row) * nb + b;
            double d = half_f(sane_half(hash32(gb + SEED_SCALE))) * m->xd[b]; long dot = 0, adot = 0;
            for (int j = 0; j < 8; j++) { uint32_t w = hash32(gb * 8u + j + SEED_Q8);
                for (int t = 0; t < 4; t++) { int q = (int8_t)(w >> (8 * t)); int xv = m->xq[b * 32 + 4 * j + t]; dot += q * xv; adot += abs(q * xv); } }
            y += d * dot; ab += fabs(d) * adot;
        }
    } else {
        for (uint32_t b = 0; b < nb; b++) {
            uint32_t gb = (mat * m->rows + row) * nb + b; uint32_t W[4];
            for (int j = 0; j < 4; j++) W[j] = hash32(gb * 4u + j + SEED_Q4);
            double d = half_f(sane_half(hash32(gb + SEED_SCALE))) * m->xd[b]; long dot = 0, adot = 0;
            for (int v = 0; v < 32; v++) {      // value v: 64-bit word v/16; t = v%16; t<8 low nibble of byte t, else high nibble of byte t-8
                int h = v >> 4, t = v & 15, by = t & 7; uint32_t w = W[2 * h + (by >> 2)];
                int u = (w >> (8 * (by & 3) + (t >= 8 ? 4 : 0))) & 15;
                int term = (u - 8) * m->xq[b * 32 + v]; dot += term; adot += abs(term);
            }
            y += d * dot; ab += fabs(d) * adot;
        }
    }
    *absum = ab; return y;
}

typedef struct { int wg, lpr, rpt, sg, red; } Geom;
static bool geom_valid(const MV *m, const Geom *g) {
    if (g->lpr > g->wg || g->wg < g->sg || g->wg % g->sg) return false;
    uint32_t chunks = (m->kind == K_Q8 && m->layout == 1) ? m->nb / 2 : m->nb;
    if ((uint32_t)g->lpr > chunks) return false;
    if (g->red == 0 && g->lpr > g->sg) return false;
    if (g->red == 2 && g->lpr != g->sg) return false;
    if (g->red == 1 && g->lpr < 2) return false;
    return true;
}
static VkPipeline mv_pipe(const MV *m, const Geom *g) {
    char n[48];
    if (m->kind == K_Q8) snprintf(n, sizeof n, "mv_q8_l%d_r%d", m->layout, g->rpt);
    else if (m->kind == K_F16) snprintf(n, sizeof n, "mv_f16_r%d", g->rpt);
    else snprintf(n, sizeof n, "%s_r%d", m->kind == K_Q4 ? "mv_q4" : "mv_q4n", g->rpt);
    uint32_t spec[4] = { (uint32_t)g->wg, (uint32_t)g->lpr, 0, (uint32_t)g->red };
    return make_pipe(n, spec, 4, g->sg, g->wg);
}
static uint32_t mv_groups_x(const MV *m, const Geom *g) { uint32_t rpw = (g->wg / g->lpr) * g->rpt; return (m->rows + rpw - 1) / rpw; }

// recorder: mode 0 = one matrix per dispatch, 1 = 8 matrices in one dispatch (grid y = 8), 2 = 8 separate dispatches
typedef struct { const MV *m; VkPipeline p; Geom g; int mode; bool inner_barrier, hot; } MVCtx;
static void mv_rec(VkCommandBuffer cb, int rep, void *vctx) {
    MVCtx *c = vctx; const MV *m = c->m; uint32_t gx = mv_groups_x(m, &c->g);
    uint32_t slot = c->hot ? 0 : (uint32_t)((rep * (c->mode == 0 ? 1 : 8)) % 4096);
    cmd_bind(cb, c->p);   // redundant binds of the same pipeline are skipped by the driver
    uint32_t pc[5] = { m->rows, m->nb, m->matBytes / 4, slot, 0 };
    if (c->mode == 0) cmd_dispatch(cb, pc, 5, gx, 1);
    else if (c->mode == 1) cmd_dispatch(cb, pc, 5, gx, 8);
    else for (int e = 0; e < 8; e++) { pc[3] = slot + e; pc[4] = e * m->rows; cmd_dispatch(cb, pc, 5, gx, 1); if (c->inner_barrier && e < 7) cb_barrier(cb); }
}
// one run + read back; compares first `ny` experts against the CPU reference. Returns max relative error (err / sum|terms|).
static double mv_check(const MV *m, VkPipeline p, const Geom *g, int mode, double *worst_abs) {
    MVCtx c = { m, p, *g, mode, true, true };
    mv_bind((MV *)m);
    VkCommandBuffer cb = cb_begin();
    vkCmdFillBuffer(cb, m->Y.b, 0, VK_WHOLE_SIZE, 0); cb_barrier(cb);
    mv_rec(cb, 0, &c); cb_barrier(cb);
    VkBufferCopy cp = { 0, 0, (uint64_t)8 * m->rows * 4 }; vkCmdCopyBuffer(cb, m->Y.b, m->YR.b, 1, &cp);
    cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    const float *y = m->YR.map; double worst = 0; int ny = mode == 0 ? 1 : 8;
    for (int e = 0; e < ny; e++) for (int i = 0; i < m->nchk; i++) {
        MV *mm = (MV *)m;
        if (!mm->refok[e][i]) { mm->refy[e][i] = ref_row(m, m->idx[e], m->chk[i], &mm->refab[e][i]); mm->refok[e][i] = 1; }
        float got = y[(uint64_t)e * m->rows + m->chk[i]];
        double err = fabs(got - mm->refy[e][i]) / (mm->refab[e][i] > 0 ? mm->refab[e][i] : 1);
        if (isnan(got) || err > worst) worst = isnan(got) ? 1e9 : err;
    }
    (void)worst_abs; return worst;
}
#define TOL 2e-5
static double gbps(const MV *m, double us) { return (double)m->bytes / (us * 1e3); }

static int g_quick;   // --quick 1: skip workgroup sizes 32 and 1024 in the sweep
typedef struct { Geom g; double us, gb; bool ok; double err; } MRes;
static int cmp_mres(const void *a, const void *b) { double x = ((const MRes *)a)->us, y = ((const MRes *)b)->us; return (x > y) - (x < y); }

// Sweep thread geometries for one problem. Prints every candidate (coarse), re-measures the best ones.
static int mv_sweep(MV *m, double roof, int topn, const char *tag, MRes *out) {
    static MRes res[4000]; int n = 0;
    int wgs[] = { 32, 64, 128, 256, 512, 1024 }, sgs[] = { 32, 64 }, rpts[] = { 1, 2, 4 };
    mv_bind(m);
    for (int r = 0; r < 3; r++) for (int a = 0; a < 6; a++) for (int s = 0; s < 2; s++)
    for (int lpr = 1; lpr <= 1024; lpr *= 2) for (int red = 0; red < 3; red++) {
        Geom g = { wgs[a], lpr, rpts[r], sgs[s], red };
        if (g_quick && (g.wg == 32 || g.wg == 1024)) continue;
        if (!geom_valid(m, &g)) continue;
        if (red == 1 && !(g.wg == 128 || g.wg == 256 || lpr > g.sg)) continue;   // shared-memory reduction: only where it is the alternative
        VkPipeline p = mv_pipe(m, &g);
        double err = mv_check(m, p, &g, 0, NULL);
        bool ok = m->kind == K_Q4N ? true : err < TOL;
        MRes mr = { g, 1e30, 0, ok, err };
        if (ok) {
            MVCtx c = { m, p, g, 0, true, false };
            int reps = pick_reps(mv_rec, &c, 5000, 4, 100, true);
            Stat st = time_chain(mv_rec, &c, reps, 3, true);
            mr.us = st.med; mr.gb = gbps(m, st.med);
        }
        printf("MV|%s|%s|wg=%d|lpr=%d|rpt=%d|sg=%d|red=%d|ok=%d|err=%.1e|us=%.2f|GBps=%.1f\n", tag, kind_name[m->kind], g.wg, g.lpr, g.rpt, g.sg, g.red, ok, err, mr.us, mr.gb);
        if (n < 4000) res[n++] = mr;
        vkDestroyPipeline(g_dev, p, NULL); fflush(stdout);
    }
    qsort(res, n, sizeof res[0], cmp_mres);
    printf("# --- %s: top %d re-measured (50..200 repeats, 7 runs, barrier between repeats, matrices rotate through a %.0f MiB pool => cold)\n", tag, topn, (double)m->copies * m->matBytes / 1048576.0);
    int nout = 0;
    for (int i = 0; i < topn && i < n && res[i].ok; i++) {
        Geom g = res[i].g; VkPipeline p = mv_pipe(m, &g); MVCtx c = { m, p, g, 0, true, false };
        int reps = pick_reps(mv_rec, &c, 40000, 50, 200, true);
        Stat st = time_chain(mv_rec, &c, reps, 7, true);
        printf("BEST|%s|%s|rank=%d|wg=%d lpr=%d rpt=%d sg=%d red=%d|reps=%d|us=%.2f [%.2f..%.2f]|GBps=%.1f [%.1f..%.1f]|%.1f%% of 800, %.1f%% of roofline %.0f|CPU-wall us=%.2f\n", tag, kind_name[m->kind], i, g.wg, g.lpr, g.rpt, g.sg, g.red, reps,
               st.med, st.min, st.max, gbps(m, st.med), gbps(m, st.max), gbps(m, st.min), gbps(m, st.med) / 8.0, roof > 0 ? 100.0 * gbps(m, st.med) / roof : 0.0, roof, g_wall_us);
        out[nout] = res[i]; out[nout].us = st.med; out[nout].gb = gbps(m, st.med); nout++;
        vkDestroyPipeline(g_dev, p, NULL); fflush(stdout);
    }
    qsort(out, nout, sizeof out[0], cmp_mres);
    return nout;
}

// ---------------------------------------------------------------- 4. small matrices: launch granularity
static void small_line(const MV *m, const char *tag, const Geom *g, bool hot, const char *scn, Stat st, int nmat) {
    double per = st.med / nmat;
    printf("SMALL|%s|%s|wg=%d lpr=%d rpt=%d sg=%d red=%d|%s|%s|us/group=%.2f [%.2f..%.2f]|us/matrix=%.2f|GBps=%.1f\n", tag, kind_name[m->kind], g->wg, g->lpr, g->rpt, g->sg, g->red,
           hot ? "hot(same matrices, cache-resident)" : "cold(rotating pool)", scn, st.med, st.min, st.max, per, nmat * (double)m->bytes / (st.med * 1e3));
    fflush(stdout);
}
static void run_small(MV *m, const char *tag, const MRes *tops, int ntop) {
    for (int t = 0; t < ntop && t < 3; t++) {
        Geom g = tops[t].g; VkPipeline p = mv_pipe(m, &g); mv_bind(m);
        double e1 = mv_check(m, p, &g, 1, NULL), e2 = mv_check(m, p, &g, 2, NULL);
        printf("# geometry #%d wg=%d lpr=%d rpt=%d sg=%d red=%d; 8-experts-in-one-dispatch error %.1e, 8-separate-dispatches error %.1e (tol %.0e)\n", t, g.wg, g.lpr, g.rpt, g.sg, g.red, e1, e2, TOL);
        if (e1 > TOL || e2 > TOL) { printf("# SKIPPED: verification failed\n"); vkDestroyPipeline(g_dev, p, NULL); continue; }
        for (int hot = 0; hot < 2; hot++) {
            MVCtx c0 = { m, p, g, 0, true, hot }, c1 = { m, p, g, 1, true, hot }, c2b = { m, p, g, 2, true, hot }, c2n = { m, p, g, 2, false, hot };
            small_line(m, tag, &g, hot, "1 matrix, 1 call alone (timestamps around one dispatch)", time_isolated(mv_rec, &c0, 300), 1);
            small_line(m, tag, &g, hot, "1 matrix, chain of 100 calls with barrier between", time_chain(mv_rec, &c0, 100, 7, true), 1);
            small_line(m, tag, &g, hot, "8 matrices, ONE dispatch (grid.y=8 via index buffer), alone", time_isolated(mv_rec, &c1, 300), 8);
            small_line(m, tag, &g, hot, "8 matrices, ONE dispatch, chain of 50 with barrier", time_chain(mv_rec, &c1, 50, 7, true), 8);
            small_line(m, tag, &g, hot, "8 matrices, 8 SEPARATE dispatches + barriers, alone", time_isolated(mv_rec, &c2b, 300), 8);
            small_line(m, tag, &g, hot, "8 matrices, 8 SEPARATE dispatches + barriers, chain of 50", time_chain(mv_rec, &c2b, 50, 7, true), 8);
            small_line(m, tag, &g, hot, "8 matrices, 8 SEPARATE dispatches no barriers inside, alone", time_isolated(mv_rec, &c2n, 300), 8);
            small_line(m, tag, &g, hot, "8 matrices, 8 SEPARATE dispatches no barriers inside, chain of 50", time_chain(mv_rec, &c2n, 50, 7, true), 8);
        }
        vkDestroyPipeline(g_dev, p, NULL);
    }
}


// ---------------------------------------------------------------- 5. does a hot region survive a sweep through the Infinity Cache?
// Reads a hot buffer H twice (second read = warm), then sweeps a big buffer S, then reads H again. If the sweep does not
// allocate in the cache, the read of H after the sweep is as fast as the warm read; otherwise it is as slow as a cold read.
// Every dispatch is one submission of its own and reads at most 1 GiB (about 1.4 ms).
static double mall_read(const Buf *data, uint64_t bytes, VkPipeline p, uint32_t tile) {
    Buf *bs[6] = { (Buf *)data, &g_so }; bind_buffers(bs);
    VkCommandBuffer cb = cb_begin();
    vkCmdResetQueryPool(cb, g_qp, 0, 2); ts_write(cb, 0);
    cmd_bind(cb, p); uint32_t pc[1] = { 0 }; cmd_dispatch(cb, pc, 1, (uint32_t)(bytes / tile), 1);
    ts_write(cb, 1); cb_submit_wait(cb);
    double us = read_ts_ns() / 1000.0; vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb); return us;
}
static void mall_fill(Buf *b) {
    VkCommandBuffer cb = cb_begin(); vkCmdFillBuffer(cb, b->b, 0, VK_WHOLE_SIZE, 0x3c003c00u); cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
}
static Buf buf_new_flags(VkDeviceSize size, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid, bool *ok) {
    Buf r = { .size = size };
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VKC(vkCreateBuffer(g_dev, &bi, NULL, &r.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, r.b, &mr);
    uint32_t t = find_mem(mr.memoryTypeBits, want, avoid);
    if (t == UINT32_MAX) { *ok = false; vkDestroyBuffer(g_dev, r.b, NULL); memset(&r, 0, sizeof r); return r; }
    VkMemoryAllocateInfo ma = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t };
    VKC(vkAllocateMemory(g_dev, &ma, NULL, &r.m)); VKC(vkBindBufferMemory(g_dev, r.b, r.m, 0)); *ok = true; return r;
}
static int cmp_dd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double med_of(double *v, int n) { qsort(v, n, sizeof *v, cmp_dd); return v[n / 2]; }
static void cmd_mall(int reps) {
    printf("# MALL: does a hot region survive a sweep? (shim loaded: %s)\n", getenv("LD_PRELOAD") ? getenv("LD_PRELOAD") : "no");
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++)
        printf("# memory type %u: heap %u flags 0x%x\n", i, g_mem.memoryTypes[i].heapIndex, g_mem.memoryTypes[i].propertyFlags);
    SCfg cf = { 4, 256, 4, 1, 0, 32 };
    VkPipeline p = stream_pipe(&cf); uint32_t tile = scfg_tile_bytes(&cf);
    g_so = buf_new(160u << 20, true);
    const uint64_t SMAX = 1024ull << 20;
    bool ok;
    Buf sn = buf_new_flags(SMAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | 0x80u, &ok); mall_fill(&sn);
    Buf su = buf_new_flags(SMAX, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | 0x80u, 0, &ok); bool have_uc = ok; if (ok) mall_fill(&su);
    printf("# uncached device memory type available: %d\n", (int)have_uc);
    uint64_t hots[] = { 16, 32, 64 }, sweeps[] = { 0, 32, 64, 128, 256, 512, 1024 };
    for (int mode = 0; mode < (have_uc ? 3 : 1); mode++) {
        // mode 0: S normal; mode 1: S uncached (H normal); mode 2: H uncached and S normal
        for (int hi = 0; hi < 3; hi++) {
            uint64_t hb = hots[hi] << 20; bool ok2;
            Buf h = (mode == 2) ? buf_new_flags(hb, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | 0x80u, 0, &ok2)
                                : buf_new_flags(hb, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | 0x80u, &ok2);
            mall_fill(&h);
            const Buf *S = (mode == 1) ? &su : &sn;
            for (int si = 0; si < 7; si++) {
                uint64_t sb = sweeps[si] << 20;
                double cold[64], warm[64], after[64], sw[64]; int n = reps > 63 ? 63 : reps;
                for (int r = -2; r < n; r++) {
                    if (mode != 1 || sb == 0) mall_read(S, 1u << 20, p, tile);          // wake the card
                    double c = mall_read(&h, hb, p, tile);                              // first read of H (cold if something else ran)
                    double w = mall_read(&h, hb, p, tile);                              // second read (warm)
                    double s = sb ? mall_read(S, sb, p, tile) : 0;                      // the sweep
                    double a = mall_read(&h, hb, p, tile);                              // H after the sweep
                    if (r >= 0) { cold[r] = c; warm[r] = w; sw[r] = s; after[r] = a; }
                }
                double mc = med_of(cold, n), mw = med_of(warm, n), ma = med_of(after, n), ms = med_of(sw, n);
                printf("MALL|mode=%d(%s)|hotMiB=%llu|sweepMiB=%llu|first-read us=%.1f|warm us=%.1f (%.0f GB/s)|sweep us=%.1f (%.0f GB/s)|after-sweep us=%.1f (%.0f GB/s)|after/warm=%.2f\n",
                       mode, mode == 0 ? "S normal" : mode == 1 ? "S uncached" : "H uncached,S normal", (unsigned long long)hots[hi], (unsigned long long)sweeps[si],
                       mc, mw, hb / (mw * 1e3), ms, sb ? sb / (ms * 1e3) : 0.0, ma, hb / (ma * 1e3), ma / mw);
                fflush(stdout);
            }
            buf_free(&h);
        }
    }
    buf_free(&sn); if (have_uc) buf_free(&su); buf_free(&g_so);
    vkDestroyPipeline(g_dev, p, NULL);
}

// ---------------------------------------------------------------- icpin: does a stream of non-temporal / coherent loads leave a hot set in the Infinity Cache?
// One command buffer per trial: H read three times (hot), then S (a long cold stream) with the kernel under test, then H read twice. Timestamps between the phases.
// If the stream does not evict H, the first read of H after S takes as long as the hot read (about 20 us for 48 MiB), else as long as a cold read (about 62 us).
static void cmd_icpin(void) {
    uint64_t N = 3072ull << 20; g_sN = N;
    Buf d = buf_new(N, false), o = buf_new(160u << 20, true);
    fill_words(&d, (uint32_t)(N / 4), 0);
    Buf *bs[6] = { &d, &o }; bind_buffers(bs);
    uint32_t spec[4] = { 256, 4, 1, 0 };          // wg 256, unroll 4, iters 1, lane-interleaved: 16 KiB per workgroup
    const uint32_t TILE = 16384;
    const char *names[3] = { "stream_v4", "stream_nt_v4", "stream_coh_v4" }; const char *label[3] = { "normal", "nontemporal", "coherent" };
    VkPipeline pipe[3]; for (int i = 0; i < 3; i++) pipe[i] = make_pipe(names[i], spec, 4, 32, 256);
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 16 };
    VkQueryPool qp; VKC(vkCreateQueryPool(g_dev, &qpi, NULL, &qp));
    uint32_t hs[] = { 24, 48, 64 }; uint32_t ss[] = { 256, 1024 };
    printf("# icpin: H (hot set) and S (stream) sizes in MiB; times in us, medians of 9 trials; cold H = a region never read since the fill\n");
    printf("# H MiB | S MiB | stream kernel | hot H | S | H after S (1st) | H after S (2nd) | cold H\n");
    for (int hi = 0; hi < 3; hi++) for (int si = 0; si < 2; si++) for (int k = 0; k < 3; k++) {
        uint32_t hg = (uint32_t)((uint64_t)hs[hi] * 1048576 / TILE), sg = (uint32_t)((uint64_t)ss[si] * 1048576 / TILE);
        uint32_t hbase = 0, sbase = (uint32_t)((512ull << 20) / TILE), cbase = (uint32_t)((1792ull << 20) / TILE);
        double v[16][9];
        for (int tr = -1; tr < 9; tr++) {
            VkCommandBuffer cb = cb_begin();
            vkCmdResetQueryPool(cb, qp, 0, 16);
            int q = 0;
            #define TSW() vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, q++)
            #define DISP(pi, base, groups) do { cmd_bind(cb, pipe[pi]); uint32_t pc[1] = { base }; cmd_dispatch(cb, pc, 1, groups, 1); cb_barrier(cb); } while (0)
            // cold reference first (a region far from H and S), so that it is not in the cache: read once
            TSW(); DISP(0, cbase + (uint32_t)(tr < 0 ? 0 : tr) * hg, hg); TSW();           // 0,1: cold H' (a fresh region each trial)
            DISP(0, hbase, hg); DISP(0, hbase, hg); TSW();                                  // 2: H warmed
            DISP(0, hbase, hg); TSW();                                                      // 3: hot H
            DISP(k, sbase, sg); TSW();                                                      // 4: S
            DISP(0, hbase, hg); TSW();                                                      // 5: H after S
            DISP(0, hbase, hg); TSW();                                                      // 6: H after S again
            VKC(vkEndCommandBuffer(cb));
            VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
            VKC(vkResetFences(g_dev, 1, &g_fence)); VKC(vkQueueSubmit(g_q, 1, &si, g_fence)); VKC(vkWaitForFences(g_dev, 1, &g_fence, VK_TRUE, 20ull * 1000000000ull));
            uint64_t t[8]; VKC(vkGetQueryPoolResults(g_dev, qp, 0, 7, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
            if (tr >= 0) { v[0][tr] = (t[1] - t[0]) * g_tsPeriod / 1000; v[1][tr] = (t[3] - t[2]) * g_tsPeriod / 1000; v[2][tr] = (t[4] - t[3]) * g_tsPeriod / 1000;
                           v[3][tr] = (t[5] - t[4]) * g_tsPeriod / 1000; v[4][tr] = (t[6] - t[5]) * g_tsPeriod / 1000; }
            vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
        }
        double cold = stat_of(v[0], 9).med, hot = stat_of(v[1], 9).med, st = stat_of(v[2], 9).med, a1 = stat_of(v[3], 9).med, a2 = stat_of(v[4], 9).med;
        printf("ICPIN|%u|%u|%s|hot=%.1f|S=%.1f|after1=%.1f|after2=%.1f|cold=%.1f|S_GBps=%.0f\n", hs[hi], ss[si], label[k], hot, st, a1, a2, cold, ss[si] * 1.048576e6 / st / 1e3);
    }
}

// ---------------------------------------------------------------- command line
void cmd_coop(void);
static int kind_of(const char *s) { for (int i = 0; i < 4; i++) if (!strcmp(s, kind_name[i])) return i; die("kind must be q8|f16|q4|q4n"); return 0; }
int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: bw info | stream [GiB] | mv <kind> <rows> <K> [opts] | small <kind> <rows> <K> [opts] | coop | mall [reps] | icpin\n"
                                    "opts: --layout L (q8: 0 gguf34-u16, 1 gguf34-dword-pairs, 2 repacked)  --roof GBps  --pool MiB  --top N  --geom wg,lpr,rpt,sg,red\n"); return 1; }
    setvbuf(stdout, NULL, _IOLBF, 0);
    g_vmm = !strcmp(argv[1], "icpin");
    vk_init(); print_card_hint();
    const char *cmd = argv[1];
    if (!strcmp(cmd, "info")) { cmd_info(); return 0; }
    if (!strcmp(cmd, "stream")) { cmd_stream(argc > 2 ? atof(argv[2]) : 2.5); return 0; }
    if (!strcmp(cmd, "coop")) { cmd_coop(); return 0; }
    if (!strcmp(cmd, "mall")) { cmd_mall(argc > 2 ? atoi(argv[2]) : 15); return 0; }
    if (!strcmp(cmd, "icpin")) { cmd_icpin(); return 0; }
    bool small = !strcmp(cmd, "small");
    if ((small || !strcmp(cmd, "mv")) && argc >= 5) {
        int kind = kind_of(argv[2]); uint32_t rows = atoi(argv[3]), K = atoi(argv[4]);
        int layout = 1, top = 5, chainscan = 0; double roof = 0, pool = small ? 1024 : 2048; Geom fixed = { 0 };
        for (int i = 5; i + 1 < argc; i += 2) {
            if (!strcmp(argv[i], "--layout")) layout = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--roof")) roof = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--pool")) pool = atof(argv[i + 1]);
            else if (!strcmp(argv[i], "--top")) top = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--quick")) g_quick = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--chainscan")) chainscan = atoi(argv[i + 1]);
            else if (!strcmp(argv[i], "--geom")) sscanf(argv[i + 1], "%d,%d,%d,%d,%d", &fixed.wg, &fixed.lpr, &fixed.rpt, &fixed.sg, &fixed.red);
            else die("unknown option");
        }
        static MV m; mv_setup(&m, kind, layout, rows, K, pool);
        char tag[64]; snprintf(tag, sizeof tag, "%ux%u%s", rows, K, kind == K_Q8 ? (layout == 0 ? "/l0-u16" : layout == 1 ? "/l1-dwpair" : "/l2-repack") : "");
        printf("# problem %s %s: %.3f MB of weights per call, pool %u matrices x %.2f MB\n", tag, kind_name[kind], m.bytes / 1e6, m.copies, m.matBytes / 1e6);
        MRes outs[8]; int n = 0;
        if (fixed.wg) {
            if (!geom_valid(&m, &fixed)) die("--geom invalid for this shape");
            VkPipeline p = mv_pipe(&m, &fixed); mv_bind(&m);
            double err = mv_check(&m, p, &fixed, 0, NULL);
            MVCtx c = { &m, p, fixed, 0, true, false }; int reps = pick_reps(mv_rec, &c, 40000, 50, 200, true);
            Stat st = time_chain(mv_rec, &c, reps, 7, true);
            printf("FIXED|%s|%s|err=%.1e|us=%.2f [%.2f..%.2f]|GBps=%.1f|%.1f%% of 800|CPU-wall us=%.2f\n", tag, kind_name[kind], err, st.med, st.min, st.max, gbps(&m, st.med), gbps(&m, st.med) / 8.0, g_wall_us);
            if (chainscan) {   // does the per-call time depend on how long the chain is (GPU clock ramp / launch pipelining)?
                int lens[] = { 20, 50, 200, 1000, 5000, 20000 };
                for (int li = 0; li < 6; li++) {
                    Stat sl = time_chain(mv_rec, &c, lens[li], 5, true);
                    printf("CHAINLEN|%s|%s|reps=%d|us=%.3f [%.3f..%.3f]|GBps=%.1f|CPU-wall us=%.3f\n", tag, kind_name[kind], lens[li], sl.med, sl.min, sl.max, gbps(&m, sl.med), g_wall_us);
                }
            }
            outs[0] = (MRes){ fixed, st.med, gbps(&m, st.med), err < TOL, err }; n = 1;
        } else n = mv_sweep(&m, roof, top > 8 ? 8 : top, tag, outs);
        if (small && n) run_small(&m, tag, outs, n);
        mv_free(&m);
        return 0;
    }
    fprintf(stderr, "bad command line\n");
    return 1;
}

// ---------------------------------------------------------------- 6. (optional) cooperative matrix int8 16x16x16, 8-column window
typedef struct { VkPipeline pcoop, pmv; int mode; bool hot; uint32_t rows, K, copies, matBytes, lpr; bool inner_barrier; } CoopCtx;
static void coop_rec(VkCommandBuffer cb, int rep, void *vctx) {
    CoopCtx *c = vctx; uint32_t mat = c->hot ? 0 : (uint32_t)rep % c->copies;
    if (c->mode == 0) {            // one cooperative-matrix dispatch for all 8 columns (16 padded)
        cmd_bind(cb, c->pcoop);
        uint32_t pc[4] = { c->rows, c->K, mat * c->matBytes, 0 };
        cmd_dispatch(cb, pc, 4, c->rows / 16, 1);
    } else {                       // 8 single-column dispatches over the same matrix
        cmd_bind(cb, c->pmv);
        for (uint32_t col = 0; col < 8; col++) {
            uint32_t pc[4] = { c->rows, c->K, mat * (c->matBytes / 16), col };
            cmd_dispatch(cb, pc, 4, (c->rows + 256 / c->lpr - 1) / (256 / c->lpr), 1);
            if (c->inner_barrier && col < 7) cb_barrier(cb);
        }
    }
}
void cmd_coop(void) {
    if (!g_coop) { printf("COOP|VK_KHR_cooperative_matrix not available\n"); return; }
    uint32_t rows = 12288, K = 2048, matBytes = rup((uint64_t)rows * K, 256), copies = (1u << 30) / matBytes;
    printf("# COOP: %ux%u int8 (no per-block scales), 8-column window, pool %u matrices\n", rows, K, copies);
    Buf A = buf_new((uint64_t)copies * matBytes, false); fill_words(&A, (uint32_t)(A.size / 4), 0);
    int8_t *hb = calloc((size_t)16 * K, 1);
    for (uint32_t n = 0; n < 8; n++) for (uint32_t k = 0; k < K; k++) hb[n * K + k] = (int8_t)(hash32(n * K + k + 777u) >> 24);
    Buf B = buf_new((size_t)16 * K, false); upload(&B, hb, (size_t)16 * K);
    Buf C = buf_new((uint64_t)rows * 16 * 4, false), CR = buf_new((uint64_t)rows * 16 * 4, true);
    Buf *bs[6] = { &A, &B, &C }; bind_buffers(bs);
    uint32_t spec_c[2] = { 0, 4 };
    const char *cvar[3] = { "coop_i8", "coop_i8_u4", "coop_i8_u8" };
    VkPipeline pcv[3]; for (int v = 0; v < 3; v++) pcv[v] = make_pipe(cvar[v], spec_c, 2, 0, 256);
    VkPipeline pcoop = pcv[0];
    // CPU reference for sample rows of matrix 0 (A bytes come from hash32 words)
    uint32_t chk[48]; int n = 0;
    for (uint32_t i = 0; i < 16; i++) { chk[n++] = i; chk[n++] = rows - 1 - i; chk[n++] = hash32(i + 4242u) % rows; }
    static int64_t ref[48][8];
    for (int i = 0; i < n; i++) for (int col = 0; col < 8; col++) {
        int64_t s = 0;
        for (uint32_t k = 0; k < K; k++) { uint64_t byte = (uint64_t)chk[i] * K + k; int a = (int8_t)(hash32((uint32_t)(byte >> 2) + SEED_STREAM) >> (8 * (byte & 3))); s += a * hb[col * K + k]; }
        ref[i][col] = s;
    }
    int bestlpr = 16; double bestus = 1e30;
    uint32_t lprs[] = { 4, 8, 16, 32, 64 };
    for (int li = 0; li < 5; li++) {                       // sweep lanes per row for the single-column kernel
        uint32_t spec[2] = { 256, lprs[li] };
        VkPipeline pm = make_pipe("mv_i8", spec, 2, 64, 256);
        CoopCtx c = { pcoop, pm, 1, false, rows, K, copies, matBytes, lprs[li], false };
        Stat st = time_chain(coop_rec, &c, 20, 3, true);
        printf("COOPSWEEP|mv_i8 lpr=%u|8 columns as 8 dispatches|us=%.1f\n", lprs[li], st.med);
        if (st.med < bestus) { bestus = st.med; bestlpr = (int)lprs[li]; }
        vkDestroyPipeline(g_dev, pm, NULL);
    }
    uint32_t spec[2] = { 256, (uint32_t)bestlpr };
    VkPipeline pm = make_pipe("mv_i8", spec, 2, 64, 256);
    // verification (exact integer compare) of each cooperative-matrix variant and of the single-column kernel
    for (int v = 0; v < 4; v++) {
        int mode = v == 3 ? 1 : 0; pcoop = v == 3 ? pcv[0] : pcv[v];
        CoopCtx c = { pcoop, pm, mode, true, rows, K, copies, matBytes, (uint32_t)bestlpr, true };
        VkCommandBuffer cb = cb_begin(); vkCmdFillBuffer(cb, C.b, 0, VK_WHOLE_SIZE, 0); cb_barrier(cb); coop_rec(cb, 0, &c); cb_barrier(cb);
        VkBufferCopy cp = { 0, 0, C.size }; vkCmdCopyBuffer(cb, C.b, CR.b, 1, &cp); cb_submit_wait(cb); vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
        const int32_t *y = CR.map; long bad = 0;
        for (int i = 0; i < n; i++) for (int col = 0; col < 8; col++) {
            int64_t got = mode == 0 ? y[(uint64_t)chk[i] * 16 + col] : y[(uint64_t)col * rows + chk[i]];
            if (got != ref[i][col]) bad++;
        }
        printf("COOPVERIFY|%s|%d of %d sampled outputs wrong (exact integer compare)\n", v == 3 ? "8x single-column int8" : cvar[v], (int)bad, n * 8);
    }
    double mb = (double)rows * K / 1e6;
    for (int hot = 0; hot < 2; hot++) {
        const char *h = hot ? "hot" : "cold(rotating pool)";
        for (int v = 0; v < 3; v++) {
            CoopCtx c0 = { pcv[v], pm, 0, hot, rows, K, copies, matBytes, (uint32_t)bestlpr, true };
            Stat a = time_chain(coop_rec, &c0, 100, 7, true);
            printf("COOP|%s|%s: one dispatch, 8 (+8 padding) columns|us=%.1f [%.1f..%.1f]|weights %.1f MB read once: %.1f GBps\n", h, cvar[v], a.med, a.min, a.max, mb, mb * 1e3 / a.med);
        }
        CoopCtx c1b = { pcv[0], pm, 1, hot, rows, K, copies, matBytes, (uint32_t)bestlpr, true };
        CoopCtx c1n = { pcv[0], pm, 1, hot, rows, K, copies, matBytes, (uint32_t)bestlpr, false };
        Stat b = time_chain(coop_rec, &c1b, 50, 7, true), d = time_chain(coop_rec, &c1n, 50, 7, true);
        printf("COOP|%s|8 x single-column int8 dp4a kernel (lpr=%d), barrier between|us=%.1f [%.1f..%.1f]\n", h, bestlpr, b.med, b.min, b.max);
        printf("COOP|%s|8 x single-column int8 dp4a kernel (lpr=%d), no barrier between|us=%.1f [%.1f..%.1f]\n", h, bestlpr, d.med, d.min, d.max);
    }
    vkDestroyPipeline(g_dev, pm, NULL); for (int v = 0; v < 3; v++) vkDestroyPipeline(g_dev, pcv[v], NULL);
}
