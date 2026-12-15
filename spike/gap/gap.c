// rue-gap: Vulkan dispatch-overhead measurement for RADV on the RX 7900 XT (PCI device id 0x744c).
// C17, no dependencies besides the Vulkan loader. See README in the report; shaders are loaded as .spv from --shaders.
//
// Modes:  info | chain | submits | real | clocks <idle|warm> | sched | dgc
// Output: one JSON object per measurement on stdout (jsonl), human log on stderr.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <pthread.h>
#include <signal.h>
#include <execinfo.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> VkResult %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
#define ARR(a) ((int)(sizeof(a) / sizeof((a)[0])))

static double now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3; }

// ---------------------------------------------------------------- globals
static VkInstance inst;
static VkPhysicalDevice pd;
static VkDevice dev;
static VkQueue q;
static uint32_t qfam;
static VkPhysicalDeviceMemoryProperties memprops;
static double ts_period_ns;
static uint64_t ts_mask;
static VkCommandPool cpool;
static VkFence fence;
static VkQueryPool qp;
static VkDescriptorSetLayout dsl;
static VkPipelineLayout pl;
static VkDescriptorPool dpool;
static int g_reps = 30, g_warm = 5, g_poll = 0, g_want_dgc = 0, g_async = 0, g_qfam_arg = -1;
static const char *g_shdir = "shaders";
static const char *g_prefix = "gap";
static double g_t0_us;
static PFN_vkCmdWriteTimestamp2 pWriteTs2;

// ---------------------------------------------------------------- stats / json
typedef struct { double med, min, max, p25, p75, mean; } St;
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static St stats(const double *a, int n) {
    double *t = malloc(sizeof(double) * n); memcpy(t, a, sizeof(double) * n); qsort(t, n, sizeof(double), cmpd);
    St s; s.min = t[0]; s.max = t[n - 1]; s.med = (n & 1) ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
    s.p25 = t[(n - 1) / 4]; s.p75 = t[(3 * (n - 1)) / 4]; double m = 0; for (int i = 0; i < n; i++) m += t[i]; s.mean = m / n; free(t); return s;
}
static void jst(const char *k, St s) { printf("\"%s\":{\"med\":%.3f,\"min\":%.3f,\"p25\":%.3f,\"p75\":%.3f,\"max\":%.3f,\"mean\":%.3f},", k, s.med, s.min, s.p25, s.p75, s.max, s.mean); }
static void jraw(const char *k, const double *a, int n) { printf("\"%s\":[", k); for (int i = 0; i < n; i++) printf("%s%.2f", i ? "," : "", a[i]); printf("],"); }

// ---------------------------------------------------------------- vulkan helpers
typedef struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; void *map; VkDeviceAddress addr; } Buf;

static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want && !(memprops.memoryTypes[i].propertyFlags & avoid)) return i;
    return UINT32_MAX;
}
// host=0: device-local VRAM (not host visible); host=1: host-visible coherent system memory, mapped.
static Buf mkbuf(VkDeviceSize size, int host) {
    Buf b = { 0 }; b.size = size;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                 VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT };
    CK(vkCreateBuffer(dev, &bi, NULL, &b.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.b, &mr);
    uint32_t mt;
    if (host) {
        mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX) mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    } else {
        mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        if (mt == UINT32_MAX) mt = find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    }
    if (mt == UINT32_MAX) { fprintf(stderr, "no memory type\n"); exit(2); }
    VkMemoryAllocateFlagsInfo fi = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .pNext = &fi, .allocationSize = mr.size, .memoryTypeIndex = mt };
    CK(vkAllocateMemory(dev, &ai, NULL, &b.m));
    CK(vkBindBufferMemory(dev, b.b, b.m, 0));
    if (host) CK(vkMapMemory(dev, b.m, 0, VK_WHOLE_SIZE, 0, &b.map));
    VkBufferDeviceAddressInfo da = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = b.b };
    b.addr = vkGetBufferDeviceAddress(dev, &da);
    return b;
}
static void freebuf(Buf *b) { if (b->map) vkUnmapMemory(dev, b->m); vkDestroyBuffer(dev, b->b, NULL); vkFreeMemory(dev, b->m, NULL); memset(b, 0, sizeof *b); }

typedef struct { VkBuffer b; VkDeviceSize off, range; } BR;
static VkDescriptorSet mkset(const BR r[4]) {
    VkDescriptorSetAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dpool, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet s; CK(vkAllocateDescriptorSets(dev, &ai, &s));
    VkDescriptorBufferInfo bi[4]; VkWriteDescriptorSet w[4];
    for (int i = 0; i < 4; i++) {
        bi[i] = (VkDescriptorBufferInfo){ r[i].b, r[i].off, r[i].range };
        w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = i, .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i] };
    }
    vkUpdateDescriptorSets(dev, 4, w, 0, NULL);
    return s;
}

static const void *g_pipe_pnext;
static VkPipeline mkpipe(const char *spv, int nspec, const uint32_t *spec) {
    char path[512]; snprintf(path, sizeof path, "%s/%s.spv", g_shdir, spv);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) exit(2); fclose(f);
    VkShaderModuleCreateInfo mi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &mi, NULL, &sm));
    VkSpecializationMapEntry me[8]; for (int i = 0; i < nspec; i++) me[i] = (VkSpecializationMapEntry){ i, 4u * i, 4 };
    VkSpecializationInfo si = { .mapEntryCount = nspec, .pMapEntries = me, .dataSize = 4u * nspec, .pData = spec };
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .pNext = g_pipe_pnext, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main",
                   .pSpecializationInfo = nspec ? &si : NULL } };
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    vkDestroyShaderModule(dev, sm, NULL); free(code);
    return p;
}

static VkCommandBuffer newcb(void) {
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb)); return cb;
}
static void cb_begin(VkCommandBuffer cb) { VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bi)); }

static void barrier(VkCommandBuffer cb, VkPipelineStageFlags2 ss, VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa, .dstStageMask = ds, .dstAccessMask = da };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
#define CS VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
#define SW VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT
#define SRW (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT)
static void bar_cc(VkCommandBuffer cb) { barrier(cb, CS, SW, CS, SRW); }
static void bar_cc_ind(VkCommandBuffer cb) { barrier(cb, CS, SW, CS | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, SRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT); }
static void bar_all(VkCommandBuffer cb) {
    barrier(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}
static void bar_x2c(VkCommandBuffer cb) { barrier(cb, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, CS | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, SRW | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT); }
static void bar_c2x(VkCommandBuffer cb) { barrier(cb, CS, SW, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT); }
static void ts_write(VkCommandBuffer cb, uint32_t idx) { pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, idx); }

static void submit_cb(VkCommandBuffer cb, VkFence f) {
    VkCommandBufferSubmitInfo ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
    VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci };
    CK(vkQueueSubmit2(q, 1, &si, f));
}
static void wait_fence(void) {
    if (g_poll) { VkResult r; while ((r = vkGetFenceStatus(dev, fence)) == VK_NOT_READY) { } CK(r); }
    else CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 30ull * 1000000000ull));
    CK(vkResetFences(dev, 1, &fence));
}
static double gpu_us(void) {
    uint64_t t[2]; CK(vkGetQueryPoolResults(dev, qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    return (double)((t[1] - t[0]) & ts_mask) * ts_period_ns / 1000.0;
}

// ---------------------------------------------------------------- device setup
static void setup(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "rue-gap", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 0; CK(vkEnumeratePhysicalDevices(inst, &n, NULL));
    VkPhysicalDevice pds[16]; if (n > 16) n = 16; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
    pd = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        fprintf(stderr, "device %u: %s vendor=0x%x id=0x%x\n", i, p.deviceName, p.vendorID, p.deviceID);
        if (p.vendorID == 0x1002 && p.deviceID == 0x744c) pd = pds[i];
    }
    if (!pd) { fprintf(stderr, "no device with PCI id 0x744c\n"); exit(3); }
    VkPhysicalDeviceDriverProperties drv = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &drv };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    ts_period_ns = p2.properties.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties qf[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++) {
        int comp = !!(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT), gfx = !!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT);
        if (!comp) continue;
        if (g_qfam_arg >= 0) { if ((int)i == g_qfam_arg) qfam = i; }
        else if (g_async ? !gfx : 1) { if (qfam == UINT32_MAX) qfam = i; }
    }
    if (qfam == UINT32_MAX) { fprintf(stderr, "no matching compute queue family\n"); exit(3); }
    uint32_t bits = qf[qfam].timestampValidBits;
    ts_mask = bits >= 64 ? ~0ull : ((1ull << bits) - 1);
    fprintf(stderr, "using %s | driver %s '%s' | queue family %u flags 0x%x tsbits %u period %.3f ns\n", p2.properties.deviceName, drv.driverName, drv.driverInfo, qfam,
            qf[qfam].queueFlags, bits, ts_period_ns);
    printf("{\"mode\":\"setup\",\"device\":\"%s\",\"deviceID\":\"0x%x\",\"driverName\":\"%s\",\"driverInfo\":\"%s\",\"api\":\"%u.%u.%u\",\"queueFamily\":%u,\"queueFlags\":%u,\"timestampValidBits\":%u,\"timestampPeriodNs\":%.3f,\"maxPushConstants\":%u}\n",
           p2.properties.deviceName, p2.properties.deviceID, drv.driverName, drv.driverInfo, VK_VERSION_MAJOR(p2.properties.apiVersion), VK_VERSION_MINOR(p2.properties.apiVersion),
           VK_VERSION_PATCH(p2.properties.apiVersion), qfam, qf[qfam].queueFlags, bits, ts_period_ns, p2.properties.limits.maxPushConstantsSize);
    if (bits == 0) { fprintf(stderr, "timestamps unsupported on this queue family\n"); exit(3); }

    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .bufferDeviceAddress = VK_TRUE };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &f12, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceMaintenance5FeaturesKHR fm5 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR, .pNext = &f13, .maintenance5 = VK_TRUE };
    VkPhysicalDeviceDeviceGeneratedCommandsFeaturesEXT fdgc = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_EXT, .pNext = &fm5, .deviceGeneratedCommands = VK_TRUE, .dynamicGeneratedPipelineLayout = VK_FALSE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = g_want_dgc ? (void *)&fdgc : (void *)&f13 };
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qfam, .queueCount = 1, .pQueuePriorities = &prio };
    const char *exts[] = { "VK_EXT_device_generated_commands", "VK_KHR_maintenance5" };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
                               .enabledExtensionCount = g_want_dgc ? 2 : 0, .ppEnabledExtensionNames = exts };
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, qfam, 0, &q);
    pWriteTs2 = (PFN_vkCmdWriteTimestamp2)vkGetDeviceProcAddr(dev, "vkCmdWriteTimestamp2");

    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qfam, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    CK(vkCreateCommandPool(dev, &pci, NULL, &cpool));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; CK(vkCreateFence(dev, &fci, NULL, &fence));
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 2 };
    CK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
    VkDescriptorSetLayoutBinding lb[4];
    for (int i = 0; i < 4; i++) lb[i] = (VkDescriptorSetLayoutBinding){ i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
    VkDescriptorSetLayoutCreateInfo li = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 4, .pBindings = lb };
    CK(vkCreateDescriptorSetLayout(dev, &li, NULL, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * 1024 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1024, .poolSizeCount = 1, .pPoolSizes = &ps };
    CK(vkCreateDescriptorPool(dev, &dpi, NULL, &dpool));
    g_t0_us = now_us();
}

// ---------------------------------------------------------------- shared tiny buffers / pipelines for chains
typedef enum { V_NOBAR, V_BAR, V_BARALL, V_PIPE2, V_PIPE8, V_PIPE26, V_PC16, V_PC128, V_IND, V_INDGPU, V_DSET, V_BDA, V_COMBO, V_PCPIPE_NB, V_EMPTY_BAR, V_EMPTY_NB, V_EXECBAR, V_NVAR } Var;
static const char *var_name[V_NVAR] = { "nobar", "bar", "barall", "pipe2_bar", "pipe8_bar", "pipe26_bar", "pc16_bar", "pc128_bar", "ind_bar", "indgpu_bar", "dset26_bar", "bda_bar", "combo_bar", "pcpipe26_nobar", "empty_bar", "empty_nobar", "execbar_only" };

static Buf bA, bB, bArgs, bRB;
static VkPipeline pInc[26], pPc[26], pBda, pInd, pEmpty;
static VkDescriptorSet setSame, setPP[26];
static int chain_ready = 0;

static void chain_init(void) {
    if (chain_ready) return; chain_ready = 1;
    bA = mkbuf(4096, 0); bB = mkbuf(4096, 0); bArgs = mkbuf(1024 * 16, 0); bRB = mkbuf(1 << 16, 1);
    // indirect args: 1024 entries of {1,1,1} at stride 16, uploaded with a one-off staging copy
    Buf st = mkbuf(1024 * 16, 1); uint32_t *a = st.map; for (int i = 0; i < 1024; i++) { a[4 * i] = 1; a[4 * i + 1] = 1; a[4 * i + 2] = 1; a[4 * i + 3] = 0; }
    VkCommandBuffer cb = newcb(); cb_begin(cb); VkBufferCopy bc = { 0, 0, 1024 * 16 }; vkCmdCopyBuffer(cb, st.b, bArgs.b, 1, &bc); CK(vkEndCommandBuffer(cb));
    submit_cb(cb, fence); wait_fence(); vkFreeCommandBuffers(dev, cpool, 1, &cb); freebuf(&st);
    for (uint32_t p = 0; p < 26; p++) { uint32_t add = p + 1; pInc[p] = mkpipe("inc", 1, &add); uint32_t bias = p; pPc[p] = mkpipe("inc_pc", 1, &bias); }
    pBda = mkpipe("inc_bda", 0, NULL); pInd = mkpipe("inc_ind", 0, NULL); pEmpty = mkpipe("empty", 0, NULL);
    BR same[4] = { { bA.b, 0, 4096 }, { bA.b, 0, 4096 }, { bArgs.b, 0, 1024 * 16 }, { bB.b, 0, 4096 } };
    setSame = mkset(same);
    for (int s = 0; s < 26; s++) {
        Buf *in = (s & 1) ? &bB : &bA, *out = (s & 1) ? &bA : &bB;
        BR r[4] = { { in->b, 0, 4096 }, { out->b, 0, 4096 }, { bArgs.b, 0, 1024 * 16 }, { bB.b, 0, 4096 } };
        setPP[s] = mkset(r);
    }
}

static uint32_t add_of(Var v, uint32_t i) {
    switch (v) {
    case V_EMPTY_BAR: case V_EMPTY_NB: return 0;
    case V_PIPE2: return i % 2 + 1; case V_PIPE8: return i % 8 + 1; case V_PIPE26: return i % 26 + 1;
    case V_PC16: case V_PC128: return 1 + i % 3;
    case V_COMBO: case V_PCPIPE_NB: return 1 + i % 3 + i % 26;
    default: return 1;
    }
}
static int is_pingpong(Var v) { return v == V_DSET || v == V_BDA || v == V_COMBO; }

static int g_marker;   // flagwait: write a "chain started" marker into host memory right after the first timestamp
static VkCommandBuffer record_chain(Var v, uint32_t N) {
    VkCommandBuffer cb = newcb(); cb_begin(cb);
    vkCmdResetQueryPool(cb, qp, 0, 2);
    vkCmdFillBuffer(cb, bA.b, 0, 16, 0); vkCmdFillBuffer(cb, bB.b, 0, 16, 0);
    bar_x2c(cb);
    ts_write(cb, 0);
    if (g_marker) vkCmdFillBuffer(cb, bRB.b, 64, 4, 1);
    int dobar = (v != V_NOBAR && v != V_PCPIPE_NB && v != V_EMPTY_NB);
    switch (v) {
    case V_EMPTY_BAR: case V_EMPTY_NB:
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pEmpty); break;
    case V_NOBAR: case V_BAR: case V_BARALL: case V_EXECBAR:
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[0]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL); break;
    case V_PC16: case V_PC128:
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPc[0]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL); break;
    case V_IND:
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[0]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL); break;
    case V_INDGPU:
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInd);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL); break;
    case V_DSET: vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[0]); break;
    case V_BDA: vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pBda); break;
    default: break;
    }
    for (uint32_t i = 0; i < N; i++) {
        switch (v) {
        case V_PIPE2: case V_PIPE8: case V_PIPE26: {
            uint32_t m = v == V_PIPE2 ? 2 : v == V_PIPE8 ? 8 : 26;
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[i % m]);
            if (i == 0) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL);
            vkCmdDispatch(cb, 1, 1, 1); break; }
        case V_PC16: case V_PC128: {
            uint32_t pc[32] = { 0 }; pc[0] = add_of(v, i);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, v == V_PC16 ? 16 : 128, pc);
            vkCmdDispatch(cb, 1, 1, 1); break; }
        case V_IND: vkCmdDispatchIndirect(cb, bArgs.b, (VkDeviceSize)(i % 1024) * 16); break;
        case V_INDGPU: vkCmdDispatchIndirect(cb, bArgs.b, 0); break;
        case V_DSET:
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setPP[i % 26], 0, NULL);
            vkCmdDispatch(cb, 1, 1, 1); break;
        case V_BDA: {
            VkDeviceAddress pc[2] = { (i & 1) ? bB.addr : bA.addr, (i & 1) ? bA.addr : bB.addr };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, 1, 1, 1); break; }
        case V_PCPIPE_NB: {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPc[i % 26]);
            if (i == 0) vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL);
            uint32_t pc[4] = { 1 + i % 3, 0, 0, 0 };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, 1, 1, 1); break; }
        case V_COMBO: {
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPc[i % 26]);
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setPP[i % 26], 0, NULL);
            uint32_t pc[4] = { 1 + i % 3, 0, 0, 0 };
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, 1, 1, 1); break; }
        default: vkCmdDispatch(cb, 1, 1, 1); break;
        }
        if (dobar && i + 1 < N) { if (v == V_BARALL) bar_all(cb); else if (v == V_EXECBAR) barrier(cb, CS, 0, CS, 0); else if (v == V_INDGPU) bar_cc_ind(cb); else bar_cc(cb); }
    }
    ts_write(cb, 1);
    if (g_marker) vkCmdFillBuffer(cb, bRB.b, 68, 4, 1);
    bar_c2x(cb);
    VkBufferCopy bc = { 0, 0, 4 };
    vkCmdCopyBuffer(cb, (is_pingpong(v) && (N & 1)) ? bB.b : bA.b, bRB.b, 1, &bc);
    CK(vkEndCommandBuffer(cb));
    return cb;
}

typedef struct { double sub, tot, gpu; uint32_t val; } Rep;
static Rep run_cb(VkCommandBuffer cb) {
    Rep r; double t0 = now_us(); submit_cb(cb, fence); double t1 = now_us(); wait_fence(); double t2 = now_us();
    r.sub = t1 - t0; r.tot = t2 - t0; r.gpu = gpu_us(); r.val = *(volatile uint32_t *)bRB.map; return r;
}

static char g_extra[512];   // optional json members (ending in a comma) put in front of the next emit_reps object
static void emit_reps(const char *mode, const char *name, uint32_t N, uint32_t K, int fence_each, const Rep *r, int n, uint64_t expect, int check) {
    double *s = malloc(8 * n), *t = malloc(8 * n), *g = malloc(8 * n); int ok = 0; uint32_t vmin = UINT32_MAX, vmax = 0;
    for (int i = 0; i < n; i++) { s[i] = r[i].sub; t[i] = r[i].tot; g[i] = r[i].gpu; ok += (check && r[i].val == (uint32_t)expect); if (r[i].val < vmin) vmin = r[i].val; if (r[i].val > vmax) vmax = r[i].val; }
    printf("{%s\"mode\":\"%s\",\"name\":\"%s\",\"N\":%u,\"K\":%u,\"fence_each\":%d,\"reps\":%d,\"wait\":\"%s\",\"qfam\":%u,", g_extra, mode, name, N, K, fence_each, n, g_poll ? "poll" : "block", qfam); g_extra[0] = 0;
    jst("gpu_us", stats(g, n)); jst("submit_call_us", stats(s, n)); jst("host_total_us", stats(t, n));
    printf("\"expect\":%llu,\"ok_reps\":%d,\"val_min\":%u,\"val_max\":%u,", (unsigned long long)expect, ok, vmin, vmax);
    jraw("raw_gpu", g, n); jraw("raw_host", t, n);
    printf("\"end\":1}\n"); fflush(stdout); free(s); free(t); free(g);
}

static void measure_chain(Var v, uint32_t N, const char *mode) {
    uint64_t expect = 0; for (uint32_t i = 0; i < N; i++) expect += add_of(v, i);
    double t0 = now_us(); VkCommandBuffer cb = record_chain(v, N); double rec = now_us() - t0;
    for (int i = 0; i < g_warm; i++) run_cb(cb);
    Rep *r = malloc(sizeof(Rep) * g_reps); for (int i = 0; i < g_reps; i++) r[i] = run_cb(cb);
    { double *g_ = malloc(8 * g_reps), *h_ = malloc(8 * g_reps); for (int i = 0; i < g_reps; i++) { g_[i] = r[i].gpu; h_[i] = r[i].tot; }
      fprintf(stderr, "%-12s N=%-5u gpu_med=%9.1f us host_med=%9.1f us  record=%.0f us\n", var_name[v], N, stats(g_, g_reps).med, stats(h_, g_reps).med, rec); free(g_); free(h_); }
    printf("{\"mode\":\"%s_record\",\"name\":\"%s\",\"N\":%u,\"record_us\":%.1f}\n", mode, var_name[v], N, rec);
    emit_reps(mode, var_name[v], N, 1, 0, r, g_reps, expect, 1);
    free(r); vkFreeCommandBuffers(dev, cpool, 1, &cb);
}

// ---------------------------------------------------------------- mode: chain
static void mode_chain(int argc, char **argv) {
    chain_init();
    uint32_t Ns[] = { 1, 100, 1000, 3000 };
    for (int v = 0; v < V_NVAR; v++) {
        if (argc > 0) { int hit = 0; for (int a = 0; a < argc; a++) if (!strcmp(argv[a], var_name[v])) hit = 1; if (!hit) continue; }
        for (int k = 0; k < 4; k++) measure_chain((Var)v, Ns[k], "chain");
    }
}

// ---------------------------------------------------------------- mode: submits (part 2)
static VkCommandBuffer rec_split(int is_first, int is_last, uint32_t n) {
    VkCommandBuffer cb = newcb(); cb_begin(cb);
    if (is_first) {
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdFillBuffer(cb, bA.b, 0, 16, 0); vkCmdFillBuffer(cb, bB.b, 0, 16, 0); bar_x2c(cb); ts_write(cb, 0);
    } else bar_cc(cb);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pInc[0]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setSame, 0, NULL);
    for (uint32_t i = 0; i < n; i++) { vkCmdDispatch(cb, 1, 1, 1); if (i + 1 < n) bar_cc(cb); }
    if (is_last) { ts_write(cb, 1); bar_c2x(cb); VkBufferCopy bc = { 0, 0, 4 }; vkCmdCopyBuffer(cb, bA.b, bRB.b, 1, &bc); }
    CK(vkEndCommandBuffer(cb));
    return cb;
}
static void mode_submits(void) {
    chain_init();
    uint32_t Ns[] = { 1, 100, 1000, 3000 };
    for (int a = 0; a < 4; a++) {
        uint32_t N = Ns[a]; uint32_t Ks[] = { N, 100, 10 };
        for (int b = 0; b < 3; b++) {
            uint32_t K = Ks[b]; if (K > N || N % K) continue;
            if (b > 0 && K == N) continue;
            if (b == 2 && K == Ks[1]) continue;
            uint32_t per = N / K;
            VkCommandBuffer cbs[3] = { 0 }; int ncb;
            if (K == 1) { cbs[0] = rec_split(1, 1, N); ncb = 1; }
            else { cbs[0] = rec_split(1, 0, per); cbs[1] = rec_split(0, 0, per); cbs[2] = rec_split(0, 1, per); ncb = 3; }
            for (int fe = 0; fe < (K > 1 ? 2 : 1); fe++) {
                int reps = (K >= 1000) ? 12 : g_reps; Rep *r = malloc(sizeof(Rep) * reps);
                for (int it = -2; it < reps; it++) {
                    double t0 = now_us(); double sub = 0;
                    for (uint32_t s = 0; s < K; s++) {
                        VkCommandBuffer cb = (K == 1) ? cbs[0] : (s == 0 ? cbs[0] : (s == K - 1 ? cbs[2] : cbs[1]));
                        double a0 = now_us();
                        submit_cb(cb, (fe || s == K - 1) ? fence : VK_NULL_HANDLE);
                        sub += now_us() - a0;
                        if (fe && s != K - 1) wait_fence();
                    }
                    wait_fence(); double t2 = now_us();
                    if (it >= 0) { r[it].sub = sub; r[it].tot = t2 - t0; r[it].gpu = fe ? -1.0 : gpu_us(); r[it].val = *(volatile uint32_t *)bRB.map; }
                }
                char nm[64]; snprintf(nm, sizeof nm, "split_K%u%s", K, fe ? "_fence_each" : "");
                fprintf(stderr, "submits N=%u K=%u fence_each=%d done\n", N, K, fe);
                emit_reps("submits", nm, N, K, fe, r, reps, N, 1); free(r);
            }
            for (int i = 0; i < ncb; i++) if (cbs[i]) vkFreeCommandBuffers(dev, cpool, 1, &cbs[i]);
        }
    }
}

// ---------------------------------------------------------------- mode: real (part 3)
static uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
static int8_t w_at(uint32_t s, uint32_t o, uint32_t j) { return (int8_t)(hash32(s * 0x9E3779B1u + o * 2048u + j) & 255); }
static float x0_at(uint32_t i) { return (float)(hash32(i + 12345u) & 1023) / 512.0f - 1.0f; }
static float wn_at(uint32_t j) { return 1.0f + 0.001f * (float)(j % 7); }

static void cpu_ref(int iters, float *xn) {
    double x[4][2048], y[4][256] = { { 0 } };
    for (int r = 0; r < 4; r++) for (int j = 0; j < 2048; j++) x[r][j] = x0_at(r * 2048 + j);
    for (int it = 0; it < iters; it++) {
        for (int r = 0; r < 4; r++) {
            double ss = 0; double v[2048];
            for (int j = 0; j < 2048; j++) { v[j] = x[r][j] + y[r][j & 255]; ss += v[j] * v[j]; }
            double rs = 1.0 / sqrt(ss / 2048.0 + 1e-5);
            for (int j = 0; j < 2048; j++) x[r][j] = v[j] * rs * wn_at(j);
        }
        for (int r = 0; r < 4; r++) for (int o = 0; o < 256; o++) { double a = 0; for (int j = 0; j < 2048; j++) a += (double)w_at(0, o, j) * x[r][j]; y[r][o] = a * 3.0e-4; }
    }
    for (int r = 0; r < 4; r++) for (int j = 0; j < 2048; j++) xn[r * 2048 + j] = (float)x[r][j];
}

static void mode_real(void) {
    chain_init();
    VkPipeline pRms = mkpipe("rms", 0, NULL), pMv = mkpipe("matvec", 0, NULL);
    uint32_t slices_list[] = { 1, 26, 256 }; int iters = 1000;
    Buf bXN = mkbuf(4 * 2048 * 4, 0), bY = mkbuf(4 * 256 * 4, 0), bWN = mkbuf(2048 * 4, 0), bInit = mkbuf(4 * 2048 * 4 + 2048 * 4, 1), bOut = mkbuf(4 * 2048 * 4, 1);
    float *ini = bInit.map; for (int i = 0; i < 8192; i++) ini[i] = x0_at(i); for (int j = 0; j < 2048; j++) ini[8192 + j] = wn_at(j);
    { VkCommandBuffer cb = newcb(); cb_begin(cb); VkBufferCopy c1 = { 0, 0, 4 * 2048 * 4 }, c2 = { 4 * 2048 * 4, 0, 2048 * 4 };
      vkCmdCopyBuffer(cb, bInit.b, bXN.b, 1, &c1); vkCmdCopyBuffer(cb, bInit.b, bWN.b, 1, &c2); CK(vkEndCommandBuffer(cb)); submit_cb(cb, fence); wait_fence(); vkFreeCommandBuffers(dev, cpool, 1, &cb); }
    BR rr[4] = { { bXN.b, 0, VK_WHOLE_SIZE }, { bY.b, 0, VK_WHOLE_SIZE }, { bWN.b, 0, VK_WHOLE_SIZE }, { bY.b, 0, VK_WHOLE_SIZE } };
    VkDescriptorSet setRms = mkset(rr);
    const VkDeviceSize SL = 256 * 2048;
    for (int si = 0; si < 3; si++) {
        uint32_t ns = slices_list[si];
        Buf bW = mkbuf(SL * ns, 0); Buf st = mkbuf(SL * ns, 1);
        for (uint32_t s = 0; s < ns; s++) { int8_t *p = (int8_t *)st.map + s * SL; for (uint32_t o = 0; o < 256; o++) for (uint32_t j = 0; j < 2048; j++) p[o * 2048 + j] = w_at(s, o, j); }
        { VkCommandBuffer cb = newcb(); cb_begin(cb); VkBufferCopy c = { 0, 0, SL * ns }; vkCmdCopyBuffer(cb, st.b, bW.b, 1, &c); CK(vkEndCommandBuffer(cb)); submit_cb(cb, fence); wait_fence(); vkFreeCommandBuffers(dev, cpool, 1, &cb); }
        freebuf(&st);
        VkDescriptorSet *setMv = malloc(sizeof(VkDescriptorSet) * ns);
        for (uint32_t s = 0; s < ns; s++) { BR r[4] = { { bW.b, s * SL, SL }, { bXN.b, 0, VK_WHOLE_SIZE }, { bY.b, 0, VK_WHOLE_SIZE }, { bY.b, 0, VK_WHOLE_SIZE } }; setMv[s] = mkset(r); }
        int parts[3] = { 3, 1, 2 }; const char *pn[3] = { "rms+matvec", "rms_only", "matvec_only" };
        for (int pi = 0; pi < (si == 0 ? 3 : 1); pi++) {
            for (int run = 0; run < 2; run++) {
                int it_n = run == 0 ? iters : 10;   // run 1: 10 iterations for the CPU cross-check (nslices=1 only)
                if (run == 1 && (si != 0 || pi != 0)) continue;
                VkCommandBuffer cb = newcb(); cb_begin(cb);
                vkCmdResetQueryPool(cb, qp, 0, 2);
                VkBufferCopy c1 = { 0, 0, 4 * 2048 * 4 }; vkCmdCopyBuffer(cb, bInit.b, bXN.b, 1, &c1); vkCmdFillBuffer(cb, bY.b, 0, VK_WHOLE_SIZE, 0);
                bar_x2c(cb); ts_write(cb, 0);
                for (int it = 0; it < it_n; it++) {
                    if (parts[pi] & 1) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pRms); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setRms, 0, NULL); vkCmdDispatch(cb, 4, 1, 1); bar_cc(cb); }
                    if (parts[pi] & 2) { vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pMv); vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &setMv[it % ns], 0, NULL); vkCmdDispatch(cb, 256, 1, 1); bar_cc(cb); }
                }
                ts_write(cb, 1); bar_c2x(cb); VkBufferCopy c2 = { 0, 0, 4 * 2048 * 4 }; vkCmdCopyBuffer(cb, bXN.b, bOut.b, 1, &c2); CK(vkEndCommandBuffer(cb));
                int reps = g_reps; Rep *r = malloc(sizeof(Rep) * reps); float first[8192]; int identical = 1;
                for (int i = -g_warm; i < reps; i++) {
                    Rep x; double t0 = now_us(); submit_cb(cb, fence); double t1 = now_us(); wait_fence(); double t2 = now_us(); x.sub = t1 - t0; x.tot = t2 - t0; x.gpu = gpu_us(); x.val = 0;
                    if (i == -g_warm) memcpy(first, bOut.map, sizeof first);
                    else if (memcmp(first, bOut.map, sizeof first)) identical = 0;
                    if (i >= 0) r[i] = x;
                }
                double sum = 0; int nan = 0; float *o = bOut.map; for (int i = 0; i < 8192; i++) { if (!isfinite(o[i])) nan++; sum += o[i]; }
                double maxerr = -1; if (run == 1) { float ref[8192]; cpu_ref(10, ref); maxerr = 0; for (int i = 0; i < 8192; i++) { double e = fabs(ref[i] - o[i]); if (e > maxerr) maxerr = e; } }
                int ndisp = ((parts[pi] & 1) ? 1 : 0) + ((parts[pi] & 2) ? 1 : 0);
                char nm[96]; snprintf(nm, sizeof nm, "%s_slices%u_iters%d", pn[pi], ns, it_n);
                double *g = malloc(8 * reps); for (int i = 0; i < reps; i++) g[i] = r[i].gpu / (it_n * ndisp);
                fprintf(stderr, "real %-34s gpu_med/dispatch=%.3f us\n", nm, stats(g, reps).med);
                { char *e = g_extra; int l = snprintf(e, sizeof g_extra, "\"iters\":%d,\"dispatches\":%d,\"slices\":%u,\"identical_across_reps\":%d,\"nonfinite\":%d,\"checksum\":%.6f,\"cpu_maxabs_err\":%.3g,", it_n, it_n * ndisp, ns, identical, nan, sum, maxerr);
                  St gs_ = stats(g, reps); snprintf(e + l, sizeof g_extra - l, "\"gpu_per_dispatch_us\":{\"med\":%.4f,\"min\":%.4f,\"p25\":%.4f,\"p75\":%.4f,\"max\":%.4f},", gs_.med, gs_.min, gs_.p25, gs_.p75, gs_.max); free(g); }
                emit_reps("real", nm, it_n * ndisp, 1, 0, r, reps, 0, 0);
                free(r); vkFreeCommandBuffers(dev, cpool, 1, &cb);
            }
        }
        if (si == 0) { measure_chain(V_BAR, 2000, "real_ref"); measure_chain(V_BAR, 200, "real_ref"); }
        vkDeviceWaitIdle(dev); freebuf(&bW); free(setMv);
    }
}

// ---------------------------------------------------------------- mode: clocks (part 4)
typedef struct { int fd[7]; pthread_t th; volatile int run; double period_ms; FILE *f; } Sampler;
static int rd(int fd, char *buf, int n) { if (fd < 0) { buf[0] = 0; return 0; } int r = pread(fd, buf, n - 1, 0); if (r < 0) r = 0; buf[r] = 0; return r; }
static long active_mhz(const char *s) {
    const char *p = s;
    while (*p) { const char *e = strchr(p, '\n'); size_t l = e ? (size_t)(e - p) : strlen(p);
        if (memchr(p, '*', l)) { const char *c = memchr(p, ':', l); if (c) return strtol(c + 1, NULL, 10); }
        if (!e) break; p = e + 1; }
    return -1;
}
static void *sampler_thread(void *arg) {
    Sampler *sp = arg; char b[1024];
    while (sp->run) {
        double t = (now_us() - g_t0_us) / 1000.0; long v[7];
        rd(sp->fd[0], b, sizeof b); v[0] = active_mhz(b);
        rd(sp->fd[1], b, sizeof b); v[1] = active_mhz(b);
        for (int i = 2; i < 7; i++) { rd(sp->fd[i], b, sizeof b); v[i] = b[0] ? strtol(b, NULL, 10) : -1; }
        double t2 = (now_us() - g_t0_us) / 1000.0;
        fprintf(sp->f, "%.1f,%.2f,%ld,%ld,%ld,%ld,%ld,%ld\n", t, t2 - t, v[0], v[1], v[2], v[3], v[4], v[5]);
        usleep((useconds_t)(sp->period_ms * 1000));
    }
    return NULL;
}
static void sampler_start(Sampler *sp, const char *path, double period_ms) {
    const char *base = getenv("GAP_DRM") ? getenv("GAP_DRM") : "/sys/class/drm/card0/device"; char p[512];
    const char *names[] = { "pp_dpm_sclk", "pp_dpm_mclk", "gpu_busy_percent", "mem_info_vram_used" };
    for (int i = 0; i < 4; i++) { snprintf(p, sizeof p, "%s/%s", base, names[i]); sp->fd[i] = open(p, O_RDONLY); }
    sp->fd[4] = sp->fd[5] = sp->fd[6] = -1;
    snprintf(p, sizeof p, "%s/hwmon", base); DIR *d = opendir(p);
    if (d) { struct dirent *e; while ((e = readdir(d))) if (!strncmp(e->d_name, "hwmon", 5)) {
        snprintf(p, sizeof p, "%s/hwmon/%s/power1_average", base, e->d_name); sp->fd[4] = open(p, O_RDONLY);
        if (sp->fd[4] < 0) { snprintf(p, sizeof p, "%s/hwmon/%s/power1_input", base, e->d_name); sp->fd[4] = open(p, O_RDONLY); }
        snprintf(p, sizeof p, "%s/hwmon/%s/temp2_input", base, e->d_name); sp->fd[5] = open(p, O_RDONLY); break; }
        closedir(d); }
    sp->f = fopen(path, "w"); if (!sp->f) { fprintf(stderr, "cannot open %s: %s\n", path, strerror(errno)); exit(2); }
    fprintf(sp->f, "t_ms,read_ms,sclk_mhz,mclk_mhz,busy_pct,vram_used,power_uw,temp2_mc\n");
    sp->period_ms = period_ms; sp->run = 1; pthread_create(&sp->th, NULL, sampler_thread, sp);
}
static void sampler_stop(Sampler *sp) { sp->run = 0; pthread_join(sp->th, NULL); fclose(sp->f); }

typedef struct { double t_ms, tot, gpu; } LoopRec;

static void mode_clocks(int argc, char **argv) {
    const char *scen = argc > 0 ? argv[0] : "idle"; double dur = 8, pre = 8, heat = 10, gap_ms = 0; uint32_t N = 1000;
    for (int i = 1; i + 1 < argc; i += 2) { if (!strcmp(argv[i], "--dur")) dur = atof(argv[i + 1]); else if (!strcmp(argv[i], "--pre")) pre = atof(argv[i + 1]);
        else if (!strcmp(argv[i], "--heat")) heat = atof(argv[i + 1]); else if (!strcmp(argv[i], "--gap-ms")) gap_ms = atof(argv[i + 1]); else if (!strcmp(argv[i], "--n")) N = atoi(argv[i + 1]); }
    chain_init();
    VkCommandBuffer cb = record_chain(V_BAR, N);
    Sampler sp; char path[600]; snprintf(path, sizeof path, "%s.samples.csv", g_prefix); sampler_start(&sp, path, 20);
    int warm = !strcmp(scen, "warm");
    double heat_gbps = 0;
    if (warm) {
        // heavy streaming kernel for `heat` seconds: 1 GiB -> 1 GiB copy-with-add, 16384 workgroups per dispatch, 30 dispatches per submit
        Buf s = mkbuf(1ull << 30, 0), d = mkbuf(1ull << 30, 0); uint32_t none = 0; (void)none;
        VkPipeline ps = mkpipe("stream", 0, NULL);
        BR r[4] = { { s.b, 0, VK_WHOLE_SIZE }, { d.b, 0, VK_WHOLE_SIZE }, { s.b, 0, VK_WHOLE_SIZE }, { d.b, 0, VK_WHOLE_SIZE } }; VkDescriptorSet set = mkset(r);
        VkCommandBuffer hc = newcb(); cb_begin(hc); vkCmdFillBuffer(hc, s.b, 0, VK_WHOLE_SIZE, 1); bar_x2c(hc);
        vkCmdBindPipeline(hc, VK_PIPELINE_BIND_POINT_COMPUTE, ps); vkCmdBindDescriptorSets(hc, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
        for (int i = 0; i < 30; i++) vkCmdDispatch(hc, 16384, 1, 1);
        CK(vkEndCommandBuffer(hc));
        double t0 = now_us(); int nsub = 0; fprintf(stderr, "heating for %.0f s\n", heat);
        printf("{\"mode\":\"clocks\",\"event\":\"heat_start\",\"t_ms\":%.1f}\n", (t0 - g_t0_us) / 1000);
        while (now_us() - t0 < heat * 1e6) { submit_cb(hc, fence); wait_fence(); nsub++; }
        double t1 = now_us(); heat_gbps = (double)nsub * 30 * 2.0 * (1 << 30) / ((t1 - t0) * 1e-6) / 1e9;
        printf("{\"mode\":\"clocks\",\"event\":\"heat_end\",\"t_ms\":%.1f,\"stream_GBps_read_plus_write\":%.1f,\"submits\":%d}\n", (t1 - g_t0_us) / 1000, heat_gbps, nsub); fflush(stdout);
        // no pause: chain loop starts right away
    } else {
        fprintf(stderr, "idle for %.0f s\n", pre); usleep((useconds_t)(pre * 1e6));
    }
    size_t cap = 400000; LoopRec *lr = malloc(sizeof(LoopRec) * cap); size_t n = 0;
    double tl0 = now_us(); printf("{\"mode\":\"clocks\",\"event\":\"loop_start\",\"t_ms\":%.1f,\"scenario\":\"%s\",\"N\":%u,\"gap_ms\":%.1f}\n", (tl0 - g_t0_us) / 1000, scen, N, gap_ms);
    while (now_us() - tl0 < dur * 1e6 && n < cap) {
        double t0 = now_us(); submit_cb(cb, fence); wait_fence(); double t2 = now_us();
        lr[n].t_ms = (t0 - g_t0_us) / 1000.0; lr[n].tot = t2 - t0; lr[n].gpu = gpu_us(); n++;
        if (gap_ms > 0) usleep((useconds_t)(gap_ms * 1000));
    }
    double tl1 = now_us(); printf("{\"mode\":\"clocks\",\"event\":\"loop_end\",\"t_ms\":%.1f,\"chains\":%zu}\n", (tl1 - g_t0_us) / 1000, n);
    usleep(500000); sampler_stop(&sp);
    snprintf(path, sizeof path, "%s.loop.csv", g_prefix); FILE *f = fopen(path, "w"); fprintf(f, "t_ms,host_total_us,gpu_us\n");
    for (size_t i = 0; i < n; i++) fprintf(f, "%.2f,%.1f,%.1f\n", lr[i].t_ms, lr[i].tot, lr[i].gpu); fclose(f);
    double *g = malloc(8 * n), *h = malloc(8 * n); for (size_t i = 0; i < n; i++) { g[i] = lr[i].gpu; h[i] = lr[i].tot; }
    printf("{\"mode\":\"clocks\",\"event\":\"summary\",\"scenario\":\"%s\",\"N\":%u,\"gap_ms\":%.1f,\"chains\":%zu,", scen, N, gap_ms, n);
    jst("gpu_us", stats(g, n)); jst("host_total_us", stats(h, n));
    size_t k = n < 20 ? n : 20; jst("gpu_us_first20", stats(g, k)); jst("gpu_us_last20", stats(g + n - k, k)); printf("\"end\":1}\n");
}

// ---------------------------------------------------------------- mode: sched (part 5, in-dispatch scheduler probe)
static void mode_sched(void) {
    chain_init();
    uint32_t Ks[] = { 1, 10, 100, 1000 }; VkPipeline pS[4], pC[4];
    for (int i = 0; i < 4; i++) { uint32_t sp[3] = { Ks[i], 20000, 1 }; pS[i] = mkpipe("sched", 3, sp); sp[2] = 0; pC[i] = mkpipe("sched", 3, sp); }
    Buf bCtl = mkbuf(4096 * 2, 0), bDat = mkbuf(4u << 20, 0), bCtlH = mkbuf(4096 * 2, 1), bDatH = mkbuf(1 << 16, 1);
    BR r[4] = { { bCtl.b, 0, VK_WHOLE_SIZE }, { bDat.b, 0, VK_WHOLE_SIZE }, { bCtl.b, 0, VK_WHOLE_SIZE }, { bCtl.b, 0, VK_WHOLE_SIZE } }; VkDescriptorSet set = mkset(r);
    uint32_t Ws[] = { 1, 2, 8, 32, 84, 168, 336, 1024, 2048 };
    for (int wi = 0; wi < ARR(Ws); wi++) for (int ki = 0; ki < 4; ki++) for (int ctrl = 0; ctrl < 2; ctrl++) {
        uint32_t W = Ws[wi], K = Ks[ki];
        if (ctrl && !(K == 100 && (W == 8 || W == 84 || W == 336))) continue;
        if (W >= 2048 && K != 10) continue;
        if (W >= 1024 && K > 100) continue;
        VkCommandBuffer cb = newcb(); cb_begin(cb); vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdFillBuffer(cb, bCtl.b, 0, 4096 * 2, 0); vkCmdFillBuffer(cb, bDat.b, 0, VK_WHOLE_SIZE, 0); bar_x2c(cb);
        ts_write(cb, 0);
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, ctrl ? pC[ki] : pS[ki]);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, NULL);
        vkCmdDispatch(cb, W, 1, 1);
        ts_write(cb, 1); bar_c2x(cb);
        VkBufferCopy c1 = { 0, 0, (K + 2) * 4 }, c2 = { (VkDeviceSize)(K - 1) * W * 4, 0, (VkDeviceSize)W * 4 };
        vkCmdCopyBuffer(cb, bCtl.b, bCtlH.b, 1, &c1); vkCmdCopyBuffer(cb, bDat.b, bDatH.b, 1, &c2);
        CK(vkEndCommandBuffer(cb));
        int reps = (K >= 1000) ? 12 : 20; Rep *rp = malloc(sizeof(Rep) * reps); uint32_t bad_max = 0, fail_max = 0, spin_max = 0, spin_sum_n = 0; int allok = 1;
        for (int i = -3; i < reps; i++) {
            double t0 = now_us(); submit_cb(cb, fence); double t1 = now_us(); wait_fence(); double t2 = now_us();
            Rep x = { t1 - t0, t2 - t0, gpu_us(), 0 };
            uint32_t *c = bCtlH.map, *d = bDatH.map; uint32_t bad = 0; for (uint32_t w = 0; w < W; w++) if (d[w] != ((w + K - 1) % W) + K) bad++;
            if (i >= 0) { rp[i] = x; if (bad) allok = 0; if (bad > bad_max) bad_max = bad; if (c[K] > fail_max) fail_max = c[K]; if (c[K + 1] > spin_max) spin_max = c[K + 1]; spin_sum_n++; }
        }
        char nm[64]; snprintf(nm, sizeof nm, "sched%s_W%u_K%u", ctrl ? "_nowait" : "", W, K);
        double *g = malloc(8 * reps); for (int i = 0; i < reps; i++) g[i] = rp[i].gpu;
        fprintf(stderr, "%-24s gpu_med=%9.1f us per_step=%.3f us bad_max=%u fail_max=%u spin_max=%u\n", nm, stats(g, reps).med, stats(g, reps).med / K, bad_max, fail_max, spin_max); free(g);
        snprintf(g_extra, sizeof g_extra, "\"bad_max\":%u,\"fail_max\":%u,\"spin_iters_max\":%u,\"all_correct\":%d,\"W\":%u,\"nowait_control\":%d,", bad_max, fail_max, spin_max, allok, W, ctrl);
        emit_reps("sched", nm, K, W, 0, rp, reps, 0, 0);
        free(rp); vkFreeCommandBuffers(dev, cpool, 1, &cb);
        if (fail_max) { fprintf(stderr, "spin timeouts seen (expected only when W exceeds co-resident capacity); continuing\n"); }
    }
}

// ---------------------------------------------------------------- mode: dgc (optional, part 5)
#include "dgc.inc"
#include "mixed.inc"

// ---------------------------------------------------------------- spin-up (so chains do not start from the deepest idle state; disable with --spin 0)
static double g_spin_s = 1.0;
static void spin_up(double secs) {
    if (secs <= 0) return;
    VkCommandBuffer cb = record_chain(V_BAR, 1000); double t0 = now_us(); int n = 0;
    while (now_us() - t0 < secs * 1e6) { run_cb(cb); n++; }
    fprintf(stderr, "spin-up: %d chains of 1000 in %.2f s\n", n, (now_us() - t0) / 1e6);
    vkFreeCommandBuffers(dev, cpool, 1, &cb);
}

static void on_segv(int sig) { void *bt[32]; int n = backtrace(bt, 32); fprintf(stderr, "\nFATAL signal %d, backtrace:\n", sig); backtrace_symbols_fd(bt, n, 2); fflush(stdout); _exit(139); }

// ---------------------------------------------------------------- main
int main(int argc, char **argv) {
    const char *mode = NULL; int ma = 0; char **mv = NULL;
    signal(SIGSEGV, on_segv); setvbuf(stdout, NULL, _IOLBF, 0);
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--reps") && i + 1 < argc) g_reps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--warm") && i + 1 < argc) g_warm = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--wait") && i + 1 < argc) g_poll = !strcmp(argv[++i], "poll");
        else if (!strcmp(argv[i], "--shaders") && i + 1 < argc) g_shdir = argv[++i];
        else if (!strcmp(argv[i], "--prefix") && i + 1 < argc) g_prefix = argv[++i];
        else if (!strcmp(argv[i], "--queue-family") && i + 1 < argc) g_qfam_arg = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--async")) g_async = 1;
        else if (!strcmp(argv[i], "--spin") && i + 1 < argc) g_spin_s = atof(argv[++i]);
        else { mode = argv[i]; mv = argv + i + 1; ma = argc - i - 1; break; }
    }
    if (!mode) { fprintf(stderr, "usage: gap [--reps N] [--warm N] [--wait block|poll] [--async|--queue-family I] [--shaders DIR] [--prefix P] <info|chain [variants..]|submits|real|clocks idle|warm ..|sched|dgc>\n"); return 1; }
    if (!strcmp(mode, "dgc")) g_want_dgc = 1;
    setup();
    Sampler gs; int have_gs = 0;
    if (strcmp(mode, "info") && strcmp(mode, "clocks") && strcmp(mode, "mixed")) {
        char p[600]; snprintf(p, sizeof p, "%s.samples.csv", g_prefix); chain_init(); sampler_start(&gs, p, 50); have_gs = 1; spin_up(g_spin_s);
    }
    if (!strcmp(mode, "info")) { /* setup printed everything */ }
    else if (!strcmp(mode, "chain")) mode_chain(ma, mv);
    else if (!strcmp(mode, "submits")) mode_submits();
    else if (!strcmp(mode, "real")) mode_real();
    else if (!strcmp(mode, "clocks")) mode_clocks(ma, mv);
    else if (!strcmp(mode, "sched")) mode_sched();
    else if (!strcmp(mode, "dgc")) mode_dgc();
    else if (!strcmp(mode, "mixed")) mode_mixed(ma, mv);
    else if (!strcmp(mode, "multicb")) mode_multicb(ma, mv);
    else if (!strcmp(mode, "flagwait")) mode_flagwait();
    else { fprintf(stderr, "unknown mode %s\n", mode); return 1; }
    vkDeviceWaitIdle(dev);
    if (have_gs) sampler_stop(&gs);
    return 0;
}
