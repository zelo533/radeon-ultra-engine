// het: what can a host (or another device) add to a decode token on this card?  Stand-alone Vulkan probes, no engine, no model.
//   het devs                          list Vulkan devices, heaps and memory types (no GPU work)
//   het pcie [--dev ID] [--type N]    read rate of the device from device memory, from host memory (type N) and from both at once
//   het hand [options]                card -> host -> card hand-over in the middle of a command buffer (the cost of asking the host
//                                     for something inside a token): GPU timestamps around a host-set VkEvent wait
//       --mail N   memory type of the word the card publishes      (default: first host-visible+coherent+cached)
//       --in N     memory type of the word the host answers with   (default: same as --mail)
//       --mode M   0 coherent store, 1 atomicExchange, 2 store + memoryBarrierBuffer   (shader of stage A)
//   het offload [--stage-kb N --cpu-kb N --k64 N --n N --real 0|1 --cons 0|1]   a chain of dependent stages with a slice done by the host
//       --iters N  --pad N (dependent 2 MB reads before stage A, keeps the memory clock up)  --noevent 1 (baseline: no host in the loop)
// Every wait loop is bounded: the host gives a card-side VkEvent wait at most 20 ms before it releases it anyway, and a submit
// holds at most ~2 ms of card work.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <signal.h>
#include <unistd.h>

// A command buffer that waits for a host-set VkEvent keeps the card waiting until the kernel driver's job timeout if the process ends
// before it sets the event. Every event a probe creates is registered here and set on every exit path (error, die(), SIGINT, SIGTERM).
// SIGKILL and SIGSTOP cannot be caught: stop this program with SIGINT or SIGTERM.
static void release_events(void);
#define VKC(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> %d\n", __FILE__, __LINE__, #x, (int)r_); release_events(); exit(2); } } while (0)
static void die(const char *m) { fprintf(stderr, "fatal: %s\n", m); release_events(); exit(2); }
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double pctl(double *v, int n, double p) { if (!n) return 0; qsort(v, n, sizeof *v, cmp_d); int i = (int)(p * n); if (i >= n) i = n - 1; return v[i]; }

static uint32_t g_devid = 0x744c;
static VkInstance g_inst; static VkPhysicalDevice g_pd; static VkDevice g_dev; static VkQueue g_q; static uint32_t g_qf;
static VkPhysicalDeviceMemoryProperties g_mem; static VkPhysicalDeviceProperties g_props; static double g_ts;
static VkCommandPool g_cpool; static VkDescriptorSetLayout g_dsl; static VkPipelineLayout g_pl; static VkDescriptorPool g_dpool; static VkDescriptorSet g_ds;
static VkQueryPool g_qp; static VkFence g_fence;
typedef void (VKAPI_PTR *PFN_marker2)(VkCommandBuffer, VkPipelineStageFlags2, VkBuffer, VkDeviceSize, uint32_t);
static PFN_marker2 g_marker;
static VkEvent g_events[48]; static int g_nevents;
static void release_events(void) { for (int i = 0; i < g_nevents; i++) vkSetEvent(g_dev, g_events[i]); g_nevents = 0; }
static void on_signal(int sig) { release_events(); _exit(128 + sig); }
static void register_event(VkEvent e) { if (g_nevents < 48) g_events[g_nevents++] = e; signal(SIGINT, on_signal); signal(SIGTERM, on_signal); }

static void list_devices(VkPhysicalDevice *pds, uint32_t *n) {
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "het", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VKC(vkCreateInstance(&ici, NULL, &g_inst));
    *n = 16; VKC(vkEnumeratePhysicalDevices(g_inst, n, pds));
}
static const char *mt_flags(VkMemoryPropertyFlags f, char *s) {
    s[0] = 0;
    if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) strcat(s, "DEVICE_LOCAL ");
    if (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) strcat(s, "HOST_VISIBLE ");
    if (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) strcat(s, "COHERENT ");
    if (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT) strcat(s, "CACHED ");
    if (f & 0x40) strcat(s, "DEVICE_COHERENT_AMD ");
    if (f & 0x80) strcat(s, "DEVICE_UNCACHED_AMD ");
    return s;
}
static void print_mem(VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryProperties m; vkGetPhysicalDeviceMemoryProperties(pd, &m);
    for (uint32_t h = 0; h < m.memoryHeapCount; h++) printf("    heap %u: %.3f GiB%s\n", h, m.memoryHeaps[h].size / 1073741824.0, (m.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? " DEVICE_LOCAL" : "");
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) { char s[200]; printf("    type %2u heap %u: %s\n", i, m.memoryTypes[i].heapIndex, mt_flags(m.memoryTypes[i].propertyFlags, s)); }
}
static void cmd_devs(void) {
    VkPhysicalDevice pds[16]; uint32_t n; list_devices(pds, &n);
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        printf("device %u: %s vendor 0x%x id 0x%x type %d api %u.%u.%u\n", i, p.deviceName, p.vendorID, p.deviceID, (int)p.deviceType,
               VK_VERSION_MAJOR(p.apiVersion), VK_VERSION_MINOR(p.apiVersion), VK_VERSION_PATCH(p.apiVersion));
        print_mem(pds[i]);
    }
}

static void vk_init(void) {
    if (getenv("HET_DEVICE_ID")) g_devid = (uint32_t)strtoul(getenv("HET_DEVICE_ID"), NULL, 16);
    VkPhysicalDevice pds[16]; uint32_t n; list_devices(pds, &n);
    g_pd = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (p.deviceID == g_devid && p.vendorID == 0x1002 && !g_pd) g_pd = pds[i]; }
    if (!g_pd) die("no AMD Vulkan device with that PCI device id (HET_DEVICE_ID, hex)");
    vkGetPhysicalDeviceProperties(g_pd, &g_props); g_ts = g_props.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(g_pd, &g_mem);
    printf("# device: %s id 0x%x, timestampPeriod %.1f ns\n", g_props.deviceName, g_props.deviceID, g_ts);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, NULL);
    VkQueueFamilyProperties qf[8]; if (nq > 8) nq = 8; vkGetPhysicalDeviceQueueFamilyProperties(g_pd, &nq, qf);
    g_qf = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qf[i].timestampValidBits) { g_qf = i; break; }
    if (g_qf == UINT32_MAX) die("no queue");
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = g_qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .vulkanMemoryModel = VK_FALSE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12 };
    const char *dext[] = { "VK_AMD_buffer_marker" };
    bool has_marker = false;
    { uint32_t ne = 0; vkEnumerateDeviceExtensionProperties(g_pd, NULL, &ne, NULL); VkExtensionProperties *ex = calloc(ne, sizeof *ex); vkEnumerateDeviceExtensionProperties(g_pd, NULL, &ne, ex);
      for (uint32_t i = 0; i < ne; i++) if (!strcmp(ex[i].extensionName, "VK_AMD_buffer_marker")) has_marker = true; free(ex); }
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = has_marker ? 1u : 0u, .ppEnabledExtensionNames = dext };
    VKC(vkCreateDevice(g_pd, &dci, NULL, &g_dev));
    vkGetDeviceQueue(g_dev, g_qf, 0, &g_q);
    if (has_marker) g_marker = (PFN_marker2)vkGetDeviceProcAddr(g_dev, "vkCmdWriteBufferMarker2AMD");
    VkCommandPoolCreateInfo cpi = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = g_qf };
    VKC(vkCreateCommandPool(g_dev, &cpi, NULL, &g_cpool));
    VkDescriptorSetLayoutBinding b[3];
    for (int i = 0; i < 3; i++) b[i] = (VkDescriptorSetLayoutBinding){ .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
    VkDescriptorSetLayoutCreateInfo dli = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 3, .pBindings = b };
    VKC(vkCreateDescriptorSetLayout(g_dev, &dli, NULL, &g_dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 16 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &g_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VKC(vkCreatePipelineLayout(g_dev, &pli, NULL, &g_pl));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VKC(vkCreateDescriptorPool(g_dev, &dpi, NULL, &g_dpool));
    VkDescriptorSetAllocateInfo dai = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = g_dpool, .descriptorSetCount = 1, .pSetLayouts = &g_dsl };
    VKC(vkAllocateDescriptorSets(g_dev, &dai, &g_ds));
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 8 };
    VKC(vkCreateQueryPool(g_dev, &qpi, NULL, &g_qp));
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VKC(vkCreateFence(g_dev, &fi, NULL, &g_fence));
}

typedef struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; void *map; uint32_t type; } Buf;
// type < 0: device-local, not host-visible (first such type). Otherwise exactly that memory type index.
static Buf buf_new(VkDeviceSize size, int type) {
    Buf r = { .size = size };
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    VKC(vkCreateBuffer(g_dev, &bi, NULL, &r.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(g_dev, r.b, &mr);
    uint32_t t = UINT32_MAX;
    if (type < 0) {
        for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++) {
            VkMemoryPropertyFlags f = g_mem.memoryTypes[i].propertyFlags;
            if ((mr.memoryTypeBits & (1u << i)) && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) { t = i; break; }
        }
        if (t == UINT32_MAX) for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++) {   // an APU: every device-local type may be host-visible
            VkMemoryPropertyFlags f = g_mem.memoryTypes[i].propertyFlags;
            if ((mr.memoryTypeBits & (1u << i)) && (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { t = i; break; }
        }
    } else t = (uint32_t)type;
    if (t == UINT32_MAX || !(mr.memoryTypeBits & (1u << t))) die("memory type not usable for this buffer");
    VkMemoryAllocateInfo ma = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = mr.size, .memoryTypeIndex = t };
    VKC(vkAllocateMemory(g_dev, &ma, NULL, &r.m));
    VKC(vkBindBufferMemory(g_dev, r.b, r.m, 0));
    r.type = t;
    if (g_mem.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) VKC(vkMapMemory(g_dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map));
    return r;
}
static int first_type(VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < g_mem.memoryTypeCount; i++) { VkMemoryPropertyFlags f = g_mem.memoryTypes[i].propertyFlags; if ((f & want) == want && !(f & avoid)) return (int)i; }
    return -1;
}
static void bind3(Buf *a, Buf *b, Buf *c) {
    Buf *bs[3] = { a, b, c };
    VkDescriptorBufferInfo di[3]; VkWriteDescriptorSet w[3];
    for (int i = 0; i < 3; i++) {
        di[i] = (VkDescriptorBufferInfo){ bs[i]->b, 0, VK_WHOLE_SIZE };
        w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g_ds, .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &di[i] };
    }
    vkUpdateDescriptorSets(g_dev, 3, w, 0, NULL);
}
static VkShaderModule load_mod(const char *name) {
    char path[256]; snprintf(path, sizeof path, "build/%s.spv", name);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) die("read spv");
    fclose(f);
    VkShaderModuleCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule m; VKC(vkCreateShaderModule(g_dev, &ci, NULL, &m)); free(code);
    return m;
}
static VkPipeline make_pipe(const char *name, const uint32_t *spec, int nspec, uint32_t reqsg, uint32_t wg) {
    VkSpecializationMapEntry me[4];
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
static VkCommandBuffer cb_new(void) {
    VkCommandBuffer cb;
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = g_cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VKC(vkAllocateCommandBuffers(g_dev, &ai, &cb));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VKC(vkBeginCommandBuffer(cb, &bi));
    return cb;
}
static void barrier_cc(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
static void bind_dispatch(VkCommandBuffer cb, VkPipeline p, const uint32_t *pc, int npc, uint32_t gx) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &g_ds, 0, NULL);
    if (npc) vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, npc * 4, pc);
    vkCmdDispatch(cb, gx, 1, 1);
}
static void ts(VkCommandBuffer cb, uint32_t q) { vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g_qp, q); }
static void submit(VkCommandBuffer cb) {
    VkCommandBufferSubmitInfo ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
    VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci };
    VKC(vkResetFences(g_dev, 1, &g_fence));
    VKC(vkQueueSubmit2(g_q, 1, &si, g_fence));
}
static void wait_fence(double limit_s) {
    double t0 = now_s();
    for (;;) { VkResult r = vkGetFenceStatus(g_dev, g_fence); if (r == VK_SUCCESS) return; if (now_s() - t0 > limit_s) die("fence timeout"); }
}

// ---------------------------------------------------------------- pcie: read rates
static int arg_int(int argc, char **argv, const char *name, int def) { for (int i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atoi(argv[i + 1]); return def; }

static int g_chain;
static void run_rd(VkPipeline p, uint32_t tilesA_total, uint32_t tilesB_total, uint32_t kB, int groups, int reps, const char *label, double *gbps_out) {
    // one command buffer: reps dispatches of `groups` workgroups (64 KiB each); bases rotate through the two buffers
    VkCommandBuffer cb = cb_new();
    vkCmdResetQueryPool(cb, g_qp, 0, 2);
    ts(cb, 0);
    uint32_t aper = groups / 64 * (64 - kB), bper = groups / 64 * kB;
    uint32_t ba = 0, bb = 0;
    for (int r = 0; r < reps; r++) {
        if (ba + aper > tilesA_total) ba = 0;
        if (bper && bb + bper > tilesB_total) bb = 0;
        uint32_t pc[4] = { ba, bb, kB, 0 };
        bind_dispatch(cb, p, pc, 4, groups);
        if (g_chain) barrier_cc(cb);
        ba += aper; bb += bper;
    }
    ts(cb, 1);
    VKC(vkEndCommandBuffer(cb));
    double best = 1e30;
    for (int run = 0; run < 5; run++) {
        submit(cb); wait_fence(5.0);
        uint64_t t[2]; VKC(vkGetQueryPoolResults(g_dev, g_qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        double us = (double)(t[1] - t[0]) * g_ts * 1e-3; if (run > 0 && us < best) best = us;
    }
    double bytes_a = (double)reps * aper * 65536.0, bytes_b = (double)reps * bper * 65536.0;
    printf("  %-34s kB=%2u/64 %7.2f us per dispatch %7.0f us  device %7.1f MB  host %7.1f MB  -> device %6.1f GB/s  host %6.1f GB/s  total %6.1f GB/s\n", label, kB, best / reps, best, bytes_a / 1e6, bytes_b / 1e6,
           bytes_a / best * 1e-3, bytes_b / best * 1e-3, (bytes_a + bytes_b) / best * 1e-3);
    if (gbps_out) *gbps_out = (bytes_a + bytes_b) / best * 1e-3;
    vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
}

static void cmd_pcie(int argc, char **argv) {
    vk_init();
    bool igpu = g_props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    int htype = arg_int(argc, argv, "--type", -1);
    if (htype < 0) htype = first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    int ctype = first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    uint64_t dev_mib = (uint64_t)arg_int(argc, argv, "--dev-mib", igpu ? 256 : 2048), host_mib = (uint64_t)arg_int(argc, argv, "--host-mib", 1024);
    printf("# device buffer %llu MiB, host buffer %llu MiB, host types: uncached %d, cached %d; igpu %d\n", (unsigned long long)dev_mib, (unsigned long long)host_mib, htype, ctype, igpu);
    Buf A = buf_new(dev_mib << 20, -1), O = buf_new(1 << 20, -1);
    Buf B[2]; int types[2] = { htype, ctype };
    uint32_t spec[1] = { 0 };
    (void)spec;
    VkPipeline p = make_pipe("rd", NULL, 0, 32, 256);
    uint32_t ta = (uint32_t)(A.size / 65536);
    for (int k = 0; k < 2; k++) {
        if (types[k] < 0) { printf("# host type %d not available\n", k); continue; }
        B[k] = buf_new(host_mib << 20, types[k]);
        memset(B[k].map, 0x5a, B[k].size);   // pages must exist before the card reads them
        _mm_sfence();
        bind3(&A, &B[k], &O);
        uint32_t tb = (uint32_t)(B[k].size / 65536);
        char s[200]; printf("host buffer: type %d (%s)\n", types[k], mt_flags(g_mem.memoryTypes[types[k]].propertyFlags, s));
        int groups = 1024, reps = 16;
        g_chain = 0;
        run_rd(p, ta, tb, 0, groups, reps, "device memory only", NULL);
        run_rd(p, ta, tb, 64, 256, 32, "host memory only", NULL);
        const uint32_t ks[] = { 1, 2, 3, 4, 6, 8 };
        for (int i = 0; i < 6; i++) {
            char l[64]; snprintf(l, sizeof l, "device + host, %u/64 of tiles on host", ks[i]);
            run_rd(p, ta, tb, ks[i], groups, reps, l, NULL);
        }
        if (!igpu) {   // stage-like: dependent dispatches of 4 MB and 16.7 MB with a barrier after each (cold, rotating through the buffers)
            g_chain = 1;
            const int gs[2] = { 64, 256 };
            for (int gi = 0; gi < 2; gi++) {
                char l[64];
                snprintf(l, sizeof l, "chain, %d x 64 KiB, device only", gs[gi]); run_rd(p, ta, tb, 0, gs[gi], 128, l, NULL);
                for (uint32_t kb = 1; kb <= 3; kb++) { snprintf(l, sizeof l, "chain, %d x 64 KiB, %u/64 on host", gs[gi], kb); run_rd(p, ta, tb, kb, gs[gi], 128, l, NULL); }
            }
            g_chain = 0;
        }
    }
    printf("done\n");
}

// ---------------------------------------------------------------- hand: card -> host -> card inside one command buffer
static void cmd_hand(int argc, char **argv) {
    vk_init();
    int mailt = arg_int(argc, argv, "--mail", -1), int_t = arg_int(argc, argv, "--in", -2), mode = arg_int(argc, argv, "--mode", 0);
    int iters = arg_int(argc, argv, "--iters", 300), npad = arg_int(argc, argv, "--pad", 150), noevent = arg_int(argc, argv, "--noevent", 0);
    int spin = arg_int(argc, argv, "--spin", 1), hold_us = arg_int(argc, argv, "--hold", 0), marker = arg_int(argc, argv, "--marker", 0), ts1 = arg_int(argc, argv, "--ts1", 1);
    if (npad < 0 || npad > 5000 || iters < 1 || iters > 100000 || hold_us < 0 || hold_us > 10000) die("--pad 0..5000, --iters 1..100000, --hold 0..10000 (keeps every dispatch short and the host answer prompt)");
    if (marker && !g_marker) die("VK_AMD_buffer_marker not available");
    if (mailt < 0) mailt = first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (int_t == -2) int_t = mailt;
    char s[200];
    printf("# mail word in type %d (%s)\n", mailt, mt_flags(g_mem.memoryTypes[mailt].propertyFlags, s));
    printf("# in word in type %d (%s), shader mode %d, pad %d, iters %d, noevent %d, hold %d us\n", int_t, mt_flags(g_mem.memoryTypes[int_t].propertyFlags, s), mode, npad, iters, noevent, hold_us);
    Buf M = buf_new(4096, mailt), I = (int_t == mailt) ? M : buf_new(4096, int_t);
    Buf O = buf_new(4096, first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    Buf big = buf_new(512ull << 20, -1), dummy_o = buf_new(1 << 20, -1);
    // pad kernel = rd with all tiles on A (device): 32 workgroups x 64 KiB = 2 MiB per dependent dispatch
    uint32_t sp[1] = { (uint32_t)mode };
    VkPipeline pad = make_pipe("rd", NULL, 0, 32, 256), pm = make_pipe("mail", sp, 1, 32, 32), pcns = make_pipe("cons", NULL, 0, 32, 32);
    VkEventCreateInfo eci = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO }; VkEvent ev; VKC(vkCreateEvent(g_dev, &eci, NULL, &ev)); register_event(ev);
    volatile uint32_t *m = (volatile uint32_t *)M.map, *in = (volatile uint32_t *)I.map, *out = (volatile uint32_t *)O.map;
    // The buffers: stage A writes M (binding 0); stage B reads I (binding 1) and writes O (binding 2); the pad reads `big` and writes dummy_o.
    // One descriptor set per dispatch is not needed: pad uses its own set, so bind the pad set first, then the probe set.
    VkDescriptorSet sets[2];
    // simple route: rebuild the single descriptor set before recording, then use separate pools for the two sets
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool pool2; VKC(vkCreateDescriptorPool(g_dev, &dpi, NULL, &pool2));
    VkDescriptorSetLayout l2[2] = { g_dsl, g_dsl };
    VkDescriptorSetAllocateInfo dai2 = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool2, .descriptorSetCount = 2, .pSetLayouts = l2 };
    VKC(vkAllocateDescriptorSets(g_dev, &dai2, sets));
    Buf *b0[3] = { &big, &big, &dummy_o }, *b1[3] = { &M, &I, &O };
    for (int k = 0; k < 2; k++) {
        Buf **bs = k ? b1 : b0;
        VkDescriptorBufferInfo di[3]; VkWriteDescriptorSet w[3];
        for (int i = 0; i < 3; i++) {
            di[i] = (VkDescriptorBufferInfo){ bs[i]->b, 0, VK_WHOLE_SIZE };
            w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[k], .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &di[i] };
        }
        vkUpdateDescriptorSets(g_dev, 3, w, 0, NULL);
    }
    // the recorded command buffer reads serial from the push constants of stage A, so it is re-recorded per iteration (cheap, off the card)
    double *hand = malloc(iters * sizeof(double)), *tA = malloc(iters * sizeof(double)), *tB = malloc(iters * sizeof(double)), *hseen = malloc(iters * sizeof(double)), *hfence = malloc(iters * sizeof(double));
    int nh = 0, notvisible = 0, wrong = 0;
    uint32_t padoff = 0;
    for (int it = 0; it < iters + 30; it++) {
        const uint32_t serial = 1000u + (uint32_t)it;
        VkCommandBuffer cb = cb_new();
        vkCmdResetQueryPool(cb, g_qp, 0, 4);
        for (int k = 0; k < npad; k++) {   // dependent 2 MiB reads: keeps the memory clock up and the queue busy while the host starts polling
            uint32_t pc[4] = { padoff, 0, 0, 0 }; padoff = (padoff + 32) % 8000;
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[0], 0, NULL);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pad);
            vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, 32, 1, 1);
            barrier_cc(cb);
        }
        ts(cb, 0);
        vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[1], 0, NULL);
        if (marker) g_marker(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, M.b, 0, serial);   // the card's command processor writes the word, no shader
        else { uint32_t pc[4] = { serial, 0, 0, 0 }; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pm); vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc); vkCmdDispatch(cb, 1, 1, 1); }
        if (!marker) barrier_cc(cb);
        if (ts1 || !marker) ts(cb, 1);                       // stage A (publish) finished (timestamp: also an end-of-pipe flush)
        if (!noevent) {
            VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT };
            VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
            vkCmdWaitEvents2(cb, 1, &ev, &di);
            vkCmdResetEvent2(cb, ev, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
        }
        ts(cb, 2);                       // host answered (or no wait in the baseline)
        { uint32_t pc[4] = { 0, 0, 0, 0 }; vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pcns); vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc); vkCmdDispatch(cb, 1, 1, 1); }
        barrier_cc(cb);
        ts(cb, 3);
        if (marker && !ts1) ts(cb, 1);   // query 1 must be written for the read-back; the figure of this variant is T2 - T0
        VKC(vkEndCommandBuffer(cb));
        m[0] = 0; in[0] = 0; out[0] = 0; _mm_sfence();
        VKC(vkResetEvent(g_dev, ev));
        double t0 = now_s();
        submit(cb);
        double tsub = now_s();
        double tseen = 0; bool seen = false;
        if (noevent) { wait_fence(2.0); }
        else {
            // poll the mail word, at most 20 ms (then answer anyway so the card is never left waiting)
            const double lim = tsub + 0.020;
            for (;;) { if (m[0] == serial) { seen = true; break; } double t = now_s(); if (t > lim) break; if (spin == 0) _mm_pause(); }
            tseen = now_s();
            if (hold_us > 0) { const double th = tseen + hold_us * 1e-6; while (now_s() < th) _mm_pause(); }
            in[0] = serial + 1u; _mm_sfence();
            VKC(vkSetEvent(g_dev, ev));
            double tset = now_s();
            wait_fence(2.0);
            double tf = now_s();
            if (it >= 30) { hseen[nh] = (tseen - tsub) * 1e6; hfence[nh] = (tf - tset) * 1e6; }
            if (!seen && it >= 30) notvisible++;
            if (out[0] != serial + 1u && it >= 30) wrong++;
        }
        (void)t0;
        uint64_t t[4]; VKC(vkGetQueryPoolResults(g_dev, g_qp, 0, 4, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (it >= 30) {
            tA[nh] = (double)(t[1] - t[0]) * g_ts * 1e-3; hand[nh] = (double)(t[2] - t[1]) * g_ts * 1e-3; tB[nh] = (double)(t[3] - t[2]) * g_ts * 1e-3;
            if (marker && !ts1) { tA[nh] = 0; hand[nh] = (double)(t[2] - t[0]) * g_ts * 1e-3; }
            nh++;
        }
        vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    }
    printf("hand: %d samples, mail not seen by the host before the fence in %d, wrong value in stage B in %d\n", nh, notvisible, wrong);
    printf("  stage A (publish + barrier)        median %7.2f p10 %7.2f p90 %7.2f us (GPU)\n", pctl(tA, nh, .5), pctl(tA, nh, .1), pctl(tA, nh, .9));
    printf("  A done -> host answered (GPU gap)  median %7.2f p10 %7.2f p90 %7.2f p99 %7.2f max %7.2f us\n", pctl(hand, nh, .5), pctl(hand, nh, .1), pctl(hand, nh, .9), pctl(hand, nh, .99), pctl(hand, nh, 1.0));
    printf("  stage B (read answer + barrier)    median %7.2f p10 %7.2f p90 %7.2f us (GPU)\n", pctl(tB, nh, .5), pctl(tB, nh, .1), pctl(tB, nh, .9));
    if (!noevent) {
        printf("  submit -> host sees mail (host)    median %7.1f p10 %7.1f p90 %7.1f us (includes the pad chain)\n", pctl(hseen, nh, .5), pctl(hseen, nh, .1), pctl(hseen, nh, .9));
        printf("  vkSetEvent -> fence seen (host)    median %7.1f p10 %7.1f p90 %7.1f us\n", pctl(hfence, nh, .5), pctl(hfence, nh, .1), pctl(hfence, nh, .9));
    }
    vkDestroyEvent(g_dev, ev, NULL);
}


// ---------------------------------------------------------------- offload: a chain of stages in which the host does a slice of every stage
// One command buffer of N "layers". Baseline: N dependent dispatches that each stream `stage_mb` MB of device memory. Offload: the same, but each
// stage streams (1 - f) of the bytes, a tiny kernel publishes a serial number into host memory at the start of the stage, the host (spinning on it)
// reads `cpu_mb` MB of its own DRAM (the work of its share of the rows, memory-bound), writes its answer and sets the layer's event, and the next
// stage waits for that event. The time difference per layer is what such a split buys or costs in a real chain of dependent stages.
static void cmd_offload(int argc, char **argv) {
    vk_init();
    const double stage_mb = arg_int(argc, argv, "--stage-kb", 16700) / 1000.0, cpu_mb = arg_int(argc, argv, "--cpu-kb", 1000) / 1000.0;
    const int n = arg_int(argc, argv, "--n", 30), iters = arg_int(argc, argv, "--iters", 60), real = arg_int(argc, argv, "--real", 1), cons = arg_int(argc, argv, "--cons", 1);
    const int use_marker = arg_int(argc, argv, "--marker", 0), fraction64 = arg_int(argc, argv, "--k64", 4), warm = arg_int(argc, argv, "--warm", 0), nthr = arg_int(argc, argv, "--threads", 1);
    (void)nthr;   // the card streams (64 - k)/64 of the stage's tiles; the rest is the host's share (4/64 = 6.25 %)
    if (n < 1 || n > 40) die("n 1..40");
    if (iters < 1 || iters > 100000 || warm < 0 || warm > 2000) die("--iters 1..100000, --warm 0..2000 (keeps every dispatch short)");
    Buf M = buf_new(4096, first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    Buf O = buf_new(4096, first_type(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT));
    Buf A = buf_new(2048ull << 20, -1), D = buf_new(1 << 20, -1);
    uint32_t sp[1] = { 0 };
    VkPipeline rdp = make_pipe("rd", NULL, 0, 32, 256), pm = make_pipe("mail", sp, 1, 32, 32), pcns = make_pipe("cons", NULL, 0, 32, 32);
    VkEvent ev[40]; for (int i = 0; i < n; i++) { VkEventCreateInfo eci = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO }; VKC(vkCreateEvent(g_dev, &eci, NULL, &ev[i])); register_event(ev[i]); }
    // host memory the CPU reads (its share of the weights): 1 GiB, touched
    const size_t hbytes = 1ull << 30; uint8_t *hbuf = aligned_alloc(64, hbytes); memset(hbuf, 0x33, hbytes);
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 6 };
    VkDescriptorPoolCreateInfo dpi = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool pool2; VKC(vkCreateDescriptorPool(g_dev, &dpi, NULL, &pool2));
    VkDescriptorSetLayout l2[2] = { g_dsl, g_dsl }; VkDescriptorSet sets[2];
    VkDescriptorSetAllocateInfo dai2 = { .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = pool2, .descriptorSetCount = 2, .pSetLayouts = l2 };
    VKC(vkAllocateDescriptorSets(g_dev, &dai2, sets));
    Buf *b0[3] = { &A, &A, &D }, *b1[3] = { &M, &M, &O };
    for (int k = 0; k < 2; k++) { Buf **bs = k ? b1 : b0; VkDescriptorBufferInfo di[3]; VkWriteDescriptorSet w[3];
        for (int i = 0; i < 3; i++) { di[i] = (VkDescriptorBufferInfo){ bs[i]->b, 0, VK_WHOLE_SIZE };
            w[i] = (VkWriteDescriptorSet){ .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[k], .dstBinding = i, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &di[i] }; }
        vkUpdateDescriptorSets(g_dev, 3, w, 0, NULL); }
    volatile uint32_t *mw = (volatile uint32_t *)M.map; volatile uint32_t *ow = (volatile uint32_t *)O.map;
    const uint32_t groups = (uint32_t)(stage_mb * 1e6 / 65536.0 / 64.0 + 0.5) * 64;   // multiple of 64 tiles
    printf("# stage %.2f MB = %u tiles of 64 KiB, host share %d/64, cpu work %.3f MB (%s), n %d, cons kernel %d\n", stage_mb, groups, fraction64, cpu_mb, real ? "real DRAM reads, 1 thread" : "spin", n, cons);
    double tot[2] = { 0, 0 }; int cnt[2] = { 0, 0 }; double *per[2]; per[0] = malloc(iters * sizeof(double)); per[1] = malloc(iters * sizeof(double));
    uint32_t base = 0; double hostspan[1024]; int nsp = 0; int late = 0;
    for (int it = 0; it < iters + 10; it++) for (int mode = 0; mode < 2; mode++) {
        VkCommandBuffer cb = cb_new();
        vkCmdResetQueryPool(cb, g_qp, 0, 2);
        for (int k = 0; k < warm; k++) {   // heavy streaming first, so that the memory clock is up when the measured part starts
            uint32_t pc[4] = { (uint32_t)((k * 32) % 8000), 0, 0, 0 };
            vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[0], 0, NULL);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rdp); vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
            vkCmdDispatch(cb, 32, 1, 1);
            barrier_cc(cb);
        }
        ts(cb, 0);
        const uint32_t kB = mode ? (uint32_t)fraction64 : 0;
        const uint32_t aper = groups / 64 * (64 - kB);
        for (int i = 0; i < n; i++) {
            if (mode && use_marker) {
                if (!g_marker) die("VK_AMD_buffer_marker not available");
                g_marker(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, M.b, 0, (uint32_t)(it * 100 + i + 1));
            } else if (mode) {
                uint32_t pc[4] = { (uint32_t)(it * 100 + i + 1), 0, 0, 0 };
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[1], 0, NULL);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pm); vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
                vkCmdDispatch(cb, 1, 1, 1);   // note: mail writes word 0 only; the serial is the layer index (reset by the host per layer)
            }
            if (base + aper > (uint32_t)(A.size / 65536)) base = 0;
            { uint32_t pc[4] = { base, 0, 0, 0 }; base += aper;
              vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[0], 0, NULL);
              vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, rdp); vkCmdPushConstants(cb, g_pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
              vkCmdDispatch(cb, aper, 1, 1); }
            barrier_cc(cb);
            if (mode) {
                VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
                    .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT };
                VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
                vkCmdWaitEvents2(cb, 1, &ev[i], &di);
                vkCmdResetEvent2(cb, ev[i], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT);
            }
            if (cons) {
                vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, g_pl, 0, 1, &sets[1], 0, NULL);
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pcns); vkCmdDispatch(cb, 1, 1, 1);
                barrier_cc(cb);
            }
        }
        ts(cb, 1);
        VKC(vkEndCommandBuffer(cb));
        for (int i = 0; i < n; i++) VKC(vkResetEvent(g_dev, ev[i]));
        mw[0] = 0; _mm_sfence();
        submit(cb);
        if (mode) {
            size_t off = ((size_t)it * 7919u * 64u * 1024u) % (hbytes - ((size_t)(cpu_mb * 1e6) + 4096));
            for (int i = 0; i < n; i++) {
                const uint32_t want = (uint32_t)(it * 100 + i + 1);
                const double lim = now_s() + 0.010; bool seen = false;
                while (now_s() < lim) { if (mw[0] == want) { seen = true; break; } }
                const double t0 = now_s();
                if (!seen) { late++; if (late <= 3) printf("  late mail: iteration %d layer %d\n", it, i); }
                if (real) {   // the host's share: read cpu_mb MB of cold DRAM with AVX-512 loads
                    const uint8_t *p = hbuf + ((off + (size_t)i * 1048576u * 3u) % (hbytes - (size_t)(cpu_mb * 1e6) - 4096) & ~63ull);
                    __m512i acc = _mm512_setzero_si512(); const size_t nb = ((size_t)(cpu_mb * 1e6)) & ~255ull;
                    for (size_t o = 0; o < nb; o += 256) { const __m512i *q = (const __m512i *)(p + o);
                        acc = _mm512_xor_si512(acc, _mm512_xor_si512(_mm512_xor_si512(_mm512_load_si512(q), _mm512_load_si512(q + 1)), _mm512_xor_si512(_mm512_load_si512(q + 2), _mm512_load_si512(q + 3)))); }
                    ow[1] = (uint32_t)_mm512_reduce_add_epi32(acc);
                } else { const double th = t0 + cpu_mb * 1e6 / 55e9 * 1e6 * 1e-6; while (now_s() < th) _mm_pause(); }
                if (nsp < 1024) hostspan[nsp++] = (now_s() - t0) * 1e6;
                _mm_sfence();
                VKC(vkSetEvent(g_dev, ev[i]));
            }
        }
        wait_fence(2.0);
        uint64_t t[2]; VKC(vkGetQueryPoolResults(g_dev, g_qp, 0, 2, sizeof t, t, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        if (it >= 10) { per[mode][cnt[mode]++] = (double)(t[1] - t[0]) * g_ts * 1e-3 / n; }
        vkFreeCommandBuffers(g_dev, g_cpool, 1, &cb);
    }
    printf("offload model: baseline %.2f us per layer (median; p10 %.2f p90 %.2f)\n", pctl(per[0], cnt[0], .5), pctl(per[0], cnt[0], .1), pctl(per[0], cnt[0], .9));
    printf("               host share %d/64 on CPU %.2f us per layer (median; p10 %.2f p90 %.2f)  late mails %d  host work median %.1f us\n", fraction64, pctl(per[1], cnt[1], .5), pctl(per[1], cnt[1], .1), pctl(per[1], cnt[1], .9), late, pctl(hostspan, nsp, .5));
    printf("               gain per layer %.2f us (%.1f %%)\n", pctl(per[0], cnt[0], .5) - pctl(per[1], cnt[1], .5), (pctl(per[0], cnt[0], .5) - pctl(per[1], cnt[1], .5)) / pctl(per[0], cnt[0], .5) * 100);
}

int main(int argc, char **argv) {
    if (argc < 2) die("usage: het devs | pcie | hand");
    if (!strcmp(argv[1], "devs")) cmd_devs();
    else if (!strcmp(argv[1], "pcie")) cmd_pcie(argc, argv);
    else if (!strcmp(argv[1], "hand")) cmd_hand(argc, argv);
    else if (!strcmp(argv[1], "offload")) cmd_offload(argc, argv);
    else die("unknown command");
    return 0;
}
