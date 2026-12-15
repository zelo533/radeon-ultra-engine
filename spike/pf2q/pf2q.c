// rue-pf2q: can a read-only prefetch stream on a second queue make a chain of dependent, weight-streaming stages faster?
// C17, Vulkan loader only. Shaders are loaded as .spv from --shaders. One JSON object per measurement on stdout, log on stderr.
//
// The chain (queue A, family 0 by default) is a token's worth of dependent stages, each a wide read over its own cold weight slice
// with a barrier between stages. The prefetcher (queue B, family 1 by default) is one persistent dispatch that touches the same slices
// in the same order, a bounded distance ahead of the chain (the chain publishes its position, the prefetcher polls it).
// Every configuration is "name:key=value,key=value"; the configurations are run interleaved, round by round.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s:%d %s -> VkResult %d\n", __FILE__, __LINE__, #x, (int)r_); exit(2); } } while (0)
static double now_us(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3; }

// ---------------------------------------------------------------- device
static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev;
static VkPhysicalDeviceMemoryProperties memprops;
static double ts_period_ns;
static const char *g_shdir = "shaders";
static uint32_t fam_gfx = UINT32_MAX, fam_async = UINT32_MAX, nq_async = 0;
static VkQueue qf0, qf1[4];
static VkCommandPool pool0, pool1;
static VkPipelineLayout pl;
static PFN_vkCmdWriteTimestamp2 pWriteTs2;
static PFN_vkCmdWaitEvents2 pWaitEvents2;
static PFN_vkResetQueryPool pResetQP;

typedef struct { VkBuffer b; VkDeviceMemory m; VkDeviceSize size; void *map; VkDeviceAddress addr; } Buf;
static uint32_t find_mem(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags avoid) {
    for (uint32_t i = 0; i < memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (memprops.memoryTypes[i].propertyFlags & want) == want && !(memprops.memoryTypes[i].propertyFlags & avoid)) return i;
    return UINT32_MAX;
}
static Buf mkbuf(VkDeviceSize size, int host) {
    Buf b = { 0 }; b.size = size;
    VkBufferCreateInfo bi = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT };
    CK(vkCreateBuffer(dev, &bi, NULL, &b.b));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b.b, &mr);
    uint32_t mt = host ? find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                       : find_mem(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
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

static VkPipeline mkpipe(const char *spv, int nspec, const uint32_t *spec) {
    char path[512]; snprintf(path, sizeof path, "%s/%s.spv", g_shdir, spv);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) exit(2); fclose(f);
    VkShaderModuleCreateInfo mi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &mi, NULL, &sm));
    VkSpecializationMapEntry me[4]; for (int i = 0; i < nspec; i++) me[i] = (VkSpecializationMapEntry){ i, 4u * i, 4 };
    VkSpecializationInfo si = { .mapEntryCount = nspec, .pMapEntries = me, .dataSize = 4u * nspec, .pData = spec };
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main", .pSpecializationInfo = nspec ? &si : NULL } };
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    vkDestroyShaderModule(dev, sm, NULL); free(code);
    return p;
}

static void setup(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "rue-pf2q", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 0; CK(vkEnumeratePhysicalDevices(inst, &n, NULL));
    VkPhysicalDevice pds[16]; if (n > 16) n = 16; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p);
        if (p.vendorID == 0x1002 && p.deviceID == 0x744c) pd = pds[i];
    }
    if (!pd) { fprintf(stderr, "no device with PCI id 0x744c\n"); exit(3); }
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    ts_period_ns = p2.properties.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties qf[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    for (uint32_t i = 0; i < nq; i++) {
        int comp = !!(qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT), gfx = !!(qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT);
        if (!comp) continue;
        if (gfx && fam_gfx == UINT32_MAX) fam_gfx = i;
        if (!gfx && fam_async == UINT32_MAX) { fam_async = i; nq_async = qf[i].queueCount; }
    }
    fprintf(stderr, "%s | queue families: gfx+compute %u, async compute %u (x%u) | timestamp period %.1f ns\n", p2.properties.deviceName, fam_gfx, fam_async, nq_async, ts_period_ns);
    if (fam_gfx == UINT32_MAX || fam_async == UINT32_MAX) { fprintf(stderr, "need both queue families\n"); exit(3); }
    if (nq_async > 2) nq_async = 2;
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .bufferDeviceAddress = VK_TRUE, .hostQueryReset = VK_TRUE, .shaderBufferInt64Atomics = VK_TRUE, .vulkanMemoryModel = VK_FALSE };
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .pNext = &f12, .synchronization2 = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f13 };
    f2.features.shaderInt64 = VK_TRUE;
    float prio[2] = { 1.0f, 1.0f };
    VkDeviceQueueCreateInfo qci[2] = {
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = fam_gfx, .queueCount = 1, .pQueuePriorities = prio },
        { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = fam_async, .queueCount = nq_async, .pQueuePriorities = prio } };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 2, .pQueueCreateInfos = qci };
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, fam_gfx, 0, &qf0);
    for (uint32_t i = 0; i < nq_async; i++) vkGetDeviceQueue(dev, fam_async, i, &qf1[i]);
    pWriteTs2 = (PFN_vkCmdWriteTimestamp2)vkGetDeviceProcAddr(dev, "vkCmdWriteTimestamp2");
    pWaitEvents2 = (PFN_vkCmdWaitEvents2)vkGetDeviceProcAddr(dev, "vkCmdWaitEvents2");
    pResetQP = (PFN_vkResetQueryPool)vkGetDeviceProcAddr(dev, "vkResetQueryPool");
    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = fam_gfx, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    CK(vkCreateCommandPool(dev, &pci, NULL, &pool0));
    pci.queueFamilyIndex = fam_async; CK(vkCreateCommandPool(dev, &pci, NULL, &pool1));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
}

// ---------------------------------------------------------------- the synthetic token
enum { T_HC, T_PROJ, T_APROJ, T_DELTA, T_OUT, T_AOUT, T_APART, T_ROUTER, T_GU, T_DOWN, T_HEAD, T_BIG, NTYPES };
typedef struct { const char *name; double mb; int phops, ehops; } TypeDef;
// sizes follow the weights each stage of the real token reads; the dependent-hop counts stand in for the non-streaming part of a stage
// (calibrated against the in-situ stage times with the "calib" configuration)
static TypeDef types[NTYPES] = {
    { "hc", 4.5, 0, 24 }, { "proj", 18.0, 0, 10 }, { "aproj", 18.0, 0, 3 }, { "delta", 4.2, 0, 8 }, { "out", 5.8, 0, 15 }, { "aout", 5.8, 0, 20 },
    { "apart", 0.8, 0, 16 }, { "router", 1.0, 0, 24 }, { "gu", 8.3, 6, 20 }, { "down", 4.5, 4, 8 }, { "head", 183.0, 0, 3 }, { "big", 64.0, 0, 0 } };
#define MAXSTAGES 4096
typedef struct { int type; uint32_t off, bytes; } Stage;
static Stage stages[MAXSTAGES]; static int nst; static uint32_t tokbytes;
static int g_chunk_kb = 256;
static uint32_t round16k(double mb) { uint64_t b = (uint64_t)(mb * 1e6); return (uint32_t)((b + 16383) / 16384 * 16384); }
static void add_stage(int type, uint32_t bytes, uint32_t *off) { stages[nst] = (Stage){ type, *off, bytes }; *off += bytes; nst++; }
static void build_mix(void) {
    uint32_t off = 0; nst = 0;
    for (int l = 0; l < 40; l++) {
        int attn = (l % 4) == 3;
        add_stage(T_HC, round16k(types[T_HC].mb), &off);
        if (attn) { add_stage(T_APROJ, round16k(types[T_APROJ].mb), &off); add_stage(T_APART, round16k(types[T_APART].mb), &off); add_stage(T_AOUT, round16k(types[T_AOUT].mb), &off); }
        else { add_stage(T_PROJ, round16k(types[T_PROJ].mb), &off); add_stage(T_DELTA, round16k(types[T_DELTA].mb), &off); add_stage(T_OUT, round16k(types[T_OUT].mb), &off); }
        add_stage(T_HC, round16k(types[T_HC].mb), &off); add_stage(T_ROUTER, round16k(types[T_ROUTER].mb), &off);
        add_stage(T_GU, round16k(types[T_GU].mb), &off); add_stage(T_DOWN, round16k(types[T_DOWN].mb), &off);
    }
    add_stage(T_HEAD, round16k(types[T_HEAD].mb), &off);
    uint32_t chunk = (uint32_t)g_chunk_kb * 1024;
    uint32_t pad = (chunk - off % chunk) % chunk; stages[nst - 1].bytes += pad; off += pad;
    tokbytes = off;
}
// n stages of one type; cold: n distinct slices; warm: the slices are cycled so that all of them fit in the Infinity Cache
static void build_type(int type, int n, int warm) {
    nst = 0; uint32_t sb = round16k(types[type].mb), off = 0;
    int m = n; if (warm) { m = (int)(56e6 / sb); if (m < 1) m = 1; if (m > n) m = n; }
    for (int i = 0; i < n; i++) { stages[nst++] = (Stage){ type, (uint32_t)(i % m) * sb, sb }; }
    if ((uint64_t)m * sb > (2400ull << 20)) { fprintf(stderr, "type chain too large\n"); exit(2); }
    off = (uint32_t)m * sb; uint32_t chunk = (uint32_t)g_chunk_kb * 1024; off += (chunk - off % chunk) % chunk; tokbytes = off;
}

// ---------------------------------------------------------------- configuration
typedef struct {
    char name[64]; char mix[16]; int n, warm, R;
    int pf; int aq, bq;                   // queues: 0 = family 0 queue 0, 1 = family 1 queue 0, 2 = family 1 queue 1
    int gran, wg, chunk_kb; double lead_mb; int contend, inq, pub, chunked_mb, noA;
    int maxpoll; int skip; int ph, eh, seq, hs; char sel[64]; uint64_t selbuf; uint32_t ntab; int pre;
} Cfg;
static void cfg_defaults(Cfg *c) {
    memset(c, 0, sizeof *c); strcpy(c->mix, "full"); c->n = 80; c->R = 12; c->aq = 0; c->bq = 1; c->gran = 128; c->wg = 32; c->chunk_kb = 256; c->lead_mb = 32; c->pub = -1; c->maxpoll = 4000; c->ph = -1; c->eh = -1; c->pre = 1;
}
static int cfg_parse(const char *s, Cfg *c) {
    cfg_defaults(c);
    const char *colon = strchr(s, ':'); size_t nl = colon ? (size_t)(colon - s) : strlen(s);
    snprintf(c->name, sizeof c->name, "%.*s", (int)nl, s);
    if (!colon) return 0;
    char buf[512]; snprintf(buf, sizeof buf, "%s", colon + 1);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        char *eq = strchr(tok, '='); if (!eq) { fprintf(stderr, "bad token %s\n", tok); return -1; }
        *eq = 0; const char *k = tok, *v = eq + 1;
        if (!strcmp(k, "mix")) snprintf(c->mix, sizeof c->mix, "%s", v);
        else if (!strcmp(k, "n")) c->n = atoi(v); else if (!strcmp(k, "warm")) c->warm = atoi(v); else if (!strcmp(k, "R")) c->R = atoi(v);
        else if (!strcmp(k, "pf")) c->pf = atoi(v); else if (!strcmp(k, "aq")) c->aq = atoi(v); else if (!strcmp(k, "bq")) c->bq = atoi(v);
        else if (!strcmp(k, "gran")) c->gran = atoi(v); else if (!strcmp(k, "wg")) c->wg = atoi(v); else if (!strcmp(k, "chunk")) c->chunk_kb = atoi(v);
        else if (!strcmp(k, "lead")) c->lead_mb = atof(v);   // 0 = free running
        else if (!strcmp(k, "skip")) c->skip = atoi(v);   // selective stream: skip a chunk when the chain is within (skip-1) KB of it or past it
        else if (!strcmp(k, "contend")) c->contend = atoi(v); else if (!strcmp(k, "inq")) c->inq = atoi(v); else if (!strcmp(k, "pub")) c->pub = atoi(v);
        else if (!strcmp(k, "chunked")) c->chunked_mb = atoi(v); else if (!strcmp(k, "noA")) c->noA = atoi(v); else if (!strcmp(k, "sel")) snprintf(c->sel, sizeof c->sel, "%s", v); else if (!strcmp(k, "pre")) c->pre = atoi(v); else if (!strcmp(k, "hs")) c->hs = atoi(v); else if (!strcmp(k, "seq")) c->seq = atoi(v); else if (!strcmp(k, "ph")) c->ph = atoi(v); else if (!strcmp(k, "eh")) c->eh = atoi(v); else if (!strcmp(k, "maxpoll")) c->maxpoll = atoi(v);
        else { fprintf(stderr, "unknown key %s\n", k); return -1; }
    }
    return 0;
}

// ---------------------------------------------------------------- run machinery
static Buf bW, bX, bProg, bTab, bAct[2], bSink, bRB;
static VkPipeline pStage, pPf[4]; static const uint32_t grans[4] = { 16, 64, 128, 256 };
static VkCommandBuffer cbFlush;
static VkQueryPool qpA, qpB; static VkFence fenceA, fenceB, fenceM; static VkEvent evStart, evB;
#define SINK_BYTES (4u << 20)

typedef struct { uint64_t w, ain, aout, prog, tab; uint32_t nvec, phops, ehops, zero, pub, first, stage_off, tokbytes; } StagePC;
typedef struct { uint64_t base, prog, tab, sink; uint32_t chunk, nchunks, tokbytes, lead, maxpoll, zero, ntab, skip; } PfPC;

static void barrier_cc(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
static void wait_start_event(VkCommandBuffer cb, VkEvent ev) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .srcAccessMask = VK_ACCESS_2_HOST_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    pWaitEvents2(cb, 1, &ev, &di);
}
static VkCommandBuffer newcb(VkCommandPool p) {
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = p, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb)); return cb;
}
static void cb_begin(VkCommandBuffer cb) { VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bi)); }
static VkQueue queue_of(int id) { return id == 0 ? qf0 : qf1[id == 1 ? 0 : (nq_async > 1 ? 1 : 0)]; }
static int pf_index(int gran) { for (int i = 0; i < 4; i++) if (grans[i] == (uint32_t)gran) return i; fprintf(stderr, "bad gran %d\n", gran); exit(2); }

static VkCommandBuffer record_A(const Cfg *c, int R) {
    VkCommandBuffer cb = newcb(c->aq == 0 ? pool0 : pool1); cb_begin(cb);
    wait_start_event(cb, evStart);
    pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpA, 0);
    for (int r = 0; r < R; r++) {
        for (int i = 0; i < nst; i++) {
            const Stage *s = &stages[i];
            if (c->inq > 0) {      // zero-sum baseline: the prefetch of stage i+inq runs inside the chain's own queue, beside stage i
                int j = (i + c->inq) % nst; const Stage *t = &stages[j];
                PfPC pp = { bW.addr + t->off, bProg.addr, 0, bSink.addr, (uint32_t)c->chunk_kb * 1024, (t->bytes + (uint32_t)c->chunk_kb * 1024 - 1) / ((uint32_t)c->chunk_kb * 1024), 0xffffffffu, 0, 1, 0, 0 };
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPf[pf_index(c->gran)]);
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pp, &pp);
                vkCmdDispatch(cb, c->wg, 1, 1);
            }
            const TypeDef *td = &types[s->type];
            StagePC pc = { bW.addr + s->off, bAct[i & 1].addr, bAct[(i + 1) & 1].addr, bProg.addr, bTab.addr, s->bytes / 16, (uint32_t)(c->ph >= 0 ? c->ph : td->phops), (uint32_t)(c->eh >= 0 ? c->eh : td->ehops), 0,
                           (uint32_t)c->pub, i == 0, s->off, tokbytes };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pStage);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            vkCmdDispatch(cb, (s->bytes + 16383) / 16384, 1, 1);
            barrier_cc(cb);
        }
        pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpA, r + 1);
    }
    CK(vkEndCommandBuffer(cb)); return cb;
}
static VkCommandBuffer record_B(const Cfg *c, int R, uint32_t *chunks_out) {
    VkCommandBuffer cb = newcb(c->bq == 0 ? pool0 : pool1); cb_begin(cb);
    wait_start_event(cb, evB);
    pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpB, 0);
    uint32_t chunk = (uint32_t)c->chunk_kb * 1024; uint32_t nchunks = c->ntab ? c->ntab * (uint32_t)R : (uint32_t)((uint64_t)tokbytes * R / chunk);
    VkDeviceAddress base = c->contend ? bX.addr : bW.addr;
    *chunks_out = nchunks;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pPf[pf_index(c->gran)]);
    if (c->chunked_mb > 0) {   // serial dispatches of chunked_mb each, no polling
        uint32_t per = (uint32_t)((uint64_t)c->chunked_mb * 1000000 / chunk); if (per < 1) per = 1;
        for (uint32_t k = 0; k < nchunks; k += per) {
            uint32_t cnt = nchunks - k < per ? nchunks - k : per;
            uint64_t tokoff = ((uint64_t)k * chunk) % tokbytes;
            // a dispatch must not wrap inside the token; split at the wrap
            while (cnt > 0) {
                uint32_t room = (uint32_t)((tokbytes - tokoff) / chunk); uint32_t m = cnt < room ? cnt : room;
                PfPC pp = { base + tokoff, bProg.addr, 0, bSink.addr, chunk, m, 0xffffffffu, 0, 1, 0, 0 };
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pp, &pp);
                vkCmdDispatch(cb, c->wg, 1, 1); barrier_cc(cb);
                cnt -= m; tokoff = (tokoff + (uint64_t)m * chunk) % tokbytes;
            }
        }
    } else {
        PfPC pp = { base, bProg.addr, c->selbuf ? c->selbuf : 0, bSink.addr, chunk, nchunks, tokbytes, (uint32_t)(c->lead_mb * 1e6), (uint32_t)c->maxpoll, 0, c->ntab, (uint32_t)c->skip * 1024u };
        vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pp, &pp);
        vkCmdDispatch(cb, c->wg, 1, 1);
    }
    barrier_cc(cb);
    pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qpB, 1);
    CK(vkEndCommandBuffer(cb)); return cb;
}

static void submit(VkQueue q, VkCommandBuffer cb, VkFence f) {
    VkCommandBufferSubmitInfo ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
    VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci };
    CK(vkQueueSubmit2(q, 1, &si, f));
}
static void wait_fence(VkFence f, const char *what) {
    VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, 20ull * 1000000000ull);
    if (r != VK_SUCCESS) { fprintf(stderr, "fence wait for %s failed (%d): the device may be hung\n", what, (int)r); exit(4); }
    CK(vkResetFences(dev, 1, &f));
}
// zero the progress block and the sink; read back the sink's give-up word and the checksum of the chain's last activation
static void reset_state(void) {
    VkCommandBuffer cb = newcb(pool0); cb_begin(cb);
    vkCmdFillBuffer(cb, bProg.b, 0, 4096, 0); vkCmdFillBuffer(cb, bSink.b, 0, SINK_BYTES, 0);
    vkCmdFillBuffer(cb, bAct[0].b, 0, bAct[0].size, 0x01010101u); vkCmdFillBuffer(cb, bAct[1].b, 0, bAct[1].size, 0x01010101u);
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
    CK(vkEndCommandBuffer(cb)); submit(qf0, cb, fenceM); wait_fence(fenceM, "reset"); vkFreeCommandBuffers(dev, pool0, 1, &cb);
}
static void read_back(uint32_t out[6]) {
    VkCommandBuffer cb = newcb(pool0); cb_begin(cb);
    VkBufferCopy r1 = { 4, 0, 24 }, r2 = { 0, 64, 16 }, r3 = { 0, 80, 16 };       // sink[1], [3..5] = give-ups and polls; first words of both activation buffers
    vkCmdCopyBuffer(cb, bSink.b, bRB.b, 1, &r1);
    vkCmdCopyBuffer(cb, bAct[0].b, bRB.b, 1, &r2); vkCmdCopyBuffer(cb, bAct[1].b, bRB.b, 1, &r3);
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
    CK(vkEndCommandBuffer(cb)); submit(qf0, cb, fenceM); wait_fence(fenceM, "readback"); vkFreeCommandBuffers(dev, pool0, 1, &cb);
    uint32_t *m = bRB.map; out[5] = m[5]; out[0] = m[0]; out[2] = m[2]; out[3] = m[3]; out[4] = m[4]; uint32_t x = 0; for (int i = 0; i < 8; i++) x = x * 31u + m[16 + i]; out[1] = x;
}

typedef struct { uint32_t polls, waits, limit; double tok_mean; double tok_med, tok_min, tok_max, a_total; double a_start, a_end, b_start, b_end; uint32_t giveups, chk, skipped; int havB; } RunRes;
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *a, int n) { qsort(a, n, sizeof(double), cmpd); return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]); }

typedef struct { Cfg c; VkCommandBuffer cbA, cbB; uint32_t nchunks; double bytesA, bytesB; int nst, nstA; Stage st[MAXSTAGES]; uint32_t tokbytes; } Prepared;
static void prepare(Prepared *p) {
    Cfg *c = &p->c;
    if (c->pub < 0) c->pub = c->pf ? 1 : 0;
    if (c->seq) c->R = 1;
    g_chunk_kb = c->chunk_kb;
    if (!strcmp(c->mix, "full")) build_mix();
    else { int t = -1; for (int i = 0; i < NTYPES; i++) if (!strcmp(types[i].name, c->mix)) t = i; if (t < 0) { fprintf(stderr, "unknown mix %s\n", c->mix); exit(2); } build_type(t, c->n, c->warm); }
    p->nst = nst; p->tokbytes = tokbytes; memcpy(p->st, stages, sizeof(Stage) * nst);
    uint64_t sum = 0; for (int i = 0; i < nst; i++) sum += stages[i].bytes; p->bytesA = (double)sum;
    p->cbA = c->noA ? VK_NULL_HANDLE : record_A(c, c->R);
    if (c->pf && c->sel[0]) {      // selective stream: the stages of the named types, as a table of (chunk offset, trigger offset)
        uint32_t chunk = (uint32_t)c->chunk_kb * 1024, n = 0; uint32_t *tab = malloc(sizeof(uint32_t) * 2 * (tokbytes / chunk + 4096));
        for (int i = 0; i < nst; i++) {
            char names[64]; snprintf(names, sizeof names, "%s", c->sel); int hit = 0, pre = c->pre;
            for (char *tok = strtok(names, "+"); tok; tok = strtok(NULL, "+")) {
                char *col = strchr(tok, ':'); int pp = c->pre; if (col) { *col = 0; pp = atoi(col + 1); }
                if (!strcmp(tok, types[stages[i].type].name)) { hit = 1; pre = pp; }
            }
            if (!hit) continue;
            int j = i - pre; int32_t trig;
            if (j >= 0) trig = (int32_t)stages[j].off; else trig = (int32_t)((int64_t)stages[(j % nst + nst) % nst].off - (int64_t)tokbytes);
            for (uint32_t o = 0; o < stages[i].bytes; o += chunk) { tab[2 * n] = stages[i].off + o; tab[2 * n + 1] = (uint32_t)trig; n++; }
        }
        if (!n) { fprintf(stderr, "selection %s matches no stage\n", c->sel); exit(2); }
        Buf st = mkbuf(n * 8ull, 1); memcpy(st.map, tab, n * 8ull); Buf dv = mkbuf(n * 8ull, 0);
        VkCommandBuffer ucb = newcb(pool0); cb_begin(ucb); VkBufferCopy bc = { 0, 0, n * 8ull }; vkCmdCopyBuffer(ucb, st.b, dv.b, 1, &bc); CK(vkEndCommandBuffer(ucb));
        submit(qf0, ucb, VK_NULL_HANDLE); CK(vkQueueWaitIdle(qf0));
        c->selbuf = dv.addr; c->ntab = n; free(tab);
        fprintf(stderr, "cfg %s: selective stream, %u chunks of %u KB per token = %.1f MB\n", c->name, n, c->chunk_kb, n * (double)chunk / 1e6);
    }
    p->cbB = c->pf ? record_B(c, c->seq ? 1 : c->R, &p->nchunks) : VK_NULL_HANDLE;
    p->bytesB = c->pf ? (double)p->nchunks * c->chunk_kb * 1024 : 0;
}
static void run_once(Prepared *p, RunRes *rr) {
    const Cfg *c = &p->c;
    reset_state();
    submit(qf0, cbFlush, fenceM); wait_fence(fenceM, "flush");
    int sameq = c->pf && !c->noA && queue_of(c->aq) == queue_of(c->bq);
    if (c->seq) {      // the prefetch stream runs to its end before the chain starts: does a touch on the other queue warm the caches?
        CK(vkSetEvent(dev, evStart)); CK(vkSetEvent(dev, evB));
        double h0 = now_us();
        submit(queue_of(c->bq), p->cbB, fenceB); wait_fence(fenceB, "prefetcher");
        double h1 = now_us();
        submit(queue_of(c->aq), p->cbA, fenceA); wait_fence(fenceA, "chain");
        if (getenv("PF2Q_TRACE")) fprintf(stderr, "  seq host: prefetch submit+wait %.0f us, chain submit+wait %.0f us\n", h1 - h0, now_us() - h1);
        goto collect;
    }
    if (c->pf && !sameq) submit(queue_of(c->bq), p->cbB, fenceB);
    if (!c->noA) submit(queue_of(c->aq), p->cbA, fenceA);
    if (sameq) submit(queue_of(c->bq), p->cbB, fenceB);
    usleep(3000);
    if (c->pf) CK(vkSetEvent(dev, evB));
    if (c->hs > 0) { double t0 = now_us(); while (now_us() - t0 < c->hs) { } }
    CK(vkSetEvent(dev, evStart));
    if (!c->noA) wait_fence(fenceA, "chain");
    if (c->pf) wait_fence(fenceB, "prefetcher");
collect:
    CK(vkResetEvent(dev, evStart)); CK(vkResetEvent(dev, evB));
    uint64_t ta[64] = { 0 }, tb[2] = { 0 };
    if (!c->noA) CK(vkGetQueryPoolResults(dev, qpA, 0, c->R + 1, sizeof ta, ta, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    if (c->pf) CK(vkGetQueryPoolResults(dev, qpB, 0, 2, sizeof tb, tb, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double d[64]; int nd = 0;
    for (int r = 0; r < c->R; r++) { double t = (double)(ta[r + 1] - ta[r]) * ts_period_ns / 1000.0; if (r >= 2 || c->R <= 3) d[nd++] = t; }
    memset(rr, 0, sizeof *rr);
    if (!c->noA) {
        double dd[64]; memcpy(dd, d, sizeof(double) * nd); rr->tok_med = median(dd, nd);
        rr->tok_min = dd[0]; rr->tok_max = dd[nd - 1]; rr->a_total = (double)(ta[c->R] - ta[0]) * ts_period_ns / 1000.0;
    }
    rr->a_start = 0; rr->a_end = rr->a_total;
    if (c->pf) {
        rr->havB = 1;
        rr->b_start = c->noA ? 0 : ((double)tb[0] - (double)ta[0]) * ts_period_ns / 1000.0;
        rr->b_end = c->noA ? (double)(tb[1] - tb[0]) * ts_period_ns / 1000.0 : ((double)tb[1] - (double)ta[0]) * ts_period_ns / 1000.0;
    }
    uint32_t rb[6]; read_back(rb);
    if (getenv("PF2Q_TRACE")) { fprintf(stderr, "  run %-14s A[%.0f us] B[%.0f..%.0f] gu=%u waits=%u polls=%u lim=%u\n", c->name, rr->a_total, ((double)tb[0] - (double)ta[0]) * ts_period_ns / 1000.0, ((double)tb[1] - (double)ta[0]) * ts_period_ns / 1000.0, rb[0], rb[3], rb[2], rb[4]); }
    rr->skipped = rb[5]; rr->giveups = rb[0]; rr->chk = rb[1]; rr->polls = rb[2]; rr->waits = rb[3]; rr->limit = rb[4]; rr->tok_mean = rr->a_total / c->R;
}

int main(int argc, char **argv) {
    int rounds = 5; Cfg cfgs[32]; int ncfg = 0; int tokens_override = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shaders") && i + 1 < argc) g_shdir = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tokens") && i + 1 < argc) tokens_override = atoi(argv[++i]);
        else if (argv[i][0] != '-') { if (ncfg >= 32 || cfg_parse(argv[i], &cfgs[ncfg]) != 0) { fprintf(stderr, "bad config %s\n", argv[i]); return 2; } ncfg++; }
        else { fprintf(stderr, "usage: pf2q [--shaders DIR] [--rounds N] [--tokens R] name:key=val,... ...\n"); return 2; }
    }
    if (!ncfg) { fprintf(stderr, "no configuration\n"); return 2; }
    setup();
    // buffers: weights (2.5 GB), a second region for the contention test, progress block, table, activations, sink
    VkDeviceSize wbytes = 2560ull << 20;
    bW = mkbuf(wbytes, 0); bX = mkbuf(wbytes, 0); bProg = mkbuf(4096, 0); bTab = mkbuf(65536, 0); bAct[0] = mkbuf(1 << 20, 0); bAct[1] = mkbuf(1 << 20, 0); bSink = mkbuf(SINK_BYTES, 0); bRB = mkbuf(4096, 1);
    {   // fill weights and the table
        VkCommandBuffer cb = newcb(pool0); cb_begin(cb);
        vkCmdFillBuffer(cb, bW.b, 0, VK_WHOLE_SIZE, 0x9e3779b9u); vkCmdFillBuffer(cb, bX.b, 0, VK_WHOLE_SIZE, 0x85ebca6bu);
        CK(vkEndCommandBuffer(cb)); submit(qf0, cb, VK_NULL_HANDLE); CK(vkQueueWaitIdle(qf0)); vkFreeCommandBuffers(dev, pool0, 1, &cb);
        Buf st = mkbuf(65536, 1); uint32_t *t = st.map; for (uint32_t i = 0; i < 16384; i++) t[i] = (i * 7919u + 13u) & 16383u;
        cb = newcb(pool0); cb_begin(cb); VkBufferCopy bc = { 0, 0, 65536 }; vkCmdCopyBuffer(cb, st.b, bTab.b, 1, &bc); CK(vkEndCommandBuffer(cb));
        submit(qf0, cb, VK_NULL_HANDLE); CK(vkQueueWaitIdle(qf0));
    }
    pStage = mkpipe("stage", 0, NULL);
    for (int i = 0; i < 4; i++) pPf[i] = mkpipe("pf", 1, &grans[i]);
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 64 };
    CK(vkCreateQueryPool(dev, &qpi, NULL, &qpA)); qpi.queryCount = 2; CK(vkCreateQueryPool(dev, &qpi, NULL, &qpB));
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CK(vkCreateFence(dev, &fci, NULL, &fenceA)); CK(vkCreateFence(dev, &fci, NULL, &fenceB)); CK(vkCreateFence(dev, &fci, NULL, &fenceM));
    VkEventCreateInfo eci = { .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO, .flags = 0 };
    CK(vkCreateEvent(dev, &eci, NULL, &evStart)); CK(vkCreateEvent(dev, &eci, NULL, &evB));

    {   // cache flush: one free-running read over 640 MB of the second region (the Infinity Cache is 80 MB, L2 6 MB)
        cbFlush = newcb(pool0); cb_begin(cbFlush);
        PfPC pp = { bX.addr, bProg.addr, 0, bSink.addr, 262144, 2560, 0xffffffffu, 0, 1, 0, 0 };
        vkCmdBindPipeline(cbFlush, VK_PIPELINE_BIND_POINT_COMPUTE, pPf[0]);
        vkCmdPushConstants(cbFlush, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pp, &pp);
        vkCmdDispatch(cbFlush, 128, 1, 1);
        VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT };
        VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
        vkCmdPipelineBarrier2(cbFlush, &di); CK(vkEndCommandBuffer(cbFlush));
    }
    Prepared *pr = calloc(ncfg, sizeof(Prepared));
    for (int i = 0; i < ncfg; i++) { pr[i].c = cfgs[i]; if (tokens_override) pr[i].c.R = tokens_override; if (pr[i].c.R > 60) pr[i].c.R = 60; prepare(&pr[i]);
        fprintf(stderr, "cfg %-18s mix=%s stages=%d bytes/token=%.1f MB R=%d\n", pr[i].c.name, pr[i].c.mix, pr[i].nst, pr[i].bytesA / 1e6, pr[i].c.R); }
    double **tok = calloc(ncfg, sizeof(double *)); for (int i = 0; i < ncfg; i++) tok[i] = calloc(rounds + 1, sizeof(double));
    double **bend = calloc(ncfg, sizeof(double *)); for (int i = 0; i < ncfg; i++) bend[i] = calloc(rounds + 1, sizeof(double));
    RunRes last[32];
    // warm-up: one pass of every configuration, discarded (clocks, first-use costs)
    for (int i = 0; i < ncfg; i++) { RunRes rr; run_once(&pr[i], &rr); }
    for (int r = 0; r < rounds; r++)
        for (int i = 0; i < ncfg; i++) { RunRes rr; run_once(&pr[i], &rr); tok[i][r] = rr.tok_mean; bend[i][r] = rr.b_end; last[i] = rr; }
    for (int i = 0; i < ncfg; i++) {
        Prepared *p = &pr[i]; RunRes *rr = &last[i];
        double perround[64]; memcpy(perround, tok[i], sizeof(double) * rounds);
        double t[64]; memcpy(t, tok[i], sizeof(double) * rounds); double med = median(t, rounds); double mn = t[0], mx = t[rounds - 1];
        double gbs_a = p->bytesA / med / 1e3;     // bytes per us -> GB/s: bytes / (us * 1e3)
        printf("{\"cfg\":\"%s\",\"mix\":\"%s\",\"stages\":%d,\"bytes_token_MB\":%.1f,\"token_us_med\":%.2f,\"token_us_min\":%.2f,\"token_us_max\":%.2f,\"per_stage_us\":%.3f,\"chain_GBps\":%.1f,",
               p->c.name, p->c.mix, p->nst, p->bytesA / 1e6, med, mn, mx, med / p->nst, gbs_a);
        printf("\"steady_token_us_lastround\":%.2f,\"pf\":%d,\"giveups\":%u,\"waits\":%u,\"polls\":%u,\"limit_giveups\":%u,\"chk\":\"%08x\"", rr->tok_med, p->c.pf, rr->giveups, rr->waits, rr->polls, rr->limit, rr->chk);
        if (p->c.pf) {
            double bt = rr->b_end - rr->b_start; double b_gbps = p->bytesB / (bt > 0 ? bt : 1) / 1e3;
            printf(",\"B_start_rel_us\":%.1f,\"B_end_rel_us\":%.1f,\"A_total_us\":%.1f,\"B_GBps_touchedspan\":%.1f", rr->b_start, rr->b_end, rr->a_total, b_gbps);
        }
        printf(",\"per_round_us\":[");
        for (int r = 0; r < rounds; r++) printf("%s%.1f", r ? "," : "", perround[r]);
        printf("]}\n");
        fprintf(stderr, "%-20s token %8.1f us (steady-median %8.1f) (min %.1f max %.1f) %.3f us/stage chain %.0f GB/s pf=%d gu=%u waits=%u polls=%u lim=%u chk=%08x skipped=%u", p->c.name, med, rr->tok_med, mn, mx, med / p->nst, gbs_a, p->c.pf, rr->giveups, rr->waits, rr->polls, rr->limit, rr->chk, rr->skipped);
        if (p->c.pf) fprintf(stderr, "  B[%.0f..%.0f] A[0..%.0f]", rr->b_start, rr->b_end, rr->a_total);
        fprintf(stderr, "  rounds:"); for (int r = 0; r < rounds; r++) fprintf(stderr, " %.0f", perround[r]);
        fprintf(stderr, "\n");
    }
    return 0;
}
