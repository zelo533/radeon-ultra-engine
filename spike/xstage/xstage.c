// rue-xstage: can the dependent stages of a token overlap their weight loads with the previous stage's tail?
// C17, Vulkan loader only. A synthetic token of 347 dependent stages (the real stage list and byte counts of a plain decode token)
// is run as (1) a chain of dispatches with a compute barrier between stages (today's engine), (2) a chain with NO barriers, where a
// stage's workgroups wait on a counter that the previous stages' workgroups increment (bounded poll), optionally with the weight
// loads issued before the wait, (3) one persistent dispatch whose workgroups walk the stage table with a grid barrier, optionally
// with the loads of the next stage issued before the wait. Every wait is bounded; a wait that gives up marks the run as failed.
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

static VkInstance inst; static VkPhysicalDevice pd; static VkDevice dev;
static VkPhysicalDeviceMemoryProperties memprops;
static double ts_period_ns;
static const char *g_shdir = "shaders";
static uint32_t fam_gfx = UINT32_MAX;
static VkQueue qf0;
static VkCommandPool pool0;
static VkPipelineLayout pl;
static PFN_vkCmdWriteTimestamp2 pWriteTs2;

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
static VkPipeline mkpipe(const char *spv) {
    char path[512]; snprintf(path, sizeof path, "%s/%s.spv", g_shdir, spv);
    FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    uint32_t *code = malloc(sz); if (fread(code, 1, sz, f) != (size_t)sz) exit(2); fclose(f);
    VkShaderModuleCreateInfo mi = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sz, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &mi, NULL, &sm));
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, .requiredSubgroupSize = 32 };
    VkComputePipelineCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = pl,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .pNext = &rs, .flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
                   .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" } };
    VkPipeline p; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &ci, NULL, &p));
    vkDestroyShaderModule(dev, sm, NULL); free(code);
    return p;
}
static void setup(void) {
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "rue-xstage", .apiVersion = VK_API_VERSION_1_3 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    CK(vkCreateInstance(&ici, NULL, &inst));
    uint32_t n = 0; CK(vkEnumeratePhysicalDevices(inst, &n, NULL));
    VkPhysicalDevice pds[16]; if (n > 16) n = 16; CK(vkEnumeratePhysicalDevices(inst, &n, pds));
    for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pds[i], &p); if (p.vendorID == 0x1002 && p.deviceID == 0x744c) pd = pds[i]; }
    if (!pd) { fprintf(stderr, "no device with PCI id 0x744c\n"); exit(3); }
    VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 };
    vkGetPhysicalDeviceProperties2(pd, &p2);
    ts_period_ns = p2.properties.limits.timestampPeriod;
    vkGetPhysicalDeviceMemoryProperties(pd, &memprops);
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, NULL);
    VkQueueFamilyProperties qf[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qf);
    for (uint32_t i = 0; i < nq; i++) if ((qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && (qf[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && fam_gfx == UINT32_MAX) fam_gfx = i;
    fprintf(stderr, "%s | queue family %u | timestamp period %.1f ns\n", p2.properties.deviceName, fam_gfx, ts_period_ns);
    VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, .synchronization2 = VK_TRUE, .subgroupSizeControl = VK_TRUE, .computeFullSubgroups = VK_TRUE };
    VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13, .bufferDeviceAddress = VK_TRUE, .hostQueryReset = VK_TRUE };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12 };
    f2.features.shaderInt64 = VK_TRUE;
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = fam_gfx, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &f2, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci };
    CK(vkCreateDevice(pd, &dci, NULL, &dev));
    vkGetDeviceQueue(dev, fam_gfx, 0, &qf0);
    pWriteTs2 = (PFN_vkCmdWriteTimestamp2)vkGetDeviceProcAddr(dev, "vkCmdWriteTimestamp2");
    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = fam_gfx, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT };
    CK(vkCreateCommandPool(dev, &pci, NULL, &pool0));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
    VkPipelineLayoutCreateInfo pli = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    CK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));
}

// ---------------------------------------------------------------- the synthetic token (the real stage list of a plain decode token)
enum { T_HC, T_PROJ, T_APROJ, T_DELTA, T_OUT, T_AOUT, T_APART, T_ROUTER, T_GU, T_DOWN, T_HEAD, T_REST, NTYPES };
// mb = bytes the stage moves (weights, or the recurrent state for the delta); phops before the weight loads (a dependent read of the
// previous stage's result, such as the chosen experts), ehops after the reduction (the non-streaming tail of a real stage); dep = the
// weights of the stage depend on the previous stage's output; target = measured in-place time of the real stage in us (stage profile).
typedef struct { const char *name; double mb; int phops, ehops, dep; double target; } TypeDef;
static TypeDef types[NTYPES] = {
    { "hc", 4.49, 0, 24, 0, 9.99 }, { "proj", 16.7, 0, 10, 0, 25.55 }, { "aproj", 17.6, 0, 3, 0, 24.54 }, { "delta", 4.2, 0, 8, 0, 7.53 },
    { "out", 6.17, 0, 15, 0, 10.28 }, { "aout", 6.6, 0, 20, 0, 10.97 }, { "apart", 0.5, 0, 16, 0, 3.4 }, { "router", 3.3, 0, 24, 0, 5.88 },
    { "gu", 7.8, 6, 20, 1, 15.86 }, { "down", 4.1, 4, 8, 1, 8.26 }, { "head", 163.0, 0, 3, 0, 237.4 }, { "rest", 1.3, 0, 8, 0, 5.3 } };
#define MAXSTAGES 512
typedef struct { int type; uint32_t unit_off, units; } Stage;
static Stage stages[MAXSTAGES]; static int nst; static uint32_t tokunits, totunits;
static void add_stage(int type, uint32_t *off) {
    uint32_t u = (uint32_t)((types[type].mb * 1e6 + 16383) / 16384); if (u < 1) u = 1;
    stages[nst++] = (Stage){ type, *off, u }; *off += u;
}
static void build_token(void) {
    uint32_t off = 0; nst = 0;
    add_stage(T_REST, &off);
    for (int l = 0; l < 40; l++) {
        int attn = (l % 4) == 3;
        add_stage(T_HC, &off);
        if (attn) { add_stage(T_APROJ, &off); add_stage(T_APART, &off); add_stage(T_APART, &off); add_stage(T_APART, &off); add_stage(T_AOUT, &off); }
        else { add_stage(T_PROJ, &off); add_stage(T_DELTA, &off); add_stage(T_OUT, &off); }
        add_stage(T_HC, &off); add_stage(T_ROUTER, &off); add_stage(T_GU, &off); add_stage(T_DOWN, &off);
    }
    add_stage(T_HEAD, &off);
    for (int i = 0; i < 5; i++) add_stage(T_REST, &off);
    tokunits = off;
}
static void build_type(int type, int n) {      // n stages of one type, distinct cold slices
    uint32_t off = 0; nst = 0; for (int i = 0; i < n; i++) add_stage(type, &off); tokunits = off;
}

typedef struct { char name[64]; char mode[16]; char mix[16]; int n, R, W, pre, cap, down_early, dbg, atom; double hs; } Cfg;
static void cfg_defaults(Cfg *c) { memset(c, 0, sizeof *c); strcpy(c->mode, "chain"); strcpy(c->mix, "full"); c->n = 40; c->R = 8; c->W = 168; c->cap = 20000; c->hs = 1.0; }
static int cfg_parse(const char *s, Cfg *c) {
    cfg_defaults(c);
    const char *colon = strchr(s, ':'); size_t nl = colon ? (size_t)(colon - s) : strlen(s);
    snprintf(c->name, sizeof c->name, "%.*s", (int)nl, s);
    if (!colon) return 0;
    char buf[512]; snprintf(buf, sizeof buf, "%s", colon + 1);
    for (char *tok = strtok(buf, ","); tok; tok = strtok(NULL, ",")) {
        char *eq = strchr(tok, '='); if (!eq) return -1;
        *eq = 0; const char *k = tok, *v = eq + 1;
        if (!strcmp(k, "mode")) snprintf(c->mode, sizeof c->mode, "%s", v);
        else if (!strcmp(k, "mix")) snprintf(c->mix, sizeof c->mix, "%s", v);
        else if (!strcmp(k, "n")) c->n = atoi(v); else if (!strcmp(k, "R")) c->R = atoi(v); else if (!strcmp(k, "W")) c->W = atoi(v);
        else if (!strcmp(k, "pre")) c->pre = atoi(v); else if (!strcmp(k, "cap")) c->cap = atoi(v); else if (!strcmp(k, "hs")) c->hs = atof(v);
        else if (!strcmp(k, "down_early")) c->down_early = atoi(v); else if (!strcmp(k, "dbg")) c->dbg = atoi(v); else if (!strcmp(k, "atom")) c->atom = atoi(v);
        else { fprintf(stderr, "unknown key %s\n", k); return -1; }
    }
    if (c->cap < 0) c->cap = 0;
    if (c->cap > 200000) c->cap = 200000;   // a wait polls at most this many times (about 0.5 to 1 us each): no wait can last a second
    if (c->W < 1) c->W = 1;
    if (c->W > 1024) c->W = 1024;
    return 0;
}

static Buf bW, bX, bAct[2], bCtr, bTab, bDesc, bRB;
static VkQueryPool qp; static VkFence fenceM;
static VkPipeline pStage, pMega;
static VkCommandBuffer newcb(void) {
    VkCommandBufferAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool0, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &ai, &cb)); return cb;
}
static void cb_begin(VkCommandBuffer cb) { VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO }; CK(vkBeginCommandBuffer(cb, &bi)); }
static void barrier_cc(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
static void barrier_all(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
}
static void submit(VkCommandBuffer cb, VkFence f) {
    VkCommandBufferSubmitInfo ci = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, .commandBuffer = cb };
    VkSubmitInfo2 si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2, .commandBufferInfoCount = 1, .pCommandBufferInfos = &ci };
    CK(vkQueueSubmit2(qf0, 1, &si, f));
}
static void wait_fence(VkFence f, const char *what) {
    VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, 5ull * 1000000000ull);
    if (r != VK_SUCCESS) { fprintf(stderr, "fence wait for %s failed (%d): the device may be hung\n", what, (int)r); exit(4); }
    CK(vkResetFences(dev, 1, &f));
}

typedef struct { uint64_t w, ain, aout, ctr, tab; uint32_t nvec, phops, ehops, zero, wait1, wait2, flags, cap; } StagePC;
typedef struct { uint64_t w, act0, act1, ctr, tab, desc; uint32_t ns, W, base, gbase, flags, cap, zero; } MegaPC;

typedef struct { Cfg c; VkCommandBuffer cb; double bytes; int nst; int R; uint32_t expect_ctr; } Prep;
static void prepare(Prep *p) {
    Cfg *c = &p->c; p->R = c->R > 60 ? 60 : c->R;
    if (!strcmp(c->mix, "full")) build_token();
    else { int t = -1; for (int i = 0; i < NTYPES; i++) if (!strcmp(types[i].name, c->mix)) t = i; if (t < 0) { fprintf(stderr, "unknown mix %s\n", c->mix); exit(2); } build_type(t, c->n); }
    if ((uint64_t)tokunits * 16384 > (2500ull << 20)) { fprintf(stderr, "token too large\n"); exit(2); }
    p->nst = nst; double bytes = 0; totunits = 0; for (int i = 0; i < nst; i++) { bytes += (double)stages[i].units * 16384; totunits += stages[i].units; } p->bytes = bytes;
    int mega = !strncmp(c->mode, "mega", 4);
    int xd = !strcmp(c->mode, "xd") || !strcmp(c->mode, "xdp");
    int xdp = !strcmp(c->mode, "xdp");
    // descriptors for the persistent kernel
    if (mega) {
        uint32_t *d = calloc(nst * 8, 4);
        for (int i = 0; i < nst; i++) { const TypeDef *td = &types[stages[i].type];
            d[i * 8] = stages[i].unit_off; d[i * 8 + 1] = stages[i].units; d[i * 8 + 2] = (uint32_t)lround(td->phops * c->hs); d[i * 8 + 3] = (uint32_t)lround(td->ehops * c->hs); d[i * 8 + 4] = td->dep; }
        Buf st = mkbuf(nst * 32ull, 1); memcpy(st.map, d, nst * 32ull); free(d);
        VkCommandBuffer ucb = newcb(); cb_begin(ucb); VkBufferCopy bc = { 0, 0, nst * 32ull }; vkCmdCopyBuffer(ucb, st.b, bDesc.b, 1, &bc); CK(vkEndCommandBuffer(ucb));
        submit(ucb, fenceM); wait_fence(fenceM, "desc upload");
    }
    VkCommandBuffer cb = newcb(); cb_begin(cb);
    pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, 0);
    uint32_t gi = 0;
    for (int r = 0; r < p->R; r++) {
        if (mega) {
            MegaPC pc = { bW.addr, bAct[0].addr, bAct[1].addr, bCtr.addr, bTab.addr, bDesc.addr, (uint32_t)nst, (uint32_t)c->W, (uint32_t)r * (uint32_t)nst * (uint32_t)c->W, (uint32_t)r * (uint32_t)nst, (uint32_t)c->pre | (c->atom ? 2u : 0u), (uint32_t)c->cap, 0 };
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pMega);
            vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            vkCmdDispatch(cb, (uint32_t)c->W, 1, 1);
            barrier_all(cb);
            gi += nst;
        } else {
            uint32_t cum = (uint32_t)r * totunits;
            for (int i = 0; i < nst; i++, gi++) {
                const Stage *s = &stages[i]; const TypeDef *td = &types[s->type];
                StagePC pc = { bW.addr + (uint64_t)s->unit_off * 16384, bAct[gi & 1].addr, bAct[(gi + 1) & 1].addr, bCtr.addr, bTab.addr, s->units * 1024u,
                               (uint32_t)lround(td->phops * c->hs), (uint32_t)lround(td->ehops * c->hs), 0, 0, 0, 0, (uint32_t)c->cap };
                if (xd) {
                    pc.flags = 2u | (xdp ? 1u : 0u) | (c->dbg ? 4u : 0u) | (c->atom ? 8u : 0u);
                    pc.wait2 = cum;                       // all workgroups of all earlier stages arrived (0 = no wait: the very first stage)
                    pc.wait1 = 0;
                    if (td->dep) pc.wait1 = pc.wait2;     // the weights come from the previous stage's result: wait first, then hop, then load
                    if (td->dep && !strcmp(td->name, "down") && c->down_early && i >= 2) pc.wait1 = cum - stages[i - 1].units;  // chosen experts known after the router
                    if (pc.wait1 == 0 && td->dep) pc.wait1 = 0;
                    if (!xdp) pc.wait1 = pc.wait2;        // without preload both waits come before the loads
                }
                vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pStage);
                vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                vkCmdDispatch(cb, s->units, 1, 1);
                if (!xd) barrier_cc(cb);
                cum += s->units;
            }
            if (xd) barrier_all(cb);
        }
        pWriteTs2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, qp, r + 1);
    }
    CK(vkEndCommandBuffer(cb)); p->cb = cb;
    p->expect_ctr = mega ? (uint32_t)p->R * (uint32_t)nst * (uint32_t)c->W : (uint32_t)p->R * totunits;
    if (!mega && !xd) p->expect_ctr = 0;
}
static void reset_state(void) {
    VkCommandBuffer cb = newcb(); cb_begin(cb);
    vkCmdFillBuffer(cb, bCtr.b, 0, 4096, 0);
    vkCmdFillBuffer(cb, bAct[0].b, 0, bAct[0].size, 0x01010101u); vkCmdFillBuffer(cb, bAct[1].b, 0, bAct[1].size, 0x01010101u);
    vkCmdFillBuffer(cb, bX.b, 0, VK_WHOLE_SIZE, 0x5a5a5a5au);    // evicts the caches (the second region is 1.5 GB)
    barrier_all(cb);
    CK(vkEndCommandBuffer(cb)); submit(cb, fenceM); wait_fence(fenceM, "reset"); vkFreeCommandBuffers(dev, pool0, 1, &cb);
}
static void read_back(uint32_t *ctr, uint32_t *chk) {
    VkCommandBuffer cb = newcb(); cb_begin(cb);
    VkBufferCopy r1 = { 0, 0, 16 }, r2 = { 0, 64, 1024 }, r3 = { 0, 1088, 1024 };
    vkCmdCopyBuffer(cb, bCtr.b, bRB.b, 1, &r1); vkCmdCopyBuffer(cb, bAct[0].b, bRB.b, 1, &r2); vkCmdCopyBuffer(cb, bAct[1].b, bRB.b, 1, &r3);
    VkMemoryBarrier2 mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT, .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT };
    VkDependencyInfo di = { .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb };
    vkCmdPipelineBarrier2(cb, &di);
    CK(vkEndCommandBuffer(cb)); submit(cb, fenceM); wait_fence(fenceM, "readback"); vkFreeCommandBuffers(dev, pool0, 1, &cb);
    uint32_t *m = bRB.map; ctr[0] = m[0]; ctr[1] = m[1]; ctr[2] = m[2]; ctr[3] = m[3];
    uint32_t x = 2166136261u; for (int i = 0; i < 512; i++) x = (x ^ m[16 + i]) * 16777619u; *chk = x;
}
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double median(double *a, int n) { qsort(a, n, sizeof(double), cmpd); return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]); }
typedef struct { double tok, tokmin, tokmax; uint32_t ctr[4], chk; } Res;
static void run_once(Prep *p, Res *rr) {
    reset_state();
    submit(p->cb, fenceM); wait_fence(fenceM, "run");
    uint64_t ts[64] = { 0 };
    CK(vkGetQueryPoolResults(dev, qp, 0, p->R + 1, sizeof ts, ts, 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    double d[64]; int nd = 0; for (int r = 0; r < p->R; r++) if (r >= 1 || p->R <= 2) d[nd++] = (double)(ts[r + 1] - ts[r]) * ts_period_ns / 1000.0;
    double dd[64]; memcpy(dd, d, sizeof(double) * nd); rr->tok = median(dd, nd); rr->tokmin = dd[0]; rr->tokmax = dd[nd - 1];
    read_back(rr->ctr, &rr->chk);
}

int main(int argc, char **argv) {
    int rounds = 5; Cfg cfgs[32]; int ncfg = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--shaders") && i + 1 < argc) g_shdir = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--set") && i + 1 < argc) {      // --set type:phops:ehops  (calibration)
            char *s = argv[++i]; char nm[16]; int ph, eh; if (sscanf(s, "%15[^:]:%d:%d", nm, &ph, &eh) == 3) { for (int t = 0; t < NTYPES; t++) if (!strcmp(types[t].name, nm)) { types[t].phops = ph; types[t].ehops = eh; } }
        }
        else if (argv[i][0] != '-') { if (ncfg >= 32 || cfg_parse(argv[i], &cfgs[ncfg]) != 0) { fprintf(stderr, "bad config %s\n", argv[i]); return 2; } ncfg++; }
        else { fprintf(stderr, "usage: xstage [--shaders DIR] [--rounds N] [--set type:phops:ehops] name:key=val,... ...\n"); return 2; }
    }
    if (!ncfg) { fprintf(stderr, "no configuration\n"); return 2; }
    setup();
    bW = mkbuf(2560ull << 20, 0); bX = mkbuf(1536ull << 20, 0); bAct[0] = mkbuf(1 << 20, 0); bAct[1] = mkbuf(1 << 20, 0); bCtr = mkbuf(4096, 0); bTab = mkbuf(65536, 0); bDesc = mkbuf(65536, 0); bRB = mkbuf(8192, 1);
    {
        VkCommandBuffer cb = newcb(); cb_begin(cb);
        vkCmdFillBuffer(cb, bW.b, 0, VK_WHOLE_SIZE, 0x9e3779b9u);
        CK(vkEndCommandBuffer(cb)); submit(cb, VK_NULL_HANDLE); CK(vkQueueWaitIdle(qf0)); vkFreeCommandBuffers(dev, pool0, 1, &cb);
        Buf st = mkbuf(65536, 1); uint32_t *t = st.map; for (uint32_t i = 0; i < 16384; i++) t[i] = (i * 7919u + 13u) & 16383u;
        cb = newcb(); cb_begin(cb); VkBufferCopy bc = { 0, 0, 65536 }; vkCmdCopyBuffer(cb, st.b, bTab.b, 1, &bc); CK(vkEndCommandBuffer(cb));
        submit(cb, VK_NULL_HANDLE); CK(vkQueueWaitIdle(qf0));
    }
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; CK(vkCreateFence(dev, &fci, NULL, &fenceM));
    pStage = mkpipe("stage2"); pMega = mkpipe("mega");
    VkQueryPoolCreateInfo qpi = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = 64 };
    CK(vkCreateQueryPool(dev, &qpi, NULL, &qp));
    Prep *pr = calloc(ncfg, sizeof(Prep));
    for (int i = 0; i < ncfg; i++) { pr[i].c = cfgs[i]; prepare(&pr[i]);
        fprintf(stderr, "cfg %-16s mode=%s mix=%s stages=%d bytes/token=%.1f MB R=%d\n", pr[i].c.name, pr[i].c.mode, pr[i].c.mix, pr[i].nst, pr[i].bytes / 1e6, pr[i].R); }
    double **tok = calloc(ncfg, sizeof(double *)); for (int i = 0; i < ncfg; i++) tok[i] = calloc(rounds + 1, sizeof(double));
    Res *last = calloc(ncfg, sizeof(Res)); int *fails = calloc(ncfg, sizeof(int)); int *mism = calloc(ncfg, sizeof(int));
    for (int i = 0; i < ncfg; i++) { Res rr; run_once(&pr[i], &rr); }
    for (int r = 0; r < rounds; r++)
        for (int i = 0; i < ncfg; i++) { Res rr; run_once(&pr[i], &rr); tok[i][r] = rr.tok; last[i] = rr; if (rr.ctr[0] & 0x80000000u) fails[i]++; }
    // checksum reference: the first configuration of the same mix and R
    for (int i = 0; i < ncfg; i++) {
        Prep *p = &pr[i]; double t[64]; memcpy(t, tok[i], sizeof(double) * rounds); double med = median(t, rounds);
        uint32_t refchk = last[0].chk; for (int j = 0; j < ncfg; j++) if (!strcmp(pr[j].c.mix, p->c.mix) && pr[j].R == p->R && pr[j].c.n == p->c.n) { refchk = last[j].chk; break; }
        mism[i] = last[i].chk != refchk;
        uint32_t cnt = last[i].ctr[0] & 0x7fffffffu;
        printf("{\"cfg\":\"%s\",\"mode\":\"%s\",\"mix\":\"%s\",\"stages\":%d,\"bytes_MB\":%.1f,\"token_us_med\":%.2f,\"token_us_min\":%.2f,\"per_stage_us\":%.3f,\"GBps\":%.1f,\"gave_up_rounds\":%d,\"counter_ok\":%d,\"chk_match\":%d,\"maxpolls\":%u,\"rounds\":[",
               p->c.name, p->c.mode, p->c.mix, p->nst, p->bytes / 1e6, med, t[0], med / p->nst, p->bytes / med / 1e3, fails[i], p->expect_ctr == 0 || cnt == p->expect_ctr, !mism[i], last[i].ctr[2]);
        for (int r = 0; r < rounds; r++) printf("%s%.1f", r ? "," : "", tok[i][r]);
        printf("]}\n");
        fprintf(stderr, "%-18s token %8.1f us (min %.1f) %.3f us/stage %.0f GB/s gaveup=%d firstfail_target=%u ctr=%s chk=%s polls<=%u\n", p->c.name, med, t[0], med / p->nst, p->bytes / med / 1e3, fails[i], last[i].ctr[3],
                (p->expect_ctr == 0 || cnt == p->expect_ctr) ? "ok" : "BAD", mism[i] ? "DIFFERS" : "same", last[i].ctr[2]);
    }
    return 0;
}
