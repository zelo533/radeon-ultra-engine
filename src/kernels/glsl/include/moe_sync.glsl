// moe_sync.glsl: counters for an FFN stage without barriers between its dispatches (producer kernels signal, consumer kernels wait).
// Include after rue_bda.glsl.
//
// The dispatches of one stage have no barrier between them, so a consumer workgroup that depends on a producer of the SAME stage polls a counter in
// device memory that the producer's workgroups increment when their results are stored:
//   producer workgroup:  all threads store; moe_signal() (every thread of the workgroup, uniform control flow) = release all stores of the workgroup,
//                        barrier, then thread 0 adds 1 to the counter;
//                        a single thread that stored by itself uses moe_signal1().
//   consumer wave:       moe_wait(ctr, idx, target): every lane of the wave polls (the same address: one request) until the counter reaches the number of
//                        producer workgroups, then acquires (memoryBarrier: the data loads after it do not see stale cache lines).
// DEADLOCK FREEDOM: a consumer only waits for workgroups of EARLIER dispatches of its stage or of lower workgroup ids, and the hardware launches
// workgroups in dispatch order and id order, so every producer is resident or finished before its consumer can occupy a slot. The poll is
// BOUNDED (MOE_SPIN_MAX rounds, about 10 ms): when it runs out the consumer goes on with whatever is in memory (wrong result, but no hang).
// The counters of a stage are zeroed by a stage before it (the plan's moe_ctr dispatch), never by the stage itself.
//
// SENTINELS (data that is self-contained needs no counter): the same dispatch (moe_ctr, in the stage before) also writes a NaN with a payload no
// arithmetic produces (MOE_SENTINEL) into the outputs of the producers that are NOT ours to modify (the router logits, the shared expert's gate /
// up products and gate scalar: mv_f / mv_k know nothing of the counters). A consumer polls its inputs with coherent loads until none is the sentinel.
#ifndef MOE_SYNC_GLSL
#define MOE_SYNC_GLSL

#extension GL_KHR_shader_subgroup_vote : require
const uint MOE_SPIN_MAX = 20000u;

void moe_signal1(RwU32 ctr, uint idx) {
    memoryBarrierBuffer();
    atomicAdd(ctr.v[idx], 1u);
}

void moe_signal(RwU32 ctr, uint idx) {
    memoryBarrierBuffer();
    barrier();
    if (gl_LocalInvocationID.x == 0u) atomicAdd(ctr.v[idx], 1u);
}

layout(buffer_reference, scalar, buffer_reference_align = 4) volatile coherent readonly buffer CoU32 { uint v[]; };

// ONE lane polls (the others wait for it at the reconvergence point): a wave-wide poll would hammer one L2 line with 32 requests per wave.
void moe_wait(RwU32 ctr, uint idx, uint target) {
    if (subgroupElect()) {
        CoU32 p = CoU32(uint64_t(ctr) + uint64_t(idx * 4u));
        uint v = p.v[0];
        for (uint it = 0u; v < target && it < MOE_SPIN_MAX; it++) v = p.v[0];
        if (v < target) atomicAdd(ctr.v[8u + idx], 1u);   // DIAGNOSTIC: a wait that gave up (counters 8..10)
    }
    subgroupBarrier();
    memoryBarrierBuffer();
}

// LOADS AFTER A WAIT must not be `readonly` references: the compiler may then treat them as reorderable (hoist them above the poll) and read them through the
// scalar cache. These read-write views (never written through here) keep them ordered behind the barrier of moe_wait() and out of the scalar cache.
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer MwU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer MwF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer MwU32x2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer MwV4 { uvec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer MwF4 { vec4 v[]; };

// act32_load_block() of act32.glsl through the ordered views
void moe_act32_load_block(uint64_t aq, uint64_t ad, uint64_t as_, uint n, uint col, uint blk, out uvec4 q0, out uvec4 q1, out float dv, out ivec2 sv) {
    MwV4 qp = MwV4(aq + uint64_t(uint(col * n + blk * 32u)));
    q0 = qp.v[0];
    q1 = qp.v[1];
    MwF32 dp = MwF32(ad + uint64_t(uint((col * (n >> 5) + blk) * 4u)));
    dv = dp.v[0];
    MwU32x2 sp = MwU32x2(as_ + uint64_t(uint((col * (n >> 4) + blk * 2u) * 4u)));
    sv = ivec2(sp.v[0]);
}

const uint MOE_SENTINEL = 0x7FC0DEADu;
layout(buffer_reference, scalar, buffer_reference_align = 16) volatile coherent readonly buffer CoF4 { vec4 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) volatile coherent readonly buffer CoF1 { float v[]; };
bool moe_is_sentinel(float v) { return floatBitsToUint(v) == MOE_SENTINEL; }
bool moe_has_sentinel(vec4 v) { return moe_is_sentinel(v.x) || moe_is_sentinel(v.y) || moe_is_sentinel(v.z) || moe_is_sentinel(v.w); }

// wave 0 waits until the 256 router logits are all published (the other waves pass a barrier() after it and read them normally); uniform over the wave
void moe_wait_logits(uint64_t base, uint ncols, uint64_t spin_ctr) {
    CoF4 p = CoF4(base + uint64_t(gl_SubgroupInvocationID * 32u));
    for (uint c = 0u; c < ncols; c++) {
        CoF4 q = CoF4(uint64_t(p) + uint64_t(c * 1024u));
        vec4 a = q.v[0], b = q.v[1];
        uint it = 0u;
        for (; subgroupAny(moe_has_sentinel(a) || moe_has_sentinel(b)) && it < MOE_SPIN_MAX; it++) { a = q.v[0]; b = q.v[1]; }
        if (it >= MOE_SPIN_MAX && gl_SubgroupInvocationID == 0u) atomicAdd(RwU32(spin_ctr).v[11], 1u);   // DIAGNOSTIC: gave up (counter 11)
    }
}

// 8 consecutive floats per lane (the router logits: lane l reads 8l .. 8l+7), waits until no lane sees a sentinel (the call is uniform over the subgroup)
void moe_poll8(uint64_t addr, out vec4 a, out vec4 b) {
    CoF4 p = CoF4(addr);
    a = p.v[0]; b = p.v[1];
    for (uint it = 0u; subgroupAny(moe_has_sentinel(a) || moe_has_sentinel(b)) && it < MOE_SPIN_MAX; it++) { a = p.v[0]; b = p.v[1]; }
}

// one float of each of three arrays per lane (the shared expert's g, u and the gate scalar sg[c])
void moe_poll3(uint64_t ga, uint64_t ua, uint64_t sa, out float g, out float u, out float s) {
    CoF1 pg = CoF1(ga), pu = CoF1(ua), ps = CoF1(sa);
    g = pg.v[0]; u = pu.v[0]; s = ps.v[0];
    for (uint it = 0u; subgroupAny(moe_is_sentinel(g) || moe_is_sentinel(u) || moe_is_sentinel(s)) && it < MOE_SPIN_MAX; it++) { g = pg.v[0]; u = pu.v[0]; s = ps.v[0]; }
}
#endif
