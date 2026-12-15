// head_merge.glsl: exact merge of per-workgroup lists (<= 243 lists x 20 entries) by 256 threads, 19 entries each, one winner per round
// (largest value, ties: lowest id). Deterministic: the result does not depend on the order of anything. Used by head_guard and head_final.
// The including shader provides: layout(local_size_x = 256), the extensions of head_q6.glsl, rue_bda.glsl.
#ifndef RUE_HEAD_MERGE_GLSL
#define RUE_HEAD_MERGE_GLSL

const uint MG_PER = 19u;                 // 256 * 19 = 4864 >= 243 * 20
const float MG_NEG_INF = uintBitsToFloat(0xFF800000u);
const uint MG_NO_ID = 0xFFFFFFFFu;
float mg_canon(float v) { return isnan(v) ? MG_NEG_INF : (v == 0.0 ? 0.0 : v); }
shared float mg_wv[8];
shared uint mg_wi[8];

// One round: the winner of all entries of the workgroup is returned (in every thread) and removed from its owner's registers.
// A winner of value -inf has the id MG_NO_ID. Contains two barriers: every thread of the workgroup must call it.
void head_merge_round(inout float mv[MG_PER], inout uint mi[MG_PER], out float gv, out uint gid) {
    float lv = MG_NEG_INF;
    uint li = MG_NO_ID;
    [[unroll]] for (uint m = 0u; m < MG_PER; m++)
        if (mv[m] > lv || (mv[m] == lv && mi[m] < li)) { lv = mv[m]; li = mi[m]; }
    float wv = subgroupMax(lv);
    uint wi = subgroupMin(lv == wv ? li : MG_NO_ID);
    if (gl_SubgroupInvocationID == 0u) { mg_wv[gl_SubgroupID] = wv; mg_wi[gl_SubgroupID] = wi; }
    barrier();
    gv = mg_wv[0];
    gid = mg_wi[0];
    [[unroll]] for (uint w = 1u; w < 8u; w++)
        if (mg_wv[w] > gv || (mg_wv[w] == gv && mg_wi[w] < gid)) { gv = mg_wv[w]; gid = mg_wi[w]; }
    barrier();
    if (gv == MG_NEG_INF) gid = MG_NO_ID;
    [[unroll]] for (uint m = 0u; m < MG_PER; m++)
        if (mv[m] == gv && mi[m] == gid) mv[m] = MG_NEG_INF;
}


// ---- fast path: threshold filter + one wave -----------------------------------------------------------------------------------
// Entry e = tid + 256 m belongs to list e / 20 at position e % 20 (lists sorted, largest first). T = the largest K-th entry of any list is a lower
// bound of the K-th largest value overall, so only entries >= T can be in the top K: they are appended to a shared array (atomic counter; the order
// does not matter, the wave sorts them by (value, id)). More than 256 survivors (massive ties) or T = -inf: the exact rounds above.
// Result: mt_v[0 .. K-1], mt_i[0 .. K-1] sorted (largest first, ties: lowest id), padded to 20 with (-inf, MG_NO_ID). Ends with a barrier.
shared float fm_t[8];
shared float fm_v[1024];
shared uint fm_i[1024];
shared float wl_v[160];
shared uint wl_i[160];
shared uint fm_cnt;
shared float mt_v[20];
shared uint mt_i[20];

// one wave: 8 slots per lane hold up to 256 entries (value, id); K rounds; lane t < K ends up with the t-th best (written by the caller)
void head_wave_rounds(inout float v[8], inout uint id[8], uint K, bool to_wl, uint base) {
    const uint lane = gl_SubgroupInvocationID;
    for (uint t = 0u; t < K; t++) {
        float gv = max(max(max(v[0], v[1]), max(v[2], v[3])), max(max(v[4], v[5]), max(v[6], v[7])));
        gv = subgroupMax(gv);
        uint c = MG_NO_ID;
        [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv) c = min(c, id[m]);
        uint gid = subgroupMin(c);
        [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv && id[m] == gid) v[m] = MG_NEG_INF;
        if (gv == MG_NEG_INF) gid = MG_NO_ID;
        if (lane == t) {
            if (to_wl) { wl_v[base + t] = gv; wl_i[base + t] = gid; } else { mt_v[t] = gv; mt_i[t] = gid; }
        }
    }
}

void head_merge_topk(inout float mv[MG_PER], inout uint mi[MG_PER], uint K, uint n_ent) {
    const uint tid = gl_LocalInvocationID.x;
    const uint lane = gl_SubgroupInvocationID, wave = gl_SubgroupID;
    float tl = MG_NEG_INF;
    [[unroll]] for (uint m = 0u; m < MG_PER; m++) {
        uint e = tid + 256u * m;
        if (e < n_ent && (e % 20u) == K - 1u) tl = max(tl, mv[m]);
    }
    float tw = subgroupMax(tl);
    if (lane == 0u) fm_t[wave] = tw;
    if (tid == 0u) fm_cnt = 0u;
    barrier();
    float T = fm_t[0];
    [[unroll]] for (uint w = 1u; w < 8u; w++) T = max(T, fm_t[w]);
    if (T > MG_NEG_INF) {
        [[unroll]] for (uint m = 0u; m < MG_PER; m++)
            if (mv[m] > MG_NEG_INF && mv[m] >= T) {
                uint sidx = atomicAdd(fm_cnt, 1u);
                if (sidx < 1024u) { fm_v[sidx] = mv[m]; fm_i[sidx] = mi[m]; }
            }
    } else if (tid == 0u) {
        fm_cnt = 1025u;                                 // no list has K entries: slow path
    }
    barrier();
    const uint cnt = fm_cnt;
    if (cnt <= 1024u) {
        // stage 1: wave w takes survivors [128 w, 128 w + 128) and keeps its K best; stage 2: wave 0 merges the 8 x K
        float v[8]; uint id[8];
        [[unroll]] for (uint e = 0u; e < 8u; e++) {
            uint f = wave * 128u + e * 32u + lane;
            bool ok = e < 4u && f < cnt;
            v[e] = ok ? fm_v[f] : MG_NEG_INF;
            id[e] = ok ? fm_i[f] : MG_NO_ID;
        }
        head_wave_rounds(v, id, K, true, wave * 20u);
        if (lane >= K && lane < 20u) { wl_v[wave * 20u + lane] = MG_NEG_INF; wl_i[wave * 20u + lane] = MG_NO_ID; }
        barrier();
        if (wave == 0u) {
            float v2[8]; uint id2[8];
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                uint f = e * 32u + lane;
                bool ok = e < 5u;
                v2[e] = ok ? wl_v[f] : MG_NEG_INF;
                id2[e] = ok ? wl_i[f] : MG_NO_ID;
            }
            head_wave_rounds(v2, id2, K, false, 0u);
            if (lane >= K && lane < 20u) { mt_v[lane] = MG_NEG_INF; mt_i[lane] = MG_NO_ID; }
        }
    } else {
        for (uint r = 0u; r < K; r++) {
            float gv; uint gid;
            head_merge_round(mv, mi, gv, gid);
            if (tid == 0u) { mt_v[r] = gv; mt_i[r] = gid; }
        }
        if (tid == 0u) for (uint r = K; r < 20u; r++) { mt_v[r] = MG_NEG_INF; mt_i[r] = MG_NO_ID; }
    }
    barrier();
}

#endif
