// head_krec.glsl: the K-list record of a column. Written per row by the host (GpuCore::write_samp_record) at step::kSamp2 of the step buffer row, read by
// head_pre (KM), head_kfb and head_ksel through the same `samp` pointer (which points at step::kSamp of column 0; column c at samp + c * samp_stride).
//   [0] flags: bit 0 = K-list form active, bit 1 = penalties on (counts[] is read), bit 2 = whole-vocabulary top-p (the nucleus may leave the list: head_ksel flags "undecided")
//   [1] K = top_k (1 .. 32)        [2] Kp = K + nD (list depth the threshold is taken at)        [3] top_p (float)        [4] 1/T (float)
//   [5] rep  [6] inv_rep = RN(1/rep)  [7] freq  [8] pres  (floats)       [9] lip (float): Lipschitz constant of the penalty map on the preselector's error, >= 1, with margin
//   [10] nD: distinct tokens drafted before this column inside the window (their counts differ from the base counts)   [11..17] their ids   [18..24] their multiplicities
// pos and the seed come from the ordinary sampling record (words 2, 3, 4 at step::kSamp).
#ifndef RUE_HEAD_KREC_GLSL
#define RUE_HEAD_KREC_GLSL

const uint KREC_OFF = 0x1900u - 0x05Cu;   // bytes from step::kSamp to step::kSamp2
const uint KREC_WORDS = 32u;

struct KRec {
    uint flags, K, Kp;
    float top_p, inv_t, rep, inv_rep, freq, pres, lip;
    uint nD;
    uint did[7], dmul[7];
};

KRec krec_load(uint64_t samp, uint c, uint stride) {
    KRec r;
    RoU32 p = RUE_PTR(RoU32, samp, KREC_OFF + c * stride);
    r.flags = p.v[0]; r.K = min(p.v[1], 32u); r.Kp = min(p.v[2], 32u);   // clamped: a stale record must not make a loop long
    r.top_p = uintBitsToFloat(p.v[3]); r.inv_t = uintBitsToFloat(p.v[4]);
    r.rep = uintBitsToFloat(p.v[5]); r.inv_rep = uintBitsToFloat(p.v[6]); r.freq = uintBitsToFloat(p.v[7]); r.pres = uintBitsToFloat(p.v[8]);
    r.lip = uintBitsToFloat(p.v[9]);
    r.nD = min(p.v[10], 7u);
    for (uint i = 0u; i < 7u; i++) { r.did[i] = p.v[11u + i]; r.dmul[i] = p.v[18u + i]; }
    return r;
}

#endif
