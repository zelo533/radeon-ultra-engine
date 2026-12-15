// mv_epilogue.glsl: the per-row epilogue hook of the dense mat-vec kernels (mv_k.comp, mv_f.comp).
//
// EPILOGUE INCLUDE POINT. The kernel calls  mv_epilogue(mat, row, col, v, yaddr)  once per (row, column) from the lane that
// holds the fully reduced row value v:
//   mat   index of the matrix inside the dispatch's table (0 for a single matrix)
//   row   row index inside that matrix
//   col   column 0..COLS-1
//   v     the dot product (float, the same bits for any COLS)
//   yaddr byte address where the default store puts v: matrix output base + slot offset of this column + row * 4. The slot
//         is c * ystride, or ((pos + c) mod ring_len) * ystride when ring_len != 0 (the position-chosen ring slot, DESIGN 8.2;
//         `pos` comes from the push constants until the step buffer exists)
// A kernel replaces the body (for example: residual write-back R[s][i] += v * inj_s) or defines MV_EPILOGUE_CUSTOM before the
// include to take over completely. The hook must not use barriers (lanes of one row group may be inactive).
#ifndef RUE_MV_EPILOGUE_GLSL
#define RUE_MV_EPILOGUE_GLSL
#ifndef MV_EPILOGUE_CUSTOM
void mv_epilogue(uint mat, uint row, uint col, float v, uint64_t yaddr) {
    RwF32(yaddr).v[0] = v;
}
#endif

// ---- residual write-back (hc_write) epilogue, the form used by mv_k.comp and dec_iq_mv.comp when they define MV_EPILOGUE_HCW ----------
// R[s][i] = fma(y, w[s], R[s][i]), w[s] = 2 sigmoid(lo_raw[256 + s] / 4): include/hc_write.glsl, so the same bits as the stand-alone hc_write
// kernel (hc_write.comp). `lo` is the address of lo_raw of the column; stream s = 0..3.
#ifdef MV_EPILOGUE_HCW
#include "hc_write.glsl"
float mv_hcw_raw(uint64_t lo, uint s) { return RoF32(lo).v[256u + s]; }
float mv_hcw_weight(uint64_t lo, uint s) { return hc_inject_weight(mv_hcw_raw(lo, s)); }
#endif
#endif
