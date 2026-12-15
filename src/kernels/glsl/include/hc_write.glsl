// hc_write as include functions (docs/MODEL.md 4.3, DESIGN 5.2 G5 / 5.5 F5): for the epilogues of the kernels that produce
// the block output y (mv_ssm_out, mv_attn_out, moe_down) and for the stand-alone kernel hc_write.comp.
//   w[s]     = 2 * sigmoid(inj_raw[s] / 4)          inj_raw = lo_raw[256 + s] of hc_down (not yet scaled by 1/4)
//   R'[s][i] = R[s][i] + y[i] * w[s]                 (one fma: y * w + R, a single rounding)
// The caller loops over the 4 streams (or the 4 stream rows of its lane) and over columns with constant bounds.
#ifndef RUE_HC_WRITE_GLSL
#define RUE_HC_WRITE_GLSL
#include "hc_common.glsl"

float hc_inject_weight(float inj_raw) { return 2.0 * hc_sigmoid(inj_raw * 0.25); }
float hc_write_elem(float r, float y, float w) { return fma(y, w, r); }
vec4 hc_write_vec4(vec4 r, vec4 y, float w) { return vec4(fma(y.x, w, r.x), fma(y.y, w, r.y), fma(y.z, w, r.z), fma(y.w, w, r.w)); }
#endif
