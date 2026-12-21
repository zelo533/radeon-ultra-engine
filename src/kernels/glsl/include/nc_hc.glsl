// nc_hc.glsl: the arithmetic of the Mistral 5 Nano (nemochonk) hyper-connection streams, as functions for nc_hc_read.comp and
// the residual-write epilogue of nc_mv_k.comp. The CPU model of every function is src/ref/nc_ops.cpp (hc_read, hc_write, rms_norm),
// which mirrors llama.cpp's graph (nemochonk.cpp build_trunk) operation by operation.
//
// STREAM LAYOUT (rue's choice; ggml interleaves, the GPU does not): PLANAR, per column c, stream s, element e (N = 3072 elements per stream):
//     float R[c * rcs + s * N + e]        rcs = floats between columns (>= 3 N; 3 N for a dense window of columns)
// Three streams, no padding, f32. Whatever writes the first streams (the embedding step) and whatever reads the last (hc_head_read) must use it.
//
// WEIGHTS (all f32, constant per layer, as the converter wrote them: convert_hf_to_gguf nemochonk.py modify_tensors)
//     read_w[3]   = sigmoid(read_logit)               hc_{attn,ffn,moe,head}_read
//     write_w[3]  = 2 * sigmoid(write_logit)          hc_{attn,ffn}_write
//     mix[3][3]   = diag(1 - 0.1 * sigmoid(-retention_logit)), row-major as ggml's {3,3} tensor (mix[s*3 + j]); a DIAGONAL matrix by construction
//
// read :  sum[e] = fma(r2, s2[e], fma(r1, s1[e], r0 * s0[e]))                       (ggml_vec_dot_f32 of 3 elements: three fused steps)
//         x[e]   = (sum[e] * scale) * gamma[e],  scale = 1 / sqrtf(mean(sum^2) + eps), mean taken from a DOUBLE sum of float products
// write:  new_s[e] = a_s + w_s * u[e]   with a_s = dot(mix row s, stream e) (a fused chain, or m_ss * s_s for the diagonal) and the product w_s * u
//         ROUNDED before the add (ggml runs two matrix products and a ggml_add: no fused multiply-add across them)
#ifndef RUE_NC_HC_GLSL
#define RUE_NC_HC_GLSL
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require

// The first product is `precise` (rounded, never fused): with two inexact products in the first add the compiler may fuse either one
// (measured: it made the sum differ from ggml's by an ulp now and then); the other two steps are then the only fusable ones.
float nc_hc_read_elem(float r0, float r1, float r2, float s0, float s1, float s2) {
    precise float p0 = r0 * s0;
    return fma(r2, s2, fma(r1, s1, p0));
}

// dot of one row of the mix matrix with the three streams of an element: ggml_vec_dot_f32 with n = 3
float nc_hcw_mix_row(float m0, float m1, float m2, float s0, float s1, float s2) {
    precise float p0 = m0 * s0;
    return fma(m2, s2, fma(m1, s1, p0));
}

// a + w * u with the product rounded first. `precise` keeps the compiler from fusing the add with the multiply; it is declared inside this
// function on purpose: it propagates backwards only through THIS function's operations (a, w, u are parameters), so the fused chains that
// produced a and u elsewhere keep their fma (the same reason act32_div127 declares its own precise variables).
float nc_hcw_elem(float a, float w, float u) {
    precise float b = w * u;
    precise float n = a + b;
    return n;
}

// ---- double-float accumulation (the GPU has no f64 here: ggml sums squares in a double) -----------------------------------------------
// (hi, lo) represents hi + lo to about 2^-46 relative. nc_df_add adds a float exactly (TwoSum) into it, nc_df_merge adds another pair.
void nc_df_add(inout float hi, inout float lo, float p) {
    precise float s = hi + p;
    precise float bb = s - hi;
    precise float err = (hi - (s - bb)) + (p - bb);
    precise float l2 = lo + err;
    hi = s;
    lo = l2;
}
void nc_df_merge(inout float hi, inout float lo, float h2, float l2) {
    precise float s = hi + h2;
    precise float bb = s - hi;
    precise float e = (hi - (s - bb)) + (h2 - bb);
    precise float t = (lo + l2) + e;
    precise float hh = s + t;
    precise float ll = t - (hh - s);
    hi = hh;
    lo = ll;
}

// ggml's  mean = (float)(sum_double / n);  scale = 1.0f / sqrtf(mean + eps)  from a double-float sum (hi, lo) and n as a float.
// Division, sqrt and reciprocal of the GPU are within an ulp; each is followed by one Markstein correction step so the results are the
// correctly rounded ones except for inputs within about 2^-45 relative of a rounding tie.
// Called by every lane of a WAVE with wave-uniform arguments, and `z` = 0 that the compiler cannot know (the host guarantees pc.rcs < 2^31:
// pass pc.rcs >> 31). nc_hide() is a lane shuffle with that index: an identity the optimiser cannot see through. It is needed twice over.
// RADV's NIR treats float arithmetic without `precise` as associative and folds the correction terms away (measured: (hi / n) * n - hi and
// sqrt(v) * sqrt(v) - v became 0), and `precise` unfuses the fma the corrections need. And a value known to be wave-uniform lives in a
// scalar register, where the compiler has no fma and emits s_mul + s_sub (measured: two roundings); the shuffle keeps it in a vector register.
float nc_hide(float x, uint z) { return subgroupShuffle(x, gl_SubgroupInvocationID | z); }

float nc_rms_scale(float hi, float lo, float nf, float eps, uint z) {
    float m0 = nc_hide(hi / nf, z);
    float r1 = nc_hide(fma(-m0, nf, hi), z);                  // exact residual of the quotient
    float mean = m0 + (r1 + lo) / nf;
    float v = mean + eps;
    float s0 = nc_hide(sqrt(v), z);
    float e0 = fma(-s0, s0, v);                               // exact residual of the root
    float s = nc_hide(fma(e0, 0.5 / s0, s0), z);
    float r0 = nc_hide(1.0 / s, z);
    float e1 = fma(-s, r0, 1.0);
    return fma(e1, r0, r0);
}

// relu^2 with the soft clamp of build_relu_clamp:  t = tanhf(x * (1/limit)) * limit;  t = t > 0 ? t : 0;  return t * t
// (nc_ops relu2_clamp). x <= 0 and NaN give 0. The argument of tanh is capped at 10 (tanh(10) rounds to 1.0f): a hardware tanh built
// from exp must not see a huge argument.
float nc_relu2(float x, float limit, float inv_limit) {
    float t = tanh(min(x * inv_limit, 10.0)) * limit;
    t = (t > 0.0) ? t : 0.0;
    return t * t;
}

#endif
