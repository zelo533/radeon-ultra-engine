// top8.glsl: redundant top-8 selection over 256 router logits, one wave32 (docs/DESIGN.md 5.5, DESIGN-windows 4.2).
//
//
//   Needs: GL_KHR_shader_subgroup_basic/arithmetic/ballot/shuffle, a wave32 (gl_SubgroupSize == 32), and a call that is
//   uniform over the whole subgroup.
//   top8_select(lv, nr, ids, vals): lv = the lane's logits 8*lane .. 8*lane+7 (the router vector in index order).
//     Runs nr (1..8) rounds. After it ids[r] / vals[r] (r < nr) hold the r-th ranked index and its logit, the same in
//     every lane.
//   top8_weights(vals, w): w[j] = softmax over the 8 selected logits; this equals softmax over all 256 renormalised over
//     the top 8, the "norm_topk_prob" weights of the model (docs/MODEL.md 4.8; expert_weights_scale is unused).
//
// Rules (tested by kernels top8_test on random, tied, all-equal, NaN and infinite inputs):
//   * order: descending logit; equal logits: LOWEST index first.
//   * NaN is treated as -infinity (never selected before a finite logit; among themselves and -inf: lowest index first).
//   * the weights are computed from d_j = (vals[j] == vals[0]) ? 0 : vals[j] - vals[0], so +-inf and all-equal inputs
//     give finite weights: all logits -inf (or NaN) -> 1/8 each; k logits +inf -> 1/k for those, 0 for the others.
//   * the sum over the 8 terms is taken in rank order j = 0..7 (fixed order, same result for every caller).
#ifndef TOP8_GLSL
#define TOP8_GLSL

#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

void top8_select(float lv[8], uint nr, out uint ids[8], out float vals[8]) {
    const uint lane = gl_SubgroupInvocationID;
    const float NEG = uintBitsToFloat(0xFF800000u);   // -inf
    [[unroll]] for (uint i = 0u; i < 8u; i++) {
        ids[i] = 0u;
        vals[i] = NEG;
        if (isnan(lv[i])) lv[i] = NEG;
    }
    uint taken = 0u;
    [[unroll]] for (uint r = 0u; r < 8u; r++) {
        if (r < nr) {
            float best = NEG;
            uint bi = 8u;
            [[unroll]] for (uint i = 0u; i < 8u; i++) {
                bool free_i = ((taken >> i) & 1u) == 0u;
                if (free_i && (bi == 8u || lv[i] > best)) { best = lv[i]; bi = i; }
            }
            bool valid = bi != 8u;
            float gmax = subgroupMax(valid ? best : NEG);
            uvec4 bal = subgroupBallot(valid && best == gmax);
            uint win = subgroupBallotFindLSB(bal);
            uint wbi = subgroupShuffle(bi, win);
            ids[r] = 8u * win + wbi;
            vals[r] = gmax;
            if (lane == win) taken |= 1u << bi;
        }
    }
}

void top8_weights(const float vals[8], out float w[8]) {
    float e[8];
    float sum = 0.0;
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        float d = vals[j] == vals[0] ? 0.0 : vals[j] - vals[0];
        e[j] = exp(d);
        sum += e[j];
    }
    [[unroll]] for (uint j = 0u; j < 8u; j++) w[j] = e[j] / sum;
}

#endif
