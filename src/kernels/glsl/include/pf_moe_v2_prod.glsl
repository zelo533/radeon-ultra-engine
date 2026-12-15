// pf_moe_v2_prod.glsl: the products of ONE chunk (NSB sub-blocks) for a wave that has PF2_NJ valid token tiles (1 .. PF2_NTM). Included INSIDE the K loop of
// pf_moe_v2.glsl (textually, several times with different PF2_NJ: the uniform branch on the number of valid tiles of the item selects one copy, so a tile that
// holds no token of the item is not computed and no branch sits around a single matrix instruction). Uses the locals of main(): b, c, tt0, lm, ln, accf, acci,
// sa, sw, swm, sad4.
{
  [[unroll]] for (uint sbl = 0u; sbl < NSB; sbl++) {
#if PF_PER16
    const uint NGRP = 2u, KPG = 1u;                                 // one scale per 16 weights: an epilogue per k16 step
#else
    const uint NGRP = 1u, KPG = 2u;                                 // one scale per 32 weights: two k16 steps, one epilogue
#endif
    // activation scales of this sub-block for the wave's tiles: 8 floats per tile (token 2e + lm of the tile)
    vec4 dsv[PF2_NJ * 2u];
    [[unroll]] for (uint j = 0u; j < PF2_NJ; j++) {
        dsv[j * 2u] = sad4[b][PF2_SADV(sbl, tt0 + j, lm, 0u)];
        dsv[j * 2u + 1u] = sad4[b][PF2_SADV(sbl, tt0 + j, lm, 1u)];
    }
    [[unroll]] for (uint grp = 0u; grp < NGRP; grp++) {
      PF2_MAT(int32_t, gl_MatrixUseAccumulator) D[PF2_NWM * PF2_NJ];
#if (PF_CTRL & 4) != 0
      [[unroll]] for (uint q = 0u; q < PF2_NWM * PF2_NJ; q++) D[q] = PF2_MAT(int32_t, gl_MatrixUseAccumulator)(int(n + c + sbl + q));
#else
      [[unroll]] for (uint kk = 0u; kk < KPG; kk++) {
        PF2_MAT(int8_t, gl_MatrixUseA) A[PF2_NJ];
        PF2_MAT(int8_t, gl_MatrixUseB) B[PF2_NWM];
        const uint kidx = grp * KPG + kk;
        [[unroll]] for (uint j = 0u; j < PF2_NJ; j++)
#if PF_LAY
          coopMatLoad(A[j], sa[b], (sbl * 2u + kidx) * PPA + (tt0 + j) * 16u, 1u, gl_CooperativeMatrixLayoutRowMajor);
#else
          coopMatLoad(A[j], sa[b], (tt0 + j) * 16u * RS + sbl * 2u + kidx, RS, gl_CooperativeMatrixLayoutRowMajor);
#endif
        [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
#if PF_LAY
          if (i < NWT) coopMatLoad(B[i], sw[b], (sbl * 2u + kidx) * PPW + PF2_WTROW(i), 1u, gl_CooperativeMatrixLayoutColumnMajor);
#else
          if (i < NWT) coopMatLoad(B[i], sw[b], PF2_WTROW(i) * RS + sbl * 2u + kidx, RS, gl_CooperativeMatrixLayoutColumnMajor);
#endif
#if (PF_CTRL & 2) != 0
        [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
          [[unroll]] for (uint j = 0u; j < PF2_NJ; j++)
            if (i < NWT) acci[i * PF2_NTM + j] = coopMatMulAdd(A[j], B[i], acci[i * PF2_NTM + j]);
#else
        [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
          [[unroll]] for (uint j = 0u; j < PF2_NJ; j++)
            if (i < NWT) {
              if (kk == 0u) D[i * PF2_NJ + j] = coopMatMulAdd(A[j], B[i], PF2_MAT(int32_t, gl_MatrixUseAccumulator)(0));
              else D[i * PF2_NJ + j] = coopMatMulAdd(A[j], B[i], D[i * PF2_NJ + j]);
            }
#endif
      }
#endif
#if (PF_CTRL & 2) != 0
#if (PF_CTRL & 4) != 0
      [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
        [[unroll]] for (uint j = 0u; j < PF2_NJ; j++)
          if (i < NWT) acci[i * PF2_NTM + j] = acci[i * PF2_NTM + j] + D[i * PF2_NJ + j];
#endif
#else
      float wsc[PF2_NWM];
      [[unroll]] for (uint i = 0u; i < PF2_NWM; i++) {
        wsc[i] = 0.0;
        if (i < NWT) {
#if PF_PER16
          const uvec2 wm = swm[b][(PF2_WTROW(i) + ln) * NSB + sbl];
          wsc[i] = uintBitsToFloat(wm.x) * float(bitfieldExtract(int(wm.y), int(16u * grp), 16));
#elif PF_LAY
          wsc[i] = swm[b][(PF2_WTROW(i) + ln) * NSB + sbl];
#else
          wsc[i] = uintBitsToFloat(swm[b][(PF2_WTROW(i) + ln) * NSB + sbl].x);
#endif
        }
      }
      [[unroll]] for (uint i = 0u; i < PF2_NWM; i++)
        [[unroll]] for (uint j = 0u; j < PF2_NJ; j++)
          if (i < NWT)
            [[unroll]] for (uint e = 0u; e < 8u; e++)
              accf[i * PF2_NTM + j][e] = fma(float(D[i * PF2_NJ + j][e]), wsc[i] * dsv[j * 2u + (e >> 2)][e & 3u], accf[i * PF2_NTM + j][e]);
#endif
    }
  }
}
