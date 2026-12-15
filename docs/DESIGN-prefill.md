> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# DESIGN: prompt reading (prefill) on the matrix cores (extends DESIGN.md)

Status: design v1, 2026-12-12. Nothing here is implemented. Tags as in DESIGN.md: **[M]** measured on this card on
2026-12-12 (report named), **[S]** read in source or a document, **[C]** computed (script in
the working files are not part of this repository), **[A]** an assumption that an experiment in section 11 must confirm.
Layouts, activation formats (R, P, x, act32), kernel names and the stage vocabulary are those of `docs/DESIGN.md`.

## 0. Summary

Goal: **5,000+ tok/s** prompt reading on the RX 7900 XT with our file (prompt tokens / time to first token on the 7.8K and 37K
prompts of `rue-speed`). Measured today on this card and file [M]: AMD-Engine (patched) 4,290 / 4,213 at 2,048-token chunks **in its `--prefill f16` mode (one f16 product); its `split` mode, which upstream describes as the more exact form, was not measured here (upstream's own figure for it is 2,500 - 2,750 on an RX 7900 XTX with earlier kernels)**;
Citron 3,360 / 2,940 (3,780 at 37K with a forced 4,096 batch); Strata 2,000 / 1,985 (3,290 at 32K chunks); llama.cpp 2,830 (pp2048).

Per prompt token the model does **5.62 GFLOP** (2.81 GMAC; 8 of 256 experts, head only on the last token) [C, from `docs/data/qwen4-tensors.tsv`]:
97 % of it is in matrices whose weights are integers times a scale (Q8_0, K-quants, IQ types) and 3 % in BF16/F32 matrices.
5,000 tok/s is 28 TFLOPS of useful work, 27 % of the card's 103 TFLOPS / 103 TOPS peak, but the kernels around the matrix products
(attention, scan, residual traffic, MoE bookkeeping) also have to fit in the same 200 us per token.

The design in six decisions:

1. **int8 x int8 -> int32 on the matrix cores, one product per useful multiply** (`v_wmma_i32_16x16x16_iu8` through
   `VK_KHR_cooperative_matrix`). Activations are the *same act32 int8 blocks decode uses* (DESIGN 4), weights are decoded from the
   LTL layout straight to int8 in LDS; the int32 sums are exact, the float scale is applied per 32-weight sub-block (per 16 for
   Q6_K and some IQ2) in an epilogue. This is the number format of decode: prefill and decode differ only in float summation order.
   The alternative that every other engine on this card uses (f16 operands, 2-3 products for accuracy) costs 2-3x the matrix time
   and 5-10x the expert weight decode (section 2).
2. **Chunks of 2,048 tokens** (workspace 0.26 GiB), experts grouped by expert inside the chunk (64 pairs per expert on average) (section 4).
3. **Chunked Gated DeltaNet scan** in two kernels (parallel intra-chunk phase, serial state phase) over 64-token sub-chunks aligned to absolute positions,
   so the result does not depend on the chunk size (section 5).
4. **Attention on matrix cores with a query tile of 16 rows x 8 heads sharing every K/V tile**, dense up to 2051 positions, then the indexer's block selection with the
   union of the 16 rows' selections (section 6). AMD-Engine spends 17 % of its prefill on attention because every query re-reads its own selected keys [S AMD-Engine source].
5. Host pipeline for the n-gram rows (32,768 gathers per chunk) one chunk ahead (section 7).
6. **Per-type decision** between int8 matrix cores and packed dot products (section 3.3): matrix cores for Q8_0, K-quants, IQ4_XS, and for the IQ3/IQ2 experts *only if* experiment P2
   shows the tile kernel beats the `dotPacked4x8` tile kernel at 64 tokens per expert.

Budget [C] (section 9): expected **5,300 tok/s** (188 us per token), pessimistic 3,600, optimistic 7,400. 5,000 needs the int8 GEMMs to average
**42 TOPS (41 % of peak)** if the non-matrix work is held to 58 us per token; at the pessimistic non-matrix cost it needs 64 TOPS. The two things that decide it are
the effective int8 matrix-core rate on our shapes (experiment P1) and the non-matrix kernels (P4, P5, P6). If the int8 epilogue turns out expensive, the fallback is an f16 two-product path at about 4,000 tok/s if the non-matrix work reaches this budget (section 2.4; AMD's exact mode measures 2,500 - 2,750 today with 135 us of non-matrix work).

## 1. The chunk pipeline

Chunk-major: a chunk of T = 2,048 tokens goes through all 40 blocks before the next chunk (state and K/V order). Per block, stages (each a dispatch, barrier-separated unless noted):

**GDN block (30)**: `hc_norm_quant` (R -> xn int8 act32 `[T][8192]` + `rinv`; reads 32 KB, writes 8.7 KB per token) -> `hc_down` GEMM (260 x 8192, split-K 4, epilogue `silu(. / 4)` and act32 of the 256 `lo` values) -> `hc_up` GEMM (8192 x 256; the 4 stream rows of 16 columns in one workgroup; epilogue `x_i = 1/4 sum_s sigmoid(G) xn`, writes `x` f32 and act32) -> `qkvz` GEMM (12288 x 2048, raw output f16 `[T][12288]`) || `ba` GEMM (64 x 2048, float) -> `gdn_scan_A`, `gdn_scan_B` (5) -> `gdn_gnorm_quant` (gated RMS norm, sigmoid(z), act32 of 4096) -> `ssm_out` GEMM (2048 x 4096, epilogue `hc_write`: `R += y inj`) .
**QSA block (10)**: HC read as above -> `q` GEMM (8192 x 2048) || `kvi` float GEMM (k, v, idx_k, idx_q: 1152 + 512 rows) -> `kv_prep` (k/q RMSNorm + RoPE, K/V cache write in the cache format, raw index keys) -> `pool_idx` -> `idx_score` -> `idx_select` -> `attn_flash` (6) -> `attn_gate_quant` (`* sigmoid(gate)`, act32) -> `attn_out` GEMM (+`hc_write`).
**FFN (all 40)**: HC read -> `router` GEMM (256 x 2048 float) || `shared_gu` GEMM (1024 x 2048 Q8_0, epilogue SwiGLU + act32) -> `top8` -> `moe_sort` -> `moe_gu` grouped GEMM (1024 x 2048 per expert, SwiGLU + act32 epilogue) -> `moe_down` grouped GEMM (2048 x 512 per expert, epilogue `w_s * y`, written to `pair[token][slot]`) || `shared_down` -> `moe_combine` (per token: `sum_s pair[token][s]` in slot order + `sigmoid(sg) * shared`, `hc_write`).
**Start/PLE/end**: `embed` (gather BF16 row to the four streams), block 1 PLE (section 7), after block 39 only the last row of the last chunk goes through the final HC mixer and the head (DESIGN 6.1, full Q6_K: 0.55 ms once).

About 20 dispatches per block, 800 per chunk (about 1 us each: 0.8 ms of 380 ms).

### 1.1 Workspace and chunk size [C]

Bytes per token: R 32 KB; x 8 KB + act32 2.8 KB; xn 8.7 KB; GDN: qkvz raw 24 KB (f16) or 48 KB (f32), o 16 KB; QSA: q 32 KB (f32) k/v/idx 12 KB, attention out 16 KB; MoE: pair outputs 64 KB (8 slots x 2048 f32; materialised so the combine is deterministic and in slot order), hidden act32 4.9 KB, shared 8 KB.
Phases alias each other. Peak = R + max(GDN, MoE, QSA phase) + small: **T = 1,024: 131 MiB, T = 2,048: 262 MiB, T = 3,072: 394 MiB, T = 4,096: 525 MiB**; plus 4.4 MB of n-gram rows, the tap ring (40 KB x 2,048 = 80 MB for DFlash2 injection, see 7.4), sort scratch (T x 8 x 16 B). Against DESIGN 2's reserve of 0.6 GiB: 2,048 fits with margin, 4,096 fits only without the GPU embedding table and with Q8 KV. AMD-Engine uses 419 MiB at 2,048 (f16 tiles) [M AMD-Engine source].

Chunk size trades the fixed per-chunk cost (every expert weight decoded and read once per chunk) against workspace and cache fit: weight bytes per chunk 15.1 GB = 19 ms at 791 GB/s = **9.3 us/token at T = 2,048, 4.7 at 4,096, 18.6 at 1,024** (a floor, overlapped with matrix work when the kernels are compute-bound; compute-bound needs >= about 48 tokens per expert, so T >= 1,536). AMD measured +9-13 % from 1,024 -> 2,048 and a predicted +5-6 % more at 4,096 [S AMD-Engine source]; Strata reads 3,290 at 32K chunks against 1,985 at 4,096 on this card [M Strata measurements] (and +34 % for 8,192 vs 4,096 on an R9700 [S]); Citron's 4,096 batch helps the 37K prompt (3,778 vs 2,943) and hurts the 8K one (1,534 vs 3,356) [M Citron source]. The R array (64 MiB at 2,048, f32 4 x 2,048 per token) also fits the 80 MB Infinity Cache; at 4,096 it does not [A]. **Default 2,048; P6 measures 1,536 / 2,048 / 3,072 / 4,096 on whole layers.** The sub-chunk grid of the scan is aligned to absolute positions (section 5) and the PLE/pooled-key/ring rules of section 7 do not depend on T, so any T that is a multiple of 64 gives the same state (test `prefill.chunk_invariance`).

## 2. Number format

### 2.1 What the other engines do and why it costs them

AMD-Engine splits operands into f16 hi + lo: three products per useful multiply for dense matrices, two for experts; its measured progress (2,619 tok/s at 1,024-token chunks on the XTX, 4,290 on our file and card at 2,048-token chunks with one f16 product) came from chunk size and fewer products [S AMD-Engine source and documentation; M AMD-Engine source]. Its dense GEMM sustains 46 TMAC/s = 92 TFLOPS on a 7900 XTX (75 % of 122.9) and is at "99 % of the kernel form's peak"; products are 40-44 % of a 1,024-token chunk, **the rest (56-60 %) is everything else**. A single f16 product fails its quality gate (worst KL 0.55, a 1.61-logit flip) and is what the 6,000 tok/s ROCm fork uses under a looser gate [S]. Citron decodes weights to f16 *scaled* in LDS (one rounding of weight x scale) and runs the f16 matrix op [S `qwen4_routed_wmma.comp`]; its decode cost per weight is the larger part of its 3,300 tok/s.
Weight decode at about 20 lane-cycles per weight (AMD's ablation: decode arithmetic and LDS stores 52 ms of 71 ms fixed per 1,024-token chunk for IQ4_XS/Q4_K [S]) means 31.5 G expert weights per chunk x 20 / 12.9 T lane-cycles/s = **49 ms per chunk (24 us/token at T = 2,048)** for the f16 form.

### 2.2 The int8 form

For a quantised matrix `W` (rows i, sub-blocks b of 32 along K): `w[i][k] = d_i,b * q[i][k]` with `q` an integer representable in int8 (and `d_i,b` = super-block `d` x integer sub-scale, plus a `min` term for Q4_K/Q5_K handled by the activation block sums as in decode, DESIGN 3.2). Activations `a[t][k] = da_t,b * qa[t][k]`, `qa` int8 (act32, DESIGN 4). Then
`y[t][i] = sum_b (d_i,b * da_t,b) * (sum_{k in b} q[i][k] * qa[t][k])`: the inner sum is exact in int32 and is **bit-for-bit what decode computes**; only the order of the outer float sum differs (decode: lane tree; prefill: sequential in b). So the prefill GEMMs are "E1 against decode" (documented float reordering) and the chunked scan and attention are what differ in more than rounding order.
Per-type integer ranges [C from DESIGN 3.2 / ggml-common.h]: Q8_0 int8; Q4_K u4 and Q5_K u5 (min term separate); Q6_K int6 (scale per 16, int8); IQ4_XS codebook int8 (-127..113); IQ3_S/IQ3_XXS `+-{1,3,...,15}` x grid and `+-{4,12,...,62}`: int8; IQ2_*: grid magnitudes with signs, int8; IQ1_M ternary grid with a delta of 1/8: store 8x the value as int8 `{+-7,+-9,+-1,...}` (all in int8) with the factor 1/8 in the scale. **Every type in the file has an exact int8 form.**

### 2.3 Matrix-core instruction facts used

`v_wmma_i32_16x16x16_iu8`: 16x16x16 only (K = 16 per instruction); this driver offers f16 -> f16/f32 and int8 -> int32 with mixed signedness (12 int8 combinations, no bf16/fp8/int4) [S RDNA3 documentation (b)]; operands A/B are 16 elements per lane replicated across the lane halves (so a coopMatLoad reads each element twice); C/D take 8 VGPRs per lane in wave32 and 4 in wave64; peak 103 TOPS on the XT, "the same ops/cycle as f16" [S]. Independent GEMM measurements on gfx1100: INT8 75 TOP/s against BF16 85 TFLOP/s [S AMD-Engine documentation]; hand-written f16 GEMMs reach 75 - 99 TFLOPS on a 7900 XTX, hipBLASLt 57 - 94 [S AMD-Engine documentation]. Scaled to the XT (84 of 96 CUs, boost 2.4 vs 2.5 GHz) the best int8 rate to expect on a large square GEMM is about **63 TOPS**; with our shapes and the scale epilogue 35 - 60 (46 assumed) [A]. Citron measured that RADV forces coopmat shaders to wave64 and that forcing wave32 was slower for prompt projections (4.55 s vs 5.90 s over a 64K prefill) [M]; the default is wave64 here (P1 compares).
Pipelining matters: our own spike measured an int8 coop kernel on 12288 x 2048 at 152 us with loads one step at a time and **46 us with the loads of 8 k-steps issued before the products (3.3x)**, still 69 % of the bandwidth roofline; a naive coop kernel is 1.5x slower than 8 dp4a mat-vec dispatches [M spike/bw].

### 2.4 Why not f16 products, and the fallback

For the matrices that carry an exact integer weight, an f16 matrix op with *scale applied after* needs the activation in two f16 pieces (hi/lo) to keep 22 bits (AMD's "two-product X1 form"): 2 x 5.46 GOP = 10.9 GFLOP per token, 146 us at 75 TFLOPS achieved, 182 at 60: that is **most of the whole budget** and leaves 4,000 tok/s at best. Int8 with quantised activations is one product at 5.46 GOP: 119 us at the assumed 46 TOPS. The price of int8 is the quantisation of activations to act32, the same noise decode already has (llama.cpp's own MMQ path quantises activations to Q8_1/Q8_K). Gate: mean KL <= 1e-3 and top-1 >= 99 % against llama.cpp's f16 on 4K teacher-forced tokens (DESIGN 8.4 T2) for the full prefill path.
**Fallback "B-form"** (kept as the P1/P2 alternative): for types whose integer sub-scale times the weight integer fits an f16 exactly (Q4_K 15 x 63 = 945, Q5_K 31 x 63 = 1,953, IQ3_S 15 x 31 = 465, IQ3_XXS, IQ2_*; **not** Q6_K (13 bits), IQ4_XS (12 bits), Q8_0 (fp16 scale only)), pre-multiply `q * sc` into an f16 weight tile and use activations with a single scale per 256 (Q8_K style); the matrix op is f16 x f16 -> f32 and the float epilogue runs once per 256 k instead of once per 32. Same peak rate as int8, no per-32 epilogue, but 2 B per weight in LDS and about 2 more ALU ops per weight to decode.

## 3. GEMM kernels

### 3.1 Dense GEMM shapes (T = 2,048 tokens; weights [M rows][K], tokens as the N dimension) [C]

| matrix | blocks | M x K | GMAC per chunk | note |
|---|---|---|---:|---|
| `qkvz` | 30 | 12,288 x 2,048 | 1,546 | Q5_K 17, IQ4_XS 6, Q4_K 4, Q6_K 3 layers |
| `ssm_out` | 30 | 2,048 x 4,096 | 515 | Q5_K 15, Q6_K 7, Q4_K 4, Q8_0 3, IQ4_XS 1 |
| `attn_q` | 10 | 8,192 x 2,048 | 344 | mostly Q5_K |
| `attn_output` | 10 | 2,048 x 4,096 | 172 | |
| HC down+inject | 80 | 260 x 8,192 | 349 | Q8_0, tall K, few rows: split-K 4 |
| HC up | 80 | 8,192 x 256 | 343 | Q8_0, K = 256 (8 k-steps): epilogue-bound, weights 2.2 MB |
| shared experts | 40 x 3 | 1,024 x 2,048 (gate+up), 2,048 x 512 | 258 | Q8_0 |
| routed experts | 40 x 256 | per expert 1,024 x 2,048 and 2,048 x 512 | 2,062 | grouped, section 4 |
| float class | | router 256 x 2,048 (F32), `k`,`v`,`idx`,`ba`,PLE (BF16) | 164 | section 3.5 |
| **total** | | | **5,753** | = 2.81 GMAC per token |

### 3.2 Dense int8 kernel (A-form)

- Workgroup tile 128 (weight rows) x 128 (tokens), K step 64: LDS holds an int8 A tile 128 x 64 (8 KB) and an int8 B tile 128 x 64 (8 KB) per stage, **3 stages** (48 KB < the 64 KB LDS limit) for software pipelining (cp-style: global loads of stage s+2 issued before the products of stage s, registers staging). 8 waves (wave64) of 64 lanes; each wave owns a 64 x 32 accumulator block = 4 x 2 WMMA tiles = 8 int32 accumulator tiles (32 VGPR in wave64) plus the same number of float accumulators for the scaled running sum (32 VGPR): 64 accumulator VGPRs + operand fragments 24 + scales: about 120-160 VGPR, 2 waves per SIMD [A]. AMD's 4 x 4 form (16 f32 accumulators of 8 VGPR = 128 VGPR in wave32) peaks at 92 TFLOPS on the XTX [S AMD-Engine source]; the int8 form needs the second accumulator set, hence 4 x 2.
- **Scale epilogue per 32 k** (2 WMMA k-steps): `accf[i][j] += float(acci[i][j]) * (dw[row i][sb] * da[token j][sb])`, `acci` reset. Per lane per 2 WMMA: 8 convert + 8 multiply by the row scale (8 distinct rows per lane, from LDS/registers) + 8 fma with the column scale (one token per lane): about 24 VALU ops against 64 cycles of matrix issue. If the SIMD overlaps VALU with the matrix pipe the cost vanishes, if not it is 37 %: **P1 measures this first** (the number that sets whether int8 beats B-form). For per-16 scale types (Q6_K, IQ2_XS, IQ2_S, IQ1_M) the epilogue runs per WMMA: Q6_K is 16 % of the dense GDN/QSA matrix bytes; those matrices may take the B-form or the dp4a form (3.3).
- **Min term** of Q4_K/Q5_K: `y += -dmin * m_b * (sum_k qa)`: the activation block sums `s0, s1` of act32 give `sum qa` per 16; one rank-1 float update per sub-block per tile in the same epilogue (same cost class as the scale multiply).
- Weight decode: each wave reads its A rows' planes from the LTL layout (a lane-plane read gives 32 sub-blocks of one row; for a 128-row x 64-k tile the reads are 8-word segments per row: 32 B, half a cache line: fine because weights are read once per chunk, 9 us/token floor) and writes int8 to LDS with a padded stride (bank-conflict free for the replicated fragment loads). K-quants: nibble mask/shift; 2-4 ALU ops per 4 weights.
- B tile: act32 int8 `[token][k]` straight from global (already int8); `da`, sums in a small LDS array.
- Grid: x = token tiles, y = row tiles, z = K splits only for HC down; weights streamed once per token tile column: with 16 token tiles (T = 2,048 / 128) each weight tile is re-read 16 times from L2/IC (a 12,288 x 2,048 Q5_K matrix is 17 MB: in the 80 MB Infinity Cache after the first read): order the grid so row tiles run fastest [S AMD-Engine source, `XROWS`].
- Expected effective rate: 46 TOPS on average over the shapes of 3.1 (P1: a sweep of tile 64/128 x 64/128, stages 2/3, wave32/64, epilogue forms).

### 3.3 Per-type decision: matrix cores vs packed dot products

| type (tensors in the file, share of prefill MACs) | form | reason | decided by |
|---|---|---|---|
| Q8_0 (HC 12 %, shared experts 4.5 %, a few dense layers; about 18 % of MACs) | int8 WMMA, A-form | scale per 32 = fp16 `d`; decode is a plain copy; best case for the method | P1 |
| Q5_K, Q4_K (qkvz, ssm_out, attn_q, attn_output: about 29 % of MACs) | int8 WMMA A-form; B-form as the alternative | the min term is a cheap rank-1 update; B-form is exact (945 / 1,953) | P1 |
| IQ4_XS (13 % of the dense GDN/QSA matrices, and the routed down of 26 layers) | int8 WMMA A-form | codebook -> int8 by byte permute; AMD's NIR pass for the same lookup gave only -0.28 % of the whole prefill [S AMD-Engine documentation]: decode is not the bottleneck | P2 |
| Q6_K (16 % of the dense GDN/QSA matrices, 7 % of all MACs) | A-form with per-16 epilogue | 13 bits: no B-form | P1 |
| IQ3_S, IQ3_XXS (routed gate/up 34 layers, down 13) | int8 WMMA A-form **or** the `dotPacked4x8` tile kernel | the evidence is mixed: llama.cpp has no int8 matrix path for the LUT types (fp16 coopmat on dequantised tiles only [S llama.cpp source]) and its WMMA-MMQ PR shows IQ2_S/IQ2_XS 0.83-0.93x slower than the non-WMMA kernel at batch 16 and 256+ [S RDNA3 documentation verification]; Citron measured the integer-matrix routed IQ3_S gate/up at **25.2 ms against 13.1 ms for packed dot products at 512-token routing batches** (16 tokens per expert) and keeps `dotPacked4x8` for IQ3 [M Citron source]. Both results are at 16 tokens per expert; at T = 2,048 an expert has 64 pairs (mean), so the weight decode is amortised 4x better | **P2** |
| IQ2_XXS/XS/S, IQ1_M (6 layers' gate/up, 7 % of expert bytes) | whichever of the two the IQ3 result selects | small share | P2 |
| BF16 `k`, `v`, indexer `q`/`k`, `ba`, PLE; F32 router | f16 coopmat, activations split hi/lo (2 products), weights checked f16-exact; or fp32 vector | float class, 3 % of MACs | P7 |

The **dp4a tile kernel** (the alternative for IQ types): workgroup per (expert, 32 tokens), each lane decodes one weight sub-block (8 words) once and applies it to 4 tokens held in registers (a 4-column form of DESIGN 4.1 with LDS activations); throughput bound is the nominal dp4a rate (the same 103 TOPS as the matrix cores: 4 MACs per lane-op, 5,376 lanes x 2.4 GHz) with no accumulator-conversion epilogue, but 2x the operand traffic per MAC [C]; plausible 25 TMAC/s effective [A]. The pass rule in section 11 compares both at 16 / 32 / 64 / 128 tokens per expert.

### 3.4 HC shapes

`hc_down` (M = 260, K = 8,192): 17 row tiles x 16 token tiles, 512 k-steps each: split-K 4 (grid z), partial int32 -> float sums added in a fixed order by the consumer (the epilogue kernel `silu(. / 4)` + act32 reads 4 partials). `hc_up` (M = 8,192, K = 256): only 8 k-steps per tile, so the tile is epilogue-heavy; workgroup rows = the 4 streams x 16 columns (rows `s*2048 + i0 .. +15`), epilogue computes `x_i` as DESIGN H2. Both are 12 % of the MACs and the most likely under-performers (P3): K = 256 gives no latency hiding for the weight tile; mitigation: tile 64 rows x 256 tokens, weights held in registers for the whole K (8 k-steps x 4 tiles = 32 operand VGPR).

### 3.5 Float-class matrices

Router (F32 256 x 2,048): check at load that every F32 is a BF16 value (DESIGN 6.2: 16-bit storage if exact); f16 holds a bf16 value exactly unless the exponent is below -14 (error <= 6e-8 absolute: count and report). Activations `x` f32 -> hi + lo f16 (`lo = x - float(f16(x))`, exact to 22 bits), two products into one f32 accumulator, weights exact: 2 x 164 GMAC x 2 = 0.66 TFLOP per chunk = 8 us/token at 40 TFLOPS effective [C]. `k`, `v`, `idx_k`, `idx_q`, `ba` (BF16) the same. These keep float activations like decode (no act32), because their outputs go straight into K/V and index keys.

## 4. Routed experts

1. `top8`: per token the same function as decode (DESIGN 5.5 F4): top 8 of 256 logits, ties lowest index, weights `exp(l_s - l_max) / sum`.
2. `moe_sort`: stable counting sort of the T x 8 pairs by expert (histogram of 256 bins per workgroup partition, prefix over partitions, scatter in (expert, token) order, **no atomics in the placement** so order is deterministic); output `pair_token[T*8]`, `pair_slot`, `expert_start[257]` and a work-item list: for each expert groups of up to 128 pairs, each padded to a multiple of 16 (the matrix N tile): `items[(expert, first, count)]`. With 64 pairs per expert on average (T = 2,048) and a skewed distribution the padding is about 11 % [A]; experts with 0 pairs are skipped.
3. `moe_gu`: per work item and 64-row tile of the 1,024 (gate 512 + up 512 interleaved by 16 rows so one workgroup has both for the SwiGLU): A = decoded expert rows, B = act32 of the gathered tokens (`pair_token` indirection on the B-tile load), accumulate 2,048 k in int32, epilogue (per 32 k as 3.2) -> `g`, `u` -> `silu(g)*u` -> act32 of 32 hidden rows (the workgroup owns 32 hidden rows x all tiles' tokens, as DESIGN 5.5) -> `hid[pair][512]` (int8 + scales).
4. `moe_down`: item tile 64 rows of 2,048; K = 512 (16 sub-blocks: only 16 k-steps per tile: the weights 1.1 MB per expert are decoded once and applied to up to 128 pairs); epilogue multiplies by the routing weight `w_s` and writes `pair[token][slot][2048]` f32 (16 KB per pair read back by the combine).
5. Shared expert: an ordinary dense GEMM (Q8_0); `sigmoid(sg)` per token from a dot product with `ffn_gate_inp_shexp` in the float GEMM of the router.
6. `moe_combine`: `y = sum_{s=0..7} pair[token][s]` in slot order, `+ sigmoid(sg) * shared`, then `hc_write`.

Costs [C, A]: expert MACs 2,062 GMAC per chunk = 36 % of the matrix work; at the same 46 TOPS about 90 ms per chunk. Fixed weight decode per chunk: IQ3-class 1.25 ALU ops per weight plus LDS store: 3 lane-cycles per weight = 31.5 G x 3 / 12.9 T = **7 ms per chunk, 3.6 us/token** (against 49 ms for the f16 form). The weight stream is 13.1 GB = 16.6 ms per chunk, overlapped when each expert tile is compute-bound: at 64 pairs per expert a tile does 200 MMAC per 1.3 MB of weights (about 4 us at 50 TMAC/s against 1.7 us of weight read per CU share): compute-bound by 2.4x [C]; at 16 pairs per expert (T = 512) it is memory/decode-bound, which is why every engine's small chunks are slow. Imbalance: experts receive 5 - 300 pairs; items are dispatched as a queue from the largest to the smallest (the sort output is ordered by count descending with an indirection) so the tail is short [A].
Pair outputs 131 MiB at T = 2,048 are the largest workspace item (their write + read is 262 MB = 0.33 ms per layer, 13 ms per chunk = 6 us/token, counted in "MoE admin"); alternatives (f16 pair outputs, or a second grouped pass summing slots) are P8.

## 5. Gated DeltaNet chunked scan

The recurrence per value head h (32 heads, key heads `h mod 16`), state `S` (128 k x 128 v, f32), inputs per token t: `q_t, k_t` L2-normalised (eps 1e-6, DESIGN 5.2), `v_t`, `beta_t = sigmoid(b)`, log-decay `g_t = softplus(a + dt_bias) * ssm_a` (<= 0):
`S <- exp(g_t) S; d = beta_t (v_t - S^T k_t); S <- S + k_t d^T; o_t = S^T q_t / sqrt(128)`.

**Chunked form** [S HF `torch_chunk_gated_delta_rule` (chunk 64); llama.cpp `gated_delta_net_cm.comp` (chunk 16, bf16 hi/lo)]; sub-chunks of C = 64 tokens aligned to absolute positions 0, 64, 128, ...; inside a sub-chunk (t, i = 1..C): `b_t = sum_{j<=t} g_j`, `gamma_t = exp(b_t)`, `L[t][i] = beta_t (k_t . k_i) exp(b_t - b_i)` for i < t (strictly lower), `T = (I + L)^{-1}`, `A[t][i] = (q_t . k_i) exp(b_t - b_i)` for i <= t. With the incoming state `S`:
```
U     = T (beta .* V)                    [C x 128]       (new values)
W     = T (beta .* gamma .* K)           [C x 128]       (k_cumdecay)
V_new = U - W S                          [C x 128]
O     = (gamma .* Q) S + A V_new         [C x 128]       (Q already scaled by 1/sqrt(128))
S'    = exp(b_C) S + (K .* exp(b_C - b))^T V_new
```
This is exactly the sequential recurrence for all 64 tokens (no approximation); it differs only in float order. **Two kernels:**

- `gdn_scan_A` (parallel over head x sub-chunk: 32 x 32 = 1,024 jobs per 2,048-token chunk): reads q, k, v (the conv + silu + L2 norm of the `qkvz` output is done here on the fly from the raw f16 rows with the 3-row halo of the previous sub-chunk; the conv ring of DESIGN-windows 2 supplies the history at chunk start), `beta`, `g`; builds `L`, inverts `(I + L)` (blocked back-substitution over 16 x 16 diagonal blocks, matrix products for the off-diagonal blocks), forms `A`, `W`, `U`; writes `T`-applied products in f16 hi/lo: `U` (C x 128), `W` (C x 128), `A` (C x C), `exp(b)` vectors: about 40 KB per job = 40 MB per layer-chunk.
- `gdn_scan_B` (parallel over head x value-column block of 32: 128 workgroups; **serial over the 32 sub-chunks**): per sub-chunk `V_new = U_blk - W S_blk` (64 x 128 x 32), `O_blk = (gamma Q) S_blk + A V_new_blk`, `S_blk <- exp(b_C) S_blk + K~^T V_new_blk`; `S_blk` (128 x 32 f32 = 16 KB) stays in registers; reads Q, K per step (they are needed in the full 128 width: 32 KB f16 per step per workgroup); 4 value blocks per head read Q and K four times (L2). The final S is written to the state buffer at the chunk end (the same f32 layout as decode `[h][j][k]`, DESIGN 8.1). Output `o` f32 `[T][4096]` plus the per-head sum of squares for the gated norm.
- Precision: products that multiply the state use f16 hi/lo (3 products, 22 bits) with a power-of-two scale on `lo` (f16 range) as AMD's `f16split.glsl` does [S]; RADV exposes no bf16 coopmat, so llama.cpp's bf16 version [S gated_delta_net_cm.comp] does not transfer. Alternative for Phase B: f32 vector FMA (0.15 GFLOP per token = 7.7 us/token at 20 TFLOPS). P4 compares accuracy against the sequential f32 recurrence (T1) and time.
- FLOPs [C]: intra-chunk about 2 MMAC and state products 3 MMAC per head-sub-chunk: 0.154 GFLOP per token; the card does this in 8-12 us/token (9 us at 17 TFLOPS effective, hi/lo included); **budget 11 us/token** (expected), 20 pessimistic, 6 optimistic. Serial chain: 32 steps x about 3 us = 0.1 ms per layer-chunk, 3 ms per chunk (1.5 us/token) hidden by 128 concurrent workgroups only if they fill the 84 CUs (1.5 waves): decide the value-block width (16/32/64) in P4.
- llama.cpp's own finding on this card: "RDNA3: the scan is faster below about 4k tokens" (its chunked path is only used from 4,096 tokens on RDNA3) [S llama.cpp source]: its kernel uses C = 16 with bf16; ours must beat the sequential kernel (AMD's `pf_gdn_delta` 25 ms per 1,024-token chunk = 24 us/token, "instruction-bound" [S AMD-Engine source]) by 2x or more, else Phase A/B give no gain: gate in P4.

## 6. Attention in prefill

### 6.1 Dense (positions <= 2,050)

For a row at position p <= 2,050 the QSA selection is all previous tokens (QSA == dense, llama.cpp PR 27742: bit-identical in BF16/F32 [S docs/MODEL.md]), so rows with p < 2,051 use causal dense attention and skip the indexer. The whole first chunk is dense. Kernel `attn_flash`: workgroup = (kv-head, 4 query rows, one chunk range): 4 rows x 8 GQA heads = 32 query vectors (M = 32, 2 WMMA row tiles), keys in tiles of 16: `S = Q K^T` (32 x 256 x 16 = 32 WMMAs), online softmax in f32 (per row max, sum), `O += P V` (32 x 16 x 256 = 32 WMMAs). f16 operands, f32 accumulate (the standard flash form; llama.cpp's default KV is f16 too). Q (RMSNorm + RoPE) and K/V come from the `kv_prep` stage; K/V in the cache format (f16, or Q8 dequantised in the load). LDS: Q 16 KB, K tile 8 KB, V tile 8 KB, double-buffered K/V 32 KB total [A].

### 6.2 Sparse (positions > 2,050): indexer, pooled keys, top-k per row

Per QSA layer and chunk: (1) `idx_k` rows (BF16 `k_proj`, 128) -> raw key ring/cache; (2) `pool_new`: for every block completed by the chunk (512 per chunk), `kbar = RMSNorm_128(mean of 4 raw keys) * gamma`, RoPE at the block start, f16 into the pooled-key array (DESIGN 5.3); (3) `idx_score`: per row, `score[b] = sum_h relu(q_h . kbar_b) / sqrt(128)` over the complete blocks visible at the row's position (the exact visibility rule of the block completed by the row itself is the open item DESIGN 10 lists; follow `src/ref`), `q` = 4 heads x 128 after RMSNorm + RoPE: a 64 x 128 x 16 f16 WMMA tile per 16 rows x 16 blocks, `relu`, sum of 4 heads, scores f16 `[16 rows][n_pool]` in global (1 MB per row tile at 32K blocks); FLOPs per row-layer 1,024 n_pool = 9.5 MFLOP at 37K tokens (0.35 ms per layer-chunk) [C]; (4) `idx_select`: per row, top 512 of `n_pool` scores (radix select, 4 x 8-bit passes, ties lower index) writes `sel[row][512]` block ids (u16) plus the tail (<= 3 tokens); (5) the **row-tile union**: the 16 rows of a tile take the union of their selected blocks (about 560 blocks instead of 512: the selection is sticky in time, 93 - 95 % overlap between successive queries [S AMD-Engine source]), the flash kernel streams K/V block tiles of the union and masks per row with a 1-bit-per-block row mask. Waste factor |union| / 512 about 1.1 - 1.3 [A]. llama.cpp's graph forms groups of 8 rows the same way [S qwen4exp.cpp `sel_group`].
Cost [C]: attention 33.6 MFLOP per row-layer at the full budget (2,051 keys); at 40 TFLOPS effective f16 = 0.84 us per row-layer, 8.4 us/token over 10 layers; indexer 1.2 - 3 us/token at 37K - 128K; select 0.4 us/token; K/V write, pooling and norms 1.5: **12 us/token expected** (25 pessimistic: per-query K/V re-reads, 8 optimistic). AMD's `attn_sparse` is 63 us/token in its decode-kernel form [S AMD-Engine source].
Scores buffer at 128K context: 32,768 pooled blocks x 2 B x 16 rows = 1 MB per tile: fine; whole chunk in one go would be 134 MB: process row tiles in groups of 256 rows.

### 6.3 KV and state writes

K/V rows are written once per chunk in the cache layout of DESIGN 8.1 (blocks of 4 tokens, f16 up to 64K context then Q8): 20 KB per token f16 = 41 MB per chunk. The recurrent state is written at the end of each chunk (60 MiB) and the conv/index/PLE rings as DESIGN-windows 2 (absolute-position indexed, `history + 33` entries), so decode and windows continue from the prefill state without conversion. A prefix checkpoint (reuse across requests) is a copy of S, the rings and the pooled keys (63 MiB + 82 MB at 128K); out of scope here.

## 7. The rest of the chunk

### 7.1 Embedding, HC, norms

`embed`: row gather of the BF16 token embedding (4 KB) into `R[t][0..3]` (f32): from the mmap'd table (1.02 GB, host) as a staging copy of 8 MB per chunk or from the GPU table. `hc_norm_quant` and the HC epilogues as section 1. The HC read/write elementwise work is memory-bound: per token about 13 MB of activation traffic over 40 blocks in the stand-alone kernels (R read for the norm and its int8 write, scan input/output, gated norm, `pair[]` read and combine, `hc_write` read-modify-write), 16 us/token at 790 GB/s; with the matrix kernels' own operand reads and output writes the total is about 26 MB/token (33 us, partly hidden behind matrix work). The expected budget lines "HC/elementwise/activation traffic 25 us" and "MoE admin 8 us" are this plus the sort; the lever is f16 intermediates (qkvz raw f16 instead of f32 already assumed) and keeping R f32 only (the residual must be exact).

### 7.2 PLE (block 1) and the n-gram rows

For a chunk of 2,048 tokens: 32,768 row gathers of 136 B (4.4 MB) from the 21.8 GB table. A host thread hashes and gathers chunk k+1 while the GPU runs chunk k: hash `mixed = (c0 m0) ^ (c1 m1) [^ (c2 m2)]`, `row = mixed mod vocab[h] + offset[h]` for 16 heads (DESIGN 8.3 / MODEL.md 2.5; EOS windowing as llama.cpp `set_input`), about 1 ms single-threaded for the hashes (32,768 64-bit modulo operations) and 1 - 5 ms for the gathers when the file is in the page cache (the table must be pre-faulted: `MADV_POPULATE_READ`, 1.3 s from cache [S AMD-Engine source]); cold pages would be 32,768 x tens of microseconds = seconds, so **a cold n-gram table makes a 5,000 tok/s claim meaningless** (report with the pre-fault state). Two chunk buffers of 4.4 MB in the BAR/step arena. On the GPU: `ple_key` (BF16 2048 -> 8192) and `ple_value` (2048 -> 2048) GEMMs on the dequantised rows (Q8_0 rows -> f32 in the prologue), `ple_mix` (per token: signed-sqrt gate, `gv`, dilated causal conv with the 9-row ring) as DESIGN 5.6; 21 MMAC per token in the float class (section 3.5); one stage per chunk, about 1 % of the chunk.

### 7.3 Conv ring and stateful kernels across chunks

GDN conv (3 previous raw rows), PLE conv (9 rows) and raw index keys (4) are read from the position-indexed rings of DESIGN-windows 2 at the start of a chunk and the chunk's last rows are written back (no in-place shift).

### 7.4 What the drafters need from prefill

- **DFlash2**: the five taps (`hc_up` outputs of blocks 20, 24, 28, 32, 36, f32 2,048 each = 40 KB/token) for the last 2,048 prompt positions, written by the `hc_up` epilogue of those five blocks into a ring (80 MB for 2,048 rows; older chunks overwrite), then one inject pass at the end of the prompt (`fc` 10,240 -> 2,048 and the five K/V projections over 2,048 rows: 43 + 11 GMAC, about 2 ms) [C, DESIGN-windows 7.2]. For prompts shorter than 2,048 all rows.
- **MTP**: its K/V cells for every prompt position need the trunk residual `R_final` of the previous position: run blk.40 as a 41st block over each chunk (eh_proj, HC, QSA attention, MoE: +1/41 of the chunk, about 2.4 % = 4.5 us/token), with the one-position lag at chunk boundaries (the first row of chunk k+1 completes the last row of chunk k). Optional: only the last N positions (AMD's note: "skip the MTP pass for all but the last positions", at the cost of checkpoint/restore subtleties [S AMD-Engine documentation]); default on, switchable by the policy when MTP is disabled.

## 8. Correctness and tests

All tests CPU-reference first (`src/ref`), then GPU; tolerance classes of DESIGN 8.4.

| test | what | pass |
|---|---|---|
| `prefill.gemm_int8.<type>` | each GEMM family on real tensors and recorded activations vs the CPU `ref_mv` that implements the act32 arithmetic | int32 sums bit-exact (T0); float outputs <= 1e-5 of `sum \|terms\|` (T1) |
| `prefill.vs_decode_rows` | prefill 64 tokens vs 64 plain decode steps: R after each block, K/V, state | per-row max relative difference <= 1e-4 (T1), GDN state <= 1e-4 per element |
| `prefill.gdn_scan` | chunked scan vs the sequential f32 recurrence on real q/k/v/beta/g of 2,048 tokens at layers 0, 14, 29 | max relative error of `o` and `S` <= 1e-4; bit-identical for any chunk size T that is a multiple of 64 |
| `prefill.attn_dense`, `prefill.attn_sparse` | flash kernel vs CPU attention with the same selected sets; selected sets vs the CPU indexer at 2,052 / 8K / 37K / 128K | outputs <= 1e-3 relative (f16 operands); selected sets Jaccard >= 0.99 (exact set where scores differ by > 1e-3) |
| `prefill.moe_sort` | stable order, counts, padded items, router top-8 identical to the decode top-8 | exact |
| `prefill.chunk_invariance` | T = 1,024 / 2,048 / 4,096 and a 37-token tail: logits of the last row and the final state | logits max abs difference <= 2e-3; GDN state per element <= 1e-4 |
| `prefill.e2e_kl` | 4K teacher-forced tokens: KL and top-1 against llama.cpp f16 (DESIGN 8.4 T2) | mean KL <= 1e-3, top-1 >= 99 % |
| `prefill.then_decode` | prefill 2,048 tokens then 64 plain greedy tokens vs llama.cpp's 64 tokens after the same prompt | >= 62 of 64 identical |
| `prefill.poison` (`rue-pfpoison`, ctest `gpu_pfpoison_*`) | every chunk's workspace and staging rows, and the sequence's not yet written K / V cells and pooled keys, filled with zero / two finite patterns / a quiet NaN / random finite data / the previous read's leftovers; feeds at every position mod 16, tail chunks of 1 .. 130 rows, chunks crossing 2,051, the two-feed reproducer (4,099 then 5,300 tokens) | the sequence state (and the residual after every block) bit-identical for every pattern. Rule for kernels: a tile may read memory it or an earlier stage of the chunk did not write only if the result cannot depend on it; a matrix-core product over such memory is NOT neutral even when its weights are exactly 0 (a negative-zero product term changes the sum), so such operands are loaded as zero |

## 9. Throughput budget

Per token (10^6 = M). MACs from the tensor table, 8 of 256 experts [C]:

| matrices | MMAC/token | class |
|---|---:|---|
| `qkvz` 755.0, `ssm_out` 251.7, `attn_q` 167.8, `attn_output` 83.9 | 1,258.4 | int8 |
| HC (down+inject 170.4, up 167.8) | 338.2 | int8 |
| shared experts | 125.8 | int8 |
| routed experts (8 x 3 x 1M x 40) | 1,006.6 | int8 |
| **int8 class** | **2,728.9** (5.46 GOP) | |
| router 21.0, BF16 `k`,`v` 21.0, indexer 13.1, `ba` 3.9, PLE 21.0 | 80.0 (0.16 GFLOP; 0.32 with two products) | float class |
| attention at full budget (10 layers, 2,051 keys) | 0.336 GFLOP | f16 flash |
| GDN scan | 0.154 GFLOP | f16/f32 |
| indexer scoring at 37K | 0.095 GFLOP | f16 |

Time per token at T = 2,048 [C, A]:

| line (us/token) | pessimistic | expected | optimistic | basis |
|---|---:|---:|---:|---|
| int8 GEMM at 35 / 46 / 60 TOPS | 156 | 119 | 91 | 2.1: best large-GEMM rate about 63; epilogue and skinny shapes |
| float-class GEMMs (2 products, 30 / 40 / 55 TFLOPS) | 11 | 8 | 6 | 3.5 |
| expert/dense weight decode per chunk (6 / 3 / 2 lane-cycles per weight) | 7.5 | 3.8 | 2.5 | AMD: 20 lane-cycles in the f16 form; section 4 |
| attention + indexer + K/V write | 25 | 12 | 8 | 6; AMD today 63 |
| GDN scan, conv, gated norm | 20 | 11 | 6 | 5; AMD today 25 |
| HC / elementwise / activation traffic | 40 | 25 | 15 | 7.1; AMD mixers 13 + pack16 12 + decode 10 |
| MoE admin (top-8, sort, pair combine, shared) | 14 | 8 | 5 | 4 |
| embed, PLE, host gather, misc | 4 | 2 | 2 | 7 |
| **total us/token** | **277** | **188** | **135** | |
| **tok/s** | **3,600** | **5,300** | **7,400** | |

Weight bytes per chunk (15.1 GB) are a 9.3 us/token floor at 791 GB/s, overlapped when kernels are compute-bound (they are at 64 pairs per expert). T = 1,024: +3.8 us/token of decode; T = 4,096: -1.9: 5,200 / 5,300 / 5,360 tok/s: **chunk size is worth only +/-2 % once the decode form is int8** (it was worth 20 % in the f16 form), so the choice is driven by Infinity Cache fit and workspace, not by decode amortisation.

**What 5,000 needs** (200 us per token): with non-matrix work at 58 us (expected), 8 for the float class and 4 for decode, the int8 GEMMs must average **42 TOPS** (41 % of 103); with the optimistic non-matrix work 36 TOPS; with the pessimistic 64 TOPS, which is above any measured int8 GEMM on this die family (75 TOPS on the 96-CU card = 66 scaled) [S, C]. In words: reaching 5,000 requires BOTH an int8 GEMM at >= 40 TOPS on our shapes AND non-matrix kernels at <= 60 us/token (AMD's today: 135 us on the XTX, 154 on the XT scaled). The second is a 2.5x improvement of five kernel families that this design specifies but nobody has built on this card.

**Risks, in order** (each has an experiment):
1. The per-32 int8 scale epilogue does not overlap with the matrix pipe (+37 % matrix time): then B-form for Q4_K/Q5_K/IQ3/IQ2 and A-form only for Q8_0, Q6_K, IQ4_XS: the average rate drops to about 38 TOPS and the budget to 4,700 [A, P1].
2. Power cap: the card sits at the 253 W cap in decode with sclk 2.4 - 2.8 GHz [M]; a WMMA-saturated load may settle near 2.0 - 2.2 GHz (peak 86 - 94 TOPS instead of 103 - 116); all rates -10 - 15 % [A, P1 sampler].
3. HC shapes (12 % of MACs) run at half rate (K = 256, M = 260): +8 us/token [A, P3].
4. IQ expert tiles at 64 tokens per expert: if the tile kernel only reaches the Citron-like 25 ms per 16-token batch scaled (about 12 ms per 64 tokens per layer?) the expert 36 % of MACs costs +30 %: P2.
5. Activation traffic 26 MB/token: not reducible below ~18 MB without fusing norm/quant into the matrix B-loader (section 7.1) [C].
6. The sparse attention union waste at row tiles of 16 (>= 1.5 would add 4 us) [A, P5].
7. Wave64 coopmat VGPR pressure (about 160 VGPR, 2 waves/SIMD): latency hiding depends on the 3-stage pipeline [A].
8. A cold n-gram table or a page-cache-missed weight file voids the number (7.2).

## 10. Open items, not verified

- Nothing in this file was run on a card. The only computations are the MAC/FLOP sums from the tensor table (2,809 MMAC/token total, 2,729 int8 class), the workspace sizes and the budget script (appendix of the notes).
- Every rate in section 9 is [A] except where a measurement is cited (AMD-Engine on the XTX; Citron; the 3.3x pipelining result of our spike; the 63 TOPS scaling is an arithmetic scaling from a measurement on another die).
- The effective int8 WMMA rate on RADV for our tile shapes is unknown; the external measurement (75 TOP/s on gfx1100) is one forum report [S AMD-Engine documentation]. P1 replaces it with our number.
- Whether the matrix pipe and VALU overlap on this ISA is not documented in anything read for this design (the RDNA3 ISA PDF could not be downloaded): the epilogue cost is the single biggest unknown.
- The exact visibility rule of the pooled block completed by the query's own token, tie-breaking of top-512, and the exact `ple` first-row handling are inherited open items from DESIGN 10.
- f16-exactness of the BF16 matrices and of the F32 router is to be checked at load (3.5); bf16 coopmat is not available (RADV_EXPERIMENTAL only, "GFX11 has precision issues").
- llama.cpp's own CUDA/HIP `mmq` int8 tile code was not looked at beyond file names; Strata's `moe_fused_iq.cu` (a 128-token-pair FP16 WMMA kernel) and Carnelian's single-product kernels were read only through documents.
- Prefill with a context window above 64K (Q8 KV) and the 128K pooled-key array are designed but not budgeted separately.
- The host n-gram pipeline (7.2) is the one prefill component with real I/O risk; the gather rate of the 21.8 GB mmap was not measured on this machine.

## 11. Ordered work list and experiments

### 11.1 Experiments (all through `tools/box gpu`, one at a time, bounded loops; P1-P3 first)

| id | experiment | decides | pass rule |
|---|---|---|---|
| **P1** | Dense int8 WMMA GEMM microbenchmark: `qkvz` (Q5_K 12288 x 2048 x T 2048), `ssm_out` (Q5_K 2048 x 4096), `attn_q`; Q8_0 variants; tile 64/128 x 64/128 x 64, stages 2/3, wave32/wave64, epilogue per 32 with `acci` reset vs per-64; control A: same without the epilogue (pure int32); control B: f16 B-form with act256; control C: f16 two-product; real weights of layer 5 and recorded activations; clock/power sampler on | int8 vs B-form vs f16; the rate used in section 9; wave size; tile shape | A-form >= 45 TOPS on `qkvz` and >= 0.8 x control A; else B-form |
| **P2** | Expert tile at 16 / 32 / 64 / 128 tokens per expert, real routing (W0 of DESIGN-windows or a recorded trace): IQ3_S gate/up 1024 x 2048, IQ4_XS down 2048 x 512, IQ3_XXS: (i) int8 WMMA A-form, (ii) `dotPacked4x8` tile kernel, (iii) f16 B-form; decode-only control (weights to LDS, no products); also lane-cycles per weight per type | per-type form (3.3); decode cost | WMMA chosen iff time <= 0.8 x dp4a at 64 tokens/expert |
| **P3** | HC shapes: `hc_down` split-K 1/2/4/8, `hc_up` with epilogue, weights in registers for K = 256 | HC kernel form | >= 30 TOPS equivalent (about half rate) |
| **P4** | GDN scan prototype: `gdn_scan_A` + `gdn_scan_B`, C = 32/64, value block 16/32/64, hi/lo f16 vs f32 vector; accuracy vs sequential f32 on real inputs; chunk-size invariance; against AMD's/llama.cpp's kernels if time | scan form and width | <= 11 us/token, error <= 1e-4 |
| **P5** | Attention: dense flash tile (rows 4, heads 8) at ctx 2,048; sparse with row-tile union at 8K / 37K / 128K positions: indexer scores, radix select, K/V union kernel | attention budget | <= 12 us/token at 37K |
| **P6** | Whole-layer pipeline (one GDN block + one FFN block at T = 1,024 / 1,536 / 2,048 / 3,072 / 4,096) with Infinity Cache sampled via the 1.2 TB/s bandwidth test | chunk size | rate per token and memory use |
| **P7** | Float-class: router/`k`/`v`/idx/`ba`/PLE as f16 hi/lo coopmat vs fp32 vector; f16-exactness count of the BF16/F32 weights | float path | <= 8 us/token |
| **P8** | MoE bookkeeping: `top8` + `moe_sort` + combine; pair outputs f32 vs f16; items queue ordering | MoE admin | <= 8 us/token |
| **P9** | n-gram host pipeline: hash + gather 32,768 rows per chunk with the table resident and with 10 % cold pages | host overlap | <= 5 ms per chunk, fully hidden |

### 11.2 Work list in order

1. Shared pieces with decode: LTL repacker and CPU decoders (DESIGN 9.1), `act32` quantiser kernel for `[T][K]` (one kernel, reuses the decode packing), position-indexed rings (DESIGN-windows 0.1(1)), the CPU reference of the prefill (sequential steps are the reference).
2. P1, P2, P3 (decide the GEMM form), P7.
3. `prefill_gemm_q8_0` (HC and shared experts: the simplest type, about 18 % of the MACs) with its test; `hc_norm_quant`, `hc_down`/`hc_up` epilogues.
4. K-quant and IQ4_XS dense GEMMs (`qkvz`, `ssm_out`, `attn_q/output`) per P1; float-class GEMMs per P7.
5. Router/top-8/sort/`moe_gu`/`moe_down`/combine (P2, P8) for IQ3_S (55 % of expert bytes) and IQ4_XS (27 %) first, then IQ3_XXS and the small IQ2/IQ1 types.
6. `gdn_scan_A/B` (P4), then attention dense (P5), then the sparse selection + union attention.
7. Chunk loop, workspace aliasing, n-gram host pipeline (P9), last-row head, taps/MTP hooks, end-to-end tests of section 8 (`prefill.vs_decode_rows` before anything else is tuned).
8. Tuning passes in the order of the budget: epilogue form, expert tile, scan, attention, activation traffic (norm/quant fused into the B-loader), chunk size.
