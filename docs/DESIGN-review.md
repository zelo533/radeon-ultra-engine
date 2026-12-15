> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# REVIEW of DESIGN.md, DESIGN-windows.md, DESIGN-prefill.md (adversarial, 2026-12-12)

No GPU work was done for this review. Everything below is either (R) recomputed with a script (the scripts are not part of this repository), (S) read in a named file, or (J) judgement, marked as such.
Section numbers refer to the three designs ("D" = DESIGN.md, "W" = DESIGN-windows.md, "P" = DESIGN-prefill.md).

## 0. Verdict

The designs are internally consistent and the arithmetic is honest: every byte and MAC figure was recounted and the
window model re-run, and all of it reproduces (section 3). The model mathematics matches `docs/MODEL.md` everywhere it was checked
(section 5). The problems are not in the sums. They are (a) places where the plan quietly assumes a result nobody has
measured on this card, (b) one measured fact that the plan ignores (the long-submit tail), and (c) a handful of
kernels that cannot work as written (section 4).

| goal | designs as written | what to expect from them as written (J) | reachable with the best changes below (J) |
|---|---|---|---|
| plain decode 300+ | D (b) 4.01 ms = 249 tok/s; (a) 190-200; (c) 284; D itself says 300 is not reachable | **232** (range 215-250) | 250-262 equivalent-result; about 270 only with the lossy Q8_0 re-quantisation of D 6.6. **300 is not reachable**: it needs 2.25 GB (after head and router levers) in 3.33 ms = 675 GB/s = 85 % of the 791 GB/s roofline for the whole token, with 419 dependent stages; the best kernels in the spike reach 74-98 % only on single big matrices. |
| code with drafting 500+ | W (b): 521-535 (DFlash2, W=8) | **463** (range 430-530) | 500-535, only if W0, W1, W2 pass and plain is <= 4.2 ms (probability of >= 500 about one in three) |
| thinking 280+ | W (b): 281 DFlash2, 352 MTP | MTP route **313** (range 270-345); DFlash2-only 258 | 330-350 with MTP; most likely of the three drafting/plain goals to be met |
| prompt reading 5,000+ | P: 5,300 expected (3,600 / 7,400) | **4,300** (range 3,600-5,200) | 5,000-5,300 if P1 and P3 pass and the non-matrix kernels reach <= 70 us/token (probability about one in three) |

The three highest-value changes (details in the findings they point to):

1. **Make the submit shape and the per-column cost the first two experiments, before any kernel work** (F2, F3, F5).
   One new micro-test (S0: 4 ms of real streaming kernels, queue family 0 vs 1, one submit vs chained submits, host-visible
   end marker) settles whether every decode goal pays up to +0.25 ms per submit; W0 (routing traces) and W1/W2 (multi-column
   dense and expert kernels on real shapes) settle whether 0.74 ms per column is real. Give each a kill criterion
   (F3 has them) and drop W=8 for W<=4 plus MTP depth 3 if they fail.
2. **Prompt reading: invert the order of work** (F1). Build P1 control A (WMMA with no epilogue), then the exact f16 "B-form"
   as the default GEMM for the types where it is exact, and put the effort into the non-matrix kernels, where 69 of the
   188 us/token budget has to come from a 2.2x improvement over the incumbent. The int8 A-form per-32 epilogue is a
   hypothesis that is slower than the incumbent's matrix time by construction (119 us vs 79 us/token).
3. **Fix the five feasibility holes in the decode and window kernels now** (F6) and replace the all-or-nothing head
   fallback by a per-workgroup fallback (F7). They are cheap on paper and expensive once 30 kernels depend on them.

Smaller but concrete: merge the router into `hc_up` (-0.1 ms, F4), drop M6 as a way to a 0.8 us floor (F9), defer look-ahead
and the GPU embedding table (F10), decide the lossy-requantisation question now because it is the only lever of the size
that plain needs (F4).

## 1. Checked and found correct (do not redo)

- **Bytes per token, by role** (R from `docs/data/qwen4-tensors.tsv`, 8 of 256 experts, no `token_embd`, no block 40, no n-gram table):
  2,411.79 MB total, 14.734 GiB resident. Every row of D section 2 matches to 0.1 MB (attn_qkv_gate 492.9, output 417.2, HC 359.2,
  routed gate+up 267.6, ssm_out 184.7, routed down 165.0, shared 133.8, attn_q 108.1, router 83.9, attn_output 65.9, k+v 42.0,
  PLE 42.0, indexer 26.2, ssm_beta_alpha 7.9, output HC 8.4). The `ple_key/ple_value` 42 MB is read once per token (block 1 only), as counted.
- **MACs per token** (R): 2,813 MMAC for all 2-D weights except the head; the int8 class of P 3.1 / section 9 (2,729 MMAC, 5.46 GOP) reproduces by tensor.
- **Budget table D section 7 (b)**: every row recomputed with its own parameters (floor 1.0 us + extra + bytes/rate); rows reproduce
  to 1 %; the column sums to 4.01 ms and 2,246 MB. One row is off by 0.014 ms (router + shared gate/up: 0.237, table 0.223).
- **Window and prefill models** (R): W 10 was re-implemented independently; it reproduces 535 / 282 / 352 tok/s for (b), and the
  prefill budget lines add to 188 us/token (5,300 tok/s). The sensitivities of W 10.3 reproduce.
- **Stage and dispatch counts** D 5.7: 30x10 + 10x11 + 9 = 419 stages, 501 dispatches (R).
- **LTL tile sizes** for all 11 repacked types equal 4 x the GGUF block (R: 1088, 576, 704, 840, 544, 440, 392, 328, 296, 264, 224);
  plane + meta sums of Q4_K, Q5_K, Q6_K, IQ4_XS, IQ3_S reproduce; every quantised matrix in the file has rows x K / 32 divisible by 32 (R, 0 violations),
  so the tile rule holds for all 911 tensors. IQ3_S planes (8 B grid low bytes + 4 B signs per sub-block, qh byte and 4-bit scales in meta)
  are decodable from the layout in `docs/FORMATS.md` (sub-block s owns qs[8s..8s+7], qh[s], signs[4s..4s+3], scale nibble s/2).
  The IQ3_S nibble expansion is lossless (magnitudes 1..15 odd, FORMATS section 3) and costs +1.27 GiB, as D 3.3 says; it cannot be reused for IQ2 types (magnitudes {8, 25, 43}).
- **Push constants** D 1.2: 64 B of pointers + 64 B of words = 128 B, under the 256 B limit that AMD-Engine also uses. **LDS**: HC down at K = 8192 with W = 8 columns 43 KB (W 4.1), prefill GEMM
  3 stages x 16 KB = 48 KB plus scales, flash tile 32 KB, head_pre with 8 columns 20 KB: all under 64 KB. **VRAM** (R): decode core 16.27 GiB; with both drafters, MTP K/V, rings and the prefill reserve 18.02 GiB; with the GPU embedding table 18.97 GiB of 19.98 GiB (W 0.7 and 12 agree).
- **Model mathematics** (compared with MODEL.md sections 4.3-4.8 and 5): HC normalisation per stream (not over 8192), 1/4 scale after the matmul on both parts, inject `2 sigmoid(z/4)`, raw R as residual, gated norm per head over 128 with sigmoid gate and `ssm_norm` used as stored, conv tap order, `h mod 16` head map, router softmax-then-renormalise equals softmax over the 8 selected logits, shared expert gate `sigmoid`, MTP `hnorm` over all 8192, PLE gate formula, dense exactly when `r + 1 <= 2051`, RoPE on 64 of 256 dims with NEOX pairing. All agree.

## 2. Findings, ranked by impact on the four goals

### F1. Prompt reading: the matrix path is slower than the incumbent's by construction; the 2.2x non-matrix gain is carrying the goal (HIGH, goal 4)

- P 9: int8 GEMMs at the assumed 46 TOPS take 119 us/token (5.46 GOP). The incumbent's measured f16 single-product matrix time
  is 233 us (4,290 tok/s, AMD-Engine source) minus 154 us non-matrix (P 9, scaled to the XT) = **79 us**, i.e. 71 TFLOPS effective, which is
  consistent with AMD's 92 TFLOPS on a 96-CU XTX scaled by 84/96 (R). So the plan gives back 40 us/token in the matrix and has to
  win 85 us/token (154 -> 69) in five non-matrix kernel families that nobody has built on this card. P 9 says this itself ("2.5x improvement of five kernel families"); it is ranked first because it is the largest gap to a goal and the one with the weakest evidence.
- The single biggest unknown is whether the VALU epilogue (per 32 k: convert, row scale, fma) overlaps with `v_wmma`. P 10 admits nothing was read about it.
  the RDNA3 documentation (line 27) supports the opposite reading: iu8 WMMA is "the same ops/cycle as F16", 103 TOPS is only 2x the packed-fp16 vector
  rate, which is what you get when WMMA is issued on the same vector ALUs. Plan for **no overlap**: matrix time 163 us (R: 119 x 1.37), total about 232 us/token = 4,300 tok/s.
  Table (R): 35 / 40 / 46 / 60 TOPS give 4,440 / 4,870 / 5,330 / 6,250 tok/s at the design's 69 us non-matrix, and 3,900 / 4,230 / 4,570 / 5,240 at 100 us.
- **Fix.** P1 control A (same kernel, no epilogue) first; then take the exact f16 "B-form" (P 2.4: pre-scaled `q*sc` f16 weights, integer-valued f16 activations, one f32 accumulate, scale once per 256) as the default for
  Q4_K, Q5_K and the IQ3/IQ2 experts, where `q*sc` fits f16 exactly (945, 1,953, 465), and keep int8 only for Q8_0, Q6_K, IQ4_XS. This removes the per-32 epilogue where it matters and reuses the ~70 TFLOPS shape AMD proved. Then spend the schedule on the
  non-matrix list (F11). If P1 control A shows overlap, the int8 A-form simply comes back in.
- AMD's single f16 product fails its own quality gate (worst KL 0.55; P 0). Nobody has said which operation causes it. Find out before choosing a number format on the claim that int8 act32 is "the same noise as decode": both are noisier per element than f16 and the f16 failure has an unexplained cause.

### F2. The measured +0.25 ms tail on long gfx-queue submits is in no design (HIGH, goals 1-3)

- `spike/gap`: when one submit's GPU window exceeds about 1.2 ms on queue family 0, the host sees the end ~250-265 us later than the GPU timestamps say, 30/30 reps, absent on the compute-only family 1 (host slope 0.816 us = GPU slope 0.825 us per dependent dispatch). Its stated consequence: "a token whose single submit runs longer than ~1.2 ms of GPU time pays one extra ~0.25 ms".
- The designs choose exactly that shape: one queue, family 0, one submit per token (D 0, 1.2, 8.3) and one submit per round (W 5.2). All three documents were searched for (tail, 262, family 1, async compute): no mention. D 7 is a bottom-up sum of kernel timestamps and therefore does not contain the tail; its Citron cross-check uses Citron's profile span, which does not isolate it either (Citron's unprofiled wall time per token, 5.27 ms, equals 1/189.7 tok/s; the profiled run is 6.2 ms wall for a 5.28 ms span).
- Impact if real and not hidden by queuing the next submit: +0.25 ms on 4.0 ms (6 %, 15 tok/s), +0.25 on a 10 ms round (2.4 %). Family 1 costs +0.14 us per dependent dispatch x 419 = +0.06 ms, so it would win by about 0.19 ms per submit.
- **Fix.** Test S0 before anything is built (extend `spike/gap`): 4 ms of real streaming-read kernels with 400 barriers; (i) family 0 one submit, (ii) family 1 one submit, (iii) family 0 split into 3 submits of ~1.3 ms inside one `vkQueueSubmit2` and as 3 chained submits, (iv) the next submit queued behind. Measure wall to a host-visible marker and the gap between consecutive tokens. Choose the shape from the data; D 1.2 "one queue, family 0" is currently a decision without evidence.

### F3. 0.74 ms per added column is Citron's ratio scaled to plain 4.0 ms; the dense saving rests on kernels no engine has built (HIGH, goals 2-3)

- Measured per-column costs (S): Citron (10.97 - 5.28)/5.8 = 0.98 ms (0.19 of its plain step); AMD-Engine 1.39-1.55 ms (0.24-0.27); Strata 1.34 x 0.81 = 1.09 ms (0.12, but its plain step is 8.95 ms). The design's 0.74/4.0 = 0.185 is Citron's ratio. So the window result is "Citron scaled by the plain gain", i.e. it is conditional on plain reaching 4.0 ms (F4).
- The mechanism that is supposed to beat Citron is multi-column dense kernels (activations of all W columns in LDS, weights decoded once) that cost about 0.37 ms per column in total (W 4.1-4.9, ten [A] items). The only measurements bear the other way: AMD's 4-column Q5_K `qkvz` becomes ALU-bound with 168 VGPRs (21 -> 27 us per layer); Citron re-reads dense weights per 4-row unit and gets 1.0 ms; Strata's HC read grows 2.32 -> 3.11 ms from T = 1 to 4.9. My own throughput estimate says LDS and ALU are not the limit up to W about 8 (LDS reads 1.72 GB per column over 84 CUs = 0.067 ms/column, hidden under the 2.4 ms stream; ALU about 0.054 ms/column), so the design is plausible, but it is the same kind of plausibility AMD had at 3 columns.
- Sensitivity (R, the re-implementation; central parameters plain 4.25, m_fix 0.45, gate/up 500, down 450, fallback 4 %, draft 1.35, c 0.88): code 463 tok/s, think MTP 313, think DFlash2 258. Pessimistic stack (plain 4.4, m_fix 0.5, 484/422, 5 %, draft 1.5): code 451, think MTP 297. W 10.3 sensitivities say the same thing in its own words (m_fix 0.55 -> 477).
- **Fix / kill criteria.** W1: if t(COLS=8)/t(1) > 1.6 on 8 MB+ matrices or > 2.0 on HC shapes, stop at COLS = 4 and rely on MTP depth 3 (AMD's best config, 303 / 216). W2: if the expert window at W = 4 costs more than 1.2x the same union at W = 1, the union-dedup design is not better than Citron's `reuse` kernel and W cap is 6. Build the COLS template into the very first version of D1-D5 (it is already rule 1 of W section 3; make it a work-list item of step 1, not step 3 of W 11.2).

### F4. The plain (b) = 4.0 ms is optimistic by 0.2-0.4 ms, and 300 is not reachable by arithmetic (MEDIUM-HIGH, goal 1)

Items, each with its support (R unless noted):
1. **Long context.** D 7 says +0.10 ms at 37K. D 5.4 itself says the two extra stages cost "about 12 us per layer (0.12 ms per token)", and the 45 MB of idx_q and pooled keys add 0.064 ms at 700 GB/s, plus 22-42 MB of KV gather (0.03-0.06 ms): **+0.2 ms**, which is also what the other engines measured (Citron 190 -> 184 tok/s = +0.17 ms; AMD 173.4 -> 167.6 = +0.20 ms). Two of the four rue-speed prompts (8K, 37K) run the sparse path. The doc's own numbers contradict its summary.
2. **IQ expert rates.** Citron's in-situ aggregates are 525 GB/s (gate/up) and 461 (down), and both include the Q8_0 shared expert (89.2 and 44.6 MB). Separating the shared part at 700 GB/s leaves about 484 and 422 for the routed IQ parts. The design assumes 554 (IQ3_S) and 490 (IQ3_XXS, IQ4_XS), i.e. 5-15 % above the incumbent's aggregate. Cost of using 484/422: +0.09 ms.
3. **Fused prologue and epilogue extras.** 0.35 us per HC stage (160 stages) is an [A]. A hc_down prologue reads 32 KB of R and 4 KB of partials from L2, computes per-stream norms, quantises 8,192 values and fences with a workgroup barrier before the first dot: the estimate is 0.7-1.0 us, not 0.35 (+0.06-0.1 ms). M3 will say; its pass rule (<= 4.6 us) is 0.2 us above the model.
4. **The spike's real small kernels cost 1.3-2.1 us per stage** (spike-gap section 3), not 1.0. The 1.0 us floor was validated only for >= 2 MB stages (spike-bw). About 25 of the 419 stages move < 1 MB (10 attn_merge, step_begin, ple_mix, three head tail stages, and 10 idx_select above 2,051; up to 65 counting the 1 MB router stages); +0.02-0.06 ms.
5. **F2 tail**: 0 to +0.25 ms.
6. **GDN state**: the r+w figure uses 672 GB/s; the only measured read+write rate is 621 GB/s (spike-gap section 4): +0.01 ms.
Sum of 1-4 and 6 over the (b) table: +0.3 ms; central estimate 4.3 ms = 232 tok/s (range 4.0-4.6 ms = 217-250). This is the number the window results above are conditional on.

- **Why 300 is out of reach.** After the two-stage head and BF16 routers the token reads 2,123 MB + 126 MB of GDN state (R). In 3.33 ms that is 675 GB/s, 85 % of the 791 GB/s roofline averaged over a token that contains 419 dependent stages and at least 160 stages of 2.2 MB each, which the spike measured at 74 % of 800 GB/s. D's own (c) needs a 0.8 us floor, which F9 shows is not available. D 6.6 (re-quantise HC and shared Q8_0 to about 5 bpw) is the only lever of the needed size (-0.2 to -0.26 ms), and it is not result-equivalent: decide it first and run the KL test on the CPU while kernels are written.
- **A stage worth removing (-0.1 ms):** the router stage (3.5 us x 40). D dropped "router as per-WG partial logits in hc_up" for 0.05 ms. With the router at 1.05 MB BF16 and the stage floor at 1.0 + 1.5 us, merging it saves 2.5-3 us per layer = 0.10-0.12 ms (J). Each of the 64 `hc_up` workgroups owns 32 columns and can write 256 partial logits (16 KB of router weights each, 64 B row segments); the `moe_gu` prologue sums 64 partials per expert in a fixed order (64 KB of L2 reads per WG). Worth one micro-experiment.

### F5. Expert-union growth U(W) is extrapolated from three measured points (MEDIUM, goals 2-3)

- W 4.2 fits U = 8 + 5.5 (W-1)^0.74 to AMD's 13.5 / 16.4 / 20.3 distinct experts at 2 / 3 / 4 columns and extrapolates to U(8) = 31, U(16) = 49, U(32) = 78. The increments in the data are 5.5, 2.9, 3.9; they are not concave. Continuing at 3.9 per column gives U(8) = 36. Each extra expert-layer set is 54 MB (R: 432.5/8) = 0.107 ms at the design's rates.
- Effect (R): U(8) = 36 instead of 31 lowers code from 451 to 432 tok/s in the pessimistic stack (and 535 -> 510 in the design's own (b) parameters, R).
- **Fix.** W0 first, as W says; additionally use the *unconditional* tail of the trace (windows that start on a draft that gets rejected still cost their experts), and report U per layer type, not mean, because layers 0-2 and the MTP-adjacent ones route differently.

### F6. Feasibility holes (MEDIUM, goals 1-3; each is a wrong-result or spill risk)

1. **Same-dispatch dependency in `idx_score`** (D 5.4, Q3b): "if `pos % 4 == 3` WG 0 pools and stores the new block key (this token's own block counts as complete); score[b] for every complete block b". MODEL 4.7 says the block completed by the token itself is visible (`nv = (r+1)//4`), so the workgroup that scores the newest block reads a key that another workgroup of the same dispatch writes. Wrong result on 1 token in 4 once the context exceeds 2051. **Fix:** every `idx_score` workgroup that owns the newest block pools the 4 raw index keys itself (512 floats, RMSNorm, RoPE), or pooling moves to a stage of its own (W adds one for windows anyway).
2. **K/V append by "chunk 0"** (D 5.3, Q4): the owner of the current position is chunk floor(p/64), not chunk 0. As written either the owner reads a cell written by another workgroup of the dispatch, or it uses its register copy of the new `k` (it computes it in the prologue; `v` is not mentioned). W 0.1(2) fixes it for windows by moving the append to the Q3 epilogue; do the same for plain so the two paths share code.
3. **Dynamic register indexing in the window `moe_down`** (W 4.2): `part[c][s]` is a per-lane register array of 8W floats indexed by the (column, slot) of each match found at run time. Dynamic indexing of a 64-entry array is lowered to scratch memory or to select chains (not tested on RADV here). Use an LDS array (128 threads x 64 x 4 B = 32 KB, fits) or a statically unrolled predicated loop.
4. **Rule R for sparse attention** (W 3 item 4, 4.5): rule R.4 partitions by absolute 64-token chunks, which works for dense rows. In sparse mode the plain row's partials follow its own selection list; a window kernel that reads the union of the rows' blocks changes the partition and therefore the summation order. Bit equality needs every row to partition its own selected blocks in the plain order (the shared read can stay). State this in 4.5; otherwise `window.row_exact.attn` fails above 2051.
5. **Same-dispatch PLE/conv history in windows** is fine (channel-local), checked. **State table gaps:** the MTP block's own indexer keys and raw-key ring are missing from the W 2 state-class table (needed above 2051 context); add them as class R/O.
6. **Look-ahead PLE kernels** (D 8.3b): `ple_key/ple_value` (42 MB, 55 us of streaming) cannot start before the host has token t+1's 16 rows, about 15-25 us after `token_out`, but D places them in layer 0's G3 stage with a spin-wait. They then hold CUs while `mv_qkvz` of the same stage waits for them; any host jitter (a missing page in the 21.8 GB mmap) stalls layer 0 directly. See F10.
7. **Registers/LDS, no violation found:** the 120-160 VGPR wave64 prefill GEMM is legal under the 256 limit but leaves little occupancy; the 256-VGPR wall is not hit by any listed kernel if activations stay in LDS (W 4.1), but the `moe_gu` window kernel with 4 rows x 8 columns of gate/up accumulators plus 20 words of loads in flight is about 100 VGPRs and should be checked with `RADV_DEBUG=shaderstats` in W2.

### F7. Head guard: all-or-nothing fallback, multiplied by the window width (MEDIUM, goals 1-3)

- The guard logic is sound (a non-candidate cannot beat `tau_max + kappa ||x||`). The cost model is not: a fallback reruns the whole 0.55 ms head. Expected fallback per window (R): p = 3 %, W' = 8: 0.12 ms; p = 10 %: 0.31 ms; p = 20 %: 0.46 ms, which is more than the 0.31 ms the two-stage head saves. W 4.6 uses W' = 5 and p = 3 %.
- `tau_max` is the maximum over 243 workgroups of the 16th-best approximate score. By a Poisson argument (R: the largest per-workgroup count of the top-N tokens over 243 workgroups reaches 16 at N of about 1,450-1,700),  `tau_max` sits at about the 1,500th-1,700th ranked token, so the guard needs `L1 - logit(rank ~1,600) > kappa ||x|| + e`. On confident positions the tail is 15+ logits below the top and passes; on flat positions it may not. p is expected to be a few percent for code and more for thinking text, but nobody has a number: M9 is the first thing to run, and it needs nothing but llama.cpp logits and `x_final` dumps (the oracle exists in `tools/oracle`).
- **Fix.** Replace the single full fallback by a per-workgroup fallback: after `head_final`, a workgroup `wg` is unsafe only if `tau[wg] + kappa ||x|| > L*_k`. Write the list of unsafe workgroups and `DispatchIndirect` a rescorer that reads those workgroups' rows (1,024 rows x 1,680 B = 1.7 MB each, about 2.5 us per workgroup). With 10-40 unsafe workgroups the fallback costs 0.03-0.1 ms instead of 0.55 ms, and the break-even disappears as a design constraint. It also makes the multi-column window case linear instead of `1 - (1-p)^W`.

### F8. Expert tile and IQ decode: the claims are consistent but all unmeasured on this card (MEDIUM, goals 1-4)

- Decode: M1's pass rule (native IQ3_S >= 600 GB/s) is above everything measured: llama.cpp 405 serialised / 515 overlapped for 12,288 rows (tbo table), Citron 525 aggregate. Prepare the nibble-expansion fallback in parallel; it costs 1.27 GiB, which the window plan (18.0-18.97 GiB) cannot afford if both drafters and the GPU embedding table are resident (F10). Choose between expansion, GPU embedding and the second drafter early.
- Prefill experts: the plan is int8 WMMA tiles for IQ types decided by P2. The only prior measurement on this card (Citron) lost 25.2 ms vs 13.1 ms for packed dot products at 16 tokens per expert; the design argues 64 pairs per expert amortise it 4x. At 4x the loss would still be a tie. Treat the dp4a tile kernel as the default for IQ3_S/IQ3_XXS gate/up until P2 says otherwise.
- The 3 lane-cycles per weight decode cost (P 4) vs AMD's measured 20 for IQ4_XS/Q4_K in the f16 form is a 6.7x claim with no measurement; the int8 form removes the int-to-half convert and the scale multiply, so some gain is real. P2's decode-only control is the right test.

### F9. Chained dispatch (M6) cannot deliver the 0.8 us floor of scenario (c) (LOW-MEDIUM, goal 1)

D M6 passes at "saved >= 0.25 us per boundary". spike-gap section 5b measured 0.415-0.565 us per in-dispatch step against 0.68 for dispatch + barrier, i.e. 0.12 us at 84-168 workgroups (what a decode kernel needs to fill the GPU), 0.03 at 336 workgroups, a loss at 1,024; the audit computes <= 17-18 % usable. The saving also covers only the barrier part (0.68 of the 1.0 us floor). With a realistic 0.12-0.2 us saved per boundary on the 300 stages that could use it, (c) is 3.7 ms (270 tok/s), not 3.5 (284). Keep M6 as an experiment; remove its result from (c).

### F10. Look-ahead and the GPU embedding table cost more than they return (LOW-MEDIUM, goal 1)

- The gap saved is 45-70 us -> 12 us per token = 0.04-0.06 ms (1-1.5 %, 3-4 tok/s) for 0.95 GiB of VRAM, a bounded spin that can stall layer 0 (F6.6), a wasted EOS step, and a deadlock class that needs 1e5-token soak tests. W 5.3 already concludes "not worth the VRAM" for windows. Keep the simple loop (a); revisit when everything else is green. The VRAM matters: with both drafters resident the plan is at 18.0 GiB without and 18.97 GiB with the table, against 19.98.
- One more cost of (a): the 21.8 GB mmap must be fully page-cache resident. The reference machine has 60 GB of RAM; a missing page turns the 3-10 us gather into an NVMe read. Add a residency check to the loader and a metric to the server.

### F11. Prompt reading: the non-matrix lines (HIGH for goal 4; the work behind F1)

Each line of P 9 against evidence:
- **GDN scan, 11 us/token.** 0.154 GFLOP / 17 TFLOPS = 9.1 us contains no 3x for the f16 hi/lo products on the three state-multiplying terms (3.15 of 5.65 MMAC per head-sub-chunk, R). With hi/lo the FLOPs are 2.1x (0.33 GFLOP): 19 us at the same rate, which is P's own pessimistic line. The 128 value-block workgroups on 84 CUs also give 1.5 waves; the doc knows (P4). Budget 11-19.
- **Attention + indexer, 12 us.** 40 TFLOPS effective f16 is 39 % of peak for a flash kernel with online softmax; llama.cpp-class kernels on RDNA3 do not reach that. AMD's 63 us is a decode-form kernel, so the improvement is real but 12 is the optimistic end (25 pessimistic).
- **HC / elementwise 25 us + MoE admin 8 us.** P 7.1 computes 26 MB/token of mandatory activation traffic = 33 us at 790 GB/s, "partly hidden". At T = 2,048 the whole working set (R 64 MiB + qkvz 48 MiB + pair outputs 128 MiB) is far above the 80 MB Infinity Cache, so hiding relies on overlap with matrix work that the VALU-shared WMMA (F1) may not give. Budget 33-40.
- **Sustained load.** 37K prompt = 9 s at the 253 W cap of the tested card with a hot spot of 93-99 C (Strata, 105 C once). Matrix-saturated clocks of 2.0-2.2 GHz (P risk 2) are plausible; the central 4,300 already includes a -10 % for it.
- **Chunk size.** P says +/-2 % once the decode form is int8. Strata reads 3,290 tok/s at 32K chunks vs 1,985 at 4K (+66 %), Citron 3,778 vs 2,943 at 37K, AMD +11 % from 1K to 2K. Those gains are per-chunk fixed costs of those engines; the int8 plan has 26 ms of weight stream and decode per 410 ms chunk (6 %), so +/-2 % is right if nothing else is per-chunk. P6 should include a 4,096 case for the 37K prompt anyway (workspace 525 MiB).

### F12. DFlash2 acceptance on our file rests on one engine's number and one tap choice (MEDIUM, goal 2)

- Citron measured 5.07 tokens/round on code with taps at the `hc_up` output of blocks 20/24/28/32/36. AMD-Engine's CPU replay (AMD-Engine source) measured "leading proposals confirmed 1.2-2.0 of 7" with the same drafter family, and concluded DFlash2 is not worth it; Strata runs `--draft-tap block-input` and gets 251 on code against 208 for MTP. The two measurements differ by 2x; the most likely cause is the tap definition, which W 7.2 already flags (llama.cpp `layer_inp` = stream mean of R vs Citron's mixed `x`). W5 is correctly placed first; make its pass rule two-sided (tokens/round >= 4.5 with the Citron tap and a number for the other tap), because a wrong tap would cost the whole code goal.
- Also decide early what happens when the two drafters are both resident but only one is active per round: the idle drafter must be kept current (DFlash2 inject of m rows costs about 60 us; MTP catch-up 0.25 ms) or caught up in a batch on switch (cheap, but not described in W 7-8).

### F13. Rule R (bit-exact windows) is a schedule risk, not a speed risk (LOW-MEDIUM)

It forbids nothing that the plain kernels do not already do (fixed lane tree, one source per kernel). Two costs are not counted: every kernel needs a bit-test across COLS 1-8 including FMA contraction control (W 3.7), and the replay (lazy commit) doubles the delta-rule work in plain-shaped windows. The value (speculative output equals plain output) is real for debugging, since Citron and AMD both fail it. Keep it, but gate on it only the kernels that are not on the speed critical path first (attention, GDN), and allow E1 with a measured flip rate elsewhere until the speed numbers are in.

### F14. Small inconsistencies and nits (fix when touching the files)

- D 5.2 G4: "4.2 MB state read + 4.2 MB write" should be 2.1 + 2.1 MB (the 7.6 us and the 125.8 MB total use 4.2 MB). G4 also says "wave owns one column j" and "8 waves x 2 columns j": 16 columns per WG means 2 columns per wave (8 floats per lane).
- D 5.1 H2 and 5.6: `sumsq(x)` partials are only needed for the final mixer / head guard, not in every layer.
- D 5.6 `ple_mix`: `rms_s = gate_s * rms(value)` drops the epsilon; the reference is `1/sqrt(gate_s^2 mean(value^2) + 1e-6)`. Matters only when gate is tiny.
- D 4 table: "no quantisation error where the reference also uses floats": for BF16 weights the reference rounds the activation to BF16 (MODEL 9; 3e-5 to 1.3e-4 relative on the final mixer). Our f32 activation is more accurate; parity tests against per-op oracle outputs for `attn_k/v`, indexer, PLE, `ssm_beta_alpha` need that tolerance.
- D 6.4/MODEL 11.9: the reference rounds raw index keys to F16 before pooling; D stores f32 raw keys. 3e-4 relative on pooled keys; the "Jaccard >= 0.99" test is the right check.
- D 5.3 dense-mode byte count (243 MB) includes `idx_q` (21 MB) that D 6.3 says is skipped below 2,051 tokens.
- W 10.2/10.3: "best W" for code is 8 at constant c = 0.893; Citron's own controller uses fewer columns (6.8 average) because later positions are less accepted. The table's 521-535 and the "Citron mix" 521 are consistent, but constant-c overstates width-8 acceptance; use a per-position c curve from W5.

## 3. Arithmetic recount (R; the scripts are not part of this repository)

Bytes per role per token: identical to D section 2 (2,411.79 MB). Per-token budget (b) rows and window model: reproduced.
Stacked corrections to (b), in ms: long-context +0.10 (to the 37K and 8K prompts only), IQ rates +0.09, HC prologue +0.06-0.10, small-stage floor +0.02-0.04,
state rate +0.01, tail 0 to +0.25, router merge -0.10, lossy requantisation (if allowed) -0.20 to -0.26.

Window model results (R, same structure as W 10, tokens per round = 1 + sum c^j, round = verify + draft + host):

| scenario | plain | m_fix | gate/up, down GB/s | fallback p | draft | code (c .88-.893) | think DFlash2 (c .60) | think MTP, W=4 (c .70-.72) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| design (b) | 4.0 | .37 | 520, 480 | 3 % | 1.2 | 535 | 282 | 352 |
| high (the changes work) | 4.0 | .40 | 540, 490 | 3 % | 1.1 | 533 | - | 349 |
| central | 4.25 | .45 | 500, 450 | 4 % | 1.35 | 463 | 258 | 313 |
| pessimistic stack | 4.4 | .50 | 484, 422 | 5 % | 1.5 | 451 (432 with U slope 3.9) | 242 | 297 |
| pessimistic + c = .85 | 4.4 | .50 | 484, 422 | 5 % | 1.5 | 393 | - | - |

Prefill: matrix at 35/40/46/60 TOPS = 156/137/119/91 us; non-matrix 69 us (design) or 100 us (central, incl. clocks) -> see F1.

## 4. Feasibility checklist

| item | result |
|---|---|
| fused kernel needing another workgroup's value in the same dispatch | two found (F6.1 pooled key, F6.2 K/V append); `gdn_delta` -> `ssm_out` and `hc_down` -> `hc_up` are stage-separated correctly; `moe_gu` publishing ids from WG (0,0) is read in the next stage (ok) |
| layouts decodable | all 11 repacked types: yes (tile size, plane + meta sums, alignment rule checked); IQ3_S qh/scales in meta need a byte gather per lane; Q4_K/Q5_K scale unpack is ALU per lane |
| shared memory 64 KiB | no violation found; `attn_part` must sub-tile its 64 KB K+V chunk (64 tokens x 256 x 2 B x 2) because q heads and scores need LDS too (D 5.3 does not say) |
| registers 256 | no violation if activations stay in LDS; window `moe_gu` / head columns should be checked with `shaderstats`; dynamic register arrays are a spill risk (F6.3) |
| VRAM 19.98 GiB | decode core 16.27; both drafters + MTP K/V + rings + prefill reserve 18.02; with GPU embedding 18.97; nibble expansion (+1.27) does not fit with the second drafter |
| push constants 256 B | 128 B, ok |
| loader | staging <= 256 MiB per D 2; arenas <= 2 GiB: 14.73 GiB over 8 arenas = 92 % fill, so the layer grouping must be near-perfect (5 layers per arena at 0.37 GiB) |

## 5. Correctness checklist

- Norm sets: HC per stream (D, ok), MTP `hnorm` over 8192 (W 7.1, ok), PLE per stream (ok), gated norm per 128-head (ok), q/k norm per 256 head and per 128 for the indexer (ok), DFlash2 own config (ok).
- N-gram timing: row r of a window hashes tokens `t_{p0+r}, t_{p0+r-1}, t_{p0+r-2}`, all known at round start (drafts are inputs); the EOS cut is on 248044 only, not on `<|im_end|>` (ok). In decode with look-ahead the rows come from `token_out` (ok, F6.6 for the stall).
- State commits on rejection: GDN lazy replay (ok), absolute-position rings (ok, W 0.1), pooled keys and K/V rewritten by the committed execution (ok), MTP K/V provisional cells (ok), MTP indexer state (missing, F6.5), penalty counts updated for emitted tokens only (ok), the order "replay then new rows then write once" requires `gdn_flush` on every plain step after a window (described).
- Deviations from the reference that are intentional and tested: act32 for K-quants (reference Q8_K), f32 activations for BF16 weights (reference BF16-rounded), f32 raw index keys (reference F16-rounded), f16 raw projections in prefill.

## 6. Missing pieces

1. **The experiment list.** There are 30 experiments (M1-M11, W0-W9, P1-P9). Order them by what they kill (S0, W0/W5 on CPU, M1, M3, P1, W1, W2), not by number, and run all CPU-only ones (W0, W5, W6, M9 statistics) first.
2. **Oracle for the head calibration (M9, 200,000 positions of `x_final`).** `tools/oracle` has `oracle_acts` and `oracle_logits`; confirm it dumps `result_norm` for teacher-forced text at the rate needed (llama.cpp CPU plain is far slower than 200K positions per day); a GPU-first path (the full-head kernel + `rue` logits) is the realistic source.
3. **Repack at load**: 14.7 GiB permuted by the CPU is seconds to tens of seconds per start with no cache; no on-disk repacked cache or load-time budget is specified. The first request in Citron costs 6-10 s for the same reason.
4. **`src/ref` window semantics and tap names** exist only as a promise (D 8.4, W needs); until then T0/T1 tests cannot be written for window kernels.
5. **Sampling and penalties** actually used by the harness: rue-speed sends `presence_penalty`; positive penalties lower candidate and non-candidate logits alike and are safe for the guard, negative ones need the full head (D 6.1 says so). Make `head_full` selectable per request, not only by guard.
6. **Thinking-regime detection** for the policy (W 8.1) needs the ids 248068/248069 in the step buffer; and the policy's drafter choice must survive a regime change mid-round.
7. **Pipeline count**: about 25 kernels x (8 + 4) widths = 300 pipelines plus prefill and head variants; first-start compile time is unknown (W 12). Budget a pipeline cache file and a "warm" CLI step.
8. **Device-lost handling and spin caps** (D 1.2, 8.3): what the server does when a poll cap trips (error word) is not specified; a driver reset can also take down the desktop of the machine.
9. **Prompt cache / prefix reuse** is out of scope in all three designs; rue-speed round 2 and every chat turn re-send the history. For multi-turn chat the state at the end of the previous turn must be kept alive (already implied by 8.1) or each turn repays the prefill.
10. **Wave size**: AMD found wave64 wins for 4-column windows (-75..-126 us per window); D forces wave32 for decode. Make the subgroup size a specialisation parameter of the window kernels, not a global.

## 7. Things the other engines tried and dropped that the designs revisit

| design item | prior result | status in the design |
|---|---|---|
| M7 prefetch of next-stage weights | AMD: +0.28 ms (worse), later +/-0.1 % (AMD-Engine source) | experiment M7 only; do not budget it |
| M6 / persistent / megakernel | AMD: at most 0.1-0.27 ms per window; spike: 0.12 us per boundary at >= 84 workgroups | F9: remove from (c) |
| dedup of experts across columns | AMD `MVR_DEDUP`: 5.5 % slower | W 4.2 argues its variant decides before any load; Citron's `plan` + `reuse` does the same and measured 537/465 GB/s; ok, but W2 must beat the no-dedup form, not assume it |
| IQ3_S table in LDS | AMD patch README: -3.9 % | D keeps tables in global memory by default (as Citron); ok |
| fused gate+up+SwiGLU per type | AMD: lost for IQ4_XS (647-673 vs 577 us), won for IQ3_S | IQ4_XS is only a down tensor in this file, so the lost case does not occur for routed experts; dense IQ4_XS `qkvz` (6 layers) is not fused; ok |
| certified lazy head | AMD: bounds too loose (>= 94.9 % of bytes still read) | D uses an empirical guard; see F7 |
| int8 matrix for routed IQ3_S in prefill | Citron: 25.2 ms vs 13.1 ms for dp4a at 16 tokens/expert | P2; F8 says default to dp4a |
| DFlash2 as the drafter | AMD: not worth it; Citron 389 vs MTP-class 303; Strata +20 % on code | F12 |
| int8 dot activations everywhere | AMD: "number-format change, kept behind a gate" | the reference (llama.cpp CPU) also quantises activations; MODEL 9; the designs take this path on purpose (T2 tolerances) |
| full barriers after every dispatch | Citron production; the design's stage plan removes ~250 of them | new, not a repeat |

## 8. Not verified

- No kernel, no GPU job, no llama.cpp run: every speed statement above about a future kernel is judgement; the measured numbers are quoted with their report.
- The Poisson estimate of `tau_max` (F7) assumes the top tokens fall into workgroups at random; real logit tails were not looked at and the head was not simulated.
- F4 item 3 (prologue cost 0.7-1.0 us) is an estimate from L2 latency and the work listed, not a measurement.
- The claim that RDNA3 WMMA shares the vector ALUs (F1) is supported only by the 2x-packed-FP16 ratio in the RDNA3 documentation; the ISA manual was not read by anyone. P1 control A is the test.
- Strata or TensorFold source was not read, and llama.cpp's `qwen4exp.cpp` was not re-read line by line (`MODEL.md` was relied on, which cites oracle-verified checks for sections 4.3-4.8).
