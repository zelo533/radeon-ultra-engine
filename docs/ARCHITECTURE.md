# Architecture: the engine as built

This document describes what the code does today, for a reader who wants to understand or extend it. It was written after the engine was
finished; the files `DESIGN*.md`, `MODEL.md`, `FORMATS.md` and `TAPS.md` were written before the code and differ from it in places (they say so
at the top). Where this page and those files disagree, this page and the code are right. Numbers are from the measurements listed in
`BENCHMARKS.md` (RX 7900 XT, Mesa RADV 26.3.1, Qwen4-35B-A3B GSQ-RCO IQ3_S, 2026-12-13 and 2026-12-14) unless another source is named.

Contents: 1 the model in one paragraph, 2 weights on the card, 3 the activation format, 4 a token as a recorded plan, 5 kernel families and
the test harness, 6 the output head, 7 sampling on the card, 8 batched prompt reading, 9 drafting, 10 what is verified and how, 11 source map.

## 1. The model in one paragraph

Qwen4-35B-A3B (GGUF architecture `qwen4exp`) has 40 blocks: 30 Gated DeltaNet blocks (a recurrent state per layer, no growing cache) and 10 sparse
attention blocks (every fourth). Each block is a mixer followed by a mixture-of-experts feed-forward layer (256 routed experts, 8 used per
token, plus one shared expert). The residual is not one vector but four "hyper-connection" streams of 2,048 values; every mixer and every
feed-forward layer reads the streams through a small learned mix (`hc_read`) and writes back into them (`hc_write`). Block 1 also injects a
per-layer embedding computed from a hash of the previous tokens (the n-gram table, a 21.8 GB file). The head is a 248,320-row Q6_K matrix. The file
also carries one extra block (`blk.40`), a small draft block the model was trained with ("MTP"). `MODEL.md` has every formula. One decoded token
reads about 2.41 GB of weights, 18 % of it routed experts.

## 2. Weights on the card

The loader (`src/engine/loader.cpp`, `manifest.cpp`) classifies every tensor of the file by role and uploads it into device arenas. Thirteen
tensor types occur. The device holds 14.35 GiB of weights plus the extra arrays below; at a 65,536-token context the card holds 16.7 GiB in total
(19.7 GiB with both drafters and the prompt-reading workspace).

| what | type | layout on the card |
|---|---|---|
| dense projections of the mixers, shared experts | Q8_0, Q4_K, Q5_K | GGUF bytes as they are (a repack was measured and gave no speed difference) |
| the same, Q6_K tensors | Q6_K | "LTL-K": a pure permutation of the GGUF bytes into lane planes (`src/quant/ltl_k.cpp`) |
| routed experts, some dense layers | IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M | "LTL-IQ" (`src/quant/ltl_iq.cpp`): tiles of 32 sub-blocks of 32 weights; plane p holds one word per sub-block, so a 32-lane wave loads a plane with one coalesced instruction. No bit is changed and none added: `unrepack(repack(x)) == x`. |
| routers (256 rows + the shared-expert gate row per block) | F32 in the file | exact BF16 copies (every value of this file is exactly representable in 16 bits; checked at load, a block that fails keeps F32); 40 MiB |
| `output.weight` (the head) | Q6_K | stays on the host in the file; the engine builds two arrays from it: `pre` (656 bytes per row: the two high bits of the quants and the scales) and `low` (1,024 bytes per row: the 4 low bits); together 398 MiB (section 6) |
| norms, small tables | F32, BF16 | as in the file |
| n-gram table (per-layer embedding) | Q8_0, 21.8 GB | stays in host memory, memory-mapped and pre-faulted at load; 16 rows are gathered per token on the host |
| token embedding | BF16 | the host writes the row of the next token into the step buffer |
| MTP block `blk.40` | Q4_K, F32, BF16 | GGUF layout; 464 MiB, plus the shortlist head 271 MiB (section 9.3) |
| DFlash2 drafter (optional file) | Q8_0, BF16 | 584 MiB plus plans (section 9.3) |

Per sequence the card holds the recurrent state and rings (1,422.6 MiB at a 65,536-cell context, 433 MiB at 16,384): for each Gated DeltaNet
layer the state matrix and a convolution ring; for each attention layer the K and V cells (f16, or 8-bit with `--kv q8`, below), a ring of raw indexer keys and the pooled keys of
completed 4-cell blocks. Every history ring is indexed by absolute position (`slot = position mod ring_len`) and has `history + 33` entries; this is
what lets a window write ahead without destroying history: the slack is sized for a window of 32 rows, and `--window-rows` selects 1 to 16 (section 9.2).

### 2.1 The attention cache format (`--kv`) and the context of 131,072 tokens

`--kv f16|q8|q8q4|nvfp4|auto` (`RUE_KV`) chooses the format of the K and V cells; `auto` and the default are `f16`, the lossless cache of v1.2.0. **Every format serves up to 131,072 cells**: `idx_select` runs with
32 scores per thread above 16,384 blocks (65,536 cells) and with 16 below it, so that a context of at most 65,536 cells runs the plans of v1.2.0 unchanged, buffers included (a longer context also reads the
prompt's indexer scores in groups of 512 rows instead of 1,024, which keeps that buffer at 64 MiB).

The other formats store blocks of 4 cells (the unit the indexer selects) as small integer codes with one scale per group, and rotate: the keys and the queries by a normalised Walsh-Hadamard transform of
the whole head (256 values), the values by one of 64 values (llama.cpp's attention rotation, `self_k_rot` / `self_v_rot`: the Sylvester matrix, `H x H = I`; the rotation spreads the outliers of a
head over all its values, so that a scale per group fits all of them), after the RoPE; the attention output of a head is rotated back (the same 64-point transform) before the gate. The scores `q . k` are invariant.

| `--kv` | K | V | bytes per block of 4 cells (K + V) | share of f16 |
|---|---|---|---|---|
| `f16` | f16 | f16 | 4,096 + 4,096 | 100 % |
| `q8` | int8, f16 scale per 32 dims | the same | 2,176 + 2,176 | 53 % |
| `q8q4` | int8, f16 scale per 32 dims | 4 bits (llama.cpp q4_0: scale = value of the largest magnitude / -8), f16 scale per 32 dims | 2,176 + 1,152 | 41 % |
| `nvfp4` | E2M1 4-bit values, UE4M3 scale per 16 dims (llama.cpp NVFP4, no second-level scale) | the same | 1,152 + 1,152 | 28 % |

`-norot` after a name leaves the rotation out (`q8-norot` is the 8-bit cache of the branch `tune/kv8`), `-rot` adds it (`f16-rot` is the rotation alone, for measuring). NVFP4 is an emulation: the card has no FP4 hardware,
the nibbles are stored and decoded in the shaders (the scales are exact UE4M3 values, the products are exact in f32). The layouts, the quantisers and the transform are in `src/kernels/support/kv_fmt.hpp` (CPU twin, header
documents the byte layout), `src/kernels/glsl/include/kv_fmt.glsl` and `kv_fmt_w.glsl` (readers, writers). The writers (`attn_prep` for decode steps, windows and the draft block, `pf_kv` for prompt reading) quantise the
f32 values they computed, with the same butterfly (decode: shared memory and subgroup shuffles; prompt reading: registers and shuffles; the same floats); the readers dequantise at the load: `attn_part` (decode) uses
`code * d` in f32 (the lane's partial score times the scale, the weights times the scale), `pf_attn2` (prompt reading) `f16(code * d)` for the matrix cores; `attn_merge` and the epilogue of `pf_attn2` rotate the output back.
The draft block's cache follows the trunk's format. The formats other than `f16` are lossy: their output is not bit-equal to the f16 cache's (`research/q4ctx/RESULT.md` has what they cost).

### 2.2 Weights that do not fit the card (`--offload`), and the card

`plan_model` (`src/engine/manifest.cpp`) can place the routed-expert tensors (`ffn_{gate,up,down}_exps`, 83 % of the weights) of chosen layers in arenas of their own (`PlanOptions::host`, `ArenaPlan::host`); `DeviceModel::load` allocates those from cached system memory (`Arena::Kind::DeviceToHost`, a host-visible type the card can read) and the kernels read them through the same 64-bit buffer addresses as any weight: no kernel knows where a tensor lives, so the output is bit-identical to the all-VRAM load. A decode token reads 8 of the 256 experts of a layer, so the cost is the share of the experts that is on the host over the PCIe link (PCIe 4.0 x16 on the tested box; a smaller link, as on the RX 7600, would cost more). Which layers: the last ones, as many as are missing: the loader compares `plan.total_bytes + rest` with the device-memory budget minus the reserve (`Context::device_memory_available`), where `rest` is the engine's own estimate of the sequence state, head and workspaces (1.8 GiB plus 20.2 KiB per cell, from the measured card use of the tested card) and, only when layers have to move anyway, the drafters asked for. The optional parts check their room before they allocate (`GpuCore::require_device_memory`), at every context when weights are on the host or `RUE_VRAM_LIMIT_MIB` is set. `README.md` has the measured cost on emulated 16, 12 and 8 GB cards.

The card is found by `vk/gpu_family.cpp` (Navi 31 / 32 / 33 by PCI id or RADV name) and everything else comes from Vulkan: memory heaps and budgets (`VK_EXT_memory_budget`), limits, subgroup sizes 32 and 64, cooperative-matrix types. `RUE_VRAM_LIMIT_MIB` caps the device-local heap the context reports and every allocation against it (emulating a smaller card; `vram_limit_gpu` tests it). No kernel parameter, plan or heuristic reads the compute-unit count or the memory size (the sources were searched for both); the sizes of grids come from the problem, and the drafting policy's cost table (`round_loop.cpp`) is a measurement of the tested card.

## 3. The activation format (act32)

Activations that meet quantised weights are stored as three arrays per vector of N values (N a multiple of 64): `int8 q[N]`, `float d[N/32]` (one
scale per block of 32, `d = max|x| / 127`) and `int32 s[N/16]` (the sum of `q` over each half block, needed for the "min" terms of the K-quants). The
dot product of a weight sub-block with an activation block is an integer dot (`dotPacked4x8`, one instruction per 4 products), scaled by the weight
scale and `d`. Several columns (up to 8, for windows and prompt reading) are stored column-major and concatenated. One helper (`act32_block`,
`src/kernels/glsl/include/act32.glsl`) is the only producer, so a column's words never depend on the other columns: this is the property that makes
a window row bit-identical to a plain token ("row-exactness", section 10).

## 4. A token as a recorded plan

### 4.1 Plans, stages, barriers

One decoded token is one `StepPlan` (`src/engine/plan.hpp`, built by `build_decode_plan` in `decode_plan.cpp`). A **dispatch** is one `vkCmdDispatch`
of one kernel with a push-constant payload. A **stage** is a set of dispatches with no barrier between them: they may overlap on the card, so
their read sets and write sets must be disjoint. Between stages the executor records the narrowest memory barrier (compute to compute). A plan validator
checks the declared reads and writes of every dispatch by buffer name (one writer per buffer and stage, no read of a buffer written in the same
stage), and a workspace allocator places the intermediate buffers, sharing memory between buffers whose lifetimes do not overlap.

Why the number of stages matters: a dependent dispatch costs about 1.0 us whatever its size (barrier, drain of the previous wave, ramp of the
next; 0.5 to 0.7 us stand-alone, 1 to 1.6 us measured in place), so a stage that moves 2 MB (about 2.5 us at 790 GB/s) is dominated by it. The streaming
ceiling measured on this card is 791 GB/s (98.9 % of the nominal 800); large matrices reach 91 to 97 % of it, matrices below 2 MB run at 450 to 650 GB/s.
The plan therefore fuses wherever the data flow allows:

* the hyper-connection read (norm, down projection, up projection and stream mix) is one dispatch, `hc_read`, with a small counter protocol between
  its roles inside the dispatch (-152 us per token against three stages);
* the residual write is the epilogue of the output projection (`mv_k`, `dec_iq_mv`) or of `moe_down`: 80 stages fewer;
* the feed-forward half is three stages: router and shared gate/up; routed gate/up with the shared expert's SwiGLU and down projection beside
  it; routed down with the residual write;
* the head is two stages (section 6).

The greedy plan of one token has 347 stages and 506 dispatches in 42 command buffers (printed at load: `gpu: plan dense head: ...`; the plan without the head has 343 and 501). The kernels read
the position of the token as a push constant (ring slots and cache cells), so the executor re-records the command buffers every token (about 70 us on
one thread); this is done while the card runs the previous token.

### 4.2 Submission: one submit, event marks, look-ahead

A token is one `vkQueueSubmit2`. A submit longer than about 1 ms pays a one-off step of 0.15 to 0.23 ms (cause unknown: it is time spent without a
pipeline drain, not the submit itself), so earlier versions cut the token into five chained submits of at most 0.9 ms. Now the command buffers are
cut at calibrated points (the engine measures the command buffers once at load) and a tiny command buffer with `vkCmdSetEvent2` on a device-only event
sits between the groups; an event mark costs about nothing, a timestamp mark costs 12 us. Greedy decode (and whole-vocabulary keyed sampling) runs
a **look-ahead** loop: the next token's chain is recorded and queued while the current token executes, behind a gate, a `VkEvent` the host sets
after it has read the token and written the next step row (embedding row, 16 n-gram rows, control words). The command processor waits on the
event itself. Per token the card is idle for about 7 us (27 us without look-ahead). The host thread spins on the result word and uses one core.

Two caveats are part of the design. The host-set event wait is outside what the Vulkan validation layer accepts (`VUID-vkSetEvent-event-09543`, and
`VUID-vkCmdWaitEvents2-pEvents-03840` at submit); RADV 26.3.1 runs it correctly and deterministically (14,000 tokens identical to the simple loop), and
`RUE_GATE=sem` switches to a legal timeline-semaphore gate (about 2 tokens per second slower). A closed gate that the host never opens would stall the
card until the kernel driver's job timeout; the engine opens all gates on exceptions, in destructors and in a crash handler, but not on SIGSTOP or
`kill -9` at the moment a step is queued.

### 4.3 Measured dead ends

These were built, measured and removed or left off by default. Each is bit-identical in output and not faster.

* **Reading weights ahead is zero-sum.** Dispatches that touch the next stage's weights during a stage with idle compute (into L2 or the 80 MB
  Infinity Cache) make the next stage faster by what they cost in the stage that carries them: every byte moved costs its bandwidth time (700 GB/s) wherever
  it moves (qkv weights spread over the three `hc_*` stages: next stage -152 us, carrying stages +173 us, token +60 us; down weights of the chosen experts
  prefetched by `moe_gu`: stage 3 from 10.1 to 5.8 us, stage 2 from 15.6 to 21.9 us).
* **In-kernel counters instead of barriers do not pay.** One stage for a whole feed-forward half (`RUE_FFN_MERGE`: release, atomic, poll, acquire
  between workgroups) took 32 to 34 us per layer against 31.4 for three stages; the Gated DeltaNet delta and the output projection in one stage
  with a polled counter gave 4,264 to 4,290 us per token against 4,227 to 4,254 with a barrier. The chain "last workgroup stores, release, atomic, poll,
  acquire, dependent loads" costs more (about 4 us) than the stage boundary it removes (about 3 us). The same kernels with the waits switched off
  were faster and wrong. Two traps, kept in the source as comments: loads after a poll must not be `readonly` references (the compiler may reorder them
  and the consumer reads stale data), and a poll loop whose result is unused is optimised away.
* **A cheaper barrier did not turn up.** The narrow compute barrier is the cheapest ordering found; dispatches without a barrier overlap and are
  not ordered (the harness fails a chain without barriers: it counts 1 where 257 is expected); a full memory barrier on the event marks changed nothing.
* **A shader cannot poll host-written memory on this driver.** A kernel spinning on a word the host writes later (volatile load, atomics; word in
  VRAM over the BAR or in host-cached memory) never sees the write (5 of 5 variants timed out): the GPU L2 serves a stale line, and a shader's store to host
  memory is not reliably visible to the host before the fence (visible in one probe pattern, not in a chain of stages: `FINDINGS.md` 2.4). This is why the gate is a command-processor event wait and not an in-kernel spin.
* **Other fusions that were not faster:** one dispatch for two matrices of the same tensor (qkv and z): no change; a decode-once `moe_down`: the
  kernel is not limited by the decode.
* **What did work, outside the engine so far:** the Infinity Cache can be told per mapping not to allocate weights (a kernel flag that Vulkan and RADV never set); with a preload shim it took 3.4 to 6.4 % off the plain token with an identical token hash. Since v1.1.0 the engine sets it itself (`RUE_INFINITY_CACHE`, on by default) and `RUE_IC_SWITCH` (default 1) turns it off while a prompt is read in batches, because the batched read loses 7 to 8 % with the flag on all the time (`FINDINGS.md` 1.7).

## 5. Kernel families and the test harness

All kernels are GLSL compute shaders compiled with `glslc` and embedded in the binary; wave32 pipelines with required full subgroups; every shader
addresses buffers through 64-bit device addresses passed in push constants (`rue_bda.glsl`). Families (directory `src/kernels`, driven by `src/engine/decode_plan.cpp`):

| family | kernels | job |
|---|---|---|
| dense mat-vec | `mv_k` (Q8_0, Q4_K, Q5_K, Q6_K), `dec_iq_mv` (IQ4_XS), `mv_f` (BF16, F32) | projections; 1 to 8 columns, up to 8 matrices per dispatch, output epilogues (residual write, act32) |
| routed experts | `moe_gu` (top-8 selection in the prologue, gate/up, SwiGLU, act32), `moe_shd` (shared expert second half), `moe_down` | in a window the last workgroup of the router product makes a routing plan (`include/moe_plan.glsl`: one entry per distinct expert); every distinct expert is decoded once and dotted with every column that chose it |
| hyper-connections | `hc_read`, `hc_write`, `hc_zero`; the stand-alone `hc_norm`, `hc_down`, `hc_up` | residual streams |
| mixers | `gdn_delta` (Gated DeltaNet token mixer, one dispatch for 1 to 8 columns, replay mode for windows), `attn_prep`, `idx_score`, `idx_select`, `attn_part`, `attn_merge` | recurrent and sparse attention layers |
| n-gram injection | `ple_proj`, `ple_emb`, `ple_mix` | block 1 |
| head | `head_pre`, `head_fb`, `head_rescore`, `head_guard`, `head_plan`, `head_exact`, `head_final` | section 6 |
| window | `win_accept`, `win_copy` | section 9.2 |
| drafters | `mtp_*` (5 kernels), `dfl_*` (11 kernels) | section 9.3 |
| prompt reading | `pf_*` | section 8 |

**The harness (`rue-kbench`).** Every kernel is registered with the harness with its variants (specialisation constants: workgroup size, lanes per
row, unrolling, layout, output mode, ...), its shapes, a CPU reference in double precision and data generators of three kinds: random,
exact (integers, tolerance zero) and adversarial. `rue-kbench parity KERNEL` runs every valid variant on every shape and compares it with the reference;
a "row-exact" check runs the same data in different columns and different COLS and requires identical words. `rue-kbench bench KERNEL` times a
variant with GPU timestamps on a cold 2 GiB pool of weight copies (the pool is far larger than the Infinity Cache), median of 7 runs, chained with the
narrow barrier. `--variant` and `--shape` select; kernels with real tensors (`*_real`) read the model file. The parity runs of the dense family alone are tens of
thousands of runs. Bring-up tools for the engine (`rue-gpuparity`, `rue-gpuqa`, `rue-prefillparity`, `rue-mtpparity`, `rue-wintest`,
`rue-roundtest`) are described in section 10.

## 6. The output head

The head multiplies the final 2,048-vector with 248,320 rows of Q6_K (417 MB, 17 % of the bytes of a token). The
greedy head reads less and still returns exactly the argmax of the exact logits:

1. **Preselector** (`head_pre`, one workgroup per 1,024 rows, 243 workgroups): reads only the `pre` array (the two high bits of every quant and the
   scales, 163 MB) and computes an approximate score `A` for every row. Each wave keeps its 16 best, the workgroup the 32 best (ties to the lowest id,
   by packing the row number into the low bits of an order-preserving key so one `subgroupMax` selects).
2. **Rescoring** of those candidates with the full row (from `pre` and `low`) gives exact logits `E`; the best exact value of each workgroup is kept.
3. **Guard.** Let `tau` be the 32nd-best preselector key of a workgroup. Every non-candidate row has `A <= tau`; if its true value could still exceed
   the best exact candidate `L*`, the workgroup is "unsafe". The error of the preselector is bounded by `kappa_g * ||x'||` (`x'` the act32-rounded input,
   `kappa_g` a per-workgroup constant), so a workgroup is safe if `tau + 1.5 * kappa_g * ||x'|| < L*`. For about 80 % of the tokens no workgroup is unsafe
   and the result is written at once.
4. **Fallback** (`head_fb`): the unsafe workgroups are rescored with all their rows at full precision, and the last block merges.

The fused chain is two stages (`head.pre`, `head.fb`) instead of six (320 to 252 us in the stage profile, about 10 us in the unprofiled window), and
`head_pre` is at the streaming floor of its layout (164 MB in 238 us = 685 GB/s).

**The exactness guard is empirical.** `kappa_g` is the maximum of `|E - A| / ||x'||` over 97,002 calibration positions (four text kinds), times
1.5. No violation was found: 0 token differences in 26,590 held-out positions with the 1.5 factor (and 0 also without it), 833 teacher-forced
positions and 400 free-running tokens against the exact head in the engine. There is no proof. **The table belongs to one model file.** At load, while the
loader builds the `pre` and `low` arrays from the file's bytes, it hashes the bytes of `output.weight` (`checksum64` of each block of 2,048 rows, then of
the list of block hashes; 0.08 to 0.09 CPU seconds summed over 8 threads, the whole head build takes 0.02 to 0.03 s) and compares the result with the fingerprint stored next to
the table (`src/engine/head_kappa.hpp`). If they differ, or the matrix has another number of workgroups, the engine prints one warning and uses the exact
full head (`head_exact`, every row at full precision; 249.0 against 230.9 tokens per second in the in-process benchmark, same token stream).
`rue-headtable` prints the fingerprint of a file and, given a table from `tools/headstudy`, the source of `head_kappa.hpp` for it
(`tools/headstudy/README.md`).

With sampling the same plan serves whole-vocabulary sampling (section 7); the K-list head (`head_pre` in its K-list variant, `head_kfb`, `head_ksel`: three stages) serves top-k 1 to 32 with top-p and
penalties; the older 20-entry-list variant (`head_pre` + `head_rescore` + `head_guard` + `head_plan` + `head_exact` + `head_final`) remains for the tools; the logits variant writes all 248,320 logits for the CPU sampler.

## 7. Sampling on the card

Sampling uses the Gumbel-max rule with **keyed** noise: `g(seed, position, id) = -ln(-ln u)` with `u` from the top 24 bits of Philox4x32-10
(counter = id, position, a tag; key = seed), added to `logit / T`, and the token is the argmax, ties to the lowest id. The natural logarithm is a polynomial
(maximum error 6e-9) so the card and a CPU twin (`src/kernels/head_gumbel.hpp`) agree bit for bit. Because a draw depends only on seed, position and the
logits of that row, never on which pass computed the row, **a drafted token never changes a draw**: this is what makes drafting exact for sampled
requests. Full-vocabulary sampling costs what greedy costs (232.0 against 232.5 tokens per second when it was measured).

Which request shapes run where (`choose_head` in `src/engine/verify_seq.cpp`, the only place that decides):

| request | where | drafting |
|---|---|---|
| temperature 0 (everything else ignored), or top-k 1 without penalties | greedy head on the card | yes |
| temperature > 0, no penalties, top-k 0 (or the whole vocabulary), top-p 1 | keyed Gumbel on the card | yes |
| temperature > 0, top-k 1 to 32 (1 to 25 when a penalty is set), any top-p, any presence / frequency / repetition penalty | the K-list head on the card (below) | yes |
| temperature > 0, no penalties, top-p < 1 without top-k | card decides for most tokens (about 75 % in an early measurement); the rest read the logits back and use the CPU sampler | no |
| penalties without top-k, top-k above 32 (25 with penalties), repetition penalty <= 0 | all logits read back (1 MB), CPU sampler (`serve_sampler.cpp`, the exact rule of `src/cli/README.md`) | no |

`RUE_CPU_SAMPLING=1` forces the last two rows for everything.

**The K-list head** draws, from the exact logits of the row, what `rue::ksample::keyed_token` (`src/kernels/head_ksample.hpp`, the CPU twin; its header comment is the rule) computes: penalties on the tokens generated in this request
(counts kept on the card), the top-k entries (ties to the lower id), the nucleus of those entries with the engine's float `exp` and a sequential float sum, then the keyed Gumbel draw over the survivors. It finds the entries without scoring every row
exactly: the preselector ranks the penalised approximate scores, every workgroup rescoring its 16 best candidates exactly; a threshold is taken from the exact candidate values, the rows whose approximate score can still reach it (a few
hundred to a few thousand, 0.6 to 1.0 % of the vocabulary on generated text) are rescored exactly, and the lists are merged. In a verification window a row also counts the drafted tokens before it, and the lists hold 32 entries,
which is why top-k is limited to 25 with penalties (7 drafted tokens). A column that the card cannot decide (more than 1,024 entries above the threshold, or fewer than k distinct entries) ends the accept walk before it and is drawn by an exact slow path
(all 248,320 logits of the column and the CPU twin); it fired 0 times in the tens of thousands of real columns of the tests and the server runs. Like the greedy head's guard, the bound on the preselector's error is empirical (the measured maximum times 1.5; no violation in the tests), not proved.

## 8. Batched prompt reading

A prompt of 16 or more tokens to be read is processed in chunks of up to 4,096 tokens (`RUE_PREFILL_CHUNK`; `RUE_PREFILL=off` goes back to
decode steps, 245 tokens per second) by a separate plan per chunk (`prefill_plan.cpp`, `gpu_prefill.cpp`): about 900 dispatches, one submit and 41 command buffers per chunk. The workspace is 1,261 MiB at a chunk of 4,096 and a 65,536-cell context (1,401 MiB with the DFlash2 tap arrays). The head is not run: the last prompt
token goes through an ordinary decode step, which also yields the first logits. The host gathers the next chunk's embedding and n-gram rows
into a staging area while the card runs the current one.

* **Dense products** (`pf_mm`) run on the matrix cores: int8 x int8 to int32 `v_wmma_i32_16x16x16_iu8` with the weights decoded to int8 tiles in
  shared memory and a float scale applied per 32-weight group (per 16 for Q6_K) in the epilogue. Tiles of 128 x 128 or 128 x 192 tokens by rows, six waves of
  wave64 (3 per SIMD) for the large shapes; 40 to 52 TOPS on the big shapes. The scale epilogue does not overlap with the matrix instructions and is about a
  third of the kernel. An exact f16 form (the activation in two f16 pieces) was built and loses; a dot-product tile kernel loses 4x.
  **The accumulator form differs from decode's:** the int32 accumulator of a group starts at the bit pattern of the float 1.5 x 2^23, so the bits after
  the matrix instructions are the float `12582912 + I`; the weight scale is applied as `fma(dw, f, -dw * 12582912)` = `dw * I` with one rounding. The
  integer sums are exact (all bounds are below 2^22); the float order of the min term of the K-quants differs from decode's single fma, within the
  kernels' tolerance (1e-5 of the sum of absolute terms).
* **The large dense products read pre-decoded operands** (`pf_mb`, chunks of 512 tokens or more; switch `RUE_PF_PRE`): the recurrent and the query projection, the two output products and `hc_up`. A matrix is decoded once per chunk
  (`pf_mb_packw`, beside a stage that does not need it) into int8 fragments of 16 x 16 (256 consecutive bytes) and float scales in one scratch buffer that every block reuses; `pf_mb_packa` lays the activations out the same way. The matrix
  kernel then takes every operand with one 128-bit load per lane: no shared memory, no barrier, no decoder, every wave alone on 64 tokens x 64 rows (32 tokens x 4 x 32 columns for `hc_up`). Float operations and their order are those of `pf_mm`, so
  the results are the same words (`gpu_prefill_switches` compares every residual and the sequence state bit for bit). `hc_down`, the shared expert, and everything on shorter chunks stay on `pf_mm`.
* **Routed experts** (`pf_moe_*`): the router's top-8 for the whole chunk, then a stable sort of (token, expert) pairs into work items of 64 pairs
  per expert (`pf_moe_book`, three stages), a grouped GEMM for gate/up with SwiGLU and act32 (`pf_moe_gu`), one for down (`pf_moe_down`), and a combine in
  decode's slot order (`pf_moe_combine`). The int8 matrix form is used from chunks of 1,024 tokens, other forms below.
* **Gated DeltaNet** (`pf_gdn`): three phases in one shader (prep, scan, finish), bit-identical when the chunk starts are multiples of the scan batch of 16 tokens, otherwise equal up to float rounding; the state ends exactly where
  `gdn_delta` leaves it.
* **Attention** (`pf_kv`, `pf_idx_score`, `idx_select`, `pf_idx_union`, `pf_attn2`): a flash-style kernel on the matrix cores with P rounded to f16
  (about 4e-4 of the row maximum) for rows up to position 2,050 (dense) and the sparse form from 2,051, which runs on the union of the selections of
  groups of rows.
* **Hyper-connections** (`pf_hc_*`, `pf_mm` with the hc outputs), n-gram injection (`pf_ple`).

A prompt fed in parts cut at other positions gives another float order than one feed, because tiles, work items and scan batches are laid out relative to the start of a chunk
(`gpu_prefill_chunks` prints the first-token KL between such reads and judges only the KL against decode steps; section 10). A read of the same feeds did not depend on what the memory held before in the cases tested
(`rue-pfpoison`; `STATUS.md`, 8). Batched reading is not bit-identical to reading with decode steps either, because the float order of the dense products and the router differs and the model amplifies it
(section 10). Reading speed is 5,000 to 5,450 tokens per second without a drafter, about 1 % less with the drafters attached (`BENCHMARKS.md`). With
the model's draft block attached, stages appended to every chunk write its attention cache for the chunk's rows (1.5 us per prompt token by a stage profile; before, the drafter caught up in passes of 8 rows after every chunk, 6 to 7 % of the read). With
DFlash2 attached the chunk keeps five tap arrays (`[T][2,048]` f32 each, +140 MiB); only the last 2,048 prompt positions are injected (the drafter's window), the older rows are noted as tokens only; a chunk with at least 256 rows inside the window is injected by one plan that reads the tap arrays in place, shorter parts are copied in batches of 32 rows and injected in 8-row passes.

## 9. Drafting

### 9.1 The round

`Session::generate` with a drafter runs **rounds** (`src/engine/round_loop.cpp`). A round: the policy decides which drafter's proposals to verify and how
many (`k`, possibly 0: a plain step); the **verifier** runs the anchor (the token the model has not processed) and the `k` proposals as `W = k + 1` rows
in one pass and returns the longest prefix the model agrees with plus the model's own next token; every drafter is told the committed rows and their
features; the emitted tokens (`n_acc + 1`) go to the client in one callback. **The rule: the output with drafting is the output without it**
(`round.hpp`). The loop cuts a window to what plain decode would still do (rows up to `max_tokens`, up to the context, never a drafted stop token), does
not deliver or append the stop token, and keeps the session state identical to what plain decode leaves behind.

### 9.2 The verification window

`WindowVerifier` (`window_verify.cpp`) runs W = 1 to 8 columns by default, up to 16 with `--window-rows`, through **the same plan builder as the plain token** (`DecodeConfig::cols = W`): every
kernel has a COLS parameter and the act32 helper makes the words of a column independent of the others, so each row is bit-identical to the plain step.
The accept walk (`win_accept`) is the last stage: for greedy or keyed-sampled requests it compares the model's token of row r with draft r + 1 and
writes the count and tokens into a host-visible record. The cost of a pass grows slowly because the dense weights are read once for all columns; the
routed experts grow with the number of distinct experts among the rows (about 420 us of the 680 us per added row).

**State rules** (what a rejected row must not change):

| state | what a window row writes | why a rejected row is harmless |
|---|---|---|
| Gated DeltaNet state `S` | nothing. `gdn_delta` runs the rows in registers and writes the *replay inputs* of the pass (k-hat, v, beta, e: 6,208 floats per row and layer) into a store; at the start of the next pass, or before any plain step or snapshot (the **flush**, one stage of 30 dispatches), it replays only the committed rows from the store and writes `S` once | `S` only ever advances by committed rows; the replay is the same instruction sequence on the same stored floats, so the result is bit-identical to plain steps. This is the lazy commit. |
| convolution ring, raw index-key ring, n-gram ring | the raw projection / key of the row at `slot = position mod ring_len`; the rings have `history + 33` entries | a rejected row at position y writes the slot of `y - ring_len`, which nobody reads again; the committed execution of y rewrites it |
| K and V cells, pooled keys | cell p of every row; the pooled key of a completed block | rewritten by the committed execution before anything reads them (a committed row never reads a block completed by a later row) |
| routing, penalty counts | per row, no state | none |
| row features (final residual, five taps) | `win_copy` writes them into rings of the sequence state | drafters take committed rows only |

**Width and position.** Exact widths 1 to 8 only (wider windows were designed, not built). A window is cut at position 2,051: rows up to 2,050 use the
dense attention plan and rows from 2,051 the indexer plan, and a pass holds one kind (the sparse plan cannot run below 2,051 because `idx_select` leaves
unused entries unset); only windows that start at positions 2,044 to 2,050 are narrower because of it. Sampling forms: greedy, and keyed full-vocabulary
sampling (section 7). **Cost** (GPU time of one pass, all rows of the previous window accepted, mean of runs): 3.74 ms for one row, 7.91 ms for eight at 800
positions (0.60 ms per added row); 3.93 and 8.58 ms at 8,000 positions. This table is built into the policy (`kMs` in `round_loop.cpp`).

### 9.3 The drafters

**MTP** (`mtp_*`): the model's own draft block `blk.40` runs on the card as a self-contained plan. `MtpChain` (depth 1 to 4, one command buffer, no host
in between, 24 stages per step) takes the last committed residual and the token embedding, runs the block (a Q4_K routed-expert layer and a sparse
attention layer with its own cache) and picks the next token with a **shortlist head**: only 40,960 frequent token rows plus a ring of 8,192 slots for tokens seen
in this request (271 MiB, 5.8 KB per row), two-stage like the main head; a draft that is not on the list is never proposed (this changes the depth-1
proposal in 0.7 to 1.3 % of anchors). It also writes the top-2 margin; a margin gate cuts the offer. For sampled requests the keyed Gumbel noise of the target's own draw is
added to the candidates, so the proposal follows the draw the verification row will make. A chain of depth 3 costs 0.43 ms (163 us for the first step, about 134 us for each further step); the catch-up
that writes the block's cache for committed rows costs 29 us for one row and 62 us for eight. Proposals match the CPU reference at the proposed tokens
in 99.7, 99.0, 98.0 and 96.0 % of anchors at depth 1 to 4 (every disagreement is a near tie).

**DFlash2** (`dfl_*`, `dflash2_*`; an optional file, `--drafter`): a 5-layer block drafter of 395 M parameters that proposes 7 tokens at once from a
block of one anchor and seven mask rows. It reuses the target's embedding and output head and reads five **taps** of the target: the input `x` of the attention-side hyper-connection read of blocks 20, 24, 28, 32 and 36 for every committed row
(tap A). The GGUF names this input (`dflash.target_feature = hc_mixed`) and the drafter was trained on it; llama.cpp b344b48 ignores the key and feeds the mean of
the raw residual streams instead (tap B). The difference decides acceptance: on code, tap A accepts 4.8 of 7 proposals per round, tap B 1.8 to 2.8 (the CPU
reference measured both; another engine's replay found 1.2 to 2.0). Per round the card runs `inject` (the committed rows' taps into a K/V ring of 2,048 positions: 5
stages) and `forecast` (71 stages, a selector walk over candidate pairs at the end); together 0.81 ms (0.83 at a full ring). The drafter's head reads a shortlist of 32,768 rows (+ a ring of
4,096); a shortlist this size loses 3 to 8 % of the tokens per round by the CPU statistics. It proposes greedy tokens only.

**Copy drafter** (`copy_drafter.cpp`, `src/draft/suffix.cpp`, host only): an online suffix automaton over prompt and generated text; when the
last tokens (at least 8) occurred before, the tokens that followed are proposed (the most recent occurrence, up to 127 tokens, the match length as confidence). On
a copy-heavy edit 98 % of anchors have a match and the first proposal is right 99.8 % of the time; on fresh code and on thinking text it offers nothing and costs nothing.

### 9.4 The policy

`Policy` (`src/draft/policy.cpp`) is pure host code: no model, no clock. `decide()` prices each cut `k` with a **cost table** (verify time by width and
context band, from the measurement above; drafter time per step) and a **calibrated acceptance** (the probability that proposal j is accepted given the
earlier ones, learned online by drafter, regime, confidence bin and position, with decay and a prior; DFlash2's prior is the bin's own value), and picks
the `k` that maximises `E[tokens] - lambda * ms`, where lambda is the drafter's achieved rate (a renewal-reward rule: the plain ratio `E / ms` cuts windows
too short). A plain step is the fallback, with a hold and periodic probes. Which model drafter proposes is a rule per regime (`--draft auto`): **MTP inside the
reasoning block and whenever the request samples** (its chain is cheaper, 0.5 against 0.85 ms, and thinking text is what limits acceptance), **DFlash2 in
the greedy answer** (on the code prompt 4.2 tokens per round against 3.7 for MTP), the copy drafter when its match is long. Modes `mtp`, `dflash2`, `copy` force one drafter.
The regime follows the token stream (`<think>` and `</think>`). The policy runs on recorded traces offline (`rue-policy-replay`).

## 10. What is verified and how

Four kinds of reference, in order of strictness.

1. **Bit-identity gates (the engine against itself).** Window rows against plain steps, drafting against plain decode, look-ahead against the simple
   loop, a prompt read against the same read over memory filled with other data, marks and gates against chained submits. These are equalities of words, logits and state hashes, not
   tolerances. (A prompt fed in parts cut at other positions is not in this list: that is another float order. `gpu_prefill_chunks` holds the first-token KL of each such read against decode steps below 0.05 and prints, without judging it, its KL against the one-feed read: 2.1e-3 to 5.2e-3 on a 2,099-token text.) `rue-wintest`: 35 accept cases bit-identical in both forms (all logits of every committed row and the 8 following plain steps, plus a hash of
   the whole sequence state: every layer's state and rings, the n-gram ring, K, V and pooled keys); chains of 2,000 to 2,400 tokens of windows with random
   widths and random drafts equal plain decoding token for token and in state hash (code and thinking prompts, greedy and keyed-sampled, across position
   2,051); windows at position 2,030 and at 8,000 equal the plain steps bit for bit. `rue-roundtest`: 700-token runs of the code and thinking prompts,
   greedy and T = 1, with ten proposal sources (MTP, DFlash2, auto, alternating, the copy automaton, scripted exact proposals, 30 % wrong, garbage with stop
   tokens mixed in, hybrids): the token stream and the card state afterwards equal plain decode. Stop token, `max_tokens`, context full and cancel inside a
   round, and session-level flows (prefix reuse, cancel and continue) equal the `--draft none` engine. Through the server the text hash of every
   drafting configuration equals the plain one (`BENCHMARKS.md`). Look-ahead against the simple loop: 12,000 tokens and 2,200 tokens across 2,051, tokens
   and logits bit for bit. Memory a kernel did not write (`rue-pfpoison`, `ctest -R gpu_pfpoison`): the same prompt is read with the plan's workspace, the staging rows and the
   sequence's not yet written cells filled with zeros, NaN, infinities, denormals, negative zero, random words or another prompt's leftovers, and with every workspace byte outside a
   buffer's declared lifetime overwritten after every stage; the sequence state has to be bit-identical in every case (single chunks of ten lengths from 1 to 130 rows, second feeds of 16, 32, 64, 128, 192 and 256 rows
   plus and minus one, chains of several short feeds, reuse through the snapshot, the draft layout (skipped without the drafter file), a chunk capacity of 16; another prompt's leftovers in `gpu_pfpoison_right` and `gpu_pfpoison_snap`), and two controls with a deliberately wrong setting have to report a difference.
   Decode steps, windows and heads are run with their workspaces, step slots and cells poisoned (`ctest -R 'gpu_.*_poison'`): the window and head checks have to hold inside the poisoned
   process, and the token stream of a poisoned run (greedy, sampled over the whole vocabulary, top-k) has to equal that of a clean run of the same command.
2. **A CPU reference with an arithmetic-matching mode** (`src/ref`). A forward pass of the whole model in two modes: float, and a mode that reproduces
   llama.cpp's CPU arithmetic (activation quantisers, integer dot products, `expf`, softmax in ggml's order, ported with the same operation order). The
   per-block test (`rue-gpuparity --mode feed`) injects the reference residual at every block boundary and compares the card's block with the reference's: against the
   arithmetic-matching reference the worst relative error per half-block over 256 positions, all 40 layers and all 13 weight types, is 0.58 %, the mean 1e-5
   to 1e-4, with one expert-set swap (a near tie between two router logits) in 10,240 feed-forward halves.
3. **llama.cpp as an oracle** (`tools/oracle`, a built llama.cpp tree, fixtures dumped once): tokenizer and chat template (same token ids and prompts), the
   tap values of a token, teacher-forced logits, the DFlash2 and MTP drafting of llama.cpp itself. The end-to-end figure: over 512 teacher-forced positions of mixed
   text the card agrees with llama.cpp on the top-1 token in 92.0 % of positions with a mean KL divergence of 0.0230; llama.cpp's own other
   execution path scores 0.0193 on the same positions (other comparisons of llama.cpp against its own paths gave 0.0194 and 0.0219), which is the level at which two correct evaluations of this model agree. By a strict
   reading the card is marginally above that floor (the difference of 0.0036 nats to llama.cpp's batch path has a 95 % bootstrap interval of +0.0006 to +0.0070; against the
   reference it emulates the difference is not significant).
4. **Unit tests** with no model and no card (`ctest -L unit`): the plan validator, workspace aliasing, the n-gram hash, state layout, the window sampling
   decision, the fingerprint decision of the head table, the policy, the suffix automaton, the sampler rule, the JSON parser, the GGUF reader (with a fuzzer),
   the tokenizer against golden files, the HTTP parser.

**Why exactness is about words and not about llama.cpp.** The model amplifies rounding: a relative perturbation of 2^-23 in an input residual
changes the routed output of a block by 1e-3 to 1e-2 (router softmax and act32 rounding are step functions of their inputs), and a free-running
generation of a few hundred tokens separates from another correct evaluation wherever the margin between the two best tokens is small (0.016 to 1.2
logits in the measured cases). Two correct engines therefore produce different text from the same prompt, and so do two correct paths of this engine (the
batched prompt read and the decode-step read, or two chunkings). What the engine guarantees is the rule above, and what it measures is the agreement in
the previous paragraph.

## 11. Source map

```
src/engine/decode_plan.cpp     the plan of one token (and of a window: COLS = W), push-constant mirrors, HeadStore, Router16
src/engine/plan.*              StepPlan, validator, workspace, executor, StepSubmitter (chained, marks, gates)
src/engine/gpu_core.*          device + model + state + recorded variants; step(), look-ahead (la_*), calibration
src/engine/gpu_engine.cpp      Engine / Session: set_prompt (prefix reuse), generate (plain loop, rounds), drafters, sampling choice
src/engine/gpu_prefill.*, prefill_plan.cpp, prefill_taps.*   batched prompt reading
src/engine/window_verify.*, round.hpp, round_loop.*, verify_seq.*   verification window, the Verifier / Drafter contract, the round loop, the reference verifier
src/engine/mtp_*, dflash2_*, copy_drafter.*   the three drafters
src/engine/head_kappa.hpp, head_fingerprint.hpp, head_table_main.cpp   the head's bound table and its fingerprint
src/engine/loader.*, manifest.*, state.*, host_step.*   weights, per-sequence state and step buffer, host side of a token
src/kernels/                   the GLSL kernels, their registrations, CPU references and rue-kbench
src/draft/                     drafting policy, suffix automaton, DFlash2 and MTP references on the CPU
src/ref/, src/quant/, src/tok/, src/gguf/, src/json/, src/server/, src/vk/, src/cli/   as named in docs/DEV.md
```
