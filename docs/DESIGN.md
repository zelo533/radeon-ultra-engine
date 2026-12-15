> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# DESIGN: the GPU decode path (one token per step, no drafting)

Status: design v1, 2026-12-12, written from measurements on the tested card and from reading the sources
(llama.cpp `src/models/qwen4exp.cpp`, Citron, AMD-Engine + 7900-xtx patches). Nothing in this file has been
implemented. Numbers are tagged: **[M]** measured on this card on 2026-12-12 (report named), **[S]** read in
source, **[C]** computed from the tensor table or from [M] numbers (the arithmetic is reproducible from the tensor table,
`docs/data/qwen4-tensors.tsv`, and the [M] numbers), **[A]** an assumption that a micro-experiment (section 9.2) must confirm.
The mathematics of the model is in `docs/MODEL.md`; this file only restates what a
kernel author needs.

## 0. Summary (read this first)

Goal: plain decode 300+ tok/s = at most 3.33 ms per token. Pure streaming roofline for the 2.41 GB read per
token is 3.05 ms [M 791 GB/s, C]. Best engine today: Citron 5.28 ms (748 dispatches).

| | first correct version (a) | tuned target (b) | stretch (c), needs experiments M1-M7 |
|---|---|---|---|
| expected ms/token, ctx <= 2051 | 5.2 | 4.0 | 3.5 |
| expected ms/token, 37K context | 5.3 | 4.1 | 3.6 |
| tok/s | 190-200 | 245-250 | 280-285 |
| dependent stages per token | 419 | 419 (+20 with sparse attention) | same |
| dispatches per token | 501 (521 sparse attention) | same | same |
| bytes read per token | 2.41 GB + 0.13 GB state | 2.12 GB + 0.13 GB state | same |

- **3.33 ms is not reachable by this plan on current measurements.** The tuned plan lands near 4.0 ms; if every
  experiment in 9.2 succeeds, about 3.5 ms. The remaining 0.15-0.2 ms would have to come from byte reductions that
  are NOT result-equivalent (section 6.6) or from a new idea. Section 7 shows where each tenth of a millisecond goes.
- For comparison: Citron issues 748 dispatches (each followed by a full barrier, so about 748 stages), Strata about 1,045 kernels, AMD-Engine
  867 per verify window, llama.cpp 2,017 with 1,442 barriers. This design issues **501 dispatches in 419 dependent
  stages** (short context). Dispatch count is not the cost; each stage costs about 1.0 us plus its bytes (section 1.3).
- Where the gain over Citron comes from (5.28 -> 4.0): (1) the tiny BF16 projections (ssm_beta_alpha, attn_k/v,
  indexer; 1.26 ms [M Citron source]) become independent kernels inside a stage that is already paid for;
  (2) about 400 norm/mix/pack dispatches disappear into prologues and epilogues of the kernels around them;
  (3) the output head reads 39 % of its bytes instead of 100 % (two-stage head, section 6.1); (4) router logits
  are stored in 16 bits (section 6.2); (5) the n-gram embedding rows and the token embedding leave the critical path.
- Biggest risks: IQ-format decode speed (section 3.3), the two-stage head's miss rate (6.1), the stage floor
  (1.0 us is measured only for plain mat-vecs). Each has a micro-experiment with a decision rule.

Design rules inherited from the fixed decisions: Vulkan/RADV, one queue (graphics+compute family 0), BDA pointers in
push constants and no descriptor sets, one pipeline layout, arenas <= 2 GiB, a token step recorded once and
replayed as a chain of submits of at most about 0.9 ms of GPU time each (experiment S0, section 8.3: a submit whose GPU
window exceeds about 1.1 ms pays a one-off step of +0.23 ms; several command buffers inside one submit are free [M gap 2]), wave32 forced for decode
kernels, routing and sampling on the GPU, one host round trip per token, every kernel has a CPU reference and a
parity test.

## 1. Conventions and the cost model

### 1.1 Vocabulary

- **Dispatch**: one `vkCmdDispatch`. **Stage**: a set of dispatches with no barrier between them (they may
  overlap; their read and write sets must be disjoint). A barrier (`vkCmdPipelineBarrier2`, src COMPUTE/SHADER_WRITE
  -> dst COMPUTE/SHADER_READ|WRITE, the narrow form: 0.68 us vs 0.79 us for the ALL_COMMANDS form [M gap 1]) separates
  stages. **Dependent stage count** = number of stages = number of barriers + 1.
- The engine builds a `StepPlan` (list of stages, each a list of dispatches with push-constant payloads, buffer
  read/write sets named from the tap table of section 8.4). A `stage validator` test checks: no buffer is written by
  two dispatches of one stage, none is written by one and read by another in the same stage, every read has a
  producer in an earlier stage. This catches the main way this design can go wrong silently.
- One command buffer per layer (and per head / start / PLE group), all submitted in ONE `vkQueueSubmit2` (0.2 us per
  boundary [M gap 2]). Parity mode records one command buffer per stage instead.

### 1.2 Kernel ABI

- One pipeline layout: push constants 128 bytes = `u64 p[8]` (buffer device addresses) + `u32 n[16]`. By convention
  `p[7]` is the step buffer (section 8.2) in every kernel; the other pointers are kernel specific. No descriptor
  sets (BDA saves 0.15 us per dependent dispatch vs descriptors [M gap 1]). Arenas are VkBuffers <= 2 GiB; a tensor
  never straddles two arenas; in-tensor offsets are u32 (so address arithmetic stays 32 bit).
- Device features required: `bufferDeviceAddress`, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`,
  `storageBuffer16BitAccess`, `shaderIntegerDotProduct`, `subgroupSizeControl` + `computeFullSubgroups`, `vulkanMemoryModel`
  (coherent loads for the look-ahead flag). All were used by Citron or AMD-Engine on this card [S].
- Pipelines: GLSL 4.60, `GL_EXT_buffer_reference`, `GL_EXT_integer_dot_product` (mixed signed/unsigned forms),
  `GL_EXT_shader_8bit_storage`/`16bit_storage`, subgroup arithmetic/shuffle/clustered/ballot, `requiredSubgroupSize=32`
  with local sizes that are multiples of 32. Workgroup shapes are specialisation constants (tuned per matrix shape,
  see the sweeps in [M bw 4]: lanes per row is the one parameter that matters).
- Loops are bounded by constants or by push-constant sizes with a hard cap; spin-waits (look-ahead, 8.3) have a
  poll cap and set an error word, because a hung shader resets the driver and can take down the desktop on the same card (docs/DEV.md).
- RADV pitfalls to encode as lint or comments [S AMD-Engine source]: `packHalf2x16` truncates (use
  `packFloat2x16(f16vec2(v))` for round-to-nearest-even); the compiler may fold `float(float16_t(x))` back to `x`;
  a constant array indexed by a lane-varying value is a memory load per access (check ACO output); coop-matrix is
  16x16x16 f16/i8 only and forces wave64 (not used in decode).
- Weight loads should carry the `NonTemporal` memory operand (experiment M8); everything else default.

### 1.3 Cost model (used for every expected-time number in this file)

```
t(stage) = 1.0 us (barrier + wave drain + ramp)  +  e (prologue/epilogue extra, listed per kernel)
           + sum over its dispatches of  bytes / (791 GB/s x eff)
```
`eff` is 0.97 for Q8_0-like linear formats, about 0.85 for K-quants/IQ4_XS on large shapes, 0.65-0.70 for the IQ
codebook formats (section 3.3), and the stage's bytes are added because independent dispatches share the memory system.
Check against [M bw]: 12288x2048 Q8_0: model 34.8 us, measured 34.4; 4096x2048: 12.3 / 12.2; 260x8192 (HC down): 3.86 /
3.85; 512x2048 (one expert): 2.40 / 2.44; 8 experts in one dispatch (8.9 MB): 12.3 / 11.8; head 540 MB: 684 / 697-702.
It also reproduces Citron's in-situ big kernels within 10 % (qkv_gate 0.76 vs 0.773 ms; ssm_out 0.31 vs 0.321;
HC down 0.36 vs 0.389). It UNDER-estimates anything with a long serial chain inside a kernel (top-k, delta rule);
those rows carry an explicit extra and a risk flag. Dependent small *real* kernels cost 1.3-2.1 us in the spike
[M gap 3]; the model's 1.0 + e sits inside that range.

## 2. Byte and memory accounting [C from the tensor table of the model file]

Per decoded token (8 of 256 experts per layer, token_embd and the MTP block excluded): **2,411.8 MB**.

| group | MB/token | tensors (types) |
|---|---:|---|
| attn_qkv_gate (30 GDN layers) | 492.9 | Q5_K 294.1, IQ4_XS 80.2, Q6_K 61.9, Q4_K 56.6 |
| output.weight | 417.2 | Q6_K |
| HC down+inject and up (2 per layer x 40, Q8_0) | 359.3 | Q8_0 (90.5 + 89.1 per kind) |
| routed gate+up (8 experts x 40) | 267.5 | IQ3_S 194.6, IQ3_XXS 45.0, IQ2_S 10.8, IQ2_XXS 8.7, IQ2_XS 4.9, IQ1_M 3.7 |
| ssm_out (30) | 184.8 | Q5_K 86.5, Q6_K 48.2, Q8_0 26.7, Q4_K 18.9, IQ4_XS 4.5 |
| routed down | 165.0 | IQ4_XS 115.9, IQ3_S 43.3, IQ3_XXS 3.2, IQ2_S 2.7 |
| shared experts (gate, up, down; 3 x 44.6) | 133.7 | Q8_0 |
| attn_q (10 QSA layers) | 108.1 | Q5_K 57.7, Q4_K 18.9, IQ4_XS 17.8, Q6_K 13.8 |
| router ffn_gate_inp (40) | 83.9 | F32 |
| attn_output (10) | 65.9 | Q8_0 26.7, Q6_K 13.8, Q5_K 11.5, Q4_K 9.4, IQ4_XS 4.5 |
| attn_k + attn_v (10 each) | 41.9 | BF16 |
| ple_key + ple_value (block 1) | 41.9 | BF16 |
| indexer q_proj + k_proj (10) | 26.2 | BF16 |
| ssm_beta_alpha (30) | 7.9 | BF16 |
| output hc down/up | 8.4 | BF16 |
| norms, conv1d, dt, A | about 7 | F32 |
| **total** | **2,411.8** | |

Not per token: GDN state (2 MiB x 30, read and written every token: **125.8 MB of traffic**, not in the table),
KV gather, pooled index keys (long context only).

GPU-resident weights: **14.73 GiB** (all 40 blocks, head, PLE projections, hc head; token_embd 0.95 GiB and the MTP
block 0.45 GiB excluded; routers in 16 bits would save 40 MiB). The repack of section 3 keeps every byte count.

VRAM budget (card 19.98 GiB), 128K context:

| item | GiB | note |
|---|---:|---|
| weights | 14.73 | |
| KV cache, 10 QSA layers, Q8 blocks | 1.33 | fp16 would be 2.50; fp16 only for contexts <= 64K |
| pooled index keys fp16 (32K blocks x 128 x 2 B x 10) | 0.08 | raw keys are not stored (4-entry ring per layer) |
| GDN state + conv state + n-gram conv state | 0.07 | 60 MiB + 2.9 MB + 0.3 MB |
| workspace, step slots, taps, head buffers | 0.06 | everything below 1 MB per layer lives in L2 |
| **decode core** | **16.27** | |
| drafter DFlash2 Q8_0 (or MTP block 0.45) | 0.51 | + 10 MB KV (window 2048) |
| prefill scratch reserve | 0.6 | AMD-Engine uses 419 MiB at 2048-token chunks |
| token embedding on the GPU (optional, 8.3) | 0.95 | host otherwise |
| **everything** | 17.4 (18.3 with GPU embedding) | headroom 2.6 (1.6) GiB before load-time staging (0.25) |

The loader uploads tensor by tensor through a staging buffer <= 256 MiB. Citron's "fill a host copy of each arena,
then copy" peaks at 19.6 GiB at load [M Citron source] and is not acceptable. Arenas: weights split in 8 arenas of
<= 2 GiB by layer groups (experts of a layer stay in one arena), KV one arena per 3-4 layers, one small arena for
state and workspace, one host-visible step arena (BAR memory is the whole VRAM here [S rdna3-hw (f)]).

## 3. GPU weight layouts

### 3.1 The rule: lane-tile layout (LTL), byte-for-byte the same bits as the GGUF block

Do not change a single weight bit and do not add bytes. Re-order them so that one wave32 reads fully coalesced
128-512 B per load instruction (Citron does this and reaches 525-757 GB/s [M Citron source]; the unaligned
GGUF block layout itself costs nothing for Q8_0 [M bw 4], the gain is for the multi-plane quant types).

- Number the 32-weight sub-blocks of a matrix in row-major order, `idx = row * (K/32) + kb`. A **tile** is 32
  consecutive sub-blocks = 1024 weights = 4 super-blocks (Q8_0: 32 blocks). Tile `t = idx / 32`, lane `l = idx % 32`.
  Rows may share a tile (K = 512: 2 rows per tile; K = 256: 4 rows) or a row spans tiles (K = 2048: 2 tiles).
  Every matrix in the file has rows*K/32 divisible by 32.
- A tile stores, one after the other, **lane planes** (an array of 32 per-lane words, wave-coalesced) and then
  a short **meta** block (per-super-block scales/d/min shared by 8 lanes). Plane width is a repacker parameter
  `W in {4, 8, 16}` bytes per lane (4: 32 consecutive u32 = 128 B per wave instruction, 16: 512 B and a `b128`
  load; Citron uses 4). Default 4; experiment M2 decides whether 16 helps the nibble types.
- Expert tensors: expert `e` starts at `e * expert_stride` (tile-aligned); gate/up/down of one expert are separate
  tensors exactly as in GGUF (`[512][2048]`, `[512][2048]`, `[2048][512]`).
- Wave mapping of a mat-vec: lane `l` of a wave owns sub-block `l` of the current tile and the matching activation
  block; the 32 partial sums (one float each) are reduced with `subgroupAdd` (K=2048: 2 tiles per row, lane sums
  both before the reduction; K=512: 16 lanes per row, reduction in 16-lane halves).
- Repack = pure permutation. Test `quant.ltl_roundtrip`: `unrepack(repack(x)) == x` bit-exact for every tensor of
  every type in the real file (all 911 tensors), run in the `model` label. Test `kernels.dequant_dump`: a GPU kernel
  decodes sub-blocks to f32, compared against the CPU decoder in `src/quant` with max abs difference 0 for the
  integer-grid types (value x scale is computed in the same operation order) and <= 1 ulp for the K-quants. The CPU
  decoder is itself checked against llama.cpp's `dequantize_row_*` through the oracle in `tools/` (this
  needs the oracle; if it is missing, compare with `ggml-quants.c` through a small C harness).

### 3.2 Per type: what is in a tile

`B` = sub-block (32 weights). "Lane payload" is per sub-block and in the planes; "meta" is per tile (4 super-blocks).

| type | GGUF bytes / 256 w | tile bytes | lane payload (planes) | meta per tile | decode on the GPU |
|---|---:|---:|---|---|---|
| Q8_0 | 34 per 32 | 1088 | 32 int8 = 8 words (2 x b128) | 32 fp16 scales (16 words) | int8 straight into `dotPacked4x8` |
| Q4_K | 144 | 576 | 16 B nibbles (4 words) | 4 x (12 B scales/mins + d, dmin) = 64 B | nibble mask/shift, unsigned x signed dot; min term uses the activation block sum |
| Q5_K | 176 | 704 | 16 B nibbles + 4 B high bits (1 word) | 64 B | as Q4_K, high bit shifted into bit 4 |
| Q6_K | 210 | 840 | 16 B low nibbles (4 words) + 8 B 2-bit highs (2 words) | 4 x (16 int8 scales + d) = 72 B | (lo or hi<<4) - 32 via `(v ^ 0x80808080) - ...` byte trick; scale per 16 weights, so the activation block keeps two sums |
| IQ4_XS | 136 | 544 | 16 B nibbles (4 words) | 4 x (d, scales_h, scales_l) = 32 B | 16-entry int8 codebook (below) |
| IQ3_S | 110 | 440 | 8 B grid low bytes + 4 B signs (3 words) | 4 x (d) 8 B + 32 B qh + 16 B scales = 56 B (14 words) | grid index = low byte or (qh bit << 8); 512 x u32 table (4 magnitudes each) |
| IQ3_XXS | 98 | 392 | 8 B grid indices + 4 B (4 x 7-bit signs + 4-bit scale) (3 words) | 4 x d = 8 B | 256 x u32 table; signs from 7-bit index via parity |
| IQ2_S | 82 | 328 | 4 B grid low + 4 B signs + 1 B qh + 1 B scales (about 3 words) | 4 x d = 8 B | 1024 x u64 table |
| IQ2_XS | 74 | 296 | 8 B (4 x u16: 9-bit grid index + 7-bit sign index) + 1 B scales | 8 B | 512 x u64 table; sign parity |
| IQ2_XXS | 66 | 264 | 8 B (4 grid bytes + 4 B signs/scale) | 8 B | 256 x u64 table; sign parity |
| IQ1_M | 56 | 224 | NOT repacked (GGUF layout, 16-bit aligned reads) | | 2048 x u64 grid; one layer only (3.7 MB/token) |
| BF16, F32 | 2 / 4 per weight | rows contiguous | 16 B per lane = 8 BF16 per load | | `bf16 -> f32` by shift; activations f32 |

(bytes per tile check: 4 x the GGUF super-block, e.g. IQ3_S 4 x 110 = 440.)

### 3.3 Lookup tables, signs, and the IQ decode problem

Measured fact [M llama.cpp tbo table, Citron source]: the codebook formats are lookup/ALU-bound in every engine:
llama.cpp serialised IQ4_XS 496, IQ3_S about 405, IQ2_S 338, IQ2_XXS 310, IQ1_M 234 GB/s; Citron in situ expert gate/up
525, down 461. A linear 4-bit format unpacks for free (741 vs 742 GB/s [M bw 5]). llama.cpp decodes IQ3_S in float
(8 fma + 8 selects per 8 weights); Citron/AMD use int8 activations and `dotPacked4x8`.

Decisions:

| table | size | lives in | notes |
|---|---:|---|---|
| iq3s_grid | 512 x u32 = 2 KB | global (default), LDS copy is experiment M1 | magnitudes are the 8 odd values 1..15 [C, checked in ggml-common.h] |
| iq3xxs_grid | 256 x u32 = 1 KB | global / LDS (M1) | values 4,12,...,52,62: not linear |
| iq2xxs_grid, iq2xs_grid, iq2s_grid | 2 KB, 4 KB, 8 KB | global | |
| iq1s_grid (IQ1_M) | 16 KB | global | single layer, speed irrelevant |
| kvalues_iq4nl | 16 x int8 | **registers**: 4 x u32 constants, nibble -> byte by shift/mask (Citron `iq4_levels`); AMD found an LDS copy of 32 loads +1-1.9 % | M1 compares |
| ksigns_iq2xs | none | **not stored**: the 8th sign bit is the parity of the 7 stored bits, rebuilt with 3 xor-shifts | |

All tables are generated from `ggml-common.h` into one blob at build time (Citron: 33,792 bytes), with the source
and licence in the file header and a line in NOTICE.md. Signs: IQ3_S/IQ3_XXS apply 4 sign bits to 4 packed int8
magnitudes with `s = ((bits & 15) * 0x00204081) & 0x01010101; v = (v ^ (s * 255)) + s` (3 ALU ops per 4 weights);
IQ2 types rebuild parity first. K-quants and IQ4_XS have no signs.

Because decode, not bytes, limits the IQ formats, M1 includes two controls: (i) an arithmetic-only upper bound (same
bytes, no lookups, wrong numbers) to see how much is lookup cost; (ii) **a lossless linear expansion of IQ3_S**:
the 16 values `+-{1,3,...,15}` are exactly `2q - 15` for a 4-bit q, so IQ3_S can be stored as nibbles (4 bpw + scale
= 134 B per super-block, +22 %) and read at nibble speed (741 GB/s [M bw 5]). Break-even against native IQ3_S: native
must stay below 608 GB/s (3.44 bpw x 741 / 4.19). Costs +1.3 GiB VRAM for the gate/up tensors of the 27 IQ3_S layers, so it is a measurement,
not a plan. Rule: native if M1 shows >= 600 GB/s for the 8-expert gate/up dispatch; otherwise expand only the gate/up
tensors of IQ3_S layers (27 layers) if VRAM allows.

### 3.4 Special tensors

- **HC (hyper-connection)**: `hc_*_down_inject` Q8_0 `[8192 K][260 rows]` (rows 0-255 = down, 256-259 = inject, merged
  in the GGUF), `hc_*_up` Q8_0 `[256 K][8192 rows]` (row = stream*2048 + column), `hc_*_norm` F32 `[8192]` already
  `(1 + gamma)`, order `stream*2048 + i`. LTL as above. `output_hc_down/up` BF16 (same shapes), `output_hc_norm` F32.
- **Router** `ffn_gate_inp` F32 `[256][2048]` -> BF16 if exact (6.2), row-major (no LTL: float kernel). Shared gate
  `ffn_gate_inp_shexp` F32 `[2048]` stays F32 (one row, 8 KB).
- **BF16 small projections** (attn_k, attn_v, indexer q/k, ssm_beta_alpha, ple_key/value): row-major BF16, f32
  activations, 16 B per lane loads, one wave per row (K=2048 is 4 KB per row: 8 BF16 per lane per load, 8 loads
  in flight, `subgroupAdd` at the end). These were 26 us per dispatch in Citron because each was a dependent
  dispatch; here they are independent kernels inside a stage (7.1).
- **Output head** `output.weight` Q6_K `[248320][2048]`: stored as two arrays, "pre" (2-bit highs + scales + d, 39 %
  of the bytes) and "low" (4-bit nibbles, 61 %); both in LTL (6.1). Same total bytes.
- **Token embedding** `token_embd` BF16 1.02 GB: host mmap (one 4 KB row per token), optionally on the GPU (8.3).
- **N-gram table** `per_layer_token_embd` Q8_0 `[160,003,584][128]`, 136 B per row: never on the GPU; 16 rows per
  token are gathered by the host (8.1).
- **MTP block** (blk.40, Q4_K): not loaded for plain decode.
- **Conv/state tensors**: `ssm_conv1d` F32 `[4][8192]` repacked to `[tap][channel]` (coalesced), `ssm_a` (already
  `-exp(A_log)`), `ssm_dt.bias`, `ssm_norm [128]` (used as is, not 1+w) F32.

### 3.5 Where the weights of the IQ/K-quant types are decoded (shape of the inner loop)

Per lane per tile, in this order, all loads issued before the first use (AMD: "loads before first wait" was its
biggest dense win [S AMD-Engine source]): plane loads (2-3 instructions) + 1-3 meta loads, grid lookups, sign
fix-ups, 8 `dotPacked4x8` (activation block in 2 x b128 from LDS or L1), one float multiply by
`d * scale * act_scale` per sub-block, `+=` into a float accumulator. Two tiles per row (K=2048) are unrolled so
4-6 loads are in flight per lane. Per-type verdict on fusing gate+up+SwiGLU in one kernel differs (AMD: lost for
IQ4_XS 647-673 vs 577 us, won for IQ3_S); this design fuses gate and up (same input, same row index) in one
workgroup for all types because it is what makes the activation-quantisation epilogue possible (4.2), and M1
re-checks IQ4_XS.

## 4. Activation formats

| name | layout | used by | why |
|---|---|---|---|
| **R** (residual) | f32 `[4 streams][2048]` = 32 KB, updated in place | HC read/write, PLE, head | the residual must be exact; 32 KB lives in L2 |
| **P** (RMS partials) | f32 `[4][n_wg]` per producer | HC prologues | deterministic (no float atomics) sum of squares of R per stream, finished by the consumer |
| **x** | f32 `[2048]` | BF16/F32-weight kernels (router, beta/alpha, k, v, indexer, ple), HC output | float dot, no quantisation error where the reference also uses floats |
| **act32** | per 32 values: `int8 q[32]` (32 B, 16 B aligned) + `f32 d` + `i32 s0, s1` (sums of the two 16-value halves); stored as three arrays: q `[N]`, d `[N/32]`, s `[N/16]` | every quantised-weight mat-vec (Q8_0, K-quants, IQ) | `d = maxabs(v)/127`, `q = rne(v/d)`; the sums give the min term of Q4_K/Q5_K (per 32) and the per-16 scale term of Q6_K; one lane loads its own 32 B (2 x b128) + 12 B meta |

Which kernels quantise their own output (so no separate pack dispatch): `hc_up` (x for the block), the SwiGLU
epilogue of `moe_gu` and `shared_gu` (32 hidden rows per workgroup = one act32 block, scale by `subgroupClusteredMax`,
int8 pack by shuffle-xor, as Citron's `qwen4_ffn_gate` [S]), `attn_merge` (attention output) and the prologue of
`gdn_out` (gated-normed delta output). The prologue of `hc_down` quantises its own input (the normalised residual).
Reasons: int8 x int8 `dotPacked4x8` is the only path that reaches 90-97 % of the roofline on big shapes [M bw]; f32
activations make IQ decode ALU-bound (llama.cpp); scales and sums come for free in the quantising kernel.

"Scale applied later because the next operation is linear" occurs in four places: the HC RMS scale `rinv_s` is
applied to the dot product of the stream slice (`lo = sum_s rinv_s * (W[:, s-slice] . (gamma * R_s))`, only needed
if M3 shows the prologue is too slow), the gated RMS norm of the GDN output (per-head scalar `r_h` multiplies the
head's input to `ssm_out`; it is applied during the act32 quantisation in the prologue, not in a separate pass), the
softmax denominator of attention partials (applied in the merge), and the int8 activation scale `d` (applied once per
sub-block after the integer dot).

## 5. The stage plan of one token

Times are expected microseconds from the model of 1.3 for variant (b); `Bytes` = weight bytes read by the
dispatch. "WG" = workgroup. Layer-kind abbreviations: G = Gated DeltaNet layer (30), Q = QSA full-attention layer
(10, layers 3, 7, ..., 39).

### 5.1 Common: hyper-connection read (twice per layer)

| # | kernel | inputs -> outputs | bytes | geometry | us |
|---|---|---|---:|---|---:|
| H1 | `hc_down` | R, P (partials of the previous writer), gamma `hc_norm` -> `lo_raw[260]` (rows 0-255: down dot, 256-259: inject dot, both unscaled), `rinv[4]` (WG 0) | 2.26 MB Q8_0 | 65 WG x 128 thr = 4 waves, one wave per row, 32 lanes x 8 blocks per row; **prologue**: sum P -> `rinv_s`, read R (32 KB from L2), `xn = R * rinv_s * gamma` quantised to act32 in LDS (10 KB) | 4.4 |
| H2 | `hc_up` | `lo_raw`, R, `rinv`, gamma -> x f32 `[2048]`, x act32, sumsq(x) partial | 2.23 MB Q8_0 | 64 WG x 512 thr: a WG owns 32 columns = 128 rows; 16 waves x (2 columns x 4 streams x 4 lanes per row, K=256 = 8 blocks); **prologue**: `lo = silu(lo_raw[0:256] / 4)` quantised (8 blocks, redundant per WG); **epilogue**: `G = dot`, `x_i = (1/4) sum_s sigmoid(G_s,i) * xn_s,i` (shuffle-xor over the 4 streams), act32 of 32 columns via `subgroupClusteredMax` | 4.2 |

Why 2 stages: `up` needs the complete `lo` (256 values, every down row). Why the prologue instead of a norm
dispatch: the previous writer leaves per-WG partial sums of squares `P` (4 floats per WG), so no dispatch is needed
to reduce them; the consumer reads 4 x n_wg floats (2 KB) in its prologue (0.3 us) and normalises on the fly
instead of paying a 1.3 us dependent kernel (2 x 80 of them in Citron: `norm_scalar` 81 + `qwen4_mix_q8` 80 dispatches).
`rinv` is written once by WG 0 of `hc_down` for `hc_up` to read.
Inject: `inj_s = 2 * sigmoid(lo_raw[256+s] / 4)`, applied by the writer (5.2 G5 / 5.5 F5).
The final mixer before the head is the same two kernels without inject rows (down: 256 rows, `output_hc_*` BF16
weights, float dot).

### 5.2 Gated DeltaNet layer (G): 10 dependent stages, 12 dispatches

| stage | kernel | inputs -> outputs | weight bytes (avg/layer) | geometry | us |
|---|---|---|---:|---|---:|
| G1 | `hc_down` (attn) | 5.1 | 2.26 MB | 5.1 | 4.4 |
| G2 | `hc_up` (attn) | 5.1 | 2.23 MB | 5.1 | 4.2 |
| G3 | `mv_qkvz` | xq (act32) -> `qkv_conv[8192]` f32 (rows 0-8191, **conv epilogue**), `z[4096]` f32 (rows 8192-12287), conv state updated | 16.4 MB (Q5_K mostly) | rows 12,288 x K 2048; wave per row, 2 tiles; WG 256 thr = 8 rows (384-1536 WG, ROWS_PER_WAVE 1/2/4 is a tuning constant); epilogue on the lane that holds the reduced row: `c = silu(w0*s0 + w1*s1 + w2*s2 + w3*raw)`, shifts the 3-entry state `[3][8192]` | 25.9 |
| G3 | `mv_ba` (independent, same stage) | x f32 -> `beta[32] = sigmoid(b)`, `g[32] = softplus(a + dt_bias) * ssm_a` | 0.26 MB BF16 | 64 rows, wave per row, 16 WG x 4 waves | hidden |
| G4 | `gdn_delta` | `qkv_conv`, beta, g, state S -> `o[32][128]` f32 (raw), per-WG sum of squares `Po[32][8]`, S updated | 4.2 MB state read + 4.2 MB write | 256 WG x 256 thr; 8 waves x 2 columns `j` of one head (16 columns per WG, 8 WGs per head); wave owns one column `j` of S (128 floats = 4 per lane, **S stored `[h][j][k]`, the same orientation as ggml**); **prologue per wave**: load raw q,k of head `h mod 16` (V head `h` reads K head `h mod 16`), L2-normalise (2 `subgroupAdd`), v_j, beta, `exp(g)` | 7.6 |
| G5 | `mv_ssm_out` + `hc_write` | `o`, `Po`, z, `ssm_norm` -> R updated in place, `P[4][n_wg]`; | 6.2 MB (Q5_K/Q6_K...) | rows 2048 x K 4096; WG 256 thr = 8 rows; 256 WG; **prologue**: finish per-head `r_h = rsqrt(sum(Po[h])/128 + 1e-6)`, `u = o * r_h * ssm_norm[j] * sigmoid(z)` -> act32 (4096 values, 33 KB of L2 reads per WG, 0.6 us); **epilogue**: `y_i` (reduced row) -> `R[s][i] += y_i * inj_s` for s = 0..3, per-WG `P` partials | 11.1 |
| G6 | `hc_down` (ffn) | | 2.26 | | 4.4 |
| G7 | `hc_up` (ffn) | | 2.23 | | 4.2 |
| G8+ | FFN stages F3-F5 | see 5.5 | | | |

GDN math notes: the delta rule per column j (ggml `ggml_compute_forward_gated_delta_net`, read in
`ggml/src/ggml-cpu/ops.cpp:11296-11490` of the local llama.cpp clone; the box's `qwen4exp.cpp` has the same md5): `S_j *= exp(g); kv = S_j . k; d = (v_j - kv) * beta; S_j += k * d;
o_j = (S_j . q) / sqrt(128)`; q, k already L2-normalised (eps 1e-6 = `f_norm_rms_eps`). No dependency between
columns, so `gdn_delta` needs no grid synchronisation. The gated RMS norm (`o_h * rsqrt(mean(o_h^2) + eps) * w * sigmoid(z)`,
sigmoid not silu) needs a sum over the 128 columns that live in 8 different WGs: done by the *consumer* from the 8
partials per head (partial-sums-in-the-next-prologue trick), so there is no separate norm stage.
State traffic: 2 MiB read + 2 MiB written per layer = 125.8 MB per token = 0.19 ms at 672 GB/s. If the 60 MiB of
state could stay in the 80 MB Infinity Cache between tokens it would be free, but 2.4 GB of weights stream through
the cache in between; experiment M8 tries non-temporal weight loads to protect it.

### 5.3 QSA layer (Q), context <= 2051 tokens: dense attention, 11 stages, 13 dispatches

For at most 2048 + 3 tokens QSA is bit-identical to dense attention (llama.cpp PR 27742 [S docs/MODEL.md]), so the
indexer scoring, selection and `idx_q` projection are skipped; `idx_k` is still computed because the pooled keys must
exist when the context grows.

| stage | kernel | inputs -> outputs | bytes | geometry | us |
|---|---|---|---:|---|---:|
| Q1,Q2 | `hc_down`, `hc_up` (attn) | 5.1 | 4.5 MB | | 8.6 |
| Q3 | `mv_q` | xq -> `q_raw[8192]` f32 (per head: 256 q then 256 gate, raw) | 10.8 MB (Q5_K mostly) | rows 8192 x K 2048, like `mv_qkvz`, no epilogue | 22 |
| Q3 | `mv_kvi` (independent) | x f32 -> `k_raw[512]`, `v_raw[512]`, `ik_raw[128]` f32 | 4.7 MB BF16 | 1152 rows concatenated, wave per row, 288 WG x 4 waves | hidden |
| Q4 | `attn_part` | `q_raw`, `k_raw`, `v_raw`, `ik_raw`, KV cache -> partials `(m, l, o[256])` f32 for 16 heads x 33 chunks; K/V cache written | 0-2.2 MB of KV (Q8) | 2 kv-heads x 33 chunks of 64 tokens = 66 WG x 256 thr; unused chunks exit at once; **prologue**: q heads of the group (8): RMSNorm 256 (eps 1e-6, gamma `attn_q_norm`) + RoPE on dims 0..63 (NEOX pairing i, i+32, theta 1e7; the three M-RoPE axes carry the same position for text, so the frequency table is the plain 64-dim one: confirm against `rope.dimension_sections` in MODEL.md); current k: RMSNorm + RoPE; chunk 0 appends K,V to the cache; **attention**: scores `q.k / 16`, online softmax per head | 3 |
| Q5 | `attn_merge` | partials, gate (from `q_raw`) -> act32 of `o * sigmoid(gate)` (4096) | | 16 WG (head) x 256 thr: merge 33 partials (`m`, `l`, `o`), multiply by `sigmoid(gate)`, quantise | 1.3 |
| Q6 | `mv_attn_out` + `hc_write` | -> R, P | 6.6 MB | like G5 without the gated-norm prologue | 11.7 |
| Q7,Q8 | `hc_down`, `hc_up` (ffn) | | | | 8.6 |
| Q9+ | FFN stages | 5.5 | | | |

Pooled keys: every 4th token (`pos % 4 == 3`) completes a block; the keys of that block are `RMSNorm_128(mean of 4 raw
ik) * gamma` then RoPE at the block start position, stored fp16. The raw `ik` of the last 4 tokens are a 4-entry ring
per layer (f32), not a full raw-key cache. In dense mode this runs in the prologue of `attn_part` (WG 0).
Attention is `softmax(q.k/sqrt(256)) v`, GQA 16:2, then `* sigmoid(gate)`.

### 5.4 QSA layer (Q), context > 2051: sparse attention, 13 stages, 15 dispatches

Q3 also runs `idx_q` (512 rows BF16, 2.1 MB) and adds two stages between Q3 and Q4:

| stage | kernel | what | bytes | geometry | us |
|---|---|---|---:|---|---:|
| Q3b | `idx_score` | `q_idx` (4 heads x 128): RMSNorm (`indexer.q_norm`) + RoPE; if `pos % 4 == 3` WG 0 pools and stores the new block key (this token's own block counts as complete); `score[b] = sum_h relu(q_h . kbar_b) / sqrt(128)` for every complete block `b` | pooled keys fp16: 256 B x n_blocks (2.4 MB at 37K, 8.4 MB at 128K) | fixed grid for the configured window, 128 blocks per WG, early exit past `n_blocks`; 4 heads x 128 dims per block, wave per 8 blocks | 4-10 |
| Q3c | `idx_select` | top 512 blocks of `score` (ties: lower index), expand to 2048 token slots + the tokens of the incomplete last block (<= 3) -> `sel[2051]` | 128 KB scores (L2) | 1 WG x 1024 thr, radix select with 8-bit digits (4 passes over <= 32768 floats in LDS-resident histograms), bounded loops; may instead run as the prologue of every `attn_part` WG (M5) | 6 [A] |
| Q4 | `attn_part` | as 5.3 but chunks come from `sel` (block = 4 contiguous tokens = 2 KB of K and of V) | 2.2 MB KV | 66 WG | 4 |

The two extra stages cost about 12 us per layer (0.12 ms per token at long context). The block-gather requires the KV
cache and the pooled keys to be ordered by block (4 tokens contiguous), see 8.1.

### 5.5 FFN block (every layer): 5 stages including its two HC kernels

| stage | kernel | inputs -> outputs | bytes (avg/layer) | geometry | us |
|---|---|---|---:|---|---:|
| F1,F2 | `hc_down`, `hc_up` (ffn) | 5.1 -> x f32, x act32 | 4.5 MB | | 8.6 |
| F3 | `router` | x f32 -> `logits[256]` f32, `sg_raw` (the shared gate scalar) | 1.05 MB BF16 (2.1 MB F32 if not exactly representable) + 8 KB | 257 rows, wave per row, K 2048 f32 accumulate; 65 WG x 4 waves | 3.5 |
| F3 | `shared_gu` (independent, same stage) | x act32 -> `sh_hid` act32 `[16 blocks]` | 2.2 MB Q8_0 | 1024 rows (gate row r and up row r in one wave, SwiGLU `silu(g)*u`), 16 WG x 512 thr; 32 hidden rows per WG = one act32 block | hidden |
| F4 | `moe_gu` | logits, x act32 -> `hid` act32 `[8][512]`, `ids[8]`, `w[8]` | 6.7 MB (8 x gate + 8 x up) | grid `(16 hidden-row groups, 8 slots)` = 128 WG x 512 thr (16 waves x 2 hidden rows, gate and up row of each in the same wave); **prologue**: redundant top-8 (lane `l` holds logits `8l..8l+7`; 8 rounds of `subgroupClusteredMax` with lowest-index tie break; slot `s` keeps the s-th; weights `w_s = exp(l_s - l_max) / sum_top8` -- softmax over all 256 then renormalised over the top 8 is the same number, no full softmax is needed and `expert_weights_scale` is 0 = unused in this file [S llama-graph.cpp:2580]); WG with `x == 0 && y == 0` publishes ids/weights for F5 | 14.5 |
| F5 | `moe_down` + `hc_write` | `hid`, `sh_hid`, ids, w, `sg_raw`, R -> R, P | 5.2 MB (8 x down + shared down) | rows 2048 x K 512: 16 lanes per row (one sub-block per lane, K 512 = 16 sub-blocks); 128 thr = 8 rows; 256 WG; each lane walks all 8 experts in router order accumulating `w_s * d * scale * int_dot` in one register, then the shared expert times `sigmoid(sg_raw)`, then ONE 16-lane reduction; epilogue = `hc_write` (`R[s][i] += y_i * inj_s`, P partials) | 11.2 |

Fusion tricks of the FFN, by name: (1) redundant per-WG top-8 selection (no inter-WG dependency, no atomics; the
selection hides in the gate dispatch, Citron `qwen4_gate_select.glsl` [S]); (2) activation quantisation inside the
gate/up workgroup because it owns exactly 32 hidden rows; (3) the running sum over 8 experts in registers with one final
reduction (Citron `qwen4_ffn_down` [S]); (4) the shared expert rides in the router stage (it does not need the router) and in
the down dispatch; (5) the HC write is the epilogue of the down kernel. Failed alternatives to not retry: one expert
at a time (116 vs 143 tok/s), fused gate+up+down per expert (2.8 ms vs 0.86), grouped/serial-grid schedules, extra
barriers (0.9 us each) [S Citron docs/BENCHMARKS.md section 5]; moe_route by rank, `MVR_DEDUP` [S AMD].

Total FFN stage times per layer: 3.5 (router, shared gate/up hidden) + 14.5 + 11.2 = 29.2 us + HC 8.6.

### 5.6 Start, PLE, head

| where | kernel | what | us |
|---|---|---|---:|
| S0 (1 stage) | `step_begin` | token embedding row (BF16, from the step buffer or the GPU table) -> `R[4][2048]` f32 and `P0`; clears flags | 2 |
| layer-0 stage G3 (independent, no barrier) | `ple_key`, `ple_value` | from the 16 gathered n-gram rows (Q8_0, dequantised in the prologue to 2048 f32 in LDS): `key[8192]` = 33.5 MB BF16, `value[2048]` = 8.4 MB; epilogue partial sums `sum key^2` per stream, `sum value^2` | 63 (bytes) |
| before block 1 (1 stage) | `ple_mix` | prologue (redundant per WG): `s_s = sum_i keyn[s,i] * qn[s,i] / sqrt(2048)` with `keyn = key * rinv_key * w_key`, `qn = RMSNorm(R_s) * w_query`; `gate_s = sigmoid(sign(s_s) * sqrt(max(abs(s_s), 1e-6)))`; `gv[s,i] = gate_s * value_i`; `conv_in = RMSNorm_s(gv) * w_conv` (`rms_s = gate_s * rms(value)`, from partials); dilated causal conv (kernel 4, dilation 3, history of 9 columns `[9][8192]` f32 ring) + silu; `R += gv + conv`; writes P | 3 |
| after block 39 | final `hc_down`, `hc_up` (no inject) | `x_final` f32 + act32 + sumsq partial | 8.6 |
| head | `head_pre`, `head_rescore`, `head_final`, `head_full`, `head_final2` | 6.1 (5 stages) | about 240 total |

`ple_key/ple_value` depend only on the host data (rows), so they run beside layer 0's stages and cost bytes only
(42 MB = 0.06 ms).

### 5.7 Counts

- G layer: 10 stages, 12 dispatches (hc_down, hc_up, mv_qkvz, mv_ba, gdn_delta, mv_ssm_out, hc_down, hc_up, router,
  shared_gu, moe_gu, moe_down). Q layer: 11 stages, 13 dispatches (dense), 13 stages, 15 dispatches (sparse).
- Token: 30 x 10 + 10 x 11 + 9 (start 1, PLE 1, final HC 2, head 5) = **419 stages**; dispatches 30 x 12 + 10 x 13 + 11
  (start 1, PLE 3, final HC 2, head 5) = **501** (long context: 439 stages / 521 dispatches). Citron: 748 dispatches, about 700 stages. Strata: about 1,045 kernels (26 per layer).
- Stage time floor 419 x 1.0 us = 0.42 ms; prologue/epilogue extras about 0.2 ms; both are inside the table of 7.

## 6. Byte-reduction levers that keep results equivalent

### 6.1 Two-stage output head (saves 0.30 ms, replaces 417 MB of reads by 164 + 7 MB)

Full head: 248,320 x 2,048 Q6_K = 417.2 MB, 0.55 ms at Citron's 757 GB/s [M]. Greedy decode and top-k sampling need only the best
1 or 20 logits.

**Preselector.** A Q6_K weight is `d * sc_g * (q - 32)` with `q = lo4 | (hi2 << 4)`. At load, split every row's Q6_K
into two LTL arrays: **pre** = the 2-bit highs (64 B per super-block) + the 16 int8 scales + d (18 B) = 82 of 210 bytes
(39 %), and **low** = the 4-bit lows (128 B, 61 %). Total bytes unchanged. The approximate weight is
`w~ = d * sc_g * (16 * hi2 + c)` with the centring constant `c = -24.5` (bucket mid-point), so
`s~_v = sum_g d*sc_g * (16 * dot(hi2, x) + c * sumx_g)`: one unsigned x signed `dotPacked4x8` per 4 weights, plus
the per-16 activation sums that act32 already carries. A 3-bit variant (hi2 + the top bit of the low nibble, planes
of 3 + 3 bits, 114 of 210 bytes = 54 %) is built by the same repacker (`pre_bits = 3`); error halves (rms of the
dropped bits 2.3 units instead of 4.6 of 64 levels). `pre_bits` is chosen by experiment M9.

**Stages (5):**
1. `head_pre`: 243 WG x 256 thr, 1,024 rows per WG. Prologue: sum `||x||^2` partials. Each wave scores its rows
   (K = 2048 = 2 tiles, wave per row) from the `pre` array only, keeps a running per-wave top-16, merges 8 wave lists
   in LDS, writes `cand[wg][16] = (token id, s~)` (3,888 candidates in total, a plain array, no atomics, no histogram) and
   `tau[wg]` = the 16th best `s~` of the WG. Expected 1.0 + 163 MB / 760 GB/s = 215 us.
2. `head_rescore`: one wave per candidate, 486 WG x 8 waves: reads the row's `pre` and `low` parts (1,680 B, LTL tile
   gather) and computes the exact Q6_K x act32 dot as the full kernel would; per-WG top-k (k = 1 greedy, 20 sampling,
   from the step buffer) written to `res[wg][k]`. 3,888 x 1,680 B = 6.5 MB, about 12 us.
3. `head_final` (1 WG): merge the 486 lists, compute `tau_max = max_wg tau[wg]`, **guard**, apply sampling
   (temperature, top-k = 20, top-p, penalties from a count table, a host-provided random word), write the token id and
   the top-k logits to the host-visible result slot. Guard: `L*_k >= tau_max + kappa * ||x||_2` where `L*_k` is the k-th best exact
   logit of the candidates and `kappa` is calibrated (below). If it fails, write `fallback = 1`.
4. `head_full`: `vkCmdDispatchIndirect` whose group count is 0 normally and the full-head grid when `fallback`
   is set (indirect args written by the previous stage cost +0.27 us [M gap 1]); the full kernel is the plain
   Q6_K mat-vec over `pre` + `low` (0.55 ms).
5. `head_final2`: indirect dispatch (0 groups normally) that repeats `head_final` over the full-head results.
   Stages 4 and 5 cost about 1 us each even when empty, so the common path pays 2 us for the fallback option.

**Why `kappa` and not a proof.** For a non-candidate row `v`, `exact_v <= s~_v + |e_v|` with `e_v = x . (w_v - w~_v)`
and `|e_v| <= ||x|| * rho_v` (Cauchy-Schwarz, `rho_v = ||w_v - w~_v||`, about 0.31 ||w_v|| for 2 bits). That rigorous
bound is about 15 logit units and useless (AMD-Engine measured the same for its certified variants: the bounds exceed
every gap, >= 94.9 % of the head still read [S AMD TODO E1]). The actual error behaves like `||x|| * rho_v / sqrt(2048)`
(a random direction), about 0.3-0.7 logits. So `kappa` is the *measured* maximum of `|e_v| / ||x||` over all rows
and calibration positions, times 1.5. This makes the guard empirical, not certified; the test below measures how
often it is wrong.

**Validation test `kernels.head_two_stage` (model + gpu label):** teacher-force 200,000 positions of mixed text (code,
prose, thinking, long-context) through the CPU reference or the GPU full path, record `x_final`; for every position
compute (a) the full exact head, (b) the two-stage result with the guard disabled and enabled. Required: guard
enabled, **0 token disagreements** with the full head (greedy) and identical top-20 sets/logits (sampling mode);
reported: miss rate with the guard off (true top-1 not among candidates), guard-trigger (fallback) rate, `kappa_obs`
(max over about 5e10 row errors), and the candidate-count / `tau` statistics. Pass: zero disagreements, fallback rate <= 5 %
for greedy. **Break-even**: fallback costs +0.55 ms, so the two-stage head wins while `p_fallback < 0.31 / 0.55 = 56 %`.
Knobs when the rate is too high: `pre_bits = 3`, 32 candidates per WG (7.8K candidates, +13 us), or the SVD sketch below.
Unsupported combinations use the full head: negative presence/frequency penalties (they can raise a logit above
`tau`), `top_p` without `top_k`, `top_k > 20`, or a request for full-vocabulary logprobs.

**Alternative preselector (M9b): low-rank sketch.** `W ~ U V` with rank r = 256 (randomised SVD at load, cached on
disk): scores = `U (V x)`, U int8 248320 x 256 = 63 MB + one extra stage for `V x` (1 MB). Reads 63 MB instead of
164 MB (-0.13 ms more), same guard with its own `kappa`; costs 63 MB VRAM and a one-time SVD. Chosen over bit planes only
if M9 shows equal or lower fallback rate at equal candidate count.

### 6.2 Routers in 16 bits (saves 42 MB = 0.054 ms, plus a faster router stage)

`ffn_gate_inp` is F32 `[256][2048]` per layer (84 MB total); the HF checkpoint is BF16, so the F32 values should be
BF16 values widened. **Check (load time, all 40 layers + MTP, test `quant.router_bf16_exact`):** for every
element `(bits & 0xFFFF) == 0` (then BF16 is exact); count violations. If zero violations: store BF16, the router
kernel widens with `bits << 16` and accumulates in f32; the GPU logits then equal the F32 path up to summation order
(test: max |logit difference| vs the F32 CPU dot <= 1e-5 relative, and identical top-8 sets on 1e6 recorded router inputs, with
a count of ties/near-ties at the 8th/9th boundary reported). If a layer has any violation, try fp16 round trip
`f32 -> f16 -> f32 == f32` for all elements of that layer, else keep that layer F32 (per-layer flag).
Never "round to bf16 anyway": it changes routing.

### 6.3 Indexer work skipped at short context (saves 0.03-0.12 ms)

<= 2051 tokens: no `idx_q` projection (21 MB per token), no scoring, no selection (5.3). Valid because QSA equals dense
there (bit-identical in BF16/F32; quantised weights give 2.8e-3 max logit change vs the reference at most [S docs/MODEL.md]).
Test: dense vs sparse path on the same 2,051-token context agree (top-1 100 %, KL < 1e-4).

### 6.4 KV and index-key precision (memory, not time)

KV Q8 blocks (per 32 values `int8` + f16 scale, `[tok][head][256]`, scales apart) cost 1.33 GiB at 128K instead of
2.5 GiB; Citron, AMD-Engine and Strata all run Q8/int8 KV. llama.cpp's default is f16 (and applies a Hadamard rotation
when the cache is quantised, `self_k_rot` in `qwen4exp.cpp`). Rule: the first version uses f16 KV up to 64K (matches the
reference); Q8 is enabled for longer windows after test `kernels.kv_q8_kl`: teacher-forced 16 prompts x 4,096 tokens,
mean KL(f16 || Q8) <= 3e-4 and top-1 agreement >= 99.5 %. Pooled index keys stay fp16 (they only rank blocks; test:
selected block sets overlap >= 99 % with f32 keys on 1,000 positions).

### 6.5 Considered and rejected

- GDN state in fp16/bf16 (-63 MB traffic, -0.08 ms): changes the recurrence numerics every token; not equivalent.
- Lossless KV compression: 3-9 % [S AMD TODO]. Not worth a kernel.
- Next-stage weight prefetch into L2/Infinity Cache: AMD measured +0.28 ms (worse), later +-0.1 % [S AMD-Engine source];
  kept only as experiment M7 for the latency-bound stages.
- Skipping `z` rows or shared-expert rows: all are needed.

### 6.6 Byte levers that are NOT result-equivalent (not in the plan; listed because 3.33 ms needs about 0.2 ms more)

Re-quantising the 359 MB of HC weights and the 134 MB of shared experts from Q8_0 to about 5-5.5 bpw would save up
to 0.19 ms (HC) + 0.07 ms (shared) at the roofline. They were Q8_0 in the GGUF already (a lossy copy of the BF16
original); Strata's `HC_Q8` flag says "answers can differ slightly" for a similar step [S Strata measurements]. Gate: mean KL <= 2e-4
and top-1 agreement >= 99.5 % on 100K tokens against the unmodified path; default off.

## 7. Time budget (per token)

Model: 1.3. Source column: M = measured shape, C = computed, A = assumption (experiment). All rows are per token (sums over layers). Short context
(<= 2051); the long-context delta is given under the table.

**(b) tuned target** (stages / bytes / assumed rate / time):

| stage group | stages | MB | assumed rate (GB/s) and extra | source | risk | ms |
|---|---:|---:|---|---|---|---:|
| HC read, 80 modules (down+inject, up) | 160 | 359.3 | 767 + 0.35 us/stage | M bw 260x8192 3.85 us, 8192x256 3.76 us; extra = prologue/epilogue A | M3 | 0.684 |
| GDN qkv_gate + beta_alpha + conv epilogue | 30 | 500.8 | 680 (0.86) + 0.3 | M Citron qkv 638 incl. fixed; llama q5_K 12288 rows 600 | M2 | 0.775 |
| GDN delta rule (state r+w) | 30 | 129.0 | 672 + 0.2 | C; serial chain inside kernel | M4 | 0.228 |
| GDN ssm_out + HC write | 30 | 184.8 | 672 + 0.9 | M Citron ssm_out 575 incl. fixed | M2/M3 | 0.329 |
| QSA attention (q/k/v/idx_k, merge, attn_out), dense | 40 | 243.0 | 672 + 0.5 | M bw 4096x2048 732 | low | 0.417 |
| router + shared gate/up | 40 | 131.4 | 696 + 0.2 | M bw 512x2048 8-in-one 756; BF16 router 6.2 | low | 0.223 |
| routed gate/up (8 experts) | 40 | 267.5 | IQ3_S 554 (0.70), IQ3_XXS 490, IQ2/IQ1 356 + 0.45 | M Citron 525 in situ | **M1** | 0.580 |
| routed down + shared down + HC write | 40 | 209.7 | IQ4_XS 490, IQ3_S 554, Q8_0 729 + 0.4 | M Citron down 461 | **M1** | 0.449 |
| PLE key/value (beside layer 0) + ple_mix | 1 | 42.0 | 690 + 2 us | M bw bf16 | low | 0.064 |
| head: final HC (2 stages) | 2 | 8.4 | 600 + 0.5 | M | low | 0.017 |
| head: two-stage (5 stages: pre 163 MB, rescore 6.9 MB, final, two empty fallback slots) | 5 | 169.9 | 760 | M head 757-776 | **M9** | 0.236 |
| step start, host gap (look-ahead) | 1 | 0 | 12 us | A (8.3) | M10 | 0.012 |
| **total (b)** | **419** | **2,246** | | | | **4.01** (249 tok/s) |

(The MB column counts every byte read except about 7 MB of norms and conv taps: 2,122 MB of weights (2,412 - 417 head +
170 two-stage head - 42 router) + 129 MB of GDN state - small group differences.) Long context (37K): +20 stages and +45 MB (idx_q, pooled keys, KV gather): **+0.10 ms = 4.11 ms**.

**(a) first correct version**: same stage plan, plain geometry, no tuning: stage floor 1.5 us + extras x1.5; rates Q8_0 700,
K-quants 600, state 560, IQ3_S 450, IQ4_XS 450, IQ2/IQ1 300; router stays F32 (84 MB); full Q6_K head at 740 GB/s
(0.57 ms, no two-stage); no look-ahead (host gap 60 us): **5.2 ms (192 tok/s), 5.3 ms at 37K**. About Citron's level, which
is the right expectation for kernels that are correct but not yet tuned; it is not a failure.

**(c) stretch** (everything below succeeds): stage floor 0.8 us (M6 chained dispatch or persistent pairs), dense 735, Q8_0 775,
experts 640 (IQ3_S native at 0.81, or nibble expansion), state resident in the Infinity Cache (1,400 GB/s, M8), host gap 3 us:
**3.52 ms (284 tok/s)**.

**Gap to 3.33 ms.** Even (c) misses by 0.19 ms. Honest options: the non-equivalent HC/shared-expert re-quantisation
(6.6: -0.2 to -0.26 ms, needs a KL decision), or a result of M1/M2 better than 0.85 of the roofline across all formats
(each +0.05 efficiency is worth about 0.12-0.15 ms), or fewer stages than 419. 3.9-4.2 ms is expected for the tuned build and 3.5-3.7 ms
after the experiments; 300 tok/s plain is not promised.

Sanity of (b) against Citron's 5.28 ms (measured spans): Citron's big kernels in situ add to about 3.4 ms of timestamps (these
overlap, the span is 5.28), the tiny BF16 projections 1.26 ms, about 400 small dispatches 2.2 ms; the design removes the
tiny-projection cost (hidden), replaces 400 small dispatches by prologues/epilogues (the 0.35/0.9 us extras), and
cuts the head by 0.31 ms.

## 8. Host loop, state buffers, step buffer, readback

### 8.1 State buffers (all device-local, per sequence)

| buffer | layout | size |
|---|---|---|
| GDN state | `S[layer 0..29][head 0..31][j 0..127][k 0..127]` f32 (ggml orientation: row j is column j of S) | 60 MiB |
| GDN conv state | `[layer][tap 0..2][channel 0..8191]` f32 (the 3 previous raw projections) | 2.9 MB |
| N-gram (PLE) conv state | ring `[9][8192]` f32 of `conv_in` (history (4-1)*3 = 9 columns), ring index from `pos` | 295 KB |
| KV cache (QSA layer q = 0..9) | blocks of 4 tokens: `K[block][tok 4][head 2][256]`, `V` same; f16, or Q8 `int8` + f16 scale per 32 values in a separate array | 1.33 GiB Q8 / 2.5 GiB f16 at 128K |
| pooled index keys | `[layer][block][128]` f16 | 82 MB at 128K |
| raw index key ring | `[layer][4][128]` f32 | tiny |
| token history | `u32 tok[pos]` ring (host also keeps it; the hash needs the last 3) | |
| penalty counts | `u16 count[248320]` updated by `head_final` | 0.5 MB |

Prefix reuse / rollback are out of scope here (plain decode); a snapshot is a copy of the first three rows plus the KV
length (63 MiB for S and conv, as AMD-Engine does [S]).

### 8.2 Step buffer (host-visible BAR memory, ring of 4 slots of 8 KiB; slot = `token_index mod 4`)

```
0x000  u32 token_in, pos, ctx_len, flags      (bit0 emb_ready, bit1 ple_ready, bit2 abort)
0x010  u32 rng[2]; f32 temperature; u32 top_k; f32 top_p; f32 presence, frequency, repetition; u32 mode (0 greedy, 1 sample)
0x040  u32 kv_block_index, kv_slot, pooled_block_index, ple_ring_index    (derived by the host from pos)
0x080  bf16 emb[2048]                          (host-embedding mode)
0x1080 q8_0 ple_rows[16][136 B]                (8 bigram + 8 trigram rows, raw from the mmap)
0x1900 -- end of input; result area is a SEPARATE host-cached buffer:
res    u32 token_out, flags (bit0 fallback, bit1 error), f32 logit_out, u32 topk_id[32], f32 topk_logit[32], f32 tau_max, f32 L1
```
`p[7]` of every kernel points at the current slot; the command buffers are static and read everything through it.

### 8.3 What the host does per token

(a) simple loop, per token **about 45-70 us** of GPU idle: poll the result word (GPU write to host memory is visible
after about 1-3 us), read `token_out` (0.5), update the 3-token history and compute 16 hashes in 64-bit integer
(`mixed = (t0*m0) ^ (t1*m1) [^ (t2*m2)]`, `row = mixed % vocab[h] + offset[h]`; EOS windowing as in llama.cpp
`set_input`) (1), gather 16 x 136 B rows from the mmap'd 21.8 GB file (16 random reads; page cache resident: 3-10 us, **much more**
if a page is missing, so the file must be pre-faulted at load: `MADV_POPULATE_READ`, 1.3 s from cache [S AMD-Engine source];
RLIMIT_MEMLOCK is 2 GiB, mlock refused), copy 4 KB embedding row + 2.2 KB rows into the BAR slot (3-5), write 16 control
words (0.2), `vkQueueSubmit2` (3-4 us [M gap 2]), GPU wake (15-20 us fence-to-run latency [M gap 2]).

(b) look-ahead (experiment M10): the sampler writes `token_out`; the embedding table is on the GPU (0.95 GiB) so `step_begin`
gathers its own row from `token_out` of the previous slot; token t+1's command buffers are submitted **before** token t
finishes (a barrier at the head of the command buffer orders them, submit order is queue order); the PLE kernels
wait (bounded spin, poll cap 2 ms, writes an error word on timeout, coherent loads) for `flags.ple_ready` that the host
sets after it computed token t+1's 16 rows from `token_out`; the host has about 90 us (layer 0 takes about 93 us) to do it in (needs about 15-25 us). The GPU never idles; the clock stays up (idle gaps drop sclk to 150 MHz and a
short burst then runs 1.6x slower [M gap 4]). Cost of a wasted token at EOS: one extra token step, discarded.
Without GPU embedding the host would have to supply the embedding row before `step_begin` and look-ahead degenerates
to (a) with a shorter gap.

Throughout: no queue other than family 0; the card must be kept busy continuously.

**Submit shape (experiment S0, measured 2026-12-12 with `rue-s0`, 400 dependent dispatches = 3.67 ms of GPU time):** one
`vkQueueSubmit2` for the whole token costs 3,846 us; a submit whose GPU window is longer than about 1.1 ms pays one step of
about +0.23 ms inside the window (the cause is not known; the knee is between 0.87 and 1.31 ms). Cutting the token into
5 chained submits of at most 900 us each (one command buffer per layer group, a barrier at the end of each command buffer
orders the chain, the fence is on the last submit) costs 3,659 us: **-187 us per token**. Several command buffers inside ONE
submit do not help (3,679-3,682 us); 4 submits of 1,100 us are worse (4,341 us: four steps); the compute-only queue family
is 20 % slower per dependent dispatch. `StepSubmitter::submit_chained(recs, split_groups(cb_us, 900))` implements it; the
split is recomputed from measured per-command-buffer times whenever the plan changes.

### 8.4 Taps: how every intermediate is read back for parity tests

The `StepPlan` allocates each intermediate from a `Workspace` by name, `"L12.gdn.qkv_conv"`, `"L12.R.attn"`, `"L5.attn.part"`,
`"head.cand"` ... In production the allocator aliases buffers whose lifetimes do not overlap (workspace about 1 MB;
everything is L2 resident). In **parity mode** (a flag at plan build time) nothing is aliased, each tap gets its own
slot (about 8 MB for 40 layers), and the engine can (1) read any tap or any state buffer back after the step through one
staging copy, (2) run only up to stage k (one command buffer per stage), (3) overwrite taps between stages to inject
reference values. Layer-local tests inject the CPU reference's input and compare one stage's outputs; end-to-end tests
compare R after each block and the logits. Names are stable and shared with `src/ref` (the CPU reference defines the same
names for the same quantities in the same layout, f32).

Tolerance classes for the tests: (T0) integer paths (act32 quantisation, int dot sums per sub-block): compare the `int32`
sums bit-exactly against a CPU function that implements the same arithmetic; (T1) float paths: relative error
1e-5 of `sum |terms|`; (T2) end-to-end vs llama.cpp (the oracle in `tools/`): max-logit and KL thresholds per section 6.4
style (mean KL <= 1e-3 against llama.cpp's own f16 run, top-1 >= 99 % on 4K teacher-forced tokens), because llama.cpp
quantises activations differently (Q8_K for K-quants) and stays the oracle, not the bit-reference.

## 9. Work lists

### 9.1 Kernel work list

Common first: `src/vk` pipeline-layout/BDA/arena code, the `StepPlan` + stage validator,
`src/quant` LTL repacker + `quant.ltl_roundtrip` + CPU `ref_mv(type, ...)` implementing the act32 arithmetic.

**Dense mat-vec family** (everything with quantised weights except experts)

| # | kernel | test | notes |
|---|---|---|---|
| D1 | `mv_q8_0` generic (rows x K, act32 in, f32 out) + epilogue/prologue hooks | `kernels.mv_q8_0`: random + the real `hc_*`, `ffn_*_shexp` tensors, T0 exact int sums, T1 floats | spike-bw's best shapes: 128 thr, 32 lanes/row (260x8192), 4 lanes/row 2 rows (8192x256), 16 lanes (K 512) |
| D2 | `hc_down`, `hc_up` (5.1) | `kernels.hc_read`: vs CPU `build_hc_mix` on recorded R (40 layers x 2), tolerance T1; the fused RMS prologue vs an unfused CPU norm | the stage floor experiment M3 first |
| D3 | `mv_k` for Q4_K, Q5_K, Q6_K (LTL, planes W=4/16) | one test per type on the real tensors; T0/T1 | M2 decides plane width |
| D4 | `mv_iq4_xs` (dense: qkv_gate, ssm_out, attn_q/output) | same | shares the register codebook with E-IQ4 |
| D5 | `mv_qkvz` (D3/D4 + conv epilogue), `mv_q`, `mv_ssm_out` (+ gated-norm prologue + `hc_write`), `mv_attn_out`, `mv_ba`, `mv_kvi`, router `mv_f32/bf16` | `kernels.gdn_proj_conv` etc. against CPU stage outputs | epilogue modes are specialisation constants |
| D6 | head: `head_pre` (pre array, per-WG top-16), `head_rescore`, full Q6_K kernel | `kernels.head_two_stage` (6.1) | M9 first |

**Routed-expert family**

| # | kernel | test | notes |
|---|---|---|---|
| E1 | `moe_gu` for IQ3_S (27 layers, 55 % of expert bytes) incl. the redundant top-8 prologue and SwiGLU + act32 epilogue | `kernels.moe_gu_iq3s`: real layer 5 expert tensors, ids from the real router; compare `hid` (T0 on the pre-quantisation sums, then act32 bytes) | after M1 |
| E2 | `moe_down` for IQ4_XS (26 layers) with the 8-expert accumulation and `hc_write` | same, whole layer FFN output vs CPU | |
| E3 | `moe_gu` IQ3_XXS (7 layers), `moe_down` IQ3_S (12), IQ3_XXS (1), IQ2_S (1) | per type | |
| E4 | `moe_gu` IQ2_XXS (2), IQ2_XS (1), IQ2_S (2), IQ1_M (1 layer, GGUF layout) | per type | low priority: 28 MB/token |
| E5 | `router`, `shared_gu` | `kernels.router_top8`: top-8 sets and weights vs CPU on recorded x; tie rule lowest index; 6.2 exactness test | |
| E6 | select + weights unit test with adversarial ties | `kernels.top8_ties` | |

**Model-specific kernels**

| # | kernel | test | notes |
|---|---|---|---|
| K1 | `step_begin`, `hc_write` helper (shared code), P partial protocol | `kernels.hc_write`: R after a layer vs CPU | with D2 |
| K2 | `gdn_delta` | `kernels.gdn_delta`: S and o after 1 token and after 256 tokens (recurrence stability), vs CPU `ops.cpp` semantics; fp32 | geometry from experiment M4 |
| K3 | `attn_part`, `attn_merge` dense | `kernels.attn_dense`: vs CPU for ctx 1, 4, 100, 2051 | |
| K4 | `idx_score`, `idx_select`, sparse `attn_part`, pooled-key update | `kernels.qsa_select`: selected sets vs CPU at 2,052, 8K, 37K, 128K contexts (exact same set; ties lower index) | stage split from experiment M5 |
| K5 | `ple_mix`, `ple_key/value`, n-gram hash + row gather (host, `src/engine`) | `kernels.ple`: vs CPU for token sequences with EOS inside the window | hash is host code with its own unit test against llama.cpp `set_input` |
| K6 | `head_final` + sampler (greedy, top-k 20, top-p, temperature, penalties, guard) | `kernels.sampler`: greedy vs argmax; sampled distribution chi-square on 1e5 draws with a fixed seed set; guard forced-fail path | |
| K7 | `StepPlan` assembly, parity mode taps, look-ahead submit | end-to-end `engine.decode_parity`: 64 tokens, every tap vs `src/ref` | |

Order for the first working token: D1, D2, D3, D5 (qkvz), K2, E5+E1+E2, D5 (ssm_out), then the QSA kernels, PLE, head (full
Q6_K first, two-stage later), sampler. Build the dense-attention path before the sparse one (benchmarks start at ctx < 100).

### 9.2 Micro-experiments (run first; each settles one decision)

All through `tools/box gpu`, short jobs, real weight bytes from the file where noted, bounded loops.

| id | experiment | decision it settles | pass rule |
|---|---|---|---|
| **M1** | Routed-expert dispatch, 8 experts in one dispatch, real shapes (IQ3_S 512x2048 gate/up and 2048x512; IQ4_XS down; IQ3_XXS), int8 act32 dot: variants (i) table in global, (ii) table copied to LDS per WG, (iii) arithmetic-only control (no lookups), (iv) IQ3_S nibble expansion | table placement; whether to expand IQ3_S; the expert efficiency used in the budget | native >= 600 GB/s keeps native; < 600 and nibble >= 700 expands; IQ4_XS register LUT vs LDS LUT |
| **M2** | Dense matvec 12288x2048 and 2048x4096 for Q5_K/Q4_K/Q6_K/IQ4_XS: GGUF layout vs LTL (W=4 and 16), wave per row vs 2 rows per wave | LTL plane width; rows per wave | >= 85 % of 791 GB/s on 12288x2048 |
| **M3** | HC down (260x8192 Q8_0) with the RMS+quantise prologue vs a separate norm dispatch; HC up with the 4-stream epilogue | prologue fusion yes/no | fused <= 4.6 us and bit-equal to unfused |
| **M4** | `gdn_delta`: columns per wave (1, 2, 4), WG size, state read+write GB/s with 80 MB cache residency tested by running it twice | delta geometry; state traffic cost | >= 650 GB/s combined r+w |
| **M5** | top-512 radix select over 1K / 9K / 32K scores: separate stage vs redundant in every `attn_part` WG prologue | whether `idx_select` is its own stage | us per layer |
| **M6** | chained dispatch without barrier + device counter with bounded spin (Radiance "chained form"), HC down -> up and gate/up -> down pairs | stage floor 1.0 vs 0.7 us | >= 0.25 us saved per boundary and no hang in 1e6 chains |
| **M7** | prefetch of the next stage's first MB into L2 during latency-bound stages (HC, router) | keep or drop prefetch | gain >= 0.5 us per stage; AMD saw losses |
| **M8** | `NonTemporal` weight loads: does the GDN state (60 MiB) stay in the 80 MB Infinity Cache between tokens | state cost 0.19 vs 0.08 ms | state read >= 1.2 TB/s |
| **M9** | Head statistics on 200K real positions: bit planes 2 vs 3, candidates 16/32 per WG, `kappa_obs`, miss and fallback rates; low-rank sketch r=256/384 | `pre_bits`, k_w, sketch yes/no | 6.1 pass rules |
| **M10** | Look-ahead submit with GPU embedding and the PLE ready flag; cost of the unbounded-looking spin; gap per token | adopt look-ahead | measured gap < 5 us, 0 deadlocks in 1e5 tokens, spin never reaches its cap in normal runs |
| **M11** | KV Q8 vs f16 (6.4); router BF16 exactness count (6.2); expert_weights_scale absence (confirmed 0) | memory plan | thresholds in 6 |

## 10. Open items and what was not verified

- Everything in sections 3-9 is a design. The only things run were: byte sums from the real tensor table (2,411.8 MB
  per token, 14.73 GiB GPU weights), the budget script, an md5 check that the llama.cpp `qwen4exp.cpp`
  (4f747d5e...) is the file that was read, and a check of the grid tables in `ggml-common.h` (IQ3_S magnitudes are 1,3,...,15).
- Unverified assumptions flagged [A]: the 1.0 us stage floor for kernels with prologues/epilogues; IQ3_S/IQ4_XS at 554/490
  GB/s; `gdn_delta` at 672 GB/s; the radix select time; the head guard's fallback rate; the 0.35-0.9 us prologue/epilogue extras.
- The spike reports quote a 96 MB Infinity Cache; the 7900 XT has 80 MB (5 MCDs x 16 MB, measured properties of the card). M8 uses 80 MB.
- To confirm in `docs/MODEL.md` / `src/ref`: pooled-key visibility (whether the block completed by the current token is
  scorable by that same token), tie-breaking of top-k selection, whether `ssm_norm` weight is used as stored, the exact
  q scale placement (llama applies `1/sqrt(128)` to the output: `ops.cpp:11483`; equal to scaling q).
- Needs: `src/quant` LTL repacker and CPU decoders (the dense mat-vec family depends on it), the CPU reference tap names
  (`src/ref`), a llama.cpp oracle tool producing per-layer residuals, `src/engine` host loop (hash, gather).
- Open decisions: look-ahead + GPU embedding (VRAM 0.95 GiB) vs simple loop; KV f16 vs Q8 default; whether
  non-equivalent byte levers (6.6) are allowed at all.
