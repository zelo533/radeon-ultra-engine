> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# DESIGN: verification windows and drafting (extends DESIGN.md)

Status: design v1, 2026-12-12. Nothing here is implemented. Same tags as DESIGN.md: **[M]** measured on this card on
2026-12-12 (report named), **[S]** read in source (file named), **[C]** computed (arithmetic reproducible with the
the working files are not part of this repository), **[A]** an assumption that an experiment in section 11 must confirm.
Names of kernels (`hc_down`, `mv_qkvz`, `moe_gu`, ...), stages, buffers and the cost model are those of `docs/DESIGN.md`;
this file only adds what changes when one step processes W token columns ("rows") instead of one.

## 0. Summary

Goals on this card and file: **500+ tok/s on fresh code, 280+ on thinking text** (greedy, the four `rue-speed` prompts).
Today's best [M]: Citron DFlash2 389 code (5.07 tokens per round, 2.06 ms draft + 10.97 ms verify) and 206 think
(2.17 tokens per round, 2.07 + 8.38 ms); AMD-Engine MTP 303 / 223 (window 7.12 / 8.51 / 10.06 ms for 2 / 3 / 4 columns, draft 0.37 ms per step).

What the design does:

1. A window of W = 1..8 rows (and 12/16/24/32 for copy runs) is a first-class step shape: the same 419 stages as a plain
   token (DESIGN 5.7), each kernel in a multi-column form. Dense weights are read once for all columns (activations of all
   columns in LDS, one accumulator per column in registers); routed experts are decoded **once per distinct expert** with
   a per-expert position list; the GDN state is read and written once per window and never snapshotted (lazy commit).
2. **Row-exact rule**: the bits of a row never depend on how many rows share the pass (section 3). With it, a window gives
   the tokens plain decode gives (E0), tested by construction (section 6). Both Citron and AMD-Engine fail this on our file
   (their window and plain greedy outputs differ [M Citron source, AMD-Engine source]); we make it a test that gates every kernel.
3. Three drafters behind one interface (section 7): the model's own **MTP head** (blk.40, about 0.2 ms per step with a
   shortlist head), the **DFlash2 block drafter** (5 layers, 8-row blocks, taps from the hc-mixed inputs of blocks
   20/24/28/32/36; about 1.2 ms per round), and a **CPU suffix/copy drafter** for copy-heavy text. A host policy picks drafter
   and width per round from measured round costs and binned acceptance (section 8).
4. Host in the loop once per round (the n-gram rows of drafted tokens come from the host); an in-round look-ahead flag
   hides it (section 5.3).

What it costs and gives [C] (the model(a) reproduces Citron: 381 - 392 code / 205 - 206 think against measured 389 / 207; ranges = the model's best width vs Citron's own window mix, see 10.2):

| | plain ms (DESIGN 7) | per added column | DFlash2 draft | code, DFlash2 | think, DFlash2 | think, MTP |
|---|---:|---:|---:|---:|---:|---:|
| (a) first correct version | 5.2 | 0.99 ms | 2.0 ms | 381 - 392 | 205 - 206 | 257 |
| (b) tuned target | 4.0 | 0.74 ms | 1.2 ms | **521 - 535** | **281 - 282** | **352** |
| (c) stretch | 3.5 | 0.58 ms | 1.0 ms | 629 - 649 | 335 - 336 | 424 |

- **500 on code is reached only by (b)**: it needs plain <= 4.7 ms *and* about 0.74 ms per added column *and* a draft cost
  <= 1.5 ms *and* 5.0+ tokens per round (acceptance per position 0.89, the Citron measurement). Each of the four has a
  sensitivity row in 10.3. The thinking goal of 280 is reachable with MTP at margin and with DFlash2 only just.
- **The biggest single lever after the plain step is the expert union growth** (U(W) distinct experts per layer): 0.35 of the
  0.74 ms per column. Nobody has measured U(W) for this model beyond 4 columns; experiment W0 does, first and cheaply.
- If kernels only reach (a): the design degrades to Citron's level, not below it.

### 0.1 What this design needs changed in DESIGN.md (DESIGN.md is not edited here)

1. **Rejection-unsafe in-place states** (DESIGN 5.2 G3, 8.1): the GDN conv state `[3][8192]` is shifted in place by the
   `mv_qkvz` epilogue, the raw index-key ring is `[4][128]` indexed by `pos mod 4`, the PLE conv ring `[9][8192]`. After a
   window with a rejected suffix these are corrupted (a rejected row at position y overwrites the entry of committed
   position y-4 or y-3 that the next pooled block still needs). Required: every such ring is indexed by absolute position and
   has `history + W_max + 1` entries (conv 3 + 33, index keys 4 + 33, PLE conv 9 + 33 rows; about 37 MB in total [C]); the plain
   kernels must use the same indexing (so plain and window share code).
2. **K/V append** (DESIGN 5.3 Q4, "chunk 0 appends K,V"): window rows need the K/V cells of earlier rows of the same window.
   Move the append (k RMSNorm + RoPE, v, cell write, raw index key write) into the epilogue of `mv_kvi`/`mv_q` stage Q3
   for plain and window alike.
3. **Slot-ordered expert accumulation** (DESIGN 5.5 F5): define the canonical order `acc = ((((0 + t_0) + t_1) + ...) + t_7) + shared`
   with `t_s = w_s * (d * scale * int_dot)` evaluated in one fixed operation order; the window kernel reproduces it per column.
   The decode `moe_gu` grid `(16, 8)` becomes `(16, 8W)` with duplicate-expert early exit in window mode.
4. **Two-stage head** (DESIGN 6.1): the guard and the `head_full` fallback are per column. The fallback probability of a
   window is `1 - (1-p)^W`; the break-even analysis there assumes one column. The fallback kernel must take a column mask.
   For drafters no guard and no fallback are needed (a miss only lowers acceptance).
5. **Taps and h rows**: `hc_up` of the attention HC of blocks 20/24/28/32/36 additionally writes its `x` (f32, 2048) to the
   tap ring; the residual R after block 39 (32 KB, before the head mixer) is stored per row for MTP. Both are 5 + 1 small
   writes per row.
6. **Step buffer** (DESIGN 8.2): 8 KiB slots hold one token. A window slot holds W_max = 32 rows x (4 KB embedding + 2.2 KB PLE
   rows) = about 200 KB; use two slots (ring of 2) of 256 KB.
7. **VRAM** (DESIGN 2): the adaptive policy needs both drafters resident: MTP block 0.45 GiB + its K/V (144 MiB at 128K [M AMD-Engine source])
   + DFlash2 0.51 GiB + rings. Decode core 16.27 + 0.45 + 0.15 + 0.51 + 0.04 + 0.6 prefill reserve = 18.0 GiB (headroom 2.0 GiB before the 0.25 GiB load staging); with GPU
   embedding (look-ahead) 18.9 GiB: headroom 1.0 GiB. Tight; see 12.
8. **The head `x_final` and R_final** are produced per row; `head_pre` per column is the only part of the head whose cost grows with W (section 4.6).

## 1. Vocabulary and the shape of a round

- **Row** r = 0..W-1 of a window; row 0 is the *anchor* (the last emitted token, not yet processed by the model); rows 1..W-1
  are *drafts*. Row r sits at absolute position `p0 + r`. The result of row r is the model's token for position `p0 + r + 1`.
- **Accept**: `n_acc` = longest n with `argmax_r == draft_{r+1}` for r < n. Emitted tokens this round = `n_acc + 1`
  (`n_acc` drafts plus the token of row n_acc). **Committed rows** `m = n_acc + 1` (rows 0..n_acc have valid state and K/V).
  The emitted token of row n_acc is the next anchor.
- **Round** (steady state, drafter D):

```
GPU: verify(W rows) -> accept walk -> {m, emitted tokens, taps, R_final rows}      (command buffer V_W)
     drafter D: commit/inject m rows, forecast k proposals                          (chained in the same submit)
host: poll draft slot -> policy (D, k) -> PLE rows for anchor+drafts -> step buffer -> submit V_{W'}   (<= 30 us, 5.3)
```

The accepted tokens go to the client after the drafter finishes, not on the critical path. `vkQueueSubmit2` of one command
buffer is 3-4 us, fence latency 15-20 us [M spike/gap]; AMD measures 102-121 us host cost per round (1.2 %) [M AMD-Engine source].

## 2. State classes and what a rejected row does to each

Every state buffer is one of: (L) lazily committed from stored inputs, (R) ring indexed by absolute position, (O) overwritten
in place before anything reads it, (P) per-row output with no state. The table is the contract; each row has a test (6.3).

| state (DESIGN 8.1) | class | what a window row writes | why a rejected row is harmless |
|---|---|---|---|
| GDN state S, 60 MiB | L | **nothing**: the window reads each S row once, applies the accepted rows of the *previous* window (replay from the store), runs this window's rows on the row in registers, writes S back once | S is never advanced by a row that may be rejected; same scheme as AMD-Engine `gdn_delta_win` [S kernels/inc/gdn_delta_win.glsl] |
| GDN replay store (new): per layer per row `k` (L2-normalised, 2048), `v` (4096), `beta`, `g` (64) f32 = 24.8 KB; two stores alternate by window parity | P | the row's replay inputs | rows beyond `m` are never replayed |
| GDN conv ring (was 3-entry in place): `[3 + 33][8192]` raw `mv_qkvz` outputs, index `pos mod 36` | R | raw projection of the row at its position | later rows read positions `pos-3..pos-1`; a rejected row y overwrites slot `y mod 36`, which holds position `y-36`, never needed again |
| PLE conv ring `[9 + 33][8192]` f32 | R | `conv_in` of the row | same argument, history 9 |
| KV cache (QSA, 10 layers) | O | cell `pos` (k, v, Q8 scales) | rewritten by the committed execution of that position before any read |
| pooled index keys | O | block `b` key when the row completes a block (`pos mod 4 == 3`) | block `b` is read only when complete at the *reader's* position; the committed execution rewrites it |
| raw index key ring `[4 + 33][128]` f32 | R | raw `ik` of the row | as the conv ring (the 4-entry ring of DESIGN 8.1 is unsafe) |
| penalty counts `u16[248320]` | P | none; row r adds the drafts `d_1..d_r` of its own window as a per-row delta list at sampling time | counts are updated only for emitted tokens |
| MTP K/V (blk.40 cell per position) | O | cell of each catch-up row and of each chain step | provisional cells beyond `p0 + m` are overwritten by the next catch-up |
| DFlash2 K/V ring (5 layers x 2048 slots x 2 heads x 128, f16 K and V: 10.5 MB [C]) | R + provisional | inject writes slot `pos mod 2048` for committed positions only; the forecast writes 8 provisional slots `2048 + row` | provisional slots are scratch |
| tap ring `[33][5][2048]` f32 (1.3 MB) | P | taps of every row | the drafter injects rows `0..m-1` only |
| `R_final` ring `[33][4][2048]` f32 (1.1 MB) | P | residual before the head mixer, for MTP | read for rows `0..m-1` only |

**Lazy commit protocol.** The accept walk (last stage of a window) writes `m` to the step buffer. The next window's
`gdn_delta` begins every state row with `replay(store[parity ^ 1], m)`, then writes S back, then runs its own rows. When the
next step is not a window (stop request, prefix snapshot, plain step) a `gdn_flush` dispatch does only the replay. The two
stores alternate so a window never overwrites inputs it still has to replay. A **prefix snapshot** is `flush` + a copy of S and
the rings (63 MiB, as DESIGN 8.1); that is the only place where a copy of S exists.

Costs [C]: replay is `m` extra delta-rule columns (about the same arithmetic as the window's own columns), S traffic is
still one read + one write per window = 125.8 MB = 0.19 ms at 672 GB/s whatever W is (this is what makes W cheap for GDN, 5.2).

## 3. Row-exactness (the rule that makes verification equal decode)

**Rule R.** For every kernel `K` in the window path and every row r, the 32-bit words of the output of row r are identical
for any window width, any other row contents, and the plain (W=1) path, when the inputs of row r are identical.

It is achievable because decode already uses int8 `dotPacked4x8` (exact int32 sums per 32-weight sub-block, exact in any order)
followed by float multiplies in a fixed order. The rest of this section lists what must be held fixed.

1. **One source file per kernel**, parameterised by `COLS` (specialisation constant 1..8). The per-column instruction
   sequence is the plain kernel's sequence: an unrolled loop over a register array, one expression for all columns. The
   proof is the bit test of 6.1, not an ISA comparison.
2. **Reduction trees fixed**: lane `l` owns sub-block `l` of the tile; per-lane float partials are combined by the same
   `subgroupAdd` over the same lanes for every column (one call per column). Never reorder across columns, never use a
   different lane assignment for COLS > 1.
3. **No float atomics, no cross-column fusion of float sums.** (`moe_down`: per-(column, slot) partial registers, summed in slot
   order, section 5.1; that equals the decode kernel's sequential accumulation.)
4. **Attention**: chunk partition of the key range by absolute position (64-token chunks aligned to position 0), partials
   merged in chunk order; a window row at position p uses the chunks `0..floor(p/64)` exactly as plain decode at p. The K/V
   cells of earlier window rows are in the cache (stage Q3 writes them, 0.1 (2)).
5. **GDN**: per row, the same sequence `s = s*decay; kv = subgroupAdd(dot(s,k)); d = (v-kv)*beta; s += k*d; o = subgroupAdd(dot(s,q))*scale`; the replay
   uses the same function on the stored `k, v, beta, g`.
6. **Router/top-8**: f32 logits with the plain kernel's reduction; ties lowest index (DESIGN 5.5).
7. **FMA contraction**: GLSL `a*b+c` may be fused by ACO differently in two specialisations. Use explicit `fma()` where the
   plain kernel has a fused pair, `precise` elsewhere, and keep the expression in one shared `.glsl` include. The bit test
   catches the rest.
8. **Wide windows (W > 8, WMMA int8 columns)**: the int32 sums per sub-block are exact, but a naive sequential float accumulation
   over sub-blocks differs from the lane-tree order. Two options: emulate the tree (spill the per-sub-block float partials to LDS,
   run the same `subgroupAdd`; costs about 10 %) which keeps E0, or accept **E1** (documented float reordering; max logit
   difference <= 2e-4 relative, flip rate measured, see 6.2). Default: E1 for W > 8 only, behind `exactness = fast` (copy runs).

**Exactness levels used below:** E0 = bit-identical to plain decode (goal for W <= 8); E1 = equal up to float reordering,
reported by a measured flip rate; E2 = distribution-exact only (sampled acceptance with a different random stream).

## 4. Window forms of the kernel families

Notation: `W` columns; costs are per added column beyond the first unless stated; sources in 4.9.

### 4.1 Dense mat-vec (`mv_qkvz`, `mv_q`, `mv_ssm_out`, `mv_attn_out`, shared experts, HC `hc_down`/`hc_up`, router, `mv_kvi`, `mv_ba`)

- Same LTL layout and lane mapping (DESIGN 3). Per workgroup the activations of all W columns are staged in LDS once:
  act32 of K = 2048 is 2 KB int8 + 256 B scales + 128 B sums per column, so 20 KB at W = 8 (HC down K = 8192: 5.4 KB per column,
  43 KB at W = 8; for W > 5 on `hc_down` stage half of K at a time). The weight words of a tile are decoded once into registers;
  then a loop over columns does 8 `dotPacked4x8` + 1 float multiply-add per column into `acc[c]`. VGPRs for W = 8: weights 16, `acc` 8,
  temporaries about 40: under 100 [A]; AMD saw 168 VGPRs for `qkvz` Q5_K at 4 columns when it kept all activations in registers [S AMD-Engine source]: the LDS form avoids that.
- Prologues and epilogues (HC RMS prologue, conv epilogue of `mv_qkvz`, `hc_write` of `mv_ssm_out`/`moe_down`) run per column inside the same
  dispatch; per column they add the 0.3 - 0.9 us "extra" of DESIGN 7 only partly (they run in parallel waves): modelled as +0.02 - 0.05 ms per column per family.
- Per-column ALU for dp4a is small: 1.8 GMAC of dense MACs per column = 0.04 ms at the 52 TMAC/s nominal dp4a rate [C]; so up to about W = 16 these kernels stay memory-bound [A]. Experiment W1.
- BF16/F32-weight kernels (router, `mv_kvi`, `mv_ba`, `ple_*`): float dot per column with the plain lane assignment (rule R.2).

### 4.2 Routed experts (`moe_gu`, `moe_down`)

(As built since: the plan below is made once per layer by the last workgroup of the router product, not in every workgroup of the gate prologue, and the terms of `moe_down` go to shared memory instead of a register
array; `docs/FINDINGS.md`, 5.2, has the measurements.)

- **Plan inside the gate prologue** (no extra stage): every workgroup computes the top-8 of all W columns redundantly (8 rounds
  of `subgroupClusteredMax` per column, about 0.4 us per column) and builds, in LDS, for each `(c, s)` the *first occurrence* flag
  of its expert in canonical order (column-major, slot-minor) and for the expert the list of `(c', s')` that picked it (at most W entries; one nibble per column holding slot+1, as Citron's `qwen4_ffn_plan` [S]).
- Grid `(16 row groups, 8W)`: workgroup `(x, y)` with `y = c*8+s` exits at once unless `(c, s)` is the first occurrence of
  its expert. Active workgroups decode the gate and up rows of the expert **once** into registers and loop over the listed
  columns (`while (mask) { c = findLSB(mask); ... }`), computing `silu(g)*u`, packing to act32 (32 hidden rows per workgroup, as DESIGN 5.5) into `hid[c][s]`.
  Duplicate-expert workgroups cost about 1 us of prologue each and overlap with the busy ones (cf. AMD's `MVR_DEDUP` measured 5.5 % *slower* in 3-column windows [M AMD-Engine source]: that variant used a wave32 ballot over the id list inside the matvec; this one decides before any weight is loaded).
- `moe_down`: 16 lanes per output row as DESIGN; the lane loops over the **distinct experts of the window** (union list from the
  plan), decodes its sub-block of the row once, and for each matching `(c, s)` computes `part[c][s] = w_{c,s} * (d*scale*int_dot)`
  into a per-lane register array of `8W` floats (64 at W = 8; LDS for W > 8). After the loop each column sums `part[c][0..7]` in slot order,
  adds `sigmoid(sg_c) * shared_c`, and does its one 16-lane reduction. This is the same operation order as the plain kernel (rule R.3).
- Expert bytes read per window: `U(W) * 1.28 MB * 40 layers`; U measured by AMD at W = 2/3/4: 13.5/16.4/20.3 distinct experts per layer [C from AMD-Engine source bytes 0.69/0.84/1.04 GB]
  against uniform routing 15.8/23.3/30.5. Extrapolation (fit `U = 8 + 5.5 (W-1)^0.74`): 8 -> 31, 16 -> 49, 32 -> 78 [A].
- Rates assumed [A, DESIGN M1]: gate/up 520 GB/s (IQ3_S about 554, IQ3_XXS 490, IQ2/IQ1 356); down 480 GB/s. Citron's reuse kernel reaches 537 / 465 GB/s at width 4 [M].
- Why not "group down by expert in a separate dispatch": Citron measured 1.41 ms at width 8 before the merge and residual update [M].

### 4.3 Hyper-connection read/write

`hc_down` (65 workgroups x 4 waves, one wave per row, K = 8192) and `hc_up` keep the weight read once; the RMS prologue runs per column
(R of all columns is read from L2: W x 32 KB per workgroup, 0.12 us per column) and the 4-stream epilogue per column. 160 stages x
0.12 us = +0.02 ms per column; plus ALU (+0.01) = **+0.03 ms per column** [A]. The inject weights and `hc_write` follow rule R.3. Taps: the five tapped `hc_up`
dispatches write `x` to the tap ring.

### 4.4 GDN (`mv_ba`, `gdn_delta`, the gated norm)

`gdn_delta` window form = AMD's `gdn_delta_win` adapted to DESIGN's orientation (wave owns column j of S, 4 floats per lane):
read S row, replay `m_prev` stored columns, run the W columns in registers, write the replayed S back once; per column write
`o` (raw) and the sum-of-squares partial `Po` as DESIGN 5.2 G4. Per column: 2 `subgroupAdd` (kv, o) per row = 8192 reductions per layer = about 5 us
total over 30 layers [C]; dependent chain per row 100 cycles per column: **+0.02 ms per column** [A] (AMD measured `gdn_delta_win` 409 us at 3 columns vs DESIGN's plain 228 us per token: +0.09 ms per column including its replay and 4-row geometry [M AMD-Engine source]).

### 4.5 Attention (QSA layers)

Dense mode (position <= 2051 for the *row*; every row decides for itself): the K/V of the window rows are written in stage Q3
(0.1 (2)); `attn_part` grid `(2 kv-heads x 33 chunks, W rows)`; every row reads the same chunks (shared through L2); queries of the
8 GQA heads of one kv-head form 8 x W query rows per chunk. Sparse mode: each row runs `idx_score`/`idx_select` for its own position
(rows that complete a pooled block use the block key written by a window-wide `pool` step placed between Q3 and Q3b, one extra
stage per QSA layer = +10 us per window), `attn_part` reads the union of the rows' selected blocks and masks per row. Costs: attention FLOPs per row-layer 16.8 MFLOP dense at 2051 keys;
**+0.05 ms per column** with the extra prologues [A]. Rows are independent, so rule R.4 holds by construction.

### 4.6 Head and sampler (per column)

`head_pre` reads the 164 MB `pre` array once for W columns (acts of W columns in LDS; per column 7 x 10^8 weight-bit operations are trivial);
the per-WG top-16 lists grow to W lists; `head_rescore` is W x 3,888 candidates x 1,680 B = 6.5 MB per column. `head_final` per column; `head_full` takes a column mask and runs
**once** for all failing columns. Expected cost of the fallback `0.55 ms * (1 - (1 - p)^W')` where `W'` = the columns the walk still needs
(rows beyond the first mismatch need no fallback: the walk computes argmax in row order and only escalates rows `<= n_acc` candidates) -
with p = 3 % and W' = 5: 0.08 ms [C]. Per column +0.04 ms [A] including the GPU accept walk (one workgroup, about 2 us).

### 4.7 Step start, PLE

`step_begin` per row (embedding row to the four streams; GPU table when present). PLE: 16 rows x W from the host (5.3); `ple_mix` per row with the PLE conv ring (section 2). +0.01 ms per column.

### 4.8 Widths and recording

One command buffer per exact width 1..8 and per bucket {12, 16, 24, 32} (rows >= W masked by a row-count word; masked rows still read
their slot but write to a scratch row). About 12 x 500 dispatches recorded once; per kernel one pipeline per `COLS` value used: about 25 kernels x (8 + 4) = 300 pipelines;
use a `VkPipelineCache` written to disk (compile on first start only). Window commit/flush buffers are separate small command buffers. A window of W rows is chosen by the host per round (5.3); the verify command buffer, the drafter and the accept walk are one submit.

### 4.9 What each family costs per added column [M, C]

Measured growth when the window grows, from three engines on this card and file, against this design's estimate (tuned build (b), W = 2..8 average):

| family | Strata hip [M Strata measurements: ms/row, profiled x0.81] | Citron [M profile] | AMD-Engine [M AMD-Engine source, 3-column, ms] | this design (b) ms per column [A] |
|---|---|---|---|---|
| routed experts (gate/up + down) | 0.43 | W4 -> W8 +0.27 | 2.47 at 3 cols (26 % of the round) | 0.35 (union growth) + 0.11 (plan, per-match work) |
| HC read | 0.20 | (row units) | 1.16 (mixers) | 0.03 |
| GDN projections | 0.16 | dense matrices re-read per 4 rows | 0.74 (`mvd_q5_k` 22 calls, 3 cols) | 0.05 |
| GDN conv + delta | 0.04 | recurrent update 1.54 -> 0.44 ms per window after the lazy change | 1.87 total GDN | 0.02 + 0.04 |
| QSA q/kv + attention | 0.09 | | 1.22 | 0.05 |
| head | 0.13 | 0.73 ms vocabulary projection at 8 rows | 0.57 | 0.04 + fallback expectation |
| shared experts, router, rest | 0.08 | | 0.15 + 0.43 (route) | 0.02 |
| **total per column** | **0.92** (1.14 profiled) | **1.0** (code: (10.97-5.28)/5.8) | **1.4 - 1.55** | **0.74** |

The design's number is the sum of ten items each of which is a per-column ALU or prologue cost on top of a weight read done once;
the two engines that re-read dense weights per group of columns (Citron beyond 4 rows, Strata per-row graphs) pay 0.5 - 0.8 ms more. If the
dense kernels turn out ALU-bound at W = 8 (experiment W1) the estimate rises toward Citron's 1.0.

## 5. The round on the host and the GPU

### 5.1 Accept walk and emitted tokens (greedy)

Last stage of the window (one workgroup): reads the W argmax ids (after the guard / fallback), the drafts, finds `n_acc`, writes `m`, the emitted
token list (`n_acc + 1` ids), the next anchor, and the end-of-window timestamp to the result slot; checks EOS in the emitted list (truncate and set `flags.eos`).

### 5.2 Commit order inside the submit

`verify(W)` -> accept walk -> `drafter.commit(m)` (DFlash2 inject of rows 0..m-1 from the tap ring; MTP catch-up of rows 0..m-1 from the `R_final` ring) -> `drafter.forecast(k)` -> draft slot written + `drafter_done` word. The GDN replay is *not* in this chain: it happens at the start of the next window (lazy), so a stopped request never pays it.

### 5.3 Host work per round and the look-ahead flag

Without look-ahead (simple loop, DESIGN 8.3a): after `drafter_done` the host reads the draft ids (policy: D, k), hashes `k + 1` positions x 16 heads (the anchor's rows can already be done while the drafter runs, since the anchor token is known when verify ends), gathers `16 (k+1)` rows of 136 B from the mmap (pre-faulted, `MADV_POPULATE_READ`; 128 prefetches issued before the copy so the misses overlap [A]), writes them and the embedding rows to the step buffer, submits. Estimate 20 - 40 us plus 3 - 4 us submit plus 15 - 20 us wake: GPU idle 40 - 70 us per round = 0.4 - 0.7 % of a 10 ms round [C].

With look-ahead (DESIGN M10, now per round): the GPU embedding table (0.95 GiB) makes the verify rows' embeddings come from the GPU-resident draft slot; the host submits `V_{W'}` as soon as it has decided W' (before gathering anything); layer 0 (about 100 us at W = 4) runs, and only the PLE kernels (before block 1) wait on `flags.ple_ready` with the bounded spin of DESIGN 8.3b. The host has the layer-0 time to gather. Gap -> about 5 us. Adopt only if experiment W7 shows the gap is worth the 0.95 GiB (it is worth about 0.4 % of throughput, i.e. 2 tok/s at 500: **not worth the VRAM unless W7 shows a larger gap**).

### 5.4 GPU timestamps for the policy

`vkCmdWriteTimestamp2` at begin of verify, end of verify, end of draft (10 ns ticks [M spike/gap]); the host reads them with the result and feeds `cost[D][W]`.

## 6. Exactness: tests

### 6.1 Unit level (every window kernel, `gpu` label)

`window.row_exact.<kernel>`: real weights, random activations (and recorded ones for attention/GDN); run the kernel with COLS in
{1,2,3,4,5,6,7,8} and rows filled from a pool; for every column compare **all output words with memcmp** against the COLS=1 run of the same row. Required: 0 differing words for E0 families; for the wide forms report the max relative difference and the number of differing words.

### 6.2 Round level

- `window.vs_plain.accept_cases` (Citron: 29 accepted-prefix cases at width 8): for each W in 2..8 and each `n_acc` in 0..W-1 (35 cases), construct drafts so that exactly `n_acc` match, run window + next 8 plain steps; compare logits of all 8 following steps, GDN state, rings and KV cells against the all-plain sequence: **bit-identical (E0)**.
- Chained windows: random draft patterns (acceptance 0.3 - 0.95) for 4,096 tokens on each rue-speed prompt: the generated token sequence must equal plain greedy decode token for token (the check Citron and AMD fail on this file). On failure the test prints the first differing position and the layer-wise first differing tap (DESIGN 8.4 taps).
- Wide windows (E1): 1,000 copy rounds at W = 16/32: report token flips against plain greedy (accept up to 2 per 10,000 emitted) and max |logit difference|.

### 6.3 State level

`window.state.rejection`: after each of the 35 cases compare the rings (conv, PLE, raw index key), pooled keys, KV, MTP K/V against the plain run **at the same committed position**. This is the test that catches the 4-entry ring (0.1 (1)).

### 6.4 Sampling level

See 9.3.

## 7. The drafters

### 7.1 MTP head (blk.40)

**Graph** [S qwen4exp.cpp `graph_mtp` lines 594-686]. Inputs per position j: the trunk residual `h_{j-1}` = R after block 39 for the position before (hc-wide, 4 x 2048, **before** the head mixer) and the embedding of the token at position j.
```
h_n  = RMSNorm_8192(h) * nextn.hnorm          one RMS over all 8192, gamma [8192]
e_n  = RMSNorm_2048(embed(tok)) * nextn.enorm; repeated to 4 streams
R0[s]= eh_proj([e_n ; h_n[s]])                 eh_proj Q4_K [4096 -> 2048], applied per stream: 4 columns of one matrix
block: hc_attn read -> QSA attention (own K/V cell per position, own indexer keys; same math as a trunk QSA layer, DESIGN 5.3/5.4) -> hc write
       -> hc_ffn read -> MoE (256 experts top 8 + shared, all Q4_K) -> hc write
head:  nextn.hc_head (hc_head_norm/down/up, final mixer) -> shared output.weight -> argmax
the chain: step j+1 takes this step's R (before the head mixer) as h and the drafted token as tok
```
Bytes per step [C from docs/data/qwen4-tensors.tsv]: attention 15.3 MB (q 9.4, k .6, v .6, o 4.7), experts 8 of 256 = 14.2 MB, shared 1.8, router 2.1, HC 4 x 1.2 + head HC 2.4 = 7.2, eh_proj 4.7, indexer 2.6: **44 MB**, plus the head. Total 0.45 GiB resident (all 256 experts, Q4_K).
Stages per step: about 20 (eh_proj 1-2, HC 2+2, qkv 1 (+ idx 1-2 beyond 2051), attention 2-3, out 1, router 1, experts 2, head HC 2, head 3). Cost [C/A]: 20 stages x 1.3 us + 44 MB / 600 GB/s = 0.10 ms + head.
**Shortlist head**: the head is 417 MB (0.55 ms) and a draft does not need exactness. Compact Q6_K array of `S` token rows gathered at load: S = 40,960 static (most frequent ids of code, English and reasoning text: measured by counting on the four prompts' tokenised corpora plus a large public text sample, bitwise fixed list shipped in the build) plus an 8,192-slot **recent ring** (rows of tokens seen in this request but not in the static list are copied in; one 1.7 KB copy each); 49,152 x 1,680 B = 82.6 MB read, 0.10 ms. Draft = argmax over S. (AMD-Engine does the same: 40,960-token shortlist + 8,192 recent ring [S AMD-Engine source].) Step ~0.2 ms (b); AMD measured 0.37 ms per step with 42 dispatches [M]. The trunk always verifies with the full head, so acceptance is the only thing affected.
**Margin gate**: continue the chain only if the top-2 logit margin of step j is >= m_j (AMD: 0.5/1/2 [S]); in this design the gate is a policy input (confidence), tuned by the policy, not a constant.
**Catch-up**: after each window the MTP block processes the `m` committed rows as a window of `m` columns (needs `h` from `R_final[j-1]`, token j) to fill its K/V cells and indexer keys: 0.25 ms at (b) (llama.cpp Vulkan measures catch-up 0.5 ms and about 1 ms per draft step [M llama.cpp source]; AMD-Engine 0.37 ms per step [M]). MTP KV: 10 QSA-like cells per position in one layer: 144 MiB at 128K [M AMD-Engine source].
**Long context**: the MTP block is a full-attention layer; on contexts above 2051 it uses QSA selection like the trunk (shared indices are an option: Qwen's "index sharing across MTP steps"; AMD/GLM style [S docs/MODEL.md]) - first version recomputes.
Acceptance [M]: AMD MTP depth 2/3 code 89 % / 86 % of drafts, think 60 % / 57 %; implied per-position conditional acceptance c = 0.925 (code), 0.72 (think) [C].

### 7.2 DFlash2 block drafter

Exact computation, from llama.cpp `src/models/dflash.cpp` (`build_layers`, `build_inject`), `dflash2.cpp` (`build_dflash2_conv`, `build_dflash2_selector`), `common/speculative.cpp` (`draft_dflash2`), Citron `lib/citron/draft_graph.rb` and `shaders/dflash2.comp` [S]; hyper-parameters from the GGUF header [S the GGUF header of the Q8_0 DFlash2 drafter file]: 5 blocks, hidden 2048, FFN 6144, 16 heads, 2 KV heads, head dim 128, RoPE NEOX theta 1e7 over all 128 dims, RMSNorm eps 1e-6, `block_size` 8, `conv_kernel_size` 2, `conv_group_size` 16, `selector_rank` 256, `top_k` 16, sliding window 2048, `target_layers [20,24,28,32,36]`, mask token id 248077. Weights 81 tensors: `enc.output_norm`, `fc [10240 -> 2048]`, `output_norm`, `selector_hidden [2048 -> 256]`, `selector_predecessor/successor [256 x 248320]`, per block 15 tensors (`attn_norm`, `attn_conv_proj [2048 -> 512]`, `attn_conv_base [2048,2,2]`, `attn_q/k/v/output`, `attn_q_norm/k_norm [128]`, `ffn_norm`, `ffn_conv_proj`, `ffn_conv_base`, `ffn_gate/up/down`). Q8_0 for matrices, BF16 or Q8_0 selector tables, F32 norms. Embeddings and the vocabulary head are the target's.

**Taps.** The drafter was trained on the hyper-connection-*mixed* input of the attention of the **next** layer after each target layer id [19, 23, 27, 31, 35]: i.e. the `x` of `hc_up` (the attention HC read, f32 2048, after `mean_s(sigmoid(G) * Rn)`) in blocks **20, 24, 28, 32, 36** [S llama.cpp converter writes `target_layers = id + 1`; Citron `mix(...) if prefix == 'hc_attn' && tap_layers.include?(layer)`; Strata docs describe the same point [docs/MODEL.md]; SGLang agrees]. llama.cpp's trunk capture (`hc_stream_mean` of the raw residual) differs and is *not* what Citron/Strata use; **experiment W5 verifies the tap by acceptance**. Per committed row the five taps are concatenated `[5 x 2048]` f32 = 40 KB (Citron stores f32 words).

**Inject** (per committed row, any `n <= 8`, or up to 32 for copy windows): `u = fc(tap_row)` (Q8_0, K = 10240, act32 of the tap row), `g = RMSNorm(u) * enc.output_norm`; for each layer `i`: `K_i = RoPE(RMSNorm_128(wk_i g))` at the row's absolute position, `V_i = wv_i g` (no V norm), written to ring slot `pos mod 2048`. All five layers' K/V projections are independent (one stage, 10 matrices of 0.56 MB). Reads: fc 22 MB + 5 x 1.1 MB.

**Forecast** (block of 8 rows: row 0 = anchor token embedding, rows 1..7 = mask-token embedding; positions `p0 .. p0+7`; `h_0 = embed(tok)`): for layer i = 0..4
```
n   = RMSNorm(h) * attn_norm
dyn = attn_conv_proj(n)                        [512] per row, index = side*256 + tap*128 + group (group fastest)  (dynamic conv coefficients)
n'  = conv(n, dyn, base, side 0)               out_t = w_t,0 * x_t + w_t,1 * x_{t-1},  w = dyn[group(ch)] + base[ch];  x_{-1} = 0 at the block start
q = wq n', k = wk n', v = wv n'                RMSNorm_128 on q and k, RoPE NEOX theta 1e7 (128 dims) at p0 + row
append k, v to provisional slots 2048 + row; attention: query row r over ring slots (committed positions <= p0 - 1 within the last 2048 incl. itself) and provisional rows <= r  (**causal inside the block**, sliding window 2048) [S dflash2.comp lines 58-63; RadixArk is_causal true]
a   = wo (attn out); a' = conv(a, dyn, base, side 1)         (same dyn as before the attention)
h1  = h + a'
m   = RMSNorm(h1) * ffn_norm; dyn2 = ffn_conv_proj(m); m' = conv(m, dyn2, base, side 0)
f   = down(silu(gate m') * up m'); f' = conv(f, dyn2, base, side 1)
h   = h1 + f'
```
After the last layer: `hn = RMSNorm(h) * output_norm`; `logits_r = head(hn_r)` for rows 1..7 (the anchor row has no proposal); `gate_r = selector_hidden(hn_r)` (256).
**Candidates and walk**: per row r keep the top-16 logits (ids `c_r[16]`, values `u_r[16]`); pair score `S_r[a][b] = u_r[b] + <pred[c_{r-1}[a]] .* gate_r, succ[c_r[b]]>` (for r = 1 the predecessor is the anchor token, one id, so `S_1` does not depend on a); the walk is greedy: `a_0 = 0`, `b_r = argmax_b S_r[a_{r-1}][b]`, `token_r = c_r[b_r]`, confidence_r = `1 / sum_b exp(S_r[a_{r-1}][b] - S_r[a_{r-1}][b_r])` (= max softmax). The walk is serial in r (7 steps) but needs no backbone: one workgroup, about 5 us.
**Verify consumption**: drafts `token_1..token_{k}` where k = the policy's cut (confidence >= cutoff, or adaptive 8.2).

**Cost** [C, A]: weight bytes per round: fc 22.3 + blocks 5 x 52.3 = 261.6 + selector_hidden 0.6 = **284.5 MB**; head: **not** the full 417 MB: use DESIGN's `head_pre` + `head_rescore` for top-16 per column with **no guard and no fallback**: 164 + 7 MB; selector table rows gathered: 7 x 16 x 2 x 272 B = 61 KB; KV 10 MB. About 470 MB = 0.60 ms at 790 GB/s, plus about 52 stages x 1.5 us = 0.08 ms plus inject 4 stages = **about 0.9 - 1.2 ms (b)**. Citron measures 2.06 ms (inject + draft) with the full head at 0.73 ms [M]; Strata 1.3 - 1.4 ms [M Strata measurements]; TensorFold HIP found a 98,624-id shortlist head saves 1.35 - 1.48 ms per round of 4.7 on its target [S PR 7550].
Quantisation: Q8_0 drafter with BF16 selector tables decodes the same text as the BF16 drafter [M] (acceptance differences small); keep the selector tables BF16 (254 MB, sparse reads only; place in host-visible memory like Citron if VRAM is short).
Acceptance [M]: Citron code 5.07 tokens/round (71 % of proposals, per-position c = 0.893 [C]), think 2.17 (44 %, c = 0.60). The published figure for coding is 3.9 - 4.9 (RadixArk, NVFP4 target, thinking on [S docs/MODEL.md]); our abliterated IQ3_S target may sit lower (warning in published speculative-decoding work): W5 measures it; a re-fit of the drafter to our target is out of scope here.
Batch of the drafter: the 8-row block is always 8 rows; a policy that verifies only k < 7 drafts still pays the full drafter cost.

### 7.3 CPU suffix/copy drafter

For text that repeats the prompt or its own output (edits, rewrites, quoting). **Structure**: a suffix automaton over all tokens of the request (prompt + emitted), extended in O(1) amortised per token on the host (about 1 - 2 us). **Query** each round (O(match length)): longest suffix of the committed context that occurs earlier; candidate = the tokens that followed that earlier occurrence, up to `L_max` (127). Prefer the most recent among equal-length matches. **Confidence** from the match length `L`: bins L = 8-15 / 16-31 / 32-63 / 64+ with calibrated acceptance per position (state of the policy, 8.1); minimum match 8 (TensorFold needs 16, tries 8 at the cost of more probes [S docs/recall.md]); probe backoff 1 in 32 up to 1 in 1024 after repeated misses. **Combination with a model draft**: the CPU proposal is used *alone* when `L >= L_min(W)`; *extends* a model draft when the model's first k tokens agree with the copy continuation (then proposals 8.. come from the copy: Strata `--lookup-chain`, TensorFold). **Cost gate**: use the copy window only if expected tokens / measured window cost beats the best model-draft round; a failed copy at the width the policy picked costs a whole window of W rows (TensorFold measured 25 - 38 % *slower* decode at 131K-258K context when 92 of 105 drafted rows were rejected [S ashhart/TensorFold#3390]: the gate must price windows by context band).
Cost: host 2 - 5 us per round; GPU: a window of W rows (8.2). Source of the idea: SuffixDecoding, SAM decoding [S published speculative-decoding work].

## 8. Adaptive policy

### 8.1 Statistics and costs

Per request, per regime in {thinking (between the `<think>` and `</think>` ids), code/answer, prose/answer} and per drafter D:
- **Acceptance bins**: `hits[D][reg][bin][pos]`, `seen[...]`, 8 confidence bins (bin = floor(8 conf)), decay 0.97 per round, prior weight 6 (Citron's controller [S dflash2.rb `AdaptiveWindow`]: `survival *= (hits+6p)/(seen+6)`); updated only along the accepted prefix plus the first rejected proposal (later rows have a different history).
- **Round costs**: `cost[D][W][band]` in ms: EWMA (0.8 old + 0.2 new) of the measured GPU round time = verify(W) + drafter(D, k) from the timestamps (5.4); bands by context length {< 2K, 2-16K, 16-64K, > 64K}. Seeds: a 2-second calibration at load runs each width once with real inputs (TensorFold `costs.zig` does the same [S]); fallback seed = the `m` model of section 10.
- **Plain rate** `1 / (T_plain + host)`.

### 8.2 Decision (host, about 5 us)

For each drafter D that produced proposals (or the CPU drafter) and each cut `k = 0..k_D`:
`E_D(k) = 1 + sum_{i<=k} prod_{j<=i} P_j`, `P_j` = calibrated acceptance of proposal j (from its confidence bin, position j, regime);
`rate_D(k) = E_D(k) / (T_verify(k+1) + T_draft(D) + T_host)`. Choose `argmax rate`; `k = 0` means a plain step (and then no drafter ran: the previous round's drafter output is discarded; the only waste).
**Which drafter runs next round** is decided at the end of the current round from the per-regime EWMA of `tokens / ms` of each drafter (the drafter of the next round must run in the same submit as this verify): epsilon-greedy with `eps = max(1/64, 1/(1 + rounds/32))` probes of the other drafter; switching regimes (entering `<think>`) resets nothing but changes which statistics are read.
**Plain fallback**: if the best `rate_D(k)` for k >= 1 is below `1.02 x` the plain rate for 8 consecutive rounds, run plain for 16 rounds, then probe (Cascade's test-and-set [S published speculative-decoding work]).
**Copy windows**: the CPU drafter competes as a drafter with `T_draft = 0`; wide W uses `cost[SUF][W][band]` measured; the first wide window after a copy streak is capped at 16, then 32 (TensorFold's `full_copy_streak` ramp).
**Stop conditions**: truncate drafts after EOS ids (248046, 248044) and at stop-string prefixes the host knows.

### 8.3 Offline replay

The policy is a pure function of (confidences, outcomes, costs); the first implementation runs offline on recorded traces (experiment W6) to tune the constants (bins, decay, eps, thresholds) before any GPU kernel exists.

## 9. Sampling and acceptance

### 9.1 Greedy

As 5.1. The guard of the two-stage head must hold for every column used (DESIGN 6.1).

### 9.2 Temperature, top-k <= 20, top-p: two exact schemes

The target distribution is defined on the top-20 exact logits of each row (temperature, penalties, top-p applied as in DESIGN `head_final`); everything below runs on the candidate lists (<= 20 + 16 ids), never on the full vocabulary.

- **Keyed match (default)**: row `r` draws `x_r ~ p_r` by inverse CDF over its candidates sorted by token id, with `u_r = H(seed, position, 0)` from a counter-based generator (Philox-4x32 keyed by seed and absolute position; the position of row r is `p0 + r + 1`). Row r's draft `d_{r+1}` is accepted iff `d_{r+1} == x_r`. The output sequence is *exactly the sequence plain sampling with the same keyed `u` produces* (the draws do not depend on drafts at all), so sampled speculative output equals non-speculative output with the same seed: E0 for sampling, and the distribution is exact. For deterministic drafters (DFlash2 walk, MTP argmax, copy) acceptance probability equals `p(d)`, the same as standard speculative sampling with a point-mass q [C]. This is what TensorFold's keyed sampling does [S published speculative-decoding work].
- **Rejection sampling (option, for drafters that sample)**: accept `d` with probability `min(1, p(d)/q(d))` using `u' = H(seed, position, 1)`; on rejection resample from `norm(max(p - q, 0))` over the union of the candidate supports using `u'' = H(seed, position, 2)`; `q` comes from the drafter (DFlash2 top-16 path softmax at the walk temperature, MTP head over the shortlist renormalised). Exact in distribution, not equal to plain output. Use only if the drafter is run in sampling mode (its acceptance gain over keyed match is `sum min(p,q) - sum p q`).
- **Block verification** (Sun et al., arXiv 2403.10444: +5 - 8 % tokens per round for sampled decoding at equal distribution; RadixArk's evaluation used it [S docs/MODEL.md]) is a drop-in replacement of the per-position test by a joint test over the block; **not in v1**, listed in the work list.
- **Penalties**: row r adds `presence`/`frequency`/`repetition` terms for tokens in `d_1..d_r` to the counts at sampling time (candidate-id comparison, O(W x 20)); negative penalties, `top_p` without `top_k`, `top_k > 20`, full-vocabulary logprobs use the full-head path (DESIGN 6.1) and therefore no two-stage head: window cost +0.55 ms (rare).
- **As built**: the K-list head. top_k 1..32 (1..25 with penalties), top-p of the kept entries, any penalties, in plain steps and windows at close to the greedy cost: the preselector ranks the PENALISED approximate scores, every workgroup lists its exactly rescored candidates, the last workgroup takes Lk = the (K + n_d)-th best workgroup winner (n_d = distinct drafts before the row in the window, whose counts differ from the device counts), the rows whose approximate score can still reach Lk are gathered and rescored exactly (not whole workgroups), and the merge adds the exact penalised values of the n_d drafted tokens and drops their stale list entries. Row r therefore counts d_1..d_r exactly. A column the card cannot decide (more than 1,024 entries above Lk, fewer than K entries) ends the accept walk before it and is drawn by the exact slow path (full logits + the CPU twin).

### 9.3 Tests

`sampler.keyed_equals_plain` (1e5 draws, window widths 1..8, random drafts: sequences equal plain keyed sampling token for token); `sampler.rejection_chi2` (chi-square against the exact target on 1e6 draws per distribution, 10 distributions); `sampler.penalty_window` (counts equal sequential application).

## 10. Cost model with numbers

Definitions (the script that evaluates them is not part of this repository):
`t_verify(W) = plain + (W-1) m_fix + (U(W) - 8)(267.5/8 / rate_gu + 165/8 / rate_dn) + 0.55 [1 - (1-p)^W - p]`,
`round = t_verify(W) + draft + host`, `tokens(W, c) = 1 + sum_{j=1}^{W-1} c^j`, rate = tokens / round.

### 10.1 Parameters

| parameter | (a) first correct | (b) tuned | (c) stretch | source |
|---|---:|---:|---:|---|
| plain step, ms | 5.2 | 4.0 | 3.5 | DESIGN 7 |
| `m_fix` (all per-column items except expert union growth), ms | 0.55 | 0.37 | 0.28 | sum of 4.1-4.7 [A] |
| gate/up rate, down rate GB/s | 405, 450 | 520, 480 | 640, 600 | DESIGN 3.3, M1 [A] |
| DFlash2 draft (inject + forecast), ms | 2.0 | 1.2 | 1.0 | 7.2 [A]; Citron 2.06 [M] |
| MTP per step, catch-up, ms | 0.37, 0.5 | 0.22, 0.25 | 0.17, 0.18 | 7.1 [A]; AMD 0.37 [M] |
| host + idle per round, ms | 0.08 | 0.03 | 0.01 | 5.3 |
| fallback probability per column p | 3 % | 3 % | 3 % | DESIGN 6.1 target <= 5 % [A] |
| U(W) | `8 + 5.5 (W-1)^0.74` | same | same | AMD 2-4 columns [C] |
| per-position acceptance c | code DFlash2 0.893, MTP 0.925; think DFlash2 0.60, MTP 0.72 | | | Citron 568/798 over 138 rounds and 378/850 over 322 rounds; AMD 483/559, 346/605 [C] |

Calibration check: scenario (a) with Citron's average windows (6.8 columns code, 3.6 think) predicts 381 / 205 tok/s against measured 389 / 207.
Resulting per-column cost (W = 1 -> 8 average): (a) 0.99 ms (Citron measured about 1.0), (b) 0.74, (c) 0.58.

### 10.2 Results (best W per row chosen by the policy model)

| scenario | prompt class | drafter | best W | tokens/round | round ms | tok/s |
|---|---|---|---:|---:|---:|---:|
| (a) | code | DFlash2 | 8 | 5.57 | 14.2 | 392 |
| (a) | code | MTP | 4 | 3.57 | 10.2 | 351 |
| (a) | think | DFlash2 | 4 | 2.18 | 10.6 | 206 |
| (a) | think | MTP | 4 | 2.61 | 10.2 | 257 |
| (b) | code | DFlash2 | 8 | 5.57 | 10.4 | **535** |
| (b) | code | MTP | 4 | 3.57 | 7.4 | 481 |
| (b) | think | DFlash2 | 4 | 2.18 | 7.7 | **282** |
| (b) | think | MTP | 4 | 2.61 | 7.4 | **352** |
| (c) | code | DFlash2 | 8 | 5.57 | 8.6 | 649 |
| (c) | think | MTP | 4 | 2.61 | 6.2 | 424 |
| plain | | | 1 | 1 | | 189 / 248 / 285 for (a)/(b)/(c) |

(The model's best width for code is 8 with 5.57 tokens per round; Citron measured 5.07 tokens per round at an average window of 6.8 columns because its controller cuts drafts adaptively and acceptance decays with position. At Citron's own window mix (6.8 columns code, 3.6 think) the same model gives **(a) 381 / 205, (b) 521 / 281, (c) 629 / 335** tok/s for code / think with DFlash2. Use these as the expectation, the best-W rows as the upper envelope.)

### 10.3 Where 500 and 280 come from, and what each depends on

Code, (b): `10.4 ms = 4.0 plain + 7 x 0.74 growth (of which 2.4 is expert union growth) + 1.2 draft + 0.03 host - small`, 5.57 tokens. Think, (b), MTP: `7.4 ms = 4.0 + 3 x 0.74 (W = 4) + 0.88 chain(3 steps) + 0.25 catch-up + 0.03`, 2.61 tokens (c = 0.72).

Sensitivity of scenario (b), one change at a time [C]:

| change | code DFlash2 | think DFlash2 | think MTP |
|---|---:|---:|---:|
| base | 535 | 282 | 352 |
| plain 3.5 ms | 562 | 302 | 377 |
| plain 4.5 ms | 510 | 265 | 329 |
| plain 5.2 ms | 479 | 244 | 303 |
| `m_fix` 0.25 | 581 | 296 | 370 |
| `m_fix` 0.55 | 477 | 267 | 328 |
| DFlash2 draft 0.8 ms | 556 | 298 | 352 |
| DFlash2 draft 2.0 ms | 496 | 255 | 352 |
| expert reuse better (`a` = 4.0) | 572 | 296 | 370 |
| expert reuse worse (`a` = 7.5) | 492 | 267 | 330 |
| uniform routing (`a` = 10) | 447 | 252 | 307 |
| fallback p = 10 % | 527 | 279 | 348 |
| host 0.12 ms | 530 | 279 | 347 |
| c_code 0.85 / 0.80 / 0.93 | 466 / 406 / 604 | | |
| c_think DFlash2 0.50 / 0.70 | | 250 / 329 | |
| c_think MTP 0.60 / 0.80 | | | 303 / 397 |

Maximum plain step allowing 500 on code (DFlash2): `m_fix` 0.37 and draft 1.2 ms -> plain <= 4.7 ms; draft 0.8 -> 5.1; draft 2.0 -> 3.9 ms. Allowing 280 on thinking text (DFlash2): `m_fix` 0.37, draft 1.2 -> plain <= 4.05 ms. With MTP the thinking goal has a margin of about 0.8 ms of plain step.

**Reading**: 500 on code needs every one of {tokens per round 5+ (c about 0.89), plain <= 4.7, m <= 0.55 per column in the worst combination, draft <= 1.5}. It is not available from drafting alone: it needs the tuned decode path of DESIGN (b). If the decode path ends at (a) the code result is Citron's 390. 280 on thinking is most robust with MTP (cheap draft, c higher at the first positions); DFlash2 on thinking text accepts 2.2 tokens per round and cannot beat its own 1.2 ms.

### 10.4 Copy-heavy text (edits, rewrites) [C, A]

Windows W = 16 - 32 with the CPU drafter at acceptance 0.97 per position: 900 tok/s (expert reuse as measured), 1,230 - 1,290 tok/s with better reuse and WMMA columns, 800 at uniform routing; the window cost model at W = 32 is 23 ms (U = 78) down to 16 ms (U = 46). Beyond W = 24 the union growth makes extra columns cost more than they return unless reuse is better than measured. Experiment W0 decides the cap. TensorFold's 4,900 - 6,300 tok/s needs 0.024 plain steps per extra row, which this model cannot reach with `routed experts + HC + GDN` as designed [C]; do not plan on it.

## 11. Ordered work list and the experiments to run first

### 11.1 Experiments (all through `tools/box`, short, bounded loops)

| id | experiment | decides | pass rule |
|---|---|---|---|
| **W0** (no new kernel) | Routing traces: top-8 ids per layer per token for the four rue-speed prompts' generated text (teacher-forced through llama.cpp `$RUE_LLAMACPP` with an eval callback on `ffn_moe_topk`), plus one copy-heavy prompt; compute U(W) for W = 2..32 as mean/p90 over all aligned windows | the expert-growth term (0.35 of 0.74 ms), W cap for copy runs, whether a per-layer union cache helps | U(8) <= 31 mean keeps (b); U(8) > 40 means (a)-class windows and W cap 6 |
| **W5** | Run llama.cpp `--spec-type draft-dflash2` and `draft-mtp` (build b344b48 + `$RUE_DRAFTER_DIR`) on the four prompts: per-position acceptance, tokens per round, and the same with the tap ablation (block-input mixed vs raw residual mean) if the tap is switchable in the converter (else one run each of the llama.cpp default and Citron's tap through the offline replay of 8.3) | `c` per position, which tap is right, whether the abliterated IQ3_S target keeps the published acceptance | tokens per round code >= 4.5, think >= 2.0 for DFlash2 |
| **W6** | Offline policy replay (8.3) on traces from W0 + W5: tune bins/decay/eps; compare with fixed W = 8, with Citron's controller | policy constants; value of 2 drafters | adaptive >= max over fixed choices on all four prompts |
| **W1** | Multi-column dense mat-vec: Q8_0 260 x 8192 (HC down), 256 x 8192 (HC up K = 256), Q5_K 12288 x 2048, IQ4_XS 12288 x 2048, Q6_K 2048 x 4096, BF16 64 x 2048; COLS = 1..8 (dp4a, LDS activations) and int8 WMMA N = 16 (COLS 9..16); VGPR counts from `RADV_DEBUG=shaderstats` | dense per-column cost, the dp4a/WMMA switch width | t(COLS=8) <= 1.35 t(1) for matrices >= 8 MB, <= 1.6 for HC; rule R bit test passes |
| **W2** | Expert window kernel: IQ3_S gate/up and IQ4_XS down with the plan prologue and per-column position lists, real routing from W0, W = 1..8; control: one dispatch of U experts at W = 1 | union growth cost, early-exit cost, slot-ordered accumulation | time(U distinct experts, W columns) <= 1.15 x time(U experts, 1 column) + 0.15 ms x (W-1)/7 per window over 40 layers |
| **W3** | GDN window + lazy commit: W = 1..8 x `m_prev` = 0..8; bit comparison against W sequential plain steps | GDN per-column cost; E0 of the replay | bit-equal; <= 0.06 ms per column over 30 layers |
| **W4** | Window attention dense and sparse (ctx 2K, 8K, 37K), rows 1..8; pooled-key window step | attention per-column cost; extra stage | <= 0.05 ms per column over 10 layers |
| **W7** | Round loop host timing: submit/poll/PLE gather for W = 1..8 with and without the look-ahead flag (GPU embedding) | adopt look-ahead? | gap < 10 us and VRAM acceptable |
| **W8** | DFlash2 on GPU: kernels for inject/forecast/selector with Q8_0 weights and the two-stage head without guard; cost per round; acceptance equals W5 | draft cost (1.2 ms?) | <= 1.5 ms; acceptance within 2 % of W5 |
| **W9** | MTP block on GPU: step with shortlist head, catch-up; cost | MTP step (0.2 ms?) | <= 0.3 ms per step |

### 11.2 Work list in order

1. Row-exact test harness (6.1) and the state-class changes of DESIGN 8.1 (rings by absolute position), shared by plain and window kernels. Prerequisite for everything.
2. W0, W5, W6 (no GPU kernels; CPU/llama.cpp).
3. Window forms in the order of the decode work list: D1 (Q8_0 multi-column with LDS acts) -> D2 (`hc_down`/`hc_up` window, taps) -> D3 (K-quants) -> D5 -> K2 (`gdn_delta` window + replay/flush) -> K3 (attention window) -> E1/E2 (expert window with plan) -> E5 (router/top-8 per column) -> head per column (D6) -> accept walk and sampler (K6).
4. `window.vs_plain.accept_cases` green at W = 2..8 with all-plain reference; then the host round loop with the CPU suffix drafter (no model drafter needed to test windows) and the policy skeleton.
5. MTP block (W9) on top of the existing plain kernels (it is a trunk-like layer with Q4_K weights; shortlist head); policy with one model drafter.
6. DFlash2 (W8): `fc`, inject, forecast, selector walk; acceptance parity with llama.cpp.
7. Both drafters + policy; width buckets 12-32 and `exactness = fast` behind a flag.
8. Block verification (9.2), look-ahead flag (if W7 says so), re-fit or adapt the drafter to our target if W5 acceptance is low.

## 12. Open items, risks, what was not verified

- Nothing here was run. Every ms/column and every GB/s of section 4 is [A] except where a measurement is cited; the model in 10 reproduces Citron's two measured speeds, which only validates the structure (a), not the tuned numbers.
- **U(W) beyond 4 columns is extrapolated.** It is the largest uncertainty after the plain step (W0).
- **The tap point of the DFlash2 drafter** differs between llama.cpp and Citron/Strata/SGLang descriptions; this design follows Citron (`hc_mixed` input of blocks 20, 24, 28, 32, 36). Acceptance will tell (W5).
- Acceptance numbers `c` come from two other engines' outputs on their own text; the four prompts generate different text per engine. Treat code 0.89 and think 0.60/0.72 as +-0.05.
- DFlash2 greedy path differs from plain greedy in Citron on our file [M Citron source]; under rule R this design should make it identical; if the 35 accept-case test fails, the first differing tap names the culprit.
- VRAM: both drafters + MTP K/V + rings leave about 2.0 GiB at 128K context, 1.0 GiB with the GPU embedding table; drop the GPU embedding or reduce the context to 64K if W7 does not justify it.
- Wide windows (W > 8) and copy-run gains need W0 and the WMMA column kernels; they are optional for the goals.
- Pipelines: about 300 specialisations; first-start compile time unknown (pipeline cache).
- Not examined: tree/branch verification (leaf forks would fit the lazy-commit GDN kernel cheaply but give little for chains with a path selector [S published speculative-decoding work]); chunk-parallel verify GDN (WY form of HybridSpec) for W > 16; drafter re-training.
- Needs: `src/quant` LTL repacker and decoders; `src/ref` window semantics (the CPU reference must define windows as W sequential steps and name the taps of 2 and 8); the llama.cpp oracle with an eval callback for W0; the host n-gram gather in `src/engine`.
