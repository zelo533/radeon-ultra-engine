> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# Taps: the named intermediate values of one decode step

`rue-ref` (src/ref) can record every intermediate quantity of a single-token step under a fixed name. The GPU engine uses
exactly these names, so a dump of the reference, a dump of the engine and a dump of llama.cpp's graph (tools/oracle) can be
compared with one program (`rue-ref compare`). This file is the contract: names, shapes, and for each tap the precise point
of the computation and the llama.cpp graph node it corresponds to.

## Conventions

- A tap is a float32 array (or int32 where marked `i32`) written as raw little-endian values. **Shape is given in file
  order: the first number is the fastest-varying dimension** (llama.cpp's `ne[0]`). `[2048,4]` = 4 streams of 2048
  (stream `s` at elements `s*2048 .. s*2048+2047`). `[128,32]` = 32 heads of 128. Nothing is padded.
- Names: `L<n>.<group>.<tap>` for layer-owned values (n = 0..39, and 40 for the MTP block), plain names for global ones.
- `before` / `after` always refers to the scale, activation or norm named in the description; where a tap is "raw" it is the
  direct output of the matrix product (before any scale, bias, norm or activation function).
- All quantities are float32 except the ones marked. KV caches and the indexer cache hold F16 (the reference rounds exactly
  where llama.cpp does); a tap that shows a value that is then stored as F16 shows the float32 value BEFORE the rounding unless
  its description says otherwise.
- Position `p` of a sequence is the token's rank; the dumps of one run are in `data/pNNNNNN/`.
- "Heavy" taps (names containing `.state_`: the 2 MB recurrent matrices) are recorded only when `--taps` is given and matches
  them. Everything else is recorded by default.
- Notation: `rms(x) = x / sqrt(mean(x^2) + 1e-6)` over the stated axis. Gammas are the file's (already `1 + w`), see
  docs/MODEL.md. `silu`, `sigmoid`, `softplus` as in MODEL.md section 0.

## On-disk format

`rue-ref run --out DIR` writes what `oracle_acts` writes (so that one tool reads both):

```
DIR/index.tsv           pos name op shape dtype file sum min max ord nan inf srcs note     (op = TAP for our dumps)
DIR/data/pNNNNNN/ORD_name.bin    the raw values (ORD = order of emission, 5 digits)
DIR/logits/pNNNNNN.f32  all 248,320 logits of a position that has taps
DIR/top64.tsv           pos token argmax logsumexp top64_ids top64_logits   (every position)
DIR/positions.tsv, DIR/meta.json
```

## Global taps

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `tok` | i32 [1] | the input token id | `inp_tokens` |
| `ple.rows` | i32 [16] | rows of the n-gram table gathered for this token (bigram heads 0..7, trigram heads 8..15) | graph input `leaf_N` (I32 16) of `node_0` GET_ROWS |
| `ple.emb` | [2048] | the 16 gathered Q8_0 rows dequantised (`d*q`), head 0 first | `ple_embd` |
| `embed` | [2048] | `token_embd[tok]` (BF16 row to float32, exact, no scale) | `model.input_embed` |
| `hc_init` | [2048,4] | the four identical residual streams = `embed` repeated | `hc_init` |
| `h_nextn` | [8192] | the residual after layer 39 (= `L39.res.after_ffn`), before the final mixer; the input of the MTP block | `h_nextn` |
| `head.norm` | [2048,4] | final mixer: `rms` of each stream of `h_nextn`, BEFORE the gamma | `norm` (epilogue) |
| `head.xn` | [8192] | `head.norm` times `output_hc_norm` | `hc_norm` |
| `head.z` | [256] | `output_hc_down . head.xn` AFTER the 1/4 scale (no inject rows in the head) | unnamed SCALE 256 |
| `head.lo` | [256] | `silu(head.z)` | unnamed SILU 256 |
| `head.gate` | [2048,4] | `output_hc_up . head.lo`, BEFORE the sigmoid | `hc_gate` |
| `head.x` | [2048] | the normalised hidden state = `0.25 * sum_s head.xn[s] * sigmoid(head.gate[s])`; input of the LM head | `result_norm` |
| `logits` | [248320] | `output.weight . head.x` (no softcap, no scale) | `result_output` |

PLE injection (block 1 only, before that block's attn hyper-connection read). Shapes as in MODEL.md 4.5:

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `ple.hist` | [9,8192] | the conv history BEFORE this step: 9 columns (column 0 oldest) of the normalised conv input, channel `s*2048+i` | `conv_state_at-1` (first, 9x8192) |
| `ple.key` | [2048,4] | `rms(ple_key . ple.emb)` per stream times `ple_norm_key` | MUL with `ple_norm_key.weight` |
| `ple.value` | [2048] | `ple_value . ple.emb` (raw) | MUL_MAT with `ple_value.weight` |
| `ple.query` | [2048,4] | `rms(R)` per stream times `ple_norm_query`; R = `L0.res.after_ffn` | MUL with `ple_norm_query.weight` |
| `ple.a` | [4] | `sum_i key*query / sqrt(2048)` per stream (after the scale, before sgn/sqrt) | SCALE 1x4 |
| `ple.gate` | [4] | `sigmoid(sgn(a) * sqrt(max(abs(a), 1e-6)))` | `ple_gate-1` |
| `ple.gv` | [2048,4] | `ple.value * ple.gate[s]` (before the conv norm) | `ple_gated_value-1` |
| `ple.cin` | [8192] | `rms(ple.gv)` per stream times `ple_norm_conv`: the conv input (also what enters the history) | MUL with `ple_norm_conv.weight` |
| `ple.conv` | [2048,4] | `silu(dilated depthwise conv)` of `ple.cin` and the history | `ple_conv_out-1` |
| `L1.res.after_ple` | [2048,4] | `R + (ple.gv + ple.conv)`: the residual that enters block 1's hyper-connection | second ADD 2048x4 of block 1 |

## Per-layer taps

`<l>` = layer number 0..39. Every layer has the hyper-connection taps, the `ffn.*` taps and one of `gdn.*` / `attn.*`.

### Hyper-connections (`hc_attn` before the token mixer, `hc_ffn` before the MoE)

`L<l>.hc_attn.<t>` and `L<l>.hc_ffn.<t>`; the llama.cpp nodes occur twice per layer (attn side first, ffn side second).

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `norm` | [2048,4] | `rms(R[s])` per stream, BEFORE the gamma | `norm-<l>` (RMS_NORM 2048x4) |
| `xn` | [8192] | `norm * hc_*_norm` (the gamma of the file) | `hc_norm-<l>` (RESHAPE 8192) |
| `z` | [260] | `hc_*_down_inject . xn`, AFTER the 1/4 scale: rows 0..255 are the low-rank vector (pre-silu), rows 256..259 the inject logits (pre-sigmoid) | unnamed SCALE 260 |
| `lo` | [256] | `silu(z[0:256])` | unnamed SILU 256 |
| `gate` | [2048,4] | `hc_*_up . lo`, BEFORE the sigmoid | `hc_gate-<l>` |
| `x` | [2048] | the block input `m = 0.25 * sum_s xn[s]*sigmoid(gate[s])` (float adds in stream order) | `hc_mixed-<l>` |
| `inj` | [4] | `z[256:260]` (pre-sigmoid) | `hc_inject-<l>` |
| `w` | [4] | the write weights `2*sigmoid(inj)` (emitted after the block, with the residual) | unnamed SCALE 4x1 |

Residual after each half: `L<l>.res.after_attn` [2048,4] = `R + y*w[s]` with `y` the token-mixer output (`gdn.out` /
`attn.out`), node `hc_combine-<l>`; `L<l>.res.after_ffn` [2048,4] = the same with `y = ffn.out`, node `l_last-<l>`.

### Gated DeltaNet layers (all `l` except 3, 7, ..., 39), `L<l>.gdn.<t>`

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `qkvz` | [12288] | `attn_qkv_gate . x` raw: `q` 2048, `k` 2048, `v` 4096 (tiled head order), then `z` 4096 | `linear_attn_qkvz-<l>` |
| `ba` | [64] | `ssm_beta_alpha . x` raw: beta logits 0..31, alpha 32..63 | `beta_alpha-<l>` |
| `conv_in` | [3,8192] | conv state BEFORE this step: 3 previous pre-conv `qkv` columns of every channel, column 0 oldest | `conv_state_at-<l>` (3x8192) |
| `conv_raw` | [8192] | the 4-tap convolution of `[state, qkv]`, BEFORE the silu | `conv_output_raw-<l>` |
| `conv` | [8192] | `silu(conv_raw)`; `q` = elements 0..2047, `k` 2048..4095, `v` 4096..8191 | `conv_output_silu-<l>` |
| `q` | [128,16] | `conv[0:2048]` L2-normalised per K head: `rms(x, eps/128) / sqrt(128)` (= `x / sqrt(sum x^2 + 1e-6)`) | `q_conv_predelta-<l>` |
| `k` | [128,16] | the same for `conv[2048:4096]` | `k_conv_predelta-<l>` |
| `v` | [128,32] | `conv[4096:8192]`, 32 V heads in FILE order (V head `h` reads K head `h mod 16`) | `v_conv_predelta-<l>` |
| `beta` | [32] | `sigmoid(ba[0:32])` | `beta_sigmoid-<l>` |
| `alpha_sp` | [32] | `softplus(ba[32:64] + ssm_dt.bias)` | `a_softplus-<l>` |
| `g` | [32] | `alpha_sp * ssm_a` (log decay, <= 0) | `gate-<l>` |
| `state_in` (heavy) | [128,128,32] | recurrent state BEFORE the step, `S[h][j][i]` (j = value index, i = key index) | not dumped by the oracle |
| `state_out` (heavy) | [128,128,32] | state after the step | tail of `node_N` GATED_DELTA_NET (4096x129): elements 4096.. |
| `core` | [128,32] | delta-net output `S^T q / sqrt(128)` after the update, BEFORE the gated norm | head of the GATED_DELTA_NET node (`attn_output-<l>` view) |
| `normed` | [128,32] | `rms(core_h) * ssm_norm`, BEFORE the `sigmoid(z)` gate | unnamed MUL 128x32 |
| `final` | [4096] | `normed * sigmoid(z)` (z = `qkvz[8192:]`): the input of `ssm_out` | `final_output-<l>` |
| `out` | [2048] | `ssm_out . final` | `linear_attn_out-<l>` |

### Sparse attention layers (`l` = 3, 7, ..., 39; also 40), `L<l>.attn.<t>`

`nv = (p+1)/4` is the number of complete 4-token blocks visible to the token at position `p`.

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `qfull` | [8192] | `attn_q . x` raw: 16 heads x [q 256, gate 256] | `Qcur_full-<l>` |
| `k_proj` | [512] | `attn_k . x` raw (2 heads x 256) | `Kcur-<l>` (MUL_MAT) |
| `v` | [256,2] | `attn_v . x` raw (cached as F16 as it is) | `Vcur-<l>` |
| `q_normed` | [256,16] | `rms` per head times `attn_q_norm`, BEFORE RoPE | `Qcur_normed-<l>` |
| `k_normed` | [256,2] | same for K | `Kcur_normed-<l>` |
| `q` | [256,16] | after RoPE on the first 64 dims (NEOX pairing i, i+32, base 1e7, angle from `p`) | `Qcur-<l>` (ROPE) |
| `k` | [256,2] | after RoPE; this is what the K cache stores (rounded to F16) | `Kcur-<l>` (ROPE) |
| `idx.k_raw` | [128] | `indexer.k_proj . x` raw; the cache stores it (F16) un-normed and un-rotated | `indexer_k_raw-<l>` |
| `idx.pool_new` | [128] | only on a token that completes a block (`(p+1)%4 == 0`): the new pooled key `rope_{4b}(rms(mean of the 4 F16 raw keys) * indexer.k_norm)`, before F16 storage | `indexer_pool_k_new-<l>` |
| `idx.q` | [128,4] | `indexer.q_proj . x`, `rms` per head times `indexer.q_norm`, RoPE (first 64 dims), float32 | `indexer_q-<l>` |
| `idx.pool` | [128,nv] | the pooled keys of the `nv` complete blocks (the F16 cache values as float32) | `indexer_k-<l>`: its RESHAPE is not dumped above 64 KB, so the second GET_ROWS from `cache_idx_k_l<l>` is used (first nv of its n_pool rows) |
| `idx.score` | [nv] | `sum_h max(q_h . k_b, 0) / sqrt(128)` | `indexer_score-<l>` (first nv; the rest are -inf) |
| `idx.top` | i32 [min(nv,512)] | the selected blocks, ascending block number (all of them while `nv <= 512`) | `indexer_top_k-<l>` (unordered, includes invisible blocks) |
| `cells` | i32 [n] | the attended cells in llama.cpp's list order: 4 cells of every selected block (ascending), then the tail cells `p, p-1, ..., 4*nv` | `indexer_sel_rows-<l>` (without the -1 padding) |
| `pregate` | [4096] | attention output (`softmax(q.K/16) V` over the cells, 16 heads) BEFORE the output gate | `attn_pregate-<l>` |
| `gate` | [4096] | the raw gate: `qfull[h*512+256 .. h*512+511]` per head, BEFORE the sigmoid | `gate_reshaped-<l>` |
| `gated` | [4096] | `pregate * sigmoid(gate)`: input of `attn_output` | `attn_gated-<l>` |
| `out` | [2048] | `attn_output . gated` | `attn_output-<l>` (MUL_MAT) |

### MoE feed-forward (every layer), `L<l>.ffn.<t>`

Expert axis = the order of `top8` (descending probability).

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `router_logits` | [256] | `ffn_gate_inp . x` (F32 x F32) | `ffn_moe_logits-<l>` |
| `probs` | [256] | softmax of the logits | `ffn_moe_probs-<l>` |
| `top8` | i32 [8] | the 8 largest probabilities' expert ids, descending (equal values: lower id first) | `ffn_moe_topk-<l>` |
| `wts` | [8] | `p[sel] / max(sum p[sel], 6.1035e-5)`: the routing weights | `ffn_moe_weights_norm-<l>` |
| `gate` | [512,8] | `ffn_gate_exps[e] . x` raw, per selected expert | `ffn_moe_gate-<l>` |
| `up` | [512,8] | `ffn_up_exps[e] . x` raw | `ffn_moe_up-<l>` |
| `swiglu` | [512,8] | `silu(gate) * up` | `ffn_moe_swiglu-<l>` |
| `down` | [2048,8] | `ffn_down_exps[e] . swiglu` raw, before the routing weight | `ffn_moe_down-<l>` |
| `weighted` | [2048,8] | `down * wts[k]` | `ffn_moe_weighted-<l>` |
| `moe` | [2048] | `weighted[0] + weighted[1] + ... + weighted[7]` (float adds in this order) | `ffn_moe_out-<l>` |
| `sh_gate` | [512] | `ffn_gate_shexp . x` raw | `ffn_gate-<l>` |
| `sh_up` | [512] | `ffn_up_shexp . x` raw | `ffn_up-<l>` |
| `sh_swiglu` | [512] | `silu(sh_gate) * sh_up` | `ffn_swiglu-<l>` |
| `sh_down` | [2048] | `ffn_down_shexp . sh_swiglu` raw, before the scalar gate | `ffn_shexp-<l>` |
| `sh_glogit` | [1] | `ffn_gate_inp_shexp . x` (F32 dot) | `shared_expert_gate-<l>` |
| `sh_gsig` | [1] | `sigmoid(sh_glogit)` | `shared_expert_gate_sigmoid-<l>` |
| `sh_out` | [2048] | `sh_down * sh_gsig` (NOT multiplied by routing weights) | `ffn_shexp_gated-<l>` |
| `out` | [2048] | `moe + sh_out`: the FFN block output `y` | `ffn_out-<l>` |

## MTP block (block 40, `Reference::draft_step`)

Taps of a draft row (`rue-ref draft`): the hyper-connection, `attn.*` and `ffn.*` taps are the ones above with layer `40`
(`L40.hc_attn.*`, `L40.attn.*`, `L40.hc_ffn.*`, `L40.ffn.*`, `L40.res.after_attn`, `L40.res.after_ffn`), plus

| tap | shape | meaning | llama.cpp node |
|---|---|---|---|
| `mtp.e_norm` | [2048] | `rms(token_embd[x]) * nextn.enorm` | `mtp_enorm-40` (before the repeat) |
| `mtp.h_norm` | [2048,4] | `rms(h_prev, ALL 8192 at once) * nextn.hnorm` (one gamma of 8192) | `mtp_hnorm-40` |
| `mtp.eh` | [2048,4] | per stream `eh_proj . [e_norm ; h_norm[s]]` (4096 -> 2048): the block's input residual | `mtp_eh_proj-40` |
| `mtp.head.norm` / `xn` / `z` / `lo` / `gate` / `x` | as `head.*` | the MTP head mixer with `nextn.hc_head_*` | `norm`, `hc_norm`, ..., `result_norm` of the MTP graph |
| `mtp.logits` | [248320] | `output.weight . mtp.head.x` (the shared LM head) | `result_output` of the MTP graph |

`draft_step` also returns `h_out` = `L40.res.after_ffn` flattened (8192), which is the `h_prev` of the next draft row.

## Mode::Act32 taps (`rue-ref run --mode act32`)

In `--mode act32` (the arithmetic of the GPU kernels, src/ref/README.md) a vector the GPU rounds to the act32 format (int8, one scale per 32
values, `d = maxabs/127`, value `q*d`) is recorded a second time under `<tap>.a32` with the DEQUANTISED floats `q*d` (float32 product). The
unrounded vector keeps its normal tap. The GPU's act32 buffers (`q`, `d`, half-block sums) are `round(v * 127/maxabs)` and `maxabs/127` of the
tap named in the third column; a GPU producer is checked by dequantising its buffers and comparing with the `.a32` tap (equal bit for bit
except at exact rounding ties, which the GPU producer may break one step differently: act32.glsl). No oracle node exists for any of them
(`rue-ref compare` counts them under "without oracle node"; compare an act32 dump with another act32 dump to compare them).

| tap | shape | the vector that is rounded | consumed by |
|---|---|---|---|
| `hc_attn.xn.a32`, `hc_ffn.xn.a32` | [8192] | `xn` (normalised residual times gamma) | `hc_*_down_inject` (Q8_0; Q4_K in block 40) |
| `hc_attn.lo.a32`, `hc_ffn.lo.a32` | [256] | `lo = silu(z)` | `hc_*_up` (Q8_0; Q4_K in block 40) |
| `hc_attn.x.a32`, `hc_ffn.x.a32` | [2048] | `x` (the mixed block input) | the quantised projections of the block (see README); the BF16 / F32 ones (`ssm_beta_alpha`, `attn_k`, `attn_v`, indexer, routers) take the unrounded `x` |
| `gdn.final.a32` | [4096] | `gdn.final` | `ssm_out` |
| `attn.gated.a32` | [4096] | `attn.gated` | `attn_output` |
| `ffn.swiglu.a32` | [512,8] | `ffn.swiglu` (blocks of 32 never straddle experts) | `ffn_down_exps` |
| `ffn.sh_swiglu.a32` | [512] | `ffn.sh_swiglu` | `ffn_down_shexp` |
| `head.x.a32`, `mtp.head.x.a32` | [2048] | `head.x` | `output.weight` (Q6_K) |
| `mtp.in.a32` | [4096,4] | the four `eh_proj` inputs `[e_norm ; h_norm[s]]` (draft only) | `nextn.eh_proj` (Q4_K) |
| `attn.q.f16` | [256,16] | `attn.q` rounded to F16 (the GPU's attn_part rounds the query before q.K; ggml / float modes keep it float32) | the attention scores |

## State taps (the state BEFORE the step; "heavy": recorded only when `--taps` names them)

Written so that the GPU can start a block at position p without running the prefix (recipe: src/ref/README.md "Feeding a block").
Values of F16 caches are widened to float32 (exact).

| tap | shape | meaning |
|---|---|---|
| `L<l>.attn.state_k`, `state_v` | [256,2,p] | K (after norm + RoPE) and V cells of positions 0..p-1 |
| `L<l>.attn.state_raw` | [128,p] | raw indexer keys of 0..p-1 |
| `L<l>.attn.state_pool` | [128,p/4] | pooled keys of the complete blocks |
| `ple.state_prev` | i32 [2] | the tokens at p-2 and p-1 (-1 before the start of the sequence); the n-gram rows of position p depend on them |
| `L<l>.gdn.state_in` / `state_out` | [128,128,32] | (already above) recurrent state before / after the step |
| `L<l>.gdn.conv_in`, `ple.hist` | (already above) | conv histories before the step |

## How `rue-ref compare` maps names to llama.cpp nodes

Rows of an oracle dump (`index.tsv`) of one position are cut into layers at the `l_last-<n>` nodes; a tap is looked up by
(node name, op, shape, nth occurrence inside the layer), see `layer_specs()` / `global_specs()` in src/ref/dump.cpp. Error of a
tap = `max|a-b| / max|b|` (the oracle is `b`); `rms-rel` = `sqrt(sum (a-b)^2 / sum b^2)`. Integer taps are compared for equality
(`idx.top`: as sets of visible blocks; `cells`: as sequences; `top8`: as sets, order reported).

Taps the oracle dumps cannot provide (reported as "without oracle node", 31 per position): `gdn.conv_in` of the 30 GDN layers and
`ple.hist` (the nodes are views larger than the oracle's 64 KB view limit and are not written; `--view-max` of `oracle_acts` lifts it),
and `gdn.state_in`. `gdn.state_out` is available (window of the GATED_DELTA_NET node) when requested.

Other commands that use the same mapping: `rue-ref run --feed ORACLE_DIR` (replace the residual at each block boundary by the
oracle's, to isolate the error of every block), `rue-ref check-index` (QSA scoring, selection and cell list on the oracle's own query and
pooled keys), `rue-ref check-attn` (the flash-attention operator on the oracle's own q, K, V and cell list).
