# src/ref: the CPU reference of Qwen4-35B-A3B

The model specification in code (`docs/MODEL.md` is the prose, this is the executable version) and the thing the GPU
kernels and the engine are checked against. `Reference::step(state, token) -> logits` is the definition of the model.

```
ref.hpp / ref.cpp      Reference (load, new_state, step, draft_step), Taps, State; one function per block kind
a32.hpp / a32.cpp      the act32 activation rounding of the GPU kernels (copy of src/kernels/support/act32.cpp, no Vulkan dependency)
state_io.hpp / .cpp    snapshot of a sequence State on disk (save_state / load_state): the bring-up feed of the GPU engine
ops.hpp / ops.cpp      pieces with unit tests: n-gram hash, RoPE, delta-rule step, conv shifting, top-k, indexer scoring/selection
ggml_math.hpp / .cpp   llama.cpp's CPU arithmetic: Q8_0 / Q8_K / BF16 activation quantisers, the integer dot products of the
                       13 weight types, ggml_v_expf, softmax, RMS norm (ported from llama.cpp b344b48, MIT; see the header)
dump.hpp / dump.cpp    dump writer (oracle_acts format), reader, `compare`, KL from top-64, OracleReader
main.cpp               the rue-ref program
threads.hpp            tiny thread pool
tools/oracle_mtp.cpp   llama.cpp's MTP draft graph as an oracle (standalone build: tools/build_oracle_mtp.sh)
ref_unit_test.cpp      label unit: no model needed
ref_model_test.cpp     label model: determinism, taps, state isolation, both modes (CPU only)
ref_ggml_test.cpp      label model, only with -DRUE_ORACLE_LLAMACPP: our quantisers and dot products vs libggml-cpu on real rows
tools/a32check.cpp     rue-ref-a32check (built when the kernels component is configured): Mode::Act32 against the kernels' CPU emulations
```

## Arithmetic modes

- `--mode ggml` (default): every weight x activation product quantises the activation to the weight's `vec_dot_type`
  (Q8_0 for Q8_0, Q8_K for Q4_K/Q5_K/Q6_K/IQ*, BF16 for BF16, none for F32) exactly as llama.cpp's x86 CPU backend and takes the
  integer dot product. All other operations repeat ggml's float order (`ggml_v_expf`, double-accumulated RMS sums, fused
  HC ops, online-softmax flash attention on F16 q/K/V, ...).
- `--mode float`: decoded float32 weights x float32 activations (float lanes of 256 summed in double): the mathematical
  definition. Decodes every dense matrix on first use (~9 GB resident) and keeps an LRU cache of decoded experts
  (`--expert-cache-gb`, default 6).

- `--mode act32` (**what the GPU kernels compute**, docs/DESIGN.md section 4): decoded float32 weights like `float`, but every product with
  QUANTISED weights (Q8_0, Q4_K, Q5_K, Q6_K, IQ*) takes its input vector rounded to the **act32** format (int8, one float scale per 32
  values: `d = maxabs/127`, `q = round_half_even(v * 127/maxabs)`, value `q*d`; a32.hpp). The kernels compute that product as exact integer
  sums per 32-weight sub-block combined in float (`fma(d_w * d_x, isum, acc)`), which equals the product of the dequantised weight and the
  dequantised activation up to float rounding, so the reference multiplies decoded weights by `q*d` and sums in double: it agrees with the kernels'
  own CPU emulations to 1e-6 of the tensor maximum (measured: `rue-ref-a32check`, below). Products with BF16 / F32 weights take the float32
  activation (NO BF16 rounding of the activation, unlike ggml; `Options::a32_rndbf` switches it on for the three GPU kernels that have a
  `rndbf` axis). Everything else is the float graph. Memory and speed are those of `float` (15 GB of decoded weights).

### Where Mode::Act32 rounds (and where it does not)

| point | vector (size) | consumers (weight type) | tap |
|---|---|---|---|
| hc_down input | `hc_<side>.xn` normalised residual (8192) | `hc_*_down_inject` Q8_0 (Q4_K in the MTP block) | `L<l>.hc_attn.xn.a32`, `L<l>.hc_ffn.xn.a32` |
| hc_up input | `silu(z)` = `hc_<side>.lo` (256) | `hc_*_up` Q8_0 | `hc_<side>.lo.a32` |
| mixed block input | `hc_<side>.x` (2048) | GDN `attn_qkv_gate` (Q4_K/Q5_K/Q6_K/IQ4_XS), `attn_q` (same + Q4_K in MTP), shared expert gate/up (Q8_0), routed gate/up (IQ*) | `hc_<side>.x.a32` |
| GDN output | `gdn.final` = gated norm output (4096) | `ssm_out` | `gdn.final.a32` |
| attention output | `attn.gated` (4096) | `attn_output` | `attn.gated.a32` |
| routed down input | `ffn.swiglu` (8 x 512, one block row per expert) | `ffn_down_exps` (IQ*) | `ffn.swiglu.a32` |
| shared down input | `ffn.sh_swiglu` (512) | `ffn_down_shexp` Q8_0 | `ffn.sh_swiglu.a32` |
| head input | `head.x` (2048) | `output.weight` Q6_K | `head.x.a32` |
| MTP block input | `[e_norm ; h_norm[s]]` (4 x 4096) | `nextn.eh_proj` Q4_K | `mtp.in.a32` (draft only) |
| attention scores | `attn.q` (16 x 256) rounded to **F16** before q.K (the GPU's attn_part does; llama.cpp's build does not) | - | `attn.q.f16` |

A block of 32 that holds +-Inf, has `maxabs < 2^-118` or is all zero becomes the exact zero block and a NaN lane quantises to 0 and does not take
part in the maximum (the GPU producer's policy, act32.glsl); for every other block the result equals `kernels::act32_quantize` bit for bit
(checked by `rue-ref-a32check` on every `.a32` tap).
NOT rounded (float32 activations, as on the GPU): `ssm_beta_alpha`, `attn_k`, `attn_v`, `indexer.k_proj`, `indexer.q_proj` (BF16), `ple_key`,
`ple_value`, `output_hc_down`, `output_hc_up` (BF16), the routers `ffn_gate_inp` and `ffn_gate_inp_shexp` (F32; the GPU keeps the router values in
BF16, which is exact). Stored in F16 exactly as in the other modes: K / V cache, raw and pooled indexer keys; the n-gram rows are decoded from Q8_0
(`d*q`, exact). The sparse selection, the cell order and the flash-attention loop are unchanged (the kernels merge 64-cell chunk partials in
chunk order, which is the same softmax up to float rounding).
Known differences left between Mode::Act32 and the GPU, all at float-rounding level (about 1e-7 relative): summation order inside every
kernel (the kernels' own tests are bit-exact against their emulations), `exp` / `rsqrt` / `sigmoid` intrinsics, the routing weights computed
as softmax over the eight selected logits (the reference: `p / sum p` of the selected eight: the same number), the shared-expert add after the
`moe_down` reduction, the final-mixer BF16 `rndbf` knobs (above), and the GPU's Inf / NaN policy.

## Commands

```
rue-ref run --tokens FILE --out DIR [--taps REGEX] [--positions LIST|all|last|none] [--mode float|ggml|act32] [--feed ORACLE_DIR]
            [--state-out DIR --state-at LIST] [--state-in DIR] [--a32-rndbf MASK]
rue-ref compare ORACLE_DIR OUR_DIR [--thr 1e-5] [--taps REGEX] [--positions LIST] [--all]
rue-ref logits --tokens FILE --out DIR            top-64 per position
rue-ref kl ORACLE_TOP64 OUR_TOP64                 mean/max KL over positions from the top-64, top-1 agreement
rue-ref generate --tokens FILE -n 64 [--ref GEN_JSON] [--out DIR]
rue-ref check-index ORACLE_DIR --positions LIST   QSA scoring/selection/cell list on the oracle's own queries and pooled keys
rue-ref check-attn ORACLE_DIR --positions LIST    the flash-attention operator on the oracle's own q, K, V and cell list
rue-ref draft --tokens FILE --out DIR [--h-file F]   the MTP block (blk.40)
```

Token files: whitespace/comma separated ints, a JSON array, or `{"ids": [...]}` (what `oracle_tok` writes).
Environment: `RUE_MODEL`, `RUE_NGRAM`, `RUE_REF_THREADS` (default 16).
Tap names and layouts: `docs/TAPS.md`.

## Feeding a block (GPU bring-up): the state needed to START any block at position p

Taps of a step (`--positions P`) are the state of everything AFTER the residual boundary; the state BEFORE the step comes from heavy taps and from
a snapshot. For a block of layer `l` at position `p` the GPU needs:

| what | where | how to get it |
|---|---|---|
| residual entering the block | `hc_init` (l = 0), `L1.res.after_ple` (block 1 attn side: the PLE injection happens before it), `L<l-1>.res.after_ffn` (else); entering the ffn half: `L<l>.res.after_attn` | taps of position p (default set) |
| GDN recurrent state `S[h][j][i]` | `L<l>.gdn.state_in` [128,128,32] | heavy tap: `--taps '^L(0\|1\|2)\.gdn\.state_in$'`, or the snapshot `S.L<l>.f32` |
| GDN conv history (3 previous pre-conv columns, oldest first) | `L<l>.gdn.conv_in` [3,8192] | default tap, or snapshot `conv.L<l>.f32`. The GPU's conv ring `[36][stride]` slot `q mod 36` holds the pre-conv `qkv` of position `q`: column c of the history is position `p-3+c` (positions < 0: zero) |
| K / V cells of positions 0..p-1 | `L<l>.attn.state_k`, `state_v` [256,2,p] (F16 values widened to float32) | heavy taps, or snapshot `attn.L<l>.k.f16`, `v.f16` (F16 bits, the GPU layout `[position][2 kv heads][256]`) |
| raw indexer keys of 0..p-1 | `L<l>.attn.state_raw` [128,p] | heavy tap / `attn.L<l>.raw.f16`. The GPU ring `[37][128]`, slot `q mod 37`, needs the last 4 of them (rows `p-4..p-1`, pooling) |
| pooled keys of the complete blocks | `L<l>.attn.state_pool` [128,p/4] | heavy tap / `attn.L<l>.pool.f16` (`[block][128]`, the GPU layout) |
| PLE conv history (block 1) | `ple.hist` [9,8192]: column j = position `p-9+j` | default tap / `ple_hist.f32`. GPU ring `[42][8192]`, slot `q mod 42` holds `cin` of position `q`; positions < 0 read zero |
| n-gram ring (the previous two tokens) | `ple.state_prev` i32 [2] (tokens at p-2, p-1; -1 before the start), `tok`, `ple.rows` | default taps / `tokens.i32` |

Recipe, one command per bring-up position (here p = 100 of a token file, taps + snapshot + logits):

```
rue-ref run --tokens T --out DUMP --positions 100 --mode act32 \
            --taps '^(?!.*\.state_(in|out)$).*|^L(0|1|2|3)\.gdn\.state_(in|out)$' \
            --state-out SNAP --state-at 100        # SNAP/p000100/ = the state BEFORE position 100 (state_io.hpp lists the files)
rue-ref run --tokens T --out DUMP2 --positions 100 --mode act32 --state-in SNAP/p000100      # resumes at 100: identical taps and logits
```
The taps of the first command already hold the cache BEFORE the step (`state_k`, ...) and, for the chosen GDN layers, `state_in` / `state_out`;
`--state-in` skips the 100 prefix tokens (2 tok/s in act32 mode: a 2,000-token prefix takes 17 minutes, a resume takes the load time).
Layer `l`'s state is touched only by block `l`, so the snapshot is also the state at the start of every later block of the same step. A snapshot
reproduces the continuation bit for bit (tests: `ref_unit_test` round trip, `ref_model_test` resume vs chained).

## Checking the kernels' CPU emulations (no GPU): rue-ref-a32check

```
tools/box build KEY rue_ref_a32check      # with BOX_CMAKE_ARGS='-DRUE_COMPONENTS=common,gguf,quant,ref,vk,kernels'
rue-ref-a32check --tokens FILE --positions 0,3,7 --layers 0,1,2,3,7,19,22,39
```
Runs Mode::Act32 on the tokens and recomputes every operation of the chosen layers from the reference's own input taps with the kernels' code
(`kernels::act32_quantize`, `mvh::emul_row` = the exact integer-sum + fma sequence of dec_k.glsl for Q8_0 / Q4_K / Q5_K / Q6_K on the real weight
rows, `seq::partial_ref` / `merge_ref` for dense attention) or in double (i-quant experts, IQ4_XS, BF16 / F32 matrices through the CPU decoders, indexer
scores, the delta rule, hyper-connection mix and write, router weights). Prints the worst error per operation family; the target is 1e-5 of the
tensor maximum.
