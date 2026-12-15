# src/draft/dflash2_*: the DFlash2 block drafter, CPU reference

The reference implementation of the drafter of `docs/DESIGN-windows.md` section 7.2, validated against llama.cpp b344b48 (MIT,
`$RUE_LLAMACPP`), and the measurement of its acceptance on OUR model (experiment W5). Everything here runs on the CPU; the GPU engine's
drafter kernels are checked against this code.

```
dflash2.hpp / dflash2_weights.cpp / dflash2_drafter.cpp / dflash2_ops.{hpp,cpp}   the drafter (namespace rue::draft)
dflash2_trace.{hpp,cpp}                capture files (d2cap): the target's taps of a greedy run
dflash2_capture_main.cpp               rue-dflash2-capture   run the CPU reference as the target, record both tap definitions
dflash2_accept_main.cpp                rue-dflash2-accept    the draft-verify loop on a capture; writes the traces (d2trace-1)
dflash2_noise_main.cpp                 rue-dflash2-noise     noise floor of the drafter (what "agrees with llama.cpp" can mean)
dflash2_cost_main.cpp                  rue-dflash2-cost      bytes per inject / forecast by tensor, head cost with a shortlist
dflash2_ops_test.cpp                   unit test, no model: RoPE, dynamic convolution, selector walk, a whole drafter on synthetic weights
dflash2_oracle_model_test.cpp          model test: the reference against llama.cpp's own drafting (tools/oracle/oracle_dflash2.cpp)
dflash2_shortlist.py, dflash2_report.py   statistics from the traces
dflash2_prompts/                       the two extra prompts (prose, copy-heavy edit) as chat requests
tools/oracle/oracle_dflash2.{cpp,sh}   llama.cpp's drafting as an oracle (built out of tree: bash tools/oracle/oracle_dflash2.sh)
```

## Interface

```cpp
auto w = rue::draft::Dflash2Weights::load(drafter_gguf, target_weights_shard);  // BF16 or Q8_0 drafter file; the target's token_embd + output.weight
rue::draft::Dflash2 d(*w, {.threads = 16});
auto st = d.new_state();                                    // K/V ring of 2048 positions per layer
d.inject(st, taps, n, pos0);                                // taps [n][5][2048] f32: the five tap vectors of target positions pos0 .. pos0+n-1 (committed rows)
Forecast f = d.forecast(st, anchor_token, pos);             // pos == st.n_pos; the block [anchor, mask x 7] at pos .. pos+7; st is not modified
// f.token[1..7], f.conf[1..7], f.cand[r][16] / f.logit[r][16] (descending), f.score[r][a][b], f.choice[r]
```
`inject` rows must be committed in order; the K/V ring keeps the last 2048 positions (window 2048: query position q attends k with q - k < 2048).
The provisional block rows live in scratch (the "slots 2048 + row" of the design). Arithmetic is that of llama.cpp's CPU backend through
`src/ref/ggml_math` (activation quantised to the weight's `vec_dot_type`: Q8_0 -> Q8_0, BF16 -> BF16, Q6_K head -> Q8_K; ggml's online-softmax flash
attention on F16 K/V; ggml's rms norm, swiglu, rope). `Dflash2Options::kv_f16` (default on) rounds K and V to F16 like llama.cpp's cache.
Cost on the box (16 threads, shared): inject + forecast of one anchor about 0.05 - 0.09 s with the Q8_0 drafter, 0.4 s with BF16 (the BF16 dot is emulated).

## Where the design text and the source differ (the source is followed)

1. **The tap.** DESIGN 7.2 is right about what the drafter was trained on (the GGUF says `dflash.target_feature = hc_mixed`, `dflash.target_layers = 20 24 28 32 36`:
   the hyper-connection-mixed input `x` of the attention of blocks 20, 24, 28, 32, 36 = taps `L<l>.hc_attn.x`). **llama.cpp b344b48 never reads
   `target_feature`**: its trunk capture (`llama_set_embeddings_layer_inp`, src/models/qwen4exp.cpp `hc_stream_mean`) hands the drafter the plain mean over the 4
   streams of the residual entering the same blocks (= `L19, L23, L27, L31, L35 .res.after_ffn`, mean of the 4 streams). Tap A / tap B below. The drafter works much better with A.
2. The block attention is causal inside the block (`dflash.attention.causal = true`; llama.cpp calls `llama_set_causal_attn(ctx, true)` from that key), as the design says;
   the anchor row 0 is attended by rows 1..7. Sliding window 2048 on all five layers (`sliding_window_pattern` all true).
3. K and V of the drafter are held in an **F16** cache in llama.cpp (the design/Citron keep f32): the reference rounds like llama.cpp.
4. `ggml_top_k` returns the 16 candidates **unordered** and `draft_dflash2` takes `std::max_element` over them: ties between two exactly equal scores resolve by that
   order. The reference sorts candidates by descending logit (ties: lower id); the walk is otherwise the same code. At the noise floor the candidate sets differ in about a
   fifth of the rows (presumably at the 16th place; not checked row by row).
5. llama.cpp computes the head (and the top-k) for all 8 rows including the anchor row; only rows 1..7 are used. The reference (and the GPU design) skip row 0.
6. The speculative driver injects the target rows of the WHOLE verification window (also the rejected ones) and then `seq_rm`s everything from the new
   `n_past`: an injected row depends only on its own taps, so injecting only the committed rows gives the same state.
7. Defaults in llama.cpp: `p_min = 0` (no confidence cutoff), `draft.n_max = 3` for the common default, clamped to `block_size - 1 = 7`. All traces here use 7.
8. A pre-norm of the tap rows (`fc_norm`), a token norm, an embedding scale, a logit scale, soft-capping, d2t: this GGUF has none of them (checked by tensor list and metadata).

## Taps, captures, traces

- **Tap A** = `L{20,24,28,32,36}.hc_attn.x` of the target step of a position (the `x` of `hc_up`, f32 2048): what DESIGN/Citron/Strata describe.
- **Tap B** = `((s0 + s1) + s2 + s3) / 4` of `L{19,23,27,31,35}.res.after_ffn`: what llama.cpp's trunk capture produces (the residual entering blocks 20 ...).
- Both are concatenated per row as `[5][2048]` f32 (layer order 20, 24, 28, 32, 36), 40 KB per tap definition and position.

**d2cap** (`dflash2_trace.hpp`), little endian: header 40 bytes `"D2CAP001"`, u32 n_tok, n_prompt, n_rows, flags (bit 0: tap A present, bit 1: tap B present), n_tap = 5,
d = 2048, 2 reserved; then `i32 tokens[n_tok]` (prompt, then the greedy generation), `i32 greedy[n_rows]` (the target's argmax after row i; -1 for prompt rows without logits),
`f32 margin[n_rows]` (top-1 minus top-2 logit), `f32 tap_a[n_rows][5][2048]` if present, `f32 tap_b[n_rows][5][2048]` if present. Row i = the target while it processed `tokens[i]` at
position i; `n_rows = n_tok - 1`. Written by `rue-dflash2-capture` (CPU reference, ggml mode) and by `oracle_dflash2` (llama.cpp as the target; tap B only).

**d2trace-1** (jsonl, written by `rue-dflash2-accept --out`; the replay input for the policy), one JSON object per line, `t` = line type:
- `hdr`: `format`, `regime` (code, think, prose, edit, ...), `tap` (A or B), `drafter` (file), `capture`, `n_prompt`, `n_tok`, `props` (7), `stride`, `bins` (the 8 confidence bins' edges).
- `pos` (one per **anchor position** P, every P from n_prompt - 1 on): `pos`, `anchor` (token id at P), `prop[7]` (proposed tokens of rows 1..7), `conf[7]` (max softmax of the selector row = the
  confidence), `truth[7]` (the target's greedy tokens at P+1 .. P+7), `match` (length of the matching prefix = what a verification window accepts), `top1[7]` (candidate with the highest
  logit per row), `cand[7][16]` (the 16 candidate ids per row, descending logit). **A forecast depends only on the committed rows, so this table is exact for every policy**: a round of any
  policy is a step from anchor P to P + min(match, k) + 1 where k is the number of proposals it chose to verify (leading proposals with `conf >= cutoff`, or an adaptive width).
- `round` (the rounds of "verify every proposal above the cutoff c", for several c, in walk order): `cutoff`, `round`, `pos`, `proposed`, `accepted`, `regime`.
- `summary` (per cutoff: `rounds`, `tokens_per_round` = 1 + accepted per round, `proposals_per_round`, `accepted_share` = accepted / proposed), `bin` (acceptance by confidence bin: `tested`, `accepted`).

Replay recipe: read the `pos` lines into a dict by `pos`; start at `P = n_prompt - 1`; per round choose `k` from `conf[0..k)`, `acc = min(match, k)`, emit `acc + 1` tokens,
`P += acc + 1`; stop when `P` is not in the table. The traces are written by `rue-dflash2-accept` (`--out`).

## Commands

```
# on the box (tools/box run KEY -- '...'), after: BOX_CMAKE_ARGS='-DRUE_COMPONENTS=common,json,gguf,quant,tok,ref,draft -DRUE_ORACLE_LLAMACPP=$RUE_LLAMACPP' tools/box build KEY
rue-dflash2-capture --tokens $RUE_ORACLE/tok/code.request.ids.txt -n 420 --out traces/code.d2cap          # ~2 min
rue-dflash2-accept --capture traces/code.d2cap --drafter $RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf --tap A --regime code --out traces/code.A.Q8_0.jsonl
rue-dflash2-cost $RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
bash $RUE_SRC/tools/oracle/oracle_dflash2.sh                                                              # builds $RUE_DEV/oracle-build/oracle_dflash2
oracle_dflash2 --tokens $RUE_ORACLE/tok/code.request.ids.txt --gen 300 --drafter .../DFlash2-BF16.gguf --out oracle-out/code-BF16
RUE_DFLASH2_ORACLE=$RUE_DEV/oracle-out/code-BF16 rue_draft_dflash2_oracle_model_test                      # RUE_DFLASH2_VARIANT=Q8_0 for the other file
python3 -I src/draft/dflash2_report.py traces/*.jsonl ;  python3 -I src/draft/dflash2_shortlist.py --corpus IDS.txt traces/*.A.BF16.jsonl
```

## Results (measured 2026-12-13, CPU only)

### 1. Agreement with llama.cpp (the oracle)

llama.cpp b344b48 loads `Qwen4-35B-A3B-DFlash2-{BF16,Q8_0}.gguf` as they are (arch `dflash`, variant DFlash2; no converter), on the CPU, with the target as `ctx_other`.
`oracle_dflash2` replays the speculative loop of `examples/speculative-simple` with llama.cpp's own graphs (see its header) on the greedy text of the llama.cpp CPU target (tap B, which is what
llama.cpp gives its drafter); the reference is fed the very tap rows llama.cpp was fed, round by round (`dflash2_oracle_model_test`, 4 runs: code and think, both drafter files, 102-138 rounds, 714-966 proposal rows each).

- Up to the first BF16/Q8_0 activation rounding of the block rows the two agree at float level: `inp_g_embeddings` (fc + norm of the injected rows) rms-rel 1.4e-7 .. 2.8e-7; `noise_norm`, `attn_conv_in`
  (dynamic conv proj + conv), `Qcur`, `Kcur`, `Vcur` of layer 0 of the block: 7e-8 .. 1.4e-7 (asserted < 1e-6 by the test).
- Not bit-exact: the first difference is 1.5e-7 in the fused context vector `g` (summation order of the K = 10240 `fc` dot, not located further). BF16 / Q8_0 activation rounding is a discontinuous
  map, so a 1.5e-7 difference flips about 4e-5 of the roundings and each flip moves one input by 4e-3 relative: injected K/V differ 1.3e-5 (K) / 2.5e-5 (V) rms-rel, layer 0 output 1.5e-4,
  layer 4 4.7e-3, `result_norm` 4e-3 (BF16 file). **The expected "about 1e-4" is not reachable by any implementation that is not bit-identical in `fc`**; what can be shown is that the differences are
  exactly those of the noise floor: `rue-dflash2-noise` multiplies `g` of OUR drafter by (1 + 1.5e-7 u) and compares with the unperturbed one on the same captures:

| drafter, text (tap B) | proposals different: llama.cpp vs reference | noise floor of the reference against itself | candidate sets different (16th place) llama.cpp / noise | candidate logits mean abs diff llama.cpp / noise (max) |
|---|---|---|---|---|
| BF16 code | 12 of 714 (1.7 %) | 1.2 % | 22 % / 22 % | 0.031 / 0.031 (0.21 / 0.21) |
| BF16 think | 52 of 966 (5.4 %) | 3.1 % | 18 % / 20 % | 0.026 / 0.026 (0.18 / 0.16) |
| Q8_0 code | 44 of 735 (6.0 %) | 4.0 % | 36 % / 30 % | 0.065 / 0.059 (0.46 / 0.38) |
| Q8_0 think | 99 of 959 (10.3 %) | 9.3 % | 35 % / 31 % | 0.050 / 0.042 (0.31 / 0.29) |

  (noise floor: 60 anchors; the first BF16 code run, 40 anchors, gave 1.8 % / 24 % / 0.0312 / 0.206.) The logits are of size 10-20, so the largest difference is 1-2 % of the largest logit in the row. End to end:
  the reference replays llama.cpp's own run (its text, tap B, Q8_0 drafter) to 2.864 tokens per round against llama.cpp's own 2.810 (Q8_0) / 2.892 (BF16) with the same loop: same acceptance within noise.
  The test passes for all four runs with thresholds of twice the noise floor (stated in the test).

### 2. Acceptance on our model, greedy, the CPU reference as target (W5)

Tokens per round = 1 + accepted proposals, 7 proposals every round (no confidence cutoff), mean over rounds +- standard error; text = the reference's own greedy generation of the campaign prompt
(code: effort off, 420 tokens; think: effort high, 420 tokens; prose and edit: `dflash2_prompts/`, 420 and 495 tokens). Tap A = hc_mixed `x` (design, Citron, the GGUF's `target_feature`), tap B = llama.cpp's stream mean.

| text | rounds (A) | **A, Q8_0 drafter** | A, BF16 drafter | **B, Q8_0 drafter** | B, BF16 |
|---|---:|---:|---:|---:|---:|
| code | 72 | **5.79 +- 0.32** (68.5 % of the 7 proposals accepted) | 5.79 (68.5 %) | 3.82 +- 0.23 (40.2 %) | 3.82 |
| code, llama.cpp's greedy text (301 tokens; the two greedy texts split at generated token 75) | 65 | **4.54 +- 0.33** (50.5 %) | 4.54 | 2.76 +- 0.17 (25.1 %); llama.cpp itself: 2.89 / 2.81 (BF16 / Q8_0 drafter) | not run |
| think | 176 | **2.35 +- 0.13** (19.3 %) | 2.37 (19.5 %) | 2.05 +- 0.09 (15.0 %) | 2.04 |
| prose (essay) | 208 | 1.99 +- 0.08 (14.1 %) | 1.99 | 1.66 +- 0.06 (9.5 %) | not run |
| edit (rewrite of a 40-line file, copy heavy) | 67 | **7.30 +- 0.19** (90.0 %) | 7.41 (91.6 %) | 4.29 +- 0.22 (47.0 %) | not run |

- **Pass rule (>= 4.5 tokens per round on code with the right tap): met with tap A**: 5.79 on the reference's text, 4.54 on llama.cpp's text (Citron measured 5.07). The text matters as much as the drafter
  variant: two valid greedy continuations of the same prompt (they split where the target's top-2 are within float noise) give 5.8 and 4.5; both are about 70 rounds, so quote **4.5 - 5.8, centre about 5.1**.
  Think with A: 2.35 (pass rule >= 2.0; Citron 2.17). The pass rule is two-sided: with tap B code is 3.8 / 2.8 (below 4.5) and think 2.05.
- **The 2x disagreement is the tap.** A accepts 4.8 of 7 on code, B 2.8 (reference's text) or 1.8 (llama.cpp's text; AMD's CPU replay found 1.2 - 2.0 of 7). llama.cpp b344b48 feeds its DFlash2 drafter tap B
  and never reads the GGUF's `target_feature: hc_mixed`, so a llama.cpp based run of this drafter is a B run: that is why `--spec-type draft-dflash2` is worse there.
- Q8_0 drafter = BF16 drafter within noise on all five texts (|difference| <= 0.12 tokens per round, 0 on code); the Q8_0 file is the one to build the GPU kernels for.
- Per position and confidence calibration (tap A, Q8_0; `dflash2_report.py` prints all runs; every anchor, accepted at j given 1..j-1 accepted):

| text | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| code | 0.949 | 0.939 | 0.932 | 0.916 | 0.911 | 0.892 | 0.887 |
| think | 0.676 | 0.607 | 0.629 | 0.617 | 0.545 | 0.361 | 0.308 |
| prose | 0.558 | 0.468 | 0.389 | 0.286 | 0.250 | 0.333 | 0.000 |
| edit | 0.988 | 0.979 | 0.979 | 0.976 | 0.958 | 0.961 | 0.938 |

  Per-position acceptance on code is 0.89 - 0.95: the design's c = 0.89 (Citron) holds with tap A. Confidence is a calibrated predictor (code, A, Q8_0; accepted / tested by bin
  [0, .3) [.3, .5) [.5, .7) [.7, .8) [.8, .9) [.9, .95) [.95, .99) [.99, 1]: 0.27 / 0.34 / 0.56 / 0.68 / 0.72 / 0.89 / 0.94 / 1.00 with 11 / 70 / 126 / 76 / 99 / 90 / 227 / 1679 positions; think: 0.24 / 0.33 / 0.54 / 0.60 / 0.76 / 0.86 / 0.97 / 1.00).
  Verifying only the proposals with confidence above a cutoff c (tokens per round, proposals per round): code A c = 0.5: 5.64 (5.9), 0.7: 4.95 (4.6), 0.9: 4.24 (3.4); think A c = 0.5: 2.08 (1.8), 0.7: 1.75 (0.9); this is the exact
  replay of that policy (a forecast depends only on the committed rows). Citron's "71 % of proposals accepted" is the c = 0.5 - 0.6 region (79 - 86 %).
- Accepted proposals are never tested by anything but the target's greedy tokens: the loop assumes a verification window accepts the longest matching prefix (it does, for greedy, by the design's row-exactness rule).
  The reference's own greedy text is what plain decoding of the reference gives (the capture is a plain step-by-step run).

### 3. Cost drivers of the drafter (`rue-dflash2-cost`, bytes by tensor, 790 GB/s)

| per call | Q8_0 file | BF16 file |
|---|---:|---:|
| inject (any n <= 8 rows): fc + K/V projections | 28.3 MB (fc 22.3, wk 2.8, wv 2.8) = 0.036 ms | 52.8 MB = 0.067 ms |
| forecast without the head: q 22.3, o 22.3, gate/up/down 66.9 each, conv_proj 11.1, k/v 5.6, selector_hidden 1.0, norms 0.4 | 263.4 MB | 494.4 MB |
| forecast head: all 248,320 rows of the target's Q6_K output.weight (1,680 B each), 7 rows share the pass | 417.2 MB = 0.53 ms | 417.2 MB |
| selector tables, rows gathered (7 x 16 successor, 7 x 16 predecessor, anchor) | 0.12 MB | 0.12 MB |
| **total per round** (inject + forecast) | **0.90 ms** at 790 GB/s (708 MB; head 59 %) | 1.22 ms (964 MB) |
| head as a shortlist of 32,768 / 65,536 / 98,304 rows (55 / 110 / 165 MB) | total per round (inject + forecast) 0.44 / 0.51 / 0.58 ms | 0.76 / 0.83 / 0.90 ms |

(DESIGN 7.2 counts 284.5 MB without the head and 164 + 7 MB for a two-stage head: 0.60 ms; the full head makes the Q8_0 round 0.90 ms, a shortlist 0.44 - 0.58 ms.) llama.cpp also computes the head for the anchor row (8 rows instead of 7): not needed.

Shortlist statistic (`dflash2_shortlist.py`; traces of tap A, Q8_0, 4 texts; shortlist = ids counted in the traces of the OTHER texts plus two token-id corpora (the campaign's 37 K and 7.8 K token prompts), about 3,700
distinct ids, the remaining slots filled in id order (tokenizer ids follow merge rank): a pessimistic proxy for a list built from a large corpus). Share of the proposals of the walk outside the list /
of the ACCEPTED proposals outside / tokens per round if every accepted token outside the list were a miss (a lower bound), full = 5.79 / 2.35 / 1.99 / 7.30:

| text | 32,768 ids | 65,536 ids | 98,304 ids |
|---|---|---|---|
| code | 1.6 % / 1.3 % / 5.64 | 0.03 % / 0 / 5.79 | 0 / 0 / 5.79 |
| think | 4.2 % / 5.8 % / 2.28 | 1.7 % / 2.1 % / 2.34 | 0.10 % / 0.15 % / 2.35 |
| prose | 4.8 % / 7.1 % / 1.84 | 2.0 % / 2.8 % / 1.93 | 0.62 % / 1.8 % / 1.96 |
| edit | 4.2 % / 4.4 % / 6.79 | 3.1 % / 3.2 % / 6.89 | 0 / 0 / 7.30 |

(the top-16 candidates outside the list: 0.1 - 8.5 %). At 98 K ids at most 1.5 % of the tokens per round is lost on these four texts (prose); 32 K costs 3 - 8 %, 65 K up to 6 % (edit).

### 4. Files the tools write

In the study these were `traces/{code,think,prose,edit,codellama}.d2cap` (captures; codellama = the reference run teacher-forced on llama.cpp's greedy text), `traces/REGIME.TAP.DRAFTER.jsonl` (d2trace-1: code, think A/B x BF16/Q8_0;
prose, edit, codellama A Q8_0 + BF16 and B Q8_0; `oracle-code.B.Q8_0.jsonl` = the reference replaying llama.cpp's run), `oracle-out/{code,think}-{BF16,Q8_0}/` (oracle runs: capture.d2cap, rounds.jsonl, layers/),
`oracle-build/oracle_dflash2`, `prompts/`, `corpus/`. Peak resident memory: capture (CPU target, ggml mode) 8.7 GB including the mapped weights, accept 0.8 GB. Time: capture 1 - 3 min per text (3.7 - 7.9 tok/s),
accept 20 - 40 s per text with the Q8_0 drafter, 2.5 - 3.5 min with BF16 (the BF16 dot is emulated), oracle 45 s.

### 5. Not verified / open

- Bit-exactness against llama.cpp (see 1); the exact source of the 1.5e-7 in `fc` is not located. The GPU kernels need their own parity test against this reference with a tolerance of this noise floor, not 1e-4.
- Acceptance numbers rest on one greedy text per prompt (65 - 208 rounds): standard errors above, and the code number moves by 1.2 tokens per round between the two greedy texts. The campaign's code and think texts of the
  GPU engine will differ again (+-0.5 is the honest band). Tap B rows of prose/edit/codellama were run with the Q8_0 drafter only; the thinking-off/high prompts only (no `low` effort, no 8K / 37K context: the
  window of 2,048 and the QSA sparse trunk layers were not exercised; the reference as target would take hours).
- The reference rounds K/V to F16 like llama.cpp (`Dflash2Options::kv_f16`); the GPU design may hold them differently: the effect on acceptance was not measured.
- `dflash2_shortlist.py` is a statistic with a small corpus; a real frequency list needs a large text sample.
- llama.cpp walks its unordered candidate list with `max_element`, the reference a sorted one: exact score ties would resolve differently (not examined).

