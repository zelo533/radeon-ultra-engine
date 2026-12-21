# m5n: context up to 131072 tokens (and 262144 measured)

Task (2026-12-19): rue serve and rue-ncgpu run m5n at up to 131072 tokens, correct and fast; measure 262144 and report
whether it is worth enabling (not enabled beyond 131072 without asking).
Branch m5n/ctx (from m5n/spec 4f98396). Card: RX 7900 XT at the standing setting (1,300 MHz memory clock, -150 mV), RADV 26.3.1.
Model m5n-abl-q8-mxfp4.gguf. All numbers below were measured on the box through the job queue unless marked otherwise.

## 1. What changed

| where | change |
|---|---|
| `src/nc/nc_core.cpp` | context 2 .. 262144 (`kMaxCtx`; was 32768). The prefill indexer scores (`P_score`, one row of n_ctx floats per column) are computed and selected in slabs of at most 128 MiB (`kScoreSlabBytes`): 2048 columns per slab at 16K (unchanged), 256 at 128K, 128 at 256K. Before, `P_score` was pb x n_ctx x 4 bytes = 1 GiB at 128K. `debug_idx_check` (bit-exact check of the indexer scores and the top-2048 against `ref::nc`, prefill slab columns and the decode step) and `debug_idx_bench` (time per decode score / select dispatch). |
| `src/nc/nc.cpp` | served cap 131072 (was 16384), `RUE_M5N_CTX` sets the cap (at most 262144); a larger `--ctx` is clamped with a message. |
| `src/cli/cli_common.cpp` (shared) | `--ctx` default 131072 for Mistral 5 Nano (qwen4 keeps 65536), help line. |
| `src/kernels/glsl/nc_idx_select.comp` | faster top-2048 for long columns (section 4). Same results (parity 102/102, real-model checks bit-equal). |
| `src/kernels/defs/nc_idx_select.cpp` | parity shapes 4097 .. 262144, kinds `decoy` / `hidden` that force the two fallbacks. |
| `src/nc/nc_gpu_tool.cpp` | `rue-ncgpu idx --positions P,...` (exactness + prefill time per checkpoint, `RUE_M5N_IDXBENCH=1` adds the dispatch timing); `taps --fill P` (prefill P positions, dump from P on). |
| `src/nc/nc_spec_bench.cpp` | long prompts `lprose` / `lcode` read from `$RUE_M5N_LONG_DIR/{prose,code}.txt` (only with `--only`). |

Not a cap: `vk::Recorder::Options{..., 16384, ...}` is the timestamp query pool (profiling is off). Checked and left alone: the
verify window's room (`min(k, max_tokens - made - 1, n_ctx - pos - 1)`), `W_score` (8 x n_ctx floats, 4 MiB at 128K), the
32-bit offsets of `RUE_PTR` (every per-dispatch offset stays below 4 GiB with the 128 MiB slabs), the old select kernel's candidate
buffer `ck/ci[1024]` (one window of 1024 cells at most) and its heap replay (bounded loops, any n): correct at any n, only slow
(the new kernel keeps the heap replay for ties at the threshold, section 4). There is no 32768 cap in
`nc_idx_select` (that one belongs to qwen4's `idx_select`).

## 2. Memory

MQA caches per cell: K 512 B + V 512 B + indexer key 256 B per MQA layer, 8 layers = 10 KiB per token (1.25 GiB at 131072).
They come out of the VRAM expert cache. Expert slots in VRAM (of 28 x 512 = 14336; 3.34 MB each), from the engine's describe line:

| --ctx | state + scratch | VRAM expert slots | host tier | cold (read from the file) |
|---:|---:|---:|---:|---:|
| 16384 | 1.85 GB | 4320 (14.44 GB) | 9001 | 1015 |
| 32768 | 1.85 GB | 4320 | 9001 | 1015 |
| 65536 | 2.92 GB | 3999 (13.37 GB) | 9001 | 1336 |
| 131072 | 2.92 GB | 3999 (13.37 GB) | 9001 | 1336 |
| 262144 | 5.07 GB | 3356 (11.22 GB) | 9001 | 1979 |

The caches are bump-allocated in the 1 GiB weight arenas, so the context costs VRAM in 1 GiB steps: 32768 costs the same as 16384
and 65536 the same as 131072. Device-local heap use 20.89 GB in every case; host heap 30.30 GB (the host tier); process RSS peak
1.65 GiB at 131072 and at 262144 (rss.py, RUSAGE_CHILDREN).

## 3. Correctness

### 3.1 Indexer exactness on the real model (card against `ref::nc`, bit for bit)

`rue-ncgpu idx`: at each checkpoint the prompt is prefilled to P-1, six columns of the last prefill slab are checked (indexer
scores recomputed on the host from the card's q / weights / key cache, bitwise; the top-2048 against `ref::nc::top_k`), then one
decode step and the same check of the decode column.

| run | text | checkpoints | result |
|---|---|---|---|
| ctx 131072, old select kernel | War and Peace, 169474 tokens | 8192, 32768, 65536, 131000 | all equal |
| ctx 262144, old select kernel | prose + code (382K tokens) | 16384, 32768, 65536, 131072, 196608, 262000 | all equal |
| ctx 262144, new select kernel | the same | the same | all equal |

Every checked column took the scan path (no tie at the 2048th score); the heap replay never triggered on real text.

### 3.2 Against llama.cpp CPU (oracle_logits, batch mode, same GGUF), card taps on the step path

The card prefills the first N - 4000 positions with the production prefill (`taps --fill`), then steps and dumps the last 4000
(8K: all positions stepped). The oracle took 113 s (8K), 475 s (32K) and 3,212 s (130K, peak RSS 50.7 GB) on the box's CPU.

| prompt | positions compared | top-1 differs | ref gap at the differences | mean KL | max KL | top-1 agreement |
|---|---|---|---|---:|---:|---:|
| prose 8000 | 0..2047 (dense attention) | 46 / 2048 (2.25 %) | median 0.218, max 1.45 | | | |
| prose 8000 | 2048..7999 (sparse) | 146 / 5952 (2.45 %) | median 0.058, max 0.72 | | | |
| prose 8000 | all 8000 | 192 | | 0.00372 | 0.387 | 97.60 % |
| prose 32000 | last 4000 (28000..31999) | 95 (2.38 %) | median 0.047, max 0.466 | 0.00162 | 0.126 | 97.62 % |
| prose 130000 | last 4000 (126000..129999) | 79 (1.98 %) | median 0.043, max 0.582 | 0.00167 | 0.247 | 98.02 % |

The disagreement rate is the same in the dense region (code that existed before this branch) as in the sparse region and does not
grow with the position: it is the engine's arithmetic against ggml's, not a long-context effect. Mean KL is inside the proposed
release gate (DESIGN.md: KL <= 0.01); top-1 97.6 % is just under its proposed 98 % at every length, also at 8K.

### 3.3 Greedy continuations, 64 tokens: llama.cpp Vulkan (`-ot exps=CPU`) against the card (prefill path, `--draft none`)

| prompt | result | logit gap at the divergence (llama / card) |
|---|---|---|
| prose 8000 | same up to token 24 | 0.040 / 0.036 |
| code 8000 | same up to token 48 | 0.017 / 0.024 |
| prose 32000 | 64 / 64 identical | |
| prose 130000 | same up to token 27 | 0.0041 / 0.0425 |

Every divergence is a near-tie flip (top-2 gap under 0.05).

### 3.4 Needle test (rue serve, --ctx 131072, chat completion, reasoning_effort low, max_tokens 1200)

Four facts planted in one War and Peace excerpt of about 119,160 tokens (one request per needle, the others absent):

| needle | depth | answer | prompt read | decode |
|---|---:|---|---:|---:|
| violet: MAGENTA-PELICAN-4471 | 2 % | found | 466 tok/s (257 s) | 54.5 tok/s |
| copper: QUIET-RIVER-9083 | 25 % | found | 468 tok/s | 57.7 tok/s |
| amber: NORTH-LANTERN-2256 | 50 % | found | 469 tok/s | 43.1 tok/s |
| cobalt: SILVER-OTTER-7319 | 90 % | found | 468 tok/s | 54.2 tok/s |

(The serve decode rates include the reasoning tokens and the end of the request; they are not a speed measurement.)

### 3.5 rue serve

`rue serve --backend gpu` without `--ctx`: "engine gpu-nc ready in 21.8 s, context 131072 tokens", `/v1/models` reports
`context_length` 131072; `--ctx 32768` gives 32768; `--ctx 300000` prints "m5n: context 300000 is above the cap of 131072 tokens
(RUE_M5N_CTX sets the cap, at most 262144): using 131072". A short chat request answered in all three.

## 4. The top-2048 select at long context (`nc_idx_select`)

Decode runs one select per MQA layer (8 per token) as a single workgroup of 1024 threads; its cost grew with the position. The
indexer score dispatch reads the whole indexer key cache (256 B per cell per layer: 32 MiB at 128K) and is close to the memory
bandwidth (45 us at 131072 = ~740 GB/s), so it was left alone.

| version | how | 16K | 32K | 64K | 128K | 196K | 262K |
|---|---|---:|---:|---:|---:|---:|---:|
| m5n/spec (before) | 3 radix passes over the column + scan (2 reads) = 5 reads | 30.8 | 71.5 | 131.4 | 227.9 | 309.2 | 521.7 |
| this branch | 4096 samples -> bound L (2 radix passes in shared memory); 1 read puts the cells >= L (about 1.3 to 1.7 x 2048) into shared memory; 3 radix passes and the ascending set (counting sort by cell bins) in shared memory | 27.7 | 33.4 | 44.0 | 62.2 | 85.2 | 103.1 |

(us per dispatch, decode column of the last MQA layer, real model, `rue-ncgpu idx` with `RUE_M5N_IDXBENCH=1`, 200 back-to-back
dispatches each separated by a barrier; the score dispatch at the same positions: 14, 19, 29, 47, 64, 79 us.) rue-kbench, warm
cache, random scores: 9.8 / 15.9 / 25.7 / 38.9 / 63.3 us at n = 4K / 16K / 64K / 128K / 256K. At 128K the select went from about
1.8 ms to 0.5 ms per token (8 layers).

When the sample is off (fewer than 2048 or more than 4096 cells >= L) the kernel falls back to radix passes over the column (with L
when there are too many candidates, without it when there are too few). The parity kinds `decoy` and `hidden` force the two
fallbacks at n = 131072; ties at the threshold still go to the exact heap replay (unchanged). Parity: 102 runs, 0 failed (n from 1
to 262144, both modes, six data kinds). Two variants with 4 or 8 loads in flight per thread were measured (4-12 % faster at
n >= 131072, slower below 40000) and not kept.

## 5. Speed (rue-ncgpu spec, greedy, 256 tokens, 3 repetitions interleaved, medians; standing card setting)

`rue-ncgpu spec --only lprose|lcode --sizes 16000,32000,64000,128000 --configs none,ladder:16-7 -n 256 --repeat 3 --ctx 131072`.
lprose = "summarise the last chapter" after a War and Peace excerpt (no copy matches: the copy drafter never fires);
lcode = "repeat the last 80 lines exactly" after this repository's sources (long copy matches). Every repetition prefills the
prompt again (the recurrent state cannot be rewound), configurations interleaved per prompt. Drafted and plain text identical
in every run (hash), and the same over repetitions.

| prompt | tokens | read (s) | read (tok/s) | decode plain (tok/s) | decode copy-drafted (tok/s) | drafts accepted |
|---|---:|---:|---:|---:|---:|---|
| prose 16K | 15,961 | 32.5 | 491 | 73.8 | 76.3 | none drafted |
| prose 32K | 32,096 | 65.2 | 492 | 74.0 | 75.2 | none drafted |
| prose 64K | 63,652 | 130.8 | 487 | 75.4 | 76.0 | none drafted |
| prose 128K | 127,428 | 267.8 | 476 | 71.6 (135 tokens, end of turn) | 71.3 | none drafted |
| code 16K | 16,308 | 38.1 | 429 | 59.2 | 59.7 | 42 drafted, 71 % |
| code 32K | 32,252 | 77.3 | 418 | 61.8 | 82.5 (+34 %) | 96 % |
| code 64K | 64,124 | 155.4 | 413 | 69.6 | 117.6 (+69 %) | 100 % |
| code 128K | 124,540 | 306.0 | 407 | 61.5 (spread 14 %) | 100.6 (+64 %) | 100 % |

Reading a full 128K prompt takes 4.5 min (prose) to 5.1 min (code); prompt reading slows by 3 % (prose) and 5 % (code) from 16K
to 128K. Plain decode does not fall with the position beyond the text's own variation (prose 128K -3 % against 16K, code +4 %):
the indexer costs about 0.9 ms of a 14 ms token at 128K (8 x (47 us score + 62 us select)); with the old select it would have
been 2.2 ms.

**What the 128K context costs at short prompts** (same 16K prompts, `--ctx 16640` = 4320 VRAM expert slots against 3999):

| prompt | ctx 16640 plain / copy | ctx 131072 plain / copy | loss |
|---|---|---|---|
| prose 16K | 76.0 / 78.0 | 73.8 / 76.3 | -2.9 % / -2.2 % |
| code 16K | 63.2 / 64.1 | 59.2 / 59.7 | -6.3 % / -6.9 % |

Memory in these runs: device-local heap 20.89 GB, host heap 30.30 GB (the pinned host expert tier), process RSS peak 1.65 GiB,
at every context. (The ladder runs of the prose prompts are 2-3 % faster than the plain runs with nothing drafted: they run
second on the same prompt; the same order effect shows at ctx 16640.)

## 6. 256K (`RUE_M5N_CTX=262144 --ctx 262144`; not enabled by default)

It fits: the MQA and indexer caches take 2.5 GiB (state+scratch 5.07 GB), the expert cache shrinks to 3356 VRAM slots (11.22 GB,
1979 experts read from the host tier) against 3999 at 128K.

| | 128K (ctx 131072) | 256K (ctx 262144) |
|---|---|---|
| VRAM expert slots | 3999 | 3356 (-16 %) |
| prose prompt read | 127,428 in 268 s (476 tok/s) | 250,497 in 578 s (434 tok/s): 9.6 min |
| plain decode at the end of the prompt (prose) | 71.6 tok/s | 65.0 tok/s (82 tokens, end of turn; step 15.2 ms) |
| copy-drafted decode (prose, nothing drafted) | 71.3 | 63.3 |
| 16K prose prompt, plain / copy (ctx 16640: 76.0 / 78.0) | 73.8 / 76.3 | 69.7 / 72.9 (-8 % / -7 % against ctx 16640) |
| 16K code prompt, plain / copy (ctx 16640: 63.2 / 64.1) | 59.2 / 59.7 | 52.3 / 52.5 (-17 % / -18 %) |
| 16K code prompt read | 38.1 s | 45.1-46.4 s |
| decode select / score per MQA layer | 62 / 47 us | 103 / 79 us (~1.5 ms per token for 8 layers) |
| exact top-2048 against the CPU reference | equal at 131072 | equal at 196608 and 262000 |
| needle (rue serve, 248,037-token prompt) | 4 of 4 at ~119K | 2 of 2 (depth 2 % and 50 %) |

The CPU llama.cpp comparison was not run at 256K (the 130K run took 54 min and 50.7 GB of host RAM; 256K would need about twice
both). Prefill at 256K: one 128 MiB score slab holds 128 columns, the select of the last chunk runs at n = 262144.

**Verdict: not worth enabling by default.** 256K works (exact selections, needles found, 434 tok/s reading), but the allocation
alone costs every request 7-18 % of decode speed against a small context and 6-12 % against 128K, because 643 more experts come
from host memory; short and medium requests are the common case. Keep it behind `RUE_M5N_CTX=262144` (plus `--ctx 262144`) for
whoever needs it; enabling it in serve waits for the owner.

## 7. Serve default: 131072

`rue serve` and the other CLI tools default to `--ctx 131072` for Mistral 5 Nano (qwen4 keeps 65536); `--ctx N` picks a smaller
window and gets the bigger expert cache back (only in 1 GiB steps: 16K and 32K get 4320 slots, 64K and 128K 3999). The price of
the 128K default at short prompts is 3 % (prose) to 6-7 % (code) of decode speed against `--ctx 16640` (section 5); at long
prompts there is no other choice. Plain decode stays at 62-75 tok/s from 16K to 128K, copy drafting gives +34 to +69 % on
repeat-heavy code beyond 32K, a full 128K prompt reads in 4.5-5 min. Someone who only runs short chats and wants the last 3-7 %
can set `--ctx 32768`.

Not done, possible next step: allocate the MQA caches at their exact size instead of out of 1 GiB arena chunks, so contexts below
128K (64K especially) keep up to ~1 GB more experts in VRAM.
