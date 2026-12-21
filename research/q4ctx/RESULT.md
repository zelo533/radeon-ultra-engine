# q4ctx: qwen4 at a context of 131,072 tokens (branch `q4/ctx128`, from `release/v1.2.0` = 2228fac)

Task (owner, 2026-12-19): give qwen4 131,072 tokens of context without loss of intelligence. Option 1 (the default): keep the f16 attention cache, find the room elsewhere. Option 2 (opt-in): compressed,
rotated caches (`--kv q8 | q8q4 | nvfp4`). Card: RX 7900 XT 20 GB (20,464 MiB), Mesa RADV 26.3.1, the standing card setting (1,300 MHz memory clock, -150 mV), model file
`Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S`. Every number was measured on the box through the job queue (scripts and logs: `research/q4ctx/in/`, `dev/q4ctx/runs/` on the box); where a figure is not a
measurement it says so. "v1.2.0" is `dev/v120/build` on the box, built from 2228fac.

## 0. Summary

Answer to the task, in one place (details and numbers below):

* **131,072 tokens with the f16 cache works and is the default behaviour of `--ctx 131072`.** Below 65,536 nothing changes (same plans, bench hash `e3bc162ed7275c33`, all eight server hashes under all four draft modes equal v1.2.0's). Indexer exact against its CPU reference up to position 131,000; needles at 2/25/50/90 % of 118,000 tokens 8/8; unit tests 20/20; card suites all passed (once a ctest bug of the kv8 branch that split `;` arguments was fixed).
* **The memory did not come from aliasing** (the workspace is already packed; the drafters' scratch is megabytes) **but from a bug**: the sequence state's arena set allocated its last 2 GiB arena whole (4,191.6 MiB instead of 2,742.6 MiB at 131,072). With that fixed, `--draft none` fits with 1,090 MiB free and `--draft mtp/auto` fit with a prompt-read chunk of 2,048 (520 MiB free).
* **Both drafters do not fit with f16 at 131,072**: 31 MiB more than the card has at a chunk of 2,048 (543 MiB more than the 512 MiB reserve allows), 716 MiB at 4,096; they fit physically only at a chunk of 512 (-38 % reading, other float order). So `--draft auto` at 131,072 drafts with MTP + copy (code 541 tok/s against 624 with both at 65,536; thinking text the same). Both drafters are fine up to about 98,304 cells, and at 131,072 with `--kv q8`.
* A chunk of 2,048 reads 5 % slower and its float order differs from 4,096's (the text differs at some long depths); `--draft none` and every context up to 65,536 keep 4,096.
* **Option 2** (opt-in, not default): `q8` rotated passes (needles 8/8, KL at the noise floor, 928 against 911 questions right); `q8q4` no loss shown (907, KL 1.4 x floor); `nvfp4` does not pass (KL 1.6 x floor, reasoning questions -24 of 598, p 0.017 post hoc). The rotation alone is lossless in practice.

## 1. What changed

| area | change | files |
|---|---|---|
| context limit | the GPU engine serves up to 131,072 cells in every cache format (was 65,536 with f16): `idx_select` runs with 32 scores per thread above 16,384 blocks (its shader already supported 32; the decode and draft-block plans were wired to 16), below that exactly the plans of v1.2.0 | `src/engine/decode_plan.cpp`, `mtp_plan.cpp`, `gpu_core.cpp`, `kv_cache.cpp/hpp` |
| memory: sequence state | **the arena set of the sequence state allocated its last arena whole**: at 131,072 cells the K / V cells and pooled keys need 2.6 GiB, the set allocated two arenas of 2 GiB (4,191.6 MiB on the card, 1.45 GiB of it never used). `ArenaSet::Options::expect` makes the last arena as large as what is still to come: **2,742.6 MiB** | `src/vk/memory.hpp/cpp`, `src/engine/state.cpp` |
| memory: prompt-read workspace | above 65,536 cells the chunk is the first of (4,096, DFlash2), (2,048, DFlash2), (4,096, no DFlash2), (2,048, no DFlash2) that fits beside the drafters; the indexer score groups are 512 rows (the buffer keeps its 64 MiB); the drafters check the room before they allocate and are refused with the reason instead of spilling into host memory (a plain `Arena` does not look at the budget: a full card silently spills) | `src/engine/gpu_prefill.cpp/hpp`, `gpu_core.cpp/hpp`, `gpu_engine.cpp`, `mtp_drafter.cpp`, `dflash2_drafter.cpp` |
| Option 2 | `--kv f16 \| q8 \| q8q4 \| nvfp4` (+ `-norot` / `-rot`): formats, layouts, quantisers, the Walsh-Hadamard rotation (CPU twin `src/kernels/support/kv_fmt.hpp`, shaders `kv_fmt.glsl`, `kv_fmt_w.glsl`; `attn_prep`, `attn_part`, `attn_merge`, `pf_kv`, `pf_attn2` take spec constants 16 K format, 17 V format, 18 rotation; unset = the v1.2.0 pipelines). Built on the 18 commits of `tune/kv8` (cherry-picked) | `src/kernels/**`, `src/engine/kv_cache.*`, `state.*`, `mtp_state.*`, `prefill_plan.cpp` |
| tools | `rue-prefillparity --mode idxcheck` (indexer against its CPU reference on real text), `rue-iq` (the multiple-choice test with a long text read once), `rue-kvab --kv --control --cellstats` | `src/engine/*_main.cpp`, `kv_ab_test.cpp`, `gpu_prefill_parity.cpp` |
| tests | the 131,072-cell tests with the f16 cache (`gpu_kv128k_*`), consistency tests of the rotated formats (`kvf_*`), the engine unit test of the formats; **the `add_test` wrapper that the kv8 branch added split every argument that contains a `;`** (`--cases "a,b;c,d"`): 6 existing card tests failed at once (0.00 s) with it; fixed | `src/engine/CMakeLists.txt`, `engine_unit_test.cpp` |

Files shared with the m5n code path (the branch `m5n/ctx` changed the same lines or files; a merge needs a hand): `src/cli/cli_common.cpp` (the `--ctx` / `--kv` help text and the `--kv` check), `src/engine/api.hpp`
(`EngineOptions::kv`, the `context` comment), `src/engine/gpu_core.cpp/hpp`, `gpu_engine.cpp`, `src/cli/serve_cmd.cpp`, `generate_cmd.cpp` (the option name list). Nothing under `src/server/` and nothing of `src/nc/`.

## 2. Memory (f16 cache; card 20,464 MiB; every "used" figure includes 281 MiB of another process on the card; free = 20,464 - peak)

What the owner's arithmetic missed and what it found. The facts first:

* **The prompt-read workspace is already packed**: 1,401 MiB at a chunk of 4,096 (both drafters: 1,399 MiB at 131,072 cells) against a peak of live buffers of 1,399 MiB (`RUE_WS_DUMP`: total = peak live; `RUE_WS_PACK=1`,
  four packing orders, finds nothing). Nothing can be aliased with the drafters' scratch: the drafters' plans take 0.1 to 6 MiB; what they hold is weights (MTP block + shortlist 0.72 GiB, 1,168 MiB with its plans and state at
  131,072 cells; DFlash2 584 MiB + 79 MiB of tap arrays at a chunk of 2,048). The largest buffers of the workspace (chunk 4,096, no drafters, 1,261 MiB): `moe.out` 256 MiB, `gdn.raw` 192, `qraw` 128, `ple.key` 128, `R` 128, `R2` 128.
* The sequence state per cell is 20.9 KB (K and V, 10 layers, f16, plus the pooled keys): 1,422.6 MiB at 65,536 cells, **2,742.6 MiB at 131,072** (+1,320 MiB), the draft block's own cache +132 MiB. The state of the unmodified
  plan at 131,072 cells was 4,191.6 MiB because of the arena that was allocated whole (section 1): 1.4 GiB were free to take, which is all the room the owner's estimate (+1.3 GiB) saw.
* v1.2.0 at 65,536 with both drafters leaves 613 MiB (measured: peak 19,853 MiB used). The card keeps `RUE_VRAM_RESERVE_MIB` = 512 MiB free for others in everything that checks (weights, sequence state); the optional parts
  (a drafter, the larger chunk) count at most 256 MiB of it.

| `--ctx` | `--draft` | prompt-read chunk | state | workspace | drafters on the card | used idle / peak (MiB) | free at peak | prompt read (60,523 tokens) | decode (that answer) |
|---:|---|---:|---:|---:|---|---:|---:|---:|---:|
| 65,536 | auto (v1.2.0 build = this build) | 4,096 | 1,422.6 | 1,401 | MTP + DFlash2 | 19,738 / 19,851 | 613 | 5,789 tok/s | 392 tok/s |
| 98,304 | auto | 2,048 | 2,082.6 | 733 | MTP + DFlash2 | 19,772 / 19,882 | 582 | 5,488 | 385 |
| 131,072 | none | 4,096 | 2,742.6 | 1,261 | none | 19,256 / 19,374 | 1,090 | 5,827 | 258 |
| 131,072 | dflash2 | 2,048 | 2,742.6 | 748 | DFlash2 | 19,506 / 19,619 | 845 | 5,606 | 327 |
| 131,072 | mtp | 2,048 | 2,742.6 | 669 | MTP | 19,832 / 19,944 | 520 | 5,495 | 402 |
| 131,072 | auto | 2,048 | 2,742.6 | 669 | **MTP only** (DFlash2 does not fit) | 19,832 / 19,947 | 517 | 5,482 | 384 |
| 131,072 | auto, chunk 4,096 forced (`RUE_PREFILL_CHUNK`) | 4,096 | 2,742.6 | 1,399 | **neither** (372 MiB available, MTP needs 1,008) | 19,580 / 19,689 | | 5,889 | 256 |
| 131,072 | auto, unfixed arena set (what the first build did) | 4,096 | **4,191.6** | 1,399 | both loaded, **card full**, spilling | 20,456 (card) | 0 | not completed | |

**Both drafters with the f16 cache at 131,072 cells do not fit.** What is missing (peaks, 20,464 MiB card, 512 MiB reserve, of which 256 MiB count for the optional parts): MTP + DFlash2 at a chunk of 2,048 need 19,832 - 669 + 748 + 584 = about
20,495 MiB used, **31 MiB more than the card has (543 MiB more than the reserve allows)**; at a chunk of 4,096 about 21,180 MiB, **716 MiB more than the card has (1.2 GiB more than the reserve allows)**. They fit physically only at a chunk of
512 (measured with `RUE_VRAM_RESERVE_MIB=400`: 20,121 MiB peak, 343 MiB free): 3,634 tokens per second (-38 %) and a text that differs from the chunk-2,048 text. The options, in the order the engine takes them:
(1) both drafters up to about 100,000 cells (98,304: both fit at a chunk of 2,048); (2) at 131,072 cells MTP + copy with a chunk of 2,048 (what `--draft auto` does: code 541 tok/s at 131,072 against 624 at 65,536, thinking text
360 against 357; reading -5 %); (3) DFlash2 alone (code 630); (4) `--draft none` with the full chunk; (5) a compressed cache (section 4): with `q8` both drafters load at 131,072 (chunk 2,048), with `q8q4` and `nvfp4` both at the full chunk of 4,096.

The chunk is not free of float order: **a chunk of 2,048 is not bit-identical to one of 4,096** (they cut the recurrent state at other rows; `rue-prefillparity --mode chunks` says so too), which shows on long prompts: the greedy answer after 80,000 or 100,000
tokens differs between chunks 4,096 and 2,048 (1,024 = 2,048 at both depths; 3,072 = 4,096 at 100,000 and = 2,048 at 80,000), the answer after 130,700 tokens and the eight benchmark prompts (up to 60,523 tokens) are equal. Every chunk is
deterministic run to run. So with drafters at a context above 65,536 the prompt read is a different (equally valid) float order than v1.2.0's, while `--draft none` and every context up to 65,536 read exactly as v1.2.0 does.

## 3. Option 1 gates (f16 cache)

| gate | result |
|---|---|
| 1. bench and serve hashes | **PASS.** `rue-gpuparity --mode bench`: `e3bc162ed7275c33` for this build and for v1.2.0 (282.8 tok/s both). Server hashes, greedy and sampled (seed 7), under `--draft none / mtp / dflash2 / auto`, at `--ctx 65536` **and** `--ctx 131072`: code `4e902ff4bf`, think `056a6a3ef5` (sampled `644a2c01c0`, `c22b79df62`), edit8k `f2261a1934`, ctx40k `21cc7ff84e`, ctx5k `e3e5a31e5f`, ctx60k `ae9591c540`: **every hash equals the one of v1.2.0** (`g1-hashes.sh`, RESULT: PASS). Also with `RUE_PREFILL_CHUNK` 2,048 (edit8k, ctx40k, ctx5k, ctx60k) and 1,024 (edit8k, ctx40k) at 131,072. Caveat: a chunk other than 4,096 changes the float order, so the equal hashes of those runs are 6 prompts without a flipped token, not a proof (section 2: at 80,000 and 100,000 tokens the text differs between chunks 4,096 and 2,048). Bit-for-bit means: `--ctx` <= 65,536, or `--draft none` / `copy`, which keep the chunk of 4,096. |
| 2. indexer against its CPU reference on real text | **PASS.** `rue-prefillparity --mode idxcheck` (War and Peace, last attention layer, prompt read in chunks, then one decode step at the position): at 2,100, 8,192, 16,384, 32,768, 65,532 (EPT 16), 65,536, 65,540, 98,304, 131,000 (EPT 32) the selection equals the exact CPU top-512 of the card's own scores (0 of 512 ids differ, ties to the lower index), the scores are within 0.01 of the tolerance of the double-precision recomputation (6e-6 of the sum of the terms; 0 of up to 32,750 outside), and the selection equals the top-512 of the double-precision scores (0 blocks differ). Not checked: the other nine attention layers (only the last layer's buffers survive a step), the prefill's matrix-core scoring at long positions (its kernel parity test is the older one, 37,000 cells; end to end it is what the needles read). |
| 3. needles through `rue serve --ctx 131072` | **PASS, f16 8 of 8.** A 118,000-token text (War and Peace) with a planted fact at 2, 25, 50, 90 % (one request per fact, the other facts absent: all found), and all four in one text with one question for the four codes (4 of 4). 118,017 prompt tokens read in 21 s (5,600 tok/s). `needle.py`, `g3-needle.sh`. |
| 4. speed and VRAM | in the table below: v1.2.0 and this build are the same within noise at 16K, 32K, 60K; the 131,072 context costs reading 5 % (chunk 2,048 with drafters) and code drafting 13 % at 131,072 (MTP without DFlash2), nothing else. |
| 5. intelligence | f16 at 100,000 tokens of text in front of every question: 911 of 1,227 right; v1.2.0-equivalent short context 908 (the Strata reference of the owner: 898); the same text read by decode steps (the float-order control) 921 (+10, McNemar p = 0.32). Section 4 has every format. A `rue serve` run of the same test is `g9-iqserve.sh` (no log-probabilities in `rue serve`: the test of this section is `rue-iq`, in process). |
| 6. unit tests, card suites | `ctest -L unit`: 20 of 20 (420 s). Card suites `^(gpu_decode\|qa\|round\|mtp\|dflash2\|window)`: **35 of 35 PASS** (1,023 s). Prefill / kernel (11): 10 passed, the 11th (`gpu_prefill_switches`) failed at once because of the ctest `;` splitting bug (fixed) and then passed with the rest of its kind. Poison suites `^gpu_pfpoison` (19): 14 passed, 5 failed at 0.00 s for the same reason and passed after the fix (`gpu_pfpoison_snap`, `draft`, `chain`, `chunkcap`, `lifetime`, 6 of 6 with `gpu_prefill_switches`, 325 s). Together the 65 + 4 tests of the gate: every one passed once its command line was right. The 131,072-cell tests with the f16 cache (`gpu_kv128k_window_p70000`, `_p131000`, `_p131000_poison`: windows bit for bit against plain steps; `gpu_kv128k_pfpoison`: the 131,000-token read under poison patterns): **4 of 4** (1,459 s). |
| 7. drafting equals plain decode at long positions | **PASS at the same chunk.** `draft_eq.py`, greedy, 240 tokens, ctx 131,072 f16: with 100,000 tokens of text in front, `--draft mtp`, `dflash2` and `auto` (chunk 2,048) give sha1 `0d8890ec0583`, and so does `--draft none` with `RUE_PREFILL_CHUNK=2048` (and 1,024); `--draft none` with its own chunk of 4,096 gives `dcd4284bc5a1` (and 3,072 does too): the difference is the chunk, not the drafting. At 130,700 tokens all modes give `38548280f574`; at 80,000 chunk 4,096 gives `0f64ff7828cd`, chunks 3,072 / 2,048 / 1,024 `67306985e0c1`. The window tests at 70,000 and 131,000 (`gpu_kv128k_window_*`, bit for bit against plain steps) are `gpu_kv128k_window_p70000` / `_p131000`: passed. |

Speed (`g4-speed.sh`; tokens per second through `rue serve`, one request per cell, the text is the first N tokens of War and Peace in front of the request; "read" = the server's prompt rate; v1.2.0 = `dev/v120` build; VRAM in MiB used of 20,464 with 281 of another process, `--draft none` / `auto`):

| depth | v1.2.0 ctx 65,536: read | plain | code (auto) | think (auto) | this build ctx 65,536: read | plain | code | think | this build ctx 131,072: read (none) | plain | read (auto, chunk 2,048) | code | think |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | | 285.2 | 636.7 | 391.1 | | 285.2 | 637.1 | 391.0 | | 286.5 | | 593.0 | 393.6 |
| 16,000 | 6,459 | 236.5 | 468.1 | 346.4 | 6,460 | 229.2 | 467.1 | 341.2 | 6,436 | 224.7 | 6,099 | 435.9 | 359.3 |
| 32,000 | 6,254 | 264.7 | 440.0 | 352.8 | 6,258 | 264.7 | 441.1 | 353.3 | 6,235 | 259.6 | 5,914 | 447.5 | 346.7 |
| 60,000 / 64,000 | 6,038 | 263.3 | 438.3 | 384.9 | 6,039 | 263.3 | | | 5,999 | 258.3 | 5,663 | 451.4 | 354.6 |
| 118,000 | | | | | | | | | 5,788 | 255.4 | 5,475 | 416.8 | 362.8 |

(The 16,000 plain cells are the one noisy figure of the table: 256 tokens, 224 to 237 on four servers, 259 to 265 at 32,000.) Prompt reading by `rue-prefillparity --mode bench` (3 repetitions, chunk 4,096): 16,000 tokens 6,365 tok/s (v1.2.0 6,366), 32,000 6,121 (6,121), 64,000 5,850 (5,849), 120,000 tokens at ctx 131,072 5,597. VRAM: plain 17,936 idle / 18,062 peak (65,536), 19,256 / 19,382 (131,072, chunk 4,096); `auto` 19,738 / 19,858 (v1.2.0 and this build, 65,536), 19,832 / 19,954 (131,072: MTP only).

## 4. Option 2: rotated compressed caches (`--kv`), opt-in

What was built (section 1): K and V of every attention layer (and the draft block's) as q8 (int8 + f16 scale per 32 dims), q4 (llama.cpp q4_0) or NVFP4 (E2M1 + UE4M3 scale per 16 dims, llama.cpp's quantiser,
emulated: the card has no FP4 hardware), K and the queries rotated by the 256-point Walsh-Hadamard transform and V by the 64-point one (llama.cpp's `self_k_rot` / `self_v_rot`: read in `llama-kv-cache.cpp` and `llama-impl.h` of the
box's tree: n_rot_k = the whole head of 256, n_rot_v = 64, the Sylvester matrix, the output rotated back before the gate); the indexer's pooled keys stay f16 (vLLM's FP8 indexer cache is not imitated). Formats: `q8` (K+V int8, 53 % of f16),
`q8q4` (K int8, V 4-bit, 41 %), `nvfp4` (28 %); `-norot` leaves the rotation out (`q8-norot` = the 8-bit cache of `tune/kv8`), `f16-rot` is the rotation alone. Memory of the cache at 131,072 cells (K + V, 10 layers): f16 2,560 MiB, q8 1,360,
q8q4 1,040, nvfp4 720 (the whole `--draft none` server: 19,256 / 18,058 / 17,738 / 17,418 MiB idle).

Verification that is not a quality measurement: `ctest` engine unit test (rotation = the Hadamard matrix, orthonormal, its own inverse; every layout filled without a gap, UE4M3 round trip, quantiser bounds) 20 of 20 (CPU);
the card ran every format through prefill, decode, windows, the draft block and 118,000-token reads without a fault; the writers of prompt reading (registers + shuffles) and of decode (shared memory + shuffles) use the same butterfly and
the same floats (`rue-prefillparity --mode rows --inject` and the `kvf_*` ctests: 16 of 16). **Not done:** kernel-parity definitions (word-for-word CPU twins) for the new shader paths of `attn_prep`, `pf_kv`, `attn_part`, `pf_attn2` with
rotation, q4 and nvfp4 (the existing `kvq8` axes still test the unrotated q8 path); the evidence for the new paths is end to end.

The cells of real text (`rue-kvab --cellstats`, 8,192 tokens): the groups of 16 dims have amax from 0.19 (p1) up, **none below the NVFP4 scale floor (5.9e-3)**, amax / rms of a 32-group is 2.3 to 2.8 (2.3 to 2.4 rotated): rotation flattens little
at this group size here. The sink cell (position 0) is the outlier: V of layer 2 has rms 8.4 against 0.4 for the others (max 86; rotated 32), K cells 4 to 10: a group scale set by it costs the small values of that one cell some
resolution in every compressed format; it is inside the measurements below (it is in every context).

| | f16 (reference) | f16-rot | q8-norot | **q8** | **q8q4** | **nvfp4** |
|---|---:|---:|---:|---:|---:|---:|
| needles at 118,000 tokens (4 single + 4 combined) | 8 / 8 | 8 / 8 | 8 / 8 | **8 / 8** | **8 / 8** | **8 / 8** |
| KL(f16 \|\| format), 200 teacher-forced positions after 100,000 tokens of text | floor: 0.0404 (f16 read by decode steps) | 0.0361 | 0.0426 | **0.0405** | **0.0559** (1.4 x floor) | **0.0662** (1.6 x floor) |
| greedy top-1 agreement with f16 at those positions | 92.0 % (floor) | 91.5 % | 95.0 % | 91.5 % | 90.5 % | 91.5 % |
| 1,227 questions, 100,000-token text in front: right | 911 | 924 (+13) | 913 (+2) | **928 (+17)** | **907 (-4)** | **891 (-20)** |
| paired against f16: McNemar p, mean difference of log p(correct) (s.e.) | the float-order control (f16 read by decode steps): 921 (+10, p 0.32), +0.007 (0.014) | p 0.19, +0.008 (0.014) | p 0.92, -0.017 (0.014) | p 0.064 (better), -0.001 (0.015) | p 0.75, +0.020 (0.017) | p 0.095, -0.025 (0.020) |
| reasoning questions only (598): right | 383 | 392 | 385 | 393 | 370 (-13, p 0.14) | 359 (**-24, p 0.017**) |
| knowledge questions only (629): right | 528 | 532 | 528 | 535 | 537 | 532 |
| plain decode at 118,000 / reading 118,000 (tok/s) | 255.6 / 5,783 | | | 255.6 / 5,596 | 255.5 / 5,574 | 253.7 / 5,269 |
| `--draft auto`, ctx 131,072: code at depth 118,000 / VRAM idle, peak (MiB) | 360 / 19,832, 19,952 (MTP only) | | | 347 / 19,197, 19,316 | 362 / 19,520, 19,639 | 351 / 19,164, 19,283 |

(The f16 reference is the batched read; the 1,227 questions are the 799 of `questions.jsonl` and the 428 of `questions2.jsonl`; the minimum difference that these paired tests can show at 80 % power is 2.0 to 2.6 points; the KL
positions are 200 neighbouring steps of one text and one text only, so they are an indication, not a test. `rue-kvab`, `rue-iq`, `iqcmp.py`; recordings in `research/q4ctx/data/`.)

Verdicts (the owner's rule: only "not worse than f16 beyond noise" and "all needles found" pass):

* **`q8` (rotated): passes.** Needles 8/8, KL at the noise floor (0.0405 against 0.0404), 928 against 911 questions (p 0.064 in its favour), mean log p unchanged. It saves 1.2 GiB at 131,072 cells and **lets both drafters load at 131,072** (`mem5`: chunk 2,048 because 4,096 misses the room by 15 MiB of the reserve; idle 19,197 MiB, 1,148 MiB free at peak) with
  code decoding 648 tok/s at depth 0. Its price: reading -3 to -4 %. Recommended as the compressed format if the room is needed.
* **`q8q4`: passes the gate as measured, with less margin.** Needles 8/8, 907 against 911 (p 0.75), log p +0.02, but KL is 1.4 x the floor and the reasoning half loses 13 questions (p 0.14). 1.5 GiB saved. Not proven lossless; no loss shown.
* **`nvfp4`: does not pass.** Needles 8/8 and the knowledge half is unchanged, but KL is 1.6 x the floor and the reasoning questions lose 24 of 598 (4.0 points, McNemar p = 0.017 on that half: a post-hoc split, so read it as a warning, not as a proof); overall -20 (p 0.095)
  is inside the 2.6-point resolution of the test. Without a calibrated second-level scale and without the model's own training for FP4 (the vLLM blog says it was trained for NVFP4 K / V) the emulation is a worse cache than q8, at 1.8 GiB saved.
* **Rotation:** `f16-rot` (the rotation alone) is at the noise floor (KL 0.0361, 924 right, p 0.19), so the transform and its inverse in the shaders are correct and lossless in practice. Against `q8-norot` (the kv8 branch's cache, 913 right, KL 0.0426) the rotation is slightly better
  on KL and on log p (+0.016) and equal on accuracy: it helps, within what these tests can resolve.
* **None of the formats is the default.** The default stays `f16`, bit-identical to v1.2.0 up to 65,536 and lossless above; the formats are `--kv` choices.

## 5. Recommended defaults

* `--ctx 65536` (the default), `--kv f16`: unchanged, both drafters, 613 MiB free.
* `--ctx 131072`: `--kv f16`, `--draft auto` (MTP + copy, chunk 2,048) or `--draft none` (chunk 4,096, 1,090 MiB free, plain 255 tok/s at 118,000 tokens). To have both drafters at 131,072 cells use `--kv q8` (measured above; `q8q4` also gives them the chunk of 4,096), not a smaller chunk.
* Contexts up to about 98,304 keep both drafters with f16.

## 6. Not verified / limits

* The indexer was compared to the CPU on the last attention layer only (section 3); the other nine layers and the prompt-read scoring at long positions rest on the needle results and the older kernel tests.
* The Option 2 shader paths have no word-for-word kernel parity definitions (section 4); the formats other than f16 are measured end to end only.
* The "intelligence" test runs in process (`rue-iq`) because `rue serve` has no log-probabilities and re-reads a long prompt for every request; `g9-iqserve.sh` is the `rue serve` version (greedy letter; not run).
* KL positions: 200 steps of one text; IQ difference resolution 2 to 2.6 points.
* The text of a prompt read in chunks of 2,048 differs from the one read in chunks of 4,096 at some long depths (float order); the `--ctx` <= 65,536 and `--draft none` paths are v1.2.0's.
* The card suites `q8_gpu_*` (the unrotated 8-bit clones) were not run; the `kvf_*` short ctests and the `gpu_kv128k_*` tests are in `g7-suites.sh` parts e and c (all passed).
