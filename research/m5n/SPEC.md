# m5n: speculative decoding on the card engine (branch m5n/spec, 2026-12-19)

Goal (brief): a verify step in NcCore, drafters MTP and copy (n-gram / prompt lookup), `rue serve --draft none|mtp|copy|auto`,
greedy output bit-identical with and without drafting, standard rejection sampling when sampled, k and cutoffs picked from data.

## What is built
- `NcCore::window(t, n)` (n = 1..8 columns in one submit, logits at every column) and `accept(a)` (keep a columns). GDP state and conv
  history roll back lazily: the window writes its state updates to store buffers, the kept column is replayed in the next GDP dispatch
  (no separate rollback pass). MQA KV and the indexer cache are position-addressed, the rejected columns are overwritten later.
- Host MoE jobs of a window: the host workers shared one scratch (`hid[]`) with no barrier between back-to-back jobs, so two posted
  jobs raced (window outputs differed at block 3). Fixed in the worker (nc_hostmoe.cpp): two scratches by job parity, and a worker
  waits until every thread finished job n-1 before it reuses job n+1's scratch (per-thread progress counters). Test:
  nc_hostmoe_test back-to-back (48 jobs x 4 rounds; the old worker failed 3 of 3, the fixed one passes). The window path now posts
  all column jobs at once (the one-column-at-a-time workaround is gone): wtest 0 mismatches, k 6 window 45.1 -> 40.0 ms, k 8
  57.0 -> 48.2 ms.
- `SpecDecoder` (nc_spec.cpp): copy drafter = suffix automaton over the context (rue_draft), draft length by match length (a ladder),
  greedy = longest matching prefix, sampled = `ServeSampler::sample_draft` (rejection sampling with a point-mass proposal: accept with
  p(x), else resample from p with x removed, renormalised).
- `rue serve --draft auto|copy|none` for m5n: **auto is the default** (= copy, ladder 16:7); `--draft none` turns drafting off.
  `mtp` and `dflash2` are refused with a reason. qwen4 defaults are unchanged (`none`). `rue-ncgpu run --draft` has the same default.
  Env: RUE_M5N_DRAFT, RUE_M5N_DRAFT_K, RUE_M5N_COPY_MIN, RUE_M5N_COPY_LADDER (default `16:7`, `off` = copy_min and k);
  `--window-rows N` caps the drafted tokens at N - 1.
- Benches: `rue-ncgpu wtest` (window vs step identity per column), `rue-ncgpu spec` (drafters x prompts x contexts, interleaved reps,
  hashes), `rue-ncgpu mtpacc` (MTP acceptance: trunk on the card, MTP block on the CPU reference).

## Verify cost (wtest, fill 512, step 12.3 ms on that run)
| columns | window ms | host MoE ms | ms per token if all kept |
|---|---|---|---|
| 1 | 12.3 | 6.6 | 12.3 |
| 2 | 19.0 | 12.8 | 9.5 |
| 3 | 26.2 | 19.3 | 8.7 |
| 4 | 33.1 | 25.5 | 8.3 |
| 6 | 45.1 | 36.0 | 7.5 |
| 8 | 57.0 | 46.4 | 7.1 |

Each extra column costs ~6.4 ms, almost all host MoE misses (the union of experts over a window). Distinct experts per layer are
80 % of the summed misses for 2-3 columns, 55-60 % for 8: deduplicating host work across columns would save 15-45 % of it (not built).
On real prompts a 2-column window costs 1.5-1.6 steps.

## Copy drafter (3 interleaved reps, medians, 256 tokens, tok/s)
`none` = first plain run of each prompt (pays a warm-up), `none:1` = a second plain run; compare against `none:1`.
| prompt / ctx | none:1 | ladder 16:7 | ladder 6:2,12:4,24:7 | tokens per window (16:7) |
|---|---|---|---|---|
| code 512 | 73.5 | 73.3 | 73.0 | no windows |
| code 4096 | 74.5 | 74.2 | 73.7 | no windows |
| edit 512 | 68.5 | 85.4 (+24.8 %) | 85.9 | 8.0, 100 % accepted |
| edit 4096 | 67.3 | 82.7 (+22.9 %) | 83.8 | 7.7, 100 % accepted |
| chat 512 | 68.5 | 68.7 | 67.0 | no windows |
| chat 4096 | 68.6 | 68.7 | 67.6 | no windows |
| think 512 | 64.4 | 64.5 | 63.9 | no windows |
| think 4096 | 64.0 | 63.8 | 64.0 | no windows |

Acceptance by match length (edit, code, chat, think pooled): matches of 16+ tokens ~100 %, 12-15 mixed (0 % on code), 4-11 0-85 %.
Short matches pay a window and lose 1-3 % outside edits, so the serve default ladder is 16:7.

## MTP drafter (acceptance only; mtpacc, greedy, 160 tokens, depth 3)
| prompt / ctx | row 1 | row 2 | row 3 | mean accepted per window |
|---|---|---|---|---|
| code 512 / 4096 | 68.6 / 67.3 % | 59.6 / 65.4 % | 56.9 / 59.4 % | 1.33 / 1.37 |
| edit 512 / 4096 | 82.4 / 79.9 % | 74.6 / 64.3 % | 63.5 / 66.2 % | 1.82 / 1.64 |
| chat 512 / 4096 | 64.8 / 64.8 % | 58.8 / 63.1 % | 40.0 / 40.0 % | 1.18 / 1.22 |
| think 512 / 4096 | 76.1 / 79.2 % | 60.8 / 63.5 % | 52.1 / 61.2 % | 1.46 / 1.60 |
(row n = given the rows before it were right.)

Projection with the measured window costs (2 columns = 1.5-1.6 steps, MTP block + head guessed at ~1.5 ms): depth 1 gives
-3 % (chat) .. +7 % (think); depth 2 and 3 lose (3-4 columns cost 2.3-2.9 steps for 2.3-2.8 tokens). Not built on the card: the
gain is at the edge of the noise, and the copy drafter already covers edits. Worth revisiting after cross-column host dedupe.

## Identity
- Read the prompt by steps (RUE_M5N_PREFILL=0): every drafted run (copy 2:4, copy 7:8, both ladders; code/edit/chat/think at 512,
  2 reps) has the plain run's token hash.
- Batched prefill non-determinism (round 1: ~1 run in 8-16 differed, also plain vs plain): REDUCED ~15x 2026-12-19, not gone.
  Where it is: the MQA partial stage (nc_attn_part) of the batched prefill. From bit-identical inputs (P_q, K/V, selection),
  sporadically one head's VKQ accumulator comes out wrong in exactly 4 lanes (16-19 of a wave32), one chunk, odd heads only
  (their accumulators sit in even VGPRs), M and S right; the wrong values are not copies of other words. The shader has no
  shared writable memory between workgroups (no scratch, LDS per workgroup, distinct part regions) and the ISA has its waits,
  so no software race was found. It depends on how many part workgroups run at once: 32 overlapping per-column dispatches
  fail often, one dispatch per group (same workgroups) fails ~15x less, a barrier after every per-column dispatch (low
  occupancy) gave 0 of 119. Replays of the same parts on fixed inputs never failed (0 of 2999). Most likely a card-level
  fault under that load (all m5n runs used the card's standing setting: memory clock 1300 MHz, voltage offset -150 mV, power
  cap 253 W); not proven.
  Change made: the partials of a column group are ONE nc_attn_part dispatch (mode 3, grid MAX_CHUNKS x columns; the shader
  picks dense / sparse and the chunking per column = the host's), bit-identical to the old output. `RUE_M5N_PART1=0` restores
  the per-column dispatches.
  Evidence (rue-ncgpu det, fill 512, prefill state hashed per segment, in-process reps):
  | variant | prefill reps that differ |
  |---|---|
  | per-column dispatches (old) | 20 of 158 (det20, two passes: 6 + 14); 15-25 % in det9/det13 |
  | old dispatches with RUE_M5N_HOSTMOE=0 (no host tier) | 9 of 79 (round 1 "hostmoe=0 is stable" was too few runs) |
  | + barrier after every part dispatch | 0 of 119 |
  | + barrier after every merge only | 7 of 119 |
  | ACO_DEBUG=force-waitcnt (slow) | 0 of 119 |
  | v as f32 (v_fma_f32 instead of v_fma_mix_f32) | still differs (det18) |
  | replay of the same parts on fixed inputs | 0 of 2999 (parts), 0 of 1999 (full attention) |
  | ONE dispatch per group (mode 3, now the default) | 0 of 237 (det20, three passes interleaved with the old, one with RUE_M5N_HOSTMOE=0); 1 of 149 (det21, segment 7 = block 12 MQA output) |
  Earlier suspects ruled out: host-job timeouts, stale latents
  (RUE_M5N_LATCHECK), L2 on host memory (moving hstat/hp to mail memory changed nothing, reverted), reseed, VRAM tier, hostmoe.
- Proof after the fix (32 separate processes, each: code/edit/chat/think at 512 and 4096, plain then ladder 16:7, 128 tokens,
  default batched prefill + host MoE):
  | prompt | plain: distinct hashes over 32 | ladder 16:7: distinct hashes | ladder == plain of the same process |
  |---|---|---|---|
  | code/512 | 1 | 2 (31 + 1) | 31 of 32 |
  | code/4096 | 1 | 1 | 32 of 32 |
  | edit/512 | 1 | 1 | 32 of 32 |
  | edit/4096 | 1 | 1 | 32 of 32 |
  | chat/512 | 1 | 2 (31 + 1) | 31 of 32 |
  | chat/4096 | 1 | 1 | 32 of 32 |
  | think/512 | 1 | 1 | 32 of 32 |
  | think/4096 | 1 | 1 | 32 of 32 |
  The two outliers (proc 10 chat/512, proc 27 code/512) drew NO drafts (0 windows): they are plain decodes after a second
  prefill of the prompt: the residual prefill fault above (~2 in 512 runs), not drafting. Before the fix,
  6 processes already showed 4 differing plain hashes.
- Debug tools kept: RUE_M5N_PFDBG (per-segment hashes), RUE_M5N_PFAT (attention output), RUE_M5N_PARTDBG=block (that block's
  partials in unique regions), RUE_M5N_DBG_ATTN, RUE_DET_ATTNREP (replay), RUE_DET_STATE.

## Speed after the fixes (3 interleaved reps, medians, 256 tokens, tok/s; round-1 value in brackets)
| prompt | plain (none:1) | ladder 16:7 |
|---|---|---|
| code 512 | 73.3 (73.5) | 73.0 (73.3) |
| code 4K | 74.1 (74.5) | 74.2 (74.2) |
| edit 512 | 67.9 (68.5) | 90.1 (85.4) |
| edit 4K | 67.2 (67.3) | 86.3 (82.7) |
| chat 512 | 68.4 (68.5) | 68.2 (68.7) |
| chat 4K | 68.5 (68.6) | 68.5 (68.7) |
| think 512 | 64.2 (64.4) | 64.2 (64.5) |
| think 4K | 63.7 (64.0) | 63.9 (63.8) |
Plain within 1 % of round 1; edit +4-5 % from the batched window jobs (window k 1/2/3/4/6/8: 12.4/17.8/23.7/29.1/38.4/47.1 ms,
was 12.3/19.0/26.2/33.1/45.1/57.0). Prefill unchanged by the single part dispatch (512: 2.41 vs 2.46 s, 4096: 9.61 vs 9.61 s).

## Sampled (T 0.7, top_k 20, top_p 0.95, seed 7; prompt by steps; 2 reps, 512)
| prompt | plain sampled | copy 4:4 | ladder 16:7 |
|---|---|---|---|
| code | 71.7 | 70.1 (39 % accepted) | 72.8 (no windows) |
| edit | 66.9 | 76.1 (+13.8 %, 91 % accepted) | 74.6 (+11.6 %, 100 % accepted) |

## rue serve end to end (RUE_M5N_PREFILL=0, 883-token edit prompt, 200 tokens)
`--draft none` vs `--draft copy`: greedy text hash identical (301529e8e3b1, twice each), 44 drafted / 39 accepted, decode 70.0 -> 75.1 tok/s
(most of the 200 tokens are the [THINK] block); sampled hash identical too but drew no drafts (no 16-token match), so the sampled path
in serve is not exercised by this check.
