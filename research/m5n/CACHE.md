# m5n: prompt prefix reuse (state checkpoints)

Task (2026-12-20, owner request: fix the prompt caching for Mistral): `rue serve` with Ministral 5 Nano (nemochonk) re-read the whole
prompt on almost every request of a Claude Code session (`cached=0`, 27-31 s per turn at 10-11K tokens); qwen4 on the same server
reused its prefix. Branch `m5n/cache` (from `m5n/base` 26e9599). Card: RX 7900 XT at the standing setting, RADV 26.3.1, model
`m5n-abl-q8-mxfp4.gguf`. Everything below was measured on the box through the job queue unless it says otherwise.

## 1. Cause

`NcGpuSession::set_prompt` (src/nc/nc.cpp) kept the card state only if `fed` (every token the card consumed for this session,
generated ones included) was an exact prefix of the new prompt; otherwise it called `NcCore::reset()` and read from position 0.
The 32 GDP layers (gated delta net: recurrent state + a conv ring) cannot be rewound by position, so there was no middle way.
A chat client sends the previous assistant turn back as the chat template renders it (reasoning, tool calls and the end token
re-serialised, text re-tokenised), which is not the token sequence the model generated. One different token anywhere in that turn
and everything was thrown away.

Confirmed with the new build's log line (`RUE_M5N_CACHE_LOG=1`) in two real `claude -p` sessions against my test server (section 4). Requests whose previous turn was re-rendered differently:

```
m5n cache: prompt 8229 tokens, card held 8183, shared prefix 8140 -> checkpoint, reuse 7993
m5n cache: prompt 8669 tokens, card held 8633, shared prefix 8588 -> checkpoint, reuse 8228
m5n cache: prompt 63774 tokens, card held 71721, shared prefix 63722 -> checkpoint, reuse 63721   (the reply was cut at max_tokens)
m5n cache: prompt 63824 tokens, card held 71773, shared prefix 63772 -> checkpoint, reuse 61398
```

The card held 45-8000 tokens more than the new prompt shares; with the old code each of these is `cached=0`. (In the other requests
of those sessions the rendering matched the generation and the old live path would have reused too: 5 of the 19 follow-up requests diverged.
The owner's session showed 4 of 4: the divergence rate depends on the client's reasoning/tool settings; section 8.)
The server gives the same session object to every request (`--slots 1`, `ChatBackend::session(slot)`), so `owner == this`
was not the problem.

## 2. Design

**State checkpoints.** `NcCore::ckpt_save(slot)` copies, per GDP layer, the GDP state (f32 [24][64][128], 768 KiB) and the 3 conv ring
slots of positions pos-1 .. pos-3 (3 x 66 KiB): **30.19 MiB per checkpoint** (31,653,888 bytes; 9.5 expert slots' worth).
`ckpt_restore(slot)` puts them back and sets `pos()`. The MQA k / v and indexer key caches are addressed by position, so they are
not copied: truncating is just `pos()`. (There are no pooled keys: the indexer score is recomputed from the per-cell indexer key
cache, which is position-addressed too.) A pending lazy GDP commit of the last verify window is flushed before a save
(`flush_pending`) and discarded by a restore (the replay store belongs to later positions). `reset()` forgets all checkpoints.

**Where they live.** Default: host memory. The slots are plain malloc'd memory taken at the first save of each slot (8 slots = 241.5
MiB at most) behind ONE 30.2 MiB staging buffer in the Vulkan host heap that is allocated at the first save / restore, i.e. after the
ExpertStore sized the host tier. (First version: slots in the Vulkan host heap taken at construction. That shrank the host expert
tier by 76 slots and made the first plain read of each prompt in `rue-ncgpu spec` 6 % slower, so no: the numbers are in section 7.)
`RUE_M5N_CKPT_VRAM=1`: the slots are VRAM arenas taken before the ExpertStore, 76 expert slots for 8 checkpoints.
Save 17 ms the first time (page faults), restore 3.3-4.1 ms from host memory; VRAM: 0.18 ms each.

**Policy (nc.cpp, nc_ckpt.hpp).** A checkpoint is taken
- at the end of every prompt read (`T = n - 1` tokens consumed; the position the next turn of a chat shares with this one however the
  assistant turn between them was rendered), also when nothing had to be read;
- every `RUE_M5N_CKPT_EVERY` tokens (default 4096) at the end of a 2048-token prefill chunk while reading, so a long prompt has
  waypoints (the system prompt of a new conversation, an edited conversation).
A new prompt computes `lcp` = shared prefix of the card's tokens `fed` and the prompt (at most T). If `fed` is entirely shared
(and the card is at `fed.size()`): go on from the card (live). Else restore the deepest checkpoint at or below `lcp`, truncate
`fed` to it and **drop every checkpoint above it** (the tokens after it overwrite those cache cells). Else (none, or reuse off) reset,
drop all. Nothing in this depends on which session holds the state: the state is a function of the tokens (`owner` is still what
lets `generate()` run).
Slots: `RUE_M5N_CKPT` (default 8, 0 = the old behaviour). When full: the lowest `slots/4` positions are anchors (what a new
conversation shares: the system prompt) and the highest 2 are the recent ones; neither is evicted. Of the others the one whose
removal opens the smallest gap between its neighbours goes (ties: the higher), so a long read keeps an even spread plus the
newest, and a chat keeps its last three turn ends. Why the recent ones: when a reply was cut at `max_tokens` the next prompt
diverged one token before the end of the previous prompt, so the newest end-of-prompt checkpoint was not a prefix and the one
before it (52 tokens earlier) was the one to restore; an earlier version of the rule (smallest gap, no protection of the recent ones)
had evicted it and fell back to a waypoint 11,700 tokens earlier (final replay of session 1, request 10: cached 52,072 of
63,824 instead of 63,721). Unit test `nc_ckpt` pins the rule.

**Exactness.** The prefill is bit-identical to the token-by-token path per column (nc_core.hpp), so a state restored at q and read on
from q is the state of a fresh read when q's state is: tested below, bit for bit (state and logits), not only tokens.
Drafting is untouched: the SpecDecoder rebuilds its automaton from the text when it is not a prefix of the new one; a window
that is still open is flushed at the save; restore discards it.

## 3. Card tests

`rue-ncgpu ckpt` (core level; state of every layer + 24 greedy steps with logits, against a fresh read of the same prompt; a
mismatch is repeated against a second fresh read to tell the batched prefill's own flake from a reuse error, SPEC.md Identity):

| case | 3000 tok, ckpt 1033 | 6500 tok, ckpt 4101 (> 2 chunks) | 1500 tok, ckpt 3 (ring of position < 3) | VRAM slots, 3000 tok, ckpt 2048 |
|---|---|---|---|---|
| restore after 17 dirtying steps, read the rest | bit-identical | bit-identical | bit-identical | bit-identical |
| restore three times from one slot | bit-identical | bit-identical | bit-identical | bit-identical |
| verify window + accept 3 (pending replay) + save + restore | bit-identical | bit-identical | bit-identical | bit-identical |

(jobs 1220-134351 and 1220-141836; every row also on the first build.) State compared: GDP state, 3 ring slots, MQA k / v / indexer
cells, 40 blocks.

`rue-ncqa` (Session interface; real prompts, 2.5K - 9K tokens; reference = fresh read in a throw-away session; greedy 24 tokens; `--draft copy`
and `--draft none`, both on the first build and both on the final build):

| case | cached tokens | read ms (fresh: 5,700 per 2,500) | output |
|---|---|---|---|
| A same prompt twice (x2) | 2499 of 2500 | 1-4 | == fresh |
| B prompt extended by a new turn | 2523 of 2564 | 300 | == fresh |
| I previous prompt + answer resent (4 answer lengths, pending windows) | all but 1 | 3 | == fresh |
| C divergence inside the previous answer | 2499 (= end-of-prompt checkpoint) of 2571 | 620 | == fresh |
| C2 and the turn after | 2570 of 2627 | 470 | == fresh |
| D unrelated prompt; then back to the first | 0 and 0 (forgotten) | 5,560 | == fresh |
| E read cancelled at 1500, resumed; cancelled, then a prompt sharing 2,200 | 2048 and 2048 | 1,630 / 1,730 | == fresh |
| F 9,000-token prompt, 4 slots: diverge at 8,500 / 5,000 / 1,500 | 8192 / 4096 / 0 | 2,850 / 3,680 / 5,150 | == fresh |
| G four turns, answer re-rendered every turn | 0, 2399, 2498, 2597 | 5,340 / 520 / 550 / 640 | == fresh |
| H `cache_prompt` off | 0 | 5,690 | == fresh |

0 failures, 0 reference flakes in all runs (copy, none, final).

## 4. Real served sessions (the multi-turn gate)

Real Claude Code (`claude -p`, 2.1.x, effort via env, tools Bash/Read/Edit/Write) against `rue serve --backend gpu --ctx 131072
--draft copy` (my build, port 18511) through an SSH tunnel and a capturing proxy; the profile is a clean config dir (a system prompt of its own, no plugins). Server lines are the new build's `RUE_M5N_CACHE_LOG` output.

**Session 2** (effort xhigh, Bash + Write + Edit + Read, a sandbox copy of 6 source files; `num_turns` 10, success, 126 s in all):

| req | prompt | cached | how | read ms | request ms |
|---:|---:|---:|---|---:|---:|
| 1 | 5,074 | 0 | none (new conversation) | 13,926 | 18,090 |
| 2 | 5,615 | 5,341 | live | 1,421 | 3,774 |
| 3 | 6,962 | 5,764 | live | 4,063 | 19,387 |
| 4 | 7,994 | 7,960 | live | 411 | 3,414 |
| 5 | 8,229 | 7,993 | **checkpoint** (card held 8,183, shared 8,140) | 1,292 | 7,486 |
| 6 | 8,669 | 8,228 | **checkpoint** (held 8,633, shared 8,588) | 1,726 | 9,471 |
| 7 | 12,513 | 9,182 | live | 8,551 | 35,971 |
| 8 | 14,325 | 14,290 | live | 400 | 2,408 |
| 9 | 15,834 | 14,458 | live | 3,722 | 6,232 |
| 10 | 16,010 | 15,994 | live | 275 | 18,123 |

Requests 5 and 6 are what the old code threw away (it would have read 8,229 and 8,669 tokens, 18-20 s each at 440 tok/s, instead of 1.3 and 1.7 s).

**Session 1** (effort low, Read only, 5 files, up to 71.9K tokens; the model looped in its reasoning from request 8 on and hit
`max_tokens` 8000 three times: 2 minutes per request, so I stopped the session during the 11th request): the reads of the growing prompt were
always incremental (cached 15,019 / 18,456 / 19,943 / 21,273 / 32,776 / 44,090 / 57,302 of 18,350 .. 63,722) and the first two requests after a cut-off reply
took the checkpoint path (63,721 of 63,774 in 550 ms; 61,398 of 63,824 in 6.8 s; the third matched live).

**Replay, before / after on the same bodies.** The recorded request bodies of both sessions, in order, against (a) the m5n/base
`rue` binary (the live server's code) and (b) this branch, `max_tokens` capped at 300 (the loops), a short unrelated prompt before
each replay so the card starts empty. The servers' own generation differs from the recorded one, so the rendered history diverges
from what the card holds on every turn: the case the owner's log showed (`cached=0` on every request).

Session 2 (10 requests, 5-16K tokens):

| req | prompt | before: cached / first event (s) | after: cached / first event (s) |
|---:|---:|---:|---:|
| 1 | 5,074 | 0 / 14.8 | 0 / 14.8 |
| 2 | 5,615 | 0 / 12.6 | 5,073 / 2.3 |
| 3 | 6,962 | 0 / 17.2 | 5,614 / 4.3 |
| 4 | 7,994 | 0 / 20.3 | 6,961 / 3.0 |
| 5 | 8,229 | 0 / 20.4 | 7,993 / 1.5 |
| 6 | 8,669 | 0 / 21.8 | 8,228 / 1.9 |
| 7 | 12,513 | 0 / 30.9 | 8,668 / 9.5 |
| 8 | 14,325 | 0 / 34.5 | 12,512 / 4.2 |
| 9 | 15,834 | 0 / 38.3 | 14,324 / 4.1 |
| 10 | 16,010 | 0 / 38.7 | 15,833 / 1.2 |
| sum | | 249.5 s (request total 283.5 s) | 46.6 s (request total 84.1 s) |

Session 1 (11 requests, 14.9-71.9K tokens; request 8 ended at `max_tokens` and requests 9-11 follow cut-off replies):

| req | prompt | before: cached / first event (s) | after: cached / first event (s) |
|---:|---:|---:|---:|
| 1 | 14,894 | 0 / 36.7 | 0 / 36.7 |
| 2 | 18,350 | 0 / 44.2 | 14,893 / 9.1 |
| 3 | 19,832 | 0 / 48.1 | 18,349 / 4.1 |
| 4 | 21,141 | 0 / 51.9 | 19,831 / 3.6 |
| 5 | 32,549 | 0 / 78.1 | 21,140 / 27.5 |
| 6 | 43,881 | 0 / 105.0 | 32,548 / 26.7 |
| 7 | 57,133 | 0 / 134.6 | 43,880 / 31.3 |
| 8 | 63,722 | 0 / 150.6 | 57,132 / 16.1 |
| 9 | 63,774 | 0 / 150.4 | 63,721 / 0.6 |
| 10 | 63,824 | 0 / 150.6 | 63,721 / 0.8 |
| 11 | 71,877 | 0 / 169.1 | 63,823 / 18.2 |
| sum | | 1119.3 s (request total 1157.0 s) | 174.8 s (request total 210.6 s) |

(Before and after read at the same speed, ~430-470 tok/s; the difference is only how much is read. "After" = the final build, job 1220-141839; the replays on the two earlier builds gave the same cached counts except request 10 of session 1, which fell back to 52,072 until the newest two checkpoints were protected from eviction.)

## 5. Long context (needles at ~118K)

The CTX.md method (War and Peace excerpt of 118,223 tokens, one needle per request, `rue serve --ctx 131072`, reasoning effort low,
max_tokens 1200), requests one after the other on one server, so the later ones also exercise the waypoints:

| needle (one per request) | depth | prompt tokens | cached | request time | answer |
|---|---:|---:|---:|---:|---|
| violet MAGENTA-PELICAN-4471 | 2 % | 118,223 | 0 (new document) | 251.4 s (read 469 tok/s) | found |
| cobalt SILVER-OTTER-7319 | 90 % | 118,224 | 0 (shares 2,411 tokens with the first request, no checkpoint below) | 251.3 s | found |
| amber NORTH-LANTERN-2256 | 95 % | 118,223 | **94,208** (shares 106,575 with the second; deepest checkpoint below it) | **53.5 s** | found |
| copper QUIET-RIVER-9083 | 25 % | 118,221 | 8,192 (shares 29,645; the anchor, the waypoints between were evicted) | 234.9 s | found |

4 of 4 found, as in CTX.md 3.4 (466-469 tok/s there, 469 here with a checkpoint taken every 4096 tokens: the checkpoint cost is
below the noise of the read). The third request read 24,000 tokens instead of 118,000. The fourth shows the limit of 8 slots over a
118K prompt: only the two anchors stay below ~40K, so a divergence at 25 % restores 8,192. (Earlier build, the rule that evicted the checkpoint closest to its predecessor: the second request left checkpoints only from 36,864 up and the
fourth got 0; same four answers found.) 16 slots, or
`RUE_M5N_CKPT_EVERY=8192`, would change that; not measured.

## 6. No regression

Speed: `rue-ncgpu bench` (fill 4096, 128 greedy tokens, ctx 8192) and `rue-ncgpu spec` (code / edit prompts, 512 and 4096, `none` and
ladder 16:7, 256 tokens, 3 reps), base binary (dev/m5nbase = m5n/base 26e9599) against this branch, interleaved, same job
(final build, job 1220-135633; tok/s):

| | base | this branch |
|---|---|---|
| bench decode at 4096, 3 reps | 63.31 63.40 62.61 | 62.49 62.66 61.13 |
| bench fill 4095 tokens | 482.5 474.6 477.2 | 477.7 474.7 477.5 |
| spec code/512 none (median of 3, decode) | 73.2 | 73.2 |
| spec code/512 ladder 16:7 | 73.3 | 73.5 |
| spec code/4096 none / ladder (decode; fill s) | 74.3 / 74.3 (8.74 / 8.74) | 74.3 / 74.3 (8.76 / 8.74) |
| spec edit/512 none / ladder | 68.4 / 90.2 | 68.1 / 90.2 |
| spec edit/4096 none / ladder (fill s) | 67.3 / 86.7 (9.01 / 8.99) | 67.2 / 86.5 (9.00 / 9.00) |
| generated-token hashes, none vs ladder, all prompts | one hash per prompt | one hash per prompt, the same |

The bench decode rows differ by -1.6 % in this run (the last new rep, 61.13, is the outlier; the previous full run of the same
comparison on the build with the staging buffer at construction gave +0.6 %: 62.56 vs 62.92 mean); the spec bench, which runs
the same decode path, is equal to 0.3 tok/s everywhere. Neither tool uses a session or a checkpoint: the only difference at run time
is that the options carry `ckpt_slots`, so the decode code is the same code. I call it noise (±1.5 % between runs of the same
binary on this card), not a measured cost.

Needles (the CTX.md 3.4 method, ~118K tokens): see section 5. Reading speed at 118K with checkpoints being taken every 4096 tokens:
469 tok/s (118,222 tokens in 252.0 s) against 466 tok/s in CTX.md.
Laptop `ctest -L unit`: 26 of 26 (25 before + `nc_ckpt`). qwen4 regression hashes: not run, no shared file touched (section 9).

## 7. VRAM and host memory (ctx 131072)

| | VRAM expert slots | host tier | cold |
|---|---:|---:|---:|
| m5n/base | 3999 (13.37 GB) | 9001 | 1336 |
| this branch, default (8 checkpoints, host memory) | 3999 | 9001 | 1336 |
| this branch, `RUE_M5N_CKPT=0` | 3999 | 9001 | 1336 |
| `RUE_M5N_CKPT_VRAM=1`, 8 checkpoints | 3923 (13.11 GB) | 9001 | 1412 |
| (first version: slots + staging in the Vulkan host heap at construction) | 3999 | 8925 | 1412 |
| (staging only at construction) | 3999 | 8992 | 1345 |

A checkpoint is 30.19 MiB = 9.5 expert slots (3.34 MB each). In the default there is no VRAM cost at all; what is used: up to
8 x 30.2 MiB of plain host memory (RSS grows when a slot is first saved; not measured on the live box) and one 30.2 MiB staging
buffer in the Vulkan host heap taken at the first save, after the host tier was sized (its heap budget leaves 2 GiB of slack).
The two earlier layouts (last two rows) cost the host tier 76 and 9 slots; the first made `rue-ncgpu spec` start each prompt
6 % slower (fill 9.46 vs 8.73 s at 4096 tokens, decode 72.7 vs 74.5 tok/s, first plain run of code/edit prompts; interleaved,
3 reps), which taking the staging buffer later removed (section 6; and a three-way A/B base, `RUE_M5N_CKPT=0`, default: code/4096 `none` fill 10.23 8.75 8.76 s, 10.22 8.76 8.77 s, 10.11 8.73 8.73 s; decode 70.2 74.2 74.5, 70.1 74.2 74.1, 70.6 74.4 74.4).

## 8. What is not verified, limits

- **Why The owner's session showed `cached=0` on 4 of 4 requests is not reproduced.** In my two real Claude Code sessions 5 of 19
  follow-up requests diverged (all five now reuse their checkpoint). The client (local profile: a memory plugin, effort
  xhigh, WebFetch) may re-render more of the previous turn; whatever the cause, any divergence at or after the previous prompt's end
  is covered, and the replay table is the every-turn-diverges case. Not run: his exact profile (it would write to his claude-mem database).
- **Divergence before the previous prompt's end** (a client that edits older history: tool-result clearing, compaction): restores the
  deepest anchor / waypoint below it (every 4096 tokens, thinned to 8 slots): measured with the long prompts (case F, the needle
  requests), not with a real session that edits its history.
- **One card state.** Any request with an unrelated prompt (a side request, a second conversation with `--slots 2`) resets the
  card and drops all checkpoints (case D): the next request of the first conversation reads everything. A request that shares only
  the system prompt (a sub-agent) restores an early anchor and drops the checkpoints above it. Same exposure as before the change; my sessions
  had no side requests (the profile sets CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC).
- The assistant turn the previous request generated is read again from the end-of-prompt checkpoint (there is no checkpoint inside
  generation): 235 and 440 tokens (1.3 s, 1.7 s) in session 2, 52 and 2,425 tokens (0.55 s, 6.8 s) in session 1, so a long answer
  costs its length at ~450 tok/s. A checkpoint every N generated tokens would shorten that; not built.
- Exactness is bit-level (state of all 40 blocks + logits) at 1.5-6.5K tokens, token-level through the Session at 2.5-9K, and at
  118K only by the needles being found (not bitwise against a fresh read: that is 4.5 minutes per read; the batched prefill's own
  rare run-to-run flake, SPEC.md Identity, would also make a single mismatch ambiguous; none was seen: 0 reference flakes in all runs).
- qwen4 hashes (q1-hashes.sh): not run, nothing shared (src/server, src/engine, src/cli) was changed. Laptop `ctest -L unit`: 26 of 26
  pass (25 before + `nc_ckpt`); the card tools are not registered with ctest.
- RSS: the test server (`rue serve`, 8 checkpoints in use after the replays) showed 683 MiB resident; I did not compare
  it with a base server's RSS under the same load.
- 262144 context: not run (the checkpoints do not depend on the context; the copy time does not either).

## 9. Files

| file | change |
|---|---|
| src/nc/nc_ckpt.hpp (new), nc_ckpt_test.cpp (new, ctest `nc_ckpt`, label unit) | checkpoint table: find / acquire / drop_above / clear; common prefix |
| src/nc/nc_core.hpp, nc_core.cpp | `ckpt_save / ckpt_restore / ckpt_slots / ckpt_slot_bytes / ckpt_pos`, options `ckpt_slots`, `ckpt_vram` (env RUE_M5N_CKPT, RUE_M5N_CKPT_VRAM), `reset()` drops checkpoints, `describe()` |
| src/nc/nc.cpp | `NcGpuSession::set_prompt`: live / checkpoint / reset, checkpoints at chunk ends and the prompt end; `RUE_M5N_CKPT_EVERY`, `RUE_M5N_CACHE_LOG`; `reset()` |
| src/nc/nc_gpu_tool.cpp | `rue-ncgpu ckpt` |
| src/nc/nc_qa.cpp (new), CMakeLists.txt | `rue-ncqa` |

Nothing in src/server, src/engine, src/cli (shared with qwen4) is touched, so the qwen4 regression hashes are not affected (not run).

Run: `rue-ncgpu ckpt --model M --ctx 8192 --fill 3000 --positions 1033`; `rue-ncqa --model M --draft copy|none --ctx 16384 --src SRC`
(needs ~4.4 MB of sources under SRC/src as corpus); server log of what was reused: `RUE_M5N_CACHE_LOG=1 rue serve ...`.
