# Benchmarks

What was measured, how, and what the numbers do and do not say. **One card, one model file.** Decode and reading numbers of this engine (release v1.0.0): 2026-12-14 (section 3.1 and 3.3); sampled decode: 2026-12-13 and 2026-12-14 (3.2); the other engines: 2026-12-12 (section 5).
Nothing here is a statement about other cards, other drivers or other model files.

## 1. Setup

| | |
|---|---|
| card | AMD Radeon RX 7900 XT, 20 GB (Navi 31); in the runs whose card state was sampled the memory clock sat at its top state (1,249 MHz); stock clock and voltage; power cap 253 W, set by hand (the card's default is 282 W); the other engines ran under the same cap |
| host | Ryzen 9 9950X3D, 60 GB RAM, Linux, Mesa RADV 26.3.1 (Vulkan 1.4) |
| model | Qwen4-35B-A3B, GSQ-RCO IQ3_S GGUF in two files: the weights (with the draft block) and the n-gram table (`README.md` names them; `docs/MODEL-FILES.md` has sizes and checksums) |
| engine | `rue serve --backend gpu`, clean build of the sources of release v1.0.0, the optional DFlash2 drafter as Q8_0. Sections 3.1 and 3.3 and the seed-only table of 3.2 were measured in the release gate on 2026-12-14, on a clean export whose code is identical to v1.0.0 (v1.0.0 differs from it in comments and the version string only). The other two tables of 3.2 were measured on 2026-12-13 on an earlier development tree whose decode code differs from v1.0.0 by a plain-decode kernel change (about 0.5 % faster plain decode, same text), the fix of a prompt-reading defect (`STATUS.md` 8) and test hooks that are off by default |
| sampling | greedy (temperature 0) unless a table says otherwise: "T = 1, whole vocabulary" (temperature 1, seed 7, top-k 0, top-p 1, no penalties), "temperature 1 only" and "seed only" (3.2: what the server fills in) |

Between jobs the same configuration moves by 2 to 3 %, inside a job by about 1 %.

## 2. Method

The client is `tools/bench/rue_speed.py`: four fixed requests to any OpenAI-compatible chat server, timed on the client's clock from the stream of
events and the server's `usage` block, so every engine is timed the same way.

| name | prompt | thinking effort | tokens generated | what it measures |
|---|---|---|---|---|
| `code` | one sentence asking for a complete Python module (an LRU cache with TTL, hit statistics and eight tests); 74 tokens | off | 700 | fresh code, decode speed |
| `think` | a design question about a job queue that must stop at once when a game starts, with a state machine, a disk protocol and three race conditions; 119 tokens | high | 700 | thinking text, decode speed |
| `edit8k` | two Python source files (`shlex.py`, `textwrap.py`) and the request to rewrite one method; 7,810 tokens | low | 500 (the answer is 200 to 220 tokens) | prompt reading; decode of a copy-heavy answer |
| `ctx40k` | two larger files (`argparse.py`, `statistics.py`) and a question; 37,224 tokens | low | 400 | long-context reading and decode |

The four source files are in `tools/bench/ctx` (Python standard library, PSF licence; SHA-256 in `tools/bench/README.md`). Token counts are those of
the chat template of this model.

* **decode rate** = (generated tokens - 1) / (time of the last text event - time of the first text event). Reasoning text counts.
* **reading rate** = prompt tokens / time from sending the request to the first text event (it includes one decode step; irrelevant for prompts of thousands of tokens).
* Greedy: `temperature: 0` in the request. Sampled: `--extra-json '{"temperature":1.0,"seed":7,"top_k":0,"top_p":1.0,"presence_penalty":0}'` (whole vocabulary); `'{"temperature":1.0,"seed":7}'` (a client that sends only the temperature: the server fills the rest from its defaults, `USAGE.md` 4.1); `'{"temperature":null,"seed":7}'` (a client that sends only a seed: `null` counts as not sent, so the client's own `temperature: 0` is replaced by the defaults).
* Round 1 reads every prompt fresh. With a single conversation repeated, round 2 may hit the server's prompt cache, so its reading rate is not a measurement of reading (its decode rate is). The two long prompts of 3.3 alternate, so the cache misses, every request is a full read, and the text hash of a prompt has to be the same in every round.
* Decode numbers come from one server per `--draft` setting started with `--ctx 16384`, 2 rounds; reading numbers from servers with `--ctx 65536`.
* "Text hash" is a short hash of the generated reasoning and answer text that the client prints for every request; it is how "drafting never changes the output" is checked from outside (section 3.1).

## 3. Results: this engine

### 3.1 Decode, greedy (tokens per second, through the server, 700 tokens, two rounds, 2026-12-14)

| `--draft` | `code` | `think` |
|---|---:|---:|
| none (plain) | 252.3 to 252.7 | 252.2 |
| mtp | 510.1 to 512.3 | 342.3 to 343.0 |
| dflash2 | 537.9 to 539.5 | 311.4 to 311.8 |
| auto | 526.2 to 527.5 | 338.5 to 338.6 |

Drafts accepted over drafts verified, server side (code / think): mtp 510 / 660 and 356 / 603, dflash2 535 / 716 and 332 / 562, auto 534 / 723 and 357 / 616.
An earlier job on 2026-12-13 with the same decode code (before the plain-decode kernel change) gave `mtp` 510 to 511 / 341 to 342, `dflash2` 538 to 540 / 312, `auto` 527 to 529 / 337 and plain 251; an earlier job of the same day on a still earlier tree gave
`mtp` 500.5 to 503.2 / 329.2 to 330.1, `dflash2` 527.6 to 528.6 / 306.0 to 308.5, `auto` 517.2 to 522.4 / 328.6 to 329.0 and plain 250.6 to 251.1: the same code, a card state 2 to 3 % slower; the earliest measurement of the three (a tree before the last two merges into the development branch, same decode code) gave 514 to 516 / 336 (`mtp`), 532 to 540 / 309 to 311 (`dflash2`), 526 to 528 / 334 (`auto`) and plain 251. All sets agree within the 2 to 3 % this card moves by between jobs.

The client prints the text hash `4e902ff4bf` for `code` and `056a6a3ef5` for `think` in every one of the four `--draft` settings and in every job (at T = 1 over the whole vocabulary: `142ec3a4e0` and `cdeb726a24`);
`edit8k` and `ctx40k` give the same hash without drafting and with `--draft auto` in each round.

In-process benchmark of the plain loop (`rue-gpuparity --mode bench --tokens 700 --kv 16384`, no server): 250.3 tokens per second (3,969 us of card time per token; 3,995 us per step including the host side), 248.8 with the plain-decode kernel change switched off (`RUE_DN_VL=0`), token stream hash
`e3bc162ed7275c33` in both; with the three decode-side poison switches on (NaN in the plan workspace, the cells and the step slots) 249.2 tokens per second and the same hash. Earlier trees measured 248.5 to 248.8 tokens per second (3,992 to 3,994 us) with the same hash.
The text hash of every drafting configuration equals the plain one, for `code` and for `think`.

`--draft auto` is MTP inside the reasoning block and whenever the request samples, DFlash2 in the greedy answer, and the copy drafter when its match is
long (`ARCHITECTURE.md`, 9.4). On `code` it is 2 % below DFlash2 alone; on `think` it is 8 % above it.

### 3.2 Decode, sampled

Three kinds of client, all with seed 7, tokens per second through the server (700 tokens, two rounds; drafts accepted over verified in brackets). The first two tables were measured on 2026-12-13 on the earlier development tree described in section 1 and were not repeated; the last one is from the release gate of 2026-12-14. What the server fills in is in `USAGE.md` 4.1: the `code`
request has the reasoning effort off (temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 unless the client says otherwise), the `think` request has it on (temperature 1, top-p 0.95, top-k 20).

**Whole vocabulary** (`temperature` 1, `top_k` 0, `top_p` 1, no penalty; the sampler of the whole-vocabulary head):

| `--draft` | `code` | `think` |
|---|---:|---:|
| none | 250.6 to 251.0 | 250.3 to 250.4 |
| mtp | 488.5 to 490.2 (495 / 640) | 313.4 to 313.6 (326 / 646) |
| auto | 484.2 to 485.6 (495 / 640) | 308.6 to 308.8 (325 / 653) |

**A client that sends only `temperature: 1` and a seed** (`code`: temperature 1, top-p 0.8, top-k 20, presence 1.5; `think`: temperature 1, top-p 0.95, top-k 20; the K-list head, `STATUS.md` 2):

| `--draft` | `code` | `think` |
|---|---:|---:|
| none | 246.0 to 246.5 | 246.5 to 246.6 |
| mtp | 490.8 to 491.5 (501 / 652) | 315.8 to 316.3 (330 / 652) |
| dflash2 | 491.8 to 493.7 (503 / 629) | 281.7 (270 / 437) |
| auto | 480.3 to 482.1 (502 / 664) | 310.6 to 310.7 (330 / 652) |

**A client that sends only a seed** (the full defaults: `code` temperature 0.7, top-p 0.8, top-k 20, presence 1.5; `think` as above; release gate, 2026-12-14):

| `--draft` | `code` | `think` |
|---|---:|---:|
| none | 247.3 to 247.8 | 247.5 to 247.6 |
| mtp | 471.6 to 472.9 (494 / 696) | 316.3 to 316.4 (330 / 652) |
| dflash2 | 509.1 to 511.0 (517 / 662) | 282.5 (270 / 437) |
| auto | 464.8 to 466.1 (495 / 706) | 312.4 to 312.8 (330 / 652) |

Measured on 2026-12-13 on the earlier tree, the same client gave plain 246.2 to 246.7, `mtp` 470.7 / 314.8 to 315.6, `dflash2` 508.8 to 511.7 / 281.4 to 281.7 and `auto` 461.1 to 462.0 / 310.6 to 310.7.

The text hash with drafting equals the plain one in every configuration of the three tables, for every `--draft` setting including `dflash2` (the whole vocabulary: `142ec3a4e0` / `cdeb726a24`; temperature 1 only:
`85313d1e11` / `c22b79df62`; seed only: `644a2c01c0` / `c22b79df62`; the `think` request is the same sampling in the last two). The K-list head decided every column on the card: 0 undecided columns in all
the runs of the last two tables (`RUE_KSTATS=1`: 2,800 to 3,866 columns per server run of four requests; 31 to 41 of the 243 workgroups of the head unsafe per column and 1,590 to 2,414 rescored rows per column, 0.6 to 1.0 % of the vocabulary).
Plain decode with the K-list head is 1.8 % slower than greedy through the server (246.5 against 251 on the earlier tree); in the in-process benchmark the card time per token is 4,027 us against 3,992 us (0.9 %).

With sampling `--draft auto` uses the model's own draft block in both regimes (the DFlash2 drafter proposes its greedy guess, which a sampled draw matches less often); on `think` that is the better choice (310 against 282), on
`code` the forced `--draft dflash2` was faster than `auto` in this run (509 to 512 against 461 to 462 with the defaults on the earlier tree, 492 to 494 against 480 to 482 at temperature 1). That is one prompt and one seed; the rule of `auto` was not changed.
The numbers before the K-list head, from an earlier tree (not re-measured here): a request with a presence penalty ran on the CPU sampler at 175 to 183 tokens per second, and a request with top-k 20 and no penalty ran on the card plain, without drafting.

### 3.3 Prompt reading (tokens per second, `--ctx 65536`; the two long prompts alternate, so every request is a full read)

Release gate, 2026-12-14. Client side (server side in brackets); the first request after a server start includes its warm-up:

| prompt | no drafter attached | with `--draft auto` |
|---|---:|---:|
| `edit8k` (7,810 tokens), first / second request | 4,996 (5,435) / 5,447 (5,472) | 4,924 (5,368) / 5,369 (5,398) |
| `ctx40k` (37,224 tokens), first / second request | 5,047 (5,054) / 5,038 (5,044) | 5,005 (5,013) / 4,995 (5,003) |

Attaching the drafters costs 0.8 to 1.4 % of reading speed (client side: 1.4 and 1.4 % on `edit8k`, 0.8 and 0.9 % on `ctx40k`; server side: 1.2 and 1.4 %, 0.8 and 0.8 %). An earlier run on the same day, before the plain-decode kernel change, gave 5,007 (5,453) / 5,451 (5,475)
and 5,062 (5,069) / 5,050 (5,057) without drafters and 4,941 (5,386) / 5,383 (5,411) and 5,017 (5,025) / 5,007 (5,015) with `--draft auto`. On a still earlier tree, before the draft block's attention cache was written by batched kernels behind each chunk of the read, the same
measurement gave 4,655 / 5,046 (`edit8k`) and 4,748 / 4,740 (`ctx40k`) with `--draft auto` against 4,983 / 5,436 and 5,047 / 5,044 without: 6 to 7 % less (the batched form costs 1.5 us per prompt token on the card by a stage profile, not re-profiled here;
DFlash2's window of 2,048 rows is injected in one plan of 256 rows). The answer text of a prompt is the same in both rounds and with and without drafting (`edit8k` `f2261a1934`, `ctx40k` `21cc7ff84e`); before the fix of the sparse value fetch (`STATUS.md`, 8)
the second round, a read on an engine that had read another long prompt, returned other text (`4c565d2df1`, `915f5132f9`). Decode after a read, same servers: `edit8k` 235 tokens per second without drafting; with `--draft auto` 387 in the first request after
the server start and 576 in the second, for the same text (an answer that repeats parts of the prompt is what the copy drafter can use; not checked for this run. Why the first request after the start is slower than the second was not investigated);
`ctx40k` 234 without, 367 and 367 with. In-process on an earlier tree, `rue-mtpcatch --mode engine --draft auto --n 5300`: reading 998 and 985 ms with `auto`, 981 and 969 ms without.

### 3.4 The verification window, DFlash2 round, MTP chain (milliseconds of card time)

Greedy window, from the earlier run:

| rows W | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 800 positions, version 1.0 | 4.059 | 4.892 | 5.606 | 6.340 | 6.868 | 7.444 | 8.183 | 8.812 |
| 800 positions, with the Infinity Cache flag | 3.734 | 4.549 | 5.222 | 5.955 | 6.553 | 7.195 | 7.860 | 8.446 |
| 800 positions, and the routing plan of the windows (current) | 3.736 | 4.490 | 5.074 | 5.667 | 6.198 | 6.694 | 7.258 | 7.908 |
| 8,000 positions, version 1.0 | 4.291 | 5.248 | 6.005 | 6.756 | 7.399 | 8.028 | 8.830 | 9.513 |
| 8,000 positions, with the Infinity Cache flag | 3.925 | 4.882 | 5.631 | 6.436 | 7.137 | 7.815 | 8.669 | 9.307 |
| 8,000 positions, and the routing plan (current) | 3.929 | 4.757 | 5.490 | 6.121 | 6.771 | 7.461 | 8.050 | 8.582 |

(`rue-wintest --mode cost`: one pass, all rows of the previous window accepted; version 1.0: mean of 3 runs at 800 and 2 at 8,000 positions; the other rows 2026-12-15, both builds interleaved, mean of 6 runs at 800 and 3 at 8,000.) A row adds 0.60 ms at 800
positions and 0.66 ms at 8,000. The MTP draft block's chain of depth 3 takes 0.43 ms; a DFlash2 round (inject and forecast) 0.81 ms.

On the development tree of 2026-12-13, `rue-wintest --mode cost --ctx 800 --kv 2048 --reps 8`, GPU microseconds of one pass with all drafts accepted / with none accepted (a window that commits one row), greedy against the K-list head
(temperature 0.7, top-k 20, top-p 0.8, presence 1.5), one job each:

| rows W | 1 | 2 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|
| greedy, all / none | 4,042 / 4,067 | 4,908 / 5,070 | 6,293 / 6,506 | 7,595 / 7,919 | 8,967 / 9,293 |
| K-list, all / none | 4,092 / 4,106 | 4,996 / 5,175 | 6,416 / 6,718 | 7,784 / 8,316 | 9,238 / 9,694 |

The K-list head adds 1.2 to 3.0 % to a pass with all drafts accepted and 1.0 to 5.0 % to a pass with none. A window pass is submitted in chained groups of about 1 ms with a mark between them; the count of groups (marks per slot: 16, so at most 17 groups) was 5 to 11 for
every dense plan built in the server runs of those jobs (10 at most in the final jobs), K-list plans 5 to 10 (`RUE_WIN_GROUPS=1`); the sparse plans were not counted (the context of those runs was short; the window tests across positions 2,051 and 8,000 with K-list settings passed).

### 3.5 Agreement with llama.cpp

On 512 teacher-forced positions of mixed text the card agrees with llama.cpp (b344b48, CPU) on the top-1 token in 92.0 % of positions, with a mean KL
divergence of 0.0230. llama.cpp's own other execution path scores 0.0193 on the same metric (an earlier comparison of llama.cpp against its own prefill graph and against a run without weight repacking gave 0.0194 and 0.0219),
and this engine's CPU reference modes score 0.0206 and 0.0219 against llama.cpp: the model amplifies rounding differences (section 4), so this is the level at which two correct evaluations agree.
By a strict reading the card is marginally above this floor (0.0230, confidence interval 0.0188 to 0.0280, against 0.0193; `ARCHITECTURE.md`, 10). These figures were measured on an early tree of the project
(plain decode then about 232 tokens per second) and not repeated on the release tree; the decode-path tests of the release (`ARCHITECTURE.md`, 10) check the engine against itself and against its CPU reference.

### 3.6 Memory on the card

At a 65,536-token context: 16.7 GiB plain, 19.7 GiB with both drafters and the batched reading workspace, on a card with 20,464 MiB.

## 4. Caveats that matter

* **The model amplifies rounding differences.** Two correct evaluations of the same prompt can produce different text: a relative perturbation of 2^-23 in a block's
  input changes its routed output by 1e-3 to 1e-2, and generations separate wherever the two best tokens are close. This holds for other engines, for two
  execution paths of one engine, and for this engine with a different prompt-reading path. Greedy `code` text hash `4e902ff4bf` and `think` `056a6a3ef5` are the ones
  of the measured tree; an earlier tree whose server read the short prompts with decode steps instead of the batched path gave other (equally valid) text.
* **Drafting acceptance moves with the text.** On two equally valid continuations of the `code` prompt (the greedy text and the text of a client that sends only a seed, 3.1 and 3.2) the same engine accepted 77 and 71 % of drafted tokens with `--draft mtp` (510 of 660 and 494 of 696) and 75 and 78 % with `--draft dflash2` (535 of 716 and 517 of 662).
  A speed-up measured on one text is not a promise for another: `think` (no repeats, hard to predict) gains 1.3x, `code` 2.1x, a copy-heavy answer more.
* **A cached conversation is not a cold read.** The session keeps the last conversation and one snapshot; a request that extends it reads only the new tokens, so repeating one prompt is a
  reading measurement only when another prompt came in between (3.3 alternates two long prompts, so every request there is a full read). A full read of a prompt gave the same text in every case
  tested, whatever the engine had read before (3.3: two prompts, two rounds, with and without drafters; the poison tests of `STATUS.md`, 8). A request that continues a cached conversation can give
  different, equally valid text, because the cached rows were computed by other paths or in chunks that ended elsewhere (`STATUS.md`, 8). The first request after the server starts includes warm-up
  (4,996 against 5,447 tokens per second on `edit8k`).
* **Reading with drafters attached is slower** (0.8 to 1.4 %, 3.3).
* **Sampled code with `--draft auto` does not reach 500** (461 to 486, 3.2): the drafters propose their best guess and a sampled draw matches it less often; the MTP block has keyed noise on its proposals, DFlash2 has none.
* **The host thread matters.** Greedy decode spins one host core at every token boundary (look-ahead). On a heavily loaded host (load average 35 to 62), an earlier tree measured 210 to 227 tokens per
  second with look-ahead and 197 to 221 without it, against 232 to 237 on an idle host at that time.
* **Numbers are one card, one model file, three days (2026-12-12 to 2026-12-14),** two to three runs each. No other card, driver, model file or context length beyond those named was measured.

## 5. Other engines, same card, same model file, same client

Measured on 2026-12-12 with the same four prompts, the same client (`tools/bench/rue_speed.py` as it was at the time) and the same card state; this engine on 2026-12-14 (sections 3.1 and 3.3). Decode in tokens
per second, the mean of two rounds. "Plain" means speculation off. Reading is the first request, client side, and is not a like-for-like number across engines: each engine has its own chunk or batch setting.

**What this section supports, in plain words.** On one Radeon RX 7900 XT with this model file, at stock settings, rue v1.0.0 was faster than each of the four other engines we could run, in each of the five columns below: plain decoding 1.33 to 2.25 times as fast as the others, code with drafting 1.36 to 2.41, thinking text 1.53 to 2.15, reading a 7,810-token prompt 1.16 to 2.27 and a 37,224-token prompt 1.20 to 2.76 (this engine is 33, 36, 53, 16 and 20 % ahead of the next fastest engine in the five columns). "The fastest engine for this card and this file" is a statement about those four engines, those versions, this client and these four prompts, and nothing wider:
other engines exist that were not run; every other engine was measured by us, not by its author and not tuned for this file; none of them was run on the file it was built for; and **none was run with the Infinity Cache flag of `FINDINGS.md` section 1.7** (nor was this engine in these tables), which took 3.4 to 6.4 % off this engine's plain token on a preload shim, so whether the others gain from it is not known. The published prompt-reading figures of others (section 7) are higher than this engine's, and no claim is made against them.

The table gives the best measured value of every engine in every column (the setting that gave it may differ between columns); the tables of the engines' own default launches follow. Ratios are this engine's value divided by the other engine's.

| engine (version) | plain | `code` with its fastest speculation | `think` | reading, 7,810-token prompt | reading, 37,224-token prompt |
|---|---:|---:|---:|---:|---:|
| **rue v1.0.0** | **252** | **538 (DFlash2), 527 (auto), 511 (MTP)** | **342 (MTP), 338.5 (auto), 312 (DFlash2)** | **4,996** | **5,047** |
| Citron 1dae5ce | 190 (rue 1.33x) | 396 (1.36x) | 211 (1.62x) | 3,356 (1.49x) | 3,778 (1.34x) |
| AMD-Engine fdb3d1f + community patches | 175 (1.44x) | 303 (1.78x) | 223 (1.53x) | 4,308 (1.16x) | 4,213 (1.20x) |
| Strata 0.1.79 | 112 (2.25x) | 252 (2.13x) | 177 (1.93x) | 2,660 (1.88x) | 3,290 (1.53x) |
| llama.cpp Vulkan b344b48 | 132 (1.91x) | 223 (2.41x) | 159 (2.15x) | 2,202 (2.27x) | 1,827 (2.76x) |

The same engines in their default launch (decode: the engine's fastest speculation in the default run; reading: the engine's own default chunk or batch):

| engine | plain | `code` | `think` | reading 7,810 / 37,224 |
|---|---:|---:|---:|---:|
| Citron 1dae5ce | 190 | 389 (DFlash2) | 206 (DFlash2) | 3,356 / 2,943 (auto batch 768) |
| AMD-Engine fdb3d1f + community patches | 173 | 303 (MTP depth 3 + suffix) | 216 to 223 (MTP) | 4,293 / 4,213 (`--prefill f16`, the setting of every run) |
| llama.cpp Vulkan b344b48 | 129 | 219 (MTP depth 3) | 151 (MTP depth 3) | 2,194 / 1,827 (context 32,768 / 65,536) |
| Strata 0.1.79 | 112 | 252 (DFlash2) | 169 (DFlash2) | 2,660 / 3,290 (chunk 32,768; 1,999 / 1,985 at its default chunk of 4,096) |

Where the two tables differ: Citron with its prompt batch forced to 4,096 reads the long prompt at 3,778 and decodes `code` at 396 and `think` at 211 (its `think` rounds were 202.3 and 220.1; its reading of the short prompt then falls to 1,527); llama.cpp's best single cells are `code` 222.8 (MTP depth 3, context 32,768) and
`think` 158.5 (MTP depth 2, context 65,536; 155.3 with depth 3 at 32,768); Strata's `think` ranged from 151 to 177 between starts and rounds (169 is the mean of two rounds on two starts). AMD-Engine's `think` is 223.1 with MTP depth 2 and 216.4 with depth 3; its plain decode is 175.0 in a run with fewer environment switches set (`PF_MAX_TOK` 1,024 instead of 2,048 and the speed switches such as `AMD_ENGINE_MVR_IQ_FAST` and `ATTN_SPARSE_AHEAD` not set) against 173.4 with them set (the run of the default-launch row), and its short-prompt reading was 4,308 in a repeat run against 4,293 in the first. llama.cpp's plain decode is 131.6 and its short-prompt reading 2,202 with `GGML_VK_MAX_NODES_PER_SUBMIT=300` against 129.5 and 2,194 at the default of 100 (context 32,768). Strata's cells are means over two starts, as its output differs between starts (`code` 253.6 and 249.6, `think` 169.4 and 169.4, `think` best round 176.5).
The README table uses the first table. Against every other engine's default-launch value the ratios are larger (for example 1.38x for `code` against Citron's 389).

AMD-Engine's reading was run with `--prefill f16` in every run. Its `--prefill split` mode, which its documentation describes as the more exact form (read 2026-12-14), was not measured here;
the same documentation gives 2,500 to 2,750 tokens per second for it on an RX 7900 XTX with earlier kernels. So the AMD-Engine reading figures above are those of its f16 mode, and whether that mode is as exact as the others was not tested.

**Fairness limits.** The comparison is fair in what it states (same card, file, client, prompts, greedy decoding, power cap), and it is limited in these ways:

* No other engine was run on a file it was built for. Citron targets GSQ-RCO IQ3_XXS (its automatic reading batch of 4,096 applies only to that exact file; this file got 768); AMD-Engine targets Unsloth UD-IQ4_XS on an RX 7900 XTX, its current head refuses this file and the numbers are from a patched older commit; llama.cpp has no sparse attention on Vulkan; Strata is a general engine. This engine is built for exactly this file.
  Each engine may do better on its own file or with its author's settings: AMD-Engine publishes 298.6 to 331.9 tokens per second of decode on an RX 7900 XTX with UD-IQ4_XS. No author was asked for better settings, and none of the other engines was tuned for this file by us.
* The context windows differ: this engine decoded at 16,384 and read at 65,536; Citron 65,536; AMD-Engine 131,072; llama.cpp 32,768 to 131,072 depending on the row; Strata 131,072 with 32,768 resident.
* AMD-Engine's documentation asks for the power level `high`; the runs used `auto` (the memory clock still sat at 1,249 MHz in every busy sample).
* None of the other engines is bit-exact between plain and speculative decoding on this file; this engine is (3.1). Their texts differ, and speculative speed depends on the text.
* Each number is one configuration of one version on one day; the card moves by 2 to 3 % between jobs (section 1).
* "Faster" here means tokens per second in the four kinds of work above. It is no statement about quality, features, other models or other cards.

What had to be done to run each engine on this file (from the test runs):

* **Citron** (kazuho/citron, commit 1dae5ce, built from source): one local patch, because it refuses cards whose name does not contain "7900 XTX" (changed to
  match "7900 XT"); the second shard had to be reachable under the file-name pattern it derives (two symlinks); the DFlash2 drafter was the BF16 GGUF its README
  names, converted to Q8_0 with its own `llama-quantize`. Reading with its default batch is 3.3K (8K prompt); 3.75K at 37K with a forced batch of 4,096 (a second small local patch, an environment switch, forces the batch).
* **AMD-Engine**: its current head (c6c6b28) **refuses this file** (329 of 912 tensors have another layout, `file_type` 26 instead of the 30 it expects). The numbers
  are from commit fdb3d1f plus a community patch set of 17 patches that adds the IQ3_S, IQ3_XXS, IQ2_* and IQ1_M kernels (built result 4c9629b): a modified engine, not upstream. Its
  edit8k answers are 458 tokens, the others' about 215, so its edit8k decode is measured on a different text. Its reading was run with `--prefill f16` (see above).
* **llama.cpp**: mainline loads and runs the file without changes (built with `-DGGML_VULKAN=ON`; `RADV_PERFTEST=nogttspill` set). Its sparse-attention path is not implemented
  on Vulkan, so it uses dense masked attention. MTP depth 3 was its best setting for `code`, depth 2 for `think`. Its n-gram table stays on the CPU side.
* **Strata** (launcher 0.2.29, engine 0.1.79; installed binaries, nothing built): "plain" had to be `--drafting off` plus `--set suffix-draft=0`, because
  `--drafting off` alone leaves a prompt-lookup drafter on; its launcher refuses the DFlash2 flags, so DFlash2 runs through the server's restart path with the run configuration of the
  launcher. Its output is not bit-deterministic between starts even at temperature 0 (`think` 151 to 177 depending on the text it produced).

Caveats that apply to every row: speculative decode speed depends on the text and every engine's text differs (none of the other engines is bit-exact between plain and
speculative decode on this file; this engine is, section 3.1). `edit8k` and `ctx40k` use thinking effort "low", so the number of reasoning tokens inside the generated
tokens differs between engines. KV precision and attention path differ (Strata int8 with 32,768 cells resident, AMD-Engine and Citron q8, llama.cpp f16).
Strata's reading figures of 2,660 and 3,290 are with a chunk of 32,768; at its launcher default (4,096) they are 1,999 and 1,985.

## 6. How to reproduce

Build (`README.md`), set `RUE_MODEL` and `RUE_NGRAM` to the two model files, and for DFlash2 give the drafter with `--drafter FILE` (or `RUE_DRAFTER`).

```
# decode: one server per configuration (none | mtp | dflash2 | auto)
build/src/cli/rue serve --backend gpu --ctx 16384 --draft auto --port 18500 --quiet &
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think
# sampled: whole vocabulary, then a client that sends only the temperature, then one that sends only a seed (the server's defaults: USAGE.md 4.1)
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think \
    --extra-json '{"temperature":1.0,"seed":7,"top_k":0,"top_p":1.0,"presence_penalty":0}'
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think --extra-json '{"temperature":1.0,"seed":7}'
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think --extra-json '{"temperature":null,"seed":7}'
# reading: a fresh server with the long context; the two prompts alternate, so every round is a full read and the hash column must be equal across rounds
build/src/cli/rue serve --backend gpu --ctx 65536 --draft none --port 18501 --quiet &
python3 tools/bench/rue_speed.py --port 18501 --rounds 2 --only edit8k,ctx40k
# the same through a script that starts and stops the server: tools/rue-prefill-speed.sh CTX ROUNDS ONLY DRAFT
# in-process plain decode (no server), prints the token-stream hash
build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384
# the verification window cost table
build/src/engine/rue-wintest --mode cost --ctx 800 --kv 2048
build/src/engine/rue-wintest --mode cost --ctx 8000 --kv 8448
# drafting never changes the text: the client prints a hash of the generated text in each line; run once with --draft none and once with another setting
# and compare the hash column (a different hash means different text)
```

`rue_speed.py` prints one line per request: tokens read and the reading rate, tokens generated and the decode rate, total time, and the text hash. Other
engines are measured by pointing the client at their OpenAI-style port; for engines that take the reasoning effort in another form use `--effort-style kwargs` or `none`.
The comparison runs used `--effort-style strata` for Strata and `kwargs` for llama.cpp and AMD-Engine; Citron accepts only `off`, `low`, `high` and `xhigh`, so its client sent `off` where this one sends `none` (rue accepts both).

## 7. What others have published

On 2026-12-14 we looked for published speeds of Qwen4-35B-A3B on Radeon RX 7000 cards (repository READMEs, release notes, llamaperf.com, forum posts). **We found no published measurement of this exact model file on a Radeon card.** What we found is self-reported, uses
other quantisations, other cards (the RX 7900 XTX has 24 GB and about 20 % more memory bandwidth than the RX 7900 XT), other operating systems and other prompts, and none of it was reproduced by us. It is listed so that the claims of this repository can be read against it, not as a comparison:

| source (read 2026-12-14) | card | quantisation | engine | decode, tokens per second | prompt reading, tokens per second |
|---|---|---|---|---|---|
| AMD-Engine README (2026-12-12) | RX 7900 XTX | UD-IQ4_XS | AMD-Engine, MTP and n-gram | medians 298.6 (1.3K prompt), 331.9 (19.5K), 311.5 (reasoning), 267.6 (250K); 306.4 to 338.5 with its opt-in sparse decode | cold 5,244 / 5,155 / 3,574 / 4,651 |
| Citron README | RX 7900 XTX | GSQ-RCO IQ3_XXS | Citron with DFlash2 | English 180.3 / 234.5, Python 176.9 / 303.3 (65,024-token prompts) | 4,556 |
| llamaperf.com, RX 7900 XT page | RX 7900 XT 20 GB | 5-bit hybrid with MTP | Avalon (a llama.cpp fork on ROCm) | 125.8 (253,626-token prompt, vision) | **6,187.8** |
| the same page | RX 7900 XT | UD-IQ3_XXS | patched Strata with MTP | 140 to 176 | about 3,400 |
| a GitHub repository for this card, Windows | RX 7900 XT | IQ3_XXS family | Strata fork with many environment switches | 161 to 181 | 3,741 / 4,779 / 5,269 (4K / 16K / 64K prompts) |
| llamaperf.com, RX 7900 XTX page | RX 7900 XTX | UD-IQ4_XS | Strata fork (Carnelian), Windows, overclocked | 214.8 chat; DFlash2 270.7 median, bursts to 435 on structured code | 5,900 to 6,400 (4K to 32K) |
| the same page | 2 x RX 7900 XTX | IQ3_S | modified Strata, MTP and suffix | 277 headline, 252 to 267 sustained, about 650 peak on suffix-matched turns | 8,400 |
| the same page | RX 7900 XTX | UD-IQ4_XS | llama.cpp HIP / Vulkan | 112.6 to 127.5 | 4,027 |
| a Strata fork for the RX 7900 XTX on GitHub (read earlier, not re-read on 2026-12-14) | RX 7900 XTX, Windows | GSQ-RCO IQ3_S | Strata fork with DFlash2 | 250 to 274 | 7,838 to 8,625 |

What this says about the claims of this repository:

* **Decode.** The decode speeds of this engine (252 plain, 538 code, 342 thinking text, medians over 700 tokens of greedy text) are above every plain figure we found (the best no-speculation figures were 165 to 180 on an RX 7900 XTX) and above every published single-card decode median or mean we found
  (270 to 332 on an RX 7900 XTX with other quantisations, up to 338.5 in AMD-Engine's opt-in sparse decode; 125 to 190 on an RX 7900 XT). Against 338.5 the thinking-text figure of 342 is level, not ahead: the prompts differ. Published bursts (435) and a two-card peak (about 650) are higher than our medians, and our copy-heavy decode after a long prompt (576 in 3.3) is below that peak. These are different quantisations, prompts and operating systems: not like-for-like.
* **Prompt reading.** Published reading speeds are higher than ours (4,996 to 5,447): 6,188 on an RX 7900 XT with a 5-bit hybrid file and a 253,626-token prompt, 5,900 to 6,400 and up to 8,625 on the RX 7900 XTX with other engines and files (unverified). **We therefore make no claim of the fastest prompt reading against published figures.** The claim of this repository is limited to the five engines measured together on this card and file (section 5).
* If you have measured Qwen4-35B-A3B faster than this on a Radeon RX 7000 card, with any engine, please open an issue with the card, driver, engine and version, model file and checksum, prompt, and the command (`CONTRIBUTING.md`). We will add it here and measure it on our card where we can.

## 8. Version 1.3.0: a long context, Ministral 5 Nano, smaller cards

Measured on 2026-12-20 on the same card as everything above, but with the card tuned as in `CARD-TUNING.md` (memory clock 1,300 MHz, -150 mV, power cap 253 W): the card setting the developers run at, so these figures are not the stock figures of sections 3 and 5 (plain decode 285 against 272). Same client (`tools/bench/rue_speed.py`, `rue_speed.py` prompts; `research/q4ctx/in/speed_ctx.py` for depth).

* **Qwen4 at 131,072 tokens**: the table of `README.md` ("Qwen4 at v1.3.0") is `research/q4ctx/RESULT.md` section 3 (gate 4); the release gate re-ran the hash cells on the merged tree (`RELEASE-v1.3.0.md`).
* **Ministral 5 Nano**: `research/m5n/SPEC.md` (decode, copy drafting), `CTX.md` (128,000 tokens: reading 407 to 491 tokens per second, decode 61 to 72, needles), `CACHE.md` (prompt reuse). Tool: `rue-ncgpu bench|spec`, `rue-ncqa`. One reference measurement of llama.cpp on the same file (Vulkan, `-ngl 99 -ot exps=CPU`, `llama-bench`: pp512 168, tg128 24.6 tokens per second) was made during development, with its own tool and at a short context; it is not a like-for-like comparison and the engine's own numbers are at 512 to 4,096 tokens of context.
* **Smaller cards, emulated** (`RUE_VRAM_LIMIT_MIB`; `README.md`, "Smaller cards"): Qwen4 with `--offload auto` at 16,368, 12,272 and 8,176 MiB, Ministral 5 Nano at the same sizes. The method: the heap size and budget the engine sees and every device allocation are capped; the card's memory speed, compute units, Infinity Cache and link are those of the 7900 XT. The text equals the full card's at every size (the four prompts through `rue serve` for Qwen4, the token hashes of `rue-ncgpu spec` for Ministral).
