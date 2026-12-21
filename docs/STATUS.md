# Status and known limits

What works, what does not, and why. Each item says what was measured or read in the source. Measurements are from the setup of `BENCHMARKS.md`
(one RX 7900 XT, Mesa RADV 26.3.1, one model file, 2026-12-13 and 2026-12-14).

## What works

* Plain decode of the model on the card through `rue serve` and `rue generate`: 272 tokens per second, 269 in the in-process benchmark (release v1.2.0, measured 2026-12-15; v1.0.0 measured 252 and 250).
* Drafting with the model's own draft block (MTP), the DFlash2 drafter (optional file) and a copy drafter; every drafting configuration produces the same
  text as plain decode (greedy, sampled over the whole vocabulary, and sampled with top-k up to 32, top-p and penalties). 594 to 612 tokens per second on the code prompt, 350 to 374 on the thinking prompt (greedy, release v1.2.0).
* Sampling on the card with the server's own defaults (top-k 20, top-p, presence penalty), exact against its CPU twin, at 246 tokens per second plain and 310 to 512 with drafting (`BENCHMARKS.md` 3.2).
* Batched prompt reading on the matrix cores: 5,300 to 5,575 tokens per second (release v1.2.0), about 1 % less with drafters attached.
* OpenAI-style and Anthropic-style endpoints, streaming, tools in the prompt format, prompt reuse for a conversation, cancellation, an API key.
* The CPU reference (`--backend ref`) as the specification and test oracle.

## Known limits

### 1. Plain decode of 300 tokens per second was not reached

Plain decode takes 3.69 ms of card time per token on this release (269 tokens per second in process, 272 through the server; v1.0.0 took 3.97 ms, 250 and 252). A token reads about 2.41 GB of weights (every tensor byte of the file; see below for what the engine streams); the streaming ceiling measured on
this card is 791 GB/s, so reading the weights takes 3.05 ms at best (328 tokens per second; plain decode reaches 82 % of that, 77 % in v1.0.0) if every byte streamed at the ceiling. 300 tokens per second is 3.33 ms,
which would need the whole token, including every small dependent stage, at 91 % of that ceiling (2.41 GB in 3.33 ms is 723 GB/s): 0.36 ms above the target, against 0.64 ms in v1.0.0. The measurements say why that does not happen:
large matrices reach 91 to 97 % of the ceiling, but matrices below 2 MB run at 450 to 650 GB/s, a dependent stage costs 1 to 1.6 us whatever it moves (the
greedy plan has 347 of them, section 4 of `ARCHITECTURE.md`: 0.35 to 0.55 ms of the 3.69 ms; added to the 3.05 ms of an ideal stream that is 3.4 to 3.6 ms, 278 to 294 tokens per second, as a rough estimate), and the attempts to hide those costs (reading weights ahead, replacing barriers by in-kernel counters,
fusing across the dependency) were measured and are zero-sum or slower. What remains is fewer bytes per token, which means other weights (a smaller quantisation
or fewer routed experts per token), or a different driver behaviour. This is a conclusion from the measurements, not a proof.

What the study of 2026-12-14 added (numbers, conditions and what was not tested: `FINDINGS.md` sections 1.7, 3, 6.8 to 6.10 and 9; none of it is in the released speeds):

* **The floor.** The 2.41 GB above are every tensor byte of the file. The engine streams 2,094.7 MB of weights per token at the positions of the plain benchmark (2,115.7 MB from position 2,051 on) and moves another 126 MB for the recurrent state (read and written) and about 14 MB of attention cells: about 2.2 GB. A synthetic token with the engine's real stage list and byte counts and **every wait removed** takes 2,832 us (781 GB/s, 353 tokens per second); 300 tokens per second (3,333 us) is 85 % of that floor and 350 is 99 %.
  The engine's 3,969 us were 1,137 us above it (557 GB/s, 70 % of the 791 GB/s ceiling); on this release the 3,686 us are 854 us above it (600 GB/s, 76 %). Where those 1.1 ms go: per stage type, per boundary and in one traced stage, `FINDINGS.md` section 3.
* **The exact levers that were measured, with their corrected sizes** (all keep the output bit-identical; plain decode unless stated). The Infinity Cache can be told not to allocate weights: **-3.4 % (weights only) to -6.4 % of the token time, +3.5 to +6.9 % tokens per second** [the in-process rates measured +3.4 to +3.5 % for the weights-only variant and +6.9 % for the 64 MiB variant], token hash unchanged in 12 of 12 runs, measured with a preload shim on the plain benchmark only (a second person reproduced the weights-only case: -3.6 %); the round loop, the server, prompt reading and long context were not run under it, code and thinking text are computed from window costs (+3.5 % and +4.7 %). Since v1.1.0 the engine sets the flag itself, and `RUE_IC_SWITCH` (default 1) turns it off while a prompt is read in batches, which is what keeps reading where it was (`FINDINGS.md` 1.7, `USAGE.md` section 8); the round loop, the server and long context have been run under it since then.
  A barrier-free chain with counters and weight loads before the wait: -12.7 % on a synthetic token, expected 1.5 to 7 % in the engine (central 3.5 %), not built, and unsafe unless every activation read is coherent (`FINDINGS.md` 3.2, 9). Moving the attention gate rows -0.15 %, the expert-kernel prologue overlap -0.15 %, a larger compiler scheduler window -0.35 % (needs a driver the user builds). Lazy state write-back 0 to +0.5 % and a lossless BF16 repack +0.3 to +0.7 % (both computed, not timed).
* **What does not add anything:** host cores, the integrated GPU and weights over PCIe (at most +0.8 %), entropy coding, duplicates, low rank or pair fusion of the stored weights, a persistent dispatch for the token, the second-queue prefetcher (-1.7 % when built into the engine, and it competes with the cache flag), non-temporal loads, a newer driver release (`FINDINGS.md` 6.1, 6.8 to 6.10).
* **Expected and upper-bound speeds on the stock card if the exact levers above were built** (projections from the figures above, with overlaps removed; **not measurements and not promises** [assumption]); today's values are the upper ends of the released ranges:

  | tokens per second | plain | code (DFlash2) | thinking text (MTP) |
  |---|---:|---:|---:|
  | released v1.0.0 | 252 | 540 | 343 |
  | the cache flag in the engine and the two smallest items, built | about 270 (+7 %) | about 560 (+4 %) | about 358 (+4 %) |
  | **measured, 2026-12-15** (v1.1.0: the flag with `RUE_IC_SWITCH` and the three plain-token items, that projection row built; the plain figure is unchanged in v1.2.0. Percentages against the v1.0.0 row) | **272 (+7.9 %)** | **574 (+6.3 %)** | **363 (+6.0 %)** |
  | plus the open leads of `FINDINGS.md` section 9 at the middle of their ranges (counter edges, lazy state write-back, the BF16 repack, the expert pair cost, the hyper-connection read at 2 and 3 columns, the draft-head correction; the sum is not a measurement) | about 282 (+12 %) | about 582 (+8 %) | about 377 (+10 %) |
  | upper bound: every exact lever at the top of its range, no overlap penalty | about 321 (+27 %) | about 610 (+13 %) | about 405 (+18 %) |

  So 300 tokens per second plain is above the expected figure and below the upper bound: it is not excluded, and it needs both large levers to work. The code and thinking figures rest on window costs that were not run under the flag.
* **Changes of the weights** (fewer bits for the hyper-connection and shared-expert weights, 6 instead of 8 routed experts per token, the state in bf16) were examined **on paper only** and are not part of this engine: by arithmetic on bytes they add up to about +12.5 % of plain speed (+17 % with 6 experts), they change the output, and no quality measurement exists.

### 2. Some sampling settings at temperature above 0 do not draft, and use a CPU sampler

Drafting verifies drafted tokens against draws that depend only on seed, position, the logits of the row and (with penalties) the counts of the tokens generated so far; that holds for greedy requests, for sampling
over the whole vocabulary without penalties, and for the K-list head: `top_k` 1 to 32 (1 to 25 when a penalty is set, because a verification window of 8 rows carries up to 7 drafted tokens into the 32-entry lists), any `top_p`, any presence, frequency
and repetition penalty, which run exactly on the card in plain steps and in windows. What does not: `top_p` below 1 without a `top_k` (the nucleus of the whole vocabulary needs the sum over all 248,320 logits; the card decides it when
the 20 best entries already reach `top_p`, otherwise the CPU sampler does), a penalty without a `top_k`, `top_k` above the limits and a repetition penalty <= 0 run without drafting and read the logits back (1 MB per token; 188.7 tokens per second when
measured, against 232 for the card paths then). The server's own defaults always set `top_k` 20, so they run on the card and draft (`USAGE.md`, 4.3); a client reaches the CPU sampler only by sending `top_k: 0` or a large `top_k` with a penalty or a `top_p` below 1.
The K-list head's threshold bound is empirical like the greedy head's (measured maximum times 1.5, no violation in the tens of thousands of columns compared); a column it cannot decide takes an exact slow path (full logits and the CPU twin of the head), which fired 0 times in those columns and is tested by forcing it (`RUE_KHEAD_FORCE`).
Drafting acceptance under sampling is lower than under greedy (the drafters propose their best guess): 462 to 512 against 527 to 540 on the code request.

### 3. Windows up to 16 rows, cut at position 2,051

A verification window holds 8 rows by default and up to 16 with `--window-rows` / `RUE_WINDOW_ROWS`; the plans, the cost table and the hand-over's width table cover 9 to 16 (v1.1.0).
**The card study of the wide windows fails** (`tools/window/kbench_widths.sh`, the `wide` job of the gate: 12 of 19 configurations fail, 37 % passed), so every released number of v1.1.0 and v1.2.0 is at 8 rows and the
wide cap is an accepted setting whose cost per kernel is not yet known. Wider windows (24, 32) were designed and not built. A window never spans position 2,051, where attention changes from the dense
plan to the indexer plan (the sparse plan leaves unused selection entries unset, so it cannot serve earlier positions); the windows that start at positions 2,044 to 2,050 are narrower.
The copy drafter uses wide windows behind matches of 24 tokens or more (`copy_wide_min_len`; a CPU replay gave 12 to 19 tokens per round at widths 16 to 32, and 17 % on whole-file rewrites; replay only, not measured on the card).

### 4. Context limit 131,072

The indexer plan runs `idx_select` with 16 candidates per thread (16,384 blocks of 4 cells) up to a context of 65,536 cells and with 32 above (up to 32,768 blocks = 131,072 cells); a larger context is
refused at load. The DFlash2 drafter is switched off at positions of 131,056 and above. **The card is full at 131,072 with the f16 cache**: with `--draft none` it holds the whole context (19,256 MiB used of
20,464, 1,090 MiB free after the read) and with `--draft mtp` / `auto` it reads in chunks of 2,048 tokens and drafts with MTP and the copy drafter; the DFlash2 drafter does not fit beside them (`docs/USAGE.md`, `--ctx`;
`research/q4ctx/RESULT.md` has the table). The lossy `--kv q8` / `q8q4` / `nvfp4` formats leave room for both drafters. The indexer was checked against its CPU reference on real text up to position 131,000 (last attention layer only;
`rue-prefillparity --mode idxcheck`); sparse attention at long positions was read end to end with planted facts at 2, 25, 50 and 90 % of 118,000 tokens.

### 5. One live sequence on the card

The card holds one sequence state. A second session takes it over and the first re-reads its prompt when it is used again (`--slots` above 1 thrashes). No concurrent clients were tested.

### 6. The head's bound table is valid for one model file

The two-stage head's per-workgroup error bounds were measured on one file's output matrix (`ARCHITECTURE.md`, 6). The engine now fingerprints the matrix at load (0.08 to 0.09 CPU
seconds) and falls back, with one warning line, to the exact full head for any other file: correct, 7 % slower (230.9 against 249.0 tokens per second in the in-process benchmark, same tokens).
A table for another file is made with `tools/headstudy` (`tools/headstudy/README.md`). The bound itself is empirical (measured maximum times 1.5): 0 violations in the
calibration and held-out positions, no proof.

### 7. Prompt-reading dense products use an accumulator form that differs from decode's

The matrix-core products start the int32 accumulator at a float bit pattern and apply the weight scale with one fused multiply-add, so the integer part is exact (all sums below 2^22) but
the float step differs from decode's; the error is below one integer count per 32-weight group, within the kernels' tolerance of 1e-5 of the sum of absolute terms. The model amplifies such
differences: after a batched read the first decode step has the same top-1 token as after a decode-step read in every case tried, but the greedy streams separate wherever the margin between the two
best tokens is small (identical for 5 to 42 of 64 tokens, 10 of 32 in one case), and both streams are valid.

### 8. A request that continues a cached conversation can give different text from a cold read of the same prompt

The rows kept in the session stay as they were computed: the answer by decode steps or verification windows, the earlier prompt in chunks that ended at other positions. A fresh read of the whole prompt computes
all of them in chunks (except the last token, which goes through a decode step). Both are correct evaluations (`ARCHITECTURE.md`, 10), and they differ in the way two correct evaluations of this model differ: a prompt fed in parts against the same tokens in one feed gave
a first-token KL of 1.4e-3 to 5.2e-3 in five cases (a 2,099-token text split in four different ways, a 5,300-token text cut at 4,099) and 5.5e-2 in one case where the two best next tokens were 0.47 logits apart.
`cache_prompt: false` forces a full re-read. With drafting on or off the text of one request in one cache state is the same (greedy, or sampled with a fixed seed).

In the cases tested, the state after a full read did not depend on what the card's memory held before. Before the fix of the sparse value fetch it did. The sparse attention of the batched read loaded the
not yet written value cell behind a chunk's last row and multiplied it by a probability of exactly zero; a negative leftover value made that a negative-zero term, which, as far as the experiments show (the instruction set was not checked), changes the matrix-core sum: 8 to 19
of the 128 output scales of that row changed, by one unit in the last place in the case that was inspected. The model amplified it: against the same read on fresh memory the first-token KL was 3.5e-4 to 5.1e-3 with
the top token unchanged in the 12 comparisons made with the test tool (the old fetch can be switched back on for this: `RUE_PF_ATTN2_ABL=256 rue-pfpoison --mode right`), and through the server the second of two
alternating reads of a 7,810-token and a 37,224-token prompt returned other answer text than the first. Exposed were reads in which the last row of a chunk sat at an even position from 2,052 on (for example every prompt
of even length above 2,052 tokens) on an engine that had read a long prompt before. The fetch now loads zero there, as the dense form always did. A poison mode guards it: before every
chunk the plan's workspace and the staging rows are filled, and at the start of every read the sequence's not yet written cells, with zeros, finite patterns, NaN or random words (or the cells are left as the previous read
left them; another prompt's leftovers in `gpu_pfpoison_right`), and the sequence state has to come out bit-identical (`ctest -R gpu_pfpoison`, `DEV.md`).

### 9. Tested on one card, one driver

RX 7900 XT 20 GB (Navi 31, PCI id `0x744c`), Mesa RADV 26.3.1, Linux, one host. The default device choice is the first RDNA3 desktop card (Navi 31 / 32 / 33, by PCI id or by the RADV name; `src/vk/gpu_family.cpp`); any other device needs `RUE_DEVICE` and gets a warning. Nothing that depends on the number of compute units or on the memory size was found in the sources (the memory plan follows the driver's budget; the only compute-unit figure is printed by `rue-vkinfo`); the kernel parameters (workgroup sizes, tiles, lanes) and the drafting policy's cost table were tuned and measured on the 7900 XT, so another card may run slower than it could.
Cards with less memory were **emulated** on the 7900 XT (`RUE_VRAM_LIMIT_MIB`, `README.md`): the engine's memory plan, warnings and text are those of a smaller card; its speed is not (memory bandwidth, compute units, Infinity Cache size and the PCIe link differ). The 7900 XTX, 7900 GRE, 7800 XT, 7700 XT, 7600 / 7600 XT were never run. The look-ahead loop relies on the driver executing a host-set event wait in a command buffer, which the Vulkan validation layer does
not accept (`ARCHITECTURE.md`, 4.2); `RUE_GATE=sem` is the legal fallback, 2 tokens per second slower. A step that is queued when the process is stopped with SIGSTOP or killed with SIGKILL leaves the card waiting until
the kernel driver's job timeout. A host thread is spun at every token boundary: on a loaded host decode is slower.

### 9a. Qwen4 on a card that is too small

When the weights, the sequence state and the workspaces do not fit the device-memory budget, `--offload auto` keeps the routed experts of the last layers in system memory and the card reads them over PCIe (`docs/USAGE.md`, section 2). The text is bit-identical to the all-VRAM text (4 of 4 benchmark prompts at 16 GB and at 12 GB emulated, `README.md`); decode is slower (the share of experts on the host sets the cost). Drafting helps less there: on the thinking prompt `--draft auto` was slower than `--draft none` at 12 GB and at 16 GB (a verification window reads more distinct experts from the host); on code it was faster. The amount of memory the plan keeps for state and workspaces is an estimate from the measured use of the tested card (1.8 GiB plus 20 KiB per cell of context, 3.1 GiB at 65,536 cells; the drafters asked for, 1.9 GiB, are added when layers move anyway); a real card with other overheads (a desktop on the same card) can run out after the load, in which case the engine stops with the allocation that failed and the numbers. Not run on a real 16 GB, 12 GB or 8 GB card.

### 9b. Ministral 5 Nano

The routed experts (48 GB) live in a VRAM cache and a host tier read by the card, and the rest is computed by CPU kernels (AVX-512 VNNI; a scalar form without it: 14.7 tokens per second against 61.6 on the tested host). The tested host had 60 GB of RAM (30 GB of it pinned for the host tier) and a Zen 5 CPU. About 1 batched prompt read in 150 differs from the others in one attention head (`research/m5n/SPEC.md`, "Identity": a wrong partial result under that load, no software cause found, all runs at the tuned card setting). Mistral's chat template and sampling defaults come from the model card; tools in the prompt format are parsed from the model's output (`src/tok/chat_mistral_parse.cpp`) and were exercised with real Claude Code sessions (`research/m5n/CACHE.md`, section 4), not with a test suite of tool-call formats. `--draft mtp` is refused: it was measured at -3 to +7 % and not built (`research/m5n/SPEC.md`).

### 10. No Windows build

The code uses POSIX calls (memory mapping, sockets, signals) and was built with GCC on Linux only.

## Other things that are not done or not verified

* **Reading with drafters attached is 0.8 to 1.3 % slower** (it was 6 to 7 % while the MTP drafter caught up in passes of 8 rows; a stage profile puts the remaining cost of the catch-up at 1.5 us per prompt token, 0.8 % of the read).
  A nondeterminism of the batched read seen earlier (the first read after a load differed from later reads of the same text) is traced and fixed: item 8.
* **The poison tests and their text.** The registered `gpu_pfpoison_*` tests read three documents of this tree (`DESIGN.md`, `MODEL.md`, `FORMATS.md`), the first 5,400 tokens of the text and, for the tests that need a second text, a window 50,000 tokens further on (the text is about 69,600 tokens long). Nothing pins the text by hash, but the controls need it to expose the defect they test. These documents were reworded for release v1.0.0 (private pointers and process wording removed); all 19 were then run again on the card on the reworded text as part of the release gate of 2026-12-14 (the 59 card suites, all passed), and both controls (`control_lifetime`, `control_oldfetch`) still report `RESULT: FAIL` inside as they must.
* **The poison tests, not covered:** the registered tests read three documents of this tree, up to 5,400 tokens; runs by hand used a larger text made from this tree's files, up to 8,200 tokens, plus two reads at the end of a 65,536-cell context;
  contexts in between were not scanned. One card and one driver. Chunk capacities: 4,096 (the default) and 256 in registered tests, 16 in one registered test, 48 to 2,048 by hand; no others. The chunk-lifetime poison ran in two cases.
  The window and head tests under poison compare two paths inside one poisoned process (a dependence both paths share would pass); only plain-decode token streams (greedy, whole vocabulary, top-k; 700 tokens at a context of 16,384 cells)
  are compared with a clean run, and the proof that a switch reached memory looks at the last step's workspace and one cell.
  Real requests through `rue serve` were not run under poison (the tests run the library tools; through the server two long prompts were read twice without poison and gave the same text). The draft layout was covered by
  five cases in the registered test (six by hand), whole drafting rounds under poison by one prompt (the same token hash for three drafter settings). The older wave64 form of the attention (`RUE_PF_ATTN2=0`) was fixed too and run by hand in 36 cases, not by a
  registered test. The head plan that returns full logits was run under poison through the head comparison, look-ahead and the window logits form, not as a stream of its own. That a negative-zero term is not neutral in
  the card's matrix operation is concluded from experiments (only the sign of the stale value mattered), not from the instruction set.
* **Sampled code with `--draft auto` is 461 to 486 tokens per second**, not 500; the DFlash2 drafter has no keyed noise for its proposals and `auto` uses the MTP block when a request samples (on one code prompt and one seed the forced `--draft dflash2` was faster: 509 to 512 with the defaults; not changed).
* **Agreement with llama.cpp** is at the noise floor of llama.cpp against itself, by a strict reading marginally above it (`ARCHITECTURE.md`, 10). It is not bit-exact and cannot be: the model amplifies rounding.
* **K-list head, not verified:** the case of more than 1,024 entries above the threshold (a flat distribution) never occurred on real text and is tested only by forcing it; the kernel parity variants with 32 candidates per workgroup or 16 per wave were run
  only before the last correction of their test definitions (the variants in use ran after it); the Vulkan validation layer was not run on it; the number of submit groups of the sparse K-list window plans was not recorded (the dense ones: 5 to 10 of the 17 a pass may hold; a longer calibration now lengthens the groups instead of failing).
* **The batched catch-up of the draft block, not run:** a cancelled batched read with drafters attached, `RUE_PREFILL_CHUNK` other than 4,096 with the drafters attached, a prompt read in the middle of a generation with drafted rows in flight, memory at the 65,536 context with both drafters
  (the plan adds about 9 MB, computed not measured). Its cache cells equal the 8-row path's within f16 rounding (relative error 6e-5 on average, 6e-3 at most); the token streams with and without it were equal in every comparison.
* **Not run:** the Vulkan validation layer on whole generations (only on 20-token to 24-token runs); the full parity sweeps of `moe_down` and of some kernels on the final tree
  (bounded versions and the end-to-end gates ran); a 1e5-token soak (12,000-token and 2,200-token identity runs were done); positions at and above 131,056; images (the API rejects them); constrained decoding
  (`tool_choice` `required` or named does not constrain); the reasoning budget is not enforced; the batched read of the 37,224-token prompt was compared with the decode-step read by the answers only (both correct, worded differently).
* **A defect that is known and not reachable in normal use:** with the indexer plan forced below 2,051 cells (`RUE_FORCE_SPARSE=1`) `idx_select` leaves entries unset and a page fault follows. The engine never does that.
* **Memory:** 16.7 GiB at the full context without drafters, 19.7 GiB with both and the reading workspace; the 21.8 GB n-gram table is memory-mapped on the host and pre-faulted at load, so the host needs the page
  cache for it (60 GB of RAM was used; less was not tried).
* **The measured numbers are one card, one model file, two days** (`BENCHMARKS.md`).
