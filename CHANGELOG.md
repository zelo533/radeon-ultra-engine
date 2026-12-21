# Changelog

All notable changes are listed here, newest first. Versioning: see "Versioning" in `README.md`.
Every number names its conditions: Radeon RX 7900 XT 20 GB, Mesa RADV 26.3.1, model file `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` with the n-gram table named in `docs/MODEL-FILES.md`, stock clock and voltage, power cap 253 W, greedy sampling, 700 generated tokens, through `rue serve`, client `tools/bench/rue_speed.py`, release gate of 2026-12-14 unless stated otherwise.

## [1.3.0] - 2026-12-20

A second model, Ministral 5 Nano (NemoChonk-Nano-95B-A7B-Preview), in the same binary; a context of 131,072 tokens for Qwen4; the first support for RDNA3 cards other than the one it was written on (emulated, not run on them). Every Qwen4 text hash of 1.2.0 is unchanged at the default context and with the f16 cache: the bench (`e3bc162ed7275c33`) and the server prompts under every draft mode, greedy and sampled (`research/q4ctx/RESULT.md`; the gate of this release: `docs/RELEASE-v1.3.0.md`).

### Added
- **Ministral 5 Nano** (`general.architecture` `nemochonk`; `src/nc`, `research/m5n/`): the model's gated-delta-product and attention-with-token-indexer blocks, latent mixture of experts in MXFP4, three residual streams, the Mistral tokenizer and chat format (`src/tok/chat_mistral*.cpp`), exact copy drafting (`--draft auto|copy|none`; `mtp` and `dflash2` are refused with the reason), a context of 131,072 tokens (the default), and state checkpoints that make a conversation read only its new tokens. The 48 GB of experts are served from a VRAM cache, a host-memory tier the card reads, and CPU kernels. `rue serve`, `rue generate`, `rue info` pick the engine by the file's architecture. Tools: `rue-ncgpu`, `rue-ncqa`.
- **`recipes/ministral5-nano/`**: the recipe that makes the model file from the original checkpoint (download, convert, remove the refusal direction, quantise to Q8_0 + MXFP4), with the tools, the pinned versions, the licence note and the measured refusal and KL numbers. No weights are part of the repository.
- **RDNA3 cards other than the 7900 XT**: the device is the first RDNA3 desktop card (Navi 31 / 32 / 33: `src/vk/gpu_family.cpp`) instead of PCI id `0x744c` only; another device named with `RUE_DEVICE` is used with a warning. `rue-vkinfo` shows the family, the compute-unit count the driver reports (information only) and the memory limit. `RUE_VRAM_LIMIT_MIB` makes the engine see a smaller card (heap, budget and allocations are capped).
- **`--offload auto|off|MIB`** (Qwen4): weights that do not fit the card keep the routed experts of the last layers in system memory (the card reads them over PCIe), as many layers as are missing; the text is bit-identical to the all-VRAM text. `off` refuses with the memory numbers.
- `--ctx` up to 131,072 with the f16 cache (`idx_select` with 32 scores per thread above 16,384 blocks; the plans of a context of at most 65,536 cells are 1.2.0's). The indexer was checked against its CPU reference on real text up to position 131,000; planted facts at 2, 25, 50 and 90 % of a 118,000-token text are found.
- `--kv q8 | q8q4 | nvfp4` (and `-norot` / `-rot` forms): compressed attention caches (int8, int8 K with 4-bit V, emulated NVFP4) with llama.cpp's Walsh-Hadamard rotation of keys, queries and values. Lossy, opt-in; `f16` stays the default and is bit-identical to 1.2.0. `docs/ARCHITECTURE.md` 2.1.
- Tools: `rue-prefillparity --mode idxcheck`, `rue-iq` (the multiple-choice test with a long reference text read once and the state restored per question), `rue-kvab --kv --control --cellstats`, `RUE_WS_DUMP`, `RUE_WS_PACK`, `RUE_PF_IDXGROUP`.

### Changed
- The sequence state of a context above 65,536 cells no longer allocates its last arena whole (131,072 cells: 2,742.6 MiB instead of 4,191.6 MiB on the card).
- Above 65,536 cells the prompt-read chunk is 4,096 or 2,048 tokens, whichever leaves room for the drafters (a chunk of 2,048 reads about 5 % slower), and a drafter that does not fit beside the other buffers is refused with the reason (`--draft auto` then drafts with what fits: at 131,072, MTP and the copy drafter) instead of spilling into host memory. The same check runs at every context when weights are in system memory or `RUE_VRAM_LIMIT_MIB` is set.
- `--kv` and `--offload` are refused for Mistral 5 Nano (one cache format, its own expert tiers); `RUE_KV` is ignored for it.
- `docs/`, `AGENTS.md` and `README.md` cover both models and the card question; the research notes carry no personal names or lab paths.

### Fixed
- The ctest wrapper of the kv8 work split every argument that contains a `;` (`--cases "a,b;c,d"` of six card tests).

### Measured (RX 7900 XT, Mesa RADV 26.3.1, the card tuned as in `docs/CARD-TUNING.md` unless noted)
- Qwen4 at 131,072 tokens (f16): plain 286 tokens per second at depth 0, 225 at 16,000, 258 at 64,000, 255 at 118,000; code with `--draft auto` 592 / 436 / 451 / 416, thinking text 393 / 359 / 354 / 362; reading 6,432 / 5,990 / 5,778; card 19,256 MiB plain, 19,832 `auto`. In-process benchmark 282.6, hash `e3bc162ed7275c33`. The same hashes as 1.2.0 in 38 server cells.
- Ministral 5 Nano: decode 60.6 to 62.8 (bench, 4,096 tokens of context), 73 to 75 (code) and 66 to 68 (edits) in the spec bench, 86 to 91 with copy drafting on edits; reading 467 tokens per second at 4,096; needles at 117,800 tokens 8 of 8.
- Emulated cards (`RUE_VRAM_LIMIT_MIB`, same text as the full card): Qwen4 plain 176 (16 GB), 96 (12 GB), 66 (8 GB) tokens per second against 285; Ministral decode 55, 49, 43 against 61.
- Tests: `ctest -L unit` 27 of 27; the card suites 85 of 85 (decode, QA, round, MTP, DFlash2, window 35; prefill and kernel 11; poison 19; `gpu_kv128k_*` 4; `kvf_*` 16); `docs/RELEASE-v1.3.0.md` has the table.

## [1.2.0] - 2026-12-18

Prompt reading is 6.7 % faster and drafting 2 to 7 % faster. Every text hash of 1.1.0 is unchanged: all eight prompts, all four drafters, greedy and sampled, and the plain benchmark (`e3bc162ed7275c33`). The figures below were measured on 2026-12-18 against 1.1.0 on the same card in one session, interleaved, stock clock and voltage.

### Added
- Prompt reading on pre-decoded weights (`RUE_PF_PRE`, default 31 = all): the dense products of a prompt read (attention and recurrent projections, output products, `hc_up`) run in `pf_mb`, a matrix-core kernel without shared memory or barriers, on operands that are decoded once per chunk into packed 16 x 16 fragments (`pf_mb_packw`, `pf_mb_packa`). The Q6_K products lose their in-kernel decode (-30 % per product in isolation, Q5_K -13 %). Chunks below 512 tokens keep the old kernels (`RUE_PF_PREMIN`). The residual write-back of the feed-forward block and the stream norm of the next hyper-connection read are one kernel (`RUE_PF_FOLD`, default 1). Prompt-read workspace +54 MiB (1,347 to 1,401 MiB with both drafters; 605 MiB of the card stay free at `--ctx 65536`).
- Cheaper verification windows on the routed experts: the routing of every window (2 to 16 columns) is computed once per layer by the last workgroup of the router product, inside the router stage, instead of in a stage of its own and only above 8 columns (`RUE_FFN_PLAN`, default now 3); `moe_gu` decodes the signs of 8 weights at a time from a shared-memory codebook when a window has several columns (`RUE_GU_SIGN8`, default 1); `moe_down` runs its window form 3 from 3 columns on (`RUE_FFN_WIN`, default now 3, 128 threads). Each added row of a window costs less, which is what drafting gains; the plain token is untouched.

### Measured (stock card, v1.2.0 against v1.1.0, 2026-12-18, two rounds each)
- Code with drafting, greedy: 606.8 to 611.8 (`dflash2`; 1.1.0: 570.5 to 574.1, +6.5 %), 593.5 to 599.0 (`auto`; 562.2 to 562.8, +6.0 %). Thinking text: 349.9 to 350.0 (`dflash2`; 341.2 to 341.4, +2.6 %), 369.7 (`auto`; 357.6 to 358.0, +3.3 %); `mtp`: 559.1 on code, 373.7 on thinking text (one round).
- Sampled with a client that sends only a seed (code / thinking): 576.7 to 584.1 and 337.6 (`auto`; 1.1.0: 549.0 to 554.0 and 330.2 to 330.4), 588.6 to 591.7 and 315.1 to 315.3 (`dflash2`; 555.0 to 559.5 and 307.3 to 307.8).
- Reading, `--ctx 65536`, `--draft none`: 60,523 tokens at 5,316 to 5,328 tokens per second (1.1.0: 4,972 to 4,987, +6.8 %), time to first token 12.15 to 11.37 s; 4,788 tokens at 5,557 to 5,575 on the second request (5,191 to 5,221). With `--draft auto`: 60,523 tokens at 5,265 to 5,282 (4,937 to 4,947). Decode after the 60,523-token read: 248.8 to 248.9 (`none`; 250.0 to 250.3) and 416.7 (`auto`; 402.2 to 402.6).
- Plain decoding unchanged: 269.3 tokens per second in the in-process benchmark for both versions, 270.4 (code) and 269.0 (thinking text) through the server.
- Tests: `ctest -L unit` 20 of 20 in 592 s; the card suites 65 of 65 (35 decode, QA, round, MTP, DFlash2 and window in 1,040 s; 30 prefill, poison and kernel in 1,785 s), including the poison cases of the new kernels; the 18 text hashes of the gate equal 1.1.0's.

### Changed
- `docs/STATUS.md`: drafting and reading figures of this version; `docs/USAGE.md`: the switch table regenerated (the new defaults of the window switches, `RUE_FFN_WINRP`, `RUE_GU_SIGN8`).

## [1.1.0] - 2026-12-15

The Infinity Cache flag is set by the engine, and plain decode is 7.6 % faster. Every text hash of the 1.0.x gate is unchanged: all eight prompts, all four drafters, greedy and sampled. The figures below were measured on 2026-12-15 against 1.0.1 on the same card in one session, interleaved (ABBA), so that drift lands on both sides.

### Added
- The cache flag in the engine, on by default (`RUE_INFINITY_CACHE`, `--infinity-cache` / `--no-infinity-cache`): the streaming device memory of the weights, the output head, the attention cache and the recurrent state is mapped no-allocate, so that decoding keeps what it reads in the card's 80 MB Infinity Cache (`docs/FINDINGS.md`, 1.7). `RUE_IC_SWITCH` (default 1) maps the flagged ranges back to allocating while a prompt is read in batches and to no-allocate before decoding: same addresses and contents through `AMDGPU_VA_OP_REPLACE` on an idle card, 0.2 ms over 16.5 GB; a refusal by the kernel puts everything back and ends the switching for the process.
- Plain decode, three changes on by default: `RUE_R3_GATE` (the gate rows of the attention query projection are computed by two dense dispatches in the attention-part stage instead of inside the projection, -9.8 us), `RUE_MOE_PRO` (`moe_gu` and `moe_down` request their codebook words first and store them to shared memory behind the first weight loads, -9.1 us) and `RUE_IC_RESIDENT_HC` (one hyper-connection block stays in an arena that keeps allocating, -9.1 us). Together 3,711.5 to 3,685.6 us of card time per plain token on interleaved rounds, the same token hash in each; five resident blocks instead of one cost 12 us more.
- The DFlash2 drafter's own kernels (drafter side only; plain decode and the verification window are untouched): `dfl_cproj` fuses the conv projection and the side-0 convolution (`RUE_D2_CPROJ`, default 1), `dfl_attn_mm` computes the drafter's attention on the cooperative-matrix units when the device has them (f16 queries and softmax weights, so proposals can differ from the scalar kernel), the row kernel runs 1,024 threads per row, and `RUE_D2_MV` overrides a swept `mv_k` configuration table. Q4_K / Q5_K drafter files with Q8_0 selector tables can be made with `tools/drafter-requantize.sh`; the stock Q8_0 file stays the default.
- The hand-over between the drafters and the verification window (`RUE_HANDOVER`, default 15 = bits 1, 2, 4 and 8): the DFlash2 inject is submitted with the forecast, the verification plan of the likeliest next widths is recorded on a helper thread while the card and the client callback are busy (split per command buffer, so a descheduled helper never stalls the pass), the next round's forecast is launched before the round's statistics and the callback, and the last MTP catch-up pass shares the chain's submit. Bits 8 to 11 record widths ahead (default 4), which is what makes wide windows possible in a round. The text of every request is unchanged.
- Two new drafting-policy defaults: an offer of the DFlash2 drafter is cut where tokens per millisecond of the round are highest (`RUE_POLICY_LAMBDA=1` restores E − lambda ms), and in `--draft auto` an answer starts on DFlash2 and is handed to MTP when its smoothed tokens per round fall below a threshold, and back after a trial (`RUE_DRAFT_RULE=regime-old` restores the old rule). `RUE_DRAFT_SKIP_IDLE_COMMIT=1` skips the commit of the idle drafter (opt-in).
- Verification windows of 9 to 16 rows (`--window-rows` / `RUE_WINDOW_ROWS`, default 8; the wide plans are built only when the cap is above 8), and copy windows above 8 rows behind matches of 24 tokens or more (`copy_wide_min_len`).
- The benchmark prompts `ctx5k` (4,788 tokens, hash `e3e5a31e5f`) and `ctx60k` (60,523 tokens, hash `ae9591c540`), so that reading is measured at sizes the released context limit allows; `edit8k` and `ctx40k` stay for comparison with 1.0.x and run only when named. The loader waits up to 3 s for the memory of a process that has just ended (the card returns it about 0.1 s after the exit), so that two servers can be run back to back.
- Measurement: the round anatomy recorder and its simulator, `rue-policy-sweep`, `rue-copy-study`, `tools/bench/rue_ab.py` and `rue_turns.py`, the draft block dump with the host head correction (`RUE_MTP_DUMP`, `tools/mtpfix`), per-request override files (`RUE_ROUND_OVERRIDE`, `RUE_HANDOVER_FILE`), and the issue templates. The kernel variant enumeration walks its product in place instead of building it: `moe_down` has 26 million combinations, and the enumeration's peak memory went from over 40 GB (which killed the shell it ran in) to 3.5 GB, with the same variants in the same order (2,296 lists compared, 0 differences).

### Removed
- The second-queue weight prefetcher (`RUE_PREFETCH`) and the barrier-free stage edges (`RUE_EDGE`), both built, measured on the card and removed. The prefetcher gains 1.5 % without the cache flag and costs 9.9 % with it (the weights it reads no longer stay in the cache), +9.3 % with seven resident blocks. The edges cost 3.7 %: 4,107 against 3,961 us per plain token without the flag and 3,865 against 3,708 with it, because their counters and coherent residual loads cost more than the 78 barriers they replace. `RUE_BENCH_REPEAT` went with the edges.

### Measured (stock card, v1.1.0 sources, 2026-12-15)
- Plain decoding: 271.6 to 272.3 tokens per second through the server on the code prompt, 271.3 to 271.7 on thinking text, 269.2 to 269.5 in the in-process benchmark, hash `e3bc162ed7275c33`. 1.0.1 in the same session: 252.4 to 253.0 and 252.4 to 252.5, 250.3 to 250.5. That is +7.6 %, and 272 is 83 % of the 328 tokens per second that the measured 791 GB/s streaming rate allows (`docs/STATUS.md`, 1); 300 was still not reached.
- The switch the flag needs (`RUE_IC_SWITCH`), two rounds, `--draft none`: decode 270.2 and 269.6 (code) and 269.6 and 269.5 (thinking) with reading at 4,614 and 5,220 (4,788 tokens) and 4,992 and 4,980 (60,523 tokens). The flag on all the time gives the same decode (270.1, 269.6, 269.6, 269.5) but reading at 4,271 and 4,783 and 4,626 and 4,615. The flag off gives decode 252.5 and 252.1 and 252.2 and 251.9. Reading is what the switch protects.
- Code with drafting, greedy, `--ctx 16384`: 572.5 to 575.8 (`dflash2`), 561.5 to 564.9 (`auto`), 533.8 to 537.6 (`mtp`). Thinking text: 363.2 to 363.8 (`mtp`), 358.3 to 358.5 (`auto`), 341.7 to 342.4 (`dflash2`). 1.0.1 in the same session: 536.6, 525.8 and 509.0 on code; 341.0, 336.9 and 311.5 on thinking text. Sampled with a client that sends only a seed (code / thinking): 550.4 to 555.0 and 330.4 to 331.2 (`auto`), 556.5 to 560.7 and 307.3 to 308.2 (`dflash2`), 491.7 to 494.5 and 334.7 to 335.2 (`mtp`); 1.0.1: 466.7, 510.6 and 467.7 on code.
- Reading, client side, `--ctx 65536`, two rounds: 4,788 tokens at 4,574 to 5,208 (`none`) and 4,477 to 5,120 (`auto`); 60,523 tokens at 4,972 to 4,986 (`none`) and 4,928 to 4,943 (`auto`). Within 0.1 % of 1.0.1 (4,891 and 4,807; 4,982 and 4,937): this version makes decoding faster and leaves reading where it was. Decode after those reads: 252.9 to 253.2 after 4,788 tokens and 249.9 to 250.3 after 60,523 (`none`; 1.0.1: 235.6 to 235.8 and 232.9 to 233.0), and 400.4 to 401.5 after 60,523 (`auto`; 1.0.1: 356.5 to 365.5).
- Tests: `ctest -L unit` 20 of 20 in 592 s (with the oracle option); the card suites 64 of 64 in the two card jobs of the gate (35 decode, QA, round, MTP, DFlash2 and window in 1,051 s; 29 prefill, poison and kernel in 1,827 s). The wide-window study is separate and fails (see below).
- Checked: the tree was built on two machines (the card host, and a laptop with GCC 16.2.1, CMake 4.5.1, glslc 2026.4, no model file and no card), 1,051 build steps each; the laptop's build runs `ctest -L unit`. Five compiler warnings on both (two unused variables in `win_test.cpp`, a possibly dangling reference to a temporary in `roundtest.cpp`, a deprecated volatile increment in `gpu_qa.cpp`).

### Known limits (additions)
- Verification windows of 9 to 16 rows: the option, the plans and the hand-over's width table accept them, but the card study of them fails — `kbench_widths` 12 of 19 configurations (37 % passed). Every released number of this version is at 8 rows.
- `edit8k` and `ctx40k` were run once each in the gate of this version and their first request is warm-up, so their reading figures stay at 1.0.0's; the new `ctx5k` and `ctx60k` are the long prompts from now on.
- The cache flag and its switching were measured on one driver. The kernel's refusal path was exercised in the unit tests with a stand-in for the call, not on the card.

## [1.0.1] - 2026-12-14

Documents and stand-alone measurement programs only. No change to `src/`, to the engine's behaviour, speeds or tests; the figures and the gate of 1.0.0 stand (the version number in `CMakeLists.txt` is the only change the build sees).

### Added
- `docs/FINDINGS.md`: the Infinity Cache can be steered by a per-mapping kernel flag (section 1.7: mechanism, +3.5 to +6.9 % plain tokens per second with a preload shim, what was not tested, how to try it); the exact bytes of a token (2,094.7 MB of weights at the positions of the plain benchmark, 2,115.7 MB from position 2,051, 126 MB of state), the 2,832 us no-wait floor of a token with the real stage list, what a stage boundary is in the command stream and the trace of one stage (section 3.1-3.5); what a verification-window row is made of and the cost of windows of 9 to 16 rows as a prototype (section 5.2); more dead ends with their numbers: the prefetcher inside the engine (-1.74 %), one persistent dispatch, host cores, the integrated GPU and PCIe, entropy/duplicates/low rank of the stored weights, tree and hybrid drafting, the selector fine-tune pilot, a newer driver release and compiler switches, non-temporal loads (sections 6.1 to 6.10); open leads rewritten (section 9).
- `docs/STATUS.md`: the floor arithmetic, the measured exact levers with their sizes, and projected speeds for plain, code and thinking text on the stock card, labelled as projections.
- `spike/`: `bw mall`, `bw icpin` and `mall_shim.so` (the no-allocate shim), `xstage`, `hetero`, `bytes`, `window-algebra`, each with a README (what it measures, how to build and run it, the result on the tested card).

### Corrected
- The plain benchmark streams 2,094.7 MB of weights, not 2,115 MB; the token also moves 126 MB of state. The attn_proj row of the stage profile is the sparse plan's bytes. A shader's store to host memory is "not reliably" visible to the host before the fence, not "not visible". The Infinity Cache size sentence referring to 96 MB was removed (the card has 80 MB).

### Checked
- Sources under `src/` and `cmake/` are byte-identical to 1.0.0, so its gate stands (unit 20 of 20, card suites 59 of 59). This tree was built from a fresh export on a second machine (GCC 16.2.1, CMake 4.5.1, no model file, no card): 1,003 build steps without error, `rue version` prints `rue 1.0.1`, `ctest -L unit` 19 of 19 (the 20th test needs the oracle option).
- The stand-alone programs under `spike/` build from the same export (`make` in `bw`, `gap`, `pf2q`, `xstage`, `hetero`; the Python programs parse and `window-algebra` runs). The new ones were measured on the card in the form their READMEs report; afterwards input limits and bounds were added, and that final form was built but not run on the card again.

### Known limits (additions)
- The cache flag is not set by the engine and is not in any released number; it was measured on the plain benchmark only, and the other engines were not run with it.

## [1.0.0] - 2026-12-14

First public version.

### Added
- An inference engine for Qwen4-35B-A3B in GGUF form on Radeon RX 7000-class cards through Vulkan (Mesa RADV): plain decoding, batched prompt reading on the cooperative-matrix units, and a CPU reference for checking. Tested on one card, a Radeon RX 7900 XT, and one model file.
- Speculative drafting that does not change the output: the model's own draft block (MTP), the DFlash2 drafter, a copy drafter, and `--draft auto`. Greedy and sampled output with drafting equals the output without it (same seed), checked at three levels (verification windows, the round loop, text hashes through the server).
- `rue serve`: OpenAI chat-completions and Anthropic Messages APIs with streaming, `/v1/models` and `/health`; sampling on the card for top-k up to 32 (25 with penalties). `rue version` and `rue --version` print `rue 1.0.0`.
- Instructions for AI agents (`AGENTS.md`), the benchmark client and its fixed prompts (`tools/bench`), the card-tuning procedure and scripts (`docs/CARD-TUNING.md`, `tools/card`), stand-alone card measurement programs (`spike/`), the findings about the card and the driver (`docs/FINDINGS.md`), the chart generators (`tools/img`).
- Tests: 20 unit tests that need no model or card (19 without the llama.cpp oracle option) and 59 card suites.

### Measured (stock card, v1.0.0 sources)
- Plain decoding: 252 tokens per second (252.2 to 252.7 through the server; 250.3 in the in-process benchmark, token hash `e3bc162ed7275c33`). Code with drafting: 538 to 540 (`dflash2`), 526 to 528 (`auto`), 510 to 512 (`mtp`). Thinking text with drafting: 342 to 343 (`mtp`), 338.5 (`auto`), 311 to 312 (`dflash2`).
- Reading prompts, client side, first to second request: 4,996 to 5,447 tokens per second (7,810 tokens) and 5,047 to 5,038 (37,224 tokens); 0.8 to 1.4 % less with the drafters attached.
- Against the other engines measured on the same card and file on 2026-12-12 (best measured value of each engine per column; `docs/BENCHMARKS.md`, section 5): plain decode +33 % over Citron, code +36 % over Citron, thinking text +53 % over AMD-Engine (+62 % over Citron), reading a 7,810-token prompt +16 % and a 37,224-token prompt +20 % over AMD-Engine (run with its `--prefill f16` mode). Fairness limits and the published results of others (which include higher prompt-reading figures on other files and cards) are in the same document.
- Card tuning, a separate setting on top: memory clock 1,300 MHz and core voltage offset -150 mV added 4.9 % (plain decode), 6.8 % (code), 5.6 % (thinking text) and 9.5 % to 10.9 % (reading) with identical answers on the tested card, measured on a development tree of the same day; see `docs/CARD-TUNING.md` before changing any setting.
- Tests: `ctest -L unit` 20 of 20, card suites 59 of 59. The documents `docs/DESIGN.md`, `docs/MODEL.md` and `docs/FORMATS.md` are text input of the `gpu_pfpoison_*` card tests; they were reworded for this release, and the 59 card suites were run on the reworded text (2,734 s, all passed; `docs/STATUS.md`, section 8).

### Known limits
- Tested on one card (RX 7900 XT, PCI id 0x744c), one driver (Mesa RADV 26.3.1), one model file, GCC 16 on Linux. No Windows build. Nothing else was tested.
- Plain decoding of 300 tokens per second was not reached, and the measurements of this version give no route to it without changing the weights or the way the driver treats the card's memory (a conclusion from measurements, not a proof; 252 is 77 % of the measured memory-streaming ceiling).
- Verification windows are at most 8 rows; the context limit is 65,536 tokens; one sequence is live at a time.
- Sampling with top-p and no top-k, penalties and no top-k, or top-k above 32 (25 with penalties) does not draft and partly runs on the CPU.
- The output head's error-bound table belongs to one model file; for another file the engine uses the exact head (7 % slower).
- A request that continues a cached conversation can give different (equally valid) text from a read of the whole prompt.
