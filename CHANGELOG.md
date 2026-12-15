# Changelog

All notable changes are listed here, newest first. Versioning: see "Versioning" in `README.md`.
Every number names its conditions: Radeon RX 7900 XT 20 GB, Mesa RADV 26.3.1, model file `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` with the n-gram table named in `docs/MODEL-FILES.md`, stock clock and voltage, power cap 253 W, greedy sampling, 700 generated tokens, through `rue serve`, client `tools/bench/rue_speed.py`, release gate of 2026-12-14 unless stated otherwise.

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
