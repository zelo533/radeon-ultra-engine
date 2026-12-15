# Changelog

All notable changes are listed here, newest first. Versioning: see "Versioning" in `README.md`.
Every number names its conditions: Radeon RX 7900 XT 20 GB, Mesa RADV 26.3.1, model file `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` with the n-gram table named in `docs/MODEL-FILES.md`, stock clock and voltage, power cap 253 W, greedy sampling, 700 generated tokens, through `rue serve`, client `tools/bench/rue_speed.py`, release gate of 2026-12-14 unless stated otherwise.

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
