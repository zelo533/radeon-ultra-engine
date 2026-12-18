# Radeon Ultra Engine

`rue` is an inference engine for one model on one card: Qwen4-35B-A3B (the uncensored, abliterated GSQ-RCO IQ3_S GGUF build) on a Radeon RX 7900 XT. It is written from scratch in C++20 and GLSL compute shaders on Vulkan (Mesa RADV), reads prompts, decodes and drafts tokens on the card, and serves OpenAI-style and Anthropic-style HTTP APIs.

> Independent project, not affiliated with or endorsed by AMD. Radeon is a trademark of Advanced Micro Devices, Inc.

## Result

**Radeon Ultra Engine is the fastest engine we know of for decoding the Qwen4-35B-A3B uncensored (abliterated) GSQ-RCO IQ3_S model file on a Radeon RX 7900 XT (20 GB).** On that card and file, v1.0.0 was faster than each of the four other engines we could run (Citron, AMD-Engine, llama.cpp with Vulkan, Strata) in every column we measured: plain decoding, code and thinking text with drafting, and reading a 7,810-token and a 37,224-token prompt. Its plain decode (252 tokens per second) is also above every published decode speed without speculation that we found for this model on a single Radeon RX 7000 card, and its speeds with drafting (538 and 342) are above every published single-card median or mean we found (the highest are 332, and 338.5 in one engine's opt-in sparse mode, both on an RX 7900 XTX with another quantisation; for thinking text that is a margin of 1 to 3 % on different prompts, so read it as level, and the code margin as real), as of 2026-12-14; the published figures are listed in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), section 7.
That is the whole claim. It is about decoding, those four engines and versions, this card and file at stock settings, this client and these four prompts. Others have published higher prompt-reading speeds on other files and cards, so we do not claim the fastest prompt reading; and it is not a claim for any other card, file, driver or workload, or against engines we did not run or find.

At a glance, tokens per second, every engine on the same card, file, client and prompts (best measured cell of each engine; details below and in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), section 5):

| | this engine | next fastest engine | this engine is ahead by |
|---|---:|---|---:|
| plain decoding | 252 | Citron 190 | +33 % |
| code, with drafting | 538 | Citron 396 | +36 % |
| thinking text, with drafting | 342 | AMD-Engine 223 | +53 % |
| reading a 7,810-token prompt | 4,996 | AMD-Engine 4,308 | +16 % |
| reading a 37,224-token prompt | 5,047 | AMD-Engine 4,213 | +20 % |

Measured by us on one card on 2026-12-12 (the other engines) and 2026-12-14 (this engine); the other engines were not tuned for this file by us or by their authors, and none ran on the file it was built for. The full table with all four engines and the ratios follows.

All five engines ran on the same card, with the same model file, the same client (`tools/bench/rue_speed.py`), the same four requests, greedy sampling, stock clock and voltage and a power cap of 253 W (the card's default is 282 W). The other four were measured on 2026-12-12 and this engine on 2026-12-14. The table gives the best measured value of each engine in each column; versions, settings, what had to be patched to load the file and the fairness limits are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), section 5.

![Tokens per second on a Radeon RX 7900 XT, this engine against four other engines: plain decode +33 %, code +36 %, thinking text +53 %, reading a 7,810-token prompt +16 %, reading a 37,224-token prompt +20 % over the next fastest engine](docs/img/engine-comparison-light.svg#gh-light-mode-only)
![Tokens per second on a Radeon RX 7900 XT, this engine against four other engines: plain decode +33 %, code +36 %, thinking text +53 %, reading a 7,810-token prompt +16 %, reading a 37,224-token prompt +20 % over the next fastest engine](docs/img/engine-comparison-dark.svg#gh-dark-mode-only)

Tokens per second, higher is better, and how many times as fast this engine is as each of the others:

<!-- speed-table:begin -->
| tokens per second | plain decode | code, with drafting | thinking text, with drafting | reading 7,810 tokens | reading 37,224 tokens |
|---|---:|---:|---:|---:|---:|
| **Radeon Ultra Engine v1.0.0** | **252** | **538** | **342** | **4,996** | **5,047** |
| Citron | 190 | 396 | 211 | 3,356 | 3,778 |
| AMD-Engine | 175 | 303 | 223 | 4,308 | 4,213 |
| Strata | 112 | 252 | 177 | 2,660 | 3,290 |
| llama.cpp (Vulkan) | 132 | 223 | 159 | 2,202 | 1,827 |
| **this engine against the next fastest** | **+33 %** | **+36 %** | **+53 %** | **+16 %** | **+20 %** |

| this engine is N times as fast as | plain decode | code, with drafting | thinking text, with drafting | reading 7,810 tokens | reading 37,224 tokens |
|---|---:|---:|---:|---:|---:|
| Citron | 1.33x | 1.36x | 1.62x | 1.49x | 1.34x |
| AMD-Engine | 1.44x | 1.78x | 1.53x | 1.16x | 1.20x |
| Strata | 2.25x | 2.13x | 1.93x | 1.88x | 1.53x |
| llama.cpp (Vulkan) | 1.91x | 2.41x | 2.15x | 2.27x | 2.76x |
<!-- speed-table:end -->

How to read it. Decode: 700 generated tokens, the mean of two rounds; this engine through `rue serve`, at the lower end of its two-round range (plain 252.2 to 252.7, code 537.9 to 539.5 with `--draft dflash2`, thinking text 342.3 to 343.0 with `--draft mtp`); the other engines in their best measured drafting mode. Reading: the first request, client side, `--draft none`; the second request of this engine read at 5,447 and 5,038.
Each engine's best measured cell per column is used, so the setting behind it may differ between columns: Citron's code and thinking cells and its long-prompt reading are with its prompt batch forced to 4,096 (at its default: 389, 206 and 2,943; its short-prompt reading at the default is 3,356), AMD-Engine's plain cell is from a run with fewer of its environment switches set (173 in the run of its default-launch row) and its short-prompt reading from a repeat run (4,293 in the first), llama.cpp's plain and short-prompt reading cells are with `GGML_VK_MAX_NODES_PER_SUBMIT=300` (129 and 2,194 at its default) and its drafting cells are its best configurations, Strata's cells are means of two starts except the thinking cell, which is its best round (169 is the mean of two rounds on two starts), and Strata read with a chunk of 32,768 (about 2,000 at its default).
With every engine's own default launch instead the ratios are larger. AMD-Engine was run with `--prefill f16` in every run; its `--prefill split` mode, which its documentation describes as the more exact form, was not measured here (its documentation gives 2,500 to 2,750 tokens per second for it on an RX 7900 XTX with earlier kernels).
Drafting speed depends on the text: on two equally valid continuations of the code prompt (the greedy text and the text of a client that sends only a seed) the same engine accepted 77 and 71 % of drafted tokens with `--draft mtp` and 75 and 78 % with `--draft dflash2`.

**What this does and does not say.** It is a statement about one card, one model file, four prompts, greedy decoding and the versions named, measured as tokens per second. None of the other engines was run on the file it was built for and none was tuned for this file by us or its author; this engine is built for exactly this file. Two of the others ran with local patches (Citron two small ones: its GPU-name check, and an environment switch that forces its prompt batch in the 4,096 rows; AMD-Engine seventeen, on an older commit, because its current head refuses this file). A different card, file, version or setting can change the order. The text of this engine with drafting equals its text without drafting; the other engines' does not (`docs/BENCHMARKS.md`, section 5).
**What is not in these numbers.** (1) The Infinity Cache. The kernel can be told per mapping not to allocate weights in the card's last-level cache, a flag that Vulkan and the Mesa driver never set. With a preload shim (`spike/bw`) it made the plain decode token 3.4 to 6.4 % cheaper (+3.5 to +6.9 % tokens per second) with an identical token hash, measured on the plain benchmark only; drafting, the server, prompt reading and long context were not run under it, the engine does not set the flag itself yet, and **the other engines were not run with it**, so every table here is at stock settings and whether the others gain as well is not known ([`docs/FINDINGS.md`](docs/FINDINGS.md), section 1.7). (2) Card tuning is a separate setting, shown in its own table. (3) Published results of others are not like-for-like (see below); we make no claim of the fastest prompt reading against them.
**Published results.** We found no published measurement of this exact file on a Radeon card. Published decode medians for a single card (270 to 332 tokens per second on an RX 7900 XTX with other quantisations, up to 338.5 in one engine's opt-in sparse mode; 125 to 190 on an RX 7900 XT) are below the code and thinking-text speeds above, but published prompt-reading speeds are higher than ours (6,188 on an RX 7900 XT with a 5-bit hybrid file and a 253,626-token prompt; 5,900 to 8,625 on the RX 7900 XTX with other engines and files). **We therefore make no claim of the fastest prompt reading against published figures.** Those results use other quantisations, prompts and operating systems and are not like-for-like (`docs/BENCHMARKS.md`, section 7).
If you have measured Qwen4-35B-A3B faster than this on a Radeon RX 7000 card, with any engine, please open an issue with the card, driver, engine and version, model file and checksum, prompt and command ([`CONTRIBUTING.md`](CONTRIBUTING.md)); we will add it to the page and measure it on our card where we can.

### With the card tuned (a separate measurement, not part of the table above)

Two of the card's own settings (memory clock 1,300 MHz, core voltage offset -150 mV, nothing kept over a reboot) added +4.9 % to +10.9 % on top of the engine, with every answer identical to the stock card's. This is this engine only: the other engines were not run on a tuned card and card tuning would help them too, so the tuned rows are not like-for-like. The tuning runs were made on a development tree of the same day with its own stock baseline (plain decode from the in-process benchmark, reading the first request), so the stock row below is not the v1.0.0 row of the table above. How the settings were found and what can go wrong: [`docs/CARD-TUNING.md`](docs/CARD-TUNING.md) (read its first box before changing anything).

<!-- tuned-table:begin -->
| tokens per second | plain decode | code, with drafting | thinking text, with drafting | reading 7,810 tokens | reading 37,224 tokens |
|---|---:|---:|---:|---:|---:|
| stock card, engine tree of the tuning runs | 248.6 | 527 | 338 | 4,988 | 5,061 |
| **tuned card** (memory clock 1,300 MHz, core voltage offset -150 mV) | **260.7** | **563** | **357** | **5,462** | **5,611** |
| tuned against stock | +4.9 % | +6.8 % | +5.6 % | +9.5 % | +10.9 % |
| tuned card, N times as fast as Citron | 1.37x | 1.42x | 1.69x | 1.63x | 1.49x |
| tuned card, N times as fast as AMD-Engine | 1.49x | 1.86x | 1.60x | 1.27x | 1.33x |
| tuned card, N times as fast as Strata | 2.33x | 2.23x | 2.02x | 2.05x | 1.71x |
| tuned card, N times as fast as llama.cpp (Vulkan) | 1.97x | 2.52x | 2.25x | 2.48x | 3.07x |
<!-- tuned-table:end -->

## What this repository is for

It is meant for people who own a similar Radeon card, and for their AI coding agents: a working engine, an instruction set that takes an agent from checking the machine to measuring the results ([`AGENTS.md`](AGENTS.md)), and the measured findings about the card and the driver, including what did not work ([`docs/FINDINGS.md`](docs/FINDINGS.md)), so that an owner of a similar card can try to reproduce the results without repeating our work. If you use an AI agent, point it at `AGENTS.md` first.
"Similar" is a hope, not a result: the engine was tuned on one card, a Radeon RX 7900 XT, and tested on nothing else.

* **One model file.** Every number here, for the engine and for the card tuning alike, was measured with one model file, `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (the uncensored, abliterated build of Qwen4-35B-A3B in the 3-bit GSQ-RCO IQ3_S quantisation, with its n-gram table), on one Radeon RX 7900 XT. Another file, another quantisation or another card will give other numbers.
* It is not a general GGUF runner, not an official AMD project, and not a way to run other models.
* **Drafting never changes the output**: the text with `--draft mtp`, `dflash2`, `copy` or `auto` equals the text without drafting (see "What exact means" below).
* Plain decode of 300 tokens per second was not reached. A token of this model streams about 2.2 GB (2,094.7 MB of weights, 126 MB of recurrent state, some attention cache); with every wait between its 347 dependent stages removed, a synthetic token with the engine's real stage list takes 2,832 us (353 tokens per second), and the engine took 3,969 us in v1.0.0 and 3,686 us in v1.2.0 (272 through the server is 82 % of the 328 tokens per second that streaming the file's 2.41 GB at the measured ceiling would allow). Two exact levers were measured outside the engine, the Infinity Cache flag above and a barrier-free chain of stages; projected plain speed with them built is about 282 expected and about 321 at the upper bound on the stock card, projections and not measurements (`docs/STATUS.md`, 1). Changes of the weights were examined on paper only and are not part of this engine.

## Requirements

* **Card:** a Radeon RX 7900 XT with 20 GB (Navi 31, PCI id `0x744c`). Nothing else was tested. The engine needs Vulkan 1.3 with buffer device address, 8-bit and 16-bit storage, integer dot product, subgroup size control and timestamp queries, and lists what is missing at start; batched prompt reading uses the cooperative-matrix extension. Memory on the card at the full context (65,536 tokens): 16.7 GiB, 19.7 GiB with both drafters.
* **Driver:** Mesa RADV 26.3.1 on Linux (Vulkan 1.4). The look-ahead decode loop depends on how this driver runs a host-set event wait (`docs/ARCHITECTURE.md`, 4.2).
* **Host:** a C++20 compiler (GCC 16.2.1 was used; no other compiler was tried), CMake 3.25 or newer (4.3.0 was used), Ninja, `glslc`, Vulkan headers and loader, Python 3 for the benchmark client. 60 GB of RAM was used; the 21.8 GB n-gram table is memory-mapped and read through the page cache.
* **Model files:** two GGUF files, `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (17.3 GB) and `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB), from the Hugging Face repository `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`, passed with `--model` and `--ngram` (or `RUE_MODEL` and `RUE_NGRAM`). Checksums, the licence chain and the optional DFlash2 drafter for `--draft dflash2` are in [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md). Any other file is not supported.

## Build

```
git clone https://github.com/zelo533/radeon-ultra-engine.git && cd radeon-ultra-engine
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -L unit        # tests that need neither a model file nor the card
build/src/cli/rue version             # rue 1.2.0 (Radeon Ultra Engine)
```

Tested in a Fedora 45 container with GCC 16.2.1, CMake 4.3.0, Ninja 1.13.2, glslc (shaderc 2026.4), Python 3.15.2 and Vulkan headers 1.4.363. On 16 threads the build took about 70 seconds without the oracle option and 130 seconds with it, the build tree is about 900 MB, and `ctest -L unit` took about 7 minutes (19 tests, 20 with the oracle option). The build prints a few compiler warnings in test programs and no errors. Other compilers and distributions were not tried.
`-DRUE_ORACLE_LLAMACPP=/path/to/built/llama.cpp` enables the tests that compare with ggml; `-DRUE_COMPONENTS=common,gguf,quant` configures only some components. The drafting component is built with `-march=native`, so build on the machine that will run it. The program is `build/src/cli/rue`. `build/src/vk/rue-vkinfo --no-probe` lists the Vulkan devices and features without running a job on the card. `docs/DEV.md` describes the layout and the remote build helper the developers used.

## Quick start

```
export RUE_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export RUE_NGRAM=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
build/src/cli/rue serve --backend gpu --draft auto --ctx 16384        # http://127.0.0.1:8080
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about caches."}],"max_tokens":300,"temperature":0,"reasoning_effort":"off"}'
build/src/cli/rue generate --backend gpu --prompt "Write a haiku about caches." --effort off -n 120 --draft auto
```

The server speaks the OpenAI chat-completions API (`/v1/chat/completions`) and the Anthropic Messages API (`/v1/messages`, `/v1/messages/count_tokens`), with streaming, plus `/v1/models` and `/health`. It listens on 127.0.0.1 by default.
`--draft none|mtp|dflash2|copy|auto` selects drafting (default `none`); `--ctx N` the context in tokens (default and maximum 65,536); `--drafter FILE` the drafter file. Every option, the sampling defaults and the environment switches are in [`docs/USAGE.md`](docs/USAGE.md).
To measure your own card the way the table above was measured, follow section 7 of [`AGENTS.md`](AGENTS.md) (the commands are also in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), section 6).

## Results in detail

[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) has the method, the tables of this engine (greedy and sampled decode, prompt reading, the verification-window cost), the other engines with versions and settings, the fairness limits and the published results of others. Two figures beyond the table: with the server's default sampling (a client that sends only a seed) the engine drafts on the card and reaches plain 247, code 465 to 511 and thinking text 282 to 316 tokens per second depending on the drafter, and reading a prompt with the drafters attached is 0.8 to 1.4 % slower than without.

## What "exact" means here

**Drafting never changes the output.** With `--draft mtp`, `dflash2`, `copy` or `auto` a request produces the same tokens as with `--draft none`: greedy, and sampled with a fixed seed over the whole vocabulary or with top-k 1 to 32 (25 with penalties), top-p and presence, frequency and repetition penalties. This is tested at three levels: the rows of a verification window are bit-identical to plain decode steps; the round loop with ten kinds of proposals, including wrong and garbage ones, leaves the token stream and the card state equal to plain decode; and through the server the text hash of every drafting configuration equals the plain one.

It does not mean the text equals llama.cpp's. The model amplifies rounding differences, so two correct evaluations of one prompt can diverge after some tokens, including two paths of this engine (reading a prompt in batches or token by token). Against llama.cpp the engine agrees on the top-1 token in 92.0 % of 512 teacher-forced positions with a mean KL divergence of 0.0230, against 0.0193 for llama.cpp's own other path on the same positions (measured on an early tree). [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), section 10, says how everything is verified.

## Status and known limits

Plain decode, the two model drafters and the copy drafter, batched prompt reading and both APIs work on the tested card. The limits that qualify the claim above (all of them, with detail, in [`docs/STATUS.md`](docs/STATUS.md)):

* Tested on one card, one driver, one model file and one compiler. No Windows build.
* Sampling at temperature above 0 runs on the card and drafts for top-k 1 to 32 (1 to 25 with penalties), any top-p and any penalties, and for the whole vocabulary without penalties; top-p without a top-k, penalties without a top-k and top-k above the limits do not draft and partly use a CPU sampler.
* Verification windows hold 8 rows by default and up to 16 with `--window-rows`, whose card study is unfinished (`docs/STATUS.md`, 3); the context limit is 65,536. One sequence is live on the card at a time.
* The output head's error-bound table is valid for one model file; for another file the engine uses the exact head (7 % slower). The bound is measured, not proved.
* A request that continues a cached conversation can give different (equally valid) text from a read of the whole prompt.
* Sampled code with `--draft auto` reaches 461 to 486, not 500 (the policy uses the model's own draft block when a request samples).

## Documents

| document | what is in it |
|---|---|
| [`AGENTS.md`](AGENTS.md) | the instruction set for an AI agent: check the machine, get the files, build, test, measure |
| [`docs/FINDINGS.md`](docs/FINDINGS.md) | what was measured about the card and the driver (including the Infinity Cache flag, the exact bytes and floor of a token, what a window row is made of), and what did not work |
| `spike/` | stand-alone measurement programs with their own READMEs: bandwidth and cache probes and the no-allocate shim (`bw`), dispatch cost (`gap`), second-queue prefetcher (`pf2q`), a synthetic token of 347 stages (`xstage`), host cores and PCIe (`hetero`), analysis of the stored weights (`bytes`), round arithmetic (`window-algebra`). Build them only with the user's agreement: they put the card under full load |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | method, tables, the other engines, published results, reproduction |
| [`docs/CARD-TUNING.md`](docs/CARD-TUNING.md) | what the card's own clock and voltage settings add, and how to find them safely |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | the engine as built, and how it is verified |
| [`docs/USAGE.md`](docs/USAGE.md) | commands, options, endpoints, sampling, environment |
| [`docs/STATUS.md`](docs/STATUS.md) | what works and what does not |
| [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md) | the tested model files, checksums, the optional drafter |
| [`docs/DEV.md`](docs/DEV.md) | layout, building and testing |
| `docs/DESIGN*.md`, [`docs/MODEL.md`](docs/MODEL.md), [`docs/FORMATS.md`](docs/FORMATS.md), [`docs/TAPS.md`](docs/TAPS.md) | design notes written before the code; `MODEL.md` and `FORMATS.md` are still the reference for the model's mathematics and the tensor types. Three of them (`DESIGN.md`, `MODEL.md`, `FORMATS.md`) are also text input of the `gpu_pfpoison_*` tests |
| [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`NOTICE.md`](NOTICE.md), [`SECURITY.md`](SECURITY.md) | changes by version, how to report a result, what was ported and from where, the server's security notes |

## Versioning

Versions are MAJOR.MINOR.PATCH. Every public commit is one version: it changes the version in `CMakeLists.txt` (shown by `rue version`), adds an entry to `CHANGELOG.md`, and names what was measured on that tree (the tests that passed and the speeds, with their conditions). PATCH: faster or fixed, same features, same interfaces. MINOR: a new capability (for example a new option, endpoint, drafter or supported card) that leaves existing use working. MAJOR: an incompatible change of the command line, the HTTP interface or a file format. Speeds are only comparable between versions that name the same card, driver, model file and client.

## Contributing

The most useful contribution is a measured result from another card, driver or model file, or a faster engine on this card: [`CONTRIBUTING.md`](CONTRIBUTING.md) says what to report.

## Licence

MIT ([`LICENSE`](LICENSE)). Ported material keeps its own notice ([`NOTICE.md`](NOTICE.md)); four Python standard-library files in `tools/bench/ctx/` are under the Python Software Foundation licence. The model files are not part of this repository and carry their own licences (Apache-2.0).

## Credits

The model is Qwen4-35B-A3B by the Qwen team (Apache-2.0); the GSQ-RCO quantisation is by ISTA-DASLab; the uncensored GGUF build we tested is by Abiray; the DFlash2 drafter is by RadixArk. The GGUF format, the quantisation formats and their reference code, the tokenizer behaviour and the oracle that the engine is checked against are from llama.cpp and ggml (MIT). The design learned from the published work of Citron, AMD-Engine and the patch set around it, Strata and tinygrad (all MIT), and the other engines were measured by running them; see [`NOTICE.md`](NOTICE.md).
