# Radeon Ultra Engine

`rue` is an LLM inference engine for AMD Radeon RX 7000 (RDNA3) cards. It is written from scratch in C++20 and GLSL compute shaders on Vulkan (Mesa RADV), reads prompts, decodes and drafts tokens on the card, and serves OpenAI-style and Anthropic-style HTTP APIs (so Claude Code and the usual clients can talk to it).
It runs two models, each with an engine built for its file:

* **Qwen4-35B-A3B** (uncensored GSQ-RCO IQ3_S GGUF, 17 GB + a 22 GB n-gram table): 270 tokens per second plain and about 600 on code with drafting on a Radeon RX 7900 XT (stock card; 285 and 637 tuned), a context of up to 131,072 tokens.
* **Ministral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview, uncensored Q8_0 + MXFP4, 55 GB): 62 to 90 tokens per second on the same card although only about a third of its experts fit in its memory (the rest sit in system RAM), a context of 131,072 tokens. No weights are published here; `recipes/ministral5-nano/` makes the file from the original.

> Independent project, not affiliated with or endorsed by AMD, Mistral AI or the Qwen team. Radeon is a trademark of Advanced Micro Devices, Inc.

## Cards: what was tested and what was not

**Tested: one Radeon RX 7900 XT 20 GB (Navi 31), Mesa RADV 26.3.1, Linux. Everything measured in this repository was measured on it.** The engine is written for RDNA3 and finds the card by chip family, not by one PCI id; everything it needs from the card (memory size and budget, limits, subgroup sizes, matrix-core types) it reads from Vulkan. The other cards below were **not** run. What was done for them: the one place that was 7900 XT-specific (the device choice) was replaced, the memory plan was made to follow the memory budget, qwen4 can keep part of its weights in system memory, and a smaller card's memory was emulated on the 7900 XT (`RUE_VRAM_LIMIT_MIB`: the heap and the budget the engine sees, and every allocation, are capped; the engine's memory plan, its warnings and its text are those of a smaller card, its speed is not: memory bandwidth, compute units, Infinity Cache and PCIe link of the real card differ).

| card | memory | memory bandwidth (spec) | Qwen4 | Ministral 5 Nano |
|---|---:|---:|---|---|
| RX 7900 XTX | 24 GB | 960 GB/s | not tested; expected to fit with both drafters at 131,072 tokens (the 7900 XT does not) | not tested; more experts would fit in memory |
| **RX 7900 XT** | **20 GB** | **800 GB/s** | **tested** (all numbers below) | **tested** |
| RX 7900 GRE, RX 7800 XT, RX 7600 XT | 16 GB | 576 / 624 / 288 GB/s | not tested; 16 GB emulated: 6 of 40 layers' experts in system memory, plain 176 tok/s, same text | not tested; 16 GB emulated: 3,044 expert slots, decode 55 tok/s, same text |
| RX 7700 XT | 12 GB | 432 GB/s | not tested; 12 GB emulated: 18 layers' experts in system memory, plain 96 tok/s, same text | not tested; 12 GB emulated: 1,759 expert slots, decode 49 tok/s, same text |
| RX 7600 | 8 GB | 288 GB/s | not tested; 8 GB emulated: 30 layers' experts in system memory, plain 66 tok/s, same text (6 GB at a 16,384-token context starts; speed not measured) | not tested; 8 GB emulated: 474 expert slots, decode 43 tok/s, same text |

Decode is bound by memory bandwidth (a Qwen4 token streams 2.1 GB), so a card with less bandwidth is expected to be slower roughly in proportion; that is arithmetic, not a measurement. Cards that are not RDNA3 desktop cards (RDNA2 and older, RDNA4, the APUs, other vendors) are refused at start with the list of Vulkan devices; `RUE_DEVICE` forces another device with a warning and no promise. There is no Windows or macOS build.
If you run it on another card, a measured result (the card, driver, the commands and the numbers; [`CONTRIBUTING.md`](CONTRIBUTING.md)) is the most useful thing you can send.

## Models

| | Qwen4-35B-A3B | Ministral 5 Nano |
|---|---|---|
| file | `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (17.3 GB) and `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21.8 GB) from the Hugging Face repository `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`; optional DFlash2 drafter (Q8_0) | `m5n-abl-q8-mxfp4.gguf` (55.2 GB), made by [`recipes/ministral5-nano/`](recipes/ministral5-nano/README.md) from `mistralai/NemoChonk-Nano-95B-A7B-Preview` |
| licence of the weights | Apache-2.0 (model cards) | **Mistral 5 Ecosystem Open-Weight License** (modified MIT; a commercial licence is needed for "Model as a Service" businesses and above 1 billion US dollars of revenue): read it, the recipe says where |
| memory | 14 GiB of weights on the card, 16.7 GiB at 65,536 tokens, 19.7 GiB with both drafters; 60 GB RAM was used | dense weights 4.6 GB + state on the card, the 48 GB of experts in a VRAM cache and host RAM (30 GB pinned) and on the host CPU; **64 GB RAM**, a CPU with AVX-512 VNNI (Zen 4 / 5) |
| speed (7900 XT) | plain 272 (tuned card 285), code with drafting 594 to 612 (637), thinking text 350 to 374 (391) tok/s; drafting never changes the text | decode 62 to 75 tok/s, 86 to 90 on edits and 83 to 118 on long repeated code with copy drafting (exact), reading 400 to 490 tok/s |
| context | 65,536 default, 131,072 (`--ctx`), compressed caches opt-in (`--kv`) | 131,072 default |
| checksums, details | [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md) | [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md), [`recipes/ministral5-nano/README.md`](recipes/ministral5-nano/README.md) |

The engine is not a general GGUF runner. It picks its engine by the file's `general.architecture` (`qwen4exp`, `nemochonk`); other files are refused. Both models here are uncensored derivatives: they answer requests their originals refuse.

## Quick start

Needs Linux, Mesa RADV with Vulkan 1.3 (26.3.1 was used), a C++20 compiler (GCC 16.2 was used; no other was tried), CMake 3.25+, Ninja, `glslc`, the Vulkan headers and loader, Python 3.

```
git clone https://github.com/zelo533/radeon-ultra-engine.git && cd radeon-ultra-engine
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build                      # about 70 s on 16 threads; build on the machine that will run it (-march=native in the drafting code)
ctest --test-dir build -L unit           # needs neither a model nor the card (about 7 minutes)
build/src/vk/rue-vkinfo --no-probe       # which card the engine picked, its family and memory
```

**Qwen4:** download the two GGUF files (checksums in [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md)), then

```
export RUE_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export RUE_NGRAM=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
build/src/cli/rue serve --backend gpu --draft auto --ctx 16384        # http://127.0.0.1:8080
curl localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Write a haiku about caches."}],"max_tokens":300,"temperature":0,"reasoning_effort":"off"}'
```

`--draft none|mtp|dflash2|copy|auto` selects drafting (default `none`; `auto` is the usual choice; `dflash2` needs the drafter file, [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md)), `--ctx N` the context (default 65,536, at most 131,072), `--kv q8` a smaller cache for long contexts. On a card with less than about 20 GB, Qwen4 keeps part of its experts in system memory by itself and says so (`--offload`, section "Smaller cards").

**Ministral 5 Nano:** read the licence and follow [`recipes/ministral5-nano/README.md`](recipes/ministral5-nano/README.md) to make `m5n-abl-q8-mxfp4.gguf`, then

```
build/src/cli/rue serve --backend gpu --model /path/to/m5n-abl-q8-mxfp4.gguf        # context 131,072, copy drafting; no n-gram file
```

**A client:** the server speaks OpenAI chat completions (`/v1/chat/completions`) and Anthropic Messages (`/v1/messages`, `/v1/messages/count_tokens`), with streaming, plus `/v1/models` and `/health`; it listens on 127.0.0.1 and `--key-file` requires a key. For Claude Code, `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` and a dummy `ANTHROPIC_API_KEY` (or the key of `--key-file`). Every option and variable: [`docs/USAGE.md`](docs/USAGE.md). If you use an AI agent, point it at [`AGENTS.md`](AGENTS.md) first.

## Results

All on the one tested card (RX 7900 XT, stock clock and voltage, power cap 253 W, unless a row says tuned), through `rue serve`, greedy, 700 generated tokens for Qwen4; other conditions in the linked documents.

### Qwen4: against four other engines (same card, file, client, prompts)

**Radeon Ultra Engine was the fastest engine we know of for decoding this Qwen4 file on this card** when it was measured (v1.0.0, 2026-12-14; later versions are as fast or faster, [`CHANGELOG.md`](CHANGELOG.md)): faster than each of the four other engines we could run (Citron, AMD-Engine, llama.cpp with Vulkan, Strata) in every column. That is the whole claim: decoding, these engines and versions, this card and file at stock settings, these four prompts. Others have published higher prompt-reading speeds on other files and cards, so we do not claim the fastest prompt reading; and it is not a claim for any other card, file, driver or workload. The other engines were not tuned for this file by us or their authors and none ran on the file it was built for; a different card, version or setting can change the order. Method, versions, patches and fairness limits: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) section 5.

![Tokens per second on a Radeon RX 7900 XT, this engine against four other engines: plain decode +33 %, code +36 %, thinking text +53 %, reading a 7,810-token prompt +16 %, reading a 37,224-token prompt +20 % over the next fastest engine](docs/img/engine-comparison-light.svg#gh-light-mode-only)
![Tokens per second on a Radeon RX 7900 XT, this engine against four other engines: plain decode +33 %, code +36 %, thinking text +53 %, reading a 7,810-token prompt +16 %, reading a 37,224-token prompt +20 % over the next fastest engine](docs/img/engine-comparison-dark.svg#gh-dark-mode-only)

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

(Row: v1.0.0, best measured cell of each engine, the other four measured on 2026-12-12. v1.2.0 reads 6.7 % faster and drafts 2 to 7 % faster; plain decode is 272 through the server.) Two of the others ran with local patches to load the file (`docs/BENCHMARKS.md`, 5). With the card's own settings tuned (memory clock 1,300 MHz, -150 mV; [`docs/CARD-TUNING.md`](docs/CARD-TUNING.md), read its first box before you change anything) the engine gains another 5 to 11 % with identical answers: plain 261, code 563, thinking 357 tokens per second.

### Qwen4 at v1.3.0: 131,072 tokens of context

Same card, tuned as above, `rue serve --ctx 131072`, War and Peace in front of the request, one request per cell, 256 tokens (plain) or 700 / 600 (code / thinking), measured on this release's build; `research/q4ctx/RESULT.md` has the method and the same figures from the build this one grew from. v1.3.0 gives the text hashes of v1.2.0 at every cell it was run ([`docs/RELEASE-v1.3.0.md`](docs/RELEASE-v1.3.0.md)).

| context in use (tokens) | reading, `--draft none` | plain decode | code, `--draft auto` | thinking text, `--draft auto` |
|---|---:|---:|---:|---:|
| 0 | | 286 | 592 | 393 |
| 16,000 | 6,432 | 225 (the noisiest cell: 225 to 237 on four servers) | 436 | 359 |
| 64,000 | 5,990 | 258 | 451 | 354 |
| 118,000 | 5,778 | 255 | 416 | 362 |

The f16 cache at 131,072 tokens takes 2.7 GiB: 19,256 MiB of the card are in use with `--draft none` (of 20,464 MiB, 281 of them another process's), 19,832 MiB with `--draft auto`, which at this context runs with the model's own draft block (MTP) and the copy drafter, the DFlash2 drafter not fitting beside the cache; the prompt is read in chunks of 2,048 tokens then (5,464 tokens per second at 118,000 tokens with the drafters attached). `--kv q8` (lossy: 8-bit, rotated) saves 1.2 GiB and keeps both drafters. On a 118,000-token text with facts planted at 2, 25, 50 and 90 % of it, every fact was found with f16 and with q8, one question each and all four in one question (8 of 8 each; this build, [`research/q4ctx/RESULT.md`](research/q4ctx/RESULT.md) section 3).

### Ministral 5 Nano

`rue serve --model m5n-abl-q8-mxfp4.gguf`, the tuned card, a host with 60 GB of RAM and a Zen 5 CPU; greedy; `research/m5n/` has the method and every figure. 28 of its 40 blocks are mixtures of 512 experts (10 per token): 4,320 of the 14,336 experts fit the card, 9,001 sit in system memory the card reads, the others are read from the file or computed on the CPU.

| | tokens per second |
|---|---:|
| decode, 512 to 4,096 tokens of context | 62 to 75 (code 73 to 74, edits 66 to 68) |
| decode with copy drafting, on edits / repeated code | 86 to 90 / 83 to 118 at 32,000 to 128,000 tokens |
| reading a prompt | 400 to 470 (a 128,000-token prompt in 4.5 to 5 minutes) |
| decode at 128,000 tokens of context | 61 to 72 |

Copy drafting never changes the text (every prompt gave one hash with and without it). Against llama.cpp (Vulkan, experts on the CPU, the same file, measured once during development with its own tools, so not like-for-like): decode 24.6 and reading 168 tokens per second at a short context. Planted facts at 2, 25, 50 and 90 % of a 119,000-token text were all found. Against llama.cpp's CPU arithmetic on the same file the top-1 token is the same in 97.6 to 98.0 % of positions (mean KL 0.0017 to 0.0037) at 8,000, 32,000 and 130,000 tokens. A conversation reads only its new tokens (live sequence plus state checkpoints): `rue-ncqa`, 0 failures.


### Smaller cards (emulated on the 7900 XT)

`RUE_VRAM_LIMIT_MIB` makes the engine on the 7900 XT see a card of 16,368, 12,272 or 8,176 MiB (what RADV reports for a 16, 12 or 8 GB card). The tuned card, `rue serve`, the same four prompts as above; "same text" means the text hash of every prompt equals the one of the full card.
What it shows is how the engine's memory plan behaves when memory is short and what that costs here; it is not the speed of those cards, which also differ in memory bandwidth (a real RX 7600 has 288 GB/s against 800), compute units, Infinity Cache and PCIe link (a 7600 has x8).

**Qwen4**, context 65,536, `--draft none`; reading is the first prompt of 7,810 / 37,224 tokens; the last two columns are `--draft auto` (code / thinking text):

| emulated memory | experts kept in system memory | plain decode | reading 7,810 / 37,224 | code / thinking with `--draft auto` | text |
|---|---:|---:|---:|---:|---|
| 20 GB (the real card) | none | 285 | 5,620 / 5,960 (`auto`) | 634 / 386 | |
| 16 GB | `none`: 6 of 40 layers, 1.9 GiB; `auto`: 12 layers, 4.0 GiB | 176 | 4,683 / 4,675 | 196 / 145 | same |
| 12 GB | `none`: 18 layers, 6.0 GiB; `auto`: 23 layers, 7.7 GiB | 96 | 3,282 / 3,220 | 123 / 90 | same |
| 8 GB | 30 layers, 10.1 GiB (at a context of 16,384: 27 layers, 9.1 GiB, plain 71) | 66 | 2,569 / 2,487 | not run | same |

The engine said so at start ("weights do not fit the card ... the routed experts of 6 layers (1.90 GiB) stay in system memory and are read over PCIe") and worked out how many layers to move from the free memory; with `--draft auto` it moves more, to leave room for the drafters (the `auto` column). Drafting is exact here too but pays less: the thinking prompt was slower with `--draft auto` than with `--draft none` at 16 and 12 GB (a verification window reads more distinct experts from system memory), code was faster; use `--draft none` or measure your own text. A model that cannot fit even with every routed expert moved is refused with the card size it needs (4 GB emulated: "a card with at least 6 GiB"); `--offload off` refuses at the first byte that does not fit.

**Ministral 5 Nano**, `rue-ncgpu bench` (4,096 tokens of context, 128 tokens decoded, context 8,192, so a little more expert cache than the default context of 131,072 leaves); token hashes of the spec bench equal to the full card's at every size:

| emulated memory | experts in the VRAM cache (of 14,336) | decode | reading |
|---|---:|---:|---:|
| 20 GB (the real card) | 4,320 | 61 | 467 |
| 16 GB | 3,044 | 55 | 399 |
| 12 GB | 1,759 | 49 | 342 |
| 8 GB | 474 | 43 | 295 |

At 12 GB with the default context (131,072) the server starts (ready in 16 s) and answers. A smaller card does less on the card and more on the CPU of the host, whose speed and memory then decide.


## What "exact" means

**Drafting never changes the output.** With `--draft mtp`, `dflash2`, `copy` or `auto` a request produces the same tokens as with `--draft none`: greedy, and sampled with a fixed seed. This is tested at three levels: the rows of a verification window are bit-identical to plain decode steps; the round loop leaves the token stream and the card state equal to plain decode; and through the server the text hash of every drafting configuration equals the plain one. The same holds for Ministral 5 Nano's copy drafting (hash of every prompt equal with and without).
**Where a weight lives never changes the output**: experts in system memory are read by the same kernels (Qwen4) or computed by a CPU kernel written to give the same bits (Ministral).
It does not mean the text equals llama.cpp's. The model amplifies rounding differences, so two correct evaluations of one prompt can diverge after some tokens, including two paths of this engine (reading a prompt in batches or token by token, or in chunks of different size). Against llama.cpp the engine agrees on the top-1 token in 92.0 % of 512 teacher-forced positions for Qwen4 (mean KL 0.0230 against 0.0193 for llama.cpp's own other path) and in 97.6 to 98.0 % for Ministral 5 Nano (mean KL 0.0017 to 0.0037). [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), section 10, says how everything is verified.

## Known limits

* Tested on one card, one driver, one host, one compiler, two model files; the other cards are emulated or untested (above). No Windows or macOS build.
* **Qwen4 on a card that is too small keeps experts in system memory and decodes slower** (table above). Not run on a real smaller card.
* **Ministral 5 Nano needs about 64 GB of RAM and, for its host expert kernels, AVX-512 VNNI**; the tested host had 60 GB and a Zen 5 CPU. The host kernels have a scalar fallback for other CPUs (`RUE_M5N_HOST_ISA=scalar` on the tested host: decode 14.7 tokens per second against 61.6 with AVX-512, same text; no AVX2 form exists). Its first requests after a start read experts from the file (slow until the page cache holds them).
* **Ministral 5 Nano: about 1 batched prompt read in 150 can differ from the others** in one attention head (a wrong partial result from a driver or card fault under that load, not found in any software cause; all runs were on the tuned card setting; `research/m5n/SPEC.md`, "Identity"). It was seen in the batched prompt read only.
* Qwen4: one live sequence on the card at a time; sampling settings outside the drafting range use a CPU sampler; the output head's bound table is valid for the tested file (another file is 7 % slower and says so). All of it with detail: [`docs/STATUS.md`](docs/STATUS.md).
* Compressed Qwen4 attention caches (`--kv q8|q8q4|nvfp4`) are lossy and opt-in; their measured quality is in [`research/q4ctx/RESULT.md`](research/q4ctx/RESULT.md).
* Plain Qwen4 decode of 300 tokens per second was not reached ([`docs/STATUS.md`](docs/STATUS.md), 1).

## Documents

| document | what is in it |
|---|---|
| [`AGENTS.md`](AGENTS.md) | the instruction set for an AI agent: check the machine, get the files, build, test, measure |
| [`recipes/ministral5-nano/`](recipes/ministral5-nano/README.md) | how to make the Ministral 5 Nano file, with the licence note and the refusal numbers |
| [`docs/USAGE.md`](docs/USAGE.md), [`docs/STATUS.md`](docs/STATUS.md), [`docs/MODEL-FILES.md`](docs/MODEL-FILES.md) | commands, options, endpoints and environment; what works and what does not; the tested files and checksums |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/FINDINGS.md`](docs/FINDINGS.md) | method and tables; the engine as built and how it is verified; what was measured about the card and the driver, including what did not work |
| [`research/m5n/`](research/m5n/), [`research/q4ctx/RESULT.md`](research/q4ctx/RESULT.md) | the work behind Ministral 5 Nano (design, speculative decoding, context, prompt reuse) and the 131,072-token context with compressed caches |
| [`docs/CARD-TUNING.md`](docs/CARD-TUNING.md), `spike/` | what the card's own clock and voltage settings add and how to find them safely; stand-alone measurement programs (they put the card under full load) |
| [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`NOTICE.md`](NOTICE.md), [`SECURITY.md`](SECURITY.md), [`docs/RELEASE-v1.3.0.md`](docs/RELEASE-v1.3.0.md) | changes by version, how to report a result, what was ported from where, the server's security notes, this release |

## Versioning

Versions are MAJOR.MINOR.PATCH. Every public commit is one version: it changes the version in `CMakeLists.txt` (shown by `rue version`), adds an entry to `CHANGELOG.md`, and names what was measured on that tree. PATCH: faster or fixed, same features, same interfaces. MINOR: a new capability (a new option, model, drafter or supported card) that leaves existing use working. MAJOR: an incompatible change of the command line, the HTTP interface or a file format. Speeds are only comparable between versions that name the same card, driver, model file and client.

## Licence

MIT ([`LICENSE`](LICENSE)). Ported material keeps its own notice ([`NOTICE.md`](NOTICE.md)); four Python standard-library files in `tools/bench/ctx/` are under the Python Software Foundation licence. The model files are not part of this repository and carry their own licences (Qwen4 files: Apache-2.0; Ministral 5 Nano: the Mistral 5 Ecosystem Open-Weight License, see above).

## Credits

Qwen4-35B-A3B is by the Qwen team (Apache-2.0); the GSQ-RCO quantisation is by ISTA-DASLab; the uncensored GGUF build we tested is by Abiray; the DFlash2 drafter is by RadixArk. Ministral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) is by Mistral AI. The GGUF format, the quantisation formats and their reference code, the tokenizer behaviour, the converter and quantiser of the recipe, and the oracle that the engine is checked against are from llama.cpp and ggml (MIT). The abliteration follows Arditi et al., "Refusal in language models is mediated by a single direction" (2024). The design learned from the published work of Citron, AMD-Engine and the patch set around it, Strata and tinygrad (all MIT), and the other engines were measured by running them; see [`NOTICE.md`](NOTICE.md).
