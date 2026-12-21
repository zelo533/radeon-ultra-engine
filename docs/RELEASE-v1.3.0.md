# Radeon Ultra Engine v1.3.0

Release notes (the text for the GitHub release). Every figure was measured on one Radeon RX 7900 XT 20 GB (Navi 31), Mesa RADV 26.3.1, Linux, with the card tuned as in [`docs/CARD-TUNING.md`](CARD-TUNING.md) unless a line says stock; method and numbers in the linked documents.

## What is new

* **A second model: Ministral 5 Nano** (NemoChonk-Nano-95B-A7B-Preview), in the same binary. 95 B parameters, 7 B active: 62 to 75 tokens per second on the 7900 XT although only a third of its experts fit the card (the rest is read from system memory or computed by the CPU), 83 to 118 with copy drafting on edits and repeated code, a context of 131,072 tokens, conversations that read only their new tokens. **No weights are published.** [`recipes/ministral5-nano/`](../recipes/ministral5-nano/README.md) makes the file from the original checkpoint: download, convert, remove the refusal direction, quantise (Q8_0 dense + MXFP4 experts), with the pinned versions, the licence note (Mistral 5 Ecosystem Open-Weight License: read it, a commercial licence is needed for "Model as a Service" businesses and above 1 billion US dollars of revenue), the measured refusal rate (original 51 of 52 held-out harmful prompts refused, 6 of 52 for the file the recipe makes, run through `rue serve`; 2 of 64 harmless prompts refused) and KL numbers, and the SHA-256 of every file, with which steps reproduce ours bit for bit.
* **Qwen4 with a context of 131,072 tokens** (`--ctx`, f16 cache, bit-identical to 1.2.0 up to 65,536) and opt-in compressed caches (`--kv q8|q8q4|nvfp4`).
* **Other Radeon RX 7000 (RDNA3) cards.** The engine finds the card by chip family (Navi 31 / 32 / 33) instead of one PCI id, and reads everything else from the driver. Qwen4 keeps part of its experts in system memory when the card is too small (`--offload auto`, the text is unchanged). **None of these cards was run.** What was done: the memory plan was emulated on the 7900 XT at 16, 12 and 8 GB (`RUE_VRAM_LIMIT_MIB`): Qwen4 decodes 176, 96 and 66 tokens per second there with the same text as the full card (285), Ministral 55, 49 and 43 (61). Real cards differ in memory bandwidth, compute units, Infinity Cache and PCIe link; a measured result from one is the most useful thing you can send ([`CONTRIBUTING.md`](../CONTRIBUTING.md)).

## Unchanged

Every Qwen4 text hash of v1.2.0 at the default context with the f16 cache: the in-process benchmark (`e3bc162ed7275c33`, 282.6 tokens per second, v1.2.0 the same) and the server prompts under every draft mode, greedy and sampled. Details of the release gate below.

## The release gate

All on the tested card (tuned, as above), 2026-12-20, on the build of the last source change (`git log -- src`; only documents changed after it). "Unchanged" means the text hash equals the one of the v1.2.0 build (or of the development build this release grew from where a cell did not exist before).

| gate | result |
|---|---|
| unit tests, laptop (`ctest -L unit`) | 27 of 27 pass (339 s) |
| Qwen4 in-process benchmark (`rue-gpuparity --mode bench`) | hash `e3bc162ed7275c33` as v1.2.0; 282.6 tokens per second (v1.2.0 build, same job: 282.5) |
| Qwen4 server hashes, f16 cache, `--ctx` 65,536 **and** 131,072, `--draft none / mtp / dflash2 / auto`, greedy and sampled (seed 7): code `4e902ff4bf` / `644a2c01c0`, thinking `056a6a3ef5` / `c22b79df62`, edit8k `f2261a1934`, ctx40k `21cc7ff84e`, ctx5k `e3e5a31e5f`, ctx60k `ae9591c540`; also with prompt-read chunks of 2,048 and 1,024 | **38 of 38 cells unchanged** (`g1-hashes.sh`) |
| `--kv q8` and `q8q4`, `--ctx 131072`, `--draft auto` and `none`, four prompts each, and q8 sampled | 18 of 18 cells equal to the output of the development build (f8f66e6) (before the last two changes, which do not touch a kernel); the live-server client (`llm-speed`, `--draft auto --kv q8 --ctx 131072`, DFlash2 drafter) on the final build and on f8f66e6: code `d3a3320b45`, thinking `361faa03c5`, edit8k `35ce112ce0`, ctx40k `fc44f35f2d`, both rounds, equal draft counts, equal speeds (648 / 406 / 660 / 461) |
| indexer against its CPU reference on real text, 9 positions up to 131,000 | 0 of 512 selected ids differ at every position |
| needles in a 118,000-token text through `rue serve --ctx 131072` | f16 8 of 8, q8 8 of 8 |
| card suites (ctest, label gpu) | decode, QA, round, MTP, DFlash2, window 35 of 35 (1,021 s); prefill and kernel 11 of 11; poison 19 of 19 (1,577 s); `gpu_kv128k_*` 4 of 4 (1,461 s); `kvf_*` 16 of 16 (508 s): 85 of 85 (the poison and switch subset, 6 tests, ran a second time and passed) |
| speed and memory at 131,072 (f16) | 19,256 MiB in use plain, 19,382 peak; `auto` 19,832 / 19,954; the figures of `research/q4ctx/RESULT.md` to the MiB; speeds in `README.md` equal its table within 1 % |
| Ministral 5 Nano against m5n/base (57ed3fd): `rue-ncgpu ckpt` (4 cases), `rue-ncqa` (copy and none), spec bench | checkpoint restores bit-identical in all 4; `rue-ncqa` 0 failures, 0 reference flakes in both modes; every token hash equal to base and, within a run, equal with and without drafting; decode 60.6 to 62.8 (bench) and 66 to 91 (spec) tokens per second, base 62.4 to 63.3 and 66 to 90 |
| Ministral needles at 117,800 tokens (`rue serve`, copy drafting) | single 4 of 4, all four in one question 4 of 4 |
| emulated 16, 12 and 8 GB cards | Qwen4: the four prompts' hashes equal to the full card's at every size and draft mode; Ministral: token hashes equal; speeds in `README.md`; `--offload off`, an emulated 4 GB card and a 6 GB card with `--ctx 16384` behave as documented |
| new tests on the card | `vram_limit_gpu`, `engine_model` (host plan of the weights), `vk_gpu`, `vkinfo_gpu` pass |
| fresh clone, `README.md` quick start only | clone, `cmake`, `cmake --build` (97 s, 0 errors), `rue-vkinfo`, `rue serve --backend gpu --draft auto --ctx 16384`, one `curl`: a haiku came back |
| recipe, checked on the box | `abl.py apply` and `llama-quantize` reproduce our files bit for bit from our inputs; the importance matrix changes no tensor; the converter, step 5 and the checkpoint download were not re-run (the recipe README says which steps reproduce what) |

Not run: any card other than the 7900 XT, the `q8_gpu_*` suites (not in the gate of the development build either), a Windows build, the download of the Ministral checkpoint.

## Known limits

* One tested card. The other cards are emulated or untested; a real small card may run out of memory after the load if its overheads differ from the 7900 XT's (the estimate of what the engine allocates after the weights comes from this card).
* Ministral 5 Nano needs about 64 GB of RAM and a CPU with AVX-512 VNNI for its host expert kernels (a scalar fallback exists: decode 14.7 against 61.6 tokens per second on the tested host), and about 1 batched prompt read in 150 differs in one attention head (a card or driver fault under that load; not found in software).
* Qwen4 with `--offload` and drafting: thinking text can be slower with `--draft auto` than with `--draft none` when experts are in system memory.
* The Ministral file is an uncensored derivative: it answers what the original refuses. The recipe's refusal numbers come from a phrase list on short AdvBench-style prompts.
* No Windows or macOS build. Plain Qwen4 decode of 300 tokens per second was not reached.

## Files

No model file is part of the release. Qwen4: the checksums of the two tested GGUF files and the optional drafter are in [`docs/MODEL-FILES.md`](MODEL-FILES.md). Ministral 5 Nano: the checksum of the file the numbers were measured on is `7964054d794b1503f712f3de1b54a0c34faba1470681d84c00bbadd91de41e31` (55,210,264,352 bytes), `tensors.sha256` in the recipe lists every tensor.

## Thanks and licences

MIT for this repository. llama.cpp / ggml (MIT) for the format, the converter and quantiser of the recipe and the reference the engine is checked against; the Qwen team, ISTA-DASLab, Abiray and RadixArk for the Qwen4 files and drafter; Mistral AI for Ministral 5 Nano. Not affiliated with AMD, Mistral AI or the Qwen team. [`NOTICE.md`](../NOTICE.md).
