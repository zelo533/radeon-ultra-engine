# AGENTS.md: reproducing the results of Radeon Ultra Engine on your own card

This page is for an AI coding agent working for the owner of a Radeon card. It is a checklist in order. Do each step, check its result, and only then go to the next one.
When a check fails or a number differs from the reference, stop, tell the user what you saw, and do not work around it silently. The documents named below hold the detail; this page only says what to do and what to read.

## Quick path

The commands of sections 4 and 6 in one place, for a machine that already meets section 2 and has the files of section 3 (read the sections before you run them):

```
git clone https://github.com/zelo533/radeon-ultra-engine.git && cd radeon-ultra-engine
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build && ctest --test-dir build -L unit
build/src/cli/rue version                                     # rue 1.3.0 (Radeon Ultra Engine)
build/src/vk/rue-vkinfo --no-probe                            # which Vulkan device and features the driver offers
export RUE_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf RUE_NGRAM=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384     # reference: 269.4 tokens per second, hash e3bc162ed7275c33
```

Report back (`CONTRIBUTING.md` has the template): the card, PCI id and driver; `rue version` and the compiler; the file name and its SHA-256; which test tiers of section 5 you ran and what failed or skipped; the in-process benchmark line with its hash; the four speeds of section 7 with the commands; and "untested" for everything else.

## 1. What this repository is, and what it is not

* `rue` is one inference engine (C++20 and GLSL compute shaders on Vulkan, Mesa RADV) for two model families in GGUF form, each with one tested model file (section 3): **Qwen4-35B-A3B** (a ready-made file; the engine of most of this page) and **Ministral 5 Nano** (NemoChonk-Nano-95B-A7B; a file you make with `recipes/ministral5-nano/`, section 3b).
  It has an HTTP server (OpenAI-style and Anthropic-style APIs), a one-shot command, speculative decoding (three drafters for Qwen4, a copy drafter for Ministral), and a large set of tests. The model is chosen by the file's `general.architecture`.
* It was tuned and measured on one card: Radeon RX 7900 XT, 20 GB (Navi 31, PCI id `0x744c`), with Mesa RADV 26.3.1 on Linux, on one host (Ryzen 9 9950X3D, 60 GB RAM), on 2026-12-12 to 2026-12-20.
  **Nothing else was tested**: not the RX 7900 XTX (it reports the same PCI id), not the RX 7800 XT, 7700 XT, 7600 or another RDNA3 or other card, no other driver version, no other OS (there is no Windows build), no other compiler than GCC 16, no other model file.
  Smaller cards were **emulated** on the 7900 XT with `RUE_VRAM_LIMIT_MIB` (`README.md`, "Cards"): that shows what the engine does when memory is short, not how fast a smaller card is.
* "A similar card" here means: an AMD RDNA3 desktop card (Navi 31, 32 or 33: RX 7900 / 7800 / 7700 / 7600 series) that Mesa RADV drives with Vulkan 1.3 and the features of section 2. The engine picks the first such card by itself and warns when you name another device. Whether it starts on such a card, whether its tests pass and what speed it reaches are open questions.
  This repository gives you the method and the reference numbers to find out; it does not promise a result. Say "untested" about anything you did not measure.
* **Two model files.** Every number in this repository was measured with the model files of section 3. When you report a result, name the model file and its checksum with it.
* It is not a general GGUF runner, not an official AMD project (the non-affiliation line is in `README.md`), and not a way to run other models. A different quantisation of the same model is a different file (section 3).

## 2. Check the machine first

Do these checks before you download anything large (step 2 needs the build of section 4, which needs no model file). Report the results to the user in one short table.

1. Card and PCI id: `lspci -nn | grep -i -E 'vga|display'`. The tested card shows `[1002:744c]` (a 7900 XTX and a 7900 GRE show it too: check the memory size). Any other id means "untested card" (RDNA3 desktop ids: Navi 31 `744c 7448 7449 744a 744b 745e`, Navi 32 `747e 7470 7460 7461`, Navi 33 `7480 7483 7489`; `src/vk/gpu_family.cpp`): tell the user and go on only if they agree.
2. After the build of section 4, run `build/src/vk/rue-vkinfo` (`--device X` picks a device, `--no-probe` skips the memory probe). It prints the device the engine would choose, the Vulkan version, the driver name and version, the subgroup sizes, the cooperative-matrix types, the memory heaps with budget and usage,
   and whether the device has what the engine needs. If something is missing it exits 2 and lists exactly what (`lacks what the engine needs: ...`). The required set is in `src/vk/context.cpp`: Vulkan 1.3, buffer device address, subgroup size control with a selectable size of 32, 8-bit and 16-bit storage,
   integer dot product, synchronization2, timestamp queries and a few more. Batched prompt reading also uses `VK_KHR_cooperative_matrix`; what the engine does without it was not tested (`RUE_PREFILL=off` reads prompts with decode steps, about 245 tokens per second, and exists as a fallback).
3. Driver: the reference is Mesa RADV 26.3.1 (Vulkan 1.4). The look-ahead decode loop depends on how this driver runs a host-set event wait (`docs/ARCHITECTURE.md`, 4.2). On another driver version, if decode hangs or stalls, try `RUE_GATE=sem` (legal timeline-semaphore gate, about 2 tokens per second slower) and tell the user. Do not run an untested driver in a way that can hang the card without telling the user first.
4. Memory on the card: the model needs 14.35 GiB of weights; the whole engine needs 16.7 GiB at the full 65,536-token context and 19.7 GiB with both drafters (the card has 19.98 GiB), 433 MiB of sequence state at `--ctx 16384` against 1,422.6 MiB at 65,536. Read the free memory from `rue-vkinfo` (heap budget and usage) or from `/sys/class/drm/card*/device/mem_info_vram_{total,used}`
   (read-only). Close other GPU programs (a desktop on the same card uses memory). If the weights, the sequence state and the asked-for drafters do not fit, Qwen4 keeps the routed experts of the last layers in system memory (`--offload auto`, default) and says so in one warning with the numbers; the card reads them over PCIe, so decoding is slower and the text is the same. `--offload off` refuses with `device memory is short: ... short by X GiB` instead. A card too small even for that is refused with the size it needs (an emulated 4 GB card: "a card with at least 6 GiB"; an emulated 6 GB card started with `--ctx 16384`). This path was only exercised on the tested card with `RUE_VRAM_LIMIT_MIB` (README, "Cards"); no real 16 GB or 12 GB card was tried. `RUE_VRAM_RESERVE_MIB` (default 512) is the memory the engine keeps free: do not lower it without telling the user.
5. Host RAM and disk: the two model files are about 39 GB (17.3 GB and 21.8 GB). The 21.8 GB n-gram table is memory-mapped and read through the page cache; 60 GB of RAM was used and less was not tried. Check `free -g` and `df -h` for the directory that will hold the files. You need about 40 GB of disk for the files, more for the build and for the optional drafter.
6. Host load: the decode loop spins one host core at every token boundary. A loaded host measured slower (`docs/BENCHMARKS.md`, section 4). Check `uptime` before you measure.
7. If there is no RDNA3 desktop card (Navi 31 / 32 / 33): the engine refuses to start and lists the Vulkan devices it sees. `RUE_DEVICE` (`<index>`, `0x<pci id>` or a name substring; `docs/USAGE.md`, section 7) selects another device, with a warning if it is not one of those. **No result is claimed for any other device.** Set it only after the user agrees to run an untested card, and keep the tested card's numbers apart from yours in every report.
   `build/src/vk/rue-vkinfo --no-probe` shows the card family, its memory heaps and (information only) the compute-unit count the driver reports. The kernel parameters (workgroup sizes, tiles, lanes) were tuned on the tested card; no part of the engine depends on the number of compute units or on 20 GB (memory comes from the driver's budget), but another card may be slower than it could be, and the drafting policy's cost table was measured on the tested card.

## 3. Get the files

Ask the user before you download tens of gigabytes, and ask where to put them. Keep them read-only (`chmod a-w`) and never write into them.

* **Weights file** (includes the model's own draft block): `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf`, 17,335,370,080 bytes, SHA-256 `475ae859344f2880317038245bb924e974ac1ee35817a75deb4a441ec6e75fba`.
* **N-gram table** (Q8_0, a second GGUF file): `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, 21,760,487,616 bytes, SHA-256 `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.
  Both are in the Hugging Face repository `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`; the checksums are those of the tested copies and equal the ones the repository showed on 2026-12-14. The repository has replaced its weights file before (a newer draft block, 2026-12-12), so compare the checksum (`sha256sum`) after the download: with another checksum you have another file, and the results below were not measured on it. `rue` takes the two paths explicitly (`--model`, `--ngram`, or `RUE_MODEL`, `RUE_NGRAM`), so no renaming is needed. The oracle documents (`tools/oracle/README.md`, `docs/MODEL.md`, `docs/FORMATS.md`) use a local copy name of the weights file with `-mtp1207` in it: it is the same file.
* What the file is: an uncensored (abliterated) derivative of Qwen4-35B-A3B in the GSQ-RCO IQ3_S quantisation (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, base model `Qwen/Qwen4-35B-A3B`). Tell the user that the tested model is uncensored.
* **Any other file is not supported.** The output head's error-bound table belongs to this one file. The engine fingerprints the output matrix at load; for another file it prints one warning and uses the exact head, which is correct but 7 % slower (`docs/STATUS.md`, 6). Check your file before you load it (after the build of section 4): `build/src/engine/rue-headtable --model "$RUE_MODEL"` prints the fingerprint and exits 0 if it matches the compiled-in table.
  `build/src/cli/rue info "$RUE_MODEL"` reads the weights file (not the n-gram table) without the card and prints the tensor inventory and the planned device arenas (an unreadable or non-GGUF file exits with code 1).
* **Drafter (optional, for `--draft dflash2` and for the DFlash2 part of `--draft auto`):** the DFlash2 drafter of this model, `RadixArk/Qwen4-35B-A3B-Dflash2`, as a Q8_0 GGUF named `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`. The tested file was made from the BF16 GGUF conversion of that drafter
  (`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`, file `Qwen4-35B-A3B-DFlash2-BF16.gguf`, 801,484,032 bytes) with `llama-quantize` of llama.cpp. The test of the Citron engine on 2026-12-12 converted the same BF16 file to Q8_0 with the `selector_*` tensors kept in BF16 (`--tensor-type 'selector_.*=bf16'` among its arguments) and got a file of 550,808,832 bytes; that file was not compared byte for byte with the one used for the engine's numbers.
  The exact arguments used for the engine's own file were not recorded in this repository. The Citron engine's README describes the conversion (`NOTICE.md` and `docs/BENCHMARKS.md`, section 5, name it); read it and show the user the command before you run it. Give the file with `--drafter FILE`, `RUE_DRAFTER`, or a directory in `RUE_DRAFTER_DIR`.
  Without the file, `--draft auto` uses the model's own draft block and the copy drafter; the speed of that exact combination was not measured (`--draft mtp` alone was).
* Licences (Qwen4): the models are published under Apache-2.0 according to their model cards (read 2026-12-12; read them again); the `gufo-org` conversion repository's model card states Apache-2.0 too (read 2026-12-14; `NOTICE.md`). The repository's code is MIT (`LICENSE`).

## 3b. Ministral 5 Nano (optional second model)

No file is downloadable ready-made and none is part of this repository: `recipes/ministral5-nano/README.md` is the recipe (download the original checkpoint from Hugging Face, convert, remove the refusal direction, quantise to Q8_0 + MXFP4). The tested file is `m5n-abl-q8-mxfp4.gguf`, 55,210,264,352 bytes, SHA-256 `7964054d794b1503f712f3de1b54a0c34faba1470681d84c00bbadd91de41e31`.
Do not start the recipe without the user: it downloads 63 GB, needs about 240 GB of disk and 64 GB of RAM for hours, and produces an uncensored derivative of a model whose licence (the Mistral 5 Ecosystem Open-Weight License; a commercial licence is needed for "Model as a Service" businesses and above 1 billion US dollars of revenue) the user must read and accept on Hugging Face. Tell them both.
Run it with `rue serve --backend gpu --model FILE` (no n-gram file; context 131,072 by default; `--draft` auto = copy; `--kv` and `--offload` are refused). Its experts live in system memory beside a VRAM cache: 64 GB of RAM and a CPU with AVX-512 VNNI (Zen 4 / 5) were used; without AVX-512 the host kernels fall back to a scalar form (decode 14.7 tokens per second against 61.6 on the tested host).
Its checks: `build/src/nc/rue-ncqa --model FILE --draft copy|none --ctx 16384 --src DIR` (prefix reuse, 0 failures expected), `build/src/nc/rue-ncgpu ckpt|bench|spec` (`docs/USAGE.md`, 2.1; `research/m5n/CACHE.md`, `SPEC.md`). Known: about 1 batched prompt read in 150 can differ in one attention head (`research/m5n/SPEC.md`, "Identity"; the cause is not found, all runs were on the tuned card).

## 4. Build, and the tests that need no card

Needs: GCC (16 was used; no other compiler was tried), CMake 3.25 or newer, Ninja, `glslc`, the Vulkan headers and loader, Python 3 (benchmark client). The drafting component is built with `-march=native`, so build on the machine that will run it.

```
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build -L unit        # no model, no card
build/src/cli/rue version
```

Check: the build ends without errors and `ctest -L unit` passes (20 tests when configured with `-DRUE_ORACLE_LLAMACPP`, 382 s of process time on the tested host in the release gate; without the oracle option 19 tests are registered). If it fails on your compiler or libraries, report the first error; do not edit the tests. `-DRUE_ORACLE_LLAMACPP=/path/to/built/llama.cpp` adds tests that compare with ggml and needs a built llama.cpp (the tested one was commit b344b48); it is optional.
Executables land in the build tree next to their component: `build/src/cli/rue`, `build/src/vk/rue-vkinfo`, `build/src/engine/rue-gpuparity`, `build/src/engine/rue-headtable`, `build/src/engine/rue-wintest` and so on (`docs/USAGE.md`, section 8). `docs/DEV.md` also describes `tools/box`, the developers' remote build tool: you do not need it and must not use it.

## 5. Tests on the card

Run them in this order; each tier assumes the one before passed. Run one card job at a time (the engine fills the card; two servers do not fit). Ask the user before the long tiers.

* **Tier A** (the card only, no model file): `ctest --test-dir build -R 'vkinfo_gpu|vk_gpu'`, then `ctest --test-dir build -L gpu -LE model`. It checks the Vulkan features, memory mapping and every registered kernel against its CPU reference (`vk_gpu`, `gpu_kernel_*`, `kernels_parity`).
* **Tier B** (the card plus `RUE_MODEL` and `RUE_NGRAM`; no fixtures): the whole engine against itself and against the CPU reference on the real weights.
* **Tier C** (tier B plus fixtures made with a built llama.cpp): agreement with llama.cpp (top-1 and KL), long-context and prompt-reading parity.

Command for tier B (that it needs no fixtures was read from the sources; it was not tried by running without them): `ctest --test-dir build -R 'gpu_(decode_(feed|chained|lookahead|stream)|mtp|window|round|pfpoison)'`. Set `RUE_DRAFTER_DIR` to the directory with the Q8_0 drafter so that the draft cases run; without it they skip.
Time on the tested machine (the final run, which also held the tier C tests): the 59 card tests took 2,723 s in total, about 2,500 s of them in tier B; the longest single tests are `gpu_pfpoison_mod16` 234 s, `gpu_pfpoison_decode` 219 s, `gpu_pfpoison_tiles` 184 s, `gpu_round_basic` 160 s, `gpu_round_stops` 123 s. The other tests need about 10 to 110 s each, a few under 2 s.

Tier C needs the oracle fixtures (`RUE_ORACLE`, about 1.1 GB): `gpu_qa_*` (skip without them), `gpu_decode_oracle`, `gpu_decode_long`, `gpu_decode_head`, `gpu_decode_head_poison` and `gpu_prefill_*` (read from the sources: these fail or throw when `RUE_ORACLE` is missing). `tools/oracle/README.md` says how they are made: a built llama.cpp, then `tools/oracle/build.sh` and `tools/oracle/make_fixtures.sh`.
Those scripts read `RUE_LAB`, `RUE_SRC`, `RUE_DEV` (which must contain a `runs` directory) and `RUE_LLAMACPP`, which the developers' tool set for them; they were run only through that tool, so setting the four variables by hand to local directories is untested. This tier is optional: tiers A and B plus section 6 already check that the engine is exact against itself. Tell the user which tier you ran.
Two DFlash2 tests (`gpu_dflash2_parity`, `gpu_dflash2_accept`) also need the capture files made by `rue-dflash2-capture` and `rue-dflash2-accept` in a directory named by `RUE_D2CAP_DIR`; they skip (exit 77) without `RUE_DRAFTER_DIR` or without a `code.d2cap` there.

Exit code 77 means "skipped" (a variable is missing), not "passed". Read what a failure means:

* **Bit-identity tests** (the engine against itself on your card: `gpu_window_*`, `gpu_round_*`, `gpu_pfpoison_*`, `gpu_decode_lookahead*`, `gpu_decode_stream_*`; `docs/ARCHITECTURE.md`, section 10): a failure is a real defect for your card or driver, or a hang. Stop, keep the log, report. Do not loosen a test.
* **Tolerance tests** (against the CPU reference or llama.cpp: `gpu_decode_feed`, `gpu_decode_chained`, `gpu_prefill_*`, `gpu_decode_oracle`): the limits were set from the tested card. A failure close to a limit may be arithmetic of your card; report the number and the limit.
* `gpu_pfpoison_control_*` pass only when a deliberately wrong setting is detected; they are controls, not features.

## 6. First run, and the self-check

```
export RUE_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf
export RUE_NGRAM=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
build/src/cli/rue load --verify sample                      # loads the model onto the card, reports time, memory, checks; exits when done
build/src/cli/rue generate --backend gpu --prompt "Write a haiku about caches." --effort off -n 120 --draft none
build/src/cli/rue serve --backend gpu --ctx 16384 --draft auto --port 8080 & SRV=$!
until curl -s localhost:8080/health; do sleep 1; done      # {"status":"ok"}
kill $SRV; wait $SRV                                        # SIGTERM stops it cleanly; the card holds one engine at a time
build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384
```

Read what `rue` prints. `rue serve` logs `loading the gpu engine ...` and, when ready, `engine ... ready in S s, context N tokens` and then `rue serve listening on http://HOST:PORT`. With `--draft` it prints a `gpu: drafting '...'` line (or says why drafting stays off). A warning about the output head's table means a model file other than the tested one (section 3).
`RUE_LOG=debug` also lists the Vulkan devices and the one it chose. The load time on the tested machine was not recorded; the first request after a start is slower than later ones (warm-up).

**The in-process benchmark** (`rue-gpuparity --mode bench --tokens 700 --kv 16384`, plain greedy decode, no server) prints the card time per token, the speed, the profile of one token, and `generated token ids: fnv1a e3bc162ed7275c33 over 700 tokens`. Reference, tested card, release v1.2.0 (`docs/BENCHMARKS.md`, 3.1): 269.2 to 269.5 tokens per second (3,685.6 to 3,686.9 us of card time per token), that hash. Release v1.0.0 measured 250.3 (3,969 us) and release v1.1.0 the same as v1.2.0: the two additions of v1.2.0 touch prompt reading and verification windows, not the plain token. With `RUE_DN_VL=0` (the plain-decode kernel change of v1.0.0 switched off) v1.0.0 measured 248.8 tokens per second; with the decode-side poison switches on 249.2; an earlier tree measured 248.5 to 248.8 (3,992 to 3,994 us). Within about 1 % of 269.4 is normal.
What the hash tells you:

* Same model file, same commit, same card and driver: the engine is deterministic, so you should get the same hash again. A different hash on that setup is a defect or a different file: report it.
* A different card or driver: **no claim was tested.** The model amplifies rounding differences (two correct evaluations of one prompt can diverge after some tokens: `docs/ARCHITECTURE.md`, section 10; `docs/STATUS.md`, 7), so another hash is possible without an error. An equal hash is strong evidence that your card computes the same numbers. A different hash is a difference to report with the printed `first generated tokens` text,
  not a verdict. Judge by the tier A and B tests and by the check below, and read the printed text: it must be coherent.
* The check that carries over to any setup: the same prompt through `rue serve` with `--draft none`, `mtp`, `dflash2` and `auto` must print the same text hash (section 7). Drafting must never change the text. That was verified on the tested card only.

## 7. Measure like the developers did

The client is `tools/bench/rue_speed.py` (Python standard library only). It sends four fixed requests and times them on the client side, so every server is timed the same way. Full method: `docs/BENCHMARKS.md`, section 2. Check first that the prompt files are unchanged: `sha256sum tools/bench/ctx/*.py` against the table in `tools/bench/README.md` (other copies change the reading rates).

```
# decode, one server per --draft setting (none | mtp | dflash2 | auto), context 16384
build/src/cli/rue serve --backend gpu --ctx 16384 --draft auto --port 18500 --quiet & SRV=$!
until curl -s localhost:18500/health >/dev/null; do sleep 1; done
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think
# what a client that sends only a seed gets (the server's own sampling defaults, drafting stays on the card), same server:
python3 tools/bench/rue_speed.py --port 18500 --rounds 2 --only code,think --extra-json '{"temperature":null,"seed":7}'
kill $SRV; wait $SRV                     # the next server needs the card
# prompt reading, a fresh server with context 65536; the two long prompts alternate, so every request is a full read
build/src/cli/rue serve --backend gpu --ctx 65536 --draft none --port 18501 --quiet & SRV=$!
until curl -s localhost:18501/health >/dev/null; do sleep 1; done
python3 tools/bench/rue_speed.py --port 18501 --rounds 2 --only edit8k,ctx40k
kill $SRV; wait $SRV
# the same through a script that starts and stops its own server (needs RUE_BUILD, RUE_SRC, RUE_DEV set; RUE_DEV is a scratch directory that must exist)
RUE_BUILD=$PWD/build RUE_SRC=$PWD RUE_DEV=/path/to/scratch tools/rue-prefill-speed.sh 65536 2 edit8k,ctx40k auto
```

The client prints one line per request: tokens read and reading rate, tokens generated and decode rate, total time, a **text hash**, and the server's own counts (`drafts accepted/verified`). Reference values, release v1.0.0, RX 7900 XT, Mesa RADV 26.3.1, model file of section 3, greedy, 700 tokens, release gate of 2026-12-14 (two rounds):

| `--draft` | code (tok/s) | thinking text (tok/s) | text hash code / think | reading 7,810 / 37,224 tokens (tok/s, client side, first to second request) |
|---|---:|---:|---|---:|
| none | 252.3 to 252.7 | 252.2 | `4e902ff4bf` / `056a6a3ef5` | 4,996 to 5,447 / 5,038 to 5,047 |
| mtp | 510.1 to 512.3 | 342.3 to 343.0 | the same two | |
| dflash2 | 537.9 to 539.5 | 311.4 to 311.8 | the same two | |
| auto | 526.2 to 527.5 | 338.5 to 338.6 | the same two | 4,924 to 5,369 / 4,995 to 5,005 |

Other hashes: edit8k `f2261a1934`, ctx40k `21cc7ff84e` (same in both rounds and with or without drafters). Sampled with a client that sends only a seed: code `644a2c01c0`, thinking `c22b79df62`; whole vocabulary at temperature 1: `142ec3a4e0` / `cdeb726a24`. Decode after the long prompts: 234 to 236 tokens per second plain. The sampled speeds are in `docs/BENCHMARKS.md`, 3.2.
Hashes only compare when the prompts, the model file and the commit are the same.

What moves the numbers, and by how much (all measured on the tested machine):

* **Spread:** the same configuration moved 2 to 3 % between jobs and about 1 % inside a job. A result a few percent below the table is not a finding; a result well below it needs a cause (host load, card clocks, thermal or power state, driver) before you report it as a result of the engine.
* **Card state:** in the runs whose card state was sampled the memory clock sat at its top state (1,249 MHz). The active level shows in `/sys/class/drm/card*/device/pp_dpm_mclk` (the `*` marks it; read-only; it may not be readable while the card is suspended). Record it with your numbers.
* **Host load:** on a host with a load average of 35 to 62 an earlier tree measured 210 to 227 tokens per second against 232 to 237 on an idle host (`docs/BENCHMARKS.md`, 4).
* **First request after a start** includes warm-up (reading 4,996 against 5,447 tokens per second; `edit8k` decode with `auto` 387 against 576). Discard it or use round 2.
* **Prompt cache:** repeating one prompt reads only the new tokens, so it does not measure reading. Alternate two prompts as above.
* **Drafting depends on the text:** on two equally valid continuations of the same prompt one engine accepted 77 and 71 % of drafted tokens with `--draft mtp` and 75 and 78 % with `--draft dflash2`. A speed-up on one text is not a promise for another.
* Report the configuration with every number: card, driver, commit, model file, `--draft`, `--ctx`, sampling, client command.

## 8. Settings that matter for speed

Details and every option: `docs/USAGE.md`.

* **`--draft none|mtp|dflash2|copy|auto`** (default `none`; `auto` is the usual choice). Drafting is exact: the text equals the plain text. `auto` = the model's own draft block (MTP) inside the reasoning block and when the request samples, DFlash2 in a greedy answer if its file is present, the copy drafter when a long match exists.
  Measured (table in section 7): `dflash2` is best on the code prompt (538 to 540 against `auto` 526 to 528), `mtp` on the thinking prompt (342 to 343 against `auto` 338.5 and `dflash2` 311 to 312); with sampling by the server's defaults `dflash2` was faster on code (509 to 511 against `auto` 465 to 466) and `mtp` or `auto` on thinking (312 to 316 against 282.5). That is one prompt of each kind and one seed; the rule of `auto` was not changed.
  Plain decode without drafting is 272 tokens per second (v1.0.0 measured 252; `CHANGELOG.md`).
* **`--ctx N`** (Qwen4: default 65,536, at most 131,072; Ministral 5 Nano: default and cap 131,072): sets the memory of the sequence state (433 MiB at 16,384; 1,422.6 MiB at 65,536; about 2.7 GiB at 131,072 with the f16 cache). Above 65,536 the card is full with both drafters: `--kv q8` (lossy, opt-in) makes room, or the engine drops the DFlash2 drafter; `research/q4ctx/RESULT.md` has what the card holds per context. Decode numbers above were measured at 16,384, reading numbers at 65,536; 131,072 in `research/q4ctx/RESULT.md`.
* **`--slots`**: leave at 1. The card holds one live sequence; more slots thrash (`docs/STATUS.md`, 5).
* **Sampling that keeps drafting on the card** (`docs/USAGE.md`, 4.3): `temperature` 0; or `temperature` above 0 with `top_k` 1 to 32 (1 to 25 with a penalty), any `top_p`, any penalties; or the whole vocabulary without penalties. The server's own defaults (`top_k` 20) are in this group, so a client that sends nothing, a temperature or a seed drafts. A client that sends `top_k: 0` with a penalty, or a `top_k` above the limit, reads all logits back and uses the CPU sampler; `top_p` below 1 with `top_k: 0` and no penalty runs on the card for most tokens and uses the CPU sampler for the rest. Neither drafts (188.7 tokens per second for the CPU path when measured on an earlier tree, against 232 for the card paths then; `docs/USAGE.md`, 4.3).
  `RUE_CPU_SAMPLING=1` forces that path. Drafted and plain text are equal for a fixed seed.
* **Reasoning effort:** `reasoning_effort` `off` renders no reasoning block; the server default is `high`, and reasoning tokens count against `max_tokens`.
* **Prompt cache:** `cache_prompt` (default true) keeps the last conversation and one snapshot; a request that extends it reads only the new tokens, and its text can differ from a cold read of the same prompt (`docs/STATUS.md`, 8). Use `cache_prompt: false` for a repeatable cold read.
* **Reading prompts:** `RUE_PREFILL_CHUNK` (default 4,096) and `RUE_PREFILL_MIN` exist; no other values were measured as a recommendation. The experiment switches in the appendix of `docs/USAGE.md` are not settings: their defaults are the measured best on the tested card, and some of them give wrong output.
* `RUE_ROUND_STATS=1` prints drafting statistics per request on stderr (accepted against verified drafts). A low acceptance with `dflash2` suggests a wrong drafter file.

## 9. Card tuning (optional, only after everything above holds at stock settings)

`docs/CARD-TUNING.md` is the record of what two of the card's own settings added on the tested card on top of the engine (memory clock 1,300 MHz and a core voltage offset of -150 mV: plain decode +4.9 %, code +6.8 %,
thinking text +5.6 %, prompt reading +10.9 %, every answer identical to stock) and the procedure that found them; `tools/card/` holds its scripts. Rules for you:

* Do not start it on your own initiative. It needs root, it changes clock and voltage settings of the user's hardware, and a step too far gives wrong results without any error message, or a hang that needs a power cycle. Ask the user, show them the "Read this first" box of that document, and wait for a clear yes.
* Do it only after sections 2 to 7 pass at stock settings, so that you have your own stock numbers and token hash to compare with. The limits in that document are where one card stopped on one day; yours will stop elsewhere. Follow its procedure and its stop conditions, not its values.
* The checks of sections 5 and 6 are what catches a wrong setting: the token hash of the in-process benchmark and the card tests. A bandwidth test alone did not catch wrong output on the tested card.
* Every table in `README.md` and `docs/BENCHMARKS.md` is at stock settings. Report tuned numbers separately, with the settings they were measured at.

## 10. Where to read more, by question

| question | read |
|---|---|
| What does not work, what is limited, what is not verified? | `docs/STATUS.md` |
| How does the engine work, and how is it verified? | `docs/ARCHITECTURE.md` (sections 4 and 10 first), `docs/MODEL.md`, `docs/FORMATS.md` |
| What was measured about the card and the driver, and what was tried and did not work? | `docs/FINDINGS.md`; `docs/ARCHITECTURE.md`, 4.3 (measured dead ends) |
| How were the speed numbers made, and how do the other engines compare? | `docs/BENCHMARKS.md` |
| Every command, option, endpoint and environment switch? | `docs/USAGE.md` |
| How to change and test the code? | `docs/DEV.md`, `tools/headstudy/README.md` (a bound table for another model file), `tools/oracle/README.md` |
| What was ported from where? | `NOTICE.md` |

**The stand-alone measurement programs** in `spike/` answer questions about a card without the engine. They pick the device by PCI id `0x744c` in their source (`DEVICE_ID` in `spike/bw/src/bw.c`, also settable with `BW_DEVICE_ID=<hex>`, which its README says exists to debug the logic on a CPU device; the check in `spike/gap/gap.c`); on another card you must edit that id, and nothing was measured that way.
All of them put the card under full load for seconds to minutes. Ask the user first, and watch the temperature; the developers' wrapper stopped a run at a hot spot of 112 C.

* `spike/bw` (C17 plus GLSL): how fast the card streams memory through Vulkan, and how close single-column mat-vec kernels get. Build: `cd spike/bw && make` (needs `gcc`, `glslc`, the Vulkan loader), then run from that directory: `./build/bw info`, `./build/bw stream`, `./build/bw mv q8 12288 2048`; usage is at the top of `spike/bw/README.md`. Reference, tested card, 2026-12-12: 791 GB/s streaming ceiling (98.9 % of the 800 GB/s peak), matrices of 9 MB and above at 91 to 97 % of 800 GB/s (`spike/bw/REPORT.md`).
  A token reads about 2.41 GB of weights, so ceiling divided by 2.41 GB is an upper bound for plain decode on any card (328 tokens per second at 791 GB/s); the engine reached 77 % of it (`docs/STATUS.md`, 1). That is arithmetic, not a prediction for your card.
* `spike/gap` (C17 plus GLSL): what one dependent dispatch (a kernel that must wait for the previous one) costs, how the cost splits over submits, realistic tiny kernels, clock behaviour, and a few probes (`gap.c` header and `usage` line). Build: `cd spike/gap && make`; run: `./gap --shaders shaders info`, then a mode (`chain`, `submits`, `real`, `clocks idle`, `sched`, `dgc`; `mixed`, `multicb` and `flagwait` are in the source). It prints JSON lines on stdout, a log on stderr, and most modes write `gap.samples.csv` (card state, from `/sys/class/drm/card0/device`, override with `GAP_DRM`) into the current directory.
  Tested card: a dependent dispatch with a compute barrier cost 0.68 us, flat from 100 to 3,000 dispatches (RADV 26.3.1, 2026-12-12; about 3 % between processes). `spike/gap/job.sh` is the developers' wrapper and needs their lab layout: do not use it.
* `spike/pf2q` (C17 plus GLSL): whether a read-only prefetch stream on the second (async compute) queue can use the memory time a chain of dependent stages leaves idle. Build: `cd spike/pf2q && make`; its `README.md` lists the configurations.
  Tested card: a dead end (`docs/FINDINGS.md`, 6.1): 1.5 to 3 % at best in a schedule an engine could use, slower in most forms. It spins shaders on purpose; keep its waits bounded as shipped and ask the user before running it.
* `spike/bw` also has `bw mall [reps]` and `bw icpin` (does a hot region survive a sweep through the Infinity Cache; do non-temporal or coherent loads keep it) and builds `build/mall_shim.so`, an `LD_PRELOAD` library that adds the kernel's no-allocate flag to large GPU mappings of the one process it is loaded into. Tested card: 64 MiB stay fully cached through any sweep of flagged memory and are evicted without the flag; on the engine's plain token the shim gave -3.4 % to -6.4 % card time per token with an identical token hash (`docs/FINDINGS.md`, 1.7). It is an experiment, not a setting: load it into a process only with the user's agreement, never into the user's server, and do not combine it with the tuned clock and voltage of section 9 before the hash loop of `docs/CARD-TUNING.md` has been run with it. If the kernel rejects the flag the shim says so once and maps without it.
* `spike/xstage` (C17 plus GLSL): a synthetic token of 347 dependent stages as a barrier chain, a barrier-free counter chain and one persistent dispatch (`FINDINGS.md`, 3.2). Build: `cd spike/xstage && make`; its README gives the command line. Every wait is a bounded poll. Tested card: 3,929 us barrier chain, 3,428 us best barrier-free form, 2,832 us with every wait removed.
* `spike/hetero` (C17 plus GLSL; AVX-512 for `hostbw` and `hostdot`): what host cores, the integrated GPU and PCIe can add (`FINDINGS.md`, 6.9). Two probes make the card wait for a host-set event; stop them with SIGINT or SIGTERM only, never SIGKILL or SIGSTOP (rule 7). Ask the user first; `nice -n 19` the host programs.
* `spike/bytes` (Python 3 with NumPy, read-only on the model file) and `spike/window-algebra` (standard library): analysis and arithmetic, no card. `spike/bytes` needs the model file and, for `headsim.py`, the dumps of `tools/headstudy`.

## 11. Rules for you

1. **Verify before you claim.** Run the command, read its output, quote the numbers. Say what you did not run. A passing unit test is not a speed claim and a speed number is not a correctness claim.
2. **Report numbers with their configuration** (card, PCI id, driver, kernel, commit, files, flags, client command, card state). Never mix your numbers with the tested card's in one sentence without saying which is which.
3. **Do not change the user's card or system settings without asking**: clocks, power limits, fan curves, kernel parameters, driver or package installs, `RUE_VRAM_RESERVE_MIB`, anything under `/sys` that you would write. Reading `/sys` is fine. Writing is the user's decision, and not part of this page. Loading `spike/bw/build/mall_shim.so` into a process (`LD_PRELOAD`) is such a change; ask first.
4. **Keep the model files read-only**; do not edit, repack or "fix" them. A file that does not match (section 3) is a finding to report.
5. **Never loosen a test or a limit to make it pass**, and do not patch the engine to hide a difference. If you think a change is right, show the diff and the evidence to the user.
6. **Stop and ask** when: the card is not an RDNA3 desktop card (or not the tested `0x744c`: say so), a required Vulkan feature is missing, memory is short, a bit-identity test fails, a decode hangs, the text is not coherent, or a number is far from the reference.
7. **Stop programs that use the card with SIGINT or SIGTERM** (`kill PID`). A step that is queued when a process is killed with SIGKILL or stopped with SIGSTOP leaves the card waiting until the kernel driver's job timeout (`docs/STATUS.md`, 9).
8. **What not to expect:** plain decode above about 272 tokens per second on a stock card with the released engine (300 was not reached: `docs/STATUS.md`, 1; the 272 already include the Infinity Cache flag, which the engine sets itself since v1.1.0 and which `RUE_IC_SWITCH` turns off during a batched prompt read); the drafting speeds of section 7 on text unlike the benchmark prompts; any result at all on a card, driver or model file that is not named in this repository as tested. A statement that this engine is faster than another is true only for the engines, versions, card, file, client and prompts of `docs/BENCHMARKS.md` section 5; the other engines were not run with the cache flag.
