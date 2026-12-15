# Notices

Radeon Ultra Engine is an independent project, not affiliated with or endorsed by AMD.
Radeon is a trademark of Advanced Micro Devices, Inc. Other product and project names in this repository
(Vulkan, Qwen, Hugging Face, llama.cpp, Citron, AMD-Engine, Strata, OpenAI, Anthropic and others) are used only to
identify the things they name and belong to their owners.

## Licence of this repository

The code, documentation and charts written for this project are under the MIT licence (`LICENSE`).
Three kinds of file are not covered by that licence alone and keep their own terms, listed below: material ported from
llama.cpp / ggml (MIT, its notice is reproduced in full in this file), four files of the Python standard library
(`tools/bench/ctx/`, Python Software Foundation licence) and a polynomial from Arm Optimized Routines.

## Material ported from llama.cpp and ggml

Source: llama.cpp / ggml (https://github.com/ggml-org/llama.cpp), commit b344b48b1fd6c54eaaf976d1743f7f0459e5d196.
Licence: MIT, Copyright (c) 2023-2026 The ggml authors. The licence text is reproduced here because the files below
contain or are derived from substantial parts of that source:

    MIT License

    Copyright (c) 2023-2026 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

What was taken, file by file (each file's header names the source file):

| File | Taken from | How |
|---|---|---|
| `src/quant/tables.cpp`, `src/quant/tables.hpp` | `ggml/src/ggml-common.h` | the lookup tables (iq1s, iq2xxs, iq2xs, iq2s, iq3xxs and iq3s grids, sign and mask tables, IQ4 non-linear values), copied value for value |
| `src/quant/tools/make_tables.py` | `ggml/src/ggml-common.h` | regenerates `tables.cpp` from a llama.cpp checkout |
| `src/kernels/glsl/include/dec_iq_tables.glsl`, `dec_iq_gen_tables.py` | the same tables, through `tables.cpp` | generated copy for the GPU decoders |
| `src/quant/quant.cpp` | `ggml/src/ggml-quants.c` (`dequantize_row_*`) | the CPU decoders, expressions and evaluation order kept the same |
| `src/ref/ggml_math.cpp`, `src/ref/ggml_math.hpp` | `ggml/src/ggml-cpu/` `quants.c`, `vec.h`, `vec.cpp`, `ops.cpp`, `arch/x86/quants.c`, and `ggml/src/ggml-quants.c` | activation quantisers, integer dot products, `ggml_v_expf` (see Arm below), softmax and RMS norm, ported with the same operation order |
| `src/ref/ref.cpp` | `src/models/qwen4exp.cpp` | the structure of the CPU reference forward pass follows that graph node by node |
| `src/draft/dflash2*.cpp`, `src/draft/dflash2*.hpp` | `src/models/dflash.cpp`, `dflash2.cpp`, `common/speculative.cpp` (`draft_dflash2`) | the DFlash2 reference computes what that source computes; the algorithm is read from it, the code is ours |
| `src/tok/tokenizer.cpp`, `tokenizer.hpp` | `src/llama-vocab.cpp` | byte-level BPE algorithm and pre-tokenizer; the data structures are ours |
| `src/tok/unicode.cpp`, `unicode.hpp`, `unicode_tables.inc`, `tools/gen_unicode_tables.py` | `src/unicode.cpp`, `src/unicode-data.cpp` | Unicode helpers and the character-class table (Unicode 15.1), ported or generated |
| `src/tok/chat.cpp` | `common/jinja/value.cpp` (`float_repr`) | ported; the prompt rendering mirrors what llama.cpp's server does with the model's chat template |
| `src/tok/chat_parse.cpp` | `common/json-schema.cpp` (`may_be_string`), `common/chat-auto-parser-generator.cpp` | typing of tool-call parameter values; the rest of the scanner is ours |

Data produced by running llama.cpp or ggml (nothing of their source in it):

* `src/quant/testdata/*.bin`: pseudo-random blocks and the floats ggml's decoder produces for them.
* `src/tok/testdata/chat_golden.jsonl`, `parse_golden.jsonl`: requests written for this project, with the prompts, token ids and
  parsed answers that llama.cpp produced for them with the model's chat template.
* `tools/oracle/`, `src/tok/tools/oracle_batch/`, `src/ref/tools/oracle_mtp.cpp`: programs that are compiled against a llama.cpp
  checkout the user provides (`RUE_LLAMACPP`); llama.cpp is not part of this repository.

## Arm Optimized Routines

`v_expf` in `src/ref/ggml_math.cpp` is one lane of ggml's AVX-512 `ggml_v_expf`, which ggml marks as adapted from Arm Limited's
optimized routines (https://github.com/ARM-software/optimized-routines). The polynomial and its constants are Arm's.
Copyright (c) 1999-2022, Arm Limited; that repository is offered under "MIT OR Apache-2.0 WITH LLVM-exception" (its LICENSE file, read 2026-12-14); the MIT terms apply here (the permission terms are the same as in the ggml text reproduced above; the copyright line is Arm's).

## Python standard library files

`tools/bench/ctx/shlex.py`, `textwrap.py`, `argparse.py` and `statistics.py` are unmodified copies (byte-identical to the files of CPython 3.12.16)
that serve as the prompt material of the benchmark client. They are under the Python Software Foundation licence, not the MIT licence of this repository;
the licence agreement is `tools/bench/ctx/LICENSE.txt`. "Copyright (c) 2001 Python Software Foundation; All Rights Reserved" is retained by that agreement;
the files carry their authors' own notices. No change was made to the files, so no summary of changes applies.

## Design ideas (no code copied)

The following projects were read and measured; their ideas are credited, their code is not in this repository. Each is MIT-licensed.

| Project | What we learned |
|---|---|
| Citron (Kazuho Oku) | whole-token recorded command buffers, GPU-side expert selection, packed lookup-plane layouts; the K-quant dot-product mapping in `dec_k.glsl` and `mv_k.comp` (ideas of `compact_dot` / `tile_matvec`) |
| AMD-Engine (Maggus407) and the 7900-xtx patch set (jarojarojaro-jaro) | buffer-device-address kernels, multi-column verification windows, lazy recurrent-state commit; the replay concept of `gdn_delta.comp` (`gdn_delta_win`); the structure of the MTP shortlist head (a static list plus a ring of recent tokens); the list itself is ours |
| Strata (Niko1221 and the Strata contributors) | per-stage decode profiling, drafting on Radeon |
| tinygrad | RDNA3 kernels for low-bit GGUF types |

## Published work

* Philox4x32-10: J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw, "Parallel random numbers: as easy as 1, 2, 3", SC11. The multipliers and the round count are the published
  ones; the three known-answer vectors in `src/kernels/head_gumbel_test.cpp` are from the Random123 distribution (BSD-3-Clause, D. E. Shaw Research); the implementation is ours.
* The Gumbel-max trick for sampling from a softmax; the keying of the noise on (seed, position, token id) is our design.
* The online suffix automaton (Blumer et al.) for the copy drafter.
* Speculative decoding in general; the model's own draft block (MTP); DFlash, "DFlash: Block Diffusion for Flash Speculative Decoding" (Chen, Liang, Liu, arXiv 2602.06036; code at
  github.com/z-lab/dflash, not used); DFlash 2 ("DFlash 2: Keep Drafting Parallel", Inco AI, August 2026); the DFlash2 drafter of RadixArk. The engine's DFlash2 code was checked against
  llama.cpp's implementation of it.
* GSQ (Gumbel-Softmax Quantization, arXiv 2604.18556) and RCO (Riemannian Constrained Optimization, arXiv 2605.00649), the quantisation methods behind the GSQ-RCO files, by ISTA-DASLab (the arXiv ids and the Apache-2.0 licence of the ISTA-DASLab model card were read on 2026-12-14).
* Hugging Face transformers `modeling_qwen4_moe.py` (Apache-2.0, `main` as of 2026-12-12): read as a reference for the model's mathematics (`docs/MODEL.md` cites it by line). No code was copied.

## Models (not part of this repository)

The engine runs model files that its users download themselves. No weights, tokenizer files or chat templates are in this repository. As their model cards state (read 2026-12-12), all of them are
published under Apache-2.0; read the cards again before you rely on that.

| Model | Source | What we use it for |
|---|---|---|
| Qwen4-35B-A3B | `Qwen/Qwen4-35B-A3B` (Qwen team) | the model the engine implements |
| Qwen4-35B-A3B in the GSQ-RCO quantisation, with a draft block (MTP) | `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | the quantisation family of the tested file |
| the tested file: an uncensored (abliterated) derivative of the above, IQ3_S weights shard plus a Q8_0 n-gram table | `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF` (its card names `OpenUncensored/Qwen4-35B-A3B-Uncensored` and the ISTA-DASLab quantisation as its base) | tests, benchmarks, and the head bound table (`src/engine/head_kappa.hpp`, numbers measured on this file, not weights) |
| DFlash2 block drafter | `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0), used as a Q8_0 GGUF made with llama.cpp's `llama-quantize` from a BF16 GGUF conversion of it | the DFlash2 drafter (`--draft dflash2`, optional) |

Nothing from the BF16 conversion repository (`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`) is redistributed here; its model card states Apache-2.0 (read 2026-12-14).
The Apache-2.0 notice travels with the model files, not with this repository.

## Other engines named in this repository

Citron, AMD-Engine (with the community patch set named in `docs/BENCHMARKS.md`), llama.cpp and Strata are named to identify what was measured. Their code is not included. Every number given for them
was measured by us with the client in `tools/bench`; their own published numbers are not quoted. Versions, patches and settings are in `docs/BENCHMARKS.md`.
