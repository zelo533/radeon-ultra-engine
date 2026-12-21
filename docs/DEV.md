# Developer guide

For anyone who wants to change the code. What the engine does and how it is built: `ARCHITECTURE.md`. How to run it: `USAGE.md`.
What is measured: `BENCHMARKS.md`. What is not done: `STATUS.md`. The files `DESIGN*.md`, `MODEL.md`, `FORMATS.md` and `TAPS.md` were
written before the code; they say so at the top.

## What this is

Radeon Ultra Engine (`rue`): an inference engine for one model family, written from scratch against Vulkan (Mesa RADV), tuned on one card
(Radeon RX 7900 XT 20 GB, Navi 31, PCI id `0x744c`) with one model file (Qwen4-35B-A3B, GGUF architecture `qwen4exp`, a GSQ-RCO IQ3_S build in two
files: the weights and a 21.8 GB n-gram table; thirteen tensor types). `MODEL-FILES.md` names the files and `README.md` has the measured results.

## Principles

1. **Correct first, then fast.** Every kernel has a CPU reference and a parity test on real weights. Every speed number is reported together with how
   the output was checked. A fast wrong kernel is worth nothing.
2. **Measure, don't assume.** A claim in a report or a commit message is something you ran. Say what you ran, on what, and what you did not check.
   A failed experiment is a result: the dead ends are listed in `ARCHITECTURE.md`.
3. **Own code.** We learn from other engines (llama.cpp, Citron, AMD-Engine, Strata, tinygrad: all MIT) but write our own. If you port a table or an
   algorithm, put the source and its licence in a comment at the top of the file and add a line to `NOTICE.md`. Do not copy from GPL or AGPL projects.
4. **Small dependencies.** C++20, the Vulkan loader, `glslc` at build time. Nothing else without a reason.
5. **Do not reformat or "clean up" files you do not own** in a change that does something else.

## Layout

```
CMakeLists.txt        top level; each src/<component> is also buildable alone
src/common/           logging, mmap, timing, small utilities
src/json/             small JSON parser and writer (server, chat format)
src/gguf/             GGUF reader (metadata + tensor table, mmap)
src/quant/            CPU decoders for every tensor type in the file, lookup tables, load-time repackers
src/tok/              tokenizer and chat format
src/ref/              CPU reference forward pass (the model spec in code)
src/draft/            drafters and the drafting policy, CPU side (DFlash2 reference, copy drafter, statistics)
src/vk/               Vulkan core: device, arenas, pipelines, recording, profiling
src/kernels/          GLSL compute kernels + their host-side registrations, CPU references, parity and bench tests (rue-kbench)
src/engine/           model load, decode plan, prompt reading, drafting and verification, the Engine / Session implementation; api.cpp picks the engine by the model file's architecture
src/nc/               the second model family, Mistral 5 Nano (GGUF architecture `nemochonk`): a stub whose factories throw "not implemented yet"
src/server/           HTTP API (OpenAI and Anthropic style)
src/cli/              the `rue` program
tools/                remote build tool (box), oracle tools, benchmark client and scripts, head study, replay tools
docs/                 this file and the other documents
spike/                stand-alone measurement programs: bandwidth and cache probes (`bw`), dispatch cost (`gap`), a second-queue prefetcher (`pf2q`), a synthetic token of 347 stages (`xstage`), host cores and PCIe (`hetero`), analysis of the stored bytes (`bytes`), round arithmetic (`window-algebra`)
```

## Build and test

- CMake 3.25+, Ninja, a C++20 compiler (GCC 16 was used), `-O2 -Wall -Wextra`. Shaders: GLSL 4.60 compiled by `glslc` (`--target-env=vulkan1.3`) and
  embedded into the binary at build time. See `README.md` for the build commands.
- Tests are plain executables that exit non-zero on failure, registered with CTest and labelled: `unit` (no model file, no card), `model`
  (needs `RUE_MODEL` / `RUE_NGRAM`, CPU only), `gpu` (needs the card). `ctest -L unit` takes a few minutes.
- Model files come from `RUE_MODEL` and `RUE_NGRAM`; never hard-code a machine path. A built llama.cpp tree (CPU + Vulkan) at `RUE_LLAMACPP`, passed as
  `-DRUE_ORACLE_LLAMACPP=...`, enables the tests that compare our code with ggml; `tools/oracle/README.md` says how the fixtures are made.
- A component can be configured alone: `-DRUE_COMPONENTS=common,gguf,quant` (comma separated). A component is picked up automatically when
  `src/<name>/CMakeLists.txt` exists and defines the target `rue_<name>`.
- Anything that reads memory it did not write (tile padding, the cells behind a chunk, scratch buffers) is checked by the poison tests: `rue-pfpoison` /
  `ctest -R gpu_pfpoison` read the same text with the workspace and the unwritten cells filled with zero, finite patterns, NaN, random data and the previous
  read's leftovers; the sequence state must be bit-identical. A matrix-core product over such memory is not neutral even when its weights are exactly 0
  (by the experiments a negative-zero product term changes the sum; `STATUS.md`, 8), so such operands are loaded as zero.
  Decode steps, windows and heads have their own switches: `RUE_PLAN_POISON=0xPAT` fills the whole workspace of every plan at the start of its first command buffer (not in executors
  that profile), `RUE_STEP_POISON=0xPAT` the step buffer slot before the host writes a step, `RUE_CELL_POISON=0xPAT` every K / V cell, every pooled key and the raw index-key ring at each
  state reset. `ctest -R 'gpu_.*_poison'` runs the window and head checks under a NaN poison (they compare two paths inside one poisoned process) and, as `gpu_decode_stream_*_poison`,
  compares the token stream of a poisoned run with a clean run of the same command (greedy, sampled over the whole vocabulary, top-k), requiring that the pattern is still found afterwards in the
  workspace of the last step's plan, in the step slots and in the last cell of the first layer. `rue-pfpoison --lifetime` overwrites after every stage the workspace bytes that no buffer of the running chunk plan still needs.
  The `gpu_pfpoison_control_*` tests run a deliberately wrong setting (a buffer overwritten before its reader; `RUE_PF_ATTN2_ABL=256`, the sparse V fetch without its guard) and pass only
  when the tool reports a difference. `rue-pfpoison` treats a run that compares nothing as an error (an unknown suite, a case longer than `--n`, fewer than two different patterns). A malformed value of a switch is an error at start. When off, the plan switch costs one flag test per recorded command buffer, the step switch one
  branch on a member per step write and the cell switch one lookup at the first state reset. With them off, decode (249.2 tokens per second in the in-process benchmark, 248.8 to 249.4 before) and reading speed stayed inside the 2 to 3 % this card moves by
  between jobs; the cost was not checked in the generated code.

## The remote build tool (`tools/box`)

The developers built and tested on a separate machine with the card, reached over ssh ("the box"). `tools/box` copies the tree there, builds it in a
build environment (a container with the toolchain and the card passed through), and runs commands in it. It is a convenience, not a requirement:
on a machine that has the card, a plain `cmake` build is enough.

```
tools/box sync KEY                 # copy the tree to your own area <lab>/dev/KEY on the box (--clean removes the old copy first)
tools/box build KEY [TARGET...]    # cmake + ninja inside the build environment
tools/box run KEY -- 'COMMAND'     # CPU-only command in the build environment (ctest -L unit, a tool, ...)
tools/box gpu KEY -n NAME -- 'COMMAND'   # anything that touches the card: queued if a queue is configured, card state sampled
tools/box wait KEY ID              # re-attach when your own call was cut off before the job finished
```

The settings (how to reach the box, the lab directory, the model files) are in `tools/box.conf`, which is not in git; `tools/box.conf.example` lists
every setting. Inside `run` and `gpu` commands the variables `RUE_LAB`, `RUE_DEV` (`<lab>/dev/KEY`), `RUE_SRC`, `RUE_BUILD`, `RUE_MODEL`, `RUE_NGRAM`,
`RUE_LLAMACPP`, `RUE_DRAFTER_DIR` and `RUE_ORACLE` are set. The output of a job is `<lab>/dev/KEY/runs/ID.log`.

`run` and `gpu` block until the job ends; if your shell call has a time limit, re-attach with `tools/box wait`. The job keeps running on the box. Rules
for a machine that several people use: configure only what you need (`BOX_CMAKE_ARGS='-DRUE_COMPONENTS=common,gguf,quant' tools/box build KEY`, single-quote
the value so `$RUE_*` expands on the box); keep GPU jobs short and safe to re-run, with bounded loops in every shader (a hung shader resets the driver);
never write outside your own `dev/KEY`; the model files are read-only; inside the container the home directory is not the host's, so use the `RUE_*`
variables, not `~`. the reference machine has 60 GB of RAM and the two model files are 39 GB: map them, do not read them into anonymous memory.

## Reporting a change

State what works (with the test that proves it and its numbers), what does not, what you did not verify, and every file you changed.

## Known compiler warnings

The build prints two known warnings in test programs, `src/engine/gpu_qa.cpp:211` (a deprecated increment of a volatile) and `src/engine/roundtest.cpp:467` (a possibly dangling reference); they are in test programs and do not touch the engine.
