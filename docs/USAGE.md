# Usage

Every command and option that works today. `README.md` has the build and a first run; `BENCHMARKS.md` how the speed numbers were made;
`STATUS.md` what does not work. The program is `rue` (built as `build/src/cli/rue`); the other executables are listed in section 8.

All numbers in this file that describe behaviour (defaults, limits) are read from the source. Where a command was run to check it, the section says so.

## 1. Programs

```
rue serve    --backend ref|gpu [options]     HTTP server, OpenAI-style and Anthropic-style API
rue generate --backend ref|gpu (--prompt TEXT | --prompt-file F | --tokens-file F | --chat-json F) [options]
rue info     [MODEL] [NGRAM] [--mtp] [--no-codecs]      tensors by role, bytes, the planned device arenas (no card needed)
rue load     [MODEL] [NGRAM] [--threads N] [--verify none|sample|all] [--cold] [--mtp] [--no-codecs] [--prefault] [--no-populate] [--state KV_CELLS]
                                             load the model onto the card; report time, rate, memory, checks
rue version  (also --version, -V)            the version and the non-affiliation notice
rue help     (also --help)
```

`MODEL` and `NGRAM` default to `$RUE_MODEL` and `$RUE_NGRAM`. Bad options, missing files and unknown backends print `rue: ...` and exit with code 2 before any
model is loaded; a runtime failure exits with 1. `--backend ref` is the CPU reference (5 to 11 tokens per second; it is the specification in code and the
test oracle, not a way to run the model); `--backend gpu` is the engine.

## 2. Engine options (`rue serve` and `rue generate`)

| option | meaning |
|---|---|
| `--backend ref\|gpu` | required |
| `--model FILE` | weights GGUF (default `$RUE_MODEL`) |
| `--ngram FILE` | n-gram table GGUF (default `$RUE_NGRAM`) |
| `--ctx N` | context window in tokens, default 65,536. **The GPU engine accepts at most 65,536**; above that it stops with an error (the indexer plan handles 16,384 blocks of 4 cells). The context also sets the size of the sequence state on the card: 433 MiB at 16,384, 1,422.6 MiB at 65,536 |
| `--draft none\|mtp\|dflash2\|copy\|auto` | drafting, default `none`. `mtp`: the model's own draft block. `dflash2`: the DFlash2 drafter (needs the drafter file). `copy`: repeat text from the prompt and the answer. `auto`: MTP inside the reasoning block and when the request samples, DFlash2 in the greedy answer if its file is present, copy when a long match exists. Drafting never changes the output (`README.md`) |
| `--drafter FILE` | the DFlash2 drafter GGUF (Q8_0). Default `$RUE_DRAFTER`, else `$RUE_DRAFTER_DIR/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`. `auto` works without it (MTP and copy only); `dflash2` stops with an error |
| `--threads N` | host threads (GPU: the loader; ref: default `$RUE_REF_THREADS` or 16) |
| `--ref-mode ggml\|float` | arithmetic of the CPU reference: `ggml` reproduces llama.cpp's CPU arithmetic (default) |

Drafting needs the window verifier (default) and a request that is greedy or samples over the whole vocabulary (section 4.3); other requests run the plain loop.

## 3. `rue serve`

```
rue serve --backend gpu [--host 127.0.0.1] [--port 8080] [--slots 1] [--key-file F] [--default-effort high]
          [--served-model-name S] [--allow-special-in-messages] [--quiet] [engine options]
```

| option | meaning |
|---|---|
| `--host ADDR`, `--port N` | listen address (default 127.0.0.1:8080); `--port 0` picks a free port. The line `rue serve listening on http://HOST:PORT` is printed on stdout when the server accepts connections |
| `--slots N` | requests served at once, one session each, 1 to 64 (default 1). **The card holds one live sequence**: a second session takes the device over and the first re-reads its prompt when used again, so slots above 1 queue or thrash; they exist for engines that can hold several sequences |
| `--key-file FILE` | require `Authorization: Bearer KEY` (or `x-api-key: KEY` on `/v1/messages`); KEY is the first line of the file. `/health` stays open |
| `--default-effort E` | `off`, `low`, `medium`, `high`, `xhigh` when a request does not say (default `high`) |
| `--served-model-name S` | model id shown to clients (default: the model file's name) |
| `--allow-special-in-messages` | tokenise control-token spellings (`<\|im_start\|>` and friends) in message text as the real tokens; off by default so a client cannot inject them |
| `--quiet` | no per-request log lines |

SIGINT or SIGTERM stops the server (running requests are cancelled); a second signal exits at once.

### 3.1 Endpoints

| route | |
|---|---|
| `GET /health`, `GET /v1/health` | liveness |
| `GET /v1/models`, `GET /models` | the one model, with its context length |
| `POST /v1/chat/completions`, `POST /chat/completions` | OpenAI chat completions, streaming (`stream: true`, `stream_options.include_usage`) and not |
| `POST /v1/messages` | Anthropic Messages, streaming and not |
| `POST /v1/messages/count_tokens` | prompt tokens of an Anthropic-style request, CPU only |

Request fields read: `messages` (system, user, assistant with reasoning and tool calls, tool results), `tools`, `tool_choice`, `max_tokens` or
`max_completion_tokens`, `stop` (`stop_sequences`), `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, `seed`, `stream`,
`cache_prompt`, and the effort as `reasoning_effort`, `reasoning.effort`, `chat_template_kwargs.reasoning_effort` or `enable_thinking`; on `/v1/messages`
also `thinking: {type, budget_tokens}` (`disabled` turns reasoning off; a request without `thinking` or an effort gets the server default, `high`, so a small `max_tokens` can be used up by reasoning before any answer text appears) and `output_config.effort`. Images and other non-text parts are rejected with 400. Errors are JSON in the shape of the API that was called.
Limits: body 64 MiB, 64 open connections.

Behaviour worth knowing (details in `src/cli/README.md`):

* **Effort.** `off` renders no reasoning block at all; `medium` (also a `budget_tokens` between 2,049 and 8,192) is rendered as `high`; the reasoning budget
  is not enforced. Reasoning tokens count against `max_tokens`.
* **Tools.** `tool_choice` `none` leaves `<tool_call>` as plain text; `auto`, `required` and a named tool do not constrain decoding: the model decides.
* **Prompt cache.** With `cache_prompt` (default true) the session keeps its tokens and a request that extends the previous prompt or the previous answer
  reads only the new tokens (`cached_tokens` in the usage). The card keeps one live sequence plus a snapshot taken at the end of the last prompt, so only the
  last conversation is reused; a request with another prefix resets and reads everything. The cached rows stay as they were computed (the answer by decode steps or verification
  windows, the earlier prompt in chunks that ended elsewhere), so a request that continues a cached conversation can give different text from the same prompt read in full. A full read (`cache_prompt: false`,
  or a prompt with another prefix) left the same state in every case tested, whatever the card's memory held before; in the cases tested a greedy request gave the same text each time (`STATUS.md`, 8).
* **Stop strings** apply to the answer text, across token boundaries, and are not emitted. A client that disconnects cancels its request within one token.
* **Prompt too long** for the context is a 400.

### 3.2 Try it (these commands were run)

```
export RUE_MODEL=/path/to/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf RUE_NGRAM=/path/to/Qwen4-35B-A3B-ngram-Q8_0.gguf
build/src/cli/rue serve --backend gpu --ctx 16384 --draft auto --port 8080 &
curl -s localhost:8080/health
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"max_tokens":200,"reasoning_effort":"off"}'
curl -s localhost:8080/v1/messages -H 'content-type: application/json' \
  -d '{"max_tokens":200,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}]}'
```

## 4. Sampling

### 4.1 Defaults (when the client sends nothing; `src/engine/chat_backend.hpp` is the only place)

| | temperature | top_p | top_k | presence_penalty | frequency / repetition |
|---|---|---|---|---|---|
| thinking (effort low, medium, high, xhigh) | 1.0 | 0.95 | 20 | 0 | 0 / 1 |
| not thinking (effort off) | 0.7 | 0.8 | 20 | 1.5 | 0 / 1 |

Source: the model card. Each field is resolved on its own: a client that sends only `temperature` keeps the other defaults of its mode. `temperature <= 0`
means greedy (argmax of the logits, ties to the lowest id) and then nothing else matters. The seed is the client's, else random. Penalties count the tokens
generated in this request, not the prompt. Raw and token modes of `rue generate` are greedy unless `--temp` is given.

### 4.2 The rule

Penalties first (repetition, then frequency and presence), then top-k (keep the k largest, ties to the lower id), then top-p (shortest prefix of the sorted
probabilities that reaches p), then a softmax at the temperature in double precision and one draw from a splitmix64 generator seeded with the seed. Same seed
and same logits give the same token. On the card the draw is the keyed Gumbel-max noise described in `ARCHITECTURE.md` section 7, which follows the same
distribution and depends only on seed, position and token id.

### 4.3 What runs on the card and what does not

| request | where | drafts |
|---|---|---|
| `temperature` 0 (any other field is ignored), or `top_k` 1 without penalties | card | yes |
| `temperature` > 0, no penalties, `top_k` 0 (or the whole vocabulary), `top_p` 1 | card | yes |
| `temperature` > 0, `top_k` 1 to 32 (1 to 25 when a penalty is set), any `top_p`, any presence, frequency or repetition penalty | card (the K-list head) | yes |
| `temperature` > 0, no penalties, `top_p` < 1 and no `top_k` | card for most tokens; the others read the logits back and use the CPU sampler | no |
| `temperature` > 0 with a penalty and no `top_k`, or `top_k` above 32 (above 25 with a penalty), or `repetition_penalty` <= 0 | all 248,320 logits read back (1 MB), CPU sampler | no |

**The server's own defaults are in the third row**: both sets of defaults have `top_k` 20 (the non-thinking ones with a presence penalty of 1.5 and `top_p` 0.8, the thinking ones with `top_p` 0.95), so a client that sends nothing,
or only a temperature or a seed, runs on the card and drafts. Only a client that sends `top_k: 0` (or above 32) together with a penalty or a `top_p` below 1 reaches the last two rows. Measured: plain 246 tokens per second, with drafting
310 to 316 on the thinking request and 462 to 512 on the code request (`BENCHMARKS.md` 3.2). The text with drafting is the text without it for the same seed.
On the card the draw is the keyed Gumbel draw (section 4.2): the same distribution as the CPU sampler's, but not the same token for the same seed (another generator and, for the nucleus, the card's float arithmetic).
`RUE_CPU_SAMPLING=1` forces the CPU sampler for everything.

## 5. `rue generate`

One request without a server: the text is printed as it is produced, one statistics line goes to stderr.

```
rue generate --backend gpu --prompt "Write a haiku about caches." --effort off -n 120 --draft auto
```

| option | meaning |
|---|---|
| `--prompt TEXT`, `--prompt-file F` | one user message through the chat template; `--system S` adds a system message; `--effort off\|low\|medium\|high\|xhigh` (default `high`) |
| `--raw` | with `--prompt`: no template; the text is tokenised as it is (control-token spellings recognised) and continued |
| `--tokens-file F` | prompt token ids as they are (whitespace or comma separated, a JSON array, or `{"ids":[...]}`) |
| `--chat-json F` | an OpenAI request body (`messages`, `tools`, `reasoning_effort`, `max_tokens`, sampling fields, `stop`); the options below override its fields |
| `-n N` | at most N generated tokens, reasoning included (default 256; `-1` = until the model stops or the context is full) |
| `--temp T`, `--top-p P`, `--top-k K`, `--presence-penalty X`, `--frequency-penalty X`, `--repeat-penalty X`, `--seed N` | sampling (section 4); chat modes use the defaults of their effort, raw and token modes are greedy unless `--temp` is given |
| `--stop A,B` | stop strings (chat modes) |
| `--hide-reasoning` | do not print the reasoning block (otherwise it is printed between `<think>` and `</think>`); tool calls print as `[tool call] NAME {json}` |
| `--no-cache` | no prefix reuse (no effect on a single request) |
| `--progress` | prompt reading progress on stderr |
| `--stats-json FILE` | the statistics as JSON (`prompt_tokens cached_tokens prompt_ms prompt_tokens_per_second generated_tokens reasoning_tokens generation_ms generated_tokens_per_second draft_tokens draft_accepted finish_reason engine`) |
| `--ids-out FILE` | `{"engine","prompt_ids","generated_ids"}`: the ids the engine was given and delivered; how two engines are compared |

The statistics line is `rue: prompt P tokens (C cached) in S s = X tok/s | generated G tokens in S s = Y tok/s | finish: R`. SIGINT stops cleanly (statistics are
printed, exit code 130). Plus the engine options of section 2.

## 6. `rue info` and `rue load`

`rue info` reads the weights file and prints the tensor inventory by role and type, the bytes and the device arenas the loader would plan, and how many
tensors would be repacked into the lane-tile layout. It prints the version and the non-affiliation notice first. `rue load` loads the model onto the card and
reports the time (plan, allocation, upload, verification), the upload rate, host memory peaks, device memory, and with `--verify` reads tensors back and
compares them with the file (`sample` checks a sample of the tensors, `all` every tensor; `--cold` drops the page cache first, `--prefault` touches the n-gram table).

## 7. Environment switches a user may touch

| variable | effect |
|---|---|
| `RUE_MODEL`, `RUE_NGRAM` | default model and n-gram files |
| `RUE_DRAFTER`, `RUE_DRAFTER_DIR` | DFlash2 drafter file, or a directory containing `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` |
| `RUE_DEVICE` | Vulkan device: an index, `0x<pci id>` or a name substring. Without it the engine picks the device with PCI id `0x744c` (RX 7900 XT) and stops with a list of devices if there is none. **No other card was tested** |
| `RUE_LOG` | `error`, `warn`, `info` (default), `debug` |
| `RUE_PREFILL=off` | read prompts with decode steps instead of the batched path (about 245 tokens per second) |
| `RUE_PREFILL_CHUNK`, `RUE_PREFILL_MIN` | tokens per chunk of the batched read (4,096) and the shortest read that uses it (16) |
| `RUE_HEAD=full` | exact full output head instead of the two-stage head (about 7 % slower, same tokens); the engine does this by itself, with one warning, when the model file is not the one the head's bound table was made for (`tools/headstudy/README.md`) |
| `RUE_ROUTER=f32` | read the routers from the F32 tensors instead of their exact BF16 copies (another valid text after about 100 tokens) |
| `RUE_LOOKAHEAD=0`, `RUE_MARKS=0`, `RUE_GATE=sem` | switch off look-ahead; one submit per group instead of event marks; use the legal timeline-semaphore gate instead of the host-set event (about 2 tokens per second slower). Use the last one if a driver update makes decode hang or stall |
| `RUE_CPU_SAMPLING=1` | sample on the CPU for every request (no card sampler, no drafting) |
| `RUE_DRAFT_NOISE=0` | no keyed noise on MTP candidates (default on; only acts at temperature > 0) |
| `RUE_DRAFT_RULE` | which model drafter proposes: `mtp`, `dflash2`, `alternate`, `adaptive` (default: by `--draft` mode and regime) |
| `RUE_VERIFIER=seq` | the sequential reference verifier instead of the window: drafting then gives no speed-up (a test of exactness) |
| `RUE_ROUND_STATS=1`, `RUE_ROUND_TRACE=FILE` | drafting statistics per request on stderr; one line per model offer for `tools/replay` |
| `RUE_VK_VALIDATION=1` | Vulkan validation layer (reports the two known event-gate messages of section 4.2 in `ARCHITECTURE.md`) |
| `RUE_NO_DIRECT_MAP=1` | do not write weights through the BAR; use a staging buffer |
| `RUE_PIPELINE_CACHE=FILE` | Vulkan pipeline cache file, read at start |
| `RUE_VRAM_RESERVE_MIB` | device memory the engine keeps free when it checks that a load fits (default 512) |

## 8. Other executables

| program | job |
|---|---|
| `rue-gpuparity`, `rue-gpuqa`, `rue-prefillparity`, `rue-mtpparity`, `rue-dflash2-gpu`, `rue-wintest`, `rue-roundtest`, `rue-mtpcatch` | tests and measurements of the decode engine, prompt reading, the two drafters, the verification window and the round loop on the card (CTest label `gpu`); `rue-gpuparity --mode bench --tokens 700 --kv 16384` is the in-process decode benchmark, `--mode ktop` checks the K-list head against its CPU twin; `rue-mtpcatch` compares the draft block's cache after a batched read with the 8-row path and times reads with drafters attached |
| `rue-pfpoison` | reads the same text with the workspace and the not yet written cells filled with other data and compares the sequence state bit for bit (`DEV.md`; CTest `gpu_pfpoison_*`) |
| `rue-kbench` | kernel harness: `parity` and `bench` of every registered kernel |
| `rue-headtable` | fingerprint of a model file's output matrix, and the source of the head's bound table (`tools/headstudy/README.md`) |
| `rue-ref`, `rue-ref-a32check` | CPU reference: run the whole model on tokens, dump taps and logits |
| `rue-tok`, `rue-gguf`, `rue-vkinfo` | tokenizer and chat format, GGUF inspector, Vulkan device and feature report |
| `rue-dflash2-capture`, `-accept`, `-cost`, `-noise`, `rue-mtp-trace`, `rue-policy-gen`, `rue-policy-replay`, `rue-suffix-measure` | CPU-side drafting studies and the policy replay (`src/draft/README-*.md`) |
| `rue-s0`, `rue-plumb`, `rue-thost`, `rue-server-dummy` | experiments of the host side of a token, and the server with a scripted backend |
| `tools/bench/rue_speed.py`, `tools/rue-prefill-speed.sh` | the benchmark client (`BENCHMARKS.md`) |

## Appendix: experiment switches

These change the shape of a plan or a kernel and exist for measurements. The defaults are the measured best; none of them is needed to use the engine,
and most can produce wrong output or a slower engine (a few are marked). The table is generated from the sources by `tools/env_table.py`
(descriptions in `tools/env_descriptions.tsv`; `tools/env_table.py --check` lists any name that the sources use and the descriptions do not cover).

<!-- env-table:begin -->
| name | where | what |
|---|---|---|
| `RUE_ANATOMY` | `src/engine/anatomy.cpp` | measurement: PREFIX of the tables of the anatomy of a drafting round (one rounds table per request; tools/anatomy) (tests and tools only) |
| `RUE_ANATOMY_SHADOW` | `src/engine/anatomy.cpp` | measurement with RUE_ANATOMY: also run the DFlash2 forecast at every anchor of the text and write the anchors table (not for timing) (tests and tools only) |
| `RUE_ANATOMY_SIM` | `tools/anatomy/levers.py` | used by tools/anatomy/levers.py: the path of the rue-anatomy-sim program (tests and tools only) |
| `RUE_ATTN_CG` | `src/engine/decode_plan.cpp` | attn_part, dense plan: columns per workgroup (0 = automatic) |
| `RUE_ATTN_HPW` | `src/engine/decode_plan.cpp` | attn_part: heads per workgroup (2 dense, 4 dense at W >= 5, 8 sparse) |
| `RUE_ATTN_RSC` | `src/engine/decode_plan.cpp` | attn_part: reduce-scatter of the scores (default 1) |
| `RUE_BENCH_CTX` | `tools/bench/rue_speed.py` | benchmark client: directory with the four prompt source files (default: tools/bench/ctx; also --ctx-dir) (tests and tools only) |
| `RUE_CALIB_TS` | `src/vk/context.cpp` | measurement: 1 ties the card's timestamp clock to the host clock (VK_EXT_calibrated_timestamps) so that card and host times of a round are on one time line (tests and tools only) |
| `RUE_CELL_POISON` | `src/engine/gpu_parity.cpp`, `src/engine/plan.cpp`, `src/engine/state.cpp` | test mode: 0xPATTERN fills every K / V cell, pooled key and the raw index-key ring of a sequence with the pattern at each reset (cells must be written before they are read; a bad value is an error at start) (tests and tools only) |
| `RUE_D2CAP_DIR` | `src/engine/dflash2_gpu_main.cpp` | rue-dflash2-gpu: directory of the capture files (tests and tools only) |
| `RUE_D2_ATTN` | `src/engine/dflash2_plan.cpp` | f32: the DFlash2 block attention runs in f32 (dfl_attn) instead of on the matrix cores (dfl_attn_mm) |
| `RUE_D2_BATCH` | `src/engine/dflash2_drafter.cpp` | off: the DFlash2 window of a prompt read is injected by 8-row passes after a copy of the taps, not by the batched plan |
| `RUE_D2_BATCH_ROWS` | `src/engine/dflash2_drafter.cpp` | rows per plan of the batched DFlash2 inject (default 256) |
| `RUE_D2_CPROJ` | `src/engine/dflash2_plan.cpp` | 0: the DFlash2 forecast projects the conv coefficients and runs the convolution in two stages (mv_k + dfl_rowop) instead of the fused dfl_cproj stage |
| `RUE_D2_CUT` | `src/engine/gpu_engine.cpp` | DFlash2 offers end before a proposal whose confidence is below this (default 0 = the policy decides) |
| `RUE_D2_FCCFG` | `src/engine/dflash2_plan.cpp` | tile configuration of the fc product of the batched DFlash2 inject (default 310) |
| `RUE_D2_KVCFG` | `src/engine/dflash2_plan.cpp` | tile configuration of the K and V products of the batched DFlash2 inject (default 310) |
| `RUE_D2_MV` | `src/engine/dflash2_plan.cpp` | DFlash2 mv_k configuration override: "group=wg,lpr,subgroup,unr,actd;..." (groups gateup, down, qkv, wo, convproj, fc, kv) |
| `RUE_D2_PROFILE` | `src/engine/dflash2_drafter.cpp`, `src/engine/gpu_engine.cpp` | print the stage times of the batched DFlash2 inject (tests and tools only) |
| `RUE_D2_ROWWG` | `src/engine/dflash2_plan.cpp` | threads per row of the DFlash2 row kernel (dfl_rowop): 256, 512 or 1024 (default) |
| `RUE_D2_SHORTLIST` | `src/engine/dflash2_drafter.cpp` | rows of the DFlash2 head list (default 32768) |
| `RUE_DEV` | `src/tok/tok_model_test.cpp`, `tools/replay/d2_accept.py` | scratch directory of the box (tools/box); corpus default of the tokenizer model test (tests and tools only) |
| `RUE_DFLASH2_BF16ACT` | `src/draft/dflash2_oracle_model_test.cpp` | DFlash2 oracle test: 1 = round the reference's activations to bf16 (tests and tools only) |
| `RUE_DFLASH2_ORACLE` | `src/draft/dflash2_oracle_model_test.cpp` | DFlash2 oracle test: directory with llama.cpp's drafting dump (model test, skipped without it) (tests and tools only) |
| `RUE_DFLASH2_VARIANT` | `src/draft/dflash2_oracle_model_test.cpp` | DFlash2 oracle test: which drafter file, BF16 (default) or Q8_0 (tests and tools only) |
| `RUE_DN_ACTD` | `src/engine/decode_plan.cpp` | mv_k: activation columns decoded ahead per lane (default by type and K) |
| `RUE_DN_VL` | `src/engine/decode_plan.cpp` | the Q4_K / Q5_K products of K = 2048 of the plain token (qkv, z, attention q) run with virtual lanes: 32 lanes per row, one round of loads, the bits of 16 lanes (default 1; 0 = 16 lanes per row, the same output, about 0.5 % slower) |
| `RUE_DRAFT_COSTS` | `src/engine/gpu_engine.cpp` | JSON cost table for the policy instead of the built-in measured one |
| `RUE_DRAFT_D2_MS` | `src/engine/gpu_engine.cpp` | policy: assumed milliseconds of a DFlash2 round |
| `RUE_DRAFT_K` | `src/engine/gpu_engine.cpp` | fixed number of drafts per round, bypassing the policy (tests) |
| `RUE_DRAFT_MTP_DEPTH` | `src/engine/gpu_engine.cpp` | depth of the MTP chain (default: 3 in thinking text, 4 in the answer) |
| `RUE_DRAFT_NO_GATE` | `src/engine/gpu_engine.cpp` | 1 = no margin gate on MTP offers |
| `RUE_DRAFT_PLAIN_MS` | `src/engine/gpu_engine.cpp` | policy: plain step milliseconds of the simple cost model (turns the measured table off) |
| `RUE_DRAFT_ROW_MS` | `src/engine/gpu_engine.cpp` | policy: milliseconds per added window row of the simple cost model (turns the measured table off) |
| `RUE_DRAFT_SKIP_IDLE_COMMIT` | `src/engine/gpu_engine.cpp` | 1 = a request that starts in the answer (reasoning off) does not tell the draft block about its rows (saves its commit, 1.7 % on code); the round loop records the first position the block missed and the session reads those rows again instead of reusing the live sequence |
| `RUE_FB_GP` | `src/engine/decode_plan.cpp` | head_fb: unsafe workgroups of a column in flight (default 16) |
| `RUE_FFN_DNCB` | `src/engine/decode_plan.cpp` | moe_down slot-split form: columns per barrier phase (the epilogues of the columns are shared by the waves; default 4 above 8 columns, 1 = one column at a time up to 8) |
| `RUE_FFN_DNSPS` | `src/engine/decode_plan.cpp` | moe_down: slots per wave (default 2; 8 = one wave takes all slots of its row pair) |
| `RUE_FFN_GROUPS` | `src/engine/decode_plan.cpp` | 1 = profile groups named by the expert types of the layer |
| `RUE_FFN_MERGE` | `src/engine/decode_plan.cpp` | 1 or 2 = feed-forward half in one or two stages with in-kernel counters (slower; see ARCHITECTURE.md) |
| `RUE_FFN_NOPSHD` | `src/engine/decode_plan.cpp` | timing experiment: the shared-expert kernel returns at once (wrong output) |
| `RUE_FFN_PLAN` | `src/engine/decode_plan.cpp` | the routing of a window computed once per layer: 3 = by the last workgroup of the router product (default), 2 = every window by moe_plan in a stage of its own, 1 = the same above 8 columns only, 0 = never (moe_gu routes in every workgroup) |
| `RUE_FFN_SHDBATCH` | `src/engine/decode_plan.cpp` | moe_shd: blocks whose inputs are loaded before the first is quantised (default 4) |
| `RUE_FFN_SHDFIRST` | `src/engine/decode_plan.cpp` | moe_shd runs first in its stage (default 1) |
| `RUE_FFN_SHDWG` | `src/engine/decode_plan.cpp` | moe_shd: workgroup size (default 512) |
| `RUE_FFN_WIN` | `src/engine/decode_plan.cpp` | moe_down window form: every distinct expert of a window decoded once: 3 = with the routing plan of RUE_FFN_PLAN, from 3 columns on (default), 1 / 2 = with the list of moe_gu (RUE_FFN_PLAN=0 or 1), 0 = off |
| `RUE_FFN_WING` | `src/engine/decode_plan.cpp` | moe_down window form: group size (default 4) |
| `RUE_FFN_WINRP` | `src/engine/decode_plan.cpp` | moe_down window form 3: row pairs per workgroup (default 1) |
| `RUE_FFN_WINWG` | `src/engine/decode_plan.cpp` | moe_down window form: workgroup size (default 128 with form 3, else 256) |
| `RUE_FORCE_SPARSE` | `src/engine/gpu_core.cpp` | use the indexer plan at every position (faults below 2,051 cells: known kernel limit) (tests and tools only) |
| `RUE_FUZZ_ITERS` | `src/gguf/gguf_test.cpp` | iterations of the GGUF reader fuzz test (default 4000) (tests and tools only) |
| `RUE_FUZZ_SEED` | `src/gguf/gguf_test.cpp` | seed of the GGUF reader fuzz test (tests and tools only) |
| `RUE_GDN_CPW` | `src/engine/decode_plan.cpp` | gdn_delta: columns per wave (default 4) |
| `RUE_GDN_HASH` | `src/kernels/defs/gdn_delta.cpp` | gdn_delta parity: print one hash over every output word (bit-exactness between builds) (tests and tools only) |
| `RUE_GDN_NOWB` | `src/engine/decode_plan.cpp` | TIMING EXPERIMENT, WRONG OUTPUT: the plain token does not write the recurrent state back (the upper bound of what a lazy write-back could save; default 0) |
| `RUE_GDN_RS` | `src/engine/decode_plan.cpp` | gdn_delta: the four lane sums of a step reduced together (default 1) |
| `RUE_GDN_WG` | `src/engine/decode_plan.cpp` | gdn_delta: workgroup size (1,024 plain, 512 window) |
| `RUE_GDN_WGPH` | `src/engine/decode_plan.cpp` | gdn_delta: workgroups per head (1 plain, 2 window) |
| `RUE_GU_ACTL` | `src/engine/decode_plan.cpp` | moe_gu, several columns: act32 of the columns staged in shared memory (default 0) |
| `RUE_GU_DEC1` | `src/engine/decode_plan.cpp` | moe_gu, several columns: decode a tile once and dot it with every matching column (default 1) |
| `RUE_GU_LATE` | `src/engine/decode_plan.cpp` | moe_gu, several columns: copy the codebook to shared memory after the plan is known (default 1) |
| `RUE_GU_SIGN8` | `src/engine/decode_plan.cpp` | moe_gu, several columns: signs of 8 weights at a time from a table (default 1) |
| `RUE_GU_WG` | `src/engine/decode_plan.cpp` | moe_gu workgroup for windows of 2 to 4 columns (256; default 128) |
| `RUE_HANDOVER` | `src/engine/round.hpp` | hand-over between a drafter and the verification window, a sum of bits: 1 = the DFlash2 commit goes into the forecast's submit, 2 = the next window's command buffers are recorded ahead on a helper thread, 4 = the forecast is submitted before the callback and the drafter that will not run starts its commit meanwhile, 8 = MTP catch-up and chain in one submit; bits 8-11 (256 x n) = widths recorded ahead (default 4); 0 = off |
| `RUE_HANDOVER_FILE` | `src/engine/round_loop.cpp` | measuring: a file with the RUE_HANDOVER value, read again at the start of every request, so that one server can alternate settings (tests and tools only) |
| `RUE_HC` | `src/engine/decode_plan.cpp` | hyper-connection read form: split (default), fused, act0, chain |
| `RUE_HC_BAL` | `src/engine/decode_plan.cpp` | hc_read at several columns: spread the columns evenly over the dispatches (default 1) |
| `RUE_HC_CHUNK` | `src/engine/decode_plan.cpp` | hc_read at several columns: columns per dispatch |
| `RUE_HC_COH` | `src/engine/decode_plan.cpp` | hc_read: coherent loads in the plain code path (default 0) |
| `RUE_HC_LA` | `src/engine/decode_plan.cpp` | hc_read: columns of codes loaded ahead (default 2) |
| `RUE_HC_MODE` | `src/engine/decode_plan.cpp` | hc_read timing studies only (wrong output): switches parts of the kernel off (a mode without the D role also switches the waits off; otherwise the waits spin to their bounds and the kernel driver resets the queue) |
| `RUE_HC_NCH` | `src/engine/decode_plan.cpp` | hc_read: number of dispatches for W = 1 to 8 as a list |
| `RUE_HC_NCW` | `src/engine/decode_plan.cpp` | hc_read: control waves per workgroup (default 2) |
| `RUE_HC_PRE` | `src/engine/decode_plan.cpp` | hc_read at several columns: the form with the norm done first (default 1) |
| `RUE_HEAD_FP_WRONG` | `src/engine/decode_plan.cpp` | 1 = corrupt the computed head fingerprint on purpose (tests the exact-head fallback) (tests and tools only) |
| `RUE_HEAD_NC` | `src/engine/decode_plan.cpp` | head_pre: candidates per workgroup (default 16) |
| `RUE_HEAD_NCW` | `src/engine/decode_plan.cpp` | head_pre: candidates per wave (default 8) |
| `RUE_HEAD_RED` | `src/engine/decode_plan.cpp` | head_pre: reduction form (default 1) |
| `RUE_IC_ARENAS` | `src/vk/cache_policy.cpp`, `src/vk/cache_policy_test.cpp` | study switch: comma list of arena-name prefixes that are mapped no-allocate instead of the engine's own choice (all, none, weights, head, router16, seq-small, seq-big, workspace, ...; -prefix removes one) |
| `RUE_IC_LOG` | `src/vk/cache_policy.cpp` | 1 = log every device allocation with its size and cache mapping; 2 = also every map call of 4 MiB or more, with the flags it reached the kernel with (tests and tools only) |
| `RUE_IC_RESIDENT_HC` | `src/engine/loader.cpp` | study switch: the hyper-connection matrices of the first N blocks go to one extra arena that stays allocating in the Infinity Cache (default 1) |
| `RUE_IC_SWITCH` | `src/engine/gpu_engine.cpp` | with RUE_INFINITY_CACHE: 1 (default) maps the streaming memory back to allocating while a prompt is read in batches and to no-allocate before decoding; 0 leaves the flag on all the time |
| `RUE_IC_TEST_REFUSE` | `src/vk/cache_policy.cpp` | set = add a flag bit the kernel does not know to the no-allocate map call, so that the kernel really refuses it (tests the fall-back) (tests and tools only) |
| `RUE_IDX_BPW` | `src/engine/decode_plan.cpp` | idx_score: blocks per workgroup (default 32) |
| `RUE_IQ_CONTROL` | `src/kernels/defs/dec_iq_dump.cpp`, `src/kernels/defs/dec_iq_mv.cpp`, `src/kernels/defs/moe_down.cpp` and others | enables the no-look-up control variants of the IQ kernels in rue-kbench (wrong numbers) (tests and tools only) |
| `RUE_IQ_ROUNDTRIP` | `src/kernels/defs/dec_iq_dump.cpp` | dec_iq_dump: LTL codec round trip on the real tensor (tests and tools only) |
| `RUE_KFB_GP` | `src/engine/decode_plan.cpp` | K-list head: unsafe workgroups of a column gathered at once (default 128) |
| `RUE_KFB_RPW` | `src/engine/decode_plan.cpp` | K-list head, head_kfb: rows each wave rescores per step (default 4) |
| `RUE_KHEAD_FORCE` | `src/engine/decode_plan.cpp` | K-list head: report every n-th position undecided, so that the exact slow path runs (tests only; windows then commit fewer rows) (tests and tools only) |
| `RUE_KHEAD_NC` | `src/engine/decode_plan.cpp` | K-list head: candidates rescored exactly per workgroup (default 16) |
| `RUE_KHEAD_NCW` | `src/engine/decode_plan.cpp` | K-list head: survivors per wave of the preselector (default 8) |
| `RUE_KSTATS` | `src/engine/gpu_engine.cpp` | print how often the K-list head needed each part (unsafe workgroups, gathered rows, undecided columns) after every request (tests and tools only) |
| `RUE_LAB` | `src/engine/dflash2_gpu_main.cpp`, `src/tok/tok_model_test.cpp`, `tools/oracle/make_long_request.py` and others | lab directory on the build machine (set by tools/box) (tests and tools only) |
| `RUE_LAZY_KTOP` | `src/engine/gpu_core.cpp` | build the K-list plan at its first use instead of at start |
| `RUE_LTL_CHECK` | `src/kernels/defs/mv_k.cpp` | mv_k parity: round-trip every Q4_K, Q5_K and Q6_K tensor of the model file through the LTL-K codec (tests and tools only) |
| `RUE_MARKS_KIND` | `src/engine/gpu_core.cpp` | kind of mark between groups: ev (events, default), ts (timestamps), tsnr |
| `RUE_MOE_PRO` | `src/engine/decode_plan.cpp` | plain token: moe_gu and moe_down request the codebook words first and store them to shared memory behind the first weight loads (default 1; 0 = copy the codebook first, the same output) |
| `RUE_MTP_DUMP` | `src/engine/mtp_dump.hpp` | PREFIX: write the draft block's head input of every generated position (four chain steps, act32 values) and the card's picks to PREFIX.rec, the texts to PREFIX.seq; forecasts at every position, so drafting speed is not representative (tests and tools only) |
| `RUE_MTP_SHORTLIST` | `src/engine/mtp_parity.cpp`, `src/engine/mtp_state.cpp` | file with the static shortlist ids of the MTP drafter (default: src/engine/data/mtp_static_ids.txt) (tests and tools only) |
| `RUE_MV_NEGTEST` | `src/kernels/defs/mv_f.cpp`, `src/kernels/defs/mv_k.cpp` | mv_k and mv_f: flip one expected bit so that the check must fail (a test of the harness) (tests and tools only) |
| `RUE_MV_VERBOSE` | `src/kernels/defs/mv_f.cpp`, `src/kernels/defs/mv_k.cpp` | mv_k / mv_f: print the note of every variant (tests and tools only) |
| `RUE_NGRAM_PERCENT` | `src/quant/model_test.cpp` | quant model test: percent of the n-gram table checked (default 1) (tests and tools only) |
| `RUE_NO_SUCH_VARIABLE` | `src/common/common_test.cpp` | unit test of the environment helper (tests and tools only) |
| `RUE_ORACLE` | `src/engine/gpu_parity.cpp`, `src/engine/gpu_prefill_parity.cpp`, `src/engine/gpu_qa.cpp` and others | directory with llama.cpp oracle fixtures and tools (tools/oracle/README.md) (tests and tools only) |
| `RUE_ORACLE_BATCH` | `src/tok/tok_model_test.cpp` | path of the oracle_batch program for the tokenizer differential test (tests and tools only) |
| `RUE_PART_HASH` | `src/kernels/defs/attn_part.cpp` | attn_part parity: print one hash over every written partial word (tests and tools only) |
| `RUE_PF_` | `src/engine/prefill_plan.cpp`, `tools/env_table.py` | prefix of the prompt-reading knobs below: RUE_PF_<NAME> overrides one default of prefill_plan.cpp |
| `RUE_PF_ATTN2` | `src/engine/prefill_plan.cpp` | prompt-read attention: 1 = pf_attn2 (wave32), 0 = the wave64 pf_attn |
| `RUE_PF_ATTN2_ABL` | `src/engine/prefill_plan.cpp` | prompt read, pf_attn2: timing-experiment bits of the kernel; 256 = the sparse V fetch without its guard on the cells behind the chunk (the old form: a control of the poison tests; its results depend on what the cells held) (tests and tools only) |
| `RUE_PF_ATTN2_PIPE` | `src/engine/prefill_plan.cpp` | pf_attn2 software-pipeline depth (default 2) |
| `RUE_PF_BIG` | `src/kernels/defs/pf_gdn.cpp` | pf_gdn kernel test: also build the big shapes (T = 2048, 4133), which the CPU-only unit test never builds (tests and tools only) |
| `RUE_PF_BIGORDER` | `src/engine/prefill_plan.cpp` | grid order of the large dense products |
| `RUE_PF_BIGTILE` | `src/engine/prefill_plan.cpp` | tile configuration of the large dense products |
| `RUE_PF_BIGWAVE` | `src/engine/prefill_plan.cpp` | wave size of the large dense products (0 = 32, 1 = 64) |
| `RUE_PF_CONTROL` | `src/kernels/defs/pf_moe_mm.cpp` | enables the control variants of the expert GEMM in rue-kbench (zeros: bench only) (tests and tools only) |
| `RUE_PF_FKVI` | `src/engine/prefill_plan.cpp` | configuration of the float-class k / v / indexer projection |
| `RUE_PF_FOLD` | `src/engine/prefill_plan.cpp` | prompt read: 1 = the feed-forward block's residual write-back and the stream norm of the next hyper-connection read in one kernel (default), 0 = two kernels |
| `RUE_PF_FSMALL` | `src/engine/prefill_plan.cpp` | configuration of the small float products (router, ba) |
| `RUE_PF_GDN_CC` | `src/engine/prefill_plan.cpp` | pf_gdn: state columns per lane group (1, 2 or 4; default 1) |
| `RUE_PF_GDN_FWG` | `src/engine/prefill_plan.cpp` | pf_gdn finish phase workgroup size (default 256) |
| `RUE_PF_GDN_LAZY` | `src/engine/prefill_plan.cpp` | pf_gdn: 1 = lazy scaling (fast body), 0 = always the sequential body (default 1) |
| `RUE_PF_GDN_LPC` | `src/engine/prefill_plan.cpp` | pf_gdn: lanes per column (2, 4, 8 or 16; default 8) |
| `RUE_PF_GDN_PWG` | `src/engine/prefill_plan.cpp` | pf_gdn prep phase workgroup size (default 64) |
| `RUE_PF_GDN_TB` | `src/engine/prefill_plan.cpp` | pf_gdn: tokens per shared-memory batch of the scan (default 16) |
| `RUE_PF_GDN_TPT` | `src/engine/prefill_plan.cpp` | pf_gdn: tokens per workgroup of the prep phase (default 16) |
| `RUE_PF_GDN_UNR` | `src/engine/prefill_plan.cpp` | pf_gdn: scan token body unrolled this many times (default 1; no gain measured) |
| `RUE_PF_GDN_VMODE` | `src/engine/prefill_plan.cpp` | pf_gdn: 1 = the scan convolves the v channels itself, 0 = prep writes them |
| `RUE_PF_GDN_WG` | `src/engine/prefill_plan.cpp` | pf_gdn scan workgroup size (default 256) |
| `RUE_PF_HCDOWN` | `src/engine/prefill_plan.cpp` | configuration of the hc_down product (default 300) |
| `RUE_PF_HCDOWNORD` | `src/engine/prefill_plan.cpp` | grid order of hc_down (default 0) |
| `RUE_PF_HCSPLIT` | `src/engine/prefill_plan.cpp` | row windows of the hyper-connection read (default 1) |
| `RUE_PF_HCUPCFG` | `src/engine/prefill_plan.cpp` | tile configuration of hc_up (default 40710: 192 tokens, six waves) |
| `RUE_PF_HCUPORD` | `src/engine/prefill_plan.cpp` | grid order of hc_up (default 0) |
| `RUE_PF_HCUPREV` | `src/engine/prefill_plan.cpp` | hc_up: reverse the order of the column blocks |
| `RUE_PF_MOE_TN` | `src/engine/prefill_plan.cpp` | routed experts: pairs per work item (default by chunk size) |
| `RUE_PF_MOE_V` | `src/engine/prefill_plan.cpp` | routed experts: kernel generation of both products |
| `RUE_PF_MOE_VD` | `src/engine/prefill_plan.cpp` | routed experts: kernel generation of the down product (default 6) |
| `RUE_PF_MOE_VG` | `src/engine/prefill_plan.cpp` | routed experts: kernel generation of gate/up (default 8) |
| `RUE_PF_MTPEHCFG` | `src/engine/prefill_plan.cpp` | tile configuration of the draft block's eh_proj products in the prompt read (default 1610) |
| `RUE_PF_MTPHCDOWN` | `src/engine/prefill_plan.cpp` | configuration of the draft block's hc_down product in the prompt read (default 300) |
| `RUE_PF_MTPKVCFG` | `src/engine/prefill_plan.cpp` | configuration of the draft block's k and v products in the prompt read (default 1010) |
| `RUE_PF_MTPSTOP` | `src/engine/prefill_plan.cpp` | debugging: run only the first n of the six stage groups of the draft block's catch-up (tests and tools only) |
| `RUE_PF_PRE` | `src/engine/prefill_plan.cpp` | prompt read: bit mask of the dense products that run on pre-decoded weights (1 Q6_K projections, 2 other projections, 4 Q6_K output products, 8 other output products, 16 hc_up; default 31 = all, 0 = the kernels that decode for themselves) |
| `RUE_PF_PREMIN` | `src/engine/prefill_plan.cpp` | shortest chunk that uses pre-decoded products and fused write-backs (default 512 tokens) |
| `RUE_PF_PREORDER` | `src/engine/prefill_plan.cpp` | grid order of the pre-decoded projections (default 0) |
| `RUE_PF_PRERESORD` | `src/engine/prefill_plan.cpp` | grid order of the pre-decoded output products (default 1) |
| `RUE_PF_PRETILE` | `src/engine/prefill_plan.cpp` | tile configuration of the pre-decoded projections (0: 64 x 64, 2: 64 x 96, 3: 128 x 128 tokens by rows) |
| `RUE_PF_RESORD` | `src/engine/prefill_plan.cpp` | grid order of the residual-output products |
| `RUE_PF_RESTILE` | `src/engine/prefill_plan.cpp` | tile of the residual-output products (default 3: 64 x 64) |
| `RUE_PF_SCOREORD` | `src/engine/prefill_plan.cpp` | grid order of the indexer score kernel (default 1) |
| `RUE_PF_SEL2` | `src/engine/prefill_plan.cpp` | 1 = the second form of the indexer selection (default 1) |
| `RUE_PF_SHDOWN` | `src/engine/prefill_plan.cpp` | configuration of the shared expert's down product (default 300) |
| `RUE_PF_SHGU` | `src/engine/prefill_plan.cpp` | configuration of the shared expert's gate/up product (default 30010) |
| `RUE_PLAN_POISON` | `src/engine/pf_poison_test.cpp`, `src/engine/plan.cpp` | test mode: 0xPATTERN fills a plan's whole workspace with the pattern at the start of every recorded plan (decode steps, windows, drafters, prompt read; not in profiling executors) (tests and tools only) |
| `RUE_PLE_PRE` | `src/engine/decode_plan.cpp` | n-gram rows decoded once per column (ple_emb) instead of in every ple_proj workgroup (default 1) |
| `RUE_PLE_RR` | `src/engine/decode_plan.cpp` | ple_proj: rows per wave |
| `RUE_PLE_WG` | `src/engine/decode_plan.cpp` | ple_proj: workgroup size at several columns |
| `RUE_POLICY_LAMBDA` | `src/engine/gpu_engine.cpp` | the cut of drafted proposals: 1 = E - lambda ms (lambda = the drafter's achieved rate) for both drafters, 0 = the plain ratio E / ms of the round for both (default: the ratio for DFlash2 offers, E - lambda ms for MTP offers) |
| `RUE_PREFILL_MTP` | `src/engine/gpu_core.cpp` | off: the prompt read does not write the draft block's cache; the drafter catches up in 8-row passes after the read |
| `RUE_PREFILL_POISON` | `src/engine/gpu_core.cpp`, `src/engine/plan.cpp` | test mode: 0xPATTERN fills the prompt read's workspace and the staging rows behind a chunk's rows with the pattern before every chunk (tests and tools only) |
| `RUE_PREFILL_PROFILE` | `src/engine/gpu_core.cpp` | 1 = print the stage-group profile of prompt reading |
| `RUE_PREFILL_REPORT` | `src/engine/gpu_engine.cpp` | print what the drafters' commit() cost in every prompt read (tests and tools only) |
| `RUE_PREFILL_TAPS` | `src/engine/gpu_core.cpp` | 1 = keep the DFlash2 tap arrays of a batched read (set by the engine when DFlash2 is attached) |
| `RUE_PROJ_GROUPS` | `src/engine/decode_plan.cpp` | 1 = profile groups of the dense projection stages named by the weight type (gdn_proj.Q5_K, ...) |
| `RUE_R3_GATE` | `src/engine/decode_plan.cpp` | plain and window plans: the gate rows of the attention query projection (half of attn_q, read only by the merge stage) are computed by two dense dispatches of the attention-part stage instead of the projection stage (default 1; 0 = one projection, the same output) |
| `RUE_REF_TEST_ACT32` | `src/ref/ref_model_test.cpp` | CPU reference model test: act32 part (default on) (tests and tools only) |
| `RUE_REF_TEST_FLOAT` | `src/ref/ref_model_test.cpp` | CPU reference model test: float part (default on) (tests and tools only) |
| `RUE_ROUND_OVERRIDE` | `src/engine/round_loop.cpp` | measurement hook: a file of `key value` lines (rule, lambda, lambda_dflash2, skip_idle_commit, skip_d2_in_think, mtp_depth, answer_switch, answer_lo, answer_hi, answer_alpha) re-read at the start of every request; tools/bench/rue_ab.py rewrites it between requests to compare drafting settings inside one server (tests and tools only) |
| `RUE_SPLIT_US` | `src/engine/gpu_core.cpp` | limit in microseconds of a group between marks (default 1,000) |
| `RUE_SRC` | `src/engine/mtp_parity.cpp`, `src/engine/mtp_state.cpp`, `src/engine/roundtest.cpp` and others | source tree on the build machine (set by tools/box); finds src/engine/data (tests and tools only) |
| `RUE_STEP_POISON` | `src/engine/gpu_parity.cpp`, `src/engine/plan.cpp`, `src/engine/state.cpp` | test mode: 0xPATTERN fills a whole step-buffer slot (every row and the header) with the pattern before the host writes the words a step uses (tests and tools only) |
| `RUE_THREADS` | `src/quant/model_test.cpp` | threads of the quant model test (tests and tools only) |
| `RUE_TOK_CORPUS` | `src/tok/tok_model_test.cpp` | tokenizer differential test: corpus directory (tests and tools only) |
| `RUE_TOK_EFFORT` | `src/tok/tok_main.cpp` | rue-tok: thinking effort for chat prompts (tests and tools only) |
| `RUE_WARM_KTOP` | `src/engine/window_verify.cpp` | 0: do not build the K-list window plans at start (saves 1.8 s of start; the first request that needs them pays 0.4 s) |
| `RUE_WIN_GROUPS` | `src/engine/window_verify.cpp` | print the number of chained submits of every window plan when it is calibrated (tests and tools only) |
| `RUE_WIN_HEAD` | `src/engine/window_verify.cpp` | full = the exact head for every column of a window (cost study) |
| `RUE_WIN_MARKS` | `src/engine/window_verify.cpp` | 0 = window passes on chained submits instead of event marks |
| `RUE_WS_SHARED` | `src/engine/window_verify.cpp` | 0 = every window plan gets its own workspace arena (the memory of the earlier builds); default 1 = one arena for all window plans |
<!-- env-table:end -->
