# Oracle tools and fixtures

The oracle is **llama.cpp b344b48 on the CPU**, wrapped in three small programs that dump what the later tests compare
against. Everything runs on the box, inside the container, through `tools/box run`; the card is never touched.

| tool | what it answers |
|---|---|
| `oracle_tok` | text file -> token ids; chat request JSON -> the exact prompt text and ids the llama.cpp **server** feeds |
| `oracle_acts` | every graph node of the single-token decode graph (full data or statistics), per position, plus the logits |
| `oracle_logits` | top-64 logits + argmax + logsumexp at every position (single-token or batched), greedy generation |

Sources: `oracle_common.h` (shared), `oracle_tok.cpp`, `oracle_acts.cpp`, `oracle_logits.cpp`, `CMakeLists.txt`
(standalone project, **not** part of the top-level rue build), `build.sh`, `make_fixtures.sh` (builds every fixture),
`pitfalls.sh` (the checks of section 5), `make_campaign_requests.py`, `make_long_request.py`, `node_table.py`,
`cmp_top64.py`, `fixtures_src/` (torture.txt, mixed512.txt).

Mistral 5 Nano: `oracle_ncops.cpp` (+ `oracle_ncops.cmake`, `oracle_ncops.sh`) links only ggml of the m5n tree
(llama.cpp 77ea610b2, `$RUE_LAB/llamacpp/src-m5n`, override with `NC_LLAMACPP`), runs the nemochonk graph pieces on seeded
inputs and writes `src/ref/testdata/ncops/*.bin`, the fixtures of the `ref_nc_ops` unit test. Needs no model, CPU only, ~20 s:
`tools/box run KEY -- 'nice -n 19 bash $RUE_SRC/tools/oracle/oracle_ncops.sh'`, then fetch `ncops/*.bin` with `tools/box get`.

Installed tools: `$RUE_LAB/oracle/bin/oracle_{tok,acts,logits}`. Fixtures: `$RUE_LAB/oracle/{tok,acts,logits,gen}`
(1.1 GB in total). They are read-only inputs of the tests; regenerate them with the scripts in this directory.

## 1. Build

```
tools/box sync KEY
tools/box run KEY -- 'ORACLE_INSTALL=1 bash $RUE_SRC/tools/oracle/build.sh'    # ~20 s; also copies the 3 binaries to $RUE_LAB/oracle/bin
```

`build.sh` configures `tools/oracle` out of tree (`cmake -S tools/oracle -B $RUE_DEV/oracle-build -G Ninja
-DLLAMA_TREE=$RUE_LLAMACPP`). The tools link the tree's own shared libraries (`libllama`, `libggml*`, `libllama-common`,
`libmtmd`) and the static `libserver-context.a` (the server's chat code), with C++17 like the tree. The llama.cpp tree
is not edited or rebuilt. Rebuilding the tree would change the oracle: if `$RUE_LLAMACPP` changes, rebuild the tools
and the fixtures.

Common options (all three tools): `--model F` (default `$RUE_MODEL`), `--ngram F` (default `$RUE_NGRAM`; aliases
`--ple`, `--shard`), `--threads N` (16), `--threads-batch N`, `--n-ctx N` (4096, raised automatically to fit the
tokens), `--batch N` (512), `--load-mtp`, `--no-repack`, `--no-ngram`, `--flash-attn 0|1`, `--cache-type-k/-v`
(default f16, like llama.cpp), `--quiet-llama`.

### Mistral 5 Nano (nemochonk) build

`ORACLE_TREE=m5n` builds the same three tools against the nemochonk tree (`$RUE_LLAMACPP_M5N`, default
`$RUE_LAB/llamacpp/src-m5n`, 77ea610b2) with `-DORACLE_M5N=ON` into `$RUE_DEV/oracle-build-m5n` and installs them into
`$RUE_LAB/oracle/m5n/bin`. In that build `--model` defaults to `$RUE_M5N_MODEL` (then `$RUE_MODEL`) and there is no n-gram
shard. The default (qwen4) build is unchanged.

```
tools/box run KEY -- 'ORACLE_TREE=m5n ORACLE_INSTALL=1 bash $RUE_SRC/tools/oracle/build.sh'
tools/box gpu KEY -n m5n-ref-fix -- 'M5N_MODEL=... bash $RUE_SRC/tools/oracle/make_fixtures_m5n.sh code prose mixed'
tools/box gpu KEY -n m5n-ref-chk -- 'bash $RUE_SRC/tools/oracle/m5n_ref_check.sh MODEL $RUE_LAB/oracle/m5n OUT ggml code'
```

The full model is a 60 GB file map: jobs that load it go through the queue (`tools/box gpu`) even though they use only the
CPU. Always pass `--no-repack` (the scripts do): the CPU repack would copy the MXFP4 experts into private memory and
change their dot product; `nc_ref`'s Ggml mode follows the unrepacked `ggml_vec_dot_mxfp4_q8_0` (x86 AVX2 order).
`rue-ref compare` recognises a nemochonk dump (`l_out-0` of shape 3x...) and converts its nodes to tap names
(`X-N` -> `LN.X`, repeats `#k`).

### How the model is loaded (CPU only, with the n-gram table)

* `llama_model_load_from_splits({$RUE_MODEL, $RUE_NGRAM})`: the second path is the explicit shard, the same API as
  `--ple` / `--shard` of the llama.cpp tools. `$RUE_MODEL` is `...-mtp1207-00001-of-00002.gguf`, so the loader's
  name pattern would look for `...-mtp1207-00002-of-00002.gguf`, which does not exist; the log shows exactly that
  ("GGUF split ...-mtp1207-00002-of-00002.gguf not found, assuming it only holds the per-layer embedding table") and
  then "appended extra GGUF shard .../ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf". The 21.8 GB table is `per_layer_token_embd.weight`
  (20,752 MiB, lazy read, mmap).
* `devices = {NULL}` (an explicit empty list) and `n_gpu_layers = 0`, `offload_kqv = false`, `op_offload = false`, and
  `GGML_VK_VISIBLE_DEVICES=""` is set before the backend registry starts, so the Vulkan backend registers zero devices
  ("ggml_vulkan: Found 0 Vulkan devices"; "offloaded 0/42 layers to GPU"; `backend_ptrs.size() = 1`; one split).
* No warm-up run. `n_seq_max = 1`, flash attention left on `auto` (resolves to enabled on the CPU), KV cache f16,
  `use_extra_bufts` as llama.cpp's default (CPU repacking of a few q4_K tensors, see section 5).
* The log of every fixture run is in `run.log` next to its output (minus the `repack:` progress lines).

## 2. oracle_tok

```
oracle_tok text FILE [--parse-special] [--add-special] [--pieces]
oracle_tok chat REQUEST.json [--effort off|low|high|xhigh|none] [--no-chat-input-special] [--pieces] [-- llama-server flags]
```

One JSON object on stdout (logs on stderr). Common fields: `n_vocab` (248,320), `add_bos`/`add_eos` (both false for this
vocabulary: **no BOS is ever added**), `bos` (11, never inserted), `eos` (248,046 = `<|im_end|>`), `n_tokens`, `ids`,
with `--pieces`: `pieces` (strings, may be invalid UTF-8 halves replaced by U+FFFD) and `pieces_hex` (the raw bytes of
each piece as hex; byte-level BPE can split a character).

* `text`: `common_tokenize(vocab, text, add_special, parse_special)`, the call behind the server's `/tokenize`. By default
  special-token text such as `<|im_start|>` is tokenized as ordinary characters; `--parse-special` turns it into the one
  control token (248,045).
* `chat`: REQUEST.json is a `POST /v1/chat/completions` body. The tool runs the server's own code from
  `libserver-context.a`: `common_params_parse(..., LLAMA_EXAMPLE_SERVER)` (extra server flags can follow `--`),
  `common_chat_templates_init` on the model's template, the `chat_params` that `server-context.cpp` builds,
  `oaicompat_chat_params_parse()` and `tokenize_chat_prompt()` with the server default `--chat-input-special`
  (the whole rendered prompt is one template part, so special tokens inside user text are parsed; `--no-chat-input-special`
  turns that off). Extra fields: `prompt` (the rendered text), `prompt_bytes`, `request_reasoning_effort`,
  `enable_thinking_default`, `generation_prompt`, `thinking_start_tag`, `thinking_end_tags`, `chat_format`
  (`peg-native`), `template_caps` (`reasoning_effort_levels` = low, high, xhigh; `minimal`, `medium`, `max` are rejected),
  `parsed_stop`.
* **Reasoning effort** is the request field `reasoning_effort` (or `--effort`): `off` and `none` both mean "thinking
  off" (the prompt ends `<|im_start|>assistant\n<think></think>`); `low`, `high`, `xhigh` write
  `Reasoning effort is set to <level>.` into a system message and the prompt ends `...assistant\n<think>`. With no
  field the server default applies: thinking on, system line says `high`. The two request styles of the campaign
  (`reasoning_effort` field, and `chat_template_kwargs {"enable_thinking":..,"reasoning_effort":..}` as the llama.cpp
  campaign sent it) give identical ids (checked for all four prompts).
* The template always adds a system message when an effort level applies: a chat prompt is at least 23 tokens before
  any user text (16 before it: `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n`, and 7
  after it for effort off).

## 3. oracle_acts

```
oracle_acts --tokens IDS --out DIR [--full 0,1,2,7,23 | --full-last K | --all-full] [--filter REGEX] [--no-stats]
            [--prefix N [--prefix-logits] [--dump-prefix]] [--view-max BYTES] [common options]
```

`IDS`: whitespace/comma separated ints, a JSON array, or an `oracle_tok` JSON (its `ids`).

Procedure: positions `0..N-1` of the prefix (`--prefix N`) are fed in batches of `--batch` tokens through one
`llama_process(DECODE)` call each (fast, the *prefill* graph; nothing recorded unless `--prefix-logits`/`--dump-prefix`).
Every later position is fed as **one token per `llama_process` call** (the single-token decode graph, exactly what a
decoding engine executes) while the evaluation callback (`cb_eval`, the mechanism of `examples/eval-callback`) is
called for each graph node, after that node was computed:

* at a **full** position (`--full`, `--full-last`, `--all-full`) every node matching `--filter` (regex_search on the
  node name; default all) is written as a raw file, and gets its statistics;
* at every other position only the statistics rows are written (`--no-stats` drops them).

Output in DIR:

| file | content |
|---|---|
| `index.tsv` | one row per node and position, columns below |
| `data/pNNNNNN/ORD_name.bin` | raw little-endian data of one node at one position: logical element order (dim 0 fastest), native dtype (f32, f16, bf16, i32, i64, i8, i16), no padding; non-contiguous nodes are gathered |
| `top64.tsv` | one line per position: `pos, token, argmax, logsumexp, top64_ids, top64_logits` (ids and logits comma separated, best first, ties -> lower id, `%.9g`; logsumexp over the full 248,320 in double) |
| `logits/pNNNNNN.f32` | all 248,320 logits (float32) of each full position (the same numbers as the `result_output` node) |
| `positions.tsv` | `pos, token, fed (batch\|single), full, n_nodes_recorded, seconds, argmax` |
| `meta.json` | arguments, thread counts, load / prefix / single seconds, `peak_rss_kb`, `rss_anon_kb`, `rss_file_kb`, bytes and files written, `system_info` |

`index.tsv` columns (tab separated, header row): `pos name op shape dtype file sum min max ord nan inf srcs note`.

* `name`: the tensor name (`-` if empty). Named nodes carry the layer as suffix (`hc_mixed-12`). The many unnamed
  intermediates are `node_<n>` (n = position in the graph, stable for one graph topology) or a derived name such as
  `cache_k_l7 (view)`. **Names repeat** (`norm-3` appears 5 times in a layer, `hc_mixed-3` twice): the key of a row is
  `(pos, ord)`, `ord` = execution order of the node in that decode (0-based). The graph has 5,427 rows per position
  (5,409 nodes plus the graph inputs picked up as sources).
* `op`: `ggml_op_desc` (so `UNARY`/`GLU` ops show their function: `SILU`, `SIGMOID`, `SWIGLU`, ...), `shape`: `ne0xne1xne2xne3`
  (ne0 is the fastest dimension, so `2048x4x1x1` is 4 streams of 2048 values stored stream after stream), `dtype`: ggml type name.
* `file`: path relative to DIR, or `-` (statistics only, filtered out, quantized, empty, or an alias too big to write).
* `sum min max`: over all elements (float64 sum, printed `%.9g`; NaN/Inf are excluded and counted in `nan`, `inf`).
* `srcs`: `;`-separated names of the source tensors (weights appear by their GGUF name, e.g. `blk.7.attn_q.weight`),
  which is the way to map an unnamed node to its math. `note`: `graph_input;` for rows that are graph inputs (token ids,
  positions, the n-gram row indices, cache slot indices, selection lists), `view_of=<src>+<byte offset>;` for views,
  `alias_over_view_max_not_written;`, `not_dumped_type=<quant type>;`.
* **Alias nodes** (views, reshapes, permutes, transposes, copies, cache writes: they alias or copy data another node already
  holds; the cache writes return the whole cache) larger than `--view-max` (65,536 bytes) are indexed with statistics
  but not written. That removes the whole-cache views and cache writes and the 2 MB state copies (about 540 MB per position at `--n-ctx 4096`); the state
  after the update is in the `GATED_DELTA_NET` node (4096 x 129 floats: 4096 outputs, then the 128 x 128 x 32 new state)
  and the keys/values of the position are `Kcur-L` / `Vcur-L`.
* Zero-element views (`24576x0x1x1`, the unused rows of the recurrent-state gather at batch 1) are indexed without data.
* With `--dump-prefix` the batched graph is dumped once per prefix batch (pos = first position of the batch, the
  token dimension is in the shapes), for prefill comparisons; use `--filter` to keep it small.

Sizes and speed: a full position is 119 MB (4,410 files, with `--n-ctx 4096`); a statistics-only position adds
0.65 MB to `index.tsv` (5,427 rows). Looking at every node costs time because each node is computed on its own:
0.31 s per statistics-only position and 0.45-0.5 s with the dump, against 0.054 s per token in `oracle_logits`.

**The callback does not change the numbers**: the plain llama.cpp CPU path (no callback, adjacent nodes fused, e.g.
RMS_NORM+MUL) and the per-node path give byte-identical top-64 files for the 74-token `code` prompt
(`oracle_logits --unfused` forces the per-node order, and equals both). This is the one place where the two
paths could have differed (`ggml_backend_sched` computes node by node when `cb_eval` asks for data; the CPU backend
only fuses within one call).

## 4. oracle_logits

```
oracle_logits --tokens IDS --out DIR [--mode single|batch] [--unfused] [--topk 64]
oracle_logits --tokens PROMPT_IDS --out DIR --gen N [--prompt-mode batch|single]
```

* `single` (default): one token per `llama_process` call, outputs the top-64 at every position (`top64.tsv`, format as above).
  `batch`: `--batch` tokens per call with logits at every position (prefill graph).
* `--gen N`: the prompt is fed (default in batches), then N tokens are generated greedily (argmax, ties -> lower id),
  each fed as a single token. `gen.json`: `prompt_ids`, `generated_ids`, `generated_text`, `stop` (`length`, or `eog` when
  the model emits `<|im_end|>`/`<|endoftext|>`/... before N), `prompt_seconds`, `gen_seconds`. `top64.tsv` has the prompt's
  last position and every generated position. `meta.json` as above.

## 5. Findings and pitfalls (all reproduced by `pitfalls.sh`; output in `$RUE_LAB/oracle/pitfalls.txt`)

All runs: 74-token `code` prompt unless stated, 16 threads, box idle otherwise.

1. **How the n-gram table is found and that it is used.** `$RUE_MODEL` (`...-mtp1207-00001-of-00002.gguf`) names a
   shard 2 that does not exist; the table is `$RUE_NGRAM` = `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`. The tools pass it as the
   explicit second path of `llama_model_load_from_splits` (llama.cpp's `--ple`/`--shard` option does the same). Log proof,
   in every `run.log`: `GGUF split ...-mtp1207-00002-of-00002.gguf not found, assuming it only holds the per-layer embedding table`,
   `appended extra GGUF shard .../ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`, `tensor per_layer_token_embd.weight (size = 20752 MiB) lazy read
   enabled`, `CPU_Mapped model buffer size = 20752.42 MiB`. In the graph the table is the source of the `node_0`
   GET_ROWS (128 x 16: 16 rows chosen by the 16 int32 indices of the graph input `leaf_1`, computed on the host from the last
   3 tokens) -> `ple_embd` (2048) -> `ple_key`/`ple_value` of layer 1. Without the table the model **does not load** (`--no-ngram`: exit 2, "failed to load GGUF split"), so it cannot be silently skipped. Through the stock-name symlink chain
   (`as-stock/...-00001-of-00002.gguf`, no explicit shard) the loader finds the same table by name and the result is
   **byte-identical** to the explicit-shard run.
2. **MTP block does not alter the main logits.** `--load-mtp` loads `blk.40.nextn.*` and the block-40 layer (peak RSS +0.9 GB);
   the top-64 file (ids and 9-digit logits, 74 positions) is byte-identical to the run without it. The decode graph of the main
   model has no MTP nodes (5,409 nodes either way; the MTP graph is a separate graph type that is never built here).
3. **Two runs give identical results.** `oracle_acts` short24 run twice: all 117,965 index rows (sum/min/max to 9 digits) and
   all 26,522 data files byte-identical, full logits and top-64 identical; `oracle_logits` twice: identical.
4. **Thread count changes only the speed.** 1, 2, 4, 8, 16, 32 threads: top-64 files byte-identical in all 6 cases (74 tokens:
   9.6 s, 6.6 s, 4.7 s, 4.0 s, 4.0 s, 4.8 s); `oracle_acts` at 1 thread vs 16 threads: sum/min/max of all 117,965 node rows identical.
   (The same holds with `--no-repack`: 16 vs 3 threads identical.) 16 threads is the default; 32 is slower.
5. **The callback does not change the numbers** (see section 3): plain path, `--unfused` and `oracle_acts` give byte-identical top-64.
6. **Execution-path noise: the oracle is exact but not unique.** Same weights, same tokens, a different but legitimate
   llama.cpp CPU execution changes the output a lot, because a 40-layer MoE with hard top-8 routing amplifies rounding:
   single-token decode vs one batch of 74 (prefill graph): top-1 differs at 6 of 74 positions (8.1 %), |logsumexp diff| mean 0.38, median
   0.19, max 4.4; vs batches of 2: 10 of 74, max 4.8; vs `--no-repack` (same decode graph, only the q4_K weight layout/kernels differ):
   10 of 74 (13.5 %), max 1.7. On the 512-token mixed text: main vs batch 42 of 512 (8.2 %), main vs `--no-repack` 48 of 512 (9.4 %), |lse diff| mean
   0.21-0.23, p90 0.41-0.46, max 3.5-3.6, |logprob diff| of the top-1 token mean 0.08-0.09, max 0.7-1.0.
   Tracing one case (74 tokens, batch vs single): layer 0 agrees to 1e-7 up to `final_output-0`; `linear_attn_out-0`
   (the q4_K `ssm_out` matmul, which is repacked) already differs by 1e-3 relative at some positions, the top-8 expert set of layer 0
   is still the same, in layer 1 `ffn_moe_topk-1` picks a different expert at some positions, and the difference grows to 0.1-0.3 relative at the last layer
   (`l_last-39`). It was not determined which kernel difference is "right"; both are valid llama.cpp CPU executions. **Consequence for tests:** a correct
   engine will not reproduce the oracle's argmax at every position; compare with a statistic against the noise floor
   in `logits/mixed512/noise_floor.txt` (about 8-10 % top-1 disagreement, mean |lse diff| 0.2), and use `acts` dumps (per-node
   tolerances at position 0..3, where nothing has accumulated) for kernel-level checks. The decode oracle is the
   single-token path; for a prefill kernel use `--mode batch` / `--dump-prefix`.
7. **Vulkan is not used**: the registry sees 0 Vulkan devices (`ggml_vulkan: Found 0 Vulkan devices`), 0 of 42 layers offloaded, one backend
   (`backend_ptrs.size() = 1`), one graph split, no VRAM touched (the box showed 26 MiB used before and after).
8. **Which graph variants the CPU resolves** (`resolve_fused_ops` in every log): flash attention enabled (also "over K/V rows"),
   fused DeepSeek-V4 HC pre/comb/post enabled (that is why the nodes are `DSV4_HC_PRE` / `DSV4_HC_POST`), fused top-k mask enabled
   (`LIGHTNING_INDEXER`, `TOP_K`, `ggml_internal_top_k_rows`), direct depthwise conv enabled (`CONV_2D_DW` in the PLE layer).
   A GPU run of the same file may resolve differently and has other node shapes; node names are from the CPU graph.
9. **Campaign prompt token counts**: 74 / 119 / 7810 / 37224 reproduced exactly for code / think / edit8k / ctx40k, with the prompt
   texts built by the very `tests()` of `$RUE_LAB/bin/rue-speed` (loaded as a module; only its `CTX` directory is redirected to
   the host path, since `~` differs inside the container). No difference to explain. The `kwargs` request style (what the llama.cpp
   campaign sent) and the `reasoning_effort` style give identical ids. The prompt of "code" (effort off) ends with
   `<think></think>`, the other three with `<think>`.
10. **BOS**: none is added (`tokenizer.ggml.add_bos_token = False`, `add_eos_token = False`); the first token of a chat prompt is `<|im_start|>` (248045).
    `oracle_tok` prints `bos: 11` because `llama_vocab_bos()` returns 11 although the GGUF has no `tokenizer.ggml.bos_token_id`
    (why was not traced; it is never inserted). EOS is 248,046 (`<|im_end|>`); `<|endoftext|>` (248,044) and `<|fim_pad|>`, `<|repo_name|>`, `<|file_sep|>` are also end-of-generation tokens.
11. **Not found / limits**: the oracle is the CPU build of one commit; a different CPU (the box has AVX-512 Zen 5; `GGML_NATIVE=ON`) or a rebuilt tree
    can change the last bits (and, by item 6, flip positions). Greedy generation on the CPU is deterministic run to run; it is
    not the same text as the GPU backends would write.


## 6. Fixtures

All fixtures are made by `make_fixtures.sh` (one command, ~2 minutes when the box is idle; the exact command of every
run is also in a `COMMAND` file in its directory, with `run.log`, `wall_seconds` and `meta.json`). Peak RAM is the
process's peak resident set (`VmHWM`, in GiB), mostly the mmap'ed weights as file-backed pages (the page cache is shared and
evictable; the n-gram table is read lazily, so its 20 GiB do not appear in full); `anon` is private memory.
Total 1.1 GB.

```
tools/box sync KEY
tools/box run KEY -- 'ORACLE_INSTALL=1 bash $RUE_SRC/tools/oracle/build.sh'
tools/box run KEY -t 3000 -f tools/oracle/make_fixtures.sh
tools/box run KEY -t 3000 -f tools/oracle/pitfalls.sh        # the checks of section 5 -> $RUE_LAB/oracle/pitfalls.txt
```

| fixture | what | command (in its dir) | wall | peak RAM (anon) | size |
|---|---|---|---|---|---|
| `tok/` | the 4 campaign prompts as requests (`NAME.request.json` = `reasoning_effort` style, `NAME.kwargs.json` = llama.cpp-campaign style, `NAME.prompt.txt` = the user text), the server's prompt and ids (`NAME.request.tok.json`, `NAME.kwargs.tok.json`, `NAME.request.ids.txt` = ids separated by blanks), `counts.tsv`; effort: code `off`, think `high`, edit8k and ctx40k `low` | `make_campaign_requests.py tok`; `oracle_tok chat tok/NAME.request.json` | 0.2-0.8 s per prompt (vocab-only load) | 0.15 GiB | 2.1 MB |
| `tok/torture.*` | `torture.txt` (unicode, whitespace runs, CRLF, NBSP, ZWJ emoji, combining marks, RTL, CJK, code, numbers, special tokens inside text, 3,226 bytes) with ids and pieces: `torture.plain.tok.json` (1,358 tokens, special-token text as characters) and `torture.special.tok.json` (`--parse-special`, 1,304 tokens) | `oracle_tok text tok/torture.txt --pieces [--parse-special]` | < 1 s | 0.15 GiB | in 2.1 MB |
| `acts/short24/` | chat request `Fix this: def add(a, b): return a - b`, effort `off` (36 tokens), **first 24 tokens** (the template alone is 23 tokens, so a complete 24-token prompt has room for 1 user token; the prefix ends at `" b"`); full dumps at positions 0, 1, 2, 3, 7, 23, statistics for the other 18; top-64 at every position, full logits at the 6 full positions | `oracle_acts --tokens ids.json --full 0,1,2,3,7,23 --threads 16` | 10.8 s (load 0.5 s + 10.2 s decode) | 16.4 GiB (0.39) | 801 MB |
| `acts/long2100/` | chat request: the edit8k instruction + the first 8,889 characters of `shlex.py`, effort `low`, exactly **2,100 prompt tokens**; positions 0..2097 fed in 5 batches of 512 (with top-64 of every prefix token), positions 2098 and 2099 fed singly and dumped in full. At position 2099 the indexer scores 576 pooled-block slots (525 filled) and keeps 512 (the sparse path beyond 2,051 cached tokens: `indexer_top_k-L` is 512 of 576) | `oracle_acts --tokens ids.json --prefix 2098 --prefix-logits --batch 512 --full-last 2 --n-ctx 4096 --threads 16` | 14.0 s (prefix 12.1 s = 173 tok/s, 2 positions 1.2 s) | 19.6 GiB (1.37) | 250 MB |
| `logits/mixed512/` | `mixed512.txt` (English prose, Python, C, a table, DE/FR/ZH/JA text, arithmetic, shell; 778 tokens), first 512 ids; top-64 + logsumexp at every position, single-token path. `batch/` = same tokens as one batch of 512 (prefill graph); `norepack/` = single-token path with `--no-repack`; `noise_floor.txt` compares them to the main run (section 5, item 6) | `oracle_logits --tokens ids.json --mode single --threads 16` | 29.1 s (0.055 s/token); batch 3.5 s; norepack 30.1 s | 17.2 GiB (0.39); batch 18.1 (1.37) | 1.3 MB |
| `gen/code/`, `gen/think/` | greedy continuation, 64 tokens, of the `code` prompt (effort off) and the `think` prompt (effort high): `gen.json` (prompt ids, generated ids, text), `top64.tsv` of the last prompt position and the 63 decoded positions | `oracle_logits --tokens prompt.tok.json --gen 64 --prompt-mode batch --batch 512 --threads 16` | 4.5 s / 4.7 s | 16.5 / 16.6 GiB (0.42 / 0.44) | 352 KB |

The generated text of `gen/code` starts with `` ```python `` then a module docstring (`Thread-safe LRU cache with per-entry TTL...`);
`gen/think` starts `The user asks a design question: a job queue running GPU jobs one at a time...` (thinking text). Both stop at
the length limit (no `<|im_end|>` within 64 tokens). Their prompts are fed as a batch; the generated tokens are single-token decodes
(so they are what a decode engine would produce **from the same prompt state as a batched prefill**; feeding the prompt singly
(`--prompt-mode single`) can give a different continuation, see item 6 of section 5).


## 7. Graph node names of one single-token decode

The tables below were generated from the fixture `acts/short24` (position 23) by
`python3 tools/oracle/node_table.py $RUE_LAB/oracle/acts/short24/index.tsv 23` (the same command on any `index.tsv` and
position regenerates them; it also checks that layers of one kind have identical node sequences). They list every node of
one single-token decode **in execution order**: `#` is the row inside the layer (the `ord` of the index adds the offset), `L` is the
layer number, `(L-1)` the previous layer. `node_#` is an unnamed intermediate (`node_<n>` in the index); `leaf_#` a graph input
without a name (token/position/index arrays: the index row has `note = graph_input;`). The shape column is ggml's
`ne0 x ne1 x ne2 x ne3` of the result, ne0 contiguous. Ops of the type `VIEW`, `RESHAPE`, `PERMUTE`, `TRANSPOSE`, `CPY`, `SET_ROWS` alias or copy data,
see section 3. The definition of the maths is `src/models/qwen4exp.cpp` of the tree (`build_hc_mix`, `build_hc_combine`,
`build_layer_attn_linear`, `build_layer_attn`, `build_qsa_sel`, `build_attn_qsa`, `build_layer_ffn`, `build_ple`, `build_inp_ple`).

**Structure.** 5,427 rows = prologue (13) + 40 layers + epilogue (21) + the cache/state plumbing, with layers of three kinds:

| layers | kind | nodes | block |
|---|---|---|---|
| 0, 2, 4-6, 8-10, 12-14, 16-18, 20-22, 24-26, 28-30, 32-34, 36-38 (29 layers; layer 0 has extras, see its table) | linear attention (gated delta net, "GDN") + MoE | 131 | hc_attn -> GDN -> hc_ffn -> MoE |
| 1 | the same, preceded by the **PLE** (n-gram embedding) module | 165 | PLE -> GDN -> MoE |
| 3, 7, 11, ..., 39 (10 layers) | full attention with the QSA indexer + MoE | 139 | hc_attn -> indexer + attention -> hc_ffn -> MoE |

(30 GDN layers incl. layer 1, 10 attention layers; block 40 = MTP is not in this graph.) Every layer has the same two **hyper-connection**
(HC) modules around its two blocks, and the residual stream is `[2048, 4]` (4 streams) all the way: `l_last-L` is the output
residual of layer L (`[2048,4]`), `hc_init` the embedding repeated 4 times.

**What the recurring nodes are** (checked against the source; each is one `cb()`-named node unless stated):

* HC module (`hc_attn_*` before the token mixer, `hc_ffn_*` before the MoE): `norm-L` RMS_NORM per stream, `MUL` by the (folded 1+w)
  gamma `[2048,4]`, `hc_norm-L` (reshaped to 8192), `MUL_MAT blk.L.hc_*_down_inject.weight` (8192 -> 260), `SCALE` 1/4; rows 0..255 -> `SILU` ->
  `hc_gate-L` = `MUL_MAT hc_*_up` (256 -> 8192, shown `[2048,4]`); rows 256..259 = `hc_inject-L` (4 values); `hc_mixed-L` =
  `DSV4_HC_PRE(hc_norm, hc_gate)` = mean over the 4 streams of `hc_norm * sigmoid(hc_gate)`, a 2048 vector that is the input of the block.
  After the block: `SIGMOID(hc_inject)` -> `SCALE` 2 -> w `[4]`; `hc_combine-L` (after the token mixer) / `l_last-L` (after the MoE) =
  `DSV4_HC_POST(block_out, residual, w)` = `residual[s] + block_out * w[s]` for each stream s.
* GDN layer: `linear_attn_qkvz-L` (12,288 = 8,192 qkv + 4,096 z), conv state `cache_r_lL` (3 x 8192 f32) concatenated with the new qkv
  (`CONCAT`, 4 x 8192), `conv_output_raw-L` (`SSM_CONV` with `ssm_conv1d`, kernel 4), `conv_output_silu-L`; views `q_conv`/`k_conv` (128 x 16 each)
  and `v_conv_predelta` (128 x 32); q and k are L2-normalised (`RMS_NORM` + `SCALE`) -> `q_conv_predelta`, `k_conv_predelta`;
  `beta_alpha-L` (64 = 32 beta + 32 alpha), `beta_sigmoid`, `a_softplus` = softplus(alpha + `ssm_dt.bias`), `gate-L` = a_softplus * `ssm_a`;
  `GATED_DELTA_NET` (the unnamed `node_#`, 4096 x 129: the 128 x 32 output, then the 128 x 128 x 32 new state) with the state
  `cache_s_lL` (524,288 f32 = 128 x 128 x 32); `attn_output-L` (view of the first 4096), `norm-L` RMS over 128 per head, `MUL ssm_norm`, times `sigmoid(z)` (the
  sigmoid output gate), `final_output-L` (4096), `linear_attn_out-L` = `MUL_MAT ssm_out` (2048).
* MoE (every layer): `ffn_moe_logits-L` (256), `ffn_moe_probs-L` (softmax), `ffn_moe_argsort-L` (i32 256, descending), `ffn_moe_topk-L` (i32, the first 8),
  `ffn_moe_weights-L` (8 gathered probabilities), `..._sum`, `..._sum_clamped`, `ffn_moe_weights_norm-L` (normalised to sum 1);
  `ffn_moe_gate-L`, `ffn_moe_up-L` (`MUL_MAT_ID`, 512 x 8), `ffn_moe_swiglu-L`, `ffn_moe_down-L` (2048 x 8), `ffn_moe_weighted-L` (x weights), eight
  views summed by seven unnamed `ADD`s -> `ffn_moe_out-L`; shared expert `ffn_gate-L`, `ffn_up-L`, `ffn_swiglu-L`, `ffn_shexp-L` (2048),
  gated by `sigmoid(shared_expert_gate-L)` -> `ffn_shexp_gated-L`; `ffn_out-L` = moe_out + shexp_gated.
* Attention layer: `indexer_k_raw-L` (128), the raw key is written to `cache_idx_k_lL` together with a zero pooled half (row of 256 f16); the pooled key of
  the block of 4 cells (mean, RMS norm with `indexer.k_norm`, RoPE) is `indexer_pool_k_new-L`; `indexer_q-L` (128 x 4 heads), `indexer_k-L` (pooled keys,
  128 x n_pool), `indexer_score-L` (`LIGHTNING_INDEXER`, n_pool), `indexer_top_k-L` (`TOP_K`, i32, min(n_pool, 512) blocks of 4 cells = 2,048 cells), `indexer_sel_rows-L` (i32 cell list incl. the 3-cell tail)
  and `indexer_sel-L` / `kq_mask_qsa-L` (f16 mask) feed `FLASH_ATTN_EXT` (the unnamed `node_#`, 256 x 16); `Qcur_full-L` (8192 = 16 heads x [256 q | 256 gate]),
  `Qcur-L`/`Kcur-L` after `RMS_NORM` and RoPE, `Vcur-L` (256 x 2 kv heads); K and V are written f16 into `cache_k_lL` / `cache_v_lL`; `attn_pregate-L` (4096),
  `gate_sigmoid-L`, `attn_gated-L`, `attn_output-L` = `MUL_MAT wo` (2048).
* PLE (layer 1 only): the host computes 16 row indices from the token history (`leaf_1` at the top of the prologue: i32 x 16; `ple.ngram_size` 3 gives
  (3-1) x 8 heads) that gather 16 x 128 values from `per_layer_token_embd.weight` -> `ple_embd` (2048). In layer 1, `MUL_MAT ple_value` / `ple_key` of `ple_embd`
  (the value is repeated to 4 streams, the key per stream), `ple_gate-1` (one value per stream: sigmoid of a signed square root of the scaled dot product of the
  normed residual with the normed key), `ple_gated_value-1`, a depthwise causal conv (`CONV_2D_DW`, kernel 4) with its own state `cache_ple_r_l1` (9 x 8192 f32)
  -> `ple_conv_out-1`; the sum of both is added to the residual before layer 1's HC module.
* Epilogue: `h_nextn` (view of the last residual, 8192; what an MTP head would read), the output HC (`norm`, `hc_norm`, `hc_gate`, mean of the 4 gated streams scaled
  by 1/4) -> `result_norm` (2048), `result_output` = `MUL_MAT output.weight` (248,320 logits).

**Shapes that depend on the position.** Only the attention layers' cache views and the indexer nodes change with the number of cached cells; with `n_kv` = the cells
rounded up to a multiple of 256 and `n_pool = n_kv / 4`: the K/V views `cache_k_lL (view)` / `cache_v_lL (view)` (and their permuted views) are `256 x 2 x n_kv`
(256 cells at position 23, 2304 at position 2099); `cache_idx_k_lL` gather `128 x n_pool` and `indexer_k-L` `128 x 1 x n_pool` (64 | 576), the graph-input index
list `n_pool` i32, `indexer_score-L` `n_pool` (64 | 576), `indexer_top_k-L` `min(n_pool, 512)` (64 | 512), the lists `indexer_sel-L`, `kq_mask_qsa-L`, `indexer_sel_rows-L` `PAD256(4*min(n_pool,512)+3)`
(512 | 2304) and the pooled-block input `4 x n_pool`. Everything else has the same shape at every position (checked at positions 23 and 2099; the two index
files are in the fixtures). At a position beyond 2,051 cells the selection is a real subset (512 of the blocks), below it every block is selected.

**Differences between layers of the same kind** are only graph-input rows that appear where an input is first used (layer 3: `attn_inp_k_idxs`, `inp_pos`, the pooled-block
inputs; layer 0: `rs_s_copy`; layer 39: `out_ids` and the row-selection nodes `GET_ROWS ... out_ids`, a no-op at one output) and, in layer 0's segment, the PLE precomputation nodes that
the graph issues early (they use layer 1's weights). The tables list them as differences.

Graph of one single-token decode at position 23: 5427 nodes (graph inputs included as rows with note graph_input).
Layer kinds found by signature: 6
- layers 0: 152 nodes
- layers 1: 165 nodes
- layers 2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38: 131 nodes
- layers 3: 151 nodes
- layers 7,11,15,19,23,27,31,35: 139 nodes
- layers 39: 145 nodes

#### Prologue (before layer 0)

| # | name | op | shape (ne0 x ne1 x ne2 x ne3) | dtype | sources |
|---|------|----|-------------------------------|-------|---------|
| 0 | `leaf_#` | NONE | 16x1x1x1 | i32 | - |
| 1 | `node_#` | GET_ROWS | 128x16x1x1 | f32 | `per_layer_token_embd.weight`, `leaf_#` |
| 2 | `ple_embd` | RESHAPE | 2048x1x1x1 | f32 | `node_#` |
| 3 | `inp_tokens` | NONE | 1x1x1x1 | i32 | - |
| 4 | `model.input_embed` | GET_ROWS | 2048x1x1x1 | f32 | `token_embd.weight`, `inp_tokens` |
| 5 | `inp_mixed_tokens` | NONE | 1x1x1x1 | i32 | - |
| 6 | `node_#` | GET_ROWS | 2048x1x1x1 | f32 | `token_embd.weight`, `inp_mixed_tokens` |
| 7 | `inp_mixed_embd` | NONE | 2048x1x1x1 | f32 | - |
| 8 | `node_#` | DUP | 2048x1x1x1 | f32 | `inp_mixed_embd` |
| 9 | `inp_mixed_slots` | NONE | 1x1x1x1 | i64 | - |
| 10 | ` (view)` | SET_ROWS | 2048x1x1x1 | f32 | `node_#`, `inp_mixed_slots`, `node_#` |
| 11 | `model.input_embed (reshaped)` | RESHAPE | 2048x1x1x1 | f32 | `model.input_embed` |
| 12 | `hc_init` | REPEAT | 2048x4x1x1 | f32 | `model.input_embed (reshaped)` |

#### linear-attention (GDN) layer, as in layers 2,4,5,6,8,9,10,12,13,14,16,17,18,20,21,22,24,25,26,28,29,30,32,33,34,36,37,38  (131 nodes)

| # | name | op | shape (ne0 x ne1 x ne2 x ne3) | dtype | sources |
|---|------|----|-------------------------------|-------|---------|
| 0 | `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | `l_last-(L-1)` |
| 1 | `node_#` | MUL | 2048x4x1x1 | f32 | `norm-L`, `blk.L.hc_attn_norm.weight` |
| 2 | `hc_norm-L` | RESHAPE | 8192x1x1x1 | f32 | `node_#` |
| 3 | `hc_norm-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_norm-L` |
| 4 | `node_#` | MUL_MAT | 260x1x1x1 | f32 | `blk.L.hc_attn_down_inject.weight`, `hc_norm-L` |
| 5 | `node_#` | SCALE | 260x1x1x1 | f32 | `node_#` |
| 6 | ` (view)` | VIEW | 256x1x1x1 | f32 | `node_#` |
| 7 | `node_#` | SILU | 256x1x1x1 | f32 | ` (view)` |
| 8 | `hc_gate-L` | MUL_MAT | 8192x1x1x1 | f32 | `blk.L.hc_attn_up.weight`, `node_#` |
| 9 | `hc_gate-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_gate-L` |
| 10 | `hc_mixed-L` | DSV4_HC_PRE | 2048x1x1x1 | f32 | `hc_norm-L (reshaped)`, `hc_gate-L (reshaped)` |
| 11 | `cache_r_lL (reshaped)` | RESHAPE | 24576x1x1x1 | f32 | `cache_r_lL` |
| 12 | `cache_r_lL (reshaped) (view)` | VIEW | 0x1x1x1 | f32 | `cache_r_lL (reshaped)` |
| 13 | `cache_r_lL (reshaped) (view) (view)` | FILL | 0x1x1x1 | f32 | `cache_r_lL (reshaped) (view)` |
| 14 | `node_#` | GET_ROWS | 24576x0x1x1 | f32 | `cache_r_lL (reshaped)`, `rs_s_copy (view)` |
| 15 | ` (view)` | VIEW | 24576x0x1x1 | f32 | `node_#` |
| 16 | `cache_r_lL (reshaped) (view)` | VIEW | 24576x0x1x1 | f32 | `cache_r_lL (reshaped)` |
| 17 | `cache_r_lL (reshaped) (view) (copy of  (view))` | CPY | 24576x0x1x1 | f32 | ` (view)`, `cache_r_lL (reshaped) (view)` |
| 18 | `cache_r_lL (reshaped) (view)` | VIEW | 24576x1x1x1 | f32 | `cache_r_lL (reshaped)` |
| 19 | `node_# (view)` | VIEW | 24576x0x1x1 | f32 | `node_#` |
| 20 | `cache_r_lL (view)` | VIEW | 24576x0x1x1 | f32 | `cache_r_lL` |
| 21 | `cache_r_lL (view) (copy of node_# (view))` | CPY | 24576x0x1x1 | f32 | `node_# (view)`, `cache_r_lL (view)` |
| 22 | `conv_state_at-L` | RESHAPE | 3x8192x1x1 | f32 | `cache_r_lL (reshaped) (view)` |
| 23 | `linear_attn_qkvz-L` | MUL_MAT | 12288x1x1x1 | f32 | `blk.L.attn_qkv_gate.weight`, `hc_mixed-L` |
| 24 | `linear_attn_qkv_mixed-L` | VIEW | 8192x1x1x1 | f32 | `linear_attn_qkvz-L` |
| 25 | `linear_attn_qkv_mixed-L (transposed)` | TRANSPOSE | 1x8192x1x1 | f32 | `linear_attn_qkv_mixed-L` |
| 26 | `node_#` | CONCAT | 4x8192x1x1 | f32 | `conv_state_at-L`, `linear_attn_qkv_mixed-L (transposed)` |
| 27 | ` (view)` | VIEW | 3x8192x1x1 | f32 | `node_#` |
| 28 | `cache_r_lL (view)` | VIEW | 24576x1x1x1 | f32 | `cache_r_lL` |
| 29 | `cache_r_lL (view) (copy of  (view))` | CPY | 24576x1x1x1 | f32 | ` (view)`, `cache_r_lL (view)` |
| 30 | `cache_s_lL (reshaped)` | RESHAPE | 524288x1x1x1 | f32 | `cache_s_lL` |
| 31 | `cache_s_lL (reshaped) (view)` | VIEW | 0x1x1x1 | f32 | `cache_s_lL (reshaped)` |
| 32 | `cache_s_lL (reshaped) (view) (view)` | FILL | 0x1x1x1 | f32 | `cache_s_lL (reshaped) (view)` |
| 33 | `node_#` | GET_ROWS | 524288x0x1x1 | f32 | `cache_s_lL (reshaped)`, `rs_s_copy (view)` |
| 34 | ` (view)` | VIEW | 524288x0x1x1 | f32 | `node_#` |
| 35 | `cache_s_lL (reshaped) (view)` | VIEW | 524288x0x1x1 | f32 | `cache_s_lL (reshaped)` |
| 36 | `cache_s_lL (reshaped) (view) (copy of  (view))` | CPY | 524288x0x1x1 | f32 | ` (view)`, `cache_s_lL (reshaped) (view)` |
| 37 | `cache_s_lL (reshaped) (view)` | VIEW | 524288x1x1x1 | f32 | `cache_s_lL (reshaped)` |
| 38 | `node_# (view)` | VIEW | 524288x0x1x1 | f32 | `node_#` |
| 39 | `cache_s_lL (view)` | VIEW | 524288x0x1x1 | f32 | `cache_s_lL` |
| 40 | `cache_s_lL (view) (copy of node_# (view))` | CPY | 524288x0x1x1 | f32 | `node_# (view)`, `cache_s_lL (view)` |
| 41 | `conv_output_raw-L` | SSM_CONV | 8192x1x1x1 | f32 | `node_#`, `blk.L.ssm_conv1d.weight` |
| 42 | `conv_output_silu-L` | SILU | 8192x1x1x1 | f32 | `conv_output_raw-L` |
| 43 | `q_conv-L` | VIEW | 128x16x1x1 | f32 | `conv_output_silu-L` |
| 44 | `node_#` | RMS_NORM | 128x16x1x1 | f32 | `q_conv-L` |
| 45 | `q_conv_predelta-L` | SCALE | 128x16x1x1 | f32 | `node_#` |
| 46 | `k_conv-L` | VIEW | 128x16x1x1 | f32 | `conv_output_silu-L` |
| 47 | `node_#` | RMS_NORM | 128x16x1x1 | f32 | `k_conv-L` |
| 48 | `k_conv_predelta-L` | SCALE | 128x16x1x1 | f32 | `node_#` |
| 49 | `v_conv_predelta-L` | VIEW | 128x32x1x1 | f32 | `conv_output_silu-L` |
| 50 | `beta_alpha-L` | MUL_MAT | 64x1x1x1 | f32 | `blk.L.ssm_beta_alpha.weight`, `hc_mixed-L` |
| 51 | `alpha-L` | VIEW | 32x1x1x1 | f32 | `beta_alpha-L` |
| 52 | `node_#` | ADD | 32x1x1x1 | f32 | `alpha-L`, `blk.L.ssm_dt.bias` |
| 53 | `a_softplus-L` | SOFTPLUS | 32x1x1x1 | f32 | `node_#` |
| 54 | `gate-L` | MUL | 32x1x1x1 | f32 | `a_softplus-L`, `blk.L.ssm_a` |
| 55 | `gate-L (reshaped)` | RESHAPE | 1x32x1x1 | f32 | `gate-L` |
| 56 | `beta-L` | VIEW | 1x32x1x1 | f32 | `beta_alpha-L` |
| 57 | `beta_sigmoid-L` | SIGMOID | 1x32x1x1 | f32 | `beta-L` |
| 58 | `state_predelta-L` | RESHAPE | 128x128x32x1 | f32 | `cache_s_lL (reshaped) (view)` |
| 59 | `node_#` | GATED_DELTA_NET | 4096x129x1x1 | f32 | `q_conv_predelta-L`, `k_conv_predelta-L`, `v_conv_predelta-L`, `gate-L (reshaped)`, `beta_sigmoid-L`, `state_predelta-L` |
| 60 | `new_state-L` | VIEW | 128x128x32x1 | f32 | `node_#` |
| 61 | `cache_s_lL (view)` | VIEW | 524288x1x1x1 | f32 | `cache_s_lL` |
| 62 | `cache_s_lL (view) (copy of new_state-L)` | CPY | 524288x1x1x1 | f32 | `new_state-L`, `cache_s_lL (view)` |
| 63 | `attn_output-L` | VIEW | 128x32x1x1 | f32 | `node_#` |
| 64 | `norm-L` | RMS_NORM | 128x32x1x1 | f32 | `attn_output-L` |
| 65 | `node_#` | MUL | 128x32x1x1 | f32 | `norm-L`, `blk.L.ssm_norm.weight` |
| 66 | `z-L` | VIEW | 4096x1x1x1 | f32 | `linear_attn_qkvz-L` |
| 67 | `z-L (view)` | VIEW | 128x32x1x1 | f32 | `z-L` |
| 68 | `node_#` | SIGMOID | 128x32x1x1 | f32 | `z-L (view)` |
| 69 | `node_#` | MUL | 128x32x1x1 | f32 | `node_#`, `node_#` |
| 70 | `final_output-L` | RESHAPE | 4096x1x1x1 | f32 | `node_#` |
| 71 | `linear_attn_out-L` | MUL_MAT | 2048x1x1x1 | f32 | `blk.L.ssm_out.weight`, `final_output-L` |
| 72 | `hc_inject-L` | VIEW | 4x1x1x1 | f32 | `node_#` |
| 73 | `node_#` | SIGMOID | 4x1x1x1 | f32 | `hc_inject-L` |
| 74 | `node_#` | SCALE | 4x1x1x1 | f32 | `node_#` |
| 75 | `hc_combine-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | `linear_attn_out-L`, `l_last-(L-1)`, `node_#` |
| 76 | `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | `hc_combine-L` |
| 77 | `node_#` | MUL | 2048x4x1x1 | f32 | `norm-L`, `blk.L.hc_ffn_norm.weight` |
| 78 | `hc_norm-L` | RESHAPE | 8192x1x1x1 | f32 | `node_#` |
| 79 | `hc_norm-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_norm-L` |
| 80 | `node_#` | MUL_MAT | 260x1x1x1 | f32 | `blk.L.hc_ffn_down_inject.weight`, `hc_norm-L` |
| 81 | `node_#` | SCALE | 260x1x1x1 | f32 | `node_#` |
| 82 | ` (view)` | VIEW | 256x1x1x1 | f32 | `node_#` |
| 83 | `node_#` | SILU | 256x1x1x1 | f32 | ` (view)` |
| 84 | `hc_gate-L` | MUL_MAT | 8192x1x1x1 | f32 | `blk.L.hc_ffn_up.weight`, `node_#` |
| 85 | `hc_gate-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_gate-L` |
| 86 | `hc_mixed-L` | DSV4_HC_PRE | 2048x1x1x1 | f32 | `hc_norm-L (reshaped)`, `hc_gate-L (reshaped)` |
| 87 | `ffn_moe_logits-L` | MUL_MAT | 256x1x1x1 | f32 | `blk.L.ffn_gate_inp.weight`, `hc_mixed-L` |
| 88 | `ffn_moe_probs-L` | SOFT_MAX | 256x1x1x1 | f32 | `ffn_moe_logits-L` |
| 89 | `ffn_moe_probs-L (reshaped)` | RESHAPE | 1x256x1x1 | f32 | `ffn_moe_probs-L` |
| 90 | `ffn_moe_argsort-L` | ARGSORT | 256x1x1x1 | i32 | `ffn_moe_probs-L` |
| 91 | `ffn_moe_topk-L` | VIEW | 8x1x1x1 | i32 | `ffn_moe_argsort-L` |
| 92 | `ffn_moe_weights-L` | GET_ROWS | 1x8x1x1 | f32 | `ffn_moe_probs-L (reshaped)`, `ffn_moe_topk-L` |
| 93 | `ffn_moe_weights-L (reshaped)` | RESHAPE | 8x1x1x1 | f32 | `ffn_moe_weights-L` |
| 94 | `ffn_moe_weights_sum-L` | SUM_ROWS | 1x1x1x1 | f32 | `ffn_moe_weights-L (reshaped)` |
| 95 | `ffn_moe_weights_sum_clamped-L` | CLAMP | 1x1x1x1 | f32 | `ffn_moe_weights_sum-L` |
| 96 | `ffn_moe_weights_norm-L` | DIV | 8x1x1x1 | f32 | `ffn_moe_weights-L (reshaped)`, `ffn_moe_weights_sum_clamped-L` |
| 97 | `ffn_moe_weights_norm-L (reshaped)` | RESHAPE | 1x8x1x1 | f32 | `ffn_moe_weights_norm-L` |
| 98 | `hc_mixed-L (reshaped)` | RESHAPE | 2048x1x1x1 | f32 | `hc_mixed-L` |
| 99 | `ffn_moe_gate-L` | MUL_MAT_ID | 512x8x1x1 | f32 | `blk.L.ffn_gate_exps.weight`, `hc_mixed-L (reshaped)`, `ffn_moe_topk-L` |
| 100 | `ffn_moe_up-L` | MUL_MAT_ID | 512x8x1x1 | f32 | `blk.L.ffn_up_exps.weight`, `hc_mixed-L (reshaped)`, `ffn_moe_topk-L` |
| 101 | `ffn_moe_swiglu-L` | SWIGLU | 512x8x1x1 | f32 | `ffn_moe_gate-L`, `ffn_moe_up-L` |
| 102 | `ffn_moe_down-L` | MUL_MAT_ID | 2048x8x1x1 | f32 | `blk.L.ffn_down_exps.weight`, `ffn_moe_swiglu-L`, `ffn_moe_topk-L` |
| 103 | `ffn_moe_weighted-L` | MUL | 2048x8x1x1 | f32 | `ffn_moe_down-L`, `ffn_moe_weights_norm-L (reshaped)` |
| 104 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 105 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 106 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 107 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 108 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 109 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 110 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 111 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 112 | `node_#` | ADD | 2048x1x1x1 | f32 | `ffn_moe_weighted-L (view)`, `ffn_moe_weighted-L (view)` |
| 113 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 114 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 115 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 116 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 117 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 118 | `ffn_moe_out-L` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 119 | `ffn_gate-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.ffn_gate_shexp.weight`, `hc_mixed-L` |
| 120 | `ffn_up-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.ffn_up_shexp.weight`, `hc_mixed-L` |
| 121 | `ffn_swiglu-L` | SWIGLU | 512x1x1x1 | f32 | `ffn_gate-L`, `ffn_up-L` |
| 122 | `ffn_shexp-L` | MUL_MAT | 2048x1x1x1 | f32 | `blk.L.ffn_down_shexp.weight`, `ffn_swiglu-L` |
| 123 | `shared_expert_gate-L` | MUL_MAT | 1x1x1x1 | f32 | `blk.L.ffn_gate_inp_shexp.weight`, `hc_mixed-L` |
| 124 | `shared_expert_gate_sigmoid-L` | SIGMOID | 1x1x1x1 | f32 | `shared_expert_gate-L` |
| 125 | `ffn_shexp_gated-L` | MUL | 2048x1x1x1 | f32 | `ffn_shexp-L`, `shared_expert_gate_sigmoid-L` |
| 126 | `ffn_out-L` | ADD | 2048x1x1x1 | f32 | `ffn_moe_out-L`, `ffn_shexp_gated-L` |
| 127 | `hc_inject-L` | VIEW | 4x1x1x1 | f32 | `node_#` |
| 128 | `node_#` | SIGMOID | 4x1x1x1 | f32 | `hc_inject-L` |
| 129 | `node_#` | SCALE | 4x1x1x1 | f32 | `node_#` |
| 130 | `l_last-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | `ffn_out-L`, `hc_combine-L`, `node_#` |

#### Layers 0: difference from the table above

- replace: base rows 0..0 -> these rows:
  - `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | sources hc_init
- insert: base rows 14..13 -> these rows:
  - `rs_s_copy` | NONE | 1x1x1x1 | i32 | sources -
  - `rs_s_copy (view)` | VIEW | 0x1x1x1 | i32 | sources rs_s_copy
- replace: base rows 75..75 -> these rows:
  - `hc_combine-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | sources linear_attn_out-L;hc_init;node_#
- insert: base rows 119..118 -> these rows:
  - `cache_ple_r_l1 (reshaped)` | RESHAPE | 73728x1x1x1 | f32 | sources cache_ple_r_l1
  - `cache_ple_r_l1 (reshaped) (view)` | VIEW | 0x1x1x1 | f32 | sources cache_ple_r_l1 (reshaped)
  - `cache_ple_r_l1 (reshaped) (view) (view)` | FILL | 0x1x1x1 | f32 | sources cache_ple_r_l1 (reshaped) (view)
  - `node_#` | GET_ROWS | 73728x0x1x1 | f32 | sources cache_ple_r_l1 (reshaped);rs_s_copy (view)
  - ` (view)` | VIEW | 73728x0x1x1 | f32 | sources node_#
  - `cache_ple_r_l1 (reshaped) (view)` | VIEW | 73728x0x1x1 | f32 | sources cache_ple_r_l1 (reshaped)
  - `cache_ple_r_l1 (reshaped) (view) (copy of  (view))` | CPY | 73728x0x1x1 | f32 | sources  (view);cache_ple_r_l1 (reshaped) (view)
  - `cache_ple_r_l1 (reshaped) (view)` | VIEW | 73728x1x1x1 | f32 | sources cache_ple_r_l1 (reshaped)
  - `node_# (view)` | VIEW | 73728x0x1x1 | f32 | sources node_#
  - `cache_ple_r_l1 (view)` | VIEW | 73728x0x1x1 | f32 | sources cache_ple_r_l1
  - `cache_ple_r_l1 (view) (copy of node_# (view))` | CPY | 73728x0x1x1 | f32 | sources node_# (view);cache_ple_r_l1 (view)
  - `conv_state_at-1` | RESHAPE | 9x8192x1x1 | f32 | sources cache_ple_r_l1 (reshaped) (view)
  - `node_#` | MUL_MAT | 2048x1x1x1 | f32 | sources blk.L.ple_value.weight;ple_embd
  - ` (reshaped)` | RESHAPE | 2048x1x1x1 | f32 | sources node_#
  - `node_#` | REPEAT | 2048x4x1x1 | f32 | sources  (reshaped)
  - `node_#` | MUL_MAT | 8192x1x1x1 | f32 | sources blk.L.ple_key.weight;ple_embd
  - ` (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | sources node_#
  - `node_#` | RMS_NORM | 2048x4x1x1 | f32 | sources  (reshaped)
  - `node_#` | MUL | 2048x4x1x1 | f32 | sources node_#;blk.L.ple_norm_key.weight

#### Layers 1: difference from the table above

- replace: base rows 0..0 -> these rows:
  - `l_last-(L-1) (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | sources l_last-(L-1)
  - `node_#` | RMS_NORM | 2048x4x1x1 | f32 | sources l_last-(L-1) (reshaped)
  - `node_#` | MUL | 2048x4x1x1 | f32 | sources node_#;blk.L.ple_norm_query.weight
  - `node_#` | MUL | 2048x4x1x1 | f32 | sources node_#;node_#
  - `node_#` | SUM_ROWS | 1x4x1x1 | f32 | sources node_#
  - `node_#` | SCALE | 1x4x1x1 | f32 | sources node_#
  - `node_#` | SGN | 1x4x1x1 | f32 | sources node_#
  - `node_#` | ABS | 1x4x1x1 | f32 | sources node_#
  - `node_#` | CLAMP | 1x4x1x1 | f32 | sources node_#
  - `node_#` | SQRT | 1x4x1x1 | f32 | sources node_#
  - `node_#` | MUL | 1x4x1x1 | f32 | sources node_#;node_#
  - `ple_gate-L` | SIGMOID | 1x4x1x1 | f32 | sources node_#
  - `ple_gated_value-L` | MUL | 2048x4x1x1 | f32 | sources node_#;ple_gate-L
  - `ple_gated_value-L (reshaped)` | RESHAPE | 8192x1x1x1 | f32 | sources ple_gated_value-L
  - `ple_gated_value-L (reshaped) (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | sources ple_gated_value-L (reshaped)
  - `node_#` | RMS_NORM | 2048x4x1x1 | f32 | sources ple_gated_value-L (reshaped) (reshaped)
  - `node_#` | MUL | 2048x4x1x1 | f32 | sources node_#;blk.L.ple_norm_conv.weight
  - ` (reshaped)` | RESHAPE | 8192x1x1x1 | f32 | sources node_#
  - ` (reshaped) (reshaped)` | RESHAPE | 8192x1x1x1 | f32 | sources  (reshaped)
  - ` (reshaped) (reshaped) (transposed)` | TRANSPOSE | 1x8192x1x1 | f32 | sources  (reshaped) (reshaped)
  - `node_#` | CONCAT | 10x8192x1x1 | f32 | sources conv_state_at-L; (reshaped) (reshaped) (transposed)
  - ` (view)` | VIEW | 9x8192x1x1 | f32 | sources node_#
  - `cache_ple_r_lL (view)` | VIEW | 73728x1x1x1 | f32 | sources cache_ple_r_lL
  - `cache_ple_r_lL (view) (copy of  (view))` | CPY | 73728x1x1x1 | f32 | sources  (view);cache_ple_r_lL (view)
  - `blk.L.ple_conv1d.weight (reshaped)` | RESHAPE | 4x1x1x8192 | bf16 | sources blk.L.ple_conv1d.weight
  - `node_# (reshaped)` | RESHAPE | 10x1x8192x1 | f32 | sources node_#
  - `node_#` | CONV_2D_DW | 1x1x8192x1 | f32 | sources blk.L.ple_conv1d.weight (reshaped);node_# (reshaped)
  - ` (reshaped)` | RESHAPE | 1x8192x1x1 | f32 | sources node_#
  - ` (reshaped) (transposed)` | TRANSPOSE | 8192x1x1x1 | f32 | sources  (reshaped)
  - ` (reshaped) (transposed) (cont)` | CONT | 8192x1x1x1 | f32 | sources  (reshaped) (transposed)
  - `node_#` | SILU | 8192x1x1x1 | f32 | sources  (reshaped) (transposed) (cont)
  - `ple_conv_out-L` | RESHAPE | 2048x4x1x1 | f32 | sources node_#
  - `node_#` | ADD | 2048x4x1x1 | f32 | sources ple_gated_value-L;ple_conv_out-L
  - `node_#` | ADD | 2048x4x1x1 | f32 | sources l_last-(L-1);node_#
  - `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | sources node_#
- replace: base rows 75..75 -> these rows:
  - `hc_combine-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | sources linear_attn_out-L;node_#;node_#

#### full-attention (QSA) layer, as in layers 7,11,15,19,23,27,31,35  (139 nodes)

| # | name | op | shape (ne0 x ne1 x ne2 x ne3) | dtype | sources |
|---|------|----|-------------------------------|-------|---------|
| 0 | `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | `l_last-(L-1)` |
| 1 | `node_#` | MUL | 2048x4x1x1 | f32 | `norm-L`, `blk.L.hc_attn_norm.weight` |
| 2 | `hc_norm-L` | RESHAPE | 8192x1x1x1 | f32 | `node_#` |
| 3 | `hc_norm-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_norm-L` |
| 4 | `node_#` | MUL_MAT | 260x1x1x1 | f32 | `blk.L.hc_attn_down_inject.weight`, `hc_norm-L` |
| 5 | `node_#` | SCALE | 260x1x1x1 | f32 | `node_#` |
| 6 | ` (view)` | VIEW | 256x1x1x1 | f32 | `node_#` |
| 7 | `node_#` | SILU | 256x1x1x1 | f32 | ` (view)` |
| 8 | `hc_gate-L` | MUL_MAT | 8192x1x1x1 | f32 | `blk.L.hc_attn_up.weight`, `node_#` |
| 9 | `hc_gate-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_gate-L` |
| 10 | `hc_mixed-L` | DSV4_HC_PRE | 2048x1x1x1 | f32 | `hc_norm-L (reshaped)`, `hc_gate-L (reshaped)` |
| 11 | `indexer_k_raw-L` | MUL_MAT | 128x1x1x1 | f32 | `blk.L.indexer.k_proj.weight`, `hc_mixed-L` |
| 12 | `node_#` | FILL | 128x1x1x1 | f32 | `leaf_#` |
| 13 | `node_#` | CONCAT | 256x1x1x1 | f32 | `indexer_k_raw-L`, `node_#` |
| 14 | ` (reshaped)` | RESHAPE | 256x1x1x1 | f32 | `node_#` |
| 15 | ` (reshaped) (view)` | VIEW | 256x1x1x1 | f32 | ` (reshaped)` |
| 16 | `cache_idx_k_lL (view)` | SET_ROWS | 256x4096x1x1 | f16 | ` (reshaped) (view)`, `attn_inp_k_idxs`, `cache_idx_k_lL` |
| 17 | `cache_idx_k_lL (view)` | VIEW | 128x4096x1x1 | f16 | `cache_idx_k_lL` |
| 18 | `node_#` | GET_ROWS | 128x4x1x1 | f32 | `cache_idx_k_lL (view)`, ` (reshaped)` |
| 19 | ` (reshaped)` | RESHAPE | 128x4x1x1 | f32 | `node_#` |
| 20 | ` (reshaped) (view)` | VIEW | 128x1x1x1 | f32 | ` (reshaped)` |
| 21 | ` (reshaped) (view) (cont)` | CONT | 128x1x1x1 | f32 | ` (reshaped) (view)` |
| 22 | ` (reshaped) (view)` | VIEW | 128x1x1x1 | f32 | ` (reshaped)` |
| 23 | `node_#` | ADD | 128x1x1x1 | f32 | ` (reshaped) (view) (cont)`, ` (reshaped) (view)` |
| 24 | ` (reshaped) (view)` | VIEW | 128x1x1x1 | f32 | ` (reshaped)` |
| 25 | `node_#` | ADD | 128x1x1x1 | f32 | `node_#`, ` (reshaped) (view)` |
| 26 | ` (reshaped) (view)` | VIEW | 128x1x1x1 | f32 | ` (reshaped)` |
| 27 | `node_#` | ADD | 128x1x1x1 | f32 | `node_#`, ` (reshaped) (view)` |
| 28 | `node_#` | SCALE | 128x1x1x1 | f32 | `node_#` |
| 29 | `norm-L` | RMS_NORM | 128x1x1x1 | f32 | `node_#` |
| 30 | `node_#` | MUL | 128x1x1x1 | f32 | `norm-L`, `blk.L.indexer.k_norm.weight` |
| 31 | ` (reshaped)` | RESHAPE | 128x1x1x1 | f32 | `node_#` |
| 32 | `node_#` | ROPE | 128x1x1x1 | f32 | ` (reshaped)`, `leaf_#` |
| 33 | `indexer_pool_k_new-L` | RESHAPE | 128x1x1x1 | f32 | `node_#` |
| 34 | `cache_idx_k_lL (view)` | VIEW | 128x4096x1x1 | f16 | `cache_idx_k_lL` |
| 35 | `cache_idx_k_lL (view) (view)` | SET_ROWS | 128x4096x1x1 | f16 | `indexer_pool_k_new-L`, `leaf_#`, `cache_idx_k_lL (view)` |
| 36 | `Qcur_full-L` | MUL_MAT | 8192x1x1x1 | f32 | `blk.L.attn_q.weight`, `hc_mixed-L` |
| 37 | `Qcur_reshaped-L` | VIEW | 256x16x1x1 | f32 | `Qcur_full-L` |
| 38 | `norm-L` | RMS_NORM | 256x16x1x1 | f32 | `Qcur_reshaped-L` |
| 39 | `Qcur_normed-L` | MUL | 256x16x1x1 | f32 | `norm-L`, `blk.L.attn_q_norm.weight` |
| 40 | `Qcur-L` | ROPE | 256x16x1x1 | f32 | `Qcur_normed-L`, `inp_pos` |
| 41 | `Vcur-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.attn_v.weight`, `hc_mixed-L` |
| 42 | `Vcur-L` | RESHAPE | 256x2x1x1 | f32 | `Vcur-L` |
| 43 | `Kcur-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.attn_k.weight`, `hc_mixed-L` |
| 44 | `Kcur-L (reshaped)` | RESHAPE | 256x2x1x1 | f32 | `Kcur-L` |
| 45 | `norm-L` | RMS_NORM | 256x2x1x1 | f32 | `Kcur-L (reshaped)` |
| 46 | `Kcur_normed-L` | MUL | 256x2x1x1 | f32 | `norm-L`, `blk.L.attn_k_norm.weight` |
| 47 | `Kcur-L` | ROPE | 256x2x1x1 | f32 | `Kcur_normed-L`, `inp_pos` |
| 48 | `Kcur-L (view)` | VIEW | 512x1x1x1 | f32 | `Kcur-L` |
| 49 | `cache_k_lL (view)` | SET_ROWS | 512x4096x1x1 | f16 | `Kcur-L (view)`, `attn_inp_k_idxs`, `cache_k_lL` |
| 50 | `Vcur-L (view)` | VIEW | 512x1x1x1 | f32 | `Vcur-L` |
| 51 | `cache_v_lL (view)` | SET_ROWS | 512x4096x1x1 | f16 | `Vcur-L (view)`, `attn_inp_v_idxs`, `cache_v_lL` |
| 52 | `q_qsa-L` | PAD | 256x16x1x1 | f32 | `Qcur-L` |
| 53 | `q_qsa-L (view)` | VIEW | 256x16x1x1 | f32 | `q_qsa-L` |
| 54 | `q_qsa-L (view) (permuted)` | PERMUTE | 256x1x16x1 | f32 | `q_qsa-L (view)` |
| 55 | `cache_k_lL (view)` | VIEW | 256x2x256x1 | f16 | `cache_k_lL` |
| 56 | `cache_k_lL (view) (permuted)` | PERMUTE | 256x256x2x1 | f16 | `cache_k_lL (view)` |
| 57 | `cache_v_lL (view)` | VIEW | 256x2x256x1 | f16 | `cache_v_lL` |
| 58 | `cache_v_lL (view) (permuted)` | PERMUTE | 256x256x2x1 | f16 | `cache_v_lL (view)` |
| 59 | `node_#` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.indexer.q_proj.weight`, `hc_mixed-L` |
| 60 | ` (reshaped)` | RESHAPE | 128x4x1x1 | f32 | `node_#` |
| 61 | `norm-L` | RMS_NORM | 128x4x1x1 | f32 | ` (reshaped)` |
| 62 | `node_#` | MUL | 128x4x1x1 | f32 | `norm-L`, `blk.L.indexer.q_norm.weight` |
| 63 | `indexer_q-L` | ROPE | 128x4x1x1 | f32 | `node_#`, `inp_pos` |
| 64 | `node_#` | GET_ROWS | 128x64x1x1 | f32 | `cache_idx_k_lL (view)`, `leaf_#` |
| 65 | `indexer_k-L` | RESHAPE | 128x1x64x1 | f32 | `node_#` |
| 66 | `node_#` | FILL | 4x1x1x1 | f32 | `leaf_#` |
| 67 | `indexer_score-L` | LIGHTNING_INDEXER | 64x1x1x1 | f32 | `indexer_q-L`, `indexer_k-L`, `node_#`, `leaf_#` |
| 68 | `indexer_top_k-L` | TOP_K | 64x1x1x1 | i32 | `indexer_score-L` |
| 69 | `indexer_sel-L` | ggml_internal_top_k_rows | 512x1x1x1 | f16 | `indexer_top_k-L`, `indexer_score-L`, `leaf_#`, `leaf_#` |
| 70 | `kq_mask_qsa-L` | RESHAPE | 512x1x1x1 | f16 | `indexer_sel-L` |
| 71 | `indexer_sel_rows-L` | ggml_internal_top_k_rows | 512x1x1x1 | i32 | `indexer_top_k-L`, `indexer_score-L`, `leaf_#`, `leaf_#` |
| 72 | `node_#` | FLASH_ATTN_EXT | 256x16x1x1 | f32 | `q_qsa-L (view) (permuted)`, `cache_k_lL (view) (permuted)`, `cache_v_lL (view) (permuted)`, `kq_mask_qsa-L`, `indexer_sel_rows-L` |
| 73 | ` (reshaped)` | RESHAPE | 4096x1x1x1 | f32 | `node_#` |
| 74 | `attn_pregate-L` | VIEW | 4096x1x1x1 | f32 | ` (reshaped)` |
| 75 | `Qcur_full-L (view)` | VIEW | 256x16x1x1 | f32 | `Qcur_full-L` |
| 76 | `gate_reshaped-L` | CONT | 4096x1x1x1 | f32 | `Qcur_full-L (view)` |
| 77 | `gate_sigmoid-L` | SIGMOID | 4096x1x1x1 | f32 | `gate_reshaped-L` |
| 78 | `attn_gated-L` | MUL | 4096x1x1x1 | f32 | `attn_pregate-L`, `gate_sigmoid-L` |
| 79 | `attn_output-L` | MUL_MAT | 2048x1x1x1 | f32 | `blk.L.attn_output.weight`, `attn_gated-L` |
| 80 | `hc_inject-L` | VIEW | 4x1x1x1 | f32 | `node_#` |
| 81 | `node_#` | SIGMOID | 4x1x1x1 | f32 | `hc_inject-L` |
| 82 | `node_#` | SCALE | 4x1x1x1 | f32 | `node_#` |
| 83 | `hc_combine-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | `attn_output-L`, `l_last-(L-1)`, `node_#` |
| 84 | `norm-L` | RMS_NORM | 2048x4x1x1 | f32 | `hc_combine-L` |
| 85 | `node_#` | MUL | 2048x4x1x1 | f32 | `norm-L`, `blk.L.hc_ffn_norm.weight` |
| 86 | `hc_norm-L` | RESHAPE | 8192x1x1x1 | f32 | `node_#` |
| 87 | `hc_norm-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_norm-L` |
| 88 | `node_#` | MUL_MAT | 260x1x1x1 | f32 | `blk.L.hc_ffn_down_inject.weight`, `hc_norm-L` |
| 89 | `node_#` | SCALE | 260x1x1x1 | f32 | `node_#` |
| 90 | ` (view)` | VIEW | 256x1x1x1 | f32 | `node_#` |
| 91 | `node_#` | SILU | 256x1x1x1 | f32 | ` (view)` |
| 92 | `hc_gate-L` | MUL_MAT | 8192x1x1x1 | f32 | `blk.L.hc_ffn_up.weight`, `node_#` |
| 93 | `hc_gate-L (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `hc_gate-L` |
| 94 | `hc_mixed-L` | DSV4_HC_PRE | 2048x1x1x1 | f32 | `hc_norm-L (reshaped)`, `hc_gate-L (reshaped)` |
| 95 | `ffn_moe_logits-L` | MUL_MAT | 256x1x1x1 | f32 | `blk.L.ffn_gate_inp.weight`, `hc_mixed-L` |
| 96 | `ffn_moe_probs-L` | SOFT_MAX | 256x1x1x1 | f32 | `ffn_moe_logits-L` |
| 97 | `ffn_moe_probs-L (reshaped)` | RESHAPE | 1x256x1x1 | f32 | `ffn_moe_probs-L` |
| 98 | `ffn_moe_argsort-L` | ARGSORT | 256x1x1x1 | i32 | `ffn_moe_probs-L` |
| 99 | `ffn_moe_topk-L` | VIEW | 8x1x1x1 | i32 | `ffn_moe_argsort-L` |
| 100 | `ffn_moe_weights-L` | GET_ROWS | 1x8x1x1 | f32 | `ffn_moe_probs-L (reshaped)`, `ffn_moe_topk-L` |
| 101 | `ffn_moe_weights-L (reshaped)` | RESHAPE | 8x1x1x1 | f32 | `ffn_moe_weights-L` |
| 102 | `ffn_moe_weights_sum-L` | SUM_ROWS | 1x1x1x1 | f32 | `ffn_moe_weights-L (reshaped)` |
| 103 | `ffn_moe_weights_sum_clamped-L` | CLAMP | 1x1x1x1 | f32 | `ffn_moe_weights_sum-L` |
| 104 | `ffn_moe_weights_norm-L` | DIV | 8x1x1x1 | f32 | `ffn_moe_weights-L (reshaped)`, `ffn_moe_weights_sum_clamped-L` |
| 105 | `ffn_moe_weights_norm-L (reshaped)` | RESHAPE | 1x8x1x1 | f32 | `ffn_moe_weights_norm-L` |
| 106 | `hc_mixed-L (reshaped)` | RESHAPE | 2048x1x1x1 | f32 | `hc_mixed-L` |
| 107 | `ffn_moe_gate-L` | MUL_MAT_ID | 512x8x1x1 | f32 | `blk.L.ffn_gate_exps.weight`, `hc_mixed-L (reshaped)`, `ffn_moe_topk-L` |
| 108 | `ffn_moe_up-L` | MUL_MAT_ID | 512x8x1x1 | f32 | `blk.L.ffn_up_exps.weight`, `hc_mixed-L (reshaped)`, `ffn_moe_topk-L` |
| 109 | `ffn_moe_swiglu-L` | SWIGLU | 512x8x1x1 | f32 | `ffn_moe_gate-L`, `ffn_moe_up-L` |
| 110 | `ffn_moe_down-L` | MUL_MAT_ID | 2048x8x1x1 | f32 | `blk.L.ffn_down_exps.weight`, `ffn_moe_swiglu-L`, `ffn_moe_topk-L` |
| 111 | `ffn_moe_weighted-L` | MUL | 2048x8x1x1 | f32 | `ffn_moe_down-L`, `ffn_moe_weights_norm-L (reshaped)` |
| 112 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 113 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 114 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 115 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 116 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 117 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 118 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 119 | `ffn_moe_weighted-L (view)` | VIEW | 2048x1x1x1 | f32 | `ffn_moe_weighted-L` |
| 120 | `node_#` | ADD | 2048x1x1x1 | f32 | `ffn_moe_weighted-L (view)`, `ffn_moe_weighted-L (view)` |
| 121 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 122 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 123 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 124 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 125 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 126 | `ffn_moe_out-L` | ADD | 2048x1x1x1 | f32 | `node_#`, `ffn_moe_weighted-L (view)` |
| 127 | `ffn_gate-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.ffn_gate_shexp.weight`, `hc_mixed-L` |
| 128 | `ffn_up-L` | MUL_MAT | 512x1x1x1 | f32 | `blk.L.ffn_up_shexp.weight`, `hc_mixed-L` |
| 129 | `ffn_swiglu-L` | SWIGLU | 512x1x1x1 | f32 | `ffn_gate-L`, `ffn_up-L` |
| 130 | `ffn_shexp-L` | MUL_MAT | 2048x1x1x1 | f32 | `blk.L.ffn_down_shexp.weight`, `ffn_swiglu-L` |
| 131 | `shared_expert_gate-L` | MUL_MAT | 1x1x1x1 | f32 | `blk.L.ffn_gate_inp_shexp.weight`, `hc_mixed-L` |
| 132 | `shared_expert_gate_sigmoid-L` | SIGMOID | 1x1x1x1 | f32 | `shared_expert_gate-L` |
| 133 | `ffn_shexp_gated-L` | MUL | 2048x1x1x1 | f32 | `ffn_shexp-L`, `shared_expert_gate_sigmoid-L` |
| 134 | `ffn_out-L` | ADD | 2048x1x1x1 | f32 | `ffn_moe_out-L`, `ffn_shexp_gated-L` |
| 135 | `hc_inject-L` | VIEW | 4x1x1x1 | f32 | `node_#` |
| 136 | `node_#` | SIGMOID | 4x1x1x1 | f32 | `hc_inject-L` |
| 137 | `node_#` | SCALE | 4x1x1x1 | f32 | `node_#` |
| 138 | `l_last-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | `ffn_out-L`, `hc_combine-L`, `node_#` |

#### Layers 3: difference from the table above

- insert: base rows 16..15 -> these rows:
  - `attn_inp_k_idxs` | NONE | 1x1x1x1 | i64 | sources -
- insert: base rows 18..17 -> these rows:
  - `leaf_#` | NONE | 4x1x1x1 | i32 | sources -
  - ` (reshaped)` | RESHAPE | 4x1x1x1 | i32 | sources leaf_#
- insert: base rows 32..31 -> these rows:
  - `leaf_#` | NONE | 4x1x1x1 | i32 | sources -
- insert: base rows 35..34 -> these rows:
  - `leaf_#` | NONE | 1x1x1x1 | i64 | sources -
- insert: base rows 40..39 -> these rows:
  - `inp_pos` | NONE | 4x1x1x1 | i32 | sources -
- insert: base rows 49..48 -> these rows:
  - `attn_inp_k_idxs` | NONE | 1x1x1x1 | i64 | sources -
- insert: base rows 51..50 -> these rows:
  - `attn_inp_v_idxs` | NONE | 1x1x1x1 | i64 | sources -
- insert: base rows 64..63 -> these rows:
  - `leaf_#` | NONE | 64x1x1x1 | i32 | sources -
- insert: base rows 67..66 -> these rows:
  - `leaf_#` | NONE | 64x1x1x1 | f16 | sources -
- insert: base rows 69..68 -> these rows:
  - `leaf_#` | NONE | 4x64x1x1 | i32 | sources -
  - `leaf_#` | NONE | 3x1x1x1 | i32 | sources -

#### Layers 39: difference from the table above

- insert: base rows 80..79 -> these rows:
  - `out_ids` | NONE | 1x1x1x1 | i32 | sources -
  - `node_#` | GET_ROWS | 2048x1x1x1 | f32 | sources attn_output-L;out_ids
  - `l_last-(L-1) (reshaped)` | RESHAPE | 8192x1x1x1 | f32 | sources l_last-(L-1)
  - `node_#` | GET_ROWS | 8192x1x1x1 | f32 | sources l_last-(L-1) (reshaped);out_ids
  - ` (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | sources node_#
- replace: base rows 81..81 -> these rows:
  - `node_#` | GET_ROWS | 4x1x1x1 | f32 | sources hc_inject-L;out_ids
  - `node_#` | SIGMOID | 4x1x1x1 | f32 | sources node_#
- replace: base rows 83..83 -> these rows:
  - `hc_combine-L` | DSV4_HC_POST | 2048x4x1x1 | f32 | sources node_#; (reshaped);node_#

#### Epilogue (after the last layer)

| # | name | op | shape (ne0 x ne1 x ne2 x ne3) | dtype | sources |
|---|------|----|-------------------------------|-------|---------|
| 0 | `h_nextn` | RESHAPE | 8192x1x1x1 | f32 | `l_last-L` |
| 1 | `norm` | RMS_NORM | 2048x4x1x1 | f32 | `l_last-L` |
| 2 | `node_#` | MUL | 2048x4x1x1 | f32 | `norm`, `output_hc_norm.weight` |
| 3 | `hc_norm` | RESHAPE | 8192x1x1x1 | f32 | `node_#` |
| 4 | `node_#` | MUL_MAT | 256x1x1x1 | f32 | `output_hc_down.weight`, `hc_norm` |
| 5 | `node_#` | SCALE | 256x1x1x1 | f32 | `node_#` |
| 6 | `node_#` | SILU | 256x1x1x1 | f32 | `node_#` |
| 7 | `hc_gate` | MUL_MAT | 8192x1x1x1 | f32 | `output_hc_up.weight`, `node_#` |
| 8 | `node_#` | SIGMOID | 8192x1x1x1 | f32 | `hc_gate` |
| 9 | `node_#` | MUL | 8192x1x1x1 | f32 | `hc_norm`, `node_#` |
| 10 | ` (reshaped)` | RESHAPE | 2048x4x1x1 | f32 | `node_#` |
| 11 | ` (reshaped) (view)` | VIEW | 2048x1x1x1 | f32 | ` (reshaped)` |
| 12 | ` (reshaped) (view) (cont)` | CONT | 2048x1x1x1 | f32 | ` (reshaped) (view)` |
| 13 | ` (reshaped) (view)` | VIEW | 2048x1x1x1 | f32 | ` (reshaped)` |
| 14 | `node_#` | ADD | 2048x1x1x1 | f32 | ` (reshaped) (view) (cont)`, ` (reshaped) (view)` |
| 15 | ` (reshaped) (view)` | VIEW | 2048x1x1x1 | f32 | ` (reshaped)` |
| 16 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, ` (reshaped) (view)` |
| 17 | ` (reshaped) (view)` | VIEW | 2048x1x1x1 | f32 | ` (reshaped)` |
| 18 | `node_#` | ADD | 2048x1x1x1 | f32 | `node_#`, ` (reshaped) (view)` |
| 19 | `result_norm` | SCALE | 2048x1x1x1 | f32 | `node_#` |
| 20 | `result_output` | MUL_MAT | 248320x1x1x1 | f32 | `output.weight`, `result_norm` |

