# src/cli: the `rue` program, and the serving path behind it

`docs/USAGE.md` is the user documentation of every command and option. This file keeps the technical detail of the serving path: the sampling rule,
the chat backend's behaviour and how to plug in an engine.

```
main.cpp            subcommand table: info, load (engine skeleton), serve, generate
cli_common.*        argument parser (UsageError -> exit code 2), engine setup from --backend/--model/--ngram/--ctx/...
serve_cmd.cpp       rue serve
generate_cmd.cpp    rue generate
../engine/api.hpp            Engine / Session / SamplingParams: the token-level interface (what a new engine implements)
../engine/api.cpp            make_ref_engine / make_gpu_engine: choose by the model file's architecture (qwen4exp: the two below; nemochonk: src/nc)
../engine/ref_engine.cpp     make_qwen4_ref_engine: Engine on the CPU reference (src/ref)
../engine/gpu_engine.cpp     make_qwen4_gpu_engine: Engine / Session on the card (GpuCore, decode plan, prompt reading, drafting)
../engine/serve_sampler.*    the CPU sampler: the exact sampling rule
../engine/chat_backend.*     server::Backend on top of any Engine (chat prompt, sessions, parser, stop strings, stats)
```
Library `rue_serve` (src/engine/CMakeLists.txt) = ref_engine + gpu_engine + round loop + serve_sampler + chat_backend; it is built when `rue_ref`
and `rue_tok` are configured. The program links it with `rue_server`.

## Commands

Environment: `RUE_MODEL` / `RUE_NGRAM` are the defaults of `--model` / `--ngram`; `RUE_REF_THREADS` (default 16) the threads of the CPU reference.
Bad flags, missing or unreadable files and unknown backends print `rue: ...` and exit with code 2 (before any model is loaded).
A runtime failure (e.g. no usable Vulkan device) exits with 1.

```
rue serve --backend ref|gpu [--model M --ngram N] [--host 127.0.0.1] [--port 8080] [--ctx 65536] [--slots 1] [--key-file F]
          [--ref-mode ggml|float] [--draft none|mtp|dflash2|copy|auto] [--drafter FILE] [--threads N] [--default-effort high]
          [--served-model-name S] [--allow-special-in-messages] [--quiet]
```
Starts the HTTP server of src/server (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`,
`/health`) with one `Session` per slot. Prints `rue serve listening on http://HOST:PORT` on stdout when it accepts connections
(`--port 0` picks a free port). SIGINT/SIGTERM stop it (running requests are cancelled).

```
rue generate --backend ref|gpu (--prompt TEXT | --prompt-file F | --tokens-file F | --chat-json F)
             [-n 256] [--temp T] [--top-p P] [--top-k K] [--presence-penalty X] [--frequency-penalty X] [--repeat-penalty X] [--seed N]
             [--effort off|low|medium|high|xhigh] [--system S] [--stop A,B] [--raw] [--hide-reasoning] [--no-cache] [--progress]
             [--stats-json FILE] [--ids-out FILE]   (+ the engine options of serve)
```
* `--prompt` / `--prompt-file`: one user message through the chat template (default effort high). `--raw`: no template, the text is tokenised as is
  with control-token spellings recognised, and continued. `--tokens-file`: ids as they are (whitespace/comma separated, a JSON array, or `{"ids":[...]}`).
  `--chat-json`: an OpenAI request body (messages, tools, reasoning_effort, max_tokens / max_completion_tokens, temperature, top_p, top_k, penalties,
  seed, stop); the command-line options override its fields.
* Chat modes print the text as it is produced; the reasoning block is printed between `<think>` and `</think>` (`--hide-reasoning` drops it), tool
  calls as `[tool call] NAME {json}`. Raw and token modes print the decoded tokens (control tokens as their text).
* `-n N`: at most N generated tokens, reasoning included; `-n -1`: until the model stops or the context is full.
* Sampling defaults: chat modes use the table below; raw and token modes are greedy unless `--temp` is given. `--temp 0` is greedy everywhere.
* At the end, one line on stderr: `rue: prompt P tokens (C cached) in S s = X tok/s | generated G tokens in S s = Y tok/s | finish: R`
  (prompt tok/s counts the tokens that were read, i.e. P - C). `--stats-json FILE` writes the same numbers as JSON
  (`prompt_tokens cached_tokens prompt_ms prompt_tokens_per_second generated_tokens reasoning_tokens generation_ms generated_tokens_per_second
  draft_tokens draft_accepted finish_reason engine`). `--ids-out FILE` writes `{"engine","prompt_ids","generated_ids"}`: the ids are what the
  engine was given and what it delivered (a stop token is not among them): that is how an engine is compared with `rue-ref generate`.
* SIGINT stops cleanly: reading or generating ends after the current token, the statistics are printed, the exit code is 130.

## Sampling defaults (when the client sends nothing; `engine/chat_backend.hpp`, the only place)

| | temperature | top_p | top_k | presence_penalty | frequency / repetition |
|---|---|---|---|---|---|
| thinking (effort low, medium, high, xhigh) | 1.0 | 0.95 | 20 | 0 | 0 / 1 |
| not thinking (effort off) | 0.7 | 0.8 | 20 | 1.5 | 0 / 1 |
| Mistral 5 Nano (nemochonk), every effort | 1.0 | 1.0 | 0 (off) | 0 | 0 / 1, and min_p 0.005 |

Source: the model card, docs/MODEL.md section 10; for Mistral 5 Nano its model card ("Recommended sampling"). `min_p` from the client is used with the
Mistral table only (the Qwen4 rows keep min_p off). Each field is resolved on its own: a client that sends only `temperature` keeps the other defaults of
its mode. `temperature <= 0` from the client means greedy (argmax), and then nothing else (top_k, penalties, seed) matters. The seed is the client's, else random.
The `rue serve` effort default is `high` (`--default-effort`).

## The sampling rule (exact; the GPU engine must reproduce it: `engine/serve_sampler.hpp`)

Input: logits z of the next token, SamplingParams, the tokens generated so far **by this generate() call** (the prompt does not count), the RNG.
1. `temperature <= 0`: greedy, argmax of the raw logits, ties to the lowest id; no penalties, no RNG draw.
2. Penalties, with c[t] = number of times t was generated so far: repetition r != 1: `z = z > 0 ? z / r : z * r` for c[t] > 0; then
   `z -= c[t] * frequency + (c[t] > 0 ? presence : 0)`.
3. top_k > 0 (and < vocabulary): keep the k largest logits, ties to the lower id.
4. top_p < 1: softmax of the kept logits at temperature 1, probability order (ties: lower id), keep the shortest prefix whose cumulative probability
   reaches top_p (at least one token).
4b. min_p > 0 (Mistral table): keep the survivors whose logit is at least the largest survivor logit + ln(min_p) (llama.cpp's min_p), order kept.
5. softmax of `z / temperature` over the survivors (double precision), one uniform draw u in [0, 1) from splitmix64(seed) (`(next >> 11) * 2^-53`), first
   survivor in (logit desc, id asc) order whose cumulative probability exceeds u (id order when neither top_k nor top_p sorted the list).
Same seed + same logits = same tokens. This is llama.cpp's default chain order (penalties, top_k, top_p, temperature) but llama.cpp's penalties look at the
last 64 tokens of prompt + output; here the window is "everything generated in this call" (OpenAI's meaning).

### The same rule on the GPU backend (keyed form)

`--backend gpu` draws with a keyed generator instead of splitmix64 (a draw depends only on the seed and the position of the token, never on the pass width or on drafts), so the same seed
gives the same tokens with and without drafting, but not the same tokens as the CPU backend. Steps 1-4 are the rule above, evaluated in single precision (penalties: every operation
rounded, the repetition division is the IEEE one; the nucleus of a top-k list: `w_j = exp(z_j - z_0)` with the engine's polynomial exp, cumulative sum in order, the shortest prefix with
`cum_j >= top_p * cum_{k-1}`); step 5 is the argmax over the survivors of `z_j / T + g(seed, position, id_j)` with `g` a Gumbel variate from Philox4x32-10 (`kernels/head_gumbel.hpp`).
`kernels/head_ksample.hpp` is the CPU twin (the token from full logits, counts, parameters, seed and position). Served on the card, exactly: temperature <= 0 (greedy), whole-vocabulary
sampling without penalties, and top_k 1..32 (1..25 with penalties) with any top_p and any penalties, in plain steps and in verification windows (drafting). top_p without top_k (the nucleus
of the whole vocabulary needs the exact sum over 248,320 logits), penalties without top_k and top_k above the limit keep the older paths (the full exact head with the card's own nucleus
decision when it can, the CPU sampler for the rest; no drafting).

## Behaviour of the chat backend

* **Prompt**: `tok::build_chat_prompt` (tools, effort, assistant history with reasoning and tool calls, tool results). Errors the format cannot express
  (e.g. two assistant messages at the end) are HTTP 400. A prompt that does not fit the context is a 400 too.
* **Effort mapping.** The template knows `off`, `low`, `high`, `xhigh`. `Medium` (an explicit "medium", `thinking.budget_tokens` 2049..8192, the server's
  old default) is rendered as **`high`**, which is also what a request without any effort gets from llama.cpp (`ChatBackendOptions::medium_is`).
  `rue serve --default-effort` defaults to `high` for the same reason. Off: no reasoning block at all (`<think></think>` in the prompt, sampling defaults of
  the non-thinking row).
* **Control tokens in messages**: `special_in_messages = false`: text from the request (messages, reasoning, tool names, raw string arguments) is tokenised
  as plain text, so a client cannot inject `<|im_start|>` / `<|im_end|>` / `<think>`. `--allow-special-in-messages` is llama-server's default
  (everything recognised). Template text and the effort word are tokenised as template (the prompt counts match llama.cpp's for ordinary requests).
* **tool_choice**: `none` leaves `<tool_call>` as plain text; `auto`, `required`, `named` do not constrain anything (no constrained decoding): the model
  decides. **reasoning_budget_tokens** is not enforced.
* **Cache reuse** (`cache_prompt: true`, default): the slot's session keeps its tokens; the new prompt reuses the longest usable prefix. The CPU reference
  cannot roll back, so it keeps a checkpoint of its state at the end of each prompt read: a second turn that extends the previous prompt restores the
  checkpoint and reads only the new tokens (`cached_tokens` = tokens kept, at most prompt - 1: the last prompt token is always run to get the logits);
  a prompt that extends the exact tokens that were generated keeps the live state; anything else resets and re-reads (see the head of `ref_engine.cpp`).
  `cache_prompt: false` forces a full re-read. `cached_tokens` is reported in the usage and in `timings.cache_n`.
* **Stop strings** apply to the answer text (content), not to reasoning or tool-call text, across token boundaries: text that could be the start of a
  stop string is held back; the matched text is not emitted; text before it is; held-back text is released before a reasoning/tool event and at the end.
  Finish reason `stop`, `stop_sequence` = the matched string. The stop string match is on bytes of the (UTF-8) text. The tokens generated after the
  match inside one engine step are counted in completion_tokens.
* **max_tokens** counts every generated token (reasoning included); reached = `length` (also when the context fills up). A tool call cut by max_tokens is dropped.
* **Cancellation**: polled before reading the prompt tokens (every token on the reference) and after every generated token, through
  `EventSink::cancelled()` and the return value of every emit. The session stays valid and the next request on the slot works (the state of the
  cancelled request is simply a cached prefix, or is discarded when the next prompt does not share it).
* **Stats**: prompt_tokens, cached_tokens, completion_tokens (tokens delivered by the engine, stop token excluded), reasoning_tokens (tokens generated
  while the parser was inside the reasoning block, the closing `</think>` included), prompt_ms (reading the uncached prompt), generation_ms,
  draft_tokens / draft_accepted (from RunStats; 0 on the reference).
* **count_prompt_tokens** only runs the tokenizer (const, thread-safe, never touches a session).
* Thread-safety: the reference serialises steps with a mutex, so `--slots N` on the reference only queues work inside the engine; it exists for the GPU engine.

## Plugging in a new Engine

1. Implement `rue::engine::Engine` / `Session` (src/engine/api.hpp): `set_prompt` (longest-common-prefix reuse where possible, `on_progress` polled and
   a `false` cancels leaving a valid shorter prefix, throws `rue::Error` when the tokens do not fit), `generate` (sampling per the rule above, stop tokens end it
   without being delivered, `on_tokens` returning false stops after the delivered tokens, `RunStats` filled), `is_stop_token` (`<|im_end|>` 248046 and
   `<|endoftext|>` 248044; the reference asks the tokenizer's `is_eog`).
2. Define a factory `std::unique_ptr<Engine> (const EngineOptions&)` (as `make_qwen4_gpu_engine` in `src/engine/gpu_engine.cpp` does for the card), call it from `src/engine/api.cpp` for its model family, and link it into `rue_serve` in src/engine/CMakeLists.txt. Nothing else
   changes: `rue serve --backend gpu` and `rue generate --backend gpu` pick it up.
3. Check it against the reference: `rue generate --backend ref --chat-json req.json --temp 0 --ids-out ref.json`, the same with `--backend gpu`, compare
   `generated_ids` (the first positions must agree; later ones may differ by the usual rounding), and `rue-ref generate --tokens` on `prompt_ids`.
