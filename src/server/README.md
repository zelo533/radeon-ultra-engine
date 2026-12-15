# rue_server: HTTP server, chat APIs, backend contract

An HTTP/1.1 server with the OpenAI chat-completions API and the Anthropic Messages API on top of an abstract
`Backend`. The server owns every wire format; the backend (the engine, later) knows nothing about HTTP or JSON
request shapes. Target `rue_server` (library) depends on `rue_common` and `rue_json`; `rue-server-dummy` is the same
server with a scripted backend and no model.

```
backend.hpp         the contract: ChatRequest, EventSink, Backend            (read this first)
api.hpp/.cpp        request parsing + response writers for both APIs         (no sockets)
http.hpp/.cpp       request parser (incremental), responses, socket Connection
server.hpp/.cpp     accept loop, threads, slots, routing, auth, shutdown
dummy_backend.*     scripted backend; dummy_main.cpp = rue-server-dummy
server_test.cpp     unit tests (label unit): HTTP parsing, request mapping, golden wire output, dummy backend
integration_test.py end-to-end against the real rue-server-dummy binary (label integration); stdlib only
bench_stream.py     what decode speed does a streaming client see?
```

## Using it from the engine

```cpp
#include "server/server.hpp"
class EngineBackend : public rue::server::Backend { ... };

rue::server::ServerConfig cfg;          // host 127.0.0.1, port 8080, slots 1, api_key "", ...
cfg.slots = 1;
EngineBackend engine(...);
rue::server::Server server(cfg, engine);
server.start();                          // binds; throws rue::Error ("cannot listen on ...")
rue::server::Server::install_signal_handlers(server);   // SIGINT/SIGTERM -> stop(), SIGPIPE ignored
server.run();                            // returns after stop() once running requests have ended
```

The dummy: `rue-server-dummy --port 0 --tps 2000` prints `rue-server-dummy listening on http://127.0.0.1:PORT`.
Options: `--host --port --api-key --api-key-file --slots --tps --answer-tokens --reasoning-tokens --prefill-tps
--draft-accept --default-effort --max-body-mb --max-connections --request-timeout --idle-timeout --write-timeout --cors
--model --quiet`.

## Backend contract (`backend.hpp`)

`Backend::generate(slot, const ChatRequest&, EventSink&)` runs one request to completion on the calling thread.

* **Slots.** `slot` is 0 .. `ServerConfig::slots-1`. At most one `generate()` per slot at a time; different slots may
  run concurrently. Requests beyond the slot count wait in a FIFO queue (a client that disconnects while queued is
  dropped from the queue without ever reaching the backend). With the default of 1 slot the backend is single-threaded.
* **Events**, all through the `EventSink`: `prompt_done(prompt_tokens, cached_tokens)` (optional: lets a stream start,
  and reports input tokens, before the first generated token), `reasoning(text)`, `content(text)` (deltas, any
  granularity; split code points are tolerated in streams: the server holds back an incomplete UTF-8 tail of a delta
  until the next delta completes it, and sends what is left at the end of the text or before a tool call, as U+FFFD), `tool_call(ToolCall)` (one whole call per invocation;
  `id` may be empty, the server then makes one up), and finally exactly one `finish(Finish)`.
  Reasoning and content may interleave (reasoning, text, more reasoning ...); the server opens a new Anthropic block
  whenever the kind changes.
* **Cancellation.** Every emitting call returns `false` once the client is gone (socket closed, reset, or a write
  failed) or the server is shutting down, and `cancelled()` answers the same without emitting. The backend then stops
  at once, frees whatever the slot holds, calls `finish(Cancelled)` and returns. Poll at least once per decoded token
  or per prompt-reading chunk; a disconnect during a long prefill is only noticed through `cancelled()`.
  (A half-closed socket, `shutdown(SHUT_WR)` by the client, counts as gone.)
* **Finish.** `reason`: `Stop` (end of turn or stop string), `Length` (max_tokens, reasoning tokens count), `ToolCalls`,
  `Cancelled`, `Error`. The server derives `tool_calls` from what was actually emitted (Stop plus emitted calls becomes
  `tool_calls`; `ToolCalls` without any call becomes `stop`). `stop_sequence`: the stop string that matched
  (Anthropic reports it). For `Error`: `error_kind` `InvalidRequest` (HTTP 400, e.g. prompt longer than the context)
  or `Internal` (500) and a message that is safe to show. An error before the first event of a stream becomes a normal
  HTTP error answer; after the stream has begun it becomes an in-stream error event. A backend that throws or returns
  without `finish()` is turned into a 500 / error event and logged.
* **Statistics** (`Stats`): `prompt_tokens` (all, including cached), `cached_tokens`, `completion_tokens` (every
  generated token: reasoning + text + tool-call tokens), `reasoning_tokens` (subset), `prompt_ms` (reading the
  uncached prompt), `generation_ms` (decoding), `draft_tokens` / `draft_accepted`.
* **Stop strings** are the backend's job (it must hold back text that might be the start of a stop string and not emit
  the matched text). **`max_tokens`** is -1 when the client gave none (the engine then caps at the context).
* `count_prompt_tokens(request)` is called from request threads concurrently with `generate()` and with itself
  (`POST /v1/messages/count_tokens`). It must be thread-safe, CPU only, and count what the prompt would occupy
  (chat template applied, tools rendered, generation prompt included).
* `model_name()` is the id in `/v1/models` and the default `model` echoed in answers (a request's own `model` string is
  echoed when given); `context_length()` (0 = unknown) is shown in `/v1/models`.

### ChatRequest

| field | meaning |
|---|---|
| `messages` | `role` (System/User/Assistant/Tool) and text `content`; assistant: `reasoning`, `tool_calls` (id, name, `arguments` as JSON); tool: `tool_call_id`, optional `name` |
| `tools` | null, or array of `{"type":"function","function":{name,description?,parameters}}` (both APIs are normalised to this) |
| `tool_choice` | `Auto`, `None`, `Required`, `Named` (+ `tool_choice_name`) |
| `effort` | `Off` (no thinking), `Low`, `Medium`, `High`, `XHigh` (see mapping below); `reasoning_budget_tokens` = Anthropic `budget_tokens` or -1 |
| `sampling` | optional temperature, top_p, top_k, presence_penalty, frequency_penalty, seed (unset = engine default) |
| `max_tokens`, `stop[]`, `cache_prompt` | as the client sent them (`cache_prompt` defaults true) |
| `model`, `request_id`, `stream` | informational |

Content flattening (the backend only ever sees text): OpenAI array-of-parts joins `text` parts (also `input_text`,
`output_text`) with `"\n"`; Anthropic text blocks of one message join with `"\n"`, `system` blocks with `"\n\n"`;
tool-result text blocks join with `"\n"`. Images and other part/block types are rejected with 400. A message
with a null/absent content becomes `""`. Tool-call arguments: an OpenAI argument string is parsed (empty string gives
`{}`; a string that is not valid JSON is passed as a JSON string value); Anthropic `input` is passed as is.
An Anthropic user message that mixes text and `tool_result` blocks is split in order into user and tool messages
(a tool message gets the tool's `name` when the matching `tool_use` is earlier in the request).

## HTTP behaviour

* Listens on `127.0.0.1:8080` by default (`host`/`port` in `ServerConfig`; `port 0` = free port, see `port()`).
  One thread per connection (max 64 open, more get 503), keep-alive, pipelining, `Content-Length` and `chunked`
  request bodies, `Expect: 100-continue`, `TCP_NODELAY`, nonblocking sockets with timeouts (idle keep-alive 120 s,
  a request must complete within 60 s of its first byte (408), a client that stops reading is dropped after 30 s).
* Limits: head 64 KiB (431), at most 100 headers (431), target 8 KiB (414), body 64 MiB (`max_body_bytes`, 413 as soon
  as `Content-Length` or the running chunk total exceeds it, before the body is read; the connection is then closed
  after a short lingering read so the client sees the 413), JSON nesting 128 (400).
  Smuggling-style framing (Content-Length with Transfer-Encoding, conflicting Content-Lengths, obsolete folding) is
  400; `Transfer-Encoding` other than plain `chunked` is 501; compressed request bodies 415; HTTP version other than
  1.0/1.1 is 505. HTTP/1.0 clients get unframed streams and `Connection: close`. More than 1 KiB of empty lines before
  a request line is 400 (a few are ignored); the parser drops consumed bytes, so neither a flood of empty lines nor a
  long pipelined stream grows the buffer.
* Errors are always JSON: OpenAI shape `{"error":{"message","type","param","code"}}`; on `/v1/messages*` the Anthropic
  shape `{"type":"error","error":{"type","message"}}`. Types: 400 `invalid_request_error`, 401 `authentication_error`,
  404 `not_found_error`, 413 `request_too_large` (Anthropic) / `invalid_request_error`, 5xx `server_error` / `api_error`.
  405 carries `Allow`. A 503 `server_error` is what a request gets that was cancelled by a server shutdown.
* Authentication: with `api_key` set, `Authorization: Bearer KEY` (scheme case-insensitive) on every route except
  `/health`; `/v1/messages*` also accepts `x-api-key: KEY`. Constant-time comparison. 401 with `WWW-Authenticate: Bearer`.
* CORS is off; `cors_origin` (`--cors ORIGIN`) turns on `Access-Control-Allow-Origin` and answers `OPTIONS` (the
  preflight allows exactly the headers the browser asks for, so SDK-specific headers do not fail it).
* Shutdown: SIGINT/SIGTERM (via `install_signal_handlers`) or `stop()`: stop accepting, tell every running request's
  sink that the client is gone (backends cancel and call `finish(Cancelled)`), idle connections close, `run()` returns
  once all connection threads are done. A second signal exits at once (status 130).

### Routes

| route | |
|---|---|
| `GET /health`, `/v1/health` | `{"status":"ok"}`, no key needed |
| `GET /v1/models`, `/models` | OpenAI list with the backend's model (`context_length` extra field) |
| `POST /v1/chat/completions`, `/chat/completions` | OpenAI chat completions |
| `POST /v1/messages` | Anthropic Messages |
| `POST /v1/messages/count_tokens` | Anthropic token counting: `{"input_tokens": N}` via `count_prompt_tokens` |

## OpenAI chat completions

Request fields used: `model` (echoed), `messages` (roles system, developer (=system), user, assistant, tool; content
string, null or array of text parts; assistant `tool_calls`, `reasoning_content` or `reasoning`; tool `tool_call_id`,
`name`), `max_completion_tokens` (wins) / `max_tokens` (>= 1), `temperature` (0..2), `top_p` (0..1), `top_k`,
`presence_penalty`, `frequency_penalty` (-2..2), `seed`, `stop` (string or up to 16 strings), `stream`,
`stream_options.include_usage`, `reasoning_effort`, `tools`, `tool_choice`, `cache_prompt`, `chat_template_kwargs`
(`enable_thinking`, `reasoning_effort`), `reasoning.effort`. Anything else is ignored. Rejected with 400: `n` other
than 1, `logprobs: true`, `response_format` other than text, non-function tools, image/audio parts, values out of
range or of the wrong type.

Plain answer: `chat.completion` with one choice; `message.content` (null when empty and tool calls exist),
`message.reasoning_content` (only when non-empty), `message.tool_calls[]` (`arguments` = JSON text), `finish_reason`
`stop | length | tool_calls`; `usage` = `prompt_tokens`, `completion_tokens` (reasoning included), `total_tokens`,
`prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens`; and, like llama.cpp, a `timings`
object (`cache_n`, `prompt_n` = uncached prompt tokens, `prompt_ms`, `prompt_per_token_ms`, `prompt_per_second`,
`predicted_n`, `predicted_ms`, `predicted_per_token_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`).

Stream (`text/event-stream`, chunked): `data: {chat.completion.chunk}` per event, in order: a first chunk
`delta {"role":"assistant","content":""}` (sent when the backend first reports anything: `prompt_done` or a delta),
then `delta.reasoning_content` / `delta.content` / `delta.tool_calls[{index,id,type,function{name,arguments}}]` (one
chunk per call, arguments whole), then a chunk with empty `delta` and `finish_reason`, then (with
`include_usage`) a chunk with `"choices":[]` and `usage` + `timings`, then `data: [DONE]`. Without `include_usage` the
`timings` ride on the finish chunk. An error after the stream began is `data: {"error":{...}}` followed by `[DONE]`.
Headers are sent lazily: an error before anything was produced is a proper HTTP 4xx/5xx, not a 200.

## Anthropic Messages

Request: `model` (echoed), `max_tokens` (required for `/v1/messages`, optional for count_tokens), `system` (string or
text blocks), `messages` (string or blocks: `text`, `thinking` (fed back as reasoning), `redacted_thinking` (dropped),
`tool_use`, `tool_result` (string or text blocks; `is_error` is not forwarded)), `tools` (client tools only: `name`,
`description`, `input_schema`), `tool_choice` (`auto`, `any` = Required, `tool` = Named, `none`;
`disable_parallel_tool_use` ignored), `stop_sequences`, `temperature`, `top_p`, `top_k`, `stream`, `thinking`,
`output_config.effort`; also the extensions `seed`, `presence_penalty`, `frequency_penalty`, `cache_prompt`.
`metadata`, `anthropic-version`, `cache_control` and unknown fields are ignored.
Rejected with 400: image/document and server-tool blocks or tool types, `tool_use` in a user message, `tool_result` in
an assistant message, unknown `thinking.type`.

Plain answer: `message` with `content` blocks in the order produced (`thinking` with `signature: ""`, `text`,
`tool_use` with `input` object), `stop_reason` `end_turn | max_tokens | stop_sequence | tool_use`, `stop_sequence`,
`usage` {`input_tokens` (uncached prompt), `cache_creation_input_tokens` 0, `cache_read_input_tokens`,
`output_tokens`} and the same `timings` object as above (extra field).

Stream: `message_start` (usage input tokens known when the backend called `prompt_done`, else 0), `ping`, then per
block `content_block_start` / `content_block_delta`* / `content_block_stop` with indices from 0 (`thinking_delta`
then a single empty `signature_delta` before the stop; `text_delta`; `input_json_delta` carrying the whole argument
text in one delta), `message_delta` (`stop_reason`, `stop_sequence`, cumulative `usage`), `message_stop`. Errors after
the start are `event: error`. `thinking.display: "omitted"` keeps the block and its signature but sends no thinking text.

## Reasoning effort mapping

| client says | `ChatRequest::effort` |
|---|---|
| nothing | `ServerConfig::default_effort` (default Medium) |
| OpenAI `reasoning_effort` / `reasoning.effort` / `chat_template_kwargs.reasoning_effort`: `none`, `off` | Off |
| `minimal`, `low` | Low |
| `medium` / `high` | Medium / High |
| `xhigh`, `max` | XHigh |
| `chat_template_kwargs.enable_thinking: false` (no explicit effort) | Off; `true` with a default of Off gives Medium |
| Anthropic `thinking.type` `disabled` or `between_tools` | Off (wins over `output_config.effort`) |
| `thinking.type: "adaptive"` | `output_config.effort` if given, else the default (Medium if the default is Off) |
| `thinking.type: "enabled"` + `budget_tokens` B | B <= 2048 Low, <= 8192 Medium, <= 24576 High, else XHigh (B also passed as `reasoning_budget_tokens`); an explicit `output_config.effort` overrides |
| no `thinking`, `output_config.effort` e | e (`low medium high xhigh max`; max = XHigh) |

Precedence in the OpenAI route: `reasoning_effort`, then `reasoning.effort`, then `chat_template_kwargs`.
Claude Code's budgets: "think" 4000 is Medium, "think hard" 10000 is High, "ultrathink" 31999 is XHigh.

## The dummy backend

Plays a scripted answer: reasoning first when effort is not Off (`--reasoning-tokens` at Medium, x0.5 Low, x2 High,
x3 XHigh), then `--answer-tokens` words, one token per word, paced at `--tps` with an absolute schedule (catches up
instead of drifting; `--tps 0` = unpaced). Prompt reading is simulated at `--prefill-tps`, with a per-slot cache
(common prefix of the previous prompt on that slot counts as `cached_tokens`; `cache_prompt:false` disables). Prompt
tokens are estimated as bytes/4. Statistics: every generated token is "drafted", `--draft-accept` of them "accepted".
Behaviours: last message is a tool result -> text answer `The tool returned: <first 60 chars>`; request has tools,
`tool_choice` is not none, last message is from the user and says "tool" (any case) or `tool_choice` is
required/named -> a tool call with arguments invented from the schema (required strings `"example"`, numbers 1,
enum first value); last user message starts `echo: ` -> that text verbatim; `echo-bytes: ` -> the same text as
reasoning and answer, one BYTE per token (code points split across events); contains `[[dump]]` -> the ChatRequest as
JSON. `max_tokens` (reasoning counts), stop strings and cancellation work as the contract says.

## Tests

* `ctest -L unit`: `rue_json_test` and `rue_server_test`: HTTP parser (every split of the input, limits, framing
  attacks), OpenAI and Anthropic request mapping (tables of accepted and rejected requests, golden request ->
  ChatRequest pairs), golden wire output (streaming and plain, both APIs, event order, errors, cancellation, finish
  normalisation), the dummy backend behind the real responders.
* `ctest -L integration`: `integration_test.py PATH/TO/rue-server-dummy [-k NAME]` starts the binary on a free port:
  both APIs plain and streaming, reasoning, tool calls and tool results, usage and timings, keep-alive, pipelining,
  chunked / byte-at-a-time / 100-continue bodies, auth, malformed and oversized and hostile requests, cancellation by
  closing the socket (mid-stream, mid-generation, while queued), slots, event timing (no batching), SIGTERM/SIGINT.
* `bench_stream.py --port P --expect TPS`: the decode speed a streaming client sees.

## Not done / limits

* `logprobs`, `n > 1`, JSON mode / structured output, images, audio, files, server-side tools, batches, prompt caching
  controls (`cache_control` is ignored), the `/v1/completions` and `/v1/embeddings` endpoints, `GET /props`, `/slots`,
  metrics. No TLS (bind to localhost or put a proxy in front). No HTTP compression. No request IDs in headers.
* The server does not wait for the whole body before authenticating (a 401 is sent after the body is read, 64 MiB at
  most), and it holds up to 64 connections with up to `max_body_bytes` each in memory (see the parse amplification
  below).
* Streaming sends tool calls whole (one `input_json_delta` / one `tool_calls` chunk), not incrementally.
* Found by the adversarial pass and left as they are:
  - Nothing is sent while the prompt is being read (headers go out on the first backend event, so that an error such
    as "prompt too long" is still a real HTTP 4xx): a very long prefill looks like a stall to a client or proxy with a
    short read timeout. A backend that can call `prompt_done` early (it only needs the token counts) starts the stream.
  - A client that half-closes its write side after sending the request (`nc -N`, some HTTP/1.0 tools) is treated as
    gone and the request is cancelled; the socket state cannot tell that from a close.
  - A client that reads slowly but steadily keeps its slot (the write timeout only fires when nothing can be sent for
    that long); a client that does not read at all is dropped after the write timeout.
  - A parsed request tree is about 20 times the size of its text for tiny elements (a 64 MiB body of `{}` costs
    1.4 GB while it is parsed), and 64 connections may do that at once; authentication happens before the parse.
  - The 64 connection limit counts idle keep-alive connections; 64 idle sockets lock out everyone until the idle
    timeout (120 s) closes them.
  - `HEAD` is 405, absolute-form request targets (`GET http://host/path`) are 400, there is no `Date` header.
  - Image and document blocks are 400 (also inside `tool_result`): one such block in a Claude Code history makes every
    later request of that session fail until it is cleared.
* Token counts of the dummy are estimates; the real counts come from the engine's tokenizer.
