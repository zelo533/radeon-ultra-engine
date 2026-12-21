# rue_tok: tokenizer and chat format of Qwen4 (and the tekken tokenizer of Mistral 5 Nano)

Byte-level BPE tokenizer, the chat format (messages, tools, reasoning effort -> prompt ids) and the reader of what the
model writes back (reasoning, answer, tool calls), all natively, no template engine, no regex library. Target `rue_tok`
(depends on `rue_common`, `rue_gguf`, `rue_json`; headers `server/backend.hpp` only for its plain types).

The reference is llama.cpp b344b48 (MIT): the goal is **the same token ids as llama.cpp for every input**, and the same
prompt that llama.cpp's server builds from the model's own chat template. Both are checked against llama.cpp itself
(see "Validation"). Where we deliberately differ, it is listed below.

```
unicode.{hpp,cpp}        UTF-8 decoding as llama.cpp does it, character classes, GPT-2 byte map, the pre-tokenizer
pretok_tekken.cpp        the pre-tokenizer of Mistral's tekken vocabularies (tekken, pixtral, tekken-num3)
unicode_tables.inc       generated: N / L / M / white-space classes, Unicode 15.1 (tools/gen_unicode_tables.py)
tokenizer.{hpp,cpp}      Tokenizer (encode, decode), Detokenizer (streaming, never half a character)
chat.{hpp,cpp}           render_chat_text / build_chat_prompt: messages + tools + effort -> prompt text and ids
chat_parse.cpp           ChatStreamParser: generated tokens -> reasoning / content / tool call events
chat_format.{hpp,cpp}    ChatFormat: one interface over the formats, make_chat_format(general.architecture)
chat_mistral.cpp         Mistral 5 Nano (nemochonk): render_mistral_text / build_mistral_prompt
chat_mistral_parse.cpp   MistralStreamParser: [THINK] / [TOOL_CALLS]NAME[ARGS]{json} -> events
chat_json.{hpp,cpp}      OpenAI request body -> server::ChatRequest (tests and rue-tok; the server has its own)
tok_main.cpp             rue-tok
tok_test.cpp             unit tests (synthetic vocabulary, golden files)       label unit
tok_model_test.cpp       model tests (real vocabulary, llama.cpp as oracle)    label model
testdata/                chat_golden.jsonl, parse_golden.jsonl (Qwen4), m5n_chat_golden.jsonl, m5n_parse_golden.jsonl
                         (Mistral 5 Nano): llama.cpp's own answers (see tools/mkgolden.py)
tools/                   gen_unicode_tables.py, mkcorpus.py, mkgolden.py, oracle_batch/ (batch oracle, built on the box)
```

## Using it

```cpp
auto file = rue::gguf::File::open(getenv("RUE_MODEL"));
rue::tok::Tokenizer tk = rue::tok::Tokenizer::load(file);                  // 40-100 ms
std::vector<int32_t> ids = tk.encode(text, /*parse_special=*/false);
std::string bytes = tk.decode(ids);                                        // control tokens as their text; false = skip them

// chat: the server's ChatRequest in, ids out (count_prompt_tokens = ids.size())
rue::tok::ChatPrompt p = rue::tok::build_chat_prompt(tk, request);         // throws rue::tok::ChatError (a 400)
// p.ids go to the engine, p.in_reasoning says whether generation starts inside <think>
rue::tok::Detokenizer detok(tk);                                           // per generated token: text that is complete UTF-8
rue::tok::ChatStreamParser parser(tk, p.in_reasoning, request.tools, request.tool_choice != rue::server::ToolChoiceMode::None);
for each generated id (not the end-of-turn token):   parser.push(id, events);
parser.finish(events);                                                     // events: Reasoning / Content text deltas, whole ToolCalls
```

Everything `const` is thread-safe (`count_prompt_tokens` may be called while `generate` runs). `rue-tok` (program):
`info`, `encode`, `decode`, `lines`, `bench`, `chat REQUEST.json`, `chat-dir`, `parse-dir`, `dump-pieces`
(`rue-tok chat` takes an OpenAI-style body: `messages`, `tools`, `reasoning_effort`, `chat_template_kwargs`).

## Tokenizer

`tokenizer.ggml.model = gpt2`, `tokenizer.ggml.pre = qwen4` (llama.cpp: pre type QWEN35 + `ignore_merges`), 248,320 tokens
(248,044 normal, 33 control = ids 248044..248076, 243 unused), 247,587 merges, no BOS/EOS added, no space cleanup.

1. **Special tokens.** With `parse_special` the text is split around control tokens first (longest text first, each token
   over the whole text, exactly llama.cpp's `tokenizer_st_partition`); without it control tokens are plain text. A token that
   is a prefix of the text of another (`<|im_`) does not match. User-defined tokens would be matched in both modes (this
   vocabulary has none).
2. **Pre-tokenizer** (the regex of docs/MODEL.md section 10, written as the same hand-coded scanner llama.cpp uses,
   `unicode_regex_split_custom_qwen35`): contractions `'s 't 're 've 'm 'll 'd` (any case), an optional non-letter + letters/marks,
   single digits (`\p{N}`, one at a time), punctuation runs with an optional leading space and trailing newlines,
   newline runs with the white space before them, white space not followed by a non-space, white space.
   Classes come from llama.cpp's own table, **Unicode 15.1** (all 4,433 code points that Python's Unicode 16.0 classes differently
   are ones that 16.0 added; llama.cpp has them as unassigned, so do we). `unicode_tables.inc` is generated from llama.cpp's
   `src/unicode-data.cpp` by `tools/gen_unicode_tables.py` (which also prints the comparison).
3. **Invalid UTF-8**: every byte that does not start a valid sequence becomes U+FFFD (llama.cpp's `unicode_cpts_from_utf8`; overlong
   forms and values above U+10FFFF are invalid, but encoded surrogates ED A0 80 are accepted and stay as they are). So
   `decode(encode(x)) == x` holds for valid UTF-8; for invalid input you get the same text with those bytes replaced.
4. **BPE**: each pre-token is byte-encoded (GPT-2 map), looked up as a whole first (`ignore_merges`), else merged by rank (lowest
   rank first, leftmost on ties); a symbol that is no vocabulary entry falls back to its one-byte tokens (llama.cpp quirk:
   a non-ASCII symbol that is not a token is dropped; cannot happen with this vocabulary).
5. **Decoding**: normal tokens map back through the byte table, control tokens give their text (`special=true`) or nothing.
   `Detokenizer` holds back the bytes of an unfinished character; bytes that cannot be part of a valid sequence come out as U+FFFD.

Not reproduced (none matters for this model): `lstrip`/`rstrip` token attributes (llama.cpp sets them for a few other
models), other `tokenizer.ggml.pre` values (a clear error), the unspecified order of two special tokens of equal text length.

### Tekken vocabularies (Mistral 5 Nano)

`tokenizer.ggml.pre = tekken-num3` (also accepted: `tekken`, `pixtral`), `tokenizer.ggml.model = gpt2`. Mistral 5 Nano
(`nemochonk`): 262,144 tokens (1,000 control = ids 0..999, 261,144 normal), 532,391 merges, BOS `<s>` = 1 added
(`add_bos_token`; llama.cpp also forces it for these pre-tokenizers), EOS `</s>` = 2, unk 0, pad 11, no EOS added.
Settings as llama.cpp: `ignore_merges`, no space cleanup.

* **Pre-tokenizer** (`pretok_tekken.cpp`): llama.cpp runs tokenizer.json's regex through `std::regex` on a collapsed text (one
  byte per code point class); we scan it by hand with the same backtracking order. `tekken-num3` cuts digit runs into
  right-aligned groups of three (`1234567` -> `1`,`234`,`567`); `tekken`/`pixtral` have no number rule, and every digit
  becomes its own piece (llama.cpp's second `\p{N}` pass). Classes: the same Unicode 15.1 table as above.
* **Special tokens**: all ids 0..999 are control tokens in the GGUF (including `[THINK]`/`[/THINK]`, which tekken.json
  lists as non-control), so they are parsed only with `parse_special` and decode to nothing without `special`.
  End of generation: `</s>`. The Qwen control-looking / end-of-generation texts are not applied (none exist here).
* With `parse_special`, a literal `<s>` in the text gives a second BOS, as in llama.cpp.

Validation (2026-12-18, llama.cpp 77ea610b2 = src-m5n on the box; `tools/diff_tekken.sh`): encode in four modes (plain,
parse_special, add_special, both) and decode of the results (special and not) over the m5n corpus, `tools/mkcorpus_tekken.py`
(hard cases, 200,000 fuzz lines at the class boundaries, 60,000 special-token lines) and the 40 MB Qwen corpus; whole-file
encodes; the decode of every id alone. 0 differing lines, for `tekken-num3` and for a copy of the vocabulary set to `tekken`.

## Chat format

This is what the model's template (`tokenizer.chat_template` = `models/templates/Qwen4-35B-A3B.jinja`) produces through llama.cpp's
server. `render_chat_text()` is the text, `build_chat_prompt()` the ids. All rules below were found by reading the template and
llama.cpp's `common/chat.cpp` and `tools/server`, then checked with 514 distinct requests against the server code (442 of them again in
`--no-chat-input-special` mode; see Validation).

**Layout** (`{}` = filled in, `<..>` = single control tokens):

```
<|im_start|>system\nReasoning effort is set to {effort}.{tools block}<|im_end|>\n
<|im_start|>system\n{content}<|im_end|>\n                      one per system / developer message, in order, anywhere
<|im_start|>user\n{content}<|im_end|>\n
<|im_start|>assistant\n<think>{reasoning}</think>{content}{tool calls}<|im_end|>\n
<|im_start|>tool\n{content}\n<|im_end|>\n                       one per tool result (no <tool_response> wrapper)
<|im_start|>assistant\n<think>                                  generation prompt; with effort off: ...<think></think>
```

1. **Effort.** The first line is always there. `{effort}` is `off`, `low`, `high` or `xhigh`; the template knows no `medium`
   (llama.cpp's server refuses it with a 400). `ChatOptions::medium_is` (default High) maps `Medium` to `high`, which is also what a
   request without any effort gets. `Off` also writes `<think></think>` at the end of the generation prompt, so generation
   starts in the answer.
2. **Tools block** (only when there is at least one tool): after the effort line, `\n\n# Tools\n\nYou may call one or more functions
   to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n`, then one
   line per tool, then `</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>`
   (exact text in `chat.cpp`). A tool line is `{"type": "function", "function": {"name": .., "description": .., "parameters": ..}}`:
   only those three keys in that order (plus `"defer_loading": true` when set), `description` defaults to `""`, `parameters` to
   `{}` (an explicit `null` stays `null`), any other key (`strict`, ...) is dropped. `tool_choice` does not change the prompt.
3. **JSON text** (tool lines, non-string argument values): jinja's `tojson` as llama.cpp implements it: `", "` and `": "` separators, key order
   kept, UTF-8 left as is, only `" \ \b \f \n \r \t` and control characters below 0x20 (`\u00XX`) escaped (`/`, 0x7f, U+2028 are not),
   floats as Python's `repr` (`1.0`, `0.0001`, `1e-05`, `1e+22`, `-0.0`, 15/16/17 digits as needed), integers as int64: an unsigned
   value above INT64_MAX wraps (`18446744073709551615` -> `-1`), larger numbers are floats.
4. **Messages.** User and system content is written as is (not trimmed). `developer` is `system`. The assistant's reasoning and
   content are **trimmed** (Python `strip()`: Unicode white space and U+001C..U+001F) and the `<think>...</think>` pair is written
   for every assistant turn, also earlier ones and also when empty (reasoning history is kept). Only `reasoning_content` counts
   (llama.cpp ignores a `reasoning` key; the server contract has one field, `ChatMessage::reasoning`). A `null` content is empty.
5. **Tool calls** follow the content directly (no newline): `<tool_call>\n<function={name}>\n` + per argument
   `<parameter={key}>\n{value}\n</parameter>\n` + `</function>\n</tool_call>`, one block per call, no separator. A string value is
   written raw, everything else with `tojson`. Arguments `null`/`{}`/empty string write no parameters; a non-object (array, number)
   or an invalid argument string is refused (llama.cpp 400, `ChatError`). Tool call ids are not written.
6. **Tool results.** A run of consecutive tool messages is sorted by the position of its call (`tool_call_id` against the ids of
   the calls of the **last assistant message**, which is not reset by user messages) when every message of the run resolves;
   otherwise the order is kept. Equal positions keep their order (llama.cpp uses `std::sort`, so does this code). The result text is
   `{content}\n` inside the tool turn.
7. **Prefill.** When the last message is from the assistant it is continued: no `<|im_end|>`, no generation prompt:
   `<|im_start|>assistant\n<think>{reasoning}</think>{content}` with reasoning and content **not trimmed**; if only reasoning is
   given (content empty) the reasoning is left open (`...<think>{reasoning}`, `in_reasoning` is true). Two assistant messages at
   the end, or a last assistant message with tool calls, are refused. llama.cpp quirk (kept, `ChatOptions::empty_prefill_quirk`):
   a last assistant message with neither text nor reasoning gives a prompt that ends after the previous message, without any
   assistant header.
8. **Tokenization of the prompt.** llama-server's default (`--chat-input-special`): the whole text is tokenised with control
   tokens recognised, so a user message containing `<|im_end|>` yields the real token (docs/MODEL.md section 10 says the opposite; that
   is the Hugging Face encoder, not llama.cpp). `ChatOptions::special_in_messages = false` is llama.cpp's `--no-chat-input-special`:
   message content, reasoning, tool names and raw string arguments are tokenised as plain text, piece by piece (the pieces of the
   rendered template are tokenised separately, so even an empty message separates its neighbours; the effort word counts as request
   text for low/xhigh and, with `ChatOptions::high_is_explicit`, high).

## Reading the answer (ChatStreamParser)

The model writes (after the prompt): `[reasoning] </think> [content] [<tool_call> ... </tool_call>]...` then `<|im_end|>`. `</think>`,
`<tool_call>` and `</tool_call>` are single tokens and are recognised **as tokens** (like llama.cpp's parser): the same text built
from ordinary tokens is plain text. `<think>` is never a marker (it is in the prompt). Generation starts in the reasoning when
`ChatPrompt::in_reasoning` (effort not off, or a prefill that left the reasoning open), else in the answer.

* Reasoning: leading white space dropped, **one** newline before `</think>` dropped; a generation that never closes the block is
  all reasoning (trailing text kept as is). Content: leading white space dropped, trailing newlines before a tool call dropped
  (spaces stay), the rest raw. A reasoning block with only white space is nothing.
* A tool call is `\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>`; it is emitted as
  one `ToolCall` event when its `</function>` (or `</tool_call>`) arrives. `VALUE` is the text between the newline after the tag
  and the newline before `</parameter>` (empty values are `<parameter=k>\n\n</parameter>`). A value that contains `</function>`
  does not end the call. Typing follows llama.cpp: when the parameter's schema allows a string the raw text is the string, except
  that for a union with other kinds a value written as that kind (a JSON number for `string|integer`) is that kind; otherwise the
  text is read as JSON (Python `True/False/None` accepted); with no schema information it is JSON only if it is exactly a JSON
  value that is not a string. Without tools in the request (or with `tool_choice: none`) `<tool_call>` is plain text.
* Text deltas only ever append and never split a UTF-8 character; trailing white space is held back until text follows.

Deliberate differences to llama.cpp's reader (checked case by case, the rest agrees): a tool or parameter that is not in the
request is read (llama.cpp drops the call); a call cut before its `</function>` is dropped (llama.cpp returns unfinished JSON
arguments); text after a tool call becomes content (llama.cpp ignores it); parameters in any order (llama.cpp's grammar wants
the required ones first); a value that does not fit its non-string schema is kept as a string (llama.cpp stops parsing).

## Mistral 5 Nano chat format

`tok::make_chat_format(arch)` picks the format by `general.architecture`: `qwen4exp` -> the Qwen4 format above (chat.cpp,
chat_parse.cpp, unchanged), `nemochonk` -> Mistral (anything else is refused). `engine::ChatBackend` uses it for the prompt,
the reader and the sampling table (`ChatBackendOptions::architecture`, set by `rue serve` / `rue generate` from the GGUF).
The rules come from the model's template (`tokenizer.chat_template`, "NemoChonk") and llama.cpp's handler for it
(`common/parsers/ministral3.cpp`, server request parsing, `tokenize_chat_prompt`):

1. **Text and ids.** The template starts with `<s>`; llama.cpp drops it from the text and the tokenizer adds BOS (id 1), so
   `ChatPrompt::text` has no `<s>` and `ids` = `[1] + encode(text)`.
2. **Messages.** System: `[SYSTEM_PROMPT]..[/SYSTEM_PROMPT]`. The first user message gets `[AVAILABLE_TOOLS][tool, tool][/AVAILABLE_TOOLS]`
   (when there are tools; `{"type": "function", "function": {"name", "description" or "", "parameters" or {}}}`) and
   `[MODEL_SETTINGS]{"reasoning_effort": "X"}[/MODEL_SETTINGS]`. Consecutive messages of one role are one turn: users are
   `[INST]a\n\nb[/INST]`, assistants `[THINK]reasoning[/THINK]content`, calls `[TOOL_CALLS]NAME[ARGS]{json}`, then `</s>`.
   Tool results `[TOOL_RESULTS]..[/TOOL_RESULTS]` in the order of the calls' ids (every result per id), then those no id matches.
   A system message with reasoning is refused ("Unsupported content for system"); so are argument strings that are not JSON.
3. **Reasoning effort.** The template knows `low`, `high` (its default) and `max`, and no "off":

   | rue `Effort` (request word)         | template value | llama.cpp with the same word         |
   |-------------------------------------|----------------|--------------------------------------|
   | Off (`none`, `enable_thinking:false`) | `high`       | `high` (drops none/off, default applies) |
   | Low (`low`, `minimal`)              | `low`          | `low`; `minimal` is a 400            |
   | Medium (`medium`, no effort given)  | `medium_is` (default High) -> `high` | no effort: `high`; `medium` is a 400 |
   | High (`high`)                       | `high`         | `high`                               |
   | XHigh (`xhigh`, `max`)              | `max`          | `max`; `xhigh` is a 400              |

   Every request reasons, so `ChatFormat::thinking()` is always true; the chat backend uses the model card's sampling for this
   architecture (temperature 1.0, top_p 1.0, min_p 0.005: `kMistralDefaults` in engine/chat_backend.hpp).
4. **Prefill** (last message from the assistant): as llama.cpp, `[THINK]reasoning` plus `[/THINK]content` unless only reasoning
   was given (then generation goes on inside the reasoning); an empty last assistant message is dropped; two assistant
   messages at the end and a continued message with tool calls are refused.
5. **Plain-text mode** (`special_in_messages = false`, llama.cpp's `--no-chat-input-special`): request text is tokenised
   without control tokens, each piece on its own as llama.cpp's template engine keeps it: every text part of an array
   content, a tool name, and the JSON of call arguments when they hold a string (template text otherwise).
6. **Reader.** `[THINK]` is read only as the first token; reasoning is raw and ends at `[/THINK]` or `[TOOL_CALLS]`; content
   loses its leading white space; with tools (and `tool_choice` not none) `[TOOL_CALLS]NAME[ARGS]{json}` calls follow each
   other directly, an unknown name or other text after a call ends the answer (dropped, as llama.cpp does). Without tools
   the markers are content text. Differences: a call cut before its JSON closes is dropped (llama.cpp reports the partial
   text), white space between `[ARGS]` and the JSON is accepted (llama.cpp returns `{`).

Checked on 2026-12-18 against llama.cpp 77ea610b2 with the model's template (`tools/cases/gen_m5n.py`: 73 named requests +
200 random conversations, in both tokenisation modes; `gen_m5n_parse.py`: 37 named outputs + 300 random ones): prompt text
and ids identical except the deliberate differences (`medium`, `minimal`, `xhigh`, empty argument string accepted); reader
identical except the two above. The golden files keep llama.cpp's answers for `ctest -L unit`.

## Validation

Oracle: llama.cpp's own code on the box (`tools/oracle_batch`, a batch version of `oracle_tok`: same `common_tokenize`,
`oaicompat_chat_params_parse`, `tokenize_chat_prompt`, `common_chat_session`). The differential was run on 2026-12-12 against llama.cpp b344b48; `ctest -L unit` and `ctest -L model` re-run the checks that do not need the oracle binary
(golden files replace it); `RUE_ORACLE_BATCH=<path> rue_tok_model_test` also re-runs the differential on `RUE_TOK_CORPUS`
(`tools/mkcorpus.py`).

## Notes for the server (contract differences)

Contract differences between this tokenizer / chat format and llama.cpp: `Effort::Medium` has no template equivalent; llama.cpp joins text parts
and system blocks with nothing, the server README says `"\n"` / `"\n\n"`; an empty argument string is `{}` here but a 400 in
llama.cpp; `tool_choice` required/named needs constrained decoding the engine does not have; the HF-style `special tokens are not
parsed in messages` statement of docs/MODEL.md is not what llama.cpp does by default. Mistral 5 Nano: its template takes typed
content, and llama.cpp joins the text parts of a message with nothing, while the server's OpenAI parser joins them with `"\n"`
and does not record the part boundaries (`ChatMessage::content_breaks`, filled by chat_json only), so array content through
the server differs from llama.cpp for this model.
