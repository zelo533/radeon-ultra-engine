# src/tok/tools

Everything that produced the validation of src/tok against llama.cpp. All of it runs on the box (`tools/box`), nothing is
needed to build or use the library.

| file | what |
|---|---|
| `gen_unicode_tables.py` | writes `../unicode_tables.inc` from llama.cpp's `src/unicode-data.cpp` (and compares with Python's unicodedata) |
| `mkcorpus.py` | the test corpus (~40 MB: llama.cpp sources, multilingual text, random valid and invalid UTF-8, special-token text, white space, long lines) |
| `oracle_batch/` | `oracle_batch lines FILE`, `detok FILE`, `chat DIR`, `parse DIR`: llama.cpp's tokenizer, server chat code and output parser in batch (standalone CMake project, built against `$RUE_LLAMACPP`; `oracle_batch/build.sh`) |
| `diff_corpus.sh` | the line-by-line differential run (oracle_batch lines against `rue-tok lines`) |
| `mkcorpus_tekken.py`, `diff_tekken.sh` | the same for a tekken vocabulary (Mistral 5 Nano): hard cases + fuzz + special-token lines; encode in four modes, decode with and without special pieces, whole files, every id |
| `cases/gen_*.py` | the chat requests (named cases, 400 random conversations) and generated outputs for the reader (`gen_parse_*`) |
| `cmp_chat.py`, `cmp_parse.py` | compare `NAME.oracle.json` with `NAME.mine.json` of a case directory |
| `mkgolden.py` | turns oracle answers into `../testdata/*.jsonl` (the golden files the tests use) |

Procedure for chat requests (KEY = your box key; `$RUE_DEV/cases` a directory of `NAME.json` request bodies):

```
python3 cases/gen_fuzz.py 400                       # writes cases3/*.json (edit d= or run in a scratch directory)
tools/box put KEY cases3.tgz cases3.tgz             # tar the directory, upload, unpack on the box
tools/box run KEY -- '$RUE_DEV/oracle-batch-build/oracle_batch chat $RUE_DEV/cases3'     # NAME.oracle.json
tools/box run KEY -- '$RUE_BUILD/src/tok/rue-tok chat-dir $RUE_DEV/cases3 && python3 $RUE_SRC/src/tok/tools/cmp_chat.py $RUE_DEV/cases3'
```

Reader cases: `oracle_batch parse DIR` (cases hold `{"request", "output"}`), `rue-tok parse-dir DIR`, `cmp_parse.py DIR`.

Mistral 5 Nano (`--model` = a nemochonk GGUF; rue-tok picks the format from `general.architecture`):
`cases/gen_m5n.py DIR 200` (requests; run `oracle_batch chat DIR` and, in a copy, `oracle_batch chat DIR2 --no-chat-input-special`,
then `rue-tok chat-dir DIR --prompt` / `rue-tok chat-dir DIR2 --prompt --no-special-in-messages` and `cmp_chat.py`),
`cases/gen_m5n_parse.py DIR` (outputs; `oracle_batch parse`, `rue-tok parse-dir`, `cmp_parse.py`). Golden files:
`GOLDEN_ERRORS=eff_bogus,prefill_toolcalls,toolcall_args_bad,two_assistants_end mkgolden.py chat ../testdata/m5n_chat_golden.jsonl DIR`,
`mkgolden.py parse ../testdata/m5n_parse_golden.jsonl DIR`.
