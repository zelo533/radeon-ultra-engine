# src/tok/tools

Everything that produced the validation of src/tok against llama.cpp. All of it runs on the box (`tools/box`), nothing is
needed to build or use the library.

| file | what |
|---|---|
| `gen_unicode_tables.py` | writes `../unicode_tables.inc` from llama.cpp's `src/unicode-data.cpp` (and compares with Python's unicodedata) |
| `mkcorpus.py` | the test corpus (~40 MB: llama.cpp sources, multilingual text, random valid and invalid UTF-8, special-token text, white space, long lines) |
| `oracle_batch/` | `oracle_batch lines FILE`, `chat DIR`, `parse DIR`: llama.cpp's tokenizer, server chat code and output parser in batch (standalone CMake project, built against `$RUE_LLAMACPP`; `oracle_batch/build.sh`) |
| `diff_corpus.sh` | the line-by-line differential run (oracle_batch lines against `rue-tok lines`) |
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
