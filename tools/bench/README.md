# tools/bench: the benchmark client

`rue_speed.py` sends fixed requests to any OpenAI-compatible chat server (`rue serve`, llama.cpp's server, others) and times them from the
client side. `docs/BENCHMARKS.md` describes the requests, what each number means and how the published numbers were produced.

```
python3 tools/bench/rue_speed.py --port 8080 [--host H] [--rounds 2] [--only code,think] [--effort-style strata|kwargs|none]
        [--extra-json '{"temperature":1.0,"seed":7,"top_k":0,"top_p":1.0,"presence_penalty":0}'] [--no-stream] [--key-file F]
        [--out results.jsonl] [--tag NAME] [--ctx-dir DIR]
```

`--effort-style` chooses how the thinking effort is sent: `strata` = `reasoning_effort` in the body (what `rue serve` reads), `kwargs` =
`chat_template_kwargs` (llama.cpp's server), `none` = not at all. `--out` appends one JSON object per request.

## The prompt files

The long prompts are built from five files of the Python standard library, kept in `ctx/` so that the token counts do not depend on the Python release installed:
`ctx5k` (`textwrap.py`) and `ctx60k` (`argparse.py`, `statistics.py`, `dataclasses.py`, `textwrap.py`, `shlex.py`; start the server with a context of 65,536). The pair used up to version 1.0.1,
`edit8k` (`shlex.py`, `textwrap.py`; 7,810 tokens) and `ctx40k` (`argparse.py`, `statistics.py`; 37,224 tokens), runs only when it is named in `--only`.
The files are unmodified copies from CPython 3.12.16 (byte-identical, checked 2026-12-15), made for the measurement.
Python is distributed under the Python Software Foundation licence, not the MIT licence of this repository; `ctx/LICENSE.txt` is its text.

| file | SHA-256 |
|---|---|
| `ctx/shlex.py` | `f927227de5ba5b1b2bdd75e3d9c8cb72b602b3bba3cc8edbf8fb554de0dc1fd7` |
| `ctx/textwrap.py` | `62867e40cdea6669b361f72af4d7daf0359f207c92cbeddfc7c7506397c1f31c` |
| `ctx/argparse.py` | `7cc582dcb3b76e2c957f78a3f74e9809d6c311d6aab7bcaa2c9954d0cbff5f30` |
| `ctx/statistics.py` | `5845851a5833a1436bfdfd19001f7cd6b4d95a438b76c47162897106d29449c6` |
| `ctx/dataclasses.py` | `d242aea5fcf6408b1c1f622442f88f68b9526ce1f8bd2890d74a144677c427d9` |

With other copies of these files the prompts differ and the reading rates are not comparable with the published ones.
