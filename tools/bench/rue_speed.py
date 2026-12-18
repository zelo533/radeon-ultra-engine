#!/usr/bin/env python3
"""rue_speed.py: the fixed greedy requests, for ANY OpenAI-compatible chat server (rue serve, llama-server, ...).

Measures from the client side (stream timing + the usage block), so every engine is timed by the same clock,
and also prints the server's own `timings` block when it sends one (llama.cpp / Strata style).

  code     a long Python module from a one-line request, thinking off     (fresh code decode)
  think    a design question, thinking high                               (thinking-text decode)
  ctx5k    one source file (about 5K tokens), rewrite one function        (prompt reading, copy-heavy answer)
  ctx60k   five source files (about 60K tokens), a question               (long-context reading and decode; needs a context of 65,536)
  edit8k, ctx40k   the pair used up to version 1.0.1 (two files each, about 8K and 37K tokens); only run when named in --only

Round 1 reads every prompt fresh; later rounds may hit the server's prompt cache (then "read" is not a
prefill measurement: look at round 1 for prefill and at any round for decode). With two long prompts
(--only ctx5k,ctx60k) the prompts alternate, the cache misses and every round is a full read: the text
hash of a prompt must then be the same in every round.

  python3 tools/bench/rue_speed.py --port 8080 [--key-file F] [--rounds 2] [--only code,think] [--effort-style strata|kwargs|none]
            [--extra-json '{"cache_prompt": false}'] [--no-stream] [--out results.jsonl] [--tag NAME] [--ctx-dir DIR]

The long prompts are built from five source files (shlex.py, textwrap.py, argparse.py, statistics.py, dataclasses.py) that are kept
in tools/bench/ctx (Python standard library, PSF licence); --ctx-dir or $RUE_BENCH_CTX selects another directory.

decode tok/s (client)  = (completion_tokens - 1) / (time of last text event - time of first text event)
read tok/s (client)    = prompt_tokens / time to first text event   (includes one decode step; fine for long prompts)
Without a usage block the token counts fall back to the number of stream events (marked ~, not comparable).
"""
import argparse, hashlib, http.client, json, os, sys, time

CTX = os.environ.get("RUE_BENCH_CTX") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "ctx")

CODE = ("Write one complete Python module, no explanation before or after: a thread-safe LRU cache with a per-entry "
        "TTL, type hints, docstrings, a decorator form, hit/miss statistics, and a unittest.TestCase class with at "
        "least eight tests.\n")
THINK = ("A job queue runs GPU jobs one at a time and must stop the running job at once whenever a game starts, then "
         "run it again from the start after the game. Jobs can also be frozen CPU jobs that continue where they "
         "stopped. Design the state machine: list every state, every transition and its trigger, what is written to "
         "disk at each transition so a power cut at any moment leaves a consistent state, and the three subtlest race "
         "conditions with how you would close each.\n")
EDIT_HEAD = ("Below are two Python source files. Rewrite the function `wrap` of the TextWrapper class (the method "
             "TextWrapper.wrap) so that it also accepts an optional keyword argument `prefix` that is prepended to "
             "every output line. Output only the complete new method, as code, nothing else.\n")
CTX_HEAD = ("Below are two Python source files. In argparse.py, explain exactly how `_get_optional_actions` and "
            "`_get_positional_actions` are used when the usage string is formatted, naming each function on the call "
            "path in order. Answer in at most 300 words.\n")


EDIT5_HEAD = EDIT_HEAD.replace("Below are two Python source files.", "Below is a Python source file.")
CTX60_HEAD = CTX_HEAD.replace("two Python source files", "five Python source files")


def files(head, *names):
    def rd(n):
        with open(os.path.join(CTX, n), encoding="utf-8") as f:
            return f.read()
    return head + "\n" + "\n".join(f"=== {n} ===\n" + rd(n) for n in names)


def tests():
    return [
        ("code", 700, "none", CODE),
        ("think", 700, "high", THINK),
        ("edit8k", 500, "low", files(EDIT_HEAD, "shlex.py", "textwrap.py")),
        ("ctx40k", 400, "low", files(CTX_HEAD, "argparse.py", "statistics.py")),
        ("ctx5k", 500, "low", files(EDIT5_HEAD, "textwrap.py")),
        ("ctx60k", 400, "low", files(CTX60_HEAD, "argparse.py", "statistics.py", "dataclasses.py", "textwrap.py", "shlex.py")),
    ]


def body_for(a, max_tokens, effort, prompt):
    b = {"model": a.model, "max_tokens": max_tokens, "temperature": 0,
         "messages": [{"role": "user", "content": prompt}]}
    if a.effort_style == "strata":
        b["reasoning_effort"] = effort
    elif a.effort_style == "kwargs":
        b["chat_template_kwargs"] = {"enable_thinking": effort != "none",
                                     "reasoning_effort": "off" if effort == "none" else effort}
    if not a.no_stream:
        b["stream"] = True
        b["stream_options"] = {"include_usage": True}
    if a.extra_json:
        b.update(json.loads(a.extra_json))
    return b


def ask(a, body):
    hdr = {"content-type": "application/json"}
    if a.key:
        hdr["Authorization"] = "Bearer " + a.key
    conn = http.client.HTTPConnection(a.host, a.port, timeout=a.timeout)
    t0 = time.perf_counter()
    conn.request("POST", a.path, json.dumps(body), hdr)
    r = conn.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read(500).decode('utf-8', 'replace')}")
    t_first = t_last = None
    events = 0
    text, think, usage, timings = [], [], None, None
    if a.no_stream:
        ev = json.loads(r.read())
        t_first = t_last = time.perf_counter()
        usage, timings = ev.get("usage"), ev.get("timings")
        m = (ev.get("choices") or [{}])[0].get("message") or {}
        text.append(m.get("content") or "")
        think.append(m.get("reasoning_content") or "")
    else:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                ev = json.loads(data)
            except ValueError:
                continue
            now = time.perf_counter()
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = d.get("content") or ""
                rpiece = d.get("reasoning_content") or d.get("reasoning") or ""
                if piece or rpiece:
                    if t_first is None:
                        t_first = now
                    t_last = now
                    events += 1
                    text.append(piece)
                    think.append(rpiece)
    t_end = time.perf_counter()
    conn.close()
    out = {"ttft_s": None if t_first is None else round(t_first - t0, 4), "total_s": round(t_end - t0, 4),
           "events": events, "usage": usage, "timings": timings,
           "sha": hashlib.sha1(("".join(think) + "\n---\n" + "".join(text)).encode()).hexdigest()[:10],
           "chars": len("".join(text)) + len("".join(think))}
    pt = (usage or {}).get("prompt_tokens")
    ct = (usage or {}).get("completion_tokens")
    out["approx"] = ct is None
    if ct is None:
        ct = events
    out["prompt_tokens"], out["completion_tokens"] = pt, ct
    if not a.no_stream and t_first is not None and t_last > t_first and ct and ct > 1:
        out["decode_tps"] = round((ct - 1) / (t_last - t_first), 1)
    if pt and out["ttft_s"]:
        out["read_tps"] = round(pt / out["ttft_s"], 0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--path", default="/v1/chat/completions")
    p.add_argument("--model", default="x")
    p.add_argument("--key-file")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--only")
    p.add_argument("--effort-style", choices=["strata", "kwargs", "none"], default="strata")
    p.add_argument("--extra-json")
    p.add_argument("--no-stream", action="store_true")
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--out")
    p.add_argument("--tag", default="")
    p.add_argument("--ctx-dir", help="directory with shlex.py, textwrap.py, argparse.py, statistics.py (default: tools/bench/ctx)")
    a = p.parse_args()
    if a.ctx_dir:
        global CTX
        CTX = a.ctx_dir
    a.key = open(a.key_file).read().strip() if a.key_file else None
    only = set(a.only.split(",")) if a.only else None
    outf = open(a.out, "a") if a.out else None
    for rnd in range(1, a.rounds + 1):
        print(f"--- round {rnd}")
        for name, max_tokens, effort, prompt in tests():
            if name not in only if only else name in ("edit8k", "ctx40k"):
                continue
            try:
                res = ask(a, body_for(a, max_tokens, effort, prompt))
            except Exception as e:  # noqa: BLE001  (report and go on to the next request)
                print(f"{name}\tREQUEST FAILED: {e}")
                continue
            tm = res.get("timings") or {}
            srv = ""
            if tm:
                srv = (f"\t| server: read {tm.get('prompt_n')} at {int(tm.get('prompt_per_second') or 0)} tok/s, "
                       f"gen {tm.get('predicted_n')} at {round(tm.get('predicted_per_second') or 0, 1)} tok/s, "
                       f"drafts {tm.get('draft_n_accepted', '-')}/{tm.get('draft_n', '-')}")
            mark = "~" if res["approx"] else ""
            print(f"{name}\tread {res['prompt_tokens']} at {res.get('read_tps', '-')} tok/s (ttft {res['ttft_s']} s)"
                  f"\tgen {mark}{res['completion_tokens']} at {res.get('decode_tps', '-')} tok/s"
                  f"\ttotal {res['total_s']} s\t{res['sha']}{srv}")
            if outf:
                res.update({"tag": a.tag, "round": rnd, "test": name, "effort": effort, "max_tokens": max_tokens})
                outf.write(json.dumps(res) + "\n")
                outf.flush()


if __name__ == "__main__":
    main()
