#!/usr/bin/env python3
"""speed_ctx.py: prompt reading and decoding speed at a context depth, through `rue serve` (streaming timings of the server's own `timings` block).
   speed_ctx.py --port P --doc DOC.txt --doc-tokens 118000 --depths 16000,32000,64000 --kinds plain,code,think [--tag NAME]
A depth N = the first N tokens of DOC (cut by characters in proportion: N / doc-tokens of the file) in front of the request. One line per (depth, kind):
prompt tokens, read tok/s (the server's timings), decode tok/s, draft acceptance. plain: a 250-word summary request, thinking off; code: the bench's LRU-cache module, thinking off;
think: the bench's design question, thinking high (600 tokens at most)."""
import argparse, json, time, urllib.request

CODE = ("Write one complete Python module, no explanation before or after: a thread-safe LRU cache with a per-entry TTL, type hints, docstrings, a decorator form, hit/miss statistics, and a "
        "unittest.TestCase class with at least eight tests.\n")
THINK = ("A job queue runs GPU jobs one at a time and must stop the running job at once whenever a game starts, then run it again from the start after the game. Jobs can also be frozen CPU jobs "
         "that continue where they stopped. Design the state machine: list every state, every transition and its trigger, what is written to disk at each transition so a power cut at any moment leaves a "
         "consistent state, and the three subtlest race conditions with how you would close each.\n")
PLAIN = "Write a summary of the passage above in about 250 words.\n"


def ask(port, prefix, kind):
    q = {"plain": PLAIN, "code": CODE, "think": THINK}[kind]
    body = {"model": "x", "max_tokens": {"plain": 256, "code": 700, "think": 600}[kind], "temperature": 0, "reasoning_effort": "high" if kind == "think" else "none", "cache_prompt": False,
            "messages": [{"role": "user", "content": (prefix + "\n\n---\n\nThe text above is reference material.\n\n" if prefix else "") + q}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3000))
    return r, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--doc", required=True)
    ap.add_argument("--doc-tokens", type=int, required=True)
    ap.add_argument("--depths", default="16000")
    ap.add_argument("--kinds", default="plain")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    doc = open(a.doc, encoding="utf-8", errors="replace").read()
    for n in [int(x) for x in a.depths.split(",")]:
        prefix = doc[: int(len(doc) * n / a.doc_tokens)] if n > 0 else ""
        for kind in a.kinds.split(","):
            try:
                r, dt = ask(a.port, prefix, kind)
            except Exception as e:  # noqa: BLE001
                print(f"SPEED {a.tag} depth {n} {kind}: ERROR {e}", flush=True)
                continue
            t, u = r.get("timings", {}), r.get("usage", {})
            txt = r["choices"][0]["message"].get("content") or ""
            print(f"SPEED {a.tag} depth {n:6d} {kind:5s}: prompt {u.get('prompt_tokens')} tok, read {t.get('prompt_per_second', 0):7.1f} tok/s ({t.get('prompt_ms', 0) / 1000:5.1f} s), "
                  f"decode {t.get('predicted_per_second', 0):6.1f} tok/s ({u.get('completion_tokens')} tok), draft {t.get('draft_n_accepted')}/{t.get('draft_n')}, total {dt:.0f} s, text {len(txt)} chars", flush=True)


main()
