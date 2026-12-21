#!/usr/bin/env python3
"""draft_eq.py --port P --doc DOC --doc-tokens 118000 --depth N [--kv-tag T]: one greedy request with N tokens of reference text in front; prints the sha1 of the answer, its token count and the draft statistics.
Run against servers with --draft none / mtp / dflash2 / auto: the answers must be identical (drafting never changes the text)."""
import argparse, hashlib, json, time, urllib.request

Q = "Write one complete Python module, no explanation before or after: a thread-safe LRU cache with a per-entry TTL, type hints, docstrings, a decorator form, hit/miss statistics, and a unittest.TestCase class with at least eight tests.\n"
ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--doc", required=True)
ap.add_argument("--doc-tokens", type=int, required=True)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--max-tokens", type=int, default=240)
ap.add_argument("--tag", default="")
a = ap.parse_args()
doc = open(a.doc, encoding="utf-8", errors="replace").read()
prefix = doc[: int(len(doc) * a.depth / a.doc_tokens)]
body = {"model": "x", "max_tokens": a.max_tokens, "temperature": 0, "reasoning_effort": "none", "cache_prompt": False,
        "messages": [{"role": "user", "content": prefix + "\n\n---\n\nThe text above is reference material.\n\n" + Q}]}
req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
t0 = time.time()
r = json.load(urllib.request.urlopen(req, timeout=3000))
txt = r["choices"][0]["message"].get("content") or ""
u, t = r.get("usage", {}), r.get("timings", {})
print(f"DRAFTEQ {a.tag} depth {a.depth}: prompt {u.get('prompt_tokens')} tok, {u.get('completion_tokens')} generated, finish {r['choices'][0].get('finish_reason')}, sha1 {hashlib.sha1(txt.encode()).hexdigest()[:12]}, "
      f"decode {t.get('predicted_per_second', 0):.1f} tok/s, draft {t.get('draft_n_accepted')}/{t.get('draft_n')}, {time.time() - t0:.0f} s, text {txt[:50]!r}", flush=True)
