#!/usr/bin/env python3
"""Answers of the campaign's edit8k / ctx40k prompts through a running `rue serve` (non-streaming, greedy), saved as text files.
usage: rue-prefill-answers.py PORT TAG OUTDIR     (compare two tags with the same script: python3 tools/rue-prefill-answers.py --cmp A B DIR)"""
import sys, os, json, http.client, importlib.machinery, importlib.util, argparse

def load_speed():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "rue_speed.py")
    loader = importlib.machinery.SourceFileLoader("ruespeed", p)
    spec = importlib.util.spec_from_loader("ruespeed", loader)
    m = importlib.util.module_from_spec(spec); loader.exec_module(m); return m

if sys.argv[1] == "--cmp":
    a, b, d = sys.argv[2:5]
    for t in ("edit8k", "ctx40k"):
        x = open(f"{d}/{a}-{t}.txt").read(); y = open(f"{d}/{b}-{t}.txt").read()
        n = 0
        while n < min(len(x), len(y)) and x[n] == y[n]: n += 1
        print(f"{t}: {len(x)} vs {len(y)} chars, common prefix {n} chars" + ("  (IDENTICAL)" if x == y else ""))
        if x != y:
            print(f"  {a}: ...{x[max(0,n-60):n]!r} | {x[n:n+80]!r}")
            print(f"  {b}: ...{y[max(0,n-60):n]!r} | {y[n:n+80]!r}")
    sys.exit(0)
port, tag, outdir = int(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(outdir, exist_ok=True)
sp = load_speed()
class A: pass
a = A(); a.model = "rue"; a.effort_style = "strata"; a.no_stream = True; a.extra_json = None
for name, mx, eff, prompt in sp.tests():
    if name not in ("edit8k", "ctx40k"): continue
    body = sp.body_for(a, mx, eff, prompt)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=1200)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    r = c.getresponse(); ev = json.loads(r.read())
    m = ev["choices"][0]["message"]
    txt = (m.get("reasoning_content") or "") + "\n---\n" + (m.get("content") or "")
    open(f"{outdir}/{tag}-{name}.txt", "w").write(txt)
    print(name, "usage", ev.get("usage", {}).get("prompt_tokens"), ev.get("usage", {}).get("completion_tokens"), "chars", len(txt))
