#!/usr/bin/env python3
"""Writes the four rue_speed.py campaign prompts as /v1/chat/completions request bodies.

It loads tools/bench/rue_speed.py itself, so the prompt texts and the way the two long prompts are built are exactly
those of the client.

  make_campaign_requests.py OUTDIR

Per test NAME (code, think, edit8k, ctx40k) it writes
  NAME.request.json   {"model","max_tokens","temperature":0,"messages":[...],"reasoning_effort":E}   E in off/high/low
                      (rue_speed.py "strata" style; its "none" is spelled "off", which llama.cpp and Citron both accept)
  NAME.kwargs.json    the same request in the style the llama.cpp campaign used (rue_speed.py --effort-style kwargs):
                      chat_template_kwargs {"enable_thinking": bool, "reasoning_effort": "off"|low|high}
  NAME.prompt.txt     the raw user message (what the script puts in messages[0].content)
"""
import importlib.machinery, importlib.util, json, os, sys

bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench")
loader = importlib.machinery.SourceFileLoader("rue_speed", os.path.join(bench, "rue_speed.py"))
spec = importlib.util.spec_from_loader("rue_speed", loader)
rs = importlib.util.module_from_spec(spec)
loader.exec_module(rs)

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for name, max_tokens, effort, prompt in rs.tests():
    eff = "off" if effort == "none" else effort
    base = {"model": "x", "max_tokens": max_tokens, "temperature": 0,
            "messages": [{"role": "user", "content": prompt}]}
    a = dict(base); a["reasoning_effort"] = eff
    k = dict(base); k["chat_template_kwargs"] = {"enable_thinking": effort != "none", "reasoning_effort": eff}
    json.dump(a, open(f"{out}/{name}.request.json", "w"), ensure_ascii=False)
    json.dump(k, open(f"{out}/{name}.kwargs.json", "w"), ensure_ascii=False)
    open(f"{out}/{name}.prompt.txt", "w", encoding="utf-8").write(prompt)
    print(f"{name}: effort={eff} user chars={len(prompt)}", file=sys.stderr)
