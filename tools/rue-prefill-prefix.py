#!/usr/bin/env python3
"""Prefix reuse through a running `rue serve`: request A (the edit8k prompt), then request B = A + a longer follow-up (about 60 more tokens), then A again.
Prints what the server read fresh (timings.prompt_n), what it reused (timings.cache_n), and the answers' first characters. usage: PORT"""
import sys, json, http.client, importlib.machinery, importlib.util, os
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bench", "rue_speed.py")
loader = importlib.machinery.SourceFileLoader("ruespeed", p); spec = importlib.util.spec_from_loader("ruespeed", loader)
sp = importlib.util.module_from_spec(spec); loader.exec_module(sp)
port = int(sys.argv[1])
class A: pass
a = A(); a.model = "rue"; a.effort_style = "strata"; a.no_stream = True; a.extra_json = None
base = [t for t in sp.tests() if t[0] == "edit8k"][0]
tail = ("\n\nAdditionally: keep the docstring of the method in the same style as the other methods of the class, mention the new keyword argument by name, "
        "and do not change any other behaviour of the class. Output only the method.\n")
for tag, prompt in (("A", base[3]), ("B = A + follow-up", base[3] + tail), ("A again", base[3])):
    body = sp.body_for(a, 120, "low", prompt)
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=900)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    ev = json.loads(c.getresponse().read())
    t = ev.get("timings") or {}; u = ev.get("usage") or {}
    m = ev["choices"][0]["message"]
    print(f"{tag:20s} prompt {u.get('prompt_tokens')} tokens: read fresh {t.get('prompt_n')}, reused {t.get('cache_n')}, prompt_ms {t.get('prompt_ms'):.0f} ({t.get('prompt_per_second', 0):.0f} tok/s); answer starts: {((m.get('reasoning_content') or '') + (m.get('content') or ''))[:90]!r}")
