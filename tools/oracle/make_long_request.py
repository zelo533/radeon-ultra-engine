#!/usr/bin/env python3
"""make_long_request.py OUT.json [TARGET_TOKENS=2100]

Builds a chat request whose prompt (after the server's chat template) is exactly TARGET_TOKENS tokens: the head of
the "edit8k" instruction of tools/bench/rue_speed.py followed by a prefix of tools/bench/ctx/shlex.py (cut at a line boundary,
then at a character, so the count is exact). Token counts come from oracle_tok chat (the server's own code).
"""
import importlib.machinery, importlib.util, json, os, subprocess, sys

out = sys.argv[1]
target = int(sys.argv[2]) if len(sys.argv) > 2 else 2100
lab = os.environ["RUE_LAB"]
tok = os.path.join(os.environ.get("RUE_ORACLE") or os.path.join(lab, "oracle"), "bin/oracle_tok")
bench = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "bench")
loader = importlib.machinery.SourceFileLoader("rue_speed", os.path.join(bench, "rue_speed.py"))
spec = importlib.util.spec_from_loader("rue_speed", loader)
rs = importlib.util.module_from_spec(spec)
loader.exec_module(rs)
src = open(os.path.join(bench, "ctx", "shlex.py"), encoding="utf-8").read()
head = rs.EDIT_HEAD + "\n=== shlex.py ===\n"
tmp = out + ".tmp"

def count(n_chars):
    body = {"model": "x", "max_tokens": 64, "temperature": 0, "reasoning_effort": "low",
            "messages": [{"role": "user", "content": head + src[:n_chars]}]}
    json.dump(body, open(tmp, "w"), ensure_ascii=False)
    r = subprocess.run([tok, "chat", tmp, "--quiet-llama"], capture_output=True, text=True, check=True)
    return json.loads(r.stdout)["n_tokens"], body

lo, hi = 0, len(src)
while lo < hi:                       # largest n_chars with count <= target
    mid = (lo + hi + 1) // 2
    if count(mid)[0] <= target: lo = mid
    else: hi = mid - 1
n, body = count(lo)
if n != target:
    sys.exit("could not hit %d tokens exactly (got %d with %d chars)" % (target, n, lo))
json.dump(body, open(out, "w"), ensure_ascii=False)
os.remove(tmp)
print("long request: %d chars of shlex.py, %d prompt tokens" % (lo, n), file=sys.stderr)
