#!/usr/bin/env python3
"""Build src/tok/testdata/chat_golden.jsonl and parse_golden.jsonl from llama.cpp oracle runs.

  mkgolden.py chat OUT.jsonl DIR...        every DIR/NAME.json that has a DIR/NAME.oracle.json (written by oracle_batch chat)
  mkgolden.py parse OUT.jsonl DIR...       the same for oracle_batch parse

One JSON object per line.
chat:  {"name", "request", "prompt", "ids"}  or  {"name", "request", "error": true} (llama.cpp's server refuses the request)
parse: {"name", "request", "output", "reasoning", "content", "tool_calls": [{"name", "arguments": <json>}], "diff": "..."}
       (diff is set when rue's reader deliberately differs from llama.cpp's, see README.md)
"""
import glob
import json
import os
import sys

kind, out = sys.argv[1], sys.argv[2]
skip = set(os.environ.get("GOLDEN_SKIP", "").split(","))
maxprompt = int(os.environ.get("GOLDEN_MAX_PROMPT", "6000"))
fuzz_limit = int(os.environ.get("GOLDEN_FUZZ", "120"))
n = 0
nfuzz = 0
seen = set()
errors_ok = set(os.environ.get("GOLDEN_ERRORS", "").split(","))
with open(out, "w") as f:
    for d in sys.argv[3:]:
        for of in sorted(glob.glob(d + "/*.oracle.json")):
            name = os.path.basename(of)[:-12]
            if name in skip or name in seen:
                continue
            seen.add(name)
            if name.startswith("fuzz"):
                if nfuzz >= fuzz_limit and kind == "chat":
                    continue
            case = json.load(open(of[:-12] + ".json"))
            o = json.load(open(of))
            if kind == "chat":
                if "error" in o:
                    if name not in errors_ok:
                        continue
                    rec = {"name": name, "request": case, "error": True}
                else:
                    if len(o["prompt"]) > maxprompt:
                        continue
                    rec = {"name": name, "request": case, "prompt": o["prompt"], "ids": o["ids"]}
                if name.startswith("fuzz"):
                    nfuzz += 1
            else:
                m = o["final"]
                calls = []
                for t in m.get("tool_calls", []):
                    try:
                        a = json.loads(t["function"]["arguments"])
                    except Exception:
                        a = None
                    calls.append({"name": t["function"]["name"], "arguments": a})
                if any(c["arguments"] is None for c in calls):
                    continue   # llama.cpp could not read the call (we are more tolerant): not a golden case
                if name.startswith("p0") and nfuzz >= fuzz_limit:
                    continue
                if name.startswith("p0"):
                    nfuzz += 1
                rec = {"name": name, "request": case["request"], "output": case["output"],
                       "reasoning": m.get("reasoning_content") or "", "content": m.get("content") or "", "tool_calls": calls}
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            n += 1
print(out, n, "records")
