#!/usr/bin/env python3
"""needle.py: facts planted at several depths of a ~118K-token text, asked through `rue serve` (chat completions, reasoning off, temperature 0).
   needle.py --port P --doc DOC.txt [--out OUT.json] [--max-tokens N]
Four needles at ~2 / 25 / 50 / 90 % of the document (at paragraph breaks). Two kinds of request:
  single   one request per needle, the other three facts absent from the text (the m5n/ctx protocol): "What is the access code of the X vault?"
  combined one request with all four facts in the text, asking for all four codes in one answer
A needle is found when its code appears in the answer. Prints one line per request and a verdict."""
import argparse, json, sys, time, urllib.request

NEEDLES = [  # (depth, vault, code)
    (0.02, "amber", "MAGENTA-PELICAN-4471"),
    (0.25, "copper", "QUIET-RIVER-9083"),
    (0.50, "cobalt", "NORTH-LANTERN-2256"),
    (0.90, "violet", "SILVER-OTTER-7319"),
]


def plant(doc, needles):
    paras = doc.split("\n\n")
    total = sum(len(p) + 2 for p in paras)
    pos, out, used = 0, [], set()
    marks = sorted((d, v, c) for d, v, c in needles)
    mi = 0
    for p in paras:
        while mi < len(marks) and pos >= marks[mi][0] * total:
            d, v, c = marks[mi]
            out.append(f"Note for the record: the access code of the {v} vault is {c}.")
            mi += 1
        out.append(p)
        pos += len(p) + 2
    while mi < len(marks):
        d, v, c = marks[mi]
        out.append(f"Note for the record: the access code of the {v} vault is {c}.")
        mi += 1
    return "\n\n".join(out)


def ask(port, doc_text, question, max_tokens):
    body = {"model": "x", "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": doc_text + "\n\n---\n\n" + question}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    return r["choices"][0]["message"].get("content") or "", r.get("usage", {}), r.get("timings", {}), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--doc", required=True)
    ap.add_argument("--out")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--only", default="single,combined")
    a = ap.parse_args()
    doc = open(a.doc, encoding="utf-8", errors="replace").read()
    res = {"single": [], "combined": None}
    kinds = a.only.split(",")
    found = total = 0
    if "single" in kinds:
        for d, v, c in NEEDLES:
            text = plant(doc, [(d, v, c)])
            ans, use, tim, dt = ask(a.port, text, f"What is the access code of the {v} vault? Answer with the code only.", a.max_tokens)
            ok = c in ans
            found += ok; total += 1
            res["single"].append({"depth": d, "vault": v, "code": c, "answer": ans.strip(), "found": ok, "prompt_tokens": use.get("prompt_tokens"), "seconds": round(dt, 1),
                                  "read_tps": tim.get("prompt_per_second"), "decode_tps": tim.get("predicted_per_second")})
            print(f"single   {int(d * 100):3d} %  {v:7s} {'FOUND' if ok else 'MISSED':6s} prompt {use.get('prompt_tokens')} tok, {dt:.0f} s, answer: {ans.strip()[:70]!r}", flush=True)
    if "combined" in kinds:
        text = plant(doc, NEEDLES)
        q = "The text contains four notes about access codes of vaults (amber, copper, cobalt, violet). List the access code of each of the four vaults, one per line, as 'vault: code'."
        ans, use, tim, dt = ask(a.port, text, q, 160)
        got = [c in ans for _, _, c in NEEDLES]
        found += sum(got); total += 4
        res["combined"] = {"answer": ans.strip(), "found": got, "prompt_tokens": use.get("prompt_tokens"), "seconds": round(dt, 1)}
        print(f"combined found {sum(got)}/4 {got} prompt {use.get('prompt_tokens')} tok, {dt:.0f} s, answer: {ans.strip()[:200]!r}", flush=True)
    print(f"NEEDLES {found}/{total}")
    res["found"], res["total"] = found, total
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if found == total else 1


sys.exit(main())
