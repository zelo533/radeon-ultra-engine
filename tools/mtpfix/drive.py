#!/usr/bin/env python3
"""drive.py: send the requests of a prompt file one after the other to a running `rue serve` (greedy, no prompt cache) and log what
came back. Used with RUE_MTP_DUMP: the server then dumps the draft block's head input of every generated position (src/engine/mtp_dump.hpp).

  drive.py --port P --prompts prompts.jsonl --out manifest.jsonl [--from A --to B] [--only-bench]

--bench first sends the benchmark requests of tools/bench/rue_speed.py (code, think, edit8k), the text hash of each is printed
so that it can be compared with the reference (drafting and the dump must not change the text).
The manifest has one line per request, in the order sent: the prompt's fields, the token counts, the finish reason and the text
hash; the dump's request list (PREFIX.req.tsv) is matched to it by order.
"""
import argparse, hashlib, http.client, json, os, sys, time


def ask(port, body, timeout=900):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    t0 = time.perf_counter()
    conn.request("POST", "/v1/chat/completions", json.dumps(body), {"content-type": "application/json"})
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {raw[:300]!r}")
    ev = json.loads(raw)
    m = (ev.get("choices") or [{}])[0].get("message") or {}
    text, think = m.get("content") or "", m.get("reasoning_content") or ""
    return {"usage": ev.get("usage") or {}, "finish": (ev.get("choices") or [{}])[0].get("finish_reason"), "secs": round(time.perf_counter() - t0, 2),
            "sha": hashlib.sha1((think + "\n---\n" + text).encode()).hexdigest()[:10], "think_chars": len(think), "chars": len(text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--prompts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--from", dest="a", type=int, default=0)
    ap.add_argument("--to", dest="b", type=int, default=1 << 30)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--only-bench", action="store_true")
    ap.add_argument("--budget", type=float, default=1e9, help="stop sending after this many seconds")
    args = ap.parse_args()
    reqs = []
    if args.bench or args.only_bench:
        here = os.path.dirname(os.path.abspath(__file__))
        sys.path.insert(0, os.path.join(here, "..", "bench"))
        import rue_speed
        for name, mt, effort, prompt in rue_speed.tests():
            if name in ("think",):
                reqs.append({"id": "bench-" + name, "group": "bench:" + name, "kind": "bench-" + name, "effort": effort, "max_tokens": mt,
                             "messages": [{"role": "user", "content": prompt}], "heldout": 2})
    if args.prompts and not args.only_bench:
        with open(args.prompts) as f:
            rows = [json.loads(l) for l in f]
        reqs += [r for r in rows if args.a <= r["seq"] < args.b]
    t_start = time.time()
    out = open(args.out, "a")
    for i, r in enumerate(reqs):
        if time.time() - t_start > args.budget:
            print(f"budget of {args.budget:.0f} s used after {i} requests", flush=True)
            break
        body = {"model": "x", "max_tokens": r["max_tokens"], "temperature": 0, "messages": r["messages"], "reasoning_effort": r["effort"], "cache_prompt": False}
        try:
            res = ask(args.port, body)
        except Exception as e:  # noqa: BLE001
            print(f"{r['id']}\tFAILED {e}", flush=True)
            out.write(json.dumps({"id": r["id"], "failed": str(e)}) + "\n")
            out.flush()
            continue
        rec = {k: r[k] for k in ("id", "seq", "group", "kind", "effort", "max_tokens", "heldout") if k in r}
        rec.update(res)
        out.write(json.dumps(rec) + "\n")
        out.flush()
        u = res["usage"]
        print(f"{r['id']}\t{r['kind']}\t{r['effort']}\tprompt {u.get('prompt_tokens')}\tgen {u.get('completion_tokens')}\t{res['secs']} s\t{res['finish']}\t{res['sha']}", flush=True)


if __name__ == "__main__":
    main()
