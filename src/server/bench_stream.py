#!/usr/bin/env python3
"""Measure the decode speed a streaming client sees from a running server (normally rue-server-dummy).

  bench_stream.py --port P [--tokens N] [--runs R] [--api openai|anthropic] [--expect TPS]

Same formula as rue-speed: decode tok/s = (tokens - 1) / (time of last text event - time of first text event), one
token per event. Against rue-server-dummy started with --tps X --answer-tokens >= N --prefill-tps 0 the number should
be X: the gap is the server's own overhead. Also prints the worst gap between two consecutive events.
Python standard library only.
"""
import argparse
import http.client
import json
import statistics
import sys
import time


def run_once(host, port, tokens, api):
    conn = http.client.HTTPConnection(host, port, timeout=120)
    if api == "openai":
        path = "/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": tokens, "stream": True,
                "stream_options": {"include_usage": True}, "reasoning_effort": "none", "temperature": 0}
    else:
        path = "/v1/messages"
        body = {"messages": [{"role": "user", "content": "go"}], "max_tokens": tokens, "stream": True,
                "thinking": {"type": "disabled"}}
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    r = conn.getresponse()
    if r.status != 200:
        raise RuntimeError("HTTP %d: %s" % (r.status, r.read(300)))
    times = []
    usage = None
    while True:
        line = r.readline()
        if not line:
            break
        if not line.startswith(b"data:"):
            continue
        now = time.perf_counter()
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        ev = json.loads(data)
        if api == "openai":
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                if (ch.get("delta") or {}).get("content"):
                    times.append(now)
        else:
            if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                times.append(now)
            elif ev.get("type") == "message_delta":
                usage = ev.get("usage")
    conn.close()
    n = len(times)
    tps = (n - 1) / (times[-1] - times[0]) if n > 1 else 0
    gaps = [b - a for a, b in zip(times, times[1:])]
    return {"events": n, "tps": tps, "max_gap_ms": max(gaps) * 1000 if gaps else 0,
            "p99_gap_ms": sorted(gaps)[int(len(gaps) * 0.99)] * 1000 if gaps else 0, "usage": usage}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=3000)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--api", choices=["openai", "anthropic"], default="openai")
    ap.add_argument("--expect", type=float, help="the server's scripted tokens per second")
    a = ap.parse_args()
    res = []
    for i in range(a.runs):
        r = run_once(a.host, a.port, a.tokens, a.api)
        res.append(r)
        print("run %d: %d events, client sees %.1f tok/s, worst gap %.2f ms, p99 gap %.2f ms" %
              (i + 1, r["events"], r["tps"], r["max_gap_ms"], r["p99_gap_ms"]), flush=True)
    tps = [r["tps"] for r in res]
    print("mean %.1f tok/s, min %.1f, max %.1f%s" % (statistics.mean(tps), min(tps), max(tps),
          "  (%.2f %% of the scripted %.0f)" % (100 * statistics.mean(tps) / a.expect, a.expect) if a.expect else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
