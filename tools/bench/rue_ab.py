#!/usr/bin/env python3
"""rue_ab.py: interleaved A/B of drafting settings inside ONE server, for several kinds of request.

A drafting round puts the host on the critical path, so the speed of one setting depends on the host load and on the state of the card at that moment (10 to 25 %), while
plain decode does not. Two settings measured in two server runs differ by that as much as by themselves. This client measures them alternately (A B A B ...) on one server,
so that both see the same conditions. The server reads the settings of the next request from the file named by RUE_ROUND_OVERRIDE (lines `key value`: rule, lambda,
lambda_dflash2, skip_idle_commit, mtp_depth; see src/engine/round_loop.hpp), and this client rewrites that file before every request.

  RUE_ROUND_OVERRIDE=/tmp/ov.txt RUE_ROUND_STATS=1 rue serve --backend gpu --ctx 16384 --draft auto --port 8080 &
  python3 tools/bench/rue_ab.py --port 8080 --override /tmp/ov.txt --rounds 5 --kinds code,think,prose \\
          --sampling greedy,seed --setting 'regime=rule -' --setting 'dflash2=rule dflash2' --setting 'mtp=rule mtp'

A setting is NAME=LINES (lines separated by ';' or newlines): `rule -` clears the rule (the engine's own). Sampling presets: greedy (temperature 0), seed (a client that sends only a seed: the
server's defaults), t1k20 (temperature 1, top-k 20, seed 7), whole (temperature 1 over the whole vocabulary, seed 7). Kinds: code, think, prose, mixed, edit8k (see KINDS). One unmeasured pass runs first.
Output: per kind and sampling, per setting: decode speed of every round, mean, the text hash (it must be the same for every setting: drafting never changes the text), drafts accepted / verified
(the server's counts), and the load average at the start and the end. A request whose 1-minute load average is above --max-load (default 4) when it starts is not a measurement of drafting speed:
the client waits for the load to fall (up to --max-wait seconds per request), and a request that still ran above it is left out of the means and counted.
"""
import argparse, os, sys, time, statistics, json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rue_speed as rs  # noqa: E402

PROSE = ("Write a clear, well organised essay of about five hundred words explaining how a lighthouse works and how its design changed from open fires to Fresnel lenses and then to "
         "electric beacons. Plain prose, no lists, no headings.\n")
MIXED = ("In about 150 words, explain why the sky is blue at noon and red at sunset. Answer directly.\n")
EDIT = rs.two_files(rs.EDIT_HEAD, "shlex.py", "textwrap.py")

# name -> (max_tokens, effort, prompt)
KINDS = {
    "code": (700, "none", rs.CODE),
    "think": (700, "high", rs.THINK),
    "prose": (700, "none", PROSE),
    "mixed": (900, "low", MIXED),
    "edit8k": (500, "low", EDIT),
}
SAMPLING = {
    "greedy": {"temperature": 0},
    "seed": {"temperature": None, "seed": 7},
    "t1k20": {"temperature": 1.0, "top_k": 20, "seed": 7},
    "whole": {"temperature": 1.0, "seed": 7, "top_k": 0, "top_p": 1.0, "presence_penalty": 0},
}


def loadavg():
    with open("/proc/loadavg") as f:
        return f.read().split()[0:3]


def write_override(path, lines):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(lines.replace(";", "\n") + "\n")
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--path", default="/v1/chat/completions")
    p.add_argument("--model", default="x")
    p.add_argument("--override", required=True, help="the file the server reads (RUE_ROUND_OVERRIDE)")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--kinds", default="code,think")
    p.add_argument("--sampling", default="greedy")
    p.add_argument("--setting", action="append", required=True, help="NAME=LINES; at least two for an A/B")
    p.add_argument("--effort-style", default="strata")
    p.add_argument("--no-warm", action="store_true")
    p.add_argument("--max-load", type=float, default=4.0, help="1-minute load average above which a request is not measured (0 = no check)")
    p.add_argument("--max-wait", type=float, default=240, help="seconds to wait for the load to fall before a request")
    p.add_argument("--timeout", type=float, default=300)
    p.add_argument("--json", help="write every measurement as JSON lines")
    a = p.parse_args()
    a.key = None
    a.no_stream = False
    a.extra_json = None
    settings = []
    for s in a.setting:
        name, _, lines = s.partition("=")
        settings.append((name, lines))
    kinds = a.kinds.split(",")
    samplings = a.sampling.split(",")
    for k in kinds:
        if k not in KINDS:
            sys.exit(f"unknown kind {k}")
    for s in samplings:
        if s not in SAMPLING:
            sys.exit(f"unknown sampling {s}")
    outf = open(a.json, "a") if a.json else None
    load0 = loadavg()
    print(f"load average at the start: {' '.join(load0)}")
    if float(load0[0]) > 4.0:
        print("WARNING: the 1-minute load average is above 4: discard this run")

    def one(kind, sampling, name, lines, warm=False):
        write_override(a.override, lines)
        t_w = time.time()
        while a.max_load > 0 and float(loadavg()[0]) > a.max_load and time.time() - t_w < a.max_wait:
            time.sleep(5)
        load_now = float(loadavg()[0])
        mt, effort, prompt = KINDS[kind]
        body = rs.body_for(a, mt, effort, prompt)
        body.update(SAMPLING[sampling])
        body["cache_prompt"] = False
        r = rs.ask(a, body)
        tm = r.get("timings") or {}
        res = {"kind": kind, "sampling": sampling, "setting": name, "tps": r.get("decode_tps"), "sha": r["sha"], "n": r["completion_tokens"],
               "acc": tm.get("draft_n_accepted"), "ver": tm.get("draft_n"), "stps": tm.get("predicted_per_second"), "warm": warm,
               "load": load_now, "noisy": a.max_load > 0 and load_now > a.max_load}
        return res

    results = []
    if not a.no_warm:
        for k in kinds:
            for s in samplings:
                one(k, s, settings[0][0], settings[0][1], True)
    for rnd in range(a.rounds):
        for k in kinds:
            for s in samplings:
                for name, lines in settings:
                    res = one(k, s, name, lines)
                    res["round"] = rnd
                    results.append(res)
                    if outf:
                        outf.write(json.dumps(res) + "\n")
                        outf.flush()
    load1 = loadavg()
    print(f"load average at the end: {' '.join(load1)}")
    for k in kinds:
        for s in samplings:
            print(f"== {k}, {s}: {a.rounds} rounds, settings interleaved")
            base = None
            for name, _ in settings:
                rr = [r for r in results if r["kind"] == k and r["sampling"] == s and r["setting"] == name]
                nz = sum(1 for r in rr if r["noisy"])
                rr = [r for r in rr if not r["noisy"]] or rr
                t = [r["tps"] for r in rr if r["tps"]]
                if not t:
                    print(f"  {name:<22} no result")
                    continue
                m = statistics.mean(t)
                if base is None:
                    base = m
                hashes = sorted(set(r["sha"] for r in rr))
                acc = sum(r["acc"] or 0 for r in rr)
                ver = sum(r["ver"] or 0 for r in rr)
                print(f"  {name:<22} mean {m:7.1f} ({(m / base - 1) * 100:+5.1f} %)  min {min(t):7.1f} max {max(t):7.1f}  rounds {' '.join(f'{x:.1f}' for x in t)}  "
                      f"drafts {acc}/{ver}  hash {','.join(hashes)}  tokens {rr[0]['n']}" + (f"  ({nz} noisy left out)" if nz else ""))
    allh = {}
    for r in results:
        allh.setdefault((r["kind"], r["sampling"]), set()).add(r["sha"])
    for key, hs in sorted(allh.items()):
        print(f"text hashes {key[0]}/{key[1]}: {','.join(sorted(hs))}{'  (DIFFERENT TEXTS)' if len(hs) > 1 else ''}")


if __name__ == "__main__":
    main()
