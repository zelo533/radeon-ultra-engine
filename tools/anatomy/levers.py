#!/usr/bin/env python3
"""Projected speed of every lever from the replay (rue-anatomy-sim) of the real policy on the anchor tables of the real runs (greedy and seed-only, code / think / edit8k).
Round time = card verify of W rows (in-situ stamps, pooled per W) + F, F = forecast + inject + the non-card time G of the round, measured on a quiet host
(`rounds.py`). calibrate_G() can instead fit G so that the replayed policy reproduces a known speed."""
import os, subprocess, re, sys, json
SIM = os.environ.get("RUE_ANATOMY_SIM", "./rue-anatomy-sim")
W = json.load(open("wtables_e.json"))
W["seeded 7.8k"][1] = 5300.0
FC, INJ = 791.0, 47.5
cases = {  # name: (anchors, W table, gate tok/s or None, G = the non-card time per round MEASURED on the quiet host (job an-e))
    "code greedy":   ("datac/g-g.0.anchors.tsv", W["greedy dense"], None, 203.0),
    "think greedy":  ("datac/g-g.1.anchors.tsv", W["greedy dense"], None, 181.0),
    "code seeded":   ("datac/g-s.0.anchors.tsv", W["seeded dense"], None, 188.0),
    "think seeded":  ("datac/g-s.1.anchors.tsv", W["seeded dense"], None, 166.0),
    "edit8k greedy": ("datac/g-g.2.anchors.tsv", W["greedy 7.8k"], None, 206.0),
    "edit8k seeded": ("datac/g-s.2.anchors.tsv", W["seeded 7.8k"], None, 219.0),
}
def run(anch, ver, fixed, rules, extra=()):
    cmd = [SIM, "--anchors", anch, "--verify-us", ",".join(f"{v:.0f}" for v in ver), "--fixed-us", f"{fixed}", "--rules", rules, *extra]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    res = {}
    for line in out.splitlines():
        m = re.match(r"^(\S+)\s+rounds\s+(\d+) tokens\s+(\d+) \(([\d.]+)/round\) rows/round ([\d.]+) .*= ([\d.]+) tok/s", line)
        if m:
            res[m.group(1)] = dict(rounds=int(m.group(2)), tpr=float(m.group(4)), rows=float(m.group(5)), tps=float(m.group(6)))
    return res
def calibrate_G(anch, ver, gate, extra=()):
    lo, hi = -400.0, 1500.0
    for _ in range(40):
        mid = (lo + hi) / 2
        t = run(anch, ver, FC + INJ + mid, "policy", extra)["policy"]["tps"]
        if t > gate: lo = mid
        else: hi = mid
    return (lo + hi) / 2
if __name__ == "__main__":
    out = {}
    for name, (anch, ver, gate, Gfix) in cases.items():
        extra = ()
        G = calibrate_G(anch, ver, gate, extra) if gate else Gfix
        F0 = FC + INJ + G
        base = run(anch, ver, F0, "policy", extra)["policy"]
        row = {"G_idle_us": G, "gate": gate, "base": base}
        def tp(fixed, rule="policy", ex=(), v=None):
            return run(anch, v or ver, fixed, rule, extra + tuple(ex))[rule]
        row["no_gap (G=0)"] = tp(FC + INJ)
        row["half the gap"] = tp(FC + INJ + G / 2)
        row["forecast 600 us, policy unaware"] = tp(F0 - (FC - 600))
        row["forecast 600 us, policy re-tuned"] = tp(F0 - (FC - 600), "policy", ("--policy-follow",))
        row["forecast 400 us, policy unaware"] = tp(F0 - (FC - 400))
        row["forecast 400 us, policy re-tuned"] = tp(F0 - (FC - 400), "policy", ("--policy-follow",))
        row["forecast 400 + no gap, re-tuned"] = tp(400 + INJ, "policy", ("--policy-follow",))
        row["drafter free + no gap (bound)"] = tp(0.0, "policy", ("--policy-follow",))
        row["cut: exact static calibration (in-sample)"] = tp(F0, "cal")
        row["cut: best per round in hindsight (bound)"] = tp(F0, "myopic")
        row["cut: best over the whole text (bound)"] = tp(F0, "opt")
        for k in (3, 5, 7): row[f"cut: fixed {k}"] = tp(F0, f"fixed:{k}")
        for K in (2, 3, 7): row[f"tail carried over, up to {K} rows"] = tp(F0, f"tail:{K}", ("--forecast-us", f"{FC}"))
        row["row cost -10 % (reference)"] = tp(F0, "policy", (), [ver[0] + (v - ver[0]) * 0.9 for v in ver])
        out[name] = row
        print(f"== {name}: gate {gate}, non-card time G at idle {G:.0f} us/round, F0 {F0:.0f}")
        for k, v in row.items():
            if isinstance(v, dict) and "tps" in v:
                print(f"   {k:44s} {v['tps']:7.1f} tok/s  ({100*(v['tps']/row['base']['tps']-1):+5.1f}%)  tok/round {v['tpr']:.3f}  rows/round {v['rows']:.2f}")
    json.dump(out, open("levers.json", "w"), indent=1)
