#!/usr/bin/env python3
"""Anatomy of the rounds of one request from PREFIX.N.rounds.tsv (us). Prints per-round means of every part, sums to the round period."""
import sys, statistics as st, math, collections

def load(fn):
    rows = []
    head = None
    meta = ""
    for line in open(fn):
        line = line.rstrip("\n")
        if line.startswith("#"):
            meta = line
            continue
        f = line.split("\t")
        if head is None:
            head = f
            continue
        rows.append({h: float(v) for h, v in zip(head, f)})
    return meta, rows

def mean(x):
    return sum(x) / len(x) if x else float("nan")

def med(x):
    return st.median(x) if x else float("nan")

def parts(rows, skip=3):
    """Partition every round period [t0_i, t0_{i+1}] at the phase boundaries. Returns list of dicts of us."""
    out = []
    for i in range(len(rows) - 1):
        r, n = rows[i], rows[i + 1]
        t0 = r["t0_us"]
        per = n["t0_us"] - t0
        # absolute times in us from the first round's t0 (rel columns are relative to the round's own t0)
        a = lambda k: t0 + r[k] if r[k] >= 0 else None
        if r["plain"] and r["prop_sub0"] < 0:
            pass
        d = {}
        d["period"] = per
        d["tokens"] = r["committed"]
        d["rows"] = r["rows"]
        d["k"] = r["k_dec"]
        have_prop = r["prop_sub0"] >= 0
        P0, P1, P2, P3 = (r["prop_sub0"], r["prop_c0"], r["prop_c1"], r["prop_done"])
        V0, V1, V2, V3 = (r["ver_sub0"], r["ver_c0"], r["ver_c1"], r["ver_done"])
        C0, C1, C2, C3 = (r["inj_sub0"], r["inj_c0"], r["inj_c1"], r["inj_done"])
        E = r["t_end"]
        if min(V1, V2, C1, C2) < 0:
            continue
        if have_prop and P1 >= 0:
            d["host_pre_forecast"] = P0 - 0
            d["launch_forecast"] = P1 - P0
            d["card_forecast"] = P2 - P1
            d["comp_forecast"] = P3 - P2
            nxt = P3
        else:
            continue
        d["host_to_verify"] = V0 - P3
        d["launch_verify"] = V1 - V0
        d["card_verify"] = V2 - V1
        d["comp_verify"] = V3 - V2
        d["host_to_inject"] = C0 - V3
        d["launch_inject"] = C1 - C0
        d["card_inject"] = C2 - C1
        d["comp_inject"] = C3 - C2
        d["host_post"] = E - C3
        d["gap_next"] = per - E
        # host sub-parts of host_to_verify and host_to_inject
        d["prop_readback"] = r["prop1"] - P3
        d["decide"] = r["dec1"] - r["dec0"]
        d["to_decide"] = r["dec0"] - r["prop1"]
        d["write_rows"] = r["ver_write"] - r["ver0"]
        d["rerecord"] = r["ver_record"] - r["ver_write"]
        d["pre_verify_misc"] = V0 - r["ver_record"]
        d["after_verify_parse"] = r["ver_end"] - V3
        d["to_commit"] = r["com0"] - r["ver_end"]
        d["note_tokens"] = r["com_note"] - r["com0"]
        d["inject_prep"] = C0 - r["com_note"]
        d["obs"] = r["obs1"] - r["obs0"]
        d["callback"] = r["cb1"] - r["cb0"]
        d["commit_to_obs"] = r["obs0"] - r["inj_done"]
        d["gap_f2v"] = V1 - P2
        d["gap_v2i"] = C1 - V2
        d["gap_i2f"] = (per + n["prop_c0"]) - C2 if n["prop_c0"] >= 0 else None
        d["sub_call_ver"] = r["ver_sub1"] - r["ver_sub0"]
        d["sub_call_prop"] = r["prop_sub1"] - r["prop_sub0"]
        d["sub_call_inj"] = r["inj_sub1"] - r["inj_sub0"]
        d["W"] = r["rows"]
        d["idx"] = r["idx"]
        out.append(d)
    return out[skip:]

KEYS = ["host_pre_forecast", "launch_forecast", "card_forecast", "comp_forecast", "host_to_verify", "launch_verify", "card_verify", "comp_verify", "host_to_inject", "launch_inject", "card_inject",
        "comp_inject", "host_post", "gap_next"]

if __name__ == "__main__":
    fn = sys.argv[1]
    meta, rows = load(fn)
    print(meta)
    P = parts(rows)
    n = len(P)
    per = mean([d["period"] for d in P])
    tok = mean([d["tokens"] for d in P])
    print(f"rounds used {n} of {len(rows)}; period {per:.1f} us; tokens/round {tok:.3f}; rows/round {mean([d['rows'] for d in P]):.2f}; => {1e6 * tok / per:.1f} tok/s over these rounds")
    tot = 0
    for k in KEYS:
        m = mean([d[k] for d in P])
        tot += m
        print(f"  {k:20s} {m:8.1f} us  {100 * m / per:5.1f}%   median {med([d[k] for d in P]):8.1f}")
    print(f"  sum {tot:.1f} (period {per:.1f})")
    print("sub-parts (host):")
    for k in ["prop_readback", "to_decide", "decide", "write_rows", "rerecord", "pre_verify_misc", "after_verify_parse", "to_commit", "note_tokens", "inject_prep", "commit_to_obs", "obs", "callback"]:
        print(f"  {k:20s} {mean([d[k] for d in P]):8.1f} us")
    print("card idle gaps (card clock, between the end of one phase and the start of the next):")
    for k in ["gap_f2v", "gap_v2i", "gap_i2f"]:
        v = [d[k] for d in P if d[k] is not None]
        print(f"  {k:10s} mean {mean(v):7.1f} us  median {med(v):7.1f}  p90 {sorted(v)[int(0.9*len(v))]:7.1f}")
    for k in ["sub_call_ver", "sub_call_prop", "sub_call_inj"]:
        v = [d[k] for d in P]
        print(f"  {k:14s} mean {mean(v):7.1f} us  median {med(v):7.1f}")
    card = mean([d["card_forecast"] + d["card_verify"] + d["card_inject"] for d in P])
    print(f"card busy {card:.1f} us = {100 * card / per:.1f}% of the period; idle {per - card:.1f} us")
    # by rows
    byw = collections.defaultdict(list)
    for d in P:
        byw[int(d["W"])].append(d)
    print("by rows verified: n, card_verify mean, wall verify (host_sub0->done), tokens")
    for w in sorted(byw):
        L = byw[w]
        print(f"  W={w} n={len(L):4d} card_verify {mean([d['card_verify'] for d in L]):7.1f}  launch {mean([d['launch_verify'] for d in L]):6.1f}  comp {mean([d['comp_verify'] for d in L]):6.1f}  card_forecast {mean([d['card_forecast'] for d in L]):6.1f} card_inject {mean([d['card_inject'] for d in L]):5.1f} tokens {mean([d['tokens'] for d in L]):.2f} period {mean([d['period'] for d in L]):7.1f}")
