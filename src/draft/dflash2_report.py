#!/usr/bin/env python3
"""Tables from the d2trace-1 files of rue-dflash2-accept.  python3 -I dflash2_report.py REGIME.TAP.DRAFTER.jsonl ...
Prints markdown: tokens per round and accepted share per confidence cutoff, acceptance by position (every anchor, conditional on the
earlier positions), acceptance by confidence bin (rounds of the no-cutoff walk)."""
import json
import os
import sys

EDGES = [0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]


def load(p):
    hdr, pos, summ = None, [], {}
    for line in open(p):
        r = json.loads(line)
        if r["t"] == "hdr":
            hdr = r
        elif r["t"] == "pos":
            pos.append(r)
        elif r["t"] == "summary":
            summ[r["cutoff"]] = r
    return hdr, pos, summ


def bin_of(c):
    for b in range(8):
        if c < EDGES[b + 1]:
            return b
    return 7


def main(paths):
    runs = []
    for p in paths:
        hdr, pos, summ = load(p)
        name = os.path.basename(p)[:-6]
        runs.append((name, hdr, pos, summ))
    print("| run | anchors | rounds | tokens/round, 7 proposals | proposals accepted | tokens/round at cutoff 0.5 / 0.7 / 0.9 (proposals per round) |")
    print("|---|---:|---:|---:|---:|---|")
    for name, hdr, pos, summ in runs:
        s0 = summ[0.0]
        cut = " / ".join(f"{summ[c]['tokens_per_round']:.2f} ({summ[c]['proposals_per_round']:.1f})" for c in (0.5, 0.7, 0.9))
        print(f"| {name} | {len(pos)} | {s0['rounds']} | **{s0['tokens_per_round']:.2f}** | {100 * s0['accepted_share']:.1f} % | {cut} |")
    print()
    print("Acceptance by position, every anchor (accepted at j given 1..j-1 accepted):")
    print()
    print("| run | " + " | ".join(str(j) for j in range(1, 8)) + " |")
    print("|---|" + "---:|" * 7)
    for name, hdr, pos, summ in runs:
        t = [0] * 8
        a = [0] * 8
        for r in pos:
            for j in range(1, 8):
                if j - 1 <= r["match"]:
                    t[j] += 1
                    a[j] += j <= r["match"]
        print(f"| {name} | " + " | ".join(f"{a[j] / max(t[j], 1):.3f}" for j in range(1, 8)) + " |")
    print()
    print("Acceptance by confidence bin (every anchor; a position counts when all earlier ones were accepted): accepted / tested")
    print()
    print("| run | " + " | ".join(f"[{EDGES[b]:.2f},{min(1, EDGES[b + 1]):.2f})" for b in range(8)) + " |")
    print("|---|" + "---:|" * 8)
    for name, hdr, pos, summ in runs:
        t = [0] * 8
        a = [0] * 8
        for r in pos:
            for j in range(1, 8):
                if j - 1 > r["match"]:
                    break
                b = bin_of(r["conf"][j - 1])
                t[b] += 1
                a[b] += j <= r["match"]
        print(f"| {name} | " + " | ".join(f"{a[b] / max(t[b], 1):.2f} ({t[b]})" for b in range(8)) + " |")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1:])
