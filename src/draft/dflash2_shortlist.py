#!/usr/bin/env python3
"""Shortlist statistic for the DFlash2 head (a statistic only, nothing here is used by the engine).

For the 7 proposal rows the drafter needs the output head over the vocabulary (248,320 rows, 417 MB at Q6_K). A shortlist of S token
rows (frequent ids) would cut that read. This script asks, from the traces of rue-dflash2-accept (d2trace-1, jsonl): how often does
the proposal of the walk (the "true proposal") fall outside a shortlist of 32,768 / 65,536 / 98,304 ids, how often would an accepted
token be lost, and what that does to tokens per round if every accepted token outside the list were a miss (a lower bound: the walk
over a restricted candidate set can also pick other tokens).

The shortlist is built leave-one-regime-out: ids counted in the truth tokens of the traces of the OTHER regimes plus, optionally, plain
token-id corpora (--corpus FILE: whitespace separated ids, e.g. the campaign's long prompts), ordered by count; the slots left over are
filled in id order (the tokenizer's ids follow its merge ranks, a proxy for frequency). A trace set holds only a few hundred distinct
ids, so the statistic mostly measures the id-order fill: it is a pessimistic proxy for a list built from a large corpus.
Run:  python3 -I dflash2_shortlist.py [--corpus IDS.txt]... TRACE.jsonl [TRACE.jsonl ...]  (traces of one tap/drafter combination).
"""
import json
import os
import sys
from collections import Counter

SIZES = (32768, 65536, 98304)
VOCAB = 248320


def load(path):
    pos, hdr = [], None
    for line in open(path):
        r = json.loads(line)
        if r["t"] == "hdr":
            hdr = r
        elif r["t"] == "pos":
            pos.append(r)
    return hdr, pos


def shortlist(counts, size):
    ranked = [t for t, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    s = set(ranked[:size])
    i = 0
    while len(s) < size:
        s.add(i)
        i += 1
    return s


def rounds(pos, keep):
    """tokens per round with every accepted token outside the list counted as a miss (keep(t) -> in list)"""
    by = {r["pos"]: r for r in pos}
    p = min(by)
    n = tok = 0
    while p in by:
        r = by[p]
        m = 0
        while m < r["match"] and keep(r["truth"][m]):
            m += 1
        n += 1
        tok += m + 1
        p += m + 1
    return n, tok / max(n, 1)


def main(paths, corpora):
    base = Counter()
    for c in corpora:
        base.update(int(x) for x in open(c).read().split())
    traces = {}
    for p in paths:
        hdr, pos = load(p)
        traces[hdr["regime"]] = pos
    print("regimes:", ", ".join(f"{k} ({len(v)} anchors)" for k, v in traces.items()))
    print(f"{'regime':8} {'S':>7} {'distinct ids counted':>21} {'proposals outside':>18} {'accepted outside':>17} {'truth outside':>14} {'top16 outside':>14} {'tok/round full':>15} {'tok/round list':>15}")
    for regime, pos in traces.items():
        train = Counter(base)
        for other, op in traces.items():
            if other != regime:
                for r in op:
                    train.update(r["truth"])
        for size in SIZES:
            S = shortlist(train, size)
            keep = lambda t: t in S
            n_prop = n_out = n_acc = n_acc_out = n_truth_out = n_c = n_c_out = 0
            for r in pos:
                for j in range(7):
                    n_prop += 1
                    n_out += r["prop"][j] not in S
                    n_truth_out += r["truth"][j] not in S
                    for c in r["cand"][j]:
                        n_c += 1
                        n_c_out += c not in S
                    if j < r["match"]:
                        n_acc += 1
                        n_acc_out += r["prop"][j] not in S
            _, tr_full = rounds(pos, lambda t: True)
            _, tr_list = rounds(pos, keep)
            print(f"{regime:8} {size:7d} {len(train):21d} {100 * n_out / n_prop:17.2f}% {100 * n_acc_out / max(n_acc, 1):16.2f}% {100 * n_truth_out / n_prop:13.2f}% "
                  f"{100 * n_c_out / n_c:13.2f}% {tr_full:15.3f} {tr_list:15.3f}")


if __name__ == "__main__":
    args, corpora, files = sys.argv[1:], [], []
    i = 0
    while i < len(args):
        if args[i] == "--corpus":
            corpora.append(args[i + 1])
            i += 2
        else:
            files.append(args[i])
            i += 1
    if not files:
        sys.exit(__doc__)
    main(files, corpora)
