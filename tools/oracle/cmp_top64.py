#!/usr/bin/env python3
"""cmp_top64.py A.tsv B.tsv: compare two top64.tsv files position by position.

Prints one line: positions compared, whether the files are byte-identical, how many positions have a different
argmax (top-1 disagreement), how many have a different top-64 id list, over positions with the same ids the max
|logit difference|, and the distribution of |logsumexp difference| (mean, median, p90, max) plus the mean/max
|log-probability difference| of A's top-1 token when B's top-64 also holds it (logprob = logit - logsumexp)."""
import sys, statistics

def load(p):
    rows = {}
    with open(p) as f:
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            rows[int(c[0])] = (int(c[2]), float(c[3]), c[4].split(","), [float(x) for x in c[5].split(",")])
    return rows

a, b = load(sys.argv[1]), load(sys.argv[2])
common = sorted(set(a) & set(b))
ident = open(sys.argv[1], "rb").read() == open(sys.argv[2], "rb").read()
am = sum(1 for p in common if a[p][0] != b[p][0])
idd = sum(1 for p in common if a[p][2] != b[p][2])
md = 0.0
dl, dtop = [], []
for p in common:
    if a[p][2] == b[p][2]:
        md = max(md, max(abs(x - y) for x, y in zip(a[p][3], b[p][3])))
    dl.append(abs(a[p][1] - b[p][1]))
    t = a[p][2][0]
    if t in b[p][2]:
        lb = b[p][3][b[p][2].index(t)] - b[p][1]
        dtop.append(abs((a[p][3][0] - a[p][1]) - lb))
def q(v, f):
    return sorted(v)[min(len(v) - 1, int(f * len(v)))] if v else float("nan")
print(f"positions {len(common)} byte_identical={ident} top1_differs={am} ({100.0*am/max(1,len(common)):.1f} %) top64_ids_differ={idd} "
      f"max_abs_logit_diff(same-ids)={md:.6g} | |lse diff| mean {statistics.mean(dl) if dl else float('nan'):.4g} median {q(dl,.5):.4g} p90 {q(dl,.9):.4g} max {max(dl) if dl else float('nan'):.4g} "
      f"| |logprob diff of A top1| mean {statistics.mean(dtop) if dtop else float('nan'):.4g} max {max(dtop) if dtop else float('nan'):.4g} (n={len(dtop)})")
