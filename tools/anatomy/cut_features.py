#!/usr/bin/env python3
"""Does a richer confidence help the cut? Static cut rules on the anchor tables (capture texts + the engine's own tables): conf only vs conf + head-logit margin + rank of the chosen candidate.
Leave-one-text-out calibration (counts from the other texts). Same time model as rue-anatomy-sim (verify table VG, fixed F)."""
import sys, glob, collections, math
VG = [4018, 4900, 5448, 6188, 6632, 7304, 7813, 8344]
F = 1098.0
def load(fn):
    text = []; A = {}; meta = {}
    head = None
    for line in open(fn):
        line = line.rstrip("\n")
        if line.startswith("# prompt_len"):
            p = line.split(); meta = dict(prompt_len=int(p[2]))
        elif line.startswith("# text"):
            text = [int(x) for x in line.split()[2:]]
        elif line.startswith("#"):
            continue
        elif head is None:
            head = line.split("\t")
        else:
            f = line.split("\t")
            pos = int(f[0]); n = int(f[1])
            tok = [int(x) for x in f[2:9]]; conf = [float(x) for x in f[9:16]]
            mar = [float(x) for x in f[16:23]] if len(f) >= 30 else None
            rk = [int(x) for x in f[23:30]] if len(f) >= 30 else None
            A[pos] = (n, tok, conf, mar, rk)
    return meta, text, A
def Lof(first, text, A, pos):
    n, tok = A[pos][0], A[pos][1]
    i = pos - first; l = 0
    while l < n and i + 1 + l < len(text) and tok[l] == text[i + 1 + l]: l += 1
    return l
def feat(kind, j, conf, mar, rk):
    cb = min(7, int(conf * 8))
    if kind == "conf": return (cb,)
    if kind == "conf+pos": return (cb, min(j, 2))
    mb = 0 if mar is None else (0 if mar < 0.5 else 1 if mar < 1.5 else 2 if mar < 3 else 3)
    rb = 0 if rk is None else min(rk, 2)
    if kind == "conf+margin": return (cb, mb)
    if kind == "conf+rank": return (cb, rb)
    if kind == "all": return (cb, mb, rb, min(j, 2))
    raise ValueError(kind)
def table(texts, kind):
    seen = collections.Counter(); hit = collections.Counter()
    for first, text, A in texts:
        for pos, (n, tok, conf, mar, rk) in A.items():
            i = pos - first
            if i + 1 >= len(text): continue
            L = Lof(first, text, A, pos)
            for j in range(min(n, 7)):
                if j > L or i + 1 + j >= len(text): break
                f = feat(kind, j, conf[j], mar[j] if mar else None, rk[j] if rk else None)
                seen[f] += 1
                if j < L: hit[f] += 1
    return seen, hit
def prob(tab, kind, j, conf, mar, rk):
    seen, hit = tab
    f = feat(kind, j, conf, mar, rk)
    # shrink to the confidence bin alone
    cb = f[0]
    s0 = sum(v for k, v in seen.items() if k[0] == cb); h0 = sum(v for k, v in hit.items() if k[0] == cb)
    p0 = (h0 + 0.5) / (s0 + 1.0)
    return (hit[f] + 6.0 * p0) / (seen[f] + 6.0)
def rt(W): return VG[min(8, max(1, W)) - 1] + F
def run(first, text, A, tab, kind, lam, total):
    t = 0.0; e = 0; rounds = 0; idx = 0
    while e < total:
        pos = first + idx
        rem = total - e
        cap = max(1, min(8, rem))
        k = 0
        if pos in A:
            n, tok, conf, mar, rk = A[pos]
            L = Lof(first, text, A, pos)
            surv = 1.0; E = 1.0; best = 1.0 - lam * rt(1)
            for kk in range(1, min(n, cap - 1) + 1):
                surv *= prob(tab, kind, kk - 1, conf[kk - 1], mar[kk - 1] if mar else None, rk[kk - 1] if rk else None)
                E += surv
                v = E - lam * rt(kk + 1)
                if v > best: best = v; k = kk
            acc = min(L, k)
        else:
            acc = 0
        emit = min(acc + 1, rem)
        t += rt(k + 1); e += emit; idx += emit; rounds += 1
    return t, e
def best_rate(first, text, A, tab, kind):
    total = min(len(text) - 1, max(A) - first + 1)
    lam = 5e-4
    for _ in range(8):
        t, e = run(first, text, A, tab, kind, lam, total)
        lam = e / t
    return 1e6 * e / t
if __name__ == "__main__":
    files = sorted(glob.glob(sys.argv[1]))
    T = {}
    for fn in files:
        meta, text, A = load(fn)
        T[fn] = (meta["prompt_len"] - 1, text, A)
    kinds = ["conf", "conf+pos", "conf+margin", "conf+rank", "all"]
    print("%-28s" % "text" + " ".join("%12s" % k for k in kinds))
    sums = collections.Counter()
    for fn, (first, text, A) in T.items():
        others = [v for k, v in T.items() if k != fn]
        row = []
        for kind in kinds:
            tab = table(others, kind)
            r = best_rate(first, text, A, tab, kind)
            row.append(r); sums[kind] += r
        print("%-28s" % fn.split("/")[-1] + " ".join("%12.1f" % r for r in row))
    print("%-28s" % "mean" + " ".join("%12.1f" % (sums[k] / len(T)) for k in kinds))
