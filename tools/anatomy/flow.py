#!/usr/bin/env python3
"""Flow statistics of one request: PREFIX.N.rounds.tsv (the engine's own rounds) + PREFIX.N.anchors.tsv (forecast of every anchor)."""
import sys, collections, math
from rounds import load, mean, med

def load_anchors(fn):
    meta = {}
    text = []
    A = {}
    head = None
    for line in open(fn):
        line = line.rstrip("\n")
        if line.startswith("# prompt_len"):
            p = line.split()
            meta = dict(prompt_len=int(p[2]), content_len=int(p[4]), think_open=int(p[6]), think_close=int(p[8]), regime0=int(p[10]))
        elif line.startswith("# text"):
            text = [int(x) for x in line.split()[2:]]
        elif line.startswith("#"):
            continue
        elif head is None:
            head = line.split("\t")
        else:
            f = line.split("\t")
            pos = int(f[0]); n = int(f[1])
            tok = [int(x) for x in f[2:9]]
            conf = [float(x) for x in f[9:16]]
            A[pos] = (n, tok, conf)
    return meta, text, A

def Lof(pos, meta, text, A):
    """proposals equal to the text after the anchor"""
    first = meta["prompt_len"] - 1
    i = pos - first
    if pos not in A: return None
    n, tok, conf = A[pos]
    l = 0
    while l < n and i + 1 + l < len(text) and tok[l] == text[i + 1 + l]:
        l += 1
    return l

def calibration(meta, text, A, nbins=8):
    """P(proposal j hit | 1..j-1 hit) by position j and confidence bin, over ALL anchors"""
    first = meta["prompt_len"] - 1
    seen = [[0] * nbins for _ in range(8)]
    hit = [[0] * nbins for _ in range(8)]
    seen_tot = [0] * 8; hit_tot = [0] * 8
    csum = [[0.0] * nbins for _ in range(8)]
    for pos, (n, tok, conf) in A.items():
        i = pos - first
        if i + 1 >= len(text): continue
        L = Lof(pos, meta, text, A)
        for j in range(min(n, 7)):
            if j > L: break          # a proposal after the first miss is not conditionally meaningful
            if i + 1 + j >= len(text): break
            b = min(nbins - 1, int(conf[j] * nbins))
            seen[j][b] += 1; seen_tot[j] += 1
            csum[j][b] += conf[j]
            if j < L:
                hit[j][b] += 1; hit_tot[j] += 1
    return seen, hit, seen_tot, hit_tot, csum

def main(rounds_fn, anchors_fn):
    meta_r, R = load(rounds_fn)
    meta, text, A = load_anchors(anchors_fn)
    first = meta["prompt_len"] - 1
    print(meta_r)
    print(f"text {len(text)} tokens, anchors {len(A)}")
    # ---- all-anchor view
    Ls = [Lof(p, meta, text, A) for p in sorted(A) if p - first + 1 < len(text)]
    Ls = [l for l in Ls if l is not None]
    hist = collections.Counter(Ls)
    print("L (proposals right of 7, every anchor):", " ".join(f"{l}:{hist[l]}" for l in range(8)), f" mean {mean(Ls):.3f}")
    seen, hit, st, ht, cs = calibration(meta, text, A)
    print("calibration (every anchor), P(hit_j | 1..j-1 hit): by position:")
    for j in range(7):
        print(f"  j={j+1} seen {st[j]:4d} hit-rate {ht[j]/max(st[j],1):.3f}")
    print("by confidence bin (all positions): bin, seen, hit rate, mean conf")
    for b in range(8):
        s = sum(seen[j][b] for j in range(7)); h = sum(hit[j][b] for j in range(7)); c = sum(cs[j][b] for j in range(7))
        print(f"  {b/8:.3f}-{(b+1)/8:.3f} seen {s:4d} hit {h/max(s,1):.3f} meanconf {c/max(s,1):.3f}")
    print("position x bin hit rate (seen):")
    for j in range(7):
        print("  j=%d " % (j + 1) + "  ".join(f"{hit[j][b]/seen[j][b]:.2f}({seen[j][b]})" if seen[j][b] else "  -   " for b in range(8)))
    # ---- the engine's rounds
    n = len(R)
    print(f"engine rounds {n}")
    def hist_of(key):
        c = collections.Counter(int(r[key]) for r in R)
        return " ".join(f"{k}:{c[k]}" for k in sorted(c))
    print("offered:", hist_of("n_off")); print("cut k:", hist_of("k_dec")); print("rows verified:", hist_of("rows")); print("tokens/round (committed):", hist_of("committed"))
    print("n_acc:", hist_of("n_acc")); print("cap_rows:", hist_of("cap_rows"))
    ends = collections.Counter()
    for r in R:
        k = int(r["k_dec"]); off = int(r["n_off"]); acc = int(r["n_acc"]); cap = int(r["cap_rows"])
        if k == 0:
            ends["plain, anchor row alone" + (" (an offer existed)" if off > 0 else " (no offer)")] += 1
        elif acc < k:
            ends["first wrong proposal"] += 1
        elif k == off and off == 7:
            ends["all 7 offered accepted"] += 1
        elif cap < 8 and k == cap - 1:
            ends["cap: window cut (position 2,051 / text end)"] += 1
        elif k == off:
            ends["offer exhausted (room < 7)"] += 1
        else:
            ends["policy cut, all accepted"] += 1
    print("how a round ended:")
    for k, v in ends.most_common():
        print(f"  {k:48s} {v:5d} {100*v/n:5.1f}%")
    # cut vs the best cut in hindsight, per round (cost: verify rows of the engine's table + the drafter's round)
    V0 = [4059, 4892, 5606, 6340, 6868, 7444, 8183, 8812]
    fixed = 1032
    over = under = exact = 0; wasted_rows = 0; lost_tok = 0; nr = 0
    kdiff = collections.Counter()
    for r in R:
        pos = int(r["pos"])
        if pos not in A or int(r["n_off"]) == 0: continue
        L = Lof(pos, meta, text, A); off = int(r["n_off"]); cap = int(r["cap_rows"])
        best = 0; bestr = 1.0 / (V0[0] + fixed)
        for kk in range(1, min(off, cap - 1) + 1):
            rate = (min(L, kk) + 1) / (V0[min(kk, 7)] + fixed)
            if rate > bestr: bestr = rate; best = kk
        k = int(r["k_dec"]); nr += 1
        kdiff[k - best] += 1
        if k > best: over += 1; wasted_rows += k - best
        elif k < best: under += 1; lost_tok += min(L, best) - min(L, k)
        else: exact += 1
    print(f"cut against the best cut in hindsight (per round, table costs): same {exact} ({100*exact/max(nr,1):.1f}%), too long {over} (rows beyond the best: {wasted_rows}), too short {under} (tokens given up: {lost_tok}); k - k_best:", " ".join(f"{d}:{kdiff[d]}" for d in sorted(kdiff)))
    # regret of the cut within the engine's own trajectory where L is known for all offered (policy cut k, true L over the table)
    # carry-over of the rejected tail
    tail = collections.Counter(); tails_T = []; fresh_L = []; overl = []
    misses = 0
    for r in R:
        pos = int(r["pos"])
        if pos not in A: continue
        n_, tok, conf = A[pos]
        L = Lof(pos, meta, text, A)
        if L is None or L >= n_: continue
        k = int(r["k_dec"]); acc = int(r["n_acc"])
        if k == 0: continue
        j = L                      # index of the first wrong proposal (0-based)
        apos = pos + acc + 1       # next anchor
        if not (k > acc and acc == L):   # only a miss the round VERIFIED (a window through the wrong proposal) is a rejected tail
            continue
        misses += 1
        rest = tok[j + 1:n_]
        i = apos - first
        T = 0
        while T < len(rest) and i + 1 + T < len(text) and rest[T] == text[i + 1 + T]:
            T += 1
        tails_T.append(T)
        if apos in A:
            fl = Lof(apos, meta, text, A)
            fresh_L.append(fl if fl is not None else 0)
            fn_, ftok, fconf = A[apos]
            m = 0
            while m < len(rest) and m < fn_ and rest[m] == ftok[m]:
                m += 1
            overl.append(m)
    print(f"rounds that ended at a wrong proposal: {misses}")
    if tails_T:
        c = collections.Counter(tails_T)
        print("  the old tail (proposals after the miss) matched the text after the replacement token for T tokens:", " ".join(f"{t}:{c[t]}" for t in sorted(c)), f"mean {mean(tails_T):.3f}")
        print(f"  fresh proposals at the next anchor: mean L {mean(fresh_L):.3f}; rounds where T>=1: {sum(1 for t in tails_T if t>=1)} ({100*sum(1 for t in tails_T if t>=1)/len(tails_T):.1f}%)")
        c2 = collections.Counter(overl)
        print("  fresh proposals share a prefix with the old tail of length:", " ".join(f"{t}:{c2[t]}" for t in sorted(c2)), f" -> rounds sharing nothing: {c2[0]} ({100*c2[0]/len(overl):.1f}%)")
        print(f"  tail would have beaten the fresh forecast in {sum(1 for t,f in zip(tails_T,fresh_L) if t>f)} rounds, equalled in {sum(1 for t,f in zip(tails_T,fresh_L) if t==f)}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
