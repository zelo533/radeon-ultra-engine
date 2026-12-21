#!/usr/bin/env python3
"""iqcmp.py REF.jsonl OTHER.jsonl [--questions Q1.jsonl,Q2.jsonl] [--name NAME]
Paired comparison of two rue-iq recordings on the questions both answered: accuracy (McNemar exact test on the discordant pairs), the smooth score log p(correct) (paired t test on the
differences, Wilcoxon signed-rank with the normal approximation, a bootstrap 95 % interval of the mean difference) and how many answers changed. Standard library only."""
import json, math, random, sys


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if "p" in r}


def binom_two_sided(k, n):  # P(X <= min(k, n-k)) * 2 for X ~ Bin(n, 1/2)
    if n == 0:
        return 1.0
    m = min(k, n - k)
    s = sum(math.comb(n, i) for i in range(m + 1)) / 2 ** n
    return min(1.0, 2 * s)


def normal_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2))


def wilcoxon(d):
    d = [x for x in d if x != 0]
    n = len(d)
    if n < 10:
        return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    tie_term = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        r = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = r
        t = j - i + 1
        tie_term += t ** 3 - t
        i = j + 1
    w = sum(ranks[i] for i in range(n) if d[i] > 0)
    mu = n * (n + 1) / 4
    var = n * (n + 1) * (2 * n + 1) / 24 - tie_term / 48
    z = (w - mu) / math.sqrt(var)
    return 2 * normal_sf(abs(z))


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    opt = dict(zip([x for x in sys.argv[1:] if x.startswith("--")], [None] * 9))
    qpath = None
    name = a[1]
    for i, x in enumerate(sys.argv):
        if x == "--questions":
            qpath = sys.argv[i + 1]
        if x == "--name":
            name = sys.argv[i + 1]
    A, B = load(a[0]), load(a[1])
    ids = sorted(set(A) & set(B))
    kinds = {}
    if qpath:
        for f in qpath.split(","):
            for l in open(f):
                q = json.loads(l)
                kinds[q["id"]] = q.get("kind", "?")
    n = len(ids)
    ok_a = [A[i]["ok"] for i in ids]
    ok_b = [B[i]["ok"] for i in ids]
    la = [math.log(A[i]["p"]) for i in ids]
    lb = [math.log(B[i]["p"]) for i in ids]
    d = [y - x for x, y in zip(la, lb)]
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    se = sd / math.sqrt(n)
    t = mean / se if se > 0 else 0.0
    p_t = 2 * normal_sf(abs(t))  # n >= 1000: the t distribution is the normal one
    only_a = sum(1 for x, y in zip(ok_a, ok_b) if x and not y)   # right in REF, wrong in OTHER
    only_b = sum(1 for x, y in zip(ok_a, ok_b) if y and not x)
    p_mc = binom_two_sided(only_a, only_a + only_b)
    random.seed(1)
    boots = []
    for _ in range(4000):
        s = 0.0
        for _ in range(n):
            s += d[random.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]
    changed = sum(1 for i in ids if A[i]["pick"] != B[i]["pick"])
    print(f"{name}: n {n}   REF correct {sum(ok_a)} ({100 * sum(ok_a) / n:.2f} %)   OTHER correct {sum(ok_b)} ({100 * sum(ok_b) / n:.2f} %)   difference {sum(ok_b) - sum(ok_a):+d} ({100 * (sum(ok_b) - sum(ok_a)) / n:+.2f} pp)")
    print(f"   discordant: right only in REF {only_a}, right only in OTHER {only_b}; McNemar exact two-sided p = {p_mc:.3f}; answers that changed (any letter) {changed} ({100 * changed / n:.1f} %)")
    print(f"   mean log p(correct): REF {sum(la) / n:.4f}  OTHER {sum(lb) / n:.4f}  paired difference {mean:+.4f} (s.e. {se:.4f}; t = {t:+.2f}, p = {p_t:.3f}; Wilcoxon p = {wilcoxon(d):.3f}; bootstrap 95 % [{lo:+.4f}, {hi:+.4f}])")
    if kinds:
        for k in sorted(set(kinds.values())):
            sel = [i for i in ids if kinds.get(i) == k]
            if not sel:
                continue
            ra, rb = sum(A[i]["ok"] for i in sel), sum(B[i]["ok"] for i in sel)
            dd = [math.log(B[i]["p"]) - math.log(A[i]["p"]) for i in sel]
            print(f"   {k:10s} n {len(sel):4d}: correct {ra} -> {rb} ({rb - ra:+d}), mean d log p {sum(dd) / len(sel):+.4f}")
    mde = 2.8 * math.sqrt((only_a + only_b) / n) / math.sqrt(n) * 100 if (only_a + only_b) else 0
    print(f"   (at this noise a paired accuracy difference of about {mde:.1f} pp can be told from zero with 80 % power at p < 0.05)")


main()
