#!/usr/bin/env python3
"""Offline replay of cut rules on a round trace (RUE_ROUND_TRACE, written by RoundLoop).

The trace of a run with a FIXED full window (RUE_DRAFT_K=7 with --draft dflash2: every round verifies the anchor and all 7 proposals) holds, per round, the offered confidences and the
match length L (= number of accepted drafts, exact when the whole offer was verified). Each round is then a sample (conf[1..7], L): a cut rule that chooses k rows from the confidences
alone gets min(L, k) + 1 tokens for verify(k + 1) + the drafter's cost. The replay prices a rule as sum(tokens) / sum(ms) over the samples (the anchors are those a full window visits, not the ones
the rule itself would visit: a bootstrap, not a run). Used to rank rules and to project what a cheaper window row or drafter would give.

usage: round_trace_replay.py TRACE [--drafter 1] [--regime 1] [--draft-ms 0.9] [--host-ms 0.11] [--row-scale 1.0] [--plain-ms 4.145]
       round_trace_replay.py TRACE --drafter 0 --mtp [--draft-ms 0.102 --draft-step-ms 0.147]     (MTP trace of RUE_DRAFT_K=4 RUE_DRAFT_NO_GATE=1: fixed depths and the margin gate)
line format: regime drafter position rows n_acc L n_offered conf_1 .. conf_n | known K
"""
import argparse, math

V0 = [4.145, 5.190, 6.188, 7.042, 8.286, 9.257, 10.445, 11.405]   # verify(W) ms, W = 1..8, 800 positions, all rows accepted (wm-a.md section 5)

def prior(c):   # AcceptStats::conf_bin_prior
    b = min(7, int(c * 8))
    return 0.95 if b >= 7 else 0.97 * (b + 0.5) / 8

def load(path, drafter, regime):
    rows = []
    for line in open(path):
        head, _, _ = line.partition("|")
        f = head.split()
        reg, d, pos, nrows, nacc, L, noff = (int(x) for x in f[:7])
        if d != drafter or reg != regime or noff < (4 if drafter == 0 else 7):
            continue
        conf = [float(x) for x in f[7:7 + noff]]
        rows.append((conf, L))
    return rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--drafter", type=int, default=1)
    ap.add_argument("--regime", type=int, default=1)
    ap.add_argument("--draft-ms", type=float, default=0.9)
    ap.add_argument("--host-ms", type=float, default=0.11)
    ap.add_argument("--row-scale", type=float, default=1.0, help="scale of the per-added-row cost of the window (1.0 = measured)")
    ap.add_argument("--plain-ms", type=float, default=V0[0])
    ap.add_argument("--draft-step-ms", type=float, default=0.0, help="drafter cost per chain step (MTP: the chain runs its whole depth whatever the gate offers)")
    ap.add_argument("--mtp", action="store_true", help="MTP trace: fixed depths and the margin gate instead of the DFlash2 rules")
    a = ap.parse_args()
    data = load(a.trace, a.drafter, a.regime)
    if not data:
        raise SystemExit("no usable rounds")
    base = a.plain_ms
    V = [base + (V0[w] - V0[0]) * a.row_scale for w in range(8)]   # V[w-1] = verify of w rows
    over = a.draft_ms + a.host_ms + a.draft_step_ms * 4   # the cost charged to every round: the whole chain (MTP depth 4) or the DFlash2 round
    def cost(k):   # k = drafts verified (0 = plain round: no drafter run needed, but the offer was computed: charge it)
        return V[k] + over
    def tok(L, k):
        return min(L, k) + 1
    def total(choose):
        T = M = 0.0
        for conf, L in data:
            k = choose(conf)
            T += tok(L, k)
            M += cost(k)
        return T, M
    def report(name, choose):
        T, M = total(choose)
        ks = [choose(c) for c, _ in data]
        print("%-34s %6.1f tok/s  tokens/round %.3f  ms/round %.3f  mean rows %.2f" % (name, 1000.0 * T / M, T / len(data), M / len(data), 1 + sum(ks) / len(ks)))
    if a.mtp:
        def mk(d):
            return lambda conf: min(d, len(conf))
        for d in (1, 2, 3, 4):
            T = M = 0.0
            for conf, L in data:
                k = min(d, len(conf))
                T += tok(L, k)
                M += V[k] + a.host_ms + a.draft_ms + a.draft_step_ms * d
            print("%-34s %6.1f tok/s  tokens/round %.3f  ms/round %.3f" % ("MTP fixed depth %d" % d, 1000.0 * T / M, T / len(data), M / len(data)))
        gate = (0.5, 1.0, 2.0, 2.0)
        def gk(conf):
            for j in range(min(3, len(conf))):
                if conf[j] < 1 - math.exp(-gate[j] / 2):
                    return j + 1
            return len(conf)
        report("MTP depth 4, margin gate 0.5/1/2", gk)
        return
    print("rounds %d, drafter %d, regime %d, plain %.3f ms, row scale %.2f, draft+host %.2f ms; V = %s" % (len(data), a.drafter, a.regime, base, a.row_scale, over, " ".join("%.2f" % v for v in V)))
    for k in (0, 2, 3, 4, 5, 6, 7):
        report("fixed k = %d" % k, lambda conf, k=k: k)
    for c in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
        report("cut at conf %.2f" % c, lambda conf, c=c: next((j for j, x in enumerate(conf) if x < c), len(conf)))
    def expected(conf, k):
        s, e = 1.0, 1.0
        for j in range(k):
            s *= prior(conf[j])
            e += s
        return e
    def ratio_rule(conf):   # Policy::decide today: argmax E(k) / ms(k) per round
        best, bk = expected(conf, 0) / cost(0), 0
        for k in range(1, len(conf) + 1):
            r = expected(conf, k) / cost(k)
            if r > best:
                best, bk = r, k
        return bk
    report("calibrated, max E / ms (policy)", ratio_rule)
    lam = 0.45
    for _ in range(30):   # Dinkelbach: the long-run rate lam* is the fixed point of argmax E - lam ms
        def lam_rule(conf, lam=lam):
            best, bk = expected(conf, 0) - lam * cost(0), 0
            for k in range(1, len(conf) + 1):
                v = expected(conf, k) - lam * cost(k)
                if v > best:
                    best, bk = v, k
            return bk
        T, M = total(lam_rule)
        if abs(T / M - lam) < 1e-7:
            break
        lam = T / M
    report("calibrated, max E - lam ms (lam=%.3f)" % lam, lam_rule)
    lam = 0.45
    for _ in range(30):
        def orc(conf, lam=lam, L=None):
            return 0
        T = M = 0.0
        ks = []
        for conf, L in data:
            best, bk = None, 0
            for k in range(0, len(conf) + 1):
                v = tok(L, k) - lam * cost(k)
                if best is None or v > best:
                    best, bk = v, k
            ks.append(bk)
            T += tok(L, bk)
            M += cost(bk)
        if abs(T / M - lam) < 1e-7:
            break
        lam = T / M
    print("%-34s %6.1f tok/s  tokens/round %.3f  ms/round %.3f  mean rows %.2f" % ("oracle (hindsight L, upper bound)", 1000.0 * T / M, T / len(data), M / len(data), 1 + sum(ks) / len(ks)))

main()
