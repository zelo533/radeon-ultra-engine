#!/usr/bin/env python3
"""Routing statistics and VRAM expert-cache simulation from m5n_route dumps.

route_sim.py ROUTE.bin [--idx ROUTE.idx] [--budgets 8,10,12,13,14,15,16]
Records: int32 layer, n_tok, n_used, ids[n_used*n_tok]; ubatches in order, layers in order inside an ubatch.
Train/test split: the first half of the tokens fixes static placements (frequency), all policies are scored on the second half
(tokens in order, i.e. as if decoded one by one).
"""
import argparse, struct, sys
import numpy as np
from collections import OrderedDict

P_EXPERT = 768 * 4096 * 2
BPW = {"mxfp4": 4.25, "iq4_xs": 4.25, "iq3_s": 3.4375, "q3_k": 3.4375, "iq2_s": 2.5, "iq2_xxs": 2.0625, "iq1_m": 1.75}

def load(path):
    raw = open(path, "rb").read()
    off = 0
    per_layer = {}
    while off < len(raw):
        il, nt, nu = struct.unpack_from("<3i", raw, off); off += 12
        ids = np.frombuffer(raw, dtype=np.int32, count=nt * nu, offset=off).reshape(nt, nu); off += 4 * nt * nu
        per_layer.setdefault(il, []).append(ids)
    layers = sorted(per_layer)
    seqs = {il: np.concatenate(per_layer[il]) for il in layers}
    n = min(v.shape[0] for v in seqs.values())
    return layers, {il: seqs[il][:n] for il in layers}, n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("route"); ap.add_argument("--budgets", default="8,10,12,13,14,15,16")
    ap.add_argument("--n-expert", type=int, default=512)
    ap.add_argument("--test-tokens", type=int, default=6000)
    a = ap.parse_args()
    layers, seqs, n = load(a.route)
    L, E = len(layers), a.n_expert
    print(f"tokens {n}, moe layers {L} {layers[:3]}..{layers[-1]}, slots/token {L * seqs[layers[0]].shape[1]}")
    half = n // 2
    # frequency stats
    freq = np.zeros((L, E)); freq_te = np.zeros((L, E))
    for k, il in enumerate(layers):
        np.add.at(freq[k], seqs[il][:half].ravel(), 1)
        np.add.at(freq_te[k], seqs[il][half:].ravel(), 1)
    tot = freq.sum(1, keepdims=True)
    srt = -np.sort(-freq, axis=1) / tot
    cum = np.cumsum(srt, axis=1)
    print("coverage of routing slots by the most used experts of each layer (train half), mean over layers:")
    for frac in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        k = int(E * frac)
        print(f"  top {int(frac*100):2d}% experts -> {100*cum[:, k-1].mean():5.1f}% of slots (min layer {100*cum[:, k-1].min():5.1f}%)")
    never = (freq + freq_te == 0).sum()
    print(f"experts never used in {n} tokens: {never} of {L*E}")
    # temporal locality: overlap of token t's experts with token t-1's (same layer)
    ov = []
    for il in layers:
        s = seqs[il]
        a_ = np.sort(s[1:], 1); b_ = np.sort(s[:-1], 1)
        inter = [len(np.intersect1d(x, y, assume_unique=True)) for x, y in zip(a_[:4000], b_[:4000])]
        ov.append(np.mean(inter))
    print(f"mean experts shared with the previous token (of {s.shape[1]}): {np.mean(ov):.2f}  (random would be {s.shape[1]**2/E:.2f})")

    test = {il: seqs[il][half:half + a.test_tokens] for il in layers}
    nt = min(n - half, a.test_tokens)
    slots = nt * L * test[layers[0]].shape[1]
    budgets = [float(x) for x in a.budgets.split(",")]
    print("\nhit rate (fraction of routed expert reads served from VRAM) on the test half:")
    print(f"{'format':8s} {'GB':>5s} {'cap':>6s} {'%exp':>5s} {'static':>7s} {'lru':>7s} {'stat50+lru':>10s} {'lfu-decay':>9s}")
    for fmt in ("mxfp4", "iq3_s", "iq2_s", "iq2_xxs"):
        size = P_EXPERT * BPW[fmt] / 8
        for gb in budgets:
            cap = int(gb * 1e9 // size)
            cap = min(cap, L * E)
            # static: best experts by train frequency, global ranking (frequency normalised per layer is the same as raw here)
            order = np.dstack(np.unravel_index(np.argsort(-freq, axis=None), freq.shape))[0]
            static = np.zeros((L, E), bool)
            for (k, e) in order[:cap]: static[k, e] = True
            hit_s = sum(static[k][test[il]].sum() for k, il in enumerate(layers)) / slots
            # LRU over (layer, expert), tokens in order, layers in order
            def run_lru(pinned_cap):
                pinned = np.zeros((L, E), bool)
                for (k, e) in order[:pinned_cap]: pinned[k, e] = True
                lru = OrderedDict(); room = cap - pinned_cap; hits = 0
                for t in range(nt):
                    for k, il in enumerate(layers):
                        for e in test[il][t]:
                            if pinned[k, e]: hits += 1; continue
                            key = k * E + int(e)
                            if key in lru: hits += 1; lru.move_to_end(key)
                            else:
                                lru[key] = 1
                                if len(lru) > room: lru.popitem(last=False)
                return hits / slots
            hit_l = run_lru(0) if cap < L * E else 1.0
            hit_m = run_lru(cap // 2) if cap < L * E else 1.0
            # LFU with exponential decay (score += 1 on use, *= 0.999 per token), keep top cap: approximate by periodic refresh
            score = freq.copy(); cache = static.copy(); hits = 0
            for t in range(nt):
                for k, il in enumerate(layers):
                    ids = test[il][t]
                    hits += cache[k][ids].sum()
                    score[k] *= 0.999; score[k][ids] += 1
                if t % 64 == 63:
                    o2 = np.dstack(np.unravel_index(np.argsort(-score, axis=None), score.shape))[0]
                    cache[:] = False
                    for (k, e) in o2[:cap]: cache[k, e] = True
            hit_f = hits / slots
            print(f"{fmt:8s} {gb:5.1f} {cap:6d} {100*cap/(L*E):5.1f} {100*hit_s:6.1f}% {100*hit_l:6.1f}% {100*hit_m:9.1f}% {100*hit_f:8.1f}%")

if __name__ == "__main__":
    main()
