#!/usr/bin/env python3
"""Simulation of cheaper first stages for the greedy output head on real final hidden states (CPU, read-only).
usage: headsim.py MODEL XDIR OUT NCAL NHOLD
Reads output.weight (Q6_K, 248,320 x 2,048) and the recorded x_final vectors (float32 [pos][2048]); for several
first-stage designs (bits of the high part of q, precision of the group scale) it measures, per position, with the
engine's guard rule (32 candidates per workgroup of 1,024 rows, tau = 32nd best approximate score, kappa per workgroup
= max |E-A| / ||x|| over the calibration positions, times 1.5): the number of unsafe workgroups and the number of rows
whose approximate score can still reach the best exact candidate (row-level survivors)."""
import sys, os, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gg import parse

ROWS, K, WG, NC = 248320, 2048, 1024, 32

def load_head(path):
    kv, ts = parse(path); mm = np.memmap(path, dtype=np.uint8, mode='r')
    t = [x for x in ts if x[0] == 'output.weight'][0]; off = t[3]
    b = np.asarray(mm[off: off + ROWS * 8 * 210]).reshape(ROWS * 8, 210)
    n = b.shape[0]
    ql = b[:, 0:128].reshape(n, 2, 2, 32); qh = b[:, 128:192].reshape(n, 2, 32)
    a0 = (ql[:, :, 0] & 15) | (((qh >> 0) & 3) << 4); a1 = (ql[:, :, 1] & 15) | (((qh >> 2) & 3) << 4)
    a2 = (ql[:, :, 0] >> 4) | (((qh >> 4) & 3) << 4); a3 = (ql[:, :, 1] >> 4) | (((qh >> 6) & 3) << 4)
    q = np.concatenate([a0, a1, a2, a3], axis=2).reshape(ROWS, 8, 256)          # 0..63
    sc = b[:, 192:208].view(np.int8).reshape(ROWS, 8, 16)
    d = b[:, 208:210].copy().view(np.float16).reshape(ROWS, 8).astype(np.float32)
    rr = np.random.default_rng(3); Rm = rr.integers(1, 2**63, size=210, dtype=np.uint64) | np.uint64(1)
    h = np.empty(n, np.uint64)
    for c0 in range(0, n, 65536): h[c0:c0 + 65536] = (b[c0:c0 + 65536].astype(np.uint64) * Rm).sum(1)
    rowh = (h.reshape(ROWS, 8) * (np.arange(1, 9, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15))).sum(1)
    u, inv, cnt = np.unique(rowh, return_inverse=True, return_counts=True)
    print('head rows', ROWS, 'unique rows', u.size, 'rows that are a duplicate of an earlier row', ROWS - u.size, 'largest group', cnt.max(), flush=True)
    dup_rows = np.nonzero(cnt[inv] > 1)[0]
    print('first duplicated row ids', dup_rows[:20], flush=True)
    return q, sc, d

def dequant(q, sc, d, qhat=None, schat=None):
    qv = (q.astype(np.float32) if qhat is None else qhat) - 32.0
    s = (sc.astype(np.float32) if schat is None else schat)
    out = np.empty((ROWS, 8, 256), np.float32)
    for r0 in range(0, ROWS, 16384):
        sl = slice(r0, r0 + 16384)
        w = qv[sl].reshape(-1, 8, 16, 16) * s[sl][:, :, :, None]
        out[sl] = (w * d[sl][:, :, None, None]).reshape(-1, 8, 256)
    return out.reshape(ROWS, K)

def design(q, sc, name):
    """returns (W~ or None for exact, bytes per row)"""
    kind, b, s = name
    if kind == 'exact': return None, 0
    shift = 6 - b; qhat = ((q >> shift).astype(np.float32) * (1 << shift)) + ((1 << shift) - 1) / 2.0
    scf = sc.astype(np.float32)
    if s == 'sc8': sh, sbytes = scf, 16
    elif s == 'sc4':                       # sign + 3 bit geometric magnitude (ratio sqrt 2) per group of 16
        mag = np.abs(scf); lv = 127.0 * 2.0 ** (-(7 - np.arange(8)) / 2.0)
        idx = np.abs(mag[..., None] - lv).argmin(-1); sh = np.sign(scf) * lv[idx]; sbytes = 8
    elif s == 'sc32':                      # one signed scale per 32 weights: the one with the larger magnitude of the pair
        m = scf.reshape(ROWS, 8, 8, 2); pick = np.where(np.abs(m[..., 0]) >= np.abs(m[..., 1]), m[..., 0], m[..., 1])
        sh = np.repeat(pick, 2, axis=-1); sbytes = 8
    elif s == 'sgn':                       # sign per group + one magnitude per super-block (mean |sc|)
        sh = np.sign(scf) * np.abs(scf).mean(-1, keepdims=True); sbytes = 2 + 1
    else: raise ValueError(s)
    return dequant(q, sc, np.ones(1, np.float32).repeat(1) if False else DREF[0], qhat, sh), (b * 32 + sbytes + 2) * 8

DREF = [None]

def main():
    path, xdir, out, ncal, nhold = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    t0 = time.time(); q, sc, d = load_head(path); DREF[0] = d
    Wex = dequant(q, sc, d)
    rn = np.sqrt((Wex.astype(np.float64) ** 2).sum(1)).astype(np.float32)
    print('loaded', time.time() - t0, 'row norm pct', np.percentile(rn, [0, 1, 5, 25, 50, 75, 95, 99, 100]), flush=True)
    rng = np.random.default_rng(7)
    def sample(names, n):
        per = n // len(names); X = []
        for nm in names:
            a = np.memmap(f'{xdir}/{nm}.f32', dtype=np.float32, mode='r').reshape(-1, K)
            ix = np.sort(rng.choice(a.shape[0], per, replace=False)); X.append(np.asarray(a[ix]))
        return np.concatenate(X)
    Xcal = sample(['code', 'prose', 'long', 'think'], ncal); Xhold = sample(['hold'], nhold)
    nwg = (ROWS + WG - 1) // WG; pad = nwg * WG - ROWS
    designs = [('exact', 0, ''), ('pre', 2, 'sc8'), ('pre', 1, 'sc8'), ('pre', 3, 'sc8'), ('pre', 2, 'sc4'), ('pre', 1, 'sc4'), ('pre', 1, 'sgn'), ('pre', 2, 'sgn')]
    import re
    hk = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src', 'engine', 'head_kappa.hpp')).read(); kv_eng = np.array([float(x) for x in re.findall(r'(\d\.\d+)f', hk.split('kHeadKappaHi2')[1])][:243]); rscale = [None]
    CH = 128
    def logits(W, X):
        return X @ W.T
    # exact pass: record L*, argmax, ||x||, and for the row-norm study
    res = {'rows': ROWS, 'nwg': nwg, 'ncal': len(Xcal), 'nhold': len(Xhold), 'row_norm_pct': [float(v) for v in np.percentile(rn, [0, 1, 5, 25, 50, 75, 95, 99, 100])]}
    Ls = {}; am = {}; xn = {}
    for tag, X in (('cal', Xcal), ('hold', Xhold)):
        L = []; A_ = []; XN = []
        for c0 in range(0, len(X), CH):
            E = logits(Wex, X[c0:c0 + CH]); A_.append(E.argmax(1)); L.append(E.max(1)); XN.append(np.sqrt((X[c0:c0 + CH].astype(np.float64) ** 2).sum(1)))
        Ls[tag] = np.concatenate(L); am[tag] = np.concatenate(A_); xn[tag] = np.concatenate(XN)
    # Cauchy-Schwarz row skip with the exact best logit known (upper bound of what a norm table could ever skip)
    skip = []
    for tag in ('hold',):
        thr = Ls[tag] / xn[tag]                       # a row can win only if ||w|| >= L*/||x||
        skip = [(rn < t).mean() for t in thr]
    res['cs_skip_fraction_hold'] = {'mean': float(np.mean(skip)), 'p5': float(np.percentile(skip, 5)), 'p50': float(np.median(skip)), 'p95': float(np.percentile(skip, 95))}
    res['L_over_xnorm_pct'] = [float(v) for v in np.percentile(Ls['hold'] / xn['hold'], [1, 5, 50, 95, 99])]
    res['argmax_row_norm_pct'] = [float(v) for v in np.percentile(rn[am['hold']], [1, 5, 50, 95, 99])]
    print('cs skip', res['cs_skip_fraction_hold'], flush=True)
    res['designs'] = {}
    for (kind, b, s) in designs[1:]:
        t1 = time.time(); Wa, rowbits = design(q, sc, (kind, b, s))
        if rowbits == 0: continue
        rowbytes = (rowbits // 8) * 8        # bytes per row = bytes per super-block x 8
        kappa = np.zeros(nwg, np.float64)
        stats = {}
        for tag, X in (('cal', Xcal), ('hold', Xhold)):
            nuns = []; surv = []; surv_nc = []; viol = 0; nwg0 = 0; kapmax = []
            for c0 in range(0, len(X), CH):
                Xc = X[c0:c0 + CH]; E = logits(Wex, Xc); A = logits(Wa, Xc); xnc = np.sqrt((Xc.astype(np.float64) ** 2).sum(1)).astype(np.float32)
                err = np.abs(E - A) / xnc[:, None]
                if pad: err = np.concatenate([err, np.zeros((err.shape[0], pad), np.float32)], 1); A = np.concatenate([A, np.full((A.shape[0], pad), -1e30, np.float32)], 1); E = np.concatenate([E, np.full((E.shape[0], pad), -1e30, np.float32)], 1)
                if tag == 'cal':
                    kappa = np.maximum(kappa, err.reshape(len(Xc), nwg, WG).max(2).max(0)); continue
                A3 = A.reshape(len(Xc), nwg, WG); E3 = E.reshape(len(Xc), nwg, WG)
                part = np.argpartition(-A3, NC, axis=2)[:, :, :NC]
                top = np.take_along_axis(A3, part, 2); tau = top.min(2)
                Ec = np.take_along_axis(E3, part, 2); Lstar = Ec.max((1, 2))
                kuse = kappa if rscale[0] is None else kappa * rscale[0]
                marg = (1.5 * kuse[None, :] * xnc[:, None])
                unsafe = (tau + marg >= Lstar[:, None])                        # per workgroup
                # a workgroup that holds the winner as a candidate and whose tau is below it is safe by the rule; the rule is the engine's
                nuns.append(unsafe.sum(1))
                reach = (A3 + marg[:, :, None] >= Lstar[:, None, None])         # rows that can still reach L*
                surv.append(reach.reshape(len(Xc), -1).sum(1))
                amx = E3.reshape(len(Xc), -1).argmax(1); winner_ok = reach.reshape(len(Xc), -1)[np.arange(len(Xc)), amx]
                viol += int((~winner_ok).sum())
            if tag == 'cal' and rscale[0] is None:
                rscale[0] = float(kv_eng.mean() / kappa.mean()); print('kappa scale to the engine table (97,002 positions):', rscale[0], flush=True)
            if tag == 'hold':
                nuns = np.concatenate(nuns); surv = np.concatenate(surv)
                stats = {'bytes_per_row': rowbytes, 'pre_MB': rowbytes * ROWS / 1e6, 'kappa_mean_mine': float(kappa.mean()), 'kappa_scaled_mean': float((kappa * rscale[0]).mean()), 'kappa_scale': rscale[0],
                         'p_zero_unsafe': float((nuns == 0).mean()), 'mean_unsafe_wg': float(nuns.mean()), 'p95_unsafe_wg': float(np.percentile(nuns, 95)),
                         'mean_survivor_rows': float(surv.mean()), 'p50_survivor_rows': float(np.median(surv)), 'p95_survivor_rows': float(np.percentile(surv, 95)), 'p99_survivor_rows': float(np.percentile(surv, 99)),
                         'violations': viol, 'n': int(len(nuns))}
        res['designs'][f'b{b}_{s}'] = stats
        print(f'b{b} {s}: {stats}  ({time.time()-t1:.0f}s)', flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    json.dump(res, open(out, 'w'), indent=1)
    print('done', time.time() - t0)

main()
