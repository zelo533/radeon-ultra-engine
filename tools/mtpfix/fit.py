#!/usr/bin/env python3
"""fit.py: the corrections of the draft head, fitted on the fit prompts and judged on the held-out prompts only.

  fit.py --data data.npz --job NAME=PREFIX ... --model GGUF --out results.json [--methods headroom,bias,lowrank,rerank] [--frac 1.0] [--ranks 8,32,128]

Choice set = the head's top-16 candidates. Every method re-scores them; the stock proposal is the card's own pick. A held-out sample counts for its step j only when the stock chain
was right up to j-1 (that is what the card's chain was fed); see notes for what this leaves out.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fitlib import *
from mkdata import load_job


def split_fit(D, mask_fit, frac=1.0, seed=0):
    """fit rows split by request into train / validation (20 % of the requests); frac = share of the train requests used (learning curve)."""
    rng = np.random.default_rng(seed)
    gids = np.unique(D.gid[mask_fit])
    rng.shuffle(gids)
    nval = max(1, int(0.2 * len(gids)))
    val = set(gids[:nval].tolist())
    tr = gids[nval:]
    tr = set(tr[:max(1, int(frac * len(tr)))].tolist())
    in_val = np.array([g in val for g in D.gid])
    in_tr = np.array([g in tr for g in D.gid])
    return mask_fit & in_tr, mask_fit & in_val


def report(name, D, pick_hit, mask, res):
    """conditional acceptance per step on the masked rows: stock vs the method; paired gain with its spread over requests."""
    stock = D.d["eng_tok"] == D.truth
    out = {}
    for k in range(4):
        m = mask & (D.j == k)
        if not m.any():
            continue
        g = pick_hit[m].astype(float) - stock[m].astype(float)
        per_req = {}
        for gid, v in zip(D.gid[m], g):
            per_req.setdefault(int(gid), []).append(v)
        means = [np.mean(v) for v in per_req.values()]
        mean, lo, hi = request_bootstrap(means)
        out[k] = {"n": int(m.sum()), "stock": float(stock[m].mean()), "method": float(pick_hit[m].mean()), "gain": float(g.mean()), "gain_req_mean": mean, "gain_ci95": [lo, hi],
                  "requests": len(per_req)}
    res[name] = out
    line = "  ".join(f"d{k + 1} {o['stock']:.3f}->{o['method']:.3f} ({o['gain']:+.3f}, req-ci [{o['gain_ci95'][0]:+.3f},{o['gain_ci95'][1]:+.3f}])" for k, o in out.items())
    print(f"{name:34s} {line}", flush=True)
    return out


def headroom(D, mask, res):
    out = {}
    for k in range(4):
        m = mask & (D.j == k)
        if not m.any():
            continue
        y = D.y[m]
        row = {"n": int(m.sum()), "stock_pick": float((D.d["eng_tok"][m] == D.truth[m]).mean()), "host_top1": float((y == 0).mean())}
        for c in (2, 4, 8, 16):
            row[f"in_top{c}"] = float(((y >= 0) & (y < c)).mean())
        out[k] = row
    res["headroom"] = out
    print("headroom (held-out): truth in top-c of the head (host rebuild), and the card's own pick:")
    for k, r in out.items():
        print(f"  step {k + 1}: n {r['n']}  stock {r['stock_pick']:.3f}  top1 {r['host_top1']:.3f}  top2 {r['in_top2']:.3f}  top4 {r['in_top4']:.3f}  top8 {r['in_top8']:.3f}  top16 {r['in_top16']:.3f}", flush=True)


def fit_bias(D, tr, va, rng_seed=0, epochs=12, lr=0.03, l2=1e-4, per_step=True):
    """score = clog + b[step, token]: one bias per candidate token and step (tokens unseen in the fit rows get 0)."""
    ids = np.unique(D.cand[tr | va])
    index = {int(t): i + 1 for i, t in enumerate(ids)}
    flat = D.cand.ravel()
    ci = np.array([index.get(int(t), 0) for t in flat], dtype=np.int64).reshape(D.cand.shape)
    B = np.zeros((4, len(ids) + 1))
    opt = Adam([B], lr=lr, wd=l2)
    rng = np.random.default_rng(rng_seed)
    best, bestB, bad = 1e9, None, 0
    rows = np.nonzero(tr)[0]
    for ep in range(epochs):
        perm = rng.permutation(rows)
        for b0 in range(0, len(perm), 4096):
            ix = perm[b0:b0 + 4096]
            jj = D.j[ix] if per_step else np.zeros(len(ix), np.int64)
            sc = D.clog[ix] + B[jj[:, None], ci[ix]]
            loss, delta = ce_and_delta(sc, D.y[ix])
            g = np.zeros_like(B)
            np.add.at(g, (np.repeat(jj, 16), ci[ix].ravel()), delta.ravel())
            g[:, 0] = 0
            opt.step([g])
            B[:, 0] = 0
        v = np.nonzero(va)[0]
        jj = D.j[v] if per_step else np.zeros(len(v), np.int64)
        vl, _ = ce_and_delta(D.clog[v] + B[jj[:, None], ci[v]], D.y[v])
        if vl < best - 1e-5:
            best, bestB, bad = vl, B.copy(), 0
        else:
            bad += 1
            if bad >= 2:
                break
    return bestB, index, best


def apply_bias(D, B, index, per_step=True):
    flat = D.cand.ravel()
    ci = np.array([index.get(int(t), 0) for t in flat], dtype=np.int64).reshape(D.cand.shape)
    jj = D.j if per_step else np.zeros(D.n, np.int64)
    return D.clog + B[jj[:, None], ci]


def candidate_rows(D, model_path):
    """float32 output-matrix rows for every token that is ever a candidate: (table, index dict)."""
    from q6k import Gguf
    ids = np.unique(D.cand)
    g = Gguf(model_path)
    W = g.q6k_rows("output.weight", ids)
    return W, {int(t): i for i, t in enumerate(ids)}


class LowRank:
    """x' = x + (d * x) + U (V^T x);  candidate logit = stock logit + W_c . (x' - x)."""

    def __init__(self, r, seed=0, scale=0.02):
        rng = np.random.default_rng(seed)
        self.d = np.zeros(2048)
        self.U = np.zeros((2048, r))
        self.V = rng.normal(0, scale, (2048, r))
        self.r = r

    def params(self):
        return [self.d, self.U, self.V] if self.r else [self.d]

    def delta_x(self, x):
        dx = x * self.d[None, :]
        if self.r:
            dx = dx + (x @ self.V) @ self.U.T
        return dx


def lowrank_scores(D, Wc, cidx, x, rows, lr_model, ci_rows):
    dx = lr_model.delta_x(x[rows])
    Wcand = Wc[ci_rows[rows]]                         # [n,16,2048]
    return D.clog[rows] + np.einsum("nkd,nd->nk", Wcand, dx)


def fit_lowrank(D, Wc, ci, tr, va, r, j, epochs=25, lr=2e-3, l2=1e-5, seed=0, batch=512, verbose=True):
    m = LowRank(r, seed)
    opt = Adam(m.params(), lr=lr, wd=l2)
    rows = np.nonzero(tr & (D.j == j))[0]
    vrows = np.nonzero(va & (D.j == j))[0]
    X = D.d["x"]
    rng = np.random.default_rng(seed)
    best, best_p, bad = 1e9, None, 0

    def vloss():
        tot, n = 0.0, 0
        for b0 in range(0, len(vrows), 2048):
            ix = vrows[b0:b0 + 2048]
            x = X[ix].astype(np.float32)
            dx = m.delta_x(x)
            sc = D.clog[ix] + np.einsum("nkd,nd->nk", Wc[ci[ix]], dx)
            l, _ = ce_and_delta(sc, D.y[ix])
            tot += l * len(ix)
            n += len(ix)
        return tot / max(n, 1)

    for ep in range(epochs):
        perm = rng.permutation(rows)
        for b0 in range(0, len(perm), batch):
            ix = perm[b0:b0 + batch]
            x = X[ix].astype(np.float32)
            dx = m.delta_x(x)
            Wk = Wc[ci[ix]]
            sc = D.clog[ix] + np.einsum("nkd,nd->nk", Wk, dx)
            loss, delta = ce_and_delta(sc, D.y[ix])
            gdx = np.einsum("nk,nkd->nd", delta, Wk)          # d loss / d dx
            gd = (gdx * x).sum(0)
            grads = [gd]
            if r:
                gU = gdx.T @ (x @ m.V)                       # [2048, r]
                gV = x.T @ (gdx @ m.U)                       # [2048, r]
                grads += [gU, gV]
            opt.step(grads)
        vl = vloss()
        if verbose:
            print(f"    lowrank r={r} step {j + 1} epoch {ep}: val CE {vl:.4f}", flush=True)
        if vl < best - 1e-5:
            best, best_p, bad = vl, [p.copy() for p in m.params()], 0
        else:
            bad += 1
            if bad >= 3:
                break
    for p, q in zip(m.params(), best_p):
        p[...] = q
    return m, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--job", action="append", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--methods", default="headroom,bias,rerank,lowrank")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--ranks", default="8,32")
    ap.add_argument("--hidden", default="0,32")
    ap.add_argument("--save-scores", default="")
    args = ap.parse_args()
    t0 = time.time()
    seqs = {}
    for ji, spec in enumerate(args.job):
        name, rest = spec.split("=", 1)
        prefix = rest.partition(":")[0]
        _, sq, _ = load_job(prefix)
        for r, s in sq.items():
            seqs[(ji, r)] = s
    D = Data(args.data, seqs)
    fitm, test = D.set == 0, D.set == 1
    print(f"{D.n} rows; fit {int(fitm.sum())} (requests {len(np.unique(D.gid[fitm]))}), held out {int(test.sum())} (requests {len(np.unique(D.gid[test]))}); {time.time() - t0:.0f} s", flush=True)
    tr, va = split_fit(D, fitm, args.frac)
    print(f"train rows {int(tr.sum())}, validation rows {int(va.sum())} (frac {args.frac})", flush=True)
    res = {"n_rows": D.n, "n_fit": int(fitm.sum()), "n_test": int(test.sum()), "frac": args.frac, "train_rows": int(tr.sum())}
    methods = args.methods.split(",")
    scores = {}
    if "headroom" in methods:
        headroom(D, test, res)
        report("host top-1 (the card's rule rebuilt)", D, (D.y == 0), test, res)
    if "bias" in methods:
        B, index, vl = fit_bias(D, tr, va)
        sc = apply_bias(D, B, index)
        hit = sc.argmax(1) == np.where(D.y >= 0, D.y, -2)
        report("per-token bias per step", D, hit, test, res)
        scores["bias"] = sc
        B1, index1, _ = fit_bias(D, tr, va, per_step=False)
        sc1 = apply_bias(D, B1, index1, per_step=False)
        report("per-token bias, one for all steps", D, sc1.argmax(1) == np.where(D.y >= 0, D.y, -2), test, res)
    if "rerank" in methods:
        uni = {}
        counts = np.bincount(D.truth[tr].astype(np.int64), minlength=1)
        tot = counts.sum() + 1
        for t in np.nonzero(counts)[0]:
            uni[int(t)] = float(np.log((counts[t] + 0.5) / tot))
        default_lp = float(np.log(0.5 / tot))
        t1 = time.time()
        F = text_features(D, np.arange(D.n), uni, default_lp)
        print(f"text features {time.time() - t1:.0f} s", flush=True)
        for hid in [int(h) for h in args.hidden.split(",")]:
            sc = np.zeros((D.n, 16))
            for k in range(4):
                mt, mv = tr & (D.j == k), va & (D.j == k)
                if mt.sum() < 50:
                    continue
                m = fit_reranker(F[mt], D.y[mt], k, hidden=hid, val=(F[mv], D.y[mv]), verbose=False)
                allk = D.j == k
                sc[allk] = m.score(F[allk], k)
            hit = sc.argmax(1) == np.where(D.y >= 0, D.y, -2)
            report(f"re-ranker, text features, hidden {hid}", D, hit, test, res)
            scores[f"rerank{hid}"] = sc
    if "lowrank" in methods:
        t1 = time.time()
        Wc, cidx = candidate_rows(D, args.model)
        ci = np.vectorize(lambda t: cidx[int(t)])(D.cand) if D.n < 2000 else np.array([cidx[int(t)] for t in D.cand.ravel()], dtype=np.int64).reshape(D.cand.shape)
        print(f"candidate rows {Wc.shape} {time.time() - t1:.0f} s", flush=True)
        X = D.d["x"]
        for r in [int(x) for x in args.ranks.split(",")]:
            sc = D.clog.copy()
            for k in range(4):
                if (tr & (D.j == k)).sum() < 200:
                    continue
                m, vl = fit_lowrank(D, Wc, ci, tr, va, r, k, verbose=False)
                allk = np.nonzero(D.j == k)[0]
                for b0 in range(0, len(allk), 2048):
                    ix = allk[b0:b0 + 2048]
                    dx = m.delta_x(X[ix].astype(np.float32))
                    sc[ix] = D.clog[ix] + np.einsum("nkd,nd->nk", Wc[ci[ix]], dx)
            hit = sc.argmax(1) == np.where(D.y >= 0, D.y, -2)
            report(f"linear correction of x, rank {r} + diag", D, hit, test, res)
            scores[f"lowrank{r}"] = sc
    json.dump(res, open(args.out, "w"), indent=1)
    if args.save_scores:
        np.savez(args.save_scores, **scores)
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
