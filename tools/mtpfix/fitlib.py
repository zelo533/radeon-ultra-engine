"""fitlib.py: data access, features, softmax-over-candidates trainers (NumPy only) and the held-out evaluation of the draft-head corrections.

A sample = (request, position, chain step j) whose earlier steps were right. The head's top-16 candidates (host recomputation of the card's shortlist head) are the choice set;
every correction picks one of them. The truth is in the set in `cover` of the samples; the rest are counted as misses by every method (they cannot be reached).
"""
import numpy as np


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class Data:
    def __init__(self, npz, seqs):
        d = np.load(npz)
        self.d = {k: d[k] for k in d.files}
        self.seqs = seqs          # (jobi, req) -> token array
        self.n = len(self.d["req"])
        self.cand = self.d["cand"]
        self.clog = self.d["clog"]
        self.truth = self.d["truth"]
        self.j = self.d["j"].astype(np.int64)
        self.set = self.d["set"]
        self.req = self.d["req"]
        self.jobi = self.d["jobi"]
        hit = self.cand == self.truth[:, None]
        self.y = np.where(hit.any(1), hit.argmax(1), -1)       # index of the truth among the candidates, -1 = not in the set
        self.gid = self.jobi.astype(np.int64) * 100000 + self.req   # request id across jobs

    def rows(self, mask):
        return np.nonzero(mask)[0]


def cond_table(correct, j, nj=4):
    """conditional hit rate per step."""
    return [float(correct[j == k].mean()) if (j == k).any() else float("nan") for k in range(nj)]


def request_bootstrap(vals_by_req, n=400, seed=1):
    """mean and 95 % interval of the mean over requests (resampling requests)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(vals_by_req, dtype=np.float64)
    m = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, wd=0.0):
        self.p, self.lr, self.b1, self.b2, self.wd = params, lr, b1, b2, wd
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]
        self.t = 0

    def step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.p, grads)):
            if self.wd:
                g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + 1e-8)


def ce_and_delta(score, y):
    """cross entropy over the candidate set for the samples whose truth is in it; delta = d loss / d score (zero for the others)."""
    p = softmax(score)
    ok = y >= 0
    delta = p.copy()
    idx = np.nonzero(ok)[0]
    delta[idx, y[idx]] -= 1.0
    delta[~ok] = 0.0
    loss = -np.log(np.maximum(p[idx, y[idx]], 1e-12)).sum() / max(ok.sum(), 1)
    return loss, delta / max(ok.sum(), 1)


# ---- text features -------------------------------------------------------------------------------------------------------------------------
FEAT_NAMES = ["logit", "gap_to_top", "log_unigram", "cnt16", "cnt128", "cnt_all", "is_prev1", "is_prev2", "induct1", "induct2", "follow_cnt"]
NF = len(FEAT_NAMES)


def text_features(D, rows, unigram_logp, default_lp):
    """feature tensor [len(rows), 16, NF] from the logits, the text history and a unigram table (token -> log p)."""
    out = np.zeros((len(rows), 16, NF), np.float32)
    for ri, s in enumerate(rows):
        key = (int(D.jobi[s]), int(D.req[s]))
        seq = D.seqs[key]
        pos = int(D.d["pos"][s])
        j = int(D.j[s])
        cur = pos + j                       # position of the token the step is fed (its successor is the truth)
        H = seq[:cur + 1]
        cands = D.cand[s]
        lg = D.clog[s]
        out[ri, :, 0] = lg / 10.0
        out[ri, :, 1] = (lg - lg[0]) / 5.0
        out[ri, :, 2] = [unigram_logp.get(int(c), default_lp) for c in cands]
        last16 = H[-16:]
        last128 = H[-128:]
        for k in range(16):
            c = int(cands[k])
            out[ri, k, 3] = np.log1p((last16 == c).sum())
            out[ri, k, 4] = np.log1p((last128 == c).sum())
            out[ri, k, 5] = np.log1p((H == c).sum())
            out[ri, k, 6] = float(H[-1] == c)
            out[ri, k, 7] = float(len(H) > 1 and H[-2] == c)
        # induction: the token that followed the previous occurrence(s) of the current token / bigram
        t1 = int(H[-1])
        w = np.nonzero(H[:-1] == t1)[0]
        foll = H[w + 1] if len(w) else np.zeros(0, H.dtype)
        if len(w):
            last_follow = int(foll[-1])
            for k in range(16):
                c = int(cands[k])
                out[ri, k, 8] = float(c == last_follow)
                out[ri, k, 10] = np.log1p((foll == c).sum())
        if len(H) > 2 and len(w):
            t0 = int(H[-2])
            w2 = w[(w >= 1) & (H[np.maximum(w - 1, 0)] == t0)]
            if len(w2):
                f2 = int(H[w2[-1] + 1])
                for k in range(16):
                    out[ri, k, 9] = float(int(cands[k]) == f2)
    return out


class Reranker:
    """softmax over the 16 candidates of score = w_j . f + (optional one hidden layer on the same features); one weight set per chain step."""

    def __init__(self, nf, hidden=0, seed=0, steps=4):
        r = np.random.default_rng(seed)
        self.hidden = hidden
        self.w = [np.zeros(nf, np.float64) for _ in range(steps)]
        for i in range(steps):
            self.w[i][0] = 1.0                      # start from the head's own logits
        self.rank = [np.zeros(16) for _ in range(steps)]
        if hidden:
            self.W1 = [r.normal(0, 0.1, (nf, hidden)) for _ in range(steps)]
            self.b1 = [np.zeros(hidden) for _ in range(steps)]
            self.w2 = [r.normal(0, 0.01, hidden) for _ in range(steps)]

    def params(self, j):
        p = [self.w[j], self.rank[j]]
        if self.hidden:
            p += [self.W1[j], self.b1[j], self.w2[j]]
        return p

    def score(self, F, j):
        s = F @ self.w[j] + self.rank[j][None, :]
        if self.hidden:
            h = np.maximum(F @ self.W1[j] + self.b1[j], 0.0)
            s = s + h @ self.w2[j]
        return s

    def grads(self, F, j, delta):
        g = [np.einsum("nk,nkf->f", delta, F), delta.sum(0)]
        if self.hidden:
            pre = F @ self.W1[j] + self.b1[j]
            h = np.maximum(pre, 0.0)
            dh = delta[:, :, None] * self.w2[j][None, None, :] * (pre > 0)
            g += [np.einsum("nkf,nkh->fh", F, dh), dh.sum((0, 1)), np.einsum("nk,nkh->h", delta, h)]
        return g


def fit_reranker(F, y, j, hidden=0, epochs=30, lr=3e-3, wd=1e-4, batch=2048, seed=0, val=None, patience=4, verbose=True):
    """F [n,16,nf] standardised features of the samples of ONE chain step. val = (Fv, yv). Returns the Reranker with the best validation loss."""
    m = Reranker(F.shape[2], hidden, seed)
    ps = m.params(j)
    opt = Adam(ps, lr=lr, wd=wd)
    rng = np.random.default_rng(seed)
    best, best_p, bad = 1e9, None, 0
    for ep in range(epochs):
        perm = rng.permutation(len(F))
        for b0 in range(0, len(F), batch):
            ix = perm[b0:b0 + batch]
            loss, delta = ce_and_delta(m.score(F[ix], j), y[ix])
            opt.step(m.grads(F[ix], j, delta))
        if val is not None:
            vl, _ = ce_and_delta(m.score(val[0], j), val[1])
            if verbose:
                tl, _ = ce_and_delta(m.score(F, j), y)
                print(f"    step {j} hidden {hidden} epoch {ep}: train CE {tl:.4f}  val CE {vl:.4f}", flush=True)
            if vl < best - 1e-5:
                best, best_p, bad = vl, [p.copy() for p in ps], 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best_p is not None:
        for p, q in zip(ps, best_p):
            p[...] = q
    return m
