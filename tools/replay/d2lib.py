"""Readers for the files of rue-dflash2-capture2 (d2cap) and rue-dflash2-study (binary arrays), shared by the DFlash2 replay scripts.

  cap = load_cap(path)            tokens, n_prompt, n_rows, greedy (argmax of the target after row i), margin
  st  = load_study(dir, cap)      the study arrays reshaped per anchor: pos, anchor, tok [n, NP], conf, cand [n, NP, 16], logit, score [n, NP, 16, 16], choice,
                                  rewalk_tok [n, NP, NP] (row a: a proposals accepted; column r - 1 the row), copy [n, 34], var_tok [n, V, NP], blk2_tok [n, 2, NP], noisy_tok [n, 4, NP]
                                  st.truth [n, NP] = tokens at P + 1 .. P + NP; st.match [n] = length of the matching prefix of tok (what a window accepts)
"""
import json, os
import numpy as np


class Cap:
    pass


def load_cap(path):
    c = Cap()
    with open(path, "rb") as f:
        h = f.read(40)
        assert h[:8] == b"D2CAP001", path
        n_tok, n_prompt, n_rows, flags = np.frombuffer(h[8:24], dtype="<u4")
        c.n_tok, c.n_prompt, c.n_rows, c.flags = int(n_tok), int(n_prompt), int(n_rows), int(flags)
        c.tokens = np.fromfile(f, dtype="<i4", count=c.n_tok)
        c.greedy = np.fromfile(f, dtype="<i4", count=c.n_rows)
        c.margin = np.fromfile(f, dtype="<f4", count=c.n_rows)
    c.path = path
    return c


class Study:
    pass


def _rd(d, name, dtype, shape):
    p = os.path.join(d, name + ".bin")
    if not os.path.exists(p):
        return None
    a = np.fromfile(p, dtype=dtype)
    return a.reshape(shape)


def load_study(d, cap=None):
    m = json.load(open(os.path.join(d, "meta.json")))
    s = Study()
    s.meta = m
    n, NP, K = m["n"], m["np"], m["k"]
    s.n, s.NP, s.K = n, NP, K
    pa = _rd(d, "pos_anchor", "<i4", (n, 2))
    s.pos, s.anchor = pa[:, 0], pa[:, 1]
    s.tok = _rd(d, "tok", "<i4", (n, NP))
    s.conf = _rd(d, "conf", "<f4", (n, NP))
    s.choice = _rd(d, "choice", "<i4", (n, NP))
    s.cand = _rd(d, "cand", "<i4", (n, NP, K))
    s.logit = _rd(d, "logit", "<f4", (n, NP, K))
    s.score = _rd(d, "score", "<f4", (n, NP, K, K))
    s.rewalk_tok = _rd(d, "rewalk_tok", "<i4", (n, NP, NP))
    s.rewalk_conf = _rd(d, "rewalk_conf", "<f4", (n, NP, NP))
    s.copy = _rd(d, "copy", "<i4", (n, 34))
    nv = len(m.get("vars", []))
    s.vars = m.get("vars", [])
    s.var_tok = _rd(d, "var_tok", "<i4", (n, nv, NP)) if nv else None
    s.var_conf = _rd(d, "var_conf", "<f4", (n, nv, NP)) if nv else None
    s.blk2_tok = _rd(d, "blk2_tok", "<i4", (n, 2, NP))
    s.blk2_conf = _rd(d, "blk2_conf", "<f4", (n, 2, NP))
    s.noisy_tok = _rd(d, "noisy_tok", "<i4", (n, 4, NP))
    if cap is not None:
        s.cap = cap
        idx = s.pos[:, None] + np.arange(1, NP + 1)[None, :]
        s.truth = cap.tokens[idx]
        s.match = prefix_match(s.tok, s.truth)
    return s


def prefix_match(prop, truth):
    """length of the matching prefix along the last axis"""
    eq = (prop == truth)
    # first False
    nf = ~eq
    first = np.where(nf.any(-1), nf.argmax(-1), eq.shape[-1])
    return first
