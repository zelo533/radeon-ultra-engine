#!/usr/bin/env python3
"""Acceptance and ceilings of DFlash2 from the files of rue-dflash2-study (python3 -I d2_accept.py CMD ...). Needs numpy and d2lib.py beside it.

Cost model of a round (the engine's, round_loop.cpp): verify(rows) from the measured window table (band 0), + the drafter of the same submit D (0.92 ms for DFlash2) + host H (0.112 ms).
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2lib import load_cap, load_study, prefix_match

V8 = [3.736, 4.490, 5.074, 5.667, 6.198, 6.694, 7.258, 7.908]        # verify(W), W = 1..8, band 0 (rue-wintest --mode cost)
V8B1 = [4.291, 5.248, 6.005, 6.756, 7.399, 8.028, 8.830, 9.513]      # band 1 (8,000 positions)
D2_MS, HOST_MS = 0.92, 0.112

def U(W):                       # distinct experts per layer among W rows (FINDINGS 4.5, code)
    return 8.0 + 5.45 * (max(W, 1) - 1) ** 0.75

def verify_ms(W, wide="linear", table=V8):
    """milliseconds of one verification pass of W rows. W <= 8: measured. Above: 'linear' = the engine's extension (slope of rows 4..8), 'union' = dense per-row cost + expert-union growth
    (126 us per added expert of all layers, calibrated so that W = 8 is the measured value), 'half' = half the linear slope (the best case of a wider kernel)."""
    if W <= 8:
        return table[W - 1]
    if wide == "linear":
        return table[7] + (table[7] - table[3]) / 4.0 * (W - 8)
    if wide == "union":
        per = 0.126
        dense = (table[7] - table[0] - (U(8) - U(1)) * per) / 7.0
        return table[7] + dense * (W - 8) + (U(W) - U(8)) * per
    if wide == "half":
        return table[7] + (table[7] - table[3]) / 8.0 * (W - 8)
    raise ValueError(wide)

GROUPS = {
    "code": ["f_code", "c2", "c3", "c4", "c5"],
    "think": ["f_think", "t2", "t3", "t4", "t5"],
    "prose": ["p1", "p2", "p3", "p4", "p5"],
    "edit": ["f_edit2k", "e1", "e3"],
    "multi": ["m1", "m2"],
    "code_s": ["sc1", "sc2", "sc3"], "code_sw": ["sc1w"],
    "think_s": ["st1", "st2", "st3"], "think_sw": ["st1w"],
    "prose_s": ["sp1", "sp2", "sp3"], "edit_s": ["se1"], "multi_s": ["sm1"],
}

def load_bundle(root, name, caps_dir=None, prefix="base_"):
    cap = load_cap(os.path.join(caps_dir or os.path.join(root, "caps"), name + ".d2cap"))
    st = load_study(os.path.join(root, "st", prefix + name), cap)
    return cap, st

def bundles(root, group, prefix="base_"):
    out = []
    for n in GROUPS[group]:
        if os.path.exists(os.path.join(root, "st", prefix + n, "meta.json")):
            out.append((n,) + load_bundle(root, n, prefix=prefix))
    return out

def contiguous(st):
    return len(st.pos) > 1 and (np.diff(st.pos) == 1).all()

# ---------------------------------------------------------------------------------------------------------------------------------------------
# walks over the anchors of a study (stride 1): a round from anchor index i verifies k proposals, accepts min(match, k), the next anchor is i + that + 1
def walk(st, choose, drafter_ms=D2_MS, host_ms=HOST_MS, wide="linear", table=V8, cost=None):
    """choose(i) -> k (proposals verified at anchor index i). Returns dict(tokens, rounds, ms, khist, off_at, acc_at)."""
    n = st.n
    i = 0
    tokens = rounds = 0
    ms = 0.0
    khist = {}
    off_at = np.zeros(40, int)
    acc_at = np.zeros(40, int)
    m = st.match
    while i < n:
        k = choose(i)
        a = int(min(m[i], k))
        tokens += a + 1
        rounds += 1
        ms += (cost(k + 1) if cost else verify_ms(k + 1, wide, table)) + drafter_ms + host_ms
        khist[k] = khist.get(k, 0) + 1
        for j in range(1, min(a + 1, k) + 1):
            off_at[j] += 1
            if j <= a:
                acc_at[j] += 1
        i += a + 1
    return dict(tokens=tokens, rounds=rounds, ms=ms, khist=khist, off_at=off_at, acc_at=acc_at, tps=1000.0 * tokens / ms, tpr=tokens / rounds)

def merge(rs):
    tokens = sum(r["tokens"] for r in rs)
    rounds = sum(r["rounds"] for r in rs)
    ms = sum(r["ms"] for r in rs)
    kh = {}
    for r in rs:
        for k, v in r["khist"].items():
            kh[k] = kh.get(k, 0) + v
    return dict(tokens=tokens, rounds=rounds, ms=ms, khist=kh, off_at=sum(r["off_at"] for r in rs), acc_at=sum(r["acc_at"] for r in rs), tps=1000.0 * tokens / ms, tpr=tokens / rounds)

def static_policy(st_list, lam0=0.5, wide="linear", drafter_ms=D2_MS, host_ms=HOST_MS, shrink=6.0, table=V8, cap_rows=8):
    """A policy with the cut rule of the engine (max E(k) - lambda ms(k), lambda = its own long-run rate) and a STATIC calibration learned on the same text
    (acceptance of proposal j given the earlier ones, by confidence bin and position, shrunk to the bin's pooled value): what the online policy converges to,
    without its learning cost. Returns merged walk result."""
    # calibration pooled over all anchors of all the given studies
    nb = 8
    hit = np.zeros((nb, 8)); seen = np.zeros((nb, 8))
    for st in st_list:
        for j in range(st.NP):
            ok = st.match >= j          # proposals 1..j matched, so proposal j + 1 is tested
            b = np.minimum((st.conf[:, j] * nb).astype(int), nb - 1)
            for bb in range(nb):
                sel = ok & (b == bb)
                seen[bb, j] += sel.sum()
                hit[bb, j] += (sel & (st.match > j)).sum()
    binp = (hit.sum(1) + 1e-9) / (seen.sum(1) + 2e-9)
    P = (hit + shrink * binp[:, None]) / (seen + shrink)
    res = []
    for st in st_list:
        tot_tok = tot_ms = 0.0
        lam = lam0
        def make_choose(lam):
            ks = np.zeros(st.n, int)
            for i in range(st.n):
                b = np.minimum((st.conf[i] * nb).astype(int), nb - 1)
                e = 1.0; s = 1.0
                best = e - lam * (verify_ms(1, wide, table) + drafter_ms + host_ms); bk = 0
                for k in range(1, min(st.NP, cap_rows - 1) + 1):
                    s *= P[b[k - 1], k - 1]
                    e += s
                    v = e - lam * (verify_ms(k + 1, wide, table) + drafter_ms + host_ms)
                    if v > best:
                        best, bk = v, k
                ks[i] = bk
            return ks
        for _ in range(12):
            ks = make_choose(lam)
            r = walk(st, lambda i: ks[i], drafter_ms, host_ms, wide, table)
            if abs(r["tps"] / 1000.0 - lam) < 1e-4:
                break
            lam = r["tps"] / 1000.0
        res.append(r)
    return merge(res)

def fmt_idx(off, acc, n=7):
    return " ".join("%d:%.3f(%d)" % (j, acc[j] / max(off[j], 1), off[j]) for j in range(1, n + 1))

# ---------------------------------------------------------------------------------------------------------------------------------------------
def cmd_t1(root):
    """Table 1: acceptance by proposal index for the groups (all anchors, and along the walk of the fixed 7-proposal window and of the perfect cut)."""
    for g in GROUPS:
        bs = bundles(root, g)
        if not bs:
            continue
        n_anch = sum(b[2].n for b in bs)
        cond = np.zeros(7); tested = np.zeros(7); uncond = np.zeros(7)
        for _, cap, st in bs:
            for j in range(7):
                ok = st.match >= j
                tested[j] += ok.sum(); cond[j] += (st.match > j).sum()
                uncond[j] += (st.tok[:, j] == st.truth[:, j]).sum()
        print("== %s: %s, %d anchors" % (g, "+".join(b[0] for b in bs), n_anch))
        print("   conditional acceptance by index (all anchors): " + " ".join("%.3f" % (cond[j] / max(tested[j], 1)) for j in range(7)))
        print("   unconditional token match by index           : " + " ".join("%.3f" % (uncond[j] / n_anch) for j in range(7)))
        mm = np.concatenate([st.match for _, _, st in bs])
        print("   match length distribution (0..7, share)        : " + " ".join("%.3f" % ((mm == m).mean()) for m in range(8)) + "  mean %.3f -> 1 + mean = %.3f over all anchors" % (mm.mean(), mm.mean() + 1))
        rs = [walk(st, lambda i: 7) for _, _, st in bs if contiguous(st)]
        if rs:
            w = merge(rs)
            print("   walk with 7 proposals always: tokens/round %.3f, offered/accepted by index: %s" % (w["tpr"], fmt_idx(w["off_at"], w["acc_at"])))
        rs = [walk(st, lambda i, st=st: int(st.match[i])) for _, _, st in bs if contiguous(st)]
        if rs:
            w = merge(rs)
            print("   perfect cut (verify exactly the correct prefix): tokens/round %.3f, %.1f tok/s (D %.2f + H %.3f ms per round)" % (w["tpr"], w["tps"], D2_MS, HOST_MS))

class V:
    """a lightweight 'study' for walks: n, NP, conf [n, NP], match [n]"""
    def __init__(self, n, NP, conf, match, pos=None):
        self.n, self.NP, self.conf, self.match, self.pos = n, NP, conf, match, pos

def noisy_conf(st, tok):
    """confidence (max softmax of the walk row given the walk's predecessor) of proposals `tok` [n, NP] that are not the greedy walk's: the predecessor of row j is the candidate of row j - 1 that equals the token."""
    n, NP = tok.shape
    conf = np.zeros((n, NP), np.float32)
    a = np.zeros(n, int)
    ok = np.ones(n, bool)
    for j in range(NP):
        s = st.score[np.arange(n), j, a if j else 0, :]              # [n, 16]
        e = np.exp(s - s.max(1, keepdims=True))
        c = 1.0 / e.sum(1)
        conf[:, j] = np.where(ok, c, 0.0)
        hit = st.cand[:, j, :] == tok[:, j:j + 1]
        found = hit.any(1)
        a = np.where(found, hit.argmax(1), 0)
        ok = ok & found
    return conf

def cmd_samp(root, *groups):
    names = ["greedy tokens", "noise+penalty+top-p (the rule)", "noise only (T)", "penalty only (greedy)", "rule on raw head logit"]
    for g in (groups or ["code_s", "code_sw", "think_s", "think_sw", "prose_s", "edit_s", "multi_s"]):
        bs = bundles(root, g)
        bs = [b for b in bs if b[2].noisy_tok is not None]
        if not bs:
            continue
        print("== %s: %s (%d anchors)" % (g, "+".join(b[0] for b in bs), sum(b[2].n for b in bs)))
        for vi in range(5):
            vs = []
            for _, cap, st in bs:
                tok = st.tok if vi == 0 else st.noisy_tok[:, vi - 1, :]
                m = prefix_match(tok, st.truth)
                conf = st.conf if vi == 0 else noisy_conf(st, tok)
                vs.append(V(st.n, st.NP, conf, m, st.pos))
            mm = np.concatenate([v.match for v in vs])
            cond = [((mm > j).sum() / max((mm >= j).sum(), 1)) for j in range(7)]
            w7 = merge([walk(v, lambda i: 7) for v in vs])
            pc = merge([walk(v, lambda i, v=v: int(v.match[i])) for v in vs])
            sp = static_policy(vs)
            print("   %-32s mean(match+1) %.3f | cond/index %s | walk7 %.3f t/r | perfect cut %.0f tok/s | static policy %.0f tok/s (%.3f t/r)" % (
                names[vi], mm.mean() + 1, " ".join("%.2f" % c for c in cond), w7["tpr"], pc["tps"], sp["tps"], sp["tpr"]))

def agg_replay(root, group, key):
    tok = ms = rounds = plain = 0
    off = np.zeros(34); acc = np.zeros(34)
    for n in GROUPS[group]:
        f = os.path.join(root, "st", "base_" + n, key + ".json")
        if not os.path.exists(f):
            continue
        j = json.load(open(f))
        tok += j["tokens"]; ms += j["ms"]; rounds += j["rounds"]; plain += j["plain"]
        off[1:] += np.array(j["off_at"]); acc[1:] += np.array(j["acc_at"])
    return dict(tokens=tok, ms=ms, rounds=rounds, plain=plain, off=off, acc=acc, tps=1000.0 * tok / max(ms, 1e-9), tpr=tok / max(rounds, 1))

def scaled_table(row_scale):
    return [V8[0] + (v - V8[0]) * row_scale for v in V8]

def cmd_ceil(root, *groups):
    """Ceilings with the measured cost table (7 proposals, window of 8): today's policy (C++ replay), a static-calibrated cut, no cut, the perfect cut, with sensitivity to the drafter's cost and the row cost."""
    for g in (groups or ["code", "think", "prose", "edit", "multi"]):
        bs = bundles(root, g)
        if not bs:
            continue
        sts = [b[2] for b in bs if contiguous(b[2])]
        n = sum(st.n for st in sts)
        print("== %s: %s (%d anchors, %d tokens of text)" % (g, "+".join(b[0] for b in bs), n, n))
        t = agg_replay(root, g, "rp_d2")
        tc = agg_replay(root, g, "rp_d2copy")
        print("   today's policy (C++ replay, engine cost table)    : %.1f tok/s, %.3f tokens/round, plain rounds %d of %d (%.0f %%); offered/accepted by index %s" % (
            t["tps"], t["tpr"], t["plain"], t["rounds"], 100.0 * t["plain"] / max(t["rounds"], 1), fmt_idx(t["off"], t["acc"])))
        print("   today's policy + copy drafter (auto without MTP)  : %.1f tok/s, %.3f tokens/round" % (tc["tps"], tc["tpr"]))
        sp = static_policy(sts)
        w7 = merge([walk(st, lambda i: 7) for st in sts])
        pc = merge([walk(st, lambda i, st=st: int(st.match[i])) for st in sts])
        # perfect cut and the drafter skipped when nothing would be accepted (an oracle)
        pcs = merge([walk(st, lambda i, st=st: int(st.match[i]), drafter_ms=D2_MS) for st in sts])
        print("   static-calibrated cut (what the policy learns)    : %.1f tok/s, %.3f t/r, mean rows %.2f" % (sp["tps"], sp["tpr"], 1 + sum(k * v for k, v in sp["khist"].items()) / sp["rounds"]))
        print("   no cut (always 7 proposals)                       : %.1f tok/s, %.3f t/r" % (w7["tps"], w7["tpr"]))
        print("   perfect cut                                       : %.1f tok/s, %.3f t/r" % (pc["tps"], pc["tpr"]))
        for D in (0.92, 0.70, 0.445):
            r = [static_policy(sts, drafter_ms=D)["tps"], merge([walk(st, lambda i, st=st: int(st.match[i]), drafter_ms=D) for st in sts])["tps"]]
            print("   drafter round %.3f ms: static cut %.1f, perfect cut %.1f tok/s" % (D, r[0], r[1]))
        for sc in (1.0, 0.75, 0.5):
            tb = scaled_table(sc)
            r = [static_policy(sts, table=tb)["tps"], merge([walk(st, lambda i, st=st: int(st.match[i]), table=tb) for st in sts])["tps"]]
            print("   row cost x%.2f (and plain step %.2f): static cut %.1f, perfect cut %.1f tok/s" % (sc, tb[0], r[0], r[1]))

def bucket(W):
    for b in (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32):
        if W <= b:
            return b
    return 32

def load_ext(root, name, tag="x32_"):
    cap, base = load_bundle(root, name)
    ext = load_study(os.path.join(root, "st", tag + name), cap)
    NP = ext.NP
    n = base.n
    M = base.match.astype(int).copy()
    conf = np.zeros((n, NP), np.float32)
    conf[:, :7] = base.conf
    idx = ext.pos - base.pos[0]
    assert (base.pos[idx] == ext.pos).all()
    same = (ext.tok[:, :7] == base.tok[idx]).mean()
    M[idx] = ext.match
    conf[idx] = ext.conf
    return V(n, NP, conf, M, base.pos), base, ext, same

def cmd_ext(root, group="code", *names):
    """The wide block (31 proposals) of the reference drafter: how long the correct prefix gets, acceptance by index beyond 7."""
    for name in names or GROUPS[group]:
        if not os.path.exists(os.path.join(root, "st", "x32_" + name, "meta.json")):
            continue
        v, base, ext, same = load_ext(root, name)
        print("== %s: %d anchors, wide block run at %d of them; first 7 rows equal the 8-row block's: %.3f" % (name, v.n, ext.n, same))
        M = v.match
        print("   P(prefix >= j) over all anchors, j = 1 2 3 4 5 6 7 8 10 12 16 20 24 31: " + " ".join("%.3f" % (M >= j).mean() for j in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24, 31)))
        print("   mean prefix (cap 7) %.3f, (cap 15) %.3f, (cap 31) %.3f" % (np.minimum(M, 7).mean(), np.minimum(M, 15).mean(), np.minimum(M, 31).mean()))
        cond = []
        for j in range(1, 32):
            t = (M >= j - 1).sum()
            cond.append((M >= j).sum() / max(t, 1))
        print("   conditional acceptance by index 1..31: " + " ".join("%.2f" % c for c in cond))

def cmd_caps(root, group="code", *names):
    """Window caps: tokens per second with a block of C - 1 proposals; perfect cut and the static-calibrated cut; linear / union / half-slope cost of wide windows; drafter round flat or growing."""
    names = names or [n for n in GROUPS[group] if os.path.exists(os.path.join(root, "st", "x32_" + n, "meta.json"))]
    vs = []
    for n in names:
        v, base, ext, same = load_ext(root, n)
        vs.append(v)
    print("== %s: %s (%d anchors)" % (group, "+".join(names), sum(v.n for v in vs)))
    for wide in ("linear", "union", "half"):
        for dmode in ("flat", "grow"):
            rows = []
            for C in (8, 12, 16, 24, 32):
                D = D2_MS if dmode == "flat" else D2_MS + 0.03 * (C - 8)
                cost = lambda W, wide=wide: verify_ms(bucket(W), wide)
                pc = merge([walk(v, lambda i, v=v, C=C: int(min(v.match[i], C - 1)), drafter_ms=D, cost=cost) for v in vs])
                sp = static_policy_cost(vs, C, D, cost)
                rows.append("C=%d: perfect %.0f (%.2f t/r), static %.0f (%.2f t/r, %.1f rows)" % (C, pc["tps"], pc["tpr"], sp["tps"], sp["tpr"], 1 + sum(k * c for k, c in sp["khist"].items()) / sp["rounds"]))
            print("   cost of wide windows %s, drafter %s:\n      %s" % (wide, dmode, "\n      ".join(rows)))

def static_policy_cost(vs, C, D, cost, host_ms=HOST_MS, shrink=6.0, lam0=0.5):
    nb = 8
    NPm = max(v.NP for v in vs)
    hit = np.zeros((nb, NPm)); seen = np.zeros((nb, NPm))
    for v in vs:
        for j in range(v.NP):
            ok = v.match >= j
            b = np.minimum((v.conf[:, j] * nb).astype(int), nb - 1)
            for bb in range(nb):
                sel = ok & (b == bb)
                seen[bb, j] += sel.sum(); hit[bb, j] += (sel & (v.match > j)).sum()
    binp = (hit.sum(1) + 1e-9) / (seen.sum(1) + 2e-9)
    P = (hit + shrink * binp[:, None]) / (seen + shrink)
    res = []
    for v in vs:
        lam = lam0
        for _ in range(12):
            ks = np.zeros(v.n, int)
            for i in range(v.n):
                b = np.minimum((v.conf[i] * nb).astype(int), nb - 1)
                e = 1.0; s = 1.0
                best = e - lam * (cost(1) + D + host_ms); bk = 0
                for k in range(1, min(v.NP, C - 1) + 1):
                    s *= P[b[k - 1], k - 1]
                    e += s
                    val = e - lam * (cost(k + 1) + D + host_ms)
                    if val > best:
                        best, bk = val, k
                ks[i] = bk
            r = walk(v, lambda i: ks[i], D, host_ms, cost=cost)
            if abs(r["tps"] / 1000.0 - lam) < 1e-4:
                break
            lam = r["tps"] / 1000.0
        res.append(r)
    return merge(res)

def cmd_blk2(root, *names):
    """A second block run on the first block's own output: acceptance of its rows 8..14 given the first seven were right (gap / own K/V cells), against a single 15-row block and
    against the fresh forecast of the next round (the ideal: the committed rows' taps injected)."""
    for name in names:
        cap, base = load_bundle(root, name)
        b2 = load_study(os.path.join(root, "st", "b2_" + name), cap)
        x = None
        if os.path.exists(os.path.join(root, "st", "x32_" + name, "meta.json")):
            x = load_study(os.path.join(root, "st", "x32_" + name), cap)
        pos0 = base.pos[0]
        valid = np.array([int(p) + 15 <= len(cap.tokens) for p in b2.pos])
        for att in ("pos", "tok", "blk2_tok", "blk2_conf", "conf"):
            setattr(b2, att, getattr(b2, att)[valid])
        b2.n = int(valid.sum())
        t2 = np.stack([cap.tokens[int(p) + 8: int(p) + 15] for p in b2.pos])
        res = {}
        res["gap"] = prefix_match(b2.blk2_tok[:, 0, :], t2)
        res["own K/V cells"] = prefix_match(b2.blk2_tok[:, 1, :], t2)
        bpos = {int(p): i for i, p in enumerate(base.pos)}
        ok = [(k, bpos[int(p) + 7]) for k, p in enumerate(b2.pos) if int(p) + 7 in bpos]
        if ok:
            ks = np.array([k for k, _ in ok]); bi = np.array([i for _, i in ok])
            fresh = prefix_match(base.tok[bi, :], t2[ks])
            res["fresh forecast at the next anchor (ideal)"] = fresh
        if x is not None:
            xp = {int(p): i for i, p in enumerate(x.pos)}
            ok2 = [(k, xp[int(p)]) for k, p in enumerate(b2.pos) if int(p) in xp]
            if ok2:
                ks = np.array([k for k, _ in ok2]); xi = np.array([i for _, i in ok2])
                res["one 15-row block (rows 8..14 of the wide block)"] = prefix_match(x.tok[xi, 7:14], t2[ks])
        print("== %s: %d anchors whose first block was fully right" % (name, b2.n))
        for k, m in res.items():
            print("   %-52s rows 8..14: mean prefix %.3f | P(>=j), j=1..7: %s" % (k, m.mean(), " ".join("%.2f" % (m >= j).mean() for j in range(1, 8))))

def cmd_carry(root, *names):
    """Carry the unverified tail of the block into the next round: rows after the accepted prefix are re-walked with the real next token (Rewalk) and offered to the next round
    instead of running the drafter again (saves the forecast, 0.8 ms of the 0.92)."""
    sts = []
    for n in names:
        cap, st = load_bundle(root, n)
        sts.append(st)
    NP = 7
    nb = 8
    inject_ms = 0.06
    def calib_left():
        hit = np.zeros((nb, NP)); seen = np.zeros((nb, NP))
        for st in sts:
            for a in range(0, NP - 1):
                # leftover after a accepted: rows r = a+2..7 -> j = 1..6-a; truth positions P0+r (cap tokens)
                for j in range(1, NP - a):
                    r = a + 1 + j
                    tk = st.rewalk_tok[:, a, r - 1]
                    cf = st.rewalk_conf[:, a, r - 1]
                    # prefix match of leftover rows 1..j-1 given by the same walk: compute per anchor
                # (vectorised below)
            for a in range(0, NP - 1):
                m = NP - 1 - a   # rows in the leftover
                tk = np.stack([st.rewalk_tok[:, a, a + 1 + j - 1] for j in range(1, m + 1)], 1)
                cf = np.stack([st.rewalk_conf[:, a, a + 1 + j - 1] for j in range(1, m + 1)], 1)
                tr = np.stack([st.truth[:, a + 1 + j - 1] for j in range(1, m + 1)], 1)    # truth[:, r-1] = token at P0 + r
                mm = prefix_match(tk, tr)
                for j in range(m):
                    ok = mm >= j
                    b = np.minimum((cf[:, j] * nb).astype(int), nb - 1)
                    for bb in range(nb):
                        sel = ok & (b == bb)
                        seen[bb, j] += sel.sum(); hit[bb, j] += (sel & (mm > j)).sum()
        binp = (hit.sum(1) + 1e-9) / (seen.sum(1) + 2e-9)
        return (hit + 6.0 * binp[:, None]) / (seen + 6.0), hit, seen
    PL, hl, sl = calib_left()
    # fresh calibration as in static_policy
    hit = np.zeros((nb, NP)); seen = np.zeros((nb, NP))
    for st in sts:
        for j in range(NP):
            ok = st.match >= j
            b = np.minimum((st.conf[:, j] * nb).astype(int), nb - 1)
            for bb in range(nb):
                sel = ok & (b == bb)
                seen[bb, j] += sel.sum(); hit[bb, j] += (sel & (st.match > j)).sum()
    binp = (hit.sum(1) + 1e-9) / (seen.sum(1) + 2e-9)
    PF = (hit + 6.0 * binp[:, None]) / (seen + 6.0)
    print("== carry on %s" % "+".join(names))
    print("   leftover acceptance by index j (conditional, all anchors and all a): " + " ".join("%.3f" % (hl[:, j].sum() / max(sl[:, j].sum(), 1)) for j in range(NP - 1)) + "   fresh: " + " ".join("%.3f" % (hit[:, j].sum() / max(seen[:, j].sum(), 1)) for j in range(NP)))
    def run(mode, nmin=1, theta=0.0, lam=0.5):
        out = []
        for st in sts:
            tot_tok = tot_ms = 0.0
            nl = 0
            i = 0
            n = st.n
            blk = None  # (index i0 of the block anchor)
            while i < n:
                # options
                use_left = False
                if mode == "carry" and blk is not None:
                    d = i - blk
                    if d <= 6 and (NP - d) >= nmin:
                        a = d - 1
                        cf0 = st.rewalk_conf[blk, a, a + 1]
                        if cf0 >= theta:
                            use_left = True
                if use_left:
                    d = i - blk; a = d - 1; m = NP - d
                    tk = [st.rewalk_tok[blk, a, a + 1 + j - 1] for j in range(1, m + 1)]
                    cf = [st.rewalk_conf[blk, a, a + 1 + j - 1] for j in range(1, m + 1)]
                    P = PL
                    D = inject_ms
                else:
                    tk = st.tok[i]; cf = st.conf[i]; m = NP; P = PF; D = D2_MS
                    blk = i
                # static cut (lambda rule)
                b = [min(int(c * nb), nb - 1) for c in cf]
                e = 1.0; s_ = 1.0
                best = e - lam * (verify_ms(1) + D + HOST_MS); bk = 0
                for k in range(1, m + 1):
                    s_ *= P[b[k - 1], k - 1]
                    e += s_
                    val = e - lam * (verify_ms(k + 1) + D + HOST_MS)
                    if val > best:
                        best, bk = val, k
                # outcome
                tr = st.truth[i]
                if use_left:
                    ta = [tr[a + 1 + j - 1] for j in range(1, m + 1)]   # truth positions P0 + r relative to the current anchor: base truth index of the BLOCK anchor
                    base_tr = st.truth[blk]
                    ta = [base_tr[a + 1 + j - 1] for j in range(1, m + 1)]
                    mt = 0
                    while mt < m and tk[mt] == ta[mt]:
                        mt += 1
                    nl += 1
                else:
                    mt = int(st.match[i])
                acc = min(mt, bk)
                tot_tok += acc + 1
                tot_ms += verify_ms(bk + 1) + D + HOST_MS
                i += acc + 1
            out.append((tot_tok, tot_ms, nl))
        tt = sum(o[0] for o in out); mm_ = sum(o[1] for o in out)
        return 1000.0 * tt / mm_, sum(o[2] for o in out)
    base_tps, _ = run("fresh")
    print("   always fresh forecast (static cut): %.1f tok/s" % base_tps)
    for nmin in (1, 2, 3, 4):
        for theta in (0.0, 0.7, 0.9):
            tps, nl = run("carry", nmin, theta)
            print("   carry when >= %d rows left and first conf >= %.1f: %.1f tok/s (%+.1f %%), %d rounds on leftovers" % (nmin, theta, tps, 100.0 * (tps / base_tps - 1), nl))

MTP_TRACES = {"f_code": "code", "f_think": "think", "f_edit2k": "edit2k"}
GATE = (0.5, 1.0, 2.0, 2.0)

def load_mtp(root, name, st, key="S"):
    path = os.path.join(os.environ.get("RUE_LAB", ""), "dev", "policy", "traces", MTP_TRACES[name] + "_mtp.jsonl") if name in MTP_TRACES else os.path.join(root, "mtp", name + "_mtp.jsonl")
    d = {}
    for l in open(path):
        j = json.loads(l)
        d[j["a"]] = j[key]
    n = st.n
    tok = -np.ones((n, 4), int); m = np.zeros((n, 4), np.float32)
    for i, p in enumerate(st.pos):
        c = d.get(int(p))
        if c:
            tok[i] = c["t"][:4]; m[i] = c["m"][:4]
    return tok, m

def mtp_offer(tok, m, depth, gate=True):
    """proposals of the MTP chain at depth `depth` with the margin gate: (n, depth) tokens and a mask of the rows offered; conf = 1 - exp(-margin / 2)."""
    n = tok.shape[0]
    offer = np.ones((n, depth), bool)
    if gate:
        stop = np.zeros(n, bool)
        for j in range(depth):
            offer[:, j] = ~stop
            stop = stop | (m[:, j] < GATE[j])
    conf = 1.0 - np.exp(-m[:, :depth] / 2.0)
    return tok[:, :depth], conf, offer

def cmd_think(root, name="f_think"):
    """Why DFlash2 loses to MTP on thinking text: acceptance by index, the cut, the cost of a round, and what a mix could do (same text, same anchors)."""
    cap, st = load_bundle(root, name)
    mt, mm = load_mtp(root, name, st)
    ok = (mt[:, 0] >= 0)
    sel = np.where(ok)[0]
    # all arrays on the common anchors
    truth = st.truth
    print("== %s: %d anchors with both drafters" % (name, len(sel)))
    d2m = st.match[sel]
    for depth in (3, 4):
        t, c, off = mtp_offer(mt[sel], mm[sel], depth, gate=False)
        mtm = prefix_match(t, truth[sel][:, :depth])
        print("   MTP depth %d (no gate): conditional acceptance by index %s | mean prefix %.3f (D2: %.3f, D2 capped at %d: %.3f)" % (
            depth, " ".join("%.3f" % ((mtm > j).sum() / max((mtm >= j).sum(), 1)) for j in range(depth)), mtm.mean(), d2m.mean(), depth, np.minimum(d2m, depth).mean()))
    print("   DFlash2 conditional acceptance by index: " + " ".join("%.3f" % ((d2m > j).sum() / max((d2m >= j).sum(), 1)) for j in range(7)))
    # calibration: acceptance by confidence bin at index 1 and 2 (conditional on the prefix)
    for j in (0, 1, 2):
        print("   index %d, D2 conf bins [0,.5) [.5,.8) [.8,.95) [.95,1]: " % (j + 1) + " ".join(
            "%.2f(%d)" % ((d2m[(st.conf[sel][:, j] >= lo) & (st.conf[sel][:, j] < hi) & (d2m >= j)] > j).mean() if ((st.conf[sel][:, j] >= lo) & (st.conf[sel][:, j] < hi) & (d2m >= j)).any() else 0.0,
                          ((st.conf[sel][:, j] >= lo) & (st.conf[sel][:, j] < hi) & (d2m >= j)).sum()) for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01))))
        t, c, off = mtp_offer(mt[sel], mm[sel], 4, gate=False)
        mtm = prefix_match(t, truth[sel][:, :4])
        if j < 4:
            print("   index %d, MTP conf bins            : " % (j + 1) + " ".join(
                "%.2f(%d)" % ((mtm[(c[:, j] >= lo) & (c[:, j] < hi) & (mtm >= j)] > j).mean() if ((c[:, j] >= lo) & (c[:, j] < hi) & (mtm >= j)).any() else 0.0,
                              ((c[:, j] >= lo) & (c[:, j] < hi) & (mtm >= j)).sum()) for lo, hi in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01))))
    # static cut + perfect cut for both
    class VV(V):
        pass
    v2 = V(len(sel), 7, st.conf[sel], st.match[sel], st.pos[sel])
    r2s = static_policy([v2])
    r2p = walk(v2, lambda i: int(v2.match[i]))
    print("   DFlash2: static cut %.1f tok/s (%.3f t/r, rows %.2f) | perfect cut %.1f (%.3f t/r) | no cut %.1f" % (r2s["tps"], r2s["tpr"], 1 + sum(k * c for k, c in r2s["khist"].items()) / r2s["rounds"], r2p["tps"], r2p["tpr"], walk(v2, lambda i: 7)["tps"]))
    for depth in (3, 4):
        t, c, off = mtp_offer(mt[sel], mm[sel], depth, gate=True)
        # the gate shortens the offer: rows beyond the first gated row are not offered -> match counted over offered rows only
        offered = off.sum(1)
        mtm = np.minimum(prefix_match(t, truth[sel][:, :depth]), offered)
        conf = np.where(off, c, 0.0)
        vm = V(len(sel), depth, conf, mtm, st.pos[sel])
        D = 0.1128 + 0.1388 * depth
        # cut with the same static rule; zero-confidence rows are not offered, the rule stops there by construction (P of bin 0 is small)
        rs = static_policy([vm], drafter_ms=D)
        rp = walk(vm, lambda i: int(vm.match[i]), drafter_ms=D)
        print("   MTP depth %d gated: static cut %.1f tok/s (%.3f t/r, rows %.2f) | perfect cut %.1f (%.3f t/r) | chain %.3f ms" % (depth, rs["tps"], rs["tpr"], 1 + sum(k * c_ for k, c_ in rs["khist"].items()) / rs["rounds"], rp["tps"], rp["tpr"], D))
    # time per round and tokens per round decomposition of the plain rounds
    print("   verify(1) %.3f ms, verify(2) %.3f ms, drafter D2 %.2f / MTP3 %.2f / MTP4 %.2f ms, host %.3f ms" % (V8[0], V8[1], D2_MS, 0.1128 + 0.1388 * 3, 0.1128 + 0.1388 * 4, HOST_MS))
    # mixes by oracle: best of the two per anchor (upper bound of any per-round rule), no cost for running both, then cost of running both
    t, c, off = mtp_offer(mt[sel], mm[sel], 4, gate=False)
    mt4 = prefix_match(t, truth[sel][:, :4])
    best = np.maximum(d2m, mt4)
    print("   per anchor: mean prefix D2 %.3f, MTP4 %.3f, best-of-two %.3f; P(D2 right at 1 | MTP right at 1) = %.3f, P(D2 right at 1 | MTP wrong at 1) = %.3f" % (
        d2m.mean(), mt4.mean(), best.mean(), (d2m[mt4 >= 1] >= 1).mean(), (d2m[mt4 < 1] >= 1).mean()))
    vb = V(len(sel), 7, st.conf[sel], best, st.pos[sel])
    for D in (D2_MS + 0.1128 + 0.1388 * 3, D2_MS, 0.6):
        print("   best-of-two oracle with a perfect cut, round cost %.2f ms: %.1f tok/s" % (D, walk(vb, lambda i: int(vb.match[i]), drafter_ms=D)["tps"]))

def cmd_masks(root, *names):
    """Head shortlist and recent-token ring variants: mean (matching prefix + 1) over the anchors of the run (same transformer pass for every variant)."""
    tab = {}
    names = names or [n[3:] for n in sorted(os.listdir(os.path.join(root, "st"))) if n.startswith("mk_")]
    for name in names:
        d = os.path.join(root, "st", "mk_" + name)
        if not os.path.exists(os.path.join(d, "meta.json")):
            continue
        cap = load_cap(os.path.join(root, "caps", name + ".d2cap"))
        st = load_study(d, cap)
        row = {}
        for vi, vn in enumerate(st.vars):
            m = prefix_match(st.var_tok[:, vi, :], st.truth)
            row[vn] = (m.mean() + 1, st.n)
        tab[name] = row
    if not tab:
        return
    vs = list(next(iter(tab.values())).keys())
    print("mean (matching prefix + 1) over the anchors, stride-sampled; rel = vs the full head")
    print("%-12s" % "variant" + "".join("%18s" % ("%s (%d)" % (n, tab[n]["full"][1])) for n in tab))
    for v in vs:
        print("%-12s" % v + "".join("%11.3f %5.1f%%" % (tab[n][v][0], 100.0 * (tab[n][v][0] / tab[n]["full"][0] - 1)) for n in tab))

def cmd_taps(root, *names):
    """Tap variants (tp1 = the five blocks 20 24 28 32 36 as a control, tp2..6 = one tap zeroed, ...): mean (prefix + 1) over the anchors of the run."""
    specs = ["L20,L24,L28,L32,L36", "Z,L24,L28,L32,L36", "L20,Z,L28,L32,L36", "L20,L24,Z,L32,L36", "L20,L24,L28,Z,L36", "L20,L24,L28,L32,Z", "L21,L25,L29,L33,L37", "L22,L26,L30,L34,L38",
             "L18,L22,L26,L30,L34", "L23,L27,L31,L35,L39", "L20,L24,L28,L32,Rm", "L20,L24,L28,L32,R0", "L20,L24,L28,L32,L39", "L20,L24,L28,L32,L38"]
    for name in names or ["f_code", "f_think"]:
        cap = load_cap(os.path.join(root, "caps", name + ".d2cap"))
        base = load_study(os.path.join(root, "st", "base_" + name), cap)
        print("== %s (anchors %d, stride 3); base study (all anchors) mean prefix + 1 = %.3f" % (name, base.n // 3, base.match.mean() + 1))
        ref = None
        for i, sp in enumerate(specs):
            d = os.path.join(root, "st", "tp%d_%s" % (i + 1, name))
            if not os.path.exists(os.path.join(d, "meta.json")):
                continue
            st = load_study(d, cap)
            v = st.match.mean() + 1
            cond = [((st.match > j).sum() / max((st.match >= j).sum(), 1)) for j in range(3)]
            if i == 0:
                ref = v
            print("   %-24s %.3f (%+.1f %%)  cond@1..3 %s" % (sp, v, 100.0 * (v / ref - 1) if ref else 0, " ".join("%.2f" % c for c in cond)))

def cmd_window(root, *names):
    for name in names or ["f_edit2k", "f_code", "m1"]:
        cap = load_cap(os.path.join(root, "caps", name + ".d2cap")) if os.path.exists(os.path.join(root, "caps", name + ".d2cap")) else None
        if cap is None:
            continue
        print("== %s (%d prompt, %d tokens)" % (name, cap.n_prompt, cap.n_tok))
        for w in (128, 256, 512, 1024, 2048, 4096):
            d = os.path.join(root, "st", "w%d_%s" % (w, name))
            if not os.path.exists(os.path.join(d, "meta.json")):
                continue
            st = load_study(d, cap)
            pos = st.pos
            late = pos >= 2048
            m = st.match
            print("   ring %5d: mean prefix + 1 = %.3f (all %d anchors) | anchors at position >= 2048: %.3f (%d) | < 2048: %.3f" % (
                w, m.mean() + 1, st.n, (m[late].mean() + 1) if late.any() else float('nan'), late.sum(), (m[~late].mean() + 1) if (~late).any() else float('nan')))

def cmd_skip(root, group="think", *names):
    """The drafter's round is paid even when the round ends as a plain step (k = 0). A rule that does not run the forecast in the round after a plain round
    (the proposals of such a round would have been cut again with probability p) is replayed on the static-calibrated cut."""
    names = names or GROUPS[group]
    sts = [load_bundle(root, n)[1] for n in names if os.path.exists(os.path.join(root, "st", "base_" + n, "meta.json"))]
    nb = 8
    hit = np.zeros((nb, 7)); seen = np.zeros((nb, 7))
    for st in sts:
        for j in range(7):
            ok = st.match >= j
            b = np.minimum((st.conf[:, j] * nb).astype(int), nb - 1)
            for bb in range(nb):
                sel = ok & (b == bb)
                seen[bb, j] += sel.sum(); hit[bb, j] += (sel & (st.match > j)).sum()
    binp = (hit.sum(1) + 1e-9) / (seen.sum(1) + 2e-9)
    P = (hit + 6.0 * binp[:, None]) / (seen + 6.0)
    def run(skip_after_plain, lam=0.5, inject_ms=0.06, n_skip=1):
        tt = mm = 0.0
        plain_total = 0
        for st in sts:
            i = 0; prev_plain = 0
            while i < st.n:
                skipping = prev_plain > 0 and skip_after_plain
                if skipping:
                    prev_plain -= 1
                    tt += 1; mm += verify_ms(1) + inject_ms + HOST_MS
                    i += 1
                    continue
                b = np.minimum((st.conf[i] * nb).astype(int), nb - 1)
                e = 1.0; s_ = 1.0
                best = e - lam * (verify_ms(1) + D2_MS + HOST_MS); bk = 0
                for k in range(1, 8):
                    s_ *= P[b[k - 1], k - 1]
                    e += s_
                    val = e - lam * (verify_ms(k + 1) + D2_MS + HOST_MS)
                    if val > best:
                        best, bk = val, k
                a = min(int(st.match[i]), bk)
                tt += a + 1; mm += verify_ms(bk + 1) + D2_MS + HOST_MS
                if bk == 0:
                    prev_plain = n_skip; plain_total += 1
                i += a + 1
        return 1000.0 * tt / mm, plain_total
    base_tps, pl = run(False)
    print("== %s (%s): static cut %.1f tok/s, %d plain rounds with a drafter run" % (group, "+".join(names), base_tps, pl))
    for n_skip in (1, 2, 3):
        tps, _ = run(True, n_skip=n_skip)
        print("   no forecast for %d round(s) after a plain round: %.1f tok/s (%+.1f %%)" % (n_skip, tps, 100.0 * (tps / base_tps - 1)))

def head_v(st, n):
    return V(min(n, st.n), st.NP, st.conf[:n], st.match[:n], st.pos[:n])

def cmd_lev(root, n_tok="700"):
    """Levers on the first n tokens of the bench-like texts (f_code = the bench code prompt's CPU text, f_think = the thinking prompt's): static cut, drafter cost, row cost, wider windows."""
    n = int(n_tok)
    for name in ("f_code", "f_think"):
        cap, st = load_bundle(root, name)
        v = head_v(st, n)
        print("== %s first %d anchors" % (name, n))
        base = static_policy([v])
        print("   static-calibrated cut (learned on this text): %.1f tok/s %.3f t/r" % (base["tps"], base["tpr"]))
        for D in (0.92, 0.70, 0.60, 0.445):
            print("   drafter round %.3f ms: static %.1f, perfect %.1f" % (D, static_policy([v], drafter_ms=D)["tps"], walk(v, lambda i: int(v.match[i]), drafter_ms=D)["tps"]))
        for sc in (1.0, 0.85, 0.75, 0.5):
            tb = scaled_table(sc)
            print("   row cost x%.2f: static %.1f, perfect %.1f" % (sc, static_policy([v], table=tb)["tps"], walk(v, lambda i: int(v.match[i]), table=tb)["tps"]))
        for dd, sc in ((0.6, 0.85), (0.445, 0.75)):
            tb = scaled_table(sc)
            print("   drafter %.3f ms and row cost x%.2f: static %.1f, perfect %.1f" % (dd, sc, static_policy([v], table=tb, drafter_ms=dd)["tps"], walk(v, lambda i: int(v.match[i]), table=tb, drafter_ms=dd)["tps"]))
        print("   perfect cut (no cost change): %.1f ; no cut: %.1f" % (walk(v, lambda i: int(v.match[i]))["tps"], walk(v, lambda i: 7)["tps"]))

if __name__ == "__main__":
    root = os.environ.get("RUE_DEV", ".")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "t1"
    globals()["cmd_" + cmd](root, *sys.argv[2:])
