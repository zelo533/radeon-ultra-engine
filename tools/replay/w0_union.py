#!/usr/bin/env python3
"""W0 (docs/DESIGN-windows.md 11.1, review F5): expert-union growth of verification windows from recorded routing.

Input : one or more run directories written by rue-policy-gen (top8.u8 + gen.json), the tensor table
        (the tensor table of the model file) for the real per-layer expert bytes.
Output: JSON (--json) and markdown tables (stdout).

Definitions (all on the TEACHER-FORCED true continuation, i.e. a window that is fully accepted):
  position s = step s of the run (fed token of step s); a window of W rows starting at s covers steps s..s+W-1.
  U_l(s, W)  = number of distinct experts among the top-8 sets of layer l at steps s..s+W-1
  bytes(s,W) = sum over layers of U_l * (gate+up+down bytes of ONE expert of layer l)   (docs/FORMATS.md role table)
  reuse      = |top8_l(s) & top8_l(s+1)|
  share-all  = P(U_l(s, W) == 8): every row of the window routes to exactly the anchor's 8 experts
"""
import argparse, json, math, os, sys
import numpy as np

W_LIST = list(range(1, 17)) + [24, 32]


def expert_bytes(tsv):
    """bytes of one routed expert (gate + up + down) for each of the 40 trunk layers"""
    per = {}
    for line in open(tsv):
        f = line.rstrip('\n').split('\t')
        if len(f) < 5 or not f[0].startswith('blk.'):
            continue
        name = f[0]
        for kind in ('ffn_gate_exps', 'ffn_up_exps', 'ffn_down_exps'):
            if '.%s.weight' % kind in name:
                l = int(name.split('.')[1])
                per.setdefault(l, {})[kind] = int(f[4]) / 256.0
    out = np.zeros(40)
    for l in range(40):
        out[l] = sum(per[l].values())
    return out


def load_run(d):
    gp = os.path.join(d, 'gen.json')
    g = json.load(open(gp)) if os.path.exists(gp) else {}
    raw = np.fromfile(os.path.join(d, 'top8.u8'), dtype=np.uint8)
    T = raw.size // 320
    R = raw[:T * 320].reshape(T, 40, 8)
    return R, g


def window_counts(R, Wmax=32):
    """U[l][W][s] for W = 1..Wmax (distinct experts of layer l among steps s..s+W-1), as int16 arrays"""
    T = R.shape[0]
    U = np.zeros((40, Wmax + 1, T), dtype=np.int16)
    for l in range(40):
        masks = np.zeros((T, 4), dtype=np.uint64)   # 256-bit sets
        for k in range(8):
            e = R[:, l, k].astype(np.int64)
            word = e >> 6
            bit = (np.uint64(1) << (e & 63).astype(np.uint64))
            for w in range(4):
                masks[:, w] |= np.where(word == w, bit, np.uint64(0))
        acc = np.zeros((T, 4), dtype=np.uint64)
        for W in range(1, Wmax + 1):
            # window of W rows starting at s: OR of masks[s..s+W-1]; build incrementally from W-1
            if W == 1:
                acc = masks.copy()
            else:
                acc = acc[:-1] | masks[W - 1:]
            cnt = np.zeros(acc.shape[0], dtype=np.int16)
            for w in range(4):
                x = acc[:, w]
                # popcount of uint64
                c = np.zeros(x.shape, dtype=np.int16)
                y = x.copy()
                for _ in range(64):
                    c += (y & np.uint64(1)).astype(np.int16)
                    y >>= np.uint64(1)
                cnt += c
            U[l, W, :cnt.size] = cnt
            # entries beyond cnt.size stay 0 (invalid); callers use the first T-W+1
    return U


def fit_power(Wv, Uv):
    """least squares of log(U-8) = log a + b log(W-1) over W >= 2"""
    x = np.log(np.array([w - 1 for w in Wv if w >= 2], dtype=float))
    y = np.log(np.maximum(np.array([u - 8 for w, u in zip(Wv, Uv) if w >= 2]), 1e-3))
    b, la = np.polyfit(x, y, 1)
    return math.exp(la), b


def analyse(name, R, ebytes, rng, steps_from=0):
    R = R[steps_from:]
    T = R.shape[0]
    U = window_counts(R)
    res = {'name': name, 'steps': int(T), 'W': {}}
    layer_types = {
        'L0-2': [0, 1, 2],
        'gdn': [l for l in range(3, 40) if l % 4 != 3],
        'attn': [l for l in range(3, 40) if l % 4 == 3],
    }
    for W in W_LIST:
        n = T - W + 1
        if n <= 0:
            continue
        u = U[:, W, :n].astype(np.float64)                # [40, n]
        per_win_mean = u.mean(axis=0)                       # layer-average per window
        by = (u * ebytes[:, None]).sum(axis=0)              # bytes per window
        row = {
            'n_windows': int(n),
            'mean_U': float(u.mean()),
            'p90_U_window_mean': float(np.percentile(per_win_mean, 90)),
            'p90_U_layer_window': float(np.percentile(u, 90)),
            'MB_mean': float(by.mean() / 1e6),
            'MB_p90': float(np.percentile(by, 90) / 1e6),
            'share_all_pct': float(100.0 * (u == 8).mean()),
            'per_layer_mean': [float(x) for x in u.mean(axis=1)],
            'per_layer_p90': [float(x) for x in np.percentile(u, 90, axis=1)],
        }
        for tn, ls in layer_types.items():
            row['mean_U_' + tn] = float(u[ls].mean())
        res['W'][str(W)] = row
    # next-token reuse
    ov = np.zeros((40, T - 1))
    for l in range(40):
        a = R[:-1, l, :]
        b = R[1:, l, :]
        ov[l] = (a[:, :, None] == b[:, None, :]).any(axis=2).sum(axis=1)
    res['reuse'] = {
        'mean_overlap_of_8': float(ov.mean()),
        'per_layer': [float(x) for x in ov.mean(axis=1)],
        'p_all8_same_pct': float(100.0 * (ov == 8).mean()),
        'p_ge6_pct': float(100.0 * (ov >= 6).mean()),
        'p_0_pct': float(100.0 * (ov == 0).mean()),
    }
    # window rows that share ALL 8 experts with the anchor (per row, not per window)
    for W in (4, 8, 16):
        n = T - W + 1
        eq = np.zeros((40, n, W - 1), dtype=bool)
        for l in range(40):
            anchor = np.sort(R[:n, l, :], axis=1)
            for r in range(1, W):
                eq[l, :, r - 1] = (np.sort(R[r:r + n, l, :], axis=1) == anchor).all(axis=1)
        res['reuse']['row_equals_anchor_pct_W%d' % W] = [float(100.0 * eq[:, :, r].mean()) for r in range(W - 1)]
    # fit
    Wv = [w for w in W_LIST if str(w) in res['W']]
    Uv = [res['W'][str(w)]['mean_U'] for w in Wv]
    a, b = fit_power(Wv, Uv)
    res['fit'] = {'a': a, 'b': b}
    # unconditional tail: rows after the first rejected draft carry routing of unrelated positions (pessimistic proxy)
    unc = {}
    for W in (4, 8, 16):
        n = T - W + 1
        out = []
        for nacc in range(0, W):
            ucount = 0.0
            cnt = 0
            for s in rng.integers(0, n, size=min(n, 400)):
                rows = list(range(s, s + nacc + 1))
                rows += list(rng.integers(0, T, size=W - 1 - nacc))
                tot = 0
                for l in range(40):
                    tot += len(set(R[rows, l, :].ravel().tolist()))
                ucount += tot / 40.0
                cnt += 1
            out.append(ucount / cnt)
        unc[str(W)] = out
    res['unconditional'] = unc
    return res


def design_fit(W):
    return 8.0 + 5.5 * (W - 1) ** 0.74 if W > 1 else 8.0


def uniform(W):
    return 256.0 * (1.0 - (1.0 - 8.0 / 256.0) ** W)


def md_tables(results):
    out = []
    for r in results:
        out.append('### W0: %s (%d steps)\n' % (r['name'], r['steps']))
        out.append('| W | mean U (layers avg) | p90 of window mean | p90 over (window, layer) | design fit | uniform | MB read per window mean / p90 | P(U=8) % | mean U L0-2 / GDN / attn |')
        out.append('|---:|---:|---:|---:|---:|---:|---:|---:|---|')
        for W in W_LIST:
            e = r['W'].get(str(W))
            if not e:
                continue
            out.append('| %d | %.2f | %.2f | %.0f | %.1f | %.1f | %.0f / %.0f | %.1f | %.1f / %.1f / %.1f |' % (
                W, e['mean_U'], e['p90_U_window_mean'], e['p90_U_layer_window'], design_fit(W), uniform(W), e['MB_mean'], e['MB_p90'],
                e['share_all_pct'], e['mean_U_L0-2'], e['mean_U_gdn'], e['mean_U_attn']))
        ru = r['reuse']
        out.append('\nnext-token reuse: mean overlap %.2f of 8, P(all 8 equal) %.1f %%, P(>=6) %.1f %%, P(none) %.1f %%; fitted U = 8 + %.2f (W-1)^%.2f\n' % (
            ru['mean_overlap_of_8'], ru['p_all8_same_pct'], ru['p_ge6_pct'], ru['p_0_pct'], r['fit']['a'], r['fit']['b']))
        for W in (4, 8, 16):
            k = 'row_equals_anchor_pct_W%d' % W
            if k in ru:
                out.append('rows of a W=%d window whose 8 experts all equal the anchor\'s (per row offset 1..%d, %%): %s' % (W, W - 1, ' '.join('%.1f' % x for x in ru[k])))
        out.append('')
        for W, v in r['unconditional'].items():
            out.append('unconditional tail, W=%s, mean U when only the first n_acc+1 rows are real (n_acc = 0..%d): %s' % (W, int(W) - 1, ' '.join('%.1f' % x for x in v)))
        out.append('')
    return '\n'.join(out)


def md_per_layer(results, eb):
    out = []
    for r in results:
        out.append('### W0 per layer: %s\n' % r['name'])
        out.append('| layer | type | MB per expert (gate+up+down) | U(2) | U(4) | U(8) | U(16) | U(32) | p90 U(8) | next-token overlap of 8 |')
        out.append('|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|')
        for l in range(40):
            t = 'attn' if l % 4 == 3 else 'gdn'
            g = lambda W: r['W'][str(W)]['per_layer_mean'][l]
            out.append('| %d | %s | %.2f | %.1f | %.1f | %.1f | %.1f | %.1f | %.0f | %.2f |' % (
                l, t, eb[l] / 1e6, g(2), g(4), g(8), g(16), g(32), r['W']['8']['per_layer_p90'][l], r['reuse']['per_layer'][l]))
        out.append('')
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', action='append', required=True, help='NAME=DIR (a rue-policy-gen output directory)')
    ap.add_argument('--tensors', required=True)
    ap.add_argument('--json', default='')
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--per-layer', action='store_true')
    a = ap.parse_args()
    eb = expert_bytes(a.tensors)
    print('expert bytes per layer: min %.0f max %.0f sum over layers %.1f MB (one expert each)' % (eb.min(), eb.max(), eb.sum() / 1e6), file=sys.stderr)
    rng = np.random.default_rng(1)
    results = []
    for spec in a.run:
        name, d = spec.split('=', 1)
        R, g = load_run(d)
        if a.max_steps:
            R = R[:a.max_steps]
        print('%s: %d steps' % (name, R.shape[0]), file=sys.stderr)
        results.append(analyse(name, R, eb, rng))
    if a.json:
        json.dump(results, open(a.json, 'w'))
    print('expert bytes: 8 experts of every layer = %.1f MB (plain token); per expert-set of all layers %.2f MB\n' % (8 * eb.sum() / 1e6, eb.sum() / 1e6))
    print(md_tables(results))
    if a.per_layer:
        print(md_per_layer(results, eb))


if __name__ == '__main__':
    main()
