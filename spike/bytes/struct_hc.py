#!/usr/bin/env python3
"""Structure of the small dense tensors of the tested file: BF16 exponent windows (fixed-width lossless repack feasibility),
stream similarity and spectra of the hyper-connection matrices. usage: struct_hc.py MODEL OUT"""
import sys, os, json, re, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gg import parse, nbytes

path, out = sys.argv[1], sys.argv[2]
kv, ts = parse(path); mm = np.memmap(path, dtype=np.uint8, mode='r'); T = {n: (d, t, o) for n, d, t, o in ts}
def bf16(name):
    d, t, o = T[name]; ne = int(np.prod(d)); assert t == 'BF16'
    return np.asarray(mm[o:o + ne * 2]).view(np.uint16).reshape(int(d[1]) if len(d) > 1 else 1, int(d[0]))
def q8(name):
    d, t, o = T[name]; assert t == 'Q8_0'; rows = int(d[1]); nb = int(d[0]) // 32
    b = np.asarray(mm[o:o + rows * nb * 34]).reshape(rows, nb, 34)
    dd = b[:, :, :2].copy().view(np.float16).reshape(rows, nb).astype(np.float32)
    q = b[:, :, 2:].view(np.int8).astype(np.float32)
    return (q * dd[:, :, None]).reshape(rows, nb * 32), q, dd
res = {}
# ---- 1. BF16 exponent windows -----------------------------------------------------------------------------------------------
groups = {'router_f32': None}
bf = {'attn_k': 'attn_k.weight', 'attn_v': 'attn_v.weight', 'idx_q': 'indexer.q_proj.weight', 'idx_k': 'indexer.k_proj.weight', 'beta_alpha': 'ssm_beta_alpha.weight'}
def window_stats(w, G=32):
    e = ((w >> 7) & 255).astype(np.int16); zero = (w & 0x7FFF) == 0
    n = (e.shape[1] // G) * G; e = e[:, :n].reshape(e.shape[0], -1, G); z = zero[:, :n].reshape(e.shape[0], -1, G)
    big = np.where(z, 0, e); sm = np.where(z, 255, e)
    mx = big.max(2); mn = np.where(z.all(2), 0, sm.min(2)); rng = (mx - mn)
    rng = np.where(z.all(2), 0, rng)
    return rng, float(zero.mean())
def bits_for(rng): return np.ceil(np.log2(rng + 1)).astype(np.int16)
allbf = []
for lay in range(40):
    for key, suf in bf.items():
        nm = f'blk.{lay}.{suf}'
        if nm in T: allbf.append((key, nm))
allbf += [('ple_key', 'blk.1.ple_key.weight'), ('ple_value', 'blk.1.ple_value.weight'), ('final_hc_down', 'output_hc_down.weight'), ('final_hc_up', 'output_hc_up.weight')]
agg = {}
for key, nm in allbf:
    w = bf16(nm); a = agg.setdefault(key, {'n': 0, 'zero': 0.0, 'e_hist': np.zeros(256), 'rows': 0, 'g': {}})
    a['n'] += w.size; a['e_hist'] += np.bincount(((w >> 7) & 255).ravel(), minlength=256)
    for G in (16, 32, 64):
        rng, zf = window_stats(w, G); b = bits_for(rng)
        ag = a['g'].setdefault(G, {'groups': 0, 'bits_hist': np.zeros(10), 'rowmax_bits_sum': 0.0, 'rows': 0, 'exc_rows': 0})
        ag['groups'] += rng.size; ag['bits_hist'] += np.bincount(b.ravel(), minlength=10)[:10]
        rb = b.max(1); ag['rowmax_bits_sum'] += float(rb.sum()); ag['rows'] += rb.shape[0]
        a['zero'] += zf * w.size / 3
def H(c):
    c = c[c > 0]; p = c / c.sum(); return float(-(p * np.log2(p)).sum())
res['bf16'] = {}
for key, a in agg.items():
    r = {'values': int(a['n']), 'MB_per_token_if_read_once': a['n'] * 2 / 1e6, 'exp_entropy_bits': H(a['e_hist']), 'zero_frac': a['zero'] / a['n']}
    for G, ag in a['g'].items():
        h = ag['bits_hist'] / ag['groups']
        # mean bits per value for: sign 1 + mant 7 + exp offset width (tag per group, base 8 bits per group)
        cum = np.cumsum(h)
        mean_w = float((h * np.arange(10)).sum())
        r[f'G{G}'] = {'P_range_fits_bits': {str(k): float(cum[k]) for k in range(0, 7)}, 'mean_exp_bits_per_group_adaptive': mean_w,
                      'bits_per_value_adaptive_group': 8 + mean_w + (8 + 2) / G, 'mean_rowmax_bits': ag['rowmax_bits_sum'] / ag['rows'],
                      'bits_per_value_row_uniform': 8 + ag['rowmax_bits_sum'] / ag['rows'] + 8 / G}
    res['bf16'][key] = r
    print(key, json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != 'P_range_fits_bits'}) for k, v in r.items()}), flush=True)
# ---- 2. router (F32 in file, BF16 exact): exponent windows of the F32 values as BF16 -------------------------------------------
rr = {'n': 0, 'e_hist': np.zeros(256), 'g32': {'groups': 0, 'bits_hist': np.zeros(10), 'rowmax': 0.0, 'rows': 0}}
exact = 0; tot = 0
for lay in range(40):
    d, t, o = T[f'blk.{lay}.ffn_gate_inp.weight']; u = np.asarray(mm[o:o + 256 * 2048 * 4]).view(np.uint32).reshape(256, 2048)
    exact += int(((u & 0xFFFF) == 0).sum()); tot += u.size
    w = (u >> 16).astype(np.uint16); rr['n'] += w.size; rr['e_hist'] += np.bincount(((w >> 7) & 255).ravel(), minlength=256)
    for G in (32,):
        rng, zf = window_stats(w, G); b = bits_for(rng); ag = rr['g32']; ag['groups'] += rng.size; ag['bits_hist'] += np.bincount(b.ravel(), minlength=10)[:10]; ag['rowmax'] += float(b.max(1).sum()); ag['rows'] += b.shape[0]
h = rr['g32']['bits_hist'] / rr['g32']['groups']
res['router'] = {'bf16_exact_fraction': exact / tot, 'values': rr['n'], 'exp_entropy_bits': H(rr['e_hist']), 'P_range_fits_bits_G32': {str(k): float(np.cumsum(h)[k]) for k in range(7)},
                 'bits_per_value_adaptive_G32': 8 + float((h * np.arange(10)).sum()) + 10 / 32, 'bits_per_value_row_uniform_G32': 8 + rr['g32']['rowmax'] / rr['g32']['rows'] + 8 / 32}
print('router', res['router'], flush=True)
# ---- 3. hyper-connection matrices: stream similarity, spectra ------------------------------------------------------------------
res['hc'] = []
for lay in (0, 1, 2, 5, 13, 20, 30, 39):
    for side in ('attn', 'ffn'):
        W, q, dd = q8(f'blk.{lay}.hc_{side}_down_inject.weight')            # 260 x 8192
        Wd = W[:256].reshape(256, 4, 2048)
        cs = {}
        for a in range(4):
            for b in range(a + 1, 4):
                x, y = Wd[:, a].ravel().astype(np.float64), Wd[:, b].ravel().astype(np.float64); cs[f'{a}{b}'] = float(x @ y / np.sqrt((x @ x) * (y @ y)))
        sv = np.linalg.svd(W[:256].astype(np.float32), compute_uv=False); e = np.cumsum(sv ** 2) / (sv ** 2).sum()
        inj = W[256:260].reshape(4, 4, 2048)
        Wu, _, _ = q8(f'blk.{lay}.hc_{side}_up.weight')                       # 8192 x 256
        svu = np.linalg.svd(Wu.astype(np.float32), compute_uv=False); eu = np.cumsum(svu ** 2) / (svu ** 2).sum()
        Wus = Wu.reshape(4, 2048, 256); csu = {}
        for a in range(4):
            for b in range(a + 1, 4):
                x, y = Wus[a].ravel().astype(np.float64), Wus[b].ravel().astype(np.float64); csu[f'{a}{b}'] = float(x @ y / np.sqrt((x @ x) * (y @ y)))
        # int8 code statistics
        qa = np.abs(q).reshape(-1, 32).max(1)
        r = {'layer': lay, 'side': side, 'down_stream_cos': cs, 'down_rank99': int((e < 0.99).sum() + 1), 'down_rank999': int((e < 0.999).sum() + 1), 'up_stream_cos': csu,
             'up_rank99': int((eu < 0.99).sum() + 1), 'up_rank999': int((eu < 0.999).sum() + 1), 'q_mean_abs_frac_of_127': float(np.abs(q).mean() / 127),
             'frac_q_abs_le_31': float((np.abs(q) <= 31).mean()), 'frac_q_abs_le_63': float((np.abs(q) <= 63).mean())}
        res['hc'].append(r); print(json.dumps(r), flush=True)
# ple_key spectrum
W = bf16('blk.1.ple_key.weight').astype(np.uint32) << 16; W = W.view(np.float32).reshape(8192, 2048)
sv = np.linalg.svd(W, compute_uv=False); e = np.cumsum(sv ** 2) / (sv ** 2).sum(); res['ple_key'] = {'rank99': int((e < 0.99).sum() + 1), 'rank999': int((e < 0.999).sum() + 1)}
print('ple_key', res['ple_key'])
json.dump(res, open(out, 'w'), indent=1)
