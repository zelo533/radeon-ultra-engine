#!/usr/bin/env python3
"""Entropy and duplicate scan of the quantised tensors of the tested model file (read-only, CPU, single thread).
usage: scan.py MODEL OUTDIR PART NPARTS      (tensor i is handled by part i % NPARTS)
Writes OUTDIR/scan_PART.json and OUTDIR/hash_<type>_PART.npy"""
import sys, os, json, re, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from gg import parse, nbytes, BS

def H(counts):
    c = counts[counts > 0].astype(np.float64); n = c.sum()
    return float(-(c * np.log2(c / n)).sum()) if n else 0.0     # bits in total (N * H)

def hist(a, nsym):
    return np.bincount(a.ravel().astype(np.int64), minlength=nsym)

def cond1(a2d, nsym):
    """H(cur | prev) total bits for consecutive symbols along axis 1 (within a block row)."""
    prev = a2d[:, :-1].astype(np.int64).ravel(); cur = a2d[:, 1:].astype(np.int64).ravel()
    pair = np.bincount(prev * nsym + cur, minlength=nsym * nsym)
    return H(pair) - H(np.bincount(prev, minlength=nsym)), cur.size

def condk(sym, ctx, nsym, nctx):
    pair = np.bincount(ctx.astype(np.int64).ravel() * nsym + sym.astype(np.int64).ravel(), minlength=nsym * nctx)
    return H(pair) - H(np.bincount(ctx.astype(np.int64).ravel(), minlength=nctx))

def u16(b, lo): return b[:, lo].astype(np.uint16) | (b[:, lo + 1].astype(np.uint16) << 8)

def k4_scales(s):   # s: (n,12) uint8 -> sc,m (n,8) each 6 bit
    n = s.shape[0]; sc = np.zeros((n, 8), np.uint8); m = np.zeros((n, 8), np.uint8)
    for j in range(8):
        if j < 4: sc[:, j] = s[:, j] & 63; m[:, j] = s[:, j + 4] & 63
        else:
            sc[:, j] = (s[:, j + 4] & 0xF) | ((s[:, j - 4] >> 6) << 4); m[:, j] = (s[:, j + 4] >> 4) | ((s[:, j] >> 6) << 4)
    return sc, m

def streams(t, b):
    """b: (n, bs) uint8. returns list of (name, symbols(n,k), nsym, alloc_bits_total, order1?)"""
    n = b.shape[0]; S = []
    if t == 'Q8_0':
        S.append(('q', (b[:, 2:].view(np.int8).astype(np.int16) + 128), 256, n * 32 * 8, True))
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False))
    elif t in ('Q4_K', 'Q5_K'):
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False)); S.append(('dmin', u16(b, 2).reshape(n, 1), 65536, n * 16, False))
        sc, m = k4_scales(b[:, 4:16]); S.append(('sc6', sc, 64, n * 8 * 6, True)); S.append(('min6', m, 64, n * 8 * 6, True))
        if t == 'Q4_K':
            qs = b[:, 16:144].reshape(n, 4, 32); v = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(n, 256)
            S.append(('q4', v, 16, n * 256 * 4, True))
        else:
            qh = b[:, 16:48]; qs = b[:, 48:176].reshape(n, 4, 32); lo = qs & 15; hi = qs >> 4
            u = np.arange(4)
            b1 = (qh[:, None, :] >> (2 * u)[None, :, None]) & 1; b2 = (qh[:, None, :] >> (2 * u + 1)[None, :, None]) & 1
            v = np.concatenate([lo | (b1 << 4), hi | (b2 << 4)], axis=2).reshape(n, 256)
            S.append(('q5', v, 32, n * 256 * 5, True))
    elif t == 'Q6_K':
        ql = b[:, 0:128].reshape(n, 2, 2, 32); qh = b[:, 128:192].reshape(n, 2, 32)
        # half h: ql[h][0:32] (idx 0), ql[h][32:64] (idx 1)
        a0 = (ql[:, :, 0] & 15) | (((qh >> 0) & 3) << 4); a1 = (ql[:, :, 1] & 15) | (((qh >> 2) & 3) << 4)
        a2 = (ql[:, :, 0] >> 4) | (((qh >> 4) & 3) << 4); a3 = (ql[:, :, 1] >> 4) | (((qh >> 6) & 3) << 4)
        v = np.concatenate([a0, a1, a2, a3], axis=2).reshape(n, 256)
        S.append(('q6', v, 64, n * 256 * 6, True))
        S.append(('sc8', b[:, 192:208].view(np.int8).astype(np.int16) + 128, 256, n * 16 * 8, True))
        S.append(('d', u16(b, 208).reshape(n, 1), 65536, n * 16, False))
        S.append(('hi2', v >> 4, 4, 0, True))
    elif t == 'IQ4_XS':
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False))
        sh = u16(b, 2); sl = b[:, 4:8]; ls = np.zeros((n, 8), np.uint8)
        for ib in range(8): ls[:, ib] = ((sl[:, ib // 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4).astype(np.uint8)
        S.append(('sc6', ls, 64, n * 8 * 6, True))
        qs = b[:, 8:136].reshape(n, 8, 16); v = np.concatenate([qs & 15, qs >> 4], axis=2).reshape(n, 256)
        S.append(('q4', v, 16, n * 256 * 4, True))
        S.append(('q4|sc', (v.reshape(n, 8, 32), np.repeat(ls[:, :, None], 32, 2)), 16, 0, 'ctx64'))
    elif t == 'IQ3_S':
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False))
        qs = b[:, 2:66].astype(np.uint16); qh = b[:, 66:74]
        bit = ((qh[:, :, None] >> np.arange(8)[None, None, :]) & 1).reshape(n, 64).astype(np.uint16)
        idx = qs | (bit << 8)
        S.append(('idx9', idx, 512, n * 64 * 9, True))
        sc = np.zeros((n, 8), np.uint8)
        for j in range(8): sc[:, j] = (b[:, 106 + j // 2] >> (4 * (j % 2))) & 0xF
        S.append(('sc4', sc, 16, n * 8 * 4, True))
        S.append(('idx9|sc4', (idx.reshape(n, 8, 8), np.repeat(sc[:, :, None], 8, 2)), 512, 0, 'ctx16'))
        sg = b[:, 74:106]; S.append(('signs8', sg.reshape(n, 32), 256, n * 32 * 8, True))
    elif t == 'IQ3_XXS':
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False))
        S.append(('idx8', b[:, 2:66], 256, n * 64 * 8, True))
        aux = (b[:, 66:98].reshape(n, 8, 4).astype(np.uint32)); aux = aux[:, :, 0] | (aux[:, :, 1] << 8) | (aux[:, :, 2] << 16) | (aux[:, :, 3] << 24)
        S.append(('sc4', (aux >> 28).astype(np.uint8), 16, n * 8 * 4, True))
        sg = np.stack([(aux >> (7 * k)) & 127 for k in range(4)], axis=2).reshape(n, 32)
        S.append(('sign7', sg, 128, n * 32 * 7, True))
    elif t == 'BF16':
        w = b.view(np.uint16).reshape(n, -1)       # here b is (n, 2*k)
        S.append(('top8(sign+exp7)', (w >> 8), 256, 0, False)); S.append(('exp8', (w >> 7) & 255, 256, 0, False))
        S.append(('mant7', w & 127, 128, 0, False)); S.append(('sign', w >> 15, 2, 0, False))
    else:
        S.append(('bytes', b[:, 2:], 256, n * (b.shape[1] - 2) * 8, True))
        S.append(('d', u16(b, 0).reshape(n, 1), 65536, n * 16, False))
    return S

def group_of(name):
    m = re.match(r'blk\.(\d+)\.(.*)', name)
    if not m: return 'head' if name == 'output.weight' else ('final_hc' if name.startswith('output_hc') and 'norm' not in name else None)
    L = int(m.group(1)); r = m.group(2)
    if L == 40: return None
    for k, g in (('ffn_gate_exps', 'exp_gate'), ('ffn_up_exps', 'exp_up'), ('ffn_down_exps', 'exp_down'), ('shexp.weight', 'shexp'),
                 ('hc_attn_down', 'hc_down'), ('hc_ffn_down', 'hc_down'), ('hc_attn_up', 'hc_up'), ('hc_ffn_up', 'hc_up'),
                 ('attn_qkv_gate', 'gdn_qkvz'), ('ssm_out', 'gdn_out'), ('attn_q.weight', 'attn_q'), ('attn_output', 'attn_out'),
                 ('attn_k.weight', 'attn_k'), ('attn_v.weight', 'attn_v'), ('indexer.q_proj', 'idx_q'), ('indexer.k_proj', 'idx_k'),
                 ('ffn_gate_inp.weight', 'router'), ('ple_key', 'ple_key'), ('ple_value', 'ple_value'), ('ssm_beta_alpha', 'beta_alpha')):
        if k in r:
            if k == 'shexp.weight' and 'inp' in r: return None
            return g
    return None

def main():
    path, out, part, nparts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    kv, ts = parse(path); mm = np.memmap(path, dtype=np.uint8, mode='r')
    rng = np.random.default_rng(1); R = {}
    res = {}; hashes = {}; t0 = time.time(); done = 0
    for i, (name, dims, ty, off) in enumerate(ts):
        g = group_of(name)
        if g is None or i % nparts != part or ty not in BS or ty in ('F32', 'F16'): continue
        nb, ne = nbytes(dims, ty); be, bs = BS[ty]
        if ty == 'BF16': bs_eff, nblk = 512, nb // 512      # rows of 256 values
        else: bs_eff, nblk = bs, nb // bs
        arr = mm[off: off + nblk * bs_eff].reshape(nblk, bs_eff)
        key = (g, ty); r = res.setdefault(key, {'bytes': 0, 'streams': {}, 'blocks': 0, 'zero_blocks': 0, 'dzero': 0})
        r['bytes'] += nblk * bs_eff; r['blocks'] += nblk
        CH = 65536 if ty != 'BF16' else 16384
        agg = {}
        for c0 in range(0, nblk, CH):
            b = np.ascontiguousarray(arr[c0:c0 + CH]); n = b.shape[0]
            if ty != 'BF16':
                r['zero_blocks'] += int((b.max(axis=1) == 0).sum())
                if bs_eff not in R: R[bs_eff] = rng.integers(1, 2**63, size=bs_eff, dtype=np.uint64) | np.uint64(1)
                full = (b.astype(np.uint64) * R[bs_eff]).sum(axis=1)
                # code-only hash: drop the f16 d (first two bytes; last two for Q6_K)
                msk = np.ones(bs_eff, np.uint64); 
                if ty == 'Q6_K': msk[208:210] = 0
                elif ty in ('Q8_0', 'IQ3_S', 'IQ3_XXS', 'IQ4_XS', 'Q4_K', 'Q5_K') or True: msk[0:2] = 0
                code = (b.astype(np.uint64) * (R[bs_eff] * msk)).sum(axis=1)
                hashes.setdefault((ty, 'full'), []).append(full); hashes.setdefault((ty, 'code'), []).append(code)
            for (sname, sym, nsym, alloc, o1) in streams(ty, b):
                a = agg.setdefault(sname, {'cnt': np.zeros(nsym, np.int64), 'alloc': 0, 'N': 0, 'c1': 0.0, 'c1n': 0, 'cc': None, 'nsym': nsym})
                if o1 == 'ctx16' or o1 == 'ctx64':
                    s2, c2 = sym; nctx = 16 if o1 == 'ctx16' else 64
                    pair = np.bincount(c2.astype(np.int64).ravel() * nsym + s2.astype(np.int64).ravel(), minlength=nsym * nctx)
                    a['cc'] = pair if a['cc'] is None else a['cc'] + pair; a['nctx'] = nctx; a['N'] += s2.size
                    continue
                a['cnt'] += hist(sym, nsym); a['alloc'] += alloc; a['N'] += sym.size
                if o1 and sym.shape[1] > 1 and nsym <= 512:
                    cb, cn = cond1(sym, nsym); a['c1'] += cb; a['c1n'] += cn
        for sname, a in agg.items():
            s = r['streams'].setdefault(sname, {'N': 0, 'alloc': 0, 'H_marg_per_tensor': 0.0, 'c1_bits': 0.0, 'c1_n': 0, 'H_cond_ctx': 0.0, 'nsym': a['nsym']})
            s['N'] += a['N']; s['alloc'] += a['alloc']
            if a['cc'] is not None:
                nctx = a['nctx']; cc = a['cc']; ctxc = cc.reshape(nctx, a['nsym']).sum(axis=1)
                s['H_cond_ctx'] += H(cc) - H(ctxc)
            else:
                s['H_marg_per_tensor'] += H(a['cnt']); s['c1_bits'] += a['c1']; s['c1_n'] += a['c1n']
        done += 1
        if done % 10 == 0: print(f'[{part}] {done} tensors, {time.time()-t0:.0f}s, last {name}', flush=True)
    json.dump({f'{k[0]}|{k[1]}': v for k, v in res.items()}, open(f'{out}/scan_{part}.json', 'w'))
    for k, v in hashes.items(): np.save(f'{out}/hash_{k[0]}_{k[1]}_{part}.npy', np.concatenate(v))
    print('done', time.time() - t0)

main()
