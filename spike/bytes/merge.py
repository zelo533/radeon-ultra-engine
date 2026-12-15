#!/usr/bin/env python3
import sys, json, glob, numpy as np
d = sys.argv[1]; R = {}
for f in sorted(glob.glob(f'{d}/scan_*.json')):
    for k, v in json.load(open(f)).items():
        r = R.setdefault(k, {'bytes': 0, 'blocks': 0, 'zero_blocks': 0, 'streams': {}})
        r['bytes'] += v['bytes']; r['blocks'] += v['blocks']; r['zero_blocks'] += v['zero_blocks']
        for s, x in v['streams'].items():
            y = r['streams'].setdefault(s, {'N': 0, 'alloc': 0, 'H': 0.0, 'c1': 0.0, 'c1n': 0, 'cc': 0.0, 'nsym': x['nsym']})
            y['N'] += x['N']; y['alloc'] += x['alloc']; y['H'] += x['H_marg_per_tensor']; y['c1'] += x['c1_bits']; y['c1n'] += x['c1_n']; y['cc'] += x['H_cond_ctx']
rows = []
for k in sorted(R):
    r = R[k]; tot_alloc = r['bytes'] * 8; ent = 0.0; ent1 = 0.0; detail = []
    for s, y in r['streams'].items():
        if y['alloc'] == 0 and y['cc'] == 0 and s not in ('top8(sign+exp7)', 'exp8', 'mant7', 'sign', 'hi2'): continue
        if s in ('hi2',): detail.append(f"{s}:{y['H']/y['N']:.3f}/2"); continue
        if y['cc']:
            detail.append(f"{s}:{y['cc']/y['N']:.3f}(cond)"); continue
        h = y['H'] / y['N']; h1 = (y['c1'] / y['c1n']) if y['c1n'] else h
        if k.endswith('BF16'):
            detail.append(f"{s}:{h:.3f}"); continue
        ent += y['H']; ent1 += (y['c1'] + y['H'] * 0) if False else (y['N'] * (h1 if y['c1n'] else h))
        detail.append(f"{s}:{h:.3f}|{h1:.3f}/{y['alloc']/y['N']:.2f}")
    if not k.endswith('BF16') and r['streams']:
        rows.append((k, r['bytes'] / 1e6, 100 * (1 - ent / tot_alloc) if tot_alloc else 0, 100 * (1 - ent1 / tot_alloc) if tot_alloc else 0, r['zero_blocks'], detail))
    else: rows.append((k, r['bytes'] / 1e6, None, None, r['zero_blocks'], detail))
for k, mb, g, g1, zb, det in rows:
    print(f"{k:18s} {mb:8.1f} MB  entropy-saving marg {g if g is None else round(g,2)} %  order1 {g1 if g1 is None else round(g1,2)} %  zero_blocks {zb}   " + '  '.join(det))
# duplicates
print('--- duplicates (blocks of the tensors read per token; experts counted in full, 256 per layer)')
for ty in ('Q8_0', 'Q4_K', 'Q5_K', 'Q6_K', 'IQ4_XS', 'IQ3_S', 'IQ3_XXS', 'IQ2_XXS', 'IQ2_XS', 'IQ2_S', 'IQ1_M'):
    for kind in ('full', 'code'):
        fs = sorted(glob.glob(f'{d}/hash_{ty}_{kind}_*.npy'))
        if not fs: continue
        h = np.concatenate([np.load(f) for f in fs]); u, c = np.unique(h, return_counts=True)
        print(f'{ty:8s} {kind:5s} blocks {h.size:12d} unique {u.size:12d} duplicated-away {100*(1-u.size/h.size):.4f} %  most common block count {c.max()}  top3 counts {np.sort(c)[-3:]}')
