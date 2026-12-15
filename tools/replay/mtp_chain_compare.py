#!/usr/bin/env python3
"""Compare the reference's MTP chain (rue-mtp-trace, chain F) with llama.cpp's (oracle_mtpchain) anchor by anchor.
usage: mtp_chain_compare.py ORACLE.jsonl REF.jsonl [DEPTH]"""
import json, sys
orc = {}
for l in open(sys.argv[1]):
    j = json.loads(l); orc[j['a']] = j
ref = {}
for l in open(sys.argv[2]):
    j = json.loads(l); ref[j['a']] = j
D = int(sys.argv[3]) if len(sys.argv) > 3 else 4
common = sorted(set(orc) & set(ref))
n = len(common)
eq = [0] * D
eq_pref = [0] * D
marg_close = 0
firstdiff = []
for a in common:
    o = orc[a]['tok'][:D]; r = ref[a]['F']['t'][:D]
    for k in range(D):
        if o[k] == r[k]: eq[k] += 1
    p = 0
    while p < D and o[p] == r[p]: p += 1
    for k in range(p): eq_pref[k] += 1
    if p < D: firstdiff.append((a, p + 1, o[p], r[p], orc[a]['l1'][p] - orc[a]['l2'][p], ref[a]['F']['m'][p]))
print('anchors compared', n, '(%d..%d)' % (common[0], common[-1]))
for k in range(D):
    print('depth %d: same token in %d / %d anchors; same token with all earlier depths equal: %d' % (k + 1, eq[k], n, eq_pref[k]))
print('first differences (anchor, depth, oracle token, ref token, oracle margin, ref margin):')
for x in firstdiff[:12]: print('  ', x)
if firstdiff:
    print('  margins of all first differences: max oracle margin %.3f, max ref margin %.3f' % (max(x[4] for x in firstdiff), max(x[5] for x in firstdiff)))
