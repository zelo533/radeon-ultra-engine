#!/usr/bin/env python3
"""Extra verify cost of rejected rows (review F5 'unconditional tail'): a window whose rows after the first rejected draft still read the experts of garbage
rows. Uses the 'unconditional' tables of w0_union.py (--json) and the acceptance distribution of a drafter walk; prints the mean extra experts per layer and ms per round.
usage: uncond_cost.py W0.json RUNNAME GEN.json MTP.jsonl DEPTH"""
import json, sys
w0 = {r['name']: r for r in json.load(open(sys.argv[1]))}
run = w0[sys.argv[2]]
g = json.load(open(sys.argv[3])); S = g['prompt_ids'] + g['generated_ids']; P = len(g['prompt_ids'])
tr = {}
for l in open(sys.argv[4]):
    j = json.loads(l); tr[j['a']] = j
D = int(sys.argv[5])
W = D + 1
unc = run['unconditional'].get(str(W))
cond = run['W'][str(W)]['mean_U']
per_expert_ms = 267.5 / 8 / 520 + 165.0 / 8 / 480
hist = [0] * W
a = P - 1
while a <= max(tr):
    t = tr[a]['F']['t'][:D]
    n = 0
    while n < D and a + 1 + n < len(S) and t[n] == S[a + 1 + n]: n += 1
    hist[n] += 1
    a += n + 1
tot = sum(hist)
mean_unc = sum(h * u for h, u in zip(hist, unc)) / tot
print('%s depth %d (W=%d): n_acc histogram %s' % (sys.argv[2], D, W, [round(h / tot, 3) for h in hist]))
print('  U(W) conditional (all rows real) %.2f ; mean U with garbage rows after the first rejection %.2f ; extra %.2f experts/layer = %.2f ms per round' % (cond, mean_unc, mean_unc - cond, (mean_unc - cond) * per_expert_ms))
