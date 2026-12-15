#!/usr/bin/env python3
"""Acceptance of the MTP chain drafter from rue-mtp-trace output (task 2 of the policy assignment).

usage: mtp_summary.py NAME GEN.json TRACE.jsonl [--json OUT] [--limit N]
Walks the greedy sequence like a decoder would: from the anchor a, the chain proposes d1..dD, the verifier keeps the longest prefix
equal to the true tokens, the next anchor is a + n_acc + 1. Reports, per chain (F = full head, S = shortlist head) and per variant:
  drafts accepted (% of drafted tokens, the definition of the AMD-Engine figure), tokens per round, mean proposals per round,
  mean chain steps run (draft cost), conditional acceptance per depth along the walk.
Variants: fixed depth 1..4, with and without the top-2 margin gate (continue past step j only if margin_j >= gate_j, gates 0.5 / 1 / 2).
Also: per-anchor (not along the walk) acceptance by depth, and how often the shortlist head changes a proposal."""
import json, sys

GATES = (0.5, 1.0, 2.0)

def load(gen, trace):
    g = json.load(open(gen))
    S = g['prompt_ids'] + g['generated_ids']
    P = len(g['prompt_ids'])
    tr = {}
    for l in open(trace):
        j = json.loads(l); tr[j['a']] = j
    return S, P, tr

def proposals(chain, depth, gated):
    t = chain['t'][:depth]; m = chain['m'][:depth]
    if gated:
        for j in range(len(t)):
            g = GATES[j] if j < len(GATES) else GATES[-1]
            if m[j] < g:
                return t[:j + 1]            # the token of step j is proposed, the chain does not continue
    return t

def walk(S, tr, key, depth, gated, start, end):
    a = start
    rounds = emitted = drafted = accepted = steps = 0
    cond_seen = [0] * 8; cond_hit = [0] * 8
    while a <= end and a in tr:
        p = proposals(tr[a][key], depth, gated)
        truth = S[a + 1:a + 1 + len(p)]
        n = 0
        while n < len(p) and n < len(truth) and p[n] == truth[n]: n += 1
        # conditional statistics: position j seen if all earlier hit
        for j in range(min(len(p), n + 1)):
            if j < len(truth):
                cond_seen[j] += 1
                if j < n: cond_hit[j] += 1
        rounds += 1; emitted += n + 1; drafted += len(p); accepted += n
        steps += len(p) if not gated else len(p)
        a += n + 1
    return dict(rounds=rounds, tokens_per_round=emitted / rounds, accepted_pct=100.0 * accepted / max(drafted, 1),
                mean_proposals=drafted / rounds, mean_steps=steps / rounds,
                cond=[cond_hit[j] / cond_seen[j] if cond_seen[j] else None for j in range(depth)], emitted=emitted)

def anchor_stats(S, tr, key, start, end):
    D = len(next(iter(tr.values()))[key]['t'])
    seen = [0] * D; hit = [0] * D; pref = [0] * D
    for a in range(start, end + 1):
        if a not in tr: continue
        t = tr[a][key]['t']; truth = S[a + 1:a + 1 + D]
        ok = True
        for j in range(min(D, len(truth))):
            same = t[j] == truth[j]
            seen[j] += 1; hit[j] += same
            ok = ok and same
            pref[j] += ok
    n1 = seen[0]
    return dict(match_pct=[100.0 * hit[j] / seen[j] for j in range(D)], prefix_pct=[100.0 * pref[j] / seen[j] for j in range(D)])

def main():
    name, gen, trace = sys.argv[1:4]
    S, P, tr = load(gen, trace)
    start = P - 1
    end = max(tr)
    if '--limit' in sys.argv:
        end = min(end, P - 1 + int(sys.argv[sys.argv.index('--limit') + 1]) - 1)
        S = S[:P + int(sys.argv[sys.argv.index('--limit') + 1])]
    out = {'name': name, 'anchors': len(tr), 'start': start, 'end': end}
    print('### MTP chain on %s: %d anchors (%d .. %d), prompt %d tokens, greedy continuation %d tokens\n' % (name, len(tr), start, end, P, len(S) - P))
    for key, label in (('F', 'full head'), ('S', 'shortlist head (40,960 static + 8,192 ring)')):
        if key not in next(iter(tr.values())): continue
        print('**%s**\n' % label)
        print('| depth | gate | rounds | tokens / round | drafts accepted % | mean proposals | cond. acceptance by depth 1/2/3/4 |')
        print('|---:|---|---:|---:|---:|---:|---|')
        res = {}
        for gated in (False, True):
            for depth in (1, 2, 3, 4):
                if depth == 1 and gated: continue
                r = walk(S, tr, key, depth, gated, start, end)
                res['%s_d%d_gate%d' % (key, depth, gated)] = r
                print('| %d | %s | %d | %.3f | %.1f | %.2f | %s |' % (depth, 'on' if gated else 'off', r['rounds'], r['tokens_per_round'], r['accepted_pct'], r['mean_proposals'],
                      ' / '.join('-' if c is None else '%.2f' % c for c in r['cond'])))
        an = anchor_stats(S, tr, key, start, end)
        res['anchor'] = an
        print('\nper anchor (all anchors, not along the walk): proposal d matches truth %s %%; prefix 1..d all match %s %%\n' % (
            ' / '.join('%.1f' % x for x in an['match_pct']), ' / '.join('%.1f' % x for x in an['prefix_pct'])))
        out[key] = res
    if 'S' in next(iter(tr.values())):
        d1 = d2 = d3 = d4 = n = 0
        for a in tr:
            f = tr[a]['F']['t']; s = tr[a]['S']['t']
            n += 1; d1 += f[0] != s[0]
            d2 += f[1] != s[1] if len(f) > 1 else 0
            d3 += f[2] != s[2] if len(f) > 2 else 0
            d4 += f[3] != s[3] if len(f) > 3 else 0
        out['shortlist_changed_pct'] = [100.0 * x / n for x in (d1, d2, d3, d4)]
        print('shortlist head changes the proposal at depth 1/2/3/4 in %.2f / %.2f / %.2f / %.2f %% of anchors (depth >= 2 includes the effect of the earlier change)\n' % tuple(out['shortlist_changed_pct']))
        wrong = 0; total = 0
        for a in tr:
            f = tr[a]['F']['t'][0]
            if a + 1 < len(S):
                total += 1
                wrong += (tr[a]['F']['t'][0] == S[a + 1]) and (tr[a]['S']['t'][0] != S[a + 1])
        print('depth 1: proposals that the full head gets right and the shortlist head gets wrong: %.2f %% of anchors\n' % (100.0 * wrong / max(total, 1)))
    if '--json' in sys.argv:
        json.dump(out, open(sys.argv[sys.argv.index('--json') + 1], 'w'))

main()
