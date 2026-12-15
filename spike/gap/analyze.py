#!/usr/bin/env python3
"""Summarise gap jsonl results as markdown tables.  usage: analyze.py chain|submits|real|sched|clocks file(s)"""
import json, sys, statistics as st

def load(fn):
    out = []
    for l in open(fn):
        l = l.strip()
        if l.startswith('{'):
            try: out.append(json.loads(l))
            except Exception: pass
    return out

def chain(files):
    rows = {}
    for fn in files:
        for r in load(fn):
            if r.get('mode') == 'chain':
                rows.setdefault(r['name'], {})[r['N']] = r
    print('| variant | N=1 gpu | N=100 gpu | N=1000 gpu | N=3000 gpu | us/disp (slope 1000->3000) gpu | slope host | us/disp N=1000 mean | correct | gpu spread N=1000 (p25..p75, min..max) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for name, d in rows.items():
        def g(n, k='gpu_us'): return d[n][k]['med'] if n in d else float('nan')
        sl = (g(3000) - g(1000)) / 2000
        slh = (g(3000, 'host_total_us') - g(1000, 'host_total_us')) / 2000
        ok = '/'.join('%d/%d' % (d[n]['ok_reps'], d[n]['reps']) for n in (100, 1000, 3000) if n in d)
        r = d.get(1000)
        sp = '%.0f..%.0f, %.0f..%.0f' % (r['gpu_us']['p25'], r['gpu_us']['p75'], r['gpu_us']['min'], r['gpu_us']['max']) if r else ''
        print('| %s | %.2f | %.1f | %.1f | %.1f | **%.3f** | %.3f | %.3f | %s | %s |' % (name, g(1), g(100), g(1000), g(3000), sl, slh, g(1000) / 1000, ok, sp))
    print()
    print('host (submit -> fence) median us:')
    print('| variant | N=1 | N=100 | N=1000 | N=3000 | submit() call N=1 | submit() call N=3000 |')
    print('|---|---|---|---|---|---|---|')
    for name, d in rows.items():
        print('| %s | %s | %s | %s | %s | %.1f | %.1f |' % (name, *['%.1f' % d[n]['host_total_us']['med'] if n in d else '-' for n in (1, 100, 1000, 3000)],
              d[1]['submit_call_us']['med'] if 1 in d else float('nan'), d[3000]['submit_call_us']['med'] if 3000 in d else float('nan')))

def submits(files):
    print('| N | K submits | fence each | host total med us | per submit us | submit() calls us (sum) | gpu window us | correct |')
    print('|---|---|---|---|---|---|---|---|')
    for fn in files:
        for r in load(fn):
            if r.get('mode') == 'submits':
                gpu = r['gpu_us']['med'] if r['gpu_us']['med'] >= 0 else float('nan')
                print('| %d | %d | %d | %.1f (min %.1f, max %.1f) | %.2f | %.1f | %.1f | %d/%d |' % (r['N'], r['K'], r['fence_each'], r['host_total_us']['med'], r['host_total_us']['min'],
                      r['host_total_us']['max'], r['host_total_us']['med'] / r['K'], r['submit_call_us']['med'], gpu, r['ok_reps'], r['reps']))

def real(files):
    for fn in files:
        for r in load(fn):
            if r.get('mode') in ('real', 'real_ref') and 'gpu_us' in r:
                extra = ''
                if 'gpu_per_dispatch_us' in r: extra = ' per-dispatch %.3f us (p25 %.3f p75 %.3f)' % (r['gpu_per_dispatch_us']['med'], r['gpu_per_dispatch_us']['p25'], r['gpu_per_dispatch_us']['p75'])
                print('%-8s %-36s dispatches=%-5d gpu_med=%9.1f us host_med=%9.1f us%s %s' % (r['mode'], r['name'], r.get('dispatches', r['N']), r['gpu_us']['med'], r['host_total_us']['med'], extra,
                      ('ident=%s cpu_err=%s' % (r.get('identical_across_reps'), r.get('cpu_maxabs_err')) if 'identical_across_reps' in r else '')))

def sched(files):
    print('| W | K steps | gpu med us | per step us | spread p25..p75 | all correct | bad max | spin timeouts | max spin iters | control(no wait) |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for fn in files:
        for r in load(fn):
            if r.get('mode') == 'sched':
                K = r['N']; W = r['K']
                print('| %d | %d | %.1f | %.3f | %.1f..%.1f | %s | %d | %d | %d | %s |' % (W, K, r['gpu_us']['med'], r['gpu_us']['med'] / K, r['gpu_us']['p25'], r['gpu_us']['p75'], r.get('all_correct'), r['bad_max'], r['fail_max'], r['spin_iters_max'], 'yes' if r.get('nowait_control') else ''))

def clocks(prefix):
    import csv, bisect
    S = list(csv.DictReader(open(prefix + '.samples.csv')))
    L = list(csv.DictReader(open(prefix + '.loop.csv')))
    ev = [r for r in load(prefix + '.jsonl') if r.get('mode') == 'clocks']
    t_lstart = next((e['t_ms'] for e in ev if e.get('event') == 'loop_start'), float(L[0]['t_ms']))
    t_end = float(L[-1]['t_ms'])
    print('events:', [(e.get('event'), e.get('t_ms')) for e in ev if 'event' in e])
    print('| window (s rel. loop start) | mclk MHz (min/med/max) | sclk MHz (min/med/max) | busy % med | power W med | temp2 C max | chains | gpu us/chain med | host us/chain med |')
    print('|---|---|---|---|---|---|---|---|---|')
    t = -8000.0
    while t < (t_end - t_lstart) + 500:
        w = [s for s in S if t <= float(s['t_ms']) - t_lstart < t + 1000]
        l = [x for x in L if t <= float(x['t_ms']) - t_lstart < t + 1000]
        def f(k, fn=st.median):
            v = [float(s[k]) for s in w if s[k] not in ('', '-1')]
            return v
        if w:
            mc, sc = f('mclk_mhz'), f('sclk_mhz')
            print('| %+.0f..%+.0f | %.0f/%.0f/%.0f | %.0f/%.0f/%.0f | %.0f | %.0f | %.0f | %d | %s | %s |' % (t / 1000, (t + 1000) / 1000, min(mc), st.median(mc), max(mc), min(sc), st.median(sc), max(sc),
                  st.median(f('busy_pct')), st.median(f('power_uw')) / 1e6, max(f('temp2_mc')) / 1000, len(l),
                  '%.0f' % st.median([float(x['gpu_us']) for x in l]) if l else '-', '%.0f' % st.median([float(x['host_total_us']) for x in l]) if l else '-'))
        t += 1000

if __name__ == '__main__':
    m = sys.argv[1]
    {'chain': chain, 'submits': submits, 'real': real, 'sched': sched}.get(m, lambda f: clocks(f[0]))(sys.argv[2:])
