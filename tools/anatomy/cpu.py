import sys
from rounds import load, mean, med
def seg(rows, skip=3):
    out = []
    for r in rows[skip:]:
        if r["cpu_end"] <= 0 or r["cpu_prop1"] <= 0 or r["cpu_rec0"] <= 0 or r["cpu_vend"] <= 0: continue
        w = dict(A=r["prop1"], B=r["ver_record"] - r["prop1"] if False else None)
        # wall times (us from round start): prop1, ver0, ver_write, ver_record, ver_end, com1, t_end ; cpu from round start: cpu_prop1, cpu_rec0, cpu_rec1, cpu_vend, cpu_com1, cpu_end
        W = [r["prop1"], r["ver0"], r["ver_record"], r["ver_end"], r["com1"], r["t_end"]]
        C = [r["cpu_prop1"], r["cpu_rec0"], r["cpu_rec1"], r["cpu_vend"], r["cpu_com1"], r["cpu_end"]]
        names = ["forecast call (submit+spin to done)", "cut + write rows (to re-record)", "re-record", "submit + spin verify + parse", "commit (note, inject submit+spin)", "deliver (+ callback)"]
        # segment boundaries: 0 -> prop1 ; prop1 -> rec0 (wall: ver0 + write ... use cpu_rec0 as the wall point? wall at rec0 = ver_write) ; rec0->rec1 ; rec1 -> vend ; vend -> com1 ; com1 -> end
        Wb = [0, W[0], r["ver_write"], W[2], W[3], W[4], W[5]]
        Cb = [0, C[0], C[1], C[2], C[3], C[4], C[5]]
        out.append(([Wb[i + 1] - Wb[i] for i in range(6)], [Cb[i + 1] - Cb[i] for i in range(6)], r["t_end"], r["cpu_end"]))
    return out
names = ["forecast call", "cut + write rows", "re-record", "verify submit..parse", "commit (inject)", "deliver+callback"]
for fn in sys.argv[1:]:
    meta, rows = load(fn)
    print(fn, meta[:100])
    S = seg(rows)
    n = len(S)
    for i, nm in enumerate(names):
        w = [s[0][i] for s in S]; c = [s[1][i] for s in S]
        print(f"  {nm:22s} wall mean {mean(w):7.1f} med {med(w):7.1f} | thread CPU mean {mean(c):7.1f} med {med(c):7.1f} | stolen mean {mean(w)-mean(c):6.1f}")
    tw = mean([s[2] for s in S]); tc = mean([s[3] for s in S])
    print(f"  round: wall {tw:.1f} us, thread CPU {tc:.1f} us (the thread spins while it waits, so CPU = wall unless it was descheduled), stolen {tw-tc:.1f} us = {100*(tw-tc)/tw:.1f}% of the round")
