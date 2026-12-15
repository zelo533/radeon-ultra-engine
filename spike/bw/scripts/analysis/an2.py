import re,sys,collections
from an import mv_lines, best_lines
def table(fn):
    rows=mv_lines(fn)
    by=collections.defaultdict(list)
    for tag,kind,d in rows:
        by[(tag,kind)].append(d)
    for (tag,kind),L in by.items():
        L=[d for d in L if d['ok']=='1']
        def best(f):
            c=[d for d in L if f(d)]
            return min(c,key=lambda d:float(d['us'])) if c else None
        def s(d): return "--" if d is None else f"{float(d['us']):.2f}us({d['GBps']}GB/s wg{d['wg']} lpr{d['lpr']} rpt{d['rpt']} red{d['red']} sg{d['sg']})"
        print(f"{kind} {tag}: n={len(L)}")
        print("   best sg32:", s(best(lambda d:d['sg']=='32')), "\n   best sg64:", s(best(lambda d:d['sg']=='64')))
        for r in ('0','1','2'): print(f"   best red={r}:", s(best(lambda d:d['red']==r)))
        for r in ('1','2','4'): print(f"   best rpt={r}:", s(best(lambda d:d['rpt']==r)))
        print("   best per lpr:", "  ".join(f"{l}:{float(best(lambda d,l=l:d['lpr']==str(l))['us']):.1f}" for l in (1,2,4,8,16,32,64,128,256) if best(lambda d,l=l:d['lpr']==str(l))))
        print("   best per wg:", "  ".join(f"{w}:{float(best(lambda d,w=w:d['wg']==str(w))['us']):.1f}" for w in (32,64,128,256,512,1024) if best(lambda d,w=w:d['wg']==str(w))))
        allus=sorted(float(d['us']) for d in L); print(f"   spread of all valid candidates: best {allus[0]:.2f}  median {allus[len(allus)//2]:.2f}  worst {allus[-1]:.2f} us")
for fn in sys.argv[1:]: print("##",fn); table(fn)
