import re,sys,collections
raw="raw/"
def best_lines(fn):
    out=[]
    for l in open(raw+fn):
        if l.startswith("BEST|"):
            p=l.strip().split("|")
            tag=p[1];kind=p[2]; geom=p[4]; reps=p[5]
            us=re.search(r"us=([\d.]+) \[([\d.]+)\.\.([\d.]+)\]",p[6]); gb=re.search(r"GBps=([\d.]+) \[([\d.]+)\.\.([\d.]+)\]",p[7])
            out.append((tag,kind,geom,float(us.group(1)),float(us.group(2)),float(us.group(3)),float(gb.group(1)),float(gb.group(3)),float(gb.group(2))))
    return out
def mv_lines(fn):
    out=[]
    for l in open(raw+fn):
        if l.startswith("MV|"):
            p=l.strip().split("|")
            d=dict(x.split("=") for x in p[3:] if "=" in x)
            out.append((p[1],p[2],d))
    return out
if __name__=="__main__":
    for fn in sys.argv[1:]:
        bl=best_lines(fn); by=collections.OrderedDict()
        for b in bl:
            k=b[0]
            if k not in by or b[3]<by[k][3]: by[k]=b
        print("##",fn)
        for k,b in by.items():
            print(f"{k:28s} {b[2]:42s} {b[3]:8.2f} us [{b[4]:.2f}..{b[5]:.2f}]  {b[6]:6.1f} GB/s [{b[7]:.0f}..{b[8]:.0f}]  {b[6]/8:5.1f}% of 800")
