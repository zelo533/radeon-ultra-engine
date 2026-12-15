import re,collections
rows=collections.OrderedDict()
for l in open("raw/small.log"):
    if l.startswith("SMALL|"):
        p=l.strip().split("|")
        tag,kind,geom,temp,scn,us,per,gb=p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8]
        key=(tag,kind,geom)
        rows.setdefault(key,[]).append((temp.split("(")[0],scn,us.replace("us/group=",""),per.replace("us/matrix=",""),gb.replace("GBps=","")))
for key,L in rows.items():
    tag,kind,geom=key
    print(f"\n#### {kind} {tag}  geometry {geom}")
    print("| scenario | cold: us/group [min..max] | cold: us/matrix | cold GB/s | hot: us/group | hot: us/matrix | hot GB/s |\n|---|---|---|---|---|---|---|")
    cold={s:(u,pm,g) for t,s,u,pm,g in L if t=="cold"}; hot={s:(u,pm,g) for t,s,u,pm,g in L if t=="hot"}
    for s in cold:
        c=cold[s]; h=hot.get(s,("-","-","-"))
        print(f"| {s} | {c[0]} | {c[1]} | {c[2]} | {h[0].split(' ')[0]} | {h[1]} | {h[2]} |")
