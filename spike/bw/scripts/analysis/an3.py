import re,collections,sys
from an import best_lines, mv_lines
files={"q8 l1 (GGUF 34 B blocks, dword-pair loads)":"q8l1.log","q8 l0 (GGUF 34 B blocks, 16-bit loads)":"q8l0.log","q8 l2 (repacked: 32 B quants + scale array)":"q8l2.log","fp16":"f16.log","4-bit (q4)":"q4.log"}
order=["260x8192","8192x256","12288x2048","4096x2048","512x2048","2048x512","248320x2048"]
def pick(fn,kind=None):
    by={}
    for b in best_lines(fn):
        if kind and b[1]!=kind: continue
        t=b[0].split("/")[0]
        if t not in by or b[3]<by[t][3]: by[t]=b
    return by
def mb(t,kind):
    r,k=map(int,t.split("x"))
    return {"q8":r*k/32*34,"f16":r*k*2,"q4":r*k/32*18,"q4n":r*k/32*18}[kind]/1e6
for name,fn in files.items():
    kind="f16" if fn=="f16.log" else ("q4" if fn=="q4.log" else "q8")
    by=pick(fn,kind)
    print(f"\n### {name}\n| shape (rows x K) | MB read/call | best geometry (wg, lanes/row, rows/lane-group, wave, reduce) | us/call median [min..max] | GB/s median [min..max] | % of 800 | % of 791 |\n|---|---|---|---|---|---|---|")
    for t in order:
        if t not in by: continue
        b=by[t]; g=re.findall(r"(\w+)=(\d+)",b[2]); gd=dict(g)
        red={"0":"xor-shuffle","1":"shared mem","2":"subgroupAdd"}[gd["red"]]
        print(f"| {t} | {mb(t,kind):.2f} | wg{gd['wg']}, {gd['lpr']} lanes/row, rpt{gd['rpt']}, wave{gd['sg']}, {red} | {b[3]:.2f} [{b[4]:.2f}..{b[5]:.2f}] | {b[6]:.0f} [{b[8]:.0f}..{b[7]:.0f}] | {b[6]/8:.1f}% | {b[6]/7.91:.1f}% |")
