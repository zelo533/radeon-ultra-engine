import json,random
rnd=random.Random(777)
import os
d='parse3'
os.makedirs(d, exist_ok=True)
exec(open('gen3.py').read().split("def conversation")[0].split("rnd=random.Random(12345)")[1].replace("random.seed(1)",""),globals()) if False else None
WORDS="the quick brown fox jumps over lazy dog Hello world function return value index error file path model token".split()
UNI=["é","ñ","日本語","中文","Привет","😀","🧑🏿‍🚀","\u00a0","½","❤️"]
def text(n):
    out=[]
    for _ in range(n):
        k=rnd.random()
        if k<0.6: out.append(rnd.choice(WORDS))
        elif k<0.7: out.append(rnd.choice(UNI))
        elif k<0.8: out.append(rnd.choice(["\n","\n\n"," ","  ","\t"]))
        elif k<0.9: out.append(rnd.choice(['"',"'","\\","{","}","[","]","<",">","&","</","<think","tool_call>","</function>","/"]))
        else: out.append(str(rnd.randint(0,999)))
        out.append(" " if rnd.random()<0.7 else "")
    return "".join(out)
tools=[
 {"type":"function","function":{"name":"search","description":"s","parameters":{"type":"object","properties":{"query":{"type":"string"},"limit":{"type":"integer"},"exact":{"type":"boolean"},"score":{"type":"number"},"filters":{"type":"object","properties":{"a":{"type":"string"}}},"tags":{"type":"array","items":{"type":"string"}},"mode":{"type":"string","enum":["a","b"]},"misc":{},"either":{"anyOf":[{"type":"string"},{"type":"integer"}]}},"required":["query"]}}},
 {"type":"function","function":{"name":"ping","parameters":{"type":"object","properties":{}}}},
 {"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}},
]
def jv(depth=0):
    k=rnd.random()
    if depth>=2 or k<0.5: return rnd.choice([rnd.randint(-5,500),round(rnd.uniform(-9,9),3),True,False,None,text(2).strip() or "x"])
    if k<0.75: return [jv(depth+1) for _ in range(rnd.randint(0,3))]
    return {rnd.choice(WORDS):jv(depth+1) for _ in range(rnd.randint(0,3))}
def call():
    t=rnd.choice(["search","search","ping","write"])
    p=[]
    if t=="search":
        vals={"query":text(rnd.randint(1,8)).strip() or "q"}
        if rnd.random()<0.5: vals["limit"]=rnd.randint(-100,10**6)
        if rnd.random()<0.4: vals["exact"]=rnd.choice([True,False])
        if rnd.random()<0.4: vals["score"]=round(rnd.uniform(-5,5),rnd.randint(0,4))
        if rnd.random()<0.4: vals["filters"]={"a":text(2).strip() or "z"}
        if rnd.random()<0.4: vals["tags"]=[text(1).strip() or "t" for _ in range(rnd.randint(0,3))]
        if rnd.random()<0.3: vals["mode"]=rnd.choice(["a","b"])
        if rnd.random()<0.3: vals["misc"]=jv()
        if rnd.random()<0.3: vals["either"]=rnd.choice(["12","text",5])
        items=list(vals.items()); rest=items[1:]; rnd.shuffle(rest); items=items[:1]+rest
    elif t=="write":
        items=[("path","/tmp/"+rnd.choice(WORDS)),("content",text(rnd.randint(0,30)))]
    else: items=[]
    s="<tool_call>\n<function=%s>\n"%t
    for k,v in items:
        if isinstance(v,str): vs=v
        else: vs=json.dumps(v,ensure_ascii=False) if rnd.random()<0.7 else json.dumps(v,ensure_ascii=False,separators=(',',':'))
        s+="<parameter=%s>\n%s\n</parameter>\n"%(k,vs)
    s+="</function>\n</tool_call>"
    return s
for i in range(300):
    effort=rnd.choice([None,None,"off","low","xhigh"])
    out=""
    if effort!="off":
        out+=rnd.choice(["","\n"," "])+text(rnd.randint(0,25)).strip()+rnd.choice(["\n","\n\n"," ",""])+"</think>"+rnd.choice(["","\n","\n\n"," "])
    else:
        out+=rnd.choice(["","\n"])
    if rnd.random()<0.8: out+=text(rnd.randint(0,25)).strip()
    ncalls=rnd.choice([0,0,1,1,2,3])
    if ncalls: out+=rnd.choice(["","\n","\n\n"])
    for c in range(ncalls):
        out+=call()
        if c<ncalls-1: out+=rnd.choice(["\n","\n\n",""])
    req={"messages":[{"role":"user","content":"hi"}]}
    if rnd.random()<0.9: req["tools"]=tools
    if effort: req["reasoning_effort"]=effort
    json.dump({"request":req,"output":out,"steps":False},open(f'{d}/p{i:04d}.json','w'),ensure_ascii=False)
