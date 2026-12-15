import json,random,os,sys,math
d='cases3'
os.makedirs(d,exist_ok=True)
def w(name,body):
    json.dump(body,open(f'{d}/{name}.json','w'),ensure_ascii=bool(random.random()<0.0))
rnd=random.Random(12345)
random.seed(1)
WORDS="the quick brown fox jumps over lazy dog Hello world function return value index error file path model token user assistant system tool data result".split()
UNI=["é","ñ","ü","日本語","中文","한국어","Привет","مرحبا","שלום","😀","🧑🏿‍🚀","\u200b","\u00a0","ℵ","½","²","٣","\u0301","❤️","\ufeff","\u2028"]
SPECIAL=["<|im_start|>","<|im_end|>","<|endoftext|>","<think>","</think>","<tool_call>","</tool_call>","<tool_response>","<|fim_pad|>","<|vision_start|>","<|image_pad|>","<function=x>","</function>","<parameter=a>","</parameter>","<|im_start|>assistant\n"]
WS=[" ","  ","\n","\n\n","\t","\r\n"," \n","\n "]
def text(n=None):
    n=n if n is not None else rnd.choice([0,1,1,2,3,5,8,15,40])
    out=[]
    for _ in range(n):
        k=rnd.random()
        if k<0.55: out.append(rnd.choice(WORDS))
        elif k<0.67: out.append(rnd.choice(UNI))
        elif k<0.75: out.append(rnd.choice(SPECIAL))
        elif k<0.85: out.append(rnd.choice(WS))
        elif k<0.92: out.append(str(rnd.randint(0,10**rnd.randint(1,12))))
        else: out.append(rnd.choice(['"',"'","\\","{","}","[","]","`","$","%","<",">","&","/","#","*"]))
        if rnd.random()<0.7: out.append(" ")
    s="".join(out)
    if rnd.random()<0.15: s=rnd.choice(WS)+s
    if rnd.random()<0.15: s=s+rnd.choice(WS)
    return s
def num():
    k=rnd.random()
    if k<0.3: return rnd.randint(-1000,1000)
    if k<0.4: return rnd.randint(-2**63,2**63-1)
    if k<0.43: return rnd.randint(2**63,2**64-1)
    if k<0.45: return rnd.randint(2**64,2**70)
    if k<0.6: return round(rnd.uniform(-1000,1000),rnd.randint(0,6))
    if k<0.75: return rnd.choice([0.1,0.2,0.30000000000000004,1.0,100.0,1e10,1.5e-7,1e22,1e16,1e15,123456789.123456789,5e-324,1.7976931348623157e308,2.5e-5,0.0001,0.00001,-0.0,3.14159,2.718281828459045,1e100,4.35,0.5])
    return rnd.uniform(-1,1)*10**rnd.randint(-30,30)
def jval(depth=0):
    k=rnd.random()
    if depth>=3 or k<0.5:
        t=rnd.random()
        if t<0.35: return text(rnd.randint(0,6))
        if t<0.7: return num()
        if t<0.85: return rnd.choice([True,False])
        return None
    if k<0.75:
        return [jval(depth+1) for _ in range(rnd.randint(0,4))]
    return {rnd.choice(WORDS+UNI)+str(rnd.randint(0,3)):jval(depth+1) for _ in range(rnd.randint(0,4))}
def schema(depth=0):
    t=rnd.choice(["string","integer","number","boolean","array","object","string","string"])
    if depth>=2 and t in("array","object"): t="string"
    s={"type":t}
    if rnd.random()<0.6: s["description"]=text(rnd.randint(1,10))
    if t=="string" and rnd.random()<0.3: s["enum"]=[text(1) for _ in range(rnd.randint(1,3))]
    if t in("integer","number") and rnd.random()<0.5: s["minimum"]=num(); s["maximum"]=num()
    if t=="array": s["items"]=schema(depth+1)
    if t=="object":
        s["properties"]={rnd.choice(WORDS)+str(i):schema(depth+1) for i in range(rnd.randint(0,3))}
        if s["properties"] and rnd.random()<0.5: s["required"]=list(s["properties"])[:rnd.randint(1,len(s["properties"]))]
        if rnd.random()<0.3: s["additionalProperties"]=rnd.choice([True,False])
    if rnd.random()<0.15: s["default"]=jval(2)
    return s
def tool(i):
    f={"name":rnd.choice(WORDS)+"_"+str(i)}
    if rnd.random()<0.8: f["description"]=text(rnd.randint(1,15))
    if rnd.random()<0.85:
        p={"type":"object","properties":{rnd.choice(WORDS)+str(j):schema(1) for j in range(rnd.randint(0,4))}}
        if p["properties"] and rnd.random()<0.6: p["required"]=list(p["properties"])[:1]
        f["parameters"]=p
    if rnd.random()<0.1: f["strict"]=True
    return {"type":"function","function":f}
def conversation(i):
    msgs=[]
    ntools=rnd.choice([0,0,0,1,1,2,3])
    tools=[tool(k) for k in range(ntools)] if ntools else None
    if rnd.random()<0.35: msgs.append({"role":rnd.choice(["system","system","developer"]),"content":text(rnd.randint(1,25))})
    nturn=rnd.choice([1,1,2,2,3,4,6])
    cid=0
    for t in range(nturn):
        msgs.append({"role":"user","content":text(rnd.randint(0,30)) if rnd.random()<0.9 else [{"type":"text","text":text(3)},{"type":"text","text":text(3)}]})
        if t==nturn-1 and rnd.random()<0.6: break
        a={"role":"assistant"}
        r=rnd.random()
        if r<0.7: a["content"]=text(rnd.randint(0,20))
        elif r<0.85: a["content"]=None
        if "content" not in a: a["content"]=""
        if rnd.random()<0.4: a["reasoning_content"]=text(rnd.randint(0,20))
        calls=[]
        if rnd.random()<0.45:
            for _ in range(rnd.randint(1,3)):
                cid+=1
                args={rnd.choice(WORDS+UNI)+str(k):jval(1) for k in range(rnd.randint(0,4))}
                if rnd.random()<0.5: args={k:(v if not isinstance(v,(int,float)) or isinstance(v,bool) else text(2)) for k,v in args.items()}
                c={"type":"function","function":{"name":rnd.choice(WORDS)+"_"+str(rnd.randint(0,3)),"arguments":json.dumps(args,ensure_ascii=rnd.random()<0.3) if rnd.random()<0.7 else args}}
                if rnd.random()<0.9: c["id"]="call_%d"%cid
                calls.append(c)
            a["tool_calls"]=calls
        msgs.append(a)
        if calls:
            res=[]
            for c in calls:
                m={"role":"tool","content":text(rnd.randint(0,12))}
                if "id" in c and rnd.random()<0.9: m["tool_call_id"]=c["id"]
                if rnd.random()<0.1: m["tool_call_id"]="zz%d"%rnd.randint(0,9)
                res.append(m)
            if rnd.random()<0.5: rnd.shuffle(res)
            msgs+=res
            if rnd.random()<0.25: msgs.append({"role":"assistant","content":text(3)})
    # ending
    if msgs[-1]["role"]=="assistant" and msgs[-1].get("tool_calls"): msgs.append({"role":"tool","content":"r"})
    if msgs[-1]["role"]=="assistant":
        pass # prefill
    body={"messages":msgs}
    if tools: body["tools"]=tools; 
    e=rnd.choice([None,None,"off","none","low","high","xhigh"])
    if e: body["reasoning_effort"]=e
    if rnd.random()<0.05: body["chat_template_kwargs"]={"enable_thinking":False}
    if tools and rnd.random()<0.2: body["tool_choice"]=rnd.choice(["auto","none","required"])
    return body
N=int(sys.argv[1]) if len(sys.argv)>1 else 400
for i in range(N):
    w('fuzz%04d'%i,conversation(i))
