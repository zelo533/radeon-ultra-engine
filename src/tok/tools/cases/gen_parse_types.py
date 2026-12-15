import json
import os
d='parse4'
os.makedirs(d, exist_ok=True)
S={"string":{"type":"string"},"anyOfSI":{"anyOf":[{"type":"string"},{"type":"integer"}]},"typeSI":{"type":["string","integer"]},
"enumS":{"enum":["a","b"]},"enumSI":{"enum":["a",1]},"enumI":{"enum":[1,2]},"const":{"const":"x"},"any":{},"oneOfSI":{"oneOf":[{"type":"string"},{"type":"integer"}]},
"integer":{"type":"integer"},"number":{"type":"number"},"boolean":{"type":"boolean"},"array":{"type":"array","items":{"type":"string"}},"object":{"type":"object"},"null":{"type":"null"},
"anyOfSN":{"anyOf":[{"type":"string"},{"type":"null"}]},"allOf":{"allOf":[{"type":"string"},{}]},"ref":{"$ref":"#/$defs/s"},"refI":{"$ref":"#/$defs/i"},"nullable":{"type":"string","nullable":True},"stringEnumType":{"type":"string","enum":["5","6"]},"anyOfIN":{"anyOf":[{"type":"integer"},{"type":"number"}]}}
V=["5","text","\"quoted\"","true","null","[1,2]","{\"a\":1}","","5.0"," 5 ","True","None","'single'","x y"]
i=0
for sn,sc in S.items():
    for v in V:
        tools=[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"p":sc},"required":["p"],"$defs":{"s":{"type":"string"},"i":{"type":"integer"}}}}}]
        out="</think><tool_call>\n<function=f>\n<parameter=p>\n%s\n</parameter>\n</function>\n</tool_call>"%v
        json.dump({"request":{"messages":[{"role":"user","content":"hi"}],"tools":tools},"output":out,"steps":False},open(f'{d}/{sn}_{i:03d}.json','w'),ensure_ascii=False)
        i+=1
