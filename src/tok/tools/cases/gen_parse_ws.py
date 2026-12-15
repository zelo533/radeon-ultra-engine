import json
import os
d='parse2'
os.makedirs(d, exist_ok=True)
tools=[{"type":"function","function":{"name":"noargs"}}]
def W(name,output,effort=None,tl=True):
    req={"messages":[{"role":"user","content":"hi"}]}
    if tl: req["tools"]=tools
    if effort: req["reasoning_effort"]=effort
    json.dump({"request":req,"output":output,"steps":True},open(f'{d}/{name}.json','w'),ensure_ascii=False)
i=0
for r in ["x","x ","x  ","x\n","x \n","x\n\n","x\t","x\n \n","\nx","\n\nx"," \nx","  x","\n x \n"]:
    for c in ["y","\ny","\n\ny"," y","  y"," \ny","y\n","y  ","y \n\n"]:
        W('rc%03d'%i,r+'</think>'+c,tl=False); i+=1
call='<tool_call>\n<function=noargs>\n</function>\n</tool_call>'
for c in ["a","a ","a\n","a  \n\n"," a ","\n\na\n\n"]:
    W('ct%03d'%i,'</think>'+c+call); i+=1
for c in ["a","a ","a\n","\n\na  \n"]:
    W('off%03d'%i,c,effort='off',tl=False); i+=1
for c in ["x","x ","x\n","\nx\n"]:
    W('ronly%03d'%i,c,tl=False); i+=1
# two calls separated
W('twocalls','</think>'+call+'\n\n'+call)
W('twocalls_text','</think>'+call+'\ntext\n'+call)
W('call_then_think','</think>'+call+'</think>x')
