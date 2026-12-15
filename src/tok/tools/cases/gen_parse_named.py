import json,os
import os
d='parse1'
os.makedirs(d, exist_ok=True)
tools=[
 {"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"verbose":{"type":"boolean"},"opts":{"type":"object","properties":{"a":{"type":"string"}}},"tags":{"type":"array","items":{"type":"string"}},"ratio":{"type":"number"},"any":{}},"required":["city"]}}},
 {"type":"function","function":{"name":"noargs"}},
]
def W(name,output,effort=None,tl=True,cuts=True):
    req={"messages":[{"role":"user","content":"hi"}]}
    if tl: req["tools"]=tools
    if effort: req["reasoning_effort"]=effort
    c=0
    json.dump({"request":req,"output":output,"steps":True},open(f'{d}/{name}.json','w'),ensure_ascii=False)
W('plain','Hello there.',tl=False)
W('plain_nl','\nHello there.\n',tl=False)
W('reason_basic','\nI should say hi.\n</think>\n\nHello there!',tl=False)
W('reason_nonl','thinking</think>answer',tl=False)
W('reason_only','still thinking',tl=False)
W('reason_only_closed','thinking\n</think>',tl=False)
W('reason_ws','  \n  </think>  answer  \n\n',tl=False)
W('off_plain','Hello there.',effort='off',tl=False)
W('off_with_think','<think>x</think>y',effort='off',tl=False)
W('off_nl','\n\nHello',effort='off',tl=False)
W('think_twice','a</think>b</think>c',tl=False)
W('think_open_in_content','a</think>b<think>c</think>d',tl=False)
call='<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>'
W('call_only','</think>\n\n'+call)
W('call_after_reason','plan\n</think>\n\n'+call)
W('call_content_before','plan\n</think>\n\nLet me check.\n\n'+call)
W('call_two','plan\n</think>\n\n'+call+'\n'+call.replace('Paris','Rome'))
W('call_typed','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nNew York\n</parameter>\n<parameter=days>\n5\n</parameter>\n<parameter=verbose>\ntrue\n</parameter>\n<parameter=opts>\n{"a": "x", "b": [1, 2]}\n</parameter>\n<parameter=tags>\n["a", "b"]\n</parameter>\n<parameter=ratio>\n0.5\n</parameter>\n<parameter=any>\n{"z": 1}\n</parameter>\n</function>\n</tool_call>')
W('call_string_looks_json','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n123\n</parameter>\n</function>\n</tool_call>')
W('call_multiline_str','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nline1\nline2\n\n  indented  \n</parameter>\n</function>\n</tool_call>')
W('call_empty_str','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n\n</parameter>\n</function>\n</tool_call>')
W('call_noargs','</think>\n<tool_call>\n<function=noargs>\n</function>\n</tool_call>')
W('call_unknown_fn','</think>\n<tool_call>\n<function=nosuch>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>')
W('call_unknown_param','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nX\n</parameter>\n<parameter=zzz>\n1\n</parameter>\n</function>\n</tool_call>')
W('call_notools','</think>\n'+call,tl=False)
W('call_unclosed','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nPar')
W('call_unclosed2','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n')
W('call_unclosed3','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>')
W('call_in_reasoning','plan <tool_call>\n<function=noargs>\n</function>\n</tool_call>\n</think>\nok')
W('call_trailing_text','</think>\n'+call+'\nDone.')
W('call_no_think','\n'+call,effort='off')
W('im_end','</think>answer<|im_end|>',tl=False)
W('unicode','think é日本😀\n</think>\nanswer é日本😀',tl=False)
W('call_unicode','</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich 日本 😀\n</parameter>\n</function>\n</tool_call>')
W('lt_in_content','a < b </think> if (a<b) { x </thin }',tl=False)
