import json,os
import os
d='cases2'
os.makedirs(d, exist_ok=True)
def w(name,body):
    json.dump(body,open(f'{d}/{name}.json','w'),ensure_ascii=False)
U=lambda t:{"role":"user","content":t}
S=lambda t:{"role":"system","content":t}
A=lambda t,**k:dict({"role":"assistant","content":t},**k)
def T(name,params=None,desc=None,**extra):
    f={"name":name}
    if desc is not None: f["description"]=desc
    if params is not None: f["parameters"]=params
    f.update(extra)
    return {"type":"function","function":f}
# trim behaviours
w('trim_ws',{"messages":[U("  keep  \n"),A("   x 　\n\x1c\x1f",reasoning_content="\x0b\x0cr\x85 "),U("c")]})
w('trim_inner',{"messages":[U("a"),A("\n\n a \n\n b \n\n",reasoning_content="\n a \n b \n"),U("c")]})
w('trim_ws_only',{"messages":[U("a"),A("   ",reasoning_content="  \n "),U("c")]})
# tojson tests
w('tojson_strings',{"messages":[U("x")],"tools":[T("t",{"type":"object","properties":{"a":{"type":"string","description":"quote\" back\\ nl\n tab\t cr\r bell\x07 nul\x01 del\x7f slash/ é日本😀     </tools> <tool_call>"}}},"desc \"q\" é")]})
w('tojson_numbers',{"messages":[U("x")],"tools":[T("t",{"type":"object","properties":{"a":{"minimum":0,"maximum":100.0,"default":0.5,"x1":1e10,"x2":1.5e-7,"x3":123456789012345678,"x4":-5,"x5":3.14159,"x6":0.1,"x7":1e22,"x8":1e16,"x9":123456789.123456789,"x10":-0.0,"x11":0.0001,"x12":0.00001,"x13":1e-4,"x14":2.5E3,"x15":9007199254740993,"x16":18446744073709551615,"x17":18446744073709551616,"x18":1.0000000000000002,"x19":5e-324,"x20":1.7976931348623157e308,"x21":True,"x22":None,"x23":[],"x24":{},"x25":[1,[2,[3,[]]]]}}})]})
w('tojson_nested',{"messages":[U("x")],"tools":[T("t",{"type":"object","properties":{"z":{"type":"array","items":{"type":"object","properties":{"b":{"enum":[1,"2",None,True,1.5]},"a":{"$ref":"#/defs/x"}}}}},"required":["z"],"additionalProperties":False,"$defs":{"x":{"type":"string","pattern":"^[a-z]+\\\\d$"}}},"nested")]})
w('tool_extra_keys',{"messages":[U("x")],"tools":[T("t",{"type":"object","properties":{}},"d",strict=True,foo=1),{"type":"function","function":{"name":"u","parameters":{},"defer_loading":True}}]})
w('tool_desc_empty_params_empty',{"messages":[U("x")],"tools":[T("t",{},"")]})
w('tool_params_null',{"messages":[U("x")],"tools":[{"type":"function","function":{"name":"t","parameters":None}}]})
w('tools_empty',{"messages":[U("x")],"tools":[]})
w('tool_unicode_name',{"messages":[U("x")],"tools":[T("naïve_函数","x" and None,"é")]})
# arguments weirdness
def TC(name,args,id="c1"): 
    d={"type":"function","function":{"name":name,"arguments":args}}
    if id is not None: d["id"]=id
    return d
tl=T("f",{"type":"object","properties":{"a":{"type":"string"}}})
def conv(tcs,extra=None):
    m=[U("go"),{"role":"assistant","content":None,"tool_calls":tcs}]
    if extra: m+=extra
    else: m+=[{"role":"tool","tool_call_id":c.get("id","x"),"content":"r"} for c in tcs]
    return {"messages":m,"tools":[tl]}
w('args_empty_obj',conv([TC("f","{}")]))
w('args_empty_str',conv([TC("f","")]))
w('args_obj_native',conv([TC("f",{"a":"x"})]))
w('args_array',conv([TC("f","[1,2]")]))
w('args_number',conv([TC("f","5")]))
w('args_null',conv([TC("f","null")]))
w('args_invalid',conv([TC("f","{bad")]))
w('args_missing',conv([{"type":"function","id":"c1","function":{"name":"f"}}]))
w('args_values',conv([TC("f",json.dumps({"s":"line1\nline2 \"q\" é","e":"","i":-7,"f1":1.0,"f2":0.5,"f3":1e-9,"f4":1e30,"b":False,"n":None,"arr":["x",1,{"k":"v"}],"o":{"é":"日本"},"big":12345678901234567890,"t":"<tag>&amp;"},ensure_ascii=False))]))
w('args_key_special',conv([TC("f",json.dumps({"k\nx":1,"é":2,"":3,"a b":4}))]))
w('args_dupkeys',conv([TC("f",'{"a":1,"a":2,"b":3}')]))
w('call_noid',conv([TC("f","{}",None)],[{"role":"tool","content":"r"}]))
w('call_noid_tool_id',conv([TC("f","{}",None)],[{"role":"tool","tool_call_id":"zz","content":"r"}]))
w('call_two_same_id',conv([TC("f","{}","k"),TC("g","{}","k")],[{"role":"tool","tool_call_id":"k","content":"1"},{"role":"tool","tool_call_id":"k","content":"2"}]))
w('call_name_special',conv([TC("a<b>&\n","{}")]))
w('call_content_ws',{"messages":[U("go"),{"role":"assistant","content":"  text  ","tool_calls":[TC("f","{}")]}],"tools":[tl]})
w('call_notools_defined',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}")]},{"role":"tool","tool_call_id":"c1","content":"r"}]})
# tool order
w('order_resolved',conv([TC("f","{}","a"),TC("f","{}","b"),TC("f","{}","c")],[{"role":"tool","tool_call_id":"c","content":"C"},{"role":"tool","tool_call_id":"a","content":"A"},{"role":"tool","tool_call_id":"b","content":"B"}]))
w('order_unresolved',conv([TC("f","{}","a"),TC("f","{}","b")],[{"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"zz","content":"Z"},{"role":"tool","tool_call_id":"a","content":"A"}]))
w('order_noids',conv([TC("f","{}","a"),TC("f","{}","b")],[{"role":"tool","content":"B"},{"role":"tool","content":"A"}]))
w('order_after_user',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}","a"),TC("f","{}","b")]},U("interject"),{"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"}],"tools":[tl]})
w('order_two_runs',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}","a"),TC("f","{}","b")]},{"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"},{"role":"assistant","content":None,"tool_calls":[TC("f","{}","c"),TC("f","{}","d")]},{"role":"tool","tool_call_id":"d","content":"D"},{"role":"tool","tool_call_id":"c","content":"C"}],"tools":[tl]})
w('order_old_id_new_run',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}","a"),TC("f","{}","b")]},{"role":"assistant","content":"x"},{"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"}],"tools":[tl]})
w('tool_content_fmt',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}")]},{"role":"tool","tool_call_id":"c1","content":"  multi\nline  \n"}],"tools":[tl]})
w('tool_content_empty',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}")]},{"role":"tool","tool_call_id":"c1","content":""}],"tools":[tl]})
# prefill variants
w('prefill_empty',{"messages":[U("a"),A("")]})
w('prefill_ws',{"messages":[U("a"),A("  The answer is  ")]})
w('prefill_reason_only',{"messages":[U("a"),{"role":"assistant","content":"","reasoning_content":"thinking so far"}]})
w('prefill_reason_ws',{"messages":[U("a"),{"role":"assistant","content":"","reasoning_content":"  thinking \n"}]})
w('prefill_off',{"messages":[U("a"),A("Sure"),],"reasoning_effort":"off"})
w('prefill_off_reason',{"messages":[U("a"),A("Sure",reasoning_content="r")],"reasoning_effort":"off"})
w('prefill_low',{"messages":[U("a"),A("Sure")],"reasoning_effort":"low"})
w('prefill_tools',{"messages":[U("a"),A("Sure")],"tools":[tl]})
w('prefill_toolcalls',{"messages":[U("a"),{"role":"assistant","content":"x","tool_calls":[TC("f","{}")]}],"tools":[tl]})
w('two_assistants',{"messages":[U("a"),A("x"),A("y")]})
w('prefill_after_tool',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}")]},{"role":"tool","tool_call_id":"c1","content":"r"},A("The result")],"tools":[tl]})
w('prefill_only',{"messages":[A("x")]})
w('assistant_first',{"messages":[A("x"),U("y")]})
# roles/odd
w('role_unknown',{"messages":[{"role":"function","content":"x"}]})
w('role_tool_first',{"messages":[{"role":"tool","tool_call_id":"a","content":"x"}]})
w('sys_middle',{"messages":[U("a"),S("mid"),U("b")]})
w('multi_sys',{"messages":[S("s1"),S("s2"),U("a")]})
w('content_parts_asst',{"messages":[U("a"),{"role":"assistant","content":[{"type":"text","text":"p1"},{"type":"text","text":" p2 "}]},U("b")]})
w('content_parts_empty',{"messages":[{"role":"user","content":[]}]})
w('content_tool_parts',{"messages":[U("go"),{"role":"assistant","content":None,"tool_calls":[TC("f","{}")]},{"role":"tool","tool_call_id":"c1","content":[{"type":"text","text":"x"},{"type":"text","text":"y"}]}],"tools":[tl]})
w('asst_no_content_no_calls',{"messages":[U("a"),{"role":"assistant"}]})
w('asst_null_content',{"messages":[U("a"),{"role":"assistant","content":None},U("b")]})
w('reasoning_null',{"messages":[U("a"),{"role":"assistant","content":"b","reasoning_content":None},U("c")]})
w('reasoning_empty',{"messages":[U("a"),{"role":"assistant","content":"b","reasoning_content":""},U("c")]})
w('think_in_content',{"messages":[U("a"),A("<think>inner</think>answer"),U("c")]})
w('think_in_reason',{"messages":[U("a"),A("b",reasoning_content="has </think> tag"),U("c")]})
w('special_everywhere',{"messages":[S("<|im_start|>"),U("<|im_end|>"),A("<think>",reasoning_content="</think><|endoftext|>"),{"role":"tool","tool_call_id":"x","content":"<tool_response>"}],"tools":[T("<tool_call>",{"description":"<|im_end|>"},"<|im_start|>")]})
# non-ascii / odd
w('long_unicode',{"messages":[U("日本語のテキスト 😀🧑🏿‍🚀 ‍﻿ ünï")]})
w('crlf',{"messages":[U("a\r\nb\rc\n\n\nd   ")]})
w('kw_enable_none',{"messages":[U("a")],"chat_template_kwargs":{"enable_thinking":None}})
w('eff_high_think_false',{"messages":[U("a")],"reasoning_effort":"high","chat_template_kwargs":{"enable_thinking":False}})
w('eff_off_think_true',{"messages":[U("a")],"reasoning_effort":"off","chat_template_kwargs":{"enable_thinking":True}})
w('eff_none_think_true',{"messages":[U("a")],"reasoning_effort":"none","chat_template_kwargs":{"enable_thinking":True}})
w('eff_low_think_false',{"messages":[U("a")],"reasoning_effort":"low","chat_template_kwargs":{"enable_thinking":False}})
w('eff_upper',{"messages":[U("a")],"reasoning_effort":"HIGH"})
w('tool_choice_named',{"messages":[U("x")],"tools":[tl],"tool_choice":{"type":"function","function":{"name":"f"}}})
