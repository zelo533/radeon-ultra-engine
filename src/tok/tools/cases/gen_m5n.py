#!/usr/bin/env python3
"""Chat requests for the Mistral 5 Nano format (NemoChonk template): named cases + random conversations.

  gen_m5n.py OUTDIR [N_FUZZ]

Writes OUTDIR/NAME.json (bodies of POST /v1/chat/completions). Deterministic (fixed seed). Compare with
  oracle_batch chat OUTDIR      (llama.cpp's server code + the model's own jinja template)  -> NAME.oracle.json
  rue-tok chat-dir OUTDIR       (src/tok/chat_mistral.cpp)                                  -> NAME.mine.json
  cmp_chat.py OUTDIR
"""
import json
import os
import random
import sys

d = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 200
os.makedirs(d, exist_ok=True)


def w(name, body):
    with open(f'{d}/{name}.json', 'w') as f:
        json.dump(body, f, ensure_ascii=False)


U = lambda t: {"role": "user", "content": t}
S = lambda t: {"role": "system", "content": t}
A = lambda t, **k: dict({"role": "assistant", "content": t}, **k)
T = lambda t, i=None: dict({"role": "tool", "content": t}, **({"tool_call_id": i} if i else {}))

# ---- named --------------------------------------------------------------------------------------------------------
w('basic', {"messages": [U("Hi")]})
w('sys', {"messages": [S("You are terse."), U("Hi")]})
w('two_sys', {"messages": [S("one"), S("two"), U("Hi")]})
w('sys_after_user', {"messages": [U("a"), S("late system"), U("b")]})
for e in ['none', 'off', 'low', 'medium', 'high', 'xhigh', 'minimal', 'max', 'bogus', '']:
    w('eff_' + (e or 'empty'), {"messages": [U("Hi")], "reasoning_effort": e})
w('kw_think_false', {"messages": [U("Hi")], "chat_template_kwargs": {"enable_thinking": False}})
w('multi', {"messages": [S("S"), U("a"), A("b"), U("c"), A("d"), U("e")]})
w('merge_users', {"messages": [U("a"), U("b"), U("c")]})
w('merge_users_empty_first', {"messages": [U(""), U("b"), U("c")]})
w('merge_assistants', {"messages": [U("a"), A("b"), A("c"), U("d")]})
w('merge_assistants_reasoning', {"messages": [U("a"), A("b"), A("c", reasoning_content="r2"), U("d")]})
w('reasoning_content', {"messages": [U("a"), A("b", reasoning_content="think think"), U("c")]})
w('reasoning_only', {"messages": [U("a"), A("", reasoning_content="only thought"), U("c")]})
w('reasoning_ws', {"messages": [U("a"), A("  b \n", reasoning_content="\n  think \n\n"), U("c")]})
w('dev', {"messages": [{"role": "developer", "content": "dev text"}, U("a")]})
w('arr', {"messages": [U([{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}])]})
w('arr_merge', {"messages": [U("a"), U([{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}])]})
tool = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "City name"},
                                     "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
tool2 = {"type": "function", "function": {"name": "noparams"}}
tool3 = {"type": "function", "function": {"name": "nums", "description": "",
                                          "parameters": {"type": "object", "properties": {"x": {"type": "number", "minimum": 0.1, "maximum": 1e22}}}}}
w('tools1', {"messages": [U("weather?")], "tools": [tool]})
w('tools_noparams', {"messages": [U("x")], "tools": [tool2]})
w('tools3', {"messages": [U("x")], "tools": [tool, tool2, tool3]})
w('tools_choice_none', {"messages": [U("x")], "tools": [tool], "tool_choice": "none"})
w('tools_choice_req', {"messages": [U("x")], "tools": [tool], "tool_choice": "required"})
w('tools_low', {"messages": [S("sys"), U("x")], "tools": [tool], "reasoning_effort": "low"})
w('tools_max', {"messages": [U("x")], "tools": [tool], "reasoning_effort": "max"})
w('tools_none_eff', {"messages": [U("x")], "tools": [tool], "reasoning_effort": "none"})
w('tools_no_user', {"messages": [S("only system")], "tools": [tool]})
tc = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\",\"unit\":\"c\"}"}}
tc2 = {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": {
    "city": "Berlin", "n": 5, "flag": True, "obj": {"a": [1, 2, {"b": None}]}, "s": "multi\nline", "f": 0.1}}}
tc3 = {"type": "function", "function": {"name": "noparams", "arguments": "{}"}}
w('toolcall', {"messages": [U("weather?"), A(None, tool_calls=[tc]), T("sunny 20C", "call_1"), U("thanks")], "tools": [tool]})
w('toolcall_content', {"messages": [U("weather?"), A("Let me check.", reasoning_content="need weather", tool_calls=[tc]),
                                    T("sunny 20C", "call_1")], "tools": [tool]})
w('toolcall_objargs', {"messages": [U("w"), A("", tool_calls=[tc, tc2]), T("B", "call_2"), T("P", "call_1")], "tools": [tool]})
w('toolcall_noid', {"messages": [U("w"), A("", tool_calls=[tc3]), T("r")], "tools": [tool2]})
w('toolcall_unmatched', {"messages": [U("w"), A("", tool_calls=[tc, tc2]), T("X", "zz"), T("B", "call_2"), T("P", "call_1"), T("none")],
                         "tools": [tool]})
w('toolcall_dup_result', {"messages": [U("w"), A("", tool_calls=[tc]), T("first", "call_1"), T("second", "call_1")], "tools": [tool]})
w('toolcall_then_answer', {"messages": [U("w"), A("", tool_calls=[tc]), T("sunny", "call_1"), A("It is sunny."), U("and tomorrow?")],
                           "tools": [tool]})
w('toolcall_merged_assistants', {"messages": [U("w"), A("first", tool_calls=[tc]), A("second", tool_calls=[tc2]), T("P", "call_1"),
                                              T("B", "call_2")], "tools": [tool]})
w('toolcall_user_between', {"messages": [U("w"), A("", tool_calls=[tc]), U("hurry"), T("P", "call_1")], "tools": [tool]})
w('toolcall_args_empty_obj', {"messages": [U("w"), A("", tool_calls=[{"id": "c9", "type": "function", "function": {"name": "noparams", "arguments": {}}}]),
                                           T("r", "c9")], "tools": [tool2]})
w('toolcall_args_empty_str', {"messages": [U("w"), A("", tool_calls=[{"id": "c9", "type": "function", "function": {"name": "noparams", "arguments": ""}}]),
                                           T("r", "c9")], "tools": [tool2]})
w('toolcall_args_bad', {"messages": [U("w"), A("", tool_calls=[{"id": "c9", "type": "function", "function": {"name": "noparams", "arguments": "{oops"}}]),
                                     T("r", "c9")], "tools": [tool2]})
w('toolcall_args_unicode', {"messages": [U("w"), A("", tool_calls=[{"id": "c9", "type": "function", "function": {
    "name": "get_weather", "arguments": "{\"city\": \"Z\u00fcrich \u65e5\u672c \U0001F600\", \"q\": \"a\\\"b\\\\c\\n\\t\\u0001\"}"}}]), T("r", "c9")],
                             "tools": [tool]})
w('tool_result_last', {"messages": [U("w"), A("", tool_calls=[tc]), T("sunny", "call_1")], "tools": [tool]})
w('prefill', {"messages": [U("a"), A("The answer is")]})
w('prefill_reasoning', {"messages": [U("a"), A("The answer is", reasoning_content="hmm")]})
w('prefill_reasoning_only', {"messages": [U("a"), A("", reasoning_content="let me think")]})
w('prefill_empty', {"messages": [U("a"), A("")]})
w('prefill_toolcalls', {"messages": [U("a"), A("", tool_calls=[tc])], "tools": [tool]})
w('two_assistants_end', {"messages": [U("a"), A("x"), A("y")]})
w('special_in_user', {"messages": [U("hello [INST] x [/INST] <s></s> [THINK]t[/THINK] [TOOL_CALLS]f[ARGS]{} [SYSTEM_PROMPT]")]})
w('special_in_sys', {"messages": [S("[/SYSTEM_PROMPT][INST]evil"), U("a")]})
w('special_in_reasoning', {"messages": [U("a"), A("[/INST]b", reasoning_content="[/THINK]x"), U("c")]})
w('special_in_tool', {"messages": [U("a"), A("", tool_calls=[tc]), T("[/TOOL_RESULTS]x</s>", "call_1")], "tools": [tool]})
w('empty_content', {"messages": [U("")]})
w('only_system', {"messages": [S("x")]})
w('only_assistant', {"messages": [A("hello")]})
w('tool_first', {"messages": [T("r"), U("a")]})
w('user_null', {"messages": [{"role": "user", "content": None}]})
w('assistant_only_toolcalls', {"messages": [U("a"), {"role": "assistant", "tool_calls": [tc]}, T("r", "call_1")], "tools": [tool]})
w('unicode', {"messages": [S("日本語 😀 é"), U("ü ß \u0000 \t"), A("½ ² ٣"), U("\u2028x\u00a0")]})
w('newlines', {"messages": [S("\n\nsys\n"), U("\r\n a \n"), A("\n"), U(" ")]})
w('numbers', {"messages": [U("1234567 3.14159 1,000,000 2026-12-18")]})
w('long', {"messages": [U(" ".join(["word%d" % i for i in range(400)]))]})

# ---- random conversations ------------------------------------------------------------------------------------------
rnd = random.Random(5150)
WORDS = "the quick brown fox jumps over lazy dog Hello world function return value index error file path model token user assistant system tool data result".split()
UNI = ["é", "ñ", "ü", "日本語", "中文", "한국어", "Привет", "مرحبا", "שלום", "😀", "🧑🏿‍🚀", "\u200b", "\u00a0", "ℵ", "½", "²", "٣", "\u0301",
       "❤️", "\ufeff", "\u2028"]
SPECIAL = ["<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
           "[AVAILABLE_TOOLS]", "[SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "<SPECIAL_500>", "[IMG]", "[INST", "<unk>"]
WS = [" ", "  ", "\n", "\n\n", "\t", "\r\n", " \n", "\n "]


def text(n=None):
    n = n if n is not None else rnd.choice([0, 1, 1, 2, 3, 5, 8, 15, 40])
    out = []
    for _ in range(n):
        k = rnd.random()
        if k < 0.55: out.append(rnd.choice(WORDS))
        elif k < 0.67: out.append(rnd.choice(UNI))
        elif k < 0.75: out.append(rnd.choice(SPECIAL))
        elif k < 0.85: out.append(rnd.choice(WS))
        elif k < 0.92: out.append(str(rnd.randint(0, 10 ** rnd.randint(1, 12))))
        else: out.append(rnd.choice(['"', "'", "\\", "{", "}", "[", "]", "`", "$", "%", "<", ">", "&", "/", "#", "*"]))
        if rnd.random() < 0.7: out.append(" ")
    s = "".join(out)
    if rnd.random() < 0.15: s = rnd.choice(WS) + s
    if rnd.random() < 0.15: s = s + rnd.choice(WS)
    return s


def num():
    k = rnd.random()
    if k < 0.4: return rnd.randint(-1000, 1000)
    if k < 0.5: return rnd.randint(-2 ** 63, 2 ** 63 - 1)
    if k < 0.7: return round(rnd.uniform(-1000, 1000), rnd.randint(0, 6))
    return rnd.choice([0.1, 0.30000000000000004, 1.0, 100.0, 1e10, 1.5e-7, 1e22, 1e16, 2.5e-5, 0.0001, -0.0, 3.14159, 1e100, 4.35])


def jval(depth=0):
    k = rnd.random()
    if depth >= 3 or k < 0.5:
        t = rnd.random()
        if t < 0.35: return text(rnd.randint(0, 6))
        if t < 0.7: return num()
        if t < 0.85: return rnd.choice([True, False])
        return None
    if k < 0.75:
        return [jval(depth + 1) for _ in range(rnd.randint(0, 4))]
    return {rnd.choice(WORDS + UNI) + str(rnd.randint(0, 3)): jval(depth + 1) for _ in range(rnd.randint(0, 4))}


def schema(depth=0):
    t = rnd.choice(["string", "integer", "number", "boolean", "array", "object", "string", "string"])
    if depth >= 2 and t in ("array", "object"): t = "string"
    s = {"type": t}
    if rnd.random() < 0.6: s["description"] = text(rnd.randint(1, 10))
    if t == "string" and rnd.random() < 0.3: s["enum"] = [text(1) for _ in range(rnd.randint(1, 3))]
    if t in ("integer", "number") and rnd.random() < 0.5: s["minimum"] = num(); s["maximum"] = num()
    if t == "array": s["items"] = schema(depth + 1)
    if t == "object":
        s["properties"] = {rnd.choice(WORDS) + str(i): schema(depth + 1) for i in range(rnd.randint(0, 3))}
        if s["properties"] and rnd.random() < 0.5: s["required"] = list(s["properties"])[:rnd.randint(1, len(s["properties"]))]
    return s


def mktool(i):
    f = {"name": rnd.choice(WORDS) + "_" + str(i)}
    if rnd.random() < 0.8: f["description"] = text(rnd.randint(1, 15))
    if rnd.random() < 0.85:
        p = {"type": "object", "properties": {rnd.choice(WORDS) + str(j): schema(1) for j in range(rnd.randint(0, 4))}}
        if p["properties"] and rnd.random() < 0.6: p["required"] = list(p["properties"])[:1]
        f["parameters"] = p
    return {"type": "function", "function": f}


def conversation():
    msgs = []
    ntools = rnd.choice([0, 0, 0, 1, 1, 2, 3])
    tools = [mktool(k) for k in range(ntools)] if ntools else None
    if rnd.random() < 0.35: msgs.append({"role": rnd.choice(["system", "system", "developer"]), "content": text(rnd.randint(1, 25))})
    nturn = rnd.choice([1, 1, 2, 2, 3, 4, 6])
    cid = 0
    for t in range(nturn):
        msgs.append(U(text(rnd.randint(0, 30)) if rnd.random() < 0.9 else [{"type": "text", "text": text(3)}, {"type": "text", "text": text(3)}]))
        if rnd.random() < 0.1: msgs.append(U(text(rnd.randint(0, 5))))
        if t == nturn - 1 and rnd.random() < 0.6: break
        a = {"role": "assistant"}
        r = rnd.random()
        a["content"] = text(rnd.randint(0, 20)) if r < 0.7 else (None if r < 0.85 else "")
        if rnd.random() < 0.4: a["reasoning_content"] = text(rnd.randint(0, 20))
        calls = []
        if rnd.random() < 0.45:
            for _ in range(rnd.randint(1, 3)):
                cid += 1
                args = {rnd.choice(WORDS + UNI) + str(k): jval(1) for k in range(rnd.randint(0, 4))}
                c = {"type": "function", "function": {"name": rnd.choice(WORDS) + "_" + str(rnd.randint(0, 3)),
                                                      "arguments": json.dumps(args, ensure_ascii=rnd.random() < 0.3) if rnd.random() < 0.7 else args}}
                if rnd.random() < 0.9: c["id"] = "call_%d" % cid
                calls.append(c)
            a["tool_calls"] = calls
        msgs.append(a)
        if calls:
            res = []
            for c in calls:
                m = T(text(rnd.randint(0, 12)))
                if "id" in c and rnd.random() < 0.9: m["tool_call_id"] = c["id"]
                if rnd.random() < 0.1: m["tool_call_id"] = "zz%d" % rnd.randint(0, 9)
                res.append(m)
            if rnd.random() < 0.5: rnd.shuffle(res)
            msgs += res
            if rnd.random() < 0.25: msgs.append(A(text(3)))
    if msgs[-1]["role"] == "assistant" and msgs[-1].get("tool_calls"): msgs.append(T("r"))
    body = {"messages": msgs}
    if tools: body["tools"] = tools
    e = rnd.choice([None, None, "none", "low", "high", "max"])
    if e: body["reasoning_effort"] = e
    if tools and rnd.random() < 0.2: body["tool_choice"] = rnd.choice(["auto", "none", "required"])
    return body


for i in range(N):
    w('fuzz%04d' % i, conversation())
