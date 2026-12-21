#!/usr/bin/env python3
"""Generated outputs for the Mistral 5 Nano reader (what llama.cpp's ministral_3 parser makes of them).

  gen_m5n_parse.py OUTDIR

Writes OUTDIR/NAME.json = {"request": ..., "output": "...", "steps": true}. Compare with
  oracle_batch parse OUTDIR   -> NAME.oracle.json      rue-tok parse-dir OUTDIR -> NAME.mine.json      cmp_parse.py OUTDIR
Marker spellings ([THINK] [/THINK] [TOOL_CALLS] [ARGS]) in `output` become the control tokens.
"""
import json
import os
import random
import sys

d = sys.argv[1]
os.makedirs(d, exist_ok=True)
tools = [
    {"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "verbose": {"type": "boolean"},
        "opts": {"type": "object", "properties": {"a": {"type": "string"}}}, "tags": {"type": "array", "items": {"type": "string"}},
        "ratio": {"type": "number"}, "any": {}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "noargs"}},
]


def W(name, output, effort=None, tl=True, prefill=None, choice=None):
    req = {"messages": [{"role": "user", "content": "hi"}]}
    if prefill is not None: req["messages"].append(dict({"role": "assistant"}, **prefill))
    if tl: req["tools"] = tools
    if choice: req["tool_choice"] = choice
    if effort: req["reasoning_effort"] = effort
    with open(f'{d}/{name}.json', 'w') as f:
        json.dump({"request": req, "output": output, "steps": True}, f, ensure_ascii=False)


W('plain', 'Hello there.', tl=False)
W('plain_ws', '\n  Hello there. \n\n', tl=False)
W('reason_basic', '[THINK]I should say hi.[/THINK]Hello there!', tl=False)
W('reason_ws', '[THINK]\n  I should say hi. \n[/THINK]\n\n Hello there! \n', tl=False)
W('reason_only_open', '[THINK]still thinking', tl=False)
W('reason_only_closed', '[THINK]thinking\n[/THINK]', tl=False)
W('reason_empty', '[THINK][/THINK]answer', tl=False)
W('lead_ws_then_think', '\n[THINK]x[/THINK]y', tl=False)
W('think_twice', '[THINK]a[/THINK]b[THINK]c[/THINK]d', tl=False)
W('close_without_open', 'a[/THINK]b', tl=False)
W('think_in_content', 'answer [THINK] more', tl=False)
W('none_effort', '[THINK]x[/THINK]y', effort='none', tl=False)
W('low_effort', '[THINK]x[/THINK]y', effort='low', tl=False)
call = '[TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'
W('call_only', call)
W('call_after_reason', '[THINK]plan[/THINK]' + call)
W('call_after_reason_ws', '[THINK]plan\n[/THINK]\n\n' + call)
W('call_in_reason', '[THINK]plan' + call)
W('call_in_reason_notools', '[THINK]plan' + call, tl=False)
W('call_content_before', '[THINK]plan[/THINK]Let me check.\n\n' + call)
W('call_two', '[THINK]plan[/THINK]' + call + '[TOOL_CALLS]get_weather[ARGS]{"city": "Rome"}')
W('call_two_ws', call + '\n' + '[TOOL_CALLS]noargs[ARGS]{}')
W('call_typed', '[TOOL_CALLS]get_weather[ARGS]{"city": "New York", "days": 5, "verbose": true, "opts": {"a": "x", "b": [1, 2]}, "tags": ["a"], "ratio": 0.5, "any": {"z": 1}}')
W('call_noargs', '[TOOL_CALLS]noargs[ARGS]{}')
W('call_ws_args', '[TOOL_CALLS]get_weather[ARGS] {"city": "X"} ')
W('call_unknown_fn', '[TOOL_CALLS]nosuch[ARGS]{"a": 1}')
W('call_notools', call, tl=False)
W('call_choice_none', call, choice='none')
W('call_choice_required', call, choice='required')
W('call_unclosed', '[TOOL_CALLS]get_weather[ARGS]{"city": "Par')
W('call_no_args_marker', '[TOOL_CALLS]get_weather')
W('call_trailing_text', call + ' Done.')
W('call_unicode', '[TOOL_CALLS]get_weather[ARGS]{"city": "Z\u00fcrich \u65e5\u672c \U0001F600"}')
W('call_nested_braces', '[TOOL_CALLS]get_weather[ARGS]{"city": "a}b{c", "opts": {"a": "}"}}')
W('unicode', '[THINK]think \u00e9\u65e5\u672c\U0001F600[/THINK]answer \u00e9\u65e5\u672c\U0001F600', tl=False)
W('brackets_text', 'a [INST] b [/INST] c [ARGS] d', tl=False)
W('prefill_reasoning', 'more thought[/THINK]answer', tl=False, prefill={"content": "", "reasoning_content": "start"})
W('prefill_content', ' and more', tl=False, prefill={"content": "The answer is"})
rnd = random.Random(99)
PIECES = ['[THINK]', '[/THINK]', '[TOOL_CALLS]', '[ARGS]', 'get_weather', 'noargs', '{"city": "P"}', '{}', ' ', '\n', '\n\n', 'hello', ' world',
          '\u00e9', '{', '}', '"', 'x', '[', ']']
for i in range(300):
    W('fuzz%03d' % i, ''.join(rnd.choice(PIECES) for _ in range(rnd.randint(1, 14))), tl=rnd.random() < 0.7,
      choice='none' if rnd.random() < 0.1 else None)
