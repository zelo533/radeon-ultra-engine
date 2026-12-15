#!/usr/bin/env python3
"""Integration test for rue-server-dummy: starts the real binary on a free port and talks HTTP to it.

Python standard library only. Usage: integration_test.py PATH/TO/rue-server-dummy [-k SUBSTRING]

Covers: both chat APIs (streaming and plain, reasoning, tool calls, usage and timings), keep-alive, chunked and
Expect: 100-continue request bodies, pipelining, authentication, malformed / oversized / hostile requests,
cancellation by closing the socket (mid-stream, mid-generation and while queued), slots, prompt flushing and
graceful shutdown by signal.
"""
import http.client
import json
import os
import random
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

BIN = None
FAILS = []
PASSED = 0


# ----------------------------------------------------------------------------------------------------------------
# harness

class Server:
    def __init__(self, *args, quiet=False):
        self.errfile = tempfile.NamedTemporaryFile(prefix="rue-dummy-", suffix=".log", delete=False)
        cmd = [BIN, "--port", "0"] + list(args)
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=self.errfile, text=True)
        line = self._readline(10)
        if not line or "listening on" not in line:
            self.stop()
            raise RuntimeError("server did not start: %r (log: %s)" % (line, self.errfile.name))
        self.port = int(line.strip().rsplit(":", 1)[1])

    def _readline(self, timeout):
        out = []

        def rd():
            out.append(self.proc.stdout.readline())
        t = threading.Thread(target=rd, daemon=True)
        t.start()
        t.join(timeout)
        return out[0] if out else None

    def log(self):
        self.errfile.flush()
        with open(self.errfile.name, errors="replace") as f:
            return f.read()

    def alive(self):
        return self.proc.poll() is None

    def stop(self, sig=signal.SIGTERM, wait=10):
        if self.proc.poll() is None:
            self.proc.send_signal(sig)
            try:
                self.proc.wait(wait)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        rc = self.proc.returncode
        try:
            os.unlink(self.errfile.name)
        except OSError:
            pass
        return rc


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def request(port, method, path, body=None, headers=None, timeout=30):
    """One request on a fresh connection. body: dict/list (sent as JSON) or bytes/str (sent as is)."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdr = dict(headers or {})
    data = None
    if body is not None:
        if isinstance(body, (dict, list)):
            data = json.dumps(body)
            hdr.setdefault("Content-Type", "application/json")
        else:
            data = body
    conn.request(method, path, data, hdr)
    r = conn.getresponse()
    raw = r.read()
    conn.close()
    return r.status, {k.lower(): v for k, v in r.getheaders()}, raw


def jpost(port, path, body, headers=None):
    st, h, raw = request(port, "POST", path, body, headers)
    return st, h, json.loads(raw)


def raw_exchange(port, payload, timeout=10, read_all=True, shutdown_write=False):
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    s.sendall(payload)
    if shutdown_write:
        s.shutdown(socket.SHUT_WR)
    out = b""
    try:
        while True:
            d = s.recv(65536)
            if not d:
                break
            out += d
            if not read_all:
                break
    except (socket.timeout, ConnectionResetError):
        pass
    s.close()
    return out


def status_of(raw):
    try:
        return int(raw.split(b" ", 2)[1])
    except Exception:  # noqa: BLE001
        return None


def sse_events(resp):
    """Yield (event_name_or_None, data_string) from an http.client response, as they arrive."""
    ev, data = None, []
    while True:
        line = resp.readline()
        if not line:
            return
        line = line.decode("utf-8").rstrip("\r\n")
        if line == "":
            if data or ev:
                yield ev, "\n".join(data)
            ev, data = None, []
        elif line.startswith("event:"):
            ev = line[6:].strip()
        elif line.startswith("data:"):
            data.append(line[5:].lstrip() if line[5:6] == " " else line[5:])
        elif line.startswith(":"):
            pass


def stream_request(port, path, body, headers=None, timeout=30):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdr = {"Content-Type": "application/json"}
    hdr.update(headers or {})
    conn.request("POST", path, json.dumps(body), hdr)
    r = conn.getresponse()
    return conn, r


def oai_stream(port, body, headers=None):
    """Run a streaming OpenAI request; returns (chunks[list of dict], saw_done, headers, times)."""
    b = dict(body, stream=True)
    conn, r = stream_request(port, "/v1/chat/completions", b, headers)
    check(r.status == 200, "stream status %d" % r.status)
    chunks, done, times = [], False, []
    for ev, data in sse_events(r):
        times.append(time.perf_counter())
        if data == "[DONE]":
            done = True
            break
        chunks.append(json.loads(data))
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    conn.close()
    return chunks, done, hdrs, times


def anthropic_stream(port, body, headers=None):
    b = dict(body, stream=True)
    conn, r = stream_request(port, "/v1/messages", b, headers)
    check(r.status == 200, "stream status %d" % r.status)
    events = []
    for ev, data in sse_events(r):
        events.append((ev, json.loads(data)))
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    conn.close()
    return events, hdrs


def rebuild_anthropic(events):
    """Validate the event grammar of an Anthropic stream and rebuild the final message from it."""
    names = [e[0] for e in events]
    check(names[0] == "message_start", "first event is message_start, got %s" % names[0])
    check(names[-1] == "message_stop", "last event is message_stop, got %s" % names[-1])
    msg = None
    blocks = {}
    open_idx = None
    next_idx = 0
    stop = None
    usage = None
    for name, d in events:
        check(d.get("type") == name, "event name %s != data.type %s" % (name, d.get("type")))
        if name == "message_start":
            m = d["message"]
            check(m["type"] == "message" and m["role"] == "assistant" and m["content"] == [], "message_start shape")
            check(isinstance(m["usage"]["input_tokens"], int), "message_start usage.input_tokens")
            check(m["stop_reason"] is None, "message_start stop_reason is null")
            msg = m
        elif name == "ping":
            pass
        elif name == "content_block_start":
            check(open_idx is None, "block started while another is open")
            check(d["index"] == next_idx, "block index %s, expected %s" % (d["index"], next_idx))
            cb = d["content_block"]
            check(cb["type"] in ("thinking", "text", "tool_use"), "block type %s" % cb["type"])
            blocks[d["index"]] = {"type": cb["type"], "acc": "", "sig": None, "start": cb}
            open_idx = d["index"]
            next_idx += 1
        elif name == "content_block_delta":
            check(d["index"] == open_idx, "delta for a block that is not open")
            b = blocks[open_idx]
            dt = d["delta"]["type"]
            if b["type"] == "thinking":
                check(dt in ("thinking_delta", "signature_delta"), "thinking block got %s" % dt)
                if dt == "thinking_delta":
                    check(b["sig"] is None, "thinking_delta after signature_delta")
                    b["acc"] += d["delta"]["thinking"]
                else:
                    b["sig"] = d["delta"]["signature"]
            elif b["type"] == "text":
                check(dt == "text_delta", "text block got %s" % dt)
                b["acc"] += d["delta"]["text"]
            else:
                check(dt == "input_json_delta", "tool_use block got %s" % dt)
                b["acc"] += d["delta"]["partial_json"]
        elif name == "content_block_stop":
            check(d["index"] == open_idx, "stop for a block that is not open")
            b = blocks[open_idx]
            if b["type"] == "thinking":
                check(b["sig"] is not None, "thinking block closed without a signature_delta")
            open_idx = None
        elif name == "message_delta":
            check(open_idx is None, "message_delta with an open block")
            stop = d["delta"]["stop_reason"]
            usage = d["usage"]
            check(stop in ("end_turn", "max_tokens", "stop_sequence", "tool_use"), "stop_reason %s" % stop)
            check(isinstance(usage["output_tokens"], int), "message_delta usage.output_tokens")
        elif name == "message_stop":
            pass
        else:
            raise AssertionError("unexpected event " + name)
    content = []
    for i in sorted(blocks):
        b = blocks[i]
        if b["type"] == "thinking":
            content.append({"type": "thinking", "thinking": b["acc"]})
        elif b["type"] == "text":
            content.append({"type": "text", "text": b["acc"]})
        else:
            content.append({"type": "tool_use", "id": b["start"]["id"], "name": b["start"]["name"],
                            "input": json.loads(b["acc"])})
    return {"id": msg["id"], "content": content, "stop_reason": stop, "usage": usage}


def test(fn):
    fn.is_test = True
    return fn


# ----------------------------------------------------------------------------------------------------------------
# tests on the default server

DEFAULT_ARGS = ["--tps", "400", "--answer-tokens", "40", "--reasoning-tokens", "10", "--prefill-tps", "200000", "--quiet"]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "weather",
                                            "parameters": {"type": "object",
                                                           "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                                                           "required": ["city", "days"]}}}]
A_TOOLS = [{"name": "get_weather", "description": "weather",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                             "required": ["city", "days"]}}]


@test
def t_health_models(srv):
    st, h, raw = request(srv.port, "GET", "/health")
    check(st == 200 and json.loads(raw) == {"status": "ok"}, "health")
    check(h["content-type"].startswith("application/json"), "health content-type")
    st, h, raw = request(srv.port, "GET", "/v1/models")
    d = json.loads(raw)
    check(st == 200 and d["object"] == "list" and d["data"][0]["id"] == "rue-dummy" and d["data"][0]["object"] == "model", "models")


@test
def t_openai_plain(srv):
    st, h, d = jpost(srv.port, "/v1/chat/completions",
                     {"model": "my-model", "messages": [{"role": "user", "content": "hello there"}], "reasoning_effort": "none"})
    check(st == 200, "status %d" % st)
    check(d["object"] == "chat.completion" and d["id"].startswith("chatcmpl-") and d["model"] == "my-model", "envelope")
    ch = d["choices"][0]
    check(ch["index"] == 0 and ch["finish_reason"] == "stop" and ch["message"]["role"] == "assistant", "choice")
    check(ch["message"]["content"].startswith("This is a scripted answer"), "content")
    check("reasoning_content" not in ch["message"], "no reasoning with effort none")
    u = d["usage"]
    check(u["completion_tokens"] == 40 and u["total_tokens"] == u["prompt_tokens"] + 40, "usage %r" % u)
    check(u["completion_tokens_details"]["reasoning_tokens"] == 0, "reasoning tokens")
    t = d["timings"]
    for k in ("prompt_n", "prompt_ms", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second",
              "draft_n", "draft_n_accepted", "cache_n"):
        check(k in t, "timings.%s missing" % k)
    check(t["predicted_n"] == 40 and 300 < t["predicted_per_second"] < 420, "predicted_per_second %r" % t["predicted_per_second"])
    check(t["draft_n"] == 40 and t["draft_n_accepted"] == 24, "draft stats")
    # default effort (medium) thinks
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]})
    m = d["choices"][0]["message"]
    check(m["reasoning_content"].startswith("Let me think") and d["usage"]["completion_tokens_details"]["reasoning_tokens"] == 10, "reasoning")
    check(d["usage"]["completion_tokens"] == 50, "reasoning counts in completion_tokens")
    # unknown fields are ignored
    st, h, d = jpost(srv.port, "/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "x"}], "frobnicate": [1, 2], "user": "u", "store": True, "metadata": {"a": 1}})
    check(st == 200, "unknown fields ignored")
    # array-of-parts content, max_completion_tokens
    st, h, d = jpost(srv.port, "/v1/chat/completions",
                     {"messages": [{"role": "system", "content": [{"type": "text", "text": "s"}]},
                                   {"role": "user", "content": [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]}],
                      "max_completion_tokens": 7, "reasoning_effort": "none"})
    check(d["usage"]["completion_tokens"] == 7 and d["choices"][0]["finish_reason"] == "length", "max_completion_tokens")


@test
def t_openai_stream(srv):
    body = {"messages": [{"role": "user", "content": "hello"}], "stream_options": {"include_usage": True}}
    chunks, done, hdrs, times = oai_stream(srv.port, body)
    check(done, "[DONE] seen")
    check(hdrs["content-type"].startswith("text/event-stream"), "content-type %s" % hdrs["content-type"])
    check(hdrs.get("transfer-encoding") == "chunked" and "content-length" not in hdrs, "chunked streaming")
    check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "first chunk carries the role")
    ids = {c["id"] for c in chunks}
    check(len(ids) == 1 and all(c["object"] == "chat.completion.chunk" for c in chunks), "chunk envelope")
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    content = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    check(reasoning.startswith("Let me think") and content.startswith("This is a scripted answer"), "texts")
    # reasoning comes before content
    first_content = next(i for i, c in enumerate(chunks) if c["choices"] and c["choices"][0]["delta"].get("content"))
    last_reason = max(i for i, c in enumerate(chunks) if c["choices"] and c["choices"][0]["delta"].get("reasoning_content"))
    check(last_reason < first_content, "reasoning before content")
    fin = [c for c in chunks if c["choices"] and c["choices"][0].get("finish_reason")]
    check(len(fin) == 1 and fin[0]["choices"][0]["finish_reason"] == "stop" and fin[0]["choices"][0]["delta"] == {}, "finish chunk")
    usage_chunks = [c for c in chunks if c.get("usage")]
    check(len(usage_chunks) == 1 and usage_chunks[0]["choices"] == [] and chunks[-1] is usage_chunks[0], "usage chunk is last, choices empty")
    u = usage_chunks[0]["usage"]
    check(u["completion_tokens"] == 50 and u["completion_tokens_details"]["reasoning_tokens"] == 10, "usage %r" % u)
    n_events = sum(1 for c in chunks if c["choices"] and (c["choices"][0]["delta"].get("content") or c["choices"][0]["delta"].get("reasoning_content")))
    check(n_events == 50, "one event per token (%d)" % n_events)
    t = usage_chunks[0]["timings"]
    check(t["predicted_n"] == 50 and "prompt_per_second" in t and "draft_n_accepted" in t and "cache_n" in t, "timings in the usage chunk")
    # without include_usage: no usage chunk, timings on the finish chunk
    chunks, done, hdrs, times = oai_stream(srv.port, {"messages": [{"role": "user", "content": "hello"}], "reasoning_effort": "none"})
    check(done and not any(c.get("usage") for c in chunks), "no usage unless asked")
    check("timings" in chunks[-1] and chunks[-1]["choices"][0]["finish_reason"] == "stop", "timings ride on the last chunk")
    # length
    chunks, done, _, _ = oai_stream(srv.port, {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 5, "reasoning_effort": "none"})
    check(chunks[-1]["choices"][0]["finish_reason"] == "length", "length finish")


@test
def t_openai_tools(srv):
    msgs = [{"role": "user", "content": "Please use the tool to get the weather"}]
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "reasoning_effort": "none"})
    ch = d["choices"][0]
    check(ch["finish_reason"] == "tool_calls", "finish_reason %s" % ch["finish_reason"])
    tc = ch["message"]["tool_calls"][0]
    check(tc["type"] == "function" and tc["function"]["name"] == "get_weather" and tc["id"], "tool call")
    args = json.loads(tc["function"]["arguments"])
    check(args == {"city": "example", "days": 1}, "arguments %r" % args)
    # stream
    chunks, done, _, _ = oai_stream(srv.port, {"messages": msgs, "tools": TOOLS, "reasoning_effort": "none"})
    calls = [c["choices"][0]["delta"]["tool_calls"][0] for c in chunks if c["choices"] and c["choices"][0]["delta"].get("tool_calls")]
    check(len(calls) == 1 and calls[0]["index"] == 0 and calls[0]["function"]["name"] == "get_weather", "streamed tool call")
    check(json.loads(calls[0]["function"]["arguments"]) == args, "streamed arguments")
    check(chunks[-1]["choices"][0]["finish_reason"] == "tool_calls", "streamed finish tool_calls")
    # send the result back
    msgs2 = msgs + [{"role": "assistant", "content": None, "tool_calls": [tc]},
                    {"role": "tool", "tool_call_id": tc["id"], "content": "sunny, 21C"}]
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": msgs2, "tools": TOOLS, "reasoning_effort": "none"})
    check(d["choices"][0]["finish_reason"] == "stop" and d["choices"][0]["message"]["content"] == "The tool returned: sunny, 21C", "tool result answered")
    # tool_choice named / none
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "tools": TOOLS,
                                                       "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "reasoning_effort": "none"})
    check(d["choices"][0]["finish_reason"] == "tool_calls", "forced tool call")
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "tool_choice": "none", "reasoning_effort": "none"})
    check(d["choices"][0]["finish_reason"] == "stop", "tool_choice none")


@test
def t_openai_stop_and_echo(srv):
    st, h, d = jpost(srv.port, "/v1/chat/completions",
                     {"messages": [{"role": "user", "content": "echo: héllo 世界 \U0001F600 one two STOP three"}],
                      "stop": ["STOP"], "reasoning_effort": "none"})
    check(d["choices"][0]["message"]["content"] == "héllo 世界 \U0001F600 one two ", "stop string: %r" % d["choices"][0]["message"]["content"])
    chunks, done, _, _ = oai_stream(srv.port, {"messages": [{"role": "user", "content": "echo: héllo 世界 \U0001F600 end"}], "reasoning_effort": "none"})
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"])
    check(text == "héllo 世界 \U0001F600 end", "unicode through the stream: %r" % text)


@test
def t_anthropic_plain(srv):
    st, h, d = jpost(srv.port, "/v1/messages",
                     {"model": "claude-x", "max_tokens": 100, "system": [{"type": "text", "text": "S1"}, {"type": "text", "text": "S2"}],
                      "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
                      "thinking": {"type": "disabled"}}, headers={"anthropic-version": "2023-06-01"})
    check(st == 200, "status %d %r" % (st, d))
    check(d["type"] == "message" and d["role"] == "assistant" and d["id"].startswith("msg_") and d["model"] == "claude-x", "envelope")
    check(d["stop_reason"] == "end_turn" and d["stop_sequence"] is None, "stop")
    check([b["type"] for b in d["content"]] == ["text"] and d["content"][0]["text"].startswith("This is a scripted answer"), "content")
    u = d["usage"]
    check(u["output_tokens"] == 40 and u["input_tokens"] > 0 and "cache_read_input_tokens" in u and "cache_creation_input_tokens" in u, "usage %r" % u)
    # thinking on
    st, h, d = jpost(srv.port, "/v1/messages", {"max_tokens": 100, "messages": [{"role": "user", "content": "hello"}],
                                               "thinking": {"type": "enabled", "budget_tokens": 20000}})
    check([b["type"] for b in d["content"]] == ["thinking", "text"], "thinking then text: %r" % [b["type"] for b in d["content"]])
    check(d["content"][0]["thinking"].startswith("Let me think") and d["content"][0]["signature"] == "", "thinking block")
    check(d["usage"]["output_tokens"] == 10 * 2 + 40, "budget 20000 maps to high: 2x reasoning (%d)" % d["usage"]["output_tokens"])
    # max_tokens, stop_sequences
    st, h, d = jpost(srv.port, "/v1/messages", {"max_tokens": 6, "messages": [{"role": "user", "content": "hello"}], "thinking": {"type": "disabled"}})
    check(d["stop_reason"] == "max_tokens" and d["usage"]["output_tokens"] == 6, "max_tokens")
    st, h, d = jpost(srv.port, "/v1/messages", {"max_tokens": 50, "stop_sequences": ["STOP"], "thinking": {"type": "disabled"},
                                               "messages": [{"role": "user", "content": "echo: before STOP after"}]})
    check(d["stop_reason"] == "stop_sequence" and d["stop_sequence"] == "STOP" and d["content"][0]["text"] == "before ", "stop_sequences")
    # output_config.effort without thinking field
    st, h, d = jpost(srv.port, "/v1/messages", {"max_tokens": 100, "messages": [{"role": "user", "content": "hello"}], "output_config": {"effort": "low"}})
    check(d["usage"]["output_tokens"] == 5 + 40, "effort low = 0.5x reasoning (%d)" % d["usage"]["output_tokens"])
    # omitted display
    st, h, d = jpost(srv.port, "/v1/messages", {"max_tokens": 100, "messages": [{"role": "user", "content": "hello"}],
                                               "thinking": {"type": "adaptive", "display": "omitted"}})
    check(d["content"][0]["type"] == "thinking" and d["content"][0]["thinking"] == "", "omitted thinking text")


@test
def t_anthropic_stream(srv):
    body = {"max_tokens": 200, "messages": [{"role": "user", "content": "hello"}], "thinking": {"type": "adaptive"}}
    events, hdrs = anthropic_stream(srv.port, body)
    check(hdrs["content-type"].startswith("text/event-stream"), "content-type")
    msg = rebuild_anthropic(events)
    check([b["type"] for b in msg["content"]] == ["thinking", "text"], "blocks")
    check(msg["stop_reason"] == "end_turn" and msg["usage"]["output_tokens"] == 50, "final usage %r" % msg["usage"])
    # same content as the plain answer
    st, h, d = jpost(srv.port, "/v1/messages", dict(body))
    check(d["content"][0]["thinking"] == msg["content"][0]["thinking"] and d["content"][1]["text"] == msg["content"][1]["text"], "stream == plain")
    check(d["usage"]["output_tokens"] == msg["usage"]["output_tokens"], "usage equal")
    # tool use
    tb = {"max_tokens": 200, "messages": [{"role": "user", "content": "Use the tool please"}], "tools": A_TOOLS, "thinking": {"type": "disabled"}}
    events, _ = anthropic_stream(srv.port, tb)
    msg = rebuild_anthropic(events)
    check([b["type"] for b in msg["content"]] == ["text", "tool_use"] and msg["stop_reason"] == "tool_use", "tool_use stream")
    tu = msg["content"][1]
    check(tu["name"] == "get_weather" and tu["input"] == {"city": "example", "days": 1} and tu["id"], "tool_use input")
    st, h, d = jpost(srv.port, "/v1/messages", tb)
    check(d["stop_reason"] == "tool_use" and d["content"][-1]["type"] == "tool_use" and d["content"][-1]["input"] == tu["input"], "tool_use plain")
    # tool_result round trip (the id must be the one of the assistant message we send back)
    tu = d["content"][-1]
    msgs = tb["messages"] + [{"role": "assistant", "content": d["content"]},
                             {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": [{"type": "text", "text": "rainy"}]}]}]
    st, h, d2 = jpost(srv.port, "/v1/messages", dict(tb, messages=msgs))
    check(d2["stop_reason"] == "end_turn" and d2["content"][0]["text"] == "The tool returned: rainy", "tool_result answered: %r" % d2["content"])
    # the ChatRequest the backend saw
    st, h, d3 = jpost(srv.port, "/v1/messages", {"max_tokens": 5000, "thinking": {"type": "disabled"}, "system": "SYS",
                                                "messages": msgs[:2] + [{"role": "user", "content": [
                                                    {"type": "tool_result", "tool_use_id": tu["id"], "content": "rainy"},
                                                    {"type": "text", "text": "[[dump]] now"}]}],
                                                "tools": A_TOOLS, "tool_choice": {"type": "any"}, "temperature": 0.1})
    seen = json.loads(d3["content"][0]["text"])
    roles = [m["role"] for m in seen["messages"]]
    check(roles == ["system", "user", "assistant", "tool", "user"], "roles %r" % roles)
    check(seen["messages"][3]["tool_call_id"] == tu["id"] and seen["messages"][3]["name"] == "get_weather" and seen["messages"][3]["content"] == "rainy", "tool message")
    check(seen["messages"][2]["tool_calls"][0]["arguments"] == {"city": "example", "days": 1}, "assistant tool call arguments")
    check(seen["tool_choice"] == "required" and seen["tools"][0]["function"]["name"] == "get_weather" and seen["sampling"]["temperature"] == 0.1, "request fields")


@test
def t_count_tokens(srv):
    st, h, d = jpost(srv.port, "/v1/messages/count_tokens", {"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    check(st == 200 and isinstance(d["input_tokens"], int) and d["input_tokens"] > 0, "count %r" % d)
    st, h, d2 = jpost(srv.port, "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi " * 500}], "system": "x", "tools": A_TOOLS})
    check(d2["input_tokens"] > d["input_tokens"] + 300, "count grows with the text: %d vs %d" % (d2["input_tokens"], d["input_tokens"]))
    st, h, d = jpost(srv.port, "/v1/messages/count_tokens", {"messages": []})
    check(st == 400 and d["type"] == "error", "count_tokens errors are anthropic shaped")


@test
def t_keepalive_and_pipelining(srv):
    conn = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=20)
    for i in range(3):
        conn.request("GET", "/health")
        r = conn.getresponse()
        check(r.status == 200 and r.read() == b'{"status":"ok"}', "health #%d" % i)
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 3})
    conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    r = conn.getresponse()
    check(r.status == 200, "post on the same connection")
    r.read()
    # a streaming answer leaves the connection usable
    conn.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 4, "reasoning_effort": "none"}),
                 {"Content-Type": "application/json"})
    r = conn.getresponse()
    n = sum(1 for _ in sse_events(r))
    check(n >= 5, "stream events %d" % n)
    conn.request("GET", "/v1/models")
    r = conn.getresponse()
    check(r.status == 200, "request after a stream on the same connection")
    r.read()
    conn.close()
    # pipelining: two requests in one packet
    out = raw_exchange(srv.port, b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /v1/models HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
    check(out.count(b"HTTP/1.1 200 OK") == 2 and b'"status":"ok"' in out and b'"object":"list"' in out, "pipelined answers: %r" % out[:300])
    # HTTP/1.0: closes after the answer
    out = raw_exchange(srv.port, b"GET /health HTTP/1.0\r\n\r\n")
    check(status_of(out) == 200 and b"keep-alive" not in out.lower(), "http/1.0")
    # HTTP/1.0 streaming: no chunked framing
    body = json.dumps({"messages": [{"role": "user", "content": "hi"}], "stream": True, "max_tokens": 3, "reasoning_effort": "none"}).encode()
    out = raw_exchange(srv.port, b"POST /v1/chat/completions HTTP/1.0\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    head, _, rest = out.partition(b"\r\n\r\n")
    check(b"chunked" not in head.lower() and rest.startswith(b"data: {") and rest.rstrip().endswith(b"data: [DONE]"), "http/1.0 stream body: %r" % rest[:100])


@test
def t_request_bodies(srv):
    body = json.dumps({"messages": [{"role": "user", "content": "chunky"}], "reasoning_effort": "none", "max_tokens": 4}).encode()
    # chunked request body, split mid-JSON, with a chunk extension and a trailer
    mid = len(body) // 2
    payload = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
               + b"%x;ext=1\r\n" % mid + body[:mid] + b"\r\n" + b"%x\r\n" % (len(body) - mid) + body[mid:] + b"\r\n0\r\nX-T: 1\r\n\r\n")
    out = raw_exchange(srv.port, payload)
    check(status_of(out) == 200 and b"chat.completion" in out, "chunked request body: %r" % out[:200])
    # the same, one byte at a time
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
    for i in range(len(payload)):
        s.sendall(payload[i:i + 1])
    out = b""
    while True:
        d = s.recv(65536)
        if not d:
            break
        out += d
    s.close()
    check(status_of(out) == 200, "byte-at-a-time request")
    # Expect: 100-continue: the server answers 100 before the body is sent
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nExpect: 100-continue\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n" % len(body))
    first = s.recv(1000)
    check(first.startswith(b"HTTP/1.1 100 Continue"), "100 Continue first: %r" % first)
    s.sendall(body)
    out = b""
    while True:
        d = s.recv(65536)
        if not d:
            break
        out += d
    s.close()
    check(status_of(out) == 200, "answer after 100-continue")
    # large (3 MB) but legal body
    big = json.dumps({"messages": [{"role": "user", "content": "x" * 3_000_000}], "reasoning_effort": "none", "max_tokens": 2})
    st, h, d = jpost(srv.port, "/v1/chat/completions", json.loads(big))
    check(st == 200 and d["usage"]["prompt_tokens"] > 700_000, "3 MB prompt accepted (%s tokens)" % d["usage"]["prompt_tokens"])


@test
def t_errors(srv):
    P = srv.port
    st, h, d = jpost(P, "/v1/chat/completions", {"messages": []}) if False else (None, None, None)
    st, h, raw = request(P, "POST", "/v1/chat/completions", b"{not json")
    d = json.loads(raw)
    check(st == 400 and d["error"]["type"] == "invalid_request_error" and "invalid JSON" in d["error"]["message"] and h["content-type"].startswith("application/json"), "bad json %r" % raw)
    st, h, raw = request(P, "POST", "/v1/messages", b"{not json")
    d = json.loads(raw)
    check(st == 400 and d["type"] == "error" and d["error"]["type"] == "invalid_request_error", "bad json on the anthropic route: %r" % raw)
    st, h, raw = request(P, "POST", "/v1/chat/completions", b"")
    check(st == 400 and "empty" in json.loads(raw)["error"]["message"], "empty body")
    st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "wizard", "content": "x"}]})
    check(st == 400 and d["error"]["param"] == "messages[0].role", "bad role %r" % d)
    st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "user", "content": "x"}], "temperature": 9})
    check(st == 400 and "temperature" in d["error"]["message"], "temperature")
    st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:..."}}]}]})
    check(st == 400 and "image_url" in d["error"]["message"], "image rejected")
    st, h, d = jpost(P, "/v1/chat/completions", [1, 2, 3])
    check(st == 400, "array body")
    st, h, d = jpost(P, "/v1/messages", {"messages": [{"role": "user", "content": "x"}]})
    check(st == 400 and d["type"] == "error" and "max_tokens" in d["error"]["message"], "max_tokens required")
    st, h, d = jpost(P, "/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "", "media_type": "image/png"}}]}]})
    check(st == 400 and "image" in d["error"]["message"], "anthropic image rejected")
    # JSON nesting bomb and invalid UTF-8
    st, h, raw = request(P, "POST", "/v1/chat/completions", b"[" * 200000)
    check(st == 400, "nesting bomb -> 400, got %s" % st)
    st, h, raw = request(P, "POST", "/v1/chat/completions", b'{"messages":[{"role":"user","content":"\xff\xfe"}]}')
    check(st == 400, "invalid utf-8 -> 400")
    # routes
    st, h, raw = request(P, "GET", "/nope")
    check(st == 404 and json.loads(raw)["error"]["type"] == "not_found_error", "404")
    st, h, raw = request(P, "GET", "/v1/chat/completions")
    check(st == 405 and h.get("allow") == "POST" and json.loads(raw)["error"], "405 with Allow")
    st, h, raw = request(P, "POST", "/v1/models", {})
    check(st == 405 and h.get("allow") == "GET", "405 on models")
    st, h, raw = request(P, "DELETE", "/health")
    check(st == 405, "DELETE")
    # the connection survives an application-level error
    conn = http.client.HTTPConnection("127.0.0.1", P, timeout=10)
    conn.request("POST", "/v1/chat/completions", "{bad")
    r = conn.getresponse()
    r.read()
    check(r.status == 400, "400")
    conn.request("GET", "/health")
    r = conn.getresponse()
    check(r.status == 200, "keep-alive after a 400")
    conn.close()
    # broken HTTP
    out = raw_exchange(P, b"THIS IS NOT HTTP\r\n\r\n")
    check(status_of(out) == 400 and b"invalid_request_error" in out, "garbage -> 400 JSON: %r" % out[:200])
    out = raw_exchange(P, b"GET / HTTP/9.9\r\n\r\n")
    check(status_of(out) == 505, "version")
    out = raw_exchange(P, b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n")
    check(status_of(out) == 400, "CL + TE")
    out = raw_exchange(P, b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: gzip\r\n\r\n")
    check(status_of(out) == 501, "TE gzip")
    out = raw_exchange(P, b"GET /health HTTP/1.1\r\nX: " + b"a" * 100000 + b"\r\n\r\n")
    check(status_of(out) == 431, "huge header -> 431, got %s" % status_of(out))
    out = raw_exchange(P, b"GET /" + b"a" * 20000 + b" HTTP/1.1\r\n\r\n")
    check(status_of(out) in (414, 431), "long target")
    out = raw_exchange(P, b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n")
    check(status_of(out) == 400, "bad chunk size")
    # the server is still fine
    st, h, raw = request(P, "GET", "/health")
    check(st == 200, "still alive")


@test
def t_hostile(srv):
    P = srv.port
    rnd = random.Random(1)
    # truncated requests and connections that go away at every point
    good = (b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: 70\r\n\r\n"
            b'{"messages":[{"role":"user","content":"hello"}],"max_tokens":3,"stream":1}')
    for cut in range(0, len(good), 7):
        s = socket.create_connection(("127.0.0.1", P), timeout=5)
        s.sendall(good[:cut])
        s.close()
    # random garbage
    for _ in range(60):
        n = rnd.randint(1, 3000)
        data = bytes(rnd.getrandbits(8) for _ in range(n))
        out = raw_exchange(P, data, timeout=3, shutdown_write=True)
        check(out == b"" or status_of(out) in (400, 405, 414, 431, 501, 505, 404, 408), "garbage answered with %r" % out[:60])
    # mutated valid requests
    for _ in range(80):
        b = bytearray(good)
        for _ in range(rnd.randint(1, 6)):
            b[rnd.randrange(len(b))] = rnd.getrandbits(8)
        out = raw_exchange(P, bytes(b), timeout=3, shutdown_write=True)
        check(out == b"" or status_of(out) is not None, "mutated request answered with garbage: %r" % out[:60])
    # a client that stops sending halfway: closed by timeout or by us at EOF, server stays up
    s = socket.create_connection(("127.0.0.1", P), timeout=5)
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 1000\r\n\r\n{\"mes")
    s.shutdown(socket.SHUT_WR)
    s.close()
    # many idle connections do not hurt
    socks = [socket.create_connection(("127.0.0.1", P), timeout=5) for _ in range(20)]
    st, h, raw = request(P, "GET", "/health")
    check(st == 200, "health with 20 idle connections")
    for s in socks:
        s.close()
    time.sleep(0.2)
    st, h, raw = request(P, "GET", "/health")
    check(st == 200 and srv.alive(), "server alive after hostile input")


@test
def t_flush_timing(srv_slow):
    """Events must leave the server as they are produced, not in batches (TCP_NODELAY, one send per event)."""
    conn, r = stream_request(srv_slow.port, "/v1/chat/completions",
                             {"messages": [{"role": "user", "content": "hello"}], "stream": True, "reasoning_effort": "none", "max_tokens": 30})
    t0 = time.perf_counter()
    times = []
    for ev, data in sse_events(r):
        times.append(time.perf_counter() - t0)
        if data == "[DONE]":
            break
    conn.close()
    token_times = times[1:-2]   # role chunk first; finish chunk and [DONE] last
    gaps = [b - a for a, b in zip(token_times, token_times[1:])]
    check(token_times[0] < 0.5, "first token after %.3f s" % token_times[0])
    check(max(gaps) < 0.12 and min(gaps) > 0.005, "inter-token gaps in [%.3f, %.3f] s at 25 tok/s: events were batched" % (min(gaps), max(gaps)))
    check(abs(sum(gaps) / len(gaps) - 0.04) < 0.01, "mean gap %.4f s, expected 0.040" % (sum(gaps) / len(gaps)))


# ----------------------------------------------------------------------------------------------------------------
# separate servers

@test
def t_utf8_split_across_events(srv):
    # a byte-level tokenizer ends tokens inside UTF-8 sequences; every stream chunk must still be valid UTF-8 and the
    # reassembled text identical (the dummy's "echo-bytes: " sends one BYTE per token, reasoning and answer)
    text = "héllo wörld — 日本語 \U0001F600 \U0001D11E end"
    body = {"messages": [{"role": "user", "content": "echo-bytes: " + text}], "reasoning_effort": "low"}
    chunks, done, h, times = oai_stream(srv.port, body)
    check(done, "stream ended")
    content = "".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"])
    reasoning = "".join((c["choices"][0]["delta"].get("reasoning_content") or "") for c in chunks if c["choices"])
    check(content == text, "openai stream content %r" % content)
    check(reasoning == text, "openai stream reasoning %r" % reasoning)
    for api_body in ({"thinking": {"type": "enabled", "budget_tokens": 1500}}, {"thinking": {"type": "disabled"}}):
        ev, h = anthropic_stream(srv.port, dict(body, max_tokens=500, **api_body))
        msg = rebuild_anthropic(ev)
        texts = [b["text"] for b in msg["content"] if b["type"] == "text"]
        check(texts == [text], "anthropic stream text %r" % texts)
        if api_body["thinking"]["type"] == "enabled":
            th = [b["thinking"] for b in msg["content"] if b["type"] == "thinking"]
            check(th == [text], "anthropic stream thinking %r" % th)
    st, h, d = jpost(srv.port, "/v1/chat/completions", dict(body, reasoning_effort="none"))
    check(d["choices"][0]["message"]["content"] == text, "plain answer")


@test
def t_anthropic_empty_content_is_400(srv):
    # used to leave the request without any message and crash the server (messages.back() of an empty vector)
    for content in ([], [{"type": "redacted_thinking", "data": "x"}]):
        st, h, raw = request(srv.port, "POST", "/v1/messages", {"max_tokens": 5, "messages": [{"role": "user", "content": content}]})
        check(st == 400 and json.loads(raw)["type"] == "error", "empty message -> 400, got %d %r" % (st, raw[:100]))
    st, h, raw = request(srv.port, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": []}]})
    check(st == 400, "count_tokens with empty content -> 400, got %d" % st)
    check(srv.alive(), "server survived")
    st, h, raw = request(srv.port, "GET", "/health")
    check(st == 200, "server still answers")


@test
def t_llamacpp_style_sampling_values(srv):
    # clients written for llama.cpp / vLLM: top_k -1 and max_tokens -1 mean "off" / "no limit"
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "echo: ok"}], "top_k": -1,
                                                          "max_tokens": -1, "reasoning_effort": "none", "seed": -1})
    check(st == 200 and d["choices"][0]["message"]["content"] == "ok", "accepted")
    st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "[[dump]]"}], "top_k": -1,
                                                          "max_tokens": -1, "reasoning_effort": "none"})
    dump = json.loads(d["choices"][0]["message"]["content"])
    check(dump["max_tokens"] == -1 and dump["sampling"]["top_k"] == 0, "mapped to off: %r" % dump["sampling"])
    for bad in ({"max_tokens": 0}, {"max_tokens": -2}, {"top_k": -10 ** 12}):
        st, h, raw = request(srv.port, "POST", "/v1/chat/completions", dict({"messages": [{"role": "user", "content": "x"}]}, **bad))
        check(st == 400, "%r -> %d" % (bad, st))
    st, h, raw = request(srv.port, "POST", "/v1/messages", {"max_tokens": 5, "top_k": -1, "messages": [{"role": "user", "content": "x"}]})
    check(st == 400, "anthropic keeps top_k >= 0")


@test
def t_garbage_tool_schemas_are_not_500(srv):
    msgs = [{"role": "user", "content": "use the tool"}]
    for params in ("str", [1], {"type": ["string"]}, {"type": "object", "properties": {"a": {"type": {"x": 1}}, "b": 7, "c": {"enum": 5}},
                                                        "required": "a"}):
        st, h, raw = request(srv.port, "POST", "/v1/chat/completions",
                             {"messages": msgs, "tools": [{"type": "function", "function": {"name": "f", "parameters": params}}],
                              "reasoning_effort": "none"})
        check(st in (200, 400), "parameters %r -> %d %r" % (params, st, raw[:80]))
    st, h, raw = request(srv.port, "POST", "/v1/messages",
                         {"max_tokens": 50, "messages": msgs, "thinking": {"type": "disabled"},
                          "tools": [{"name": "f", "input_schema": {"type": "object", "properties": {"a": {"type": 0}}, "required": "a"}}]})
    check(st in (200, 400), "anthropic garbage schema -> %d %r" % (st, raw[:80]))



@test
def t_empty_line_flood_is_cut_off(srv):
    # blank lines before the request line used to pile up in the parser's buffer without limit
    s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
    blank = b"\r\n" * 32768
    sent = 0
    try:
        for _ in range(64):   # 4 MiB at most
            s.sendall(blank)
            sent += len(blank)
    except OSError:
        pass   # the server closed on us: what we want
    out = b""
    try:
        while True:
            d = s.recv(4096)
            if not d:
                break
            out += d
    except OSError:
        pass
    s.close()
    check(status_of(out) == 400, "answer to the flood (after %d bytes sent) %r" % (sent, out[:40]))
    st, h, raw = request(srv.port, "GET", "/health")
    check(st == 200, "server fine afterwards")
    # a few blank lines before a request are still fine (keep-alive clients send a stray CRLF after a body)
    out = raw_exchange(srv.port, b"\r\n\r\nGET /health HTTP/1.1\r\nConnection: close\r\n\r\n")
    check(status_of(out) == 200, "a stray CRLF is ignored")


def run_auth():
    srv = Server("--api-key", "sekret", "--quiet", "--prefill-tps", "0", "--tps", "0")
    try:
        P = srv.port
        body = {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none", "max_tokens": 2}
        st, h, raw = request(P, "GET", "/health")
        check(st == 200, "health needs no key")
        st, h, raw = request(P, "POST", "/v1/chat/completions", body)
        d = json.loads(raw)
        check(st == 401 and d["error"]["type"] == "authentication_error" and h.get("www-authenticate") == "Bearer", "no key -> 401 %r" % raw)
        st, h, raw = request(P, "POST", "/v1/chat/completions", body, {"Authorization": "Bearer wrong"})
        check(st == 401, "wrong key")
        st, h, raw = request(P, "POST", "/v1/chat/completions", body, {"Authorization": "sekret"})
        check(st == 401, "no Bearer prefix")
        st, h, raw = request(P, "POST", "/v1/chat/completions", body, {"Authorization": "Bearer sekret"})
        check(st == 200, "right key")
        st, h, raw = request(P, "POST", "/v1/chat/completions", body, {"Authorization": "bearer   sekret"})
        check(st == 200, "scheme is case-insensitive")
        st, h, raw = request(P, "GET", "/v1/models")
        check(st == 401, "models need the key")
        st, h, raw = request(P, "GET", "/v1/models", None, {"Authorization": "Bearer sekret"})
        check(st == 200, "models with the key")
        abody = {"max_tokens": 3, "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "disabled"}}
        st, h, raw = request(P, "POST", "/v1/messages", abody)
        d = json.loads(raw)
        check(st == 401 and d["type"] == "error" and d["error"]["type"] == "authentication_error", "anthropic 401 shape %r" % raw)
        st, h, raw = request(P, "POST", "/v1/messages", abody, {"x-api-key": "sekret"})
        check(st == 200, "x-api-key on /v1/messages")
        st, h, raw = request(P, "POST", "/v1/messages", abody, {"Authorization": "Bearer sekret"})
        check(st == 200, "bearer on /v1/messages")
        st, h, raw = request(P, "POST", "/v1/messages", abody, {"x-api-key": "nope"})
        check(st == 401, "wrong x-api-key")
        st, h, raw = request(P, "POST", "/v1/messages/count_tokens", {"messages": [{"role": "user", "content": "hi"}]}, {"x-api-key": "sekret"})
        check(st == 200, "x-api-key on count_tokens")
        st, h, raw = request(P, "POST", "/v1/chat/completions", body, {"x-api-key": "sekret"})
        check(st == 401, "x-api-key is for the anthropic route only")
        # a 401 does not read the body: a large body with a bad key still gets its answer
        out = raw_exchange(P, b"POST /v1/chat/completions HTTP/1.1\r\nConnection: close\r\nContent-Length: 2000000\r\n\r\n" + b"x" * 2000000)
        check(status_of(out) in (401, 400), "big unauthenticated body")
    finally:
        srv.stop()


def run_limits():
    srv = Server("--max-body-mb", "1", "--quiet", "--prefill-tps", "0", "--tps", "0")
    try:
        P = srv.port
        # Content-Length over the limit: refused before the body is read
        s = socket.create_connection(("127.0.0.1", P), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5000000\r\n\r\n")
        out = s.recv(65536)
        s.close()
        check(status_of(out) == 413 and b"too large" in out, "413 for content-length: %r" % out[:200])
        # the whole 3 MB body sent anyway: the client still reads the 413
        body = b'{"messages":[{"role":"user","content":"' + b"x" * 3_000_000 + b'"}]}'
        out = raw_exchange(P, b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        check(status_of(out) == 413, "413 with full body sent: %r" % out[:100])
        # chunked over the limit
        chunk = b"x" * 600000
        payload = b"POST /v1/chat/completions HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n" + (b"%x\r\n" % len(chunk) + chunk + b"\r\n") * 3 + b"0\r\n\r\n"
        out = raw_exchange(P, payload)
        check(status_of(out) == 413, "chunked 413: %r" % out[:100])
        # anthropic route: a 413 for a plain body too
        st, h, raw = request(P, "POST", "/v1/messages", body)
        check(st == 413, "413 via http.client")
        # just under the limit works
        ok = json.dumps({"messages": [{"role": "user", "content": "y" * 900_000}], "reasoning_effort": "none", "max_tokens": 1})
        st, h, raw = request(P, "POST", "/v1/chat/completions", ok)
        check(st == 200, "900 KB body ok, got %s" % st)
        st, h, raw = request(P, "GET", "/health")
        check(st == 200, "alive")
    finally:
        srv.stop()


def wait_until(pred, timeout, step=0.02):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(step)
    return False


def run_cancellation():
    srv = Server("--tps", "50", "--answer-tokens", "400", "--prefill-tps", "0", "--default-effort", "off")
    try:
        P = srv.port
        body = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
        # 1. close mid-stream; the slot must come free at once (8 s answer otherwise)
        conn, r = stream_request(P, "/v1/chat/completions", body)
        n = 0
        for ev, data in sse_events(r):
            n += 1
            if n >= 6:
                break
        t_close = time.time()
        conn.close()
        st_t = time.time()
        st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "user", "content": "echo: next"}], "max_tokens": 3})
        waited = time.time() - st_t
        check(st == 200 and waited < 1.5, "next request after a mid-stream disconnect waited %.2f s (cancellation missed?)" % waited)
        check(wait_until(lambda: "(cancelled)" in srv.log() and "reason=cancelled" in srv.log(), 3), "log shows the cancelled request:\n" + srv.log())
        # completion tokens at cancel are far below the 400 of a full answer
        line = [l for l in srv.log().splitlines() if "reason=cancelled" in l][0]
        comp = int(line.split("completion=")[1].split()[0])
        check(comp < 40, "cancelled after %d tokens" % comp)
        # 2. non-streaming request, client leaves while the answer is being generated
        s = socket.create_connection(("127.0.0.1", P), timeout=10)
        b = json.dumps({"messages": [{"role": "user", "content": "hello"}]}).encode()
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        time.sleep(0.4)
        s.close()
        t0 = time.time()
        st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "user", "content": "echo: x"}], "max_tokens": 2})
        check(st == 200 and time.time() - t0 < 1.5, "after a non-streaming disconnect the slot was free in %.2f s" % (time.time() - t0))
        check(wait_until(lambda: srv.log().count("reason=cancelled") >= 2, 3), "second cancellation logged")
        # 3. Anthropic stream: close early
        conn, r = stream_request(P, "/v1/messages", {"max_tokens": 1000, "stream": True, "messages": [{"role": "user", "content": "hello"}]})
        n = 0
        for ev, data in sse_events(r):
            n += 1
            if n >= 8:
                break
        conn.close()
        t0 = time.time()
        st, h, d = jpost(P, "/v1/messages", {"max_tokens": 2, "messages": [{"role": "user", "content": "echo: x"}]})
        check(st == 200 and time.time() - t0 < 1.5, "anthropic cancel frees the slot")
        check(wait_until(lambda: srv.log().count("reason=cancelled") >= 3, 3), "third cancellation logged")
        # 4. queued request whose client leaves: it never runs
        conn1, r1 = stream_request(P, "/v1/chat/completions", body)      # takes the only slot, runs 8 s
        next(sse_events(r1))
        s = socket.create_connection(("127.0.0.1", P), timeout=10)
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(b) + b)
        time.sleep(0.3)
        s.close()
        check(wait_until(lambda: " 499 " in srv.log(), 3), "queued disconnect noticed:\n" + srv.log())
        conn1.close()
        st, h, d = jpost(P, "/v1/chat/completions", {"messages": [{"role": "user", "content": "echo: x"}], "max_tokens": 2})
        check(st == 200, "server healthy after the queue abandonment")
        check(srv.alive(), "server alive")
    finally:
        srv.stop()


def run_slots():
    def timed(n_parallel, slots):
        srv = Server("--tps", "100", "--answer-tokens", "50", "--prefill-tps", "0", "--default-effort", "off", "--quiet", "--slots", str(slots))
        try:
            results = [None] * n_parallel
            order = []

            def go(i):
                time.sleep(0.05 * i)
                t0 = time.time()
                st, h, d = jpost(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello %d" % i}]})
                results[i] = (st, time.time() - t0)
                order.append(i)
            ts = [threading.Thread(target=go, args=(i,)) for i in range(n_parallel)]
            t0 = time.time()
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            return time.time() - t0, results, order
        finally:
            srv.stop()
    total1, res1, order1 = timed(3, 1)
    check(all(r[0] == 200 for r in res1), "slots=1 answers %r" % res1)
    check(total1 > 1.3, "one slot serialises three 0.5 s requests: %.2f s" % total1)
    check(order1 == [0, 1, 2], "first come, first served: %r" % order1)
    total3, res3, order3 = timed(3, 3)
    check(all(r[0] == 200 for r in res3), "slots=3 answers")
    check(total3 < 1.0, "three slots run three requests in parallel: %.2f s" % total3)


def run_shutdown(sig, name):
    srv = Server("--tps", "20", "--answer-tokens", "300", "--prefill-tps", "0", "--default-effort", "off", "--quiet")
    try:
        conn, r = stream_request(srv.port, "/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}], "stream": True})
        got = 0
        for ev, data in sse_events(r):
            got += 1
            if got == 4:
                break
        t0 = time.time()
        srv.proc.send_signal(sig)
        # the stream ends (error event or EOF) and the process exits cleanly, without waiting for 15 s of answer
        rest = 0
        try:
            for ev, data in sse_events(r):
                rest += 1
        except (http.client.HTTPException, ConnectionError, OSError):
            pass
        try:
            rc = srv.proc.wait(8)
        except subprocess.TimeoutExpired:
            raise AssertionError("%s: server did not exit within 8 s" % name)
        dt = time.time() - t0
        check(rc == 0, "%s: exit code %s" % (name, rc))
        check(dt < 5, "%s: shutdown took %.2f s" % (name, dt))
        check(rest < 40, "%s: stream kept running (%d more events)" % (name, rest))
        # nothing listens any more
        try:
            socket.create_connection(("127.0.0.1", srv.port), timeout=1).close()
            raise AssertionError("%s: port still open" % name)
        except OSError:
            pass
        conn.close()
    finally:
        srv.stop()


def run_idle_shutdown():
    srv = Server("--quiet")
    try:
        conns = [socket.create_connection(("127.0.0.1", srv.port), timeout=5) for _ in range(3)]
        c = http.client.HTTPConnection("127.0.0.1", srv.port, timeout=5)
        c.request("GET", "/health")
        c.getresponse().read()   # an idle keep-alive connection
        t0 = time.time()
        srv.proc.send_signal(signal.SIGINT)
        rc = srv.proc.wait(8)
        check(rc == 0 and time.time() - t0 < 3, "idle connections do not delay the shutdown (rc %s, %.2f s)" % (rc, time.time() - t0))
        for s in conns:
            s.close()
    finally:
        srv.stop()


def run_cors_and_conn_limit():
    srv = Server("--quiet", "--cors", "http://localhost:3000", "--max-connections", "4", "--prefill-tps", "0", "--tps", "0")
    try:
        st, h, raw = request(srv.port, "OPTIONS", "/v1/chat/completions", None, {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
        check(st == 204 and h.get("access-control-allow-origin") == "http://localhost:3000" and "authorization" in h.get("access-control-allow-headers", ""), "preflight %r" % h)
        # browser SDKs send headers of their own: the preflight must allow what the browser asks for
        asked = "authorization,content-type,x-stainless-os,anthropic-dangerous-direct-browser-access,anthropic-beta,openai-organization"
        st, h, raw = request(srv.port, "OPTIONS", "/v1/messages", None, {"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST",
                                                                         "Access-Control-Request-Headers": asked})
        check(st == 204 and h.get("access-control-allow-headers") == asked, "preflight allows the requested headers %r" % h)
        st, h, raw = request(srv.port, "GET", "/health")
        check(h.get("access-control-allow-origin") == "http://localhost:3000", "CORS header on answers")
        socks = [socket.create_connection(("127.0.0.1", srv.port), timeout=5) for _ in range(4)]
        time.sleep(0.2)
        out = raw_exchange(srv.port, b"GET /health HTTP/1.1\r\n\r\n", timeout=3)
        check(status_of(out) == 503 and b"too many connections" in out, "connection limit -> 503: %r" % out[:100])
        # the declared Content-Length must be the real body length (it used to be 77 for a 91 byte body)
        head, _, body503 = out.partition(b"\r\n\r\n")
        cl = [int(l.split(b":")[1]) for l in head.split(b"\r\n") if l.lower().startswith(b"content-length:")]
        check(cl == [len(body503)], "503 Content-Length %r vs body %d bytes" % (cl, len(body503)))
        check(json.loads(body503)["error"]["message"] == "too many connections", "503 body is whole JSON")
        for s in socks:
            s.close()
        time.sleep(0.3)
        st, h, raw = request(srv.port, "GET", "/health")
        check(st == 200, "recovered after the limit")
    finally:
        srv.stop()
    # without --cors there is no preflight
    srv = Server("--quiet")
    try:
        st, h, raw = request(srv.port, "OPTIONS", "/v1/chat/completions")
        check(st in (404, 405) and "access-control-allow-origin" not in h, "no CORS by default")
    finally:
        srv.stop()


def run_short_timeouts():
    # slow-drip clients, with the timeouts turned down: 408 for a request that does not complete in time, silent close
    # for an idle connection, and the slot of a client that stops reading is given back after the write timeout
    srv = Server("--quiet", "--request-timeout", "2", "--idle-timeout", "2", "--write-timeout", "2", "--tps", "0",
                 "--answer-tokens", "100000000", "--reasoning-tokens", "0", "--prefill-tps", "0")
    try:
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        t0 = time.time()
        for b in b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n":   # one byte every 0.3 s: the head never completes in 2 s
            try:
                s.sendall(bytes([b]))
            except OSError:
                break
            time.sleep(0.3)
        out = b""
        try:
            while True:
                d = s.recv(4096)
                if not d:
                    break
                out += d
        except (socket.timeout, ConnectionResetError):
            pass
        s.close()
        check(status_of(out) == 408 and time.time() - t0 < 6, "slow-drip head -> 408 (got %r after %.1f s)" % (out[:30], time.time() - t0))
        s = socket.create_connection(("127.0.0.1", srv.port), timeout=10)
        t0 = time.time()
        check(s.recv(10) == b"" and 1.5 < time.time() - t0 < 4.5, "a silent connection is closed by the idle timeout")
        s.close()
        # a client that starts a long streaming answer and then never reads: with one slot, the next request has to
        # wait for the write timeout (2 s here) and is then served
        body = json.dumps({"messages": [{"role": "user", "content": "go"}], "stream": True, "reasoning_effort": "none"}).encode()
        s = socket.socket()
        s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        s.settimeout(10)
        s.connect(("127.0.0.1", srv.port))
        s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        check(s.recv(100).startswith(b"HTTP/1.1 200"), "the stream started")   # now it holds the slot; stop reading
        t0 = time.time()
        st, h, raw = request(srv.port, "POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": "echo: hi"}], "reasoning_effort": "none"}, timeout=30)
        waited = time.time() - t0
        s.close()
        check(st == 200 and 1.0 < waited < 12, "a client that does not read gives its slot back after the write timeout (waited %.1f s)" % waited)
    finally:
        srv.stop()



def run_timeouts():
    # (the dummy has fixed 60 s request / 120 s idle timeouts; here we only check that a stalled request does not
    # block other clients and that EOF in the middle of a body frees the connection thread)
    srv = Server("--quiet")
    try:
        stalled = []
        for _ in range(5):
            s = socket.create_connection(("127.0.0.1", srv.port), timeout=5)
            s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 100\r\n\r\n{")
            stalled.append(s)
        t0 = time.time()
        st, h, raw = request(srv.port, "GET", "/health")
        check(st == 200 and time.time() - t0 < 1, "other clients are served while requests stall")
        for s in stalled:
            s.close()
    finally:
        srv.stop()


# ----------------------------------------------------------------------------------------------------------------

def main():
    global BIN, PASSED
    args = sys.argv[1:]
    only = None
    if "-k" in args:
        i = args.index("-k")
        only = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(__doc__)
        return 2
    BIN = os.path.abspath(args[0])

    def want(name):
        return only is None or only in name

    def run(name, fn, *a):
        global PASSED
        if not want(name):
            return
        t0 = time.time()
        try:
            fn(*a)
            PASSED += 1
            print("PASS %-28s %.2f s" % (name, time.time() - t0), flush=True)
        except Exception as e:  # noqa: BLE001
            FAILS.append(name)
            print("FAIL %-28s %s: %s" % (name, type(e).__name__, e), flush=True)

    srv = Server(*DEFAULT_ARGS)
    slow = Server("--tps", "25", "--answer-tokens", "60", "--prefill-tps", "0", "--quiet")
    try:
        for name, fn in sorted((n, f) for n, f in globals().items() if getattr(f, "is_test", False)):
            run(name[2:], fn, slow if name == "t_flush_timing" else srv)
        run("server stayed alive", lambda: check(srv.alive() and slow.alive(), "server died"))
    finally:
        srv.stop()
        slow.stop()
    run("auth", run_auth)
    run("limits", run_limits)
    run("cancellation", run_cancellation)
    run("slots", run_slots)
    run("shutdown SIGTERM", run_shutdown, signal.SIGTERM, "SIGTERM")
    run("shutdown SIGINT", run_shutdown, signal.SIGINT, "SIGINT")
    run("shutdown idle", run_idle_shutdown)
    run("cors + connection limit", run_cors_and_conn_limit)
    run("stalled clients", run_timeouts)
    run("short timeouts", run_short_timeouts)
    print("\n%d passed, %d failed" % (PASSED, len(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
