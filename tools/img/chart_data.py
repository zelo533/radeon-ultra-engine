#!/usr/bin/env python3
"""The numbers behind README.md, docs/BENCHMARKS.md section 5 and the charts in docs/img/.

One place for every figure that is drawn or tabulated. The chart scripts (engine_chart.py, vs_strata_chart.py,
card_gain_chart.py) import it, and `python3 tools/img/chart_data.py --check` fails when the table between the
`speed-table` markers of README.md differs from what this file produces. `python3 tools/img/chart_data.py` prints
the table. Sources of every figure: docs/BENCHMARKS.md (sections 3 and 5) and docs/CARD-TUNING.md (section 5).

Basis of the figures: Radeon RX 7900 XT, Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S, stock clock and voltage, 253 W power cap,
greedy, 700 generated tokens, tools/bench/rue_speed.py for every engine. Decode: mean of two rounds, tokens per second.
Reading: first request, client side, tokens per second. For every engine and column the best measured value is used
(the setting that gave it may differ between columns, see docs/BENCHMARKS.md section 5).
"""
import sys
import os

COLUMNS = [  # key, heading, panel title, panel note
    ("plain", "plain decode", "Plain decode", "no drafting"),
    ("code", "code, with drafting", "Code", "with drafting"),
    ("think", "thinking text, with drafting", "Thinking text", "with drafting"),
    ("read8k", "reading 7,810 tokens", "Reading a 7,810-token prompt", "first request"),
    ("read37k", "reading 37,224 tokens", "Reading a 37,224-token prompt", "first request"),
]
THIS = "Radeon Ultra Engine"
# this engine, release v1.0.0, through `rue serve` (decode: lower end of the two-round range; reading: first request)
RUE = {"plain": 252, "code": 538, "think": 342, "read8k": 4996, "read37k": 5047}
# the other engines, measured 2026-12-12 on the same card, file and client (docs/BENCHMARKS.md section 5)
OTHERS = [
    ("Citron", {"plain": 190, "code": 396, "think": 211, "read8k": 3356, "read37k": 3778}),
    ("AMD-Engine", {"plain": 175, "code": 303, "think": 223, "read8k": 4308, "read37k": 4213}),
    ("Strata", {"plain": 112, "code": 252, "think": 177, "read8k": 2660, "read37k": 3290}),
    ("llama.cpp (Vulkan)", {"plain": 132, "code": 223, "think": 159, "read8k": 2202, "read37k": 1827}),
]
# card tuning (docs/CARD-TUNING.md section 5): the tuning session's own stock and tuned runs, same tree, same day
TUNING = [  # key, label, stock, tuned
    ("plain", "Plain decode", 248.6, 260.7),
    ("code", "Code, with drafting", 527, 563),
    ("think", "Thinking text, with drafting", 338, 357),
    ("read8k_1", "Reading a 7,810-token prompt, first request", 4988, 5462),
    ("read8k_2", "Reading a 7,810-token prompt, second request", 5454, 6050),
    ("read37k", "Reading a 37,224-token prompt", 5061, 5611),
]
STRATA_TUNING = {"plain": 112, "code": 252, "think": 169, "read8k_1": 2660, "read37k": 3290}   # as in the Strata comparison of docs/CARD-TUNING.md


def fmt(v):
    return f"{v:,.1f}" if isinstance(v, float) and v != int(v) else f"{int(v):,}"


def pct(a, b):
    return (a / b - 1) * 100


def ranked(key):
    """(name, value) of every engine in a column, best first; this engine is first."""
    rows = [(THIS, RUE[key])] + [(n, d[key]) for n, d in OTHERS]
    return sorted(rows, key=lambda r: -r[1])


def next_fastest(key):
    return max(d[key] for _, d in OTHERS)


def table():
    head = "| tokens per second | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---|" + "---:|" * len(COLUMNS)
    out = [head, sep, "| **" + THIS + " v1.0.0** | " + " | ".join(f"**{fmt(RUE[c[0]])}**" for c in COLUMNS) + " |"]
    for n, d in OTHERS:
        out.append(f"| {n} | " + " | ".join(fmt(d[c[0]]) for c in COLUMNS) + " |")
    out.append("| **this engine against the next fastest** | " + " | ".join(f"**+{pct(RUE[c[0]], next_fastest(c[0])):.0f} %**" for c in COLUMNS) + " |")
    out.append("")
    out.append("| this engine is N times as fast as | " + " | ".join(c[1] for c in COLUMNS) + " |")
    out.append("|---|" + "---:|" * len(COLUMNS))
    for n, d in OTHERS:
        out.append(f"| {n} | " + " | ".join(f"{RUE[c[0]] / d[c[0]]:.2f}x" for c in COLUMNS) + " |")
    return "\n".join(out)


def tuned_table():
    cols = [c for c in COLUMNS]
    keymap = {"plain": "plain", "code": "code", "think": "think", "read8k": "read8k_1", "read37k": "read37k"}
    tun = {t[0]: t for t in TUNING}
    head = "| tokens per second | " + " | ".join(c[1] for c in cols) + " |"
    out = [head, "|---|" + "---:|" * len(cols)]
    out.append("| stock card, engine tree of the tuning runs | " + " | ".join(fmt(tun[keymap[c[0]]][2]) for c in cols) + " |")
    out.append("| **tuned card** (memory clock 1,300 MHz, core voltage offset -150 mV) | " + " | ".join(f"**{fmt(tun[keymap[c[0]]][3])}**" for c in cols) + " |")
    out.append("| tuned against stock | " + " | ".join(f"+{pct(tun[keymap[c[0]]][3], tun[keymap[c[0]]][2]):.1f} %" for c in cols) + " |")
    for n, d in OTHERS:
        out.append(f"| tuned card, N times as fast as {n} | " + " | ".join(f"{tun[keymap[c[0]]][3] / d[c[0]]:.2f}x" for c in cols) + " |")
    return "\n".join(out)


BEGIN, END = "<!-- speed-table:begin -->", "<!-- speed-table:end -->"
TBEGIN, TEND = "<!-- tuned-table:begin -->", "<!-- tuned-table:end -->"


def block(text, b, e):
    return f"{b}\n{text}\n{e}"


def check(root):
    s = open(os.path.join(root, "README.md"), encoding="utf-8").read()
    bad = 0
    for text, b, e in ((table(), BEGIN, END), (tuned_table(), TBEGIN, TEND)):
        want = block(text, b, e)
        if want not in s:
            print(f"README.md: the table between {b} and {e} differs from tools/img/chart_data.py")
            bad += 1
    return bad


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    if "--check" in sys.argv:
        sys.exit(1 if check(root) else 0)
    print(block(table(), BEGIN, END))
    print()
    print(block(tuned_table(), TBEGIN, TEND))
