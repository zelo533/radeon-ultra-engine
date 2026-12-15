#!/usr/bin/env python3
"""Writes docs/img/engine-comparison-{light,dark}.svg: this engine against the other engines measured on the same
card and model file. The numbers are in tools/img/chart_data.py (the table of README.md comes from the same place).
Run from the repository root; `--check` compares the files on disk with what this script would write."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chart_data as D  # noqa: E402

THEMES = {  # the validated palette of the project's charts; the greys of the bars are lifted to 3:1 against the surface
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", accent="#257de0", rest="#8a8a8a", axis="#d9d9d9"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", accent="#338ced", rest="#7a7a7a", axis="#3a3a3a"),
}
W, PAD, COLW = 560, 28, 504
NAMEW, BARMAX, ROWH, BARH = 140, 214, 24, 13
TOP, PANELH = 176, 168


def bar(x, y, w, h, fill):
    w = max(w, 5.0)
    return f'<path d="M{x},{y} h{w - 4:.1f} a4,4 0 0 1 4,4 v{h - 8} a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" fill="{fill}"/>'


def svg(theme):
    c = THEMES[theme]
    n = len(D.COLUMNS)
    H = TOP + n * PANELH + 100
    desc = []
    for key, _, title, note in D.COLUMNS:
        rows = D.ranked(key)
        gain = round(D.pct(D.RUE[key], D.next_fastest(key)))
        desc.append(f"{title} ({note}), tokens per second: " + ", ".join(f"{nm} {D.fmt(v)}" for nm, v in rows) + f"; this engine is {gain} percent ahead of the next engine.")
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
           'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
           '<title id="t">Radeon Ultra Engine against four other engines on the same card and model file</title>',
           '<desc id="d">Radeon RX 7900 XT, Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_S, stock clock and voltage, 253 W power cap, greedy decoding. ' + " ".join(desc) + '</desc>',
           f'<rect width="{W}" height="{H}" rx="12" fill="{c["surface"]}"/>',
           f'<text x="{PAD}" y="40" font-size="19" font-weight="600" fill="{c["ink"]}">One card, one model file, five engines</text>',
           f'<text x="{PAD}" y="64" font-size="13" fill="{c["ink2"]}">Tokens per second, higher is better · Radeon RX 7900 XT · Qwen4-35B-A3B</text>',
           f'<text x="{PAD}" y="82" font-size="13" fill="{c["ink2"]}">Uncensored GSQ-RCO IQ3_S (3-bit) · stock clock and voltage · greedy</text>',
           f'<text x="{PAD}" y="106" font-size="13" fill="{c["ink2"]}">Blue: this engine. Grey: the other engines, each with this engine\'s</text>',
           f'<text x="{PAD}" y="124" font-size="13" fill="{c["ink2"]}">speed as a multiple of theirs (1.50x = one and a half times as fast).</text>',
           f'<text x="{PAD}" y="142" font-size="13" fill="{c["ink2"]}">The percentage is this engine against the next fastest in that column.</text>']
    for i, (key, _, title, note) in enumerate(D.COLUMNS):
        rows = D.ranked(key)
        y0 = TOP + i * PANELH
        gain = round(D.pct(D.RUE[key], D.next_fastest(key)))
        out.append(f'<text x="{PAD}" y="{y0}" font-size="14.5" font-weight="600" fill="{c["ink"]}">{title}'
                   f'<tspan dx="8" font-weight="400" fill="{c["ink2"]}" font-size="12.5">{note}</tspan></text>')
        out.append(f'<text x="{PAD + COLW}" y="{y0}" font-size="16" font-weight="600" text-anchor="end" fill="{c["ink"]}">+{gain} %</text>')
        bx = PAD + NAMEW
        out.append(f'<line x1="{bx}" y1="{y0 + 12}" x2="{bx}" y2="{y0 + 12 + 5 * ROWH + 2}" stroke="{c["axis"]}" stroke-width="1"/>')
        vmax = rows[0][1]
        for r, (name, v) in enumerate(rows):
            y = y0 + 18 + r * ROWH
            first = name == D.THIS
            w = BARMAX * v / vmax
            wt = ' font-weight="600"' if first else ""
            out.append(f'<text x="{PAD}" y="{y + 11}" font-size="13"{wt} fill="{c["ink"] if first else c["ink2"]}">{name}</text>')
            out.append(bar(bx, y, w, BARH, c["accent"] if first else c["rest"]))
            label = D.fmt(v) if first else f'{D.fmt(v)}  <tspan fill="{c["ink2"]}">{D.RUE[key] / v:.2f}x</tspan>'.replace("x<", "x<")
            out.append(f'<text x="{bx + w + 8:.1f}" y="{y + 11}" font-size="13"{wt} fill="{c["ink"]}">{label}</text>')
    fy = TOP + n * PANELH - 14
    notes = ["Each engine's best measured value per column; for this engine the lower",
             "end of its measured range (decode) or its first request (reading).",
             "Citron 37K: batch forced to 4,096 (2,943 at its default). Strata reading:",
             "chunk 32,768 (about 2,000 at its default). The other engines were measured",
             "on 2026-12-12, this engine (v1.0.0, through rue serve) on 2026-12-14.",
             "Versions, patches and every table: docs/BENCHMARKS.md"]
    for k, t in enumerate(notes):
        out.append(f'<text x="{PAD}" y="{fy + k * 17}" font-size="12" fill="{c["ink2"]}">{t}</text>')
    out.append('</svg>')
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    bad = 0
    for t in THEMES:
        path = f"{root}/docs/img/engine-comparison-{t}.svg"
        if "--check" in sys.argv:
            if not os.path.exists(path) or open(path).read() != svg(t):
                print("differs:", path)
                bad += 1
        else:
            open(path, "w").write(svg(t))
            print("wrote", path)
    sys.exit(1 if bad else 0)
