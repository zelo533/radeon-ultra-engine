#!/usr/bin/env python3
"""Writes docs/img/card-tuning-gains-{light,dark}.svg: the tuned card against the stock card (docs/CARD-TUNING.md).
Numbers: tools/img/chart_data.py. Run from the repository root; `--check` compares with the files."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chart_data as D  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", accent="#257de0", axis="#d9d9d9"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", accent="#338ced", axis="#3a3a3a"),
}
W, PAD, BX, BARMAX = 780, 28, 370, 290
ROWH, TOP = 48, 150


def svg(theme):
    c = THEMES[theme]
    rows = D.TUNING
    gains = [D.pct(t, s) for _, _, s, t in rows]
    gmax = max(gains)
    H = TOP + len(rows) * ROWH + 72
    desc = "Radeon RX 7900 XT, Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_S, memory clock 1,300 MHz and core voltage offset -150 mV against the stock card, same answers. " + "; ".join(
        f"{lab}: {D.fmt(s)} to {D.fmt(t)} tokens per second, plus {g:.1f} percent" for (_, lab, s, t), g in zip(rows, gains)) + "."
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
         'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
         '<title id="t">Tuned card against stock: gain per kind of work</title>',
         f'<desc id="d">{desc}</desc>',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["surface"]}"/>',
         f'<text x="{PAD}" y="40" font-size="19" font-weight="600" fill="{c["ink"]}">Tuned card against stock: same answers, more tokens per second</text>',
         f'<text x="{PAD}" y="63" font-size="13" fill="{c["ink2"]}">Radeon RX 7900 XT · Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_S (3-bit) · one card, 2026-12-14</text>',
         f'<text x="{PAD}" y="82" font-size="13" fill="{c["ink2"]}">Memory clock 1,300 MHz and core voltage offset -150 mV, against the stock card at the same 253 W cap.</text>',
         f'<text x="{PAD}" y="101" font-size="13" fill="{c["ink2"]}">Tokens per second, stock → tuned. Plain decode is the in-process benchmark.</text>',
         f'<line x1="{BX}" y1="{TOP - 24}" x2="{BX}" y2="{TOP + len(rows) * ROWH - 24}" stroke="{c["axis"]}" stroke-width="1"/>']
    for i, ((key, lab, s, t), g) in enumerate(zip(rows, gains)):
        y = TOP + i * ROWH
        w = max(BARMAX * g / gmax, 5.0)
        o.append(f'<text x="{PAD}" y="{y}" font-size="14" fill="{c["ink"]}">{lab}</text>')
        o.append(f'<text x="{PAD}" y="{y + 17}" font-size="12" fill="{c["ink2"]}">{D.fmt(s)} → {D.fmt(t)}</text>')
        o.append(f'<path d="M{BX},{y - 12} h{w - 4:.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-{w - 4:.1f} z" fill="{c["accent"]}"/>')
        o.append(f'<text x="{BX + w + 12:.1f}" y="{y + 1}" font-size="15" font-weight="600" fill="{c["ink"]}">+{g:.1f} %</text>')
    fy = TOP + len(rows) * ROWH - 4
    for k, tx in enumerate(["Every answer is identical to the stock card's. Measured with this engine and this model only;",
                            "another card stops at other values. Method and all runs: docs/CARD-TUNING.md"]):
        o.append(f'<text x="{PAD}" y="{fy + k * 17}" font-size="12" fill="{c["ink2"]}">{tx}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    bad = 0
    for t in THEMES:
        path = f"{root}/docs/img/card-tuning-gains-{t}.svg"
        if "--check" in sys.argv:
            if not os.path.exists(path) or open(path).read() != svg(t):
                print("differs:", path)
                bad += 1
        else:
            open(path, "w").write(svg(t))
            print("wrote", path)
    sys.exit(1 if bad else 0)
