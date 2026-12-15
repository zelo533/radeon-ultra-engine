#!/usr/bin/env python3
"""Writes docs/img/vs-strata-{light,dark}.svg: this engine against Strata 0.1.79 on the stock card and on the tuned card
(docs/CARD-TUNING.md). Numbers: tools/img/chart_data.py. Run from the repository root; `--check` compares with the files."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chart_data as D  # noqa: E402

THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", stock="#257de0", tuned="#f47230", axis="#d9d9d9"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", stock="#338ced", tuned="#e76624", axis="#3a3a3a"),
}
W, PAD, BX, BARMAX = 780, 28, 310, 300
ROWH, TOP = 52, 160
ROWS = [("plain", "Plain decode", "in-process benchmark"), ("code", "Code, with drafting", ""), ("think", "Thinking text, with drafting", ""),
        ("read8k_1", "Reading a 7,810-token prompt", "first request"), ("read37k", "Reading a 37,224-token prompt", "first request")]


def svg(theme):
    c = THEMES[theme]
    tun = {t[0]: t for t in D.TUNING}
    gains = []
    for key, _, _ in ROWS:
        s = D.STRATA_TUNING[key]
        gains.append((D.pct(tun[key][2], s), D.pct(tun[key][3], s)))
    gmax = max(g[1] for g in gains)
    H = TOP + len(ROWS) * ROWH + 120
    desc = "Tokens per second on a Radeon RX 7900 XT with Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_S. " + "; ".join(
        f"{t}: Strata {D.fmt(D.STRATA_TUNING[k])}, this engine {D.fmt(tun[k][2])} on the stock card ({g[0]:.0f} percent over Strata) and {D.fmt(tun[k][3])} on the tuned card ({g[1]:.0f} percent over Strata)"
        for (k, t, _), g in zip(ROWS, gains)) + "."
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d" '
         'font-family="system-ui, -apple-system, \'Segoe UI\', Helvetica, Arial, sans-serif">',
         '<title id="t">Radeon Ultra Engine against Strata on the same card and model file, stock and tuned card</title>',
         f'<desc id="d">{desc}</desc>',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["surface"]}"/>',
         f'<text x="{PAD}" y="40" font-size="19" font-weight="600" fill="{c["ink"]}">Against Strata, stock card and tuned card</text>',
         f'<text x="{PAD}" y="63" font-size="13" fill="{c["ink2"]}">Radeon RX 7900 XT · Qwen4-35B-A3B Uncensored GSQ-RCO IQ3_S · gain over Strata 0.1.79 in percent</text>',
         f'<text x="{PAD}" y="82" font-size="13" fill="{c["ink2"]}">Tokens per second: Strata, then this engine on the stock card, then on the tuned card.</text>',
         f'<rect x="{PAD}" y="102" width="12" height="12" rx="3" fill="{c["stock"]}"/>',
         f'<text x="{PAD + 18}" y="112.5" font-size="13" fill="{c["ink"]}">this engine, stock card (the gain label before the arrow)</text>',
         f'<rect x="{PAD}" y="122" width="12" height="12" rx="3" fill="{c["tuned"]}"/>',
         f'<text x="{PAD + 18}" y="132.5" font-size="13" fill="{c["ink"]}">added by card tuning: memory clock 1,300 MHz, core voltage -150 mV (the label after it)</text>',
         f'<line x1="{BX}" y1="{TOP - 14}" x2="{BX}" y2="{TOP + len(ROWS) * ROWH - 14}" stroke="{c["axis"]}" stroke-width="1"/>']
    for i, ((key, title, note), (g0, g1)) in enumerate(zip(ROWS, gains)):
        y = TOP + i * ROWH
        s, a, b = D.STRATA_TUNING[key], tun[key][2], tun[key][3]
        k = BARMAX / gmax
        w0, w1 = g0 * k, (g1 - g0) * k
        o.append(f'<text x="{PAD}" y="{y + 1}" font-size="14" fill="{c["ink"]}">{title}</text>')
        o.append(f'<text x="{PAD}" y="{y + 18}" font-size="12" fill="{c["ink2"]}">{D.fmt(s)} → {D.fmt(a)} → {D.fmt(b)}{(" · " + note) if note else ""}</text>')
        o.append(f'<rect x="{BX}" y="{y - 11}" width="{w0:.1f}" height="16" fill="{c["stock"]}"/>')
        o.append(f'<path d="M{BX + w0 + 2:.1f},{y - 11} h{w1 - 2 - 4:.1f} a4,4 0 0 1 4,4 v8 a4,4 0 0 1 -4,4 h-{w1 - 2 - 4:.1f} z" fill="{c["tuned"]}"/>')
        o.append(f'<text x="{BX + w0 + w1 + 12:.1f}" y="{y + 2}" font-size="15" font-weight="600" fill="{c["ink"]}">+{g0:.0f} % → +{g1:.0f} %</text>')
    fy = TOP + len(ROWS) * ROWH + 10
    notes = ["Strata 0.1.79, measured 2026-12-12 on the stock card as served: DFlash2 drafter, reading chunk 32,768.",
             "Strata decode: mean of two rounds on two starts; reading: best of several starts, first request.",
             "This engine (tree of the card-tuning runs, 2026-12-14): decode --draft auto, plain decode from the in-process",
             "benchmark; reading --draft none, first request, client side. Strata is a general engine for many models and cards.",
             "Card tuning would help Strata too; that was not measured. All runs: docs/BENCHMARKS.md, docs/CARD-TUNING.md"]
    for k2, t in enumerate(notes):
        o.append(f'<text x="{PAD}" y="{fy + k2 * 17}" font-size="12" fill="{c["ink2"]}">{t}</text>')
    o.append('</svg>')
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    bad = 0
    for t in THEMES:
        path = f"{root}/docs/img/vs-strata-{t}.svg"
        if "--check" in sys.argv:
            if not os.path.exists(path) or open(path).read() != svg(t):
                print("differs:", path)
                bad += 1
        else:
            open(path, "w").write(svg(t))
            print("wrote", path)
    sys.exit(1 if bad else 0)
