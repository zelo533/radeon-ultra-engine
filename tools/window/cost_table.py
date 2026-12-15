#!/usr/bin/env python3
"""Builds the policy's cost table (src/draft/README-policy.md, "Cost table (JSON)") from the cost files of `rue-wintest --mode cost --json`.

usage: cost_table.py OUT.json band0.json [band1.json [roundtest-parts.json]]
  band0 = measured at < 2K tokens of context, band1 = measured at 2-16K (the 8K run); bands 2 and 3 repeat band 1 (not measured).
  verify_ms[band][W-1] = GPU time of a pass of W rows when the previous window's rows were ALL accepted (replay of W rows: the dearest case)
  parts.json (optional) = the `.parts.json` that `rue-roundtest --mode cost --out X` writes: the measured MTP drafter costs (catch-up per round + the fixed part of a chain = draft_fixed_ms, one
  chain step = draft_step_ms), in the policy's table; without it the table has no drafter costs.
  widths 9..32 are extrapolated linearly from the slope of W = 4..8 (rue-wintest builds exact widths 1..8 only; WindowVerifier::max_rows() never offers more): do not trust them.
"""
import json, sys

def row(c, key="gpu_all_accepted_ms"):
    v = list(c[key])
    slope = (v[7] - v[3]) / 4.0
    out = v[:]
    for w in range(9, 33):
        out.append(v[7] + slope * (w - 8))
    return [round(x, 4) for x in out]

out, b0 = sys.argv[1], json.load(open(sys.argv[2]))
b1 = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else b0
parts = json.load(open(sys.argv[4])) if len(sys.argv) > 4 else None
gaps = sorted(w - g for c in (b0, b1) for w, g in zip(c["wall_all_accepted_ms"], c["gpu_all_accepted_ms"]))
host = max(0.0, gaps[len(gaps) // 2])      # median host time of a pass (rows + re-record + submit + fence), ms
tab = {
    "name": "rue window verifier, measured %s (RX 7900 XT, greedy, the rows of the previous window all accepted)" % __import__("datetime").date.today(),
    "host_ms": round(host, 4),
    "verify_ms": [row(b0), row(b1), row(b1), row(b1)],
    "note": "widths 1..8 measured; 9..32 extrapolated (not built); bands 2-3 repeat band 1 (not measured); draft costs are not part of this table",
}
if parts:
    tab["draft_fixed_ms"] = [round((parts["mtp_commit_us"] + parts["mtp_chain_fixed_us"]) / 1000.0, 4), 0, 0]
    tab["draft_step_ms"] = [round(parts["mtp_chain_step_us"] / 1000.0, 4), 0, 0]
    tab["note"] = tab["note"].replace("draft costs are not part of this table", "MTP draft costs from rue-roundtest --mode cost (window verifier)")
json.dump(tab, open(out, "w"), indent=1)
print("wrote", out)
