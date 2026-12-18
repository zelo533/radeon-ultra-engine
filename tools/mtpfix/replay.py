#!/usr/bin/env python3
"""replay.py: projected thinking speed of a correction, by the engine's own policy code (rue-policy-replay) on the held-out requests.

  replay.py --data data.npz --job NAME=PREFIX ... --scores scores.npz --methods stock,bias,rerank32 --replay BUILD/src/draft/rue-policy-replay --work DIR
            [--variants adaptive-mtp-gate,mtp-d3-gate] [--cost-args '--scenario b'] [--conf-edges ...]

For every held-out request the trace of the chain (tokens t, margins m, confidence p = 1 - exp(-m / 2) as the engine computes it) is written for the stock head and for each method;
the replay walks the real text with the real policy. A method changes only the pick of a step; steps after a step the card's chain got wrong were not fed the true text, so where a method
is right at a step the card was wrong at, the next steps are filled in by a Bernoulli draw with the method's conditional hit rate of that step on the fit prompts (stated in the notes).
Result: tokens per second of each variant, summed over the held-out requests (total tokens / total time), per request ratios and their spread.
"""
import argparse, json, math, os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mkdata import load_job
from fitlib import Data, request_bootstrap


def det_uniform(a, b, c):
    x = (a * 0x9E3779B97F4A7C15 + b * 0xBF58476D1CE4E5B9 + c * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 31
    x = (x * 0xD6E8FEB86659FD93) & 0xFFFFFFFFFFFFFFFF
    x ^= x >> 29
    return (x & 0xFFFFFFFF) / 4294967296.0


def conf_of(m):
    return 1.0 - math.exp(-max(m, 0.0) / 2.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--job", action="append", required=True)
    ap.add_argument("--scores", default="")
    ap.add_argument("--methods", default="stock")
    ap.add_argument("--replay", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--variants", default="adaptive-mtp-gate,mtp-d3-gate")
    ap.add_argument("--cost-args", default="")
    ap.add_argument("--sets", default="1", help="1 = held-out requests, 0 = fit requests")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    os.makedirs(args.work, exist_ok=True)
    jobs = []
    seqs = {}
    for ji, spec in enumerate(args.job):
        name, rest = spec.split("=", 1)
        prefix = rest.partition(":")[0]
        rec, sq, first = load_job(prefix)
        jobs.append((rec, sq, first))
        for r, s in sq.items():
            seqs[(ji, r)] = s
    D = Data(args.data, seqs)
    scores = dict(np.load(args.scores)) if args.scores else {}
    want_set = int(args.sets)
    rows_of = {}
    for i in range(D.n):
        rows_of.setdefault((int(D.jobi[i]), int(D.req[i]), int(D.d["pos"][i])), {})[int(D.j[i])] = i
    methods = args.methods.split(",")
    # hit rate of a method per step on the fit rows (for the filled-in steps) and the median margin of hits per step
    rates, med_margin = {}, {}
    pick_of = {}
    for me in methods:
        if me == "stock":
            pick_of[me] = (D.d["eng_tok"].astype(np.int64), D.d["eng_margin"].astype(np.float64))
        else:
            sc = scores[me]
            top2 = np.sort(sc, 1)[:, -2:]
            idx = sc.argmax(1)
            pick_of[me] = (D.cand[np.arange(D.n), idx].astype(np.int64), (top2[:, 1] - top2[:, 0]).astype(np.float64))
        hit = pick_of[me][0] == D.truth
        rates[me] = [float(hit[(D.set == 0) & (D.j == k)].mean()) if ((D.set == 0) & (D.j == k)).any() else 0.5 for k in range(4)]
        med_margin[me] = [float(np.median(pick_of[me][1][(D.set == 0) & (D.j == k) & hit])) if ((D.set == 0) & (D.j == k) & hit).any() else 2.0 for k in range(4)]
    reqs = sorted({(int(a), int(b)) for a, b, s in zip(D.jobi, D.req, D.set) if s == want_set})
    print(f"{len(reqs)} requests of set {want_set}; fit hit rates by step: " + "; ".join(f"{me} " + " ".join(f"{x:.3f}" for x in rates[me]) for me in methods), flush=True)
    recpos = {}
    for ji, (rec, sq, first) in enumerate(jobs):
        rq, rp = np.asarray(rec["req"]), np.asarray(rec["pos"])
        for i in range(len(rec)):
            recpos[(ji, int(rq[i]), int(rp[i]))] = i
    results = {me: {} for me in methods}
    filled = {me: [0, 0] for me in methods}
    for (ji, r) in reqs:
        rec, sq, first = jobs[ji]
        seq = sq[r]
        P = first[r] + 1
        gen = {"prompt_ids": seq[:P].tolist(), "generated_ids": seq[P:].tolist()}
        gpath = os.path.join(args.work, f"gen_{ji}_{r}.json")
        json.dump(gen, open(gpath, "w"))
        for me in methods:
            tpath = os.path.join(args.work, f"tr_{me}_{ji}_{r}.jsonl")
            with open(tpath, "w") as f:
                for a in range(P - 1, len(seq) - 1):
                    if (ji, r, a) not in rows_of:
                        continue
                    rw = rows_of[(ji, r, a)]
                    toks, ms = [], []
                    ok = True       # the method's prefix so far equals the text
                    stock_ok = True
                    for k in range(4):
                        truth = int(seq[a + 1 + k]) if a + 1 + k < len(seq) else -2
                        if me == "stock":      # the card's own chain, also after its first miss
                            rr = jobs[ji][0][recpos[(ji, r, a)]]
                            t, m = int(rr["tok"][k]), float(rr["margin"][k])
                        elif k in rw:
                            i = rw[k]
                            t, m = int(pick_of[me][0][i]), float(pick_of[me][1][i])
                        elif ok:
                            # the card's chain was wrong before this step; this method was not: fill in
                            filled[me][1] += 1
                            if det_uniform(ji * 100000 + r, a, k) < rates[me][k]:
                                t, m = truth, med_margin[me][k]
                                filled[me][0] += 1
                            else:
                                t, m = -1, 0.5
                        else:
                            t, m = -1, 0.5
                        toks.append(t)
                        ms.append(m)
                        if t != truth:
                            ok = False
                    f.write(json.dumps({"a": a, "t": toks, "p": [round(conf_of(m), 5) for m in ms], "m": [round(m, 4) for m in ms]}) + "\n")
            jpath = os.path.join(args.work, f"res_{me}_{ji}_{r}.json")
            cmd = [args.replay, "--seq", gpath, "--name", f"{me}-{ji}-{r}", "--regime", "think", "--mtp", tpath, "--variants", args.variants, "--json", jpath] + args.cost_args.split()
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
            results[me][(ji, r)] = (json.load(open(jpath)), len(seq) - P)
    out = {}
    variants = args.variants.split(",")
    for v in variants:
        out[v] = {}
        for me in methods:
            tot_tok, tot_t = 0.0, 0.0
            for key, (res, ntok) in results[me].items():
                tps = [x["tps"] for x in res["results"] if x["variant"] == v][0]
                tot_tok += ntok
                tot_t += ntok / tps
            out[v][me] = tot_tok / tot_t
        base = out[v]["stock"] if "stock" in out[v] else None
        line = f"{v:20s} " + "  ".join(f"{me} {out[v][me]:.1f}" + (f" ({100 * (out[v][me] / base - 1):+.2f} %)" if base and me != "stock" else "") for me in methods)
        print(line, flush=True)
        if base:
            for me in methods:
                if me == "stock":
                    continue
                ratios = []
                for key in results[me]:
                    a = [x["tps"] for x in results[me][key][0]["results"] if x["variant"] == v][0]
                    b = [x["tps"] for x in results["stock"][key][0]["results"] if x["variant"] == v][0]
                    ratios.append(a / b - 1)
                m, lo, hi = request_bootstrap(ratios)
                out[v][me + "_per_request_gain"] = {"mean": m, "ci95": [lo, hi], "n": len(ratios)}
                print(f"    {me}: per-request gain {100 * m:+.2f} % (95 % interval {100 * lo:+.2f} .. {100 * hi:+.2f} %, {len(ratios)} requests)", flush=True)
    out["filled_steps"] = {me: filled[me] for me in methods}
    print("filled-in steps (hit, total):", out["filled_steps"])
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
