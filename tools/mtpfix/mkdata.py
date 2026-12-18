#!/usr/bin/env python3
"""mkdata.py: from the dump (PREFIX.rec / .seq / .req.tsv of one or more jobs) to the table the fits use.

For every dumped anchor and chain step j whose earlier steps were right (the chain was fed the true text: this is what a round that reaches step j sees),
the head's candidate list is rebuilt on the host: logits = W x over the shortlist (the static 40,960 rows plus every token of the request up to the anchor;
W = the Q6_K output rows of the weights file, x = the act32 head input), top-16 kept. Output (npz): per row
  req, pos, j, truth, eng_tok, eng_margin, eng_l1, eng_l2, cand[16], clog[16], rec (index into the concatenated records), set (0 fit / 1 held out)
  hist: nothing (features that need the text are built from seq in fit.py)

  mkdata.py --model GGUF --static-ids FILE --out data.npz --job NAME=DIR/mtp[:manifest] ... [--limit-rows N] [--check]
"""
import argparse, json, os, sys, time
import numpy as np
from q6k import Gguf

REC = np.dtype([("req", "<i4"), ("pos", "<i4"), ("anchor", "<i4"), ("tok", "<u4", 4), ("margin", "<f4", 4), ("l1", "<f4", 4), ("tok2", "<u4", 4), ("l2", "<f4", 4),
                ("xq", "u1", (4, 2048)), ("xd", "<f4", (4, 64))])
assert REC.itemsize == 9308


def load_job(prefix):
    rec = np.memmap(prefix + ".rec", dtype=REC, mode="r")
    seqs = {}
    raw = np.fromfile(prefix + ".seq", dtype="<i4")
    i = 0
    while i + 2 <= len(raw):
        r, n = int(raw[i]), int(raw[i + 1])
        seqs[r] = raw[i + 2:i + 2 + n].copy()
        i += 2 + n
    first = {}
    for line in open(prefix + ".req.tsv"):
        a, b = line.split()
        first[int(a)] = int(b)
    return rec, seqs, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--static-ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--job", action="append", required=True, help="NAME=PREFIX:MANIFEST (manifest = drive.py output, gives the held-out flag of each request in order)")
    ap.add_argument("--limit-rows", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args()
    t0 = time.time()
    g = Gguf(args.model)
    static = np.array([int(x) for x in open(args.static_ids).read().split()], dtype=np.int64)[:40960]
    print("static ids", len(static), "vocab", g.tensors["output.weight"][0], flush=True)
    Wst = g.q6k_rows("output.weight", static)
    print("static rows dequantised %.1f s" % (time.time() - t0), flush=True)
    static_set = set(static.tolist())
    out = {k: [] for k in ("req", "pos", "j", "truth", "eng_tok", "eng_margin", "eng_l1", "eng_l2", "cand", "clog", "set", "rec", "jobi", "agree")}
    recs_concat_offset = 0
    X_keep = []
    for ji, spec in enumerate(args.job):
        name, rest = spec.split("=", 1)
        prefix, _, manifest = rest.partition(":")
        rec, seqs, first = load_job(prefix)
        man = [json.loads(l) for l in open(manifest)] if manifest else []
        man = [m for m in man if "failed" not in m and not str(m.get("id", "")).startswith("bench-")]
        reqs = sorted(first)
        # request numbers of the dump follow the order of the successful non-bench requests that reached a first round (bench requests come first when present)
        offset = len(reqs) - len(man)
        print(f"job {name}: {len(rec)} records, {len(seqs)} sequences, {len(reqs)} requests, manifest {len(man)} (offset {offset})", flush=True)
        by_req = {}
        for i in range(len(rec)):
            pass
        rq = np.asarray(rec["req"])
        for r in sorted(set(rq.tolist())):
            if r not in seqs:
                continue
            seq = seqs[r]
            idx = np.nonzero(rq == r)[0]
            rr = np.asarray(rec[idx[0]:idx[-1] + 1]) if idx[-1] - idx[0] + 1 == len(idx) else np.asarray(rec[idx])
            mi = reqs.index(r) - offset
            heldout = int(man[mi]["heldout"]) if 0 <= mi < len(man) else 0
            # the ring of the request: tokens of the text up to the anchor that are not in the static list become rows when first seen
            firstpos = {}
            for p, t in enumerate(seq.tolist()):
                if t not in static_set and t not in firstpos:
                    firstpos[t] = p
            ring_tok = np.array(sorted(firstpos), dtype=np.int64)
            ring_pos = np.array([firstpos[t] for t in ring_tok.tolist()], dtype=np.int64)
            Wr = g.q6k_rows("output.weight", ring_tok) if len(ring_tok) else np.zeros((0, 2048), np.float32)
            W = np.concatenate([Wst, Wr], 0)
            ids_all = np.concatenate([static, ring_tok])
            first_all = np.concatenate([np.full(len(static), -1, np.int64), ring_pos])
            # rows to process: step j valid when earlier picks equal the text
            rows = []
            for k in range(len(rr)):
                pos = int(rr["pos"][k])
                if pos < first[r] or pos + 5 > len(seq) or int(seq[pos]) != int(rr["anchor"][k]):
                    continue
                ok = True
                for j in range(4):
                    if pos + 1 + j >= len(seq):
                        break
                    rows.append((k, j))
                    if int(rr["tok"][k][j]) != int(seq[pos + 1 + j]):
                        break
            print(f"  req {r}: {len(rr)} anchors, {len(rows)} rows, heldout {heldout}, ring {len(ring_tok)}", flush=True)
            if not rows:
                continue
            ks = np.array([a for a, b in rows])
            js = np.array([b for a, b in rows])
            for c0 in range(0, len(rows), args.chunk):
                kk, jj = ks[c0:c0 + args.chunk], js[c0:c0 + args.chunk]
                x = rr["xq"][kk, jj].astype(np.int8).astype(np.float32).reshape(-1, 64, 32) * rr["xd"][kk, jj][:, :, None]
                x = x.reshape(-1, 2048)
                lg = x @ W.T
                pos = rr["pos"][kk]
                mask = (first_all[None, :] > pos[:, None]) & (first_all[None, :] >= 0)
                lg[mask] = -np.inf
                part = np.argpartition(-lg, 16, axis=1)[:, :16]
                pl = np.take_along_axis(lg, part, 1)
                order = np.argsort(-pl, axis=1)
                part = np.take_along_axis(part, order, 1)
                pl = np.take_along_axis(pl, order, 1)
                cand = ids_all[part]
                eng = rr["tok"][kk, jj]
                out["req"].append(np.full(len(kk), r, np.int32))
                out["pos"].append(pos.astype(np.int32))
                out["j"].append(jj.astype(np.int8))
                out["truth"].append(seq[pos + 1 + jj].astype(np.int32))
                out["eng_tok"].append(eng.astype(np.int32))
                out["eng_margin"].append(rr["margin"][kk, jj])
                out["eng_l1"].append(rr["l1"][kk, jj])
                out["eng_l2"].append(rr["l2"][kk, jj])
                out["cand"].append(cand.astype(np.int32))
                out["clog"].append(pl.astype(np.float32))
                out["set"].append(np.full(len(kk), heldout, np.int8))
                out["rec"].append(((idx[0] + kk) + recs_concat_offset).astype(np.int64))
                out["jobi"].append(np.full(len(kk), ji, np.int8))
                out["agree"].append((cand[:, 0] == eng).astype(np.int8))
                X_keep.append(x.astype(np.float16))
            if args.limit_rows and sum(len(a) for a in out["req"]) >= args.limit_rows:
                break
        recs_concat_offset += len(rec)
    res = {k: np.concatenate(v) for k, v in out.items() if v}
    res["x"] = np.concatenate(X_keep) if X_keep else np.zeros((0, 2048), np.float16)
    np.savez(args.out, **res)
    n = len(res["req"])
    same = res["agree"] == 1
    dl = np.abs(res["clog"][same, 0] - res["eng_l1"][same])
    print(f"host logit vs the card's logit of its pick (rows where they pick the same token): median abs diff {np.median(dl):.2e}, max {dl.max():.2e}; logit scale: median top-1 {np.median(res['eng_l1']):.2f}", flush=True)
    print(f"{n} rows, {int(res['set'].sum())} held out; host top-1 == engine pick in {100 * res['agree'].mean():.3f} %; truth in top-16 in {100 * np.mean((res['cand'] == res['truth'][:, None]).any(1)):.1f} %; {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
