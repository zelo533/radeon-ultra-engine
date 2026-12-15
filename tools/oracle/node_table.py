#!/usr/bin/env python3
"""node_table.py INDEX.tsv POS [--md]: the graph nodes of one single-token decode, grouped by block kind.

Reads the index.tsv written by oracle_acts, takes the rows of position POS (all rows of a position are one decode
graph, in execution order), cuts them into the prologue, one segment per layer (a layer ends at its `l_last-L`
node) and the epilogue, normalises layer numbers (`-12` -> `-L`, `blk.12.` -> `blk.L.`, `node_123` -> `node_#`),
and prints every distinct layer signature once with the layers that share it.
"""
import re, sys, collections

idx_path, pos = sys.argv[1], int(sys.argv[2])
rows = []
with open(idx_path) as f:
    hdr = f.readline().rstrip("\n").split("\t")
    for line in f:
        c = line.rstrip("\n").split("\t")
        if int(c[0]) == pos:
            rows.append(dict(zip(hdr, c)))
if not rows:
    sys.exit("no rows for position %d" % pos)

def norm(s, L=None):
    s = re.sub(r"blk\.\d+\.", "blk.L.", s)
    s = re.sub(r"node_\d+", "node_#", s)
    s = re.sub(r"leaf_\d+", "leaf_#", s)
    def rep(m):
        v = int(m.group(1))
        if L is None or v == L: return "-L"
        if v == L - 1: return "-(L-1)"
        return "-" + m.group(1)
    s = re.sub(r"-(\d+)\b", rep, s)
    s = re.sub(r"_l(\d+)\b", lambda m: "_l" + rep(m)[1:] if rep(m)[0] == "-" else m.group(0), s)
    return s

# --- segmentation by l_last-L
segs = []            # (label, rows)
cur = []
layer = None
for r in rows:
    cur.append(r)
    m = re.fullmatch(r"l_last-(\d+)", r["name"])
    if m:
        segs.append(("layer %d" % int(m.group(1)), cur)); cur = []
# first segment contains the prologue + layer 0: split at hc_init
first_label, first = segs[0]
k = next(i for i, r in enumerate(first) if r["name"] == "hc_init")
prologue, layer0 = first[:k + 1], first[k + 1:]
segs[0] = (first_label, layer0)
epilogue = cur

def sig(rs, L):
    out = []
    for r in rs:
        srcs = ";".join(norm(x, L) for x in r["srcs"].split(";"))
        out.append((norm(r["name"], L), r["op"], r["shape"], r["dtype"], srcs))
    return tuple(out)

kinds = collections.OrderedDict()
for label, rs in segs:
    L = int(label.split()[1])
    kinds.setdefault(sig(rs, L), []).append(L)

def table(title, sg, note=""):
    print("\n#### %s%s\n" % (title, note))
    print("| # | name | op | shape (ne0 x ne1 x ne2 x ne3) | dtype | sources |")
    print("|---|------|----|-------------------------------|-------|---------|")
    for i, (n, op, sh, dt, sr) in enumerate(sg):
        print("| %d | `%s` | %s | %s | %s | %s |" % (i, n, op, sh, dt, "`" + sr.replace(";", "`, `") + "`" if sr != "-" else "-"))

def has(sg, word):
    return any(word in r[0] for r in sg)

import difflib
print("Graph of one single-token decode at position %d: %d nodes (graph inputs included as rows with note graph_input)." % (pos, len(rows)))
print("Layer kinds found by signature: %d" % len(kinds))
for s_, layers in kinds.items():
    print("- layers %s: %d nodes" % (",".join(map(str, layers)), len(s_)))

table("Prologue (before layer 0)", sig(prologue, None))

# the most common signature of each family is printed in full, the others only as a difference
fam = {"linear-attention (GDN) layer": [], "full-attention (QSA) layer": []}
for s_, layers in kinds.items():
    fam["full-attention (QSA) layer" if has(s_, "indexer_") else "linear-attention (GDN) layer"].append((s_, layers))
for name, lst in fam.items():
    if not lst: continue
    lst.sort(key=lambda t: -len(t[1]))
    base, blayers = lst[0]
    table("%s, as in layers %s" % (name, ",".join(map(str, blayers))), base, "  (%d nodes)" % len(base))
    for s_, layers in lst[1:]:
        print("\n#### Layers %s: difference from the table above\n" % ",".join(map(str, layers)))
        sm = difflib.SequenceMatcher(a=base, b=s_, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal": continue
            print("- %s: base rows %d..%d -> these rows:" % (tag, i1, i2 - 1))
            for r in s_[j1:j2]:
                print("  - `%s` | %s | %s | %s | sources %s" % (r[0], r[1], r[2], r[3], r[4]))
table("Epilogue (after the last layer)", sig(epilogue, None))
