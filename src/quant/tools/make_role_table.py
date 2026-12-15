#!/usr/bin/env python3
# Builds the tensor-role tables of docs/FORMATS.md from the real tensor table of the model file.
#   make_role_table.py docs/data/qwen4-tensors.tsv docs/FORMATS.md
# (rue-gguf tensors $RUE_MODEL gives the same names, shapes, types, byte sizes and offsets, without the n_elements column; the TSV in docs/data/ was checked against it, see FORMATS.md)
# Rewrites the text between the markers  <!-- BEGIN GENERATED: roles -->  and  <!-- END GENERATED: roles -->.
import collections, re, sys

tsv, doc = sys.argv[1], sys.argv[2]
rows = [l.rstrip("\n").split("\t") for l in open(tsv)][1:]
BLOCK_ELEMS = {"F32": 1, "BF16": 1, "Q8_0": 32}
EXPERTS, USED = 256, 8

def be(t):
    return BLOCK_ELEMS.get(t, 256)

BLOCK_BYTES = {"F32": 4, "BF16": 2, "Q8_0": 34, "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "IQ4_XS": 136, "IQ3_S": 110,
               "IQ3_XXS": 98, "IQ2_S": 82, "IQ2_XS": 74, "IQ2_XXS": 66, "IQ1_M": 56}

GDN = [i for i in range(39) if i % 4 != 3]

def fmt_layers(ls):
    ls = sorted(ls)
    if ls == GDN:
        return "GDN layers (0..38, i %% 4 != 3)".replace("%%", "%")
    if len(ls) == 1:
        return str(ls[0])
    gaps = {b - a for a, b in zip(ls, ls[1:])}
    if len(gaps) == 1 and len(ls) > 3:
        g = gaps.pop()
        return "%d..%d" % (ls[0], ls[-1]) if g == 1 else "%d..%d step %d" % (ls[0], ls[-1], g)
    out, i = [], 0
    while i < len(ls):
        j = i
        while j + 1 < len(ls) and ls[j + 1] == ls[j] + 1:
            j += 1
        out.append(str(ls[i]) if i == j else ("%d-%d" % (ls[i], ls[j]) if j > i + 1 else "%d,%d" % (ls[i], ls[j])))
        i = j + 1
    return ",".join(out)

def human(n):
    n = float(n)
    for u in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024 or u == "GiB":
            return ("%d %s" % (n, u)) if u == "B" else ("%.1f %s" % (n, u) if n < 100 else "%.0f %s" % (n, u))
        n /= 1024

groups = collections.OrderedDict()
for name, shape, typ, ne, nb, off in rows:
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    layer = int(m.group(1)) if m else None
    role = ("blk.N." + m.group(2)) if m else name
    mtp = layer == 40
    key = (role, shape, typ, mtp)
    groups.setdefault(key, []).append((layer, int(nb)))

def read_per_tensor(role, shape, nbytes):
    if "_exps" in role:
        return nbytes * USED // EXPERTS
    if role == "token_embd.weight":
        dims = [int(x) for x in shape.split("x")]
        return nbytes // dims[1]   # one row per token
    return nbytes

lines = []
lines.append("| role (name) | shape (file order) | type | layers (blk.N) | tensors | bytes/tensor | read/token/tensor | read/token total | note |")
lines.append("|---|---|---|---|---:|---:|---:|---:|---|")
total_read = 0
mtp_bytes = 0
total_bytes = 0
for (role, shape, typ, mtp), items in groups.items():
    layers = [l for l, _ in items if l is not None]
    nbytes = items[0][1]
    assert all(b == nbytes for _, b in items)
    r = 0 if mtp else read_per_tensor(role, shape, nbytes)
    n = len(items)
    total_read += r * n
    total_bytes += nbytes * n
    if mtp:
        mtp_bytes += nbytes * n
    note = []
    if mtp:
        note.append("MTP head only")
    if "_exps" in role:
        note.append("8 of 256 experts")
    if role == "token_embd.weight":
        note.append("one row per token")
    if role == "output.weight":
        note.append("whole lm head per token")
    if "indexer" in role:
        note.append("needed only beyond 2051 tokens")
    lines.append("| `%s` | %s | %s | %s | %d | %d (%s) | %s | %s | %s |" % (
        role, shape.replace("x", " x "), typ, fmt_layers(layers) if layers else "-", n, nbytes, human(nbytes),
        ("%d (%s)" % (r, human(r))) if not mtp else "0", human(r * n) if r * n else "0", "; ".join(note)))
roles_table = "\n".join(lines)

# (type, K, rows) combinations: what the kernels will see
combo = collections.OrderedDict()
for (role, shape, typ, mtp), items in groups.items():
    dims = [int(x) for x in shape.split("x")]
    if typ in ("F32",) and len(dims) == 1:
        continue
    K = dims[0]
    rowsn = 1
    for d in dims[1:]:
        rowsn *= d
    experts = EXPERTS if "_exps" in role else 1
    rows_per = rowsn // experts
    nbytes = items[0][1]
    r = 0 if mtp else read_per_tensor(role, shape, nbytes)
    k = (typ, K, rows_per, experts)
    d = combo.setdefault(k, {"n": 0, "n_mtp": 0, "read": 0, "roles": set()})
    if mtp:
        d["n_mtp"] += len(items)
    else:
        d["n"] += len(items)
    d["read"] += r * len(items)
    d["roles"].add(re.sub(r"^blk\.N\.", "", role).replace(".weight", ""))
clines = ["| type | K (row length) | rows | experts | row bytes | row stride divisible by | tensors | in MTP head | read/token total | share | roles |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
for k, d in sorted(combo.items(), key=lambda kv: -kv[1]["read"]):
    typ, K, rows_per, experts = k
    rb = K // be(typ) * BLOCK_BYTES[typ]
    clines.append("| %s | %d | %d | %s | %d | %d | %d | %d | %s | %.1f %% | %s |" % (
        typ, K, rows_per, experts if experts > 1 else "-", rb, rb & -rb, d["n"], d["n_mtp"],
        human(d["read"]) if d["read"] else "0", 100.0 * d["read"] / total_read, ", ".join(sorted(d["roles"]))))
combo_table = "\n".join(clines)

# by type
bytype = collections.OrderedDict()
for (role, shape, typ, mtp), items in groups.items():
    nbytes = items[0][1]
    r = 0 if mtp else read_per_tensor(role, shape, nbytes)
    d = bytype.setdefault(typ, [0, 0, 0, 0])
    d[0] += len(items); d[1] += nbytes * len(items); d[2] += r * len(items)
    d[3] += len(items) if mtp else 0
tl = ["| type | tensors | file bytes | share of file | read/token | share of token |", "|---|---:|---:|---:|---:|---:|"]
for typ, (n, b, r, nm) in sorted(bytype.items(), key=lambda kv: -kv[1][2]):
    tl.append("| %s | %d | %d (%s) | %.1f %% | %s | %.1f %% |" % (typ, n, b, human(b), 100.0 * b / total_bytes,
                                                                    human(r) if r else "0", 100.0 * r / total_read))
type_table = "\n".join(tl)

summary = ("Totals: %d tensors, %d bytes (%.3f GB) in the weights file, of which %.1f MB are the MTP head (block 40). "
           "One plain decoded token reads %d bytes = **%.3f GB** (routed experts %.1f MB = %.1f %%)." % (
               len(rows), total_bytes, total_bytes / 1e9, mtp_bytes / 1e6, total_read, total_read / 1e9,
               sum(d["read"] for k, d in combo.items() if k[3] > 1) / 1e6,
               100.0 * sum(d["read"] for k, d in combo.items() if k[3] > 1) / total_read))

gen = "\n".join(["<!-- BEGIN GENERATED: roles -->",
                 "<!-- generated by src/quant/tools/make_role_table.py from docs/data/qwen4-tensors.tsv; do not edit by hand -->",
                 "", summary, "", "### By type", "", type_table, "", "### By (type, K, rows): what the kernels will see", "",
                 combo_table, "", "### By role", "", roles_table, "", "<!-- END GENERATED: roles -->"])
text = open(doc).read()
a = text.index("<!-- BEGIN GENERATED: roles -->")
b = text.index("<!-- END GENERATED: roles -->") + len("<!-- END GENERATED: roles -->")
open(doc, "w").write(text[:a] + gen + text[b:])
print(summary)
