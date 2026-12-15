#!/usr/bin/env python3
"""Appendix table of the environment switches of the engine, built by searching the sources.

  tools/env_table.py            print the table (markdown) for the switches that are not user-facing
  tools/env_table.py --write    replace the table between the markers in docs/USAGE.md
  tools/env_table.py --check    list names found in the sources that tools/env_descriptions.tsv does not describe (exit 1 if any),
                                and described names that no source mentions

A name counts as found when it appears as a string literal "RUE_..." in a source file (getenv, env_str, env_long, env_flag, ...), or, for the
prompt-reading knobs of src/engine/prefill_plan.cpp, as knob("NAME") (which reads RUE_PF_NAME).
"""
import collections, os, re, subprocess, sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(root)
files = subprocess.run(["git", "ls-files", "src", "tools"], capture_output=True, text=True, check=True).stdout.split()
found = collections.defaultdict(set)
lit = re.compile(r'"(RUE_[A-Z0-9_]+)"')
knob = re.compile(r'knob\("([A-Z0-9_]+)"')
for f in files:
    if not f.endswith((".cpp", ".hpp", ".h", ".py", ".sh", ".glsl", ".comp", ".txt", ".cmake")) or "testdata" in f:
        continue
    text = open(f, errors="replace").read()
    for m in lit.finditer(text):
        found[m.group(1)].add(f)
    if f.endswith("prefill_plan.cpp"):
        for m in knob.finditer(text):
            found["RUE_PF_" + m.group(1)].add(f)

desc = {}
for line in open("tools/env_descriptions.tsv"):
    if line.startswith("#") or not line.strip():
        continue
    name, cls, text = line.rstrip("\n").split("\t", 2)
    desc[name] = (cls, text)

def short(files):
    dirs = sorted({os.path.dirname(f) or "." for f in files})
    names = sorted({os.path.basename(f) for f in files})
    return ", ".join("`" + os.path.join(os.path.dirname(f), os.path.basename(f)) + "`" for f in sorted(files)[:3]) + (" and others" if len(files) > 3 else "")

if "--check" in sys.argv:
    missing = sorted(set(found) - set(desc))
    stale = sorted(set(desc) - set(found))
    for n in missing: print("not described:", n, sorted(found[n]))
    for n in stale: print("described but not found in the sources:", n)
    sys.exit(1 if missing else 0)

rows = ["| name | where | what |", "|---|---|---|"]
for n in sorted(desc):
    cls, text = desc[n]
    if cls == "user" or n not in found:
        continue
    rows.append(f"| `{n}` | {short(found[n])} | {text}{' (tests and tools only)' if cls == 'test' else ''} |")
table = "\n".join(rows)
if "--write" in sys.argv:
    p = "docs/USAGE.md"
    s = open(p).read()
    a, b = "<!-- env-table:begin -->", "<!-- env-table:end -->"
    i, j = s.index(a) + len(a), s.index(b)
    open(p, "w").write(s[:i] + "\n" + table + "\n" + s[j:])
else:
    print(table)
