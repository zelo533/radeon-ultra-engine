#!/usr/bin/env python3
"""d2_lists.py ROOT NAME OUT_FULL OUT_CONF: anchor lists for the wide-block runs of rue-dflash2-study --anchors.
OUT_FULL = anchors where the first 7 proposals all matched (the rows beyond 7 can only matter there); OUT_CONF = those plus the anchors whose 7 confidences are all >= 0.8
(where a cut rule might ask for more rows although the block is wrong)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from d2lib import load_cap, load_study
root, name, out_full, out_conf = sys.argv[1:5]
cap = load_cap(os.path.join(root, "caps", name + ".d2cap"))
st = load_study(os.path.join(root, "st", "base_" + name), cap)
full = st.match == 7
conf = full | (st.conf.min(1) >= 0.8)
open(out_full, "w").write("\n".join(str(int(p)) for p in st.pos[full]) + "\n")
open(out_conf, "w").write("\n".join(str(int(p)) for p in st.pos[conf]) + "\n")
print(name, "anchors", st.n, "full-prefix", int(full.sum()), "with conf", int(conf.sum()))
