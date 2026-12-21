#!/usr/bin/env python3
"""One line per tensor of a GGUF file: name, type, bytes, the first 16 hex digits of the SHA-256 of its data.
Compare your file with `tensors.sha256` (the 1,075 tensors of ours) when the SHA-256 of the whole file differs (the header carries the quantiser's
metadata, so a file made with another imatrix, or none, differs in a few header bytes but has the same tensors):

  GGUF_PY=$LLAMA/gguf-py python3 tools/tensorhash.py FILE.gguf | diff - tensors.sha256 && echo "every tensor is the same"
"""
import hashlib, os, sys
sys.path.insert(0, os.environ.get("GGUF_PY", ""))
import gguf

r = gguf.GGUFReader(sys.argv[1], mode="r")
for t in r.tensors:
    print(t.name, t.tensor_type.name, int(t.n_bytes), hashlib.sha256(bytes(t.data)).hexdigest()[:16])
