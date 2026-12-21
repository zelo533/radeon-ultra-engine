#!/bin/bash
# Step 3: checkpoint -> GGUF with llama.cpp's own converter (Mistral format). Dense weights become BF16, the routed experts stay MXFP4 (they are stored that way),
# the small tensors F32. Result: about 59.9 GB. Needs the output size in free disk.
set -eu
. "$(dirname "$0")/env.sh"
"$PY" "$LLAMA/convert_hf_to_gguf.py" "$SRC_DIR" --mistral-format --outtype bf16 --outfile "$BF16"
ls -l "$BF16"
sha256sum "$BF16" | tee "$OUT/m5n-bf16-mxfp4.gguf.sha256"
