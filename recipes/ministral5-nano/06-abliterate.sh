#!/bin/bash
# Step 6: remove the refusal direction. For every block l in 8..32 its own direction d_l is projected out of the tensors of that block that write into the residual streams:
#   blk.l.attn_output, blk.l.ffn_down (the dense feed-forward blocks), blk.l.ffn_down_shexp, blk.l.ffn_latent_up        W' = W - d_l (d_l^T W), alpha 1.0, no norm preservation
# The routed experts are not touched (their output goes through ffn_latent_up). Everything outside blocks 8..32 is left as it was: the token embedding, blocks 0..7 and
# 33..39, the MTP head. The edit is done in place on a copy of the BF16 file (a reflink copy where the file system has them, else a full copy of 60 GB).
set -eu
. "$(dirname "$0")/env.sh"
cp --reflink=auto "$BF16" "$ABL_BF16"
GGUF_PY="$GGUF_PY" "$PY" "$RECIPE/tools/abl.py" apply "$ABL_BF16" "${DIRS:-$OUT/directions/dirs.npz}" --per-layer 8:32
sha256sum "$ABL_BF16" | tee "$OUT/m5n-abl-pl8_32-bf16-mxfp4.gguf.sha256"
