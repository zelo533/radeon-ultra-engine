#!/bin/bash
# Makes a smaller DFlash2 drafter file for `rue --drafter FILE` from the BF16 GGUF of the drafter, with the llama-quantize of a built llama.cpp.
#
#   tools/drafter-requantize.sh LLAMA_QUANTIZE BF16_FILE OUT_FILE [Q5_K|Q4_K] [THREADS]
#
# Every matrix (fc, q / k / v / o, gate / up / down, the two conv projections of each layer) gets ONE type, Q5_K (default) or Q4_K (llama-quantize --pure; no
# 4-bit / 6-bit mixture: the engine reads one type per file). The two selector tables (2 x 127 MB in BF16, of which only a few rows are read per round) are stored as Q8_0
# (135 MB instead of 254 MB); selector_hidden stays BF16, norms and conv bases stay F32 (llama-quantize leaves 1-D and 3-D tensors alone).
# The stock Q8_0 file is read as before; this file is only read when it is named. File sizes: Q5_K 331 MB, Q4_K 298 MB (stock Q8_0: 551 MB).
# Needs about 1 GB of free memory and a few seconds. The engine says which types it found in its load line ("drafter on the card: Q5_K matrices, selector tables Q8_0").
set -eu
[ $# -ge 3 ] || { sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
Q=$1; SRC=$2; OUT=$3; TYPE=${4:-Q5_K}; TH=${5:-6}
case "$TYPE" in Q5_K|Q4_K) ;; *) echo "type must be Q5_K or Q4_K" >&2; exit 2;; esac
[ -x "$Q" ] || { echo "$Q is not executable" >&2; exit 2; }
exec "$Q" --pure --tensor-type 'selector_hidden=bf16' --tensor-type 'selector_predecessor=q8_0' --tensor-type 'selector_successor=q8_0' "$SRC" "$OUT" "$TYPE" "$TH"
