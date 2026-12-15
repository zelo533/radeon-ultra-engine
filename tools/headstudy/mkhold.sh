#!/bin/bash
# on the box: held-out text for the GPU end-to-end check: files of the llama.cpp tree that are NOT in the calibration sets
# (the tail of the shuffled file lists written by mkcorpus.sh), 8 source files and 8 documents, first 7 KB of each.
set -euo pipefail
D="$RUE_DEV/khead/corpus"; cd "$RUE_LLAMACPP"
: > "$D/hold.txt"
for f in $(tail -8 "$D/code.files") $(tail -8 "$D/prose.files"); do head -c 7000 "$f" >> "$D/hold.txt"; printf '\n\n' >> "$D/hold.txt"; echo "$f" >> "$D/hold.files"; done
$RUE_ORACLE/bin/oracle_tok text "$D/hold.txt" > "$D/hold.ids.json" 2>/dev/null
python3 -c "import json;print('hold tokens',json.load(open('$D/hold.ids.json'))['n_tokens'])"
bash $RUE_SRC/tools/headstudy/dump_all.sh hold
