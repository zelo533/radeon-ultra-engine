#!/bin/bash
# on the box: builds the text sets of the head study from files of the llama.cpp tree ($RUE_LLAMACPP) and tokenizes them
# with oracle_tok. Output: $RUE_DEV/khead/corpus/{code,prose,long}.txt + .ids.json  (sizes in corpus.log)
# code : random source files (C/C++/headers/Python/GLSL), each cut to its first 7 KB, until ~110 KB   (seed 1)
# prose: markdown docs, README files, licence texts, cut to 7 KB each, until ~90 KB                   (seed 2)
# long : ONE contiguous document stream: markdown docs + a few headers in directory order, ~70 KB     (positions deep in the context)
set -euo pipefail
D="$RUE_DEV/khead/corpus"; mkdir -p "$D"; cd "$RUE_LLAMACPP"
gather() { # seed maxbytes cut files...
  local seed=$1 max=$2 cut=$3; shift 3
  local total=0
  for f in "$@"; do
    [ -f "$f" ] || continue
    head -c "$cut" "$f"; printf '\n\n'
    total=$((total + $(stat -c %s "$f" | awk -v c=$cut '{print ($1<c)?$1:c}') + 2))
    [ $total -ge $max ] && break
  done
}
shuf_seed() { python3 -c "import random,sys; l=sys.stdin.read().split(); random.Random($1).shuffle(l); print(chr(10).join(l))" ; }
find src ggml tools common include tests gguf-py -type f \( -name '*.cpp' -o -name '*.h' -o -name '*.py' -o -name '*.comp' -o -name '*.cu' -o -name '*.hpp' \) -size +1k 2>/dev/null | sort | shuf_seed 1 > "$D/code.files"
gather 1 110000 7000 $(cat "$D/code.files") > "$D/code.txt"
find docs licenses . -maxdepth 3 -type f \( -name '*.md' -o -name 'LICENSE*' -o -name '*.txt' \) -size +1k 2>/dev/null | grep -v -e requirements -e CMakeLists | sort | shuf_seed 2 > "$D/prose.files"
gather 2 90000 7000 $(cat "$D/prose.files") > "$D/prose.txt"
( for f in $(find docs tools -type f -name '*.md' | sort); do head -c 9000 "$f"; printf '\n\n'; done ) > "$D/long.full"
head -c 72000 "$D/long.full" > "$D/long.txt"
for k in code prose long; do
  $RUE_ORACLE/bin/oracle_tok text "$D/$k.txt" > "$D/$k.ids.json" 2>/dev/null
  python3 - "$D/$k.ids.json" <<'PY'
import json,sys
j=json.load(open(sys.argv[1])); print(sys.argv[1], 'tokens', j['n_tokens'])
PY
done | tee "$D/corpus.log"
