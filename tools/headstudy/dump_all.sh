#!/bin/bash
# on the box: x_final dumps (headdump) for every text set; $1... = set names (code prose long think)
set -uo pipefail
C="$RUE_DEV/khead/corpus"; X="$RUE_DEV/khead/x"; mkdir -p "$X"
for k in "$@"; do
  $RUE_DEV/headstudy-build/headdump --tokens "$C/$k.ids.json" --out "$X/$k.f32" --quiet-llama --n-ctx 24576 2>&1 | tail -2
  ls -l "$X/$k.f32"
done
