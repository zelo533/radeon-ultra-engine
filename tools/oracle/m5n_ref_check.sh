#!/bin/bash
# Mistral 5 Nano: the CPU reference (rue-ref, nc_ref) against the oracle fixtures of make_fixtures_m5n.sh.
#     bash tools/oracle/m5n_ref_check.sh MODEL FIXTURE_ROOT OUT_ROOT MODES PROMPT...
# For every prompt and mode (ggml, float): rue-ref run over the fixture's ids with taps at the oracle's full positions, then
# rue-ref compare (per-tap agreement, oracle nodes converted to tap names) and rue-ref kl (top-64 of every position).
# A run on the full model maps it: on the box it goes through the queue.
set -euo pipefail
MODEL=$1 FIX=$2 OUT=$3 MODES=$4
shift 4
R=${RUE_REF_BIN:-$RUE_BUILD/src/ref/rue-ref}
TH=${ORACLE_THREADS:-16}
for n in "$@"; do
  A=$FIX/$n/acts
  full=$(jq -r '.full_positions | map(tostring) | join(",")' "$A/meta.json")
  for m in ${MODES//,/ }; do
    D=$OUT/$n-$m
    rm -rf "$D"
    mkdir -p "$OUT"
    "$R" run --model "$MODEL" --tokens "$FIX/$n/ids.json" --out "$D" --mode "$m" --positions "$full" --threads "$TH" --attn-threads "$TH" 2> "$D.log" || { tail -5 "$D.log"; exit 1; }
    tail -1 "$D.log"
    echo "== $n $m: compare (positions $full)"
    "$R" compare "$A" "$D" > "$D/compare.txt" 2>&1 || true
    tail -25 "$D/compare.txt"
    "$R" compare "$A" "$D" --all --taps 'l_out$|result_' > "$D/compare_blocks.txt" 2>&1 || true
    rm -rf "$D/oracle_taps"   # the converted oracle nodes (as large as the fixture): not kept
    echo "== $n $m: kl"
    "$R" kl "$A/top64.tsv" "$D/top64.tsv" | tee "$D/kl.txt"
    [ -n "${M5N_KEEP_TAPS:-}" ] || rm -rf "$D/data" "$D/logits"   # keep index, top64 and the reports unless asked
  done
done
