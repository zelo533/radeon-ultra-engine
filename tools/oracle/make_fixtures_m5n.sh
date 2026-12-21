#!/bin/bash
# Mistral 5 Nano (nemochonk) oracle fixtures: token ids, activations and top-64 logits of llama.cpp's CPU decode graph
# (one token per llama_process call) for three text prompts of up to M5N_N tokens. It maps the model, so on the box it runs
# through the queue even though it is CPU only:
#     tools/box gpu KEY -n m5n-ref-fix -- 'bash $RUE_SRC/tools/oracle/make_fixtures_m5n.sh [code] [prose] [mixed]'
# The tools come from ORACLE_TREE=m5n ORACLE_INSTALL=1 bash tools/oracle/build.sh ($RUE_LAB/oracle/m5n/bin).
# The weights are loaded with --no-repack: the default CPU repacking would copy the ~48 GB of MXFP4 experts into anonymous
# memory; without it the experts stay in the file map and ggml uses ggml_vec_dot_mxfp4_q8_0, which nc_ref's Ggml mode follows.
# Environment: M5N_MODEL (default $RUE_M5N_MODEL), M5N_OUT (default $RUE_LAB/oracle/m5n), M5N_N (512), ORACLE_THREADS (16),
# M5N_FULL (positions dumped in full), M5N_FILTER (regex on node names for the full dumps, default: all nodes).
# Output per prompt NAME: OUT/NAME/{tok.json, ids.json, acts/ (oracle_acts: index.tsv, data/, top64.tsv, logits/, meta.json)}.
set -euo pipefail
B=${M5N_BIN:-$RUE_LAB/oracle/m5n/bin}
MODEL=${M5N_MODEL:-${RUE_M5N_MODEL:?set M5N_MODEL or RUE_M5N_MODEL}}
OUT=${M5N_OUT:-$RUE_LAB/oracle/m5n}
N=${M5N_N:-512}
TH=${ORACLE_THREADS:-16}
FULL=${M5N_FULL:-0,1,2,3,7,31,127,255,256,300,511}
FILTER=${M5N_FILTER:-}
names=("$@")
[ ${#names[@]} -eq 0 ] && names=(code prose mixed)
for n in "${names[@]}"; do
  case $n in
    code)  f=$RUE_SRC/src/ref/nc_ops.cpp ;;
    prose) f=$RUE_SRC/README.md ;;
    mixed) f=$RUE_SRC/tools/oracle/fixtures_src/mixed512.txt ;;
    *) echo "unknown prompt $n (code, prose, mixed)" >&2; exit 2 ;;
  esac
  D=$OUT/$n
  rm -rf "$D"
  mkdir -p "$D"
  "$B/oracle_tok" text "$f" --add-special --model "$MODEL" --quiet-llama > "$D/tok.json"
  jq -c ".ids[:$N]" "$D/tok.json" > "$D/ids.json"
  cnt=$(jq length "$D/ids.json")
  full=$(echo "$FULL" | tr ',' '\n' | awk -v c="$cnt" '$1 < c' | paste -sd, -)
  args=(--tokens "$D/ids.json" --out "$D/acts" --full "$full" --threads "$TH" --no-repack --model "$MODEL")
  [ -n "$FILTER" ] && args+=(--filter "$FILTER")
  echo "oracle_acts ${args[*]}" > "$D/COMMAND"
  t0=$(date +%s)
  "$B/oracle_acts" "${args[@]}" 2> >(grep -v -e '^oracle_acts: pos ' -e '^llama_graph_n_input_tensors' > "$D/run.log")
  wait
  echo "[$n] $cnt tokens, full at $full, $(( $(date +%s) - t0 )) s, $(du -sh "$D" | cut -f1)" >&2
done
