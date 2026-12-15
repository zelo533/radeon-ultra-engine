#!/bin/bash
# Builds every fixture set under $RUE_LAB/oracle. Run on the box inside the container:
#     tools/box sync KEY; tools/box run KEY -t 3000 -f tools/oracle/make_fixtures.sh
# The oracle tools must be installed first (ORACLE_INSTALL=1 bash tools/oracle/build.sh).
# Re-runnable: each fixture directory is deleted and rebuilt. Needs ~1.5 GB of free disk and, while a run is going,
# the model's mmap'ed pages (the file cache may be shared with other jobs; peak anonymous RAM of every run is < 1 GB).
set -euo pipefail
O=$RUE_LAB/oracle
B=$O/bin
SRC=$RUE_SRC/tools/oracle
THREADS=${ORACLE_THREADS:-16}
mkdir -p "$O"

# run NAME DIR CMD...   (stderr -> DIR/run.log with the noisy lines removed; wall time -> DIR/wall_seconds)
run() {
  local name=$1 dir=$2; shift 2
  local t0 t1
  t0=$(date +%s.%N)
  "$@" 2> >(grep -v -e '^repack:' -e '^llama_graph_n_input_tensors' -e '^oracle_acts: pos ' -e '^oracle_logits: [0-9]' > "$dir/run.log") || { echo "FAILED: $name" >&2; return 1; }
  wait
  t1=$(date +%s.%N)
  awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.1f\n", b-a}' > "$dir/wall_seconds"
  echo "[$name] wall $(cat "$dir/wall_seconds") s" >&2
}

# ------------------------------------------------------------------------------------------------ tok/
T=$O/tok
rm -rf "$T"; mkdir -p "$T"
python3 "$SRC/make_campaign_requests.py" "$T"
printf 'name\teffort\tprompt_tokens\tchat_format\n' > "$T/counts.tsv"
for n in code think edit8k ctx40k; do
  for s in request kwargs; do
    "$B/oracle_tok" chat "$T/$n.$s.json" --quiet-llama > "$T/$n.$s.tok.json"
    jq -r '.ids | join(" ")' "$T/$n.$s.tok.json" > "$T/$n.$s.ids.txt"
  done
  cmp <(jq -c .ids "$T/$n.request.tok.json") <(jq -c .ids "$T/$n.kwargs.tok.json") || { echo "request and kwargs styles differ for $n" >&2; exit 1; }
  printf '%s\t%s\t%s\t%s\n' "$n" "$(jq -r .reasoning_effort "$T/$n.request.json")" "$(jq .n_tokens "$T/$n.request.tok.json")" "$(jq -r .chat_format "$T/$n.request.tok.json")" >> "$T/counts.tsv"
done
cp "$SRC/fixtures_src/torture.txt" "$T/torture.txt"
"$B/oracle_tok" text "$T/torture.txt" --pieces --quiet-llama > "$T/torture.plain.tok.json"
"$B/oracle_tok" text "$T/torture.txt" --pieces --parse-special --quiet-llama > "$T/torture.special.tok.json"
cat "$T/counts.tsv" >&2

# ------------------------------------------------------------------------------------------------ acts/short24
D=$O/acts/short24
rm -rf "$D"; mkdir -p "$D"
echo '{"messages":[{"role":"user","content":"Fix this: def add(a, b): return a - b"}],"reasoning_effort":"off"}' > "$D/request.json"
"$B/oracle_tok" chat "$D/request.json" --quiet-llama > "$D/request.tok.json"
jq -c '.ids[:24]' "$D/request.tok.json" > "$D/ids.json"      # first 24 tokens of the chat-formatted prompt
echo "oracle_acts --tokens ids.json --full 0,1,2,3,7,23 --threads $THREADS" > "$D/COMMAND"
run short24 "$D" "$B/oracle_acts" --tokens "$D/ids.json" --out "$D" --full 0,1,2,3,7,23 --threads "$THREADS"

# ------------------------------------------------------------------------------------------------ acts/long2100
D=$O/acts/long2100
rm -rf "$D"; mkdir -p "$D"
python3 "$SRC/make_long_request.py" "$D/request.json" 2100
"$B/oracle_tok" chat "$D/request.json" --quiet-llama > "$D/request.tok.json"
jq -c '.ids' "$D/request.tok.json" > "$D/ids.json"
echo "oracle_acts --tokens ids.json --prefix 2098 --prefix-logits --batch 512 --full-last 2 --n-ctx 4096 --threads $THREADS" > "$D/COMMAND"
run long2100 "$D" "$B/oracle_acts" --tokens "$D/ids.json" --out "$D" --prefix 2098 --prefix-logits --batch 512 --full-last 2 --n-ctx 4096 --threads "$THREADS"

# ------------------------------------------------------------------------------------------------ logits/mixed512
D=$O/logits/mixed512
rm -rf "$D"; mkdir -p "$D"
cp "$SRC/fixtures_src/mixed512.txt" "$D/mixed512.txt"
"$B/oracle_tok" text "$D/mixed512.txt" --quiet-llama | jq -c '.ids[:512]' > "$D/ids.json"
echo "oracle_logits --tokens ids.json --mode single --threads $THREADS" > "$D/COMMAND"
run mixed512 "$D" "$B/oracle_logits" --tokens "$D/ids.json" --out "$D" --mode single --threads "$THREADS"
mkdir -p "$D/batch"
echo "oracle_logits --tokens ids.json --mode batch --batch 512 --threads $THREADS   (prefill graph, for comparing the two paths)" > "$D/batch/COMMAND"
run mixed512-batch "$D/batch" "$B/oracle_logits" --tokens "$D/ids.json" --out "$D/batch" --mode batch --batch 512 --threads "$THREADS"

mkdir -p "$D/norepack"
echo "oracle_logits --tokens ids.json --mode single --no-repack --threads $THREADS   (weights without llama.cpp's CPU repacking: the execution-noise floor)" > "$D/norepack/COMMAND"
run mixed512-norepack "$D/norepack" "$B/oracle_logits" --tokens "$D/ids.json" --out "$D/norepack" --mode single --no-repack --threads "$THREADS"
for v in batch norepack; do
  echo "mixed512 main vs $v: $(python3 "$SRC/cmp_top64.py" "$D/top64.tsv" "$D/$v/top64.tsv")" | tee -a "$D/noise_floor.txt" >&2
done

# ------------------------------------------------------------------------------------------------ gen/
for n in code think; do
  D=$O/gen/$n
  rm -rf "$D"; mkdir -p "$D"
  cp "$T/$n.request.tok.json" "$D/prompt.tok.json"
  echo "oracle_logits --tokens prompt.tok.json --gen 64 --prompt-mode batch --batch 512 --threads $THREADS" > "$D/COMMAND"
  run "gen-$n" "$D" "$B/oracle_logits" --tokens "$D/prompt.tok.json" --out "$D" --gen 64 --prompt-mode batch --batch 512 --threads "$THREADS"
done
echo "ALL FIXTURES DONE" >&2
