#!/bin/bash
# The pitfall checks of the oracle (n-gram table really used, MTP block does not change the main logits, two runs
# identical, thread count changes speed only, callback/unfused path, single vs batch). Run inside the container:
#     tools/box run KEY -t 3000 -f tools/oracle/pitfalls.sh
# Results are printed and also written to $RUE_LAB/oracle/pitfalls.txt
set -uo pipefail
O=$RUE_LAB/oracle; B=$O/bin; SRC=$RUE_SRC/tools/oracle; W=$RUE_DEV/work/pit
rm -rf "$W"; mkdir -p "$W"
exec > >(tee "$O/pitfalls.txt") 2>&1
IDS=$O/acts/short24/ids.json                      # 24 tokens
CODE=$O/tok/code.request.tok.json                 # 74 tokens
cmp3() { python3 "$SRC/cmp_top64.py" "$1" "$2"; }
lg() { local out=$1; shift; "$B/oracle_logits" --out "$out" "$@" 2> "$out.log" || echo "  (rc=$?)"; }

echo "== P1 n-gram table"
echo "-- explicit table (the default of every tool): loader lines"
grep -h "GGUF split .* not found\|appended extra GGUF shard\|per_layer_token_embd.weight (size\|CPU_Mapped model buffer size = 2075" "$O/acts/short24/run.log" | cut -c1-260
lg "$W/p1_ngram" --tokens "$CODE"
echo "-- same table through the stock-name symlink chain (no explicit shard; loader finds -00002-of-00002 by name)"
STOCK=$(dirname "$RUE_MODEL")/as-stock/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf
ls -l "$STOCK" | cut -c1-200
lg "$W/p1_stock" --tokens "$CODE" --model "$STOCK" --ngram ""
grep -h "appended extra\|per_layer_token_embd.weight (size\|GGUF split" "$W/p1_stock.log" | cut -c1-200
cmp3 "$W/p1_ngram/top64.tsv" "$W/p1_stock/top64.tsv"
echo "-- without the table (--no-ngram, model path as in RUE_MODEL: loader cannot find shard 2)"
lg "$W/p1_none" --tokens "$CODE" --no-ngram
tail -4 "$W/p1_none.log" | cut -c1-240
[ -s "$W/p1_none/top64.tsv" ] && cmp3 "$W/p1_ngram/top64.tsv" "$W/p1_none/top64.tsv"
echo "-- PLE graph evidence: first rows of oracle_acts index (the gather from the table)"
awk -F'\t' '$1==0 && $13 ~ /per_layer_token_embd/ {print} $1==1 && $2 ~ /^ple_(gate|conv_out|gated_value)/ {print}' "$O/acts/short24/index.tsv" | cut -f1-4,7-10,13

echo; echo "== P2 MTP block"
lg "$W/p2_nomtp" --tokens "$CODE"
lg "$W/p2_mtp" --tokens "$CODE" --load-mtp
grep -h -i "mtp\|nextn\|n_layer_all\|n_layer " "$W/p2_mtp.log" | sort -u | head -8 | cut -c1-200
cmp3 "$W/p2_nomtp/top64.tsv" "$W/p2_mtp/top64.tsv"
jq -c '[.peak_rss_kb,.load_seconds,.run_seconds]' "$W/p2_nomtp/meta.json" "$W/p2_mtp/meta.json"

echo; echo "== P3 two runs identical (oracle_acts, short24 positions, all index rows and all data files)"
"$B/oracle_acts" --tokens "$IDS" --out "$W/p3_run2" --full 0,1,2,3,7,23 --threads 16 2> "$W/p3_run2.log" || echo "(rc=$?)"
diff <(cut -f1-12 "$O/acts/short24/index.tsv") <(cut -f1-12 "$W/p3_run2/index.tsv") > /dev/null && echo "index.tsv rows (pos..inf) identical" || echo "index.tsv DIFFERS"
diff -rq "$O/acts/short24/data" "$W/p3_run2/data" > "$W/p3.diff" && echo "all $(find "$W/p3_run2/data" -type f | wc -l) data files byte-identical" || { echo "data files differ:"; head -5 "$W/p3.diff"; }
diff -rq "$O/acts/short24/logits" "$W/p3_run2/logits" > /dev/null && echo "full logits files identical" || echo "full logits DIFFER"
cmp3 "$O/acts/short24/top64.tsv" "$W/p3_run2/top64.tsv"
lg "$W/p3_l1" --tokens "$CODE"; lg "$W/p3_l2" --tokens "$CODE"
cmp3 "$W/p3_l1/top64.tsv" "$W/p3_l2/top64.tsv"

echo; echo "== P4 thread count (oracle_logits single mode, 74 tokens; speed and result)"
for t in 1 2 4 8 16 32; do
  lg "$W/p4_t$t" --tokens "$CODE" --threads "$t"
  printf 'threads %2d: run %.1f s  ' "$t" "$(jq .run_seconds "$W/p4_t$t/meta.json")"; cmp3 "$W/p4_t16/top64.tsv" "$W/p4_t$t/top64.tsv" 2>/dev/null || cmp3 "$W/p4_t$t/top64.tsv" "$W/p4_t$t/top64.tsv"
done
echo "-- acts at 1 thread vs the 16-thread fixture (index sums of every node, short24)"
"$B/oracle_acts" --tokens "$IDS" --out "$W/p4_acts_t1" --full 23 --threads 1 2> "$W/p4_acts_t1.log" || echo "(rc=$?)"
python3 - "$O/acts/short24/index.tsv" "$W/p4_acts_t1/index.tsv" <<'PY'
import sys
def load(p):
    d = {}
    for line in open(p).read().split("\n")[1:]:
        if not line: continue
        c = line.split("\t"); d[(c[0], c[9])] = c
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
n = bad = 0
for k, ra in a.items():
    if k not in b: continue
    n += 1
    if ra[6:9] != b[k][6:9]: bad += 1
print(f"node rows compared {n}; rows whose sum/min/max differ between 16 and 1 thread: {bad}")
PY

echo; echo "== P5 callback (per-node compute order, no fusion) vs plain llama.cpp CPU path"
lg "$W/p5_plain" --tokens "$CODE"
lg "$W/p5_unfused" --tokens "$CODE" --unfused
echo -n "plain vs --unfused:        "; cmp3 "$W/p5_plain/top64.tsv" "$W/p5_unfused/top64.tsv"
"$B/oracle_acts" --tokens "$CODE" --out "$W/p5_acts" --full-last 1 --filter '^result_output$' --threads 16 2> "$W/p5_acts.log" || echo "(rc=$?)"
echo -n "plain vs oracle_acts:      "; cmp3 "$W/p5_plain/top64.tsv" "$W/p5_acts/top64.tsv"

echo; echo "== P6 execution-path noise (74 tokens): single-token decode graph vs other legitimate executions of the same model"
lg "$W/p6_batch" --tokens "$CODE" --mode batch --batch 74
echo -n "single vs one batch of 74: "; cmp3 "$W/p5_plain/top64.tsv" "$W/p6_batch/top64.tsv"
lg "$W/p6_b2" --tokens "$CODE" --mode batch --batch 2
echo -n "single vs batches of 2:    "; cmp3 "$W/p5_plain/top64.tsv" "$W/p6_b2/top64.tsv"
lg "$W/p6_norepack" --tokens "$CODE" --no-repack
echo -n "single vs single --no-repack: "; cmp3 "$W/p5_plain/top64.tsv" "$W/p6_norepack/top64.tsv"
lg "$W/p6_norepack2" --tokens "$CODE" --no-repack --threads 3
echo -n "--no-repack 16 vs 3 threads:  "; cmp3 "$W/p6_norepack/top64.tsv" "$W/p6_norepack2/top64.tsv"

echo; echo "== P7 what ran (CPU only, which fused ops): from the fixture log"
grep -h "ggml_vulkan\|offloaded\|backend_ptrs\|resolve_fused_ops\|sched_reserve: graph\|flash_attn  " "$O/acts/short24/run.log" | cut -c1-160
echo "== done"
