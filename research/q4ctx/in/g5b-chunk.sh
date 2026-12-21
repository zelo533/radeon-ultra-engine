# q4ctx: does the prompt-read chunk (4,096 against 2,048) change the text at 100,000 tokens? plain decode with each chunk, twice with 4,096 (run-to-run), and the chunk 1,024
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
cd $RUE_DEV/data
for spec in "none:" "none:" "none:RUE_PREFILL_CHUNK=2048" "none:RUE_PREFILL_CHUNK=2048" "none:RUE_PREFILL_CHUNK=1024" "none:RUE_PREFILL_CHUNK=3072"; do
  IFS=: read d e <<<"$spec"
  free_card; port=$((19750 + RANDOM % 50))
  (cd $CANDB && exec env $e ./src/cli/rue serve --backend gpu --ctx 131072 --draft $d --port $port --quiet) > /tmp/deq-$port.log 2>&1 & sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "== draft $d env [$e]"
  for n in 100000 80000 130700; do python3 $RUE_DEV/in/draft_eq.py --port $port --doc $RUE_DEV/data/doc131k.txt --doc-tokens 131000 --depth $n --tag "$d/$e" || BAD=1; done
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 2
done
finish
