# q4ctx: the multiple-choice test through rue serve at the f16 cache, short context (greedy letter, no probabilities)
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data $RUE_DEV/runs; cd $RUE_DEV/data
[ -f q1.jsonl ] || cp ~/compute/llm/bench/iq/questions.jsonl q1.jsonl
[ -f q2.jsonl ] || cp ~/compute/llm/bench/iq/questions2.jsonl q2.jsonl
for spec in ${IQS_RUNS:-"serve-f16-65536:f16:65536" "serve-f16-131072:f16:131072"}; do
  IFS=: read l f c <<<"$spec"
  free_card; port=$((19800 + RANDOM % 90))
  (cd $CANDB && exec ./src/cli/rue serve --backend gpu --ctx $c --kv $f --draft none --port $port --quiet) > /tmp/iqs-$port.log 2>&1 & sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "== iq through rue serve --ctx $c --kv $f"
  python3 $RUE_DEV/in/iq_serve.py --port $port --questions $RUE_DEV/data/q1.jsonl,$RUE_DEV/data/q2.jsonl --out $RUE_DEV/runs/iq-$l.jsonl | tail -4 || BAD=1
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 2
done
finish
