# q4ctx smoke test of the compressed caches on the card: prefill against decode (rue-prefillparity rows), short served prompts against f16 (rue-kvab --served), a few questions (rue-iq)
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f q1.jsonl ] || cp ~/compute/llm/bench/iq/questions.jsonl q1.jsonl
[ -f q2.jsonl ] || cp ~/compute/llm/bench/iq/questions2.jsonl q2.jsonl
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f wp700.txt ] || head -c 700000 wp.txt > wp700.txt
echo "=================== cell statistics of the f16 cache (real text, 8,192 tokens)"
free_card; timeout 600 $RUE_LAB/dev/q4ctx/build/src/engine/rue-kvab --cellstats --text $RUE_DEV/data/wp700.txt --feed 8192 2>&1 | grep -av "^gpu:" | tail -48
cd $CANDB
for f in ${FORMATS:-f16-rot q8-norot q8 q8q4 nvfp4}; do
  echo "=================== --kv $f"
  free_card
  echo "--- rue-prefillparity rows (prefill of 2,090 tokens against the same tokens in decode steps)"
  RUE_KV=$f timeout 900 ./src/engine/rue-prefillparity --mode rows --src long2100 --n 2090 --kv 2304 2>&1 | grep -av "^gpu:\|Failed to create" | tail -${ROWS_TAIL:-24}
  free_card
  echo "--- rue-kvab --served code,think (KL against f16, 100 generated tokens)"
  timeout 1200 ./src/engine/rue-kvab --served code,think --gen 100 --kv $f 2>&1 | grep -aE "KL|top-1|cache:|first top|control|8-bit engine|cells of|rms diff" | grep -av "Failed to create" | cut -c1-250
  free_card
  echo "--- rue-iq: 60 questions, no reference text"
  timeout 900 ./src/engine/rue-iq --kv $f --cells 8192 --questions $RUE_DEV/data/q1.jsonl --stride 13 --limit 60 --out $RUE_DEV/runs/iq-smoke-$f.jsonl 2>&1 | tail -4
done
finish
