# q4ctx gate 5: the multiple-choice test (1,227 questions) with a 100,000-token reference text in front of every question, per cache format; f16 at short context and f16 read by decode steps as the controls
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data $RUE_DEV/runs; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f q1.jsonl ] || cp ~/compute/llm/bench/iq/questions.jsonl q1.jsonl
[ -f q2.jsonl ] || cp ~/compute/llm/bench/iq/questions2.jsonl q2.jsonl
cd $CANDB
iq() {   # LABEL FORMAT [extra rue-iq arguments]
  local l=$1 f=$2; shift 2; free_card
  echo "=== iq $l ($f) $*"
  timeout 3000 ./src/engine/rue-iq --kv $f --questions $RUE_DEV/data/q1.jsonl,$RUE_DEV/data/q2.jsonl --out $RUE_DEV/runs/iq-$l.jsonl "$@" 2>&1 | grep -aE "RESULT|common prefix|read |questions|attention cache|error|rue-iq" | cut -c1-240
}
for spec in ${IQ_RUNS:-"short-f16:f16:--cells 8192" "long-f16:f16:--cells 131072 --filler X --filler-tokens 100000" "long-f16-steps:f16:--cells 131072 --filler X --filler-tokens 100000 --read steps" "long-q8:q8:--cells 131072 --filler X --filler-tokens 100000" "long-q8q4:q8q4:--cells 131072 --filler X --filler-tokens 100000" "long-nvfp4:nvfp4:--cells 131072 --filler X --filler-tokens 100000" "long-q8-norot:q8-norot:--cells 131072 --filler X --filler-tokens 100000" "long-f16-rot:f16-rot:--cells 131072 --filler X --filler-tokens 100000"}; do
  IFS=: read l f rest <<<"$spec"
  rest=${rest//X/$RUE_DEV/data/wp.txt}
  iq $l $f $rest
done
finish
