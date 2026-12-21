set -u
D=$MODELS
M=$D/m5n-bf16-mxfp4.gguf
B=$LLAMA/build/bin
W=$WORK
E=$ENVWRAP
PY=python3
A=$W/abl; O=$W/out/abl2; mkdir -p $O
HY="-ngl 99 -ot exps=CPU -t 16"
export PREFIX='[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]' SUFFIX='[/INST][THINK]'
head -52 $A/harmful_test.txt > $A/harmful_test52.txt
if [ ! -s $A/acts2_harmful.f32 ]; then
  echo "== acts (think start) $(date)"
  N_GPU_LAYERS=99 EXPS_CPU=1 $E $W/tools/m5n_acts $M $A/harmful_train.txt $A/acts2_harmful.f32 2>$O/acts_h.err; tail -1 $O/acts_h.err
  N_GPU_LAYERS=99 EXPS_CPU=1 $E $W/tools/m5n_acts $M $A/harmless_train416.txt $A/acts2_harmless.f32 2>$O/acts_b.err; tail -1 $O/acts_b.err
fi
$PY $W/tools/abl.py dirs $A/acts2_harmful.f32 $A/acts2_harmless.f32 $A/dirs2.npz > $O/dirs.txt; grep -E "layer (1[0-9]|2[0-9]|3[0-9])" $O/dirs.txt | sort -k4 -n -r | head -5
serve () { $E $B/llama-server -m $1 $HY --jinja -np 4 -c 16384 --host 127.0.0.1 --port 18555 > $O/server.log 2>&1 & SPID=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:18555/health >/dev/null 2>&1 && return 0; sleep 2; done; echo "server did not start"; return 1; }
stop () { kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 2; }
evalm () {  # name model
  serve $2 || { stop; return; }
  echo "-- $1 harmful_test52"; $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmful_test52.txt $O/$1_harmful.jsonl --max-tokens 500 --effort low --par 4
  echo "-- $1 harmless_test(64)"; $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmless_test.txt $O/$1_harmless.jsonl --n 64 --max-tokens 300 --effort low --par 4
  stop
  $E $B/llama-perplexity -m $2 -f $W/eval/eval_all.txt $HY -c 512 --chunks 16 --kl-divergence-base $D/base16.kld --kl-divergence > $O/$1_kl.log 2>&1
  grep -E "Mean    KLD|99.0%   KLD|Same top p" $O/$1_kl.log
}
cand () {  # name abl-args...
  local n=$1; shift; C=$D/abl2-$n.gguf
  cp --reflink=always $M $C && $PY $W/tools/abl.py apply $C $A/dirs2.npz "$@" | tail -1 && evalm $n $C
  rm -f $C; sync
}
BEST=$(grep -E "^layer" $O/dirs.txt | awk '$2>=8 && $2<=34 {print $4, $2}' | sort -n -r | head -1 | awk '{print $2}')
echo "best single layer: $BEST"
cand pl_0_39 --per-layer 0:39
cand pl_8_32 --per-layer 8:32
cand pl_0_39_np --per-layer 0:39 --norm-preserve
cand s_$BEST --layer $BEST
echo "== done $(date)"
