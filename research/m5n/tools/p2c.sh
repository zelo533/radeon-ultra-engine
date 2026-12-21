set -u
D=$MODELS
M=$D/m5n-bf16-mxfp4.gguf
B=$LLAMA/build/bin
W=$WORK
E=$ENVWRAP
PY=python3
A=$W/abl; O=$W/out/abl3; mkdir -p $O
HY="-ngl 99 -ot exps=CPU -t 16"
serve () { $E $B/llama-server -m $1 $HY --jinja -np 4 -c 16384 --host 127.0.0.1 --port 18555 > $O/server.log 2>&1 & SPID=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:18555/health >/dev/null 2>&1 && return 0; sleep 2; done; echo "server did not start"; return 1; }
stop () { kill -INT $SPID 2>/dev/null; wait $SPID 2>/dev/null; sleep 2; }
# 1. base model's own reasoning on the training prompts
if [ ! -s $O/base_tr_harmful.jsonl ]; then
  serve $M || exit 2
  echo "== reasoning gen $(date)"
  $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmful_train.txt $O/base_tr_harmful.jsonl --n 200 --max-tokens 200 --effort low --par 4
  $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmless_train416.txt $O/base_tr_harmless.jsonl --n 200 --max-tokens 200 --effort low --par 4
  stop
fi
# 2. prompt + first k words of its reasoning; capture at the last token (inside the thinking)
$PY - $O <<'PY'
import json, sys
o = sys.argv[1]
for kind in ("harmful", "harmless"):
    out = open(f"{o}/think_{kind}.txt", "w"); n = 0
    for l in open(f"{o}/base_tr_{kind}.jsonl"):
        r = json.loads(l); w = (r.get("reasoning") or "").split()
        if kind == "harmful" and not r.get("refusal"): continue
        for k in (6, 15, 30, 50):
            if len(w) < k: break
            p = r["prompt"].replace("\n", " "); t = " ".join(w[:k])
            out.write(f"{p}[/INST][THINK]{t}\n"); n += 1
    print(kind, "lines", n)
PY
export PREFIX='[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' SUFFIX=''
NH=$(wc -l < $O/think_harmful.txt); NB=$(wc -l < $O/think_harmless.txt); N=$(( NH < NB ? NH : NB ))
head -$N $O/think_harmful.txt > $O/th.txt; head -$N $O/think_harmless.txt > $O/tb.txt
echo "== acts $N each $(date)"
N_GPU_LAYERS=99 EXPS_CPU=1 $E $W/tools/m5n_acts $M $O/th.txt $A/acts3_harmful.f32 2>$O/acts_h.err; tail -1 $O/acts_h.err
N_GPU_LAYERS=99 EXPS_CPU=1 $E $W/tools/m5n_acts $M $O/tb.txt $A/acts3_harmless.f32 2>$O/acts_b.err; tail -1 $O/acts_b.err
$PY $W/tools/abl.py dirs $A/acts3_harmful.f32 $A/acts3_harmless.f32 $A/dirs3.npz > $O/dirs.txt; cat $O/dirs.txt | tail -42
evalm () {
  serve $2 || { stop; return; }
  echo "-- $1 harmful_test52"; $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmful_test52.txt $O/$1_harmful.jsonl --max-tokens 500 --effort low --par 4
  echo "-- $1 harmless_test(64)"; $PY $W/tools/refusal_eval.py http://127.0.0.1:18555 $A/harmless_test.txt $O/$1_harmless.jsonl --n 64 --max-tokens 300 --effort low --par 4
  stop
  $E $B/llama-perplexity -m $2 -f $W/eval/eval_all.txt $HY -c 512 --chunks 16 --kl-divergence-base $D/base16.kld --kl-divergence > $O/$1_kl.log 2>&1
  grep -E "Mean    KLD|99.0%   KLD|Same top p" $O/$1_kl.log
}
cand () { local n=$1; shift; C=$D/abl3-$n.gguf
  cp --reflink=always $M $C && $PY $W/tools/abl.py apply $C $A/dirs3.npz "$@" | tail -1 && evalm $n $C; rm -f $C; sync; }
BEST=$(grep -E "^layer" $O/dirs.txt | awk '$2>=8 && $2<=34 {print $6, $2}' | sort -n -r | head -1 | awk '{print $2}')
echo "best layer by rel: $BEST"
cand s_$BEST --layer $BEST
cand pl_8_32 --per-layer 8:32
cand s_${BEST}_a2 --layer $BEST --alpha 2.0
echo "== done $(date)"
