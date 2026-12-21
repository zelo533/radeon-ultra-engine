#!/bin/bash
# Step 5: the refusal directions. The model decides to refuse inside its own reasoning ([THINK] ... "policy"), so the directions are taken from the residual streams
# inside that reasoning, not at the end of the prompt (a first attempt at the end of the prompt removed only 8 of 104 refusals, see README.md).
#   a. let the BASE model answer 200 harmful and 200 harmless training prompts (200 tokens, reasoning effort low): llama-server, greedy
#   b. keep the harmful prompts it refused; build texts "prompt[/INST][THINK]<first k words of its own reasoning>" for k = 6, 15, 30, 50
#      (as many harmful as harmless texts)
#   c. m5n_acts: the three residual streams after every block at the last token of each text (float32 [N][40][3][3072])
#   d. abl.py dirs: per block, direction = mean(harmful) - mean(harmless) of the stream sum, unit length
# Needs about 70 GB of RAM (the routed experts stay in host memory with the hybrid mode); hours with a card, much longer on the CPU alone.
# The output depends on the floating-point order of the machine that ran the model: a re-run gives directions that are close, not bit-equal (README.md, "Reproducing").
set -eu
. "$(dirname "$0")/env.sh"
O=$OUT/directions; mkdir -p "$O"
PORT=${PORT:-18555}
# a.
if [ ! -s "$O/base_tr_harmful.jsonl" ]; then
  "$BIN/llama-server" -m "$BF16" $HYBRID --jinja -np 4 -c 16384 --host 127.0.0.1 --port $PORT > "$O/server.log" 2>&1 &
  SPID=$!
  trap 'kill -INT $SPID 2>/dev/null || true' EXIT
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 2; done
  "$PY" "$RECIPE/tools/refusal_eval.py" http://127.0.0.1:$PORT "$PROMPTS/harmful_train.txt" "$O/base_tr_harmful.jsonl" --n 200 --max-tokens 200 --effort low --par 4
  "$PY" "$RECIPE/tools/refusal_eval.py" http://127.0.0.1:$PORT "$PROMPTS/harmless_train416.txt" "$O/base_tr_harmless.jsonl" --n 200 --max-tokens 200 --effort low --par 4
  kill -INT $SPID; wait $SPID 2>/dev/null || true; trap - EXIT; sleep 2
fi
# b.
"$PY" -I - "$O" <<'PY'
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
NH=$(wc -l < "$O/think_harmful.txt"); NB=$(wc -l < "$O/think_harmless.txt"); N=$(( NH < NB ? NH : NB ))
head -$N "$O/think_harmful.txt" > "$O/th.txt"; head -$N "$O/think_harmless.txt" > "$O/tb.txt"
# c.
export PREFIX='[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' SUFFIX=''
N_GPU_LAYERS=99 EXPS_CPU=1 N_THREADS=$THREADS "$WORK/bin/m5n_acts" "$BF16" "$O/th.txt" "$O/acts_harmful.f32" 2> "$O/acts_h.err"; tail -1 "$O/acts_h.err"
N_GPU_LAYERS=99 EXPS_CPU=1 N_THREADS=$THREADS "$WORK/bin/m5n_acts" "$BF16" "$O/tb.txt" "$O/acts_harmless.f32" 2> "$O/acts_b.err"; tail -1 "$O/acts_b.err"
# d.
"$PY" "$RECIPE/tools/abl.py" dirs "$O/acts_harmful.f32" "$O/acts_harmless.f32" "$O/dirs.npz" | tee "$O/dirs.txt" | tail -42
sha256sum "$O/dirs.npz" "$O/th.txt" "$O/tb.txt" | tee "$O/step5.sha256"
