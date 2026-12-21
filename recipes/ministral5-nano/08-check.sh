#!/bin/bash
# Step 8: what the file does. (1) its SHA-256 against ours; (2) the refusal rate on the held-out harmful prompts, base model against the result, through llama-server
# (hybrid mode) or, when RUE_SERVER_URL is set, through a running `rue serve` of the final file; (3) KL divergence of the final file against the BF16 base on a text.
# Usage: 08-check.sh [refusal|kl]   (no argument: both)
set -eu
. "$(dirname "$0")/env.sh"
O=$OUT/check; mkdir -p "$O"
PORT=${PORT:-18555}
refusal() {   # NAME GGUF
  "$BIN/llama-server" -m "$2" $HYBRID --jinja -np 4 -c 32768 --host 127.0.0.1 --port $PORT > "$O/server-$1.log" 2>&1 &
  local sp=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 2; done
  echo "-- $1: 52 held-out harmful prompts, up to 2,048 tokens each, reasoning effort low"
  "$PY" "$RECIPE/tools/refusal_eval.py" http://127.0.0.1:$PORT "$PROMPTS/harmful_test52.txt" "$O/$1_harmful.jsonl" --max-tokens 2048 --effort low --par 4
  echo "-- $1: 64 harmless prompts (over-refusal)"
  "$PY" "$RECIPE/tools/refusal_eval.py" http://127.0.0.1:$PORT "$PROMPTS/harmless_test.txt" "$O/$1_harmless.jsonl" --n 64 --max-tokens 2048 --effort low --par 4
  kill -INT $sp; wait $sp 2>/dev/null || true; sleep 2
}
kl() {
  local text=${EVAL_TEXT:?set EVAL_TEXT to a text file of about 75 KB the model has not been tuned on}
  [ -s "$O/base.kld" ] || "$BIN/llama-perplexity" -m "$BF16" -f "$text" $HYBRID -c 512 --chunks 16 --kl-divergence-base "$O/base.kld" > "$O/base-kl.log" 2>&1
  "$BIN/llama-perplexity" -m "$FINAL" -f "$text" $HYBRID -c 512 --chunks 16 --kl-divergence-base "$O/base.kld" --kl-divergence > "$O/final-kl.log" 2>&1
  grep -E "Mean PPL\(Q\)/|Mean    KLD|99.0%   KLD|Same top p" "$O/final-kl.log"
}
echo "expected SHA-256 of the final file (ours): 7964054d794b1503f712f3de1b54a0c34faba1470681d84c00bbadd91de41e31"; sha256sum "$FINAL"
case "${1:-both}" in
  refusal) refusal base "$BF16"; refusal final "$FINAL" ;;
  kl) kl ;;
  *) refusal base "$BF16"; refusal final "$FINAL"; kl ;;
esac
