#!/bin/bash
# server + tools/bench/rue_speed.py (edit8k, ctx40k) on the card. Args: CTX ROUNDS ONLY DRAFT [extra env assignments are taken from the caller]
# DRAFT = none | mtp | dflash2 | auto (what feeding the drafters costs the prompt read)
# With both prompts and ROUNDS=2 the prompts alternate, so every request is a full read; the answer hash of a prompt must be the same in both rounds.
CTX=${1:-65536}; ROUNDS=${2:-1}; ONLY=${3:-edit8k,ctx40k}; DRAFT=${4:-none}
# run it through tools/box gpu (RUE_BUILD, RUE_DEV, RUE_SRC are set there), or set them yourself: RUE_BUILD = the build directory, RUE_DEV = a scratch directory,
# RUE_SRC = the source tree
PORT=$((18500 + RANDOM % 400))
cd $RUE_BUILD
./src/cli/rue serve --backend gpu --ctx $CTX --port $PORT --draft $DRAFT --quiet > $RUE_DEV/serve-$PORT.log 2>&1 &
SP=$!
for i in $(seq 1 180); do curl -s localhost:$PORT/health >/dev/null 2>&1 && break; sleep 1; done
python3 $RUE_SRC/tools/bench/rue_speed.py --port $PORT --rounds $ROUNDS --only $ONLY --out $RUE_DEV/speed-$PORT.jsonl 2>&1 | tail -40
kill $SP; sleep 1
grep -E "prefill|gpu:" $RUE_DEV/serve-$PORT.log | tail -20
