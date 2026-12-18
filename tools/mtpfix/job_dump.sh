#!/bin/bash
# job_dump.sh: one card job of the draft-block dump. The caller sets TAG, FROM, TO, and optionally BENCH=1 (the benchmark thinking request first, its text hash is printed),
# BUDGET (seconds of sending), DUMP=0 (no dump: the same requests without it).
# (RUE_BUILD, RUE_SRC, RUE_DEV come from the caller.) Starts `rue serve --draft mtp` with RUE_MTP_DUMP, sends the requests of data/prompts.jsonl with drive.py, stops the server.
set -o pipefail
cd $RUE_BUILD; cat /proc/loadavg
OUT=$RUE_DEV/data/$TAG
mkdir -p $OUT
PORT=$((18700 + RANDOM % 200))
if [ "${DUMP:-1}" = 1 ]; then export RUE_MTP_DUMP=$OUT/mtp; fi
./src/cli/rue serve --backend gpu --ctx 16384 --port $PORT --quiet --draft mtp > $OUT/serve.log 2>&1 &
SP=$!
for i in $(seq 1 300); do curl -s localhost:$PORT/health >/dev/null 2>&1 && break; sleep 1; done
echo "server up after $i s"
[ -n "${BENCH:-}" ] && python3 $RUE_SRC/tools/bench/rue_speed.py --port $PORT --rounds 1 --only think 2>&1 | cut -c1-220
python3 $RUE_SRC/tools/mtpfix/drive.py --port $PORT --prompts $RUE_DEV/data/prompts.jsonl --out $OUT/manifest.jsonl --from ${FROM:-0} --to ${TO:-0} --budget ${BUDGET:-540} 2>&1 | cut -c1-200
kill $SP; wait $SP 2>/dev/null
ls -la $OUT; [ -f $OUT/mtp.rec ] && echo "records: $(( $(stat -c %s $OUT/mtp.rec) / 9308 ))"; tail -3 $OUT/serve.log; cat /proc/loadavg
