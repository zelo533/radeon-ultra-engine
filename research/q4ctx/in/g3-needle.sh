# q4ctx gate 3: needles at 2 / 25 / 50 / 90 % of a ~118K-token text through rue serve --ctx 131072, per cache format
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f doc118k.txt ] || (cd $CANDB && ./src/engine/rue-iq --filler $RUE_DEV/data/wp.txt --filler-tokens 118000 --dump-filler $RUE_DEV/data/doc118k.txt)
for f in ${FORMATS:-f16 q8 q8q4 nvfp4}; do
  free_card
  port=$((19600 + RANDOM % 300))
  (cd $CANDB && exec ./src/cli/rue serve --backend gpu --ctx 131072 --kv $f --draft ${DRAFT:-none} --port $port --quiet) > /tmp/needle-$port.log 2>&1 & sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "== needles, --kv $f, vram $(( $(vram) / 1048576 )) MiB"
  python3 $RUE_DEV/in/needle.py --port $port --doc $RUE_DEV/data/doc118k.txt --out $RUE_DEV/runs/needle-$f.json || BAD=1
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 2
done
finish
