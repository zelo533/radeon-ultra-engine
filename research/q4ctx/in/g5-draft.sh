# q4ctx gate 6: drafting equals plain decode at long positions (ctx 131072, f16 cache): the same greedy request with 100,000 and 130,700 tokens of reference text in front, under every draft mode
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f doc131k.txt ] || (cd $CANDB && ./src/engine/rue-iq --filler $RUE_DEV/data/wp.txt --filler-tokens 131000 --dump-filler $RUE_DEV/data/doc131k.txt)
for kvf in ${FORMATS:-f16}; do
for d in none mtp dflash2 auto; do
  free_card
  port=$((19700 + RANDOM % 150))
  (cd $CANDB && exec ./src/cli/rue serve --backend gpu --ctx 131072 --kv $kvf --draft $d --port $port --quiet) > /tmp/deq-$port.log 2>&1 & sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "== kv $kvf draft $d: vram $(( $(vram) / 1048576 )) MiB"
  for n in 100000 130700; do python3 $RUE_DEV/in/draft_eq.py --port $port --doc $RUE_DEV/data/doc131k.txt --doc-tokens 131000 --depth $n --tag "$kvf/$d" || BAD=1; done
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 2
done
done
echo "--- sha1 of the answers per depth (must be equal across the draft modes of one format):"
finish
