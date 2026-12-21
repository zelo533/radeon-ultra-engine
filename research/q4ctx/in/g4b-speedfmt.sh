# q4ctx: speed and VRAM of the cache formats at 131,072 (plain decode at depth 0 / 64K / 118K, code with drafting at 118K, prompt reading of the depth requests), through rue serve
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f doc118k.txt ] || (cd $CANDB && ./src/engine/rue-iq --filler $RUE_DEV/data/wp.txt --filler-tokens 118000 --dump-filler $RUE_DEV/data/doc118k.txt)
vramMiB() { echo $(( $(cat /sys/class/drm/card[0-9]/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1) / 1048576 )); }
for f in ${FORMATS:-f16 q8 q8q4 nvfp4}; do
  for d in none auto; do
    free_card; port=$((19950 + RANDOM % 40))
    (cd $CANDB && exec ./src/cli/rue serve --backend gpu --ctx 131072 --kv $f --draft $d --port $port --quiet) > /tmp/spf-$port.log 2>&1 & sp=$!
    for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
    echo "SERVER kv $f draft $d: vram idle $(vramMiB) MiB"
    ( while kill -0 $sp 2>/dev/null; do echo "$(vramMiB)" >> /tmp/spf-$port.samples; sleep 0.5; done ) & smp=$!
    if [ $d = none ]; then python3 $RUE_DEV/in/speed_ctx.py --port $port --doc $RUE_DEV/data/doc118k.txt --doc-tokens 118000 --depths 0,64000,118000 --kinds plain --tag "$f/$d"
    else python3 $RUE_DEV/in/speed_ctx.py --port $port --doc $RUE_DEV/data/doc118k.txt --doc-tokens 118000 --depths 0,118000 --kinds code,think --tag "$f/$d"; fi
    kill $smp 2>/dev/null
    echo "SERVER kv $f draft $d: vram peak $(sort -n /tmp/spf-$port.samples | tail -1) MiB"
    kill $sp 2>/dev/null; wait $sp 2>/dev/null; rm -f /tmp/spf-$port.samples; sleep 2
  done
done
finish
