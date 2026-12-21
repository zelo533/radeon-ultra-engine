# q4ctx gate 4: speed and VRAM at 16K / 32K / 64K / 128K, f16, v1.2.0 against this build; prompt reading (rue-prefillparity bench) and the three decode kinds through rue serve
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f wp700.txt ] || head -c 700000 wp.txt > wp700.txt
[ -f doc118k.txt ] || (cd $CANDB && ./src/engine/rue-iq --filler $RUE_DEV/data/wp.txt --filler-tokens 118000 --dump-filler $RUE_DEV/data/doc118k.txt)
vramMiB() { echo $(( $(cat /sys/class/drm/card[0-9]/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1) / 1048576 )); }
gttMiB() { echo $(( $(cat /sys/class/drm/card[0-9]/device/mem_info_gtt_used 2>/dev/null | sort -n | tail -1) / 1048576 )); }
# prompt reading: N tokens read from an empty sequence, 3 repetitions (the first includes warm-up)
for spec in "base:$BASE:65536" "cand:$CANDB:65536" "cand131:$CANDB:131072"; do
  IFS=: read l b c <<<"$spec"
  for n in 16000 32000 64000 120000; do
    [ $n -ge $c ] && continue
    [ "$l" != cand131 ] && [ $n -gt 64000 ] && continue
    free_card
    echo "READ $l ctx=$c n=$n: $(cd $b && timeout 900 ./src/engine/rue-prefillparity --mode bench --n $n --kv $((n + 64)) --gen 3 --src text:$RUE_DEV/data/wp700.txt 2>&1 | grep -a 'bench rep' | sed 's/(.*//' | tr '\n' ' ')"
  done
done
# the three decode kinds at depth, per server: base / cand at 65,536; cand at 131,072; plain = --draft none, code / think = --draft auto
run_server() {  # LABEL BUILD CTX DRAFT DEPTHS KINDS
  local l=$1 b=$2 c=$3 d=$4 depths=$5 kinds=$6 port=$((19900 + RANDOM % 90))
  free_card
  (cd $b && exec ./src/cli/rue serve --backend gpu --ctx $c --draft $d --port $port --quiet) > /tmp/spd-$port.log 2>&1 & local sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "SERVER $l ctx=$c draft=$d: vram idle $(vramMiB) MiB gtt $(gttMiB) MiB"
  ( while kill -0 $sp 2>/dev/null; do echo "$(vramMiB) $(gttMiB)" >> /tmp/spd-$port.samples; sleep 0.5; done ) & local smp=$!
  python3 $RUE_DEV/in/speed_ctx.py --port $port --doc $RUE_DEV/data/doc118k.txt --doc-tokens 118000 --depths $depths --kinds $kinds --tag "$l/$d"
  kill $smp 2>/dev/null
  echo "SERVER $l ctx=$c draft=$d: vram peak $(awk '{print $1}' /tmp/spd-$port.samples | sort -n | tail -1) MiB, gtt peak $(awk '{print $2}' /tmp/spd-$port.samples | sort -n | tail -1) MiB"
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; rm -f /tmp/spd-$port.samples; sleep 2
}
run_server base $BASE 65536 none 0,16000,32000,60000 plain
run_server base $BASE 65536 auto 0,16000,32000,60000 code,think
run_server cand $CANDB 65536 none 0,16000,32000,60000 plain
run_server cand $CANDB 65536 auto 0,16000,32000,60000 code,think
run_server cand131 $CANDB 131072 none 0,16000,32000,64000,118000 plain
run_server cand131 $CANDB 131072 auto 0,16000,32000,64000,118000 code,think
finish
