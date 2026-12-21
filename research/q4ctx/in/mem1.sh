# q4ctx memory: VRAM + GTT (spill) of one rue serve per (build, ctx, draft), idle after load and peak during a long request.
# usage env: RUNS="label:build:ctx:draft ..."  (build = path to build dir)
. $RUE_DEV/in/qlib.sh
SERVEENV=${SERVEENV-RUE_WS_DUMP=1}
vramMiB() { echo $(( $(cat /sys/class/drm/card[0-9]/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1) / 1048576 )); }
gttMiB() { echo $(( $(cat /sys/class/drm/card[0-9]/device/mem_info_gtt_used 2>/dev/null | sort -n | tail -1) / 1048576 )); }
for r in $RUNS; do
  IFS=: read l b c d e <<<"$r"; e=${e//,/ }
  free_card; base_v=$(vramMiB); base_g=$(gttMiB)
  port=$((19300 + RANDOM % 300))
  (cd $b && exec env $SERVEENV $e ./src/cli/rue serve --backend gpu --ctx $c --port $port --draft $d) > /tmp/mem-$port.log 2>&1 & sp=$!
  for i in $(seq 1 300); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  sleep 2; idle_v=$(vramMiB); idle_g=$(gttMiB)
  peak_v=$idle_v; peak_g=$idle_g
  ( while kill -0 $sp 2>/dev/null; do echo "$(vramMiB) $(gttMiB)" >> /tmp/mem-$port.samples; sleep 0.3; done ) & smp=$!
  if [ -n "${PROMPTFILE:-}" ]; then
    timeout 900 python3 $SPEED --port $port --rounds 1 --only ${ONLY:-ctx60k} > /tmp/mem-$port.speed 2>&1
  fi
  kill $smp 2>/dev/null
  if [ -s /tmp/mem-$port.samples ]; then peak_v=$(sort -n /tmp/mem-$port.samples | awk '{print $1}' | sort -n | tail -1); peak_g=$(awk '{print $2}' /tmp/mem-$port.samples | sort -n | tail -1); fi
  echo "MEM $l ctx=$c draft=$d env=[$e] base=${base_v}/${base_g} idle: vram=${idle_v} gtt=${idle_g} MiB   peak: vram=${peak_v} gtt=${peak_g} MiB"
  cp /tmp/mem-$port.log $RUE_DEV/runs/mem-$l.log
  grep -aE "ws-dump (ws|parity): total" /tmp/mem-$port.log | cut -c1-200
  grep -aiE "sequence state|prefill: chunk|without the DFlash2|drafter on the card|mtp drafter|weights .* GiB|output head|attention cache" /tmp/mem-$port.log | cut -c1-260 | head -12
  if [ -s /tmp/mem-$port.speed ]; then grep -a 'gen ' /tmp/mem-$port.speed | cut -c1-240 || true; grep -a 'gen ' /tmp/mem-$port.speed >/dev/null || tail -6 /tmp/mem-$port.speed | cut -c1-240; fi
  tail -3 /tmp/mem-$port.log | cut -c1-200
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; rm -f /tmp/mem-$port.samples; sleep 2
done
