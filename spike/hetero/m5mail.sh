#!/bin/bash
# The batch of `het mail` variants behind the README section "Mistral 5 Nano: the mail inside a token". Run from spike/hetero after `make`.
# Every variant is one process (its own device); each is bounded by `timeout -s INT` (SIGINT sets every event the card could wait on).
# SMALL=1 shrinks the stages and the iterations for a smoke test on a small GPU (HET_DEVICE_ID=<hex> picks it).
set -u
cd "$(dirname "$0")"
IT=${IT:-400}; ITW=${ITW:-1000}
if [ "${SMALL:-0}" = 1 ]; then BASE="--dev-mib 512 --mix-mb 8 --route-kb 1024 --post-kb 512"; IT=10; ITW=10; else BASE=""; fi
LIST=${LIST:-all}
n=0
v() {   # v LABEL ITERS ARGS...
  local label=$1 iters=$2; shift 2
  n=$((n+1))
  if [ "$LIST" != all ] && ! [[ ",$LIST," == *",$label,"* ]]; then return; fi
  echo "=== $n $label: $*"
  timeout -s INT 150 ./build/het mail $BASE --label "$label" --iters "$iters" --hold 50 "$@" 2>&1 | grep -v '^# device'
  echo "exit ${PIPESTATUS[0]}"
}
./build/het devs | sed -n '1,40p'
uptime
if [ "${SET:-1}" = 3 ]; then
# third batch: the time from the layer's start (the card past the previous wait) to the host seeing the mail, which the router-end latency hides when
# the router itself runs late (a small dispatch that overlaps a streaming dispatch finishes late)
v bar           $ITW --after bar
v du-bar        $IT  --after bar --mt ducached
v d-du          $ITW --data direct --after none --mt ducached
v d-du-r64      $ITW --data direct --after none --mt ducached --route-kb 64
v d-du-bar      $ITW --data direct --after bar --mt ducached
v d-du-r64-bar  $ITW --data direct --after bar --mt ducached --route-kb 64
v d-ca-bar      $IT  --data direct --after bar
v patb-du       $IT  --data patb --after none --mt ducached
v none          $IT  --after none
v bar-h100      $IT  --after bar --hold 100
v d-du-bar-h100 $IT  --data direct --after bar --mt ducached --hold 100
v d-du-h100     $IT  --data direct --after none --mt ducached --hold 100
v d-du-r64-h100 $IT  --data direct --after none --mt ducached --route-kb 64 --hold 100
v bar-long      $IT  --after bar --mix-mb 200
v d-du-bar-long $IT  --data direct --after bar --mt ducached --mix-mb 200
v bar-again     $ITW --after bar
v d-du-bar-again $ITW --data direct --after bar --mt ducached
uptime
exit 0
fi
if [ "${SET:-1}" = 2 ]; then
# second batch: does the direct form need a flush at all? A 64 KiB router (one workgroup: the mail is written at the router's end, no stream after it),
# no barrier anywhere between the mail and the wait (one mixer stage, no timestamps around the wait), the compute queue and a long token
v d-du-r64      $ITW --data direct --after none --mt ducached --route-kb 64
v d-du-r64-ctl  $ITW --data direct --after none --mt ducached --route-kb 64 --mix-n 1 --tsw 0
v d-du-ctl      $IT  --data direct --after none --mt ducached --mix-n 1 --tsw 0
v d-du8-r64     $IT  --data direct --after none --mt du --route-kb 64
v d-ca-r64      $IT  --data direct --after none --route-kb 64
v d-ca-r64-ctl  100  --data direct --after none --route-kb 64 --mix-n 1 --tsw 0
v d-wc-r64      $IT  --data direct --after none --mt wc --route-kb 64
v sh-du-r64     $IT  --after none --mt ducached --route-kb 64
v bar-r64       $IT  --after bar --route-kb 64
v d-du-r64-xchg $IT  --data direct --serial xchg --after none --mt ducached --route-kb 64
v d-du-comp     $IT  --queue comp --data direct --after none --mt ducached --route-kb 64
v d-du-long     $IT  --data direct --after none --mt ducached --route-kb 64 --mix-mb 200
v d-du-long-m3  $IT  --data direct --after none --mt ducached --route-kb 64 --mix-mb 200 --marks 3
v d-du-h100     $IT  --data direct --after none --mt ducached --route-kb 64 --hold 100
# a separate mail dispatch that writes the data itself (no read of the router's output): without (pat) and with (patb) the compute barrier before it
v pat-du        $IT  --data pat  --after none --mt ducached
v patb-du       $IT  --data patb --after none --mt ducached
v pat-du-ctl    $IT  --data pat  --after none --mt ducached --mix-n 1 --tsw 0
v patb-du-ctl   $IT  --data patb --after none --mt ducached --mix-n 1 --tsw 0
v pat-ca        $IT  --data pat  --after none
v pat-ca-ctl    100  --data pat  --after none --mix-n 1 --tsw 0
# when did the mail dispatch finish? (a timestamp right after it; no flush is pending there)
v ts-2          $IT  --after ts
v patb-du-ts    $IT  --data patb --after ts --mt ducached
v bar-ts-2      $IT  --after bar,ts
v bar-3         $ITW --after bar
v d-du-r64-2    $ITW --data direct --after none --mt ducached --route-kb 64
uptime
exit 0
fi
# the design's mail form and what follows the mail
v bar          $ITW --after bar
v bar-ts       $ITW --after bar,ts
v none         $IT  --after none
v ts           $IT  --after ts
v bar-tiny     $IT  --after bar,tiny
v bar-ev       $IT  --after bar,ev
v hbar         $IT  --after hbar
# the earlier failure: no flush is emitted between the mail and the wait (one mixer stage, no timestamps around the wait)
v ctl-none-1   100  --after none --mix-n 1 --tsw 0
v ctl-bar-1    $IT  --after bar  --mix-n 1 --tsw 0
v bar-notsw    $IT  --after bar  --tsw 0
# memory types of the host mail
v wc-bar       $IT  --after bar  --mt wc
v du-none      $ITW --after none --mt du
v du-bar       $IT  --after bar  --mt du
v duc-none     $ITW --after none --mt ducached
v duc-none-1   $IT  --after none --mt ducached --mix-n 1 --tsw 0
v vram-bar     $IT  --after bar  --mt bar
v vramdu-none  $IT  --after none --mt bardu
# where the mail is written and by what
v direct-none  $IT  --data direct --after none
v direct-bar   $IT  --data direct --after bar
v direct-du    $ITW --data direct --after none --mt ducached
v xchg-bar     $IT  --serial xchg --after bar
v sh-upd-bar   $IT  --serial upd --after bar
v copy-upd-bar $IT  --data copy --serial upd --after bar
v copy-fill-bar $IT --data copy --serial fill --after bar
v copy-upd-none $IT --data copy --serial upd --after none
# the compute-only queue family
v comp-bar     $IT  --queue comp --after bar
v comp-none    $IT  --queue comp --after none
v comp-duc-none $IT --queue comp --after none --mt ducached
# event marks (the engine's fix for submits over about 1.1 ms) and a token of the real length (about 6 to 8 ms)
v bar-marks8   $IT  --after bar --marks 8
v long-bar     $IT  --after bar --mix-mb 200
v long-bar-m3  $IT  --after bar --mix-mb 200 --marks 3
v long-duc     $IT  --after none --mt ducached --mix-mb 200
v long-duc-m3  $IT  --after none --mt ducached --mix-mb 200 --marks 3
# the host's compute time against the mixer (about 90 us of card work at 60 MB)
v bar-h0       $IT  --after bar --hold 0
v bar-h100     $IT  --after bar --hold 100
v bar-h200     $IT  --after bar --hold 200
v duc-h100     $IT  --after none --mt ducached --hold 100
# the first variant again (drift inside the job)
v bar-again    $ITW --after bar
v duc-again    $ITW --after none --mt ducached
uptime
