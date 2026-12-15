#!/bin/bash
# rue-card-ladder.sh: raise the memory clock, or lower the voltage, one step per run, and stop at the first step
# that is not clean. docs/CARD-TUNING.md says how to choose the steps and what to do with the result.
#
#   tools/card/rue-card-ladder.sh mclk 1275 1300 1325 ...      memory clock steps in MHz
#   tools/card/rue-card-ladder.sh volt -25 -50 -75 -100        voltage offset steps in mV
#
#   MODE      what each step measures (default: mem for mclk, mem,speed for volt; see rue-card-run.sh)
#   EXTRA     a setting applied with every step, e.g. EXTRA="mclk 1300" for a voltage ladder at a raised clock
#   MINGAIN   mclk only: the bandwidth test's best figure has to rise by at least this much per step, in GB/s
#             (default: half of what the step is worth, from the stock figure and the card's stock clock)
#
# A stock run opens the ladder (it writes the reference when there is none) and one more follows every third step.
# The memory clock ladder also stops when bandwidth stops rising: a memory link that is too fast first repeats
# transfers, which costs speed, long before it delivers wrong data.
set -u
KIND=${1:?mclk|volt}; shift
HERE=$(cd "$(dirname "$0")" && pwd)
export RUE_CARD_OUT=$(realpath -m "${RUE_CARD_OUT:-card-tune}"); mkdir -p "$RUE_CARD_OUT"
case $KIND in mclk) MODE=${MODE:-mem} ;; volt) MODE=${MODE:-mem,speed} ;; *) echo "mclk or volt"; exit 2 ;; esac
log=$RUE_CARD_OUT/ladder-$KIND.log; : > "$log"
say() { echo "$*" | tee -a "$log"; }
run() { bash "$HERE/rue-card-run.sh" "$@" | tee -a "$log"; return ${PIPESTATUS[0]}; }

run ${KIND}-stock0 "$MODE" || { say "LADDER STOP: the stock run itself is not clean"; exit 1; }
prev=$(grep '^stream ' "$RUE_CARD_OUT/reference" | cut -d' ' -f2)
# the stock memory clock: the highest one the card showed during the stock run
prevclk=$(awk -F'|' '{split($2,a," "); gsub(/[^0-9]/,"",a[2]); if (a[2]+0 > k) k = a[2]+0} END{print k+0}' "$RUE_CARD_OUT/${KIND}-stock0.card" 2>/dev/null)
if [ $KIND = mclk ] && [ -z "${MINGAIN:-}" ] && { [ -z "$prev" ] || [ "${prevclk:-0}" -lt 500 ]; }; then
  say "LADDER STOP: no stock bandwidth figure or stock clock to judge a step by; give MINGAIN (GB/s per step)"; exit 1
fi
last=none; n=0
for v in "$@"; do
  n=$((n+1))
  if [ $((n % 3)) = 0 ]; then run ${KIND}-stock$n "$MODE" || { say "LADDER STOP: a stock run is not clean"; break; }; fi
  if [ $KIND = mclk ]; then lab=mclk-$v; set_="mclk $v"; else lab=volt-${v#-}; set_="volt $v"; fi
  if [ -n "${EXTRA:-}" ]; then out=$(run $lab "$MODE" "$EXTRA" "$set_"); ok=$?; else out=$(run $lab "$MODE" "$set_"); ok=$?; fi
  [ $ok = 0 ] || { say "LADDER STOP at $v: not clean. Last clean step: $last"; break; }
  if [ $KIND = mclk ]; then
    best=$(echo "$out" | sed -n 's/.*stream best=\([0-9.]*\).*/\1/p' | tail -1)
    # what a step is worth: bandwidth follows the clock, so (step / clock before it) of the figure before it; half of that is asked for
    min=${MINGAIN:-$(awk -v b="$prev" -v s="$((v - prevclk))" -v c="$prevclk" 'BEGIN{printf "%.1f", b * s / c / 2}')}
    gain=$(awk -v a="$best" -v b="$prev" 'BEGIN{printf "%.1f", a - b}')
    if awk -v g="$gain" -v m="$min" 'BEGIN{exit !(g < m)}'; then
      say "LADDER STOP at $v: bandwidth $best GB/s is $gain over the step before ($prev); a clean step gains at least $min. Last clean step: $last"; break
    fi
    prev=$best; prevclk=$v
  fi
  last=$v
done
say "LADDER DONE. Last clean step: $last"
