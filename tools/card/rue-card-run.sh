#!/bin/bash
# rue-card-run.sh: one measured run of the card with given settings, reset to defaults when it ends.
# The procedure and what the numbers mean: docs/CARD-TUNING.md.
#
#   tools/card/rue-card-run.sh LABEL MODE [SETTING ...]
#     LABEL     a name for this run's files (letters, digits, - and _)
#     MODE      what to measure, comma separated, in order:
#                 mem     the bandwidth test (about 70 s), then the plain bench three times
#                 plain   the plain bench three times
#                 speed   the server: a code and a thinking request with drafting, then two long prompts read
#                 suites  the engine's card test suites (about 45 minutes)
#                 soak    the plain bench in a loop for SOAK seconds, a bandwidth test every fourth round
#     SETTING   one rue-card-root command in quotes: "mclk 1300"  "volt -25"  "profile compute"
#               none = a stock run. The first clean stock run with a mode writes that mode's reference.
#
#   RUE_BUILD      the engine's build directory                (default: build)
#   RUE_SRC        the source tree                             (default: the tree this script is in)
#   RUE_MODEL      the model file, as for every rue program
#   RUE_BW         the bandwidth test                          (default: $RUE_SRC/spike/bw; needs `make` there once)
#   RUE_CARD_OUT   where the run's files go                    (default: card-tune)
#   RUE_CARD_ROOT  how to run the root script                  (default: sudo -n $RUE_SRC/tools/card/rue-card-root)
#   RUE_RUN        a prefix for every engine program, e.g. a container wrapper (default: none)
#   SOAK           seconds for the soak mode                   (default: 600)
#   SOAK_TOKENS    tokens per soak round                       (default: 6000, about 24 s of card time each)
#   RUE_CARD_AFTER_RESET  a command to run after the reset, e.g. your own fan tool (default: none)
#
# Order of events: a once-per-second record of the card starts; a load wakes the card (its clock controls only
# exist while it is awake); the settings are written; the measurements run; the card is reset while a load still
# holds it awake. The reset also runs when the script fails or is interrupted. Exit 0 = clean, 1 = a stop condition
# was met (the last line says which), 2 = the run could not be made.
set -u
L=${1:?LABEL}; MODE=${2:?MODE}; shift 2
[[ "$L" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "LABEL: letters, digits, - and _ only"; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=${RUE_SRC:-$(cd "$HERE/../.." && pwd)}
BUILD=$(realpath "${RUE_BUILD:-build}") || exit 2
BWDIR=${RUE_BW:-$SRC/spike/bw}
O=$(realpath -m "${RUE_CARD_OUT:-card-tune}"); mkdir -p "$O"
ROOT=${RUE_CARD_ROOT:-sudo -n $HERE/rue-card-root}
RUN=${RUE_RUN:-}
SOAK=${SOAK:-600}
out=$O/$L.out; ref=$O/reference
export RUE_BUILD=$BUILD RUE_SRC=$SRC RUE_DEV=$O

# The card: the amdgpu device with the most video memory (a CPU's built-in graphics has far less).
card=; top=0
for d in /sys/class/drm/card[0-9]*/device; do
  [ "$(cat "$d/vendor" 2>/dev/null)" = 0x1002 ] || continue
  v=$(cat "$d/mem_info_vram_total" 2>/dev/null || echo 0)
  [ "$v" -gt "$top" ] && { top=$v; card=$d; }
done
[ -n "$card" ] || { echo "no amdgpu card found"; exit 2; }
hw=$(ls -d "$card"/hwmon/hwmon* 2>/dev/null | head -1)
# Stop 10 C under the card's own critical values (hot spot temp2, memory temp3).
hotmax=$(( $(cat "$hw/temp2_crit" 2>/dev/null || echo 110000) - 10000 ))
memmax=$(( $(cat "$hw/temp3_crit" 2>/dev/null || echo 108000) - 10000 ))

exec 3>&1; exec > "$out" 2>&1          # the run's log goes to its file; the summary line goes to the caller
echo "### $L mode=$MODE settings: $* ($(date -Is)) card=$(cat "$card/device" 2>/dev/null) limits hot=$((hotmax/1000)) mem=$((memmax/1000))"
rm -f "$O/$L.abort" "$O/$L.card"
k0=$(journalctl -k -b --no-pager 2>/dev/null | grep -c -i amdgpu)

state() { echo "state: mclk=$(grep '\*' "$card/pp_dpm_mclk" 2>/dev/null | tr -s ' ') sclk=$(grep '\*' "$card/pp_dpm_sclk" 2>/dev/null | tr -s ' ') W=$(( $(cat "$hw/power1_average" 2>/dev/null || echo 0) / 1000000 )) hot=$(( $(cat "$hw/temp2_input" 2>/dev/null || echo 0) / 1000 )) mem=$(( $(cat "$hw/temp3_input" 2>/dev/null || echo 0) / 1000 ))"; }
bw() { ( cd "$BWDIR" && $RUN build/bw "$@" ); }
stop_loads() { pkill -TERM -x bw 2>/dev/null; pkill -TERM -f 'rue-gpuparity|src/cli/rue serve|ctest|rue_speed' 2>/dev/null; }

( while :; do
    t2=$(cat "$hw/temp2_input" 2>/dev/null); t3=$(cat "$hw/temp3_input" 2>/dev/null)
    echo "$(date +%s)|$(grep '\*' "$card/pp_dpm_mclk" 2>/dev/null | tr -s ' ')|$(grep '\*' "$card/pp_dpm_sclk" 2>/dev/null | tr -s ' ')|$(cat "$hw/power1_average" 2>/dev/null)|$t2|$t3"
    if [ "${t2:-0}" -ge "$hotmax" ] || [ "${t3:-0}" -ge "$memmax" ]; then echo "too hot: hot=$t2 mem=$t3" > "$O/$L.abort"; stop_loads; fi
    sleep 1
  done ) >> "$O/$L.card" 2>/dev/null &
SAMP=$!
KEEP=
keep_on()  { ( while :; do timeout 600 bash -c "cd '$BWDIR' && $RUN build/bw stream 2.5" >/dev/null 2>&1; done ) & KEEP=$!; }   # a load that keeps the card awake
keep_off() { [ -n "$KEEP" ] && { pkill -TERM -P "$KEEP" 2>/dev/null; kill "$KEEP" 2>/dev/null; pkill -TERM -x bw 2>/dev/null; wait "$KEEP" 2>/dev/null; KEEP=; sleep 1; }; }
od_line() { $ROOT status 2>&1 | awk '/^OD_MCLK/{m=1;next} /^OD_VDDGFX_OFFSET/{v=1;next} /^OD_/{m=0;v=0} m&&$1=="1:"{printf "top memory clock %s ",$2} v{printf "offset %s ",$1; v=0} /^profile:|^level:/{printf "%s ",$0} END{print ""}'; }
resetdone=0
reset_card() {
  [ $resetdone = 1 ] && return; resetdone=1
  [ -n "$KEEP" ] || keep_on; sleep 3
  echo "--- reset: $($ROOT reset >/dev/null 2>&1; od_line)"
  [ -n "${RUE_CARD_AFTER_RESET:-}" ] && { echo "--- after reset: $(bash -c "$RUE_CARD_AFTER_RESET" 2>&1 | tail -1)"; }
  keep_off
}
trap 'reset_card; kill $SAMP 2>/dev/null' EXIT

# 1. wake the card, 2. write the settings
keep_on; sleep 8
fail=0
for c in "$@"; do echo "--- set: $c"; $ROOT $c 2>&1 || fail=1; done      # word splitting of $c is intended
echo "--- after setting: $(od_line)"
[ $fail = 1 ] && echo "a setting was refused" > "$O/$L.abort"
keep_off

# 3. the measurements
plain() { ( cd "$BUILD" && $RUN ./src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384 2>&1 ) | grep "per step\|fnv" | tr '\n' ' ' | cut -c1-230; echo; }
stream() {
  ( cd "$BWDIR" && timeout 900 $RUN build/bw stream 2.5 ) > "$O/$L-stream.log" 2>&1
  echo "stream rc=$? configs=$(grep -c '^S|' "$O/$L-stream.log") bad=$(grep '^S|' "$O/$L-stream.log" | grep -c 'ok=0') best=$(grep '^S|' "$O/$L-stream.log" | sed 's/.*GBps=//' | sort -g | tail -1) median=$(grep '^S|' "$O/$L-stream.log" | sed 's/.*GBps=//' | sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}') big=$(grep '^SIZE' "$O/$L-stream.log" | tail -1 | sed -n 's/.*cold us=[0-9.]* GBps=\([0-9.]*\).*/\1/p')"
}
serve_speed() {   # DRAFT ONLY ROUNDS CTX
  local port=$((18900 + RANDOM % 300)) sp
  ( cd "$BUILD" && exec $RUN ./src/cli/rue serve --backend gpu --ctx "$4" --port $port --quiet --draft "$1" ) > "$O/$L-serve.log" 2>&1 & sp=$!
  for i in $(seq 1 240); do curl -s localhost:$port/health >/dev/null 2>&1 && break; sleep 1; done
  $RUN python3 "$SRC/tools/bench/rue_speed.py" --port $port --rounds "$3" --only "$2" --out "$O/$L-speed.jsonl" 2>&1 | grep "gen " | cut -c1-200
  kill $sp 2>/dev/null; pkill -TERM -f "rue serve --backend gpu --ctx $4 --port $port" 2>/dev/null; wait $sp 2>/dev/null; sleep 2
}
for m in ${MODE//,/ }; do
  [ -e "$O/$L.abort" ] && break
  date +"== $L $m %T"; state
  case $m in
    mem)    stream; state; for i in 1 2 3; do plain; done; state ;;
    plain)  for i in 1 2 3; do plain; done; state ;;
    speed)  serve_speed auto code,think 2 16384; state; serve_speed none edit8k,ctx40k 2 65536; state ;;
    suites) ( cd "$BUILD" && $RUN ctest -R "gpu_decode|gpu_qa|gpu_round|gpu_window|gpu_mtp|gpu_dflash2|gpu_prefill|gpu_pfpoison" 2>&1 ) | grep -v "Start " | tail -12; state ;;
    soak)   # long plain runs back to back (the card is busy most of the time), a bandwidth test every fourth round.
            # A soak without settings writes the reference hash of the long run; a soak with settings needs it.
            end=$((SECONDS + SOAK)); n=0; bad=0; want=$(grep '^soak ' "$ref" 2>/dev/null | cut -d' ' -f2); first=
            while [ $SECONDS -lt $end ] && [ ! -e "$O/$L.abort" ]; do n=$((n+1))
              r=$( ( cd "$BUILD" && $RUN ./src/engine/rue-gpuparity --mode bench --tokens "${SOAK_TOKENS:-6000}" --kv 16384 2>&1 ) | grep -o 'fnv1a [0-9a-f]*' | cut -d' ' -f2 | tail -1)
              [ -n "$first" ] || first=$r
              if [ -z "$r" ]; then bad=$((bad+1)); echo "soak round $n gave no answer"
              elif [ "$r" != "${want:-$first}" ]; then bad=$((bad+1)); echo "soak round $n MISMATCH: $r instead of ${want:-$first}"; fi
              [ $((n % 4)) = 0 ] && { ( cd "$BWDIR" && timeout 900 $RUN build/bw stream 2.5 ) > "$O/$L-soak-stream.log" 2>&1; b=$(grep '^S|' "$O/$L-soak-stream.log" | grep -c 'ok=0'); [ "$b" = 0 ] || { bad=$((bad+1)); echo "soak round $n stream bad=$b"; }; }
            done
            echo "soak rounds=$n bad=$bad seconds=$SOAK hash=${first:-none} reference=${want:-none}"; state ;;
    *)      echo "unknown mode $m" ;;
  esac
done
date +"== $L done %T"

# 4. back to the card's defaults, then the verdict
reset_card
kill $SAMP 2>/dev/null
k1=$(journalctl -k -b --no-pager 2>/dev/null | grep -c -i amdgpu)
kerr=0
if [ "$k1" -gt "$k0" ]; then
  kerr=$(journalctl -k -b --no-pager | grep -i amdgpu | tail -n $((k1-k0)) | grep -i -E 'error|fail|timed out|timeout|reset|hang|fault|ecc|invalid|retrain|corrupt' | grep -v -i 'optional .* ucode is not available' | tee "$O/$L.kernel" | wc -l)
fi
echo "### end kernel_errors=$kerr ($(date -Is))"
exec >&3 2>&1
RUE_CARD_OUT=$O bash "$HERE/rue-card-sum.sh" "$L"
