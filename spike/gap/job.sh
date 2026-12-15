#!/bin/bash
# Queue job wrapper: job.sh <tag> <gap args...>. Records the card state once per second and runs ./gap inside the build environment.
set -u
LAB=${RUE_LAB:-$HOME/rue-lab}; ENVW=${RUE_ENV_WRAPPER:-}   # lab directory on the build machine; a wrapper that runs its arguments in the build environment (default: none)
D=$LAB/spike-gap; R=$D/results; mkdir -p "$R"; cd "$D" || exit 1
TAG=$1; shift
C=/sys/class/drm/card0/device
: > "$R/$TAG.sampler.txt"
{ echo "power_dpm_force_performance_level: $(cat $C/power_dpm_force_performance_level 2>&1)"; echo "args: $*"; date -u +%FT%TZ; } > "$R/$TAG.card.txt"
(
  while true; do
    echo "$(date +%s.%N) mclk[$(grep '\*' $C/pp_dpm_mclk | tr -s ' \n' ' ')] sclk[$(grep '\*' $C/pp_dpm_sclk | tr -s ' \n' ' ')] busy=$(cat $C/gpu_busy_percent 2>&1) vram=$(cat $C/mem_info_vram_used 2>&1) pwr_uW=$(cat $C/hwmon/hwmon*/power1_average 2>/dev/null || cat $C/hwmon/hwmon*/power1_input 2>&1) temp2_mC=$(cat $C/hwmon/hwmon*/temp2_input 2>&1)" >> "$R/$TAG.sampler.txt"
    sleep 1
  done
) &
SP=$!
timeout 800 $ENVW ./gap --shaders shaders --prefix "results/$TAG" "$@" > "$R/$TAG.jsonl" 2> "$R/$TAG.log"
RC=$?
kill $SP 2>/dev/null; wait $SP 2>/dev/null
echo "exit=$RC" >> "$R/$TAG.card.txt"
echo "job $TAG exit $RC"
exit 0
