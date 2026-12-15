#!/bin/bash
# Developer helper: it expects the lab layout of tools/box.conf.example (see spike/bw/README.md); to run the spike by hand use the Makefile.
# GPU job wrapper:  job.sh <name> <timeout seconds for the whole job> @<file with one bw argument line per line>
#               or  job.sh <name> <timeout seconds> <bw arguments...>
# Each bw invocation runs inside the build environment under `timeout`. The card state is sampled once per second into
# results/<name>.card; the run is aborted if the hot spot (temp2) reaches 112 C. Safe to re-run (it truncates its logs).
set -u
name=$1; tmo=$2; shift 2
# on the build machine: LAB = the lab directory (default $HOME/rue-lab), ENVW = a wrapper that runs its arguments in the build environment (default: none)
LAB=${RUE_LAB:-$HOME/rue-lab}; ENVW=${RUE_ENV_WRAPPER:-}
D=$LAB/spike-bw
cd "$D" || exit 1
mkdir -p results
out=results/$name
card=/sys/class/drm/card0/device
hw=$(ls -d $card/hwmon/hwmon* 2>/dev/null | head -1)
rd() { local v; read -r v < "$1" 2>/dev/null && echo "$v" || echo "NA"; }
: > "$out.card"; : > "$out.log"; rm -f "$out.pid"
echo "# job $name started $(date -Is) args: $*" >> "$out.card"
echo "# columns: epoch|mclk active|sclk active|gpu_busy_percent|vram_used|power (uW, average)|temp2 (hot spot, milli-C)" >> "$out.card"
if [ "${1#@}" != "$1" ]; then mapfile -t cmds < "${1#@}"; else cmds=("$*"); fi
(
  n=0
  while [ ! -e "$out.done" ] && [ $n -lt 2400 ]; do
    m=$(grep '\*' $card/pp_dpm_mclk 2>/dev/null | tr -s ' ' | tr '\n' ';'); s=$(grep '\*' $card/pp_dpm_sclk 2>/dev/null | tr -s ' ' | tr '\n' ';')
    t=$(rd $hw/temp2_input); p=$(rd $hw/power1_average); [ "$p" = NA ] && p=$(rd $hw/power1_input)
    echo "$(date +%s.%N)|${m:-NA}|${s:-NA}|$(rd $card/gpu_busy_percent)|$(rd $card/mem_info_vram_used)|$p|$t" >> "$out.card"
    if [ "$n" = 3 ]; then echo "# power_dpm_force_performance_level: $(rd $card/power_dpm_force_performance_level)" >> "$out.card"; fi
    if [ "$t" != NA ] && [ "$t" -ge 112000 ] && [ -e "$out.pid" ]; then echo "# ABORT temp2=$t" >> "$out.card"; kill -TERM "$(cat "$out.pid")" 2>/dev/null; fi
    n=$((n+1)); sleep 1
  done
) &
spid=$!
rm -f "$out.done"
deadline=$((SECONDS + tmo)); rc=0
for line in "${cmds[@]}"; do
  [ -z "$line" ] && continue
  rem=$((deadline - SECONDS)); if [ $rem -lt 15 ]; then echo "### SKIPPED (job time budget used up): $line" >> "$out.log"; continue; fi
  echo "### bw $line" >> "$out.log"
  envpart=""; args="$line"
  if [[ "$line" == *" :: "* ]]; then envpart="${line%% :: *}"; args="${line#* :: }"; fi   # "VAR=x VAR2=y :: bw args"
  # shellcheck disable=SC2086
  timeout -k 20 "$rem" $ENVW env $envpart build/bw $args >> "$out.log" 2>&1 &
  pid=$!; echo $pid > "$out.pid"
  wait $pid; r=$?; [ $r -ne 0 ] && rc=$r
  echo "### rc=$r" >> "$out.log"
done
rm -f "$out.pid"; touch "$out.done"
wait $spid 2>/dev/null; rm -f "$out.done"
echo "# exit code $rc, vram_used after: $(rd $card/mem_info_vram_used)" >> "$out.card"
exit $rc
