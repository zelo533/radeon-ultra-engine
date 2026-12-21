# q4ctx gate: the card suites of the release gate in parts (PART=a / b1 / b2 / c / d / e), the build is $CANDB (default: the q4ctx build)
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
cd $CANDB; $CANDB/src/cli/rue version | head -1
case "$PART" in
  a)  R='^(gpu_decode|gpu_qa|gpu_round|gpu_mtp|gpu_dflash2|gpu_window)'; X='wide|_q4k|_q5k' ;;
  b1) R='^gpu_(prefill|kernel)'; X='wide|_q4k|_q5k' ;;
  b2) R='^gpu_pfpoison'; X='wide|_q4k|_q5k' ;;
  c)  R='^gpu_kv128k'; X='NEVERMATCH' ;;
  d)  R='^q8_gpu_(decode|qa|round|mtp|window|prefill)'; X='wide|_q4k|_q5k|kv128k' ;;
  e)  R='^kvf_.*(prefill_rows256|window_cross2051|window_ctx8k|mtp_catchup)'; X='NEVERMATCH' ;;
  f)  R='^(gpu_pfpoison_(snap|draft|chain|chunkcap|lifetime)|gpu_prefill_switches)$'; X='NEVERMATCH' ;;
esac
free_card
timeout ${SUITE_TIMEOUT:-3300} ctest -R "$R" -E "$X" --output-on-failure 2>&1 | grep -aE 'Test +#|tests passed|FAIL|\*\*\*|differ|Total|Passed|Failed|Timeout' | cut -c1-200
[ ${PIPESTATUS[0]} = 0 ] || BAD=1
finish
