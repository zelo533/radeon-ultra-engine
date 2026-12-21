# q4ctx: KL of each cache format against f16 on a long real text (rue-kvab --text): 100,000 tokens read by the batched read, then 200 teacher-forced decode steps with the logits head; --control: f16 with the 100,000 tokens read by decode steps instead (the noise floor)
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data $RUE_DEV/runs; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt
[ -f wp700.txt ] || head -c 700000 wp.txt > wp700.txt
cd $CANDB
first=1
for f in ${FORMATS:-q8 q8q4 nvfp4 q8-norot f16-rot}; do
  free_card
  ctl=""; [ $first = 1 ] && ctl="--control"; first=0
  echo "=== rue-kvab --kv $f $ctl (depth ${FEED:-100000}, ${STEPS:-200} positions)"
  timeout 3000 ./src/engine/rue-kvab --text $RUE_DEV/data/wp700.txt --feed ${FEED:-100000} --steps ${STEPS:-200} --cells ${CELLS:-100400} --kv $f $ctl 2>&1 | grep -aE "^==|positions|text:|cache \(" | cut -c1-240
done
finish
