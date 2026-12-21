# q4ctx memory experiments at --ctx 131072 --draft auto: prompt-read chunk, packing, with the prompt reader of the bench (ctx60k); does DFlash2 still attach, what does the card hold, how fast is the read
export SERVEENV=${SERVEENV-RUE_WS_DUMP=1}
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
export PROMPTFILE=1 ONLY=ctx60k
export RUNS="c131-auto:$CANDB:131072:auto c131-4096:$CANDB:131072:auto:RUE_PREFILL_CHUNK=4096 c131-2048:$CANDB:131072:auto:RUE_PREFILL_CHUNK=2048 c131-1024:$CANDB:131072:auto:RUE_PREFILL_CHUNK=1024 c131-512:$CANDB:131072:auto:RUE_PREFILL_CHUNK=512 c131-auto-mtp:$CANDB:131072:mtp c131-auto-none:$CANDB:131072:none c65-4096-ref:$CANDB:65536:auto"
. $RUE_DEV/in/mem1.sh
