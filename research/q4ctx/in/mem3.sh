# q4ctx memory, the auto policy of the prompt-read chunk (contexts above 65,536 cells), per context and draft mode
export SERVEENV=${SERVEENV-RUE_WS_DUMP=1}
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
export PROMPTFILE=1 ONLY=ctx60k
export RUNS="c131-auto:$CANDB:131072:auto c131-mtp:$CANDB:131072:mtp c131-none:$CANDB:131072:none c98-auto:$CANDB:98304:auto c80-auto:$CANDB:81920:auto c131-r400-c512:$CANDB:131072:auto:RUE_VRAM_RESERVE_MIB=400,RUE_PREFILL_CHUNK=512 c131-r0-c2048:$CANDB:131072:auto:RUE_VRAM_RESERVE_MIB=0,RUE_PREFILL_CHUNK=2048 c65-ref:$CANDB:65536:auto"
. $RUE_DEV/in/mem1.sh
