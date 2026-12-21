# q4ctx memory, final policy (reserve of at most 256 MiB counted for the optional parts), per context and draft mode
export SERVEENV=${SERVEENV-RUE_WS_DUMP=1}
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
export PROMPTFILE=1 ONLY=ctx60k
export RUNS="c131-auto:$CANDB:131072:auto c131-mtp:$CANDB:131072:mtp c131-dflash2:$CANDB:131072:dflash2 c131-none:$CANDB:131072:none c98-auto:$CANDB:98304:auto c65-ref:$CANDB:65536:auto"
. $RUE_DEV/in/mem1.sh
