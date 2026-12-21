# q4ctx: which drafters load at 131,072 cells with each compressed format (--draft auto), chunk chosen by the policy
export SERVEENV=${SERVEENV-RUE_WS_DUMP=1}
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
export RUNS="c131-q8:$CANDB:131072:auto:RUE_KV=q8 c131-q8q4:$CANDB:131072:auto:RUE_KV=q8q4 c131-nvfp4:$CANDB:131072:auto:RUE_KV=nvfp4"
. $RUE_DEV/in/mem1.sh
