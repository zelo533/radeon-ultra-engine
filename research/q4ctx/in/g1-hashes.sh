# q4ctx gate 1: below 64K the output is the output of v1.2.0 (bench hash, serve hashes), at the default context and at 131,072
. $RUE_DEV/in/qlib.sh; date; $CAND/src/cli/rue version | head -1
bench cand $CAND; bench base $BASE
for d in none mtp dflash2 auto; do serve cand $CAND "" $d 65536 code,think 1 1; done
for d in none auto; do serve cand $CAND "" $d 65536 code,think 1 0; done
for d in none mtp dflash2 auto; do serve cand131 $CAND "" $d 131072 code,think 1 1; done
for d in none auto; do serve cand131 $CAND "" $d 131072 code,think 1 0; done
serve cand $CAND "" auto 65536 edit8k,ctx40k 1 0
serve cand131 $CAND "" auto 131072 edit8k,ctx40k 1 0
serve cand131 $CAND "" none 131072 ctx5k,ctx60k 2 0
serve cand $CAND "" none 65536 ctx5k,ctx60k 2 0
serve cand131-chunk2048 $CAND "RUE_PREFILL_CHUNK=2048" auto 131072 edit8k,ctx40k 1 0
serve cand131-chunk1024 $CAND "RUE_PREFILL_CHUNK=1024" auto 131072 edit8k,ctx40k 1 0
serve cand131-chunk2048 $CAND "RUE_PREFILL_CHUNK=2048" none 131072 ctx5k,ctx60k 2 0
finish
