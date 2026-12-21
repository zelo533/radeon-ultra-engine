# q4ctx gate 2: the indexer on real text at long positions (selection vs the exact CPU top-512 of the card's scores, scores vs double precision), f16 cache, up to 131,000
. $RUE_DEV/in/qlib.sh; date
export CANDB=${CANDB:-$RUE_LAB/dev/q4ctx/build}
mkdir -p $RUE_DEV/data; cd $RUE_DEV/data
[ -f wp.txt ] || cp $RUE_LAB/dev/m5nctx/data/wp.txt wp.txt     # War and Peace (read from the m5n lab dir, not modified)
[ -f wp700.txt ] || head -c 700000 wp.txt > wp700.txt
cd $CANDB
free_card
timeout 3000 ./src/engine/rue-prefillparity --mode idxcheck --src text:$RUE_DEV/data/wp700.txt --kv 131072 --positions 2100,8192,16384,32768,65532,65536,65540,98304,131000 2>&1 | grep -av "^gpu:" | tail -30
[ ${PIPESTATUS[0]} = 0 ] || BAD=1
finish
