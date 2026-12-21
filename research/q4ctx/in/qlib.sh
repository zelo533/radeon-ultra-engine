# q4ctx regression: CAND = the q4ctx build, BASE = v120 build (release v1.2.0). Adapted from the m5n/plan qlib.sh.
# BASE = tune/rel11 = what was published as v1.1.0. Goes to dev/v120/lib.sh on the box.
export HOME=$HOME
CAND=${CANDB:-$RUE_LAB/dev/q4ctx/build}; BASE=$RUE_LAB/dev/v120/build; SPEED=$RUE_LAB/dev/v120/src/tools/bench/rue_speed.py
BAD=0
vram() { cat /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null | sort -n | tail -1; }
free_card() {   # wait until the last process's memory is back (a start right after an exit can find the card still full); says so when it took longer than 1 s
  local t0=$(date +%s%N) i; for i in $(seq 1 300); do [ "$(vram)" -lt 1500000000 ] && break; sleep 0.2; done
  local ms=$(( ($(date +%s%N) - t0) / 1000000 )); [ $ms -gt 1000 ] && echo "    (card memory free after $ms ms, $(( $(vram) / 1048576 )) MiB in use)"; return 0
}
hash_of() { case "$1" in code) echo 4e902ff4bf;; think) echo 056a6a3ef5;; scode) echo 644a2c01c0;; sthink) echo c22b79df62;; edit8k) echo f2261a1934;; ctx40k) echo 21cc7ff84e;; *) grep -s "^$1 " $RUE_LAB/dev/rel11/refs | cut -d' ' -f2;; esac; }
bench() {   # LABEL BUILD ENV... : plain token in process
  local l=$1 b=$2; shift 2; free_card
  local o; o=$(cd $b && env "$@" timeout 120 ./src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384 2>&1)
  local h; h=$(echo "$o" | sed -n 's/.*fnv1a \([0-9a-f]*\) over.*/\1/p' | tail -1)
  local v=ok; [ "$h" = e3bc162ed7275c33 ] || { v=MISMATCH; BAD=1; }
  echo "BENCH $l wait=$(echo "$o" | sed -n 's/.*wait (GPU) \([0-9.]*\),.*/\1/p' | tail -1) tok/s=$(echo "$o" | sed -n 's/.*us = \([0-9.]*\) tok.*/\1/p' | tail -1) hash=$h $v"
  echo "$o" | grep -iE 'infinity|refused|stage edges|prefetch' | sed 's/^/    /' | cut -c1-200
  [ -n "$h" ] || echo "$o" | tail -8
}
serve() {   # LABEL BUILD "ENV..." DRAFT CTX ONLY ROUNDS SEED(0/1) [rue serve args]
  local l=$1 b=$2 e=$3 d=$4 c=$5 only=$6 n=$7 seed=$8; shift 8
  local port=$((18900 + RANDOM % 300)) x=() sp o; [ "$seed" = 1 ] && x=(--extra-json '{"temperature":null,"seed":7}')
  free_card
  (cd $b && exec env $e ./src/cli/rue serve --backend gpu --ctx $c --port $port --quiet --draft $d "$@") > /tmp/cand-$port.log 2>&1 & sp=$!
  for i in $(seq 1 240); do curl -s localhost:$port/health >/dev/null 2>&1 && break; kill -0 $sp 2>/dev/null || break; sleep 1; done
  o=$(timeout 600 python3 $SPEED --port $port --rounds $n --only $only "${x[@]}" 2>&1)
  kill $sp 2>/dev/null; wait $sp 2>/dev/null
  echo "== $l draft=$d seed=$seed load=$(cut -d' ' -f1 /proc/loadavg)"; echo "$o" | grep -a 'gen ' | cut -c1-230
  local k; for k in ${only//,/ }; do
    local key=$k; [ "$seed" = 1 ] && key=s$k
    local got; got=$(echo "$o" | grep -a "^$k" | grep -c "$(hash_of $key)")
    [ "$got" = "$n" ] && echo "   $k hash ok ($got/$n)" || { echo "   $k HASH MISMATCH ($got/$n, expected $(hash_of $key))"; BAD=1; tail -4 /tmp/cand-$port.log; }
  done; sleep 2
}
finish() { date; cat /proc/loadavg; [ $BAD = 0 ] && echo "RESULT: PASS" || echo "RESULT: FAIL"; exit $BAD; }