#!/bin/bash
# rue-card-sum.sh LABEL: one line for a finished rue-card-run.sh run, ending in OK or STOP and why. Exit 0 = OK.
# The answers are compared with the reference: the hashes of your own stock run (card-tune/reference, written by
# the first clean run without settings). A run without settings that has no reference to compare with writes it.
#   RUE_CARD_OUT   where the runs' files are (default: card-tune)
L=${1:?LABEL}; O=$(realpath -m "${RUE_CARD_OUT:-card-tune}"); f=$O/$L.out; ref=$O/reference
[ -e "$f" ] || { echo "$L | no output"; exit 2; }
why=""
set_=$(head -1 "$f" | sed 's/.*settings: //; s/ (20.*//')
grep -q '^### end' "$f" || why="$why did_not_finish"
[ -e "$O/$L.abort" ] && why="$why abort:$(tr ' ' '_' < "$O/$L.abort")"
refval() { grep "^$1 " "$ref" 2>/dev/null | cut -d' ' -f2; }
newref=""
# bandwidth test
st=$(grep '^stream rc=' "$f" | tail -1)
get() { echo "$st" | sed -n "s/.*$1=\([0-9.]*\).*/\1/p"; }
best=$(get best); med=$(get median); bad=$(get bad); big=$(get big)
if [ -n "$st" ]; then [ "$bad" = 0 ] || why="$why stream_bad=$bad"; [ "$(get configs)" -gt 0 ] 2>/dev/null || why="$why stream_did_not_run"; fi
# plain bench: every run must give the reference's token hash
plain=$(grep -o 'us = [0-9.]* tok/s' "$f" | awk '{printf "%s ", $3}')
hashes=$(grep -o 'fnv1a [0-9a-f]*' "$f" | cut -d' ' -f2 | sort -u)
if [ -n "$hashes" ]; then
  want=$(refval plain)
  if [ -z "$want" ]; then [ "$(echo "$hashes" | wc -l)" = 1 ] && newref="$newref plain=$hashes" || why="$why plain_hashes_differ_within_the_run"
  else [ "$hashes" = "$want" ] || why="$why plain_hash_mismatch"; fi
fi
# server requests: the answer hash is the 10-hex field of each line
speed() { grep "^$1	" "$f" | sed -n "s/^[^|]*$2 [0-9]* at \([0-9.]*\) tok.s.*/\1/p" | tr '\n' ' '; }   # the client's figure, left of the bar
for n in code think edit8k ctx40k; do
  h=$(grep "^$n	" "$f" | tr '\t' '\n' | grep -E '^[0-9a-f]{10}$' | sort -u)
  [ -n "$h" ] || continue
  want=$(refval $n)
  if [ -z "$want" ]; then [ "$(echo "$h" | wc -l)" = 1 ] && newref="$newref $n=$h" || why="$why ${n}_hashes_differ_within_the_run"
  else [ "$h" = "$want" ] || why="$why ${n}_hash_mismatch"; fi
done
code=$(speed code gen); think=$(speed think gen); e8=$(speed edit8k read); c40=$(speed ctx40k read)
soak=$(grep '^soak rounds=' "$f" | tail -1)
if [ -n "$soak" ]; then
  echo "$soak" | grep -q 'bad=0 ' || why="$why soak_bad"
  sh=$(echo "$soak" | sed -n 's/.* hash=\([0-9a-f]*\) .*/\1/p'); sw=$(echo "$soak" | sed -n 's/.* reference=\([0-9a-f]*\)$/\1/p')
  if [ -z "$sw" ]; then [ -n "$sh" ] && newref="$newref soak=$sh"; fi
  soak=$(echo "$soak" | sed 's/ hash=.*//')
fi
suites=$(grep -E 'tests passed|tests failed' "$f" | tail -1 | cut -c1-60); if [ -n "$suites" ]; then echo "$suites" | grep -q '^100% tests passed' || why="$why suites_failed"; fi
kerr=$(sed -n 's/^### end kernel_errors=\([0-9]*\).*/\1/p' "$f"); [ "${kerr:-0}" = 0 ] || why="$why kernel_errors=$kerr"
grep -q 'refused\|no clock control\|run as root\|a password is required' "$f" && why="$why setting_refused"
after=$(sed -n 's/^--- after setting: //p' "$f" | cut -c1-90); reset=$(sed -n 's/^--- reset: //p' "$f" | cut -c1-90)
[ -n "$reset" ] || why="$why NO_RESET_LINE"
t=$(awk -F'|' '{if($5>h)h=$5; if($6>m)m=$6; if($4>p)p=$4; if($4>150000000){s+=$4;n++}} END{printf "hot=%d mem=%d Wmax=%d Wload=%d", h/1000, m/1000, p/1e6, (n?s/n/1e6:0)}' "$O/$L.card" 2>/dev/null)
# a clean run without settings fills in the reference
if [ -z "$why" ] && [ -z "$set_" ]; then
  for kv in $newref; do grep -q "^${kv%%=*} " "$ref" 2>/dev/null || echo "${kv%%=*} ${kv#*=}" >> "$ref"; done
  [ -n "$best" ] && ! grep -q '^stream ' "$ref" 2>/dev/null && echo "stream $best" >> "$ref"
elif [ -n "$newref" ] && [ -n "$set_" ]; then why="$why no_reference_yet(run_a_stock_run_first)"; fi
verdict=OK; [ -n "$why" ] && verdict="STOP:$why"
echo "$L | set: ${set_:-stock} | after: $after | reset: $reset | stream best=$best median=$med big=$big bad=$bad | plain $plain| code $code| think $think| edit8k $e8| ctx40k $c40| $soak $suites| $t | kernel_errors=${kerr:-?} | $verdict" | tr -s ' '
[ -z "$why" ]
