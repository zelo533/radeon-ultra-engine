# Differential run: oracle_batch lines (llama.cpp) against rue-tok lines on every corpus file, both parse_special modes.
# On the box:  tools/box run KEY -t 1400 -f src/tok/tools/diff_corpus.sh      (after: mkcorpus.py, oracle_batch/build.sh, build)
# FILES="a.txt b.txt" restricts it. Prints one line per file and mode and the volume; differing lines are shown.
C=$RUE_DEV/corpus; O=$RUE_DEV/oracle-batch-build/oracle_batch; R=$RUE_BUILD/src/tok/rue-tok
W=$RUE_DEV/diffout; mkdir -p $W
tot=0; bad=0
for f in ${FILES:-src.txt multi.txt soup_valid.txt soup_bytes.bin special.txt weird_ws.txt longlines.txt tokens.bin}; do
  for mode in plain special; do
    flag=""; [ $mode = special ] && flag="--parse-special" && rflag="--special" || rflag=""
    t0=$(date +%s%N)
    $O lines $C/$f $flag > $W/$f.$mode.oracle 2>/dev/null
    t1=$(date +%s%N)
    $R lines $rflag $C/$f > $W/$f.$mode.mine
    t2=$(date +%s%N)
    sz=$(stat -c %s $C/$f); nl=$(wc -l < $W/$f.$mode.oracle)
    if cmp -s $W/$f.$mode.oracle $W/$f.$mode.mine; then r=IDENTICAL; else r=DIFFERENT; bad=$((bad+1)); fi
    tot=$((tot+sz))
    printf "%-16s %-8s bytes=%d lines=%d oracle=%dms mine=%dms %s\n" $f $mode $sz $nl $(( (t1-t0)/1000000 )) $(( (t2-t1)/1000000 )) $r
    if [ $r = DIFFERENT ]; then
      python3 - $C/$f $W/$f.$mode.oracle $W/$f.$mode.mine <<'PY'
import sys
src=open(sys.argv[1],'rb').read().split(b'\n')
a=open(sys.argv[2]).read().split('\n'); b=open(sys.argv[3]).read().split('\n')
n=0
for i,(x,y) in enumerate(zip(a,b)):
    if x!=y:
        n+=1
        if n<=3: print('  line',i,'src',src[i][:200],'\n   oracle',x[:200],'\n   mine  ',y[:200])
print('  differing lines:',sum(1 for x,y in zip(a,b) if x!=y),'of',len(a), 'len',len(a),len(b))
PY
    fi
  done
done
echo "TOTAL bytes (both modes counted once each): $tot  differing files/modes: $bad"
