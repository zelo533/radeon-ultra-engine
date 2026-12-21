# Differential run for a tekken vocabulary (Mistral 5 Nano, pre = "tekken-num3"): oracle_batch (llama.cpp) against rue-tok
# on every corpus file, encode in four modes (plain, --special, --add-special, both) and decode of the special-mode ids
# with and without special pieces, plus the decode of every id of the vocabulary alone.
# On the box, with RUE_MODEL = a vocab-only GGUF of the model (BOX_MODEL in the box config):
#   tools/box run KEY -t 1800 -f src/tok/tools/diff_tekken.sh
# Before: oracle_batch/build.sh; rue-tok built into $RUE_DEV/build-tok (TOKBUILD=1 here builds it: tok + deps only);
# corpus files in $RUE_DEV/tkc (mkcorpus_tekken.py) and wherever DIRS points.
# Prints one line per file and mode; differing lines are shown (first three).
set -u
export RUE_NGRAM=
O=$RUE_DEV/oracle-batch-build/oracle_batch
if [ "${TOKBUILD:-0}" = 1 ]; then
  nice -n 19 cmake -S $RUE_SRC -B $RUE_DEV/build-tok -G Ninja -DCMAKE_BUILD_TYPE=Release -DRUE_COMPONENTS=common,json,gguf,tok \
    > $RUE_DEV/runs/build-tok.log 2>&1 && nice -n 19 cmake --build $RUE_DEV/build-tok -j 8 --target rue_tok_tool 2>&1 | tail -3
fi
R="$RUE_DEV/build-tok/src/tok/rue-tok --model $RUE_MODEL"
W=${TKW:-$RUE_DEV/tkdiff}; mkdir -p $W
bad=0; n=0
show() {   # src oracle mine
  python3 - "$@" <<'PY'
import sys
src=open(sys.argv[1],'rb').read().split(b'\n')
a=open(sys.argv[2]).read().split('\n'); b=open(sys.argv[3]).read().split('\n')
k=0
for i,(x,y) in enumerate(zip(a,b)):
    if x!=y:
        k+=1
        if k<=3: print('  line',i,'src',src[i][:160] if i < len(src) else b'','\n   oracle',x[:200],'\n   mine  ',y[:200])
print('  differing lines:',sum(1 for x,y in zip(a,b) if x!=y),'of',len(a),'len',len(a),len(b))
PY
}
cmpout() {   # name src oracle mine
  n=$((n+1))
  if cmp -s "$3" "$4"; then r=IDENTICAL; else r=DIFFERENT; bad=$((bad+1)); fi
  printf "%-40s lines=%-7d %s\n" "$1" "$(wc -l < "$3")" $r
  [ $r = DIFFERENT ] && show "$2" "$3" "$4"
}
FILES=${FILES:-"$(ls $RUE_DEV/m5ncorpus/*.txt $RUE_DEV/tkc/*.txt) ${EXTRA:-}"}
for f in $FILES; do
  b=$(basename $f)
  for mode in plain special add special+add; do
    of=""; rf=""
    case $mode in special) of="--parse-special"; rf="--special";; add) of="--add-special"; rf="--add-special";;
      special+add) of="--parse-special --add-special"; rf="--special --add-special";; esac
    nice -n 19 $O lines $f $of > $W/$b.$mode.oracle 2>/dev/null
    nice -n 19 $R lines $rf $f > $W/$b.$mode.mine
    cmpout "$b $mode" $f $W/$b.$mode.oracle $W/$b.$mode.mine
  done
  for d in special nospecial; do
    df=""; [ $d = nospecial ] && df="--no-special"
    nice -n 19 $O detok $W/$b.special+add.oracle $df > $W/$b.detok-$d.oracle 2>/dev/null
    nice -n 19 $R detok $df $W/$b.special+add.oracle > $W/$b.detok-$d.mine
    cmpout "$b detok-$d" $W/$b.special+add.oracle $W/$b.detok-$d.oracle $W/$b.detok-$d.mine
  done
done
for f in ${WHOLE:-$(ls $RUE_DEV/m5ncorpus/*.txt)}; do   # whole files: newlines inside the text
  b=$(basename $f)
  for mode in plain special; do
    of=""; rf=""; [ $mode = special ] && of="--parse-special" && rf="--special"
    nice -n 19 $O lines $f --whole $of > $W/$b.whole-$mode.oracle 2>/dev/null
    nice -n 19 $R lines --whole $rf $f > $W/$b.whole-$mode.mine
    cmpout "$b whole-$mode" $f $W/$b.whole-$mode.oracle $W/$b.whole-$mode.mine
  done
done
NV=$($R info | python3 -c 'import json,sys; print(json.load(sys.stdin)["n_vocab"])')
seq 0 $((NV-1)) > $W/allids.txt
for d in special nospecial; do
  df=""; [ $d = nospecial ] && df="--no-special"
  nice -n 19 $O detok $W/allids.txt $df > $W/allids.$d.oracle 2>/dev/null
  nice -n 19 $R detok $df $W/allids.txt > $W/allids.$d.mine
  cmpout "every id ($NV) detok-$d" $W/allids.txt $W/allids.$d.oracle $W/allids.$d.mine
done
echo "RESULT: $n comparisons, $bad different"
