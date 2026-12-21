set -u
D=$MODELS
M=$D/m5n-bf16-mxfp4.gguf
B=$LLAMA/build/bin
W=$WORK
E=$ENVWRAP
O=$W/out/kl; mkdir -p $O
HY="-ngl 99 -ot exps=CPU -t 16"
test -s $M || exit 1
# wait (btrfs frees deleted extents late) up to 10 min for $1 GB free, else stop
need () { for i in $(seq 1 60); do f=$(df --output=avail -B1G "$HOME" | tail -1); [ "$f" -ge "$1" ] && return 0; sync; sleep 10; done; echo "STOP: only ${f} GB free, need $1"; exit 3; }
KEEP="--tensor-type hc_=f32 --tensor-type ssm_=f32 --tensor-type exp_probs_b=f32 --tensor-type ffn_gate_inp=f32 --tensor-type norm=f32"
kl () {  # name gguf
  $E $B/llama-perplexity -m $2 -f $W/eval/eval_all.txt $HY -c 512 --chunks 16 --kl-divergence-base $D/base16.kld --kl-divergence > $O/$1.log 2>&1
  echo "-- $1 $(stat -c %s $2) bytes"; sed -n '/====== Perplexity/,$p' $O/$1.log | grep -E "Mean PPL\(Q\)|Mean    KLD|Maximum KLD|99.0%   KLD|Median  KLD|Same top|top p" | head -8
}
if [ ! -s $D/m5n.imatrix ] || [ $(stat -c %s $D/m5n.imatrix) -lt 100000 ]; then
  echo "== imatrix on CPU $(date)"
  $E $B/llama-imatrix -m $M -f $W/corpus_all.txt -ngl 0 -t 16 -c 512 --chunks 100 -o $D/m5n.imatrix.gguf > $O/imatrix_cpu.log 2>&1; echo rc=$?; tail -3 $O/imatrix_cpu.log; ls -la $D/m5n.imatrix.gguf
  IM=$D/m5n.imatrix.gguf
else IM=$D/m5n.imatrix; fi
test -s $IM || { echo "no imatrix"; exit 4; }
v () {  # name ftype extra-args...
  local n=$1 ft=$2; shift 2
  need ${NEED:-58}
  echo "== $n $(date)"
  $E $B/llama-quantize --allow-requantize --imatrix $IM $KEEP "$@" $M $D/tmp-$n.gguf $ft 16 > $O/q_$n.log 2>&1 || { echo "quantize failed"; tail -5 $O/q_$n.log; return; }
  kl $n $D/tmp-$n.gguf; rm -f $D/tmp-$n.gguf; sync
}
# exact tier candidates (experts copied as MXFP4, only dense quantised)
v d_q8 MXFP4_MOE
NEED=56 v d_q6 MXFP4_MOE --tensor-type attn=q6_k --tensor-type ssm_in=q6_k --tensor-type ffn_up=q6_k --tensor-type ffn_down=q6_k --tensor-type latent=q6_k --tensor-type shexp=q6_k --tensor-type output=q6_k --tensor-type token_embd=q6_k
# fast tier candidates: experts requantised with imatrix, dense Q8_0
for T in iq3_s iq2_s iq2_xxs; do NEED=48 v e_$T Q8_0 --tensor-type ffn_up_exps=$T --tensor-type ffn_down_exps=$T; done
echo "== done $(date)"; df -h "$HOME" | tail -1
