#!/bin/bash
# Row-exactness of every window kernel at every column count 9..16, or the given ones (kernel level, the card): for each width N the kernel runs with COLS = N on random and adversarial data
# and every output word of every column is compared with the reference (rue-kbench parity; the columns are independent rows, the reference computes each from its own inputs).
# The column counts that are not in a kernel's default sweep (9..11, 13..15) are selected with --variant cols=N; the other axes stay at their defaults (--defaults), or all of them
# for the kernels whose variant count is small.
#   usage: kbench_widths.sh [KBENCH] [WIDTHS...]        (default: rue-kbench in the build tree, widths 9 10 11 12 13 14 15 16)
# Exit code 0 only when every run matched.
KB=${1:-src/kernels/rue-kbench}
shift || true
WIDTHS=${*:-9 10 11 12 13 14 15 16}
fail=0; empty=0
run() {   # kernel, extra args...
  local out rc
  out=$("$KB" parity "$@" 2>&1); rc=$?
  echo "$out" | grep -E "^parity:|FAIL" | head -5
  [ $rc -eq 0 ] || fail=1
  # a run that selected no variant proves nothing: it counts as a failure, not as a pass
  echo "$out" | grep -q "^parity: 0 runs" && { echo "  NOTHING RAN (no valid variant for the shapes)"; empty=1; fail=1; }
}
for N in $WIDTHS; do
  echo "== COLS = $N"
  # kernels whose problem takes the column count from the variant alone (every parity shape applies)
  for K in mv_f dec_iq_mv hc_norm hc_up hc_write hc_head_down ple_mix ple_proj act32_pack moe_shd moe_plan head_exact mv_k; do
    echo -n "$K cols=$N: "
    run "$K" --variant "cols=$N" --defaults
  done
  # the forms the window plan runs at this width (the default variants of moe_gu and moe_down are those of the plain token): the plan made by the router product, moe_gu on the plan for
  # every weight type, the decode-once form of moe_down; then the slot-split form that a switch still selects.
  echo -n "router_plan cols=$N: "
  run router_plan --variant "cols=$N" --defaults
  W=512; [ "$N" -le 8 ] && W=256
  echo -n "moe_gu cols=$N (plan): "
  run moe_gu --variant "cols=$N,wg=$W,plan=1,dec1=1,late=1,tbl=6,t=0|2|3|4|5" --defaults
  echo -n "moe_gu cols=$N (plan, IQ1_M): "
  run moe_gu --variant "cols=$N,wg=$W,plan=1,late=1,t=6,tbl=1,pipe=0" --defaults
  echo -n "moe_down cols=$N (decode once): "
  run moe_down --variant "cols=$N,win=3,wg=128,sh=1,wr=1,t=0|1|2|3" --defaults
  echo -n "moe_down cols=$N (slot-split, columns per barrier phase 4): "
  run moe_down --variant "cols=$N,sps=2,wg=128,cb=4,sh=1,wr=1" --defaults
  # kernels whose shape names the column count (ncols must equal cols): a dense window, one across the 64-cell chunk boundary, a sparse one, one at a long context
  for K in attn_prep attn_part attn_merge idx_score; do
    for SH in "ncols=$N,pos=100" "ncols=$N,pos=60" "ncols=$N,pos=2100,sparse=1" "ncols=$N,pos=8001,sparse=1"; do
      echo -n "$K $SH: "
      case "$K:$SH" in attn_prep:*sparse*|idx_score:*sparse*) SH=${SH%,sparse=1};; esac
      run "$K" --variant "cols=$N" --defaults --shape "$SH"
    done
  done
  # gdn_delta: one window, and the replay of M rows then a window of N rows (M up to 16, the 8 rows loaded up front and the rest read in the loop)
  for SH in "ncols=$N,pos=100,chain=1" "ncols=$N,pos=0,chain=1" "ncols=$N,pos=100,chain=1,nrep=$N" "ncols=$N,pos=100,chain=1,nrep=9" "ncols=$N,pos=100,chain=1,nocommit=1" "ncols=$N,pos=100,chain=1,store=1"; do
    echo -n "gdn_delta $SH: "
    run gdn_delta --variant "cols=$N" --defaults --shape "$SH"
  done
done
[ $empty -eq 0 ] || echo "kbench_widths: some kernel / width combinations ran nothing (see NOTHING RAN)"
[ $fail -eq 0 ] && echo "kbench_widths: all runs matched" || echo "kbench_widths: FAILED"
exit $fail
