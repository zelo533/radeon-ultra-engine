K=$RUE_BUILD/src/kernels/rue-kbench
for n in head_pre head_pre_real head_rescore head_rescore_real head_guard head_plan head_final head_final_stat; do
  echo "=== $n"; $K parity $n 2>&1 | grep -v "^# device" | grep -v " ok (max" | head -12
  $K parity $n 2>&1 | grep -c " ok (max" 
done
