K=$RUE_BUILD/src/kernels/rue-kbench
E=$RUE_DEV/headstudy-build/head_e2e
S=$RUE_DEV/khead/study
X=$RUE_DEV/khead/x
echo "=== regression parity"
for n in head_exact head_exact_real head_pre head_pre_real head_rescore head_rescore_real head_guard head_plan head_final head_final_stat; do
  echo "--- $n"; $K parity $n 2>&1 | grep -v "^# device" | grep -v " ok (max" | tail -4
done
echo "=== e2e greedy hi2 nc32 (kappa table x1.5)"
$E --x code=$X/code.f32 --x prose=$X/prose.f32 --x long=$X/long.f32 --x think=$X/think.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 16000 --kmerge 1 2>&1 | tail -12
echo "=== e2e sampling hi3 nc32"
$E --x code=$X/code.f32 --x prose=$X/prose.f32 --x long=$X/long.f32 --x think=$X/think.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 16000 --kmerge 20 --sample 1 2>&1 | tail -12
echo "=== e2e HELD-OUT (unseen files), greedy hi2 nc32 kappa x1.5 from the calibration sets"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 26590 --kmerge 1 2>&1 | tail -6
echo "=== e2e HELD-OUT, sampling hi3 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 26590 --kmerge 20 --sample 1 2>&1 | tail -6
echo "=== e2e HELD-OUT, greedy hi2 nc32 with kappa x1.0 (how much margin does 1.5 buy)"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.0 --pb 2 --nc 32 --npos 26590 --kmerge 1 2>&1 | tail -4
