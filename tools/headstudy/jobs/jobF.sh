K=$RUE_BUILD/src/kernels/rue-kbench
E=$RUE_DEV/headstudy-build/head_e2e
S=$RUE_DEV/khead/study
X=$RUE_DEV/khead/x
b() { $K bench "$@" --no-verify 2>&1 | grep "^bench"; }
echo "=== parity guard/final/stat"
for n in head_guard head_final head_final_stat; do echo "--- $n"; $K parity $n 2>&1 | grep -a -E "FAIL|parity:" | head -4; done
echo "=== bench guard/final (realistic lists)"
b head_guard --shape nwg=243,kg=1 --variant nc=32
b head_guard --shape nwg=243,kg=20 --variant nc=32
b head_final --shape nwg=243,cols=1,kmerge=20,fb=1
b head_final --shape nwg=243,cols=1,kmerge=1,fb=0
b head_final --shape nwg=243,cols=8,kmerge=20,fb=1
echo "=== e2e profile on real data (hold set), COLS=1 greedy hi2 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 3000 --kmerge 1 --cols 1 --profile 1 2>&1 | tail -12
echo "=== e2e profile real data COLS=1 sampling hi3 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 3000 --kmerge 20 --sample 1 --cols 1 --profile 1 2>&1 | tail -12
echo "=== e2e profile real data COLS=8 greedy hi2 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 6000 --kmerge 1 --cols 8 --profile 1 2>&1 | tail -12
echo "=== e2e profile real data COLS=8 sampling hi3 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 6000 --kmerge 20 --sample 1 --cols 8 --profile 1 2>&1 | tail -12
echo "=== e2e COLS=1 correctness greedy (hold, 6000 positions)"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 6000 --kmerge 1 --cols 1 2>&1 | tail -3
