K=$RUE_BUILD/src/kernels/rue-kbench
E=$RUE_DEV/headstudy-build/head_e2e
S=$RUE_DEV/khead/study
X=$RUE_DEV/khead/x
b() { $K bench "$@" --no-verify 2>&1 | grep "^bench"; }
echo "=== parity (all variants)"
for n in head_exact head_exact_real head_rescore head_rescore_real head_guard head_plan head_final head_final_stat; do
  echo "--- $n"; $K parity $n 2>&1 | grep -a -E "FAIL|parity:" | head -8
done
echo "--- head_pre (cols 1|8, rpw 1|4|16, all nc/pb)"; $K parity head_pre --variant cols=1\|8,rpw=1\|4\|16 2>&1 | grep -a -E "FAIL|parity:" | head -8
echo "--- head_pre_real"; $K parity head_pre_real --variant cols=1\|8,rpw=4 2>&1 | grep -a -E "FAIL|parity:" | head -8
echo "=== e2e HELD-OUT greedy hi2 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 26590 --kmerge 1 2>&1 | tail -3
echo "=== e2e HELD-OUT sampling hi3 nc32"
$E --x hold=$X/hold.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 26590 --kmerge 20 --sample 1 2>&1 | tail -3
echo "=== e2e calibration sets greedy hi2 nc32 / sampling hi3 nc32 (8000 positions each)"
$E --x code=$X/code.f32 --x prose=$X/prose.f32 --x long=$X/long.f32 --x think=$X/think.f32 --kappa $S/kappa_g_hi2.f32 --mult 1.5 --pb 2 --nc 32 --npos 8000 --kmerge 1 2>&1 | tail -6
$E --x code=$X/code.f32 --x prose=$X/prose.f32 --x long=$X/long.f32 --x think=$X/think.f32 --kappa $S/kappa_g_hi3.f32 --mult 1.5 --pb 3 --nc 32 --npos 8000 --kmerge 20 --sample 1 2>&1 | tail -6
echo "=== bench"
for c in 1 2 4 8; do b head_exact --shape rows=248320 --variant cols=$c,kout=1,mode=0,wl=0,rpw=4; b head_exact --shape rows=248320 --variant cols=$c,kout=20,mode=0,wl=0,rpw=4; done
b head_exact --shape rows=248320 --variant cols=8,kout=20,mode=0,wl=0,rpw=2
b head_exact --shape rows=248320 --variant cols=8,kout=20,mode=0,wl=0,rpw=1
b head_exact --shape rows=248320 --variant cols=1,kout=20,mode=0,wl=0,rpw=16
for r in 4 8 16; do b head_exact --shape rows=248320,pairs=1 --variant cols=1,kout=20,mode=1,wl=0,rpw=$r; done
b head_exact --shape rows=248320,pairs=16 --variant cols=1,kout=20,mode=1,wl=0,rpw=8
b head_exact --shape rows=248320,pairs=64 --variant cols=1,kout=20,mode=1,wl=0,rpw=8
b head_exact --shape rows=248320,pairs=1,grid=243 --variant cols=1,kout=20,mode=1,wl=0,rpw=4
b head_exact --shape rows=248320,pairs=1,grid=1944 --variant cols=1,kout=20,mode=1,wl=0,rpw=4
for pb in 2 3; do for nc in 16 32; do for c in 1 8; do b head_pre --shape rows=248320 --variant cols=$c,nc=$nc,pb=$pb,rpw=4; done; done; done
b head_pre --shape rows=248320 --variant cols=8,nc=32,pb=2,rpw=2
b head_pre --shape rows=248320 --variant cols=1,nc=32,pb=2,rpw=2
b head_pre --shape rows=248320 --variant cols=1,nc=32,pb=3,rpw=2
for nc in 16 32; do for c in 1 8; do b head_rescore --shape rows=248320,cols=$c --variant nc=$nc,kout=20; done; done
b head_rescore --shape rows=248320,cols=1 --variant nc=32,kout=1
b head_guard --shape nwg=243,kg=1 --variant nc=32
b head_guard --shape nwg=243,kg=20 --variant nc=32
b head_plan --shape nwg=243,cols=1
b head_final --shape nwg=243,cols=1,kmerge=20,fb=1
b head_final --shape nwg=243,cols=1,kmerge=1,fb=0
b head_final --shape nwg=243,cols=8,kmerge=20,fb=1
b head_final --shape nwg=243,cols=8,kmerge=1,fb=0
