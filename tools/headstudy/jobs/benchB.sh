K=$RUE_BUILD/src/kernels/rue-kbench
b() { $K bench "$@" --no-verify 2>&1 | grep "^bench"; }
echo "=== head_exact (full head)"
for c in 1 2 4 8; do b head_exact --shape rows=248320 --variant cols=$c,kout=1,mode=0,wl=0,rpw=4; b head_exact --shape rows=248320 --variant cols=$c,kout=20,mode=0,wl=0,rpw=4; done
for r in 1 2 8; do b head_exact --shape rows=248320 --variant cols=1,kout=20,mode=0,wl=0,rpw=$r; done
b head_exact --shape rows=248320 --variant cols=1,kout=20,mode=0,wl=1,rpw=4
echo "=== head_exact pair mode (fallback), rows=248320, n pairs"
for n in 1 4 16 64; do b head_exact --shape rows=248320,pairs=$n --variant cols=1,kout=20,mode=1,wl=0,rpw=4; done
echo "=== head_pre"
for pb in 2 3; do for nc in 16 32; do for c in 1 8; do b head_pre --shape rows=248320 --variant cols=$c,nc=$nc,pb=$pb,rpw=4; done; done; done
for r in 1 2 8; do b head_pre --shape rows=248320 --variant cols=1,nc=32,pb=2,rpw=$r; done
echo "=== head_rescore"
for nc in 16 32; do for c in 1 8; do b head_rescore --shape rows=248320,cols=$c --variant nc=$nc,kout=20; done; done
b head_rescore --shape rows=248320,cols=1 --variant nc=32,kout=1
echo "=== head_guard / plan / final"
b head_guard --shape nwg=243,kg=1 --variant nc=32
b head_guard --shape nwg=243,kg=20 --variant nc=32
b head_plan --shape nwg=243,cols=1
b head_plan --shape nwg=243,cols=8
b head_final --shape nwg=243,cols=1,kmerge=20,fb=1
b head_final --shape nwg=243,cols=1,kmerge=1,fb=0
b head_final --shape nwg=243,cols=8,kmerge=20,fb=1
echo "=== mv_k reference (Q6_K GGUF layout) if registered"
$K list 2>&1 | grep -c mv_k
