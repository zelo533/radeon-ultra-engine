K=$RUE_BUILD/src/kernels/rue-kbench
b() { $K bench "$@" --no-verify 2>&1 | grep "^bench"; }
for pb in 2 3; do for c in 2 4; do b head_pre --shape rows=248320 --variant cols=$c,nc=32,pb=$pb,rpw=4; done; done
for c in 2 4; do b head_rescore --shape rows=248320,cols=$c --variant nc=32,kout=20; done
b head_exact --shape rows=248320 --variant cols=3,kout=20,mode=0,wl=0,rpw=4 2>&1 | head -2
