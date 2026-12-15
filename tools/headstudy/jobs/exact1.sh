K=$RUE_BUILD/src/kernels/rue-kbench
$K parity head_exact 2>&1 | grep -v "ok (max" | tail -15
$K parity head_exact --shape rows=1025 2>&1 | tail -3
$K parity head_exact_real 2>&1 | tail -8
$K bench head_exact --shape rows=248320 --variant cols=1,kout=1,mode=0,wl=0,rpw=4 --no-verify 2>&1 | tail -4
