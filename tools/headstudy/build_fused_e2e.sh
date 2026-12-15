#!/bin/bash
# on the box (after tools/box build thead rue-kbench): builds head_fused_e2e (GPU) and gumbel_chi2 (CPU) against the rue libs in $RUE_BUILD
set -euo pipefail
B=$RUE_BUILD
mkdir -p "$RUE_DEV/headstudy-build"
g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/head_fused_e2e.cpp" \
  $B/src/kernels/librue_kernels.a $B/src/vk/librue_vk.a $B/src/quant/librue_quant.a $B/src/gguf/librue_gguf.a $B/src/common/librue_common.a \
  -lvulkan -lpthread -o "$RUE_DEV/headstudy-build/head_fused_e2e"
g++ -O2 -std=c++20 -Wall -Wextra -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/gumbel_chi2.cpp" -lpthread -o "$RUE_DEV/headstudy-build/gumbel_chi2"
echo built head_fused_e2e gumbel_chi2
g++ -O2 -std=c++20 -Wall -Wextra -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/ksample_chi2.cpp" -lpthread -o "$RUE_DEV/headstudy-build/ksample_chi2"
echo built "$RUE_DEV/headstudy-build/ksample_chi2"
