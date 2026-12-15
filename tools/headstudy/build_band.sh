#!/bin/bash
# on the box (after tools/box build KEY rue-kbench): builds ktop_band (CPU study of the gather of the K-list head) against the rue libs in $RUE_BUILD
set -euo pipefail
B=$RUE_BUILD
mkdir -p "$RUE_DEV/headstudy-build"
g++ -O2 -march=native -std=c++20 -Wall -Wextra -Wno-unused-parameter -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/ktop_band.cpp" \
  $B/src/kernels/librue_kernels.a $B/src/vk/librue_vk.a $B/src/quant/librue_quant.a $B/src/gguf/librue_gguf.a $B/src/common/librue_common.a \
  -lvulkan -lpthread -o "$RUE_DEV/headstudy-build/ktop_band"
echo built "$RUE_DEV/headstudy-build/ktop_band"
