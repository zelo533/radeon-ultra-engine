#!/bin/bash
# on the box (after tools/box build khead rue-kbench): builds head_e2e against the rue libs in $RUE_BUILD
set -euo pipefail
B=$RUE_BUILD
g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/head_e2e.cpp" \
  $B/src/kernels/librue_kernels.a $B/src/vk/librue_vk.a $B/src/quant/librue_quant.a $B/src/gguf/librue_gguf.a $B/src/common/librue_common.a \
  -lvulkan -lpthread -o "$RUE_DEV/headstudy-build/head_e2e"
echo built "$RUE_DEV/headstudy-build/head_e2e"
