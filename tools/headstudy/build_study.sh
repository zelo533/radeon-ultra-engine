#!/bin/bash
# on the box: builds headstudy against the rue libs in $RUE_BUILD (configure with -DRUE_COMPONENTS=common,gguf,quant first)
set -euo pipefail
B=$RUE_BUILD
g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Wno-unused-parameter -I"$RUE_SRC/src" "$RUE_SRC/tools/headstudy/headstudy.cpp" \
  $B/src/quant/librue_quant.a $B/src/gguf/librue_gguf.a $B/src/common/librue_common.a -o "$RUE_DEV/headstudy-build/headstudy"
echo built "$RUE_DEV/headstudy-build/headstudy"
