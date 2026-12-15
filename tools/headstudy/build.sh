#!/bin/bash
# on the box (tools/box run khead -- 'bash $RUE_SRC/tools/headstudy/build.sh'): builds headdump into $RUE_DEV/headstudy-build
set -euo pipefail
B="$RUE_DEV/headstudy-build"
cmake -S "$RUE_SRC/tools/headstudy" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$RUE_LLAMACPP" > "$RUE_DEV/runs/headstudy-cmake.log" 2>&1 || { tail -30 "$RUE_DEV/runs/headstudy-cmake.log"; exit 1; }
cmake --build "$B" -j 16 2>&1 | tail -30
