#!/bin/bash
# Build oracle_batch on the box (inside the container):  tools/box run KEY -- 'bash $RUE_SRC/src/tok/tools/oracle_batch/build.sh'
set -euo pipefail
B="$RUE_DEV/oracle-batch-build"
cmake -S "$RUE_SRC/src/tok/tools/oracle_batch" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$RUE_LLAMACPP" \
  -DRUE_ORACLE_DIR="$RUE_SRC/tools/oracle" > "$RUE_DEV/runs/oracle-batch-cmake.log" 2>&1 || { tail -30 "$RUE_DEV/runs/oracle-batch-cmake.log"; exit 1; }
cmake --build "$B" -j 16 2>&1 | tail -30
