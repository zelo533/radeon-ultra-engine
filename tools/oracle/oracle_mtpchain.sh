#!/bin/bash
# Builds oracle_mtpchain out of tree against the read-only llama.cpp tree ($RUE_LLAMACPP). Run through tools/box run:
#   tools/box run KEY -- 'bash $RUE_SRC/tools/oracle/oracle_mtpchain.sh'
# Result: $RUE_DEV/oracle-mtpchain-build/oracle_mtpchain
set -euo pipefail
S="${RUE_DEV:?run through tools/box}/oracle-mtpchain-src"
B="$RUE_DEV/oracle-mtpchain-build"
mkdir -p "$S"
cp "$RUE_SRC/tools/oracle/oracle_mtpchain.cmake" "$S/CMakeLists.txt"
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$RUE_LLAMACPP" -DORACLE_DIR="$RUE_SRC/tools/oracle" > "$RUE_DEV/runs/oracle-mtpchain-cmake.log" 2>&1 \
  || { tail -30 "$RUE_DEV/runs/oracle-mtpchain-cmake.log"; exit 1; }
cmake --build "$B" -j 8 2>&1 | tail -40
