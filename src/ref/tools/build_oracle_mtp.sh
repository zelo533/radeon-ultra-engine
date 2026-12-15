#!/bin/bash
# Builds oracle_mtp out of tree against the read-only llama.cpp tree ($RUE_LLAMACPP). Run through tools/box run.
# Result: $RUE_DEV/oracle-mtp-build/oracle_mtp
set -euo pipefail
B="${RUE_DEV:?run through tools/box}/oracle-mtp-build"
cmake -S "$RUE_SRC/src/ref/tools" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$RUE_LLAMACPP" -DORACLE_DIR="$RUE_SRC/tools/oracle" > "$RUE_DEV/runs/oracle-mtp-cmake.log" 2>&1 \
  || { tail -30 "$RUE_DEV/runs/oracle-mtp-cmake.log"; exit 1; }
cmake --build "$B" -j 8 2>&1 | tail -40
