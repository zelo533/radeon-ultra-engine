#!/bin/bash
# Builds the oracle tools out of tree against the read-only llama.cpp tree ($RUE_LLAMACPP).
# Run on the box inside the container:   tools/box run KEY -- 'bash $RUE_SRC/tools/oracle/build.sh'
# Result: $RUE_DEV/oracle-build/oracle_{tok,acts,logits}; with ORACLE_INSTALL=1 they are also copied to $RUE_LAB/oracle/bin.
set -euo pipefail
B="${RUE_DEV:?run through tools/box}/oracle-build"
cmake -S "$RUE_SRC/tools/oracle" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$RUE_LLAMACPP" > "$RUE_DEV/runs/oracle-cmake.log" 2>&1 \
  || { tail -30 "$RUE_DEV/runs/oracle-cmake.log"; exit 1; }
cmake --build "$B" -j 16 2>&1 | tail -60
if [ "${ORACLE_INSTALL:-0}" = 1 ]; then
  mkdir -p "$RUE_LAB/oracle/bin"
  cp -f "$B"/oracle_tok "$B"/oracle_acts "$B"/oracle_logits "$RUE_LAB/oracle/bin/"
  ls -l "$RUE_LAB/oracle/bin"
fi
