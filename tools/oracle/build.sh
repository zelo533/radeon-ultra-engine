#!/bin/bash
# Builds the oracle tools out of tree against a read-only llama.cpp tree.
# Run on the box inside the container:   tools/box run KEY -- 'bash $RUE_SRC/tools/oracle/build.sh'
#   default (Qwen4-35B-A3B):  tree $RUE_LLAMACPP (b344b48), result $RUE_DEV/oracle-build/oracle_{tok,acts,logits};
#                             with ORACLE_INSTALL=1 also copied to $RUE_LAB/oracle/bin
#   ORACLE_TREE=m5n (Mistral 5 Nano): tree $RUE_LLAMACPP_M5N (default $RUE_LAB/llamacpp/src-m5n, 77ea610b2), result
#                             $RUE_DEV/oracle-build-m5n/; with ORACLE_INSTALL=1 copied to $RUE_LAB/oracle/m5n/bin
set -euo pipefail
if [ "${ORACLE_TREE:-qwen4}" = m5n ]; then
  TREE="${RUE_LLAMACPP_M5N:-${RUE_LAB:?run through tools/box}/llamacpp/src-m5n}"
  B="${RUE_DEV:?run through tools/box}/oracle-build-m5n"
  INST="$RUE_LAB/oracle/m5n/bin"
  EXTRA=(-DORACLE_M5N=ON)
else
  TREE="${RUE_LLAMACPP:?run through tools/box}"
  B="${RUE_DEV:?run through tools/box}/oracle-build"
  INST="$RUE_LAB/oracle/bin"
  EXTRA=()
fi
mkdir -p "$RUE_DEV/runs"
cmake -S "$RUE_SRC/tools/oracle" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$TREE" "${EXTRA[@]}" > "$RUE_DEV/runs/oracle-cmake.log" 2>&1 \
  || { tail -30 "$RUE_DEV/runs/oracle-cmake.log"; exit 1; }
cmake --build "$B" -j 16 2>&1 | tail -60
(cd "$TREE" && git log -1 --format='llama.cpp tree %h %s' 2>/dev/null || true)
if [ "${ORACLE_INSTALL:-0}" = 1 ]; then
  mkdir -p "$INST"
  cp -f "$B"/oracle_tok "$B"/oracle_acts "$B"/oracle_logits "$INST/"
  ls -l "$INST"
fi
