#!/bin/bash
# Builds and runs oracle_ncops (CPU only, small, seconds) against the m5n llama.cpp tree and writes the nc_ops fixtures.
#   tools/box run KEY -- 'nice -n 19 bash $RUE_SRC/tools/oracle/oracle_ncops.sh'
# NC_LLAMACPP overrides the tree (default $RUE_LAB/llamacpp/src-m5n, llama.cpp 77ea610b2). Result: $RUE_DEV/ncops/*.bin, to be
# copied to src/ref/testdata/ncops/.
set -euo pipefail
T="${NC_LLAMACPP:-${RUE_LAB:?run through tools/box}/llamacpp/src-m5n}"
S="${RUE_DEV:?run through tools/box}/oracle-ncops-src"
B="$RUE_DEV/oracle-ncops-build"
O="$RUE_DEV/ncops"
mkdir -p "$S" "$O" "$RUE_DEV/runs"
cp "$RUE_SRC/tools/oracle/oracle_ncops.cmake" "$S/CMakeLists.txt"
cmake -S "$S" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_TREE="$T" -DORACLE_DIR="$RUE_SRC/tools/oracle" > "$RUE_DEV/runs/oracle-ncops-cmake.log" 2>&1 \
  || { tail -30 "$RUE_DEV/runs/oracle-ncops-cmake.log"; exit 1; }
cmake --build "$B" -j 4 2>&1 | tail -40
(cd "$T" && git log -1 --format='llama.cpp tree %h %s' 2>/dev/null || true)
"$B/oracle_ncops" "$O"
ls -l "$O"
