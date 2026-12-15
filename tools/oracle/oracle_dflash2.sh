#!/bin/bash
# Builds oracle_dflash2 out of tree against the read-only llama.cpp tree ($RUE_LLAMACPP), like tools/oracle/build.sh does for the
# other oracle tools (this one has its own script so that the existing CMakeLists.txt stays untouched).
# Run on the box inside the container:   tools/box run KEY -- 'bash $RUE_SRC/tools/oracle/oracle_dflash2.sh'
# Result: $RUE_DEV/oracle-build/oracle_dflash2
set -euo pipefail
T="${RUE_LLAMACPP:?run through tools/box}"
B="$T/build"
OUT="${RUE_DEV:?run through tools/box}/oracle-build"
mkdir -p "$OUT"
g++ -std=c++17 -O2 -Wall -Wextra -Wno-unused-parameter \
  -DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_VULKAN -DLLAMA_SHARED -DLLAMA_SUBPROCESS \
  -I"$RUE_SRC/tools/oracle" -I"$T/tools/server" -I"$T/common" -I"$T/vendor" -I"$T/include" -I"$T/ggml/include" -I"$T/tools/mtmd" \
  "$RUE_SRC/tools/oracle/oracle_dflash2.cpp" -o "$OUT/oracle_dflash2" \
  "$B/tools/server/libserver-context.a" "$B/bin/libllama-common.so" "$B/common/libllama-common-base.a" "$B/bin/libmtmd.so" \
  "$B/bin/libllama.so" "$B/bin/libggml.so" "$B/bin/libggml-cpu.so" "$B/bin/libggml-vulkan.so" "$B/bin/libggml-base.so" \
  "$B/vendor/hash/libvendor-hash.a" -lpthread -Wl,-rpath,"$B/bin"
ls -l "$OUT/oracle_dflash2"
