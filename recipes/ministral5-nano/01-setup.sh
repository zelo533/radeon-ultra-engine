#!/bin/bash
# Step 1: llama.cpp at the pinned commit (conversion script, llama-quantize, llama-server, llama-perplexity), a Python environment, and the activation tool.
# Needs: git, cmake, ninja, a C++ compiler, Python 3.10+, and for the hybrid mode of the later steps the Vulkan SDK headers + loader (cmake -DGGML_VULKAN=ON).
# Without a card, use -DGGML_VULKAN=OFF (and expect steps 5 and 8 to take many hours: they run the 95 B model on the CPU).
set -eu
. "$(dirname "$0")/env.sh"
mkdir -p "$WORK" "$OUT"
[ -d "$LLAMA/.git" ] || git clone https://github.com/ggml-org/llama.cpp "$LLAMA"
git -C "$LLAMA" fetch origin "$LLAMA_REV" 2>/dev/null || true
git -C "$LLAMA" checkout --detach "$LLAMA_REV"
[ -z "$(git -C "$LLAMA" status --porcelain)" ] || { echo "the llama.cpp checkout is not clean: the recipe needs the unmodified commit $LLAMA_REV" >&2; exit 1; }
cmake -S "$LLAMA" -B "$LLAMA/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=${VULKAN:-ON} -DGGML_NATIVE=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF
cmake --build "$LLAMA/build" -j"$(nproc)"
python3 -m venv "$VENV"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
grep -v '^torch' "$RECIPE/requirements.txt" | sed 's/ *#.*//' | grep . | "$PY" -m pip install -r /dev/stdin
# the tool that dumps the residual streams (llama.cpp's eval callback, last prompt token of every block)
mkdir -p "$WORK/bin"
g++ -O2 -std=c++17 "$RECIPE/tools/m5n_acts.cpp" -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$BIN" -lllama -lggml -lggml-base -lggml-cpu \
    -Wl,-rpath,"$BIN" -o "$WORK/bin/m5n_acts"
ls -l "$WORK/bin/m5n_acts" "$BIN/llama-quantize" "$BIN/llama-server" "$BIN/llama-perplexity"
