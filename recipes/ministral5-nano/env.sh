# Settings shared by the steps of the recipe (source it: `. env.sh`). Everything lands under $WORK (about 240 GB of disk at the peak, see README.md).
export WORK=${WORK:-$HOME/m5n-recipe}
export RECIPE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# What the recipe was run with (2026-12-18). The model is a preview release: a later revision of the repository is another model, use this one.
export MODEL_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
export MODEL_REV=734979ee6f2e51b194a223139ce58b00f7a6dde2
export LLAMA_REV=77ea610b2b9e84cc5b97ba6196b7066d0861f192      # llama.cpp master of that day; it already knows the architecture, no patch is needed

export SRC_DIR=$WORK/orig                    # the downloaded checkpoint
export LLAMA=$WORK/llama.cpp                 # llama.cpp checkout and build
export BIN=$LLAMA/build/bin
export VENV=$WORK/venv
export PY=$VENV/bin/python
export PROMPTS=$WORK/prompts
export OUT=$WORK/out
export GGUF_PY=$LLAMA/gguf-py

export BF16=$WORK/m5n-bf16-mxfp4.gguf        # step 3: converted, dense BF16, routed experts MXFP4 as in the checkpoint
export ABL_BF16=$WORK/m5n-abl-pl8_32-bf16-mxfp4.gguf   # step 6: refusal direction removed
export FINAL=$WORK/m5n-abl-q8-mxfp4.gguf     # step 7: the file rue runs

# threads for the CPU parts and the llama.cpp hybrid mode (dense weights on the card, routed experts in host RAM)
export THREADS=${THREADS:-16}
export HYBRID="-ngl 99 -ot exps=CPU -t $THREADS"
