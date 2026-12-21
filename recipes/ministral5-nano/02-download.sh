#!/bin/bash
# Step 2: the original checkpoint (63.3 GB, five files + metadata) at the pinned revision, then a check against the SHA-256 of the repository's own listing.
# The model is released under the Mistral 5 Ecosystem Open-Weight License (README.md, "Licence of the model"): read it on the model page, and if the repository asks you to
# accept it or to log in (`hf auth login`), do that first. Nothing of the model is redistributed by this recipe.
set -eu
. "$(dirname "$0")/env.sh"
mkdir -p "$SRC_DIR"
"$PY" - <<PY
from huggingface_hub import snapshot_download
snapshot_download("$MODEL_REPO", revision="$MODEL_REV", local_dir="$SRC_DIR",
                  allow_patterns=["consolidated-*.safetensors", "consolidated.safetensors.index.json", "params.json", "tekken.json", "LICENSE.md", "README.md"])
PY
cd "$SRC_DIR"
awk '$1 != "-" && $3 ~ /safetensors$|tekken/ {print $1 "  " $3}' "$RECIPE/tools/m5n-src-files.txt" | sha256sum -c -
