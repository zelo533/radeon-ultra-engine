#!/bin/bash
# Step 4: the prompt sets (public datasets, a few hundred KB). Same prompts as the run that made the published numbers: the SHA-256 of the files are in prompts.sha256.
set -eu
. "$(dirname "$0")/env.sh"
"$PY" -I "$RECIPE/tools/fetch_prompts.py" "$PROMPTS"
(cd "$PROMPTS" && sha256sum -c "$RECIPE/prompts.sha256")
