#!/bin/bash
# Step 7: the file rue runs. Dense weights Q8_0; routed experts stay MXFP4 (copied, not requantised: MXFP4_MOE); hyper-connection mixers, recurrent-state tensors,
# router weights / bias and norms stay F32. About 55.2 GB. No importance matrix: it does not change a tensor (README.md, "Reproducing"); IMATRIX=file adds one.
set -eu
. "$(dirname "$0")/env.sh"
KEEP="--tensor-type hc_=f32 --tensor-type ssm_=f32 --tensor-type exp_probs_b=f32 --tensor-type ffn_gate_inp=f32 --tensor-type norm=f32"
"$BIN/llama-quantize" --allow-requantize ${IMATRIX:+--imatrix "$IMATRIX"} $KEEP "$ABL_BF16" "$FINAL" MXFP4_MOE 16
ls -l "$FINAL"
sha256sum "$FINAL" | tee "$FINAL.sha256"
