# Model files

The engine runs model files that its users download themselves. No weights, tokenizer files or chat templates are part of this repository. Every number in this repository was measured with the files below.
Any other file is not supported: the output head's error-bound table belongs to this one file (for another file the engine uses the exact head, which is correct and 7 % slower, and says so at start; `STATUS.md`).

## The tested files

| file | size | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (the weights, with the model's own draft block) | 17,335,370,080 bytes | `475ae859344f2880317038245bb924e974ac1ee35817a75deb4a441ec6e75fba` |
| `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (the Q8_0 n-gram table, the second shard) | 21,760,487,616 bytes | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |

Both come from the Hugging Face repository `Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF` as it stood on 2026-12-14; the checksums are those of the tested copies and equal the ones the repository showed that day.
The repository has replaced its weights file before (a newer draft block, 2026-12-12), so compare the checksum after the download: with another checksum you have another file, and the results in this repository were not measured on it.
Pass the two paths explicitly (`--model` and `--ngram`, or `RUE_MODEL` and `RUE_NGRAM`); no renaming is needed. The oracle documents (`tools/oracle/README.md`, `MODEL.md`, `FORMATS.md`) use a local copy name of the weights file with `-mtp1207` in it: it is the same file.

What the file is: an uncensored (abliterated) derivative of Qwen4-35B-A3B in the 3-bit GSQ-RCO IQ3_S quantisation. Its repository card names `OpenUncensored/Qwen4-35B-A3B-Uncensored` and the quantisation of ISTA-DASLab (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`) as its base; the model underneath is `Qwen/Qwen4-35B-A3B`.
All of them are published under Apache-2.0, as their model cards state (read 2026-12-12 and, for the ISTA-DASLab and the DFlash2 conversion cards, 2026-12-14; read them again before you rely on that). The repository's own code is MIT (`LICENSE`).

Check a file before you use it: `build/src/engine/rue-headtable --model "$RUE_MODEL"` prints the fingerprint of the output matrix and exits 0 if it matches the table compiled into the engine; `build/src/cli/rue info "$RUE_MODEL"` prints the tensor inventory without touching the card.
The tensor tables of both files are in `data/qwen4-tensors.tsv` and `data/qwen4-ngram-tensors.tsv` (names, shapes, types, byte counts, offsets).

## The optional DFlash2 drafter

For `--draft dflash2` and the DFlash2 part of `--draft auto`: the DFlash2 drafter of this model, `RadixArk/Qwen4-35B-A3B-Dflash2` (Apache-2.0), as a Q8_0 GGUF named `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`. Give it with `--drafter FILE`, `RUE_DRAFTER`, or a directory in `RUE_DRAFTER_DIR`.
The tested file was made from the BF16 GGUF conversion of that drafter (`gufo-org/Qwen4-35B-A3B-DFlash2-GGUF`, file `Qwen4-35B-A3B-DFlash2-BF16.gguf`, 801,484,032 bytes; its model card states Apache-2.0) with `llama-quantize` of llama.cpp.
The exact arguments used for the tested file were not recorded. The test of the Citron engine on 2026-12-12 converted the same BF16 file to Q8_0 with the `selector_*` tensors kept in BF16 (`--tensor-type 'selector_.*=bf16'` among its arguments) and got a file of 550,808,832 bytes;
that file was not compared byte for byte with the one used for this engine's numbers. The Citron README describes the conversion; read it and check the command before you run it.
Without the drafter file `--draft auto` uses the model's own draft block and the copy drafter; the speed of that exact combination was not measured (`--draft mtp` alone was).

## Disk and memory

The two model files are about 39 GB (17.3 GB and 21.8 GB). The 21.8 GB n-gram table is memory-mapped and read through the page cache; 60 GB of RAM was used and less was not tried.
Memory on the card at the full context (65,536 tokens): 16.7 GiB, 19.7 GiB with both drafters.
