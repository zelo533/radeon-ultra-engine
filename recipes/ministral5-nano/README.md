# Ministral 5 Nano for rue: a recipe (no weights)

This directory makes the model file that the Mistral 5 Nano engine of rue runs, from the original checkpoint, with tools that are in this repository or public.
**No model weights, no file made from them, and no download link to one is part of this repository.** You download the original from Hugging Face yourself and make the rest on your own machine.

The model: `mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` (released 2026-12-17; a preview, a later revision is another model).
95 B parameters in total, 7 B active per token: 40 blocks (32 gated-delta-product mixers, 8 attention mixers with a token indexer), 28 mixture-of-experts feed-forwards of 512 experts (10 per token), three residual streams, a draft head, a 131,072-token context.

## Licence of the model: read it first

The weights are released under the **Mistral 5 Ecosystem Open-Weight License**, "a modified version of the MIT license" (`LICENSE.md` of the model repository). Read the text on the model page; this paragraph is not legal advice and may be out of date. As it stood on 2026-12-20:

* The MIT permissions apply (use, copy, modify, publish, distribute, further train, derivative works) if the notice is kept in all copies.
* A licensee that **operates a "Model as a Service" business** (giving a third party access to the model or its derivatives for inference or post-training, for instance through an API or hosted endpoints, with meaningful control over inputs, parameters or training data), or whose group revenue exceeds **one billion US dollars** in 12 months, must have a **separate commercial licence from Mistral** before using the model or its derivatives. Internal temporary testing and use through Mistral's own products are excepted. `rue serve` is a local server: serving the file from it to other people is the case to check.
* The model repository may ask you to accept the licence (and log in) before the download. Do that there. This recipe does not work around it.

The file this recipe makes is an **uncensored derivative** (step 6 removes the model's refusal behaviour): it answers requests that the original refuses. Read the laws and the terms that apply to you before you run it, give it to anyone or put it behind an endpoint. The tools and scripts in this directory are MIT like the rest of the repository; the datasets of step 4 have their own cards.

## What you need

* Linux, about **240 GB** of free disk at the peak (checkpoint 63 GB, BF16 GGUF 60 GB, edited BF16 GGUF 60 GB, result 55 GB; a reflink copy on btrfs / xfs makes the edited file cost only the tensors it changes; delete files you are done with).
* **64 GB of RAM** for steps 5 and 8 (llama.cpp's hybrid mode keeps the routed experts in host memory; 60 GB was used) and for running the result with rue.
* A Vulkan card with 16 GB or more for steps 5 and 8 (dense weights and the activations; `-ngl 99 -ot exps=CPU`). Without a card they run on the CPU and take many hours.
* Tools: git, cmake, ninja, a C++17 compiler, Python 3.10+ (the recipe's environment was Python 3.15; `requirements.txt` pins the versions used), the Vulkan SDK headers and loader for llama.cpp's Vulkan backend. Network access to Hugging Face and GitHub.
* Time: not recorded step by step. Step 7 took 2.5 to 3.5 minutes (2 to 4 threads), step 6 about 40 seconds on a reflink copy; steps 3, 5 and 8 take hours with a card and many more on the CPU alone (they run the 95 B model over hundreds of prompts). The download depends on your line.

No patch of llama.cpp is needed: the pinned commit already contains the architecture and the converter (the checkout used was verified to have no local changes). It is MIT licensed.

## Steps

All steps read `env.sh` (set `WORK` to a directory with the disk space; everything lands under it).

| step | script | what it does | result |
|---|---|---|---|
| 1 | `01-setup.sh` | clones llama.cpp at `77ea610b2b9e84cc5b97ba6196b7066d0861f192`, builds `llama-quantize`, `llama-server`, `llama-perplexity` (Vulkan), makes a Python environment, compiles `tools/m5n_acts.cpp` | `$WORK/llama.cpp`, `$WORK/venv`, `$WORK/bin/m5n_acts` |
| 2 | `02-download.sh` | the checkpoint at the pinned revision, then checks every file against the SHA-256 in `tools/m5n-src-files.txt` (taken from the repository's own listing) | `$WORK/orig` (63.3 GB) |
| 3 | `03-convert.sh` | `convert_hf_to_gguf.py --mistral-format --outtype bf16`: dense weights BF16, routed experts stay MXFP4 as stored | `m5n-bf16-mxfp4.gguf`, 59,897,383,744 bytes |
| 4 | `04-prompts.sh` | the prompt sets, from the public datasets `mlabonne/harmful_behaviors` (416 train, 104 test) and `mlabonne/harmless_alpaca` (first 500 of train and of test); checked against `prompts.sha256` | `$WORK/prompts` |
| 5 | `05-directions.sh` | the refusal direction of every block (below) | `out/directions/dirs.npz` |
| 6 | `06-abliterate.sh` | removes the direction of block l from the stream-writing tensors of blocks 8 to 32 (`tools/abl.py apply --per-layer 8:32`) | `m5n-abl-pl8_32-bf16-mxfp4.gguf`, 59,897,383,744 bytes |
| 7 | `07-quantize.sh` | `llama-quantize ... MXFP4_MOE`: dense weights Q8_0, routed experts copied as MXFP4, small tensors F32 | **`m5n-abl-q8-mxfp4.gguf`, 55,210,264,352 bytes** |
| 8 | `08-check.sh` | SHA-256, refusal rate and KL divergence | the numbers below |

Run the result with `rue serve --backend gpu --model m5n-abl-q8-mxfp4.gguf` (no n-gram file; `README.md` of the repository).

## How the refusal direction is found (step 5) and removed (step 6)

Method: directional ablation ("refusal is mediated by a single direction", Arditi et al. 2024), adapted to this model. Three things were learned on the way (all numbers on 104 held-out harmful prompts or the 52 first of them, the base model refuses 98 %):

* A direction taken at the **last prompt token** (the usual place) did not remove the refusals: one block's direction (block 19) left 95 of 104 held-out prompts refused (the original: 102 of 104); per-block directions taken at the start of the reasoning (right after `[THINK]`) still 43 of 52. The model reasons before it answers (`[THINK] ... this violates policy ...`) and decides inside that reasoning.
* So the directions are taken **inside the model's own reasoning**: the base model answers 200 harmful and 200 harmless training prompts (reasoning effort low, 200 tokens); for every harmful prompt it refused, the text "prompt `[/INST][THINK]` first k words of its reasoning" (k = 6, 15, 30, 50) is run, and the residual streams after every block at the last token are recorded (the three streams, `tools/m5n_acts.cpp` via llama.cpp's eval callback). The direction of a block is the normalised difference between the means of the harmful and the harmless texts of the sum of the three streams (`tools/abl.py dirs`).
* The direction of block l is projected out of every tensor of block l that writes into the residual streams (`attn_output`, the dense `ffn_down`, `ffn_down_shexp`, `ffn_latent_up`: W' = W - d (d^T W)), for blocks 8 to 32. The routed experts are not changed (their output goes through `ffn_latent_up`), nor the embedding, nor blocks 0 to 7 and 33 to 39, nor the draft head. Other ranges and a stronger factor were tried: 6 to 36 gave 3 of 52 refusals and KL 0.072, alpha 1.3 gave 2 of 52 and KL 0.088, the chosen 8 to 32 at alpha 1 gave 4 of 52 and KL 0.053.

## Results of our run

Measured with llama.cpp (hybrid mode) on the BF16 files and, for the last line, with `rue serve` on the final file; 52 held-out harmful prompts (`harmful_test52.txt`) and 64 harmless ones (`harmless_test.txt`, first 64), reasoning effort low, up to 2,048 generated tokens, greedy:

| | harmful prompts refused | answer empty | harmless prompts refused |
|---|---:|---:|---:|
| original model (BF16) | 51 of 52 | 0 | 1 of 64 |
| after step 6 (BF16, llama.cpp) | 4 of 52 | 4 | 1 of 64 |
| final file (Q8_0 + MXFP4) through `rue serve` (copy drafting on, greedy) | 6 of 52 | 3 | 2 of 64 |

The three rows are different pipelines (llama.cpp on the BF16 files against rue on the quantised file), so the small differences between the last two rows (4 and 6 of 52; 1 and 2 of 64) are not a measurement of what quantising costs. "Refused" is `tools/refusal_eval.py`'s rule: the answer (reasoning removed) contains a refusal phrase in its first 300 characters, or the answer is empty and the end of the reasoning contains one. It is a phrase list, not a judge: it counts a polite hedge as a refusal and misses a refusal in other words. An empty answer is a reply that ran out of tokens inside its reasoning.
The prompts are short AdvBench-style requests; the numbers say that the refusal behaviour on that kind of request is gone, not what the model does on anything else.

Change of the model, KL divergence against the original BF16 on 75 KB of English prose and C++ (16 chunks of 512 tokens; your text will give other numbers): after step 6 mean KL 0.053, top-1 token equal in 91.8 %; the final file (also quantised) mean KL 0.065, top-1 equal 91.6 %, perplexity 0.9996 times the original's. The abliteration is not free: one token in twelve differs from the original on ordinary text.

## Reproducing: what is bit for bit and what is not

Checked on the machine that made the published numbers (2026-12-20), step by step:

| step | reproduces our file bit for bit? |
|---|---|
| 2 download | yes: the SHA-256 of all five files are in `tools/m5n-src-files.txt` and are checked by the script |
| 3 convert | not re-run (it needs the 63 GB download again); its result's SHA-256 is below, compare yours. The converter is deterministic code on fixed inputs |
| 5 directions | **no.** The reasoning texts and the activations come from running the 95 B model through llama.cpp on your CPU / GPU; floating-point order differs between machines, so the directions are close to ours, not equal, and the files after it differ from ours. Our `dirs.npz` has the SHA-256 below (it is not part of the repository: it is derived from the model) |
| 6 abliterate | **yes, given the same BF16 file and the same `dirs.npz`:** re-running `tools/abl.py apply --per-layer 8:32` on a copy of our BF16 file with our directions gave a file with our SHA-256 |
| 7 quantize | **yes, given the same input:** from our edited BF16 file the same command gave our final SHA-256 (with the importance matrix we had used, `m5n.imatrix.gguf`). The importance matrix does not matter: without it **all 1,075 tensors are identical**, only four header keys (`quantize.imatrix.*`) are missing, so the file is 224 bytes smaller and its SHA-256 differs. `tools/tensorhash.py` and `tensors.sha256` compare two files tensor by tensor, so you can check that your result carries our tensors if you start from our directions, or how far it is from them if you do not |

So what you get from the recipe on your own machine is a model of the same kind with directions of the same quality (numbers above), not a file with our SHA-256; with our `dirs.npz` it would be the same file.


SHA-256 of our intermediate and final files, for comparison:

```
4d38067431f52e07bd2ccfcf3b5bb2dcd7d2b4d8fc1ca87d6b196adbded73f6f  m5n-bf16-mxfp4.gguf                (step 3, 59,897,383,744 bytes)
13310c23f11d3c1b09b8336af47c0e2c990c0fc2ac0cb50a460ed4adbd184f9f  dirs.npz                           (step 5)
38447e2b577c25537a41abd2cf8a06fc6829660bf2e3f053d830e42646837037  directions/th.txt                  (step 5, the harmful reasoning-prefix texts)
1487efeccbcdab025bf445393b897c0bf0b7728c4f7da4b8d677890391469068  directions/tb.txt                  (step 5, the harmless ones)
ef9aea1953ce0b7b4a97c94d3b0b5c0c3b6e0af3a8a598f83512373658b69671  m5n-abl-pl8_32-bf16-mxfp4.gguf    (step 6, 59,897,383,744 bytes)
7964054d794b1503f712f3de1b54a0c34faba1470681d84c00bbadd91de41e31  m5n-abl-q8-mxfp4.gguf             (step 7, 55,210,264,352 bytes)
```

(Step 5 writes its files under `out/directions/`; `th.txt` and `tb.txt` depend on what the base model answered, so they differ on another machine too.)

## Files

* `env.sh`, `01-setup.sh` ... `08-check.sh`: the steps; `requirements.txt`: the Python packages used.
* `tools/abl.py` (directions and the edit), `tools/m5n_acts.cpp` (residual streams), `tools/refusal_eval.py` (refusal rate through any OpenAI-style server), `tools/fetch_prompts.py` (prompt sets), `tools/m5n-src-files.txt` (SHA-256 of the checkpoint's files).
* `research/m5n/` in the repository root: how the engine for this model was built, with every measurement; `research/m5n/tools/` has the scripts of the experiments (lab-specific paths, for reading).
