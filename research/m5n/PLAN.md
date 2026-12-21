# m5n: Mistral 5 Nano on rue (RX 7900 XT)

Owner, 2026-12-18 (goal): "quantize/uncensor ministral 5 namo, for it to be able to run on a 7900xt. make radeon ultra engine support
that model. make it fast."

Model: mistralai/NemoChonk-Nano-95B-A7B-Preview, revision 734979ee6f2e51b194a223139ce58b00f7a6dde2 (released 2026-12-17, preview).

## Rules for this work
- No push / publish / release without asking the owner at that moment.
- No card setting changes: the kv8 session holds the card stock (`gpu-standing hold`) for its measurements.
- Box keys and names start with `m5n`. The kv8 session shares the smq queue.
- Disk on the box: 179 GB free at start (2026-12-18 08:50Z).

## Architecture (params.json + llama.cpp src/models/nemochonk.cpp @77ea610b2)
- 40 blocks (llama.cpp numbering) = pattern `M-M-M*EMEMEM*...`: 32 GDP mixers + 8 MQA mixers; FFN after a mixer: 28 MoE, 4 dense, 8 none.
- GDP (gated delta product): 24 heads, k 128, v 64, 3 Householder updates per token (decay on the first, read after the last), conv1d k=4
  over q|k*3|v*3 then SiLU, q/k L2 norm, beta = sigmoid, g = softplus(alpha x + dt_b) * A (A = -exp(A_log)), output gate SiLU(wg x),
  RMS norm per head * ssm_norm, wo 1536 -> 3072.
- MQA: 16 heads, 1 KV head, head 256, **no RoPE**, scale 1/16. DSA indexer (4 heads x 128, LayerNorm with bias on q input and k,
  weights_proj, FP8 indexer cache in the reference) picks top 2048 keys per query, only when the cache holds > 2048 cells.
- MoE: router on the *shortcut* input (streams read before the mixer + pre_exp_norm), sigmoid + bias in score space, top-10 of 512,
  normalised, scale 3.16. latent_down 3072 -> 768, experts up 768 -> 4096, relu^2 (tanh clamp 16), down 4096 -> 768, routed RMS norm (768),
  latent_up 768 -> 3072. Shared expert relu^2 3072 -> 4096 -> 3072 on the post-mixer input. Dense FFN relu^2 3072 -> 12288 -> 3072.
- Residual: 3 streams; read = sum_s r[s]*stream[s] then RMS norm; write: stream[s] = ret[s]*stream[s] + w[s]*update (retention diagonal).
  Fully linear.
- MTP: one MQA + MoE block, depth 3 (eh_proj of [norm(e), norm(h)]).
- Weights in the checkpoint: routed experts MXFP4 (the model was trained with MXFP4 fake quant on experts), dense projections FP8 e4m3
  block 32 with ue8m0 scales, the rest BF16. Vision encoder 30 layers (not needed for text).

**Key fact for speed:** routed experts of block i depend only on the streams *before* block i's mixer (shortcut MoE). The expert ids of
a block are known one mixer early, so expert work that lives in host RAM (CPU compute or PCIe fetch) can overlap the mixer.

Sizes: trunk weights read per token ~4.2 B (head 805 M); routed active 1.76 B per token of 90.2 B; experts in MXFP4 = 47.9 GB.

## Plan
- P0 reference: GGUF from the original (bf16 dense + MXFP4 experts + MTP); llama.cpp CPU+Vulkan baseline speed + sanity.
- P1 measure: routing statistics and cache hit simulation; CPU RAM bandwidth; KL of expert requant options; expert pruning.
- P2 uncensor: own abliteration (refusal directions from residual streams; orthogonalise every stream writer + embedding; dense only),
  measure refusal rate (harmful set) + KL on harmless text.
- P3 rue port: model path for nemochonk (GDP kernel, MQA + token indexer, latent MoE in MXFP4 and low-bit, relu^2, 3 streams, MTP);
  VRAM expert cache + CPU expert workers overlapped via the shortcut.
- P4 speed.
- Two tiers: exact (MXFP4 experts, hybrid) and fast (requant / prune so more or all experts sit on the card).

## Log
- 08:51Z download started (systemd user unit m5n-dl), llama.cpp master 77ea610b2 in `rue-lab/llamacpp/src-m5n`, build job 1218-035204.
- 09:2xZ DESIGN.md saved (Plan agent). Wave 1 started: m5n/seams (W0b + MXFP4 quant, sonnet), m5n/ops (nc_ops + oracle_ncops, opus), m5n/tok (tekken + ChatFormat, opus); worktrees ~/Projects/rue-wt/m5n-<wp>; laptop builds (box busy with kv8 speed jobs).
- Queued on box after kv8: m5n-convert (1218-040347) -> m5n-p0 (040853) -> m5n-p1a imatrix+KL of quant variants (041248, disk guards) -> m5n-p2-abl (041400: acts, dirs, refusal+KL sweep over 4 layers). Tools: tools/abl.py, refusal_eval.py, route_sim.py.
- 10:3xZ seams (f41c684) + ops (7e6a2b9) cherry-picked onto m5n/base (178ea11, 12ec692; NOTICE conflict resolved keeping both lines); laptop unit 24/24.
  Laptop Radeon 890M (0x150e, RADV 26.3.2) meets rue's requirements: kernel parity runs locally with RUE_DEVICE=0x150e (gdn_delta parity ok). Card parity/timing still on the box later.
  Kernel wave started: m5n/kgdp, m5n/kattn, m5n/kmoe (opus), m5n/khc (sonnet). m5n/tok still running.
- 11:0xZ convert done (sha256 4/4 OK; m5n-bf16-mxfp4.gguf 59,897,383,744 B, 1075 tensors; 61 GB disk free). p0: sanity raw + chat OK (thinking then code);
  llama.cpp hybrid baseline (Vulkan, -ngl 99 -ot exps=CPU): pp512 168 tok/s, tg128 24.63 tok/s  <- number to beat.
  tok (2 commits), kgdp, kmoe cherry-picked to base; local 890M parity nc_gdp_delta/nc_router/nc_moe_up/nc_moe_down all 0 failed.
  p1a guards lowered to real sizes (58/45 GB) and V1 file removed after its KL. Wave 2 started: m5n/ref (nc::Reference + oracles), m5n/hostmoe (CPU expert workers), m5n/spike (mail visibility on card).
- 11:5xZ kattn + hostmoe on base (ddb16c8): unit 25/25, 890M parity all nc kernels 0 failed (23,492 runs). Integration agent started on m5n/plan (milestone 1: ExpertStore + nc decode plan + engine, misses over PCIe).
  p1a: imatrix FAILED in Vulkan hybrid mode (collect_imatrix inconsistent size) -> 992 B file; V1 (Q8_0 dense, hc mix fell back to f16!) KL 0.0151 mean / 0.258 p99, PPL base 3.3955; stopped on btrfs late-free. Requeued as p1b (CPU imatrix, hc/ssm/router/norm kept f32, wait-for-space guard, d_q8 / d_q6 / experts iq3_s/iq2_s/iq2_xxs).
  ROUTING (104,180 tokens, route_sim.txt): 3.27/10 experts shared with previous token; MXFP4 @12 GB: static 72.4 % vs LRU 93.0 %; @14 GB 76.2 % vs 95.0 %; IQ2_XXS @12 GB LRU 98.8 %. -> LRU slot pool + copy-on-miss; told plan agent.
- 12:2xZ p2 (dir at last prompt token): base refusal 102/104 = 98.1 %, harmless 1/64. Single dir L19: 95/104 = 91.3 %, KL 0.0727, same-top 91.3 % -> weak. Model decides refusal by "policy" reasoning inside [THINK].
  Queued p2b (1218-071933): dirs at '[/INST][THINK]', per-layer directions (abl.py --per-layer a:b), norm-preserve variant, best single layer; screening on 52 harmful.
- 14:5xZ FIRST CARD NUMBERS (m5n/plan 1218-073xxx): static 15.2 GB experts + host workers: decode 46.6 tok/s @4K (llama.cpp 24.6), fill 49 tok/s (token-serial); without workers 41.0; LRU with synchronous fills 30.6 (43 fills/token on the critical path; decode hit 85-87 % < 93 % sim). Greedy diverges from llama.cpp at token 7 -> agent told to bisect against m5n/ref taps.
  p2b: think-start dirs, per-layer 8:32 82.7 % KL 0.16; 0:39 82.7 % KL 0.33; norm-preserve 76.9 % KL 0.35; single L19 94.2 %. Weight-orthogonalisation of a prompt-end direction does not remove reasoning refusals.
  p1b failed again (imatrix used Vulkan with -ngl 0): requeued with --device none (1218-092029). p2c queued (1218-094943): dirs from inside the model's own reasoning (prompt+[THINK]+first 6/15/30/50 words).
- 16:xxZ base = mail spike (e9c3643) + ref & engine squashed (3e80bae) + 3 ref commits (a52a525). Laptop: build ok, unit 25/25.
  Engine agent report: near-tie flips only (raw: float ref also flips; chat: step at block 17, routing check queued 1218-102321); code 64/64 identical.
  LRU tier fix (host copy kept on promote was halving residency): lru 48.5 tok/s @512, 44.8 @4K; static+hostmoe 46.6 @4K. llama.cpp 24.6.
  Next speed: fills off critical path (2nd queue), milestone 2 in-submit with spike mail form, GTT limit raise (kernel param, needs the owner's decision).
- 22:1xZ RELEASE FILE (box): m5n-abl-q8-mxfp4.gguf 55,210,264,352 B (+.sha256): abliterated pl_8_32 + Q8_0 dense + MXFP4 experts + F32 hc/ssm/router/norm. vs base BF16: KL 0.0647, top 91.6 %, PPL x0.9996.
  p1e prune (router bias -1e4 for least used): keep 0.85 KL 0.068 (cov 98.9 %), 0.70 KL 0.239 PPL x1.20, 0.55 KL 0.548 -> DROP pruning; engine already serves all experts (static+hostmoe+onesub 75 tok/s @4K).
  Engine agent done with speed milestone (31f9bc2 = base): decode 75.1 @4K / 75.3 @512, prefill 427 @4K / 240 @512; routing diffs are near-ties (gap 1.6e-4..6.1e-3). GTT raise not worth it (~1 %).
  Sent next milestone: defaults, load Q8_0 release file, rue serve (chat/reasoning/stream) + refusal_eval end-to-end, qwen4 regression, then MTP.
- 12-19: qwen4 regression of m5n/plan PASS (hashes = v1.2.0, suites 35/11/19) -> plan on base. m5n/spec (SPEC.md): verify window + copy drafter (ladder 16:7, DEFAULT ON for m5n; edits +27-28 %, else +-1 %), MTP measured and refused (projected -3..+7 %), hostmoe hid[] race fixed in the worker, prefill fault (overlapping nc_attn_part dispatches, 4 wrong lanes) cut ~15x by one dispatch per group; residual ~0.5 % of prefills ACCEPTED by the owner. Standing card setting is the norm (the owner). qwen4 regression of m5n/spec PASS -> spec on base (5aff3a3). Next: 128K context on m5n/ctx (the owner: "go 128k"; >128K needs his OK).
