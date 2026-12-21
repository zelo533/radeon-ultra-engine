# rue: Mistral 5 Nano (NemoChonk-Nano-95B-A7B, GGUF arch `nemochonk`) design

This was a read-only task, so nothing was written to disk. It covers the rue worktree `<worktree>` (branch m5n/base, v1.2.0, HEAD 2228fac) and the reference material in `research/m5n/`.

Every statement carries one of three tags:
- **[V]** I read it in code or docs.
- **[C]** I computed it from verified numbers.
- **[A]** An assumption that must be checked, mostly on the box: the llama.cpp `src-m5n` tree, the tekken template and the produced GGUF are not reachable from the laptop.

## 0. Result first

1. **Use a parallel model path, not a generalised one.** qwen4 is hard-coded all the way down: `dims` in `src/engine/state.hpp`, `ref.hpp` constants, `manifest.hpp`, the magic numbers in `decode_plan.cpp`, and per-kernel literals such as `2048u` in `hc_read.comp` and `gdn_delta.comp` [V]. Generalising in place puts the 59 card suites at risk. Instead, add a new component `src/nc/` (namespace `rue::nc`) and new kernels with the `nc_` prefix. qwen4 files change only at four dispatch points.
2. **Experts set the speed.** The trunk read per token is about 4.2 B parameters, of which 805 M is the head [V, PLAN]. That is about 3.4 GB at Q6_K-class formats, or 5-6 ms per token at the 600-650 GB/s rue reaches [C]. Routed experts add 0.94 GB per token in MXFP4 [C]. Every expert read from host costs 53 µs at 63 GB/s [C].
3. **Two tiers.**
   - Exact: MXFP4 experts with a VRAM cache, a host CPU path for misses, and overlap through the pre-mixer shortcut.
   - Fast: IQ2_S experts, pruned to about 256 per layer, so that every expert fits in VRAM with no host path at all (about 14 GB) [C].
   The fast tier is where MTP drafting can pay.
4. **The shortcut is the structural gift.** Router logits and the latent input are computed from `shortcut = read(hc_moe_read, …)`, which comes *before* the mixer [V, `ref/nemochonk.cpp`]. So expert ids and the 768-wide latent are known a whole mixer early, and the host has that long to compute misses.

## 1. Model facts the design depends on

The block pattern `[M*][-E]?` over the hybrid string gives 40 blocks [C, parsed]:
- 32 GDP and 8 MQA mixers;
- 28 MoE FFNs, 4 dense relu² FFNs (blocks 0, 1, 38, 39) and 8 blocks with no FFN (2, 6, 11, 16, 21, 26, 31, 35);
- MQA at blocks 3, 7, 12, 17, 22, 27, 32 and 36, each followed by MoE;
- plus the MTP block `*E`.

Per-token dense parameters [C, from the shapes in the summary]:

| Part | Params/token | Notes |
|---|---|---|
| GDP mixers | 32 × 61.3 M = 1.96 B | wq 9.4 M, wk 28.3 M, wv 14.2 M, wg 4.7 M, wo 4.7 M |
| MQA + indexer | 8 × ~28.7 M = 0.23 B | wq/wo 12.6 M each, wk/wv 0.79 M, idx q_b 1.57 M |
| MoE dense part | 28 × 31.5 M = 0.88 B | router 1.57 M, latent down/up 2.36 M each, shared 25.2 M |
| Dense FFN | 4 × 75.5 M = 0.30 B | 3072↔12288 |
| Head | 805 M | 262,144 × 3072, fp32 logits |
| **Trunk sum** | **≈ 4.18 B** | matches PLAN's 4.2 B [V] |

Experts:
- Each expert has up 768→4096 and down 4096→768, so 6.29 M parameters. In MXFP4 that is 3.34 MB; in IQ2_S 1.97 MB; in IQ3_S 2.70 MB [C].
- One MoE layer is 1.71 GB in MXFP4. The 28 trunk layers are 47.9 GB, which matches PLAN [C/V].
- The MTP layer adds 1.71 GB [C].

Semantics verified in `ref/nemochonk.cpp`, `src_llama-graph.cpp` and `ggml_src_ggml-cpu_ops.cpp`:
- **relu² clamp** [V, `build_relu_clamp`]: `x = 16·tanh(x/16)`, then relu, then square. It is a soft clamp with tanh, not min().
- **Router** [V, `build_moe_ffn`]:
  - `probs = sigmoid(logits)`;
  - selection = probs + `exp_probs_b` (on logits only if `router_bias_on_logits`);
  - `argsort_top_k(10)`;
  - weights = **unbiased** probs of the selected experts;
  - norm: divide by `max(sum, 6.1035e-5)`, or `sum + expert_weights_norm_eps` if that eps is > 0;
  - × 3.16.
  - **[A]**: `router_bias_space "score"` maps to `router_bias_on_logits=false`, and `expert_weights_norm_eps` is 0. Read both from the GGUF metadata.
- **Lightning indexer** [V, ops.cpp:12946]:
  - `score[k] = Σ_h relu(q_h·k) · w[h] + mask`.
  - Keys are per token, with a single 128-dim key shared by the 4 heads.
  - `w = indexer_proj·x / sqrt(128·4)`.
  - Top-2048 by `ggml_top_k`, then `build_top_k_mask` sets the selected cells to 0 and everything else to −inf.
  - It only applies when n_kv > 2048 [V, summary].
- **GDP** [V, summary]: 3 sequential Householder sub-steps per token. The scale is 1/sqrt(128) because v is padded to 128. The read happens on the last sub-step, the decay on the first.

## 2. Hosting a second model family

### 2.1 What is shared and what is not

Shared unchanged [V that these exist and are model-agnostic in shape]:
- `src/vk`, `src/gguf`, `src/json`, `src/common`;
- the `src/kernels` harness (`RUE_KERNEL`, `rue-kbench`);
- the plan infrastructure (StepPlan, validator, workspace, executor, StepSubmitter, event gates);
- the server HTTP layer (`src/server`);
- head_gumbel/ksample;
- the act32 helpers;
- `vk/cache_policy`.

Not shared: everything that knows the qwen4 dims, meaning `engine/state.*`, `manifest.*`, `decode_plan.cpp`, `prefill_plan.cpp`, `mtp_plan.cpp`, `gpu_core.*` and `ref/ref.*`.

### 2.2 The model-kind switch

Components are `src/<name>/` with target `rue_<name>`, listed in order in `RUE_ALL_COMPONENTS` in the top `CMakeLists.txt` [V]. Add `nc` between `engine` and `server`:
`common json gguf quant tok ref draft vk kernels engine nc server cli`.

`nc` depends on `engine` only for model-agnostic pieces. If those pieces turn out to be entangled with qwen4 headers, move them to `engine/plan_*` first as a separate, qwen4-gated refactor (WP0b).

Switch points. Only these qwen4 files change:
1. A new `src/common/model_kind.hpp` holding `enum class ModelKind { Qwen4, NemoChonk }` and `ModelKind detect_model_kind(const gguf::File&)`, which reads `general.architecture` (`qwen4exp` or `nemochonk`).
2. `src/engine/api.hpp` / `make_gpu_engine` and `make_ref_engine`: if the kind is NemoChonk, return `nc::make_gpu_engine(opts)` or `nc::make_ref_engine(opts)`. The Engine/Session interface stays as it is [V that both factories exist].
3. `cli_common.cpp`: the same detection for `rue-ref` and the CLI.
4. `src/tok/tokenizer.cpp`: accept pre `tekken` (it currently fails at line 138 on anything other than qwen4/qwen35 [V]).
5. `src/engine/chat_backend.cpp`: take a `tok::ChatFormat&` instead of calling the qwen4 functions directly.

### 2.3 New files (component `src/nc/`)

| File | Content |
|---|---|
| `nc_dims.hpp` | `namespace nc::dims`: dim 3072, 40 blocks, block table `kBlocks[40]` (mixer M/A, ffn None/Dense/Moe), hc 3, gdp 24 h, dk 128, dv 64, r 3, conv 4, ch 16896, mqa 16 h × 256, kv 1, idx 4×128, topk 2048, experts 512/10, latent 768, eh 4096, ffn 12288, vocab 262144. `verify_dims(const gguf::File&)` checks every one against the metadata. |
| `nc_manifest.{hpp,cpp}` | Tensor roles per block (blk.N.attn_*, ssm_*, hc_*, ffn_latent_*, ffn_*_exps, indexer.*), MTP block index 40, per-role allowed types. |
| `nc_state.{hpp,cpp}` | Step row layout: bf16 emb[3072] (the embedding stays on the host as in qwen4, where kEmb is written per step [V]). SmallLayout: gdp state 32 × 24 × 64×128 f32 = 24 MiB, conv ring 32 × 16896 × 3, MQA K/V 8 layers × 512 values per cell, idx keys 8 × 128 per cell, 3 streams × 3072 f32. |
| `nc_model.{hpp,cpp}` | `DeviceModel` equivalent: uploads trunk tensors, owns `ExpertStore`. |
| `nc_experts.{hpp,cpp}` | `ExpertStore` (pinned host copy, VRAM slot pool, slot table), `ExpertPolicy` interface, `HostExpertWorkers`. |
| `nc_hostmoe.{hpp,cpp}` | AVX-512 kernels: MXFP4/IQ2_S/IQ3_S × q8 latent dots, the relu² clamp, the down projection, a slot-ordered weighted sum. |
| `nc_decode_plan.{hpp,cpp}` | Builder: `hc_read`, `gdp_layer`, `mqa_layer`, `moe_layer`, `dense_ffn`, `mail_stage`, `answer_wait`, `head_stages`. |
| `nc_prefill_plan.cpp`, `nc_mtp_plan.cpp` | Wave 3/4. |
| `nc_core.{hpp,cpp}` | `NcCore`, the GpuCore equivalent. Reuses the StepSubmitter, the look-ahead VkEvent gate and HeadMode {None, Greedy, Logits, Top20, KTop} [V that these exist]. |
| `nc_engine.cpp` | Implements `Engine` and `Session` from `api.hpp`. |

Reference: `src/ref/nc_ref.{hpp,cpp}` and `src/ref/nc_ops.cpp` (in component `ref`, since `rue-ref` lives there).

### 2.4 Kernels: reuse, generalise, new

Rule: **never add spec axes to a qwen4 kernel that change its default variant.** Copy it into `nc_*.comp` instead. Kernels are globbed with no CMake edit [V], and each needs a `defs/nc_*.cpp` with parity shapes and a CPU reference.

| Need | Decision | Notes |
|---|---|---|
| Dense mat-vec Q8_0/Q6_K/Q4_K | **Reuse `mv_k` / `mv_f` as-is** for plain outputs | K = 3072 / 1536 / 4096 / 12288 are all multiples of 256 [C]. Check that mv_k does not hard-code K = 2048 in its fast paths [A]. |
| Residual write epilogue (3 diagonal streams) | **New `nc_mv_hcw` variant**, or an `EPI` value added to mv_k only if the default variant's SPIR-V is unchanged | mv_k's EPI writes 4 streams with qwen4 hc weights [V]. NC: `s_i = m_i·s_i + w_i·u`, where m is the diagonal of the 3×3 F32 retention matrix and w is 2·sigmoid, pre-applied by the converter [V]. |
| hc read | **New `nc_hc_read`** | RMSnorm(Σ_s r_s·s_s)·γ, output f32 plus act32 codes. qwen4's `hc_read` is a low-rank 4-stream mixer with literal 2048 [V]. Not reusable; the new kernel is about 80 lines. [A] that `hc_*_read` is one scalar per stream: check the tensor shape in the GGUF. |
| GDP | **New `nc_gdp_delta`** derived from `gdn_delta` | Differences: 24 heads with kh = h (no GQA; gdn_delta uses kh = h mod 16 [V]); 3 sequential updates per token on a 64×128 state (only the 64 real v rows; the padded rows are zero and stay zero [C]); q is read only after update 3; decay only before update 1; beta per (update, head); update-major channel layout from the converter [V]; scale 1/sqrt(128); then per-head RMSnorm over 64 ⊙ `ssm_norm` × silu(wg·x). Keep the lazy commit/replay flags of gdn_delta (`STORE_COL` becomes 16896 + extras). |
| MQA attention | **New `nc_attn_part` / `nc_attn_merge`** from attn_part/merge | 16 q heads on 1 kv head (a single GQA group of 16), head 256, no RoPE, no q/k norm, no output gate, scale 1/16. Sparse mode uses the selected-cell list (2048 tokens) instead of 512 pooled blocks plus a tail. |
| Indexer score | **New `nc_idx_score`** | Per-token keys (not 4-cell pooled); LayerNorm with bias on k (eps 1e-6) at write time; q = q_b·LayerNorm(x); score = Σ_h relu(q_h·k)·w_h. No RoPE. |
| Indexer select | **Generalise `idx_select` into `nc_idx_select`** | Exact top-2048 over n_kv cells, n_kv up to the context (≥ 131,072). The qwen4 select is radix over ≤ 32768 blocks [V]. Tie order must reproduce `ggml_top_k` [A, read ops.cpp:8872]. |
| Router + top-10 | **New `nc_router`** | 512-row BF16/F32 mat-vec; its last workgroup does sigmoid, adds bias, takes top-10, normalises, scales 3.16 and writes `ids[10]`, `w[10]` and the cache-lookup result (hit slot or miss). It also builds the mail. Same "last workgroup" pattern as the qwen4 `mv_f` router [V per PLAN spec]. |
| Latent down/up | `mv_k` (3072→768 into a 768 buffer; 768→3072 with the hc-write epilogue fused with the shared expert sum) | |
| Expert up (relu²) | **New `nc_moe_up`** | K = 768, 4096 rows per expert, ≤ 10 slots, types MXFP4 / IQ2_S / IQ3_S / IQ2_XXS, relu² clamp epilogue; reads slots from the VRAM cache. qwen4 `moe_gu` is SwiGLU with K = 2048, 512 rows and top-8 [V]. |
| Expert down | **New `nc_moe_down`** | K = 4096, 768 rows, slot-ordered weighted sum into a 768 f32 latent, plus the "host partial" input. |
| Routed norm + latent_up | Fold the RMSnorm(768)·`ffn_routed_norm` into the prologue of `nc_latent_up` | |
| Shared expert / dense FFN | `mv_k` up, plus a new small relu² epilogue variant (`EPI_RELU2`) in an nc copy | |
| MXFP4 decode | **New** `include/nc_mxfp4.glsl` | 17-byte block: e8m0 scale plus 16 bytes of e2m1 nibbles; LUT {0,1,2,3,4,6,8,12,…} ×½·2^(e−127) as in ggml (`GGML_E8M0_TO_FP32_HALF`) [A: check the src-m5n ggml-common]. Dot with int8 act32 via `dot4` on the LUT-mapped int8 values. |
| Head | Start with **`head_exact`** on 262,144 rows | The kappa table is fingerprinted to the qwen4 file [V], so `head_pre`/`head_fb` will refuse. Then build an NC kappa table with `tools/headstudy` (WP). Check that the head kernels take rows from a push constant, not 248320 [A]. |
| Prefill | `pf_*` WMMA int8 for the dense parts; MXFP4 → int8 tile conversion | Wave 3. |

### 2.5 Formats

- `src/quant`: add `dequant_mxfp4` and a `block_mxfp4` decoder. GGUF type 39 (32 elements, 17 bytes) is already known in `gguf.hpp` [V]; quant.hpp has no MXFP4 decoder [V].
- F8_E4M3 (type 43) is known in gguf.hpp [V]. The converter dequantises the FP8 dense weights using `qscale_weight` (nemochonk.py:102-109 [V that the code exists]), so the GGUF dense weights are BF16 or whatever ftype was chosen [A].
- **Exact tier:** experts MXFP4 (bit-identical to the checkpoint); dense Q8_0, which is near-lossless versus FP8 e4m3 with ue8m0; router, norms, hc and ssm_* in F32/BF16; head Q6_K or Q8_0.
- **Fast tier:** produced by `llama-quantize` with an imatrix from the src-m5n tree, run on the box:
  - experts IQ2_S (or IQ2_XXS / IQ3_S per layer);
  - dense Q6_K / Q5_K;
  - optional pruning: rewrite `ffn_*_exps` to keep the top-N experts by frequency per layer and drop the rest by setting their `exp_probs_b` to −inf. This keeps n_expert = 512 in the GGUF, so llama.cpp oracles still load it. The pruning tool is `research/m5n/tools/m5n_prune.py` [new].
  - All of these are types rue already decodes on CPU [V, quant.hpp list] and partly on card (`dec_iq_mv`, `moe_gu` t0-6 [V]).

## 3. The expert memory system

### 3.1 VRAM budget [C, using the measured qwen4 overheads]

| Item | Exact tier | Fast tier |
|---|---|---|
| Trunk dense 3.37 B | Q8_0 3.58 GB | Q6_K 2.76 GB |
| Head 805 M | Q6_K 0.66 GB | Q6_K 0.66 GB (or Q4_K 0.45 GB) |
| MQA K/V + idx keys | 8 × (1 KiB + 128-256 B) per cell → 0.6-0.75 GB at 64K, 1.2-1.5 GB at 128K | same |
| GDP + conv state | 32 × 0.75 MiB + conv ≈ 30 MiB | same |
| Workspace, plans, head work | about 0.4 GB [A, scaled from qwen4] | same |
| Reserve | 512 MiB default (`RUE_VRAM_RESERVE_MIB`) [V] | same |
| MTP block (dense + its experts) | 0.03 GB + 1.71 GB (or IQ2_S 1.0 GB) | |
| **Left for the expert cache** (19.5 GB usable [A]) | **about 12.5 GB at 64K, no MTP** | **about 13.5-14 GB** |

At 3.34 MB per expert (MXFP4), 12.5 GB is about 3,750 of 14,336 trunk experts, or **26 %**. At IQ2_S (1.97 MB), 14 GB is about 7,100 experts, or **50 %**. Pruned to 256 per layer at IQ2_S, the whole set is 14.1 GB, so **100 % resident** [C].

### 3.2 Data structures (`nc_experts.hpp`)

```cpp
struct ExpertKey { uint16_t layer; uint16_t expert; };
class ExpertStore {
  // host: one pinned, imported allocation per layer (VK_EXT_external_memory_host or HostCached arena), all 512 experts,
  // layout [layer][expert]{up rows, down rows} so one expert = 2 contiguous ranges
  // VRAM: a slot pool of fixed slot size (max over the types in the file), slot table u32 [29][512] -> slot | MISS
  // (device-local, read by nc_router; host keeps the authoritative copy)
};
struct ExpertPolicy {           // RUE_M5N_POLICY=static|lru|lfu|static+lru
  virtual void on_route(int layer, const uint16_t ids[10], const uint8_t hit[10]) = 0;  // host side, after the mail
  virtual std::span<const ExpertKey> plan_fill(size_t free_slots) = 0;  // what to upload in the next idle window
  virtual std::optional<ExpertKey> victim(int layer) = 0;
};
```

- **Static by frequency** (default for the exact tier). The input is `m5n_route` traces [V that the tool records `ffn_moe_topk-<il>`] over a mixed corpus. It writes `nc_expert_rank.bin` (per-layer counts, fingerprinted to the GGUF like the kappa table). At load, the top experts by global count fill the slots. The policy may weight layers by count but never splits a layer below about 3 slots.
- **LRU / LFU:** keep a protected static part (for example 75 % of slots) and let the rest of the slots move. Uploads go through a transfer queue between tokens, never inside the decode submit. Slot table updates are host-written and become visible at the next submit, so there is no in-flight polling (shaders cannot poll host memory on RADV [V, FINDINGS]).
- With the static policy, the host only needs the complement (about 35 GB instead of 47.9). That is `RUE_M5N_HOST_COMPLEMENT=1`, and it matters with only 52-58 GB usable [V, PLAN]. LRU/LFU need the full host copy.
- **Load:** read experts with `pread` into the pinned arena, then `posix_fadvise(DONTNEED)` on the file so the page cache does not double the 48 GB [A that this is needed; measure RSS].

### 3.3 Host workers (`nc_hostmoe.cpp`)

- 6 workers pinned 3 + 3 across both CCDs, matching the measured 63 GB/s setup [V]. They busy-spin on a host-cached mail word. One extra thread does the `vkSetEvent`.
- A miss list of m experts per layer is split by rows: up rows (4096 per expert) across 6 threads, a spin barrier, then the relu² clamp and act32 of the 4096 intermediate, then down rows (768).
- The latent is quantised with the same act32 rounding as the card, so the result can be bit-exact. The Q8_0 `hostdot` already showed this is achievable [V, FINDINGS].
- **MXFP4 on AVX-512:** `vpshufb`/`vpermb` maps nibbles to int8 {0,±1,±2,±3,±4,±6,±8,±12}; `vpdpbusd` against the q8 latent; scale by the e8m0 exponent. Memory-bound at about 53 µs per expert [C]. CPU speed for MXFP4 is **[A]** until measured; the Q8_0 number (103-120 GB/s per core cache-resident) suggests compute is not the limit.
- **Answer:** one 768-f32 partial sum, Σ over the missed experts of w_i·down_i(…), in slot order, plus a status word {OK, NONE}.

### 3.4 Card↔host handshake and visibility (from spike/hetero [V])

What the spike measured:
- A one-lane store from a *tiny* dispatch followed by a barrier and a timestamp was seen by the host before the fence in 2,000 of 2,000 rounds.
- Mails from the end of 4.2 MB stages in a chain were *not* seen within 10 ms in 83-98 % of layers.
- `vkCmdWriteBufferMarker2AMD` was never seen in 250 of 250.
- Hand-over idle on the card is 1.3-1.7 µs median plus host time.
- `vkSetEvent` to the fence takes 7.0-7.7 µs.
- At most 40 waits per command buffer.

Design:
1. `nc_router`'s last workgroup writes ids, weights, the miss mask and the act32 latent into a **device-local** mail area.
2. A separate **tiny mail dispatch** (1 workgroup) copies that ≤ 4 KB into host-cached memory, ends with the store of the serial word, and is followed by a timestamp write. This reproduces the `het hand` form that was seen 2,000/2,000. Whether it holds in a chain of big stages is the **open risk**. WP M5 must measure it in the real plan before anything else.
3. The card continues with the mixer etc. Just before `nc_moe_down` needs the host partial, the plan has `vkCmdWaitEvents(ev[layer])` with srcStage HOST / HOST_WRITE → COMPUTE / SHADER_READ. Host data read after an event wait with that barrier is guaranteed visible. This is not polling.
4. **Bounded wait and fallback:** if the host does not see the mail within a deadline (default 2 ms), the event thread sets the event anyway with status NONE. `nc_moe_down` then computes the missed experts itself by reading them over BDA from the pinned host copy over PCIe (24-28 GB/s [V], about 130 µs per MXFP4 expert). Correctness never depends on visibility, only speed does. Count fallbacks in the stats.
5. Each MoE block uses one event and one wait: 28 plus MTP, which is ≤ 40 per command buffer [V limit]. A **token = one submit** (splitting costs 13-16 µs per submit [V]). Submits over about 1.1 ms need the existing event-mark fix [V]. At 6-10 ms per token that fix is mandatory.
6. Events are reset by the host after the fence, double-buffered across tokens.
7. SIGINT/SIGTERM handler: set all events (as `het` does [V]), so a dying process never leaves the card waiting.
8. Do **not** let shaders poll for the answer: five of five variants timed out [V]. Avoid the compiler traps of FINDINGS 2.4: deleted poll loops, `readonly` after a poll, and coherent loads bypassing the cache [V].
9. When a layer has 0 misses, the router writes `miss=0` into the mail, and the host sets the event immediately. The card also skips the wait via a spec branch: an indirect dispatch with zero size cannot skip a `vkCmdWaitEvents`, so the event is always set. Cost is about 1.5 µs per MoE block [V, hand idle].

### 3.5 Optional paths (switchable)

- `RUE_M5N_MISS=host|pcie|dma`:
  - `host` (default): the CPU computes misses.
  - `pcie`: the card reads the miss weights directly. This is additive to VRAM only in big dispatches and "gone at stage size" [V], so expect about 130 µs per expert.
  - `dma`: a transfer-queue copy of the miss into a scratch slot. It only helps if the ids are known earlier than the shortcut, for example from the previous token or the MTP draft ids, and that predictability is [A].
- `RUE_M5N_PREFETCH=off|prevtok|draft`: speculative uploads into LRU slots between tokens.

### 3.6 Per-block timeline, one decoded token (exact tier, GDP + MoE block)

| t (µs, [C], about 600 GB/s for dense) | Card | Host |
|---|---|---|
| 0 | `nc_hc_read` (ffn_pre_exp_norm) → shortcut, about 3 µs | spinning |
| 3 | `nc_router` (1.6 MB F32) + latent_down (2.4 M Q8_0, 2.5 MB), about 8 µs; last WG does top-10, lookup and mail | |
| 11 | tiny mail dispatch + timestamp, about 2 µs | sees mail (≤ 1-2 µs if visible) |
| 13 | `nc_hc_read` (attn_norm) → GDP in-proj (wq/wk/wv/wg ≈ 57 M Q8_0 ≈ 60 MB, about 100 µs), `nc_gdp_delta`, out RMS·gate, wo 4.7 M (+ hc write) | computes m misses: 53 µs each (MXFP4) / 31 µs (IQ2_S) |
| ≈ 135 | `nc_hc_read` (ffn_norm) → shared expert 25 M (Q8_0 26.8 MB, about 45 µs) | |
| ≈ 180 | `nc_moe_up`/`nc_moe_down` for the 10−m VRAM hits (33 MB at 0 misses, about 55 µs) | `vkSetEvent` when done |
| ≈ 235 | `vkCmdWaitEvents` (zero idle if the host is done) → add host partial → routed norm → latent_up (+ shared sum, hc write) | |

So the host has about 230 µs per GDP block. That covers **about 4 MXFP4 misses (60 % hit) or about 7 IQ2_S misses** per block with no card idle [C]. MQA blocks have a smaller mixer (about 27 MB plus attention), so the window is about 150 µs, or about 2-3 misses [C].

What the token cost is:
- trunk about 5.5-6.5 ms for the exact tier at Q8_0, plus head (0.66 GB, about 1 ms with head_exact);
- **per token, about 6-7.5 ms = 135-165 tok/s if the hit rate keeps misses inside the windows** [C];
- each miss beyond the window adds 53 µs of card idle.

The cache hit rate at 26 % capacity is [A]. The first measurement (WP M1) is the expert-trace hit simulation.

## 4. Correctness

Mirror the qwen4 approach [V: `Reference::step` Mode {Float, Ggml, Act32}, Taps, `rue-ref compare|kl|logits`, oracle tools].

1. **`src/ref/nc_ref.cpp`** — `nc::Reference::step(token, Mode, Taps*)`:
   - **Float** mode: plain f32 math following `nemochonk.cpp` line for line (GDP padded sub-steps, the indexer only when n_kv > 2048, the tanh clamp).
   - **Ggml** mode: mirrors ggml CPU rounding (q8_0 activations for quantised dots; MXFP4's vec_dot_type is Q8_0 [A, check ggml-cpu traits in src-m5n]).
   - **Act32** mode: mirrors card rounding; extend the README rounding table.
   - The ref runs from the mmapped GGUF. At 0.94 GB of experts per token it does about 1-3 tok/s on CPU [C], which is enough for fixtures.
   - Expert ids and weights are exposed as taps so cache/host parity can be checked per layer.
2. **Oracles** (box, `tools/oracle`):
   - Add `RUE_LLAMACPP_M5N=$LLAMA` and a second pinned commit in `build.sh`.
   - Build `oracle_tok`, `oracle_acts`, `oracle_logits` against it (`oracle_mtpchain` later).
   - Fixtures go to `$RUE_LAB/oracle/m5n/`.
   - Run the oracle on CPU with `EXPS_CPU` or the plain CPU backend. A 52 GB mmap on a 64 GB box means **never run oracle and rue at once**: serialise through smq with `m5n`-prefixed keys [V, PLAN rule].
   - Activation names come from the `cb()` names in `nemochonk.cpp`.
3. **Per-kernel parity:** every `nc_*` kernel gets `defs/nc_*.cpp` with a CPU reference built from `nc_ops.cpp`, the **same functions** the ref uses, so kernel parity and ref parity cannot drift. Thresholds follow existing defs: bit-exact for act32 integer paths, rel-err for f32 reductions.
4. **Host-expert parity:** `nc_hostmoe` vs `nc_ops` must be bit-exact in Act32 mode (`rue-nc-test hostmoe`). Card moe_down with host partial vs all-on-card: identical up to the documented sum-order difference, or exact if the card sums hits and the partial in slot order (preferred: pass the partial per slot).
5. **End-to-end:**
   - `rue-ref compare` against `oracle_acts` per block;
   - `rue-ref kl` against `oracle_logits` on the existing corpus;
   - GPU engine against the ref in Act32: same top-1 for 512 tokens;
   - the KL / top-1 thresholds proposed in section 8 (the kv8 thresholds were KL < 0.005 and top-1 ≥ 99 % [V, work state]).
   - Both tiers are measured against llama.cpp running the *same* GGUF, and the fast tier is also measured against the exact tier.
6. **qwen4 non-regression:** every WP touching a shared file runs all existing `rue-kbench parity` plus the registered card suites (59 at the 2026-12-14 gate [V, STATUS.md]). Tests are never loosened [V, AGENTS.md].

## 5. Tokenizer, chat template, server

- **Tokenizer:**
  - Add `pre == "tekken"` with its own pre-splitter in `src/tok/pretok_tekken.cpp`.
  - Port the regex from `src-m5n/src/llama-vocab.cpp` (MIT). This needs a NOTICE.md line [V rule].
  - `tokenizer.ggml.model` is expected to be `gpt2` with tekken pre and BOS added [A, check `gguf-dump` on the box]. If it is something else, a new model type is needed.
  - Verify with `oracle_tok` over the existing corpus plus a multilingual and code set: 0 mismatches.
- **Chat:**
  - Introduce `tok::ChatFormat` (`build_prompt`, `render_text`, `make_stream_parser`) in `src/tok/chat_format.hpp`, keeping the Qwen4 implementation byte-identical.
  - Add `src/tok/chat_mistral.cpp` and `chat_mistral_parse.cpp` written natively from `models/templates/mistralai-NemoChonk.jinja`.
  - Expected tokens [A, read the template]: `[SYSTEM_PROMPT]`, `[INST]`/`[/INST]`, `[THINK]`/`[/THINK]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]…[ARGS]`, `[TOOL_RESULTS]`.
  - Select the format by architecture.
  - Golden tests: render N conversations with llama.cpp's `--jinja` template on the box (`llama-chat-template` or a small `oracle_chat` tool) and compare byte for byte.
- **Effort:** `Effort {Off, Low, Medium, High, XHigh}` with `max` → XHigh already exists [V]. The mapping onto the template variable (likely `reasoning_effort` with low/high/max) is [A]. Keep the mapping in `chat_mistral.cpp`.
- **Server:** `backend.hpp` and both API surfaces need no change beyond the format injection [V that ChatBackend is the only consumer of the qwen4 chat functions, per summary].

## 6. Speed: order of work

1. **Plain correct decode**, with every expert served from host workers, VRAM cache empty. This gives the parity baseline.
2. **Static VRAM cache** plus overlap: the biggest single gain, since 280 experts per token at about 53 µs each from host is about 15 ms [C].
3. **Head:** 805 M rows at Q6_K is 0.66 GB, about 1 ms, the largest single matrix. Build the NC kappa table (`tools/headstudy`) so `head_pre`/`head_fb` apply. qwen4 gains from this are documented in FINDINGS.
4. **Dense trunk:** Q8_0 → Q6_K/Q5_K in the exact tier only if KL allows; fuse hc read/write into neighbouring stages. Each stage costs 1.0-1.6 µs in place [V]; about 40 × 10 stages ≈ 0.5 ms floor [C].
5. **Fast tier** (pruned IQ2_S, fully resident): expected about 5 ms per token, about 200 tok/s [C].
6. **MTP depth 3:**
   - Verifying a 4-row window means up to 40 distinct experts per MoE layer, against 10.
   - In qwen4 about 420 of the 680 µs per added row was routed experts [V].
   - With host misses, the union multiplies host time, so **drafting only in the fast tier, or when the measured union hit rate is high**.
   - The MTP block's own experts must be VRAM-resident. Draft quality allows IQ2_S for them even in the exact tier.
   - Switch: `RUE_M5N_DRAFT=off|mtp`.
7. **Batched prompt reading:**
   - For a chunk of N tokens, the per-layer union approaches all 512 experts.
   - Stream the missing experts per layer into a VRAM staging ring over the transfer queue (about 25 GB/s [V]), then run them as int8 WMMA GEMMs.
   - The bound is about 1.9 s per chunk for all of MXFP4, or 1.1 s for IQ2_S [C], so chunks ≥ 2048 tokens are needed to reach about 1-2 K tok/s.
   - The alternative for small N is host compute.

## 7. Switches (all measured, none hard-wired)

`RUE_M5N_POLICY` (static|lru|lfu|static+lru), `RUE_M5N_CACHE_MIB`, `RUE_M5N_HOST_COMPLEMENT`, `RUE_M5N_MISS` (host|pcie|dma), `RUE_M5N_PREFETCH`, `RUE_M5N_HOST_THREADS` / `_CPUS`, `RUE_M5N_WAIT_US` (fallback deadline), `RUE_M5N_DRAFT`, `RUE_M5N_MAIL` (mail form: tiny dispatch + timestamp | tiny dispatch only), and `RUE_INFINITY_CACHE` (existing [V]). Register all of them in `tools/env_descriptions.tsv` [V that the file exists].

## 8. Work packages

Each WP runs in its own worktree `~/Projects/rue-wt/m5n-<wp>`, on branch `m5n/<wp>`, with box keys prefixed `m5n`. Card jobs go through smq. Card settings are not touched (the kv8 session holds them). No pushes.

Sizes: S ≤ 1 day, M 2-4 days, L 1-2 weeks of agent work.

### Wave 1 (start now; no GGUF needed)

| WP | Goal | Files | Done when | Size |
|---|---|---|---|---|
| **W1-quant** | MXFP4 CPU decode + AVX-512 dot | `src/quant/mxfp4.cpp`, `quant.hpp`, unit test | Matches the ggml `dequantize_row_mxfp4` from src-m5n on random blocks (box fixture of 10k blocks); dot vs dequant-then-f32 within 1 ulp-sum | S |
| **W1-ops** | `nc_ops` math library (no model): hc read/write, GDP step with 3 updates, MQA, indexer + top-k mask, router, relu² clamp, latent MoE | `src/ref/nc_ops.{hpp,cpp}`, tests | Matches ggml CPU ops on small random tensors generated by a box tool `oracle_ncops` built from src-m5n (ops: `gated_delta_net`, `lightning_indexer`, `top_k`, `argsort_top_k`, `ssm_conv`) | M |
| **W1-tok** | tekken pre-tokenizer | `src/tok/pretok_tekken.cpp`, `tokenizer.cpp` (+ NOTICE.md) | `oracle_tok` over the corpus: 0 diffs; qwen4 tokenizer tests unchanged. Needs only the vocab-only GGUF (`convert --vocab-only`) or `llama.cpp/models/ggml-vocab-*.gguf` if present [A] | M |
| **W1-chat** | ChatFormat interface + Mistral format | `src/tok/chat_format.hpp`, `chat_mistral*.cpp`, `chat_backend.cpp` | Byte-identical renders against the jinja on 50 goldens (tools, thinking, efforts); qwen4 chat tests unchanged | M |
| **W1-k-gdp** | `nc_gdp_delta.comp` + defs | `src/kernels/glsl/nc_gdp_delta.comp`, `defs/nc_gdp_delta.cpp` | `rue-kbench parity nc_gdp_delta` against W1-ops (reuse or copy its step function) | L |
| **W1-k-attn** | `nc_attn_part/merge`, `nc_idx_score/select` | glsl + defs | Parity at n_kv 100, 2048, 2049, 40K and 131K | L |
| **W1-k-moe** | `nc_router`, `nc_moe_up/down` (MXFP4, IQ2_S, IQ3_S), `nc_mxfp4.glsl` | glsl + defs | Parity, including tie cases in top-10 and the host-partial input | L |
| **W1-k-hc** | `nc_hc_read`, hc-write epilogue, relu² epilogue variants | glsl + defs | Parity; qwen4 mv_k SPIR-V hash unchanged | M |
| **W1-trace** | Cache hit simulator | `research/m5n/tools/m5n_cachesim.py` (reads `m5n_route` traces) | Given traces, prints hit rate against capacity for static/LRU/LFU/static+LRU and miss-per-block distributions. Runs on PLAN's existing traces or synthetic ones until real traces exist | S |
| **W1-spike** | Mail visibility inside a long plan | extend `spike/hetero` (`het chain --mail tiny+ts`) | Rates for "mail seen before deadline" over 28 waits per submit with 60-MB stages in between; decides `RUE_M5N_MAIL` | M |
| **W0b** | Prepare the shared seams | `common/model_kind.hpp`, `api` factory switch, `CMakeLists` add `nc` (empty stub) | qwen4: all card suites pass, binaries behave identically | S |

### Wave 2 (needs the GGUF, or a reduced-depth GGUF built from it)

| WP | Goal | Depends | Done when | Size |
|---|---|---|---|---|
| **W2-toy** | Small GGUF: first 4 blocks + MTP + 16 experts, real dims, cut from the real GGUF with a gguf-py script | GGUF | llama.cpp src-m5n loads and runs it [A that the loader accepts it] | S |
| **W2-ref** | `nc::Reference` + `rue-ref` dispatch | W1-ops, W0b | `rue-ref compare` vs `oracle_acts` per block on the toy GGUF, then the full one; `rue-ref kl` vs `oracle_logits` within the Float/Ggml thresholds | L |
| **W2-oracle** | src-m5n oracle build + fixtures | box | `$RUE_LAB/oracle/m5n/` has tok, acts and logits fixtures for 3 prompts × 512 tokens, both tiers | M |
| **W2-traces** | Real expert traces + rank file | GGUF, `m5n_route` | `nc_expert_rank.bin` + the cachesim report on real traces | S |
| **W2-hostmoe** | `HostExpertWorkers` with MXFP4/IQ CPU kernels | W1-quant | Bit-exact with nc_ops in Act32; 6-thread throughput ≥ 55 GB/s on misses | M |
| **W2-store** | `ExpertStore` + policies + loader | W2-traces | Load the full GGUF within the RSS budget; slot table correct; LRU fill on the transfer queue between tokens | M |

### Wave 3

| WP | Goal | Done when | Size |
|---|---|---|---|
| **W3-plan** | `nc_decode_plan` + `NcCore` + engine, all experts from host | GPU matches ref Act32 top-1 over 512 tokens; KL vs llama.cpp ≤ threshold | L |
| **W3-overlap** | Mail/event path, cache hits on card, PCIe fallback | Fallback count 0 in normal runs; forced-fallback test passes parity; tok/s reported per policy | M |
| **W3-server** | rue-server on NemoChonk, both APIs, efforts | API tests with tool calls and thinking; qwen4 server tests unchanged | M |
| **W3-fast** | Fast-tier GGUF (IQ2_S, pruned variants) + quality table | KL/top-1 vs the exact tier and vs llama.cpp for N ∈ {512, 384, 256} | M |

### Wave 4

Head kappa table (`tools/headstudy`) · `nc_prefill_plan` with expert streaming · `nc_mtp_plan` + round loop integration · stage fusion and tuning.

Suggested release gate: KL ≤ 0.01 and top-1 ≥ 98 % for the exact tier against llama.cpp on the same GGUF [A: a proposal, to be agreed with the owner].

## 9. Open risks

1. The mail visibility in long chains: 83-98 % not seen in the spike [V]. The PCIe fallback keeps correctness; speed depends on W1-spike.
2. The VRAM hit rate at about 26 % capacity for MXFP4 is unknown [A]; it decides whether the exact tier is about 150 tok/s or about 50.
3. 64 GB of host RAM with 48 GB of pinned experts plus the OS, the server and page cache is tight [C]. The static policy with host complement is the safe default.
4. The template, tokenizer metadata, router bias space and norm eps are all unverified [A].
5. Running the oracle (CPU, 52 GB mmap) and kv8 card jobs on the same box needs smq serialisation.

### Things I saw but left alone

- `gdn_delta.comp`, `hc_read.comp` and `head_pre.comp` carry literal 2048/4096 offsets. That is fine for qwen4 but blocks reuse, which is why this design copies them.
- `idx_select` caps at 32768 blocks [V]. That is not an issue for qwen4 at 128K with pooled blocks, but relevant if anyone tries to reuse it for per-token keys.

### Critical Files for Implementation
- <worktree>/src/engine/decode_plan.cpp
- <worktree>/src/engine/gpu_core.hpp
- <worktree>/src/kernels/glsl/gdn_delta.comp
- <worktree>/src/ref/ref.cpp
- <worktree>/spike/hetero/src/het.c