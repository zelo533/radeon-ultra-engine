> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# Qwen4-35B-A3B: the model, exactly

Exact, implementation-ready specification of the forward pass of **Qwen4-35B-A3B** (GGUF architecture `qwen4exp`,
build GSQ-RCO IQ3_S, two shards) as llama.cpp executes it for OUR file. Written 2026-12-12 from the code, then
checked against the running reference.

Authority, in order: (1) llama.cpp b344b48 (`src/models/qwen4exp.cpp` and the ggml ops it calls), (2) its converter
(`conversion/qwen4exp.py`, `conversion/qwen.py`), (3) Hugging Face transformers `qwen4_moe` (Apache-2.0, `main` fetched
2026-12-12, 2765 lines), (4) the real metadata and tensor table of our file.

Source citations are `path:line` at b344b48 (the llama.cpp tree `$RUE_LLAMACPP`) unless prefixed `HF:` (transformers
`modeling_qwen4_moe.py`). Short forms: `Q:` = `src/models/qwen4exp.cpp`, `G:` = `src/llama-graph.cpp`,
`OPS:` = `ggml/src/ggml-cpu/ops.cpp`, `DN:` = `src/models/delta-net-base.cpp`, `M:` = `src/models/models.h`,
`MEM:` = `src/llama-memory-hybrid-idx.cpp`, `HP:` = `src/llama-hparams.cpp`, `CQ:` = `conversion/qwen.py`,
`CV:` = `conversion/qwen4exp.py`.

Evidence marks used below: **[V]** = reproduced by an independent numpy implementation against node dumps of the
reference on the real weights (numbers at the end of section 12); **[S]** = from source only, not executed.

---

## 0. Notation and conventions

- `T` = tokens in a batch. `R` = the residual, shape `[4][2048]` per token (4 hyper-connection streams, stream-major:
  stream `s` occupies elements `s*2048 .. s*2048+2047` of the 8192-vector). All activations are F32 unless said otherwise.
- `rms(x; e)` = `x / sqrt(mean(x^2) + e)` over the last axis (sum of squares in double, `mean = (float)(sum/n)`, then
  `scale = 1.0f/sqrtf(mean+e)` in float, then `y = x*scale*gamma`; `OPS:4262-4270`). `e = f_norm_rms_eps = 1e-6`
  (float32 value 9.999999974752427e-07) everywhere unless stated: EVERY norm of the model (HC, q/k norm, indexer norms,
  PLE norms, gated norm, `enorm`/`hnorm`) uses this one epsilon; the only other one is the GDN L2 norm of 4.6 (also 1e-6,
  but added to the SUM of squares). "`rms(x) * g`" = RMSNorm with gamma `g` taken from the file as-is (see "gammas" below).
- `sigmoid(x) = 1/(1+expf(-x))` (`unary-ops.cpp:31`), `silu(x) = x/(1+expf(-x))` (`vec.h:1090`; NOTE the CPU reference
  evaluates the bulk of a row with the SIMD polynomial `ggml_v_silu`/`ggml_v_expf` (`vec.cpp:472-485`) and only the
  `n mod 8` tail with libm `expf`, so a bit-exact match to the oracle is impossible for any other exp; the difference is a
  small, expected to be ulp-level, not measured),
  `softplus(x) = x>20 ? x : log1pf(expf(x))` (`unary-ops.cpp:80`), `sgn(x) in {-1,0,1}`.
- **Matrix convention.** A GGUF tensor with `ne = [a, b]` ("file order", `ne[0]` contiguous) is `b` rows of `a` values:
  `y[j] = sum_i W[j][i] x[i]`, `a` = input width, `b` = output width. 3-D expert tensors `ne = [a, b, 256]` are 256
  such matrices, expert index slowest. In the tables below shapes are written `a x b (x 256)` in this file order.
- **Gammas.** Every RMSNorm gamma stored in the file is the FINAL multiplier (the converter folded HF's `(1 + w)`:
  `CQ:483-484` `data + 1` for names ending `norm.weight`, `CV:205-210` for `ple.norm_*` and `indexer.{q,k}_layernorm`;
  the MTP `enorm`/`hnorm` arrive through the same `norm.weight` rule). The ONE exception is `ssm_norm` (the gated norm
  of the Gated DeltaNet): used as-is, it was never `1+w` (`CQ:483` excludes `linear_attn.norm.weight`;
  `HF:103-119` multiplies by `self.weight` directly). Never add 1 to anything in the file.
- Positions: text token at position `p` uses M-RoPE position `[p, p, p, 0]` (`src/llama-batch.cpp:200-215`). A sequence
  starts at position 0 and increments by 1.
- Two sizes drive the whole model: `n_embd = 2048`, `hc_dim = 4*2048 = 8192`.

---

## 1. Hyper-parameters and the GGUF keys that carry them

All keys carry the prefix `qwen4exp.`; values are from our file ([V] read with the project's GGUF reader).

| quantity | value | GGUF key | note |
|---|---|---|---|
| trunk layers | 40 | `block_count` = 41 minus `nextn_predict_layers` = 1 | block 40 is the MTP block |
| hidden `n_embd` | 2048 | `embedding_length` | |
| vocabulary | 248320 | `len(tokenizer.ggml.tokens)` | `token_embd` is `2048 x 248320` |
| context | 1,048,576 | `context_length` | no rope scaling keys, no YaRN |
| rms eps | 1e-6 | `attention.layer_norm_rms_epsilon` | |
| layer kind | GDN if `recurrent_layers[il]` | `attention.recurrent_layers` (41 bools) | GDN = Gated DeltaNet, attention otherwise; pattern `[T,T,T,F]` x10 then `F` for block 40; fallback rule `(il+1) % full_attention_interval(=4) != 0` (`Q:152-160`) |
| attention layers | `il` = 3,7,11,...,39 and the MTP block 40 | | 10 trunk attention layers, 30 GDN layers |
| Q heads / KV heads | 16 / 2 | `attention.head_count` / `head_count_kv` | GQA ratio 8: Q head `h` uses KV head `h/8` [V] |
| head dim (K and V) | 256 | `attention.key_length`, `value_length` | |
| rotary dims | 64 (first 64 of 256) | `rope.dimension_count` | `0.25 * 256` |
| rope base | 1e7 | `rope.freq_base` | |
| M-RoPE sections | `[11,11,10,0]` | `rope.dimension_sections` | interleaved ("IMROPE", `llama-model.cpp:4037-4039`); irrelevant for text (all three axes equal) |
| experts / used | 256 / 8 | `expert_count` / `expert_used_count` | softmax gating, renormalised |
| expert FFN width | 512 | `expert_feed_forward_length` | |
| shared expert width | 512 | `expert_shared_feed_forward_length` | |
| `expert_weights_scale` | not stored (0 = no scaling) | | `Q` never loads it; `G:2581` skips scale 0 and 1 |
| GDN conv kernel | 4 | `ssm.conv_kernel` | |
| GDN head dim (K and V) | 128 | `ssm.state_size` | |
| GDN K heads | 16 | `ssm.group_count` | |
| GDN V heads | 32 | `ssm.time_step_rank` | |
| GDN inner size | 4096 | `ssm.inner_size` | `32*128` |
| hyper-connection streams | 4 | `hyper_connection.count` | |
| HC low rank | 256 | `hyper_connection.low_rank` | |
| indexer heads | 4 (1 K head) | `attention.indexer.head_count` | |
| indexer head dim | 128 | `attention.indexer.key_length` | |
| indexer budget | 2048 tokens = 512 blocks | `attention.indexer.top_k` | |
| indexer block size | 4 | `attention.compress_ratios[il]` (0 for GDN, 4 for attention incl. MTP) | all non-zero entries must be equal (`Q:65-80`) |
| PLE layers | `[1]` (0-based block 1) | `ple.layers` | HF `ple_layer_ids=[2]` is 1-based |
| n-gram order | 3 (bigram + trigram) | `ple.ngram_size` | |
| heads per order | 8 | `ple.heads_per_ngram` | 16 heads total = `(ngram_size-1)*8` |
| PLE row width | 128 | `embedding_length_per_layer_input` | `16*128 = 2048` |
| PLE conv kernel / dilation | 4 / 3 | `ple.conv_kernel` / = `ple.ngram_size` | history `(4-1)*3 = 9` columns (`Q:1605-1607`) |
| PLE EOS id | 248044 | `ple.eos_token_id` | |
| PLE image id | 248056 | `ple.image_token_id` | stands in for embedding-fed positions (not needed for text) |
| PLE multipliers | `23703573157769, 20109073645365, 8052911324071` | `ple.layer_multipliers` (UINT64[3]) | see 4.5 |
| PLE head vocab sizes | `10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339` | `ple.head_vocab_sizes` | [V] = `h`-th prime after 9,999,999 |
| PLE head offsets | `0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747` | `ple.head_offsets` | prefix sums of the sizes [V] |
| sampling defaults | temp 1.0, top_k 20, top_p 0.95 | `general.sampling.*` | see 10 |
| EOS (tokenizer) | 248046 `<\|im_end\|>` | `tokenizer.ggml.eos_token_id` | pad 248044; no BOS (`add_bos_token=false`) |

[V] The three multipliers are exactly `2*(splitmix64((1234 + 10007*0 + 0x9E3779B97F4A7C15*(i+1)) mod 2^64) mod H)+1` with
`H = max(1, ((2^63-1)//248320)//2)` (HF:753-770, seed default 1234), the 16 sizes/offsets are exactly
`_find_nth_prime_after(10_000_000-1, h+1)` and its prefix sums (HF:783-815), and the table has
`ceil(160,003,086/512)*512 = 160,003,584` rows. You do not need the formulas at run time: read the three KV arrays.

Layer kinds derived: GDN layers 0,1,2,4,5,6,8,...,38; attention layers 3,7,...,39; PLE at block 1 (a GDN layer).

---

## 2. Tensor inventory (shapes in file order, types as in our file)

The file is two shards: shard 1 (911 tensors, the weights) and shard 2 (1 tensor, the n-gram table,
`per_layer_token_embd.weight`, Q8_0, `128 x 160003584`, 21,760,487,424 bytes, data at absolute offset 192;
`split.count = 2`, `split.tensors.count = 912`). Shard 1 is `$RUE_MODEL` (`...-mtp1207-00001-of-00002.gguf`), shard 2 is `$RUE_NGRAM`
(`.../ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`). llama.cpp's automatic split discovery looks for `<stem>-mtp1207-00002-of-00002.gguf`
next to shard 1 and fails: pass both paths explicitly (the oracle tools do; with `llama-eval-callback` two symlinks were used
named `q-0000{1,2}-of-00002.gguf`).
All offsets in `docs/data/qwen4-tensors.tsv` are absolute file offsets. Thirteen types occur: F32, BF16, Q8_0, Q6_K,
Q5_K, Q4_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M.

### 2.1 Global tensors

| name | shape | type | role |
|---|---|---|---|
| `token_embd.weight` | 2048 x 248320 | BF16 | input embedding (exact BF16 -> F32 row copy, no scaling [V]) |
| `output.weight` | 2048 x 248320 | Q6_K | LM head, shared by the MTP block |
| `output_hc_norm.weight` | 8192 (loaded as `2048 x 4`) | F32 | final mixer gamma (1+w folded), stream `s` = elements `s*2048..` |
| `output_hc_down.weight` | 8192 x 256 | BF16 | final mixer down projection |
| `output_hc_up.weight` | 256 x 8192 | BF16 | final mixer up projection |
| `per_layer_token_embd.weight` | 128 x 160003584 | Q8_0 | n-gram table (shard 2); a row is 4 Q8_0 blocks = 136 bytes |

There is no `output_norm`: the final hyper-connection mixer is the output norm (`Q:189`, `Q:580`).

### 2.2 Per trunk layer `blk.N.` (all 40 layers)

Hyper-connection (two modules per layer, "attn" before the token mixer and "ffn" before the MoE):

| name | shape | type | note |
|---|---|---|---|
| `hc_attn_norm.weight`, `hc_ffn_norm.weight` | 8192 (= `2048 x 4`) | F32 | gammas, 1+w folded |
| `hc_attn_down_inject.weight`, `hc_ffn_down_inject.weight` | 8192 x 260 | Q8_0 | rows 0..255 = `input_mix_weight_down`, rows 256..259 = `block_inject_weight` (stream 0..3) (`CV:220-226`, `Q:387-392`) |
| `hc_attn_up.weight`, `hc_ffn_up.weight` | 256 x 8192 | Q8_0 | `input_mix_weight_up` |

MoE (every layer, every layer has 256 routed experts and one shared expert):

| name | shape | type |
|---|---|---|
| `ffn_gate_inp.weight` | 2048 x 256 | F32 (router) |
| `ffn_gate_exps.weight`, `ffn_up_exps.weight` | 2048 x 512 x 256 | one type per layer: IQ3_S x27, IQ3_XXS x7, IQ2_XXS x2, IQ2_S x2, IQ1_M x1, IQ2_XS x1 |
| `ffn_down_exps.weight` | 512 x 2048 x 256 | one type per layer: IQ4_XS x26, IQ3_S x12, IQ2_S x1, IQ3_XXS x1 |
| `ffn_gate_inp_shexp.weight` | 2048 | F32 (shared-expert scalar gate) |
| `ffn_gate_shexp.weight`, `ffn_up_shexp.weight` | 2048 x 512 | Q8_0 |
| `ffn_down_shexp.weight` | 512 x 2048 | Q8_0 |

("xN" = number of the 40 trunk layers using that type; `docs/data/qwen4-tensors.tsv` is authoritative per layer.)

### 2.3 Gated DeltaNet layers (30 layers: 0,1,2,4,5,6,...)

| name | shape | type | note |
|---|---|---|---|
| `attn_qkv_gate.weight` | 2048 x 12288 | Q5_K x17, IQ4_XS x6, Q4_K x4, Q6_K x3 | rows 0..8191 = `in_proj_qkv` (`[q 2048 \| k 2048 \| v 4096]`), rows 8192..12287 = `in_proj_z` (4096); V rows/Z rows are in TILED head order (2.6) |
| `ssm_beta_alpha.weight` | 2048 x 64 | BF16 | rows 0..31 = `in_proj_b` (beta), rows 32..63 = `in_proj_a` (alpha), tiled order |
| `ssm_conv1d.weight` | 4 x 8192 | F32 | `ne[0]=4` = tap index `k` (0 = oldest), `ne[1]` = channel; channels `[q 2048 \| k 2048 \| v 4096(tiled)]` |
| `ssm_dt.bias` | 32 | F32 | name has `.bias`, tiled order |
| `ssm_a` | 32 | F32 | NO `.weight` suffix; stores `-exp(A_log)` (negative), tiled order (`CQ:477-478`) |
| `ssm_norm.weight` | 128 | F32 | gamma of the gated norm, used as-is |
| `ssm_out.weight` | 4096 x 2048 | Q5_K x15, Q6_K x7, Q4_K x4, Q8_0 x3, IQ4_XS x1 | input columns in tiled V order |

### 2.4 Attention layers (10 trunk layers 3,7,...,39)

| name | shape | type | note |
|---|---|---|---|
| `attn_q.weight` | 2048 x 8192 | Q5_K x5, IQ4_XS x2, Q4_K x2, Q6_K x1 | per head 512 rows: `[q 256 \| gate 256]`, 16 heads, NOT permuted (`Q:269`) |
| `attn_k.weight`, `attn_v.weight` | 2048 x 512 | BF16 | 2 KV heads x 256 |
| `attn_output.weight` | 4096 x 2048 | Q8_0 x3, Q6_K x2, Q5_K x2, Q4_K x2, IQ4_XS x1 | |
| `attn_q_norm.weight`, `attn_k_norm.weight` | 256 | F32 | per-head RMSNorm gamma (1+w folded) |
| `indexer.q_proj.weight` | 2048 x 512 | BF16 | 4 heads x 128 (first `n_q` rows of HF `index_qk_proj`) |
| `indexer.k_proj.weight` | 2048 x 128 | BF16 | 1 head x 128 (last 128 rows) (`CV:200-207`) |
| `indexer.q_norm.weight`, `indexer.k_norm.weight` | 128 | F32 | gammas, 1+w folded |

### 2.5 The PLE module (block 1 only, in addition to its GDN tensors)

| name | shape | type |
|---|---|---|
| `ple_key.weight` | 2048 x 8192 | BF16 |
| `ple_value.weight` | 2048 x 2048 | BF16 |
| `ple_norm_key.weight`, `ple_norm_query.weight`, `ple_norm_conv.weight` | 8192 (= `2048 x 4`) | F32, gammas 1+w folded |
| `ple_conv1d.weight` | 4 x 8192 | BF16, `ne[0]` = tap (0 oldest), `ne[1]` = stream-major channel `s*2048+i` |

### 2.6 V-head order in the file ("tiled")

HF stores the 32 V heads grouped by K head (`v_j` serves K head `j // 2`, `repeat_interleave`). The converter permutes
every V-indexed axis (rows of the V part of `in_proj_qkv`, rows of `in_proj_z`, rows of `in_proj_a/b`, `A_log`,
`dt_bias`, the V channels of `conv1d`, columns of `out_proj`) to TILED order (`CQ:562-587`, `CQ:688-742`):
HF head `k*2 + v` becomes file head `v*16 + k`. Consequence: **file V head `h` reads K head `h mod 16`** [V]
(`OPS:11381-11382` `iq1 = iv1 % neq1`). Everything in this document that says "head h" for GDN is in file order.

### 2.7 The MTP block `blk.40.` (draft head)

Same tensor names as an attention layer plus: all `hc_*`, MoE and attention tensors as above but typed **Q4_K**
(`hc_attn_down_inject`, `hc_attn_up`, `hc_ffn_*`, `attn_q/k/v/output`, `ffn_{gate,up,down}_exps`, `ffn_*_shexp`;
`indexer.{q,k}_proj` stay BF16; norms and `ffn_gate_inp*` stay F32), and:

| name | shape | type | note |
|---|---|---|---|
| `nextn.eh_proj.weight` | 4096 x 2048 | Q4_K | columns 0..2047 = `fc_embedding`, 2048..4095 = `fc_hidden` (`CV:191-197`) |
| `nextn.enorm.weight` | 2048 | F32 | 1+w folded |
| `nextn.hnorm.weight` | 8192 | F32 | ONE gamma over the whole 8192 (not per stream) |
| `nextn.hc_head_norm.weight` | 8192 (`2048 x 4`) | F32 | |
| `nextn.hc_head_down.weight` | 8192 x 256 | Q4_K | |
| `nextn.hc_head_up.weight` | 256 x 8192 | Q4_K | |

The MTP block has no PLE tensors and shares `token_embd` and `output.weight` with the trunk (`Q:618-624`, `Q:684`).

---

## 3. Per-sequence state

What one token step reads and writes (llama.cpp layout; "per sequence" unless stated):

| state | owner | dtype | size | notes |
|---|---|---|---|---|
| GDN conv history | each of 30 GDN layers | F32 | `3 x 8192` = 98,304 B per layer, 2,949,120 B total | the last 3 columns of the PRE-convolution `qkv` (the projection output), `ne = [3, 8192]`, column 0 oldest; in memory channel `c` owns 3 consecutive floats (element `c*3 + k`, `k = 0` oldest) (`DN:53-81`, `Q:1506-1537`, `HP:208-245`) |
| GDN matrix state `S` | each of 30 GDN layers | F32 | `32 x 128 x 128` = 2,097,152 B per layer, 62,914,560 B total | file layout `ne = [128 (key i, fastest), 128 (value j), 32 (head)]`, i.e. `S[h][j][i]`; zero at sequence start [V] |
| PLE conv history | block 1 | F32 | `9 x 8192` = 294,912 B | last 9 columns of the NORMALISED gated value (the conv input), column 0 oldest; zero at sequence start [V] (`HP:283-290`) |
| previous 2 token ids | whole model | i32 | 8 B | for the n-gram hash; llama.cpp reads them from the attention KV cells (`src/llama-kv-cache.cpp:2159-2214`); an engine keeps the last 2 ids per sequence |
| attention K cache | each of 10 trunk attention layers | F16 | `2 heads x 256` = 1024 B per token per layer | K AFTER q/k-norm and RoPE; observed `cache_k_l3` F16 `[512 per cell]` [V] |
| attention V cache | same | F16 | 1024 B per token per layer | raw V (no norm, no rope) |
| indexer cache | same | F16 | 256 values = 512 B per token per layer | per cell: raw indexer key (128) then the pooled key slot (128); a pooled key is stored in the row of the LAST member of its block of 4 and is the only thing scoring reads (`Q:915-949`, `MEM:` `kpool_access`); observed `cache_idx_k_l3` `[256]` F16 [V] |

Totals: fixed part `2,949,120 + 62,914,560 + 294,912 = 66,158,592 B` (63.1 MiB) per sequence; context part
`10*(1024+1024+512) = 25,600 B` per token (20 KiB KV + 5 KiB indexer). The MTP draft context additionally holds
the MTP block's own K, V and indexer cache (1024 + 1024 + 512 = 2,560 B per token) and no recurrent state
(`llama-model.cpp:3502-3507`).
KV/indexer types are the llama.cpp defaults (`-ctk/-ctv f16`); recurrent state is hard-wired F32
(`llama-model.cpp:3542-3543`). Recurrent states are zero-initialised when a sequence starts (observed `FILL`).

---

## 4. One token step, in execution order

Notation: `m` = block input after hyper-connection read, `y` = block output. Line numbers are `Q:` unless noted.

### 4.1 Embedding and stream initialisation

```
e    = token_embd[tok]                    # BF16 row -> F32, exactly; NO scaling            [V] node model.input_embed
R[s] = e   for s = 0..3                   # (HF: hidden_states.repeat(1,1,4), HF:1661)        [V] node hc_init  [2048 x 4]
```
(`Q:489-509`.) For the PLE layer the n-gram embedding `ple_emb` (2048) is gathered first (4.5).

### 4.2 Layer loop (il = 0..39)

```
for il in 0..39:
    if il == 1:  R = PLE(R, ple_emb)                       # 4.5, before the hc read of this layer
    (m, inj) = HC_read(R, hc_attn_*[il])                   # 4.3
    y = GDN(m, il)  if il is a GDN layer else  QSA_attention(m, il)       # 4.6 / 4.7
    R = HC_write(R, y, inj)                                # 4.3
    (m, inj) = HC_read(R, hc_ffn_*[il])
    y = MoE(m, il)                                         # 4.8
    R = HC_write(R, y, inj)                                # node l_last-il
h_nextn = R flattened to 8192 (before the final mixer)   # input of the MTP head
x = HC_head(R)                                         # 4.4, the output norm
logits = output.weight . x                               # Q6_K, no logit scale, no softcap
```
(`Q:511-591`; verified against HF `HF:1546-1571` and `HF:1659-1674`.)

### 4.3 Hyper-connection read and write (`Q:361-462`, `HF:1490-1518`) [V]

Read, for one token with residual `R[4][2048]`, tensors `gamma[4][2048]` (`hc_*_norm`), `Wdi` (`hc_*_down_inject`,
8192 -> 260), `Wup` (`hc_*_up`, 256 -> 8192):

```
xn[s]   = rms(R[s]; 1e-6) * gamma[s]                  # per stream s (row of 2048); nodes norm-il, hc_norm-il
v       = flatten(xn)  (8192)
z       = Wdi . v                                      # 260 values
z       = z * (1/4)                                    # BOTH parts scaled by 1/hc_count AFTER the matmul (Q:390)
lo      = silu(z[0:256])
gate    = Wup . lo                                     # 8192, node hc_gate-il (pre-sigmoid), reshaped [4][2048]
m       = (1/4) * sum_{s=0..3} xn[s] * sigmoid(gate[s])        # elementwise per stream, then mean; node hc_mixed-il
inj[s]  = z[256+s]                                     # pre-sigmoid; node hc_inject-il  [4]
```
Write, with block output `y` (2048):

```
w[s]    = 2 * sigmoid(inj[s])
R'[s]   = R[s] + y * w[s]                              # the RAW R (not xn) is the residual; Q:443-457, fused op DSV4_HC_POST
```
Facts that are easy to get wrong: the injection logits come from the NORMALISED streams `xn` (HF:1517); there is no
bias anywhere; `w` is the same scalar for all 2048 channels of a stream; the 1/4 is applied to the matmul result
(equivalently to `Wdi`), the mean is a separate 1/4. Fused op `DSV4_HC_PRE` computes `scale * sum_h x*sigmoid(g)` with
`scale = 1/4` (`OPS:11701-11760`), `DSV4_HC_POST` computes `x*post[s] + residual[s]` (`OPS:11785-11857`).

### 4.4 Final mixer (the output norm) [V]

Identical to the read side with `gamma = output_hc_norm`, `Wdi := output_hc_down` (8192 -> 256, no inject rows),
`Wup := output_hc_up`; `result_norm = (1/4) sum_s xn[s]*sigmoid(gate[s])` (2048); `logits = output.weight . result_norm`
(`Q:581-591`). `result_norm` has large entries (|x| up to ~87 on the test prompt); that is normal.

### 4.5 N-gram (PLE) injection at block 1 (`Q:1403-1646`, `HF:792-987`) [V]

**Hash (host, exact integer arithmetic).** For token at sequence index `i` (0-based) with ids `t[i]`:

```
ctx[0] = t[i]                                  # the token itself, even if it is EOS
cut    = false
for s in 1, 2:
    p = t[i-s]  if i-s >= 0 else NONE          # before the sequence start = NONE
    cut = cut or p is NONE or p == 248044      # an EOS (or the start) cuts everything older
    ctx[s] = 248044 if cut else p
for n in 2, 3:                                 # bigram heads 0..7, trigram heads 8..15
    mixed = (uint64) ctx[0] * m[0]
    for j in 1..n-1:  mixed ^= (uint64) ctx[j] * m[j]        # uint64 arithmetic; operands < 2^63, no overflow occurs
    for g in 0..7:
        h   = (n-2)*8 + g
        row[h] = (int32)( mixed % head_vocab_sizes[h] + head_offsets[h] )
```
(`Q:1464-1490`.) The bigram uses `m[0], m[1]`, the trigram uses `m[0], m[1], m[2]` (the same `ctx[0..1]`). EOS is
`ple.eos_token_id = 248044` (HF reads `eos_token_id[0]`; with our scalar config the two agree, see section 11).
In batches, `t[i-1], t[i-2]` come from earlier tokens of the same sequence including earlier tokens of the same batch.

**Gather.** `emb = concat_{h=0..15} dequant(per_layer_token_embd[row[h]])` (16 rows x 128 = 2048 values, head 0 first;
a Q8_0 row decodes to `d*q` exactly) [V: bit-exact on 5 positions]. Node `ple_embd` (observed `[2048 x T]`).

**Injection** (block 1, applied to `R` BEFORE that layer's attn hyper-connection read):

```
key    = rms( ple_key . emb  reshaped [4][2048]; 1e-6 ) * ple_norm_key[s]       # ple_key: 2048 -> 8192, BF16
value  = ple_value . emb                                                         # 2048 -> 2048, BF16
query  = rms( R[s]; 1e-6 ) * ple_norm_query[s]
a[s]   = sum_i key[s][i]*query[s][i] / sqrt(2048)
gate[s]= sigmoid( sgn(a[s]) * sqrt(max(|a[s]|, 1e-6)) )                          # node ple_gate-1  [4]
gv[s]  = value * gate[s]                                                         # node ple_gated_value-1  [4][2048]
cin    = rms( gv[s]; 1e-6 ) * ple_norm_conv[s]                                   # conv input, flattened [8192]
conv[c, t] = silu( sum_{k=0..3} ple_conv1d[k][c] * cin[c, t - 3*(3-k)] )         # c = s*2048+i, taps 9,6,3,0 back; cin before the start = 0
R'[s]  = R[s] + (gv[s] + conv[s])                                                # node ple_conv_out-1 is conv; the sum gv+conv is formed first (Q:1645)
```
The conv history is the last 9 columns of `cin` (section 3; memory element `c*9 + k`, `k = 0` oldest). `cin[c, t-9]` pairs
with `ple_conv1d[0]`, `cin[c,t]` with `ple_conv1d[3]`. [V on positions 0..4: gate, gated value, conv, and the next layer's
input norm, all within 3.4e-7.]
Rounding of the CPU reference (section 9): `ple_key . emb` and `ple_value . emb` are BF16 matmuls, so `emb` is rounded to BF16
before them. The depthwise conv is NOT: `ggml_conv_2d_dw` reads the BF16 kernel as exact floats and the activation as F32
(`ggml-cpu.cpp:497-499`, `OPS:7862-7870`), so `cin` is not rounded (the `fused_conv_2d_dw` path is chosen by a probe at context
creation; only a backend that lacks it falls back to im2col + `mul_mat`, which WOULD round `cin` to BF16).
**The gate is discontinuous at `a = 0`**: `sgn(0) = 0` gives `gate = 0.5`, but `a = +-1e-7` gives `sigmoid(+-1e-3) = 0.5 +- 2.5e-4`
(the clamp makes `|sgn(a) sqrt(max(|a|,1e-6))|` jump from 0 to 1e-3). Any rounding difference that flips the sign of a tiny `a` moves
`gate` by 5e-4. On the test prompt all `|a|` are far from 0 (the gate logits are -2.2..-8, i.e. `|a|` = 5..65), so this is a latent
cliff, not an observed effect.
**Hash check added in review [V]**: on the 9-token sequence `9419 248044 821 803 248044 369 11 248046 5` (EOS 248044 at indices 1 and
4, `<|im_end|>` 248046 at index 7) the 2048-value `ple_embd` of every position is bit-exact (max abs diff 0) with the rule above,
and a variant WITHOUT the EOS reset differs by 1.0 and 1.25 at the two positions (2 and 5) that follow an EOS: the reset rule
(older tokens replaced by 248044, the EOS token itself kept as `ctx[0]`, 248046 not special) is confirmed.

### 4.6 Gated DeltaNet layer (`Q:1215-1345`, `HF:460-644`) [V]

Input `m` (2048). Layer tensors per 2.3.

```
qkvz  = attn_qkv_gate . m                        # 12288;  qkv = qkvz[0:8192], z = qkvz[8192:12288]   (Q:697-707)
ba    = ssm_beta_alpha . m                       # 64;     beta_raw = ba[0:32], alpha = ba[32:64]      (Q:1242-1248)
col   = qkv (pre-activation)                     # one new column per token
out[c]= silu( sum_{k=0..3} ssm_conv1d[k][c] * col[c, t-3+k] )     # col[-3..-1] = conv history; taps: k=0 oldest .. k=3 current
q     = out[0:2048]    as 16 heads x 128;  k = out[2048:4096] as 16 x 128;  v = out[4096:8192] as 32 x 128 (tiled order)
conv history <- last 3 columns of [history | qkv columns]      # pre-conv, pre-silu
q^_g  = q_g / sqrt(sum(q_g^2) + 1e-6)            # per K head g, L2 norm; eps INSIDE the root, sum not mean (M:14-18, HF:235-238)
k^_g  = k_g / sqrt(sum(k_g^2) + 1e-6)
beta  = sigmoid(beta_raw)                         # [32]
g     = softplus(alpha + ssm_dt.bias) * ssm_a     # [32], <= 0, log decay (Q:1262-1267)
for v head h in 0..31 (file order), K head kh = h mod 16:
    S_h  <- exp(g_h) * S_h                        # decay first
    kv   = S_h^T k^_kh                            # kv[j] = sum_i S_h[i][j] k^[i]
    d    = (v_h - kv) * beta_h                    # [128]
    S_h  <- S_h + k^_kh (outer) d                 # S_h[i][j] += k^[i]*d[j]
    o_h  = (S_h^T q^_kh) / sqrt(128)              # read AFTER the update; the 1/sqrt(128) is applied to the OUTPUT (OPS:11375, 11483), q itself is not scaled
n_h   = rms(o_h; 1e-6) * ssm_norm * sigmoid(z_h)  # z_h = z[128h : 128h+128] (tiled order like v); the gate is SIGMOID (HF output_gate_type)
y     = ssm_out . concat_h(n_h)                   # 4096 -> 2048
```
Order inside the recurrence is exactly: decay, read `S^T k`, delta, rank-1 write, read `S^T q` (`OPS:11464-11483`).
`S` is stored transposed (`s[j*128+i]`), memory `S[h][j][i]`. Node names: `linear_attn_qkvz-il`, `conv_output_raw-il`,
`conv_output_silu-il`, `q_conv_predelta-il`, `k_conv_predelta-il`, `v_conv_predelta-il`, `gate-il` (= `g`, shape `[1,32,T]`),
`beta_sigmoid-il`, `state_predelta-il`, `new_state-il`, `attn_output-il` (the GDN core output `[128,32,T]`),
`final_output-il`, `linear_attn_out-il`.
[V on layer 0, positions 0..4 with the state chained: conv, silu, L2 norm, beta, gate, the delta rule (output and new state), the gated norm, each within 3e-7 relative.]

### 4.7 Sparse (QSA) attention layer (`Q:1137-1213`, `Q:898-1055`, `HF:1398-1487`, `HF:1291-1358`)

Input `m` (2048), position `p`, sequence rank `r` (= `p` for plain text starting at 0).

```
qf    = attn_q . m                         # 8192 = 16 heads x [q 256 | gate 256]
k0    = attn_k . m  (2 x 256);  v0 = attn_v . m (2 x 256)
q_h   = rms(qf_h[0:256]; 1e-6) * attn_q_norm          # per head, gamma 256
k_g   = rms(k0_g; 1e-6)         * attn_k_norm
q_h, k_g <- RoPE(first 64 dims; position p; base 1e7; pairs (i, i+32) i=0..31; angle_i = p * 1e7^(-2i/64)); dims 64..255 pass through
```
RoPE detail [V]: text positions make all three M-RoPE axes equal, so IMROPE degenerates to plain NEOX rotation of the
first 64 dims: for `i in 0..31`: `(x_i, x_{i+32}) -> (x_i cos a_i - x_{i+32} sin a_i, x_i sin a_i + x_{i+32} cos a_i)`
(`OPS:6350-6410`, `OPS:6423-6437`, `OPS:6572`). ggml builds `a_i` by repeated float multiplication
(`theta *= powf(base, -2/64)`, `OPS:6503`); HF multiplies in float32 `position * inv_freq`. See section 11 for the
precision consequence at long positions.

**Indexer** (also computed from `m`; one pooled key per block of 4 cells):

```
iq    = indexer.q_proj . m   (4 x 128);   ik = indexer.k_proj . m  (128)         # BF16 weights
cache row of this token:  [ ik (raw, NOT normed, NOT rotated)  |  pooled slot ]   # F16
block b = cells with rank 4b .. 4b+3. When rank 4b+3 is inserted the block is complete:
   pooled_b = RoPE_{pos(4b)}( rms( mean_{j<4} F16(ik[4b+j]) ; 1e-6 ) * indexer.k_norm )     # mean BEFORE norm and rotation; rotation by the position of the FIRST member
iq_h  = RoPE_p( rms(iq_h; 1e-6) * indexer.q_norm )      # 4 heads, RoPE on the first 64 of 128 dims, NEOX pairing (i, i+32)
nv    = (r + 1) // 4                                     # complete blocks visible to this token
score_b = (1/sqrt(128)) * sum_{h=0..3} max(0, iq_h . pooled_b)       for b < nv ; -inf for b >= nv      (OPS:12909-12989)
sel   = the min(nv, 512) blocks with the highest score (ties: arbitrary, ggml uses partial_sort)      # 512 = indexer.top_k / 4
cells attended = 4 cells of each selected block   UNION   tail cells with ranks 4*nv .. r   ( (r+1) mod 4 of them, 0..3, always includes the token itself when non-empty )
```
**Self-attention exception** (`MEM:977-990`: `n_tail = (rank+1) % 4`): when `(r+1) mod 4 == 0` the tail is EMPTY and the current token
is the last member of the newest complete block `nv-1`. That block is attended only if it is among the 512 selected; for `nv > 512`
it can be dropped, and then the token does NOT attend to itself (nor to the other three members of that block). The statement
"a token attends to itself" below holds only for `nv <= 512` or a non-empty tail or a selected newest block.
The pooled key of a block is computed from the F16 raw keys of the cache at the moment the block is complete (all four members
present); it is then stored in F16 in the row of the last member (`MEM:866-880`). A token inserted later overwrites its row
with `[raw | 0]`, so after a rollback the pooled slot of any block that contains a re-inserted token must be recomputed.
[V] on a 5-token prompt (score of block 0 at ranks 3 and 4 reproduced to 6e-8 using the F16-rounded pooled key) and
on a 2052-token random prompt at ranks 2050 and 2051: the selected cell set equals "512 best blocks x 4 + tail" exactly,
the visible-block count is `(r+1)//4`, and the tail order in the reference's cell list is `r, r-1, r-2`.
[V, added in review] Pooled keys of ALL 513 complete blocks of the 2052-token random prompt (layer 3, node `indexer_k-3` read
back from the batched prefill graph) equal `F16( RoPE_{4b}( rms(mean_j F16(indexer_k_raw[4b+j]); 1e-6) * indexer.k_norm ) )`:
median relative error 0, max 1.5e-4 (F16 rounding ties). Rotating by the position of the LAST member (`4b+3`) misses by 0.28..0.57,
omitting the rotation by up to 0.99: so "mean, then norm, then RoPE at the FIRST member's position" is confirmed beyond block 0.
(For text, the pooled-key M-RoPE position is `[4b, 4b, 4b, 4b]`: the cell's stored `ext.y/ext.x` equal the text position,
`MEM:884-890`, `llama-kv-cache.cpp:1190-1195`; the 4th axis is never used with sections `[11,11,10,0]`.)

**Exactly when the result is dense.** `nv <= 512` selects every complete block, so the attended set is ALL tokens
`0..r` (`4*nv` block cells plus the tail): `r + 1 <= 2051` is dense. At `r = 2050` (2051 tokens) 512 blocks + 3 tail
cells = every token [V]; at `r = 2051` (2052 tokens) `nv = 513` and the single lowest-scoring block is dropped
(observed: block 257, score 4.938 against the weakest kept 5.008) [V]. So contexts up to 2051 tokens need no
indexer at all: dense causal attention is bit-for-bit the same selection. The pooled-key and scoring work is only
needed from the 2052nd token on, but pooled keys of EVERY complete block must be maintained from the start.

**Attention proper** over the attended cells only (the mask is replaced by the selection; causality is implied):

```
for Q head h (0..15), KV head g = h / 8:
    s_c   = ( q_h . K[c][g] ) / sqrt(256)          # kq_scale = 1/16 (Q:1192); K = F16 cache of rotated, normed keys
    p     = softmax_c(s_c)
    o_h   = sum_c p_c V[c][g]                       # 256
o       = concat_h(o_h) * sigmoid(gate)             # gate = qf_h[256:512] flattened over heads (4096); nodes gate_sigmoid-il, attn_gated-il
y       = attn_output . o                           # 4096 -> 2048 ; node attn_output-il
```
The K/V of the current token are written to the cache before attention, so a token attends to itself.
llama.cpp runs this as FLASH_ATTN_EXT on F16 K,V with F32 accumulation. **`q` is NOT rounded to F16 in the CPU build that
serves as the oracle**: `type_traits_cpu[F16].vec_dot_type` is F32 there, so `q` stays float32 and the dot is
`ggml_vec_dot_f16_f32` (K widened). An emulation with F16-rounded `q` is 1e-5..5e-4 off (the 1.1e-4 first seen on layer 3);
with float32 `q` the CPU reference reproduces the oracle's attention to 2.2e-7, many rows bit for bit (`rue-ref check-attn`,
10 layers x 24 positions) [V]. The GPU kernels do round `q` to F16 (operand format of `attn_part`); the reference's act32
mode mirrors that.

### 4.8 MoE feed-forward (`Q:1347-1401`, `G:2418-2790`, `HF:703-743`) [V]

```
logits = ffn_gate_inp . m                              # F32 x F32; 256 values; node ffn_moe_logits-il
p      = softmax(logits)                               # over all 256, node ffn_moe_probs-il
sel    = top-8 indices of p (descending; ties arbitrary)              # node ffn_moe_topk-il (i32 [8])
w      = p[sel] / max( sum(p[sel]), 6.103515625e-5 )   # renormalise (norm_topk_prob = true); no extra scale
for e in sel (order k = 0..7):
    a   = silu(Wgate_e . m) * (Wup_e . m)              # 512; node ffn_moe_swiglu-il;  gate = ffn_gate_exps[e], up = ffn_up_exps[e]
    o_e = Wdown_e . a                                  # 2048; node ffn_moe_down-il;   ffn_down_exps[e] is 512 -> 2048
moe    = sum_k w_k * o_{e_k}                            # F32 adds in order k = 0..7; node ffn_moe_out-il
sa     = silu(ffn_gate_shexp . m) * (ffn_up_shexp . m)  # 512 ; node ffn_swiglu-il
so     = ffn_down_shexp . sa                            # node ffn_shexp-il
sg     = sigmoid( ffn_gate_inp_shexp . m )              # scalar (F32 dot); node shared_expert_gate_sigmoid-il
y      = moe + sg * so                                  # the shared expert is NOT multiplied by routing weights; node ffn_out-il
```
No SwiGLU clamp (`swiglu_clamp_exp` unset), no router bias, no expert groups. [V]: routing logits (1e-7), selected
set, normalised weights, `moe_out = sum w_k o_k`, SwiGLU, the shared branch and the final sum, layer 0, 5 positions.
The expert matrix products themselves were not recomputed (IQ-quant dequantisation was not part of this check).

### 4.9 Output head

`x = HC_head(R)` (4.4), `logits = output.weight . x` over the full 248320 vocabulary. [V: three logits at two positions
equal the dot product of the dequantised Q6_K row with `result_norm` to within the Q8_K activation-quantisation noise
(0.002..0.074 absolute on logits of size 6..15).]

---

## 5. The MTP block (blk.40) (`Q:594-687`) [S]

A second graph, built only when the MTP head is loaded, run in its own context that holds the MTP block's K/V and
indexer cache and no recurrent layer. Per token row, inputs: the token `x` (id), and `h` = the trunk's 8192-wide
residual `h_nextn` (= `l_last-39`, R after layer 39, BEFORE the final mixer, flattened stream-major).

```
h_n    = rms( h (all 8192 at once) ; 1e-6 ) * nextn.hnorm            # ONE RMS over 8192, then gamma[8192]; not per stream
e_n    = rms( token_embd[x] ; 1e-6 ) * nextn.enorm                    # 2048
R0[s]  = eh_proj . concat( e_n , h_n[s*2048:(s+1)*2048] )             # 4096 -> 2048, for each stream s; e first, h second
attn   : (m, inj) = HC_read(R0, hc_attn_*[40]);  y = QSA_attention(m, block 40) (same math as 4.7, own cache, own indexer);  R1 = HC_write(R0, y, inj)
ffn    : (m, inj) = HC_read(R1, hc_ffn_*[40]);   y = MoE(m, block 40);   R2 = HC_write(R1, y, inj)
h_out  = flatten(R2)                                                  # node h_nextn-40; feeds the NEXT draft step as h
x_out  = HC_head(R2) with nextn.hc_head_norm / hc_head_down / hc_head_up
logits = output.weight . x_out                                        # the SHARED lm head
```
Row pairing (`common/speculative.cpp:1977`, `2163-2195`, `2308`, `2412`): the MTP row at position `q` consumes
`(h_{q-1}, x_q)`, i.e. the trunk residual of the PREVIOUS position and the token at `q`, and predicts the token at `q+1`.
The very first row of a sequence has no previous trunk row: its `h` is the ZERO vector (`pending_h` is zero-initialised,
`speculative.cpp:2066`; `rms(0; 1e-6)` is exactly 0, so `h_n = 0` and `R0[s] = eh_proj[:, 0:2048] . e_n` for all four
streams). Every MTP row carries its own text position `q` (`[q,q,q,0]`, `Q:643`), which drives both the RoPE of the MTP
attention/indexer and the pooled-key blocks of the MTP cache (block structure identical to the trunk's, cache ranks 0, 1, 2, ...).
After a verification step the first draft row uses the last accepted token `x` at `pos0` with the trunk `h` of the row
before it; each further draft row uses the previous draft's token (position `pos0 + i + 1`) and the previous MTP row's
own `h_out`. The MTP K/V/indexer cache is filled for all prompt positions by a catch-up decode pairing each token with
the trunk `h` shifted right by one. No PLE in the MTP block.
Weights are all Q4_K (2.7); the norms `enorm`/`hnorm` carry the folded 1+w (`CQ:483` via names ending `norm.weight`;
Strata's MTP runtime adds 1.0 to these zero-centred weights too, `qwen4_mtp_strata_rt.py:257`). HF transformers ignores
`mtp.*` (`HF:998`, `HF:2487`), so the MTP mathematics is defined only by llama.cpp. NOT run-verified.

---

## 6. Batched (prompt) processing: what differs

Mathematically nothing: every token's output is the same function of its prefix as in the single-token step. What an
implementation must do differently:

1. **GDN recurrence over many tokens.** llama.cpp has one op for any `T` (`ggml_gated_delta_net`): on the CPU it loops the
   tokens sequentially per (head, sequence) with the same update as 4.6 (`OPS:11443-11485`). Backends are free to use a
   chunked scan. The HF chunked form (chunk 64, `HF:242-380`) in the transcription used here, with `q` pre-scaled by `1/sqrt(128)`,
   `beta`, `g` per token, `cum = cumsum(g)` inside the chunk:
   ```
   pd[i][j]   = exp(cum_i - cum_j)  for j <= i, else 0
   A          = I + tril( (K*beta) K^T * pd, -1 )                     # unit lower triangular
   new_v      = A^-1 (V*beta)          kcum = A^-1 ( (K*beta) * exp(cum) )
   v_new      = new_v - kcum S                                         # S = state entering the chunk, [i][j]
   out_chunk  = (Q * exp(cum)) S + ((Q K^T) * pd) v_new
   S          = S * exp(cum_last) + (K * exp(cum_last - cum))^T v_new
   ```
   [V] equals the sequential recurrence to 3e-16 in float64 (chunk 16 and 64, 150 tokens, 3 heads, synthetic data).
2. **GDN conv.** `conv_input = [3-column history | T new columns]`, output column `t` uses columns `t..t+3`; the new history
   is the last 3 columns. The PLE conv is the same with 9 history columns and dilation 3.
3. **Attention / indexer.** The K/V/raw-key rows of all tokens of the ubatch are written to the cache first; each token
   then uses its own rank `r`, own visible-block count `nv = (r+1)//4`, own top-512 and tail. Blocks completed inside the
   ubatch are pooled in the same graph before scoring (`Q:926-949`). When 8 queries share a cell list (`sel_group`,
   `Q:781-786`) the list is the union of their picks and each row keeps its own mask: semantics unchanged
   (`OPS:11970-12066`). Observed lists are in ascending BLOCK order (not score order), then the tail, then `-1` padding.
4. **N-gram rows** for all `T` tokens are computed on the host first (`Q:1431-1502`); token `i` may use tokens
   `i-1, i-2` of the same ubatch. The PLE conv runs over `[9 history | T]` columns.
5. **MoE** routes each token independently; only the experts hit by some token are read.
6. **Output rows.** Only requested rows are projected: layer 39 and the head crop to the output ids
   (`Q:539-547`, `Q:574-578`).
7. **Sequence splitting.** A long prompt is processed as consecutive ubatches (default 512); every state above carries over
   and the results are mathematically identical to one pass.

**Measured numerical gap (a warning for parity tests).** On the 5-token prompt `Hello, my name is` (ids
9419 11 821 803 369), the llama.cpp CPU graph run as batched prefix + single token differs from the all-single run: at
position 4 `max|d logit| = 0.80` (max logit 12.8), `rms d(result_norm) / rms = 4.9e-2`, argmax unchanged (2832); prefix
sizes 2, 3, 4 give 0.78, 0.81, 0.80 against all-single and 0.50..0.64 against each other.
**Cause (found in review, by dumping the nodes of the batched prefill graph with `oracle_acts --prefix 4 --dump-prefix` and
comparing token column `t` with the single-token run of position `t`)**: it is NOT a semantic difference. The batched
graph computes the same function with a different float accumulation order, so every node differs from the single-token one by
1e-8..1e-7 relative (token 0 exactly 0; e.g. `hc_combine-0` 8e-8..1e-7 at tokens 1..3). At token 3 the first node above 1e-6 is
the ffn-side HC read of layer 0, `hc_gate-0` (2nd occurrence): 6.3e-5 against exactly 0 at tokens 0..2 (and 0 on the attn side):
a ~1e-7 difference in `lo = silu(z/4)` most probably moved one element across a Q8_0 rounding boundary of the activation quantiser
that feeds `hc_up` (a one-step flip, 1/127 of the block maximum, in one element; the flip itself was inferred from the size and
location of the jump, the quantiser input was not dumped). The jumps then grow: `ffn_moe_gate-0` 6.9e-4, `ffn_moe_down-0` 5.2e-3,
`ffn_moe_out-0` 3.6e-3 (each matmul re-quantises its input to Q8_K/Q8_0, a new chance to flip), then `ple_gate-1` 3.2e-4,
`linear_attn_qkvz-1` 3.3e-3, hence the 1.7e-3 seen earlier in the layer-1 conv history. So layer 0 is NOT bit-identical between
the two modes (the earlier statement looked at position 4 only), and the noise enters through the quantised-activation matmuls,
not through the PLE, the hash or the GDN. Consequence for an engine: expect a relative noise of 1e-3..1e-2 in MoE outputs
whenever its activation-quantisation boundaries differ from the oracle's; it is not a bug. Parity tests between engines must
therefore compare per-operation outputs on identical inputs (feed the oracle's own input node), or compare distributions
(top-1 agreement, KL), never end-to-end elementwise.

---

## 7. Output rows, positions, masks in short

- Causality is by construction (rank-based visibility, tail up to and including the token).
- Positions are consecutive integers from 0; the indexer groups by rank (cell order), which equals position for a
  normal sequence (`indexer_kpool_by_order = true`, `Q:82-84`, `MEM:415-480`).
- Sequence removal/shift (`seq_rm`, `seq_add`) invalidates pooled keys from the edited position (`MEM:152-215`):
  an engine without those operations does not need it. After a rejected speculative tail, pooled keys of blocks that
  were completed by rejected tokens must be recomputed from the retained raw keys.

---

## 8. Callback node names (what an evaluation callback sees)

Names are `"<name>-<il>"` for layer nodes (`il >= 0`) and plain for global nodes (`src/llama-context.cpp:3320-3326`).
The list below was OBSERVED by running `llama-eval-callback` and `oracle_acts` (CPU, single-token and batched graphs, fused
ops on) on this file; "(source)" marks names read from source that did not occur in the runs. A name can occur several times
per layer because `cb()` renames the tensor it is given: the occurrence order is given where it matters.

| stage | node names (in order) |
|---|---|
| embedding | `ple_embd` (before everything), `model.input_embed`, `hc_init` `[2048,4,T]` |
| HC read (attn side, then again ffn side) | `norm-il` (rms of R, `[2048,4,T]`), `hc_norm-il` (gamma applied, `[8192,T]`), `hc_gate-il` (`Wup.lo`, pre-sigmoid), `hc_mixed-il` (`[2048,T]`), `hc_inject-il` (`[4,T]`, = `z[256:260]`, pre-sigmoid) |
| HC write | attn side `hc_combine-il` `[2048,4,T]`; ffn side `l_last-il` (the second write is renamed `l_last`, so there is NO ffn-side `hc_combine`) |
| PLE (il = 1) | `ple_gate-1`, `ple_gated_value-1`, `ple_conv_out-1`, `conv_state_at-1` (first occurrence = PLE history `[9,8192]`, second = the GDN conv history of layer 1) |
| GDN | `conv_state_at-il` `[3,8192]`, `linear_attn_qkvz-il`, `linear_attn_qkv_mixed-il`, `conv_output_raw-il`, `conv_output_silu-il`, `q_conv-il`, `q_conv_predelta-il`, `k_conv-il`, `k_conv_predelta-il`, `v_conv_predelta-il`, `beta_alpha-il`, `alpha-il`, `a_softplus-il`, `gate-il`, `beta-il`, `beta_sigmoid-il`, `state_predelta-il`, `new_state-il`, `attn_output-il` (GDN core output `[128,32,T]`; NOTE the same name is the o_proj result in attention layers), `z-il`, `final_output-il` `[4096,T]`, `linear_attn_out-il` |
| attention | `indexer_k_raw-il`, `indexer_pool_k_new-il`, `indexer_k-il`, `indexer_q-il`, `indexer_score-il`, `indexer_top_k-il` (i32), `indexer_sel-il` (F16 mask), `indexer_sel_rows-il` (i32 cell list), `kq_mask_qsa-il`, `Qcur_full-il`, `Qcur_reshaped-il`, `Qcur_normed-il`, `Qcur-il` (after RoPE), `Kcur-il` (twice: projection `[512,T]`, then after norm+RoPE `[256,2,T]`), `Kcur_normed-il`, `Vcur-il` (twice: projection, then reshaped), `q_qsa-il`, `attn_pregate-il` `[4096,T]`, `gate_reshaped-il`, `gate_sigmoid-il`, `attn_gated-il`, `attn_output-il` |
| MoE | `ffn_moe_logits-il`, `ffn_moe_probs-il`, `ffn_moe_argsort-il`, `ffn_moe_topk-il`, `ffn_moe_weights-il`, `ffn_moe_weights_sum-il`, `ffn_moe_weights_sum_clamped-il`, `ffn_moe_weights_norm-il`, `ffn_moe_gate-il`, `ffn_moe_up-il`, `ffn_moe_swiglu-il`, `ffn_moe_down-il`, `ffn_moe_weighted-il`, `ffn_moe_out-il`, then `ffn_gate-il`, `ffn_up-il`, `ffn_swiglu-il`, `ffn_shexp-il`, `shared_expert_gate-il`, `shared_expert_gate_sigmoid-il`, `ffn_shexp_gated-il`, `ffn_out-il` |
| head | `h_nextn` (`[8192,T]`, = `l_last-39` flattened), `norm`, `hc_norm`, `hc_gate` (global, no suffix), `result_norm` `[2048,T]`, `result_output` `[248320,T]` |
| MTP graph (source) | `mtp_tok_embd-40`, `mtp_hnorm-40`, `mtp_enorm-40`, `mtp_eh_proj-40`, then the HC/attention/MoE names with `il = 40`, `h_nextn-40`, `result_norm`, `result_output` |
| DFlash taps | `layer_inp-il` = mean over the 4 streams of `R` at layer input, only if requested (source, `Q:512-516`) |

Review check: every node name in the table above (except the source-only rows `layer_inp`, the MTP graph and `DSV4_*`) occurs in
the full single-token node list of `acts1` (position 4, 5427 rows). Names that list also contains and the table does not:
state/cache tensors `cache_k_l{il}`, `cache_v_l{il}`, `cache_idx_k_l{il}` (attention layers), `cache_r_l{il}` (GDN conv history,
all 30 GDN layers), `cache_s_l{il}` (GDN matrix state), `cache_ple_r_l1` (PLE conv history), `rs_s_copy`, and graph inputs
`inp_tokens`, `inp_pos`, `out_ids`, `attn_inp_k_idxs`, `attn_inp_v_idxs`, `inp_mixed_*`.
Most intermediate views and reshapes are unnamed (`node_NNN`); fused ops hide the pieces they replace:
`DSV4_HC_PRE` replaces `sigmoid(gate)*xn` and the stream mean, `DSV4_HC_POST` replaces the repeat/multiply/add, so
`2*sigmoid(inj)` is never a named node and the "norm" node of an HC read may be fused with its gamma multiply.

---

## 9. Numerics of the reference (what the CPU oracle actually computes)

- Activations are F32. Before each matrix product the CPU converts the activation row to the `vec_dot_type` of the
  weight type (`ggml-cpu.c:1365-1366`, `1436`, `1460`): **Q8_0** for Q8_0 weights, **Q8_K** (256-wide blocks) for
  Q6_K/Q5_K/Q4_K/IQ4_XS/IQ3_S/IQ3_XXS/IQ2_*/IQ1_M, **BF16** for BF16 weights (activation rounded to BF16, round to
  nearest even), F32 for F32 weights (`ggml-cpu.c:218-410`). Q8_0 activation quantisation (x86 path, `arch/x86/quants.c:302-352`, taken on the AVX2/AVX512 oracle build): per
  32-block `amax = max|x|`, `d = amax/127` stored as F16, `id = 127/amax` per the source (see the caveat below), `q = round_half_even(x*id)` (`_MM_ROUND_NEAREST`),
  so a value sits on a rounding boundary when `x*127/amax` has fraction exactly .5; products `d_w * d_x * sum(q_w*q_x)` in float.
  **Verified in review (Q8_0 rounding is HALF TO EVEN, not half away from zero)**: re-running the numpy emulation of the HC read
  on the exact dumped `hc_norm-L` for layers 0..3, both sides, 5 positions (40 reads), the 4 `hc_inject` outputs (they depend only on
  the quantised `xn`) are reproduced to <= 2.7e-7 with half-even and are off by up to 4.2e-5 in 2 of 40 reads with half-away; the
  earlier outlier (4.8e-5 at position 2) came from the emulation's half-away rounding, not from the reference. Whether the scale is
  `127/amax` (source) or `1/d` could not be separated: through `hc_gate` (which also re-quantises `lo = silu(z/4)`, whose exact bits
  were not dumped) `1/d` reproduces all 40 reads (<= 2.1e-7) and `127/amax` misses one (6.5e-5).
  Q8_K (256-block, `ggml-quants.c:2784-2819`, generic code even on x86): `max` = the signed element of largest `|x|` (first one on ties),
  `iscale = -127/max`, `q = min(127, nearest_int(iscale*x))` with `nearest_int` = add-2^23-magic, i.e. round half even, `d = 1/iscale`
  (negative when `max > 0`), `bsums` per 16. [V] My numpy emulation of this reproduces the HC read of layer 0 to 2e-7
  relative (4.8e-5 at one position with the half-away rounding the first emulation used; none with half-even, see above); the final mixer (BF16 weights) matches to <= 3.4e-6 (typically 1e-7) WITH BF16 activation rounding and is off by 3e-5..1.3e-4 without it.
- Recurrent state, conv histories, cached router probabilities: F32. KV and indexer caches: F16. Flash attention keeps `q`
  in F32 in this build (section 4.7).
- Transcendentals use `expf`/`log1pf`/`sqrtf` in float (except SiLU/SwiGLU over whole rows: SIMD polynomial exp, see section 0); RMS sums accumulate in double.
- The fused HC ops compute in float; the unfused graph gives the same values.
- The error floor you can expect on identical inputs per operation is ~1e-7 relative for dense F32 work, ~1e-4 relative
  after attention (F16 internals), up to ~1e-2 relative on logits (Q8_K activation rounding).

---

## 10. Sampling, special tokens, chat format (essentials)

- Defaults in the GGUF: `temperature 1.0`, `top_k 20`, `top_p 0.95` (`general.sampling.*`). Model card: thinking mode
  `temperature 1.0, top_p 0.95, top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1`; non-thinking
  `temperature 0.7, top_p 0.8, top_k 20, min_p 0, presence_penalty 1.5`. Max output suggestions on the card: 262,144 reasoning
  plus 131,072 answer tokens.
- Special token ids (all control type): `<|endoftext|>` 248044 (= pad, PLE EOS), `<|im_start|>` 248045, `<|im_end|>` 248046
  (= tokenizer EOS), `<|vision_start|>` 248053, `<|vision_end|>` 248054, `<|image_pad|>` 248056, `<|video_pad|>` 248057,
  `<tool_call>` 248058, `</tool_call>` 248059, `<|fim_prefix/middle/suffix/pad|>` 248060..248063, `<tool_response>` 248066,
  `</tool_response>` 248067, `<think>` 248068, `</think>` 248069, `<|audio_start|>` 248070, `<|audio_end|>` 248071,
  `<|audio_pad|>` 248076. 33 control tokens in 248044..248076. End-of-generation: `<|im_end|>` and `<|endoftext|>`
  (llama.cpp EOG rule `llama-vocab.cpp:3300-3335`).
- Tokenizer: byte-level BPE (`tokenizer.ggml.model=gpt2`, `pre=qwen4`): pre-tokenizer regex `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  (`llama-vocab.cpp:419-424`; digits one at a time), `ignore_merges = true` (a pre-token that is itself a vocabulary entry is
  emitted without merging, `llama-vocab.cpp:2613-2616`), no BOS, no EOS appended, no space cleanup. Example:
  `Hello, my name is` -> 9419 11 821 803 369.
- Chat format (`models/templates/Qwen4-35B-A3B.jinja`; the GGUF's `tokenizer.chat_template` is the same template except for
  how the assistant turn is split into loss-mask blocks (`<think>` and, for effort `off` with empty reasoning, `</think>` are
  emitted before `{% generation %}`); the RENDERED TEXT is identical, checked by reading both): every prompt starts
  `<|im_start|>system\nReasoning effort is set to {effort}.` (+ the tool block if tools are given) `<|im_end|>\n`, with
  `effort` in {xhigh, high, low, off}, default `high`. A user-supplied system message follows as its own
  `<|im_start|>system\n...<|im_end|>\n`. Then `<|im_start|>{user|system}\n{content}<|im_end|>\n` (role `developer` is rendered as `system`) and, for tool results,
`<|im_start|>tool\n{content}\n<|im_end|>\n` (NOTE the extra `\n` before `<|im_end|>` that only tool messages have); an assistant turn
  is `<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n` (the think block is always written, empty
  if there was no reasoning). The generation prompt is `<|im_start|>assistant\n<think>` and, when effort is `off`,
  `<|im_start|>assistant\n<think></think>`. `<think>` and `</think>` are single tokens (248068, 248069). Tool calls
  are `<tool_call>\n<function=NAME>\n<parameter=ARG>\nVALUE\n</parameter>\n</function>\n</tool_call>` and follow the assistant
  `{content}` with no separator; assistant `reasoning` and `content` are whitespace-trimmed; the tool block is appended to the
  system header after `\n\n` (`# Tools\n\nYou may call ...`). Message text is
  tokenized with specials NOT parsed (no injection of control tokens from user text).

---

## 11. Where llama.cpp and the Hugging Face reference differ

1. **MTP exists only in llama.cpp.** HF ignores `mtp.*` (`HF:998`, `HF:2487`). The MTP maths in section 5 is llama.cpp's
   (and the converter's folding of `fc_embedding|fc_hidden` into `eh_proj`, `CV:191-197`).
2. **V-head order.** HF groups V heads by K head; the GGUF is tiled (2.6). An engine that reads the GGUF must use `h mod 16`.
   The converter also stores `A_log` as `-exp(A_log)` (`ssm_a`) and `dt_bias` as `ssm_dt.bias`.
3. **Fused/merged tensors.** `in_proj_qkv|in_proj_z`, `in_proj_b|in_proj_a`, `down|inject` are single matrices in the file
   (`CV:220-226`); the expert `gate_up_proj` of HF is split into separate `gate`/`up` tensors in the file.
4. **Gammas.** HF multiplies `(1 + weight)` at run time; the file has `1 + weight` (all norms but `ssm_norm`).
5. **Where the 1/sqrt(128) of the GDN query goes.** HF scales `q` before the recurrence (`HF:419`); llama.cpp scales the
   output of the read (`OPS:11483`). Identical in exact arithmetic (the read is linear in `q`); only rounding differs.
6. **L2 norm form.** HF `x * rsqrt(sum(x^2)+eps)` (`HF:235-238`); llama.cpp `rms_norm(x, eps/128) / sqrt(128)`
   (`models.h:14-18`), algebraically the same.
7. **PLE EOS id.** HF uses `eos_token_id[0]` of the config (`HF:805`), the converter writes the LAST list element
   (`CV:165-169`). Our `config.json` has the scalar 248044 and the GGUF has 248044, so they agree; a list `[248046, 248044]`
   would make them differ.
8. **Sequence start in the n-gram hash.** HF prepends two EOS ids (or the cache's previous ids) (`HF:859-862`); llama.cpp reads
   cached tokens and treats "before position 0" and "no cell" as EOS (`Q:1471-1475`). Same for normal sequences.
9. **Indexer details.** HF scores in float32 from float32 keys; llama.cpp scores with F16-cached pooled keys and raw keys
   rounded to F16 before the mean (`indexer_k-3` differs from an F32 pooling by 3e-4 relative [V]). Top-k tie order is
   unspecified in both. HF pools with `mean` over the group then norm then RoPE of the first member (`HF:1339-1347`),
   same as llama.cpp.
10. **Attention precision.** HF eager attention in the model dtype (bf16) with float32 softmax; llama.cpp flash attention on
    F16 K/V with an F32 `q` and F32 accumulation.
11. **Router.** HF normalises in float32 and casts back; llama.cpp clamps the sum at 6.1035e-5 before the divide (no effect
    for 8 probabilities that sum to >= 8/256).
12. **RoPE angles.** HF `position * inv_freq` in float32 (`HF:1081`); ggml iterates `theta *= theta_scale` in float32
    (`OPS:6503`, `6375-6407`). For position `p` the argument of pair `i` carries a float32 rounding error of about
    `p * freq_i * 6e-8` radians in both; at `p` around 1e5 and `i = 1` (`freq = 0.56`) that is ~3e-3 rad and the two
    references disagree with each other by about that much, and both disagree with the exact angle. This is from
    arithmetic, not measured. An engine should compute the angle in double and reduce it; expect small differences to
    the oracle at long positions.
13. **PLE layer index.** HF `ple_layer_ids=[2]` is 1-based, the GGUF `ple.layers=[1]` 0-based.
14. **Vocabulary padding.** The n-gram table is padded to a multiple of 512 rows (HF `make_ngram_vocab_size_divisible_by=512`,
    config default 128); only rows below `150002747+10000339` are ever addressed.

---

## 12. Ambiguities and how they were resolved

| question | answer | settled by |
|---|---|---|
| Do the inject rows use the raw or the normalised residual? | Normalised `xn`, scaled by 1/4, then `2*sigmoid` | `Q:387-392`, `HF:1517`; [V] `hc_inject` reproduced to 2e-7 |
| Is the 1/4 applied before or after the matmul, and to which rows? | After, to down AND inject rows; the stream mean is another 1/4 | `Q:390`, `OPS:11714` (`scale` op param); [V] |
| What is added to the residual: normalised or raw stream? | Raw `R` | `HF:1563-1564`, `OPS:11844-11852`; [V] `hc_combine`/`l_last` to 1e-7 |
| Order of `beta`/`alpha` in `ssm_beta_alpha`? | beta rows 0..31, alpha rows 32..63 | `CV:220-226` (halves by `parts.index`), `Q:1245-1248`; [V] beta/gate reproduced from the dump |
| Where is `z` in `attn_qkv_gate`? | rows 8192..12287 | `Q:700-706`, `CV:220-226` |
| GDN V head to K head map | `h mod 16` | `CQ:562-587`, `OPS:11381-11382`; [V] on all 32 heads, 5 positions |
| Does the GDN read use the updated or the old state? | Updated (after the delta write) | `OPS:11464-11483`, `HF:438-442`; [V] |
| Where does 1/sqrt(128) go? | On the read output | `OPS:11375,11483`; [V] |
| RMS eps for the L2 norm | `1e-6` added to the SUM of squares | `models.h:14-18`; [V] |
| GDN gated-norm gate | sigmoid, gamma as-is, norm before gate | `Q:722-732`, `HF:103-119`; [V] |
| conv tap order | tap 0 = oldest of 4; state = last 3 pre-conv columns | `OPS:10084-10135` (`s[i0] * c[i0]`); [V] |
| Which dims rotate in attention / indexer? | first 64, NEOX pairing `(i, i+32)`, base 1e7, position `p` on all axes | `OPS:6572`, `HF:1253-1288`; [V] Qcur/Kcur to 1e-7 |
| Is the indexer RoPE the same as the attention RoPE? | Yes (same `build_rope`, 64 of 128 dims for the indexer) | `Q:954`, `HF:1331`, `HF:1345` |
| Pooled-key rotation position | position of the first member of the block | `MEM` `new_pool_pos` (`MEM:` `npos[0*n_new_g+i_new] = sq.cells[j].first`), `HF:1345` |
| Block visibility and tail | complete blocks `b < (r+1)//4`; tail = ranks `4*nv..r` | `MEM:` `fill_mask`/`n_tail`, `HF:1217-1236`; [V] at ranks 3,4,2050,2051 |
| Dense exactly when | `r + 1 <= 2051` | above; [V] on both sides of the boundary |
| Top-k budget in blocks | 512 = `indexer.top_k` 2048 / block 4 | `Q:963`, `HF:1223` |
| PLE: which bigram/trigram heads use which multipliers? | heads 0-7: `m0,m1`; heads 8-15: `m0,m1,m2` | `Q:1478-1489`, `HF:884-896`; [V] bit-exact rows |
| PLE: ctx[0] when the token is EOS | stays the token (it does not cut itself) | `Q:1466-1468`, `HF:826-848`; [V] by construction of the first token |
| PLE conv direction / dilation | taps at `t, t-3, t-6, t-9`, tap 3 = current | `Q:1602-1641`; [V] to 1e-7 |
| PLE conv input | the RMS-normalised gated value, not the raw one | `Q:1597-1600`; [V]; history stores that normalised input |
| MoE: shared expert scaled by routing weights? | No, by its own sigmoid scalar only | `Q:1384-1394`, `HF:739`; [V] |
| MoE `expert_weights_scale` | none | `Q` never loads it, `G:2581` |
| Final norm | the HC mixer (no RMS afterwards) | `Q:580-591`; [V] |
| MTP `hnorm` | one RMS over 8192, gamma `[8192]` | `Q:331`, `646-648` [S] |
| eh_proj column order | `[token \| hidden]` | `CV:195`, `Q:655` [S] |
| `ssm_norm` gamma +1? | No | `CQ:483` |
| Tie-break in expert/block top-k | unspecified (partial_sort / argsort) | `OPS:8916-8950`, `G:` argsort; do not depend on it |

### Verification evidence (what was actually run)

All against `llama-eval-callback` and `oracle_acts` dumps of the real file (CPU, no GPU), prompt ids
`9419 11 821 803 369`, every position fed one token at a time with full dumps, plus a 2052-token random prompt:

| check | result |
|---|---|
| n-gram hash, row decode (`ple_embd`, 5 positions) | bit-exact |
| embedding, HC read layer 0 (norm, gate, mixed, inject) | max relative error 2e-7 at 4 of 5 positions; position 2 showed 4.8e-5 on `hc_mixed` with the first emulation (cause found in review: it rounded the Q8_0 activation half-away-from-zero, the reference rounds half to even; with half-even and scale `1/d` all 40 HC reads of layers 0..3 match to <= 2.1e-7, see section 9) |
| HC write layer 0 (`hc_combine-0`, `l_last-0`) | 1.3e-7 |
| HC read and write with 4 DISTINCT streams (layer 2 ffn side, layer 3 attn side: `hc_mixed`, `hc_inject`, `hc_combine`) | 2e-7 |
| Gated DeltaNet layer 0: conv, silu, L2 norm, beta, gate, delta rule output and state, gated norm; state chained over 5 positions | <= 3e-7 |
| MoE layer 0: router, top-8 set, weights, SwiGLU (routed and shared), combine | <= 3e-7 |
| final mixer (`result_norm`) | 1.5e-7 at positions 1..4 and 3.4e-6 at position 0, with BF16 activation rounding; 3e-5..1.3e-4 without |
| PLE injection block 1: gate, gated value, conv, history, next input norm | 3.4e-7 |
| attention layer 3: q/k norm, RoPE, GQA attention, gate | norm/RoPE 1.2e-7; attention 1.1e-4 (F16) |
| indexer layer 3: pooled key, score of block 0 at ranks 3 and 4 | 6e-8 on the score |
| QSA selection at ranks 2050 and 2051 (2052 random tokens) | exact set equality incl. tail; dense at 2050, one block dropped at 2051 |
| chunked GDN form vs sequential | 3e-16 (float64, synthetic) |
| logits vs `output.weight` row dot `result_norm` | within Q8_K noise |

Not verified: the MTP graph (5), IQ/Q-quant matrix products (the dequantisers belong to `src/quant`), expert matrix
products, layers 1..39 other than the checks above (the code is generic per layer kind), image/embedding-fed positions,
contexts above 2052 tokens beyond the one selection check, any non-CPU backend, long-position RoPE accuracy.

---

## 13. Review log (adversarial review of this document, 2026-12-12)

Method: every formula of sections 4-5 was read against `qwen4exp.cpp`, `llama-graph.cpp` (`build_moe_ffn`, `build_inp_embd`,
`build_rope`), `delta-net-base.cpp`, `models.h`, the CPU ops (`ops.cpp`), `llama-memory-hybrid-idx.cpp`, `llama-kv-cache.cpp`,
`speculative.cpp` and both converters at b344b48 (the llama.cpp tree used as oracle). Five checks were also run (CPU only, no GPU job):
(a) `oracle_acts --prefix 4 --dump-prefix` against the single-token dumps, (b) a 9-token run with EOS inside, (c) a 2052-token
batched prefill with the indexer nodes dumped, (d) a numpy re-run of the HC read with different Q8_0 quantisers, (e) the node
list of `acts1` against section 8. Section 8 was checked against the real
`index.tsv` (all names found).

Corrections made (what was wrong or missing -> what settles it):

| # | where | wrong or missing | settled by |
|---|---|---|---|
| 1 | 6 (measured gap) | "layer 0 is bit-identical, first divergence in the layer-1 conv history, cause unknown". Layer 0 already differs at the 4th token of the batch (ffn-side `hc_gate-0` 6.3e-5, `ffn_moe_down-0` 5.2e-3); it is accumulation-order noise (1e-7) amplified by Q8 re-quantisation flips, not a semantic difference | run (a): batched node `t` vs single-token position `t`, layers 0-1 + PLE |
| 2 | 9 (Q8_0 quantiser) | "`q = round(x/d)`": the reference rounds HALF TO EVEN and multiplies by a reciprocal; the earlier numpy emulation used half-away, which produced the unexplained 4.8e-5 outlier at position 2 | `arch/x86/quants.c:343` (`_MM_ROUND_NEAREST`), `ggml-quants.c:630-635` (`nearest_int`); run (d): 0 of 40 HC reads off with half-even + `1/d`, 2 of 40 with half-away |
| 3 | 9 (Q8_K) | quantiser not described | `ggml-quants.c:2784-2819` (signed max, `iscale = -127/max`, `d = 1/iscale`) |
| 4 | 4.5 (PLE) | "BF16 weights multiply BF16-rounded activations" was attached to the whole module; the depthwise conv does NOT round its input. Update order `R + (gv + conv)` not stated. The gate's discontinuity at `a = 0` (`sgn(0) = 0`) not stated. EOS reset only verified for the sequence start | `ggml-cpu.cpp:497-499`, `ops.cpp:7862-7870`, `qwen4exp.cpp:1586-1587,1645`; run (b): 9 positions bit-exact, no-reset variant off by 1.0 / 1.25 |
| 5 | 4.7 (indexer) | "always attends to itself" is false when `(r+1) mod 4 == 0` and `nv > 512` (empty tail, newest block may be dropped). Pooled-key rotation was verified at block 0 only (position 0 = identity) | `llama-memory-hybrid-idx.cpp:977-990`; run (c): all 513 pooled keys reproduced with RoPE at the FIRST member's position (4b), last-member position misses by 0.28-0.57 |
| 6 | 5 (MTP) | first row of a sequence has no `h`: it is the zero vector; each MTP row's RoPE position is its own text position; neither was stated | `speculative.cpp:2066,2309`, `qwen4exp.cpp:643` |
| 7 | 10 (chat format) | tool messages end `\n<\|im_end\|>\n` (extra `\n`); `developer` renders as `system`; GGUF template differs from the jinja file in loss-mask handling only; tool block position; trimming | `Qwen4-35B-A3B.jinja` lines 188-215; GGUF template diffed |
| 8 | 0 | rms/silu precision statements: `mean` is rounded to float before `+e`; all norms share eps 1e-6; the CPU silu uses SIMD `ggml_v_expf` for whole rows | `ops.cpp:4262-4270`, `vec.cpp:472-485` |
| 9 | 3, 8 | memory layout of the conv histories (channel-major, tap fastest) stated; state/cache tensor names added to section 8 | `ops.cpp:10120-10129` (`s[i0 + i1*ncs]`), run (e) |

Checked against the source and found CORRECT (no change): HC read/write incl. the 1/4 placement and `2*sigmoid` (`qwen4exp.cpp:376-460`,
`ops.cpp:11701-11860`); GDN step order, head mapping `h mod 16`, scale on the output, L2 eps inside the root (`ops.cpp:11296-11500`,
`models.h:14-18`, `qwen4exp.cpp:1215-1345`); conv tap order and the state written back (`ops.cpp:10084-10135`,
`llama-graph.cpp:4345-4375`); gated norm with sigmoid and as-is gamma; MoE softmax + renormalisation + clamp 6.1e-5, no scale/bias/clamp
(`llama-graph.cpp:2418-2850`, `llama-hparams.h:138-140`, `llama-model.cpp:1712`), shared-expert scalar gate; n-gram hash integer
widths (uint64 multipliers, uint32 vocab and offsets, int32 result), signedness, modulo, offsets and the `LLAMA_TOKEN_NULL`/EOS rule
(`qwen4exp.cpp:1456-1490`; multipliers, 16 sizes (primes after 9,999,999) and offsets re-derived from the real GGUF, max product 5.9e18
< 2^63); PLE conv dilation and history; final mixer (no inject rows, il = -1 unfused, same values); MTP concat order, `hnorm` over 8192,
`enorm`, shared head; folded gammas (`qwen.py:483`, `qwen4exp.py:206-210`: everything ending `norm.weight` except `linear_attn.norm`,
plus `ple.norm_*` and `indexer.*_layernorm`) - and the engine never needs them because llama.cpp uses every file gamma as-is;
tensor inventory counts and types against `qwen4-tensors.tsv`; `compress_ratios[40] = 4` (the MTP block IS a QSA layer); indexer
score = `sum_h max(0, q_h . k) / sqrt(128)` + mask (`ops.cpp:12909-12989`); block visibility and tail (`MEM:938-990`).

Remaining doubts that only a numeric comparison against the oracle can settle:
1. The whole MTP graph (section 5): `eh_proj` column order, `hnorm` over 8192, zero first `h`, MTP QSA/indexer cache, chained-draft `h`.
   Needs an oracle that runs the draft context (`llama_process` on a draft context with `h` rows), nothing in `tools/oracle` does it.
2. Q8_0 scale form `127/amax` (source) versus `1/d` (the numpy emulation matched better): needs the bits of `lo = silu(z/4)` or a
   host call of `quantize_row_q8_0`.
3. Size of the SIMD-silu versus libm difference (ulp-level, not measured) and whether it ever flips a Q8 quantisation step.
4. How often the PLE gate sees `|a| < 1e-5` on real text (latent discontinuity, 4.5); a statistics run over a few thousand tokens.
5. Selection for contexts above 2052 tokens beyond the single boundary check (several ubatches, `n_pool` padding), ties, and the
   self-attention exception of 4.7; rollback (`seq_rm`) recomputation of pooled keys.
6. RoPE angle accuracy at positions above ~1e4 (section 11.12 is arithmetic only).
7. Layers 4..39 are checked by source only (the dumps cover layers 0-3); layer kinds repeat, but per-layer quant types differ.
