# src/engine/dflash2_*: the DFlash2 block drafter on the card

The computation is defined by the CPU reference `src/draft/dflash2_*.cpp` (README-dflash2.md there); this is its GPU form. How it fits the engine: docs/ARCHITECTURE.md.

```
src/engine/dflash2_gpu.{hpp,cpp}     DrafterGpu: drafter file (Q8_0, or Q4_K / Q5_K matrices with Q8_0 selector tables) -> device memory, K / V ring, head shortlist + recent-token ring, control and output blocks
src/engine/dflash2_plan.{hpp,cpp}    DrafterPlans: inject(m rows, pass) and forecast() as StepPlans, recorded once into command buffers (PlanExecutor)
src/engine/dflash2_gpu_main.cpp      rue-dflash2-gpu: parity | accept | cost       (CTest gpu_dflash2_parity / _accept / _cost, label gpu;model)
src/kernels/glsl/dfl_*.comp          rowop, cproj, swiglu, kvwrite, tappack, attn, attn_mm, attn_merge, head, topk1, topk2, selscore, walk  (+ include/dfl_common.glsl)
src/kernels/defs/dfl_kernels.cpp     their harness registrations with CPU references (rue-kbench parity|bench dfl_*)
```
Reused kernels: `mv_k` (Q8_0 / Q4_K / Q5_K x act32, COLS 8, up to 8 matrices per dispatch; the configuration of every product is a table in dflash2_plan.cpp, `mv_cfg`, from `rue-kbench bench mv_k --sweep`), `mv_f` (BF16 selector_hidden), `act32.glsl`. Not edited: decode_plan.cpp (its `pd`, `PcK`, `PcF`, `PcMat`
and the mv_k parameters are copied into dflash2_plan.cpp), the trunk loader and state files.

## Interface for the round loop

```cpp
vk::Context ctx; vk::PipelineCache pipes(ctx); pipes.add_shaders(kernels::kernel_shaders());
gguf::File df = gguf::File::open(drafter_q8_0), tf = gguf::File::open(target_weights_shard);
DrafterOptions o;  o.tap_rows = TAP_RING_ROWS;                       // shortlist 32,768 rows, recent ring 4,096, selector tables in VRAM (defaults)
DrafterGpu D(ctx, df, tf, o);                                        // 584 MiB device memory
DrafterPlanOptions po;  po.taps = tap_ring_device_address;  po.tap_rows = TAP_RING_ROWS;
DrafterPlans P(ctx, pipes, D, po);                                   // builds the plans lazily
// one round (host writes first, then ONE submit, then read):
for each committed token t of the last round:  D.note_token(t);                          // recent-token ring (not on the shortlist: copy its head row)
D.ctl()->inj_pos0[p] = first position of pass p;  D.ctl()->inj_tap_row0[p] = first tap row of pass p;   // p = 0..3, up to 8 rows per pass
D.set_anchor(anchor_token, pos);                                                           // pos = position of the anchor = number of committed positions
recs = P.inject_recorders(8, 0) + P.inject_recorders(m_last, 1) ... + P.forecast_recorders();   // same StepSubmitter submit (one vkQueueSubmit2)
D.out()->token[1..7], conf[1..7], cand[r][16], logit[r][16], choice[r];                    // after the fence
```
* **taps**: device buffer of tap A rows `[tap_rows][5][2048]` f32 = the `x` of `hc_up` in blocks 20, 24, 28, 32, 36 (what the drafter was trained on); row index of position p = p mod `tap_rows`
  (the control block carries the first row of every pass). Rows are read at inject time; only committed rows are injected, in order.
* **inject(m, pass)**: m = 1..8 rows, 5 stages (tappack, fc, norm, K/V products, norm + RoPE + f16 + ring write); a window of up to 32 rows = 4 passes, each its own recorded buffer.
* **forecast()**: 71 stages; reads ring cells of positions < `ctl.pos` only (the ring is not modified); needs the anchor embedding (`set_anchor` copies the 4 KB row from token_embd.weight).
* **state**: `kring`/`vring` = f16 `[5 layers][2048 slots = position mod 2048][2 kv heads][128]` (10 MiB). A new sequence needs `D.reset()` and `D.clear_recent()` only (positions >= pos are never read).
* **limits**: positions < 131,072 (the RoPE angle reduction of `dfl_common.glsl`), window 2,048 (query at p sees keys p - 2047 .. p, causal inside the block), 7 proposals + the anchor row.
* **head**: logits only for the rows of the shortlist (ids ascending, filled from the campaign prompts' ids, then id order, plus the 320 special ids) and the recent-token ring; a draft token outside both is
  never proposed (acceptance effect: README-dflash2.md). `DrafterOptions::shortlist = 0` = every row (exact, +0.8 ms per round).

## The drafter file

`--drafter FILE` (or `RUE_DRAFTER`) names the file. The stock file is Q8_0 (every matrix Q8_0, selector tables BF16). A smaller file has ONE type for all matrices, Q5_K or Q4_K, and the two selector tables in Q8_0
(`selector_hidden` stays BF16, norms and conv bases F32); the loader takes the type of `fc.weight` and checks that every other matrix has it. `tools/drafter-requantize.sh` makes such a file from the BF16 GGUF
with llama.cpp's `llama-quantize` (a few seconds). The Q8_0 selector tables are read by `dfl_selscore` (spec QT = 1: a lane dequantises half of a 34-byte block); the K-quant matrices go through the same
`mv_k` / `pf_mm` kernels as Q8_0 (spec TYPE; the batched inject adds 1000 x type to the `pf_mm` configuration).

## Stages of the forecast (per layer, `rue-dflash2-gpu cost` prints the stage-group times)

`cproj` (one stage: the 512-row conv projection of the normed rows with mv_k's arithmetic, and for the side-0 rows the dynamic convolution + act32, `dfl_cproj`; `RUE_D2_CPROJ=0` runs `convproj` + `conv` as two stages),
`qkv`, `attn` (`dfl_attn_mm`: queries and softmax weights in f16 on the matrix cores, f32 accumulation; `RUE_D2_ATTN=f32` selects the f32 kernel `dfl_attn`), `merge`, `wo`, `convres`, `ffn cproj`, `gateup`, `swiglu`, `down`, `resid`.
The row kernel `dfl_rowop` runs the 2,048 values of a row on `RUE_D2_ROWWG` threads (1,024 by default; 256 and 512 are the other forms): a stage of eight rows is latency bound and takes less with more threads and fewer values each (convres 5.4 us with 256, 3.4 with 1,024).

## In the round loop

`dflash2_drafter.{hpp,cpp}`: `Dflash2Drafter` puts `DrafterGpu` / `DrafterPlans` behind the `Drafter` interface of `round.hpp`.

* `commit(p0, tokens, f)`: `f.taps` is the tap ring of the sequence state (`[33][5][2048]` f32, slot r = row r of the last verify or plain step); the plans are recorded for that address and a ring modulus of 33 (`ctl.tap_ring_rows`),
  the control block gets `inj_pos0[0] = p0 + r`, `inj_tap_row0[0] = r`, one submit and fence per pass of up to 8 rows. The ring slots are overwritten by the next verify, so the inject cannot be deferred.
  Tokens are noted for the head's recent-token ring (the GPU is idle at that moment). Prompt rows come through the same call in chunks of 32 (`GpuSession::set_prompt`), the plain loop's rows in chunks of 8.
* `propose(anchor, pos, k)`: `note_token(anchor)`, `set_anchor`, the forecast plan; returns `min(k, 7)` proposals with the card's confidences (max softmax of the selector walk). Greedy only.
* `truncate(pos)`: the ring is positional, positions at or beyond `ctl.pos` are never read; a cut back by more than 2,048 rows leaves cells of the cut-off tail in the window until they are committed again (proposals only).
* What a **batched prompt path** has to provide: tap rows for the positions that stay inside the drafter's window, i.e. the last 2,048 positions of the prompt (rows before that are overwritten in the ring anyway: skip their taps, but `note_token` every prompt token),
  in a buffer the plans know (`DrafterPlanOptions::taps` is baked into the recorded buffers: a second `DrafterPlans` for a chunk buffer, `ctl.tap_ring_rows` = its row count, chunks of up to 8 rows per pass, 32 per submit), `commit(p0, tokens, f)` per chunk, in order.
  A chunk of 256 rows is 10 MB of taps and about 1.3 ms of inject.
* **As built:** the batched prompt read (`GpuPrefill`, `PrefillOptions::taps`, switched on by `GpuCoreOptions::prefill_taps` when the engine drafts with dflash2 / auto / all) keeps the five tap arrays (`[T][2048]` f32 each; +140 MiB at 4,096-token chunks).
  In the chunk hook of `Session::set_prompt` the rows are committed in batches of 32: `TapGather` (`prefill_taps.*`) copies the batch's rows from the five arrays into slots 0 .. n - 1 of the tap ring (five `win_copy` dispatches, one submit), then `commit(p0, tokens, f)` injects them.
  Rows older than the last 2,048 prompt positions are committed with `RowFeatures::taps_skipped` (tokens noted, nothing injected). Measured against the decode-step read (acceptance of the same drafter, 300 greedy tokens): 1,125-token prompt 227 / 250 (batched) vs 230 / 245 (steps) drafts accepted; 5,338-token prompt 205 / 235 vs 203 / 230.
* **Batched inject:** when a chunk has at least 256 rows inside the window, the chunk hook commits them with `RowFeatures::taps_prefill` (`taps_row0` = the first row inside the chunk) and the drafter reads the five prefill tap
  arrays IN PLACE (no TapGather copy) through ONE plan of 256 rows (`DrafterPlans::inject_batch`): `dfl_tappack_pf` (act32 of the five taps, 10,240 per row), the fc product and the ten K / V products (`wk`, `wv` of the 5 layers) on the matrix cores
  (`pf_mm` Q8_0, cfg 310: 64 x 64 tiles), `dfl_rowop` (norm + act32), `dfl_kvwrite` (K norm, RoPE, f16 ring cells). The last batch of a call is shifted back to end at the last row (rows injected twice get the same cells again); a window shorter
  than 256 rows in a chunk still goes through TapGather and the 8-row passes. Ring cells against the 8-row path: relative error (rms of the cell) mean 1e-5, max 1e-3 (f16 rounding flips). Cost of the 2,048-row window of a read: 4.1 ms of commit wall
  (card 3.8) against 13.7 ms (card 12.1, 257 passes) before; measured with `rue-mtpcatch --mode d2cells`. `RUE_D2_BATCH=off` keeps the old path, `RUE_D2_BATCH_ROWS` / `RUE_D2_FCCFG` / `RUE_D2_KVCFG` are measuring knobs, `RUE_D2_PROFILE=1` prints the stage times.
* Choice per regime, the cut and the cost: `src/engine/round_loop.hpp` (`RoundOptions::model_rule`), docs/ARCHITECTURE.md.
