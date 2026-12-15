# spike-bw: memory-bandwidth roofline and mat-vec kernels on the RX 7900 XT through RADV 26.3.1

Date: 2026-12-12. Card: AMD Radeon RX 7900 XT (Navi 31, PCI id 0x744c), host Mesa RADV 26.3.1 (inside the build container), Vulkan 1.4.363 reported.
Everything below was measured by the program in this directory, except the per-token byte counts, which come from the model file's tensor table (section 8).


## 0. Short answer

* Streaming-read ceiling through Vulkan/RADV: **791 GB/s = 98.9 % of the 800 GB/s peak** (2.5 GiB read once, xor-reduce, wave32, 64-bit loads, workgroup 1024, 16 KiB tile per workgroup). Practically every sane configuration lands at 780-791 GB/s (584 configurations tested, all verified). The CPU wall clock agrees with the GPU timestamps (3395.0 us vs 3394.1 us for a 2.5 GiB pass).
* Plain single-column mat-vec kernels with int8 dot products (v_dot4) reach, on cold weights (matrix pool 2 GiB, far above the 80 MB infinity cache), Q8_0-style 34-byte blocks:

| shape (rows x K) | weights/call | us/call | GB/s | % of 800 | % of 791 roofline |
|---|---|---|---|---|---|
| 248320 x 2048 (head) | 540 MB | 696.6 (best layout) | 776 | 97.0 | 98.1 |
| 12288 x 2048 | 26.7 MB | 34.4 | 778 | 97.2 | 98.3 |
| 4096 x 2048 | 8.9 MB | 12.2 | 732 | 91.5 | 92.5 |
| 260 x 8192 (HC down+inject) | 2.26 MB | 3.85 | 588 | 73.5 | 74.3 |
| 8192 x 256 (HC up) | 2.23 MB | 3.76 | 592 | 74.0 | 74.9 |
| 512 x 2048 (expert) | 1.11 MB | 2.44 | 456 | 57.0 | 57.7 |
| 2048 x 512 (expert) | 1.11 MB | 2.43 | 458 | 57.3 | 58.0 |

  Large matrices (>= 9 MB) are at 91-97 % of 800 GB/s, nothing to win there. Below ~3 MB the cost is a fixed ~1 us per dependent dispatch (barrier + drain + ramp), not bandwidth. 8 expert matrices of 1.1 MB in ONE dispatch run at 756 GB/s (11.8 us for 8, 1.47 us each) against 2.4 us each when launched one after another with barriers.
* Consequence for a 2.34-2.4 GB token (from the tensor table of the model file: HC 359 MB, GDN 686, routed experts 410, shared 134, router 84, QSA 216, indexer 26, head 417, hc head 8): weight streaming at the measured per-shape efficiencies is about **3.4 ms** (about 700 GB/s average, 87 % of 800); at the pure roofline 791 GB/s it would be 3.0 ms. The incumbent's 9.5 ms is about 2.8x above this plain-kernel estimate. See section 8 for the arithmetic and what it leaves out (IQ-format decode ALU, non-matrix kernels, dependent-step count).
* 4-bit packed words (16 values per 64-bit word, per-32 fp16 scale, unpacked in registers, mixed unsigned x signed packed dot): **unpacking costs nothing measurable**: 741 GB/s (92.7 %) on 12288 x 2048 against 742 GB/s for the same bytes read without unpacking.
* Cooperative-matrix int8 16x16x16 for an 8-column window on 12288 x 2048 (int8, no block scales): 46 us (unrolled x8) against 93-102 us for 8 single-column dp4a dispatches (both cold; the single-column passes 2-8 partly hit the infinity cache). The naive version without unrolling was slower (152 us). Section 7.

## 1. What was built and how it was measured

`bw` = one C17 program (`src/bw.c`, ~900 lines) + GLSL compute shaders built with glslc `--target-env=vulkan1.3`, plain Makefile, built inside the build container.

* Device chosen by PCI device id 0x744c (vendor 0x1002); the log shows the iGPU (0x13c0) and llvmpipe being skipped. Queue = the universal (graphics+compute) family.
* Buffers: device-local, <= 2 GiB each. Weights are `hash32(index)` words written by a GPU fill kernel (shaders/fill_*.comp); the C side has the same hash, so the CPU reference needs no read-back of weights. fp16 scale patterns are always normal finite numbers (0.125..2).
* Verification: every candidate kernel (all 10 581 mat-vec candidates in the sweeps, 584 stream configurations, coop and single-column int8) is run once on the real shape and compared with the CPU reference (double precision) on 96 rows (first 32, last 32, 32 random); the 8-expert modes compare all 8 experts picked through the index buffer. Tolerance 2e-5 of the sum of absolute terms; observed maximum 6e-8 (the q4n control is a deliberately wrong "no unpack" kernel and is not checked). Stream: xor of the first 64 MiB must match. Coop: exact integer compare (0 of 384 wrong). No candidate failed.
* Timing: GPU timestamps (`vkCmdWriteTimestamp2`, period 10 ns) around one command buffer that repeats the kernel 50-200 times (up to 20 000 in the chain scan), barrier between repeats (decode-like dependent steps) unless stated, one warm-up submission, then median of 7 runs (min..max shown). Every timed chain also records the CPU wall clock; for chains >= 3 ms they agree within 0.1-3 %.
* Cold vs hot: each repeat uses a different matrix out of a pool (2 GiB: 3 copies of the 540 MB head, ~1800 copies of a 1.1 MB expert matrix, index buffer picks them); the pool is 20x the 80 MB infinity cache, so repeats read from VRAM ("cold", the decode case, where 2.4 GB of weights pass through per token). "hot" = the same matrices again and again (served from cache).
* Mat-vec kernels (shaders/mv_q8.comp, mv_f16.comp, mv_q4.comp): lanes-per-row (LPR), rows per lane group (RPT, compile-time 1/2/4), workgroup size (spec const 32..1024), required subgroup size 32 or 64 (VK_EXT_subgroup_size_control `requiredSubgroupSize`, probed: default compute subgroup = 64, required 32 gives gl_SubgroupSize 32), reduction = xor-shuffle butterfly within the lane group / shared-memory tree / `subgroupAdd` when the lane group is the whole wave. (`subgroupClusteredAdd` with a specialisation-constant cluster size is rejected by glslang, hence the butterfly.) Sweep: 123-351 valid combinations per shape and layout; every combination verified, coarse timing, best 5 re-measured with 50-200 repeats and 7 runs.
* Q8 layouts: l0 = GGUF 34-byte blocks (fp16 scale + 32 int8), read with 16-bit loads; l1 = GGUF 34-byte blocks read as 17 dwords per block PAIR (blocks 2p, 2p+1: 68 bytes are dword aligned; block 0 quants need a funnel shift); l2 = "repacked": 32-byte quant blocks read with two 128-bit loads and a separate fp16 scale array. Activations: int8 + float scale per 32 values; dot via `dotPacked4x8AccSatEXT`.
* Instruction the driver emits (RADV_DEBUG=shaders, `results/disasm.log`): the dot product is ACO's `v_dot4_i32_iu8` with both operands marked signed (printed `v_dot4_i32_i8 ... clamp` in the final listing); weights are fetched with `buffer_load_b128` (the dword loads of layout 1 are merged into dwordx4 by the load vectoriser, 17 dwords = 4 x b128 + 1 b32), the funnel shift is `v_alignbit_b32`. Coop kernels use `v_wmma_i32_16x16x16_iu8` (13 in the disassembly) and 38 `buffer_load_b128`.

## 2. Clock state during the runs (item 5)

All jobs sampled once per second (`results/*.card`): `pp_dpm_mclk`/`pp_dpm_sclk` active line, `gpu_busy_percent`, `mem_info_vram_used`, `power1_average`, `temp2_input`; `power_dpm_force_performance_level` = **auto** (read once per job, 3 s in).

* 405 one-second samples with gpu_busy >= 50 % over all GPU jobs of this report: **memory clock 1249 MHz in 390 (96.3 %)**, 772 MHz in 8, 456 MHz in 5, 96 MHz in 2. The non-top samples fall in the first/last seconds of a job and in CPU-bound phases between measurements (pipeline creation, verification, read-back); the sampler is 1 Hz so sub-second behaviour is not visible.
* Shader clock while busy: 2.3-2.98 GHz (median 2.80 GHz). This is above the 2175 MHz top state that `pp_dpm_sclk` lists; the card boosts well past it on this load. Power 98-292 W (median 252 W, cap 253 W), hot spot (temp2) **max 73 C** (lower than the 100-109 C seen on long runs: these jobs are short, the longest continuous load was ~70 s). No GPU reset or hang seen; no job needed the 112 C abort.
* Warning that matters for tiny kernels: a short chain that starts after the GPU has been idle is slower than the same chain after the GPU has been busy. `chain.log` (CHAINLEN lines) for 512 x 2048 q8, same kernel and geometry: 20 reps 2.57 us, 50 reps 2.56, **200 reps 3.23, 1000 reps 3.22**, 5000 reps 2.42, 20 000 reps 2.41 us (CPU wall 2.43). My reading (not isolated by a separate experiment): the 20/50-rep values reuse the same 20-50 matrices (22-55 MB) in every run and are partly cache hits, the 200/1000-rep values were measured while the GPU was still coming out of idle (mclk ramp), and the 5000/20 000-rep chains (20 000 reps cycle through the whole 2 GiB pool, so truly cold) and the sweeps measure the GPU in continuous load. All tables below use the continuous-load value (BEST re-measurements, 2.44 us for 512 x 2048); a decode loop keeps the GPU busy, so this is the relevant number, but a lone call after idle can be 30-100 % slower (section 6, isolated rows).

## 3. Item 1: streaming-read roofline (`bw stream`)

2.5 GiB buffer (device-local), each repeat reads it once and xor-reduces, barrier between repeats. Swept: 5 workgroup sizes (64..1024), load width 32/64/128 bit, loads in flight per thread (1/2/4/8), tile per workgroup (16/64/256 KiB), lane-interleaved vs thread-contiguous pattern, wave32 (required 32) vs wave64 (required 64). 584 verified configurations, coarse timing, best 8 re-measured (50 repeats, 7 runs). Raw: `stream.log`, `stream2.log`, `stream3.log` (three independent runs, same result).

* **Best: 790.9-791.1 GB/s** (3394 us per 2.5 GiB), e.g. 64-bit loads, workgroup 1024, 1 load in flight, 16 KiB tile, wave32. Without barriers between repeats: 791.3-791.5 GB/s. CPU wall clock of the same chain: 3395.0 us (GPU 3394.1 us).
* Best per load width and wave size (re-measured, median [min..max]):

| load width | wave32 | wave64 |
|---|---|---|
| 32-bit | 791.0 [790.9..791.1] | 787.9 [787.5..788.2] |
| 64-bit | 791.1 [790.9..791.1] | 787.9 [787.6..788.1] |
| 128-bit | 789.1 [788.7..789.3] | 787.8 [787.4..788.0] |

* Sensitivity over the 584 coarse runs (3 repeats x 3 runs, so +-1 %): best / median / worst GB/s by workgroup size: 64: 780/775/686, 128: 782/774/698, 256: 784/770/697, 512: 788/772/732, 1024: 791/776/733; by loads in flight: 1: 791/776/708, 2: 791/775/706, 4: 788/773/686, 8: 787/771/692. The worst (686-697 GB/s) are small workgroups with many loads in flight and big tiles (too little parallelism per CU). Wave32 is 0.4 % better than wave64; load width, access pattern and tile size are within 1 %. **The ceiling is flat: any configuration with enough bytes in flight gets 98 %.**
* Read size scan with the best configuration (`SIZE` lines, `stream3.log`): GB/s for one dispatch reading N bytes, with a barrier before the next dispatch ("cold" = every repeat reads another part of the 2.5 GiB; "hot" = same part; no-barrier = cold, repeats may overlap):

| bytes per dispatch | cold, barrier: us (GB/s) | hot, barrier: us (GB/s) | cold, no barrier: us (GB/s) |
|---|---|---|---|
| 16 KiB | 1.02 (16) | 1.01 (16) | 0.02 (890) |
| 256 KiB | 1.01 (261) | 1.00 (263) | 0.11 (2418) |
| 512 KiB | 1.16 (453) | 1.15 (457) | 0.21 (2478) |
| 1 MiB | 2.51 (418) | 1.47 (714) | 1.33 (786) |
| 2 MiB | 4.12 (509) | 2.22 (945) | 2.66 (789) |
| 4 MiB | 7.44 (563) | 3.66 (1145) | 5.31 (790) |
| 16 MiB | 23.70 (708) | 8.20 (2045) | 21.20 (791) |
| 64 MiB | 87.22 (769) | 27.18 (2469) | 84.80 (791) |
| 256 MiB | 341.6 (786) | 341.6 (786) | 339.2 (791) |
| 2 GiB | 2716 (791) | 2716 (791) | 2714 (791) |

  Caveat for the small sizes: each run re-reads the same <= 100 regions (<= 100 x size), so for sizes up to ~1 MiB the "cold" columns can be partly served from the 80 MB infinity cache (the 2.4 TB/s no-barrier values for 256-512 KiB are cache-assisted); from 4 MiB on the 100 regions exceed the cache. The mat-vec numbers do not have this problem (their 20 000-repeat chain cycles through 2 GiB and gives the same 2.41 us).

  Reading it: a dispatch followed by a barrier costs about **1.0 us regardless of size** (16 KiB takes as long as 256 KiB); dispatches without a barrier cost ~0.02 us to issue and overlap. The hot column shows the infinity cache: ~2.4-2.5 TB/s for 16-64 MiB working sets, 780 GB/s once the set exceeds ~96 MB.

## 4. Item 2: single-column mat-vec, Q8_0-style int8 x int8 (`bw mv q8`)

Layout 1 (GGUF 34-byte blocks, dword-pair loads) is the main result; GB/s = weight bytes (rows x K/32 x 34) / time; cold pool; barrier between repeats; median [min..max] of 7 runs of 200 repeats.

| shape (rows x K) | MB | best geometry (workgroup, lanes/row, rows/lane-group, wave, reduce) | us/call | GB/s | % of 800 | % of 791 |
|---|---|---|---|---|---|---|
| 260 x 8192 | 2.26 | 128, 32, 1, wave32, xor-shuffle | 3.85 [3.85..3.86] | 588 | 73.5 | 74.3 |
| 8192 x 256 | 2.23 | 128, 4, 2, wave32, xor-shuffle | 3.76 [3.76..3.77] | 592 | 74.0 | 74.9 |
| 12288 x 2048 | 26.74 | 128, 32, 1, wave32, xor-shuffle | 34.39 [34.38..34.41] | 778 | 97.2 | 98.3 |
| 4096 x 2048 | 8.91 | 32, 32, 1, wave32, xor-shuffle | 12.18 [12.17..12.19] | 732 | 91.5 | 92.5 |
| 512 x 2048 | 1.11 | 256, 16, 1, wave32, xor-shuffle | 2.44 [2.44..2.44] | 456 | 57.0 | 57.7 |
| 2048 x 512 | 1.11 | 512, 8, 1, wave32, xor-shuffle | 2.43 [2.43..2.44] | 458 | 57.3 | 58.0 |
| 248320 x 2048 | 540.34 | 32, 32, 1, wave32, subgroupAdd | 701.5 [701.4..701.9] | 770 | 96.3 | 97.4 |

Layout comparison (best geometry each, us/call): l0 (16-bit loads) / l1 (dword pairs) / l2 (repacked, 128-bit loads):
260x8192 3.89 / 3.85 / 3.84; 8192x256 3.76 / 3.76 / 3.72; 12288x2048 34.51 / 34.39 / 34.21; 4096x2048 12.19 / 12.18 / 12.12; 512x2048 2.44 / 2.44 / 2.44; 2048x512 2.44 / 2.43 / 2.40; 248320x2048 696.6 / 701.5 / 697.2.
**The unaligned GGUF 34-byte block does not cost bandwidth** (all three within 1.5 %; best head result 776 GB/s on l0, 775 on l2). The repacked layout is at most 0.6 % faster. Full tables per layout: `an3.py` output (section 11).

What the sweep says about geometry (q8 l1; `an2.py`; best us at each setting over the other parameters):
* Lanes per row is the one parameter that matters, and only for small matrices: 512x2048: LPR 1: 8.2 us, 2: 6.1, 4: 3.6, 8: 2.5, **16: 2.2**, 32: 2.2 (coarse numbers); 260x8192: 29.7 / 22.6 / 11.7 / 6.4 / 4.2 / **3.9 (32)** / 3.9 (64) / 4.2 (128). For 12288x2048 and larger the range is 38.0 (LPR 1) .. 34.2 (LPR 32). The wave-size-aligned choice (32 lanes = one wave32 per row group, or 16 for K = 2048 shapes with few rows) wins everywhere.
* Workgroup size: irrelevant (all of 32..1024 within 1-3 % at the best LPR).
* Wave32 vs wave64: wave32 0.5-1.8 % better on large shapes (12288x2048 34.18 vs 34.35 us coarse; head 702 vs 715), equal elsewhere.
* Reduction: xor-shuffle butterfly = subgroupAdd (when applicable) within 0.1 %; shared-memory tree 0.8-7 % slower (512x2048: 2.40 vs 2.24 us), except for the head where the shared tree won by 0.7 % in one layout.
* Rows per lane group (activation reuse in registers): RPT 1 is best or within 0.5 %; RPT 4 is 1-9 % worse (register pressure), only 8192x256 (K=256) likes RPT 2 at 4 lanes/row.
* Spread of all valid candidates for 512x2048: best 2.24, median 3.78, worst 35.8 us (coarse); for 12288x2048: 34.2 / 35.7 / 121 us. A poor geometry costs 1.7x (small) to 1.04x (large) at the median.

fp16 weights with a plain float dot (`bw mv f16`; 128-bit loads, unpackHalf2x16 + fma, fp32 activations; same method):

| shape | MB | best geometry | us/call | GB/s | % of 800 |
|---|---|---|---|---|---|
| 260 x 8192 | 4.26 | 64, 64, 1, wave64 | 6.47 | 659 | 82.3 |
| 8192 x 256 | 4.19 | 32, 32, 1, wave32 | 6.25 | 671 | 83.8 |
| 12288 x 2048 | 50.3 | 256, 256, 1, wave32, shared | 65.44 | 769 | 96.2 |
| 4096 x 2048 | 16.8 | 64, 64, 2, wave64 | 21.88 | 767 | 95.9 |
| 512 x 2048 | 2.10 | 256, 64, 1, wave64 | 3.73 | 562 | 70.2 |
| 2048 x 512 | 2.10 | 64, 64, 1, wave64 | 3.63 | 577 | 72.1 |
| 248320 x 2048 | 1017 | 256, 256, 1, wave32, shared | 1295.6 | 785 | 98.1 |

fp16 reaches the same fractions per byte; bigger matrices (2x the bytes of Q8) are slightly closer to the roofline because the fixed ~1 us overhead is smaller relative to the transfer. The ALU work of a plain float dot (8 fma per 16 bytes) does not limit anything. In time per call Q8 is 1.8-1.9x faster than fp16 on the large shapes (about half the bytes) and 1.5-1.7x on the small ones (fixed cost).

## 5. Item 3: 4-bit packed words (`bw mv q4`, `q4n`)

Format: per 32 values 16 bytes of nibbles (two 64-bit words, each word = 16 values: low nibbles of its 8 bytes = values 0-7, high nibbles = values 8-15) plus a fp16 scale in a separate array (18 bytes per block, 4.5 bits/value); activations int8 + scale + per-block sum. Inner loop per 128-bit block: 4 x `& 0x0F0F0F0F`, 4 x `(w >> 4) & 0x0F0F0F0F`, 8 mixed unsigned x signed `dotPacked4x8AccSatEXT`, offset 8 removed with the per-block activation sum. Control `q4n`: same bytes, same loads, same number of dot instructions, but no shifts/masks (wrong numbers, timing only).

| shape | MB | q4: best geometry | q4 us/call | q4 GB/s | % of 800 | q4n (no unpack) us / GB/s |
|---|---|---|---|---|---|---|
| 12288 x 2048 | 14.16 | 64, 64, 1, wave64 | 19.10 | 741 | 92.7 | 19.06 / 742.5 |
| 512 x 2048 | 0.59 | 256, 64, 1, wave64 | 1.74 | 338 | 42.3 | 1.72 / 342.7 |
| 4096 x 2048 (extra) | 4.72 | 256, 64, 1, wave64 | 7.02 | 672 | 84.0 | - |
| 2048 x 512 (extra) | 0.59 | 128, 16, 1, wave64 | 1.73 | 340 | 42.5 | - |
| 248320 x 2048 (extra) | 286.1 | 64, 64, 1, wave64, subgroupAdd | 374.35 | 764 | 95.5 | - |

**The unpacking ALU cost is invisible**: 741 vs 742 GB/s, 1.74 vs 1.72 us. In time per matrix the 4.5-bit format on 12288 x 2048 takes 19.1 us against 34.4 us for Q8_0 (0.55x = bytes ratio 0.53x). Caveat: only this simple nibble format was measured; the IQ3_S/IQ4_XS/IQ2_* formats of the model need codebook lookups and sign tables and are NOT covered (more ALU/LDS per byte, unmeasured here). The small 0.59 MB shapes sit at the ~1.7 us fixed cost (42 % of 800).

## 6. Item 4: small-matrix behaviour (`bw small`)

q8 layout 1, best geometries from the sweep (512x2048: wg256/32 lanes/wave32; 2048x512: wg512/8 lanes/wave32); f16: wg256/64 lanes/wave64 and wg64/64 lanes/wave64. The "8 matrices" are 8 different matrices picked through the index buffer (top-8 style) out of a 1 GiB pool (~920 matrices of 1.1 MB). All 8-expert modes were verified against the CPU reference for all 8 outputs. Values: us per group of work, "cold" (hot, same matrices, cache resident); `/matrix` = cold us divided by the number of matrices.

| scenario | q8 512x2048 | q8 2048x512 | f16 512x2048 | f16 2048x512 |
|---|---|---|---|---|
| 1 matrix, 1 call alone (timestamps around one dispatch, median of 300 submissions) | 2.32 (1.20) | 2.28 (1.16) | 3.60 (1.68) | 3.52 (1.52) |
| 1 matrix, chain of 100 calls with barrier between | 2.28 (1.39) | 2.25 (1.39) | 3.70 (1.88) | 3.58 (1.78) |
| 8 matrices, ONE dispatch (grid.y = 8, index buffer), alone | 11.98 (4.40) = 1.50/matrix | 12.04 (4.36) = 1.50/matrix | 22.20 (7.44) = 2.77/matrix | 22.04 (7.32) = 2.75/matrix |
| 8 matrices, ONE dispatch, chain of 50 with barrier | 11.79 (4.62) = 1.47/matrix | 11.86 (4.15) | 21.93 (6.78) | 22.01 (6.65) |
| 8 matrices, 8 SEPARATE dispatches, barrier between each, chain of 50 | 19.11 (14.42) = 2.39/matrix | 18.95 (14.41) | 29.05 (18.83) | 28.45 (18.43) |
| 8 matrices, 8 SEPARATE dispatches, no barriers inside, chain of 50 | 11.79 (4.15) = 1.47/matrix | 11.87 (4.17) | 21.93 (6.80) | 22.01 (6.66) |

GB/s on the 8 matrices (q8 512x2048, cold): one dispatch 756, separate dispatches without barriers 756, separate dispatches with barriers 466 (single matrix with barrier chain: 488).

* A lone 1.1 MB matrix: **2.3 us cold = 480 GB/s**, 1.2 us when its bytes are in the cache. The dispatch+barrier floor is ~1 us (section 3). The same 1.1 MB at the 791 roofline would take 1.4 us, so the call is ~0.9 us (about 40 %) over the pure transfer time.
* **8 experts in one dispatch = 11.8-12.0 us (756 GB/s, 96 % of the roofline)**, i.e. 1.5 us per matrix; 8 separate dispatches without barriers give the same 11.8 us (the GPU overlaps them, ~20 ns issue cost each); with a barrier after every dispatch the cost is **19.0 us (2.4 us per matrix)**, 1.6x worse. So the launch granularity cost at this size is the barrier (~1 us), not the dispatch.
* "Alone" numbers are noisy: min..max in the raw lines (`small.log`) span 1.1-13 us, and the same kernel measured as geometry #1/#2 (identical code on wave64/wg512) shows medians of 3.5-5 us in "1 call alone" because the GPU sat idle between submissions (power state, see section 2); the chain numbers are the stable ones.
* fp16 expert matrices are 1.9x the bytes of Q8 and take 1.55-1.6x (single call) to 1.85x (8 in one dispatch) the time.

## 7. Item 6 (optional): cooperative matrix int8 16x16x16 vs 8 single-column runs (`bw coop`)

VK_KHR_cooperative_matrix: 14 type combinations (listed by `rue-vkinfo`); used int8 x int8 -> int32, 16x16x16, subgroup scope (`v_wmma_i32_16x16x16_iu8`). 12288 x 2048 int8, row-major, **no per-block scales** (a deliberately simplified product, to compare the instruction paths; a real Q8_0 version would need a scale step per 32 values). 8 columns of activations padded with 8 zero columns to N = 16. Workgroup = 4 waves (split over K, partial sums added through shared memory), each wave one 16-row tile. Comparator: plain int8 single-column kernel (dp4a, 128-bit loads, best lanes/row 64) run for each of the 8 columns, matrix pool 1 GiB (42 matrices of 25.2 MB). Results are exact integer compares (0 of 384 wrong). 7 runs of 50-100 repeats, barrier between repeats.

| variant (cold: rotating pool; hot: same matrix) | cold us (GB/s of weights) | hot us |
|---|---|---|
| coop, one dispatch, K loop 1 step at a time | 151.9 (166) | 163.4 |
| coop, loads of 4 k-steps issued before the products | 52.9 (476) | 26.5 |
| coop, loads of 8 k-steps issued before the products | **46.2 (544)** | 21.7 |
| 8 x single-column dp4a, barrier between | 101.9 | 80.4 |
| 8 x single-column dp4a, no barrier between | 93.2 | 69.3 |

The single-column pass count is not a clean "8 x bandwidth": the first pass reads the 25 MB from VRAM (~32 us at 790 GB/s), the other 7 mostly hit the infinity cache (25 MB < 80 MB), together ~93 us. The cooperative-matrix kernel reads the matrix once and is **2.0-2.2x faster than 8 single-column dispatches** once its loads are unrolled, but still only 69 % of the cold roofline (32 us for 25.2 MB) because of load latency per tile; a naive coop kernel is 1.5x SLOWER than the 8 dispatches. No int4 / bf16 / fp8 coop types exist in RADV here (not re-queried; notes). Not measured: coop with the real Q8_0 block scales, other tile arrangements, wave32.

## 8. What this implies for a 2.4 GB token

Weight bytes per decoded token, from an analysis of the model file's tensor table (not re-derived here): HC 359 MB (160 calls of 260x8192 and 8192x256, Q8_0; the call counts are read from the model's graph), GDN projections 686 MB, routed experts 410 MB (IQ3_S/IQ4_XS/... in the real file), shared experts 134 MB (120 calls of 1.1 MB), router 84 MB (F32 256x2048 x 40), QSA 216 MB, indexer 26 MB, head 417 MB, hc head 8 MB = 2.34 GB.

Time at measured efficiencies (plain kernels, Q8_0-like byte formats, cold, barrier between dependent calls):

| part | MB | basis | ms |
|---|---|---|---|
| HC (80 modules x (3.85 + 3.76 us)) | 359 | measured shapes 260x8192, 8192x256 | 0.61 |
| GDN projections | 686 | 12288x2048 class, 778 GB/s | 0.88 |
| routed experts (8 per layer, 3 matrices, one dispatch each) | 410 | measured 8-in-one-dispatch 756 GB/s (Q8 bytes; IQ decode NOT measured) | 0.54 |
| shared experts (120 calls) | 134 | 2.4 us per call | 0.29 |
| router (F32, 40 calls) | 84 | fp16 small-matrix class, ~570 GB/s (F32 not measured) | 0.15 |
| QSA matrices | 216 | 4096x2048 class, 732 GB/s | 0.30 |
| indexer | 26 | ~500 GB/s | 0.05 |
| output head | 417 | measured 770 GB/s | 0.54 |
| hc head | 8 | | 0.01 |
| **total** | 2340 | | **3.4 ms** (about 690 GB/s average, 86 % of 800) |

For comparison: 2.34 GB / 800 GB/s = 2.9 ms (ideal), / 791 GB/s = 3.0 ms (measured ceiling). If the shared experts ride along in the routed-expert dispatch the total drops to ~3.3 ms. **So plain well-tuned kernels can plausibly stream the weights in 3.0-3.5 ms; the incumbent's 9.5 ms is roughly 2.7-3.1x that.** What the estimate leaves out and a full estimate must add: (a) decode cost of the IQ3_S/IQ4_XS/IQ3_XXS/IQ2_*/IQ1_M formats (codebook lookups, sign/scale unpack; only a simple 4-bit nibble format was measured, which was free); (b) kernels that are not weight reads: GDN state (~120 MB read+write per token, notes), attention over the KV cache, conv, norms, RoPE, router softmax/top-k, sampling; (c) the number of dependent steps: every barrier-separated step costs ~1 us on top of its data time (already inside the per-call numbers above, but each extra small kernel pays it again), e.g. an assumed 40 layers x ~15 steps = 600 steps = ~0.6 ms if each is a dependent step with little data; (d) MTP / speculative verify windows read the weights once for several columns (section 7: 8 columns took 46 us; one cold int8 column was not timed alone, the roofline gives ~32 us for its 25 MB, so roughly 1.4x of one column rather than 8x, with a good matrix-core kernel).

## 9. Findings in one list (for the engine design)

1. The memory system delivers 791 GB/s (98.9 % of 800) to Vulkan compute; no exotic tuning needed: wave32 or wave64, 32/64/128-bit loads, any workgroup 256-1024 with 2-8 loads in flight all give 780-791.
2. Mat-vec on weights >= 9 MB is already at 91-97 % with a straightforward kernel (one wave32 per 1 row, dp4a, 128-bit loads, xor-shuffle reduction). The GGUF 34-byte Q8_0 block layout costs nothing (the driver merges the dword loads into 128-bit loads; 16-bit loads are equally fast).
3. The dominant inefficiency is fixed cost per dependent kernel: ~1.0 us (barrier + wave drain + ramp) regardless of size; 1.1-2.3 MB matrices get 57-74 % of 800 GB/s, 0.6 MB 42 %. Fix = fewer, bigger, barrier-free launches: 8 experts in one dispatch with an index buffer reaches 756 GB/s; independent dispatches without a barrier between them overlap fully (20 ns issue cost).
4. Lanes per row is the only geometry parameter that matters for small matrices (16-32 lanes per row; 1-4 lanes per row is 2-4x slower); RPT > 1 and shared-memory reduction do not help.
5. Unpacking 4-bit nibbles in registers is free at this arithmetic intensity (741 vs 742 GB/s); the format question is bytes, not ALU (for simple formats).
6. A cooperative-matrix int8 kernel with unrolled loads does an 8-column window in 46 us vs 93-102 us for 8 single-column kernels on 12288 x 2048 (no block scales), a ~2x gain for MTP/verify windows; a naive version is 1.5x slower, so load pipelining is essential.
7. GPU state: mclk at 1249 MHz in 96 % of busy samples, power cap 253 W reached (median 252 W), shader clock 2.3-2.98 GHz, hot spot <= 73 C in these runs. Short bursts after idle run up to 30-100 % slower (clock ramp); a real decode loop is continuous load.

## 10. Problems, caveats, what was not done

* Card state is sampled at 1 Hz only; sub-second mclk transitions are invisible. The chain-length effect in section 2 shows they matter for sub-millisecond chains.
* Single-call "alone" numbers (section 6) include a GPU that is partly idle between submissions and are noisy; use the chain rows.
* "Cold" means the weight pool (1-2 GiB) is far larger than the 80 MB infinity cache; the last megabytes written by the fill kernel may still be cached for the first few repeats, and for the head (3 copies of 540 MB) revisits come after 1 GB of other traffic. The coarse sweep numbers (<= 100 repeats) are slightly more optimistic than the 200-repeat re-measurements (e.g. 2.24 vs 2.44 us for 512 x 2048); the tables use the re-measurements.
* Sweeps are not exhaustive: workgroup 32..1024, LPR 1..256, RPT 1/2/4, wave 32/64, 3 reductions (123-351 valid combinations per shape and layout); 128-bit alignment of x loads, LDS staging of the activations and persistent-workgroup schedules were not tried. The 12288x2048 optimum (34.2 us at 782 GB/s coarse) is within 1 % of the stream ceiling, so there is no headroom to find for large shapes; for the 1 MB shapes the fixed cost bounds it.
* Weights were random bytes: no value-dependent effects, no real model data. Q8 activation scale/sum arrays are tiny and L2-resident.
* Only Q8_0-like, fp16 and the simple 4-bit nibble format were measured. IQ-format (codebook) kernels, F32 matrices (router), BF16, Q5_K/Q6_K superblock formats and attention/GDN kernels are not covered.
* Coop test used unscaled int8 and 16 padded columns; only wave64 coop shaders (the RADV default for them) were tried.
* The card was shared through a job queue (one job at a time), so "continuous load" means continuous inside one job.
* GGUF tensor files were never opened by this program (synthetic weights only); no model files read, none modified.
