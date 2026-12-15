# rue-bw: memory-bandwidth roofline and mat-vec kernel probe (Vulkan, RX 7900 XT)

C17 host (`src/bw.c`) + GLSL compute shaders (`shaders/`). The device is picked by PCI device id 0x744c, never by index.
Build in the build environment (gcc 16, glslc, Vulkan headers): `make` -> `build/bw` + `build/*.spv`. Run from the directory that contains `build/`.

    bw info                      device, limits, subgroup-size probe (default / required 32 / required 64)
    bw stream [GiB]              item 1: streaming-read roofline sweep + read-size scan
    bw mv <q8|f16|q4|q4n> <rows> <K> [--layout 0|1|2] [--roof GBps] [--pool MiB] [--top N] [--quick 1]
                                 [--geom wg,lpr,rpt,wave,red] [--chainscan 1]     items 2 and 3 (sweep or one fixed geometry)
    bw small <q8|f16> <rows> <K> [same options]        item 4: 1 call alone / 8 experts in one dispatch / 8 separate dispatches
    bw coop                      item 6: cooperative-matrix int8 16x16x16 vs 8 single-column dispatches

Layouts (q8): 0 = GGUF 34-byte blocks read with 16-bit loads, 1 = GGUF 34-byte blocks read as 17 dwords per block pair,
2 = repacked (32-byte quants, scales in a separate array). q4 = 16 B of nibbles + separate fp16 scale per 32 values.
q4n = q4 bytes read without unpacking (control).

Method: weights are `hash32(index)` bytes written by a GPU fill kernel; the CPU reference recomputes the same hash, so no weight
read-back is needed. Every candidate kernel is run once and compared with the CPU reference on 96 rows (first 32, last 32, 32 random)
before it is timed (tolerance 2e-5 of the sum of absolute terms; observed max 6e-8). Timing = GPU timestamps around one command buffer
that repeats the kernel (barrier between repeats unless stated), median of 7 runs after a warm-up, plus a CPU wall-clock cross-check.
Matrices rotate through a 2 GiB pool (cold: the pool is far larger than the 80 MB infinity cache); "hot" reuses the same matrices.

`scripts/job.sh` = a GPU job wrapper (card state sampler once per second, 112 C abort, per-run timeout); it and `scripts/push.sh` expect the developers' lab directory layout and are not needed to run `bw`.
`scripts/jobs/*.txt` = the exact argument lists of the jobs, `scripts/analysis/*.py` = log post-processing.
`BW_DEVICE_ID=<hex>` and `BW_NOSG=1` exist only to debug the logic on llvmpipe (CPU); no measurement was made that way.
