# rue-bw: memory-bandwidth roofline and mat-vec kernel probe (Vulkan, RX 7900 XT)

C17 host (`src/bw.c`) + GLSL compute shaders (`shaders/`). The device is picked by PCI device id 0x744c, never by index.
Build in the build environment (gcc 16, glslc, Vulkan headers): `make` -> `build/bw` + `build/*.spv`. Run from the directory that contains `build/`.

    bw info                      device, limits, subgroup-size probe (default / required 32 / required 64)
    bw stream [GiB]              item 1: streaming-read roofline sweep + read-size scan
    bw mv <q8|f16|q4|q4n> <rows> <K> [--layout 0|1|2] [--roof GBps] [--pool MiB] [--top N] [--quick 1]
                                 [--geom wg,lpr,rpt,wave,red] [--chainscan 1]     items 2 and 3 (sweep or one fixed geometry)
    bw small <q8|f16> <rows> <K> [same options]        item 4: 1 call alone / 8 experts in one dispatch / 8 separate dispatches
    bw coop                      item 6: cooperative-matrix int8 16x16x16 vs 8 single-column dispatches
    bw mall [reps]               does a hot region survive a sweep through the Infinity Cache? (see "The Infinity Cache experiments")
    bw icpin                     do non-temporal or coherent loads keep a hot set in the Infinity Cache? (same section)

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

## The Infinity Cache experiments (`bw mall`, `bw icpin`, `build/mall_shim.so`)

Question: can a program decide what the card's last-level cache (the Infinity Cache, 80 MB on the tested card) keeps? Result on the tested card:
yes, with a per-mapping flag of the kernel driver that the Vulkan driver never sets, and not with any instruction or memory type that Vulkan offers.
The full account, with the measurement of the whole engine, is `docs/FINDINGS.md` section 1.7.

Build: `make` builds `build/bw`, the shaders and `build/mall_shim.so` (needs `gcc`, `glslc`, the Vulkan headers and loader, `libdl`).

* `bw mall [reps]` (default 15 repetitions; median of the repetitions is printed): reads a hot buffer H twice (the second read is "warm"), reads a sweep buffer S of 0 to 1 GiB once, reads H again.
  One line per case: `MALL|mode=...|hotMiB=...|sweepMiB=...|first-read us|warm us (GB/s)|sweep us (GB/s)|after-sweep us (GB/s)|after/warm`.
  `after/warm` near 1.00 means the sweep did not evict H; near 3 means H came back from memory at the cold rate. H is 16, 32 and 64 MiB, S is 0, 32, 64, 128, 256, 512 and 1,024 MiB.
  With `BW_COHERENT=1` the device is created with `VK_AMD_device_coherent_memory` and two more modes run if the card offers the uncached device-local memory types (flag 0x80): S in uncached memory, and H in uncached memory.
  Run it twice: plain, then with the shim: `LD_PRELOAD=$PWD/build/mall_shim.so NOALLOC_MIN_MB=512 NOALLOC_VERBOSE=1 build/bw mall 11` (the two 1 GiB sweep buffers get the flag; the hot buffers, below 512 MiB, do not).
* `bw icpin`: H (24, 48 or 64 MiB) read three times, then a stream S (256 MiB or 1 GiB) with plain loads, with `nontemporal` loads or with `coherent` loads, then H again; one command buffer per trial, GPU timestamps between the phases,
  9 trials, medians, and a cold reference. The `nontemporal` shader needs the Vulkan memory model (`#pragma use_vulkan_memory_model`); without it `glslc` ignores the qualifier and emits plain loads. `bw icpin` asks the device for the `vulkanMemoryModel` feature, the other modes do not.
* `build/mall_shim.so` (`src/mall_shim.c`): an `LD_PRELOAD` library that wraps `ioctl` and adds `AMDGPU_VM_PAGE_NOALLOC` (bit 9 of the flags of `DRM_AMDGPU_GEM_VA`, kernel 6.0 or newer) to every map of a buffer in a size window of the process it is loaded into.
  Environment: `NOALLOC_MIN_MB` (default 512), `NOALLOC_MAX_MB` (default none), `NOALLOC_VERBOSE=1` (one line per flagged map), `NOALLOC_LOG=1` (one line per map of 4 MiB or more, to see what a program maps).
  If the kernel answers EINVAL the shim repeats the map without the flag and stops asking (this retry was added after the measurements and was not exercised: no kernel that rejects the flag was available).
  The shim touches only the process it is loaded into and changes no data, kernel or plan. Use it only with the user's agreement; it is an experiment, not a setting.
  With the engine: `LD_PRELOAD=$PWD/spike/bw/build/mall_shim.so NOALLOC_MIN_MB=1024 NOALLOC_VERBOSE=1 build/src/engine/rue-gpuparity --mode bench --tokens 700 --kv 16384 --anatomy`, against the same command without the first two variables; the token hash line must be equal in both.
* Safety: every dispatch of these modes reads at most 1 GiB (about 1.4 ms at the ceiling); every fence wait is bounded (60 s). The probes put the card under full load for seconds.

Result on the tested card (RX 7900 XT, Mesa RADV 26.3.1, stock settings, 2026-12-14; `bw mall`, 3 runs in the order A, B, A again, median of 11 repetitions, GPU timestamps):

| hot buffer H | sweep S | H after S, no flag | H after S, S flagged | warm H |
|---|---|---|---|---|
| 64 MiB | 32 MiB | 39.2 us (x1.45) | 27.0 us (x1.00) | 27.0 us (2,486 GB/s) |
| 64 MiB | 64 MiB | 55.6 us (x2.06) | 27.0 us | 27.0 us |
| 64 MiB | 128 MiB to 1 GiB | 86.1 us (x3.19, 779 GB/s, the cold rate) | 27.0 us (x1.00) | 27.0 us |
| 32 MiB | 64 MiB | 25.3 us (x1.83) | 13.8 us | 13.8 us |
| 32 MiB | 128 MiB to 1 GiB | 43.5 us (x3.16) | 13.8 us | 13.8 us |
| 16 MiB | 128 MiB to 1 GiB | 22.2 us (x2.4 to 3.1) | 9.1 us and 7.2 us | the same |

The sweep itself is not slower with the flag (1,359 us at 790 GB/s against 1,370 us at 783 GB/s for 1 GiB; all sizes within 1 %). A hot region reads at 2.4 to 2.5 TB/s from the cache, 3.1 times the memory ceiling. The uncached device memory types do nothing for the cache:
a sweep through them evicts H exactly like normal memory (x3.1). `bw icpin`: after a stream of 256 MiB or 1 GiB with plain, `nontemporal` or `coherent` loads the first read of H takes exactly the cold time (24 MiB: hot 14.8 us, after the stream 34.6 us, cold 34.9 us; 48 MiB: 21.6, 66.0, 66.2; 64 MiB: 28.1, 87.3, 87.5).
The `nontemporal` loads are real (the stream runs at 708 to 761 GB/s against 781 to 782 for plain loads) and allocate in the cache like any other load. Larger hot regions than 64 MiB were not tested.
