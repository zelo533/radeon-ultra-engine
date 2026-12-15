# rue-pf2q: a weight prefetcher on a second queue, measured without the model

Question: can a read-only stream on the async compute queue (family 1) use the DRAM time that a chain of dependent,
weight-streaming stages on the graphics+compute queue (family 0) leaves idle, by pulling the weights of upcoming stages into
the Infinity Cache before the chain needs them?

Build in the build environment (gcc, glslc, Vulkan headers): `make`. The device is picked by PCI device id 0x744c.

    ./pf2q [--shaders DIR] [--rounds N] [--tokens R] name:key=value,key=value ...

The configurations run interleaved, round by round (one warm-up pass first); every run is preceded by a cache flush
(a 640 MB read) and a reset of the progress words. JSON lines on stdout, a table on stderr (`PF2Q_TRACE=1` adds one line per run).

The chain (queue A) is a synthetic token: 321 dependent stages (40 layers: hyper-connection read, projection, delta, output,
hyper-connection read, router, expert gate/up, expert down; a head stage) over 2.18 GB of distinct weight slices, a compute
barrier between stages, `stage.comp` as the kernel (16 KB of slice per workgroup, all loads of a lane in flight, optional
dependent-load chains before and after to stand in for the non-streaming part of a real stage). The stage sizes and chain
lengths are set in `types[]` so that the stages alone take about what the real ones take (token 3.92 ms).

The prefetcher (queue B) is one persistent dispatch (`pf.comp`): W workgroups take chunks in order, wait (bounded polling)
until the chain's published position allows the chunk, then touch it. Keys:

| key | meaning |
|---|---|
| mix | full, or one stage type repeated n times (hc proj aproj delta out aout apart router gu down head big); warm=1 cycles 56 MB of slices so they stay in the cache |
| pf, pub | pf=1 starts the prefetcher; pub 0 none / 1 position at stage start / 2 also every 8th workgroup of a stage |
| aq, bq | queue of the chain / of the prefetcher: 0 = family 0, 1 = family 1 queue 0, 2 = family 1 queue 1 |
| gran | bytes between two touches: 16 = every byte (16-byte loads), 64, 128, 256 (one dword per line) |
| wg, chunk, lead | prefetcher workgroups, chunk size in KB, lead in MB ahead of the chain (0 = free running) |
| sel, pre | selective stream: stage types to prefetch (`hc+gu:3+down`), chunks become eligible when the chain reaches the start of the stage `pre` stages before the stage that uses them |
| contend | the prefetcher reads a different region (pure contention) |
| inq | the prefetch of the stage `inq` ahead is dispatched inside the chain's own queue (the in-queue baseline) |
| seq, noA, hs | prefetch finishes before the chain starts / prefetcher alone / head start of the prefetcher in us |
| ph, eh | override the dependent-load hops before / after the stage's loads |
| skip | selective stream only: a chunk is skipped when the chain's published position + (skip - 1) KB has already reached it (the stream is behind); the count is reported as `skipped` |
