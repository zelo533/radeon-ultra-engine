// hostbw: read bandwidth of the host's DRAM with N threads (AVX-512 loads, one pass over a buffer much larger than the caches, repeated).
//   hostbw THREADS SECONDS [MIB] [CPUBASE] [CPUSTEP]
// Threads are pinned to cpus CPUBASE + i * CPUSTEP. The run stops after SECONDS (bounded).
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

typedef struct { int id, cpu; const uint8_t *p; size_t n; double stop; volatile int *go; double bytes; uint64_t sink; double t0, t1; } T;

static void *worker(void *a) {
    T *t = a;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t->cpu, &cs); sched_setaffinity(0, sizeof cs, &cs);
    while (!*t->go) _mm_pause();
    __m512i acc0 = _mm512_setzero_si512(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    double bytes = 0;
    t->t0 = now_s();
    for (;;) {
        for (size_t o = 0; o + 256 <= t->n; o += 256) {
            const __m512i *q = (const __m512i *)(t->p + o);
            acc0 = _mm512_xor_si512(acc0, _mm512_load_si512(q));
            acc1 = _mm512_xor_si512(acc1, _mm512_load_si512(q + 1));
            acc2 = _mm512_xor_si512(acc2, _mm512_load_si512(q + 2));
            acc3 = _mm512_xor_si512(acc3, _mm512_load_si512(q + 3));
        }
        bytes += (double)t->n;
        if (now_s() > t->stop) break;
    }
    t->t1 = now_s();
    t->bytes = bytes;
    t->sink = (uint64_t)_mm512_reduce_add_epi64(_mm512_xor_si512(_mm512_xor_si512(acc0, acc1), _mm512_xor_si512(acc2, acc3)));
    return NULL;
}

int main(int argc, char **argv) {
    int nth = argc > 1 ? atoi(argv[1]) : 1;
    double secs = argc > 2 ? atof(argv[2]) : 3;
    size_t mib = argc > 3 ? (size_t)atol(argv[3]) : 4096;
    int base = argc > 4 ? atoi(argv[4]) : 0, step = argc > 5 ? atoi(argv[5]) : 1;
    if (secs > 12) secs = 12;
    if (nth < 1) nth = 1;
    if (nth > 64) nth = 64;   // th[] and ts[] hold 64
    if (mib < 64) mib = 64;
    size_t n = mib << 20;
    uint8_t *buf = mmap(NULL, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) { perror("mmap"); return 2; }
    madvise(buf, n, MADV_HUGEPAGE);
    memset(buf, 0x5a, n);   // touch every page
    pthread_t th[64]; T ts[64]; volatile int go = 0;
    size_t slice = (n / nth) & ~(size_t)4095;
    for (int i = 0; i < nth; i++) { ts[i] = (T){ .id = i, .cpu = base + i * step, .p = buf + (size_t)i * slice, .n = slice, .go = &go }; }
    double stop = now_s() + 0.3 + secs;
    for (int i = 0; i < nth; i++) { ts[i].stop = stop; pthread_create(&th[i], NULL, worker, &ts[i]); }
    usleep(100000);
    go = 1;
    double tb = 0, tmin = 1e30, tmax = 0; uint64_t sink = 0;
    for (int i = 0; i < nth; i++) { pthread_join(th[i], NULL); tb += ts[i].bytes; if (ts[i].t0 < tmin) tmin = ts[i].t0; if (ts[i].t1 > tmax) tmax = ts[i].t1; sink ^= ts[i].sink; }
    // per-thread rate over its own window, summed (threads start together after `go`)
    double sum = 0; for (int i = 0; i < nth; i++) sum += ts[i].bytes / (ts[i].t1 - ts[i].t0);
    printf("threads %2d cpus %d..%d step %d, %zu MiB: %.1f GB/s total (%.1f GB/s per thread)  [sink %llx]\n", nth, base, base + (nth - 1) * step, step, mib, sum * 1e-9, sum * 1e-9 / nth, (unsigned long long)sink);
    return 0;
}
