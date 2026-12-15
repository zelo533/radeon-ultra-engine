// hostdot: an exact AVX-512 form of the engine's dense Q8_0 mat-vec (kernel mv_k, LPR = 16 lanes per row, act32 activations) on real tensors.
//   hostdot MODEL TENSOR [THREADS] [SECONDS]
// "Exact" = the same bits as the card's kernel: lane l of 16 visits units l, l+16, ... (a unit = 64 weights = two 32-weight blocks), each block
// adds fma(d * ad, float(I), acc) in that order (I = exact integer dot of the block), then the xor butterfly over the 16 lanes.
// The CPU keeps one virtual lane per register and 16 ROWS per register lane; the weights are repacked once into [group of 16 rows][block][k4][row][4 bytes]
// (a layout change only: same bytes, same arithmetic). The reference is a scalar copy of the arithmetic (emul_unit/emul_row of the kernel tests).
// Reads the model file read-only (mmap), parses the GGUF header itself.
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <time.h>
#include <unistd.h>
#include <sched.h>

static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void die(const char *m) { fprintf(stderr, "fatal: %s\n", m); exit(2); }

// ---------------------------------------------------------------- minimal GGUF reader (one file, tensor table only)
static const uint8_t *g_map; static size_t g_size;
static size_t rd_pos;
static uint32_t r32(void) { uint32_t v; memcpy(&v, g_map + rd_pos, 4); rd_pos += 4; return v; }
static uint64_t r64(void) { uint64_t v; memcpy(&v, g_map + rd_pos, 8); rd_pos += 8; return v; }
static void skip_str(void) { uint64_t n = r64(); rd_pos += n; }
static void skip_val(uint32_t t) {
    static const int sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t == 8) { skip_str(); return; }
    if (t == 9) { uint32_t et = r32(); uint64_t n = r64(); for (uint64_t i = 0; i < n; i++) skip_val(et); return; }
    rd_pos += sz[t];
}
typedef struct { uint32_t ndim; uint64_t ne[4]; uint32_t type; uint64_t off; } TInfo;
static int find_tensor(const char *want, TInfo *out, uint64_t *data_start) {
    rd_pos = 0;
    if (r32() != 0x46554747u) die("not a GGUF file");
    uint32_t ver = r32(); (void)ver;
    uint64_t nt = r64(), nkv = r64();
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        uint64_t kl = r64(); char key[128] = {0}; size_t cp = kl < 127 ? kl : 127; memcpy(key, g_map + rd_pos, cp); rd_pos += kl;
        uint32_t t = r32();
        if (!strcmp(key, "general.alignment") && t == 4) { align = *(const uint32_t *)(g_map + rd_pos); }
        skip_val(t);
    }
    int found = 0; TInfo ti;
    for (uint64_t i = 0; i < nt; i++) {
        uint64_t nl = r64(); char name[160] = {0}; size_t cp = nl < 159 ? nl : 159; memcpy(name, g_map + rd_pos, cp); rd_pos += nl;
        memset(&ti, 0, sizeof ti);
        ti.ndim = r32(); for (uint32_t d = 0; d < ti.ndim; d++) ti.ne[d] = r64();
        ti.type = r32(); ti.off = r64();
        if (!strcmp(name, want)) { *out = ti; found = 1; }
    }
    *data_start = (rd_pos + align - 1) / align * align;
    return found;
}

// ---------------------------------------------------------------- activations in act32 form (random, consistent sums)
typedef struct { int8_t *q; float *d; } Act;
static Act make_act(uint32_t K, uint64_t seed) {
    Act a; a.q = malloc(K); a.d = malloc(K / 32 * 4);
    uint64_t s = seed * 6364136223846793005ull + 1442695040888963407ull;
    for (uint32_t b = 0; b < K / 32; b++) {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        a.d[b] = 0.002f + (float)((s >> 40) & 0xffff) / 65536.0f * 0.02f;
        for (int i = 0; i < 32; i++) { s = s * 6364136223846793005ull + 1442695040888963407ull; a.q[32 * b + i] = (int8_t)((int)((s >> 33) % 255) - 127); }
    }
    return a;
}

// ---------------------------------------------------------------- scalar reference (arithmetic of the kernel)
static float f16f(uint16_t h) { return (float)(*(const _Float16 *)&h); }
static float emul_row_q8(const uint8_t *row, uint32_t K, const Act *a) {
    const uint32_t nunits = K / 64, LPR = 16;
    float v[16], w[16];
    for (uint32_t l = 0; l < LPR; l++) {
        float acc = 0.0f;
        for (uint32_t u = l; u < nunits; u += LPR)
            for (int h = 0; h < 2; h++) {
                const uint32_t b = 2 * u + h; const uint8_t *blk = row + (size_t)b * 34;
                uint16_t dh; memcpy(&dh, blk, 2);
                float d = f16f(dh); int32_t I = 0;
                for (int i = 0; i < 32; i++) I += (int8_t)blk[2 + i] * (int32_t)a->q[32 * b + i];
                acc = fmaf(d * a->d[b], (float)I, acc);
            }
        v[l] = acc;
    }
    for (uint32_t o = LPR / 2; o > 0; o >>= 1) { for (uint32_t l = 0; l < LPR; l++) w[l] = v[l] + v[l ^ o]; memcpy(v, w, sizeof v); }
    return v[0];
}

// ---------------------------------------------------------------- repack + AVX-512 form
typedef struct { uint32_t rows, K; uint8_t *w; uint16_t *d; size_t group_bytes; } Packed;   // per group: nb blocks x 512 B weights; scales: nb x 16 x u16
static Packed repack_q8(const uint8_t *src, uint32_t rows, uint32_t rows_real, uint32_t K) {
    Packed p = { rows, K, NULL, NULL, 0 };
    const uint32_t nb = K / 32, groups = rows / 16;
    p.w = aligned_alloc(64, (size_t)groups * nb * 512); p.d = aligned_alloc(64, (size_t)groups * nb * 32);
    for (uint32_t g = 0; g < groups; g++)
        for (uint32_t b = 0; b < nb; b++)
            for (uint32_t r = 0; r < 16; r++) {
                static const uint8_t zero_blk[34] = {0};
                const uint8_t *blk = (g * 16 + r < rows_real) ? src + ((size_t)(g * 16 + r) * nb + b) * 34 : zero_blk;
                memcpy(&p.d[((size_t)g * nb + b) * 16 + r], blk, 2);
                for (uint32_t k4 = 0; k4 < 8; k4++)
                    for (int j = 0; j < 4; j++) p.w[(((size_t)g * nb + b) * 8 + k4) * 64 + r * 4 + j] = blk[2 + 4 * k4 + j] ^ 0x80;
            }
    return p;
}
// one group of 16 rows -> 16 floats (bit-exact to emul_row_q8 per row)
static inline void dot_group(const Packed *p, uint32_t g, const int8_t *aq, const float *ad, const int32_t *asum, float *y) {
    const uint32_t nb = p->K / 32, nunits = p->K / 64;
    __m512 v[16];
    for (uint32_t l = 0; l < 16; l++) {
        __m512 acc = _mm512_setzero_ps();
        for (uint32_t u = l; u < nunits; u += 16)
            for (int h = 0; h < 2; h++) {
                const uint32_t b = 2 * u + h;
                const uint8_t *wp = p->w + ((size_t)g * nb + b) * 512;
                __m512i ia = _mm512_setzero_si512();
                for (int k4 = 0; k4 < 8; k4++) {
                    int32_t x4; memcpy(&x4, aq + 32 * b + 4 * k4, 4);
                    ia = _mm512_dpbusd_epi32(ia, _mm512_load_si512(wp + 64 * k4), _mm512_set1_epi32(x4));
                }
                ia = _mm512_sub_epi32(ia, _mm512_set1_epi32(128 * asum[b]));   // weights were stored as w + 128
                __m512 d = _mm512_cvtph_ps(_mm256_load_si256((const __m256i *)(p->d + ((size_t)g * nb + b) * 16)));
                __m512 t = _mm512_mul_ps(d, _mm512_set1_ps(ad[b]));
                acc = _mm512_fmadd_ps(t, _mm512_cvtepi32_ps(ia), acc);
            }
        v[l] = acc;
    }
    for (uint32_t o = 8; o > 0; o >>= 1) { __m512 w[16]; for (uint32_t l = 0; l < 16; l++) w[l] = _mm512_add_ps(v[l], v[l ^ o]); memcpy(v, w, sizeof v); }
    _mm512_storeu_ps(y, v[0]);
}

typedef struct { const Packed *p; const int8_t *aq; const float *ad; const int32_t *asum; float *y; uint32_t g0, g1; double stop; uint64_t reps; volatile int *go; int cpu; } Job;
static void *worker(void *a) {
    Job *j = a;
    cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(j->cpu, &cs); sched_setaffinity(0, sizeof cs, &cs);
    while (!*j->go) _mm_pause();
    uint64_t reps = 0;
    do { for (uint32_t g = j->g0; g < j->g1; g++) dot_group(j->p, g, j->aq, j->ad, j->asum, j->y + 16 * g); reps++; } while (now_s() < j->stop);
    j->reps = reps;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 3) die("usage: hostdot MODEL TENSOR [THREADS] [SECONDS]");
    int nth = argc > 3 ? atoi(argv[3]) : 1; double secs = argc > 4 ? atof(argv[4]) : 2; if (secs > 6) secs = 6;
    if (nth < 1) nth = 1;
    if (nth > 32) nth = 32;   // th[] and jobs[] hold 32
    int fd = open(argv[1], O_RDONLY); if (fd < 0) die("open");
    struct stat st; fstat(fd, &st); g_size = st.st_size;
    g_map = mmap(NULL, g_size, PROT_READ, MAP_SHARED, fd, 0); if (g_map == MAP_FAILED) die("mmap");
    TInfo ti; uint64_t ds;
    if (!find_tensor(argv[2], &ti, &ds)) die("tensor not found");
    if (ti.type != 8) die("tensor is not Q8_0");
    const uint32_t K = (uint32_t)ti.ne[0]; uint32_t rows = (uint32_t)ti.ne[1];
    printf("tensor %s: K %u rows %u (%.2f MB), data start %llu offset %llu\n", argv[2], K, rows, (double)rows * K / 32 * 34 / 1e6, (unsigned long long)ds, (unsigned long long)ti.off);
    if (K % 64) die("shape not supported");
    const uint32_t rows_real = rows;
    rows = (rows + 15) / 16 * 16;   // the last group is padded with zero rows
    const uint8_t *src = g_map + ds + ti.off;
    Act a = make_act(K, 7);
    int32_t *asum = malloc(K / 32 * 4);
    for (uint32_t b = 0; b < K / 32; b++) { int32_t s = 0; for (int i = 0; i < 32; i++) s += a.q[32 * b + i]; asum[b] = s; }
    Packed p = repack_q8(src, rows, rows_real, K);
    float *y = aligned_alloc(64, (size_t)rows * 4), *yr = malloc((size_t)rows * 4);
    for (uint32_t g = 0; g < rows / 16; g++) dot_group(&p, g, a.q, a.d, asum, y + 16 * g);
    uint32_t bad = 0;
    for (uint32_t r = 0; r < rows_real; r++) { yr[r] = emul_row_q8(src + (size_t)r * (K / 32) * 34, K, &a); if (memcmp(&yr[r], &y[r], 4)) bad++; }
    printf("bit-exact check: %u of %u rows differ from the scalar arithmetic of the kernel (y[0] = %.9g)\n", bad, rows_real, yr[0]);
    // speed: all groups, `nth` threads, repeated for `secs`
    const double bytes = (double)rows * K / 32 * 34;
    for (int round = 0; round < 1; round++) {
        pthread_t th[32]; Job jobs[32]; volatile int go = 0;
        uint32_t groups = rows / 16, per = (groups + nth - 1) / nth;
        double stop = now_s() + 0.2 + secs;
        for (int t = 0; t < nth; t++) {
            jobs[t] = (Job){ &p, a.q, a.d, asum, y, t * per, (t + 1) * per > groups ? groups : (t + 1) * per, stop, 0, &go, t };
            pthread_create(&th[t], NULL, worker, &jobs[t]);
        }
        usleep(100000); double t0 = now_s(); go = 1;
        uint64_t reps = 0; for (int t = 0; t < nth; t++) { pthread_join(th[t], NULL); reps += jobs[t].reps; }
        double dt = now_s() - t0;
        // each thread repeats its own slice; total weight bytes processed = sum(reps_t * slice_bytes_t)
        double tot = 0; for (int t = 0; t < nth; t++) tot += (double)jobs[t].reps * (jobs[t].g1 - jobs[t].g0) * 16 * K / 32 * 34;
        printf("threads %d: %.1f GB/s of Q8_0 weights processed (%.2f MB per pass, %.1f us per pass of the whole matrix at that rate)  [%s]\n", nth, tot / dt * 1e-9, bytes / 1e6, bytes / (tot / dt) * 1e6,
               bytes < 24e6 ? "cache-resident: compute rate, not DRAM" : "DRAM-sized");
        (void)reps;
    }
    return bad ? 1 : 0;
}
