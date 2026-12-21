/* Writes src/quant/testdata/mxfp4.bin: MXFP4 blocks, the floats ggml's dequantize_row_mxfp4 makes of them, activations,
 * their Q8_0 form from ggml's CPU quantiser, and MXFP4 x Q8_0 dot products from ggml's scalar and default CPU functions.
 * CPU only; run once on the box inside the container against the llama.cpp tree used for Mistral 5 Nano (src-m5n):
 *
 *   L=$HOME/compute/work/rue-lab/llamacpp/src-m5n
 *   gcc -O1 -std=gnu11 -I$L/ggml/include tools/oracle/mxfp4_fixture.c -o mxfp4_fixture \
 *       -L$L/build/bin -lggml-base -lggml-cpu -lm -Wl,-rpath,$L/build/bin
 *   ./mxfp4_fixture src/quant/testdata/mxfp4.bin
 *
 * File layout (little endian), read by src/quant/mxfp4_test.cpp:
 *   "RUEX", u32 version (1), u32 nb_w (weight blocks), u32 nb_a (activation blocks), u32 n_cases
 *   weights   nb_w * 17 bytes                   blocks 0..nb_a-1 have scales in a realistic range, the rest are extreme scales
 *   dequant   nb_w * 32 floats                  dequantize_row_mxfp4
 *   acts      nb_a * 32 floats                  activations (some blocks are edge cases: zero, tiny, ties at .5, large)
 *   q8        nb_a * 34 bytes                   the CPU type traits' from_float of Q8_0 (the quantiser ggml's CPU backend runs)
 *   dot1      nb_a floats                       ggml_vec_dot_mxfp4_q8_0_generic of weight block i with activation block i
 *   cases     n_cases * { u32 n_blocks, f32 generic, f32 cpu }   the dot of the first n_blocks blocks: the scalar generic
 *                                               function, and ggml's default CPU function (AVX2 or better: another summation order)
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml-cpu.h"
#include "ggml.h"

void dequantize_row_mxfp4(const void* x, float* y, int64_t k);
void ggml_vec_dot_mxfp4_q8_0_generic(int n, float* s, size_t bs, const void* vx, size_t bx, const void* vy, size_t by, int nrc);

enum { NB_W = 72, NB_A = 64 };

static uint64_t g_state = 0x9e3779b97f4a7c15ull;
static uint64_t rnd(void) {   /* splitmix64 */
  uint64_t z = (g_state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}
static float unif(void) { return (float)((rnd() >> 40) * (1.0 / 16777216.0)) * 2.0f - 1.0f; }   /* [-1, 1) */

int main(int argc, char** argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: %s OUT.bin\n", argv[0]);
    return 2;
  }
  ggml_cpu_init();   /* fills the CPU type traits */
  static uint8_t w[NB_W * 17];
  static float deq[NB_W * 32], act[NB_A * 32], dot1[NB_A];
  static uint8_t q8[NB_A * 34];
  static const uint8_t extreme[NB_W - NB_A] = {0, 1, 2, 3, 127, 128, 254, 255};
  for (int b = 0; b < NB_W; b++) {
    w[b * 17] = b < NB_A ? (uint8_t)(112 + rnd() % 23) : extreme[b - NB_A];
    for (int j = 0; j < 16; j++) w[b * 17 + 1 + j] = (uint8_t)rnd();
  }
  dequantize_row_mxfp4(w, deq, NB_W * 32);

  for (int b = 0; b < NB_A; b++) {
    const float scale = ldexpf(1.0f, (int)(rnd() % 10) - 6);
    for (int j = 0; j < 32; j++) act[b * 32 + j] = unif() * scale;
  }
  for (int j = 0; j < 32; j++) act[10 * 32 + j] = 0.0f;                  /* all zero: d = 0, id = 0 */
  for (int j = 0; j < 32; j++) act[11 * 32 + j] = unif() * 1e-6f;        /* d rounds to fp16 zero while the quants are not zero */
  for (int j = 0; j < 32; j++) act[12 * 32 + j] = unif() * 1e-4f;        /* fp16 subnormal d */
  for (int j = 0; j < 32; j++) act[13 * 32 + j] = unif() * 60000.0f;
  for (int j = 0; j < 32; j++) act[14 * 32 + j] = unif() * 8000.0f;
  /* d = 1 exactly (amax 127), values on and next to .5 ties */
  {
    float* a = act + 16 * 32;
    a[0] = 127.0f; a[1] = 0.5f; a[2] = -0.5f; a[3] = 1.5f; a[4] = 2.5f; a[5] = -2.5f; a[6] = 126.5f; a[7] = -126.5f;
    a[8] = 0.49999997f; a[9] = 0.50000006f; a[10] = -3.5f; a[11] = 4.5f;
    for (int j = 12; j < 32; j++) a[j] = (float)((int)(rnd() % 255) - 127) * 0.5f;
  }
  const struct ggml_type_traits_cpu* q8t = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
  const struct ggml_type_traits_cpu* mxt = ggml_get_type_traits_cpu(GGML_TYPE_MXFP4);
  if (!q8t->from_float || !mxt->vec_dot || mxt->vec_dot_type != GGML_TYPE_Q8_0) {
    fprintf(stderr, "unexpected type traits\n");
    return 1;
  }
  q8t->from_float(act, q8, NB_A * 32);
  for (int b = 0; b < NB_A; b++) ggml_vec_dot_mxfp4_q8_0_generic(32, &dot1[b], 0, w + b * 17, 0, q8 + b * 34, 0, 1);

  static const uint32_t cases[] = {1, 2, 3, 8, 17, 64};
  const uint32_t n_cases = sizeof cases / sizeof cases[0];
  FILE* f = fopen(argv[1], "wb");
  if (!f) {
    perror(argv[1]);
    return 1;
  }
  const uint32_t hdr[4] = {1, NB_W, NB_A, n_cases};
  fwrite("RUEX", 1, 4, f);
  fwrite(hdr, 4, 4, f);
  fwrite(w, 1, sizeof w, f);
  fwrite(deq, 4, NB_W * 32, f);
  fwrite(act, 4, NB_A * 32, f);
  fwrite(q8, 1, sizeof q8, f);
  fwrite(dot1, 4, NB_A, f);
  for (uint32_t c = 0; c < n_cases; c++) {
    float gen = 0, cpu = 0;
    ggml_vec_dot_mxfp4_q8_0_generic((int)(cases[c] * 32), &gen, 0, w, 0, q8, 0, 1);
    mxt->vec_dot((int)(cases[c] * 32), &cpu, 0, w, 0, q8, 0, 1);
    fwrite(&cases[c], 4, 1, f);
    fwrite(&gen, 4, 1, f);
    fwrite(&cpu, 4, 1, f);
    printf("dot of %2u blocks: generic %.9g  cpu %.9g\n", cases[c], gen, cpu);
  }
  fclose(f);
  return 0;
}
