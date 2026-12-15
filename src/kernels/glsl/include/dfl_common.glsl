// dfl_common.glsl: helpers of the DFlash2 drafter kernels (dfl_*.comp).
//  * dfl_rope_cs(p, i, c, s): cos and sin of p * 1e7^(-i/64) for the RoPE pair index i = 0..63 of a 128-dim head (NEOX pairing (i, i+64)).
//    Same exact-angle method as attn_rope.glsl (float-pair frequency, Dekker product, Cody-Waite reduction mod 2 pi, Cephes polynomials: error about 3e-7 rad for
//    every position below 131,072); the frequency tables are 64 entries (the trunk's include has the 32 even ones of a 64-dim rotary part). The CPU reference of
//    the drafter (ggml's iterative theta *= theta_scale in float) is off by about p * freq * 6e-8 rad at large positions: the GPU angle is the more exact one.
//  * dfl_bf16(x): round to bfloat16 (nearest even) as a float.
#ifndef DFL_COMMON_GLSL
#define DFL_COMMON_GLSL
const float DFL_ROPE_FHI[64] = float[64](
    1.0, 0.7773650288581848, 0.6042963862419128, 0.46975886821746826,
    0.3651741147041321, 0.283873587846756, 0.22067341208457947, 0.17154379189014435,
    0.1333521455526352, 0.10366329550743103, 0.08058422058820724, 0.06264335662126541,
    0.04869675263762474, 0.037855152040719986, 0.029427271336317062, 0.02287573181092739,
    0.017782794311642647, 0.01382372248917818, 0.010746078565716743, 0.008353625424206257,
    0.006493816152215004, 0.005048065911978483, 0.003924189601093531, 0.0030505280010402203,
    0.0023713738191872835, 0.001843423000536859, 0.0014330125413835049, 0.0011139739071950316,
    0.0008659643353894353, 0.0006731703761033714, 0.0005232990952208638, 0.00040679442463442683,
    0.0003162277571391314, 0.00024582439800724387, 0.00019109529966954142, 0.00014855079643893987,
    0.00011547820031410083, 8.976871322374791e-05, 6.978306191740558e-05, 5.4246909712674096e-05,
    4.2169649532297626e-05, 3.278121221228503e-05, 2.5482968339929357e-05, 1.9809567675110884e-05,
    1.539926597615704e-05, 1.197085020976374e-05, 9.305720595875755e-06, 7.233941687445622e-06,
    5.62341347176698e-06, 4.371444902062649e-06, 3.398208264115965e-06, 2.641648279677611e-06,
    2.053525122391875e-06, 1.5963385067152558e-06, 1.2409377632138785e-06, 9.646615808378556e-07,
    7.498941840822226e-07, 5.829415385960601e-07, 4.531583499556291e-07, 3.522694669300108e-07,
    2.7384197665014653e-07, 2.1287516460688494e-07, 1.6548170833630138e-07, 1.286396980049176e-07);
const float DFL_ROPE_FLO[64] = float[64](
    0.0, 1.3805909748754175e-09, 3.99621979951803e-09, 1.3453180791600516e-08,
    1.2550705363878478e-08, 8.62911964105706e-09, -5.176120421168662e-09, -2.2558563905761275e-09,
    -2.3363027068512565e-09, -2.6636612915353908e-09, -1.8120590583592389e-09, -2.9555768943367866e-09,
    -1.2103842927935204e-10, 4.5186632213756184e-10, 4.2577574799196327e-10, 1.9225657177379674e-10,
    -2.112534175369163e-10, -2.1559919127778215e-10, -2.825035760878336e-10, 4.5372004764399065e-11,
    1.635471064131977e-10, -1.9531101735914547e-10, 1.5739100300837805e-10, -1.1077319617136538e-10,
    -1.1352562639954655e-10, -8.127748474251462e-12, 2.885345781744597e-11, -4.720022983573102e-11,
    -1.2029369687860392e-11, 6.3111269682503135e-12, 1.9460631023315855e-11, 7.473878287089786e-12,
    8.877706729470969e-12, 8.884775727635574e-12, -2.172497425012576e-12, 5.278337662784072e-12,
    -1.8451551050957526e-12, 2.0983509932881103e-14, -3.431418994434554e-12, -3.4256083213113353e-13,
    8.105606030123225e-13, -6.983504486496317e-13, -8.60135909979548e-13, 1.1039250297304598e-13,
    -7.155621039277305e-13, 9.519356060794931e-14, -1.865787662173532e-13, -6.007887465514852e-14,
    -2.198634883095879e-13, -8.94515581398303e-14, 6.482659596846255e-14, 4.070848137207282e-14,
    -9.593472798932398e-14, 3.7572687474306254e-14, -2.462158970968826e-15, 3.90733452537706e-14,
    2.5250233422701406e-14, -3.882452593738286e-15, 1.3804452542274127e-14, -1.7827006926587115e-15,
    -1.322371066001058e-14, 1.572752353495182e-15, 1.658016807548168e-15, -3.5112200758133545e-15);
const float DFL_ROPE_TP_HI = 6.2831854820251465;
const float DFL_ROPE_TP_LO = -1.7484555314695172e-07;
const float DFL_ROPE_PIO2_HI = 1.5707963705062866;
const float DFL_ROPE_PIO2_LO = -4.371138828673793e-08;
const float DFL_ROPE_C1 = 6.28125;
const float DFL_ROPE_C2 = 0.001934051513671875;
const float DFL_ROPE_C3 = 1.255422830581665e-06;
const float DFL_ROPE_C4 = 2.430840251310684e-10;
const float DFL_ROPE_INV_TP = 0.15915494309189535;

// cos and sin of p * 1e7^(-i/32) for position p and pair index i (0..31). Every lane may call it with its own i.
void dfl_rope_cs(uint p, uint i, out float c, out float s) {
    precise float pf = float(p);
    precise float fh = DFL_ROPE_FHI[i];
    // exact product pf * fh = ph + eh (Dekker/Veltkamp: the compiler folds fma(a, b, -(a*b)) and fma chains, so no fma tricks here)
    precise float ph = pf * fh;
    precise float ca = 4097.0 * pf, cb = 4097.0 * fh;
    precise float ah = ca - (ca - pf), bh = cb - (cb - fh);
    precise float al = pf - ah, bl = fh - bh;
    precise float eh = ah * bh - ph;
    eh = eh + ah * bl;
    eh = eh + al * bh;
    eh = eh + al * bl;
    precise float low = pf * DFL_ROPE_FLO[i] + eh;
    precise float k = roundEven(ph * DFL_ROPE_INV_TP);
    // Cody-Waite: 2*pi = C1 + C2 + C3 + C4 with C1..C3 short enough that k*C is exact for k < 2^15 (position < 2^17); every subtraction
    // below is exact (operands within a factor 2), no fma is needed here
    precise float r = ph - k * DFL_ROPE_C1;
    r = r - k * DFL_ROPE_C2;
    r = r - k * DFL_ROPE_C3;
    r = r - k * DFL_ROPE_C4;
    r = r + low;
    // cos/sin of |r| <= pi: the hardware v_sin/v_cos are only good to about 1e-5, so reduce to |y| <= pi/4 and use the Cephes
    // single-precision polynomials (error about 1e-7)
    precise float qd = roundEven(r * 0.6366197723675814);
    precise float y = fma(-qd, DFL_ROPE_PIO2_HI, r);
    y = fma(-qd, DFL_ROPE_PIO2_LO, y);
    precise float y2 = y * y;
    precise float sy = fma(y * y2, fma(y2, fma(y2, -1.9515295891e-4, 8.3321608736e-3), -1.6666654611e-1), y);
    precise float cy = fma(y2 * y2, fma(y2, fma(y2, 2.443315711809948e-5, -1.388731625493765e-3), 4.166664568298827e-2), fma(-0.5, y2, 1.0));
    switch (int(qd) & 3) {
        case 0: s = sy; c = cy; break;
        case 1: s = cy; c = -sy; break;
        case 2: s = -sy; c = -cy; break;
        default: s = -cy; c = sy; break;
    }
}

float dfl_bf16(float x) {
    uint b = floatBitsToUint(x);
    b = (b + 0x7FFFu + ((b >> 16) & 1u)) & 0xFFFF0000u;
    return uintBitsToFloat(b);
}
const float DFL_NEG_INF = uintBitsToFloat(0xFF800000u);
const uint DFL_NO_ID = 0xFFFFFFFFu;
// Every lane holds 8 (value, id) slots; one round removes and returns the best slot of the whole wave (largest value, ties -> lowest id). NaN must have been
// replaced by -inf before. An exhausted wave returns (-inf, DFL_NO_ID). Same scheme as head_wave_pick (include/head_q6.glsl). The includer enables the
// subgroup arithmetic extension.
void dfl_pick(inout float v[8], inout uint id[8], out float gv, out uint gid) {
    float mx = max(max(max(v[0], v[1]), max(v[2], v[3])), max(max(v[4], v[5]), max(v[6], v[7])));
    gv = subgroupMax(mx);
    uint c = DFL_NO_ID;
    [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv) c = min(c, id[m]);
    gid = subgroupMin(c);
    [[unroll]] for (uint m = 0u; m < 8u; m++) if (v[m] == gv && id[m] == gid) v[m] = DFL_NEG_INF;
    if (gv == DFL_NEG_INF) gid = DFL_NO_ID;
}
#endif
