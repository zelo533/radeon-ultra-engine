// attn_rope.glsl: RoPE angles of the model (base 1e7, 64 rotary dims = 32 frequencies, NEOX pairing (i, i+32)) with an
// angle that is accurate at long positions. MODEL.md section 11.12: ggml multiplies a float by a float per pair and carries an
// error of about p*freq*6e-8 rad; the exact angle is p * 1e7^(-i/32). Here freq_i is a float PAIR (hi + lo, generated in 60-digit
// decimal arithmetic), the product with the integer position p (< 2^24) is formed exactly with fma, and the angle is reduced
// modulo 2*pi with a two-term constant, so cos/sin see |r| <= pi and the angle error is about 3e-7 rad at any position.
#ifndef ATTN_ROPE_GLSL
#define ATTN_ROPE_GLSL
const float ROPE_FHI[32] = float[32](
    1.0, 0.6042963862419128, 0.3651741147041321, 0.22067341208457947,
    0.1333521455526352, 0.08058422058820724, 0.04869675263762474, 0.029427271336317062,
    0.017782794311642647, 0.010746078565716743, 0.006493816152215004, 0.003924189601093531,
    0.0023713738191872835, 0.0014330125413835049, 0.0008659643353894353, 0.0005232990952208638,
    0.0003162277571391314, 0.00019109529966954142, 0.00011547820031410083, 6.978306191740558e-05,
    4.2169649532297626e-05, 2.5482968339929357e-05, 1.539926597615704e-05, 9.305720595875755e-06,
    5.62341347176698e-06, 3.398208264115965e-06, 2.053525122391875e-06, 1.2409377632138785e-06,
    7.498941840822226e-07, 4.531583499556291e-07, 2.7384197665014653e-07, 1.6548170833630138e-07);
const float ROPE_FLO[32] = float[32](
    0.0, 3.99621979951803e-09, 1.2550705363878478e-08, -5.176120421168662e-09,
    -2.3363027068512565e-09, -1.8120590583592389e-09, -1.2103842927935204e-10, 4.2577574799196327e-10,
    -2.112534175369163e-10, -2.825035760878336e-10, 1.635471064131977e-10, 1.5739100300837805e-10,
    -1.1352562639954655e-10, 2.885345781744597e-11, -1.2029369687860392e-11, 1.9460631023315855e-11,
    8.877706729470969e-12, -2.172497425012576e-12, -1.8451551050957526e-12, -3.431418994434554e-12,
    8.105606030123225e-13, -8.60135909979548e-13, -7.155621039277305e-13, -1.865787662173532e-13,
    -2.198634883095879e-13, 6.482659596846255e-14, -9.593472798932398e-14, -2.462158970968826e-15,
    2.5250233422701406e-14, 1.3804452542274127e-14, -1.322371066001058e-14, 1.658016807548168e-15);
const float ROPE_TP_HI = 6.2831854820251465;
const float ROPE_TP_LO = -1.7484555314695172e-07;
const float ROPE_PIO2_HI = 1.5707963705062866;
const float ROPE_PIO2_LO = -4.371138828673793e-08;
const float ROPE_C1 = 6.28125;
const float ROPE_C2 = 0.001934051513671875;
const float ROPE_C3 = 1.255422830581665e-06;
const float ROPE_C4 = 2.430840251310684e-10;
const float ROPE_INV_TP = 0.15915494309189535;

// cos and sin of p * 1e7^(-i/32) for position p and pair index i (0..31). Every lane may call it with its own i.
void rope_cs(uint p, uint i, out float c, out float s) {
    precise float pf = float(p);
    precise float fh = ROPE_FHI[i];
    // exact product pf * fh = ph + eh (Dekker/Veltkamp: the compiler folds fma(a, b, -(a*b)) and fma chains, so no fma tricks here)
    precise float ph = pf * fh;
    precise float ca = 4097.0 * pf, cb = 4097.0 * fh;
    precise float ah = ca - (ca - pf), bh = cb - (cb - fh);
    precise float al = pf - ah, bl = fh - bh;
    precise float eh = ah * bh - ph;
    eh = eh + ah * bl;
    eh = eh + al * bh;
    eh = eh + al * bl;
    precise float low = pf * ROPE_FLO[i] + eh;
    precise float k = roundEven(ph * ROPE_INV_TP);
    // Cody-Waite: 2*pi = C1 + C2 + C3 + C4 with C1..C3 short enough that k*C is exact for k < 2^15 (position < 2^17); every subtraction
    // below is exact (operands within a factor 2), no fma is needed here
    precise float r = ph - k * ROPE_C1;
    r = r - k * ROPE_C2;
    r = r - k * ROPE_C3;
    r = r - k * ROPE_C4;
    r = r + low;
    // cos/sin of |r| <= pi: the hardware v_sin/v_cos are only good to about 1e-5, so reduce to |y| <= pi/4 and use the Cephes
    // single-precision polynomials (error about 1e-7)
    precise float qd = roundEven(r * 0.6366197723675814);
    precise float y = fma(-qd, ROPE_PIO2_HI, r);
    y = fma(-qd, ROPE_PIO2_LO, y);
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
#endif
