// nc_mxfp4.glsl: MXFP4 (GGUF type 39, ggml block_mxfp4) decoding for the int8 dot with act32 activations.
//
// GGUF block (17 bytes, 32 weights): byte 0 = e (E8M0 scale), bytes 1..16 = qs; weight j (j < 16) = low nibble of qs[j],
// weight j + 16 = high nibble of qs[j]. Value = kvalues_mxfp4[nibble] * e8m0_to_fp32_half(e) with the doubled table
// {0, 1, 2, 3, 4, 6, 8, 12, -0, -1, -2, -3, -4, -6, -8, -12} and the half scale 2^(e - 128) (src/quant/mxfp4.cpp, ggml).
//
// CARD LAYOUT ("MX tile", a pure permutation of the GGUF bytes, made by nc::mx_to_card in defs/nc_host.hpp): a tile holds
// 32 consecutive blocks of the tensor in row-major block order (the LTL convention of quant/ltl.hpp: block b of the tensor
// is tile b / 32, lane b % 32), 544 bytes = 32 x 16 bytes of qs (lane l at 16 l) followed by the 32 scale bytes (lane l at
// 512 + l). Lane l of a wave loads its block's qs with one 128-bit load and its scale with one byte load. A tensor of
// n blocks (n % 32 == 0) takes n / 32 tiles, exactly the GGUF size (17 bytes per block).
//
// mx_isum(qs, q0, q1) = sum_j k[nibble_j] * q_j over the 32 weights (exact int, |sum| <= 32 * 12 * 127), q0 / q1 = the
// act32 words of elements 0..15 / 16..31 (act32_load_block). The float scale of the block for activation scale d is
// ldexp(d, e - 128): exact except where the result leaves the normal range (the card flushes denormal results).
#ifndef RUE_NC_MXFP4_GLSL
#define RUE_NC_MXFP4_GLSL

#extension GL_EXT_integer_dot_product : require

const uint NC_MX_TILE_BYTES = 544u;

// four nibbles (one per byte, bits 0..3) -> four signed int8 values of the doubled E2M1 table, SWAR (no table look-up)
uint mx_nib4(uint n) {
    uint m = n & 0x07070707u;                                   // magnitude code 0..7
    uint g = ((m + 0x03030303u) >> 3) & 0x01010101u;            // m >= 5
    uint e = ((m + 0x01010101u) >> 3) & 0x01010101u;            // m == 7
    uint v = m + ((m & 0x03030303u) & (g * 255u)) + (e << 1);   // 0 1 2 3 4 6 8 12
    uint nz = ((m + 0x07070707u) >> 3) & 0x01010101u;           // m != 0 (negating 0 would carry into the next byte)
    uint s = ((n >> 3) & 0x01010101u) & nz;
    return (v ^ (s * 255u)) + s;                                // byte-wise two's complement where the sign bit is set
}

int mx_isum(uvec4 qs, uvec4 q0, uvec4 q1) {
    int a = 0;
    [[unroll]] for (uint i = 0u; i < 4u; i++) {
        a = dotPacked4x8AccSatEXT(int(mx_nib4(qs[i])), int(q0[i]), a);        // weights 4i .. 4i+3
        a = dotPacked4x8AccSatEXT(int(mx_nib4(qs[i] >> 4)), int(q1[i]), a);   // weights 16+4i .. 16+4i+3
    }
    return a;
}

#endif
