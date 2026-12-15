// Shared by all shaders: the hash that defines the pseudo-random weights (the C side has the same function,
// so the CPU reference needs no read-back of the weights) and a fp16 bit pattern generator that is always a
// normal finite number with magnitude 0.125 .. 2.
uint hash32(uint x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}
uint sane_half(uint h) {   // 16-bit fp16 pattern
    return ((h >> 31) << 15) | ((12u + ((h >> 10) & 3u)) << 10) | (h & 0x3ffu);
}
const uint SEED_STREAM = 0x1234ABCDu;
const uint SEED_F16_LO = 0x68E31DA4u;
const uint SEED_F16_HI = 0xB5297A4Du;
const uint SEED_Q8     = 0x2545F491u;
const uint SEED_Q4     = 0x7F4A7C15u;
const uint SEED_SCALE  = 0x3779B97Fu;
