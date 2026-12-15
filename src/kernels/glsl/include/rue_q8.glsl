// Helpers shared by the Q8_0-layout kernels: the packed int8 dot product.
//   dot8(a, b, acc): acc + sum of the four signed 8-bit products of the packed uints a and b (saturating at int32,
//   which a 32-element Q8_0 block can never reach: |sum| <= 32 * 128 * 128). One v_dot4_i32_iu8 on RDNA3.
#ifndef RUE_Q8_GLSL
#define RUE_Q8_GLSL
#extension GL_EXT_integer_dot_product : require

int dot8(uint a, uint b, int acc) { return dotPacked4x8AccSatEXT(int(a), int(b), acc); }

#endif
