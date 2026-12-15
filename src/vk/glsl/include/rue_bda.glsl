// Radeon Ultra Engine: buffer-device-address (BDA) conventions shared by every kernel.
//
// A kernel receives its data as 64-bit device addresses inside the push-constant block (max 256 bytes, std430):
//
//     #version 450
//     #extension GL_GOOGLE_include_directive : require
//     #include "rue_bda.glsl"
//     layout(push_constant, std430) uniform PC { RoU32 src; RwU32 dst; uint n; } pc;
//     void main() { uint i = gl_GlobalInvocationID.x; if (i < pc.n) pc.dst.v[i] = pc.src.v[i] + 1u; }
//
// Put the reference members (8 bytes each) first so that the C++ mirror struct has no padding. The reference types
// below are `scalar` layout (element alignment only) with the alignment promise the allocator gives (256 bytes for every
// sub-allocation; use RoV4 / RoF4 for 128-bit loads). Add your own `layout(buffer_reference, ...)` types in the kernel
// file when you need another element type or struct.
#ifndef RUE_BDA_GLSL
#define RUE_BDA_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require

// read-only views
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer RoU8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) readonly buffer RoI8 { int8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) readonly buffer RoU16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoI32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer RoF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer RoU32x2 { uvec2 v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RoV4 { uvec4 v[]; };   // 128-bit loads
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer RoF4 { vec4 v[]; };

// read-write views
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer RwU8 { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer RwU16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwU32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwI32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer RwF32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer RwV4 { uvec4 v[]; };

// PERFORMANCE RULE (measured: 2.4 % of the bandwidth of the Q8_0 mat-vec). Indexing a reference with a runtime uint
// (pc.w.v[i + j]) makes the compiler extend the index to 64 bits, shift and add it again for EVERY load, and it cannot
// prove that neighbouring indices do not wrap, so adjacent loads are not merged into 128-bit loads. Form the address once
// and read at constant indices from it:
//     RoU32 p = RUE_PTR(RoU32, pc.w, row * stride_bytes + col * 4u);   // byte offset < 4 GiB (arenas are <= 2 GiB)
//     uint a = p.v[0], b = p.v[1], c = p.v[2], d = p.v[3];             // one global_load_b128
#define RUE_PTR(RefType, base, byte_offset) RefType(uint64_t(base) + uint64_t(uint(byte_offset)))

#endif
