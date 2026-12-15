// Snapshot of a sequence State on disk: the bring-up feed of the GPU engine (src/ref/README.md, "Feeding a block").
//
// A snapshot taken BEFORE the step of position p holds everything any block needs to START at p (the residual entering the block is
// a tap of that step: docs/TAPS.md): per GDN layer the recurrent state S and the conv history, per attention layer the F16 K / V
// cells, raw index keys and pooled index keys of positions 0..p-1, the PLE conv history and the token history (the n-gram rows of
// position p need the two tokens before it). load_state() + step() continues bit for bit like the run that wrote it.
//
//   DIR/state.tsv                 name  dtype  shape(file order, fastest first)  file       one row per array
//   DIR/n_pos.txt                 p
//   DIR/tokens.i32                int32 [p]
//   DIR/conv.L<l>.f32             float32 [3, 8192]   GDN layer l: three previous pre-conv columns of every channel (column 0 oldest)
//   DIR/S.L<l>.f32                float32 [128, 128, 32]  S[h][j][i] (j = value index, i = key index)
//   DIR/ple_hist.f32              float32 [9, 8192]   history of the PLE convolution (column 0 oldest)
//   DIR/attn.L<l>.k.f16           F16 bits [256, 2, p]   RoPE'd keys of positions 0..p-1
//   DIR/attn.L<l>.v.f16           F16 bits [256, 2, p]
//   DIR/attn.L<l>.raw.f16         F16 bits [128, p]      raw (un-normed, un-rotated) indexer keys
//   DIR/attn.L<l>.pool.f16        F16 bits [128, p/4]    pooled keys of the complete blocks
#pragma once

#include <string>

#include "ref/ref.hpp"

namespace rue::ref {

void save_state(const State& st, const std::string& dir);
State load_state(const std::string& dir);          // throws rue::Error on a missing or malformed snapshot

}  // namespace rue::ref
