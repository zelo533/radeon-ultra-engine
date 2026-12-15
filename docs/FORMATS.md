> **Design notes written before the implementation; see ARCHITECTURE.md for what was built.** Numbers, names and plans below are the ones of that time; where the code differs, the code is right. Bracketed tags ([M] measured, [S] read in source, [C] computed, [A] assumption) name the kind of evidence; the scripts and working files used to compute figures are not part of this repository.

# Tensor formats of our model file

Implementation-ready description of every tensor type in `Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-mtp1207` (the
weights shard) and of the n-gram shard, for the people who write GPU kernels. Everything here is checked:

- the container and the tensor table by `rue-gguf` (`src/gguf`), which reproduces all 911 + 1 tensors of
  `docs/data/qwen4-tensors.tsv` / `docs/data/qwen4-ngram-tensors.tsv` (names, shapes, types, byte sizes, offsets);
- the decoders (`src/quant/quant.cpp`, the CPU reference) against ggml's own `to_float` on **every tensor** of the
  file, bit for bit (`rue_quant_model_test`, label `model`);
- the layouts and formulas below by `src/quant/tools/check_formats.py`, a second, independent decoder written only
  from this text (pure Python, every operation rounded to float32, same evaluation order) that is compared bit for bit
  with the golden vectors.

Source of the formats: `ggml/src/ggml-common.h` (block structs, tables) and `ggml/src/ggml-quants.c`
(`dequantize_row_*`) of llama.cpp commit `b344b48b1fd6c54eaaf976d1743f7f0459e5d196` (MIT). Tables are in
`src/quant/tables.{hpp,cpp}`.

## 1. Conventions

- Little endian everywhere. `half` = IEEE binary16, `bf16` = the upper 16 bits of an IEEE binary32, `u8/i8/u16`
  as usual. All decode arithmetic is **float32**.
- A *block* is the unit a type stores: 1 element for F32/F16/BF16, 32 elements for Q4_0/Q8_0/IQ4_NL, 256 elements
  ("super-block") for the K- and i-quants. Elements of a block are numbered 0..N-1 in the order they appear in the
  dequantised row.
- A *sub-block* is a group of 32 (or 16) consecutive elements of a super-block that share a scale. Sub-block `s`
  covers elements `32*s .. 32*s+31`.
- Blocks of a row are stored back to back with no padding; rows are stored back to back with no padding.
- "decode" below gives `y[i]`, the float the weight stands for. The matrix-vector product is
  `out[r] = sum_k y_r[k] * x[k]` over the row `r` (see section 2).
- `d` always denotes the per-block half scale converted to float (IQ1_M has no `d` field, see there).
- Exactness: ggml computes `y` exactly as written (float32, left to right). The CPU reference does the same with
  `-ffp-contract=off`; a GPU kernel that fuses or reorders (it will, for dot products) is checked against the
  reference with a tolerance, never for bit equality, unless it dequantises to float first.

## 2. Container

GGUF version 3: header (magic `GGUF`, version u32, tensor count u64, metadata count u64), metadata key/values,
the tensor table, padding to `general.alignment` (default **32**, our files use 32), then the data section.
Tensor table entry: name (u64 length + bytes), `n_dims` u32 (0..4), `dims[n_dims]` u64, type u32 (ggml numbering),
offset u64 **relative to the data section** (always a multiple of the alignment). `rue::gguf::Tensor::offset`
is converted to an offset from the start of the file; `Tensor::data` points at the first byte.

| | weights shard | n-gram shard |
|---|---|---|
| file size | 17,335,370,080 B | 21,760,487,616 B |
| metadata keys | 69 | 3 |
| tensors | 911 | 1 (`per_layer_token_embd.weight`, `128 x 160003584`, Q8_0, 21,760,487,424 B) |
| data section starts at | 11,006,816 | 192 |

`dims` are in file order and are ggml's `ne[]`: **`dims[0]` is the innermost, fastest-varying dimension.** For a
weight matrix `dims = [K, rows]`: `K` = input features (the contracted dimension), each *row* is the K weights of
one output neuron, stored contiguously as `K / block_elems` blocks. A 3-D expert tensor `[K, rows, experts]`
stores expert `e` as a contiguous slab of `rows * row_bytes`, so row `r` of expert `e` starts at byte
`(e * rows + r) * row_bytes` and the rows are numbered `e * rows + r` in `quant::dequantize_rows`. All 256
experts of one tensor share one type (GGUF cannot express more). `ffn_gate_exps` / `ffn_up_exps` are
`[2048, 512, 256]` (K = hidden 2048, 512 = expert width), `ffn_down_exps` is `[512, 2048, 256]` (K = 512). In
the shared-expert and hyper-connection tensors `hc_*_down_inject` (`[8192, 260]`) the 260 rows are 256 "down"
rows followed by 4 "inject" rows.

Every row length `K` in the file is a multiple of its type's block size (the reader rejects anything else). The
n-gram table (one tensor, 21.8 GB) is read 16 rows (of 128 Q8_0 values = 4 blocks = 136 B) per token, from host memory.

### Alignment facts that matter for loads

The data section is 32-byte aligned and every tensor offset is a multiple of 32, but **nothing inside a tensor
is padded**, so an address inside a tensor is only as aligned as the block and row sizes make it:

| type | block bytes | = | block start is aligned to |
|---|---:|---|---:|
| F32 | 4 | 4 | 4 |
| F16, BF16 | 2 | 2 | 2 |
| Q8_0 | 34 | 2 * 17 | **2** |
| Q4_K | 144 | 16 * 9 | 16 |
| Q5_K | 176 | 16 * 11 | 16 |
| Q6_K | 210 | 2 * 105 | **2** |
| IQ4_XS | 136 | 8 * 17 | 8 |
| IQ3_S | 110 | 2 * 55 | **2** |
| IQ3_XXS | 98 | 2 * 49 | **2** |
| IQ2_S | 82 | 2 * 41 | **2** |
| IQ2_XS | 74 | 2 * 37 | **2** |
| IQ2_XXS | 66 | 2 * 33 | **2** |
| IQ1_S | 50 | 2 * 25 | **2** |
| IQ1_M | 56 | 8 * 7 | 8 |

The alignment of a row start is the largest power of two dividing the row stride (`K / block_elems * block_bytes`),
capped by the alignment of the buffer the tensor was copied to; the strides of all (type, K) combinations of this
file are in the table "By (type, K, rows)" in section 5 (column "row stride divisible by"; e.g. IQ3_S with K = 2048
is 880 B = 16 * 55, with K = 512 it is 220 B = 4 * 55).

Consequences:

- Only Q4_K, Q5_K (16 B), IQ4_XS, IQ1_M (8 B) have blocks that can be read with 8/16-byte vector loads. Q8_0,
  Q6_K and every IQ2/IQ3 type have 2-byte aligned blocks: fields wider than 16 bits (`u32` sign/scale words of
  IQ2_XXS and IQ3_XXS, `u32` reads of `qs`, 16-byte loads) are only legal when the kernel proves the alignment
  (e.g. `block_index` parity) or assembles them from `u16`/`u8` reads or copies the tensor to a repacked layout at load time.
- Block-relative offsets that are multiples of 4 (a `u32` read there is aligned whenever the block start is):
  Q4_K `scales` 4 / `qs` 16, Q5_K `scales` 4 / `qh` 16 / `qs` 48, Q6_K `ql` 0 / `qh` 128 / `scales` 192,
  IQ4_XS `scales_l` 4 / `qs` 8, IQ1_M `qs` 0 / `qh` 32 / `sc` 48.
- In the 2-byte aligned types every field except `d` (offset 0) sits at an offset that is 2 mod 4: Q8_0 `qs` 2;
  Q6_K `d` 208 (the scale is last); IQ3_S `qs` 2, `qh` 66, `signs` 74, `scales` 106; IQ3_XXS `qi` 2, `ss` 66;
  IQ2_S `qs` 2, `sg` 34, `qh` 66, `scales` 74; IQ2_XS `qs` 2, `scales` 66; IQ2_XXS sub-blocks at 2 + 8s;
  IQ1_S `qs` 2, `qh` 34. Such a field is 4-byte aligned only in blocks whose start address is 2 mod 4, i.e. depending on
  the parity of the block index (when the row start is 4-aligned). IQ4_XS `scales_h` (offset 2) is a `u16`: aligned for `u16` reads.

## 3. Tables

All tables are ggml's, ported value for value (`src/quant/tables.cpp`; header comment names source file, commit and
licence). Grid entries are little-endian words: byte `j` of the word is value `j` of the group.

| table | entries | entry | bytes | values taken |
|---|---:|---|---:|---|
| `kmask_iq2xs` | 8 | u8 | 8 | `1 << j` (bit `j` selects value `j` of a group of 8) |
| `ksigns_iq2xs` | 128 | u8 | 128 | `c \| (parity(c) << 7)`: low 7 bits are the code `c`, bit 7 makes the number of set bits even |
| `kvalues_iq4nl` | 16 | i8 | 16 | -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113 |
| `iq2xxs_grid` | 256 | u64 = 8 u8 | 2048 | bytes in {8, 25, 43} (0x08, 0x19, 0x2b) |
| `iq2xs_grid` | 512 | u64 = 8 u8 | 4096 | bytes in {8, 25, 43} |
| `iq2s_grid` | 1024 | u64 = 8 u8 | 8192 | bytes in {8, 25, 43} |
| `iq3xxs_grid` | 256 | u32 = 4 u8 | 1024 | bytes in {4, 12, 20, 28, 36, 44, 52, 62} |
| `iq3s_grid` | 512 | u32 = 4 u8 | 2048 | bytes in {1, 3, 5, 7, 9, 11, 13, 15} |
| `iq1s_grid` | 2048 | u64 = 8 **i8** | 16384 | bytes in {-1, 0, +1} (0xff, 0x00, 0x01) |

Every grid has all-distinct entries (no duplicates). The IQ2 grids have 3 magnitude levels; the number of
non-zero-magnitude values is always 8 (no zeros). `iq1s_grid` entries are ternary vectors with 0 to 8 non-zero
values. The unsigned grids carry magnitudes only: the sign comes from the sign bits (below). `IQ1S_DELTA = IQ1M_DELTA = 0.125`.

Sign handling:
- **explicit bits, 1 per value**: IQ2_S (one sign byte per group of 8) and IQ3_S (one sign byte per group of 8).
  Bit `j` of the byte set -> value `j` of the group is negated.
- **7-bit code per group of 8**: IQ2_XXS, IQ2_XS, IQ3_XXS: `sign_byte = ksigns_iq2xs[code]`, bit `j` negates value
  `j`. Only even-parity sign patterns are representable (the 8th bit is derived), which is why 7 bits suffice.
- **no sign bits**: Q4_0/Q8_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS (signed quantised value or table) and IQ1_S/IQ1_M (ternary grid).

## 4. Types

In the formulas `float(x)` marks an integer converted to float32 at that point; every operation is a float32
operation and products are evaluated left to right exactly as written.

### F32, F16, BF16

4, 2 and 2 bytes per element, `y[i]` = the value. F16 -> F32 is exact (a signalling NaN becomes quiet). BF16 -> F32
is `bits << 16`. In this file they hold norms, routers, `ssm_*` parameters (F32), the token embedding, the
attention `k`/`v` projections, the indexer, the PLE and conv weights, `ssm_beta_alpha` and the output hyper-connection
projections (BF16).

### Q8_0 (34 B / 32 elements, 8.5 bpw)

```
off  size  field
  0     2  half d
  2    32  int8 qs[32]
y[j] = float(qs[j]) * d          j = 0..31
```
Used for the shared experts, hyper-connection tensors, a few attention outputs / ssm_out. Block start is only
2-byte aligned; `qs` starts at 2 (4-byte aligned in odd-numbered blocks only, when the row start is 4-aligned).

### Q4_K (144 B / 256, 4.5 bpw)

```
off  size  field
  0     2  half d          super-block scale of the sub-block scales
  2     2  half dmin       super-block scale of the sub-block minima
  4    12  u8 scales[12]   8 six-bit scales and 8 six-bit minima, packed
 16   128  u8 qs[128]      4-bit quants
```
Sub-block `s` (0..7, 32 elements each) has a scale `sc` and a minimum `m`, both 0..63:

```
s < 4:   sc = scales[s]   & 63            m = scales[s+4] & 63
s >= 4:  sc = (scales[s+4] & 15) | ((scales[s-4] >> 6) << 4)
         m  = (scales[s+4] >> 4) | ((scales[s]   >> 6) << 4)
```
Quants: the 128 bytes are four groups `p = 0..3` of 32 bytes `q = qs + 32p`. Sub-block `2p` is the low nibbles of
`q[0..31]` (elements `64p + l`), sub-block `2p+1` is the high nibbles (elements `64p + 32 + l`):

```
d1 = d * float(sc(2p));   m1 = dmin * float(m(2p))
d2 = d * float(sc(2p+1)); m2 = dmin * float(m(2p+1))
y[64p + l]      = d1 * float(q[l] & 15) - m1
y[64p + 32 + l] = d2 * float(q[l] >> 4) - m2        l = 0..31
```
Block start is 16-byte aligned; `qs` at 16 is 16-byte aligned.

### Q5_K (176 B / 256, 5.5 bpw)

```
off  size  field
  0     2  half d
  2     2  half dmin
  4    12  u8 scales[12]    same packing as Q4_K
 16    32  u8 qh[32]        the fifth bit of every quant
 48   128  u8 qs[128]       low 4 bits
```
Same sub-block structure as Q4_K; the fifth bit of element `64p + l` (low-nibble half) is bit `2p` of `qh[l]` and of
element `64p + 32 + l` (high-nibble half) is bit `2p+1` of `qh[l]`:

```
y[64p + l]      = d1 * float((q[l] & 15) + ((qh[l] >> 2p)     & 1 ? 16 : 0)) - m1
y[64p + 32 + l] = d2 * float((q[l] >> 4) + ((qh[l] >> (2p+1)) & 1 ? 16 : 0)) - m2     q = qs + 32p
```
quant range 0..31, `sc`, `m` 0..63.

### Q6_K (210 B / 256, 6.5625 bpw)

```
off  size  field
  0   128  u8 ql[128]       low 4 bits
128    64  u8 qh[64]        high 2 bits
192    16  i8 scales[16]    one signed 8-bit scale per 16 elements (-128..127)
208     2  half d           (the scale is the LAST field)
```
Two halves `n = 0, 1` of 128 elements; `ql`, `qh`, `scales` advance by 64, 32, 8 per half. Within a half, for
`l = 0..31` (`is = l / 16`):

```
q1 = int(((ql[l]      & 15) | (((qh[l] >> 0) & 3) << 4))) - 32     -> y[l]
q2 = int(((ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4))) - 32     -> y[l + 32]
q3 = int(((ql[l]      >> 4) | (((qh[l] >> 4) & 3) << 4))) - 32     -> y[l + 64]
q4 = int(((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4))) - 32     -> y[l + 96]
y[l]      = (d * float(scales[is + 0])) * float(q1)
y[l + 32] = (d * float(scales[is + 2])) * float(q2)
y[l + 64] = (d * float(scales[is + 4])) * float(q3)
y[l + 96] = (d * float(scales[is + 6])) * float(q4)
```
Quant range -32..31. Block start is 2-byte aligned (210 = 2 * 105); `d` is at offset 208.

### IQ4_NL (18 B / 32, 4.5 bpw) -- decoder provided, not present in this file

```
  0     2  half d
  2    16  u8 qs[16]
y[j]      = d * float(kvalues_iq4nl[qs[j] & 15])    j = 0..15
y[j + 16] = d * float(kvalues_iq4nl[qs[j] >> 4])
```

### IQ4_XS (136 B / 256, 4.25 bpw)

```
off  size  field
  0     2  half d
  2     2  u16 scales_h     2 high bits of each of the 8 sub-block scales
  4     4  u8 scales_l[4]   4 low bits of each scale (two per byte)
  8   128  u8 qs[128]       4-bit indices into kvalues_iq4nl, 16 bytes per sub-block
```
Sub-block `ib` (0..7, 32 elements, bytes `qs + 16*ib`):

```
ls = ((scales_l[ib / 2] >> (4 * (ib % 2))) & 15) | (((scales_h >> (2 * ib)) & 3) << 4)     0..63
dl = d * float(ls - 32)                                                                    scale -32..31
y[32*ib + j]      = dl * float(kvalues_iq4nl[qs[j] & 15])    j = 0..15
y[32*ib + 16 + j] = dl * float(kvalues_iq4nl[qs[j] >> 4])
```
Block start is 8-byte aligned; `qs` at 8 is 8-byte aligned.

### IQ3_S (110 B / 256, 3.4375 bpw)

```
off  size  field
  0     2  half d
  2    64  u8 qs[64]       low 8 bits of 64 grid indices
 66     8  u8 qh[8]        9th bit of the grid indices, 8 bits per sub-block
 74    32  u8 signs[32]    explicit sign bits, 4 bytes per sub-block
106     4  u8 scales[4]    two 4-bit scales per byte
```
Sub-block `s` (0..7, 32 elements) owns `qs[8s .. 8s+7]`, `qh[s]`, `signs[4s .. 4s+3]`, and the scale nibble
`n = (scales[s / 2] >> (4 * (s % 2))) & 15`, `db = d * float(1 + 2*n)` (odd multiples of `d`: 1d..31d). Group `l`
(0..3, 8 elements `32s + 8l ..`) uses two grid entries (4 values each):

```
i0 = qs[8s + 2l]     | (((qh[s] >> (2l))     & 1) << 8)        // bit 2l of qh[s] is bit 8 of the index of qs[8s+2l]
i1 = qs[8s + 2l + 1] | (((qh[s] >> (2l + 1)) & 1) << 8)
g0 = iq3s_grid[i0], g1 = iq3s_grid[i1]                             // bytes in {1,3,...,15}
sg = signs[4s + l]
y[32s + 8l + j]     = (db * float(byte j of g0)) * (sg & (1 << j)       ? -1.0f : 1.0f)    j = 0..3
y[32s + 8l + 4 + j] = (db * float(byte j of g1)) * (sg & (1 << (j + 4)) ? -1.0f : 1.0f)
```
Block start is only 2-byte aligned; all field offsets (2, 66, 74, 106) are 2 mod 4.

### IQ3_XXS (98 B / 256, 3.0625 bpw)

```
off  size  field
  0     2  half d
  2    64  u8 qi[64]       grid indices (8 bits each) for the 8 sub-blocks, 8 bytes per sub-block
 66    32  u32 ss[8]       per sub-block: bits 0..27 = four 7-bit sign codes, bits 28..31 = 4-bit scale
```
(ggml declares this as one `qs[96]` array.) Sub-block `s`: `a = ss[s]` (little-endian u32 at byte `66 + 4s`),
`db = d * (0.5f + float(a >> 28)) * 0.5f` (0.25d .. 7.75d in steps of 0.5d). Group `l` (0..3): sign byte
`sg = ksigns_iq2xs[(a >> (7l)) & 127]`, grid entries `g0 = iq3xxs_grid[qi[8s + 2l]]`, `g1 = iq3xxs_grid[qi[8s + 2l + 1]]`:

```
y[32s + 8l + j]     = (db * float(byte j of g0)) * (sg & (1 << j)       ? -1.0f : 1.0f)    j = 0..3
y[32s + 8l + 4 + j] = (db * float(byte j of g1)) * (sg & (1 << (j + 4)) ? -1.0f : 1.0f)
```
Grid bytes {4, 12, 20, 28, 36, 44, 52, 62}. Block start 2-byte aligned; the `u32` sign/scale words sit at offset 66 + 4s = 2 mod 4.

### IQ2_S (82 B / 256, 2.5625 bpw)

```
off  size  field
  0     2  half d
  2    32  u8 qs[32]       low 8 bits of 32 grid indices (4 per sub-block)
 34    32  u8 sg[32]       explicit sign bytes, 4 per sub-block (one per group of 8)
 66     8  u8 qh[8]        2 high index bits per group: one byte per sub-block
 74     8  u8 scales[8]    two 4-bit scales per byte, one byte per sub-block
```
(ggml declares `qs[64]` = `qs[32]` followed by the 32 sign bytes.) Sub-block `s` (32 elements), group `l` (0..3):

```
idx = qs[4s + l] | (((qh[s] >> (2l)) & 3) << 8)            // 10-bit index into iq2s_grid (1024 entries)
db[0] = d * (0.5f + float(scales[s] & 15)) * 0.25f         // groups l = 0, 1      (0.125d .. 3.875d)
db[1] = d * (0.5f + float(scales[s] >> 4))  * 0.25f        // groups l = 2, 3
y[32s + 8l + j] = (db[l / 2] * float(byte j of iq2s_grid[idx])) * (sg[4s + l] & (1 << j) ? -1.0f : 1.0f)    j = 0..7
```
Grid bytes {8, 25, 43}. Block start 2-byte aligned.

### IQ2_XS (74 B / 256, 2.3125 bpw)

```
off  size  field
  0     2  half d
  2    64  u16 qs[32]      4 per sub-block: bits 0..8 = grid index (512 entries), bits 9..15 = 7-bit sign code
 66     8  u8 scales[8]    two 4-bit scales per byte, one byte per sub-block
```
Sub-block `s`, group `l` (0..3): `w = qs[4s + l]`, `g = iq2xs_grid[w & 511]`, `sg = ksigns_iq2xs[w >> 9]`,
`db` as in IQ2_S (`scales[s] & 15` for `l < 2`, `scales[s] >> 4` for `l >= 2`):
`y[32s + 8l + j] = (db * float(byte j of g)) * (sg & (1 << j) ? -1.0f : 1.0f)`, `j = 0..7`. Grid bytes {8, 25, 43}.

### IQ2_XXS (66 B / 256, 2.0625 bpw)

```
off  size  field
  0     2  half d
  2    64  8 sub-blocks of 8 bytes: [4 x u8 grid index][u32 a]
```
Sub-block `s` starts at byte `2 + 8s`: bytes 0..3 are the grid indices of its 4 groups (8 bits: `iq2xxs_grid`, 256
entries), bytes 4..7 are the u32 `a`: bits `7l .. 7l+6` = sign code of group `l`, bits 28..31 = scale:

```
db = d * (0.5f + float(a >> 28)) * 0.25f                  0.125d .. 3.875d
sg = ksigns_iq2xs[(a >> (7l)) & 127]
y[32s + 8l + j] = (db * float(byte j of iq2xxs_grid[idx_l])) * (sg & (1 << j) ? -1.0f : 1.0f)    j = 0..7
```
Grid bytes {8, 25, 43}. Block start 2-byte aligned; `a` is at `2 + 8s + 4` (2 mod 4 for even blocks).

### IQ1_S (50 B / 256, 1.5625 bpw) -- decoder provided, not present in this file

```
  0     2  half d
  2    32  u8 qs[32]       low 8 bits of the grid indices (4 per sub-block)
 34    16  u16 qh[8]       one per sub-block: bits 3l..3l+2 = index bits 8..10 of group l,
                           bits 12..14 = 3-bit scale, bit 15 = delta sign
dl    = d * float(2 * ((qh[s] >> 12) & 7) + 1)           1d .. 15d
delta = (qh[s] & 0x8000) ? -0.125f : +0.125f
idx   = qs[4s + l] | (((qh[s] >> (3l)) & 7) << 8)        11 bits, iq1s_grid has 2048 entries of 8 int8 in {-1,0,1}
y[32s + 8l + j] = dl * (float(int8 j of iq1s_grid[idx]) + delta)
```

### IQ1_M (56 B / 256, 1.75 bpw)

```
off  size  field
  0    32  u8 qs[32]       low 8 bits of the 32 grid indices (4 per sub-block)
 32    16  u8 qh[16]       2 per sub-block: index bits 8..10 and a delta-sign bit for two groups each
 48     8  u16 sc[4]       3-bit scales, and (in the top nibbles) the super-block scale: there is no d field
```
Scale: the half `d` is spread over the top nibble of the four `sc` words:
`h = (sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000)`; `d = float(half(h))`.
Sub-block `s` (0..7): two 3-bit scales in word `sc[s / 2]` at bit offsets `6 * (s % 2)` and `6 * (s % 2) + 3`:
`dl1 = d * float(2 * ((sc[s/2] >> (6*(s%2)))     & 7) + 1)` for groups 0, 1 and
`dl2 = d * float(2 * ((sc[s/2] >> (6*(s%2) + 3)) & 7) + 1)` for groups 2, 3 (1d .. 15d). With `q = qs + 4s`, `h = qh + 2s`:

```
idx[0] = q[0] | ((h[0] << 8) & 0x700)      delta[0] = (h[0] & 0x08) ? -0.125f : +0.125f
idx[1] = q[1] | ((h[0] << 4) & 0x700)      delta[1] = (h[0] & 0x80) ? -0.125f : +0.125f
idx[2] = q[2] | ((h[1] << 8) & 0x700)      delta[2] = (h[1] & 0x08) ? -0.125f : +0.125f
idx[3] = q[3] | ((h[1] << 4) & 0x700)      delta[3] = (h[1] & 0x80) ? -0.125f : +0.125f
y[32s + 8l + j] = dl(l) * (float(int8 j of iq1s_grid[idx[l]]) + delta[l])        j = 0..7
```
(index bits 8..10 are bits 0..2 of `h[0]` for group 0, bits 4..6 of `h[0]` for group 1, likewise `h[1]` for groups 2, 3.)
Block start is 8-byte aligned (56 = 8 * 7).

## 5. What is in our file

Counts and bytes come from `docs/data/qwen4-tensors.tsv` (the real tensor table; `rue-gguf tensors $RUE_MODEL` gives
identical names, shapes, types, byte sizes and offsets). "read/token" is what one plain decoded token streams
from this tensor: whole tensors, except routed experts (8 of 256 experts are read), `token_embd.weight` (one
row) and the MTP head (block 40: only read when the MTP/DFlash drafter path runs, counted as 0 here). The
`indexer.*` tensors are only needed once a sequence is longer than 2051 tokens; they are counted in the totals.
Block kinds: the 30 recurrent (GDN) layers have `ssm_*` tensors, the 10 full-attention (QSA) layers
(3, 7, ..., 39) have `attn_*` and `indexer.*`, every layer has the MoE and hyper-connection tensors, block 40 is
the MTP head (QSA + MoE + `nextn.*`).

<!-- BEGIN GENERATED: roles -->
<!-- generated by src/quant/tools/make_role_table.py from docs/data/qwen4-tensors.tsv; do not edit by hand -->

Totals: 911 tensors, 17324363264 bytes (17.324 GB) in the weights file, of which 486.8 MB are the MTP head (block 40). One plain decoded token reads 2411790848 bytes = **2.412 GB** (routed experts 432.5 MB = 17.9 %).

### By type

| type | tensors | file bytes | share of file | read/token | share of token |
|---|---:|---:|---:|---:|---:|
| Q6_K | 14 | 554803200 (529 MiB) | 3.2 % | 529 MiB | 23.0 % |
| Q8_0 | 286 | 546471936 (521 MiB) | 3.2 % | 521 MiB | 22.7 % |
| Q5_K | 39 | 449839104 (429 MiB) | 2.6 % | 429 MiB | 18.7 % |
| IQ3_S | 66 | 7612661760 (7.1 GiB) | 43.9 % | 227 MiB | 9.9 % |
| IQ4_XS | 36 | 3814719488 (3.6 GiB) | 22.0 % | 212 MiB | 9.2 % |
| BF16 | 78 | 1146159104 (1.1 GiB) | 6.6 % | 121 MiB | 5.2 % |
| Q4_K | 29 | 585732096 (559 MiB) | 3.4 % | 99.0 MiB | 4.3 % |
| F32 | 335 | 93199872 (88.9 MiB) | 0.5 % | 86.7 MiB | 3.8 % |
| IQ3_XXS | 15 | 1541406720 (1.4 GiB) | 8.9 % | 45.9 MiB | 2.0 % |
| IQ2_S | 5 | 429916160 (410 MiB) | 2.5 % | 12.8 MiB | 0.6 % |
| IQ2_XXS | 4 | 276824064 (264 MiB) | 1.6 % | 8.2 MiB | 0.4 % |
| IQ2_XS | 2 | 155189248 (148 MiB) | 0.9 % | 4.6 MiB | 0.2 % |
| IQ1_M | 2 | 117440512 (112 MiB) | 0.7 % | 3.5 MiB | 0.2 % |

### By (type, K, rows): what the kernels will see

| type | K (row length) | rows | experts | row bytes | row stride divisible by | tensors | in MTP head | read/token total | share | roles |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Q6_K | 2048 | 248320 | - | 1680 | 16 | 1 | 0 | 398 MiB | 17.3 % | output |
| Q5_K | 2048 | 12288 | - | 1408 | 128 | 17 | 0 | 280 MiB | 12.2 % | attn_qkv_gate |
| IQ3_S | 2048 | 512 | 256 | 880 | 16 | 54 | 0 | 186 MiB | 8.1 % | ffn_gate_exps, ffn_up_exps |
| Q8_0 | 8192 | 260 | - | 8704 | 512 | 80 | 0 | 173 MiB | 7.5 % | hc_attn_down_inject, hc_ffn_down_inject |
| Q8_0 | 256 | 8192 | - | 272 | 16 | 80 | 0 | 170 MiB | 7.4 % | hc_attn_up, hc_ffn_up |
| IQ4_XS | 512 | 2048 | 256 | 272 | 16 | 26 | 0 | 110 MiB | 4.8 % | ffn_down_exps |
| Q5_K | 4096 | 2048 | - | 2816 | 256 | 17 | 0 | 93.5 MiB | 4.1 % | attn_output, ssm_out |
| Q8_0 | 2048 | 512 | - | 2176 | 128 | 80 | 0 | 85.0 MiB | 3.7 % | ffn_gate_shexp, ffn_up_shexp |
| F32 | 2048 | 256 | - | 8192 | 8192 | 40 | 1 | 80.0 MiB | 3.5 % | ffn_gate_inp |
| IQ4_XS | 2048 | 12288 | - | 1088 | 64 | 6 | 0 | 76.5 MiB | 3.3 % | attn_qkv_gate |
| BF16 | 2048 | 512 | - | 4096 | 4096 | 30 | 1 | 60.0 MiB | 2.6 % | attn_k, attn_v, indexer.q_proj |
| Q6_K | 2048 | 12288 | - | 1680 | 16 | 3 | 0 | 59.1 MiB | 2.6 % | attn_qkv_gate |
| Q6_K | 4096 | 2048 | - | 3360 | 32 | 9 | 0 | 59.1 MiB | 2.6 % | attn_output, ssm_out |
| Q5_K | 2048 | 8192 | - | 1408 | 128 | 5 | 0 | 55.0 MiB | 2.4 % | attn_q |
| Q4_K | 2048 | 12288 | - | 1152 | 128 | 4 | 0 | 54.0 MiB | 2.3 % | attn_qkv_gate |
| Q8_0 | 4096 | 2048 | - | 4352 | 256 | 6 | 0 | 51.0 MiB | 2.2 % | attn_output, ssm_out |
| IQ3_XXS | 2048 | 512 | 256 | 784 | 16 | 14 | 0 | 42.9 MiB | 1.9 % | ffn_gate_exps, ffn_up_exps |
| Q8_0 | 512 | 2048 | - | 544 | 32 | 40 | 0 | 42.5 MiB | 1.8 % | ffn_down_shexp |
| IQ3_S | 512 | 2048 | 256 | 220 | 4 | 12 | 0 | 41.2 MiB | 1.8 % | ffn_down_exps |
| BF16 | 2048 | 8192 | - | 4096 | 4096 | 1 | 0 | 32.0 MiB | 1.4 % | ple_key |
| Q4_K | 4096 | 2048 | - | 2304 | 256 | 6 | 2 | 27.0 MiB | 1.2 % | attn_output, nextn.eh_proj, ssm_out |
| Q4_K | 2048 | 8192 | - | 1152 | 128 | 2 | 1 | 18.0 MiB | 0.8 % | attn_q |
| IQ4_XS | 2048 | 8192 | - | 1088 | 64 | 2 | 0 | 17.0 MiB | 0.7 % | attn_q |
| Q6_K | 2048 | 8192 | - | 1680 | 16 | 1 | 0 | 13.1 MiB | 0.6 % | attn_q |
| IQ2_S | 2048 | 512 | 256 | 656 | 16 | 4 | 0 | 10.2 MiB | 0.4 % | ffn_gate_exps, ffn_up_exps |
| IQ4_XS | 4096 | 2048 | - | 2176 | 128 | 2 | 0 | 8.5 MiB | 0.4 % | attn_output, ssm_out |
| IQ2_XXS | 2048 | 512 | 256 | 528 | 16 | 4 | 0 | 8.2 MiB | 0.4 % | ffn_gate_exps, ffn_up_exps |
| BF16 | 2048 | 2048 | - | 4096 | 4096 | 1 | 0 | 8.0 MiB | 0.3 % | ple_value |
| BF16 | 2048 | 64 | - | 4096 | 4096 | 30 | 0 | 7.5 MiB | 0.3 % | ssm_beta_alpha |
| BF16 | 2048 | 128 | - | 4096 | 4096 | 10 | 1 | 5.0 MiB | 0.2 % | indexer.k_proj |
| IQ2_XS | 2048 | 512 | 256 | 592 | 16 | 2 | 0 | 4.6 MiB | 0.2 % | ffn_gate_exps, ffn_up_exps |
| BF16 | 8192 | 256 | - | 16384 | 16384 | 1 | 0 | 4.0 MiB | 0.2 % | output_hc_down |
| BF16 | 256 | 8192 | - | 512 | 512 | 1 | 0 | 4.0 MiB | 0.2 % | output_hc_up |
| F32 | 4 | 8192 | - | 16 | 16 | 30 | 0 | 3.8 MiB | 0.2 % | ssm_conv1d |
| IQ1_M | 2048 | 512 | 256 | 448 | 64 | 2 | 0 | 3.5 MiB | 0.2 % | ffn_gate_exps, ffn_up_exps |
| IQ3_XXS | 512 | 2048 | 256 | 196 | 4 | 1 | 0 | 3.1 MiB | 0.1 % | ffn_down_exps |
| IQ2_S | 512 | 2048 | 256 | 164 | 4 | 1 | 0 | 2.6 MiB | 0.1 % | ffn_down_exps |
| BF16 | 4 | 8192 | - | 8 | 8 | 1 | 0 | 64.0 KiB | 0.0 % | ple_conv1d |
| BF16 | 2048 | 248320 | - | 4096 | 4096 | 1 | 0 | 4.0 KiB | 0.0 % | token_embd |
| Q4_K | 2048 | 512 | - | 1152 | 128 | 0 | 4 | 0 | 0.0 % | attn_k, attn_v, ffn_gate_shexp, ffn_up_shexp |
| Q4_K | 512 | 2048 | 256 | 288 | 32 | 0 | 1 | 0 | 0.0 % | ffn_down_exps |
| Q4_K | 512 | 2048 | - | 288 | 32 | 0 | 1 | 0 | 0.0 % | ffn_down_shexp |
| Q4_K | 2048 | 512 | 256 | 1152 | 128 | 0 | 2 | 0 | 0.0 % | ffn_gate_exps, ffn_up_exps |
| Q4_K | 8192 | 260 | - | 4608 | 512 | 0 | 2 | 0 | 0.0 % | hc_attn_down_inject, hc_ffn_down_inject |
| Q4_K | 256 | 8192 | - | 144 | 16 | 0 | 3 | 0 | 0.0 % | hc_attn_up, hc_ffn_up, nextn.hc_head_up |
| Q4_K | 8192 | 256 | - | 4608 | 512 | 0 | 1 | 0 | 0.0 % | nextn.hc_head_down |

### By role

| role (name) | shape (file order) | type | layers (blk.N) | tensors | bytes/tensor | read/token/tensor | read/token total | note |
|---|---|---|---|---:|---:|---:|---:|---|
| `output.weight` | 2048 x 248320 | Q6_K | - | 1 | 417177600 (398 MiB) | 417177600 (398 MiB) | 398 MiB | whole lm head per token |
| `output_hc_down.weight` | 8192 x 256 | BF16 | - | 1 | 4194304 (4.0 MiB) | 4194304 (4.0 MiB) | 4.0 MiB |  |
| `output_hc_norm.weight` | 8192 | F32 | - | 1 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 32.0 KiB |  |
| `output_hc_up.weight` | 256 x 8192 | BF16 | - | 1 | 4194304 (4.0 MiB) | 4194304 (4.0 MiB) | 4.0 MiB |  |
| `token_embd.weight` | 2048 x 248320 | BF16 | - | 1 | 1017118720 (970 MiB) | 4096 (4.0 KiB) | 4.0 KiB | one row per token |
| `blk.N.attn_qkv_gate.weight` | 2048 x 12288 | IQ4_XS | 0,1,30,32,34,37 | 6 | 13369344 (12.8 MiB) | 13369344 (12.8 MiB) | 76.5 MiB |  |
| `blk.N.ffn_down_exps.weight` | 512 x 2048 x 256 | IQ3_S | 0,1,3-7,34,36-39 | 12 | 115343360 (110 MiB) | 3604480 (3.4 MiB) | 41.2 MiB | 8 of 256 experts |
| `blk.N.ffn_down_shexp.weight` | 512 x 2048 | Q8_0 | 0..39 | 40 | 1114112 (1.1 MiB) | 1114112 (1.1 MiB) | 42.5 MiB |  |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ2_XXS | 0,2 | 2 | 69206016 (66.0 MiB) | 2162688 (2.1 MiB) | 4.1 MiB | 8 of 256 experts |
| `blk.N.ffn_gate_inp.weight` | 2048 x 256 | F32 | 0..39 | 40 | 2097152 (2.0 MiB) | 2097152 (2.0 MiB) | 80.0 MiB |  |
| `blk.N.ffn_gate_inp_shexp.weight` | 2048 | F32 | 0..39 | 40 | 8192 (8.0 KiB) | 8192 (8.0 KiB) | 320 KiB |  |
| `blk.N.ffn_gate_shexp.weight` | 2048 x 512 | Q8_0 | 0..39 | 40 | 1114112 (1.1 MiB) | 1114112 (1.1 MiB) | 42.5 MiB |  |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ2_XXS | 0,2 | 2 | 69206016 (66.0 MiB) | 2162688 (2.1 MiB) | 4.1 MiB | 8 of 256 experts |
| `blk.N.ffn_up_shexp.weight` | 2048 x 512 | Q8_0 | 0..39 | 40 | 1114112 (1.1 MiB) | 1114112 (1.1 MiB) | 42.5 MiB |  |
| `blk.N.hc_attn_down_inject.weight` | 8192 x 260 | Q8_0 | 0..39 | 40 | 2263040 (2.2 MiB) | 2263040 (2.2 MiB) | 86.3 MiB |  |
| `blk.N.hc_attn_norm.weight` | 8192 | F32 | 0..39 | 40 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 1.2 MiB |  |
| `blk.N.hc_attn_up.weight` | 256 x 8192 | Q8_0 | 0..39 | 40 | 2228224 (2.1 MiB) | 2228224 (2.1 MiB) | 85.0 MiB |  |
| `blk.N.hc_ffn_down_inject.weight` | 8192 x 260 | Q8_0 | 0..39 | 40 | 2263040 (2.2 MiB) | 2263040 (2.2 MiB) | 86.3 MiB |  |
| `blk.N.hc_ffn_norm.weight` | 8192 | F32 | 0..39 | 40 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 1.2 MiB |  |
| `blk.N.hc_ffn_up.weight` | 256 x 8192 | Q8_0 | 0..39 | 40 | 2228224 (2.1 MiB) | 2228224 (2.1 MiB) | 85.0 MiB |  |
| `blk.N.ssm_a` | 32 | F32 | GDN layers (0..38, i % 4 != 3) | 30 | 128 (128 B) | 128 (128 B) | 3.8 KiB |  |
| `blk.N.ssm_beta_alpha.weight` | 2048 x 64 | BF16 | GDN layers (0..38, i % 4 != 3) | 30 | 262144 (256 KiB) | 262144 (256 KiB) | 7.5 MiB |  |
| `blk.N.ssm_conv1d.weight` | 4 x 8192 | F32 | GDN layers (0..38, i % 4 != 3) | 30 | 131072 (128 KiB) | 131072 (128 KiB) | 3.8 MiB |  |
| `blk.N.ssm_dt.bias` | 32 | F32 | GDN layers (0..38, i % 4 != 3) | 30 | 128 (128 B) | 128 (128 B) | 3.8 KiB |  |
| `blk.N.ssm_norm.weight` | 128 | F32 | GDN layers (0..38, i % 4 != 3) | 30 | 512 (512 B) | 512 (512 B) | 15.0 KiB |  |
| `blk.N.ssm_out.weight` | 4096 x 2048 | IQ4_XS | 0 | 1 | 4456448 (4.2 MiB) | 4456448 (4.2 MiB) | 4.2 MiB |  |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ1_M | 1 | 1 | 58720256 (56.0 MiB) | 1835008 (1.8 MiB) | 1.8 MiB | 8 of 256 experts |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ1_M | 1 | 1 | 58720256 (56.0 MiB) | 1835008 (1.8 MiB) | 1.8 MiB | 8 of 256 experts |
| `blk.N.ple_conv1d.weight` | 4 x 8192 | BF16 | 1 | 1 | 65536 (64.0 KiB) | 65536 (64.0 KiB) | 64.0 KiB |  |
| `blk.N.ple_key.weight` | 2048 x 8192 | BF16 | 1 | 1 | 33554432 (32.0 MiB) | 33554432 (32.0 MiB) | 32.0 MiB |  |
| `blk.N.ple_norm_conv.weight` | 8192 | F32 | 1 | 1 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 32.0 KiB |  |
| `blk.N.ple_norm_key.weight` | 8192 | F32 | 1 | 1 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 32.0 KiB |  |
| `blk.N.ple_norm_query.weight` | 8192 | F32 | 1 | 1 | 32768 (32.0 KiB) | 32768 (32.0 KiB) | 32.0 KiB |  |
| `blk.N.ple_value.weight` | 2048 x 2048 | BF16 | 1 | 1 | 8388608 (8.0 MiB) | 8388608 (8.0 MiB) | 8.0 MiB |  |
| `blk.N.ssm_out.weight` | 4096 x 2048 | Q4_K | 1,4,33,34 | 4 | 4718592 (4.5 MiB) | 4718592 (4.5 MiB) | 18.0 MiB |  |
| `blk.N.attn_qkv_gate.weight` | 2048 x 12288 | Q4_K | 2,4,8,33 | 4 | 14155776 (13.5 MiB) | 14155776 (13.5 MiB) | 54.0 MiB |  |
| `blk.N.ffn_down_exps.weight` | 512 x 2048 x 256 | IQ2_S | 2 | 1 | 85983232 (82.0 MiB) | 2686976 (2.6 MiB) | 2.6 MiB | 8 of 256 experts |
| `blk.N.ssm_out.weight` | 4096 x 2048 | Q5_K | 2,5,8-10,13,18,20,21,26,28-30,32,36 | 15 | 5767168 (5.5 MiB) | 5767168 (5.5 MiB) | 82.5 MiB |  |
| `blk.N.attn_k.weight` | 2048 x 512 | BF16 | 3..39 step 4 | 10 | 2097152 (2.0 MiB) | 2097152 (2.0 MiB) | 20.0 MiB |  |
| `blk.N.attn_k_norm.weight` | 256 | F32 | 3..39 step 4 | 10 | 1024 (1.0 KiB) | 1024 (1.0 KiB) | 10.0 KiB |  |
| `blk.N.attn_output.weight` | 4096 x 2048 | Q8_0 | 3,15,19 | 3 | 8912896 (8.5 MiB) | 8912896 (8.5 MiB) | 25.5 MiB |  |
| `blk.N.attn_q.weight` | 2048 x 8192 | IQ4_XS | 3,7 | 2 | 8912896 (8.5 MiB) | 8912896 (8.5 MiB) | 17.0 MiB |  |
| `blk.N.attn_q_norm.weight` | 256 | F32 | 3..39 step 4 | 10 | 1024 (1.0 KiB) | 1024 (1.0 KiB) | 10.0 KiB |  |
| `blk.N.attn_v.weight` | 2048 x 512 | BF16 | 3..39 step 4 | 10 | 2097152 (2.0 MiB) | 2097152 (2.0 MiB) | 20.0 MiB |  |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ2_XS | 3 | 1 | 77594624 (74.0 MiB) | 2424832 (2.3 MiB) | 2.3 MiB | 8 of 256 experts |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ2_XS | 3 | 1 | 77594624 (74.0 MiB) | 2424832 (2.3 MiB) | 2.3 MiB | 8 of 256 experts |
| `blk.N.indexer.k_norm.weight` | 128 | F32 | 3..39 step 4 | 10 | 512 (512 B) | 512 (512 B) | 5.0 KiB | needed only beyond 2051 tokens |
| `blk.N.indexer.k_proj.weight` | 2048 x 128 | BF16 | 3..39 step 4 | 10 | 524288 (512 KiB) | 524288 (512 KiB) | 5.0 MiB | needed only beyond 2051 tokens |
| `blk.N.indexer.q_norm.weight` | 128 | F32 | 3..39 step 4 | 10 | 512 (512 B) | 512 (512 B) | 5.0 KiB | needed only beyond 2051 tokens |
| `blk.N.indexer.q_proj.weight` | 2048 x 512 | BF16 | 3..39 step 4 | 10 | 2097152 (2.0 MiB) | 2097152 (2.0 MiB) | 20.0 MiB | needed only beyond 2051 tokens |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ2_S | 4,22 | 2 | 85983232 (82.0 MiB) | 2686976 (2.6 MiB) | 5.1 MiB | 8 of 256 experts |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ2_S | 4,22 | 2 | 85983232 (82.0 MiB) | 2686976 (2.6 MiB) | 5.1 MiB | 8 of 256 experts |
| `blk.N.attn_qkv_gate.weight` | 2048 x 12288 | Q6_K | 5,18,21 | 3 | 20643840 (19.7 MiB) | 20643840 (19.7 MiB) | 59.1 MiB |  |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ3_S | 5-7,10,14-17,19-21,23-36,38,39 | 27 | 115343360 (110 MiB) | 3604480 (3.4 MiB) | 92.8 MiB | 8 of 256 experts |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ3_S | 5-7,10,14-17,19-21,23-36,38,39 | 27 | 115343360 (110 MiB) | 3604480 (3.4 MiB) | 92.8 MiB | 8 of 256 experts |
| `blk.N.attn_qkv_gate.weight` | 2048 x 12288 | Q5_K | 6,9,10,12-14,16,17,20,22,24-26,28,29,36,38 | 17 | 17301504 (16.5 MiB) | 17301504 (16.5 MiB) | 280 MiB |  |
| `blk.N.ssm_out.weight` | 4096 x 2048 | Q6_K | 6,12,16,22,24,37,38 | 7 | 6881280 (6.6 MiB) | 6881280 (6.6 MiB) | 45.9 MiB |  |
| `blk.N.attn_output.weight` | 4096 x 2048 | Q6_K | 7,23 | 2 | 6881280 (6.6 MiB) | 6881280 (6.6 MiB) | 13.1 MiB |  |
| `blk.N.ffn_down_exps.weight` | 512 x 2048 x 256 | IQ4_XS | 8..33 | 26 | 142606336 (136 MiB) | 4456448 (4.2 MiB) | 110 MiB | 8 of 256 experts |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | IQ3_XXS | 8,9,11-13,18,37 | 7 | 102760448 (98.0 MiB) | 3211264 (3.1 MiB) | 21.4 MiB | 8 of 256 experts |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | IQ3_XXS | 8,9,11-13,18,37 | 7 | 102760448 (98.0 MiB) | 3211264 (3.1 MiB) | 21.4 MiB | 8 of 256 experts |
| `blk.N.attn_output.weight` | 4096 x 2048 | Q5_K | 11,31 | 2 | 5767168 (5.5 MiB) | 5767168 (5.5 MiB) | 11.0 MiB |  |
| `blk.N.attn_q.weight` | 2048 x 8192 | Q5_K | 11,15,19,31,39 | 5 | 11534336 (11.0 MiB) | 11534336 (11.0 MiB) | 55.0 MiB |  |
| `blk.N.ssm_out.weight` | 4096 x 2048 | Q8_0 | 14,17,25 | 3 | 8912896 (8.5 MiB) | 8912896 (8.5 MiB) | 25.5 MiB |  |
| `blk.N.attn_q.weight` | 2048 x 8192 | Q6_K | 23 | 1 | 13762560 (13.1 MiB) | 13762560 (13.1 MiB) | 13.1 MiB |  |
| `blk.N.attn_output.weight` | 4096 x 2048 | IQ4_XS | 27 | 1 | 4456448 (4.2 MiB) | 4456448 (4.2 MiB) | 4.2 MiB |  |
| `blk.N.attn_q.weight` | 2048 x 8192 | Q4_K | 27,35 | 2 | 9437184 (9.0 MiB) | 9437184 (9.0 MiB) | 18.0 MiB |  |
| `blk.N.attn_output.weight` | 4096 x 2048 | Q4_K | 35,39 | 2 | 4718592 (4.5 MiB) | 4718592 (4.5 MiB) | 9.0 MiB |  |
| `blk.N.ffn_down_exps.weight` | 512 x 2048 x 256 | IQ3_XXS | 35 | 1 | 102760448 (98.0 MiB) | 3211264 (3.1 MiB) | 3.1 MiB | 8 of 256 experts |
| `blk.N.attn_k.weight` | 2048 x 512 | Q4_K | 40 | 1 | 589824 (576 KiB) | 0 | 0 | MTP head only |
| `blk.N.attn_k_norm.weight` | 256 | F32 | 40 | 1 | 1024 (1.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.attn_output.weight` | 4096 x 2048 | Q4_K | 40 | 1 | 4718592 (4.5 MiB) | 0 | 0 | MTP head only |
| `blk.N.attn_q.weight` | 2048 x 8192 | Q4_K | 40 | 1 | 9437184 (9.0 MiB) | 0 | 0 | MTP head only |
| `blk.N.attn_q_norm.weight` | 256 | F32 | 40 | 1 | 1024 (1.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.attn_v.weight` | 2048 x 512 | Q4_K | 40 | 1 | 589824 (576 KiB) | 0 | 0 | MTP head only |
| `blk.N.ffn_down_exps.weight` | 512 x 2048 x 256 | Q4_K | 40 | 1 | 150994944 (144 MiB) | 0 | 0 | MTP head only; 8 of 256 experts |
| `blk.N.ffn_down_shexp.weight` | 512 x 2048 | Q4_K | 40 | 1 | 589824 (576 KiB) | 0 | 0 | MTP head only |
| `blk.N.ffn_gate_exps.weight` | 2048 x 512 x 256 | Q4_K | 40 | 1 | 150994944 (144 MiB) | 0 | 0 | MTP head only; 8 of 256 experts |
| `blk.N.ffn_gate_inp.weight` | 2048 x 256 | F32 | 40 | 1 | 2097152 (2.0 MiB) | 0 | 0 | MTP head only |
| `blk.N.ffn_gate_inp_shexp.weight` | 2048 | F32 | 40 | 1 | 8192 (8.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.ffn_gate_shexp.weight` | 2048 x 512 | Q4_K | 40 | 1 | 589824 (576 KiB) | 0 | 0 | MTP head only |
| `blk.N.ffn_up_exps.weight` | 2048 x 512 x 256 | Q4_K | 40 | 1 | 150994944 (144 MiB) | 0 | 0 | MTP head only; 8 of 256 experts |
| `blk.N.ffn_up_shexp.weight` | 2048 x 512 | Q4_K | 40 | 1 | 589824 (576 KiB) | 0 | 0 | MTP head only |
| `blk.N.hc_attn_down_inject.weight` | 8192 x 260 | Q4_K | 40 | 1 | 1198080 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.hc_attn_norm.weight` | 8192 | F32 | 40 | 1 | 32768 (32.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.hc_attn_up.weight` | 256 x 8192 | Q4_K | 40 | 1 | 1179648 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.hc_ffn_down_inject.weight` | 8192 x 260 | Q4_K | 40 | 1 | 1198080 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.hc_ffn_norm.weight` | 8192 | F32 | 40 | 1 | 32768 (32.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.hc_ffn_up.weight` | 256 x 8192 | Q4_K | 40 | 1 | 1179648 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.indexer.k_norm.weight` | 128 | F32 | 40 | 1 | 512 (512 B) | 0 | 0 | MTP head only; needed only beyond 2051 tokens |
| `blk.N.indexer.k_proj.weight` | 2048 x 128 | BF16 | 40 | 1 | 524288 (512 KiB) | 0 | 0 | MTP head only; needed only beyond 2051 tokens |
| `blk.N.indexer.q_norm.weight` | 128 | F32 | 40 | 1 | 512 (512 B) | 0 | 0 | MTP head only; needed only beyond 2051 tokens |
| `blk.N.indexer.q_proj.weight` | 2048 x 512 | BF16 | 40 | 1 | 2097152 (2.0 MiB) | 0 | 0 | MTP head only; needed only beyond 2051 tokens |
| `blk.N.nextn.eh_proj.weight` | 4096 x 2048 | Q4_K | 40 | 1 | 4718592 (4.5 MiB) | 0 | 0 | MTP head only |
| `blk.N.nextn.enorm.weight` | 2048 | F32 | 40 | 1 | 8192 (8.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.nextn.hc_head_down.weight` | 8192 x 256 | Q4_K | 40 | 1 | 1179648 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.nextn.hc_head_norm.weight` | 8192 | F32 | 40 | 1 | 32768 (32.0 KiB) | 0 | 0 | MTP head only |
| `blk.N.nextn.hc_head_up.weight` | 256 x 8192 | Q4_K | 40 | 1 | 1179648 (1.1 MiB) | 0 | 0 | MTP head only |
| `blk.N.nextn.hnorm.weight` | 8192 | F32 | 40 | 1 | 32768 (32.0 KiB) | 0 | 0 | MTP head only |

<!-- END GENERATED: roles -->

## 6. Decoder API (`src/quant/quant.hpp`)

```cpp
size_t block_elems(Type), block_bytes(Type); float bits_per_weight(Type); bool supported(Type);
void dequantize(Type, const uint8_t* src, float* dst, size_t n_elems);            // whole blocks, any alignment
void dequantize_rows(const gguf::Tensor&, uint64_t row0, uint64_t n_rows, float* dst);   // rows across all higher dims
```
`dequantize_rows` row index = `expert * rows + row` for `[K, rows, experts]`. The decoders are the reference for
`src/ref` and for every kernel parity test.
