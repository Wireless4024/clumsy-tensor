# Existing Clumsy kernels through linked LLVM SPIR-V

This crate is a shader donor for selected data, unary, binary, ternary, NN and reduce
families. Each `#[kernel]` already exports a zero-argument shader entry under
its own name and decodes a typed argument packet through
[`clumsy_compute::shader_arg`](../../clumsy-compute/src/shader_arg.rs); this crate links
the families with the entries its Cargo features select. Their compute bodies,
`Global` handles and traversal remain shared with the other backends. A few
primitive entries are written by hand here.

The builder discovers eligible generated wrappers unless `--entry` supplies a
diagnostic filter. Primitive entries written by hand require that explicit
filter. Fixed family workgroups come from their source declarations; this
example's raw cooperative diagnostics still use the geometry documented below.

The artifact builder compiles the crate and its dependencies with
`--cfg clumsy_spirv` using the WASM32 LLVM donor, links the LLVM modules, and
inlines/scalarizes the arguments before changing target data layout. It lowers
the resource-root markers to SPIR-V storage address spaces. Native host argument
struct bytes and pointer addresses are never uploaded as shader parameters.
The custom cfg is a compilation setting for the entire donor dependency graph;
enabling it on this crate alone is insufficient.

LLVM IR retains O3 optimization. The SPIR-V encoder uses `llc -O0` to preserve
merge-instruction placement, followed by the required `spirv-opt -O` and strict
SPIR-V validation. Loops without a
control-flow exit are rejected before encoding. These are build requirements,
not performance measurements. Naga validation of the emitted WGSL is not one:
it decides whether an entry keeps a translation. Hardware tests identify whether
they load that WGSL translation or a native SPIR-V record.

## Entry catalogue

The family entries take one storage binding per `Global` field in field order
and the packet's host bytes, written by `ShaderArg::encode`, in the next binding:

| Shader entry | Packet | Bindings |
| --- | --- | --- |
| `clumsy_copy_u32` | `CopyArgs<u32>` | source 0, output 1, packet 2 |
| `clumsy_copy_u32_inline` | `CopyArgs<u32, Axes<2, 4>>` | source 0, output 1, packet 2 |
| `clumsy_copy_u8` | `CopyArgs<u8>` | source 0, output 1, packet 2 |
| `clumsy_copy_u8_inline` | `CopyArgs<u8, Axes<2, 4>>` | source 0, output 1, packet 2 |
| `clumsy_fill_u32` | `FillArgs<u32>` | output 0, packet 1 |
| `clumsy_{tanh,sigmoid,silu,powi,elu,erf,normcdf}_f32_contiguous` | `UnaryArgs<f32, P>` with `Tanh`, `Sigmoid`, `Silu`, `u32`, `f32`, `()`, `()` | input 0, output 1, packet 2 |
| `clumsy_add_f32_contiguous` | `BinaryArgs<f32, f32, Add>` | LHS 0, RHS 1, output 2, packet 3 |
| `clumsy_matmul_bf16_f32_inline` | `InlineMatmulArgs<BF16>` | LHS 0, RHS 1, output 2, packet 3 |
| `clumsy_rmsnorm_{f32,bf16}_workgroup` | `RmsNormArgs<T, f32>` | source 0, weight 1, output 2, packet 3 |
| `clumsy_sum_all_f32_inline` | `FullSumArgs<f32, InlineAxes>` | source 0, output 1, packet 2 |

The primitive entries written here use the [binding and packet
contract](#binding-and-packet-contract) below:

| Shader entry | Qualifies |
| --- | --- |
| `clumsy_spirv_copy_u32_from_end`, `clumsy_spirv_copy_u8_from_end` | Storage accesses before their roots |
| `clumsy_spirv_shift_right_i32`, `clumsy_spirv_shift_right_i64`, `clumsy_spirv_signed_ops_i32` | Signed integer operations; I64 shifts use the ordinary source in software/native records |
| `clumsy_spirv_remainder_i64` | Signed I64 remainder, with zero for an undefined input pair |
| `clumsy_spirv_divrem_i64_u64` | Full-width signed/unsigned division and remainder in software/native records |
| `clumsy_spirv_copy_u32_unaligned` | Unaligned U32 loads and stores |
| `clumsy_spirv_copy_storage` | Ordinary 1–16-byte copies through branch-defined selected resource views |
| `clumsy_spirv_copy_prefix_workgroup` | Exact prefix/zero-fill copies into uninitialized workgroup slots, then peer publication |
| `clumsy_spirv_private_arrays` | Ordinary byte/half-word constructors and stateful callback order |
| `clumsy_spirv_butterfly_sum_f32` | Workgroup memory and the workgroup barrier |
| `clumsy_spirv_relay_u32` | Workgroup reads after a barrier |
| `clumsy_spirv_walk_u32` | A workgroup index whose bound the entry states |
| `clumsy_spirv_mirror_packed_u32` | Packed workgroup memory |
| `clumsy_spirv_tally_atomic_u32` | Atomic operations |
| `clumsy_spirv_extrema_atomic_i32` | Native signed atomic Min/Max; no WGSL translation |
| `clumsy_spirv_subgroup_exchange_u32` | Logical subgroup operations on hardware subgroups and through workgroup memory |
| `clumsy_spirv_workgroup_workers_u32` | `workgroup::Workgroup` workers and a `WorkgroupValue` |

The inline copies take their geometry from the packet's axes; the native tests
use stride two, so output element `i` receives input element `2*i`. Decoding
adds no copy, fill, activation or binary algorithm.

The RMSNorm entries need `256,1,1`, rows of at least 128 values and fewer
than 2^31 values in all. Their grid may be smaller than the row count.
The inline F32 sum declares `512,1,1`. Its active `work_items` count must
be a power of two from 1 to 512. Dense rank-zero input of at least 128
values may set `vectorize = 1` with at least four work-items. The final pass sets
`vectorize = 0`, `parts = 1` and `rank = 0`.

The additional `clumsy_spirv_copy_u32_unaligned` entry is a memory primitive
qualification. It uses `Global<u8>` views, `Memory::load_unaligned::<u32>` and
`Memory::store_unaligned` to transfer contiguous four-byte records. Its loop
uses the existing linear execution coordinates. This exercises cross-word
loads and masked stores at dynamic byte origins, including distinct records
written by different invocations that share a boundary word. It is separate
from the existing family-entry reuse checks. A native CPU test calls the
same inline primitive helper.

`clumsy_spirv_butterfly_sum_f32` qualifies workgroup memory and the workgroup
barrier. One workgroup owns one 64-value F32 row of the input and writes its
sum to the output element with the row's index. Each invocation publishes its
partial sum with `shared_memory!`, waits at `workgroup::barrier()` and adds the
partner whose index differs in the round's bit, widest distance first. Six
rounds leave the row total in every invocation; positions past `len` add zero.
The pairing order is that of an XOR-shuffle reduction, so the total is a
defined bit pattern and not merely close to a sequential sum.

`clumsy_spirv_relay_u32` qualifies reading workgroup memory again after a
barrier. One workgroup owns one U32 seed of the input and 64 output words.
Lane zero publishes the seed in a one-word `shared_memory!` slot. In each of
the rounds that metadata word 4 counts, every lane reads the slot and folds it
into its own digest, then one lane, which changes with the round, replaces the
word with one derived from what it read. Barriers separate the reads from the
write and the write from the next reads, so every lane of a row writes the
same digest. A lane that kept an earlier load would write a different one.

`clumsy_spirv_walk_u32` qualifies `memory::bounded`. Every invocation
publishes its input value, and after the barrier it starts at its own lane
and adds the value it finds `step` lanes on, wrapping at the workgroup's size,
for each of the rounds metadata word 4 counts. The position is carried around
that loop and wrapped with a comparison. `bounded(position, 64)` preserves
the optional range hint through optimization; ordinary valid accesses also
lower without it. A position past `len` publishes zero.

`clumsy_spirv_mirror_packed_u32` qualifies packed workgroup memory. Every
invocation stores the low byte of its input value, the next sixteen bits and
the whole value at an odd byte offset in three `shared_memory!` declarations,
so neighboring lanes write different bytes of the same words and each U32 spans
two of them. After the barrier it loads what the opposite lane of its row
stored and writes those three values as output words `3*i`, `3*i+1` and
`3*i+2`. A position past `len` stores zero.

`clumsy_spirv_tally_atomic_u32` qualifies the atomic operations. Output words
0 to 6 belong to the whole dispatch: every invocation with an input value
folds it in with Add, Sub, Or, And, Xor, Max and Min, so their final contents
do not depend on how invocations interleave. A workgroup word that lane zero
stores plainly sums the row's values between two barriers. Each invocation
then exchanges output word `8+2*i` for its value, and atomically loads and
stores word `9+2*i`, which receives its old contents, what the exchange
returned and the row's sum. The output holds `8 + 2*len` initialized words.

`clumsy_spirv_extrema_atomic_i32` folds all input I32 values into two output
words initialized to `i32::MAX` and `i32::MIN`. The first receives the minimum,
the second the maximum. All accesses to those words are atomic during dispatch.
`clumsy_spirv_remainder_i64` reads one I64 from input and RHS for each output
I64; all three byte origins must be aligned to eight bytes. It uses Rust's
checked remainder, writing zero for division by zero or `i64::MIN % -1`.

`clumsy_spirv_divrem_i64_u64` reads the same aligned U64 input and RHS layout.
For each pair it writes four U64 values: unsigned quotient and remainder,
then signed quotient and remainder represented by their bits. Each operation
uses Rust's checked form and writes zero for an undefined pair. Output contains
`4 * len` values, so `len` is limited to `MAX_ELEMENTS / 4`.

No workgroup entry has a CPU form: `shared_memory!` is a device declaration.

`clumsy_spirv_subgroup_exchange_u32` qualifies `SubgroupValue` in a shader.
Each group of 32 consecutive invocations forms one logical subgroup. It reads
32 U32 values and writes fifteen words for each lane: the lane number, shuffles
by XOR, by index, down and up (within 16-lane halves), a ballot, a shuffle-tree
sum, the wrapping sum, the maximum, the XOR of the lane's half, the lanes
whose values share two low bits, the half's votes with its elected first
lane, an exchange among the even lanes alone, and a sum and a match over
the first eight lanes if the first value is odd or all 32 otherwise.
The first record uses [hardware subgroup operations](../../docs/src/backends/spirv.md#logical-and-hardware-subgroups);
the second exchanges through workgroup memory. A logical subgroup past the
last full group of inputs holds no values, but every invocation still reaches
every collective as the second record requires.

`clumsy_spirv_workgroup_workers_u32` qualifies `workgroup::Workgroup` and `WorkgroupValue`
in a shader. One workgroup of 64 invocations owns one row of 64 U32 values,
and packet word 4 names how many of its first invocations are workers: a
power of two up to 64. Each worker writes its index and coordinates, its
neighbour's value by a shuffle down, and the mirrored worker's value through
workgroup memory. With 32 or 64 workers, each also writes its logical subgroup's
sum, and the first subgroup writes the sum of all workers. Every invocation
writes the sixth word: its logical subgroup's maximum XOR the subgroup index,
held in a `WorkgroupValue`. Inactive invocations write only that word and still
reach every collective and barrier. Both records use the same mechanisms as
the subgroup exchange entry.

## Binding and packet contract

All bindings use descriptor set 0. Supply separate buffers for input, RHS and
output; input/RHS may share read-only data. Their physical storage consists of
U32 words even for the byte-copy and unaligned-U32 entries. `buffer` preserves
read-only storage declarations, including ordinary word loads for packed and
unaligned input. `buffer_mut` produces writable storage with atomic masked stores
where neighboring invocations share a physical word. A binding must use one
access mode throughout its shader; conflicting declarations and stores through
read-only roots are rejected by the typed LLVM pass. The build receipt reflects
the emitted binding access modes. The tests check these declarations and read
back inputs and metadata to verify that their contents remain unchanged.

| Binding | Contents |
| --- | --- |
| 0 | Read-only input or binary LHS |
| 1 | Read-only binary RHS or alternate source for `clumsy_spirv_copy_storage` |
| 2 | Writable output |
| 3 | Immutable metadata, five initialized U32 words |

| Metadata word | Meaning |
| --- | --- |
| 0 | Logical element count |
| 1 | Input/LHS byte offset within binding 0 |
| 2 | RHS byte offset within binding 1 |
| 3 | Output byte offset within binding 2 |
| 4 | Entry-specific control word, as below; initialize to zero for entries that do not use it |

| Primitive entry | Metadata word 4 |
| --- | --- |
| `clumsy_spirv_workgroup_workers_u32` | Active worker count: a power of two from 1 through 64. Any other value, including zero, returns without writing. |
| `clumsy_spirv_relay_u32` | Round count (0–256) |
| `clumsy_spirv_walk_u32` | Step in the low eight bits, round count (0–256) above them |
| `clumsy_spirv_copy_storage` | Width in bytes (1–16) in bits 0–4; bit 8 selects binding 1 instead of 0 |
| `clumsy_spirv_copy_prefix_workgroup` | Valid bytes (0–16) in bits 0–4; advisory prefetch hint in bits 8–9 |
| `clumsy_spirv_u24_roundtrip` | U32 XOR operand |
| `clumsy_spirv_private_arrays` | Bytes (zero) or half-words (nonzero) |

These bindings and words apply to the primitive entries. For example,
`[17, 4, 0, 12, 0]` copies 17 elements starting at input byte 4 into output
byte 12. The from-end byte copy and unaligned-U32 entries also accept packets such as
`[17, 1, 0, 3, 0]`. The latter copies 17 contiguous four-byte records, totaling
68 payload bytes. For `clumsy_spirv_workgroup_workers_u32`, `[64, 0, 0, 0, 32]`
selects 32 workers in a 64-invocation workgroup. All 64 invocations participate
in the collectives, and the output needs room for 384 U32 words.

The primitive entries deliberately accept a bounded low-32-bit packet:

- `len <= 0x07ff_ffff` and each byte offset is at most `0x3fff_fffc`.
- Offsets must be multiples of four for the U32/F32 primitive entries. The
  from-end byte copy and the unaligned-U32 entry accept every byte residue.
  Set unused offset fields to zero.
- The largest admitted origin plus an eight-byte-per-element span fits
  `i32::MAX`, so the shader's 32-bit byte arithmetic never wraps.
  `clumsy_spirv_copy_storage` and `clumsy_spirv_copy_prefix_workgroup` limit
  `len` to `MAX_ELEMENTS / 2` for their sixteen-byte maximum. The prefix entry
  requires 16-byte origins and 64 invocations per workgroup. Launch at least
  `len.div_ceil(64)` workgroups; each active lane writes the opposite lane's
  copied prefix and zero suffix, or all zeros when that peer is past `len`.
  `clumsy_spirv_u24_roundtrip` reads consecutive three-byte U24 values,
  XORs their U32 value with packet word four and stores the low 24 bits.
  `clumsy_spirv_private_arrays` reads one U32 seed and writes four U32 results
  per element: value checksum, final callback state, visit count and index-order
  checksum. Its length limit is also `MAX_ELEMENTS / 2`.
- An invalid count, origin or alignment returns without writing. The family
  entries instead reject what the shader argument format cannot represent (see
  `clumsy_compute::shader_arg`). Neither is host-side validation: the host must reject invalid packets
  and check actual allocation extents before dispatch.
- Nonempty contiguous buffers contain `len` elements after their origins.
  Stride-two input contains at least `2*(len-1)+1` elements. Empty work touches
  no payload; the metadata remains valid and readable.
- Round every buffer allocation up to U32 storage words. Initialize all bytes
  in every accessed physical word, including destination padding. Output words
  are writable, and input/output do not share physical words.
- Different invocations may access disjoint bytes in one writable output word.
  Packed loads use atomic word reads; partial stores use separate atomic AND/OR
  updates, since a plain non-atomic load/modify/store would lose neighboring
  writes. No invocation may read or write bytes another invocation is storing.
  A whole-word access overlaps all four bytes.
- The two `_from_end` copies place each root just after its span and address
  every value before it. Each binding must extend past its span, so the root
  stays inside it.
- The I32 shift entry reads `len` I32 values and writes each shifted right by
  its index modulo 32, keeping the sign; its origins must be multiples of four.
- The signed-operations entry reads `len` I32 values each from input and RHS
  and writes eight I32 results per element, `8*len` in all, so `len` is at most
  `0x00ff_ffff`. Per element, it writes:
  - the quotient of input by RHS and the remainder of RHS by input, zero where
    either is undefined;
  - minimum, maximum and wrapping absolute value;
  - the F32 bits of the input with its low byte cleared;
  - the saturating I32 of the RHS bits read as F32;
  - that F32 truncated where its magnitude is below 10^9, zero elsewhere.

  Its origins must be multiples of four.
- The butterfly, relay, walk and packed-mirror entries need workgroup size
  `64,1,1` and `len.div_ceil(64)` workgroups; a build with another size returns
  without writing. The butterfly output holds one F32 per row. The relay input
  holds one U32 seed per row and its output holds `len` U32 values.
  The walk input and output hold `len` U32 values and its step is taken modulo 64. The
  packed-mirror input holds `len` U32 values and its output `3*len`. A workgroup past the last row returns without writing.
- The matrix product declares workgroup size `256,1,1` for its tiled
  worker. Its three views hold BF16 values
  and `admit_inline` counts the invocations of a launch. A smaller grid still
  writes every element, since either of its workers strides over its work.
- The subgroup exchange entry needs a workgroup width that is a multiple of 32; a build
  with another width returns without writing. Its input holds `len` U32
  values and its output `15*len` U32 words; the values past the last whole
  logical subgroup, and their output words, are left alone. It uses bindings 0, 2 and 3.
  The module reaches the driver as built, so a bind group layout for it names
  binding 1 as well: WGPU numbers a Vulkan layout's entries densely.
- The workgroup workers entry needs `64,1,1`, `len` U32 inputs and room for
  `6*len` U32 output words. It ignores incomplete rows.
- Dispatch in one dimension: workgroup and grid Y/Z dimensions are one.
  Use the size in the entry's receipt. The builder defaults to `64,1,1`
  for entries without a source-owned shape. Its build profile allows up to
  1024 invocations, X/Y at most 1024 and Z at most 64. The device must
  support the selected size.
- Executed dispatch counts are `1..=65535` on each axis, using the
  [WebGPU core-default dispatch limit](https://www.w3.org/TR/webgpu/#dom-supported-limits-maxcomputeworkgroupsperdimension).
  Entry glue checks this range before calling Rust and returns for an invalid
  grid. The host must reject out-of-profile grids, including higher raw Vulkan
  limits, and still validate every buffer extent. The shared kernel traversal
  handles grid-stride work within this contract; empty work may be skipped.

These bounds describe the example transport. The original argument fields keep
their existing types, including U64 lengths; this does not change native host,
CUDA or HIP argument layouts. Arbitrary native addresses are outside this example.

## Shader numerical contract

The shader backend uses native shader math. The tanh entry constructs the
existing `Tanh` operation, whose shader leaf is forwarded to SPIR-V/WGSL native
`tanh`. Validation compares it with a native WGSL tanh reference on the same
device. The sigmoid and SiLU entries carry both variants; Accurate evaluates
its F32 formula with the selected native exponential and is checked against
an independent formula on the same GPU, including its tails. CPU/MPFR ULP
differences are diagnostics. F64 entries keep their own precision and require
Float64. Shaders apply no synthetic positive underflow floor. A NaN input gives a NaN in the first record of either
entry on a driver that honors its declaration that floats keep NaNs; the
portable record and the WGSL translation leave that answer to the driver. The
powi entry keeps the CPU's multiplication order on the tested device and is
checked bit for bit outside the subnormal range; the ELU entry is checked
against F64 `expm1`, and a flushed subnormal input returns unchanged.
CPU/CUDA/HIP polynomial, tail or bit-identity policies are not imposed on this
shader path.

The default `--int64 software` build carries ordinary wide values through U32
words. With `--int64 native`, an entry can also retain a native Int64 record
ahead of its software fallback. Its U24 reconstruction companion needs
no optional capabilities. Dependency source support by itself does not make a
capability available in a selected shader:
the [entry records](../../docs/src/backends/spirv.md#entry-records) state what
the builder lowers. `SubgroupValue::sync`,
compare-exchange, eight-byte atomics and external pointer-valued stride
metadata need their own lowering support before they can be selected.
