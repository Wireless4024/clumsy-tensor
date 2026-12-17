# SIMD packets

Explicit-width SIMD packets hold working values, independently of Tensor storage formats.
Choose packet width and alignment for the target and use scalar tails for values
outside a complete packet.

## Surface

Public types are in `clumsy_compute::simd` and reexported at the crate root.

| Type | Physical bytes / value alignment | Availability |
|---|---:|---|
| `Simd128<T>` | 16 / 16 | Every supported compilation target |
| `Simd256<T>` | 32 / 32 | Host and WASM shader-donor builds; absent on NVPTX and AMDGPU |
| `Simd512<T>` | 64 / 64 | Host and WASM shader-donor builds; absent on NVPTX and AMDGPU |

Each has a private primitive `repr(simd)` backing containing 2/4/8 u64 values.
The public packet is transparent over that backing plus `PhantomData<T>`. The raw
SIMD field is never projected into. Standard portable SIMD containers, public
native-half types, and another packed-datatype family are not introduced.

The value alignment above does NOT require CPU source/destination buffers to
have the same alignment: use the unaligned or CPU auto memory methods. The
internal representation is compiler-sensitive nightly Rust, not a promised C ABI.

`ActiveSimd<T>` selects a concrete type at compile time:

| Compiled configuration | Default | `ACTIVE_SIMD_BYTES` |
|---|---|---:|
| NVPTX, AMDGPU | Simd128 | 16 |
| x86/x86-64 with avx512f | Simd512 | 64 |
| x86/x86-64 with avx2, without avx512f | Simd256 | 32 |
| Other supported CPU configuration | Simd128 | 16 |

Explicit Simd128 remains available even when the default is wider. This is not a
runtime feature query, a promise that every operation has a native instruction,
or a claim that the widest packet is fastest. Compiling common determines this
alias; a feature-enabled caller does not re-evaluate common's cfg conditions.
The arithmetic policy does not select packet width or change memory policy.
Packet arithmetic inherits its element leaves, including the portable half-FMA
Approx fallback and CUDA approximate division; see
[Arithmetic policy](arithmetic-policy.md).

Native NVPTX and AMDGPU targets also omit the built-in `VectorElement<32/64>`
implementations and `vector256/512` operation methods. Explicit packet declarations
share one internal width table. Traversal has a separate contract: native GPU
and `clumsy_spirv` mapping require only width-16 bounds, while the WASM shader
donor retains wider explicit declarations. CPU host builds keep all widths even
with HIP features enabled. This is
an API boundary, not a limit on LLVM's internal vectors or the GPU wave width.
`F16x2` remains a 32-bit packed value: `Simd128<F16>` contains eight halves and
`Simd128<F16x2>` contains four pairs. AMD packed arithmetic and capability gates
are described in [Narrow arithmetic](narrow-arithmetic.md#native-amd-types).

## Working-buffer contract

`VectorElement<const BYTES: usize>` supplies one associated `Buffer`, `VALUES`,
`LOGICAL_ELEMENTS`, and `splat_buffer`. `gather` constructs that input buffer;
`Mapped<U>` and `mapped` construct the same count of outputs even when U has a
different width, for the [scalar-first operator defaults](scalar-operations.md).
The concrete built-in Buffer is an array:

| Element / width | Buffer | Stored values | Logical scalar values |
|---|---|---:|---:|
| F32 / 16 | `[f32; 4]` | 4 | 4 |
| F16x2 / 16 | `[F16x2; 4]` | 4 | 8 |
| F16x2 / 64 | `[F16x2; 16]` | 16 | 32 |
| F4E2M1FN / 16 | `[F4E2M1FN; 16]` | 16 | 16 |
| F4E2M1FNx2 / 16 | `[F4E2M1FNx2; 16]` | 16 | 32 |

The 16 scalar formats other than U24, and all eight packed formats, have buffer layouts.
The default value operation is:

```text
packet -> whole-object byte copy -> typed Buffer
       -> compute IN PLACE -> whole-object byte copy -> new packet value
```

`from_buffer`/`into_buffer` use `copy_nonoverlapping<u8>` between disjoint locals and
MaybeUninit destinations. Every required byte is written before assume_init.
They do not call external load_auto/load_aligned: `[F16x2; 4]` is only 4-byte
aligned, whereas the packet value is 16-byte aligned. A source-level buffer does
not mandate a physical stack allocation or memcpy instruction after optimization.

No Default or zero-value capability is needed. `splat` repeats one entire stored
value; for a packed pair it repeats BOTH lanes. `map` and `map2` operate once per
stored value in order and use the same single output/in-place buffer. A separate
output buffer or cross-width conversion is not silently manufactured.

```rust
use clumsy_compute::{Simd128, F16x2, F8E4M3FNx2, Cast};
let pair = F16x2::from_bits(0x4000_3c00);
let packet = Simd128::<F16x2>::splat(pair);
let result = packet.map(|p| p.conv::<F8E4M3FNx2>().conv::<F16x2>());
assert_eq!(result.into_buffer().map(F16x2::to_bits), [0x4000_3c00; 4]);
```

A from_buffer call may require the explicit element type (`Simd128::<F16x2>`) or
an expected packet type: Rust cannot invert an arbitrary associated Buffer type.

### Bit-preserving splats

`Simd128/256/512::splat_bits(value)` is a const constructor that repeats the
complete stored representation. The existing `splat(value)` delegates to it,
including through `DenseBlock`. Signed zeros, signaling/quiet NaN bits, and mixed
packed lanes are not numerically converted or canonicalized. A byte-sized FP4
scalar stays a byte per value; an FP4 pair repeats both encoded nibbles.

```rust
use clumsy_compute::{Simd128, F16x2};
const P: Simd128<F16x2> = Simd128::splat_bits(F16x2::from_bits(0x8000_7c01));
assert_eq!(P.into_buffer().map(F16x2::to_bits), [0x8000_7c01; 4]);
```

The selected byte path is architecture-specific:

| Compilation target | Byte-splat implementation |
|---|---|
| x86/x86-64, 128-bit | SSE2 set1 intrinsic, further lowered for the enabled ISA |
| x86/x86-64, 256-bit | AVX set1 intrinsic, or repeated 128-bit value |
| x86/x86-64, 512-bit | AVX-512F set1 intrinsic, or repeated 256/128-bit value |
| NVPTX, 128-bit | Replicate into one u32, retain a four-u32 SIMD intermediate, then bit-copy the whole value |
| Other supported CPU target | Portable repeated-byte representation |

Packets use u64 backing. The 2/4/8-byte paths repeat an
equal-sized unsigned representation, preserving all original bits. Wider
downstream elements use a const whole-element byte-copy loop: they are neither
rejected nor truncated to a word. No Default, Scalar, or VectorBits bound is added.
The unsafe VectorElement layout contract remains the basis for these copies.

The x86 constructors use the installed nightly's `stdarch_const_x86` feature,
gated to x86/x86-64 only. They remain core-only operations, not std dependencies.
The GPU helper is pure Rust; no additional inline PTX or intrinsic binding was
introduced for splatting. `VectorElement::splat_buffer` remains available for
explicit buffer construction, but ordinary packet splatting does not need it.

## Representation safety and extensibility

VectorElement is an **unsafe implementation contract**, not a blanket over Copy.
It is open so a downstream-owned representation can declare its working array
without implementing Scalar. The contract requires a padding-free, pointer-free,
fully initialized element and exact array layout/slice behavior; see its rustdoc.
Violating that contract can invalidate the safe packet operations.

`VectorBits` is a separate unsafe marker for types that accept EVERY initialized
bit pattern. Only these types allow safe `from_words` and a reinterpretation
TARGET. Normal byte-sized FP4 lacks this marker because its upper nibble must be
zero. It still supports typed from_buffer/splat/map and unsafe memory access to
valid canonical scalar encodings. Packed FP4 uses every bit and supports raw import.

`into_words` returns native-endian u64 words in memory order. `reinterpret<U>`
preserves bytes, not numerical meaning or logical element counts. It is not a
CastImpl numerical conversion. There is no implicit vector-width-preserving
numeric cast that changes the number of values when element width changes.

## Computation and specialization

`DenseBlock` provides the buffer/value operations and generic map/map2 fallbacks.
The `vector_forward_ops!` macro in `clumsy-compute/src/simd.rs` follows Candle's
vector operator pattern: Add/Sub/Mul/Div/Rem, BitOr/BitAnd/BitXor,
Shl/Shr forward through map2; Not/Neg forward through map. Every implementation
requires only VectorElement for that width and the corresponding element operator
with `Output = T`. There is no element whitelist or additional operator-dispatch
trait. Shifts take a packet of same-type per-element counts, not a scalar count.

Integers and downstream-owned element types inherit their existing operations.
Overflow, zero-divisor and invalid-shift behavior stays with the element operator
and compilation settings; the packet does not substitute wrapping or saturation.
F32/F64 Add/Sub/Mul keep their ordinary floating rules. SIMD `/` forwards
`ops::Div::default()`: the full leaf unless `clumsy.math.div.policy` selects
Approx, or leaves the default to a `clumsy.math.policy` of Approx.
This adds no global reassociation or fusion permission. `div_full` and
`div_approx` on the packet are explicit; see [Division](division.md). Arithmetic does not promise
NaN payload/sign preservation.
F16x2 supplies its own arithmetic, documented in [Narrow arithmetic](narrow-arithmetic.md);
packets forward it. E8M0 still supplies no arithmetic. Assignment operators, Default,
mixed-element operations and output-type/width changes are not added.

Generic forwarding means a later native optimization cannot be a second overlapping
operator impl for a concrete packet. It belongs behind the common implementation
or in the executor. No specialization machinery is introduced speculatively.

`tests/simd_ops.rs` checks all eight integer types at all three widths, independent
operator bounds, downstream implementations and call order, signed arithmetic,
floating remainder/negation, and panic/results against scalar operators with
overflow checks explicitly enabled and disabled. Existing floating operator tests
continue to cover Add/Sub/Mul/Div.

Integer division/remainder can retain core panic helpers even in release builds.
A device consumer using them must perform the normal cdylib link, not assemble
pre-link `--emit=asm` output as if it were self-contained. The additional SM89
operator fixture was linked with `-C strip=debuginfo` before optimized assembly;
neither scalar checks nor packet implementations were removed to make it link.
See [Rust's NVPTX build workflow](https://doc.rust-lang.org/nightly/rustc/platform-support/nvptx64-nvidia-cuda.html).

The SM70 software F16x2 -> FP8x2 -> F16x2 loop retains one 16-byte local working
array. A separate by-value bitcast control reproduces its exact native instruction
and scheduling-control words; this is not extra overhead from pointer copying.
Forcing four explicit calls removes the frame but expands static instruction
slots from 208 to 736. The default loop is retained without a throughput claim.
SM89 native conversions and the simple load/copy/swap/Add cases are stack-free in
the executed fixtures. A source-level buffer is not a universal no-stack promise.

## Memory access

External IO is owned by `Memory<T>`, not `DenseBlock`. Packet load/store methods
accept `&impl Memory<T>`; there is no
bare-pointer packet interface. `Global::from(ptr)`
constructs a nonowning Copy handle; offset_elements/cast return positioned views.

CPU `Memory::load/store` use unaligned access when supported; GPU defaults are
aligned. Explicit aligned methods remain, and explicit unaligned methods exist
on every handle: native on CPU/AMDGPU and byte-exact emulation on NVPTX.
Direct packet `load/store` uses exact unaligned transfers under `clumsy_spirv`;
CPU/CUDA/HIP retain their memory policy. Explicit `load_aligned/store_aligned`
still require their stated alignment. For
byte-oriented or element-misaligned input, load through a u8 handle and
reinterpret the owned packet. `from_buffer`/`into_buffer` still operate on owned
values, independently of memory IO.

See [Memory handles](memory.md) for transfer validity, alignment, scratch ownership,
exact-copy tails and completion. Memory IO preserves the packet's representation.

## Indexed body and scalar tail

`Simd128::split_simd::<ALIGNED>(&memory, len)` (also on the CPU-wide packets)
returns two `SimdView` values: complete packets and remaining stored elements.
There is no head scan, skipped prefix or padding. `len` counts stored T values,
so one F16x2 is one element, not two half lanes. The invariant is
`body.len() * Packet::VALUES + tail.len() == len`.

```rust
use clumsy_compute::{Simd128, memory::Global};
#[repr(align(16))] struct Input([f32; 11]);
let input = Input(core::array::from_fn(|i| i as f32));
let memory = Global::from(&input.0);
let (body, tail) = unsafe { Simd128::split_simd::<true>(&memory, 11) };
let job = body.subslice(1..2); // Packet indices, suitable for a block's partition.
assert_eq!(unsafe { job.load(0) }.into_buffer(), [4.0, 5.0, 6.0, 7.0]);
assert_eq!(unsafe { tail.load(2) }, 10.0);
```

Both views provide len/is_empty, subslice, split_at, bounds-checked load and
load_unchecked. Random access does not consume earlier values. Nested/empty
partitions are permitted. These are read views, not iterators or payload slices;
output writes continue through Memory. No Index/Deref or mutable reference is
provided. Loading an item returns an owned value.

Construction requires a contiguous, nonwrapping extent of at most isize::MAX
bytes. ALIGNED=true requires the packet's own alignment (16/32/64 bytes);
ALIGNED=false adds no alignment beyond Memory::load, which uses unaligned IO
on capable CPU handles. NVPTX and AMDGPU reject false at compile time.
Empty construction needs no valid address. Construction performs no runtime
alignment scan, address query, bounds check against the backing, or load.

The view stores a borrowed handle plus start/count metadata. Construction and
partitioning copy only metadata. Each load offsets a Copy memory handle and
preserves its transfer alignment and address space. It retains no allocation
owner and performs no initialization tracking. Safe partitioning does not assert that
payload is initialized: each unsafe load independently requires valid, initialized,
race-free live storage. Scratch can therefore be rewritten between reads.

Body/tail views borrow their memory handle; they do not extend the lifetime of an
external allocation behind a nonowning handle. A view is not an actual &[Packet],
whose reference validity/aliasing contract is stronger. Reference contract:
<https://doc.rust-lang.org/core/slice/fn.from_raw_parts.html>.
