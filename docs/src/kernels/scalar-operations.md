# Scalar operations and traversal

Compute operation traits describe scalar inputs and outputs; traversal maps them
over valid memory/layouts. Use these contracts to extend numerical operations
without reproducing Tensor storage or backend dispatch.

## Value interfaces

- `UnaryOp<T>`: `scalar(&self, value)` plus packet defaults.
- `BinaryOp<T, R = T>`: `scalar(&self, lhs, rhs)` with an independently typed RHS; homogeneous packet defaults.
- `TernaryOp<T>`: `scalar(&self, lhs, multiplier, addend)` plus packet defaults.

Each declares `type Output: Copy`. Implementing scalar is sufficient. Ordinary
provided trait methods are used, not Rust specialization or virtual dispatch:

    vector512 -> two effective vector256 calls       CPU only
    vector256 -> two effective vector128 calls       CPU only
    vector128 -> scalar once for each stored T       CPU and GPU targets

The packet interface requires a homogeneous `BinaryOp<T>` implementation. A
separately typed uniform power exponent is captured in unary mapping instead of
converted to the storage dtype. Sqr/Cube and Powf/Powi are documented in
[Powers](powers.md); Tensor derivative support is described separately.

[Bound unary operations](unary-backward.md) supply `UAdd`, `USub`, `UMul`,
`UDiv`, `UPowf`, and `UPowi`, forwarding a captured RHS to the binary
arithmetic and packet methods. Tensor::apply retains owned configuration and records a
first-order gradient where the operation supplies one: an eligible UnaryBackward rule on CPU,
an exported backward kernel on CUDA and HIP, and for BF16 its backward kernels on every backend.

Any custom operation can override a width. A smaller-width override is inherited
by larger defaults. Overrides must preserve the per-element scalar numerical
contract; invocation counts and side effects are not a portable operation contract.
`&self` permits parameterized operations without requiring another interface.

Built-in ZST markers forward element traits: Add, Sub, Mul, BitAnd,
BitOr, BitXor, Shl, Shr, Not and Neg. Their generic implementations do not invent
mixed-type promotion or change integer overflow/division/shift behavior. The explicit
`BinaryOp<BF16, f32>` implementation for `Add` adds in F32 and rounds once to BF16.
Tensor dispatch does not reverse that signature; widen the BF16 operand explicitly
when an F32 result is required. A
customized operation uses its own operation type. Built-ins use controlled
method-level `min_specialization` for packet arithmetic and Div's numerical hooks;
this is not permission for arbitrary overlapping downstream implementations.

`Div(Policy, Rounding)` selects both fields once per launch. Default rounding
preserves dtype-native division; Ceil/Floor support integer quotients only.
The default accuracy policy is Full, and the bare floating leaves are source-level
choices, not extra stock kernel exports. See [Division](division.md) for rounding
and [Arithmetic policy](arithmetic-policy.md) for the policy,
backward guidance and validation limits.

`Fma` and `FusedMulAdd` share the dtype's working precision. For registered
decimals, both policies use [one final rounding](../features/clumsy-compute.md#fused-multiply-add),
including when the two constants are bound by `Affine`. F32/F64 use
`core::f32::math::mul_add` / `core::f64::math::mul_add` on the selected nightly,
with one rounding to the working format. No intermediate multiply rounding,
F32/F64 approximate leaf, flush-to-zero request, or implicit backward rule is added.
Targets lacking hardware FMA may use compiler/runtime math support. NaN payloads
and signs are not a cross-platform arithmetic guarantee.

`Fma(Policy::Approx)` makes the portable F16 fallback use F32 rather than F64;
native half FMA and BF16's F32-working rule do not depend on that fallback choice. Packed/FP8 operations inherit the
half fallback they invoke. See [Narrow arithmetic](narrow-arithmetic.md) for the explicit rounding tradeoff.

Narrow working precision and rounding are specified in [Narrow arithmetic](narrow-arithmetic.md).
F16/BF16/FP8 implement Add/Sub/Mul/Div/Neg and FusedMulAdd; the
generic markers and their explicit overrides use those value implementations. FP4 arithmetic
and E8M0 scale arithmetic are not supplied. Packed SWAR values use their own lane rules.

## Destination-writing scalar operations

All three traits also provide `unsafe scalar_into(inputs..., output, scratch)`.
Inputs are typed `Memory` handles; output is writable `Memory<Self::Output>` and
scratch is `Memory<Self::Scratch, Access = ReadWrite>`. The method returns `()`.
Binary operations retain their independent RHS type. `MemoryValue` bounds apply
to this transport method, not to the entire operation trait: ordinary Copy-only
scalar implementations remain valid.

The default loads inputs and stores the result. Zero-sized scratch calls `scalar`,
including scalar-only specializations of built-in markers. Nonempty scratch
calls `scalar_with_scratch` with the supplied workspace.
This default supports scalar-only operations and FloatExpansion scratch
overrides. A memory-owned operation
overrides `scalar_into` and accesses its operands, working fields and destination
through `Memory` IO. `Identity` uses bounded `Memory::copy_to` transfers, including
for DECIMAL128/512, without constructing a decimal value.

For a memory-owned implementation, `scalar` can explicitly call
`self.scalar_from_into(inputs...)`. That adapter supplies locally backed inputs,
uninitialized output and scratch. `scalar_from_into_with_scratch` instead retains
caller-provided scratch and supplies only local inputs/output; it can implement
that operation's `scalar_with_scratch` override. Both require a real
`scalar_into` override before forwarding, avoiding recursive defaults. Local
values satisfy Memory's extra 16-byte transfer-alignment requirement.

Scratch is a complete workspace layout, with no Copy, Default or MemoryValue
requirement. Inputs are initialized and read-only in behavior. Output may start
uninitialized. Inputs may overlap each other; output and scratch must be disjoint
from the inputs and each other. Each evaluation initializes scratch before
reading it, including after reuse. Successful return initializes the output.
All address-space, lifetime, extent and transfer-alignment requirements remain
the caller's responsibility.

`RawTensor::{map_into,map2_into,map3_into}` retain the named operation and reuse
external scratch over one worker's sequential scalar evaluations. Existing
adaptive mapper scalar leaves and scalar arity entry helpers also call the hook,
using local scratch. Packet overrides and their scheduling remain independent.
The deferred binary traversal methods accept named BinaryOp implementations as
well as scalar closures, so they retain destination-writing overrides.

This interface controls value transport and workspace ownership. Collective
participation and barriers require an explicit execution owner, as described
for the decimal APIs below.

### Decimal workspaces and errors

BigDecimal Add/Sub/Mul implement the destination-writing hook. Their inherent
Memory APIs expose the same arithmetic directly:

| Operation | Methods |
| --- | --- |
| Exact arithmetic | `exact_add_into`, `exact_sub_into`, `exact_mul_into` |
| Context-rounded arithmetic | `add_with_context_into`, `sub_with_context_into`, `mul_with_context_into` |
| Explicit scale and rounding | `rescale_into` |

Each context method rounds its result once to the supplied `MathContext`.
Arithmetic retains canonical zero and trailing-zero normalization; rescale
preserves the requested scale, including for zero. All rounding modes and
coefficient/scale overflow rules follow the
[BigDecimal numerical contract](../development/bigdecimal-scientific.md#numerical-contract).

`DecimalScratch<N, PAD = 0>` contains three reusable banks, each with `4*N`
logical U32 words for scale alignment, products and rounding guards. Each bank
starts at a 16-byte-aligned address. Optional padding affects physical storage
only: it does not widen the stored coefficient, move its sign bit, or increase
precision. Use `BANK_LIMBS` and `BYTES` for stride and allocation size because
alignment can add padding beyond `PAD`. `padding_for` computes optional padding
for a power-of-two word multiple.

| Coefficient limbs N | Logical words per bank | Default scratch bytes |
| --- | ---: | ---: |
| 3 / DECIMAL128 | 12 | 144 |
| 15 / DECIMAL512 | 60 | 720 |
| 33 / internal work shape | 132 | 1,584 |

The disjoint-storage and initialized-input requirements above apply. Scratch is
exclusive to one evaluation and may start uninitialized or dirty; each call
initializes its banks, including physical padding. A returned `DecimalError`
leaves the destination unchanged. Field-wise IO supports I32 and I64 scales at
their actual field offsets, including alignment gaps. It does not require a
padded decimal struct to implement `MemoryValue` as a whole.

### Explicit cooperative decimal execution

BigDecimal also exposes `exact_add_cooperative_into`,
`exact_sub_cooperative_into`, and `exact_mul_cooperative_into`, with
`add_with_context_cooperative_into`, `sub_with_context_cooperative_into`, and
`mul_with_context_cooperative_into` for context rounding. `rescale_cooperative_into`
uses an explicit target scale and rounding mode. They reuse `DecimalScratch`
and the same numerical, aliasing and destination-on-error contracts.

One complete matching native group must call convergently with common input,
output and scratch views and common configuration. Each participant receives
the same status, and stores are published on return. See
[Subgroup collectives](subgroup.md) for execution-width and participation requirements.
CPU execution makes one call for the whole logical group; it simulates the lane
algorithm without creating worker threads.

Cooperative Add/Sub/Mul distribute setup, scale alignment and integer
arithmetic. Rounding, normalization and final storage run once on lane zero;
rescale reduction and rounding also use one owner. These APIs do not provide
cooperative general division. Ordinary Tensor execution still uses its scalar
operation owners; invoking a full-group collective from an ordinary per-element
scalar traversal would violate the participation contract.

The standalone cooperative-decimal fixtures cover CUDA sm_89 and HIP gfx1201
wave32. These explicit low-level experiments are not Tensor family exports:
the CUDA/HIP family catalogues contain no decimal kernels.
That coverage does not qualify wave64 decimal execution. Performance
comparisons need a grouped-scalar control with the same launch geometry and
scratch layout before attributing a gain to cooperative arithmetic itself.

### Shared decimal finishing

Banks larger than 16 logical U32 words use significant-limb digit counting and
nine-digit discarded-digit chunks. The choice uses the original logical bank
capacity, regardless of physical padding. Small banks retain fixed loops because
dynamic bounds and unconditional chunking regressed their native memory/register
behavior.

Digit counting skips known-zero high words and leaves its consumed probe bank
zero. Discard removes groups with division by 1,000,000,000, then handles the
last one through nine digits with division by ten. This preserves the guard
digit, incoming and accumulated sticky bits, retained parity, rounding carry,
and total scale adjustment. In-place normalization retains a division-by-ten
quotient only when the remainder is zero; otherwise it restores `10*q + r` in
the same bank.

The value-returning arithmetic and widened gamma/zeta interval calculations
share this finisher, so it also applies inside a DECIMAL128 special function
using wider working banks. Division's final rounding reaches it; division
preparation and quotient generation retain their separate implementation.
The finisher needs no additional scratch bank, coefficient-sized temporary or
synchronization phase.

## Mapped outputs

`VectorElement<BYTES>` includes `Mapped<U>`, `mapped(f)`, and `gather(f)` for
its ordinary input buffer. The buffer representation remains shared.

`Mapped<U>` has exactly the number of stored input values, independent of U's
byte width. Thus a 128-bit input holding four F32 values can return four U8
comparison results, or four I2x16 words can multiply into four I4x16 words.
Neither silently becomes a same-byte-width output packet. CPU stores split the
result into suitable output packets and scalar residuals without overreading.
Downstream VectorElement implementations must provide these array members;
the unsafe trait documentation states the layout/count/call-order obligations.
Mapped outputs are typed values, not permission to reinterpret arbitrary bytes.

## Shared element-offset projection

`element::{offsets, offsets_unchecked}` maps one full-domain row-major index to
multiple operand offsets. Pass an existing `Layout` for dimensions and a callback
returning one element stride per operand. Arity is inferred from that array:

```rust
use clumsy_compute::{Strided, Layout, element::offsets};
let lhs = Strided::new([2, 3], [5, 1]);
let rhs = Strided::new([2, 3], [0, 1]);
assert_eq!(offsets(5, &lhs, |axis| [lhs.stride(axis), rhs.stride(axis)]), Some([7, 2]));
```

Coordinates are decoded once for all operands. The leading coordinate uses the
remaining quotient rather than another division/remainder. Fixed rank stays
fixed; runtime layouts borrow their existing U32/U64/usize axes without creating
a coordinate array. Returned offsets count stored elements for `Memory::offset_elements`.
Use zero strides for broadcasts already prepared to the common logical shape.

`offsets` returns None for invalid metadata/count, empty domains, invalid indices
or shape/selected-offset arithmetic overflow. Rank zero has only index zero and
returns zero offsets. These checks do not depend on features. They validate the
selected numbers, not full allocation spans or aliasing. `offsets_unchecked`
skips these checks after the caller establishes its documented preconditions;
it adds no assertions or shape scan inside the kernel. Neither helper performs
shape broadcasting, layout normalization, storage access, or kernel selection.

The shared CPU/GPU test consumer in `tests/common/element_offsets.rs` composes
this with Memory, Add and execution primitives. The projection owner is
`clumsy-compute/src/element/offset.rs`. Reference algorithms are
`pointer_cursor.rs::TensorCursor::offsets` and `lib.rs::strided_index`.

Reproduce with `cargo test -p clumsy-compute --all-features --test element_offsets`,
`python3 tools/build-element-offsets.py generic native sm_70 sm_89`, and
`tools/check-element-offsets-cuda.cpp` (same driver build flags as below).
Before the script's CUDA targets, prepare its shared
[flag query](build-configuration.md#device-compiler-flags) once with
`cargo build --release --locked -p xtask --target-dir target`.

## Contiguous CPU execution

`RawTensor::{map,map2,map3}` apply operations to borrowed memory views. For a
contiguous run, wrap each existing typed Memory handle in a `Contiguous` layout
with the stored-element count. Input shapes and the output element count must
agree. Mapping selects the operation's configuration once before traversal and
allocates nothing. Output is disjoint from inputs; inputs may alias. All accesses
remain subject to the documented unsafe lifetime/extent/validity and access rules.
These mapping APIs are shared across backends; CUDA and HIP operations expose
only 128-bit packet methods.

The loop starts at ACTIVE_SIMD_BYTES: 64 on AVX-512F, 32 on AVX2, otherwise 16.
It processes complete packets, then smaller remaining packets, then scalar.
It does not choose 512 merely because the compiler can represent a 512-bit value.
CPU auto memory accesses tolerate weaker packet alignment, as do CPU
split_simd views with ALIGNED=false.

Example (also covered in tests):

```rust
use clumsy_compute::{Contiguous, RawTensor, memory::Global, ops::Add};

let lhs = [1.0f32; 31];
let rhs = [2.0f32; 31];
let mut output = [0.0f32; 31];
let layout = Contiguous::new(lhs.len());
let lhs_view = RawTensor::new(Global::from(&lhs), layout);
let rhs_view = RawTensor::new(Global::from(&rhs), layout);
let output_view = RawTensor::new(Global::from(&mut output), layout);

unsafe {
    lhs_view.map2(&rhs_view, &output_view, &Add);
}
assert_eq!(output, [3.0; 31]);
```

No masked overread, alignment peeling, runtime CPU-feature query or output
initialization shortcut is used. Memory handles are nonowning Copy cursors;
CPU callers retain their backing arrays and initialize each input before access.
Each output store writes the corresponding value without reading its old contents.
