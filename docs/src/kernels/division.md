# Division and reciprocal

Use the operation's division policy to choose a numerical contract. Backend
eligibility is checked separately from arithmetic selection.

## Bare arithmetic and default operators

```rust
use clumsy_compute::{Division, F16, Simd128, ops::{BinaryOp, Div, Policy, Rounding}};

let a = F16::from_f32(3.0);
let b = F16::from_f32(2.0);
let full = a / b;                  // owned narrow `/` is div_full
let accurate = a.div_full(b);      // always full
let approximate = a.div_approx(b); // the target's approximate leaf; full where none exists
let packet = Simd128::splat(a).div_full(Simd128::splat(b));
let selected = Div(Policy::Approx, Rounding::Default).scalar(3.0f32, 2.0);
let default = Div::default().scalar(3.0f32, 2.0); // Policy::Full
```

`Division` covers F32/F64, F16/BF16, both FP8 formats, their pair/quad
values and SIMD128 (SIMD256/512 on CPU). Packed values retain lane order. CPU,
HIP and F64 have no approximate leaf here: approximate falls back to full. No
F64-to-F32 narrowing, CPU reciprocal approximation, reassociation, or FTZ is
introduced.

Rust's primitive `f32 / f32` cannot be replaced by a library. Use `ops::Div`
with a policy, or the bare leaves. Owned narrow `/` is full. SIMD `/` uses
`ops::Div::default()`, so it follows `clumsy.math.div.policy` and `clumsy.math.policy`. Integer
and downstream custom-output default operators keep their own value rules.
Import `Division` to use the bare value methods.

## The Div operation, policy and rounding

`ops::Div(Policy, Rounding)` is the operation every stock kernel exports. `Policy::Full`,
the default, selects `div_full`; `Policy::Approx` selects `div_approx`. The
floating implementations specialise `scalar` and the hardware-gated FP8 packet
path to those leaves, independently of rounding.

`Rounding::Default` preserves each dtype's division semantics: integer quotients
round toward zero; floats use the selected accuracy leaf; custom types, including
BigDecimal, keep `core::ops::Div`. `Approx` follows the target leaf's error contract,
not a correct-rounding guarantee.

`Rounding::Ceil` and `Rounding::Floor` select integer quotients toward positive
and negative infinity. Primitive integers and BigInteger/UBigInteger support
both modes under either policy. Big integers delegate to their `div_ceil` and
`div_floor` methods, retaining zero-divisor panics and signed `MIN / -1` wrapping.
Primitive integers retain their native division overflow rules.

```rust
use clumsy_compute::{BigInteger, ops::{BinaryOp, Div, Policy, Rounding}};
let a = BigInteger::<4>::from(-7);
let b = BigInteger::from(3);
assert_eq!(Div(Policy::Full, Rounding::Ceil).scalar(a, b), BigInteger::from(-2));
assert_eq!(Div(Policy::Full, Rounding::Floor).scalar(a, b), BigInteger::from(-3));
```

Rounding is only effective for integer dtypes; floats and custom types ignore it.
Ceil/Floor do not implement directed IEEE floating division, nor apply `ceil`/`floor`
to an already-rounded floating quotient. Analytical backward ignores rounding
and always uses full division. Serialized Div configurations accept the existing policy-only
form; omitted rounding means `Default` and is omitted again when serialized.

`BinaryOp::unswitch` selects the effective fields once per launch: the `RawTensor`
mappers, the contiguous CPU helpers, the arity CPU dispatch and each device
entry call it before the element loop, so the loop body runs with a constant
policy and rounding. Floats only split on policy; F64 needs neither split because
its full and approximate leaves are identical. The callback still observes the
original configuration. Neither field can change between elements of one launch.

For custom source kernels, call a bare leaf or pin a policy inside an ordinary
RawTensor map. For example:

```rust
use clumsy_compute::{Contiguous, RawTensor, ops::{Div, Policy, Rounding}};
let a = [3.0f32; 17]; let b = [2.0f32; 17]; let mut result = [0.0f32; 17];
let lhs = RawTensor::from_raw_parts(a.as_ptr(), Contiguous::new(17));
let rhs = RawTensor::from_raw_parts(b.as_ptr(), Contiguous::new(17));
let output = RawTensor::from_raw_parts_mut(result.as_mut_ptr(), Contiguous::new(17));
unsafe { lhs.map2(&rhs, &output, &Div(Policy::Full, Rounding::Default)); }
assert_eq!(result, [1.5; 17]);
```

The operation is used for all packet lanes and scalar tails. For
already-loaded SIMD values, `div_full` and `div_approx` are also explicit.
Ordinary `Div.vector128` retains its existing hardware-gated FP8 pair
conversions and selects the same leaf as the scalar path; contiguous and
strided roles remain scalar. The policy adds no packet/layout specialization
or another mapper.

## Stock Tensor and CUDA surface

Tensor exposes `lhs.div(rhs)`, which is Full, with the existing right-aligned
broadcasting, dtype/backend validation, fresh result, and single `Binary::Div`
graph identity. `lhs.div_custom(rhs, policy)` launches the same kernels with an
explicit policy; Approx takes the target's approximate leaf and is Full
elsewhere. Both Tensor methods use `Rounding::Default`. Capture records the policy in `Div`'s configuration. Backward
always uses full division whatever the forward policy. An opaque Tensor map is
not automatically assigned Div's autograd identity or export.

Arity exports one set of names:

```text
clumsy_div_<dtype>_contiguous
clumsy_div_<dtype>_inline_strided
clumsy_div_<dtype>_strided
```

Each body unswitches the `Div` carried in its packet and runs the shared scalar
traversal with those constant selectors. Add/Sub/Mul/Div over four dtypes
produce exactly 48 entries. Unit operations use the 160-byte argument ABI; `Div`
packets are 168 bytes, with policy and rounding after the axes. F64 stays full
under both policies with default rounding.

A supplied cubin or code object must match the host's entry parameter sizes.
The kernels build script rejects artifacts that disagree on an entry's size, and
the CUDA and HIP modules check it again when an entry is fetched.

The analytical backward reference differentiates the real quotient, not rounding
or hardware reciprocal approximation. The division policy adds no graph state.

## Numerical contract and native implementation

CUDA F32 `div_full` uses round-to-nearest-even division. The name does not mean
PTX `div.full.f32`, which is a full-range approximation. `div_approx` uses
non-FTZ `div.approx.f32`. NVIDIA documents up to two F32 ULP of error for a
denominator magnitude in `[2^-126, 2^126]`; do not extend that bound outside its
stated range or to every post-conversion narrow result.

A finite denominator greater than `2^126` in magnitude can produce signed zero
for a finite numerator or NaN for an infinite numerator. F32 MAX/MAX and BF16
MAX/MAX therefore yield 1 under Full and 0 under Approx on CUDA. Approx
deliberately accepts that behavior. There is no hidden
large-divisor correction. NaN payload/sign/signaling preservation is not promised.

F16/BF16 keep F32 working division before narrowing. FP8 keeps the half
working step only when native half is supported; otherwise it converts directly
from F32 to FP8. Final FP8 narrowing saturates finite overflow. Full propagates through every
intermediate; narrow `/` is itself full. Full describes the selected working
sequence, not correctly rounded real-number arithmetic directly to FP8.

`clumsy-gpu-intrinsics` derives `nvvm::div_rn_f` and `nvvm::div_approx_f`
from the pinned `int_nvvm_div_rn_f` and `int_nvvm_div_approx_f` TableGen records,
including their signatures and IntrNoMem effects.
