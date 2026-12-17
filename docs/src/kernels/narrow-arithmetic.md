# Narrow arithmetic

F16/BF16 and smaller formats have explicit arithmetic and conversion contracts.
A widened intermediate and a native narrow instruction are not interchangeable
when their rounding behavior differs.

## Supported values

| Values | FMA working contract |
|---|---|
| F16, F16x2 | Binary16 fused multiply-add, nearest/even; the portable Approx leaf uses F32 then half rounding |
| BF16, BF16x2 | Exact widening, F32 FMA, nearest/even BF16 conversion |
| F8E4M3FN / F8E5M2, x2 and x4 | Full uses F32 FMA directly to finite-saturating FP8; Approx uses native half when available, otherwise F32 |
| Simd128/256/512 of these values | Independent stored-element operations; NVPTX and AMDGPU have only the 128-bit packet ([availability](simd.md#surface)) |

F16/BF16/FP8 also implement Add, Sub, Mul, Div, Neg and an inherent `abs`.
The `ops::{Add,Sub,Mul,Div,Neg,Fma}` generic adapters inherit those implementations.

FP4 and E8M0 deliberately have no FMA or arithmetic implementation. FP4's
finite-only nonfinite-result policy needs its own design; E8M0 remains a scale,
not an arithmetic float.

## Rounding and deliberate differences from support

F16 uses generated native NVVM scalar/pair FMA on SM70+ and primitive half
arithmetic on reviewed AMD targets. CPU primitive half FMA is selected only for
aarch64+fp16, x86_64+avx512fp16, or riscv64+zfh. Other CPUs use F64 fused
arithmetic followed by the existing direct F64-to-half converter for the Full
leaf. The Approx leaf changes only this portable fallback to F32 FMA and the
existing F32-to-half converter. It deliberately accepts double rounding:

    a=0x3c01, b=0x3e00, c=0x8001
    exact half FMA: 0x3e01
    F32 FMA then half: 0x3e02

The scalar pair, FP8 half-working path, SIMD packets and `ops::Fma` carry both
leaves through the existing calls. Ordinary FP16 `FusedMulAdd::mul_add` checks
`clumsy.fp16.fma.policy`, then `clumsy.math.fma.policy`, then `clumsy.math.policy`;
all keys missing/null preserves Full. `Fma::default()` uses the operation key,
then `Policy::default()`. Explicit `Fma(Policy)` calls keep their stored policy. Native half
FMA stays native under both leaves, so Approx need not be bit-identical across
CPU and GPU. FMA, [conversion implementations](conversions.md#compile-time-native-leaves),
sign-bit operations, integer arithmetic and storage formats otherwise retain their
contracts. Division has its own explicit
full/approximate policy below. There are
no global fast-math compiler flags, reassociation permissions or FTZ changes.

Clumsy's separate [`strict-math` feature](arithmetic-policy.md#strict-math-is-opt-in)
is opt-in; Full/Approx does not select it. In particular, the documented AMD
F32-to-F16 conversion permission also applies to narrow arithmetic using that
conversion.

`F16` also provides inherent `mul_add_full(multiplier, addend)` and
`mul_add_approx(multiplier, addend)` methods, without a trait import. Full always
uses the native-half or F64-reference path. Approximate uses native half when
available, otherwise F32 FMA then half conversion. `FusedMulAdd` carries both
leaves on every supported value; its `mul_add` follows the build default, and
`ops::Fma(Policy)` selects one leaf per launch. There is no other policy hook
on `TernaryOp`.

This fallback is specific to binary16 operands. Its finite product needs at most
22 significant bits; F64 retains the information that can distinguish half
rounding boundaries. It is checked against an independent signed-128-bit oracle,
which forms the exact half product and addend in units of 2^-48 and rounds once.
The Approx oracle independently rounds that integer to 24 significant bits first,
then rounds to half; tests pin both leaves instead of loosening tolerances.
Do not generalize the fallback to arbitrary F32/BF16 inputs without a new proof.

BF16 follows the previously selected **F32-working policy on CPU and GPU**,
not support's GPU-only native BF16 rounding. They can differ. The regression
triple (0x7f20, 0x3f82, 0x0001) produces 0x7f22 under F32-working arithmetic;
true single-round BF16 FMA produces 0x7f23. This difference is intentional,
not hidden behind a policy or an approximate comparison.
Whether a backend may leave this policy for a native narrow instruction is an
[open question](../design/unfinalized-specs.md#n1-rounding-order-for-narrow-float-formulas).

FP8 Full always uses F32 FMA directly to FP8. Approx retains half working
precision on native-half targets; elsewhere it also uses F32 without an emulated
half rounding step. Ordinary FP8 `mul_add` checks `clumsy.fp8.fma.policy` then
`clumsy.math.fma.policy` then `clumsy.math.policy`, preserving its source default
Full when all keys are missing/null. Scalar, pair, quad and SIMD calls share that selection. The dtype setting
does not change `Fma` operation policies or either explicit leaf.
See [the FP8 sweep](math-functions.md#numerical-contracts)
for scope and target-dependent distinguishing examples.
The existing Cast conversion supplies nearest/even finite saturation, including
for half infinity. Consequently even E5M2 arithmetic can saturate an infinite
half result to finite MAX; conversion behavior is not silently replaced by
IEEE overflow. Arithmetic NaNs preserve class, not payload/sign/signaling state.
All finite results and signed zeros are compared by bits in the qualification.

FMA-backed Add/Sub/Mul retain the support identities a*1+b, b*(-1)+a and a*b+(-0).
The negative-zero addend preserves multiplication's zero sign. CPU F16 binary
Add/Sub/Mul use native half when selected, otherwise F32 arithmetic; those
binary operations do not require FMA's wider software fallback. FMA-backed FP8
operators follow ordinary `mul_add`'s dtype/global configuration. The custom
scalar FP8 multiplication still uses a native-half product when available,
otherwise an F32 product; non-FMA operations do not acquire a policy lookup. Division uses
F32 then F16/BF16 rounding. FP8 division includes the half rounding step only on native-half targets;
otherwise it narrows directly from F32. `Div(Policy::Approx, Rounding::Default)` selects approximate CUDA F32 working
division; `/` and `div_full` always take the full path. CPU/F64 division remains
accurate under both policies. No flush-to-zero option is added. See [Division](division.md) for range
limitations, explicit opt-out, generated NVVM bindings and Tensor APIs.

Neg and abs toggle/clear only sign bits, including in packed values. Unlike the
old BF16 abs/neg CPU branches, they retain NaN payload bits. No reference or
storage reinterpretation is involved.

## Composition and code generation

CUDA half FMA calls `clumsy_gpu_intrinsics::nvvm::{fma_rn_f16,fma_rn_f16x2}`.
Both signatures are derived from the pinned TableGen records; public parameters
and results are u16/u32. Primitive half and the two-half vector remain private
ABI representations.
BF16 deliberately uses F32 FMA and conversion leaves instead of
adding a native-BF16 intrinsic with different rounding.

Approximate FP8 pair FMA converts to F16x2 when native half is available; Full
and the portable Approx fallback use scalar F32 leaves. FP8 quads compose two
pairs. Packed lanes use least-significant-first order. Packet FMA constructs
outputs through `VectorElement::gather`, invoking the operation in lane order.

## Native AMD types

The native-type selection stays in the existing conversion, fused arithmetic,
packed-value and unary leaves. Kernel declarations, `Memory`, public storage
encodings, argument packets and launch plans stay shared across backends.

| Operation | AMDGPU |
| --- | --- |
| F16 Add/Sub/Mul and full/approximate FMA | Primitive half; LLVM selects native half instructions |
| F16x2 Add/Sub/Mul/FMA | Private two-half LLVM vector; packed instructions where supported, otherwise scalar half legalization |
| Ordinary `Simd128<F16>` Add/Sub/Mul | Existing pair overrides also serve AMD |
| F32 to F16, F16 to F32, direct F64 to F16 | Direct primitive casts; LLVM legalizes as needed while preserving direct rounding |
| F16 Ceil/Floor/Round | Native half rounding instructions |
| Saturating F32/F16 to FP8 E4M3FN/E5M2; FP8 to F32/F16 | OCP conversion instructions on gfx1200/gfx1201; F16 uses the exact F32 bridge these processors support |
| BF16 arithmetic | Existing F32 working precision |
| Half division, reciprocal, sqrt and transcendentals | Existing working-precision and accuracy policy |

Device build scripts read the compilation's `CARGO_ENCODED_RUSTFLAGS` through
[`clumsy-rustflags`](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-rustflags),
which tokenizes them as rustc does: every `-C` and `--codegen` spelling counts,
and a repeated `target-cpu` takes its last value, so flags appended through
`CARGO_TARGET_AMDGCN_AMD_AMDHSA_RUSTFLAGS` select the processor.
Rust does not expose the required AMD LLVM features as `target_feature` cfgs.
`clumsy-rustflags::capabilities` owns the conservative supported processor
list and respects explicit negative feature overrides. Unknown, generic and
alias processors keep the portable policy; forcing a feature on an unknown
processor does not claim support. `FP16_NATIVE` describes the selected arithmetic
path, not a guarantee that every pair is one machine instruction.

The FP8 gate is narrower: only gfx1200/gfx1201 currently select the four generated
OCP conversion intrinsics. gfx942 uses incompatible FNUZ encodings; gfx950 and
other processors remain portable until separately qualified. Encoders explicitly
clamp finite overflow and infinities before conversion, preserving finite
saturation independently of `MODE.FP16_OVFL`. Packed inputs remain low-lane first.
Non-saturating FP8 constructors, direct F64 conversions and integer conversions
retain their existing portable rounding. There is no scalar FP8 FMA instruction: FP8 `Add`, `Sub` and `mul_add` follow
`clumsy.fp8.fma.policy` (Full rounds from F32; Approx keeps half working
precision on native-half targets), and `Mul` rounds a half product on native-half
targets. Targets without native half use F32 directly. These are
capability-selected working contracts, not native FP8 FMA.
