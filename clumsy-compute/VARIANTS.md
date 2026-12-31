# Compute activation variants

This API selects the function/evaluator on the general input domain.
Compute remains independent of Tensor and NN. Tensor's GELU, Sigmoid,
SiLU and Tanh conveniences consume this configuration directly. Kernel arguments
forward configured operations rather than old unit markers.

## Ordinary usage

```rust
use clumsy_compute::ops::{Gelu, GeluVariant, Silu, SiluVariant,
    Tanh, TanhVariant, UnaryOp};

let ordinary = Gelu::default(); // Source default: Tanh; clumsy.math.gelu.variant can change the variant.
let erf = Gelu::new(GeluVariant::Full);
let quick = Gelu::from(GeluVariant::Quick);
let silu = Silu::new(SiluVariant::Native);
let tanh = Tanh::new(TanhVariant::Accurate);
let result = ordinary.scalar(1.0f32);
```

There is one configured struct per operation. Named fields and `new(variant)`
keep the evaluation variant in the same object, without a second configured-wrapper type.
`From<Variant>` converts a variant to its operation with the general input domain,
without another copy of the configuration type.

### Tensor activations

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, Gelu, GeluVariant,
    Sigmoid, SigmoidVariant, Silu, SiluVariant, Tanh, TanhVariant};
let x = Tensor::from_slice(&[-1f32, 0., 1.], &[3])?;
let ordinary = x.gelu().await?; // delegates to apply(Gelu::default())
let erf = x.apply(Gelu::new(GeluVariant::Full)).await?;
let probabilities = x.sigmoid().await?; // Configured default, General (Native in source)
let gated = x.silu().await?; // Configured default, General (Native in source)
let squashed = x.tanh().await?; // Configured default (Native in source)
let accurate_sigmoid = x.apply(Sigmoid::new(SigmoidVariant::Accurate)).await?;
let accurate_silu = x.apply(Silu::new(SiluVariant::Accurate)).await?;
let accurate_tanh = x.apply(Tanh::new(TanhVariant::Accurate)).await?;
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

Each default method delegates to `apply(Op::default())`; explicit configurations
use `Tensor::apply` directly. The compute-owned
operation and variant types are re-exported by `clumsy_tensor`;
there is no second Tensor configuration type or bounded-input configuration.
All four activations have configuration-aware first-order compute rules and
CPU/CUDA/HIP F32/F64 Tensor backward. On CPU, DECIMAL128 and DECIMAL512
also support backward and retained derivative graphs. Both Native and Accurate
use certified Decimal evaluation; GELU rounds the entire selected formula once.
See [Decimal activations](../docs/src/development/bigdecimal-scientific.md#activations-and-statistics).
Allocation, capture and errors use the same apply path.
See [unary backward](../docs/src/kernels/unary-backward.md) for derivative conventions,
gradient precision, and the narrow/higher-order Tensor tape limits.
CUDA retains the contiguous, strided and supported grouped entry names, plus
one backward entry for F32/F64. Variants do not multiply the exports. The compact
configuration is one by-value argument field; each entry invokes compute's
`UnaryOp::unswitch` hook before traversal. The exporter does not duplicate enum matches.
No separate device parameter buffer, conversion kernel, clamp or input scan is used.
The generic NN adapter captures and replays the operation's configuration version.

All activation variant enums have `repr(u8)` with explicit
discriminants. Configured operations use `repr(C)` and are one byte
(`variant` at offset 0). All
have alignment 1 and no padding. No packed representation or bitfield is needed.
This pins in-memory layout, not a raw-byte serialization format or an allowance
for arbitrary enum bytes. Serde continues to use the named variants below;
external raw tags must be validated before constructing a Rust enum.
See [Rust type layout](https://doc.rust-lang.org/reference/type-layout.html#primitive-representations).

| Operation | Variants | Source default |
|---|---|---|
| Gelu | Full, Tanh, Quick | Tanh |
| Sigmoid, Silu, Tanh | Each owns Native, Accurate | Native |

Full means erf GELU `x*Phi(x)`, not a correct-rounding guarantee for binary floats. Tanh is the
conventional cubic/tanh approximation. Quick is `x*sigmoid(1.702*x)`, a different
formula. Native F32 Tanh GELU follows ATen's ordinary tanh expression,
including its negative-tail cancellation; it is not rewritten through sigmoid.
GELU has no separate accurate evaluator: for a tighter tanh-GELU, evaluate
Tanh on F64, which uses the logistic identity `(1+tanh(a))/2 = sigmoid(2*a)`
at F64 working precision, and narrow the result.

No arithmetic policy changes these explicit choices or defaults.
The [build configuration](../docs/src/kernels/build-configuration.md)
can change each variant's `Default` and therefore its operation's `Default`:
`clumsy.math.gelu.variant`, `clumsy.math.sigmoid.variant`,
`clumsy.math.silu.variant` and `clumsy.math.tanh.variant`. Explicit
constructors and saved configurations remain unchanged by default selection.
F64 stays at F64 working precision. Native F16/BF16 calls compute in F32 and
round once at storage; they do not call the accurate F32 activation first.
Native FP8 also narrows directly from F32. Accurate FP8 retains the prior F16
output intermediate and the documented finite-saturation/infinity distinction.

Accurate Sigmoid/SiLU use direct mathematical identities. F32
evaluation uses F64 working arithmetic on CPU/CUDA/HIP before one F32 narrowing;
there is no Tensor allocation or cast operation. For a weighted negative tail,
`h = exp(-abs(z)/2)` gives `x*sigmoid(z) = ((x*h)*h)/(1+h*h)`, preserving results
that would vanish if the exponential underflowed before multiplication by x.
SiLU uses `z=x`.
The former compensated polynomial and split coefficients are removed.
This is an opt-in accuracy path; its extra F64 work has no throughput promise.
Accurate Tanh retains its separately attributed implementation.

## Numerical targets and validation

The targets and reference coverage below describe the existing CPU/CUDA suites;
the shader target is noted where it differs.

The ordinary implementation is not required to meet the accurate evaluator's
single-digit F32-ULP target. Numerical acceptance is attached to the operation,
variant and output dtype, not a generic numbered level.

| Native result | Acceptance target |
|---|---|
| F32 Sigmoid/Tanh | Absolute error <= 2^-10 |
| F32 SiLU/GELU | Absolute error <= 2^-10 * max(1, abs(input)) |
| F16/BF16, abs(reference) >= 2^-20 | At most 2 output-format representable steps from the rounded selected-formula reference |
| F16/BF16 smaller tails | Absolute error <= 2^-20, including permitted early zero |

These are numerical budgets, not claims that every input has been exhaustively
certified or that training outcomes are identical. F16/BF16 inputs have finite
exhaustive coverage; F32/F64 coverage is sampled. The tail allowance is explicit:
this is not a two-ULP-everywhere claim. FP8 uses the normal saturating conversion
and has encoding/packet checks, not an additional two-ULP certification here.

Accurate has the existing F32 targets: Sigmoid/Tanh 2 output ULPs and SiLU 3,
with tiny-tail behavior. These targets assume ordered arithmetic
(`algebraic_on_accurate` Off). It retains F64 own-precision evaluation;
CPU scalar/packet checks do not establish a universal GPU F64 ULP bound.
Shader Accurate Sigmoid/SiLU evaluate F32 formulas with the selected native
F32 exponential. F64 values retain F64 arithmetic and its available exponential,
requiring Float64 admission independently of Int64. The CPU F32 ULP targets
are diagnostics for shaders, whose accuracy and underflow follow the device.
Shader validation compares F32 against an independent native formula on the
same GPU, including the negative tail; a flushed result stays zero.

NaNs remain NaNs (payload/sign unspecified for activations); on a shader only
a record that declares `SignedZeroInfNanPreserve` promises that, and the
entry's portable record and WGSL translation leave a NaN to the driver.
Sigmoid maps infinities to 0/1; Tanh to -1/1. Native SiLU evaluates `x/(1+exp(-x))`:
negative infinity gives NaN, positive infinity is retained. Accurate SiLU and
the GELU variants retain -0/+infinity limits where representable.
Signed zero is preserved by Tanh/SiLU/GELU. Native arithmetic can underflow tiny
outputs. On CPU/CUDA/HIP, Accurate SiLU keeps the existing positive
minimum-subnormal floor after final narrowing; this is an explicit compatibility
rule rather than a general correctly-rounded guarantee. Shaders apply no such
floor, including after conversion to narrower storage.

Independent references are essential: native narrow Tanh GELU tests use ATen's
F32 expression with an independent tanh evaluator, not an idealized F64 tail.
Other native narrow tests use separately rounded F64 formulas and NVIDIA host
conversion helpers; accurate host/CUDA tests consume the independently generated
MPFR corpora below. Comparing Tanh with Full
would measure a formula change, not error in evaluating the chosen formula.

### Accuracy checks and backend limits

The MPFR corpus includes central and negative-tail intervals, neighboring bit
patterns, special/subnormal values and deterministic random inputs. Reference
generation checks agreement at two working precisions before rounding to the
requested output dtype. This is sampled numerical checking, not exhaustive
rounding certification or a universal F64 improvement guarantee.

Check weighted F64 tails separately from ordinary F32 outputs. A native
comparison with CPU does not substitute for comparison with the independent
oracle. CUDA execution and vendor-math routes need their own checks; CPU accuracy does not qualify their execution or speed.
The commands under [Reproduction](#reproduction) generate and check references.

## Compute-only bounded evaluators

Bounded numerical helpers remain callable through `clumsy_compute::math`; they
are not activation operation configurations or kernel-family exports.

| Helper | Required input |
|---|---|
| `gelu_tanh_f32_bounded` | finite, abs(x) <= 8 |
| `sigmoid_f32_bounded`, `silu_f32_bounded`, `silu_f32_native_bounded` | finite, abs(x) <= 87 |

These promises are not inferred from samples or statistically likely ranges.
No tensor scan, clamp, input validation, compiler `assume`, unchecked indexing,
or automatic fallback is added by a bounded helper. Outside the promise,
numerical results are unspecified; memory safety is unchanged.

Callers select the native or accurate helper explicitly. General activation
operations do not infer a bounded range from their inputs.

## Direct functions and fused kernels

`clumsy_compute::math` exposes `gelu_full_f32`, `gelu_tanh_f32`,
`gelu_quick_f32`, their F64 counterparts, and native/accurate Sigmoid/SiLU/Tanh
helpers. Bounded native GELU and SiLU have direct `gelu_tanh_f32_bounded` and
`silu_f32_native_bounded` functions.

A fused kernel can call a fixed evaluator directly, with no operation registry,
Tensor cast allocation or runtime variant argument. CPU operation values retain
their inline evaluators; heavy CUDA/HIP operation leaves are out-of-line to avoid
duplicating their arithmetic through traversal branches. A runtime-selected value still needs
selection; downstream launch/traversal adapters should resolve it once, not
assume an arbitrary runtime enum disappears inside every scalar call.

For an F32 accumulator -> activation -> BF16 store, do not narrow the accumulator
before activation. The input promise applies to the accumulator. Exhaustive
BF16-input testing does not certify all F32-accumulator inputs: that fused
consumer needs additional midpoint and F32-input validation.

## Traversal specialization and closure inlining

`UnaryOp::unswitch` accepts `impl FnOnce(&Self) -> R`. Its default invokes the
callback with the original operation. An override must invoke it exactly once,
return its result, and preserve the complete configuration and scalar/packet
semantics. It does not inspect Tensor data, allocate, require `Copy`, or choose
an exported kernel. GELU, Sigmoid, SiLU, and Tanh expose their fixed evaluator
choices here; custom operations may override the same method without another
dispatcher trait.

| Operation | F32 and narrow specialization | F64 specialization |
|---|---|---|
| GELU | Full; Tanh; Quick | Full; Tanh; Quick |
| Sigmoid | Native; Accurate | Native; Accurate |
| SiLU | Native; Accurate | Native; Accurate |
| Tanh | Native; Accurate | Native; Accurate |

There is no bounded/general split. The callback retains the evaluation variant.
These choices change neither general-domain numerical budgets nor the existing
exported traversal names. Internal loop duplication can
increase machine-code size, so new overrides need measured qualification rather
than automatic branching for every scalar parameter. `UnaryOp`, `BinaryOp` and
`TernaryOp` default `COMPLEX` to false. Heavy activations set it to true, disabling
automatic packet mapping, including preselected grouped IO. Explicit vector
methods remain callable; this flag is not a global compiler-vectorization ban.

```rust
#![feature(stmt_expr_attributes)]
use clumsy_compute::ops::{Gelu, GeluVariant, UnaryOp};
let op = Gelu::new(GeluVariant::Tanh);
let input = [-1.0f32, 0.0, 1.0];
let output = <Gelu as UnaryOp<f32>>::unswitch(&op,
    #[inline(always)] |selected| input.map(|x| selected.scalar(x)));
assert_eq!(output[1], 0.0);
```

The explicit trait instantiation selects the input dtype; GELU implements the
trait for multiple dtypes. Configured arity exports use this hook around the
existing vector/contiguous/strided mapper, with an inline callback. RawTensor
and direct value methods do not implicitly invoke it again inside traversal.

The callback needs its own annotation: `#[inline(always)]` on a caller or
wrapper is not transitive to the callback body. Without inlining, a heavy
callback can hide constant choices behind a function call and materialize
captured argument storage. Numeric traversal, packet, conversion, and RNG
callbacks are annotated at their definitions where qualified; host IO,
serialization, allocation error paths, and tests are not blanket-annotated.
The generic operation packet defaults and central RawTensor scheduler retain
their existing annotations. Callback-local hints do not make inlining
transitive, and higher global LLVM inlining thresholds are not enabled. Inlining remains a hint, not a guarantee of faster
execution or smaller code; inspect the optimized device image and measure.

See [Rust inline attributes](https://doc.rust-lang.org/reference/attributes/codegen.html#the-inline-attribute)
and [FnOnce](https://doc.rust-lang.org/core/ops/trait.FnOnce.html).

## Serialization and configuration

GELU uses operation version 4, Sigmoid and SiLU version 3, and Tanh version 2.
Their Serde configuration is the operation itself with only an explicit
`variant` field. Missing variants, unknown variants and unknown fields are
rejected. The derivative exponential operation uses version 2 and has no bounded
selector; the bounded exponential math function is a separate API. Host
descriptors and device images must use matching operation definitions; native
argument padding alone cannot establish that their configurations agree.

Division::div_full/div_approx, Sqrt::approx, Rsqrt::approx and Powf::approx expose
their primitive choices without a global accuracy hierarchy. Each operation
defines its default policy.
RNG, codec and optimizer semantics are not activation-policy settings.

Exp, Log, Sin and Cos use their math entry points without variant enums.
Tensor/kernel-family callers pass configured activations.
Tensor provides `gelu`, `sigmoid`, `silu` and `tanh` conveniences;
`apply` accepts each explicitly configured variant.

## Device primitives

The TableGen generator exports F32 rcp.approx.ftz, sqrt.approx, rsqrt.approx and
exp2/log2/sin/cos. Math callers use these bindings.

Without `vendor-math`, native F32 tanh on SM75+ uses
[`clumsy_nvptx_tanh_approx`](llvm/clumsy_nvptx.ll). Only its `llvm.tanh.f32`
call permits approximation (`afn`); accurate and vendor tanh keep their own paths.

F32/F64 Neg and Abs keep one inline-assembly site each on NVPTX: a floating
intrinsic leaves the NaN payload unspecified, and plain Rust bitcast/XOR and
bitcast/AND fold back into it.

## Reproduction

From the repository root:

```sh
python3 clumsy-compute/tests/activation_reference.py
cargo test -p clumsy-compute --locked --release --features serde \
  --test activation_variants accurate_formulas_improve_on_native_against_mpfr \
  -- --ignored --exact --nocapture
cargo test -p clumsy-compute --locked --release --features serde
cargo test -p clumsy-gpu-intrinsics --locked
cargo build --release --locked -p xtask --target-dir target
python3 clumsy-compute/tests/build_activations.py
c++ -O2 -std=c++17 -I/usr/local/cuda/include \
  clumsy-compute/tests/activation_cuda.cpp -lcuda \
  -o target/compute-variants/activation-cuda
# The checker reads sigmoid-f32.bin, silu-f32.bin and tanh-f32.bin
# from the directory given: an 8-byte "ACTV\x20\0\0\0" header, then 17-byte
# records holding the f32 input bits at +0, the expected bits at +8 and a class
# byte at +16 (0 expects NaN, 1 exact bits, 2 within the ULP budget); see
# `oracle()` in tests/activation_cuda.cpp. The generator's only native dependency
# is MPFR (libmpfr.so.6 on Linux).
# An optional timing-reference cubin exporting nvidia_gelu/silu/tanh is external
# and is not required for correctness checks.
target/compute-variants/activation-cuda \
  target/compute-variants/device/activation.cubin target/compute-variants/math-oracles
```

The standalone fixture exercises compute's mapper and arithmetic. Tensor/NN
integration is checked separately. It emits linked PTX (not unlinked `--emit=asm`)
and assembles that exact image. Sources live here; PTX, CUBIN, SASS, corpus files,
CSV, logs and executable outputs live only under ignored target/.

References: [PyTorch GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html),
[CLIP QuickGELU](https://github.com/openai/CLIP/blob/main/clip/model.py),
[NVIDIA PTX math](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html),
[Rust NVPTX compilation](https://doc.rust-lang.org/rustc/platform-support/nvptx64-nvidia-cuda.html).
