# Unary operations and derivatives

Stock unary Tensor shortcuts use shared configured operations. First-order rules
retain the actual forward configuration and write to checked gradient destinations.
Custom rules and higher-order limitations are described below.

## Supported operations

| Surface | Support |
|---|---|
| Compute value VJPs | F32/F64 and [registered decimals](../development/bigdecimal-scientific.md#execution-and-operation-surface); F16, BF16, E4M3FN and E5M2 return F32 gradients where their forward operation exists |
| Tensor CPU tape | Operation-owned typed unary rules with independent result and cotangent types; detached `backward` / `GradStore::accumulate` |
| Tensor GPU unary tape | Plain and configured F32/F64 and narrow unary operations on CUDA/HIP and [WGPU](../features/clumsy-tensor.md#backends), subject to selected images and dtype |
| Narrow signatures | F32 cotangents for every native F16 and BF16 unary operation and for raw FP8 `sqr`, `cube`, `powf`, `powi`. BF16 also accepts BF16 cotangents. CPU rules without native forward entries stay available on CPU. |
| Higher-order unary tape | Same-domain F32/F64 and CPU decimal rules, including Clamp; see the [admitted rules](../tensors/autograd.md) |
| Integer, bitwise, scale and quantized encoders | No fabricated real gradients or straight-through estimator |

Primal storage and gradient precision are independent. Narrow first-order kernels
load the saved values in their native storage, evaluate the configured derivative
with F32 working precision and write the declared gradient without casting a
whole tensor. The rule decides whether to use a saved output (Native Sigmoid)
or recompute terms from its input (narrow Exp). F32/F64 kernels retain their
same-dtype ABI. Narrow gradients do not enable higher derivatives.

## Named methods

`identity`, `neg`, `abs`, `sqr`, `cube`, `relu`, `sign`, `ceil`, `floor`, `round`,
`sqrt`, `rsqrt`, `recip`, `exp`, `log`, `sin`, and `cos` delegate to `apply`.
`sqrt()` inherits the configured default; `apply(Sqrt(policy))` is explicit.
Both sqrt policies retain the saved forward output through F32/F64 higher-order
recipes, with full division in `seed / (2 * output)`.
`gelu`, `sigmoid`, `silu`, and `tanh` use their configured defaults; explicit
evaluation variants are supplied as operations to `apply`.
`add_scalar`, `sub_scalar`, `mul_scalar`, and `div_scalar` bind a same-dtype scalar
without a scalar Tensor. `powf` preserves the separately typed exponent: F32 for
F32/narrow inputs, F64 for F64 inputs, and the same Decimal width on CPU.
`powi` takes a U32 exponent. For DECIMAL128 and DECIMAL512 the products round
in the base's decimal context; the U32 exponent and its decrement remain exact.
The exponent and configuration are constants, not additional gradient targets.

`powf` requires a compute power capability for its exponent type. Integer and
narrow exponent types are rejected by Rust. The bound wrappers also constrain
direct construction, including `Default`. `BindRhs<L,R>` proves the exact binary
input pair and returns an operation implementing `UnaryOp<L>` with the binary
operation's output type, including custom outputs that differ from `L`.

Tensor stores its dtype at runtime. An F32 Tensor with an F64 exponent, or an
F64 Tensor with an F32 exponent, still returns an execution error. Use explicit
`0.5f32` or `0.5f64`: an unsuffixed floating literal is not inferred from Tensor
storage. An F32 exponent remains valid for F16, BF16, E4M3FN and E5M2 inputs where
the backend exports the operation. There is no implicit exponent conversion.

Serialized scalar families are reconstructed by compute through the serde-only
`ScalarConfigFamily` and `OperationConfigVisitor` bridge. Each supported dtype
selects a concrete `OperationConfig` constructor. NN scalar helpers validate
before producing a module specification; loaders independently validate saved
input. Keys, versions, ports, scalar dtype and exact parameter bits are preserved.
These configuration checks precede the eventual Tensor dtype/backend checks.

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor,Gelu,GeluVariant,Silu};
use clumsy_tensor::autograd::{backward, BackwardMode};
let x=Tensor::from_slice(&[-1f32,0.,1.],&[3])?.with_grad()?;
let y=x.apply(Gelu::new(GeluVariant::Quick)).await?
    .apply(Silu::default()).await?
    .sqr().await?.sum(.., false).await?;
let gradients = backward(&y, None, BackwardMode::Detached).await?;
assert_eq!(gradients.get(&x)?.unwrap().numel(),3);
# Ok::<(),clumsy_tensor::Error>(())
# }).unwrap();
```

All methods use the shared allocation/layout/capture and error paths. In the
CUDA and HIP images each method's operation, powers included, has a
`_contiguous` and a `_strided` forward entry per dtype. F32 adds `_grouped`;
F32 Abs, and F32 Tanh on HIP, also add `_contiguous_grouped`. There is no
export per variant or domain. Each differentiable F32/F64 signature has one
`_backward` entry. Narrow signatures add `_backward_f32` and, for BF16,
`_backward_bf16`. Each partner is selected with the forward entry.

### Scalar clamp bounds

`x.apply(Clamp::new(-1f32, 1f32)?).await?` carries both bounds in one unary packet. It performs
one element traversal and needs no scalar Tensor operands. The same operation is
available as `clumsy_compute::ops::Clamp::new(min, max)?` and a serializable
`clumsy_nn::builtin::clamp(min, max)?` recipe. Bounds must have the input dtype;
F32, F64, F16 and BF16 forward use their ordinary unary exports.
CPU DECIMAL128 and DECIMAL512 take full-width bounds with same-width gradients,
including retained VJP and JVP. Decimal bounds have no capture or recipe codec.

NaN bounds and reversed intervals are rejected before execution, including for
empty inputs. Infinite endpoints and `min == max` are allowed. Input NaNs and
values already in the interval retain their bits, including signed zero.
The input derivative is one inside and at both endpoints, zero outside or at
an input NaN. Equal bounds still choose derivative one exactly at their common
point. Bounds are fixed configuration and receive no gradients.

F32/F64 first-order kernels and retained VJP/JVP share the same recipe. Retained
derivatives freeze interval decisions while preserving incoming seed history.
On CPU, CUDA and HIP, BF16 first-order backward accepts BF16 or F32 cotangents
and F16 first-order backward accepts F32 cotangents. Automatic Taylor
propagation is not supported. This explicit endpoint convention
differs from composing tensor `maximum` and `minimum`, which split gradients at ties.

## Shared GPU launch

The unary emitters generate `clumsy_<operation>_<dtype>_backward` beside the
existing F32/F64 forward declarations, without a second
operation catalogue or backend-specific derivative body. `BackwardKernel<T>`
reuses `UnaryKernel<T>::Parameter`; configured activations and scalar powers keep
their existing typed values and codecs. The same kernel calls compute's
`UnaryBackward::backward(x, y, g)` with the actual saved forward output `y`.

`backward::Prepared` checks equal logical shapes and carries dimensions plus
three independent stride planes. Dense inputs use a flat packet. CUDA/HIP upload
external axes only when required and retain the source/destination allocation
guards through launch. Every worker owns a different destination element, so
this pointwise path needs no barrier or subgroup collective. Overwrite never reads
old gradient contents; Add fuses
accumulation into the same traversal without a contribution Tensor.

CUDA/HIP preflight the exact backward entry in the selected image for a tracked
forward, including empty work. WGPU checks required shader passes for nonempty
work and packs non-contiguous saved inputs and seeds on the device because
the backward packet has no shader binding for external axes. The F32 `neg`,
`div_scalar` and `rsqrt` recipes remain composed. Missing exports and unsupported dtype/device combinations
fail before forward dispatch where possible. Detached/no-grad forward keeps its
existing capability requirements. Custom CPU rules remain supported; custom GPU
rules need a registered kernel and are rejected rather than executed on the CPU.

Unary backward entries live with their forward partners in `clumsy-kernels-unary`.
Binary and ternary are separate modules. The Tensor backward suite retains
exact symbol-set checks.

## Local derivative conventions

Let `g` be the incoming cotangent and `y` the forward output. Floating operations
differentiate the stated real function, not each rounding or compensation step.

| Operation | Local derivative |
|---|---|
| Identity, Neg | 1, -1 |
| Abs | sign(x), choosing 0 at x=0 |
| ReLU | 1 for x>0; 0 for x<=0 |
| Sqr, Cube | 2x, 3x^2 |
| Sqrt, Rsqrt | 1/(2y), -y/(2x) |
| Recip | -y^2 |
| Exp, Log | y, 1/x |
| Sin, Cos | cos(x), -sin(x) |
| Sign, Ceil, Floor, Round | 0 by convention, including finite discontinuities |
| Sigmoid | s(x)(1-s(x)) |
| SiLU | s(x)+x*s(x)(1-s(x)) |
| Tanh | 1-tanh(x)^2 |
| GELU Full | Phi(x)+x*phi(x) |
| GELU Tanh | derivative of x*s(2*sqrt(2/pi)*(x+0.044715*x^3)) |
| GELU Quick | s(1.702*x)+1.702*x*s(1.702*x)*(1-s(1.702*x)) |
| Erf | 2/sqrt(pi) * exp(-x²) |
| NormCdf | phi(x) |
| ELU | 1 for x>=0; alpha * exp(x) otherwise |

For CPU DECIMAL128 and DECIMAL512, see [Decimal activations and statistics](../development/bigdecimal-scientific.md#activations-and-statistics).
The following special-value and approximation rules apply to binary floats.

The VJP multiplies by `g`. Actual expression order is in compute; this table is
not a correctly-rounded promise. Root/reciprocal singularities follow the stated
floating arithmetic. Negative Log/Sqrt/Rsqrt inputs have no real derivative and
produce NaN. NaNs propagate through nonconstant derivative factors. GELU,
sigmoid, tanh and accurate SiLU use their analytic derivative limits at
infinities, then multiply by the seed. Native SiLU, the default, evaluates
`g*s(x) * (1 + x*(1-s(x)))` as written, which is NaN at both infinities. There is no numeric-zero-seed shortcut: zero times an infinite or
NaN derivative is still NaN. The structural power-zero/one rules still apply.
Rounding/sign zero-gradient conventions are not STEs.

The derivative formulas follow the selected mathematical function. Native uses
the native exponential leaf; Accurate uses the retained general-domain leaf.
Stable half-exponential expressions avoid subtracting a rounded output from one
and delay underflow until after scale factors. In particular, a forward tanh
rounded to one can still have a nonzero F32 derivative. The backward numerical
checks are independent: forward single-digit-ULP promises are not inherited by
the derivative. Tests use finite differences, independent long-double analytic
references, and explicit tail/IEEE cases; neither arbitrary-precision evaluation
nor exhaustive certification of F32/F64 gradients is claimed.

Activation operations and their exported derivatives use the general input
domain; they do not constrain or clamp incoming cotangents. Bounded numerical
helpers remain available in compute, not as exported activation choices.

## Backward is supplied by the operation

Tensor accepts an operation-owned `UnaryBackward`
implementation for typed CPU first-order differentiation. It stores
one graph parent and the actual owned operation. There is no separate parameter
gradient or parameter-gradient reduction. The graph walker calls the erased rule
once per node; the internal RawTensor loop statically calls that concrete scalar
backward implementation. Tensor contains no power derivative formula.

The stock F32/F64 bindings also run on CUDA and HIP through the shared unary
backward kernel. The selected image must contain the exact entry before tracked
forward. See [Unary derivatives](unary-backward.md#shared-gpu-launch) for the
saved-output ABI, direct accumulation, capabilities and reproduction commands.

```rust
# clumsy_runtime::block_on(async {
# {
use clumsy_compute::ops::{UPowf, UMul};
use clumsy_tensor::Tensor;
use clumsy_tensor::autograd::{backward, BackwardMode};

let x = Tensor::from_slice(&[-2.0f64, 3.0], &[2])?.with_grad()?;
let y = x.apply(UPowf(3.0f64)).await?.apply(UMul(2.0f64)).await?;
let gradients = backward(&y, None, BackwardMode::Detached).await?;
assert_eq!(gradients.len()?, 1); // The captured exponent/multiplier are constants.
assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, &[24.0, 54.0]);
# }
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

Custom unary operations are eligible through the same trait, without a built-in
identity enum or a new Tensor-side formula. The generic CPU first-order path accepts separate `Output`, `InputGrad` and
`OutputGrad` types when their numerical services exist. The input leaf contract
must match the rule's `InputGrad`; the rule declares the result's cotangent type.
The native adapter still requires `Output = InputGrad = OutputGrad = T`. Unsupported rules are rejected on
tracked inputs before running forward. `no_grad` or explicit detachment keeps
forward-only execution available. CPU inference does not require a backward rule.
The operation's output is passed to backward by the graph walker, not retained
inside its own node; this avoids an output-to-own-node reference cycle.

### Direct gradient destinations

For cross-pass intermediate reuse, `GradStore::with_pool` obtains the
backing for these destinations from a bounded [TensorPool](../tensors/pools.md).
The rule/overwrite/add contract is the same with a pool; a newly checked-out
readable TensorMut must still be initialized. Live leaf-gradient slots are not recycled.

The tensor-level rule receives an initialized `&mut TensorMut` destination
and an `Overwrite` / `Add` mode; it does not return a newly allocated Tensor.
Its scalar `UnaryBackward` implementation sees neither. The store chooses the
mode from `Slot::active`, never by inspecting whether stored gradients are zero.

On first use the store allocates one independent contiguous CPU gradient buffer
with the differentiated input's logical shape. Unpooled allocations request
64-byte alignment; pooled backing guarantees eight-byte alignment. It initializes
the buffer once before exposing it to the safe callback. After `GradStore::reset`,
the existing buffer is overwritten directly: no clear, contribution allocation,
or destination read is performed. Additional contributions are added in the same
traversal that evaluates the scalar backward rule, not through a temporary Tensor
and a later `add_assign` pass. The mode is selected outside the element loop.
Overwrite retains RawTensor's packet traversal; accumulation uses its existing
generation loop and joint offset projection, with a flat loop for dense inputs.

Detached leaf contributions target the persistent GradStore directly. Intermediate
nodes still use per-pass pending buffers, but each unary contribution writes into
the shared destination rather than allocating another result. The root cotangent
is borrowed read-only instead of being unconditionally copied. When the caller
uses a retained gradient as the seed, that alias alone is copied before writing.
Without `GradStore::with_pool`, intermediate backing is released after each pass.
The optional pool reuses that backing; graph bookkeeping and remaining arithmetic
temporaries still allocate, so this does not make the whole pass allocation-free.

Reused destinations must not alias saved forward tensors. The walker checks the
reachable graph before writing and returns `AliasedMutation` on a conflict; copy
a retained gradient explicitly before using it as a saved forward operand. The
existing read/write guards still protect saved values and borrowed gradient
slices. These checks introduce no version counters, snapshots of normal forward
values, pointer tagging, or copy-on-write.
The alias index omits privately owned gradients using the existing Rc ownership
counts; no other saved Tensor can share those buffers. This only skips redundant
checking work. Shared handles remain supported and do not prevent buffer reuse.

A newly computed slot is published only after success. An error or unwind after
mutable destination access invalidates the whole accumulation window, including
earlier successful losses. `get`, `len`, `is_empty`, further accumulation and
optimizer consumption reject that failed window until reset and complete redo.
Preflight failure before mutation preserves the earlier window. This remains
nontransactional: no rollback buffer is created, and retained Tensor aliases
cannot be revoked by the validity flag. See [window recovery](../tensors/autograd.md#accumulation-windows-and-failure).
Direct accumulation
can change floating-point association: `(old + a) + b` need not equal
`old + (a + b)`. The local derivative and its full/approximate policy are not
changed, and numerical zero is never used to skip a contribution.

Tests: destination allocation and alias checks (`clumsy-tensor/tests/gradient_destinations.rs`)
and existing unary gradient cases (`clumsy-tensor/tests/bound_unary.rs`).
Native entries and the typed CPU adapter use their declared primal and cotangent
signatures under the same overwrite/add contract. Graph-building backward
requires an admitted operation-owned recipe; see
[higher-order support](#first-order-is-not-automatically-higher-order).

The six bindings have these local reference rules for incoming gradient `g`:

| Binding | Input contribution |
|---|---|
| UAdd / USub | g, bit-preserving |
| UMul(c) | g * c in the gradient working type |
| UDiv(c) | g.div_full(c) |
| UPowf(p) | g * (p * UPowf(p - 1) applied to x) on the differentiable real domain, with the guards below |
| UPowi(n) | g * ((n as gradient_type) * powi(x, n - 1)), subtracting in U32 |

Narrow compute rules decode the primal and return F32 gradients, without rounding
them back into F16/BF16/FP8. They are arithmetic derivatives/surrogates, not
quantization-scale, clipping, or encoder adjoints. Tensor narrow training is
limited to the declared [supported signatures](#supported-operations) and
[precision contracts](../tensors/precision-contracts.md).

### Power boundaries and approximation

Zero exponent is structurally constant: return positive zero even for nonfinite
input/seed. Exponent one returns the incoming seed unchanged. These choices avoid
spurious `0 * infinity`, `pow(NaN, 0)` contamination, and `output / input` at zero.
Other cases do not skip arithmetic merely because the seed is numerically zero.
In binary floating point, `UPowf(0.5)` at zero with a zero seed follows `0 * infinity` and yields
NaN. Non-real powers of negative bases also yield NaN under the stated formula.
Strictly negative inputs require a finite integer exponent for this local rule;
the check uses the original exponent, since subtracting one can erase a tiny
fractional exponent and otherwise produce a spurious finite gradient.

Negative integer-exponent inputs use the original exponent's parity, not the
potentially rounded `p - 1` parity. UPowi never converts its exponent to F32 for
power evaluation; only the derivative coefficient is converted and may round.
All other products and exponent subtraction follow the gradient working format.
No universal correctly-rounded-gradient or fixed-ULP promise is made.

For Decimal `UPowf(p)`, a negative base with nonintegral `p` fails in forward,
and the singular derivative at zero for `0 < p < 1` fails by division by zero.
The derivative uses the exact `p - 1` when it fits. Otherwise it uses the
saved output divided by the input to preserve the original power's sign.
At zero with `p > 1`, the slope is zero without a singular division.

The exponent derivative is not evaluated. In particular, UPowf(3) at -2 has base
gradient 12 without attempting `log(-2)` for an unused exponent gradient. Full
working math is retained for backward division and Powf; forward approximation
is not automatically inherited by backward. See [Arithmetic policy](arithmetic-policy.md)
and the local rules (`clumsy-compute/src/ops/bound/backward.rs`).

### First order is not automatically higher order

Detached `backward` and `GradStore::accumulate` use direct destinations. Admitted
same-domain F32/F64 rules, including polynomial arithmetic and Clamp, also
support `BackwardMode::Recorded`. Compute-owned `UnaryVjpRecipe` implementations evaluate
through either the scalar algebra or the Tensor algebra. The latter records ordinary
operations while retaining the actual configured scalar and incoming seed history.
For example, Sqr preserves `g*(2*x)` and Cube preserves `g*((3*x)*x)` in both paths.
Tensor contains no duplicate polynomial derivative formulas.

Unary rules without a graph recipe return `HigherOrderNotSupported` during graph preflight. Custom
CPU rules can provide an explicit recipe under the same domain restrictions;
implementing only scalar `UnaryBackward` does not admit a graph rule. Mixed and
narrow cotangent adapters remain first-order. The complete admitted set is listed
in the [autograd guide](../tensors/autograd.md).

See [functional gradients and Hessian products](../tensors/autograd.md#functional-gradients-and-hessian-products)
for selected-leaf APIs, joint Hessian blocks, tracked directions, constant-to-zero
transitions and qualification boundaries. Scalar VJP values are never silently
advertised as a differentiable graph by detaching a local gradient buffer.

Saved Tensor values share live storage: do not mutate saved inputs/outputs
through TensorMut between forward and backward. There are no version counters,
snapshots, or copy-on-write. Storage read guards remain held while invoking the
local rule.
