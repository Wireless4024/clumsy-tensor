# Completing higher-order differentiation

Forward and first backward kernels are only part of higher-order support. An
operation must retain the correct dependencies when its derivative is itself
differentiated, propagate actual directions and Taylor coefficients, and remain
executable on the requested dtype and owner.

This guide describes the production interfaces and how to close an operation's
derivative surface. It does not imply every Tensor operation already supports
BigDecimal.

## Distinct execution modes

| Surface | Required behavior | Main owner |
| --- | --- | --- |
| Terminal VJP | Apply the actual cotangent and accumulate requested slots | `UnaryBackward`, family kernels, `GradientSink` |
| Graph VJP | Recorded expressions retaining primal and seed histories | Compute recipes, `SingleRule::backward`, custom `Vjp::gradients` |
| JVP | Supplied directions; absent is distinct from numerical zero | `SingleRule::tangent`, custom `Jvp` |
| Automatic Taylor | All requested coefficient degrees in one graph walk | `SingleRule::taylor`, custom `Taylor` |
| Jet | Repeated JVP with exact order normalization | `autograd/jet.rs` |
| Jacobian/Hessian actions | Transform rules plus basis construction and shape assembly | `autograd/jacobian.rs`, `functional.rs` |

Taylor stores normalized coefficients: degree `k` is the derivative divided by
`k!`. Do not apply another factorial. Graph variants explicitly control recording,
including inside an outer `no_grad` scope; verify restoration after success and
failure.

## 1. Specify the mathematical and numerical contract

State the real operation, domain, broadcasting and derivative convention.
Autograd differentiates that real operation at the stored values; it does not
differentiate the discrete rounding map of the representation.

Decimal primitives round half-even at 28 or 144 significant digits. Derivative
expressions use the same arithmetic. Correct primitive rounding does not promise
all final digits after ill-conditioning, accumulated roundoff, cancellation
outside the accumulator's capacity or discretization.

State the primitive sequence where rounding matters. Cube uses a rounded square
followed by rounded multiplication; its derivative recipe represents the real
cubic rather than coefficient rounding.

Current nonsmooth conventions are:

- Abs uses sign, with derivative zero at zero.
- Min/max split ties equally between input positions; repeated inputs accumulate
  the full contribution.
- Where treats its mask as fixed metadata and differentiates value branches.

Taylor at Abs zero or min/max ties uses that fixed-subgradient convention.
It does not claim a unique analytic Taylor expansion at a kink.

## 2. Establish first-order backward

Unary compute operations implement `UnaryBackward` and export a native backward
entry through the arity catalogue. A full-value bound parameter must survive
the backward argument ABI as well as forward.

Tensor families use their existing rule owner and `GradientSink`:

- `Value` carries a contribution, including numerical zero with history.
- `Zero` is a structural zero.
- `Unrequested` is a slot the current request does not need.

Finalize every requested slot once. Repeated input positions must add their
contributions. Broadcast inputs require reduction to their original shapes.

For writable kernels, Overwrite must not read an uninitialized destination.
Add may read initialized destination values. Check fresh, reset, reused and
accumulating gradient windows, readable strides and actual seeds.

## 3. Make backward differentiable

The shared compute recipe interfaces are `AsyncUnaryVjpRecipe<T>` and
`AsyncUnaryVjpAlgebra<T>` in
`clumsy-compute/src/ops/backward/recipe.rs`. Tensor's algebra in
`clumsy-tensor/src/autograd/unary/graph.rs` records those operations. Extend
the decimal recipe registrations for a new width or supported unary operation.

For other built-ins, `operation/record.rs` adapts `SingleRule<N>` to the same
producer/sink used by custom operations. A custom `TensorOperation` uses its
`Vjp` implementation and save set.

Use the actual supplied cotangent. Replacing it with ones, reading it into a
host vector, detaching it or rebuilding a numerically equal constant loses
higher-order dependencies.

For example, Abs at `x=-2` with seed `g=x²` gives VJP `-4`. Differentiating that
returned expression with respect to `x` gives `4`. A detached seed gives zero.

Freeze only the decisions defining the derivative convention. Branch comparisons
are fixed; values, seeds and coefficients retain history. Graph admission must
cover the transitive operations emitted by backward, not just its input dtype.

## 4. Separate metadata from numerical value ports

Automatic Taylor constructs a series for every recorded numerical input.
An integer mask is not such an input merely because a forward kernel has three
pointers. Checkpoint boundaries can also carry explicit frozen metadata ports;
the optional-series interface does not turn integer masks or indices into
numerical Taylor inputs.

Where records two value ports and retains its mask separately. Its native kernel
still receives mask, true values and false values. Captured tensors must remain
visible to alias protection:

- `Recorded::saved_values` exposes retained dependencies.
- `SingleRule::saved_values` forwards into that inventory.
- A captured mask/index Tensor must be visited there.

Otherwise a saved mask can alias a reused GradStore destination and be overwritten
during backward. The test
`saved_selection_mask_cannot_alias_a_reused_gradient` verifies rejection before
old gradient bytes change.

A detached retained handle preserves ownership, not a numerical snapshot.
Existing TensorMut restrictions on modifying saved forward values still apply;
there is no new copy-on-write or mutation versioning.

Keep both numerical branches in the producer. An unselected branch containing
an unsupported tracked operation must still fail transform preflight.

## 5. Add JVP with actual directions

JVP applies the Jacobian to the supplied direction. Same-domain elementwise unary
operations can apply the shared derivative recipe to that direction because
their Jacobians are diagonal.

`None` means no contribution along an edge. An explicit zero Tensor can retain
history. Restore the complete output shape after substituting scalar zeros for
absent directions.

Use the same primal decisions and tie convention as VJP. Preserve existing
primitive arithmetic order and NaN/signed-zero behavior. Decimal predicate
factors select exact ZERO/ONE/TWO constants, avoiding incidental integer-to-decimal
casts. Decimal min/max select the winning direction directly; a blend against an
unselected large direction can erase its significant digits. Mask non-tie lanes
before averaging tied directions with rounded sum then division by two, so
unused arithmetic cannot overflow.

Check a retained JVP differentiated again, including a direction dependent on a
primal. A working first JVP does not qualify every operation it emits.

## 6. Add an explicit Taylor rule

Implement the capability and coefficient callback. Keep the supplied original
output as degree zero and propagate positive degrees with typed constants:

- Add/subtract combine matching degrees.
- Product uses Cauchy convolution.
- Division solves each quotient coefficient using earlier ones.
- Fixed-mask Where selects equal-degree branch coefficients.
- Abs multiplies coefficients by the fixed primal sign.
- Min/max use fixed winner/tie factors.
- Numerical casts convert each actual coefficient to the destination dtype.

Use `coefficient(k)` for finite-support inputs; it supplies shaped structural
zeros beyond the supplied list. Do not truncate every input to the shortest list.

Decimal recurrences should divide by an exactly constructed integer order.
Multiplication by an F64 approximation to `1/k` can lose decimal precision
before the recurrence starts. Current jet normalization and elementary Taylor recurrences use exact
decimal integer factors and divisors. The dtype-aware `degree_scale` helper
keeps primitive normalization unchanged.

Exp uses its ordinary exponential recurrence. Expm1 keeps the original
expm1 value at degree zero and generates positive degrees from an Exp series.
Tanh starts from the separately certified TanhSlope, preserving derivatives
when the primal has rounded to one or minus one. TanhSlope has its own Taylor
rule from `s' = -2*x'*tanh(x)*s`, so returned slope graphs remain admissible.
Default and Accurate decimal Tanh both use this rule; primitive Native Tanh
retains its existing rejection.

Decimal Sqrt solves `y*y=x` coefficient by coefficient, dividing by `2*y0`.
The integer two is constructed exactly; multiplication and division use ordinary
decimal rounding. Decimal Log uses `y'=x'/x`, with an inverse series
initialized by exact one divided by the actual input. Its degree factors use
`degree_scale`; neither `1/k` nor an input coefficient passes through F64.
Both decimal Sqrt policies use the certified scalar evaluator and admit Taylor;
primitive Approx Sqrt retains its existing rejection. At a zero square-root
primal, the derivative is singular and division fails instead of inventing a
finite coefficient.

Decimal Sin/Cos propagate their paired series using
`s_k=sum(j*x_j*c_(k-j))/k` and `c_k=-sum(j*x_j*s_(k-j))/k`.
Degree factors and divisors use `degree_scale`. The selected original output
and the opposite function of the actual degree-zero input remain in the graph.
Qualification differentiates the third coefficient with respect to the primal
input as well as all three supplied coefficient producers, including the
nonleaf first/third coefficients. Near-extremum checks use relative error on
nonzero slopes; numerical-zero cases require exact zero and retain the later
nonzero derivative orders.

Decimal Recip retains `y_k=-sum(x_j*y_(k-j))/x_0`. Rsqrt uses the differential
identity `2*x*y'+x'*y=0`, giving
`y_k=-sum((2k-j)*x_j*y_(k-j))/(2k*x_0)`. Log1p uses
`y_k=(k*x_k-sum((k-j)*x_j*y_(k-j)))/(k*(1+x_0))`.
The actual input, saved primal output and coefficient producers remain tracked;
integer factors use `degree_scale`. In particular, Log1p retains the addition
history when `1+x_0` rounds to one. Both decimal Recip/Rsqrt policies admit
these recurrences; primitive Approx policies remain rejected. Full primitive
Rsqrt gains Taylor support without changing its forward or VJP leaves.

Decimal Log2/Log10 use `(g/x)/ln(base)` in both terminal and graph VJP.
Their direct Taylor recurrence is
`y_k=(k*x_k/ln(base)-sum((k-j)*x_j*y_(k-j)))/(k*x_0)`.
The certified base constant stays in the matching decimal dtype; integer
factors use `degree_scale`. Exact-power and zero-primal results retain the
input, seed and coefficient histories. The
[Log2/Log10 qualification](bigdecimal-scientific.md#base-two-and-base-ten-logarithms)
checks nonzero derivatives through fourth order and all later third-coefficient
partials on CPU.

Decimal Exp2 uses `(g*y)*ln(2)` and Cbrt uses `g/(3*(y*y))` in both
terminal and graph VJP. Their saved outputs and incoming seeds retain history.
Automatic Taylor follows `y'=ln(2)*x'*y` and `3*x*y'=x'*y` respectively;
integer factors and ln(2) remain in the matching decimal dtype. Cbrt supports
negative primals, while its derivative at zero is singular and fails through
finite decimal division. The
[Exp2/Cbrt qualification](bigdecimal-scientific.md#base-two-exponential-and-real-cube-root)
covers fourth derivatives, all third-coefficient partials, mapped derivatives
and finite-domain failure behavior on CPU.

Compare automatic Taylor with jet on a smooth problem and with independent
analytic coefficient formulas. Agreement between two paths sharing a broken
derivative is not an independent reference. Differentiate retained coefficients
with respect to both primal and coefficient leaves.

Opaque checkpoint regions prepare their replay before coefficient propagation.
`Recorded::prepare_taylor` returns request-local `PreparedTaylor` state. The
Taylor walker recursively preflights every declared differentiable replay output,
including inactive paths and unused outputs. Frozen integer dependencies receive
no series. A replay output disconnected from the supplied coefficients stays
structurally absent through downstream propagation; public result assembly
creates its shaped zeros. Explicit numerical-zero coefficients remain active
and retain their histories. Order-zero requests return the original values
without replay or Taylor capability checks.

## 7. Close shape and assembly dependencies

Graph Jacobians use copy, reshape, permute and cat. Cat's adjoint uses narrow;
narrow's adjoint places the actual gradient into the original shape.

Registered decimals use zero-prefix / actual-gradient / zero-suffix concatenation
for narrow backward, avoiding the separate general indexing/scatter family.
Primitives retain their index-add implementation.

Test both Jacobian orientations and differentiate the assembled result again.
A numerically correct Jacobian with detached assembly does not qualify.
The decimal test uses `F(x,y) = [x³ + 2xy, y²]` at `x=1+δ` and `y=2−δ`,
with `δ=10^-18` or `10^-100`. It checks both Jacobian algorithms, graph variants,
a Hessian and HVP. F64 input approximations would discard these tails.

Also test repeated cat inputs, empty subranges, transposed/offset inputs,
broadcasts, and seeds retaining their histories.

## Current registered-decimal surface

This table describes implemented transformation rules. Backend evidence is
separate in [BigDecimal scientific execution](bigdecimal-scientific.md).

| Family | Terminal VJP | Graph VJP/JVP | Automatic Taylor |
| --- | --- | --- | --- |
| Add/Sub/Mul/Div | Yes | Yes | Yes |
| Identity/Neg/Sqr/Cube and bound arithmetic | Yes | Yes | Yes |
| Sum/mean, reshape, permute, broadcast, copy | Yes | Yes | Yes |
| F32/F64 and decimal softmax | Same-width Tensor recipe | Yes | Ordinary-coefficient softmax recurrence |
| BF16 softmax | BF16 or F32 cotangent | No | No |
| Where | Yes | Yes | Yes |
| Abs and binary min/max | Yes | Yes | Fixed-subgradient convention |
| Narrow/cat | Yes | Yes | Yes |
| F32/F64 ↔ each decimal width | Yes | Yes | Coefficientwise real-cast convention |
| Device transfer on CPU/CUDA/HIP | Yes | Yes | Coefficientwise logical transfer |
| Deterministic checkpoint replay | Declared cotangent contract | Matching dense primal/cotangent domains | Prepared whole-series replay |
| General indexing/scatter | No decimal registration | No | No |
| Decimal GEMM | Same-width matrix adjoints | Yes, with broadcast reductions | Matrix Cauchy convolution |
| Exp, Exp2, Expm1, Tanh, TanhSlope, Sin, Cos, Sqrt, Cbrt, Log, Recip, Rsqrt, Log1p, Log2, Log10 | Stable same-width rules | Yes, including returned derivative graphs | Exact decimal degree scaling |
| [Sigmoid, SiLU, ELU, GELU, Erf, NormCdf](bigdecimal-scientific.md#activations-and-statistics) | Same-width rules | Yes, including returned derivative graphs | No |
| Gamma, LogGammaCoefficient, Polygamma, ZetaCoefficient | Same-width rules | Yes, including returned derivative graphs | Normalized-coefficient composition |
| Remaining elementary functions | Not registered | Not registered | Not registered |

Checkpoint graph VJP, terminal/graph JVP and automatic Taylor replay admit
matching dense F32, F64, DECIMAL128 and DECIMAL512 domains. Decimal numerical
entries are host-only; shared admission does not provide CUDA/HIP exports.
All boundary values and output specifications share one exact device owner.
Every reachable interior operation must support the requested transform. See the
[native scientific acceptance](scientific-native-gpu.md) for executed coverage.

Decimal GEMM's host entries use the shared worker and its explicit wider
coefficient/I64-scale contract. `big_decimal_gemm.rs` checks a weighted cubic
matrix polynomial, both matrix adjoints, retained seeds/directions, Hessian/HVP,
and normalized Taylor/jet through degree three for each registered width.

The dedicated DECIMAL512 neural ODE now combines exact decimal inputs,
portable GEMM, stable tanh, fourth-order Taylor stepping, parameter gradients,
a Hessian-vector product and an SGD update. Its independent MPFR reference
checks the finite Taylor map and derivatives with a declared application
error bound; it does not certify continuous ODE discretization error.

The registered decimal surface now includes sine/cosine, logarithm, square
root, reciprocal, reciprocal square root, Log1p, Log2/Log10 and context-aware
constants. Further elementary coverage and general indexing/scatter remain
where required by applications.
The shared scientific constructors, uniform/explicit/normalized grids and both
ODE coefficient engines have a focused DECIMAL512 consumer on CPU.
It checks a three-step P3 map, nonzero mesh and mixed third derivatives, and
nonleaf seed histories against an exact rational reference; both coefficient
engines divide by exact decimal integer degrees. See
[exact decimal grids and ODE coefficients](bigdecimal-scientific.md#exact-decimal512-time-grids-and-ode-coefficients).
The focused [decimal normalization and diagnostics consumer](bigdecimal-scientific.md#exact-decimal512-normalization-and-diagnostics)
now qualifies exact affine constants inside physical jets, nonzero later
producer/viscosity derivatives, zero-valued jets with nonzero histories, and
offset-transposed inputs. Its norm is detached host inspection; original
gradient handles retain later derivatives. The
[lossless decimal checkpoint/export consumer](bigdecimal-scientific.md#exact-decimal512-checkpoints-and-reference-exports)
now verifies real sampled-update continuation, exact stored pairs and fresh
graphs rebuilt from restored state. Exporting live first gradients leaves
nonzero later viscosity and mixed/third jet derivatives available on the
original handles. Files contain logical values/shapes, not autograd graphs.
The [exact decimal observation/inverse-fit consumer](bigdecimal-scientific.md#exact-decimal512-observations-and-inverse-fitting)
now trains through the shared matrix field with fixed analytic data. Raw
damping and initial-state square producers retain nonzero HVP, mixed and third
derivatives under both coefficient engines. Exact-value continuation rebuilds
fresh graphs; exporting gradients leaves original handles available for later
differentiation. The independent oracle checks the finite P3 objective at each
stored state and rounded SGD transitions. The
[shared decimal neural observation fit](bigdecimal-scientific.md#exact-decimal512-neural-observation-fitting)
now differentiates both coefficient engines through a live raw-hidden-bias
square and accurate-Tanh MLP. All parameter gradients, HVP components, tracked
seed history, mixed output-weight derivatives and a selected third derivative
remain nonzero after first-gradient export. A direct P3 neural formula with
directed MPFR dual and nilpotent algebras independently checks the actual
stored optimizer states. Full/split/resume/replay reconstructs fresh graphs;
the independent checker also reads and validates actual checkpoint/export files.
This fixture holds the initial solver state fixed and verifies forecast values;
it does not claim initial-state or forecast-segment derivatives. Broader F64
neural/physics training remains separate application work.
Native qualification remains specific to the tested dtype, exact owner and
operation path.

The [decimal trajectory regularizer](bigdecimal-scientific.md#exact-decimal512-trajectory-regularization-and-refinement)
now shares the neural rollout and early admission owners. Its exact Tensor
weight, raw hidden bias and raw intervals retain live square producers.
For L=D+rho^2*R, selected second/third derivatives through raw bias or mesh s
verify L_rho_s=2*rho*R_s and L_rho_rho_s=2*R_s, with nonzero results under
both coefficient engines and all three backends. At zero, a direct live weight
retains derivative R and a squared raw weight retains curvature2R. The oracle
uses independent direct neural derivatives and dual/nilpotent algebras.
This focused witness covers parameter/mesh/weight history, not new
initial-state/start-time later derivatives. Fixed-horizon continuous state
and penalty errors are detached diagnostics; they do not replace the live
regularization graph.

The explicit [vmap batch view](vmap.md) preserves these rules through mapped
axis placement, logical broadcasting and reductions. Differentiate its returned
Tensor graph outside the callback. Per-example shared-parameter gradients via
inner vmap(grad(...)) need a further transform rule.

## Evidence that closes a capability claim

First reproduce the unsupported boundary, change its owner, then rerun the
discriminating case against analytic or independently rounded expectations.

```sh
cargo test -p clumsy-tensor --no-default-features \
  --test big_decimal_higher_order --test big_decimal_scientific --test big_decimal_gemm
```

When a shared rule changes, run primitive selection, piecewise JVP, composition,
Jacobian, Taylor and gradient-store regressions. Check combined `cuda,wgpu`
builds.

Native qualification must execute the same checks against rebuilt artifacts,
recording exact source candidate and artifact identity. A host test or source
review does not qualify a native backend. Unsupported backends should reject
before execution; optional backend parameter capabilities must not obstruct
unrelated native kernels.

See [Adding a BigDecimal width](adding-bigdecimal-widths.md) for width
registrations, scratch proofs and numerical references.
