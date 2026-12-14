# Arithmetic policy

Choose arithmetic behavior through the operation's configuration and the
build settings consumed by that operation. Placement alone does not select a
numerical policy.

## Choose the control

| Control | Scope | Canonical owner |
| --- | --- | --- |
| `Policy::Full` / `Approx` | Per-operation arithmetic leaf; Full is the source default, Approx falls back where no approximate leaf exists | [`Policy`][ops] |
| `clumsy.math.*.policy` | Build-time defaults; explicit operation policies remain explicit | [Configuration](build-configuration.md), individual operations |
| `NumericalPolicy` | Build-time algorithm preference at participating consumers | [Numerical algorithm policy](build-configuration.md#numerical-algorithm-policy) |
| Algebraic arithmetic / `strict-math` | Permission for selected F32/F64 transformations and AMD F32-to-F16 producer/conversion combination | [Algebraic contract][ops], [implementation][algebraic], [conversions](conversions.md#compile-time-native-leaves) |
| Execution and FTZ settings | Operation-specific backend choice and subnormal permission | [`Sqrt`][sqrt], [build configuration](build-configuration.md) |

Full selects the type's full-precision leaf; it is not a universal
correct-rounding guarantee for compound functions. Approx's accuracy and
special-value behavior depend on the dtype and target. Read the leaf's
contract before accepting its numerical range.

Ordinary F32/F64 Add/Sub/Mul and some composed operations use algebraic
arithmetic: reassociation, contraction and signed-zero changes are permitted.
`strict-math` restores ordinary evaluation. Full/Accurate formulas,
activation VJPs and full division are protected by default;
`clumsy.math.algebraic_on_accurate=On` relaxes the participating formulas
unless `strict-math` is enabled. This is independent of choosing Approx.
An `#[algebraic]` expression can also use `F16x2`'s existing binary operators;
the attribute does not relax their per-lane binary16 rounding.

## Strict math is opt-in

**Clumsy is not strict by default.** The `strict-math` Cargo feature is disabled
unless a consumer enables it. Full is the default operation policy, but Full
does not enable strict math. Conversely, strict math does not turn an explicitly
selected Approx leaf into Full or replace its documented accuracy bounds.

For a Compute build from this workspace:

```sh
cargo build --locked -p clumsy-compute --features strict-math
```

Downstream consumers enable `strict-math` on their `clumsy-compute` dependency.
A custom device package can forward it:

```toml
[features]
strict-math = ["clumsy-compute/strict-math"]
```

Pass that feature to the device image builder as well; `build-hsa` accepts
`--features strict-math` for the device package. Rebuild the affected host code
and native images with matching settings. Enabling a host dependency's feature
does not change an already built device image.

On AMDGPU, strict math additionally preserves the F32 arithmetic boundary before
ordinary F16 narrowing. Non-strict builds permit combining that producer and
conversion, including changes in finite rounding and the sign of zero. The
[conversion contract](conversions.md#compile-time-native-leaves) distinguishes
this from converting a stored input or choosing a narrow arithmetic leaf.

## Find the leaf and its limits

| Operation | Source owner |
| --- | --- |
| Division and integer rounding | [`Div`][ops], [`Division` leaves][division] |
| Explicit FMA and narrow working precision | [`Fma`][ops], [`FusedMulAdd`][fma] |
| Square root, execution override, FTZ and target error bounds | [`Sqrt`][sqrt] |
| Reciprocal square root | [`Rsqrt`][rsqrt] |
| Activation formula variants | [Activation variants](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/VARIANTS.md) |
| RNG transformations and pinned arithmetic choices | [RNG][rng] |

Build settings change defaults, not explicit leaves or serialized explicit
policies. Dtype-specific FMA defaults and operation-object defaults have
different consumers; use their source declarations rather than assuming one
key controls both. An approximate F64 root can be much coarser than a
full-precision F64 result.

## Selection happens once per launch

Operation values travel with the launch. `unswitch` lets a traversal select a
constant policy before entering its element loop. See [operation traits][ops]
and [RawTensor traversal][mapping] for the dispatch contract.

Rebuild matching host and native artifacts after changing configuration or
launch types. Packet layout belongs to the typed launch definitions and artifact
validation, rather than a byte-offset table in this guide.

## Surfaces

`Tensor::div(rhs)` follows the configured `Div::default()`, which is Full in
the source configuration. `Tensor::div_custom(rhs, policy)` supplies an explicit
policy for that launch. [Tensor's division API][tensor] owns capture and
dispatch behavior.

`Tensor::sqrt()` similarly uses the configured default; applying
`Sqrt(policy)` supplies an explicit policy. Custom compute operations can
select explicit `Division` and `FusedMulAdd` leaves.

The shared [`PolicyConfig`][ops] serialization uses the common
`Policy::default()` for an absent policy field, rather than an operation-specific
default. Explicit policies are preserved. [Model serialization](../models/saving.md)
describes how operation configurations are stored.

## Backward stays Full

Forward approximation does not opt derivatives into approximate division.
The [shared backward recipes][backward] own evaluation order and saved-value
provenance. F32/F64 Sqrt uses its saved output in `g / (2 * output)`. Narrow
first-order rules recompute the forward value in F32 with the same operation
policy, as defined by the [narrow adapter][narrow-backward]. Division uses
full-precision divisions for its local derivatives. Its JVP divides the
quotient again, so an approximate forward division does not reach it. Its
Taylor coefficients of order one and up also divide at full precision, but
they are built from the stored forward quotient, so an approximate forward
division carries into them.

Before proposing an approximate derivative, inspect intermediate denominators,
products, accumulation, subnormal and overflow ranges against a matched Full
reference. An implicit clamp or epsilon changes the mathematical operation.
For supported reverse/JVP/Taylor orders and piecewise exceptions, see
[autograd](../tensors/autograd.md#shared-numerical-derivative-rules).

[ops]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops.rs
[algebraic]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/__algebraic.rs
[division]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/division.rs
[fma]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/fused.rs
[sqrt]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/sqrt.rs
[rsqrt]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/rsqrt.rs
[rng]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/rng.rs
[mapping]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/raw_tensor/mapping.rs
[tensor]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/tensor.rs
[backward]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/recipe.rs
[narrow-backward]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/ops/backward/unary.rs
