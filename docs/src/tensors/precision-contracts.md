# Mixed precision and frozen weights

A value's storage dtype does not determine its gradient dtype. An operation resolves
its numerical signature, while each tracked value keeps one fixed cotangent contract.
The graph engine validates contributions against that contract; it does not promote
or cast them according to which branch arrives first.

These are qualified combinations, not a universal dtype-promotion policy:

| Operation | Forward values | Cotangents | Owners |
| --- | --- | --- | --- |
| `operation::invoke(Fma(policy), ...)` | Homogeneous E4M3FN or E5M2 inputs/output | F32 for all three inputs and output | CPU. The CUDA and HIP images export `Fma` for F32 and F64 only |
| Matmul with frozen Q8 right operand | F32/F16/BF16 activation; independently selected F32/F16/BF16 reconstruction | F32 output cotangent; F32 or BF16 input gradient; no packed-weight gradient | CPU/CUDA/HIP |
| Downstream custom operation | Declared by its resolver | Independently declared per input and output | According to its implementations |

The [capability page](../features/clumsy-tensor.md#quantization-and-attention)
lists the cotangent types of the other quantized and paged operations.

Existing operations retain their documented signatures. Leaf admission alone does
not make a following convolution, normalization or arbitrary narrow arithmetic path
trainable. Explicit casts connect implemented combinations; no automatic loss scaler,
master-weight policy, optimizer, quantizer STE or learned-scale rule is implied.

## Explicit narrow forward casts

A tracked F32-to-BF16 cast rounds the forward value and declares a BF16
cotangent. Its first-order backward converts that cotangent to the original
leaf's declared gradient dtype. Other nonidentity tracked casts into F16/BF16
are unsupported. Same-dtype calls retain the value, layout and graph handle.

## Opt-in BF16 projection autocast

Wrap the forward and loss future in `amp::autocast_bf16`; await backward
**outside** it. Tensor and `clumsy_nn::Linear` use the same policy for ordinary
dense projections with F32/BF16 operands. A biased `Linear` uses BF16 matrix
multiplication with bias added before the final output rounding. Loss operations
are not automatically widened: explicitly cast the prediction to F32 if the loss
needs F32. There is no parameter conversion in place, loss scaling, or packed
weight conversion. Explicit `linalg::gemm` policies are not overridden.

```rust
let loss = amp::autocast_bf16(async {
    let prediction = layer.forward_single(&input).await?.to_dtype(DType::F32).await?;
    loss_fn(&prediction, &target).await
}).await?;
gradients.accumulate(&loss, None).await?;
```

Reuse the same `GradStore` across microbatches to accumulate on the original
F32 parameters. Run `cargo run -p clumsy-nn --example train_linear -- --bf16-amp`
for a complete training loop. Without the scope the projection keeps its ordinary dtype.

## FP8 FMA with F32 gradients

Compute's `Fma` implements the ordinary Tensor operation protocol:

```rust
use clumsy_tensor::{F8E4M3FN, Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};
use clumsy_tensor::operation::{self, fma::Fma};
use clumsy_compute::ops::Policy;

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[
        F8E4M3FN::from_f32(1.5), F8E4M3FN::from_f32(-2.0),
    ], &[2])?.with_grad()?;
    let multiplier = Tensor::from_slice(&[F8E4M3FN::from_f32(2.0)], &[])?;
    let addend = Tensor::from_slice(&[F8E4M3FN::from_f32(0.25)], &[])?;
    let y = operation::invoke(Fma(Policy::Full), &[x.clone(), multiplier, addend]).await?;
    let seed = Tensor::from_slice(&[1e-12f32, 2e-12], &[2])?;
    let gradients = backward(&y, Some(&seed), BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f32>()?, [2e-12, 4e-12]);
    Ok(())
}
```

The seed never passes through FP8. Passing `None` likewise constructs implicit ones
in F32. Trainable multipliers/addends receive their own F32 gradients, reduced to
their original broadcast shapes. Repeated operand identities accumulate normally.
Use `transfer::prepare_inputs` before `invoke` for inputs on different owners, so transfer
VJPs remain outside the opaque forward and return gradients to the original owners.

Forward calls compute's existing `Fma` and preserves `Policy::Full`/`Approx`. FP8
`Full` uses F32 FMA with direct, finite-saturating FP8 conversion on every target.
FP8 `Approx` uses F16 working FMA when the device compilation has `FP16_NATIVE`,
and the `Full` path otherwise. The native-half intermediate can change the final FP8 rounding; F32
gradient storage must not silently change that forward choice. NaN payload/sign
are not guaranteed. This is reference execution, not FP8 Tensor Core throughput.

Backward uses the declared real-arithmetic rules at the saved decoded operands:
`dx = g * multiplier`, `dm = g * x`, `dc = g`, with broadcast reductions in F32.
It does not differentiate rounding or clip gradients when the forward saturates.
Concrete zero seeds still execute arithmetic, including nonfinite products.
The same producer participates in forward capture with its existing FMA policy
description. Graph-producing FMA backward is not supplied by this signature.

## Frozen Q8 does not mean disconnected activations

[Quantized weights](quantization.md#gradients-through-quantized-weights) explains the
matrix path. Backward consumes the saved encoded view, including its offset and
selected reconstruction. F32 gradients do not select F32 weight reconstruction.
Only dense activations receive gradients; importing packed codes does not create
trainable code/scaling parameters. A narrow output can be cast explicitly to F32
before operations requiring F32 backward. Encoded capture, streamed backward
residency and full QLoRA qualification remain separate.

## Different local arithmetic, one edge contract

The independent `precision_contracts` consumer demonstrates two important cases:

- An FP8 leaf receives F32 contributions from both FMA and a custom F64-compute
  branch. The latter explicitly converts its gradient after F64 arithmetic. A
  rounding-boundary fixture detects premature narrowing and remains unchanged
  when the branches are constructed in the opposite order.
- One custom operation accepts an F32 input with F64 gradients and an F64 input
  with F32 gradients. A `1e-50` F64 seed is retained for the former and explicitly
  rounds to zero for the latter. There is no single gradient dtype for the node.

Run [precision_contracts.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/custom-operation-example/examples/precision_contracts.rs) from the repository root:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-operation-example/Cargo.toml \
  --example precision_contracts
```

This executable uses only the production graph API. Its custom rules are CPU
examples; this does not
automatically export arbitrary Rust scalar code to a GPU. The generic traversal
and gradient store need no operation/dtype cases for either example.

## Custom scalar precision

For example, a downstream CPU scalar operation can compute F32 values while its
actual Tensor VJP uses F64 seeds and destinations:

```rust
use clumsy_compute::ops::{UnaryOp, UnaryBackward};
use clumsy_tensor::{DType, Result, Tensor};
use clumsy_tensor::autograd::{backward, BackwardMode};

struct Cube;
impl UnaryOp<f32> for Cube {
    type Output = f32;
    fn scalar(&self, x: f32) -> f32 { x * x * x }
}
impl UnaryBackward<f32> for Cube {
    type InputGrad = f64;
    type OutputGrad = f64;
    fn backward(&self, x: f32, _: f32, g: f64) -> f64 {
        3.0 * f64::from(x) * f64::from(x) * g
    }
}
fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f32, 3.0], &[2])?.with_grad_dtype(DType::F64)?;
    let loss = x.apply(Cube).await?.sum(.., false).await?;
    let gradients = backward(&loss, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [12.0, 27.0]);
    Ok(())
}
```

The operation uses the typed CPU unary adapter. Its F32 primal and F64
cotangent services are independent; `sum(.., false)` and the implicit root seed preserve
the F64 contract. This does not export a corresponding native unary kernel.
The [custom-operation interface](custom-operations.md) also supports Tensor-expression
and direct-write VJPs rather than requiring a scalar implementation.
