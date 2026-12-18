# Batch-axis lifting with vmap

`vmap` evaluates an async callback once over an entire mapped axis. The callback
receives `BatchedTensor` views whose logical shapes exclude that axis. Explicit
operation rules lower the batch into ordinary Tensor operations; the numerical
kernels and derivative graph remain the existing Tensor implementation.

This first interface uses an explicit callback type. It does not transform
an arbitrary existing closure accepting `&Tensor`.

## Inputs, outputs and shared parameters

```rust
use clumsy_tensor::{Tensor,vmap};
use clumsy_tensor::autograd;

# clumsy_runtime::block_on(async {
let x=Tensor::from_slice(&[1f64,2.,3.,4.,5.,6.,7.,8.],&[2,2,2])?.with_grad()?;
let w=Tensor::from_slice(&[0.25f64,-0.5],&[2,1])?.with_grad()?;
let [losses]=vmap([&x,&w],[Some(0),None],[Some(0)],async |[x,w]| {
    // x is logically [2,2], w is [2,1]; mean reduces one sample.
    Ok([x.matmul(&w).await?.sqr().await?.mean_all().await?])
}).await?;
assert_eq!(losses.layout().dims().collect::<Vec<_>>(),[2]);
let gradients=autograd::grad(&losses.sum(.., false).await?,&[&x,&w]).await?;
assert_eq!(gradients[1].layout().dims().collect::<Vec<_>>(),[2,1]);
# Ok::<(),clumsy_tensor::Error>(())
# })?;
# Ok::<(),clumsy_tensor::Error>(())
```

| Setting | Meaning |
| --- | --- |
| Input `Some(axis)` | Map the indicated physical dimension; remove it from the callback's logical shape |
| Input `None` | Share the entire input across all examples |
| Output `Some(axis)` | Insert/place the mapped dimension at this output position |
| Output `None` | Return an unmapped value; a mapped result cannot discard its axis |
| Negative axis | Count backward from the input rank, or output logical rank plus one |
| `Vmap::with_axis_size(n)` | Supply an explicit size, including zero, for maps without mapped inputs |

Every mapped extent must agree exactly. A mapped extent of one does not
broadcast to a larger mapped extent. Ordinary logical broadcasting still works
inside each sample. An unmapped output with a requested mapped output axis
broadcasts to the batch size and retains its original graph.

Use `Vmap::new(in_axes,out_axes).with_axis_size(n).run(inputs,body)` for an
explicit size. It must also agree with every mapped input. Zero inputs are
allowed with an explicit size; at least one output is required.

A captured Tensor can be introduced with `BatchedTensor::unmapped(value)`.
This retains its actual tracked identity. Shared-parameter gradients from an
outer batch loss sum the contributions of all examples.

## Operation rules

| Family | Batch behavior |
| --- | --- |
| Scalar unary `apply`, the named unary methods, the special functions, arithmetic, comparisons | Apply elementwise while retaining the mapped dimension |
| Binary operations, including `maximum` and `minimum`, and `where_cond` | Align logical ranks after the protected batch axis; shared operands broadcast across the batch |
| `matmul`, `matmul_with` | Protect the mapped axis separately from ordinary matrix batch dimensions; each logical operand still needs rank at least two |
| `sum_all`, `mean_all`, `sum_to_shape`, `mean_to_shape` | Reduce logical sample dimensions; mean uses the logical sample's divisor |
| `reshape`, `permute`, `broadcast_as`, `narrow`, `cat` | Interpret dimensions in the logical sample |
| `contiguous`, `to_dtype`, `detach`, `ones_like` | Use the corresponding ordinary Tensor operation |

The vmap column of the [capability page](../features/clumsy-tensor.md#differentiation)
says, operation by operation, whether a `BatchedTensor` method exists.

`reshape` is async because moving a nonleading mapped axis can require packing
the physical view. It uses recorded copy/reshape operations. Offset and strided
inputs are supported by the applicable underlying operation.

An empty batch still invokes the callback once. For example, a decimal input
of physical shape `[0,4]`, mapped on axis zero, has logical samples of shape
`[4]`; its mean is a valid empty result of shape `[0]`. Physical `[2,0]`,
mapped on axis zero, has empty logical samples, so decimal mean rejects a
zero divisor. Empty sums preserve the ordinary zero convention.

The view provides metadata but no raw Tensor/storage escape or scalar payload
extraction. Mapped views expire when the invocation returns, fails, is
cancelled or unwinds. Values from different invocations cannot be combined.
Independent interleaved futures have separate contexts.

## Differentiation and capture

Returned values are ordinary Tensors. Outer `grad_graph`, `vjp_graph`,
`jvp_graph`, `hvp_graph` and `taylor_graph` follow the recorded physical graph.
Axis moves, inserted logical singleton dimensions, shared-input broadcasting
and sample reductions keep their existing adjoints. Actual seeds, directions
and Taylor coefficients can remain dependencies of later derivatives.

This does not yet provide inner `vmap(grad(...))` for per-example shared-parameter
gradients, or mapping an existing `BatchedTensor` to form nested batch levels.
Those require additional transform rules. The callback is executed once, so
host side effects happen once and are not rolled back on an error.

Forward capture records the ordinary whole-batch operation graph. A failed
`vmap` invalidates the capture even if its error is caught inside the capture
callback. Capture, dtype, backend and derivative admission still belong to each
underlying operation. A method on `BatchedTensor` does not add missing decimal
elementary functions, capture descriptions or native registrations.

## Decimal neural example and checks

[vmap_neural.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/vmap_neural.rs) maps three logical two-by-two samples through
`tanh(X W + b) V + c` with shared DECIMAL512 parameters. Its input batch axis
is in the middle and its prediction batch axis is last. It computes sample
losses, shared/input gradients, an HVP, Taylor coefficients through degree
three, and later gradients through the actual VJP seed and highest input
coefficient. Inputs include a `1e-100` decimal tail.

```sh
CLUMSY_DEVICE=cpu cargo run --locked --offline -p clumsy-tensor \
  --no-default-features --example vmap_neural
cargo test --locked --offline -p clumsy-tensor --no-default-features \
  --test vmap --test vmap_autograd --test vmap_neural \
  -- --nocapture
cargo test --locked --offline -p clumsy-tensor --features cuda,hip \
  --test vmap \
  -- --include-ignored --nocapture --test-threads=1
```

The decimal neural and autograd tests run on CPU. The native `vmap` target
retains its non-decimal numerical coverage and empty-decimal metadata cases.
Native commands require the matching built-in images described in
[Scientific execution on CUDA and HIP](scientific-native-gpu.md).

The tests distinguish batch/logical broadcasting even when their extents
coincide, check offset/strided and empty inputs, and verify callback lifetime
and capture behavior. The decimal polynomial checks retain sub-F64 tails at
both widths. The neural test compares 120 values against separate scalar
matrix, chain-rule and Taylor formulas; it is a batching/derivative regression,
not a new independent proof of scalar correct rounding. The scalar decimal
primitives have their separate MPFR fixtures.

See [BigDecimal scientific execution](bigdecimal-scientific.md) for numerical
guarantees and [Completing higher-order differentiation](higher-order-differentiation.md)
for operation-level derivative requirements.
