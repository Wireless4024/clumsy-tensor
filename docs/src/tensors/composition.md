# Slicing and joining tensors

`Tensor::narrow`, `operation::shape::cat`, and `operation::shape::gather_rows`
compose logical values without deriving gradient
relationships from raw storage addresses. Their first-order backward paths use the
ordinary producer, gradient store, and existing copy/indexing kernels on CPU, CUDA
and HIP. They do not require a new numerical-kernel family.

Matching F32/F64 graph-producing backward is qualified on CPU for this family and
its `index_select`/`index_add` adjoint pair.

Direct `jvp` and `jvp_graph` support the same matching F32/F64 domain. Slices and
row gathering apply the saved logical selection to the actual direction, whose
strides may differ from the primal. Concatenation joins present directions and
inserts independent positive-zero segments for absent ones. Repeated inputs
reuse their direction at every occurrence; graph mode retains direction history.

## Shared slices and independent copies

`value.narrow(axis, start, length)` is a shared, read-only logical view. The range
is relative to the input value's axis, not to its backing allocation. It preserves
other dimensions and strides, including zero-stride broadcasts. Bounds are checked
before creating the view. An empty slice keeps a valid origin and has no payload
work. Frozen encoded views can cross block boundaries where the consuming codec
supports the resulting logical mapping.

`shape::cat` and `shape::stack` accept a borrowed slice, array or vector of
`Tensor` or `TensorMut` handles or references. Pass `&values` directly; the
`shape::TensorSlice` interface borrows each handle by index.

`shape::cat(&[&a, &b], axis)` packs dense values into independent, contiguous
storage. Every input has the same rank and forward dtype; non-axis dimensions
must agree. Inputs can have offsets or arbitrary readable strides. One input
still produces an independent copy. BF16 inputs may mix BF16 and F32 gradient
dtypes: the joined gradient uses F32 and each input receives its slice in its
declared dtype. Encoded concatenation is not implemented.

Inner-axis joins with multiple nonempty inputs pack whole inputs along a leading
axis, then copy the inverse-permuted view into the contiguous result. This bounds
native copy launches by the number of inputs, including last-axis `stack`.
It preserves value bits and needs one temporary as large as the output. Leading-axis
joins, joins with only singleton outer dimensions, and a single nonempty input
copy directly without that temporary. Empty outputs launch no copy kernels.

`shape::gather_rows(&matrix, &indices)` packs rank-two rows in the requested order. Indices
are host metadata, checked before output allocation; the matrix payload is not
downloaded. Repeated rows remain repeated output positions. The untracked forward
keeps the existing data-copy implementation.

```rust
use clumsy_tensor::{Result, Tensor, operation::shape};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?;
    let tail = x.narrow(0, 1, 2)?;
    assert!(tail.shares_storage(&x));
    let joined = shape::cat(&[&tail, &x.narrow(0, 0, 1)?], 0).await?;
    assert_eq!(joined.as_slice::<f32>()?, [3., 4., 5., 6., 1., 2.]);
    assert!(!joined.shares_storage(&x));
    assert_eq!(shape::gather_rows(&x, &[2, 0, 2]).await?.as_slice::<f32>()?, [5., 6., 1., 2., 5., 6.]);
    Ok(())
}
```

## Shape conveniences and constructors

`shape()`, `rank()` and `dim(axis)` read the logical layout; `dim` accepts
negative axes. `transpose(a, b)` swaps two axes; `transpose(-2, -1)` swaps the
last two and requires a rank of at least two.
`unsqueeze(axis)` inserts a size-one axis (the axis may equal the rank, and `-1`
appends), `squeeze(axis)` removes one, `squeeze_all` removes every size-one axis,
and `flatten(start, end)` merges an inclusive range. `flatten(0, -1)` makes a
vector, even from a scalar (length one). Contiguous inputs take the
`reshape` path. Other layouts keep their strides as a view, record the ordinary
reshape derivative rule, and are rejected inside capture; `flatten` of axes that
are not adjacent in memory fails with `IncompatibleReshape`, so call
`contiguous()` first.

`shape::stack(&[&a, &b], axis)` unsqueezes each input and packs them with `cat`.
`shape::split(&x, size, axis)` and `shape::chunk(&x, count, axis)` return
`narrow` views; the last view
may be shorter, and an empty axis yields one empty view.

## Constants and grids

In `operation::creation`, `full(0f32, &dims, &device)`, `eye::<T>` and
`arange(start, end, step, &device)` allocate dense values. Decimal grids
count steps up to the exclusive end before rounding. Each value is rounded
from `start + index * step`, not from the previous rounded value.
`scalar_like(&x, value)` creates an independent rank-zero constant in `x`'s
dtype on its device. `full_like(&x, value)` and `ones_like(&x)` broadcast
one such constant over `x`'s shape.

Use a parsed decimal for an exact literal. Casting an existing float imports
its stored binary value, which may differ even for a number as short as `0.1`:

```rust
use clumsy_compute::BigDecimal;
use clumsy_tensor::{DType, Result, Tensor, operation::creation};

async fn tenths() -> Result<()> {
    type Decimal = BigDecimal<3>;
    let x = Tensor::from_slice(&[0.1f64], &[])?;
    let imported = x.to_dtype(DType::DECIMAL128).await?;
    let exact = creation::scalar_like(&imported, "0.1".parse::<Decimal>()?).await?;
    assert_ne!(imported.get::<Decimal>(&[])?, exact.get::<Decimal>(&[])?);
    Ok(())
}
```

For random values, draw from an [`Rng`](../models/initialization.md) and use
`into_tensor()` to freeze the result.

## Gradients and owners

A slice scatters its incoming cotangent into the original logical domain and
zeros the omitted positions. Row gathering sums duplicate reads. Concatenation
splits the incoming cotangent at the original axis boundaries; repeated input
identities then accumulate through the normal gradient store. Untracked inputs
remain unrequested.

These rules use each tracked input's declared cotangent precision, independently
of forward storage. Except for the BF16/F32 join described above, tracked inputs
to one `cat` must agree on that precision. This does not broaden the derivative
signatures of operations used before or after the composition.

With tracked inputs:

```rust
use clumsy_tensor::{DType, Result, Tensor, operation::shape};
use clumsy_tensor::autograd::{backward, BackwardMode};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3., 4., 5., 6.], &[3, 2])?
        .with_grad_dtype(DType::F64)?;
    let y = shape::gather_rows(&x, &[2, 0, 2]).await?;
    let gradients = backward(&y, None, BackwardMode::Detached).await?;
    assert_eq!(gradients.get(&x)?.unwrap().as_slice::<f64>()?, [1., 1., 0., 0., 2., 2.]);
    Ok(())
}
```

Slicing and row gathering stay on the input owner. Mixed-owner concatenation
executes on its first input's owner and requires the existing automatic-transfer
permission, or explicit input preparation beforehand. Recorded transfer edges
return cotangents to the original owners even when permission is disabled after
forward. Concatenation is not an automatic placement optimizer.

## Continued derivatives

For matching F32, F64, DECIMAL128 or DECIMAL512 values and declared cotangents,
`backward` with `BackwardMode::Recorded`,
`grad_graph`, `vjp_graph`, and `hvp_graph` retain composition history. The
incoming seed is a real graph operand, including when it depends on the original
input. Concatenation splits that seed with logical slices; slices and row
gathering use ordered `index_add`. The vector-index pair closes the reverse
rules: `index_select` reverses to `index_add` into zero storage, and `index_add`
reverses to `index_select` for the source and identity for the base.

These rules reuse existing numerical kernels, including source-axis accumulation
order and sentinel branches that produce positive zero without reading discarded
nonfinite seeds. Indices remain fixed nondifferentiable decisions. An isolated
logical map has a constant derivative; use `ConstantOutputs::Allow` to continue
through structural zeros. Nonlinear compositions retain joint Hessians, mixed
blocks and further reverse derivatives without a fixed order cutoff.

Host row indices are copied into the recorded rule. Tensor indices keep their
existing live-alias policy and are revalidated before backward, including when
only the base gradient is requested. Follow the ordinary
[update ordering](autograd.md#caller-managed-update-ordering): do not mutate
saved tensor indices or other saved values between derivative evaluations.

## Boundaries

On CPU/CUDA/HIP, mixed or narrow primal/cotangent contracts retain first-order
composition support and reject graph-producing backward. Tracked incoming seeds
must also have matching declared cotangents, including on empty domains.
The higher-order fixture, `higher_order_composition`, runs on the CPU; CUDA/HIP
share the rules. Capture derivatives are not implemented. Raw `view(layout, absolute_offset)` still
rejects tracked execution: a raw storage view is not permission to invent a
logical subrange or gradient map.

`TensorMut::set_rows` remains explicit nondifferentiable mutation. It rejects
tracked operands while recording, preserves destination identity, and retains its
last-write-wins and partial-failure rules. Use pure operations to build a training
graph; do not use mutation to hide a missing derivative.
