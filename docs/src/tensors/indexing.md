# Indexing tensors

Use integer index tensors to select values or update a copy along one axis.
The five operations below run on CPU, CUDA, HIP and [WGPU](../backends/wgpu.md#supported-execution) and return a fresh dense
Tensor on the input owner. They do not modify the source, indices, or base.

| Call | Shape and meaning |
| --- | --- |
| `x.index_select(&ids, axis)` | One-dimensional `ids` selects complete slices. Output replaces that axis with the index count. |
| `x.gather(&ids, axis)` | Output has the shape of `ids`; each index selects one value along the axis. Other index dimensions may be smaller than the source. |
| `base.scatter(&ids, &source, axis)` | Copy `base`, then replace indexed values with `source`. Indices and source have the same shape. |
| `base.scatter_add(&ids, &source, axis)` | As scatter, but add source values to the copied base. |
| `base.index_add(&ids, &source, axis)` | One-dimensional indices select destination slices. Index count equals the source axis length. |

For updates, source and base ranks and non-axis dimensions must match. The axis
is a zero-based `usize` less than the tensor rank. There is no implicit shape
broadcasting between operands; existing broadcast views are accepted.

```rust
use clumsy_tensor::{Result, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[10.0f32, 20.0, 30.0], &[3])?;
    let ids = Tensor::from_slice(&[2u32, 0, 2], &[3])?;
    assert_eq!(x.index_select(&ids, 0).await?.as_slice::<f32>()?, [30.0, 10.0, 30.0]);

    let source = Tensor::from_slice(&[1.0f32, 2.0, 3.0], &[3])?;
    assert_eq!(x.scatter(&ids, &source, 0).await?.as_slice::<f32>()?, [2.0, 20.0, 3.0]);
    assert_eq!(x.index_add(&ids, &source, 0).await?.as_slice::<f32>()?, [12.0, 20.0, 34.0]);
    assert_eq!(x.as_slice::<f32>()?, [10.0, 20.0, 30.0]);
    Ok(())
}
```

## Dtypes, duplicate indices, and sentinels

Index dtypes are U8, U16, U24, U32 and I64. Value dtypes are U8, U16, U32, I64,
F16, BF16, F32 and F64. On WGPU use matching [shader entries](../features/clumsy-tensor.md#sorting-indexing-and-loss)
and put all operands on the same initialized device. Update source and base must have the same
dtype. CPU/CUDA/HIP retain their existing explicit or permitted automatic input
preparation; updates execute on the base owner.

Scatter uses the last source position along the axis. Scatter-add starts from the
base and accumulates every selected source value. CPU/CUDA/HIP F32/F64 may use
atomic additions, so duplicate floating-point results can depend on execution
order, as in default CUDA ATen. Index-add and other scatter-add backends/dtypes
retain source-axis order.
Integers wrap on overflow. F16/BF16 perform each addition in F32 and round back
after every update, rather than accumulating the whole axis in F32. Selection
copies bits, including NaN payloads and signed zeros.

The maximum value of the index dtype (`u8::MAX`, `u16::MAX`, `U24::MAX`,
`u32::MAX` or `i64::MAX`) is a reserved sentinel. Selection produces positive zero; updates
ignore that source position. This matches the local Candle fork's convention,
not a promise of universal NumPy/PyTorch compatibility. No other index is clamped,
wrapped or silently skipped. Negative I64 values and indices at or above the axis
length return an error. A bounds failure does not deliberately fault the GPU.

## Layouts, empty work, and costs

Source, index and base tensors may have nonzero offsets, arbitrary supported
strides, or zero-stride broadcast views. Gather also handles index shapes smaller
on non-axis dimensions. A base may alias its source because updates use independent
output storage. This is separate from destination-preserving `TensorMut::set_rows`.

Empty selections do not launch a kernel or read index values that cannot be used.
Empty update sources still produce a copy of a nonempty base. Conversely, a
nonempty update into a zero-length destination axis must have only sentinel
indices; it is not exempt from bounds checking just because output is empty.

Bounds checking runs on the indices' owner. Subgroups check bounded logical chunks
and each writes zero or its first invalid global position plus one. On native
GPUs the host reads these compact statuses and selects the earliest error.
Value and index tensor payloads
are not downloaded for computation. CPU/CUDA/HIP scatter-add can submit a base-copy pass
followed by source-driven atomic updates; both passes are part of the operation.
Other update paths use cooperative shared selection or independent axis lanes.

## Value gradients

F32/F64 values support first-order backward, and BF16 values first-order
backward with BF16 or F32 cotangents. `index_select` and `gather` sum
cotangents for repeated reads in index-axis order. `scatter_add` and `index_add`
preserve the base gradient and gather a contribution for each source occurrence.
Overwrite `scatter` zeros the overwritten base positions and differentiates
only the **last** source occurrence for each destination. Sentinels contribute
zero. Index tensors themselves are nondifferentiable.

For BF16 updates, if either tracked input uses F32 gradients, supply an F32
seed. Each input still receives its declared gradient dtype. On WGPU a tracked
call needs the shaders for its requested nonempty gradient destinations, even
when the forward only copies bits. An additive base gradient reuses the seed;
it needs a `data` cast instead of an indexing adjoint when narrowing to BF16.

Each gradient destination accumulates its floating-point contributors in order.
Shared integer index groups avoid repeating the search for each output. Gather's
smaller non-axis domains leave the unselected source region with zero gradient.
Large vector selections whose complete source list exceeds the loaded shared
capacity use bounded membership bitmaps when at least 32 off-axis values share
each index and the source/output extents fit I32. Loading several cotangents
together preserves ordered additions, BF16 working precision and a single final conversion.
This CPU/CUDA/HIP route needs the matching indexing image and adds no global
scratch allocation. Other cases retain the existing grouped or scalar adjoint.
Saved indices are validated again before backward; this adds the same native
status readback and prevents invalid addresses if a saved index has a mutable
alias. Valid numerical mutations between forward/backward remain a caller error,
as with other saved tensors. See [backward coverage](backward-coverage.md).

All five operations also retain matching F32/F64 graph-producing VJPs on CPU.
They compose with logical slices, concatenation, row gathering, dense matmul,
normalization, fixed-replay dropout and class loss. Actual seeds and directions
remain graph operands, so joint HVPs and further reverse derivatives follow the
ordinary engine. Gather retains its full source gradient shape even when indices
cover smaller non-axis domains. Scatter retains the same last-writer decision at
every order; losing sources and overwritten base positions produce positive zero
without multiplying a nonfinite seed by zero. The graph rules record the
existing linear adjoints and transpose them through checked indexing operations.
Constant seeds can yield constant derivatives; use `ConstantOutputs::Allow` when
continuing those derivatives explicitly.

Direct `jvp` and `jvp_graph` apply these fixed maps to the actual source and base
directions in the matching F32/F64 domain. Selection gathers the source direction;
updates replay one checked overwrite or additive map. An absent direction is a
structural zero, distinct from a supplied zero tensor that may carry history.
Base-only additive tangents preserve the actual base direction without adding
fabricated zeros, and still revalidate saved indices. Every executed map checks
saved index bounds; valid alias mutations remain the caller's responsibility.
The private gather and overwrite adjoints also admit JVP, retaining their full
logical domains and masking discarded values before reads at subsequent orders.

## Unsupported paths

These operations reject captured execution, encoded block tensors and leaf
gradients for integers and for narrow types other than BF16. Other storable
dtypes do not automatically have indexing kernels. A failed operation does not
silently detach gradients or run its numerical body on the CPU; the one CPU
route is the opt-in [last resort](../runtime/transfers.md#automatic-input-transfers)
of a WGPU owner.

For a complete device-selectable consumer, see [indexing.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/indexing.rs).
The low-level contract is in `clumsy-kernels/indexing/README.md`.
The [Candle API reference](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.gather)
describes the source operations; the contracts above define Clumsy's supported subset.
