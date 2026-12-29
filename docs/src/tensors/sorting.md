# Sorting tensor rows

Use `clumsy_tensor::operation::sorting` to sort along one axis. Pass `-1` for
the last axis. The input is unchanged, and results are independent tensors on
the same owner. Last-axis results are contiguous; sorting along another axis
preserves axis order and may return strided views.

| Function | Result |
| --- | --- |
| `argsort(&x, dim, options)` | U32 indices along `dim` with the same shape as `x`. |
| `sort_values(&x, dim, options)` | Sorted values only. See [when it also needs indices](#layouts-and-execution-costs). |
| `sort(&x, dim, options)` | `(sorted_values, indices)`, using argsort followed by checked gather. |

```rust
use clumsy_tensor::operation::sorting::{argsort, sort, sort_values};
use clumsy_tensor::{Result, Sort, SortOrder, SortStability, Tensor};

fn main() -> Result<()> {clumsy_runtime::block_on(run())}
async fn run() -> Result<()> {
    let x = Tensor::from_slice(&[3.0f32, 1.0, 3.0], &[3])?;
    let (values, indices) = sort(&x, -1, Sort::default()).await?;
    assert_eq!(values.as_slice::<f32>()?, [1.0, 3.0, 3.0]);
    assert_eq!(indices.as_slice::<u32>()?, [1, 0, 2]);

    let descending = Sort {
        order: SortOrder::Desc,
        stability: SortStability::Stable,
    };
    assert_eq!(argsort(&x, -1, descending).await?.as_slice::<u32>()?, [0, 2, 1]);
    assert_eq!(sort_values(&x, -1, descending).await?.as_slice::<f32>()?, [3.0, 3.0, 1.0]);
    Ok(())
}
```

`Sort::default()` means stable ascending. `SortOrder::{Asc, Desc}` selects the
direction. `SortStability::Stable` preserves original column order among equal
keys, including in descending mode. `Unstable` makes no tie-order guarantee; do
not rely on the current reference implementation's particular permutation.

## Datatypes and ordering

CPU, CUDA and HIP support U8, U16, U32, I64, F16, BF16, F32 and F64 values.
On [WGPU](../features/clumsy-tensor.md#sorting-indexing-and-loss), use U8, U16,
U32, I64, F16 or BF16. F32 and F64 require tile kernels unavailable on WGPU.
Integer comparison is exact, including I64 values outside F64's exact-integer
range. Floating comparison uses an injective bit-key transform equivalent to
Rust's [total comparison](https://doc.rust-lang.org/std/primitive.f32.html#method.total_cmp),
extended directly to the F16/BF16 encodings. No float widening, narrowing or
arithmetic is used to compare or move a key.

In ascending order, negative NaNs precede negative infinity, finite negative
values precede negative zero, negative zero precedes positive zero, and positive
NaNs follow positive infinity. NaN payload/signaling bits participate in the
total order. Descending reverses key order, not the original-column tie-break.
The output preserves every input bit pattern, including NaN payloads and zeros.

Equal keys therefore have identical stored bits. A keys-only stable result needs
no position buffer: exchanging identical keys cannot change the observable output.
This total ordering is an explicit Clumsy contract, not a promise to reproduce
another library's NaN handling. The [Candle API](https://docs.rs/candle-core/latest/candle_core/struct.Tensor.html#method.arg_sort_last_dim)
is the reference for last-axis indices/value pairs, but uses a boolean direction
and does not promise stable ties.

## Layouts and execution costs

At least one dimension is required; a scalar has no axes. The selected dimension
must not exceed `u32::MAX`, so emitted indices never use indexing's reserved
maximum sentinel. This shape limit is checked even for empty tensors.
Nonzero input offsets are supported. Noncontiguous and broadcast views are
materialized in logical order on their existing owner before sorting.
Empty supported tensors preserve shape. CPU/CUDA/HIP empty execution needs no
numerical kernel image.

On CPU, CUDA and HIP, all supported dtypes use a packed comparison network
for 2 to 128 columns and register-blocked radix tiles for 129 to 4096 columns.
For wider rows, the first pass sorts runs of up to 4096 elements. CPU processes
the runs serially; CUDA and HIP distribute them across workgroups. Subsequent
passes merge adjacent runs. This path uses one temporary allocation the same
size as the output: U32 indices for argsort or the original value dtype for
keys-only sorting. It submits one seed pass plus `ceil(log2(ceil(cols / 4096)))`
merge passes, at most 21 dispatches in total. Alternating the output and
temporary buffers leaves the result in its final allocation without a terminal copy.

For repeated wide sorts on CPU, CUDA or HIP, keep one [pool](pools.md) and
call `pool.scope(argsort(&x, -1, options)).await?`. The temporary can be
reused after submission on the same owner; the result still gets fresh storage.
Allow room in the idle budget for one output-sized block and, for strided
inputs, the separate contiguous copy. Without a pool the sort releases its
temporary on each call.

WGPU uses iterative heapsort for every supported width. CPU, CUDA and HIP use
it only for single-column rows. One worker sorts each row using the output as
workspace.

Stable argsort preserves original column order for equal keys. Unstable sorting
permits equal-key reordering; the tile and merge paths keep column order when
they carry indices. Keys-only sorting writes just values.

`argsort` needs one dispatch outside the wide-row path. `sort` also
uses [checked gather](indexing.md), which reads back bounds status on GPUs.
Untracked `sort_values` avoids the index allocation and that validation wait
except on WGPU for U8, U16, F16 and BF16. There it uses `sort` because
neighboring rows can share an output word and cannot safely rearrange it in place.
Strided inputs can add a device copy before sorting. The one CPU fallback is a WGPU
owner's opt-in [last resort](../runtime/transfers.md#automatic-input-transfers),
which logs a warning.

## Gradients and unsupported paths

F32, F64 and BF16 sorted values support first-order reverse mode by scattering
the cotangent through the saved permutation. This applies to both `sort_values`
and `sort` along any axis.
For BF16, `with_grad()` uses F32 cotangents; use `with_grad_dtype(DType::BF16)`
for BF16 cotangents. BF16 sorted values do not support JVPs or graph-producing
backward. F16 sorting remains forward-only.

A tracked `sort_values` call uses argsort and checked gather, retaining an index
tensor even though it returns only values. Stable ties use original-axis order;
unstable ties use the actual saved permutation. Index outputs are untracked:
the derivative reorders values without differentiating the ordering decision.
See [backward coverage](backward-coverage.md).

Matching F32/F64 graph-producing VJPs compose the existing gather graph rule,
qualified on CPU for both value APIs, directions and stability options.

Later reverse passes retain actual seed and direction histories and reuse the
same saved permutation; they do not sort again. The fixed-permutation value map
is linear, so its isolated Hessian is zero. Nonlinear compositions can have
nonzero Hessians and further derivatives, including mixed blocks between inputs
used to form the sorted values. Use `ConstantOutputs::Allow` when continuing an
isolated constant derivative, as described in [autograd](autograd.md).

Direct `jvp` and `jvp_graph` gather the direction through that same saved
permutation for both value APIs, in matching F32/F64. They do not sort the
direction or recompute an ordering from current primal values. Graph JVP keeps
actual direction history and composes with the recorded gather adjoint for
forward-over-reverse and further derivatives. CPU fixtures qualify this
fixed-permutation behavior.

These derivatives hold the discrete ordering decision fixed. At ties they use
the declared tie convention, not a promise of a smooth function across an order
change. Bitwise total ordering also defines forward behavior for NaNs, infinities
and signed zeros; it does not make nonfinite keys mathematically differentiable.
The linear adjoint can still route finite cotangents without reading key values.
Saved tensor values are live aliases, not snapshots. Follow the ordinary
`TensorMut` rule against updating operands needed by a still-live backward graph.

Forward capture, encoded block tensors and unsupported value dtypes return
explicit errors.
Detaching or using `no_grad` deliberately selects an untracked result. Sorting
does not silently discard a requested derivative.

Complete device-selectable consumer: [sorting.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/sorting.rs).
The low-level arguments and entry names are documented in
`clumsy-kernels/data/README.md`. These row entries are separate from the existing
multi-pass U32 radix-pair sort and do not change its behavior.
