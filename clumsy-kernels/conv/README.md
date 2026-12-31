# Clumsy's Convolution Kernels

Conv1D, Conv2D, ConvTranspose1D and ConvTranspose2D each support
F32/F64/F16/BF16/U8/U16/U32/I64. CPU, CUDA and HIP
share `reference::conv1d`, `conv2d::map`, `transpose1d::map` and `transpose2d::map`, using the same `ConvValue` arithmetic.
Ordinary CPU Conv1D also accepts DECIMAL128 and DECIMAL512.
Average and max pooling share this family, with their own window arithmetic below.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

## Forward and backward dtypes

Convolution, pooling and nearest/bilinear resizing declare their coverage
separately. These are raw kernel signatures; Tensor endpoints can impose
additional restrictions. The [generated capability table](CAPABILITIES.md)
derives each symbol and its dtype parameters from the entry declarations. Its
current ragged matrix is the supported rule; a forward dtype does not imply an
adjoint. The table's owning test checks it and provides an explicit regeneration
command for intentional declaration changes.

The shared [convolution adjoints](src/backward.rs) use their declared `(T, G, O)`
triples across ordinary and transposed geometry. `T` stores source/weights, `G`
stores the incoming gradient, and `O` stores the resulting gradient.

F16 convolution and [max-pool adjoints](src/pool_backward.rs) take F32 gradients.
BF16 max pooling takes BF16 or F32 gradients. Average pooling adjoints, max-pool
tangents and [nearest/bilinear resize adjoints](src/resize_backward.rs) use
F32/F64 only. [Bicubic-axis](src/bicubic.rs)
and [image-column](src/columns.rs) exports are separate interfaces.

## Shape preparation and ABI

`PreparedConv1d::new(source_layout, weight_layout, config)` validates rank-three
NCL input, OIK weights, groups, positive stride/dilation/kernel length, resolved
padding and output extents. It does not read payloads. `Conv1dPadding::Causal`
resolves to `[dilation * (kernel_length - 1), 0]`; explicit padding carries a
left/right pair. A receptive field larger than the padded input gives no windows.
Zero channels are legal when the group relationship still holds.

`Conv1dArgs<T>` carries three native memory handles plus the resolved scalar
extents and two inline three-element stride arrays. All strides count elements;
callers apply input and weight start offsets once. `bind` uses no external
metadata allocation. The host aggregator assigns `CONV` catalogue index six,
preserving every previous module index. The ordinary typed launch planner and
artifact ABI validation remain in force.

Raw callers must satisfy the complete shape, scalar, pointer-extent, alignment
and lifetime contract in `reference.rs`. Shape preparation cannot validate native
pointer allocations. Nonempty output must be exclusive and disjoint from both
inputs; source and weights may alias each other. GPU owners/access guards remain
alive through submission and completion under the existing driver contract.

The launch planner and checked CPU entry share the operation's packet-admission
predicate. Each generated entry exposes `entry_name::dispatch_checked(args)`,
such as `clumsy_conv1d_f32::dispatch_checked`; operation-level helpers such as
`reference::dispatch_checked` are also available. These helpers reject invalid
scalar metadata and skip zero logical work before invoking the raw body. They
remain unsafe: for admitted nonempty work, callers establish the raw entry's
complete shape, numerical and memory contract. Prepared bindings do not
validate native pointer allocations.

Coordinate decoding and physical offsets use compute's
[`Dense4` and `Strides4`](../../clumsy-compute/src/element/dense4.rs).
NCL domains use a singleton height and zero height stride; each entry retains
its own tap order and worker schedule. Bilinear resizing shares source offsets
while retaining its spatial GPU jobs and tiled CPU traversal. The helpers only
describe coordinates and element offsets; raw entry callers still establish
the complete shape and memory contract above.

[`element::window::Axis`](../../clumsy-compute/src/element/window.rs) shares
forward and inverse tap projection and checked output-size arithmetic across
convolution and image columns. Preparation retains each family's configuration
and channel checks. Transposed sizing validates the effective kernel span and
both crop sides even for an empty spatial input; full-window pooling uses the
same sizing rule with unit dilation and zero padding.

## Numerical reference

The ordered direct path assigns each output scalar to an independent job and accumulates kernel taps first,
then channels, both in increasing order. Input position is
`output_position * stride + tap * dilation - padding_left`. Grouping selects the
matching contiguous range of input channels without splitting the allocation.
Strided and broadcast operands are read directly.

F32/F64 and Decimal use ordinary products and additions in their own type.
Decimal always uses the ordered path. F16/BF16 use F32
products/accumulation with one final narrowing. Integers wrap on multiplication
and addition. Accumulation starts at positive zero; no numerical-zero shortcut
changes nonfinite arithmetic. Structurally absent padding taps are omitted and
do not read their weights. Empty contractions initialize nonempty results to
zero. Empty output accesses no pointer and requires no numerical launch.

The direct path has no shared memory, atomics, implicit packing, im2col scratch,
matmul call or bias epilogue.
Tensor rejects capture and keeps ordinary bias addition separate.

With `clumsy.numerical.policy=Fast`, eligible pointwise Conv1D/Conv2D contractions
use the shared [pointwise worker](src/pointwise.rs). Compact physical channel
strides use one complete wave per output. BF16 planes can use a shared matrix
tile on wave32 images, retaining BF16 inputs and F32 accumulators until the final
store. The matrix adapter selects its native instruction and register layout;
CPU executes the same staging and contraction algorithm. Other layouts retain
the direct path, and wave64 images retain row/direct scheduling.

The native planner also requires a minimum matrix grid based on active
accumulator subgroups and the GPU's compute unit count. Smaller grids use direct
ownership. For matrix-eligible arguments, the image distinguishes these schedules
by workgroup size; raw native callers must use the entry's planner, including its
shared-memory allocation. CPU is a functional arithmetic oracle and does not
emulate this GPU scheduling decision.

Fast changes floating-point reduction order. Ordinary rounding and intermediate
overflow can differ from the ordered path, including finite-input cancellation
that produces NaN after reassociation. The default numerical policies retain
ordered accumulation. Integer arithmetic still wraps at its storage width.
All schedules preserve structural omission of padding, the empty-pointer
contract, and a single final narrowing for F16/BF16. Shared tiles load the
existing operands directly; there is no packing allocation or im2col buffer.

## Conv2D

`PreparedConv2d::new(source_layout, weight_layout, config)` validates rank-four
NCHW/OIHW shapes. `Conv2dConfig` supplies `[height,width]` strides/dilations,
`[[top,bottom],[left,right]]` virtual padding and a group count. Channel checks,
per-axis effective/padded lengths and output extents are checked before allocation.
An oversized receptive field yields zero windows on that axis. Empty operands'
unused strides are normalized, without discarding shape/configuration errors.

`Conv2dArgs<T>` retains inline spatial arrays and two four-element stride arrays;
origins are applied by the caller. It carries no external metadata buffer.
The direct body schedules one output scalar per job, visiting kernel height,
kernel width, then input channels in increasing order. It does not reverse taps,
pack input values or allocate an im2col matrix. `ConvValue` provides precisely
the Conv1D arithmetic above. Absent padding taps are omitted; numerical zero
inputs are not. Zero input channels/height/width initialize nonempty output to
positive zero without dereferencing either input.

All eight Conv2D exports join the same family/image as Conv1D, preserving its
module identity.
Raw callers retain the shape, address, alignment and lifetime obligations in
`conv2d.rs`; the launch planner is not a replacement for checked host preparation.

## Checked host entries

Each operation exposes a pure metadata admission function beside its launch
planner. Host callers can use the corresponding unsafe checked dispatch, such
as `reference::dispatch_checked`, `backward::input_dispatch_checked` or
`resize::bilinear_dispatch_checked`. These call the same admission as the GPU
planner, refuse invalid metadata before entering the CPU kernel, and skip empty
work without reading pointers. The ordinary pooling and resize-adjoint helpers
use a const boolean operation choice. For saved max-pool winners, use the
corresponding export's `dispatch_checked`.

Admission checks scalar domains and returns the operation's work count;
bilinear forward counts output spatial positions, while its kernel visits all
batch/channel planes. It does not prove allocation sizes, strides, aliasing,
coefficient-table contents or pointer lifetimes. Accepted nonempty packets must
still satisfy the complete unsafe body contract. `Prepared*` keeps its stronger
layout preparation and infallible typed binding; its window-configuration
predicate is shared with packet admission. Raw `TypedKernel::dispatch` retains
its unsafe unchecked contract.

## ConvTranspose1D

`PreparedConvTranspose1d` checks NCL source and IOK weights. Input channels match
the first weight axis and divide into the positive group count. Output channels
are the second weight axis times groups, with checked multiplication. Positive
stride/dilation/kernel length, effective kernel span, both crop sides, expanded
length and output layout are validated before payload allocation.

For positive input length, the expanded span is `(L-1)*stride + dilation*(K-1)
+ 1 + output_padding`; `padding: [left,right]` crops it, saturating at zero length
when fully cropped. Empty spatial input has zero output length. Output padding
must be smaller than stride or dilation, and changes only the selected right
boundary. It may restore nonzero terms that right cropping would otherwise omit.

`ConvTranspose1dArgs<T>` uses three memory handles and inline three-axis strides,
with resolved output length and left crop. Each output gathers taps whose
`output + left - tap*dilation` is nonnegative, divisible by stride, and yields an
input position below L. It then sums matching group input channels. `ConvValue`
retains the same dtype arithmetic as forward convolution. This tap-then-channel
order has no atomics or reassociation. Missing terms are structurally skipped;
real zero inputs are not. Zero-channel contractions still initialize nonempty
output to positive zero, while empty output touches no pointers.

Strided operands are read directly without zero-insertion/col2im buffers or
external metadata. Raw callers retain the checked-shape and pointer/lifetime
obligations in `transpose1d.rs`. The safe Tensor API uses the same
[adjoints](#convolution-adjoints) as ordinary convolution and rejects
unsupported owners, capture and encoded storage.
Input-scatter oracles, adjoint dot identities and finite differences qualify the
reference forward/backward behavior; they do not establish performance tuning.

## ConvTranspose2D

`PreparedConvTranspose2d` checks NCHW/IOHW shapes, group relationships and each
spatial expansion/cropping calculation. Configuration arrays use height/width;
padding is `[[top,bottom],[left,right]]`. Output-padding constraints and empty-axis
rules match the 1D transpose independently on each axis. `ConvTranspose2dArgs`
contains inline four-axis strides and resolved spatial extents, not a metadata
allocation. The output-owned gather visits kernel height/width then channels.
No inserted-zero array or scatter atomics are used; raw callers retain the
address, scalar, alias, alignment and lifetime obligations in `transpose2d.rs`.

## Pooling

The average and maximum value-only exports cover the same eight value types.
`PreparedPool2d` checks rank-four NCHW full-window geometry, positive
rectangular kernel/stride and kernel-area/output-size overflow. `Pool2dArgs`
holds the handles and inline metadata. Each output scans one window serially;
the raw alignment/lifetime contract is in `pool.rs`.
Average uses stored floating precision (F32 for narrow types),
or wrapping integer sums followed by truncating division. Maximum keeps first
ties and propagates the last NaN in a window.
Padding, dilation and ceil mode are not implemented.

For floating windows of at most 256 elements, `clumsy_max_pool2d_with_winners_*`
also writes a dense U8 offset per output (row-major within the window). Bind
`Pool2dArgs::winners` to a separate writable allocation for this entry.
`clumsy_max_pool2d_saved_backward_*` reads those offsets instead of rescanning
the input. Both adjoints gather in output-row then output-column order, without atomics.
See [pooling images](../../docs/src/tensors/pooling.md) for the complete user contract.

## Resizing

Eight nearest and six bilinear image-sampling exports use `Resize2dArgs` with
inline NCHW extents/strides and separately rounded F32/F64 bilinear scales.
`PreparedResize2d` checks full output extents, nonempty input dimensions, nearest
integer-coordinate products and bilinear F64 coordinate limits, and prepares
both scales before launch. GPU jobs reuse a spatial coordinate across planes;
CPU jobs use bounded stack tiles of X coordinates shared across rows/planes.
Each output reads one nearest value or four clamped bilinear neighbors. Nearest copies bits; bilinear uses explicit corner/half-pixel rules,
F32 coordinates/arithmetic for F32/narrow, F64 for F64/U8/U32, and one final conversion.
These exports add no image scratch, scale-factor override or antialiasing; the
antialiased cubic axis is a separate kernel in `bicubic.rs`. F32/F64
`resize_backward` reuses the same coordinates and evaluates zero-weight products.
Floating forward interpolation also retains zero-weight products; CUDA/HIP full
identity resizing copies values, while CPU duplicates each unchanged axis.
Integer interpolation retains its F64 endpoint-selection/conversion policy.
Raw alignment and retained-owner contracts are in `resize.rs`; user semantics
and the executable example are in [resizing images](../../docs/src/tensors/resizing.md).

## Image columns

Sixteen `clumsy_im2col_*`/`clumsy_col2im_*` entries support patch extraction and
overlap summation in one and two spatial dimensions. `PreparedColumns` validates
NCL/NCHW images and canonical `[N,C*KH*KW,GH*GW]` columns, with positive kernels,
per-axis stride/dilation, and asymmetric virtual zero padding. The same 2D
descriptor represents 1D by a singleton height; no duplicate 1D kernel is needed.
All input strides and origins are read directly, and metadata is inline.

Extraction copies bits or writes positive zero for padding. Folding gathers
each output's contributions in kernel-row/column order, without averaging or
scatter atomics. F32/F64 sum in their own type; F16/BF16 sum in F32 and narrow
once; integers wrap. Empty output touches no pointer; zero-window inputs with
nonempty image outputs still initialize positive zero. Raw alignment, extent,
alias and asynchronous ownership obligations are in `columns.rs`.

These are explicit allocating operations, not zero-copy views or an automatic
im2col/GEMM convolution optimization. See [image patches](../../docs/src/tensors/image-columns.md)
for layouts, costs, validation and an executable consumer.

## Build and test

```sh
cargo test --locked -p clumsy-kernels-conv --features std,alloc
cargo xtask amdgpu --family conv --gfx gfx1201
cargo test --locked -p clumsy-tensor --features cuda,hip --test conv -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test conv2d -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test conv_transpose1d -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test conv_transpose2d -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test pooling -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test resizing -- --include-ignored --test-threads=1
cargo test --locked -p clumsy-tensor --features cuda,hip --test columns -- --include-ignored --test-threads=1
```

The `hip` host build embeds every family's image: `--family conv` rebuilds one of a set that `--all-families` published first.

Choose the physical processor and backend features actually available. Tensor
regressions cover rounding/cancellation, integer overflow, nonfinite padding
boundaries and no-image consumers. Default CPU consumers do not build device images.
Tensor usage: [Convolution](../../docs/src/tensors/convolution.md).

## Convolution adjoints

`backward::ConvBackwardArgs` normalizes 1D geometry to a singleton height and
retains original input/weight/cotangent strides. Input and weight gradient entries
cover F32, F64, F16 and BF16 primals, plus both Decimal widths on CPU. Decimal
uses matching cotangents and gradients. F16 uses F32 for both gradient buffers.
A BF16 primal takes a BF16 cotangent into a BF16
gradient, or an F32 cotangent into an F32 or BF16 gradient; the `exports!` list in
`src/backward.rs` names each entry. The packet
selects ordinary versus transposed geometry. Each output owns one ordered
gather/sum. There are no scatter atomics, dense im2col intermediates or implicit
host copies.
Host Tensor preparation revalidates the original forward configuration and exact
cotangent shape before binding. Raw callers must satisfy the complete normalized
shape, alignment, offset and completion contract in `backward.rs`.
