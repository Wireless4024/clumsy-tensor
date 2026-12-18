# GGML kernel family

The `ggml` image owns standalone GGML block encoders and decoders, Q8 activation
packers, and packed MMVQ/MMQ products. FP8 codecs belong to `data`. A product
no packed entry takes is Tensor's: it decodes the weight through this family's
decoders and multiplies the dense values. Block formats and numerical workers live in
[`clumsy-compute`](../../clumsy-compute/src/encoding/ggml.rs).

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

[`block_codec`](src/block_codec.rs) registers the supported conversions.
[`PackedProduct::prepare`](src/packed.rs) selects a compatible packer and
multiply entry together: vector and matrix products use different scratch
layouts. [Grouped BF16 projections](../../docs/src/kernels/packed-ggml.md#packing-timing-and-reuse)
can reuse one vector pack across different GGML weight formats. The vector
packer maps unbatched contiguous F32 rows directly to a
2-D grid when they fit; other vector layouts use the general grid-stride packer.
Packed products take F32 or BF16 activations and aligned weights with
F32 reconstruction; native MMQ requires a 32-lane image. The default chooses
without timing. For long reductions with too few output tiles, the
[shared tiled worker](../../clumsy-compute/src/nn/quantized/ggml/tiled.rs)
can distribute 128-value K panels across workers. Whole tiles write directly;
tiles shared by workers use F32 partials and one on-stream reduction.

Each Stream-K finish entry exposes an unsafe `dispatch_checked` CPU wrapper.
It shares the GPU plan's pure shape, padded-extent and schedule admission,
rejecting malformed metadata before memory access. Allocation bounds, live
partial slots, disjoint output and completion of the matching producer remain
the caller's obligations. Raw `TypedKernel::dispatch` remains caller-validated.
The scalar finish stage accepts its own legal grid and workgroup size; the
producer's 32-lane subgroup and worker-grid requirements do not apply to that stage.

`PackedRecipe` and `PackedProduct::prepare_recipe` expose legal MMVQ, whole MMQ,
static split-K and K128/K256/K512 Stream-K configurations independently of that
heuristic. The native facade enrolls complete packed executions in the existing
shared tuner; each repetition includes packing and any required final reduction.
Saved choices are revalidated and rebound to current buffers and scratch.
See [packed GGML selection](../../docs/src/kernels/packed-ggml.md) for supported
parameter search, reconstruction restrictions and exact-shape cache behavior.

With the `ggml` feature that `[package.metadata.clumsy.spirv]` activates,
`cargo xtask spirv` discovers the family's kernel exports from source and
publishes each one whose packet has a shader form and no `shader_exclude`
reason as one of the family's [shader entries](../../docs/src/backends/spirv.md#entry-records).
These include the decoders of every GGML format to F32, F16 and BF16. A
shader holds the IQ codebooks as constants.

Build an independently loadable CUDA image with
`cargo xtask cuda --family ggml --sm 89 --ptx 8.8 --release`.
See [Tensor quantization](../../docs/src/tensors/quantization.md) for matching
host features and fallback images, and [source attribution](THIRD_PARTY_NOTICES.md).
