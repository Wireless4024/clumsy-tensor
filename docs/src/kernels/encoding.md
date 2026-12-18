# Storage blocks and codecs

A storage block represents logical values with a fixed encoded layout.
For owned tensors, use Tensor’s [quantization APIs](../tensors/quantization.md).
Its direct codec kernels call [`codec::encode` and `codec::decode`][codec].
Encoding passes each whole block of input values to `Encode::encode_into`.
Decoding uses [`Decoded`][traversal] to expand whole blocks or read selected
values at their original physical indices. Neither path needs map scratch.

Inside a kernel that consumes encoded values, use `Decoded` directly. For
example, read one weight without expanding the other 31:

```rust
use clumsy_compute::{F16, encoding::{Decoded, Q8_0, empty}, memory::Global};

let block = Q8_0 { scale: F16::from_f32(0.5), codes: [4; 32] };
let weights = Decoded::<Q8_0, f32, _, _>::new(Global::new(&block), empty());
assert_eq!(unsafe { weights.read(7) }, 2.0);
```

The [block API doctest][encoding] shows how to encode the input to such a view.

## Format selection

[`QuantizedFormat`][format] is the physical format catalog; Tensor reexports
it instead of maintaining separate geometry. Walk its descriptors without allocating a tensor:

```rust
use clumsy_compute::QuantizedFormat;

for codec in QuantizedFormat::ALL.iter().filter(|f| f.supports_encode()) {
    println!("{} {:?}", codec.name, codec.grid_policy());
}
let bytes = QuantizedFormat::Q4_K.bytes_for_shape(&[2, 256])?;
# Ok::<(), clumsy_compute::encoding::BlockError>(())
```

`format.descriptor()` gets the metadata from the physical codec. Fixed blocks
share a sizing rule based on their header, block size and values per block.
Grid policies share a wire name, so use `grid_policy()` to distinguish them.
A catalog grid sizes a physical `[rows, columns]` matrix; a descriptor from an
existing format uses its bound layout, including padding and scales.
`supports_encode()` reports a codec capability. For formats usable by
`clumsy_tensor::Direct` in the current build, take `fixed_format()` and
filter with `Direct::validate`: a shared scale or grid needs its own strategy.

To dispatch a runtime format to a concrete codec type, use
`clumsy_compute::with_quantized_block!(format, mode, visit, fallback)`. The visitor macro receives the family (`Ggml` or `Fp8`) and
the public block type. `decode` includes the FP8 grid; `direct_encode` excludes
it because the grid encoder also needs the layout.

The DATA and GGML images register their entries with
`clumsy_compute::register_block_codecs!(Fp8, Codecs)` and
`clumsy_compute::register_block_codecs!(Ggml, Codecs)`. Each catalog row supplies
the symbol stem, family and direct-encode flag; the grid's separate encoder
keeps its own packet.

## Contract and current surface

| Interface | Responsibility |
| --- | --- |
| `Block` | Fixed header reservation and typed parameter schema |
| `Decode<X>` | Prepare a group and visit its working values |
| `IndexedDecode<X>` | Prepare and decode a group at its original block coordinates |
| `Encode<X>` | Encode one payload under the supplied parameters; optionally map back into the same representation |
| `DenseBlock` | Dense value construction, splat, map and map2 |
| `BlockRef` | Bind payload and parameter memory |
| `BlockSlice` | Check header/payload geometry and retain parameters across subviews |

[`encoding.rs`][encoding] owns these contracts and runnable examples.
A block need not be `Copy`, `MemoryValue` or one supported whole-object
transfer. Codecs must respect padding and value validity when interpreting bytes.

GGML codecs are available in Compute without a Cargo feature; upper-layer
exports retain their own feature selection. See [GGML codec owners][ggml]
for supported encode/decode directions and the pinned-reference provenance.

### Q8 decode groups

In [`Decode`][encoding], a **group** is the run of values that share prepared
state; its size is independent of the load width. `Q8_0` has one group of
32 signed codes sharing a binary16 scale.

The 32-value absolute-maximum reduction belongs to encoding. A consumer of an
existing Q8 cache reads the stored scale; it does not fit that scale again.
Measure cache append separately from attention over prepared history when
attributing quantization cost.

That reduction can use cooperating lanes, but its group size does not determine
the best execution width. A wider group can reduce each lane's private work
while increasing the executed addressing and control instructions across the
launch. Compare small and large batches, retain the codec's scale and rounding
contract, and verify serialized bytes before selecting a cooperative mapping.

`Decode::decode` prepares each group once. To visit just one group, pass its
number to `prepare_group`, then pass the returned state and the same number to
`decode_group`. For example, group 2 of `Q4_K` emits indices `0..32` with
`LOCAL_INDEX = true`, or `64..96` with `false`. Both modes decode the same
32 weights using the scale and minimum prepared for that group.

### Q8 cooperative encoding

[`Q8_0::encode_lanes`][ggml-encode] fits the same 32-value block as scalar
`Encode`, with a fixed fragment of consecutive values held by each lane.
The fragment size determines how many lanes cooperate on one scale:

| Values per lane | Lanes per block | Blocks per wave32 | Blocks per wave64 |
|---:|---:|---:|---:|
| 1 | 32 | 1 | 2 |
| 2 | 16 | 2 | 4 |
| 4 | 8 | 4 | 8 |
| 8 | 4 | 8 | 16 |

Each lane first reduces its own fragment, then exchanges maxima inside its
logical group. Buffering several values amortizes address calculation and scale
fitting across those values. Measure the resulting instruction work, registers
and runtime for both small appends and large batches before selecting a size.

All lanes remain active through the collectives. Supply zeros for absent work
and padded coordinates, and mask only the caller's memory accesses. The helper
returns a scale and code fragment, or a uniform error for the block; it publishes
no memory. The caller writes each scale once and each lane's codes at their
corresponding offsets. Q8_0 blocks are 34 bytes and two-byte aligned, so adjacent
code pairs can use halfword stores. Four-code fragments still need an
alignment-safe store sequence. Input strides remain part of the memory adapter;
holding adjacent logical values does not make a strided input contiguous.

The paged Q8 append adapter also pairs corresponding K and V blocks. A lane
group reuses their token/head/block decomposition, slot lookup and destination
offset, then encodes each projection with its own input strides and scale.
Explicit projection indices let the backend keep argument accesses uniform;
verify that lowering in the native artifact when changing the adapter.

### GGML IQ and K decode groups

The 256-value GGML blocks use the same rule: one group per effective scale.
F32, F16 and BF16 views use identical groups; the narrow views round the F32
reconstruction once.

| Formats | Values per group | Groups per block |
| --- | ---: | ---: |
| `Q2_K`, `Q6_K`, `IQ1_M`, `IQ2_XS`, `IQ2_S` | 16 | 16 |
| `Q4_K`, `Q5_K`, `IQ1_S`, `IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` | 32 | 8 |

`Q2_K`, `Q4_K` and `Q5_K` prepare the subtractive minimum alongside the scale.
`IQ1_M` uses one scale for 16 values but selects a separate delta for each
half of 8. Packed codes, signs and codebook lookups inside a group do not
change its logical size.

## Header reservation and parameter interpretation

`Block::HEADER_BYTES` reserves one fixed prefix; `Parameter` describes its
typed contents. Variable auxiliary data needs its own owner.
`BlockSlice` checks the structural header, payload alignment and complete-block
extent. A caller must still validate format-specific header semantics and keep
both payload and parameters alive.

For streaming input, call `QuantizedFormat::validate_fragment(offset, bytes)`.
Count `offset` from the start of the encoded storage, **including the header**.
For a fixed-block format the first fragment must contain the whole header;
payload fragments start and end on block boundaries relative to that header.
For an indexed FP8 grid the offset tells the validator whether bytes are header,
codes, padding or scales. Do not rebase a subview to zero: the same bytes can
be valid codes but invalid padding. See [FP8 grid geometry][grid] for the layout.

## Header-aware encoded storage and optional preparation

Tensor's [`QuantizationStrategy` and `QuantizeBuffers`][strategy] separate
format planning, optional statistics/preparation, payload encoding and
publication. Use that route for a codec that needs a header or preparation
pass; `Direct` is the zero-header, one-stage path.

[`quantized::from_encoded_format`][tensor] validates owned encoded storage using
the shared registry. Tensor views, serialization and compute traversal must
agree on that registry's geometry. See [scaled FP8](../tensors/scaled-fp8.md)
for the prepared-grid workflow.

## Mapping back into the same representation

Use `Block::map_with` for a single native block or `BlockRef::map_into` for
an explicit destination. The default `Encode::map_memory` stages one transformed
value per input, in order, then re-encodes under the same parameters. An identity
map is not a byte-preserving copy. `Q8_0` needs scratch for 32 working values;
dense SIMD overrides the default and needs no external workspace.
Pass a cursor for the complete scratch layout, not a promise that the entire
layout can be transferred in one load.

Scratch is exclusive to one active serial mapping. Concurrent invocations need
disjoint regions; sequential phases can reuse them. CPU callers keep arrays
alive and initialize values before reads. GPU callers can use
[`LaunchShared`](memory.md#launch-sized-shared-memory), with synchronization
owned by the kernel. Block methods insert no barriers.

For mapping, source and encoded destination may alias exactly but must not
partially overlap. Scratch and parameters must be disjoint from source and
destination; ordinary encode input and decode output also have disjointness
requirements. An encoder error need not roll back previous writes. Consult the
specific method's safety contract before composing memory views.

## Private scalar S8 codecs

Compute's `encoding/scalar.rs` implements S8 encoding and decoding on typed
blocks. These are private algorithms, not archive formats. CQ tags (including
`cq.q8s8.g8.v2`) are unknown to the archive reader. See the
[quantization guide](../tensors/quantization.md) for supported formats.

## References

- [Block, codec and unsafe-memory contracts][encoding]
- [Physical format registry][format]
- [GGML implementations and pinned-source attribution][ggml]
- [Memory handles and layouts](memory.md)

[encoding]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding.rs
[codec]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/codec.rs
[traversal]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/traversal.rs
[format]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/format.rs
[ggml]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/ggml.rs
[ggml-encode]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/ggml/encode.rs
[grid]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/fp8/grid.rs
[strategy]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/quantized/strategy.rs
[tensor]: https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/quantized.rs
