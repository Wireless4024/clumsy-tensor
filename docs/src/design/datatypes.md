# Datatypes and encoded storage

Storage, arithmetic and differentiation have related but separate identities.
A dtype describes the values in memory. An operation chooses a supported
arithmetic implementation, and a derivative rule declares the precision and
history it can preserve. Keeping those decisions separate lets the same compute
foundation serve both small inference representations and larger scientific
numbers.

## From constant generation to scientific work

Float expansions, big integers and big decimals began as tools for bootstrapping
floating-point constants inside the compute stack. The project could generate
its own numerical inputs with explicit precision and rounding. Those building
blocks then proved useful for scientific calculations and higher-order
differentiation, so the supported arithmetic and derivative rules grew around
them.

The current [constant generator](https://github.com/Wireless4024/clumsy-tensor/blob/main/xtask/src/math_constants.rs)
uses Clumsy integer interval arithmetic. This is a concrete use of the shared
numeric foundation; it does not require every constant to pass through every
large-number representation. Generated constants are checked-in source, so
ordinary library builds do not rerun that numerical work.

Generic scalar types are broader than the registered Tensor operation surface:

| Surface | Current scope |
| --- | --- |
| `BigInteger<N>` / `UBigInteger<N>` | Generic fixed-capacity scalar arithmetic and Tensor storage identity; general Tensor arithmetic and checkpoint value codecs are separate capabilities. |
| `FloatExpansion<T, N>` | Generic scalar arithmetic, with a storage descriptor carrying the base type and limb count; it is not generally registered for packet arithmetic. |
| `BigDecimal<N>` | Generic scalar arithmetic with operation-specific width and precision requirements. |
| Managed Tensor decimal arithmetic | Registered DECIMAL128 and DECIMAL512 operations and their supported derivative rules. |
| Native decimal exports | None in the CUDA/HIP family catalogues. CPU entries and shared algorithms remain available; requesting a missing native entry fails at kernel lookup. |

Large decimal work currently uses CPU as its practical development path.
Keeping a generic CPU type available does not require exporting every possible
width into every device image. The present Tensor decimal registrations are
DECIMAL128 and DECIMAL512; the underlying type system can describe other widths.

Read [datatypes and precision](../tensors/datatypes.md),
[decimal execution contracts](../development/bigdecimal-scientific.md) and
[derivative design](graphs.md). The
[Tensor capability declarations](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/capabilities.rs)
and [device feature selectors](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/unary/Cargo.toml)
show the registration boundary.

## Extensible type identity

`DType` is non-exhaustive so downstream matches can handle unsupported or future
variants explicitly. Its enum discriminants are not a serialized or kernel-ABI
format. Simple types serialize as names such as `"f32"`; parameterized types
carry structured metadata:

```json
{"kind":"big_decimal","meta":{"limbs":15}}
```

The metadata describes the footprint without requiring a new fixed enum variant
for every supported size. Each instantiated value still has a fixed size:
`BigDecimal<15>` contains fifteen coefficient words and a scale word, occupying
64 bytes. It does not grow a heap allocation when its value changes.

Non-exhaustiveness allows source-level fallback handling. An older reader still
needs support for a new serialized kind; unknown names or invalid metadata
produce errors. Adding a storage identity also does not create arithmetic,
conversion or derivative implementations automatically.

See the [dtype definition](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/dtype.rs)
and [descriptor serialization](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute-macros/src/dtype.rs).

## Encoded values are a first-class storage choice

Consumer GPUs are a primary target. Their finite VRAM makes compact weights,
bounded residency and compact attention history central design concerns.
Quantized storage therefore participates in the storage, loading and kernel
interfaces, with its representation preserved through supported checkpoints.

The `encoding` module separates an encoded representation from its working
values. Its `Block` types are storage blocks: units of encoded data, distinct
from GPU thread blocks.

| Interface | Responsibility |
| --- | --- |
| `Block` | Physical representation, header reservation and parameter schema. |
| `Decode<X>` | A supported interpretation into working values of type `X`. |
| `Encode<X>` | Encoding from working values, with explicit scratch requirements. |
| `BlockRef` / `BlockSlice` | Views binding payload and parameter memory. |

Codecs operate through `Memory` handles, and the caller supplies scratch. The
interface does not add hidden allocation or synchronization. A decode can feed
an output directly instead of first expanding an entire tensor into another
global allocation. Encoding, working precision and traversal can evolve
independently.

`Block::HEADER_BYTES` gives each format a fixed byte extent independent of payload
block size. Per-tensor scaled FP8 uses that boundary for a 16-byte scale header
and one-byte payload values. Plain dense FP8 remains unscaled; encoding and
logical reconstruction dtype are separate choices.

`QuantizedFormat` is also non-exhaustive and centralizes block geometry and
validation. Higher layers can preserve an encoding without each inventing its
own byte-count calculation. This first-class representation does not imply
that every format is trainable or supported by every operation; frozen
quantized weights and their supported activation gradients have explicit
contracts.

See [Block interfaces](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding.rs),
[format geometry](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-compute/src/encoding/format.rs),
[weight quantization](../tensors/quantization.md) and
[precision contracts](../tensors/precision-contracts.md).
The [checkpoint design](models-and-state.md#safetensors-is-the-primary-checkpoint-container)
explains how custom representations fit in ordinary safetensors files.

[All design chapters](index.md).
