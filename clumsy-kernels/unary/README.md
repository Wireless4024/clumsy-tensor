# Clumsy's Unary Kernels

One tensor input with typed uniform parameters, grouped/scalar traversal,
unary backward entries and BigDecimal special-function coefficient prefixes.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

This crate builds independently as a host library or a native device artifact.
Numerical implementations live in `clumsy-compute`; no sibling kernel crate
is a dependency.

With no device selectors, a direct build exports the non-decimal family.
`kernel-*` and `dtype-*` features narrow that export set; `all-kernels` and
`all-dtypes` override those filters for ordinary dtypes. Decimal kernels are
host-only; no selector exports them to CUDA/HIP. Shared arithmetic and typed
host descriptors remain available.

The [unary export table](src/unary_exports.rs) is the coverage owner. Each row
states the operation, input and parameter types, parameter construction and
capture, scalar and grouped roles, and either `backward [...]` or `forward_only`.
`input => output` marks a different result type. Use `Prepared::work_for`
with both element types for these entries.
Backward entries name their gradient storage and mapper explicitly, including
the distinct BF16 saved-value rules. Add coverage to that table; the emitters
do not infer it from operation or dtype names.

## Coverage limits

These forward/backward differences are the supported native contract:

| Operation or storage | Native forward | Native backward | Host decimal coverage with `bigdecimal` |
| --- | --- | --- | --- |
| `Log1p` | F32 only | F32 only | DECIMAL128/512 forward and backward |
| `Log10` | F32 only | None | DECIMAL128/512 forward and backward |
| F16 storage | Declared forward operations | F32 gradients | Separate decimal signatures |
| Raw E4M3FN and E5M2 | `Sqr`, `Cube`, `UPowf`, `UPowi` | F32 gradients | Separate decimal signatures |
| [C64 and C128](../../docs/src/features/clumsy-kernels.md#native-complex-kernels) | `Neg`, `Conj`; `Abs` and `AbsSquared` return the real component type | None | None |

A selection feature only filters declared entries; it does not create a missing
signature. Forward support does not imply backward support for the same dtype.

See [build configuration](../../docs/src/kernels/build-configuration.md) for
selection and image paths. Supplied images use the module identity `unary`.

See [third-party notices](THIRD_PARTY_NOTICES.md) for this package and linked
dependency attribution.
