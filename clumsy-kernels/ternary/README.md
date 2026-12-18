# Clumsy's Ternary Kernels

FMA, integer-mask Where and tensor-bound clamp use three tensor inputs with
independent strides, origins and broadcasting. Tensor-clamp backward combines
the seed and three saved operands into one requested gradient contribution.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

This crate builds independently as a host library or a native device artifact.
Host and native entries use the same traversal and element rules; no sibling
kernel crate is a dependency.

With no device selectors, a direct build exports the non-decimal family.
`kernel-*` and `dtype-*` features narrow that export set; `all-kernels` and
`all-dtypes` override those filters for ordinary dtypes. Decimal kernels are
host-only; no selector exports them to CUDA/HIP. Shared arithmetic and typed
host descriptors remain available.

## Where selectors

Where's operation feature includes its mask dtype. Value storage is selected
separately with `dtype-*`; the feature name alone does not identify the value dtype.
The [Where declarations](src/ternary.rs) pair each mask below with native value
storage F32/F64/F16/BF16/U8/U16/U32/I64 and host-only DECIMAL128/512 under `bigdecimal`.
For example, `kernel-where-u8,dtype-f32` selects U8 masks with F32 values.
These declared mask/value pairs are the supported coverage; selectors only filter them.

| Operation feature | Mask storage |
| --- | --- |
| `kernel-where-u8` | U8 |
| `kernel-where-u16` | U16 |
| `kernel-where-u32` | U32 |
| `kernel-where-i64` | I64 |

## Clamp gradient contributions

[`clamp::backward`](src/clamp/backward.rs) exposes a typed four-source `Args`
packet and `ClampBackwardKernel` entries for contiguous, prepared-inline and
wide-strided layouts. `kernel-clamp-tensor` selects these alongside forward
clamp; `dtype-f32`, `dtype-f64` and `dtype-bf16` select their saved operand types.
BF16 includes BF16 and F32 cotangents and mixed destination types.

[`clamp::backward::transpose`](src/clamp/backward/transpose.rs) provides a
cooperative entry for four rank-two column-major views with independent pitches.
Its destination-typed shared exchange coalesces both source and destination
access. Native admission uses complete-tile parallel work and live-cell utilization, and its planner
checks each typed source span and the collective launch resources.

The caller supplies one parent role and Overwrite/Add mode, retains all inputs
and metadata through completion, and provides a disjoint dense destination.
Tensor invokes requested roles sequentially so repeated operands keep their
publication order. The [capability page](../../docs/src/features/clumsy-kernels.md#clamp-gradient-destinations)
records predicates, rounding and zero semantics; the packet and planner document
the projection and access proofs.

See [build configuration](../../docs/src/kernels/build-configuration.md) for
selection and image paths. Supplied images use the module identity `ternary`.

See [third-party notices](THIRD_PARTY_NOTICES.md) for this package and linked
dependency attribution.
