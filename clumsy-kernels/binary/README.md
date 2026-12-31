# Clumsy's Binary Kernels

Two tensor inputs with independent broadcast layouts, compact prepared axes,
three ordinary execution roles, explicit tuning recipes, arithmetic, extrema,
comparisons and U8 mask conjunction/disjunction. It also exports initialized
accumulation and multiplication/division gradient-destination entries; see
[Clumsy's Kernels](../../docs/src/features/clumsy-kernels.md).

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

This crate builds independently as a host library or a native device artifact.
Numerical implementations remain in `clumsy-compute`; no sibling kernel crate
is a dependency. Binary signatures are ordered. `clumsy_add_bf16_f32_bf16`
uses the ordinary `kernel-add` / `dtype-bf16` selectors and scalar layout roles;
it does not export a reversed pair or a 128-bit packet recipe.

For [complex arithmetic](../../docs/src/features/clumsy-kernels.md#native-complex-kernels),
both orders of a mixed pair use the complex dtype selector. The
[export table](src/exports.rs) uses scalar traversal for complex arithmetic
and for `Equal` and `NotEqual`, which write U8 masks. There is no complex ordering.

With no device selectors, a direct build exports the non-decimal family.
`kernel-*` and `dtype-*` features narrow that export set; `all-kernels` and
`all-dtypes` override those filters for ordinary dtypes. Decimal kernels are
host-only; no selector exports them to CUDA/HIP. Shared arithmetic and typed
host descriptors remain available.

See [build configuration](../../docs/src/kernels/build-configuration.md) for
selection and image paths. Supplied images use the module identity `binary`.

See [third-party notices](THIRD_PARTY_NOTICES.md) for this package and linked
dependency attribution.

## Arithmetic domain

The `OperatorDomain` contract beside [the shared algorithms](src/binary.rs)
states the working precision and rounding order of the exported signatures.
Input storage, arithmetic and gradient storage are separate choices. Traversal
recipes delegate arithmetic to the configured Compute operation; packet IO
retains scalar lane arithmetic and does not add an intermediate conversion.
The broader rounding-policy decision remains
[open](../../docs/src/design/unfinalized-specs.md); these signatures keep their
declared numerical behavior.

## Explicit recipes

`BinaryArgs::kernel()` keeps the ordinary contiguous, prepared inline-strided,
and full-width strided selection. `BinaryArgs::recipe_kernel()` additionally
accepts a `BinaryRecipe` and matching host-described `MapWork`, returning a
typed descriptor and host-only `BinaryLaunchWork`, or `None` for an inapplicable
recipe. Each entry uses the native argument layout declared by its typed descriptor.

The bounded menus `BinaryRecipe::PLANS` and `PARAMETERS` expose scalar launch
preferences, one- and two-value inline grid-stride traversals, and 128-bit packet
IO with scalar lane arithmetic. Fixed inline tiles require an uncapped grid
with 128 work-items per tile and two values per work-item. Grid-stride recipes recheck current
device and function limits. See [the recipe owner](src/recipe.rs) for selection
and [the shared entry algorithms](src/binary.rs) for execution contracts.

Packet selection requires a packet-capable signature, equal stored input/output
widths, and the mapping proof at the effective addresses. An input
splatted across a packet needs only scalar alignment; consecutive packet inputs
and output need packet alignment.
An explicit rejected packet recipe does not silently select scalar IO. Custom
vector hooks remain outside these recipe entries, and ordinary selection stays
scalar. Host-only decimal signatures have no packet entry.

`BinaryKernel::TUNING_SLOT` and `BINARY_TUNING_SLOTS` identify dense process-local
runtime slots. They are not persistent operation identities. The optional `serde`
feature serializes recipe choices; no pointers or launch resources are serialized.

The host facade's `binary_tuning::BinaryImpl<T, Op>` enrolls these choices in
the [shared tuner](../../docs/src/kernels/autotune.md#binary-mapping-recipes).
Tensor's explicit bypass executes the ordinary selector before tuning setup.
Direct leaf consumers need no native tuner or driver.
