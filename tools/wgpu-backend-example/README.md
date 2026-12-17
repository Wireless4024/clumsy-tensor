# WGPU through the generic Tensor interface

This executable links `clumsy-tensor` with its generic `dynamic` feature and
links `clumsy-wgpu-backend` as a separate dependency. It does not enable Tensor's
`wgpu` convenience feature. Its explicit provider anchor is:

```rust
extern crate clumsy_wgpu_backend as _;
```

That reference keeps the provider's backend registration in
the final executable. The rest of [main.rs](src/main.rs) uses ordinary `Device`
and `Tensor` APIs. It does not access a WGPU device, buffer, pipeline or dispatch
type, and the provider has no Tensor dependency.

`Device::from_env()` resolves `wgpu(adapter=0)` through the Dynamic registry and
passes `adapter=0` to the provider. The provider selects a Vulkan hardware adapter,
or a Metal one on an Apple platform without MoltenVK;
its ordinals refer to the filtered WGPU hardware-adapter list. An empty argument
string selects ordinal zero. A software adapter is not selected as a fallback.

## Run

The provider embeds the shader entries from the workspace image store, so
build them first; that step needs the
[shader toolchain](../../clumsy-kernels/artifact/README.md#build-spir-v-and-wgsl).
Without them the example still builds, and its first Add fails naming this
command. Then, from the workspace root, with cached dependencies:

```sh
cargo xtask spirv --locked
CLUMSY_DEVICE='wgpu(adapter=0)' \
cargo run --release --locked --offline -p wgpu-backend-example
```

Normal workloads leave the optional device lock off. For development checks
sharing a machine, see [development device locks](../../docs/src/getting-started/environment.md#queue-gpu-jobs-across-checkouts).
WGPU, CUDA and HIP ordinals need not identify the same physical card.

The program uploads `[1, 2, 3, 4]` and `[10, 20, 30, 40]`, submits ordinary F32
Add and checks the readback against `[11, 22, 33, 44]`. It also submits `lhs + lhs`
and checks `[2, 4, 6, 8]`, exercising two read-only bindings of the same input.
It prints `WGPU_BACKEND_EXAMPLE_PASS` only after those assertions and owner
synchronization complete. These are the executable's checks, not a claim that
hardware execution has already been qualified in every environment.

## Current provider scope

The provider requests default device limits except the workgroup width, up to
1024 invocations, and the adapter's full workgroup storage; see
[device limits](../../docs/src/backends/wgpu.md#device-limits). On a Vulkan 1.2 or newer
adapter it requests shader passthrough and the optional shader features that
adapter offers (16 and 64-bit integers, 16 and 64-bit floats). Every
embedded linked-LLVM shader has a record that uses only U32/F32 computation
and packed byte storage; some also have a
[first record](../../docs/src/backends/spirv.md#entry-records) for a device
that grants what that record declares: 16-bit floats with 16-bit integers, or
64-bit integers.
The default entries use 64×1×1 workgroups and one-dimensional dispatch within the
portable limit of 65,535 workgroups. The provider checks each view's origin
and access, and that its resource ends below 2^31 bytes from the view on.

The provider implements no semantic operation: Tensor's `add` here launches
the binary family's F32 entry, including valid nonzero logical origins and
read-only input aliases. Unsupported traversals or operations produce explicit
capability errors. The data family's copy
entries are exercised through Tensor's ordinary kernel binding and prepared
interfaces in [wgpu_backend.rs](../../clumsy-tensor/tests/wgpu_backend.rs).
This example does not qualify matmul, full training, shader timing or additional
arithmetic profiles.

The executable consumes the provider's embedded shader artifacts; it does not
invoke the shader builder at runtime. See the [provider README](../../clumsy-wgpu-backend/README.md)
for artifact production and kernel packet contracts, and the
[Dynamic backend guide](../../docs/src/backends/dynamic.md) for registration,
ownership and Tensor integration.
