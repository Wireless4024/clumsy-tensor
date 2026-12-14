# Downstream kernels and Tensor VJPs

This is its own Cargo workspace. Cargo
does not inherit patches from a dependency's workspace. The example's
`[patch.crates-io]` paths keep the host, Tensor and device kernel on the same
checkout. If you copy the example elsewhere, point those paths at your checkout.
Its `.cargo` and nightly toolchain configuration are also local to the example.
The kernel crate declares the `clumsy_spirv` cfg emitted by the shared kernel
macro in its lint configuration, including when compiling CPU or native kernels.

Run `cargo run --bin catalogue` from this directory for the host registration
example (no GPU or installed artifact builder required). Its library registers
the CUDA variant of `write_value` beside the built-in `nn` using
`#[clumsy_kernels::module(default)]`. The binary finds the logical module by name
and catalogue ID, then resolves `BackendKey::CUDA` to read the same stored
`PtxSource`. The example payload is the `write_value` PTX fixture. With `--features cuda`,
the same executable opens an eager CUDA context and reports how `write_value` was loaded.
Running it again with the same toolchain, SM and cache can load the cached cubin
without another assembly.

From the Clumsy root, install the author-side tool:

```sh
cargo install --path clumsy-kernels/artifact --features cli --locked
cd tools/downstream-kernel-example
clumsy-kernels-artifact print-config --sm 89 --ptx 8.8 > .cargo/config.toml
cargo run -- cpu
clumsy-kernels-artifact amdgpu --manifest-path kernels/Cargo.toml \
    --gfx gfx1201 --out-dir artifacts
cargo run --features hip -- hip
cargo run --features cuda -- cuda
```

Select a processor supported by your device; `gfx1201` is the tested RX 9070 XT.
The checked-in CUDA target is the tested SM89 with PTX 8.8. Regenerate
`.cargo/config.toml` with `print-config --sm <SM> --ptx <PTX>` for a different
explicit target supported by your compiler and device. The command does not
detect hardware. The local `rust-toolchain.toml` already includes the CUDA
linker component and NVPTX standard library; copy it with the example.
For a project with other Cargo settings, merge the two printed tables into its
configuration. Unset `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS` overrides to use the
target block. See [generated configuration](../../clumsy-kernels/artifact/README.md#generate-downstream-cuda-configuration)
for the installed-core panic policy and host flag placement.
For runtime qualification, select the intended HIP GPU with ROCR_VISIBLE_DEVICES.

The Rust kernel adds seven to 257 u32 values. CPU dispatch uses the same body;
CUDA/HIP launch through the ordinary Tensor execution owner and common driver
buffers. Results are exact. The binary asserts no built-in CUDA/HIP images were
embedded, and that trying an absent built-in Tensor operation is rejected.

The CUDA run also launches `write_value(u32, device pointer)` from a separate
PTX module and reads the written word back. See `src/explicit.rs` for the
typed parameter list and `kernels/write_value.ptx` for the device signature.

To export standalone CUDA cubins, run the installed builder from this directory:

```sh
clumsy-kernels-artifact cuda --module external=./kernels \
  --module explicit=./kernels/write_value.ptx --sm 89 --ptx 8.8 --release --locked
```

Both modules start together. Working PTX/cubins and logs are under this caller's
`target/kernels/downstream/`; loader-shaped images and receipts go to
`target/kernels/images`, or `--out-dir`. The scheduler source is packaged with
the CLI. `--no-scheduler-overrides` selects the stock-linker path. This command
does not change the host's Cargo artifact dependency: the CUDA host example
above still embeds PTX through that dependency.
The [mixed workspace example](../../docs/src/kernels/build-configuration.md#selecting-device-kernels-for-iteration)
uses the same builder through `cargo xtask cuda`, adding a built-in family.
Install with `--features spirv` to also use `clumsy-kernels-artifact spirv` for
shader-compatible kernels; see the [author tool](../../clumsy-kernels/artifact/README.md#build-spir-v-and-wgsl).

`build.rs` packages the modules using `ModuleBuilder`; `include_module!` builds
direct descriptors held in `LazyLock`s, with images and entry metadata separated
by backend. These direct descriptors remain independent of named catalogue
registrations. CUDA's Rust artifact
dependency is declared explicitly. AMD uses the
installed tool and package-relative `artifacts`, or an explicit `EXTERNAL_HSA`
file/directory. A missing or malformed image fails the build, at the override
or in `artifacts`.
No generated images, lockfile, or benchmark output belongs in the example source.

The library target is deliberately named `independent_kernel`, differently from
its `external-kernel` package, to exercise metadata-based artifact selection.
The kernel's `[package.metadata.clumsy.image]` table names the module `external`.
For an isolated build, matching unpacked `.crate` snapshots can supply the
dependency overrides instead of checkout paths. Install the artifact package
with its `cli` feature into a separate Cargo prefix, and run its executable from
the extension project. Neither CUDA nor AMDGPU compilation reads the original
checkout; the caller owns its outputs and dependency configuration.

The original `downstream-kernel-example` binary remains the minimal packaging
and raw-buffer control. The separate `tensor_vjp` binary demonstrates the public
Tensor operation and guarded kernel-binding interface.

## Native device allocation

The kernel crate enables `alloc` on its own `clumsy-compute` dependency because
the u32 entry uses Rust collections. The ordinary CPU/CUDA/HIP commands above
exercise allocation without an additional consumer feature or build flag,
retaining the exact add-seven output and ordinary launch/readback path.

Each input repeatedly exercises an over-aligned `Box`, aligned `Vec` growth and
shrink, element destruction, zero-initialized storage, and indirect `DynLayout`
construction/clone/use/drop. Native allocation has no example-provided arena or
size cap. Rebuild the HIP image after changing the kernel; host features do not
modify a prebuilt image.

## Shape-changing Tensor operation

`tensor_vjp` implements a row squared norm with independent F32/F64 forward and
backward kernels. Ordinary Tensor backward invokes its custom VJP and writes into
reusable gradient destinations. `OperationConfig` also records one forward capture
node around the same execution. No private Tensor storage or graph API is imported.
The four row entries, scratch fixture and Q8 decode fixture share the external
module with the original u32 entry. Q8 decoding demonstrates binding only, not QAT.

From the Clumsy root, keep the existing target and run the CPU consumer:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --offline \
  --manifest-path tools/downstream-kernel-example/Cargo.toml \
  --bin tensor_vjp -- cpu
```

The numerical native module is packaged as above; no built-in images are embedded.
Native **graph backward** additionally requires Tensor's data-family initialization
and copy kernels. Supply these existing service images at runtime, independently
of the external module. This preserves checked initialized gradient destinations
rather than hiding a CPU upload or changing the allocation policy.

For the qualified SM89/gfx1201 configuration, prepare a directory containing
`data.sm_89.cubin` and/or `data.gfx1201.hsaco`. Existing matching images may be reused.
The repository's normal builders can produce them:

```sh
cargo xtask cuda --family data --sm 89 --ptx 8.8 --release --out-dir target/tensor-data-services
cargo xtask amdgpu --family data --gfx gfx1201 --out-dir target/tensor-data-services
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/downstream-kernel-example/Cargo.toml \
  --features cuda,hip --bin tensor_vjp -- cuda target/tensor-data-services
```

Use `hip` instead of `cuda` in the final arguments for HIP. The AMD external image
must first be built using the earlier author-side command; from the repository it
can also be built through `cargo run -p clumsy-kernels-artifact --features cli -- amdgpu`.
The example accepts only data-service images in this runtime directory. New contexts
select exact matching native targets; this is not automatic architecture conversion.

Native `tensor_vjp` needs the data-service directory: the external entries
initialize their own forward/scratch outputs, but graph backward uses Tensor's
fill/copy services. Full backward
tests use explicit cotangent seeds and exercise cold allocation, reset/overwrite,
and accumulation. Input readback explicitly detaches diagnostic values; this is not
differentiable cross-device transfer support.

Raw entry contracts remain unsafe. Binding validates owner/layout/extent/aliasing,
retains input/output/scratch guards, and publishes only initialized outputs. Kernel
code still owns correct addresses, complete writes, and synchronization. See the
mdBook's Custom operations chapter for the public contract and smooth-gradient checker.
