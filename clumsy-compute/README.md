# Clumsy's Compute

The shared abstraction layer beneath Clumsy's CPU and GPU kernels: datatypes,
layouts, memory access, scalar operations and cooperative execution. CPU adapters
run supported algorithm bodies as ordinary Rust functions, preserving logical
lanes and work phases. They provide a correctness oracle; native synchronization,
lowering and performance still need native checks.

Compute does not own managed tensors or a host GPU runtime. Fixed and borrowed
metadata work without allocation. The `alloc` feature adds owned layouts and,
on CUDA/HIP, a device-heap allocator; CPU scratch remains caller-owned.

Math is **non-strict by default**. Opt in with the `strict-math` Cargo feature
on Compute and rebuild matching device images. This is separate from choosing
Full/Approx; the [arithmetic policy guide](../docs/src/kernels/arithmetic-policy.md#strict-math-is-opt-in)
describes the feature's scope and how to enable it.

## Start with a shared algorithm

Two small CPU examples use caller-owned arrays and need no optional Compute
features. Run them from the workspace root:

```sh
cargo run --locked -p clumsy-compute --example shared_map2
cargo run --locked -p clumsy-compute --example custom_kernel
```

[`shared_map2`](examples/shared_map2.rs) constructs deferred
`RawTensor::map2_contiguous` work and executes it through `LazyWork`.
[`custom_kernel`](examples/custom_kernel.rs) defines a `#[kernel]` operation
with a `#[repr(C)]` argument packet, derives `KernelArg` field access, and calls
its typed CPU entry. The examples print `SHARED_MAP2_PASS` and
`CUSTOM_KERNEL_PASS`, respectively. The caller establishes pointer validity;
the derived packet view and typed descriptor do not prove memory extents.

Numerical oracles and the standalone PTX diagnostic live in
[`tools/compute-probes/`](../tools/compute-probes/README.md). They remain Cargo
example targets of `clumsy-compute`; the directory describes their inputs and
execution modes.

The [reduction and scan bodies](tests/common/subgroup_value.rs) run through the
[CPU test](tests/subgroup_value.rs) and
[CUDA entry wrappers](../tools/cooperative-kernels.rs). From the workspace root:

```sh
cargo test --locked -p clumsy-compute --test subgroup_value \
  same_reduction_and_scan_bodies_run_as_ordinary_cpu_calls
```

Read the [compute design](../docs/src/design/compute.md) for how logical lanes,
scratch and synchronization adapters keep the numerical algorithm shared.
A CPU pass does not establish GPU barrier correctness or native availability.

## Find the owning abstraction

| Work | Guide | Source owner |
| --- | --- | --- |
| What is supported, by operation, element type and target | [Capability table](../docs/src/features/clumsy-compute.md) | [`ops`](src/ops.rs), [instruction gates](../clumsy-rustflags/src/capabilities.rs) |
| Scalar identity and supported representations | [Datatypes](../docs/src/tensors/datatypes.md) | [`DType`, `Scalar`](src/dtype.rs) |
| Element strides and dynamic shapes | [Raw tensors](../docs/src/kernels/raw-tensors.md) | [`Layout`](src/element.rs), [`DynLayout`](src/dynamic.rs) |
| Byte maps, tiles and swizzles | [Memory](../docs/src/kernels/memory.md) | [`layout`](src/layout.rs) |
| Access through `Memory::get/set` and transfers | [Memory](../docs/src/kernels/memory.md) | [`Memory`](src/memory.rs) |
| Pointwise traversal | [Raw tensors](../docs/src/kernels/raw-tensors.md) | [`RawTensor`](src/raw_tensor.rs), [mapping](src/raw_tensor/mapping.rs) |
| Custom CPU entry and typed argument packet | [Custom kernel example](examples/custom_kernel.rs), [Launch policies](../docs/src/kernels/launch.md) | [Typed kernel descriptors](src/kernel.rs), [kernel and packet macros](../clumsy-compute-macros/src/lib.rs) |
| Scalar rules and derivatives | [Scalar operations](../docs/src/kernels/scalar-operations.md) | [`ops`](src/ops.rs), [backward recipes](src/ops/backward/recipe.rs) |
| Explicit scalar conversions | [Conversions](../docs/src/kernels/conversions.md) | [`Cast` and `CastImpl`](src/conversion.rs) |
| Packed values and SIMD | [Packed values](../docs/src/kernels/packed-values.md), [SIMD](../docs/src/kernels/simd.md) | [packed representations](src/packed.rs), [SIMD](src/simd.rs) |
| Encoded storage and caller-owned codec scratch | [Storage blocks](../docs/src/kernels/encoding.md) | [`Block`, `Decode`, `Encode`](src/encoding.rs), [format registry](src/encoding/format.rs) |
| Subgroup collectives, shared scratch and staged work | [Subgroup and cooperative copies](../docs/src/kernels/subgroup.md) | [subgroup](src/subgroup.rs), [workgroup](src/workgroup.rs), [memory adapters](src/memory.rs) |
| Dense matrix multiplication | [GEMM](../docs/src/kernels/alu-gemm.md) | [shared tile interface](src/nn/tile.rs) |
| Build-time implementation and math selection | [Build configuration](../docs/src/kernels/build-configuration.md), [arithmetic policy](../docs/src/kernels/arithmetic-policy.md) | [configuration macros](../clumsy-compute-macros/src/lib.rs), [`Policy`](src/ops.rs) |

Byte maps and element strides have different units. Copying a memory handle does
not retain its backing or prove an access valid. The unsafe access/traversal
owners document initialization, bounds, alignment and participation obligations.

Storage identity, scalar arithmetic, Tensor registration and native kernel
exports are separate capabilities. Adding one does not imply the others.

## Linked LLVM SPIR-V path

The shader artifact builder sets `cfg(clumsy_spirv)` on a `wasm32` LLVM donor.
This is a build mode, independent of Rust's `target_arch`; an ordinary WASM
build keeps its usual behavior. The donor retains the current `Global<T>` raw
pointer representation and existing argument structs during inlining and scalar
replacement. The builder lowers resource origins and byte accesses before the
module is retargeted to logical SPIR-V. Native argument bytes are not a shader
wire format, and host/device pointer widths do not need to match after those
pointer-containing aggregates have been eliminated.

[`build.rs`](build.rs) assembles the compute-owned
[`llvm/clumsy_spirv.ll`](llvm/clumsy_spirv.ll) into bitcode and declares it through
the same device link-argument mechanism as `clumsy_nvptx.ll` and BF16 helpers.
For bitcode-only output, the shader artifact builder reads the corresponding
`device-libraries.json` from Cargo's declared build-script output directory and
links those inputs explicitly; `--emit=llvm-bc` does not run a native linker.

An entry adapter uses [`spirv::buffer`](src/spirv.rs) or `buffer_mut` with a
constant binding and a runtime byte offset, reads scalar metadata with
`param_u32`, constructs the family's ordinary argument struct and calls its
existing kernel. Metadata occupies binding 3. Existing `Memory` casts, element
offsets, explicit byte offsets and unaligned transfers remain the algorithm's
interface. Storage is physically padded U32 words: every touched word must
exist and be initialized/readable, including neighbors of a narrow store.
Ordinary `get`/`set` retain the GPU natural-alignment contract; use the explicit
unaligned API when a byte offset misaligns the transferred value.

Shader coordinates feed the shared grid-stride pointwise scheduler. Alignment
queries certify only what the logical resource origin proves; the baseline
resource guarantee is four bytes, so an unknown stronger alignment returns
false and ordinary mapping chooses scalar IO. Static `shared_memory!`
declarations, `workgroup::barrier()` and four-byte `Memory` atomics lower to
workgroup variables, a workgroup barrier and atomic word operations; the shader
guide's [workgroup memory](../docs/src/backends/spirv.md#workgroup-memory-and-barriers)
and [atomics](../docs/src/backends/spirv.md#atomics) sections state their limits.
`SubgroupValue` collectives operate on [32 logical lanes](../docs/src/backends/spirv.md#logical-and-hardware-subgroups)
using hardware subgroup operations or workgroup memory. `workgroup::Workgroup`
and `WorkgroupValue` keep one item's state and one subgroup's local value in
each invocation. Compare-exchange, eight-byte atomics and
`SubgroupValue::sync` emit unsupported markers that the artifact builder rejects.
`LaunchShared::with_scratch::<CAP>` supplies a fixed `CAP`-element region at offset
zero; launch-sized shared allocations, device allocation and a host shader runtime
are not supplied by this adapter.

Supported F32 math leaves select native shader semantics: sin, cos, exp, exp2,
tanh, log, log2, log10, pow, asin and sqrt. Both Tanh variants use the shader
leaf. Full/Approx, `vendor-math` and `strict-math` do not replace these leaves
with Clumsy's software policy. Other functions retain their implementation and
must pass the same artifact checks. F16, BF16, F64 and wide-integer Rust APIs
remain available, but native shader capabilities are checked on live emitted
operations; their presence in Compute does not enable Float16/Float64/Int64 in
the portable shader record. The preferred [shader record](../docs/src/backends/spirv.md) enables `float16`, `subgroup` and `float64`; `--int64 native` also enables Int64.

## Decimal and encoded storage

`BigDecimal`, its arithmetic and special functions, and the GGML block codecs
are always part of Compute. They do not require a Compute `bigdecimal` or
`ggml` feature. Upper kernel/Tensor layers select their own exports;
decimal Tensor execution is CPU-only.

Use [decimal types](src/dtype/big_decimal.rs) for representation, exact inputs
and rounding contracts, and the
[scientific guide](../docs/src/development/bigdecimal-scientific.md) for workloads.
Formula-derived constants are committed Rust source; normal builds need no
Python or MPFR. [Regeneration](../docs/src/getting-started/installation.md#mathematical-constants)
uses the workspace tool.

## Random streams

[`PhiloxRng`](src/rng/stream.rs) supplies an allocation-free cursor shared by host
and device code:

```rust
use clumsy_compute::rng::PhiloxRng;

let mut rng = PhiloxRng::with_stream(42, 7);
let unit = rng.uniform_f64();
let [x, y] = rng.normal_pair_f32();
```

Assign stream IDs to logical samples or environments, not worker indices.
Cloning replays a cursor rather than sharing it. The optional `rand` feature
adds the standard RNG interfaces through `rand_core`, without entropy
acquisition, allocation or `std`. Seed layout, exhaustion and numerical
limits live with the [RNG implementation](src/rng.rs).

## Build and extend

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.
The default crate is `no_std`; `std` opts into the host runtime and includes
`alloc`. [Cargo.toml](Cargo.toml) owns the feature list.

Numerical and implementation settings are build-time choices. Follow the
[configuration workflow](../docs/src/kernels/build-configuration.md), and keep
host and device artifacts configured consistently. Macro syntax and fallback
rules belong to [the macro API](../clumsy-compute-macros/src/lib.rs).

On the host, `entry::TYPED.abi()` describes the argument block and its explicit
parameters. A standalone `unsafe extern "C" fn(Args)` signature exposes the same
parameter list through `KernelSignature::PARAMS`; see [the descriptor](src/kernel.rs).
Typed exports and launch policies live in [the kernel layer](../clumsy-kernels/README.md).
For a new operation, follow its scalar rule through traversal and the selected
entrypoint; use [focused checks](../docs/src/development/testing.md) for that
surface.

`KernelStatus<Word>` describes a kernel's status value while packets retain
their primitive storage words. Zero means success. Codec workers accumulate
family-defined `u32` bits with device-scope relaxed OR; the caller resets the
word before each invocation, including captured replays. Codec decoding keeps
NonFinite before Scale; any other nonzero word decodes to `EncoderStatus` with
the raw bits. Index and class-label validators publish one complete `u64`: zero
or the first invalid logical position plus one. They overwrite the word even
for empty input and keep the full position payload. Hosts read status after
completion and validate before dependent dispatch or publishing output. Outside
capture, a codec status surfaces as its `BlockError`; a captured replay reports
the operation's fixed message. A validator status names the first invalid
position. See the [status contract](src/kernel_status.rs).

## Licensing

This package includes separately licensed third-party code. Clumsy's original
code remains available under MIT OR Apache-2.0; that choice does not replace the
terms of the included upstream portions. The aggregate SPDX expression is in
`Cargo.toml`. See [licensing and third-party attribution](THIRD_PARTY_NOTICES.md)
for the source/file inventory, complete package-local license texts and
redistribution guidance, including the separate scope of linked vendor libraries.
