# Separately linked backend example

`clumsy-backend-example` demonstrates a local backend implemented entirely through
`clumsy_kernels::backend`. It registers **`example-matmul`** and supports owned byte
transfers plus nonbatched F32 matmul. Its device uses `Rc`, its buffers use `RefCell`,
and that provider has no shader module or catalogue backend row. Binary and kernel
operations return an explicit unsupported capability. A second provider,
**`example-dynamic`**, reuses its storage/matmul implementation and adds dense F32
Add plus one kernel entry. Neither provider depends on Tensor or a
native GPU driver.

The integration test is a separate consumer crate. Its only reference to this
provider package is the explicit link anchor:

```rust
extern crate clumsy_backend_example as _;

let device = clumsy_kernels::backend::initialize("example-matmul", "")?
    .expect("linked provider");
```

A Cargo dependency alone does not guarantee retention of a distributed-slice
registration. Keep that anchor in the final consumer or in a linked facade. The
consumer uses erased device, buffer and dispatch interfaces; provider types stay
private. Descriptor discovery does not initialize a device. Each `initialize`
call creates a distinct local execution owner.

The `diagnostics` module exposes per-thread call counts for the example's tests.
It contains no resource handles and does not initialize the registry. Tensor's
integration checks use those counts to verify that unsupported work performs no
transfer/allocation and that prepared replay performs no repeated preparation.

## Transfers and matmul

The fixture uses a 16-byte-aligned owned allocation while exposing only the
requested alignment guarantee and logical byte extent. This keeps private
over-alignment from hiding missing requirements in a consumer. Views can start
at any byte offset. F32 values
are decoded from bytes, so a view origin such as byte 3 does not need an aligned
Rust `f32` pointer. `TensorSpec::logical_offset` remains separate from that byte
origin. The matmul implementation takes its dimensions and input strides from
`PreparedMatmul::traversal()` and retains concrete buffers once during preparation.
It supports transposed/strided inputs and contiguous output, with full F32
accumulation. Allocation, module loading, preparation and transfers
deliberately suspend to exercise local scheduling, retained access and cancellation.
Device opening and retained execution remain synchronous.
Dense storage can have a different physical scalar format from its F32 value
interpretation, as with an explicit U32-to-F32 Tensor bitcast. The resource keeps
its physical format and the semantic operation declares F32 values separately.
Encoded transfers preserve their bytes; neither example decodes encoded operands.

The normal argument string is empty. To test exact opaque argument forwarding, the
provider also recognizes this one fixture string, including its final newline:

```rust
"adapter=0, opaque=(keep spaces), utf8=\u{2713}\n"
```

It rejects other strings rather than silently ignoring them. This is a forwarding
test, not a proposed device-selector grammar.

The integration tests cover name discovery, independent owner identity, wrong-owner
and wrong-concrete-type rejection, bounded output writes, arbitrary byte origins,
logical offsets, strided matmul, cancellation, and resources that outlive their
original erased wrappers. Every unsafe call documents the access grants retained
by the caller. A retained handle supplies lifetime, not a storage lock.

## Optional shared tuning

With `autotune`, the same provider implements a typed `AutotunableImpl` family
with one-column and four-column work presets. A `Measurement` adapter runs the
complete operation but returns deterministic synthetic timings that prefer the
four-column preset. These timings are test data, not a CPU benchmark or a claim
that this loop is faster.

`PrepareOptions` controls enrollment. `TuningPolicy::Bypass` prepares the ordinary
loop without creating a namespace, key, cache or measurement. Enabled tuning
enrolls the backend-owned compatibility namespace after typed resource recovery,
then selects a choice through the existing shared tuner. **Preparation may execute
tuning trials**, so the caller must hold its complete input and output access
grants during preparation as well as each later run. The retained dispatch contains
the selected typed choice and a fresh concrete command. Replays perform no provider
lookup, resource downcast, tuning-key construction or cache lookup.

The `fastrace` feature enables existing discovery counters. Tests compare those
counters around bypass and retained replay, and check that a second preparation
reuses a cached choice without repeating measurements. The base build has no tuning
module or timer requirement. A private typed test uses an isolated in-memory cache
to verify the synthetic winner and fresh resource rebinding, independently of
optional disk-cache settings.

## Run the consumer

From the workspace root, the first command exercises release link retention and
the provider without any timer support. The second adds shared tuning and discovery
counter assertions; the empty cache path disables optional disk writes for the run.

```sh
cargo test --locked --release -p clumsy-backend-example --no-default-features

CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR= cargo test --locked --release \
  -p clumsy-backend-example --no-default-features --features autotune,fastrace
```

To isolate the consumer's release registration check:

```sh
CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  cargo test --locked --release -p clumsy-backend-example --no-default-features \
  --test consumer explicit_anchor_discovers_semantic_only_provider_and_preserves_arguments
```

This crate demonstrates the backend-author contract. It does not wire a dynamic
device into Tensor itself or provide a production CPU/GPU matmul implementation.

## Tensor and kernel entries

Tensor's `dynamic` feature consumes the same separately linked providers:

```rust
extern crate clumsy_backend_example as _;

let owner: clumsy_tensor::Device = "example-dynamic".parse()?;
let x = clumsy_tensor::Tensor::from_slice_on(&[1f32, 2.], &[2], &owner).await?;
let y = x.add(&x).await?;
let host = y.to_device(&clumsy_tensor::Device::Cpu).await?;
assert_eq!(host.as_slice::<f32>()?, [2., 4.]);
```

`example-dynamic` registers the `example-custom` module with a private typed
artifact for `example_scale`. Consumers select `Module::registered("example-custom")`
and launch through their ordinary `operation::kernel::Kernel`, with the same
binding callback a CPU owner uses. The entry computes
`output[i] = input[i * stride] * factor`, and its packet is a `repr(C)` struct
with these fields in this order:

```text
input: Global<f32>, output: Global<f32, ReadWrite>, len: u64, stride: u64, factor: f32
```

A consumer declares that packet with `#[derive(ShaderArg)]` and an entry with
`#[kernel(admit = ...)]`; Tensor encodes it into an `Operation::Kernel`. Each
view field then holds a byte offset within its bound resource, and the view
list names that resource among the invocation's inputs, outputs and scratch.
No native pointer reaches the provider. The
provider copies the values into a concrete command during preparation and
validates byte bounds/access. `example-rejected` supplies an intentionally failing
module artifact so tests can distinguish a real loader error from an unsupported
operation. It is never selected as a fallback.

Run the public Tensor checks, including guarded transfers, strided semantic
operations, kernel launches, prepared replay and capture publication:

```sh
cargo test --locked --release -p clumsy-tensor --no-default-features \
  --features dynamic,fastrace --test dynamic_backend
```

This is CPU-backed framework evidence. It does not qualify GPU execution,
performance, all Tensor operations or accelerator gradient execution.
