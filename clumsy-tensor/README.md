# Clumsy's Tensor

Clumsy's tensor API, backed by the workspace's compute, kernel and runtime
packages. To try it in your browser, start with
[Your first tensor](https://clumsy-tensor.pages.dev/getting-started/first-tensor).
For the API in this checkout, see the [crate documentation](src/lib.rs).

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

**[Guide](../docs/src/index.md)** · **[First tensor](../docs/src/getting-started/first-tensor.md)** ·
**[Paged attention](../docs/src/tensors/paged-attention.md)** ·
**[TurboQuant/KV formats](../docs/src/tensors/turboquant.md)** ·
**[Environment variables](../docs/src/getting-started/environment.md)**

## Run a tensor example

From the workspace root, using its nightly toolchain:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example hello_tensor
```

[`hello_tensor`](examples/hello_tensor.rs) prints `HELLO_TENSOR_PASS` after
checking a shared view, matrix product and sum. Follow
[your first tensor](../docs/src/getting-started/first-tensor.md) to compare a
view with a copy. Then replace `hello_tensor` with
[`device`](examples/device.rs) to see which device was selected, or
[`paged_kv`](examples/paged_kv.rs) to check prefill and cached decode across
noncontiguous pages without a model.

Tensor state is thread-local. Await numerical operations, but don't assume an
individual CPU kernel can be interrupted. Long custom loops can call
`tensor.device().cooperate().await` between chunks **after releasing storage
guards**. See [CPU cooperative checkpoints](../docs/src/design/async-execution.md#cpu-cooperative-checkpoints)
for the scheduling and transfer boundaries.
Views share backing, explicit copies own independent values, and
device selection does not imply an automatic transfer. Native execution needs
the backend feature and matching operation images. The
[complex number example](../docs/src/tensors/datatypes.md#complex-numbers)
shows a shared component view and a real-valued result on CPU, CUDA or HIP.

The optional `dynamic` feature connects providers through one erased
device/buffer/dispatch interface. On native hosts link a provider crate explicitly,
then use `Device::dynamic(name, args)?`, `"name(args)".parse::<Device>()?`, or
`Device::from_env()`. Clones share one initialized owner; reopening the same
provider creates another. Upload/readback and admitted binary, matmul, and custom
kernel calls use ordinary Tensor guards and publication rules. Providers may
support only selected operations. Native `DeviceSelector` discovery and byte-only
pooling do not become dynamic capabilities. A provider can report a shared
memory domain, and free and total bytes, for
[capacity preflight](../docs/src/models/resource-preflight.md#allocator-aware-gpu-capacity).
See [dynamic backends](../docs/src/backends/dynamic.md) and
[device selection](../docs/src/getting-started/devices.md).

The optional `wgpu` feature includes `dynamic` and links the separate
`clumsy-wgpu-backend` provider. Select `CLUMSY_DEVICE='wgpu(adapter=0)'` for
native Vulkan, or Metal on an Apple platform without MoltenVK. For example,
F32 `sum`, `mean`, `min`, `max` and `softmax` run along a selected axis,
including backward, without automatic transfers to the CPU.
Check the [Tensor capability table](../docs/src/features/clumsy-tensor.md#reductions-and-normalization)
and [WGPU guide](../docs/src/backends/wgpu.md) for limits, exact-byte transfers
and a runnable example. A native application can instead enable only
`dynamic` and anchor the provider itself.

On `wasm32-unknown-unknown`, use `Device::webgpu().await?` in a Web Worker.
The [browser WebGPU example](../docs/src/backends/wgpu.md#browser-webgpu)
checks [Tensor operations and first-order gradients](../docs/src/features/clumsy-tensor.md#browser-operation-coverage)
on hardware with automatic transfers off, then tests CPU fallback separately.
Open the same page with `?cpu` to run the gradient checks without WebGPU.
The [static site builder](examples/browser_webgpu/build.py) includes a
[tiny SmolLM3 fixture](../docs/src/backends/wgpu.md#smollm3-in-a-browser-worker):
use `?smollm3` or `?smollm3&cpu` to check prefill, cached decoding and one
F32 training step against saved Hugging Face and PyTorch results.
Append `&bench` to [time repeated inference](../docs/src/backends/wgpu.md#browser-qualification)
without timing training.

Use `clumsy_tensor::block_on(async { ... })` at a synchronous application
boundary. It runs the owned local runtime and returns the future's output
unchanged, without requiring `Send` or `'static`. With `fastrace`, it adds a
poll-scoped child/root span and probes ready GPU intervals plus flushes after
runtime teardown, including unwind cleanup. The application installs its own
reporter; the wrapper does not select one or read tracing environment variables.
Use its automatic trace root for bounded work; services should retain separate
request or batch roots so unfinished traces do not accumulate for the process lifetime.
Inside another async executor, use `clumsy_runtime::nested(...).await` for
cooperative execution. See the [runtime guide](../docs/src/runtime/index.md).

CUDA and HIP owners default to cooperative GPU completion. Set
`CLUMSY_GPU_COMPLETION=blocking` before construction to use native waits, or pass
immutable options explicitly:

```rust
use clumsy_tensor::{CompletionMode, Device, DeviceOptions};

let device = Device::cuda_with_options(
    0,
    DeviceOptions { completion: CompletionMode::Blocking },
)?;
```

Use `Device::hip_with_options` for HIP. Explicit options bypass the
completion environment lookup. Each owner retains its selected policy, including
its CUDA/HIP streams; CPU ignores this GPU setting. Transfer, prefetch and loading
APIs remain available under their normal capability features
in both modes. File reads still use the owned runtime, and the setting does not
change packing, native context scheduling or allocation policy. See
[GPU completion](../docs/src/runtime/completion.md) for waiting and cleanup behavior.

| Task | Documentation |
| --- | --- |
| Create tensors and reason about aliasing | [First tensor](../docs/src/getting-started/first-tensor.md), [ownership](../docs/src/tensors/ownership.md) |
| Use paged attention and compressed history | [Paged attention](../docs/src/tensors/paged-attention.md), [TurboQuant/KV formats](../docs/src/tensors/turboquant.md) |
| Quantize model weights | [Weight quantization](../docs/src/tensors/quantization.md) |
| Take gradients, JVPs or Taylor coefficients | [Derivative transforms](../docs/src/tensors/derivative-transforms.md), [Taylor mode](../docs/src/tensors/taylor.md) |
| Fit a `clumsy-nn` module through fourth derivatives | [Beam PINN](examples/taylor_pinn.rs), [AdamW and Newton–CG](../docs/src/training/optimizers.md#beam-pinn-application) |
| Differentiate or integrate uniform histories | [Fractional calculus](../docs/src/tensors/caputo.md), [Caputo L1 applications](examples/caputo_l1.rs), [higher orders and integrals](examples/fractional_calculus.rs) |
| Infer tracer order and diffusivity from eight sensor readings | [Inverse fPINN walkthrough](../docs/src/tensors/caputo.md#infer-tracer-transport), [CPU example](examples/inverse_fpinn.rs) |
| Load models and bound weight residency | [Transformer loading](../docs/src/models/transformers.md), [streaming](../docs/src/models/streaming.md) |
| Preflight additional allocations on shared GPUs | [Persistent allocation preflight](../docs/src/models/resource-preflight.md), [`memory`](src/memory.rs) |
| Inspect host and GPU operation time | [Trace client](examples/trace_probe.rs), [profiling guide](../docs/src/development/profiling.md#fastrace-host-spans-and-gpu-durations) |
| Choose a dense product or tune enrolled operations | [GEMM selection](../docs/src/kernels/alu-gemm.md), [shared autotuning](../docs/src/kernels/autotune.md), [packed GGML recipes](../docs/src/kernels/packed-ggml.md) |
| Reuse sparse activation-row samples | [Shape profiles](../docs/src/kernels/autotune.md#sparse-shape-profiles), [packed profile example](examples/packed_profile.rs) |
| Run the complete chat service | [Inference quickstart](../clumsy-inference/README.md), [current limitations](../docs/src/inference/limitations.md) |
| Select native execution | [CUDA](../docs/src/backends/cuda.md), [HIP](../docs/src/backends/hip.md), [environment reference](../docs/src/getting-started/environment.md) |
| Link a provider for selected operations | [Dynamic backends](../docs/src/backends/dynamic.md), [device selection](../docs/src/getting-started/devices.md) |

## Run on the browser CPU

Build the [WebAssembly example](examples/browser_cpu.rs) from the workspace root
with the pinned nightly and its `rust-src` component:

```sh
cargo build --locked -j 8 -Zbuild-std=std,panic_abort \
  --target wasm32-unknown-unknown -p clumsy-tensor --example browser_cpu \
  --no-default-features --features fast-cpu-compile
```

Open [browser_cpu.html](examples/browser_cpu.html) locally and choose
`target/wasm32-unknown-unknown/debug/examples/browser_cpu.wasm`. Expect dot
products `2` and `-5`, then `F32_MAPPING_MATCH`, `WORKER_WAKE_PASS` and
`BROWSER_CPU_PASS`.
No server, JS bindings generator, GPU or cross-origin isolation is needed.
The debug module is large (hundreds of MB).

One dedicated Web Worker loads the file and runs the F32 operations. Before
each dot product the Rust future waits for inputs from the page. The example
checks that the reply wakes the runtime and that the worker processes a
JavaScript event between batches. A synchronous kernel still occupies the
worker, not the page. This build runs Rayon submissions inline. Neither build
uses WebGPU or the `mesh` module.

For two replicas training with sharded AdamW, use the standalone
[browser mesh example](examples/browser_mesh/README.md). It compares one
worker, two workers and two browsers with the same native CPU run.

### Add two Rayon workers

Build a separate module with shared memory, atomics and the linker's stack and
thread-local storage exports. Build `std` with the same target features:

```sh
CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="-Ctarget-cpu=generic \
-Ctarget-feature=+atomics,+bulk-memory,+mutable-globals \
-Clink-arg=--shared-memory -Clink-arg=--import-memory -Clink-arg=--max-memory=4294967296 \
-Clink-arg=--export=__stack_pointer -Clink-arg=--export=__wasm_init_tls \
-Clink-arg=--export=__tls_size -Clink-arg=--export=__tls_align" \
cargo build --locked -j 8 -Zbuild-std=std,panic_abort \
  --target wasm32-unknown-unknown --target-dir target/browser-pool \
  -p clumsy-tensor --example browser_cpu --no-default-features --features fast-cpu-compile
```

Serve the same HTML on `localhost` or HTTPS with both response headers:

```http
Cross-Origin-Opener-Policy: same-origin
Cross-Origin-Embedder-Policy: require-corp
```

Check `crossOriginIsolated` is `true` in the browser console. Choose
`target/browser-pool/wasm32-unknown-unknown/debug/examples/browser_cpu.wasm`.
Expect the same results plus `RAYON_PASS workers=2` with a positive wake count.
Opening the shared build from disk reports an isolation error; use the first
build if you cannot set the headers.

Two Rayon jobs prepare separate inputs. Each waits until the runtime worker
has heard from **both** compute workers, so one worker cannot pass by running
the jobs in sequence. The runtime worker receives the wakeups and compares
all 262,145 F32 products with an independent inline run. `clockReads` counts
calls to `performance.now()` for automatic fork and arithmetic calibration,
not a speed measurement. The map still chooses whether to fork.

## Trace host work and native GPU compute

Source: [trace_probe.rs](examples/trace_probe.rs). This small example checks its
Tensor results and prints bounded timing summaries without a model download:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fast-cpu-compile --example trace_probe
```

Set `CLUMSY_TRACE_FILE` to stream every reported span to a new JSON Lines file
while keeping the bounded summary:

```sh
CLUMSY_TRACE_FILE=./trace.jsonl CLUMSY_DEVICE=cpu \
  cargo run --locked -p clumsy-tensor --no-default-features \
  --features fastrace,fast-cpu-compile --example trace_probe

jq -c '{name, duration_ns, properties}' ./trace.jsonl
```

The parent directory must exist and the filename must be fresh. Events, links,
hexadecimal IDs and ordered property pairs are preserved even when summary
capacity is full. The file covers records delivered to the reporter; collector
or native event-pool drops still make a recording partial. Library users opt in
with `TraceProbe::from_env` or `with_json_file`; `TraceProbe::new` performs no
environment lookup or file I/O. See the
[JSON Lines contract](../docs/src/development/profiling.md#stream-raw-records-to-json-lines)
for schema, file errors and sharing considerations.

Set `CLUMSY_TRACE_PERFETTO=./run.pftrace` on `trace_probe` to retain the run
and write it at the end, with or without JSON Lines. You can also
[open a saved recording in Perfetto](../docs/src/development/profiling.md#open-a-trace-in-perfetto)
without rerunning the workload.

With a configured CUDA/HIP backend and matching operation images, add the
backend and `built-in` features and set `CLUMSY_DEVICE` to `cuda(0)` or `hip(0)`.
Host spans describe inclusive operation lifetimes; native `gpu.elapsed_ns`
properties describe device-event intervals for kernels, vendor GEMM, graph
replay and native H2D/D2H copies. JSON's top-level `duration_ns` remains the host
span duration. No device-clock
alignment to host wall time is implied, and tracing adds no ordinary launch
completion wait.

File operations also emit logical `storage.*` host spans, including backend,
byte counts and caller outcome. Exact reads keep one span across short-read
retries. A cancelled caller does not imply cancelled physical I/O or DMA; native
owners retain their existing completion obligations. See
[storage tracing](../docs/src/runtime/file-io.md#storage-tracing).

The `fastrace` library feature forwards instrumentation without forcing
`fastrace/enable`; downstream applications own that choice and the reporter.
This example's dev dependency enables collection. Its application-owned
`TraceProbe` aggregates bounded groups. `clumsy_tensor::block_on` supplies the
span and final ready-only probe/flush. To collect every pending device interval,
explicitly await `profiling::drain_gpu()` inside the async block after closing
submission guards and native capture; the wrapper adds no active GPU wait.
An inherited outer root must still close and be flushed by its caller. See the
[profiling guide](../docs/src/development/profiling.md#fastrace-host-spans-and-gpu-durations)
for examples, limits, native Nsight/ROCm recipes and timing exclusions.
Omit `fast-cpu-compile` when measuring normal CPU execution performance.

## Axis selection

`Dim` accepts `usize`, signed `i32`/`i64`/`isize`, or `D::Minus1`, `D::Minus2`
and `D::Minus(n)`. `Dims` also accepts arrays, slices, vectors and tuples.
Selections resolve against the existing `DynLayout`; negative axes count from
the end, and out-of-range or duplicate axes are errors. Scalars have no axes.
Fixed selections resolve to arrays and unsigned slices stay borrowed. `..`
selects every axis in order; `()` selects none.

To follow a varying input axis through a forward, use the optional
[capture axis analysis](../docs/src/models/capture.md#infer-declared-input-axes).
Operation-owned shape rules preserve dimensions through supported Tensor/NN
operations; reference-based view helpers retain explicit shape dependencies.
Ordinary dispatch does not construct or evaluate symbolic shapes.

```rust
use clumsy_tensor::operation::loss::{cross_entropy, Reduction};
use clumsy_tensor::operation::sorting;

let total = x.sum(.., false).await?;
let rows = x.sum(-1, false).await?;
let columns = x.mean((0, clumsy_tensor::D::Minus1), true).await?;
let probabilities = x.softmax(-1).await?;
let cumulative = probabilities.cumsum(-1).await?;
let indices = sorting::argsort(&x, -1, clumsy_tensor::Sort::default()).await?;
let losses = cross_entropy(&logits, &targets, -1, Reduction::None).await?;
```

`sum`, `mean`, `min`, and `max` take `(dims, keepdim)`. Pass `false` to remove
selected axes or `true` to retain them with extent one. `argmin` and `argmax`
always retain their selected axis. Softmax,
cumulative sum, sorting, indexing, `narrow`, the `operation::shape` functions
`cat`, `stack`, `split` and `chunk`,
`permute`, `transpose`, `unsqueeze`, `squeeze`, `flatten` and `movedim` also
accept axis selectors. Non-last row operations reuse the row kernels and restore
axis order; their outputs may be strided.

For [construction and shape operations](../docs/src/tensors/composition.md),
use `operation::creation::full(0f32, &dims, &device)` for dense zeros and
`operation::creation::full_like(&x, 0.)` for a broadcast scalar.

Shape extents are separate from axis selections. `reshape` and the
[`operation::reduction` functions](../docs/src/tensors/operations.md#reductions-and-row-access)
such as `sum_to_shape(&x, &target)` accept `Axes`, including `&DynLayout`.

Use `-1` for the last axis. [Sorting](../docs/src/tensors/sorting.md) returns
indices with `argsort`, values with `sort_values`, or both with `sort`.
[Cross-entropy](../docs/src/training/normalization-and-loss.md#cross-entropy-from-logits)
takes a class axis and a reduction: `None` for one loss per target, `Sum` for
the total, or `Mean` for the mean over non-ignored targets.

## License and attribution

Original code is available under [MIT](LICENSE-MIT) or
[Apache-2.0](LICENSE-APACHE). Selected derivative and numerical rules are adapted
from PyTorch under its BSD-3-Clause terms, retained in
[LICENSE-PYTORCH](LICENSE-PYTORCH). The axis-selector adaptation from Candle uses
Apache-2.0. The source-package expression is
`(MIT OR Apache-2.0) AND BSD-3-Clause AND Apache-2.0`.

[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) identifies those adaptations,
Candle inspiration and redistribution guidance.
Dependencies and embedded device code retain their own applicable notices.
