# Cargo features

Features select compiled capabilities and build policies. Construct the execution
owner separately. Cargo unifies features for a package throughout a dependency
graph. GPU completion is an immutable per-owner initialization option:
`CompletionMode::Cooperative` by default or `CompletionMode::Blocking`.
Default CUDA/HIP constructors read `CLUMSY_GPU_COMPLETION` once; explicit
`DeviceOptions` bypass that lookup. See [GPU completion](../runtime/completion.md).

Tensor numerical work and NN construction/forward use one async API in every
feature mode. Flags select backend capabilities, loading behavior and compiler
policies; they do not change these async signatures. Metadata, views and local
access stay synchronous; applications choose their executor.

## Tensor and NN

| Feature | Purpose |
| --- | --- |
| `built-in` (default) | Package the ordinary kernel families. Disable for externally supplied images or custom-kernel-only consumers. |
| `bundle` | `built-in`, plus CUDA images for `CLUMSY_BUNDLE_SMS`. The ordinary cubin build uses `ptxas`; `CLUMSY_CUDA_PORTABLE=1` embeds PTX for driver JIT instead. HIP embeds its images without `bundle`. See [embedded images](environment.md#device-bitcode-and-embedded-images). |
| `download-kernels` | [Download and embed release archives](installation.md#gpu-kernels-for-a-registry-package) for the enabled CUDA and HIP backends. Enables neither backend by itself. |
| `ggml` | GGML block formats, their decoders, the packed matmul and the Q8_0 paged cache. Off by default in Tensor. |
| `fast-cpu-compile` | Reduce compiler work on selected expensive CPU kernel workers; can substantially slow CPU execution. Off by default; see [fast CPU compilation](#fast-cpu-compilation). |
| `cuda` | CUDA storage and native execution. |
| `cublaslt` | Use cuBLASLt for supported CUDA GEMM variants; includes `cuda`. The build needs `cublasLt.h` and libclang, see [Driver](#driver). |
| `hip` | HIP storage and native AMD execution. |
| `hipblaslt` | Use hipBLASLt for supported HIP GEMM variants; includes `hip`. |
| Tensor `dynamic` | Generic erased device/storage/dispatch integration. The application separately links its provider; this feature includes no WGPU implementation. See [Dynamic backends](../backends/dynamic.md). |
| Tensor `wgpu` | Includes `dynamic` and retains the separately registered `clumsy-wgpu-backend` provider. Native Vulkan, or Metal on an Apple platform without MoltenVK, with the shader entries `cargo xtask spirv` builds for every kernel family; see [WGPU](../backends/wgpu.md). |
| `vendor-header` | Replace selected native ABI declarations with bindings generated from installed SDK headers; no downloads. |
| `vendor-library` | Forwarded to the [driver](#driver): managed acquisition of vendor headers and runtimes. |
| `vendor-math` | Route selected device math to CUDA libdevice or HIP OCML; see [vendor math](../backends/vendor-math.md). The host is unchanged. |
| `taylor-green-kernels`, `hamiltonian-kernels` | Narrow kernel selections for the [native scientific examples](../development/scientific-native-gpu.md), for a build with `default-features = false`. |
| `fastrace` | Async-aware host spans and CUDA/HIP event durations; the application enables collection and owns its reporter. |

A [registry package](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-kernels/builtin/README.md#registry-packages)
builds no CUDA PTX, so `built-in` and `bundle` alone supply no CUDA image there.
See [CUDA](../backends/cuda.md) for image sources.

NN forwards its supported Tensor features, including `fastrace`. Do not assume a feature on one
package is automatically a feature of another.

For [profiling](../development/profiling.md), select `fastrace` on the crate
whose operations you want to trace. `clumsy-gpu-driver/profiling` enables
the driver's `fastrace`, not the higher-level spans or a reporter.
Device panic messages are a build option of the device images
(`cargo xtask cuda --panic-messages`, `cargo xtask amdgpu --features panic-messages`;
see [build configuration](../kernels/build-configuration.md#selecting-device-kernels-for-iteration)).
No host facade exposes them, so an ordinary Tensor build cannot spend device
registers on the reporter.

## Host kernel extensions

These features belong to `clumsy-kernels`; they do not add Tensor device variants.

| Feature | Purpose |
| --- | --- |
| `backend` | Local typed/erased backend SDK and deferred provider registration, independent of native drivers and timing. See [Backend SDK](../backends/dynamic.md). |
| `autotune` | Shared typed selection, cache and measurement contracts without CUDA/HIP. Native backend features enable it automatically. See [Shared autotuning](../kernels/autotune.md). |

## Transformer and inference

| Package / feature | Behavior |
| --- | --- |
| Transformer defaults | `built-in,ggml`; no GPU selected and no Hub client by default |
| Transformer `hf-hub` | Optional Hub resolution; `HubRuntime::Owned` owns a download runtime, `CurrentTokio` explicitly uses the caller's driven runtime |
| Transformer `ggml` | GGML codecs and Q8_0 as the SmolLM3/Qwen3.5 inference KV default; without it the default is BF16 |
| Transformer / inference `cuda` / `hip` | Select either or both native backends with built-in math; neither backend requests libdevice or OCML |
| Transformer `download-kernels` | Forward [automatic release downloads](#tensor-and-nn) for enabled native backends |
| Transformer / inference `vendor-math` | Opt into [vendor math](../backends/vendor-math.md) for the selected GPUs, e.g. `--features hip,vendor-math`; independent of GEMM selection. For HIP, build matching images with `xtask amdgpu --vendor-math`. |
| Transformer `fastrace` | Instrumentation; executable enables collection and installs a reporter |
| Transformer / inference `unpacked-weights` | Default to individual weight allocations; explicit packing options can still enable packing |
| Transformer / inference `fast-cpu-compile` | Forward the opt-in [CPU compilation tradeoff](#fast-cpu-compilation) to participating kernel families |
| Transformer `image-io` | PNG, JPEG and WebP decoding into the RGB8 image boundary (`RgbImage::decode`, `RgbImage::open`); raw RGB8 input needs no codec. Required by the `qwen_image_decode`, `qwen_image_pipeline` and `parquet_train` examples |
| Transformer `parquet` | Parquet sources through `clumsy-data-loader`, required by the `auto_ppl`, `dspark_train`, `smollm3_draft_train`, `quantized_models_ppl`, `weight_qat` and `parquet_train` examples |
| Transformer `cublaslt` / `hipblaslt` | Include `cuda` / `hip` and forward Tensor's [vendor GEMM selection](#tensor-and-nn) |
| Inference defaults | `hf-hub,logforth,ggml,audio-io`; local Clumsy execution nested in current-thread Tokio, CPU and the text model's KV default |
| Inference `audio-io` | Default-enabled bounded Whisper/Qwen3-ASR WAV/WebM-Opus transcription and Qwen3-TTS synthesis (F32 WAV, or PCM16 raw/SSE streaming), with separate HTTP APIs; independent of Responses audio input and text KV formats |
| Inference `image-io` | Image attachments for `--images` loads and the image generation/edit APIs; without it image loads are rejected and the image routes return `501 image_generation_unavailable` |
| Inference `openai-client` | Builds the [`openai_client` example](../inference/openai-clients.md) |
| Inference `ggml` | GGML weight codecs and `export --quantize-weight FORMAT` for direct block encoders. KV format remains independent. |
| Inference `fastrace` | Collector/library instrumentation; combine `--trace` for console records, `--trace-summary` for bounded host/GPU totals, and `CLUMSY_TRACE_FILE` for streamed JSON Lines as needed |
| Inference backend / `built-in` | Select native execution and image packaging explicitly |

Resident inference defaults to compact blocks of at most 256 MiB and uses bounded
concurrent loading for eligible CUDA/HIP file archives. These policies also apply
with `--no-default-features`. Set `ModelLoadOptions::weight_block_bytes` to `None`
to disable packing for a load, or use the server's `--weight-block-mib 0`.
Training retains individually mutable weights and ignores the packing option.
Explicit placement profiles retain their own allocation/residency policy.
Both GPU completion modes retain the same loading, transfer and prefetch APIs;
the mode changes waiting behavior, not packing or file-backend selection.

Inference disables transformer defaults but forwards its own `ggml` feature.
Use `--kv-format` to override the model's inference default. See
[KV formats](../tensors/turboquant.md), [serving](../inference/serving.md), and
[environment readers](environment.md). Library model/tensor futures remain local;
enabling a file runtime or trace collector does not add `Send`/`Sync` requirements.

Library `fastrace` features forward instrumentation through Transformer, NN,
Tensor, Kernels, the GPU driver and Runtime without forcing `fastrace/enable` or
a global reporter. Runtime's feature adds logical file-I/O spans; the driver also
forwards it for standalone portable file-loading callers. The executable selects collection; inference enables it through its
own feature, and Tensor examples/tests use a dev dependency. CPU has host
spans; automatic native event durations cover CUDA/HIP compute and copies.
`clumsy_tensor::block_on` wraps a synchronous runtime call with a child/root span
and final ready-only probe/flush when `fastrace` is selected. It leaves reporter
installation and any active GPU drain to the application; without tracing it
delegates to the same runtime.
The trace client, inference, `smollm3_decode` and `pytorch_parity --bench`
use `TraceProbe::from_env` to honor `CLUMSY_TRACE_FILE` when built with
`fastrace`; ordinary library instrumentation does not read it.
The file records delivered spans independently of bounded summary groups.
`clumsy-kernels/fastrace` also provides [Perfetto export and offline conversion](../development/profiling.md#open-a-trace-in-perfetto).
See
[profiling](../development/profiling.md#fastrace-host-spans-and-gpu-durations)
for duration semantics, JSON Lines export, bounded probes and completion handling.

## Fast CPU compilation

`fast-cpu-compile` reduces compiler optimization on selected expensive CPU kernel
workers. It is off by default and can substantially slow CPU execution. The same
kernel algorithms and exports remain available; normal builds and native GPU
targets retain their existing compiler hint policies. Omit the feature when
measuring normal CPU runtime performance.

Select it on the package you build. Tensor, NN, transformer, inference and the
kernel umbrella forward it to participating kernel families and Compute. These
low-level crates also expose the feature for direct use. It works inside and
outside development containers and can be combined with incremental compilation. It does not skip external
dependency compilation or model downloads. See the [build and example commands](devcontainers.md#faster-cpu-compilation)
and the [compiler policy](../design/compilation.md#compiler-hints-follow-the-execution-target).

Cargo combines features requested for the same package in a dependency graph.
Another dependency enabling `fast-cpu-compile` can affect shared Clumsy CPU
kernels even if your own dependency entry does not request it.
`default-features = false` does not cancel features enabled elsewhere. Leave the
feature disabled throughout the graph for normal CPU performance benchmarks.

## Driver

| Feature | Purpose |
| --- | --- |
| No features | Common resource/discovery types, file I/O policy and reports, and host completion wakeups without a native SDK or loader. |
| `cuda`, `hip` | Selected x86-64 native ABI bindings for Linux and Windows, resource owners and registered transfer slots; no SDK headers needed. |
| `cublaslt`, `hipblaslt` | Optional native GEMM bindings and stream-bound handles; include `cuda` / `hip` respectively. `cublaslt` has no checked-in declarations: every build generates them with bindgen/libclang from the `cublasLt.h` of the installed or managed CUDA SDK. |
| `fastrace` | Local, bounded CUDA/HIP event collection and probe/drain APIs; no native backend is required for the empty CPU-side API. |
| `profiling` | Enables the driver's `fastrace` and, on Linux x86-64, opt-in [activity timelines and device counters](../development/profiling.md#record-gpu-activity) from CUPTI (`cuda`) and ROCprofiler-SDK (`hip`). Compatible with portable CUDA. Event timing needs no profiler library or SDK headers. |
| `vendor-library` | Managed acquisition of vendor-owned headers and runtimes through `clumsy-vendor`. The built-in profiles are x86-64 Linux; other targets supply their own manifest. |
| `vendor-header` | Generate bindings from installed SDK headers with bindgen/libclang, replacing the selected CUDA, HIP and hipBLASLt declarations. Does not enable a backend. |

`vendor-header` is build-wide for the driver and is forwarded through Tensor,
kernels, NN and Transformer. See
[native setup](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gpu-driver/README.md#native-setup) for ABI baselines,
fallback limits and installation links.

Applications using the raw driver transfer APIs can depend directly on
`clumsy-gpu-driver`. `clumsy_runtime::run` and `block_on` create the owned local
runtime; `clumsy_tensor::block_on` offers the same entrypoint with optional trace
scoping. Its Linux io_uring path is selected automatically when available; its
regular-file fallback uses bounded workers with `Send` staging storage and local
copies. Default file operations require an active owned runtime. Explicit
`StdFile` provides synchronous I/O without a runtime.

See the [runtime guide](../runtime/index.md) for application entry points and
executor integration, and
[file backend selection](../runtime/file-io.md#backend-selection-and-shared-admission)
for the owned and synchronous file paths.
File operations use the same runtime in both GPU completion modes. CPU execution
ignores the GPU completion environment setting.
See [concurrent loading](../models/concurrent-loading.md) for the model API.

Source of truth: the package `Cargo.toml` files. For operation-specific
limits, see [quantization](../tensors/quantization.md),
[autograd](../tensors/autograd.md), and [backend guides](../backends/cuda.md).
