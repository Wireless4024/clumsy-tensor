# Clumsy's Tensor

Clumsy's Tensor is a Rust tensor and neural-network workspace for CPU, CUDA and
HIP, with an optional WGPU provider for a subset of operations. It provides tensor views, explicit device ownership, named model state,
reference training operations, quantized weights, and bounded inference-weight
residency. Backend and dtype support is operation-specific.

CUDA is the primary optimization target for most kernel algorithms. HIP should
work for supported operations, with less performance tuning. CPU serves as an
unoptimized correctness oracle.

Start with [installation](getting-started/installation.md) and
[your first tensor](getting-started/first-tensor.md). To run a model, see
[loading weights](models/loading.md). For weights larger than your device budget,
see [streaming](models/streaming.md).
For the complete application, start with the [inference user guide](inference/index.md):
launch the server, add a model and use the dashboard for chat, images or speech.
The [model recipes](inference/using-models.md) cover each task;
[reference](inference/reference.md) holds detailed settings and API contracts. The
[project status](https://github.com/Wireless4024/clumsy-tensor/blob/main/STATUS.md)
puts one of four labels on each crate, from eyeballed to smoke test.

| Task | Guide |
| --- | --- |
| Install prerequisites and build from source | [Installation](getting-started/installation.md), [development containers](getting-started/devcontainers.md) |
| Set up native Windows | [Windows installation](getting-started/windows.md) |
| Understand why the components are designed this way | [Component design](design/index.md) |
| Choose a CPU or GPU | [Devices](getting-started/devices.md) |
| Run on Vulkan or Apple Metal through WGPU | [WGPU provider](backends/wgpu.md), [SPIR-V and WGSL artifacts](backends/spirv.md) |
| Try editable Rust examples on the CPU | [Your first tensor in the browser](getting-started/first-tensor.md#try-it-in-your-browser) |
| Run tensors in a browser worker | [Browser CPU](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/README.md#run-on-the-browser-cpu), [browser WebGPU](backends/wgpu.md#browser-webgpu) |
| Configure runtime, builds and diagnostics | [Environment variables](getting-started/environment.md) |
| Load a transformer or Hub model | [Transformer loading](models/transformers.md) |
| Convert and evaluate encoded model weights | [Quantized model checkpoints](models/quantized-models.md) and [scaled FP8](tensors/scaled-fp8.md) |
| Use paged attention, shared prefixes and compressed KV | [Paged attention](tensors/paged-attention.md), [decoder state](models/decoding.md), [TurboQuant](tensors/turboquant.md) |
| Use local chat, images, speech or an API client | [Inference user guide](inference/index.md), [model recipes](inference/using-models.md) |
| Understand views, copies, and mutation | [Tensor ownership](tensors/ownership.md) |
| Write a layer or model | [Modules](models/modules.md) and [named state](models/named-state.md) |
| Train ordinary floating-point parameters | [Datasets and preparation](training/datasets.md), [Autograd](tensors/autograd.md), [AdamW](training/optimizers.md), [LoRA](training/lora.md) |
| Take a fractional derivative or integral of a sampled history | [Fractional calculus](tensors/caputo.md) |
| Place layers across devices | [Placement](models/placement.md) |
| Split one computation over several owners of a tensor | [Values spread over a mesh](tensors/mesh.md) |
| Run one program as several processes | [Gangs](runtime/gangs.md), [training a mesh program](training/mesh-training.md) |
| Load selected experts | [Routed experts](models/routed-experts.md) |
| Reuse file-read and upload buffers | [File I/O](runtime/file-io.md) |
| Extend a kernel | [Kernel architecture](kernels/architecture.md) |
| Compare speed with PyTorch on your GPUs, or take a benchmark to another machine | [Benchmarks with the Phoronix Test Suite](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/phoronix/README.md), [copyable runner](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/phoronix/README.md#copy-a-runner-to-another-machine) |
| Investigate an execution problem | [Troubleshooting](development/troubleshooting.md) |

## Choose only the components you need

`clumsy-tensor` owns tensor storage, views, and operation dispatch. `clumsy-nn`
adds builders, modules, model files, and optimizers. `clumsy-compute` contains the
shared layouts, datatypes, arithmetic, and execution abstractions used by CPU and GPU
kernels. Its CPU adapters let supported GPU algorithms run directly in ordinary
Rust tests; see [shared CPU and GPU compute](design/compute.md).
`clumsy-gpu-driver` owns native CUDA/HIP resources and completion.

CPU use needs no GPU runtime. Native execution needs a compatible driver and the
kernel images for the requested operations. `built-in` controls image packaging;
it is separate from device discovery and custom-kernel execution.

The workspace uses nightly Rust and local path dependencies. All APIs are subject
to change before 1.0.0, including removal without a formal deprecation cycle.
From 1.0.0, public APIs will follow a formal deprecation policy. Anyone may open
an early pull request, especially for focused kernel work. Before starting a
contribution, find or open a tracking issue, coordinate ownership and reference
the issue in your pull request. Questions and ideas are welcome too.
The owner decides review priority and acceptance while the design/taste
review continues, before a formal contribution program is launched.
See the [API and contribution policy](https://github.com/Wireless4024/clumsy-tensor/blob/main/CONTRIBUTING.md)
for quality expectations, participation rules and licensing.
The [Code of Conduct](https://github.com/Wireless4024/clumsy-tensor/blob/main/CODE_OF_CONDUCT.md)
covers how we treat each other and how to raise a concern.

A checkpoint supplies data; the application supplies supported model code and
its configuration. The library does not automatically interpret every model
architecture found in a checkpoint.

## Execution boundaries

Tensor numerical operations and model construction/forward use one async API;
metadata, views and local CPU access remain synchronous. Applications await work
through their own executor, without hidden library `block_on`. Optional
[WeightLoader](models/concurrent-loading.md) reads immutable group members and awaits
uploads through the caller's runtime. The [async design](design/async-execution.md)
explains `to_device`, automatic input transfers and local ownership. The async API
does not promise that CPU computation, allocation or native completion behavior
is nonblocking.
[Resident training](training/resident-models.md) uses canonical state on resolved
owners. Frozen Q8 weights pass activation gradients, and selected FP8 FMA signatures
use F32 cotangents; see [precision contracts](tensors/precision-contracts.md).
Trainable packed values, QAT and streamed mutable training remain separate. Read
each guide's support and ownership requirements before choosing an execution mode.

API source: `clumsy-tensor/src/lib.rs`, `clumsy-nn/src/lib.rs`, and the workspace
Cargo manifests. Generate the detailed Rust API with `cargo doc` for your enabled
features.
