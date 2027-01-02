# Status

**Alpha.** The owner has eyeballed part of this workspace. Most of the rest
was written unsupervised and is a prototype that happens to work. This page says which is which,
what is not supported and what is planned, so nobody has to find out by
tripping over it.

[Dense GEMM kernels](docs/src/kernels/alu-gemm.md)
are available for F64, F32, TF32, F16, BF16, raw, scaled and weight-only FP8
(including MXFP8) and, on CPU only, DECIMAL128 and DECIMAL512. [BF16 FlashAttention](docs/src/features/clumsy-kernels.md#bf16-flashattention)
supports forward and first-order backward on CPU, CUDA and HIP. The kernels also
cover [KV append, full F32 forward, paged products and encoded attention](docs/src/features/clumsy-kernels.md#kv-cache-and-encoded-attention)
and [Fast BF16 pointwise convolution](docs/src/features/clumsy-kernels.md#pointwise-convolution).
For Tensor support, see [matrix products](docs/src/features/clumsy-tensor.md#matmul-routes)
and [paged attention](docs/src/tensors/paged-attention.md).

## How settled each crate is

| Label | What it means |
| --- | --- |
| Eyeballed | The owner has looked it over. That is a look, not a formal audit, but it is more than the prototype crates got. |
| Tracks upstream | A binding to, or a packaging of, someone else's interface. It moves when LLVM, NVIDIA or AMD move, and there is little of Clumsy's own left to redesign. |
| Prototype | Written unsupervised by Clumsy, the agent, and checked by its tests and by agent review, not by a human reading it. It works for the documented workloads. Expect refactoring, usually because a problem turned out to be better solved one layer down. |
| Smoke test | It answers one question: does this thing still work? It runs the layers below end to end, gives someone learning machine learning something small to run, and is where the API gets polished by being used. |

No label is an API promise.
[Every API may change before 1.0](CONTRIBUTING.md#api-stability), the eyeballed
ones included.

| Crates | Label | Notes |
| --- | --- | --- |
| `clumsy-compute` | Eyeballed | Element types, scalar and packet math, layouts, memory access and the cooperative primitives. The [capability tables](docs/src/features/index.md) list what exists. |
| `clumsy-kernels` and its kernel families | Eyeballed | One algorithm shared by CPU, CUDA, HIP and the SPIR-V shader profile. The provider SDK behind its `backend` feature is the exception, listed below. |
| `clumsy-gpu-intrinsics` | Tracks upstream | LLVM's NVVM and AMDGPU intrinsics, generated from pinned LLVM 23 definitions. |
| `clumsy-vendor` | Tracks upstream | Optional acquisition of NVIDIA and AMD SDK components. |
| `clumsy-gpu-driver`, the bindings | Tracks upstream | The bound CUDA, HIP and hipBLASLt declarations. cuBLASLt bindings are generated at build time from the SDK header. |
| `clumsy-gpu-driver`, everything above the bindings | Prototype | Resource ownership, transfers, completion and profiling. On Linux, HIP buffers can be exported as DMA-BUFs. |
| `clumsy-compute-macros`, `clumsy-simd`, `clumsy-rustflags` | Prototype | Kernel attributes and build-time configuration, SIMD text utilities, and the target facts of a device compilation. |
| `clumsy-tensor` | Prototype | Storage, views, dispatch and autograd. [Values spread over a mesh](docs/src/tensors/mesh.md) can run as tasks of one thread, processes of a gang, or gangs of one job with a replica each. Native jobs have run on one machine. Host bytes cross through shared memory on one address and over TCP otherwise. Cards that lend each other memory can transfer in chunks of 1 MiB or more and with one copy from 4 MiB. [Browser CPU](clumsy-tensor/examples/browser_mesh/README.md) runs a mesh locally or as a fixed pair of replicas over a message channel or a loopback WebSocket relay. |
| `clumsy-nn`, `clumsy-nn-macros` | Prototype | Modules, named state, optimizers and checkpoints. [`FullRank`](docs/src/training/resident-models.md#select-full-rank-weights) selects layers or matrices before loading. A [mesh parameter](docs/src/training/optimizers.md#values-held-in-parts) can have different storage, gradient and compute layouts. AdamW resolves its moment policy on the whole parameter. BNB8 allows unequal storage cuts between global 256-element blocks and a short final block. Changing cuts may materialize a replica. [A single owner](docs/src/training/mesh-training.md#bind-the-weights) can broadcast weights from replica 0. The [ZeRO MLP](docs/src/training/mesh-training.md#shard-weights-across-replicas) shards dense AdamW moments across all gangs. Stage 1 keeps weights and gradients replicated; stage 2 shards gradients too. Both gather updates on commit. Stage 3 also shards weights. A missing shard owner stops training. A mesh program [trains in windows](docs/src/training/mesh-training.md) in a process alone, one gang or several. The driver counts each replica's samples once, uses AdamW and supports at most 53 replicas. A launcher can [set their sample shares](docs/src/training/mesh-training.md#set-replica-shares) by hand. A [lineage](docs/src/training/mesh-training.md#keep-a-lineage-and-go-on-from-a-checkpoint) checkpoints the named ranges once, including the resolved selection, optimizer counters and position. Seats can have different bindings or own no updates. A later epoch can resume from a marked checkpoint under another legal cut. Small [version 3 checkpoints](docs/src/training/mesh-training.md#limits) have been tested on CPU, CUDA and HIP. The large checkpoint timings cover only dense replica-based checkpoints. Nobody removes one. The [release suite](docs/src/development/testing.md#pre-release-checks-and-manual-tagging) builds the crate for `wasm32-unknown-unknown` with `fast-cpu-compile` and no default features. It does not run it in a browser. On wasm32, `Trainer::new`, `inputs` and `At::inputs` support in-memory training. A [standalone check](clumsy-tensor/examples/browser_mesh/README.md) compares F32 ZeRO-1 weights and moment shards with native CPU results. Pipelines, `replica_samples`, logs, replay and checkpoint lineage are native only. The `fastrace` feature does not build there. |
| `clumsy-transformer` | Prototype | Model integration and decoder state. Auto and the server support [budgeted text weights](docs/src/inference/serving.md#budgeted-text-weights) for SmolLM3 and single-device Qwen3.5. [Qwen3.5 text training](docs/src/training/mesh-training.md#qwen35-text-on-slices) splits sequences between replicas and layers' work between slices. ZeRO stages 1–3 can split selected dense matrices across replicas. The decoder uses local activation replay and dense HF sources. One stage supports ties, unequal sample counts and optional Q8_0 storage for frozen row projections. For untied dense weights, [1F1B](docs/src/training/mesh-training.md#qwen35-text-on-stages) combines pipeline stages with equal sample counts per replica and tensor cuts. DualPipeV folds two partitions onto each rank with one replica and one slice. Large-model memory use is not qualified. |
| `clumsy-inference` | Prototype | OpenAI-compatible text serving with [optional HTTP bearer auth](docs/src/inference/serving.md#optional-http-bearer-key), sessions, [chat and image generation on separate GPUs](docs/src/inference/serving.md#fifo-model-residency), transcription, speech, embeddings and the command line. |
| `clumsy-runtime` | Prototype | The local cooperative runtime, owned-buffer I/O, [Linux DMA-BUF reads](docs/src/runtime/file-io.md#linux-dma-buf-reads), [tagged messages](docs/src/runtime/index.md#tagged-host-messages) over libfabric (OFI) or framed TCP, and [CPU domains](docs/src/runtime/index.md#domains-and-pool-selection): on Linux, a Rayon pool pinned to a CPU set, with optional page placement on the domain's memory nodes. The [`gang`](clumsy-runtime/src/gang.rs) module joins the members of a gang of processes: the invitation a program arrives at its launcher with, the meeting point, and sessions over framed TCP whose routes carry their chunks in memory two members share, through the session, or, where the program is [built for it](docs/src/runtime/gangs.md#carry-chunks-over-a-fabric), over tagged messages of libfabric, which has run with the software provider `tcp;ofi_rxm` on one machine only. [`clumsy-gang`](docs/src/runtime/gangs.md) runs a program for the members of a gang, seats every process that takes its invitation, whoever started it, and ends them together. On Linux it can [keep each run to a memory node of its own](docs/src/runtime/gangs.md#keep-each-member-to-a-memory-node), the node's CPUs and its memory, which has run on one machine of two nodes. Built with `fastrace-enable`, the launcher and a program that asks to write [spans of one trace](docs/src/runtime/gangs.md#follow-a-job-across-its-processes), a file to a process: the job, each incarnation of a gang, each member's joining, each agreement and transfer with a peer, each announcement of a pass, each window of a job with what every member reports of it and how it is decided, and each direction and transition of a pass over a mesh, which every member puts under the announcement of the pass or the window it runs under when there is one. A job that [trains](docs/src/training/mesh-training.md) adds each process's part of a checkpoint, its publication and the restore of a gang that is taken back, under the window of each. A gang has run on one machine, with its members in one network namespace, in two, in two containers, or as one step of a Slurm job over two nodes that are containers, and with a cable between two of the machine's ports as the link. Two guests under KVM, with a kernel each, are qualified for a link that goes down and a machine that is gone; separate machines are [not qualified](docs/src/runtime/gangs.md#limits). It ends a gang whose member is killed, stops or moves nothing, and starts it again as a new incarnation as often as the job allows. [`cargo xtask gang-fault`](docs/src/runtime/gangs.md#hurt-a-gang-on-purpose) hurts a gang from outside in each of those places, a cut link and a killed namespace, container or guest among the faults, and checks each ending against the guide. A job can be asked to [hold its members at named points](docs/src/runtime/gangs.md#hold-a-member-at-a-point) of the runtime or of its program, so that a fault from outside lands between two steps, and its launcher can write [a trace](docs/src/runtime/gangs.md#read-the-trace) of what it learns of the job as it learns it. The trace is the launcher's alone. It also starts [several gangs as one job](docs/src/runtime/gangs.md#run-several-gangs-as-one-job), whose members join slot by slot into a cohort around the first gang. One member of that gang decides numbered windows for every slot. With three or more gangs, the slot that reduces the program's bytes can use direct spoke-to-spoke routes on the job's network. Every member says a short note with what it found, and that member's program records the decision before any other hears it. The cohort carries bytes: a mesh program broadcasts named inputs from gang 0 or gathers their shards, and sums input cotangents on all corresponding slots or just the owners of the shards. A gang that starts again alone calls the hub again: a publisher that still gathers seats it with the others, and once the publisher has gathered the gang waits until the hub's program takes it back into the next window. The cohort carries none of its state over: the [driver of a mesh program](docs/src/training/mesh-training.md#take-a-lost-gang-back) takes a gang back on a checkpoint of the lineage when the program says so. A job can keep a [lineage](docs/src/runtime/gangs.md#keep-a-lineage): the launcher records each epoch in a ledger in a directory, and names the complete window the epoch resumes from. The ledger has run on one local filesystem only. The launcher opens no checkpoint: a program resumes from what it wrote and marked itself, as the [driver of a mesh program that trains](docs/src/training/mesh-training.md#keep-a-lineage-and-go-on-from-a-checkpoint) does. A gang can [serve requests](docs/src/runtime/gangs.md#serve-requests): it is idle between them, and the member that accepts one announces each pass it takes. |
| `clumsy-wgpu-backend` and the [backend SDK](docs/src/backends/dynamic.md) | Prototype | Native WGPU uses the provider registry and can [embed SPIR-V, WGSL or both](docs/src/backends/wgpu.md#enable-and-select). [Browser WebGPU](docs/src/backends/wgpu.md#browser-webgpu) has an asynchronous device constructor and uses WGSL only. WGSL covers only translated entries. [Tensor and NN preflight](docs/src/models/resource-preflight.md#allocator-aware-gpu-capacity) accepts provider snapshots or explicit budgets. WGPU leaves free memory unmeasured. |
| `clumsy-data-loader` | Prototype | Dataset readers. |
| `clumsy-gymnasium`, `clumsy-reinforcement-learning` | Smoke test | Environments, policies and trainers small enough to learn from. Reinforcement learning may grow later, toward language models for one. |
| `clumsy-misc` | Smoke test | Non-tensor work on the same device runtime, such as Zstandard compression. |

`xtask` and `tools/` are development tooling and examples. They carry no label.

A prototype is not a polite word for broken. Several of those crates are
usable today, and the book documents the workloads that were checked. The
label says what happens next: when a defect is better fixed at its root in a
lower layer, the layer above gets rewritten around the fix instead of patched
over it.

## Backends

| Backend | State |
| --- | --- |
| CUDA | The main optimization target. |
| HIP | Works for the supported operations, with less performance tuning. |
| CPU | An unoptimized correctness oracle. It runs the same algorithms the devices do. Chrome 145 ran the [WebAssembly example](clumsy-tensor/README.md#run-on-the-browser-cpu) without WebGPU in one worker and with two additional Rayon workers on a cross-origin isolated page. A single worker also passed [first-order checks](docs/src/features/clumsy-tensor.md#browser-operation-coverage) with F32, BF16 and F64 inputs and [tiny F32 SmolLM3](docs/src/backends/wgpu.md#smollm3-in-a-browser-worker) inference and training. |
| WGPU | A prototype provider with its own narrower [shader profile](docs/src/backends/spirv.md#current-profile-and-numerical-policy). [First-order gradients](docs/src/features/clumsy-tensor.md#backends) include unary operations, arithmetic, selection, tensor clamp, FMA and [dropout replay](docs/src/features/clumsy-tensor.md#random-numbers). [F32/F64 sums, means and extrema, F32 cumulative sums, and F32/F64/BF16 softmax, LayerNorm and RMSNorm](docs/src/features/clumsy-tensor.md#reductions-and-normalization) and [dense matrix products](docs/src/features/clumsy-tensor.md#matmul-routes) support backward. F64 arithmetic requires the adapter's Float64 controls. [Sorting, indexing and cross-entropy](docs/src/features/clumsy-tensor.md#sorting-indexing-and-loss) include BF16 sorted value gradients, embedding value gradients and F32/F64 logits gradients. F16, BF16 and FP8 matrix products are first-order only and require F32 accumulation. On Vulkan SPIR-V, [ordinary and transposed convolution](docs/src/features/clumsy-tensor.md#convolution-family) support first-order input and weight gradients. [Pooling](docs/src/tensors/pooling.md#gradients), [resize](docs/src/tensors/resizing.md) and [column transforms](docs/src/tensors/image-columns.md) support F32/F64 input gradients and tangents. [Dense and BNB8 AdamW](docs/src/features/clumsy-tensor.md#optimizers) update parameters and moments in place on Vulkan SPIR-V. On Vulkan SPIR-V the [F32 unit-lower solve](docs/src/features/clumsy-tensor.md#matmul-routes) supports both input gradients and [F32 spectral transforms](docs/src/tensors/spectral.md) run forward only. Cached BF16 rotary supports F32 input gradients. On Vulkan SPIR-V, [GGML](docs/src/features/clumsy-tensor.md#quantized-storage) supports Q8_0 encoding and all thirteen decoders. Under `Fast`, SPIR-V and WGSL support [packed MMVQ and MMQ inference](docs/src/features/clumsy-tensor.md#matmul-routes) for all thirteen formats when both shader stages fit. On Vulkan SPIR-V, BF16 [dense and paged attention](docs/src/features/clumsy-tensor.md#paged-attention) support first-order gradients. SPIR-V and WGSL can append and attend to Q8_0 KV pages with `ggml`. Encoded products and Q8_0 and F32 paged attention are forward only. See [tested workloads](#hardware-it-has-run-on) for the limits of first-order training coverage. |

Support depends on the operation, the element type and the differentiation
mode, so check the operation before assuming a backend has it.

### Hardware it has run on

An image that builds has not thereby run. A target whose row below says
"Compiled; runtime untested" [has only been built](docs/src/kernels/architecture.md#select-kernels-by-instruction-capability),
which is not evidence that it fails.

| Target | Run on | What ran |
| --- | --- | --- |
| CUDA `sm_89` | RTX 4080 on the [development machine](docs/src/machines/development-machine.md); RTX 4070 | The test suites on the RTX 4080; the released images on both |
| CUDA `sm_75`, `sm_86`, `sm_120` | RTX 2080 Ti, RTX 3090, RTX 5060 Ti | The released images: the self-test and text generation with a 9B GGUF model |
| CUDA `sm_80`, `sm_87`, `sm_88`, `sm_90`, `sm_100`, `sm_103`, `sm_110` | Nothing | Compiled; runtime untested |
| CUDA `sm_70` | Nothing | Code generation covers it; the released images do not include it |
| HIP `gfx1201` | RX 9070 XT on the development machine | The test suites and the released images |
| HIP, the other 27 released processors from `gfx1010` to `gfx1310` | Nothing | Compiled; runtime untested |
| WGPU, [browser WGSL](docs/src/backends/wgpu.md#browser-webgpu) | [Chrome 145, RTX 4080](docs/src/backends/wgpu.md#browser-qualification), non-fallback adapter | [Forward and first-order checks](docs/src/features/clumsy-tensor.md#browser-operation-coverage) with transfers off: F32 square, Accurate SiLU, broadcast arithmetic, reductions and matrix products, plus BF16 square with F32 gradients. [Tiny F32 SmolLM3](docs/src/backends/wgpu.md#smollm3-in-a-browser-worker) passed prefill, three cached steps and one SGD step with all 38 gradients and updates checked. Both F32 SiLU variants passed output guards and numerical bounds, including Accurate `−∞ → −0`. F64 square tested refusal and a separate opt-in CPU fallback. |
| WGPU, [native Metal WGSL](docs/src/backends/wgpu.md#check-metal-operation-coverage) | Apple M4, macOS 27.2.1 | [Selected Tensor operations and gradients](docs/src/features/clumsy-tensor.md#native-metal-operation-coverage) with automatic transfers off, including unary operations, reductions, normalization, matrix products and scaled FP8. Not the full shader catalogue or a model run. |
| WGPU, Vulkan SPIR-V | RTX 4080 and Apple M4 (MoltenVK) | [Qwen3.5-0.8B text inference](docs/src/backends/wgpu.md#qwen35-text-inference) with resident BF16 weights and KV, automatic transfers off. Cached replay and greedy token checks pass. Logits and layer states miss strict HF CUDA parity. |
| WGPU, Vulkan SPIR-V | Linux, adapter 0 | [F32 linear regression](docs/src/backends/wgpu.md#first-order-training): two microbatches, first-order gradients and a dense AdamW step with automatic transfers off. |
| WGPU, Vulkan SPIR-V | RTX 4080 and RX 9070 XT | [F32 classifier](docs/src/backends/wgpu.md#first-order-training): two linear layers, SiLU, cross-entropy and a dense AdamW step. Accumulated gradients, parameters and both moments match the CPU within tolerance with automatic transfers off. |
| WGPU, Vulkan SPIR-V | RTX 4080 | [Tiny BF16 SmolLM3](docs/src/backends/wgpu.md#one-bf16-smollm3-step): one supervised step with automatic transfers off. Logits, loss, all 38 parameter gradients, BF16 weights, F32 masters and both dense AdamW moments match the CUDA reference within tolerance. |

The NVIDIA runs used drivers 535, 570, 580, 595 and 620; the
[driver each image needs](docs/src/backends/cuda.md#driver-versions-for-the-released-images)
depends on its target.

## Ground rules

- **Dependency use is lightly exercised.** `clumsy-tensor`, `clumsy-nn`,
  `clumsy-transformer` and the Clumsy crates they depend on are on crates.io.
  A project that depends on `clumsy-tensor` builds and runs on the CPU with a
  nightly toolchain that has the `llvm-tools` component. For CUDA or HIP a
  registry build takes its [kernels from a release download](docs/src/getting-started/installation.md#gpu-kernels-for-a-registry-package).
  The published 0.1.0 crates need a manual download. A local 0.1.0 build with
  `download-kernels` fetched and embedded both archives and ran `hello_tensor`
  on CUDA and HIP. The manual route has run the same example with images
  embedded at build time and loaded at run time on an RTX 4080 and an RX 9070 XT.
  `clumsy-inference`, `clumsy-misc`,
  `clumsy-gymnasium` and `clumsy-reinforcement-learning` are not on the
  registry: build them from a checkout, or take the inference executable from a
  [release](https://github.com/Wireless4024/clumsy-tensor/releases). The
  workspace is developed and tested from a [local checkout](README.md#develop-in-a-local-devcontainer).
  You can also [try small CPU examples in your browser](README.md#try-it-in-your-browser).
- **Nightly Rust, permanently.** The checked-in `nightly-2026-12-16` is the last
  known working toolchain. Each release updates the pin after validating a
  newer nightly. Newer nightlies are intended to work; the date is a
  reproducible baseline. AMDGPU needs LLVM 23, and the current lowering plugin
  supports that LLVM major. See the
  [toolchain policy](docs/src/getting-started/installation.md#rust-toolchain).
- **All APIs may change before 1.0.0**, including breaking changes and removal
  without a formal deprecation cycle. From 1.0.0 a formal
  [deprecation policy](CONTRIBUTING.md#api-stability) will apply.
- **No security promise before 1.0.** [SECURITY.md](SECURITY.md) says how to
  report a problem and what not to expect.
- **Errors are `anyhow`.** `Result` and `Error` compose with `?` and print
  their context chain with `{:?}`. `RUST_LIB_BACKTRACE=1` adds a backtrace, and
  `downcast_ref::<TensorError>()` recovers the typed cause. See
  [errors](docs/src/getting-started/first-tensor.md#errors).
- **Numerical Tensor operations are async, and `Tensor` is thread-local.**
  Keep tensors on their owning thread. An async call does not make a running CPU
  kernel preemptible. See [async execution and transfers](docs/src/design/async-execution.md).

## Not supported

A missing kernel is an error. Nothing moves to the CPU behind your back: the
one CPU fallback, for a dynamic-provider device such as WGPU, is off until you
[turn implicit transfers on](docs/src/features/clumsy-tensor.md#reading-this-page).

- **Decimal Tensor arithmetic on a GPU.** The CUDA and HIP kernel catalogues
  have no decimal entries. Use the CPU; no feature flag is needed. See the
  [decimal Li example](clumsy-tensor/examples/decimal_li.rs).
- **Reduced-precision accumulation on WGPU.** [Dense matrix shaders](docs/src/features/clumsy-kernels.md#additional-nn-matrix-shader-builds)
  accumulate in F32. They decline F16 accumulation and use full F32 inputs even
  when TF32 is permitted. Scaled and weight-only FP8 kernels have no shader entry.
- **FP8 paged attention on CUDA.** [FP8 attention](docs/src/tensors/paged-attention.md#scaled-fp8-attention)
  requires an image built for SM89 or later. With an older target,
  `Fp8PagedKv`, `sdpa_fp8` and `--kv-format fp8` fail at the first attention.
  Use the BF16 or Q8_0 cache format instead.
- **FP8 `AbsMax` on small workgroups.** The [grid encoders](docs/src/features/clumsy-kernels.md#data-shader-entries)
  and F32 maximum reduction have WGSL translations, but `Fp8Scale::AbsMax`
  on nonempty input needs 512 invocations per workgroup. With a known
  scale, use [`Fp8Scale::Value`](docs/src/features/clumsy-tensor.md#quantized-storage).
- **Automatic Tensor access to every compiled shader.** Building a
  [pointwise](docs/src/features/clumsy-kernels.md#additional-pointwise-shader-builds)
  or [shared-execution shader](docs/src/features/clumsy-kernels.md#shared-execution-shader-builds)
  does not enable a WGPU operation. Tensor dispatch and device support are separate
  requirements. In particular, Int64 support does not imply Float64 support.
- **Arbitrary Rust value graphs in shaders.** Escaping local pointers, selections
  between local pointers and unresolved helper calls remain outside the
  [shader storage and arithmetic profile](docs/src/features/clumsy-kernels.md#shader-storage).
- **A compiler or fusion layer.** Operations run as written.
- **Complex matrix products and autodiff.** [Complex tensors](docs/src/features/clumsy-tensor.md#element-types)
  support zero-copy component views, elementwise arithmetic and sums on CPU.
  C64 and C128 also compute on CUDA and HIP; CDECIMAL128 and CDECIMAL512
  compute only on CPU. None has matrix products, gradients or optimizer support.
- **`vmap` over an arbitrary closure.** [`vmap`](docs/src/development/vmap.md)
  lifts a batch axis through an explicit callback and the supported
  operations. Nested `vmap` and an inner `vmap(grad(...))` for per-example
  shared-parameter gradients are not supplied.
- **Every derivative for every operation.** Some operations have no derivative rule, some only first-order rules and some no Taylor rules; support also depends on the element type.
  The [Tensor capability page](docs/src/features/clumsy-tensor.md#differentiation)
  includes first-order F16 and raw FP8 unary gradients, plus F16 convolution
  and F16/BF16 max pooling on CPU, CUDA, HIP and Vulkan SPIR-V. See also [backward coverage](docs/src/tensors/backward-coverage.md),
  [derivative support](docs/src/tensors/derivative-transforms.md) and
  [precision contracts](docs/src/tensors/precision-contracts.md).
- **Every model feature on every architecture.** The
  [inference limitations](docs/src/inference/limitations.md) page keeps the
  table by model.
- **End-to-end multi-node execution.** Two processes on one host have exchanged
  data over OFI using host staging for CUDA and HIP. Two members of a gang that share one card hand tensors over [from card to card](docs/src/runtime/gangs.md#how-a-payload-crosses) in chunks of 1 MiB or more and with one copy from 4 MiB, on CUDA and on HIP, and so do two CUDA cards whose driver lets one reach the other; two HIP cards do not. Separately, `io_uring`
  can read from a supported local block device into a HIP DMA-BUF without a
  host staging buffer. The runtime can request [GPU memory registration with
  libfabric](docs/src/runtime/index.md#tagged-device-messages), but neither
  native registration nor hardware RDMA has been verified. A
  [declared local operation](docs/src/tensors/mesh.md#declaring-a-local-operation)
  can keep or sum independent units on several axes. A small BF16
  [Qwen3.5 training window](docs/src/training/mesh-training.md#qwen35-text-on-slices)
  checks both directions on CPU and on CUDA + HIP. Multi-axis routes for
  these operations have been checked on CPU only. A region over
  [values spread over a mesh](docs/src/tensors/mesh.md) runs its owners as
  tasks of one thread, as the processes of a gang, or as the gangs of one job that run a replica each, as host bytes over [the routes](docs/src/runtime/gangs.md#how-a-payload-crosses) of [one machine](docs/src/runtime/gangs.md#limits), where a gang's members may be in network namespaces of their own, or from card to card, in chunks of 1 MiB or more and with one copy from 4 MiB, between two members whose cards lend each other memory. Replicas in gangs have run on the CPU, and where they train also on a CUDA card and a HIP card, in F32 and F64. An optimizer over [values held in parts](docs/src/training/optimizers.md#values-held-in-parts) has run as tasks of one thread on the CPU, and as a job of gangs on the CPU, on CUDA and on HIP: AdamW with dense moments. On CPU, CUDA and HIP separately, a BF16 matrix without a master copy has trained with BNB8 moments across two local slices and resumed under a different cut. The small Qwen3.5 window also trains gated-delta weights with BNB8 moments on two CPU slices and on a CUDA + HIP pair. Each gate vector has one updater even when both slices use it. SGD, Muon and gradient clipping remain unavailable for a cut value. Other card tests cover a gated feed-forward block in F32 with CUDA at slot 0 and HIP at slot 1, whose values cross through the slots of host memory its routes keep, and a value of several chunks handed between those two cards. The same block is tested with both members on one CUDA card and on one HIP card: its values are short and cross through host slots, and a value of several chunks crosses in memory of that card. So is one job of three gangs that trains that block with AdamW in F32 and F64, with [a device for each gang](docs/src/training/mesh-training.md#replicas-on-other-devices).
- **Everything else that no table lists.** The
  [capability tables](docs/src/features/index.md) cover `clumsy-compute`, the GPU
  intrinsics, the GPU driver, Tensor, the `clumsy-kernels` packed GEMM routes and selected shader entries, and two kernel families. Anything missing from them is undocumented, which is
  not the same as unsupported.

## Planned

Intent, not a schedule. See the
[Roadmap milestone](https://github.com/Wireless4024/clumsy-tensor/milestone/5)
for the live list. Examples include:

- General training replay. The [isolated F32 prototype](clumsy-nn/tests/native_training_replay.rs)
  reuses blocks across live Rust branches on [one CUDA device](https://github.com/Wireless4024/clumsy-tensor/issues/78)
  or with a [CUDA trunk and HIP head](https://github.com/Wireless4024/clumsy-tensor/issues/253).
  Transfers in both directions and AdamW run eagerly. This is not a public training API.
- Splitting the transformer kernels, `clumsy-transformer` and
  `clumsy-inference` into their own repository after 1.0, so they can evolve
  independently ([#22](https://github.com/Wireless4024/clumsy-tensor/issues/22)).
- TMEM, WGMMA, NVFP4 and their relatives for Hopper and Blackwell
  ([#20](https://github.com/Wireless4024/clumsy-tensor/issues/20)).
- Faster dense GEMM measured against cuBLASLt and hipBLASLt
  ([#18](https://github.com/Wireless4024/clumsy-tensor/issues/18)).
- Wider dynamic backend support and WGPU shader coverage
  ([#13](https://github.com/Wireless4024/clumsy-tensor/issues/13)).
- Faster TurboQuant decode ([#10](https://github.com/Wireless4024/clumsy-tensor/issues/10)).

See the [other milestones](https://github.com/Wireless4024/clumsy-tensor/milestones)
for more work. The following are directions, not assignments.
[Find or open an issue](CONTRIBUTING.md#tracking-a-task) before taking on a task:

- Make Clumsy easy to add to another project without cloning this repository.
- Refactor the prototype crates as the layers under them settle.
- Capability tables for the remaining kernel families.
- A formal deprecation policy, starting with 1.0.0.
- Data parallelism and tensor parallelism across several cards, beyond today's
  [layer placement](docs/src/models/placement.md). The
  [layouts, transitions and adjoints](docs/src/features/clumsy-tensor.md#distributed-values)
  of such a split exist, and one region has run with its owners on two cards, as [the processes of a gang](docs/src/runtime/gangs.md#limits).
- Sharding of parameters, gradients, optimizer state and experts.
- Optimize those layouts once they exist.

For multi-node execution, the next step is to [connect workers over OFI and
verify transfers between hosts](https://github.com/Wireless4024/clumsy-tensor/issues/27).
[Verifying DMA-BUF registration with libfabric](https://github.com/Wireless4024/clumsy-tensor/issues/30)
is separate work. Staged transfers do not require it.

The integrations left for later on the serving side are listed with the
[inference limitations](docs/src/inference/limitations.md).
