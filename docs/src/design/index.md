# Component design

Clumsy is built around a shared Rust compute layer. The same supported algorithm
can run as an ordinary CPU function and as a GPU kernel, while the layers above
it supply allocation, tensor semantics, model state and application scheduling.

These chapters explain why the boundaries exist. Choose the component you want
to understand; each page links to its implementation and the detailed API guides.

| Read about | Main components | Questions it answers |
| --- | --- | --- |
| [Shared CPU and GPU compute](compute.md) | `clumsy-compute`, intrinsics and kernel families | How do shared algorithms run in CPU tests? Why use unsafe traversal contracts and scalar-backed SIMD? |
| [Memory, RawTensor and Tensor](memory-and-tensors.md) | `Memory`, layouts, scalar operations and managed Tensor storage | What do global-address promises and narrow offsets add? Where do access, traversal and allocation belong? |
| [Datatypes and encoded storage](datatypes.md) | Large numbers, `DType` and the Block API | How did constant generation lead to scientific arithmetic? Why are extensible descriptors and compact storage first-class? |
| [Compilation and kernel dispatch](compilation.md) | Nightly features, kernel exports and launch policies | Why require nightly? How do compiled variants and export-owned geometry keep launch knowledge contained? |
| [A shared native GPU driver](native-driver.md) | CUDA/HIP resources and optional vendor GEMM | Why own the driver surface, separate compilation dependencies and support cuBLASLt/hipBLASLt? |
| [Runtime and owned-buffer I/O](runtime-and-io.md) | `clumsy-runtime`, file backends and owned-buffer I/O | Why target io_uring? Which paths work today, and what remains for DMA-BUF? |
| [Async execution and transfers](async-execution.md) | Tensor transfers, `clumsy-gpu-driver`, `clumsy-runtime` and local tasks | Why are Tensor operations async? How do `to_device`, auto-transfer and bounded I/O cooperate without moving Tensor owners between threads? |
| [Models, weights and session state](models-and-state.md) | `clumsy-nn`, `clumsy-transformer` and `clumsy-inference` | How do groups, packing and conversations fit together? Why keep safetensors as the checkpoint container? |
| [Differentiation and graphs](graphs.md) | Autograd, NN forward capture and native GPU replay | Why are JVP and Taylor first-class? How do derivative graphs differ from model capture and native replay? |
| [Configuration and numerical policy](configuration.md) | Cargo features, `clumsy_config_*` and runtime settings | Which choices can change without editing Rust, and which need a rebuild? |
| [Unfinalized specifications](unfinalized-specs.md) | Contracts that are still open | What is undecided, what does each option cost, and where do I comment? |

A useful source-reading route is to follow one value: its memory access and
scalar operation, the Tensor that owns its storage, the transfer that moves it,
and the model or service that decides when to use it. The boundaries let those
decisions evolve independently.

Consumer-GPU memory use and a working single-machine stack guide current
priorities. Distributed compute is deferred until that foundation is
sufficiently established. The [runtime design](runtime-and-io.md) distinguishes
native DMA-BUF reads from the file routes used by model loaders.

For runnable entry points, start with [your first tensor](../getting-started/first-tensor.md)
or [serving a model](../inference/serving.md). Backend and dtype support remain
operation-specific; the design describes how supported pieces compose, not
complete coverage of every possible workload.
