# Summary

[Clumsy's Tensor](index.md)

# Getting started

- [Installation](getting-started/installation.md)
- [Development containers](getting-started/devcontainers.md)
- [Windows installation](getting-started/windows.md)
- [Cross-compiling](getting-started/cross-compiling.md)
- [Your first tensor](getting-started/first-tensor.md)
- [Run the scientific examples](getting-started/scientific-examples.md)
- [Devices](getting-started/devices.md)
- [Cargo features](getting-started/features.md)
- [Environment variables](getting-started/environment.md)

# Learn by building

- [Learning experiments](learn/index.md)
- [Train a small neural network](learn/supervised-learning/mlp.md)
- [CartPole with four weights](learn/reinforcement-learning/cartpole.md)
- [Progress to PPO](learn/reinforcement-learning/ppo-design.md)
- [Train on your own environment](learn/reinforcement-learning/custom-environment.md)
- [Pendulum swing-up](learn/reinforcement-learning/pendulum.md)

# Design

- [Component design](design/index.md)
- [Shared CPU and GPU compute](design/compute.md)
- [Memory, RawTensor and Tensor](design/memory-and-tensors.md)
- [Datatypes and encoded storage](design/datatypes.md)
- [Compilation and kernel dispatch](design/compilation.md)
- [A shared native GPU driver](design/native-driver.md)
- [Runtime and owned-buffer I/O](design/runtime-and-io.md)
- [Async execution and transfers](design/async-execution.md)
- [Models, weights and session state](design/models-and-state.md)
- [Differentiation, graphs and capture](design/graphs.md)
- [Configuration and numerical policy](design/configuration.md)
- [Unfinalized specifications](design/unfinalized-specs.md)

# Tensors

- [Ownership, views, and mutation](tensors/ownership.md)
- [Slicing and joining tensors](tensors/composition.md)
- [Tensor operations](tensors/operations.md)
- [Indexing tensors](tensors/indexing.md)
- [Sorting tensor rows](tensors/sorting.md)
- [Convolution](tensors/convolution.md)
- [Spectral transforms](tensors/spectral.md)
- [Fractional calculus on sampled histories](tensors/caputo.md)
- [Image patches and overlap sums](tensors/image-columns.md)
- [Pooling images](tensors/pooling.md)
- [Resizing images](tensors/resizing.md)
- [Datatypes and precision](tensors/datatypes.md)
- [Quantized weights](tensors/quantization.md)
- [Scaled FP8 storage](tensors/scaled-fp8.md)
- [Paged attention](tensors/paged-attention.md)
- [TurboQuant and KV cache formats](tensors/turboquant.md)
- [Training with autograd](tensors/autograd.md)
- [Choosing derivative transforms](tensors/derivative-transforms.md)
- [Taylor coefficients along polynomial paths](tensors/taylor.md)
- [Gamma and zeta](tensors/special-functions.md)
- [Mixed precision and frozen weights](tensors/precision-contracts.md)
- [Custom operations](tensors/custom-operations.md)
- [An MLP with a custom backward](tensors/custom-mlp.md)
- [Activation checkpointing](tensors/checkpointing.md)
- [Measuring transform cost](tensors/transform-cost.md)
- [Backward coverage](tensors/backward-coverage.md)
- [Reusing tensor allocations](tensors/pools.md)
- [Values spread over a mesh](tensors/mesh.md)

# Models and weights

- [Transformer loading and generation](models/transformers.md)
- [Whisper speech transcription](models/whisper.md)
- [Qwen3-ASR speech transcription](models/qwen3-asr.md)
- [Qwen3 text embeddings](models/embeddings.md)
- [Qwen3-TTS speech synthesis](models/qwen3-tts.md)
- [Qwen-Image conditioning](models/conditioning.md)
- [Qwen-Image velocity component](models/image-velocity.md)
- [Qwen-Image denoising](models/image-denoising.md)
- [Qwen-Image RGBA encoding and decoding](models/image-decoding.md)
- [Qwen-Image serial pipeline](models/image-pipeline.md)
- [Quantized model checkpoints](models/quantized-models.md)
- [Decoder state, lanes and prefix reuse](models/decoding.md)
- [Writing modules](models/modules.md)
- [Named state and builders](models/named-state.md)
- [Random values and initialization](models/initialization.md)
- [Loading models and checkpoints](models/loading.md)
- [Placing layers on devices](models/placement.md)
- [Streaming and memory budgets](models/streaming.md)
- [Persistent allocation preflight](models/resource-preflight.md)
- [Loading grouped weights concurrently](models/concurrent-loading.md)
- [Running routed experts](models/routed-experts.md)
- [Saving, restoring, and bounded export](models/saving.md)
- [Forward graph capture](models/capture.md)

# Inference service

- [Start here](inference/index.md)
- [Use models](inference/using-models.md)
- [Run with Docker](inference/docker.md)
- [Reference](inference/reference.md)
  - [Model library](inference/model-library.md)
  - [Server and configuration](inference/serving.md)
  - [Sessions and stdin control](inference/sessions.md)
  - [OpenAI clients](inference/openai-clients.md)
  - [Responses API](inference/responses.md)
  - [Open WebUI](inference/openwebui.md)
  - [Image chat](inference/images.md)
  - [Image generation](inference/image-generation.md)
  - [Audio transcription](inference/audio-transcription.md)
  - [Speech output](inference/audio-speech.md)
  - [Embeddings](inference/embeddings.md)
  - [Current limitations](inference/limitations.md)
  - [Execution and diagnostics](inference/execution.md)

# Training

- [Async datasets and training preparation](training/datasets.md)
- [Training resident models across devices](training/resident-models.md)
- [Normalization, class loss, and dropout](training/normalization-and-loss.md)
- [Optimizers and parameter selection](training/optimizers.md)
- [Training a mesh program in windows](training/mesh-training.md)
- [LoRA training and dense export](training/lora.md)

# Execution and I/O

- [Running Clumsy inside your application](runtime/index.md)
- [Native resources and ownership](runtime/resources.md)
- [Moving tensors between devices](runtime/transfers.md)
- [Waiting for GPU work](runtime/completion.md)
- [Reusable file I/O and uploads](runtime/file-io.md)
- [File I/O policy](runtime/providers.md)
- [Running one program as several processes](runtime/gangs.md)

# GPU backends

- [CUDA](backends/cuda.md)
- [HIP](backends/hip.md)
- [WGPU provider](backends/wgpu.md)
- [SPIR-V and WGSL artifacts](backends/spirv.md)
- [Backend SDK and provider registration](backends/dynamic.md)
- [Opt-in GPU vendor math](backends/vendor-math.md)

# Kernel reference

- [Kernel architecture](kernels/architecture.md)
- [Memory handles and layouts](kernels/memory.md)
- [Raw tensors](kernels/raw-tensors.md)
- [Scalar operations and traversal](kernels/scalar-operations.md)
- [Scalar conversions](kernels/conversions.md)
- [Build-time configuration](kernels/build-configuration.md)
- [Arithmetic policy](kernels/arithmetic-policy.md)
- [Narrow arithmetic](kernels/narrow-arithmetic.md)
- [Division and reciprocal](kernels/division.md)
- [Square, cube, and powers](kernels/powers.md)
- [Math functions](kernels/math-functions.md)
- [Unary operations and derivatives](kernels/unary-backward.md)
- [Packed scalar values](kernels/packed-values.md)
- [SIMD packets](kernels/simd.md)
- [Storage blocks and codecs](kernels/encoding.md)
- [Kernel arguments and launch policies](kernels/launch.md)
- [Subgroup collectives and cooperative copies](kernels/subgroup.md)
- [Dense GEMM architecture](kernels/alu-gemm.md)
- [Shared autotuning](kernels/autotune.md)
- [Packed GGML selection](kernels/packed-ggml.md)
- [RDNA4 FP32 ALU/VOPD throughput](kernels/rdna4-fp32-vopd.md)
- [GPU intrinsics](kernels/intrinsics.md)
- [Fixed-layout owner caches](kernels/owner-caches.md)

# Capabilities

- [Capability tables](features/index.md)
- [Clumsy's Compute](features/clumsy-compute.md)
- [Clumsy's Kernels](features/clumsy-kernels.md)
- [Clumsy's GPU Intrinsics](features/clumsy-gpu-intrinsics.md)
- [Clumsy's GPU Driver](features/clumsy-gpu-driver.md)
- [Clumsy's Tensor](features/clumsy-tensor.md)

# Development

- [Working with AI assistants](development/ai-skills.md)
- [Profiling](development/profiling.md)
- [Diagnosing packed quantized matmul](development/quantized-matmul-tuning.md)
- [CUDA kernel optimization](development/cuda-optimization.md)
- [Debugging CUDA kernels](development/cuda-debugging.md)
- [AMDGPU kernel optimization](development/amdgpu-optimization.md)
- [Debugging HIP kernels](development/hip-debugging.md)
- [Troubleshooting](development/troubleshooting.md)
- [Running tests](development/testing.md)
- [Development machine and CUDA/HIP benchmarks](machines/development-machine.md)
- [SPIR-V development: speed and status](machines/spirv-dev.md)
- [Example and test environment controls](development/environment-tests.md)
- [BigDecimal scientific execution](development/bigdecimal-scientific.md)
- [Adding a BigDecimal width](development/adding-bigdecimal-widths.md)
- [Completing higher-order differentiation](development/higher-order-differentiation.md)
- [Batch-axis lifting with vmap](development/vmap.md)
- [Scientific execution on CUDA and HIP](development/scientific-native-gpu.md)
- [Higher-order applications](development/higher-order-applications.md)
- [Building and editing the guide](development/documentation.md)
- [Building inference archives](development/distribution.md)
- [Source provenance and remaining questions](development/provenance.md)

# Blog

- [Episode 1: the kernel is just Rust](blog/ep01-the-kernel-is-just-rust.md)
- [Episode 2: the thread is the lock](blog/ep02-the-thread-is-the-lock.md)
