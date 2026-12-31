# ![Clumsy's Tensor](docs/assets/clumsys-tensor-banner.svg)

**[Documentation](https://wireless4024.github.io/clumsy-tensor/)** ·
[Getting started](https://wireless4024.github.io/clumsy-tensor/getting-started/installation.html) ·
[Inference](https://wireless4024.github.io/clumsy-tensor/inference/index.html) ·
[Releases](https://github.com/Wireless4024/clumsy-tensor/releases) ·
[Discord](https://discord.gg/pZw7XxVDar)

**Write the math once. Make every machine count.**

Clumsy Tensor is a hackable, vendor-neutral Rust tensor library for model
inference, training, and general-purpose numerical computing on heterogeneous
hardware.

You can [run a local model](#run-a-local-model) without writing Rust. In Rust,
use the same `Tensor` API to [train a linear layer](clumsy-nn/examples/train_linear.rs),
[simulate orbits and quantum transitions](#one-integrator-two-physical-systems)
or [infer how a tracer spreads from eight sensor readings](#infer-a-fractional-order-from-sparse-measurements).

## Yours all the way down.

It does not do everything, and it does not have to. When it falls short, you
change it: the kernel, the numerical policy, the derivative rule, the model, all
in one nightly-Rust repository you can read end to end. Clumsy wrote it. The
tests check it. From here on, it's yours.

The goal is the common 80% out of the box and the remaining 20% yours to build.

If filling a gap is harder than it should be,
[open a discussion](https://github.com/Wireless4024/clumsy-tensor/discussions).
Let's figure it out together.

## ALPHA — check [Status](#status) for what works today

The 80/20 vision is a goal. Clumsy is still alpha, and much of it is a working
prototype; [Status](#status) says which parts the owner has eyeballed and which
were written unsupervised and are expected to be refactored. APIs may change
before 1.0.
Help us learn, build, and make that promise real.

## TL;DR

- **Use it at the layer you need.** Work with tensors, train a model, serve a
  supported transformer, or change the kernel and its derivative rule.
- **Mix devices in one process.** CPU, CUDA and HIP share one kernel source
  and can run together on one driving thread. One model can keep its
  [parameters on different devices](docs/src/runtime/transfers.md#complete-mixed-owner-training-example)
  or [spread its weights across their memory budgets](docs/src/models/placement.md).
- **Reach Vulkan, Metal and the browser.** A prototype
  [WGPU provider](docs/src/backends/wgpu.md) runs a subset of operations from
  the same kernels on Vulkan, Apple Metal and
  [browser WebGPU](docs/src/backends/wgpu.md#browser-webgpu). The CPU path runs
  in a browser too, as [WebAssembly](clumsy-tensor/README.md#run-on-the-browser-cpu).
- **Explore the math.** Forward, reverse and Taylor-mode autodiff,
  [fractional calculus](docs/src/tensors/caputo.md), quantized weights and
  extended-precision arithmetic share the same tensor stack.
- **Start small, on CPU.** The [first example](#run-a-small-cpu-example) needs no
  model download and no GPU. Build in a
  [local devcontainer](#develop-in-a-local-devcontainer); a small
  [Codespace](#try-in-github-codespaces) suits reading code, editing and
  lightweight checks.
- **Expect an alpha, nightly-Rust workspace.** APIs may change before 1.0, and
  [dependency use is lightly exercised](STATUS.md#ground-rules). CUDA is the main
  optimization target; HIP has less tuning, and CPU is an unoptimized correctness
  oracle.

Operation support depends on the backend, dtype and differentiation mode. Start
with a documented workload and check [what is not supported](STATUS.md#not-supported).

## What do you want to do?

| Goal | Read the guide | Open an example or entry point |
| --- | --- | --- |
| Create tensors, views and async operations | [Your first tensor](docs/src/getting-started/first-tensor.md), [ownership and views](docs/src/tensors/ownership.md) | [Run `hello_tensor`](#run-a-small-cpu-example), [indexing](clumsy-tensor/examples/indexing.rs) |
| Train a model with gradients and optimizers | [Autograd](docs/src/tensors/autograd.md), [optimizers](docs/src/training/optimizers.md), [BF16 projection autocast](docs/src/tensors/precision-contracts.md#opt-in-bf16-projection-autocast) | [Train a linear layer](clumsy-nn/examples/train_linear.rs) |
| Train a control policy with typed actions | [Learn by building](docs/src/learn/index.md), [CartPole](docs/src/learn/reinforcement-learning/cartpole.md) | [Reinforcement-learning examples](clumsy-reinforcement-learning/README.md) |
| Load text/chat data and pipeline a tiny Transformer training run | [Async datasets and preparation](docs/src/training/datasets.md) | [Tiny WikiText training](clumsy-transformer/examples/wikitext_train.rs) |
| Compose higher derivatives or fit a scientific model | [Derivative transforms](docs/src/tensors/derivative-transforms.md), [Taylor mode](docs/src/tensors/taylor.md) | [Parameter sensitivities](clumsy-tensor/examples/parameter_sensitivity.rs), [beam PINN](clumsy-tensor/examples/taylor_pinn.rs) |
| Simulate gravity and quantum dynamics | [Initial conditions and checks](docs/src/getting-started/scientific-examples.md#gravity-and-a-two-state-quantum-system), [complex numbers](docs/src/tensors/datatypes.md#complex-numbers) | [One Verlet step for both](clumsy-tensor/examples/physics_verlet.rs) |
| Infer two-qubit memory and optimize an entangling gate | [Bell preparation](docs/src/getting-started/scientific-examples.md#prepare-a-bell-pair), [noisy calibration](docs/src/getting-started/scientific-examples.md#recover-the-order-and-pulse-gains), [bounded pulses and gate fidelity](docs/src/getting-started/scientific-examples.md#optimize-an-entangling-gate) | [15 Pauli components vs. a complex density matrix](clumsy-tensor/examples/two_qubit.rs) |
| Take a fractional derivative or integral of a sampled history | [Fractional calculus](docs/src/tensors/caputo.md) | [Five physical cases](clumsy-tensor/examples/caputo_l1.rs), [integrals and higher orders](clumsy-tensor/examples/fractional_calculus.rs), [inverse fPINN](clumsy-tensor/examples/inverse_fpinn.rs) |
| Explore high-precision arithmetic | [Precision contracts](docs/src/tensors/precision-contracts.md), [Taylor/Li calculation](docs/src/tensors/taylor.md#decimal-li-example) | [Decimal Li coefficients](clumsy-tensor/examples/decimal_li.rs) |
| Load weights and generate with a supported transformer | [Transformer loading and generation](docs/src/models/transformers.md) | [Tiny CPU model, no download](clumsy-transformer/examples/smollm3_decode.rs) |
| Pack weights and typed metadata into relocatable file regions | [Aligned archive blocks](docs/src/models/loading.md#aligned-archive-blocks) | [SourceArchive block reader and writer](clumsy-nn/src/model/archive/block.rs) |
| Use local chat, images or speech | [Inference user guide](docs/src/inference/index.md), [model recipes](docs/src/inference/using-models.md) | [Inference overview](clumsy-inference/README.md) |
| Use compressed weights or FP8 | [Quantized checkpoints](docs/src/models/quantized-models.md), [scaled FP8](docs/src/tensors/scaled-fp8.md) | [Quantized-model evaluation](clumsy-transformer/examples/quantized_models_ppl.rs) |
| Explore paged attention and compressed KV caches | [Paged attention](docs/src/tensors/paged-attention.md), [TurboQuant](docs/src/tensors/turboquant.md) | [Paged-KV example](clumsy-tensor/examples/paged_kv.rs) |
| Place or stream weights across memory budgets | [Placement](docs/src/models/placement.md), [streaming](docs/src/models/streaming.md) | [Placed MLP](clumsy-nn/examples/placed_mlp.rs), [concurrent loading](clumsy-nn/examples/concurrent_loading.rs) |
| Split one computation over several owners of a tensor | [Values spread over a mesh](docs/src/tensors/mesh.md) | [Two-slice feed-forward block](clumsy-tensor/examples/mesh_mlp.rs) |
| Run one program as several processes | [Gangs](docs/src/runtime/gangs.md), [training a mesh program](docs/src/training/mesh-training.md) | [`clumsy-gang` launcher](clumsy-runtime/src/bin/clumsy-gang.rs) |
| Run on Vulkan or Apple Metal through WGPU | [WGPU provider](docs/src/backends/wgpu.md), [SPIR-V and WGSL artifacts](docs/src/backends/spirv.md) | [Device example](clumsy-tensor/examples/device.rs), [external consumer](tools/wgpu-backend-example/README.md) |
| Run tensors in a browser worker | [Browser CPU](clumsy-tensor/README.md#run-on-the-browser-cpu), [browser WebGPU](docs/src/backends/wgpu.md#browser-webgpu) | [WebAssembly CPU example](clumsy-tensor/examples/browser_cpu.rs), [WebGPU operations and gradients](clumsy-tensor/examples/browser_webgpu.rs) |
| Write a kernel or add a derivative rule | [Kernel architecture](docs/src/kernels/architecture.md), [custom operations](docs/src/tensors/custom-operations.md) | [Downstream kernel and VJP example](tools/downstream-kernel-example/README.md) |
| Integrate async execution and owned-buffer I/O | [Runtime](clumsy-runtime/README.md), [file I/O](docs/src/runtime/file-io.md) | [File provider](clumsy-nn/examples/file_provider.rs) |
| Compare speed with PyTorch on your GPUs, or take a benchmark to another machine | [Benchmarks with the Phoronix Test Suite](tools/phoronix/README.md) | [`benchmark.py`](tools/phoronix/benchmark.py), [copyable `clumsy-bench` runner](clumsy-tensor/examples/clumsy-bench.rs) |

For the rest of the workspace, use the [guide's task index](docs/src/index.md),
[workspace map](#workspace-layers), or [environment-variable reference](docs/src/getting-started/environment.md).

## First run

### Run a small CPU example

After [Rust setup](docs/src/getting-started/installation.md), run this from
the repository root. No model download or GPU SDK is needed:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example hello_tensor
```

The [example](clumsy-tensor/examples/hello_tensor.rs) checks that a transpose
shares storage and verifies a matrix product and a sum. Look for this last line:

```text
HELLO_TENSOR_PASS shape=[2, 3] total=36 product=[3.0, 3.0, 12.0, 12.0]
```

Next, [write your own tensor operations](docs/src/getting-started/first-tensor.md).
For [paged attention](docs/src/tensors/paged-attention.md), replace
`--example hello_tensor` with `--example paged_kv`. It checks prefill, cached
decode and page reuse without a model. The [tiny transformer fixture](docs/src/models/transformers.md#run-a-local-numerical-model)
uses Python to generate a local checkpoint.

### Boot up with your favourite agent

Open the checkout with your favourite coding agent and tell it what you'd like
to try. Our bundled [project skills](docs/src/development/ai-skills.md) help your
agent get oriented, find examples and choose the right checks. Start with
[`learn-clumsy`](.agents/skills/learn-clumsy/SKILL.md), or paste this prompt if
the skills aren't discovered automatically:

```text
Read AGENTS.md and .agents/skills/learn-clumsy/SKILL.md.
I'm new here. Give me a short map of the project, pick a small CPU example
that needs no model download, and show me how to run it.
```

If you don't have an agent set up yet, open a file on GitHub and click the
**Copilot icon** to ask a question or get a code explanation, when Copilot is
available for your account. [GitHub's codebase guide](https://docs.github.com/en/copilot/tutorials/explore-a-codebase)
walks through it. Use a local devcontainer below for your first build and
regular example runs.

### Develop in a local devcontainer

For regular development, compiling workspace crates and running the worked
examples, use the [checked-in devcontainer](.devcontainer/README.md) on a local
machine with enough CPU and memory for your workload. The container uses your
host's available resources, with GPU access configurable when supported. Clone
the repository:

```sh
git clone https://github.com/Wireless4024/clumsy-tensor.git
cd clumsy-tensor
```

Open the checkout in RustRover or a Dev Containers-compatible editor and start
the development container. The default prepares Ubuntu 24.04, the pinned Rust
toolchain and LLVM 23 for source generation and editor support. It runs on CPU;
CUDA/ROCm development images and GPU access are opt-in. See
[container setup](docs/src/getting-started/devcontainers.md) for editor and plain
Docker workflows, or [installation](docs/src/getting-started/installation.md) to
install the tools directly on your host.

### Try in GitHub Codespaces

Small GitHub Codespaces are convenient for browsing the source, editing an
example and running lightweight checks. Cold release builds can take tens of
minutes on a small machine, and model inference can also be slow. Prefer a local
devcontainer for regular builds and execution. See the [Codespaces resource limits](docs/src/getting-started/devcontainers.md#small-codespaces)
before starting a larger workload.

Open [the repository](https://github.com/Wireless4024/clumsy-tensor), select the
branch you want to explore, then choose **Code → Codespaces → Create codespace**.
[GitHub's creation guide](https://docs.github.com/en/codespaces/developing-in-a-codespace/creating-a-codespace-for-a-repository)
covers the available options. Use the CPU default; the small `hello_tensor` example
above also works in Codespaces, but Cargo must build its dependencies before the first run.

Release builds in the container enable incremental compilation for later edits.
See [build-cache guidance](docs/src/getting-started/devcontainers.md#release-builds-while-editing)
for the disk-space tradeoff and how to turn it off, or
[prebuild setup](docs/src/getting-started/devcontainers.md#codespaces-prebuilds)
to prepare the environment before opening it.

For edit/build cycles, opt into [faster CPU compilation](docs/src/getting-started/devcontainers.md#faster-cpu-compilation)
with `--features fast-cpu-compile`. It reduces compiler work on selected CPU
kernel workers and can substantially slow CPU execution; leave it off for
normal runtime benchmarks.

The inference dashboard is not yet qualified for Codespaces' HTTPS forwarding;
see the [dashboard access limitation](docs/src/getting-started/devcontainers.md#codespaces-dashboard-access).

## Worked examples

Run these from the repository root. Each `cargo run` builds the selected executable;
[native setup](docs/src/getting-started/scientific-examples.md#native-build-prerequisites)
covers the extra CUDA/HIP requirements.

### Run a local model

The [Clumsy Inference 0.1.0 Docker image](docs/src/inference/docker.md) for
Linux x86-64-v3 includes both CUDA and HIP kernels. The compressed download is
**about 190 MB**. Model weights are separate.

The [inference user guide](docs/src/inference/index.md) takes you from an installed
executable or Docker image to the dashboard, model downloads and your first chat.
It also has short [image, speech and transcription recipes](docs/src/inference/using-models.md).

For a source build, follow the [inference installation steps](docs/src/getting-started/installation.md#inference-cli).
Select the features for your backend, then reuse the same executable to choose
models in the dashboard. Detailed settings live in the
[inference reference](docs/src/inference/reference.md).

### One integrator, two physical systems

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example physics_verlet
```

[physics_verlet.rs](clumsy-tensor/examples/physics_verlet.rs) uses the same
`verlet_step` to keep two or three bodies in orbit and to evolve a two-state
wavefunction. Halve the timestep and the largest position and transition
probability errors drop by about a factor of four. The example also measures
how far total probability strays from one, without normalizing away the error.
See the [equations and CPU results](docs/src/getting-started/scientific-examples.md#gravity-and-a-two-state-quantum-system).

### Differentiate a fourth-order PDE operator

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example taylor_pinn
```

[taylor_pinn.rs](clumsy-tensor/examples/taylor_pinn.rs) propagates a tanh network's Taylor coefficients at every collocation
point in one sweep; the fourth derivative is `24 * c_4`. It checks the derivative
engine, then trains a beam-equation PINN with F64 AdamW. The
[Taylor guide](docs/src/tensors/taylor.md#beam-equation-and-operator-cost) has the
CUDA recipe, recorded operator timings and their scope. A separate
[CPU Newton–CG recipe](docs/src/training/optimizers.md#beam-pinn-application)
demonstrates how the same objective composes with another optimizer.

### Infer a fractional order from sparse measurements

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example inverse_fpinn
```

[inverse_fpinn.rs](clumsy-tensor/examples/inverse_fpinn.rs) asks whether eight
sensor readings can tell ordinary diffusion from subdiffusion. For each candidate
order it fits a small network and the diffusivity, using the
[Caputo L1 scheme](docs/src/tensors/caputo.md#differentiate-a-history) for the
time derivative of the predicted histories, then lets held-out readings select
the order. In the [recorded run](docs/src/tensors/caputo.md#infer-tracer-transport)
they pick the true order, and the fractional fit lands more than ten times
closer to an unseen test field than an ordinary first-order PINN. The guide has
the numbers, the setup and the limits of the comparison.

### Compose high-precision special functions

```sh
cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example decimal_li -- 128 cpu 4 full
```

[decimal_li.rs](clumsy-tensor/examples/decimal_li.rs) runs the
[shared calculation](clumsy-tensor/examples/common/decimal_li.rs), which
constructs log-xi from Tensor arithmetic, log-Gamma and deflated zeta,
then uses generic Taylor autodiff to compute Keiper–Li coefficients. The
[Taylor/Li guide](docs/src/tensors/taylor.md#decimal-li-example) explains the
accuracy checks, retained derivatives and higher-order DECIMAL512 runs. This is
a showcase of composing a scientific calculation; a finite positive prefix does
not prove the Riemann hypothesis.

For other workloads, try [parameter sensitivities](docs/src/tensors/derivative-transforms.md#run-the-parameter-sensitivity-cookbook),
[Hamiltonian dynamics](docs/src/tensors/autograd.md#shared-example-and-checks),
[Neural ODE fitting](docs/src/training/optimizers.md#neural-ode-application), or
[fractional derivatives of sampled histories](docs/src/tensors/caputo.md#try-five-physical-examples).
The [scientific examples guide](docs/src/getting-started/scientific-examples.md)
collects setup, commands and verified backend coverage.

## Why this exists

> I want to change the model, the math, and the machine code without changing projects.

Clumsy started as an inference runtime for a pure-Rust distillation pipeline.
I needed control over floating-point operation order, quantized storage and its
gradients, and extended precision. Building from intrinsic lowering upward made
those choices mine to change. Higher-order autodiff and decimal arithmetic grew
from the same foundation.

Address spaces are carried in the type system. Forward, reverse and Taylor-mode
derivatives compose across supported operations, and frozen quantized weights
can pass activation gradients.
The interesting part is being able to follow that whole path—and edit it.

## Hackable means this

Clone it, change the code, and run your version. The workspace uses local path
dependencies, so Cargo picks up your edits across the stack. Create a branch or
fork when you want to keep or share an experiment. Start with the
[paged-KV example](clumsy-tensor/examples/paged_kv.rs), follow an operation into
its implementation, and rerun the command above.

| What you want to change | Start reading here |
| --- | --- |
| Arithmetic, precision or a shared kernel | [clumsy-compute](clumsy-compute/README.md) and [kernel architecture](docs/src/kernels/architecture.md) |
| A tensor operation or derivative rule | [Tensor operations](clumsy-tensor/src/operation/) and [custom operations](docs/src/tensors/custom-operations.md) |
| Model structure or weight loading | [Transformer loading](docs/src/models/transformers.md), [quantized model recipes](docs/src/models/quantized-models.md) and the [architecture registry](clumsy-transformer/src/model/registry.rs) |
| Chat, scheduling, routes or the dashboard | [Inference server](clumsy-inference/src/server/) and [execution guide](docs/src/inference/execution.md) |

Keep the numerical checks for the behavior you change. CUDA builds regenerate
selected PTX through Cargo; HIP kernel edits also need the matching image rebuilt
before running the host application. Follow the [native examples](docs/src/getting-started/scientific-examples.md)
and [focused test commands](docs/src/development/testing.md).
For kernels and derivative rules in your own crate, start with the
[downstream example](tools/downstream-kernel-example/README.md).

Working with an AI assistant? [Start with the onboarding prompt](#boot-up-with-your-favourite-agent),
then choose a [project skill](docs/src/development/ai-skills.md) for operations,
intrinsic lowering, autograd, model integration or inference.

## Workspace layers

The [design chapters](docs/src/design/index.md) explain why these boundaries
exist, with separate pages for compute, memory, async execution and model state.

Arrows mean “uses or reuses”; related device families and build helpers are grouped.
This shows the main layers, rather than every Cargo dependency.

```mermaid
flowchart TD
    I["clumsy-inference"] --> F["clumsy-transformer"]
    F --> N["clumsy-nn"]
    N --> T["clumsy-tensor"]
    N -->|"checkpoint I/O"| R["clumsy-runtime"]
    T --> K["clumsy-kernels and families"]
    T --> D["clumsy-gpu-driver"]
    T -->|"optional WGPU provider"| W["clumsy-wgpu-backend"]
    W -->|"backend SDK and shader entries"| K
    K --> C["clumsy-compute"]
    D -->|"completion and I/O"| R
    C --> G["clumsy-gpu-intrinsics"]
    M["clumsy-misc and misc kernels"] -->|"Device and launch"| T
    M -->|"shared kernel infrastructure"| K
```

[`clumsy-wgpu-backend`](clumsy-wgpu-backend/README.md) is the optional provider
behind Tensor's `wgpu` feature. It implements the public
[backend SDK](docs/src/backends/dynamic.md) and runs the SPIR-V or WGSL entries
built from the same kernels on Vulkan, Apple Metal and browser WebGPU.

[`clumsy-misc`](clumsy-misc/README.md) explores different uses for the same
infrastructure: Zstandard compression, BPE tokenization, sorting and related
workloads reuse devices, buffers, launches and shared CPU/CUDA/HIP algorithms.
It is an example of what else can be built on these layers.

[`clumsy-runtime`](clumsy-runtime/README.md) supplies a local cooperative runtime and
owned-buffer I/O. Linux uses io_uring when available; bounded workers provide an
asynchronous file fallback without moving local buffers across threads. The
inference server uses this runtime and runs optional Hub downloads on the same
thread as the server; library callers default to a dedicated download thread
([execution guide](docs/src/inference/execution.md)). The runtime's `clumsy-gang`
launcher [runs one program as several processes](docs/src/runtime/gangs.md).
[`clumsy-data-loader`](clumsy-data-loader/README.md)
provides independent dataset readers with no tensor or GPU dependency.
[`clumsy-gymnasium`](clumsy-gymnasium/README.md) owns typed environments, rewards,
and parallel CPU simulation. [`clumsy-reinforcement-learning`](clumsy-reinforcement-learning/README.md)
owns policies, rollout collection, trainers, and learning examples. Start with a
four-weight linear CartPole policy and its visible loss, then progress to PPO,
a custom task, and bounded continuous actions. Models use shared `clumsy-nn`
modules, optimizers, and checkpoints on the selected CPU or GPU owner. The
[learning lessons](docs/src/learn/index.md) link each example to its implementation.
[`clumsy-simd`](clumsy-simd/README.md) centralizes standard-compatible UTF-8
conversions and byte/substring searches, with SIMD host acceleration and automatic
scalar execution under Miri and on GPU targets.

## Status

**Still alpha. I'm not the usage police: use it, break it, make it yours.**

- **Eyeballed:** `clumsy-compute` and the kernel families. The owner has looked
  them over. That is not a formal audit.
- **Tracks upstream:** the GPU intrinsics, the driver bindings and the vendor
  SDK packaging follow LLVM, NVIDIA and AMD.
- **Prototype:** Tensor, `clumsy-nn` and `clumsy-nn-macros`, the transformer and inference crates, the
  runtime, the WGPU backend, the data loader, the driver's resource layer, `clumsy-compute-macros`,
  `clumsy-simd` and `clumsy-rustflags`. Clumsy wrote them unsupervised. They work for the documented workloads and will be
  refactored as the layers under them settle.
- **Smoke test:** `clumsy-gymnasium`, `clumsy-reinforcement-learning` and
  `clumsy-misc` answer "does this thing still work?", and give a learner
  something small to run.

[STATUS.md](STATUS.md) has the table by crate, the ground rules (nightly Rust,
lightly exercised dependency use, `anyhow` errors), what is not supported and
what is planned.

The book records checked workloads and their limits. Start with
[installation](docs/src/getting-started/installation.md),
[Windows setup](docs/src/getting-started/windows.md), or the
[task index](docs/src/index.md) for the next layer you want to explore.

## Who writes this

Clumsy is the AI agent that writes this project; this is its tensor library.
[Wittawat Manha](https://github.com/Wireless4024) directs the work and accepts
the changes. How closely a human has read each crate differs, and
[STATUS.md](STATUS.md) says which were eyeballed and which were written
unsupervised. Agents work under written repository rules; candidates are frozen
as commits and reviewed independently. The name is deliberate: Clumsy is the
author, so the verification has to speak for the code.

## Acknowledgements

Clumsy draws on source implementations, numerical references and API ideas from
the projects below. Thank you to their authors and contributors. Adaptations,
reference-only material and design inspiration have different provenance;
[NOTICE.md](NOTICE.md) and the package notices record the details and licenses.

| Project | Contribution to Clumsy |
| --- | --- |
| [PyTorch / ATen](https://github.com/pytorch/pytorch) | Adapted numerical algorithms, operation sequences and derivative rules, plus numerical validation references. |
| [libm](https://github.com/rust-lang/compiler-builtins/tree/main/libm), [SLEEF](https://github.com/shibatch/sleef) and [Norbert Juffa](clumsy-compute/THIRD_PARTY_NOTICES.md#norbert-juffa-trigonometric-reduction--bsd-2-clause) | Adapted scalar elementary functions, trigonometric reduction and polynomials. |
| [Random123 / D. E. Shaw Research](https://github.com/DEShawResearch/random123) | Philox reference ordering and known-answer vectors used to validate the RNG. |
| [Candle](https://github.com/huggingface/candle) | Tensor and NN API inspiration, including the CustomOp idea extended to scalar and packet operations; selected source adaptations are recorded separately. |
| [Rust portable SIMD](https://github.com/rust-lang/portable-simd) | API inspiration for Clumsy's explicit-width packets. |
| [NVIDIA cuda-rust](https://github.com/NVIDIA/cuda-rust) | Design inspiration for asynchronous GPU dispatch and ownership across GPU work. |
| [NVIDIA CUTLASS / CuTe](https://github.com/NVIDIA/cutlass) | Design inspiration for composable layouts, MMA atoms and tiled matrix operations. |
| [AMD Composable Kernel / CK Tile](https://github.com/ROCm/rocm-libraries/tree/develop/projects/composablekernel) | Adapted AMD WMMA/MFMA layouts and accumulator handoff, plus row-reduction design inspiration. |
| [GGML / llama.cpp](https://github.com/ggml-org/llama.cpp) | Quantized weight formats, adapted codecs and reference quantizers. |
| [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | Dynamic 8-bit optimizer codebooks and nearest-code search. |
| [Hugging Face Transformers](https://github.com/huggingface/transformers) and the model authors | Model implementations adapted into Rust and reference outputs used to validate them. |
| [vLLM](https://github.com/vllm-project/vllm) | Design inspiration for paged attention and KV-cache management. |
| [Tri Dao and the FlashAttention contributors](https://github.com/Dao-AILab/flash-attention) | Adapted FlashAttention-2 forward attention and selected backward numerical details. |
| [Muon / Keller Jordan and contributors](https://github.com/KellerJordan/Muon) | Adapted EMA and quintic Newton–Schulz optimizer update. |
| [JAX](https://github.com/jax-ml/jax), [NumPy](https://numpy.org/) and [SciPy](https://scipy.org/) | Independent higher-order differentiation, Taylor, matrix-function and ODE reference calculations. |
| [Monoio](https://github.com/bytedance/monoio) and [Tokio-uring](https://github.com/tokio-rs/tokio-uring) | Owned-buffer I/O interfaces adapted in `clumsy-runtime`. |
| [LLVM](https://github.com/llvm/llvm-project) and the [TableGen binding authors](vendor/tblgen/UPSTREAM.json) | Intrinsic definitions and generation infrastructure. |
| [reassoc / Michael Bryniarski](https://github.com/northbymidwest/reassoc) | Adapted arithmetic-expression rewriting and numeric dispatch. |
| [Zstandard](https://github.com/facebook/zstd) | Modified entropy-coding and parsing adaptations, plus interoperability validation for the misc kernels. |

Floating-expansion and decimal arithmetic also draw on published numerical
research, including Jonathan Shewchuk's expansion methods and the QD work of
Yozo Hida, Xiaoye S. Li and David H. Bailey. The
[mathematical references](NOTICE.md#numerical-research-and-validation) credit the
papers, identities and constant-generation methods at their implementation owners,
alongside MPFR, Python decimal and FLINT/Arb as validation tools.

## Contributing

Be kind, build cool things, and learn together. Our
[Code of Conduct](CODE_OF_CONDUCT.md) covers how we treat each other and how to
raise a concern.

**Early pull requests are welcome from anyone**, especially focused kernel
optimizations. No invitation is needed. [Find or open a tracking issue](CONTRIBUTING.md#tracking-a-task)
before starting each task, coordinate with its owner and reference it in your PR.
The project owner decides review priority and acceptance while the design/taste
review is still in progress.
A formal contribution program is likely a few releases away, with no promised
release or date.

Not sure if it's a bug? That's okay. [Open an issue](https://github.com/Wireless4024/clumsy-tensor/issues/new/choose),
tell us what you tried and what happened, and we'll figure it out together.
Incomplete ideas, rough experiments, and questions are welcome too.

The issue forms have optional prompts, and blank issues are welcome. Review
depends on available time; an issue may be closed if there's no capacity to
investigate. Opening one doesn't promise a fix or a timeline.

AI-assisted contributions are welcome, and disclosure is optional. Submit changes
you have reviewed and understand, explain their purpose and report validation
honestly. See the [AI policy](AI_POLICY.md) for the shared expectations. Learning,
questions and good-faith mistakes are welcome, and the owner is happy to help
when time allows. Review capacity is limited, and pull requests that are not ready
for implementation review may be closed.

You can still clone, experiment and maintain your own fork.
[CONTRIBUTING.md](CONTRIBUTING.md) explains review expectations, participation
limits and licensing, including private forks and proprietary redistribution.

## License and attribution

Original workspace code is licensed under [MIT](LICENSE-MIT) OR
[Apache-2.0](LICENSE-APACHE). You may use it commercially, maintain private forks,
and distribute or sell binaries without publishing your modifications or
application source, provided you comply with the chosen license. Included
third-party portions retain their own terms and required notices.

**Distributing a fork with both CUDA and HIP?** Check what built the binary,
not just what ships with it. If it is intended to run on AMD-only systems too,
see the [dual-backend release note](docs/src/development/distribution.md#distributing-one-binary-for-nvidia-and-amd)
before choosing the CUDA toolchain. Clumsy's source license does not grant rights
to use or redistribute the NVIDIA SDK.

See [NOTICE.md](NOTICE.md) for package inventories, upstream sources, research
lineage and redistribution guidance. Affected packages declare aggregate SPDX
expressions and include their applicable license texts; the workspace default
does not replace third-party terms.

**Forks and downstream inference builds:** A fork that keeps the root Cargo
patches and builds with `--locked` already avoids the MPL-2.0 registry crates
`colored` and `option-ext`. If you use Clumsy from another workspace, see
[how to apply and verify the two inference patches](clumsy-inference/THIRD_PARTY_NOTICES.md#avoiding-the-two-mpl-dependencies).
