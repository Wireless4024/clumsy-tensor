---
name: learn-clumsy
description: >-
  Orient a new reader in Clumsy's Tensor, choose the owning component, and run a
  small example. Use for project onboarding, architecture questions, finding an
  implementation, or choosing the next focused Clumsy skill.
---

# Learn Clumsy's Tensor

Select the implementation checkout from the user's request, then confirm it with
`git -C <checkout> rev-parse --show-toplevel`. Follow that checkout's `AGENTS.md`
for scope and link resolution. A shared skill's physical location does not select
the implementation: resolve its links as if this file lived at
`<checkout>/.agents/skills/learn-clumsy/SKILL.md`.

Start with the relevant owner below. For onboarding, read the
[README](../../../README.md) or the relevant part of the
[guide](../../../docs/src/index.md); a narrow API question can go directly to its
implementation. For changes, consult [CONTRIBUTING.md](../../../CONTRIBUTING.md)
and [AI_POLICY.md](../../../AI_POLICY.md) as applicable. Load only the component
needed for the user's task.

## Understand the layers

| Task or concept | Start here |
| --- | --- |
| LLVM intrinsic bindings and backend eligibility | [clumsy-gpu-intrinsics](../../../clumsy-gpu-intrinsics/README.md) |
| Processor, wave size and PTX level a device build script reads from its rustflags | [clumsy-rustflags](../../../clumsy-rustflags/README.md) |
| Scalar arithmetic, dtypes, layouts, memory and shared algorithms | [clumsy-compute](../../../clumsy-compute/README.md) |
| Build-time math and implementation settings | [build-time configuration](../../../docs/src/kernels/build-configuration.md) |
| Typed kernel exports, images and launch contracts | [kernel architecture](../../../docs/src/kernels/architecture.md) and [clumsy-kernels](../../../clumsy-kernels/) |
| Independently registered backend providers and erased resources | [backend SDK](../../../docs/src/backends/dynamic.md) and [provider example](../../../tools/backend-sdk-example/README.md) |
| Native WGPU and browser WebGPU through a separate provider | [WGPU guide](../../../docs/src/backends/wgpu.md) and [clumsy-wgpu-backend](../../../clumsy-wgpu-backend/README.md) |
| Tensor storage, views, operations and differentiation | [clumsy-tensor](../../../clumsy-tensor/README.md) and [custom operations](../../../docs/src/tensors/custom-operations.md) |
| Named state, modules, placement and grouped weights | [modules](../../../docs/src/models/modules.md), [placement](../../../docs/src/models/placement.md) and [clumsy-nn](../../../clumsy-nn/) |
| Architecture selection, model loading and decoder lanes | [clumsy-transformer](../../../clumsy-transformer/README.md) |
| Chat CLI, HTTP/SSE, dashboard and sessions | [clumsy-inference](../../../clumsy-inference/README.md) |
| Local completion and owned-buffer I/O | [clumsy-runtime](../../../clumsy-runtime/README.md) and [resource ownership](../../../docs/src/runtime/resources.md) |
| Native driver resources and copies | [clumsy-gpu-driver](../../../clumsy-gpu-driver/) and [transfers](../../../docs/src/runtime/transfers.md) |
| Async datasets, training records and tokenizer/loss preparation | [dataset guide](../../../docs/src/training/datasets.md) and [clumsy-data-loader](../../../clumsy-data-loader/README.md) |
| Non-model GPU workloads | [clumsy-misc](../../../clumsy-misc/README.md) |

Follow a concrete operation from its public method into its owner. Use bounded
`rg` searches in that component; do not scan the user's machine for dependencies.
Read the actual dispatch, feature gates and nearest test before describing
support. A scalar implementation, a Tensor operation and an exported GPU entry
are separate capabilities.

## Run a small first example

After the [Rust setup](../../../docs/src/getting-started/installation.md),
this example creates its own tensors and needs no model download or GPU SDK:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example hello_tensor
```

Read [hello_tensor.rs](../../../clumsy-tensor/examples/hello_tensor.rs) alongside
[your first tensor](../../../docs/src/getting-started/first-tensor.md); expect the
`HELLO_TENSOR_PASS` marker. The same command with `--example paged_kv` exercises
paged attention ([paged_kv.rs](../../../clumsy-tensor/examples/paged_kv.rs) with the
[paged-attention guide](../../../docs/src/tensors/paged-attention.md)) and prints
`PAGED_KV_EXAMPLE_PASS`. For a small
model, use the numerical fixture in [run-inference](../run-inference/SKILL.md);
it is not a useful chat checkpoint.

Use the checked-in [toolchain file](../../../rust-toolchain.toml). The project
is permanently nightly; the pin identifies a tested baseline. Read the
installation guide for LLVM/Clang dependencies before building native kernels
or the intrinsic generator.

## Choose a focused workflow

| Request | Skill |
| --- | --- |
| Use Tensor views, compute operations, devices or gradients | [use-clumsy-tensor](../use-clumsy-tensor/SKILL.md) |
| Trace an operation through compute traits to CPU/GPU code | [trace-compute-operation](../trace-compute-operation/SKILL.md) |
| Use raw layouts, Memory get/set or generic memory APIs | [use-raw-tensor-memory](../use-raw-tensor-memory/SKILL.md) |
| Change an existing build-time setting | [configure-clumsy](../configure-clumsy/SKILL.md) |
| Compute JVP/VJP, JᵀJv, curvature or Taylor coefficients | [use-higher-order-autograd](../use-higher-order-autograd/SKILL.md) |
| Fit residuals with CPU Gauss–Newton or custom curvature | [fit-with-gauss-newton](../fit-with-gauss-newton/SKILL.md) |
| Run fluid, PINN or differentiable dynamics examples | [run-scientific-workloads](../run-scientific-workloads/SKILL.md) |
| Build, select checks or diagnose a missing device artifact | [build-and-verify](../build-and-verify/SKILL.md) |
| Bump workspace versions or selected third-party dependencies | [bump-dependencies](../bump-dependencies/SKILL.md) |
| Expose an intrinsic or change backend lowering | [add-gpu-intrinsic-lowering](../add-gpu-intrinsic-lowering/SKILL.md) |
| Add scalar math, define a typed operation or choose its owner | [add-new-op](../add-new-op/SKILL.md) |
| Add backward, JVP, retained graphs or Taylor rules | [extend-autograd](../extend-autograd/SKILL.md) |
| Add a numeric representation or supported width | [add-or-update-dtype](../add-or-update-dtype/SKILL.md) |
| Add an architecture, loading policy or decoder state | [add-transformer-model](../add-transformer-model/SKILL.md) |
| Start chat or inspect the local service | [run-inference](../run-inference/SKILL.md) |
| Load training records, prepare loss masks or pipeline WikiText training | [prepare-training-data](../prepare-training-data/SKILL.md) |
| Improve a measured kernel bottleneck | [optimize-kernel](../optimize-kernel/SKILL.md) |
| Reuse upstream code with its provenance and notices | [reuse-third-party-code](../reuse-third-party-code/SKILL.md) |
| Prepare or audit an independent candidate review | [review-candidate](../review-candidate/SKILL.md) |
| Connect Open WebUI to the local Responses and Images APIs | [connect-openwebui](../connect-openwebui/SKILL.md) |
| Qualify a release candidate before manual tagging | [release-procedure](../release-procedure/SKILL.md) |
| Find, open, claim or coordinate an issue, or integrate work for a pull request | [github-development](../github-development/SKILL.md) |
| On explicit request only: review a production path or map a crate for wasted work and needless complexity | [un-clumcy](../un-clumcy/SKILL.md) |

Keep tensor, model and device owners on their owning thread/stream. The runtime
provides local completion and I/O adapters; applications choose their executor.
CUDA is the main optimization target, HIP support is operation-specific, and
CPU primarily supplies a correctness oracle. Read the documented limits before
promising native or higher-order support.

Finish an orientation with the relevant owner, one useful next action, and the
source or runnable example supporting it. For implementation work, inspect the
working tree, preserve unrelated changes, and report what was actually checked.
