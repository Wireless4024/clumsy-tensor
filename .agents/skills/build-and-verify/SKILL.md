---
name: build-and-verify
description: >-
  Select Clumsy toolchain prerequisites, focused Cargo checks and matching native
  device artifacts. Use when building the checkout, validating a change, choosing
  CPU/CUDA/HIP tests, diagnosing missing or stale kernel images, or cleaning
  build caches that are no longer needed.
---

# Build and verify a Clumsy change

Use the selected checkout's [focused verification rules](../../../AGENTS.md#focused-verification).
The [reason required for explicit release commands](../../../AGENTS.md#explicit-release-commands)
also applies to recipes in linked guides. Use the
[installation guide](../../../docs/src/getting-started/installation.md) for setup
or missing prerequisites, the [testing guide](../../../docs/src/development/testing.md)
for check selection, and [build configuration](../../../docs/src/kernels/build-configuration.md)
for image or feature selection. Run only the checks relevant to the task.

## Establish the build surface

1. Inspect `git status --short`, the owning `Cargo.toml`, the checked-in
   [toolchain](../../../rust-toolchain.toml) and
   [Cargo configuration](../../../.cargo/config.toml).
2. Identify the backend, operation, dtype, layout, feature set and numerical
   policy. Distinguish a host-only change from a device image change.
3. Read the prerequisites for that surface. CPU-only Tensor use does not require
   the LLVM development SDK; intrinsic generation and native kernel builds do.
   Report missing tools directly. Do not silently change compiler versions,
   dependency versions or numerical tolerances to obtain a pass.
   For a diagnostic script that uses `tools/device_rustflags.py`, reuse a matching
   prebuilt xtask (`CLUMSY_XTASK` may name it). If missing, record the
   [reason](../../../AGENTS.md#explicit-release-commands) before
   `cargo build --release --locked -p xtask --target-dir target`.
   See the [flag query contract](../../../docs/src/kernels/build-configuration.md#device-compiler-flags).
4. Keep generated outputs in the selected checkout and respect its storage
   policy. Follow the [CPU budget and family batching rule](../../../AGENTS.md#working-rules):
   pass `--family a,b,c` or `--all-families` once per compatible configuration.
   Stage CUDA and HIP separately unless their combined jobs fit the budget.
   Give each HIP wave size its own `--out-dir`.

## Start with a focused check

When checking one behavior after the initial build, apply the
[focused test threshold](../../../AGENTS.md#three-minute-focused-test-threshold)
to the whole edit-to-result check, not just the test harness's `finished in`
line. Pre-commit verification is separate.

A small CPU execution check:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example paged_kv
```

For editable Rust examples in mdBook, use the [interactive book build and
browser check](../../../docs/src/development/documentation.md#interactive-book).
Use `cargo xtask clippy --case clippy-wasm32` for strict linting of the book's
CPU libraries. The `wasm32-book` release case only compiles libraries.
For mesh execution use the [standalone browser check](../../../clumsy-tensor/examples/browser_mesh/README.md).
Compare `local`, `workers` and `peer` with the native test log from the same
fixture. Library linting alone does not exercise the worker or either transport.

For a browser CPU check use the [WebAssembly example](../../../clumsy-tensor/README.md#run-on-the-browser-cpu).
Verify `F32_MAPPING_MATCH`, `WORKER_WAKE_PASS` and `BROWSER_CPU_PASS` for the
module you built. For the [Rayon build](../../../clumsy-tensor/README.md#add-two-rayon-workers)
also check cross-origin isolation, `RAYON_PASS workers=2` and a positive wake
count. Use the unshared build for a local file. Shader bitcode builds and native
WGPU tests do not execute Tensor in a browser. For [browser WebGPU](../../../docs/src/backends/wgpu.md#browser-webgpu),
build the static site with `clumsy-tensor/examples/browser_webgpu/build.py`
using the reference Python. It includes the seeded model and selects the WGSL
exports for both checks. On `browser_webgpu.html`,
check `WEBGPU_FILL_PASS`, `WEBGPU_DRAIN_PASS`, `WEBGPU_SILU_PASS`,
`WEBGPU_AUTOGRAD_PASS` and `isFallbackAdapter: false` in the worker report.
`F64_SQR_CPU_FALLBACK_PASS` checks an explicit CPU round trip, not GPU F64.
Use `?cpu` on the same page for `CPU_AUTOGRAD_PASS`. Report only the
[tested operations and layouts](../../../docs/src/features/clumsy-tensor.md#browser-operation-coverage).
For the [browser SmolLM3 check](../../../docs/src/backends/wgpu.md#smollm3-in-a-browser-worker),
require `SMOLLM3_PASS prefill=3 decode=3 gradients=38 updates=38`
and falling loss on `?smollm3` (non-fallback adapter) and `?smollm3&cpu` (no adapter).
Append `&bench` to time checked sequences. Report the build profile, browser,
device, memory limits and timing boundaries with the numbers.

Run the smallest reproducer or use `cargo test -p <owner>` with `--lib` or
`--test <target>` and `-- --exact <test-name>`. Confirm the intended case ran
and stop. Keep pre-commit checks separate. Use the default
incremental profile for CPU and native correctness. For example, a WGPU-only
Tensor check needs `--no-default-features --features wgpu`, not CUDA and HIP.
Use `--locked`; add `--offline` only when dependencies are already cached.
Do not enumerate feature combinations, wrap Cargo or schedule rustc.

For a requested cross-architecture lint sweep, use
[`cargo xtask clippy`](../../../docs/src/development/testing.md#cross-architecture-clippy).
Use `--list` to see configurations and `--case <name>` to reproduce a failure.
For Apple Silicon runtime or WGPU warnings, select `--case clippy-macos`
with the [macOS C prerequisites](../../../docs/src/getting-started/cross-compiling.md#macos)
and `aarch64-apple-darwin` installed. `clippy-aarch64` checks Linux kernels instead.
Keep focused package checks for ordinary edits. A lint pass is not GPU execution.

Use `cargo xtask <command>` for its built-in tasks. Its automatic release
selection needs no recorded reason. Direct Cargo checks of `-p xtask` require
release and therefore a [recorded reason](../../../AGENTS.md#explicit-release-commands).
Use [release-procedure](../release-procedure/SKILL.md) only for requested
pre-release qualification or manual tag handoff.

## Build and load the changed device code

- **CUDA:** inspect [CUDA setup](../../../docs/src/backends/cuda.md) and
  [tools/cuda-env.sh](../../../tools/cuda-env.sh). Select the actual GPU/SM/PTX
  target. Choose the affected operation/dtype selectors where available.
- **HIP:** inspect [HIP setup](../../../docs/src/backends/hip.md). Use the
  actual `gfx` target and required wave size with `xtask amdgpu`.
  Rebuild a changed device image before building or running a host consumer
  that embeds it.
- **Registry CUDA/HIP:** test [download-kernels](../../../docs/src/getting-started/installation.md#gpu-kernels-for-a-registry-package)
  with the CUDA carrier stripped and `CLUMSY_KERNEL_BUNDLE` and `CLUMSY_KERNEL_IMAGES`
  unset. A release download cannot verify local device source edits.
- **WGPU:** `cargo xtask spirv --locked --family <family> --verify` checks
  [published SPIR-V](../../../docs/src/backends/spirv.md#verify-the-published-spir-v),
  including cached records, without a GPU. Build the host consumer against that
  store for native checks. Static validation is not driver or numerical evidence.
  For different exports in one family batch, repeat `--family-entry FAMILY=EXPORT`
  instead of `--family` and `--entry`. Keep partial archives in a separate `--store`.
  To test one archive, use `-p clumsy-wgpu-backend --no-default-features`
  with `--features wgsl` or `--features spirv` and point `CLUMSY_KERNEL_BUNDLE`
  at the matching archives and shared receipts. Check the loaded format, not
  just the adapter's passthrough capability. [Format selection](../../../docs/src/backends/wgpu.md#enable-and-select).
  The NN family's [BF16 matrix entry](../../../docs/src/backends/spirv.md#bf16-cooperative-matrices)
  requires [BF16-aware SPIR-V Tools](../../../docs/src/backends/spirv.md#prerequisites).

The current pointwise families are `unary`, `binary` and `ternary`.
Operation/dtype selection and whole-family selectors are documented in
[build configuration](../../../docs/src/kernels/build-configuration.md).
Cargo features are additive: another dependency enabling `built-in` restores
the ordinary catalogue. Decimal Tensor kernels are host-only and are not exported
to CUDA/HIP, including with `built-in` or `all-dtypes`.

Check the rebuilt entry set and the image actually loaded by the runner.
Selected HIP images live in a `selected/` output directory; they do not replace
the complete published image in `target/kernels/images`. Both native builders
accept `--out-dir` to publish directly to an explicit loader-shaped image store,
including selections. Supply images using that consumer's documented
mechanism, including required support families. The inference CLI uses embedded
images and its own device option; test environment variables are not universal.

Keep a selective HIP build separate from suite execution: `--features` cannot
be combined with `--test`, and pointwise `--test` builds all three pointwise
families before running the HIP suite.

## Verify the behavior and report its limits

Use the checkout's [GPU admission rule](../../../AGENTS.md#numerical-parity-and-available-hardware)
when submitting native checks, including while the GPU is busy.
For WGPU tests and timings on a card shared with CUDA or HIP, `wait` alone
locks a different file. [Pair the Vulkan driver and adapter with the native job's
`CLUMSY_DEVICE_LOCK_PATH`](../../../docs/src/getting-started/environment.md#share-a-vulkan-card-with-cuda-or-hip-tests).
Verify a new mapping under that lock, compare the reported adapter and PCI
address with the intended card, and keep the same settings for subsequent runs.
Do not infer a physical card from an ordinal or wrap a lock-enabled job in `flock`.

Keep these results separate: source/generator checks, host compilation, CPU
execution, native correctness, numerical reference comparisons, and performance.
Use the same input bits and unchanged acceptance criteria for a comparison.
Select ignored GPU tests explicitly. Verify the intended cases actually ran;
a successful exit with zero matching cases is not evidence.

Check changed prose and links directly. Run the documented mdBook/link checks
when the change needs rendered or book-wide validation, not for every wording
or table edit. For a performance claim, use
[optimize-kernel](../optimize-kernel/SKILL.md). Finish with commands, feature and
device scope, observed results, and remaining unverified surfaces. Review the
actual diff with `git diff --check`; avoid unrelated formatting or cleanup.

Unavailable CUDA evidence does not block a faithful ATen port from a ROCm-only
machine under the [parity policy](../../../AGENTS.md#numerical-parity-and-available-hardware).
Keep unavailable checks distinct from tests that ran and failed.

## Clean build outputs safely

Measure the active checkout with `du -sx -B1 <checkout-root>` once at the end of
the work session, or on a storage error. Include nested targets and local scratch;
apply the [checkout budget](../../../AGENTS.md#per-checkout-storage-budget-and-cache-cleanup).
Do not combine sibling usage or poll unchanged storage repeatedly.

1. Identify which builds, debugging sessions and reference comparisons still use
   the candidate outputs. Do not clean an output directory a build is using;
   coordinate cleanup with active users.
2. Remove known-unused, obsolete or superseded regenerable outputs. `target/debug`,
   incremental state, compiler metadata, old device images and profiler outputs
   are candidates once their debugging, reference or imminent-build purpose ends.
   `cargo xtask clean --stale-units <days>` prunes per-unit build directories
   that no build has touched for that long; the checkout's Cargo config records
   use on every build (see [cleaning](../../../docs/src/development/testing.md#cleaning-build-artifacts)).
   It leaves evidence and images alone.
3. Preserve source, uncommitted changes, active build products and necessary
   recovery or non-regenerable evidence. Keep small commands, settings and results
   instead of retaining every rebuildable binary. Do not blindly delete a shared
   target tree or remove another task's local notes.
4. At the budget or on a storage error, stop the affected build, reclaim safe
   outputs, and check usage once before resuming. Do not relocate caches outside
   the checkout to hide their size or repeatedly retry a build without room.

Record commands, backend/features, selected artifacts, observed results and
unverified surfaces under the [task lifecycle policy](../../../AGENTS.md#local-task-state).
For cleanup, identify which outputs were regenerable and why they were no longer
needed; retain any results required for debugging or comparison.
