---
name: build-and-verify
description: >-
  Select Clumsy toolchain prerequisites, focused Cargo checks and matching native
  device artifacts. Use when building the checkout, validating a change, choosing
  CPU/CUDA/HIP tests, diagnosing missing or stale kernel images, or cleaning
  build caches that are no longer needed.
---

# Build and verify a Clumsy change

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Start with the affected owner and its nearest check. Use the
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
   For a diagnostic script that uses `tools/device_rustflags.py`, prepare its
   prebuilt xtask flag query before running the script. Build it once with
   `cargo build --locked -p xtask --target-dir target`; add `--offline` when its
   dependencies are cached. `CLUMSY_XTASK` may name another prebuilt executable.
   See the [flag query contract](../../../docs/src/kernels/build-configuration.md#device-compiler-flags).
4. Keep generated outputs in the selected checkout and respect its storage
   policy. Build the kernel images a check needs concurrently, as the checkout's
   [working rules](../../../AGENTS.md#working-rules) require: give one builder call
   every family the check needs on that backend (`--family a,b,c`) and start the
   CUDA call and the HIP call of each wave size together. Two HIP calls wait for
   each other only when they use the same wave size or build the same family;
   give each wave size its own `--out-dir`.

## Start with a focused check

A small CPU execution check:

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example paged_kv
```

Run Cargo directly: `cargo check`, `cargo clippy`, or `cargo test` for the
affected package and the features it actually uses. Start with its named
integration target or unit tests. Select a native or generated-reference
check explicitly when the change needs it; see the
[testing guide](../../../docs/src/development/testing.md).
Only for requested pre-release qualification or manual tag handoff, use
[release-procedure](../release-procedure/SKILL.md).
Do not enumerate feature combinations, wrap Cargo, or schedule rustc. Fix
redundant build configurations instead of batching them.

Use `--locked`. Add `--offline` only when dependencies are already cached.
Use release builds for device qualification and performance measurements.

## Build and load the changed device code

- **CUDA:** inspect [CUDA setup](../../../docs/src/backends/cuda.md) and
  [tools/cuda-env.sh](../../../tools/cuda-env.sh). Select the actual GPU/SM/PTX
  target. Choose the affected operation/dtype selectors where available.
- **HIP:** inspect [HIP setup](../../../docs/src/backends/hip.md). Use the
  actual `gfx` target and required wave size with `xtask amdgpu`.
  Rebuild a changed device image before building or running a host consumer
  that embeds it.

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

Keep these results separate: source/generator checks, host compilation, CPU
execution, native correctness, numerical reference comparisons, and performance.
Use the same input bits and unchanged acceptance criteria for a comparison.
Select ignored GPU tests explicitly; do not call a skipped test a pass.

For docs, run the documented mdBook/link checks. For a performance claim, use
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
