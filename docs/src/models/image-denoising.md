# Qwen-Image 2.1 denoising

`qwen::image2_1::scheduler::DenoisingSession` runs the original Image 2.1
FlowMatch Euler recipe with a loaded [velocity component](image-velocity.md),
fixed text conditioning and caller-supplied initial latents. The default example
runs 40 steps without classifier-free guidance. The result is a BF16 latent
grid; the [VAE decoder](image-decoding.md) converts that grid to RGBA pixels.

Reading the component configs does not establish that the pipeline can run
them. Construction checks supported modes and component compatibility. The
scheduler checks interpolation anchors when it builds a schedule; its static
`shift` field is unused in the supported dynamic mode.

## Load and run

```rust,ignore
use clumsy_transformer::qwen::image2_1::{
    dit::Transformer,
    scheduler::{Config, DenoisingSession},
};

let config = Config::load(pipeline_directory.join("scheduler"))?;
let transformer = Transformer::load(pipeline_directory.join("transformer"), device).await?;
let mut session = DenoisingSession::new(
    &transformer,
    conditioning.hidden_states(), // BF16 [text_tokens, context_in_dim]
    initial_latents,               // BF16 [in_channels, height, width]
    &config,
    40,
)?;
while !session.state().is_complete() {
    session.advance().await?;
}
let latents = session.into_latents();
drop(transformer);
// latents owns the resulting allocation.
```

The supplied directory contains `scheduler_config.json`. Inputs use the
DiT's checked geometry and device contract; latent input/output channel counts
must agree for denoising. The [text conditioner](conditioning.md) can finish
and release its encoder before the DiT is loaded. The session borrows fixed
model weights and conditioning and owns its current latent and step cursor.
Separate sessions have independent progress. The default constructor allocates
no prefix cache and does not initialize random noise.

For image editing, use `DenoisingSession::new_with_references` with an ordered
slice of [`dit::ReferenceImage`](image-velocity.md#reference-conditioning) values.
The session owns copies of these small descriptors, borrowing retained
conditioning and normalized reference latents for its lifetime. The caller's
descriptor slice need not remain alive. The initial noisy target remains
separately owned. Enable the same request-local cache with `with_prefix_cache`;
its admission uses the expanded reference rows. Resolution shifting depends
only on target geometry.
The [serial pipeline](image-pipeline.md#edit-reference-images) performs the
visual/text/VAE encoding handoffs and charges their carried storage.

Each successful advance publishes a newly allocated latent and its corresponding
cursor together after awaiting execution-owner completion. Validation errors,
execution errors and cancellation before completion leave
both unchanged. Earlier latents remain readable, including the caller's initial
tensor. Retaining them also retains their memory. Advancing a completed session
returns an error. Loading admission covers resident weights; caller inputs,
Euler intermediates and returned latents are outside that loading budget.

After preparing the [scheduler fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/image2_1.md#qwen-image-21-flowmatch-euler-scheduler),
run the complete 40-step example with the earlier DiT fixture's initial inputs:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example qwen_image_denoising -- \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/transformer \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_scheduler/scheduler \
  clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/reference-bf16-cpu.safetensors \
  rect2x4.latents rect2x4.conditioning
```

An optional sixth argument sets the step count. Use the [CUDA setup](../backends/cuda.md)
with `cuda,cublaslt` for native execution. The example reports the final latent
shape, dtype, completed steps and first values. Seeded fixture weights establish
execution behavior, not trained image quality.

## Optional prefix cache

Enable text-prefix reuse before the first advance:

```rust,ignore
let bytes = transformer.config().prefix_cache_bytes(conditioning.hidden_states().layout().dim(0), &[])?;
let mut session = DenoisingSession::new(
    &transformer, conditioning.hidden_states(), initial_latents, &config, 40,
)?.with_prefix_cache(bytes)?;
```

The byte limit covers retained BF16 K/V only; it excludes weights, forward
temporaries and returned latents. `with_prefix_cache` validates admission without
allocating a cache and rejects configuration after denoising starts. See the
[cache contract](image-velocity.md#reuse-a-requests-text-prefix) for sizing and
model/geometry binding.

The first successful `advance` snapshots the conditioning prefix and publishes
the complete cache together with the new latent/cursor. A cancelled or failed
first step leaves the cache absent; retry performs a fresh joint pass. Later
steps read the immutable cache, compute target rows only, and preserve the
committed cache/sample/cursor if they fail or are cancelled. `prefix_cache()`
is `None` before that first successful step and reports the actual retained
bytes afterward. Separate sessions allocate independent caches, which are
released when the session is dropped or consumed by `into_latents()`.

The conditioning handle is borrowed for the session lifetime. If another
`TensorMut` alias changes its values, uncached calls read those changes; cached
calls use the snapshot from their first successful advance. Session construction
alone does not freeze the underlying conditioning storage.

The example accepts a seventh argument for this explicit byte limit. Append
`40 6144` to the fixture command above to enable caching for its three text rows.
It reports `prefix_cache_bytes` as zero when disabled or as the retained payload
when enabled. No cache is enabled implicitly.

Cached and uncached BF16 trajectories can differ because reducing projection
and attention row counts changes floating-point execution in existing operators.
The reference comparison therefore uses actual upstream cached calls under the
[non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
Same-implementation cache checks retain their tighter contract. The cache path
adds no conversion or numerical correction.

## Original schedule and precision

The model-specific configuration owns the resolution shift and normalized DiT
time. `denoising::FlowMatchEuler` owns an immutable schedule and can start an
`EulerState` for dense BF16 or F32 inference tensors. Its `advance` accepts
exactly matching velocity shape, dtype and device; strided tensors work through
the existing Tensor operations. Broadcasting, scalar/empty samples, gradients
and encoded sample storage are rejected.

The original checkpoint uses dynamic exponential shifting with base sequence
length 256, maximum anchor 8192, shift anchors 0.5 and 0.9, a 1000-step training
scale, and terminal sampled sigma 0.02. For target latent count `N = height *
width`, the pipeline computes the F64 slope, intercept and shift in that order:

```text
m  = (max_shift - base_shift) / (max_image_seq_len - base_image_seq_len)
b  = base_shift - m * base_image_seq_len
mu = N * m + b
```

Text tokens do not contribute to N. The maximum anchor is not a clamp; a
128×128 target extrapolates above it. An overflowed or collapsed F32 schedule
is rejected rather than silently changing the shift.

For K steps, the pipeline supplies an F64 uniform grid from 1 to 1/K, then the
scheduler narrows it to F32, applies exponential shifting and terminal
stretching, and produces F32 raw timesteps as `sigma * 1000`. The computed last
sampled sigma retains its F32 rounding. A separate exact zero is appended to
the sigmas only, giving K timesteps and K+1 sigmas. The final update to zero is
part of the K steps.

The adapter supports 2 through 1000 steps. One-step terminal stretching divides
zero by zero in the pinned source
([upstream report](https://github.com/huggingface/diffusers/issues/14411)); this
profile rejects it. Custom sigma/timestep arrays, inverted/stochastic schedules,
Karras/beta/exponential sigma conversion, per-token times and partial/resumed
schedules are outside this API. Turbo uses a different recipe and is unsupported.

Two BF16 boundaries are part of the original pipeline:

1. Raw timestep is cast to BF16 **before** division by 1000; that quotient is
   BF16 as well. `scheduler::model_timestep` produces this normalized input for
   the existing DiT API.
2. The Euler delta and velocity product round in the velocity dtype. The
   product and current sample are then added in F32, and the result returns to
   the original dtype. The implementation uses separate Tensor multiplication
   and addition, preserving these boundaries without a fused update.

These rules follow the pinned [pipeline](https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py)
and [scheduler](https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py),
including the actual Torch scalar promotion observed on CPU and CUDA.

## Qualification boundary

The independent generator invokes the pinned Diffusers scheduler, unchanged
pipeline schedule helpers, and the actual locally seeded DiT. It records all
schedule points and update outputs on CPU/CUDA, plus a 40-step uncached no-CFG trajectory.
Schedule-only geometry includes both shift anchors, rectangular targets and a
target above the maximum anchor. Operator references exercise BF16/F32 and the
complete final update; recorded DiT velocities isolate the Euler arithmetic
from model numerical differences. The isolated schedules and updates match
exactly in the recorded CPU/CUDA runs. Exact schedules and recorded-velocity
Euler controls remain separate from the
[BF16/F32 model reference policy](../development/testing.md#non-text-bf16-and-f32-references).
Euler reference checks pass on CPU, CUDA and HIP. Both the uncached and the
prefix-cached 40-step DiT trajectories pass the [independent reference checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification)
on CUDA and HIP.

The prefix-cache reference uses upstream extraction on step one and cached
calls thereafter. Diagnostics retain every step. Separate cache ownership and
cancellation checks cover partial prefill and first and warm steps, including
pending Euler work.

The DiT's existing GGML Q8_0 projection representation remains usable by this
session, including prefix reuse; dense-versus-quantized differences are separate
from same-weight reference parity. [VAE decoding](image-decoding.md) is a separate component.
Trained image quality, visual conditioning, CFG, Turbo and serving require
separate qualification. CPU, CUDA and HIP results must identify the executed
backend and reference.
