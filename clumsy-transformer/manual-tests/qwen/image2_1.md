# Qwen-Image 2.1 manual tests

Recipes for one architecture. What architectures share, including the numerical policy and the
cross-architecture qualification lists, is in the [crate guide](../../MANUAL_TESTS.md).

## Qwen-Image 2.1 reference editing

The edit recipes reuse the pinned Diffusers revision of the [DiT recipe](#qwen-image-21-dit-velocity) and the
Transformers/image [reference environment](../../MANUAL_TESTS.md#native-image-processor-checks).
They create seeded component weights; they do not download trained visual, text, DiT or VAE weights.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen3-vl-visual
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-edit-dit
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-edit-pipeline

CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features ggml \
  --test qwen3_vl_visual --test qwen_image21_edit_dit --test qwen_image21_edit_pipeline -- \
  cpu_ --ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --lib qwen::image2_1::vae::encoder::tests -- \
  --include-ignored --skip cuda_ --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml \
  --test qwen3_vl_visual --test qwen_image21_edit_dit --test qwen_image21_edit_pipeline -- \
  cuda_ --ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt --lib \
  qwen::image2_1::vae::encoder::tests::cuda_ -- --ignored --nocapture --test-threads=1
```

`qwen3-vl-visual` observes the actual HF visual tower, its main and three
DeepStack mergers, image-token replacement, spatial MRoPE, each text injection,
pre-norm output and original HF logits. Its two rectangular inputs use 16-pixel
patches, six merged visual rows and 24 corresponding VAE latent rows. CPU
conditioning perplexity must remain within 1% of HF. Independent floating
boundaries use the [shared reference policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references);
CPU element comparisons remain diagnostic where the test uses perplexity.
Recipe 2 also records two unequal-area asymmetric images in both orders, with
donor-produced tokens, separate visual traces and retained image ranges.

`qwen-image21-vae` now prepares encoder references as well as decoder
references. When the existing decoder assets are complete it can generate only
the new encoder fixtures. The encoder checks F32 pixel normalization, temporal
zero padding, asymmetric stride-two convolution, original width-768 attention,
posterior mode, channel statistics, weight admission, strided input, ownership
and cancellation. CPU retains bias addition before BF16 narrowing; CUDA/HIP
materialize the BF16 convolution output before bias. Complete reference
comparisons use the shared BF16/F32 policy. Diagnostics run every boundary
without turning successful completion into a qualification result.

`qwen-image21-edit-dit` records actual full, prefix-extraction and cached calls
for interior rectangular, leading and trailing reference blocks, plus asymmetric
pairs in both orders and adjacent separate image blocks. Contract
checks cover prefix causality/bidirectionality, placeholder replacement, rotary
frame offsets, source release, independent cached K/V and schedule integration.

`qwen-image21-edit-pipeline` invokes the complete pinned pipeline with one
64×96 RGBA reference, a 32×64 target and two steps, exercising extraction then
reuse. It records actual white-composited vision pixels, visual/text features,
VAE reference latents, denoising samples and RGBA output. Public serial output
must equal explicit component composition for dense and local Q8 variants.
The same entry point also passes `--multiple` to record separate
`multiple-reference-bf16-*` outputs for ordered 64×96 and 96×64 references.
Additional checks cover aggregate expanded-prefix admission, retained feature/
latent geometry, the two added workspace phases, cancellation and retry.
Empty-reference editing is rejected before payload loading; a native CUDA event
checks that the polled invalid request drains queued input work before returning,
followed by a successful two-reference retry.

The CUDA/HIP single- and multiple-reference DiT checks pass under the shared
policy. See the [attention tile comparison](../../../docs/src/models/image-velocity.md#reference-scope)
when interpreting block-0 outputs after exact Q/K/V and rotary inputs.
Full edits fail at the first `reference.posterior_mode` on both GPUs; see
[the nominal-tail counts](../../MANUAL_TESTS.md#current-bounded-qualification).
Public/explicit dense pipeline equality, Q8 composition and cancellation keep
their own assertions.

These seeded checks establish interfaces and residency; trained editing
quality, larger image memory and throughput require separate real-model trials.
See the [HIP checks](../../MANUAL_TESTS.md#native-hip-non-text-checks) for seeded diagnostics and the
separate trained edit, including their unresolved numerical limits.

## Qwen-Image 2.1 DiT velocity

The independent `qwen-image21-dit` recipe calls the actual pinned Diffusers
transformer with locally seeded BF16 weights. Use the
[reference environment](../../MANUAL_TESTS.md#native-image-processor-checks),
including its image dependencies, and install the exact donor revision:

```sh
.venv-test-references/bin/python -m pip install \
  'https://github.com/huggingface/diffusers/archive/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5.zip'
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-dit
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features ggml --test qwen_image21_dit -- \
  configuration_ dit_loading_ cpu_ --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml --test qwen_image21_dit -- \
  cuda_ --ignored --nocapture --test-threads=1
```

To check that a frozen denoiser passes a gradient to its input, set
`CLUMSY_IMAGE21_GRAD_COMPONENT` to a transformer directory containing
`config.json` and dense weights or `model.gguf`. For Q8_0 on CUDA, use SM-matched
GGML kernel images, including the GGML-enabled `nn` family:

```sh
CLUMSY_DEVICE=cuda cargo test --locked -p clumsy-transformer \
  --no-default-features --features cuda,ggml --test qwen_image21_dit \
  frozen_dit_latent_backward -- --ignored --exact --nocapture
```

The check requires a finite, nonzero gradient from the mean squared velocity to
a deterministic 2×2 latent. It uses one fixed text row, no optimizer and no
image decoder. It checks gradient flow, not agreement with a reference gradient.

To train the denoiser itself, point `CLUMSY_IMAGE21_GRAD_COMPONENT` at a
**small dense BF16** transformer directory and run `fixed_velocity_overfit` in
place of `frozen_dit_latent_backward`. It fixes a 2×2 noisy latent halfway between
a deterministic clean latent and noise, three conditioning rows, and a target
velocity of `noise - clean`. Only denoiser weights are trained. It reports F32
mean squared error over 32 AdamW updates, checks that `img_in.weight` changes,
and leaves the original checkpoint untouched. With the same component, run
`velocity_adapter` to train only the first attention query adapter, check its
effect on velocity, and restore the frozen base output by zeroing its B factor.

For a Diffusers comparison before the first optimizer step, use the seeded
`qwen-image21-dit` fixture generated above. Point both commands at its
`transformer` directory; no files need to be renamed. The gradient generator
supports unsharded BF16 weights and uses the native loader's filename order:
`diffusion_pytorch_model.safetensors` first, then `model.safetensors`.
Run from the workspace root with the pinned reference Python environment active:

```sh
export CLUMSY_IMAGE21_GRAD_COMPONENT="$PWD/clumsy-transformer/tests/fixtures/generated/qwen_image21_dit/transformer"
export CLUMSY_IMAGE21_GRAD_REFERENCE="$(dirname "$CLUMSY_IMAGE21_GRAD_COMPONENT")/fixed-velocity-gradients-cuda.safetensors"
flock -x "${CLUMSY_DEVICE_LOCK_PATH:-/tmp/clumsy-cuda-0.lock}" \
  python clumsy-transformer/tests/fixture_generators/qwen_image21_dit.py \
  "$CLUMSY_IMAGE21_GRAD_COMPONENT" --device cuda --gradient-output "$CLUMSY_IMAGE21_GRAD_REFERENCE"
CLUMSY_DEVICE=cuda CLUMSY_DEVICE_LOCK=wait cargo test --locked -p clumsy-transformer \
  --no-default-features --features cuda,clumsy-tensor/vendor-math,ggml,image-io --test qwen_image21_dit \
  fixed_velocity_backward_reference -- --ignored --exact --nocapture
```

The test checks the inputs exactly and applies the existing BF16 comparator to
velocity and each named gradient. CPU reports element-wise diagnostics. On the
seeded two-layer fixture above, all 256 velocity values match and 21 of 27
parameter gradients pass on RTX 4080; the strict CUDA test therefore fails.
On a separate one-layer, width-128 component, all 256 velocity values match
and 16 of 18 gradients pass the strict CUDA gate. The first
projections in the timestep and text embeddings exceed the permitted count of
outliers; neither exceeds the hard per-element limit.

For the edit path, also set `CLUMSY_IMAGE21_GRAD_VAE` to a complete dense BF16
VAE component (encoder and decoder). The following check encodes a 64×64 RGBA
reference, runs one uncached DiT edit step, decodes its result, and backpropagates
mean squared pixel value. It checks finite, nonzero gradients for the target,
reference pixels and conditioning, and zero direct gradient in replaced slots.

```sh
CLUMSY_DEVICE=cuda cargo test --locked -p clumsy-transformer \
  --no-default-features --features cuda,ggml --test qwen_image21_edit_backward \
  decoded_edit_gradients -- --ignored --exact --nocapture
```

Optionally set `CLUMSY_IMAGE21_GRAD_VL` to the small Qwen3-VL training fixture
checkpoint and use a DiT whose `context_in_dim` matches its hidden width. This
variant builds conditioning from the visual prompt and checks gradients on the
visual merger, a DeepStack merger and a text attention projection. Neither
variant runs an optimizer or a cached serving session.

To check **VAE weight training** without a DiT or text encoder, use the
complete seeded `reference-vae` from the VAE recipe below, not its
decoder-only `vae` export. From the workspace root with the CUDA kernel bundle
configured, run:

```sh
export CLUMSY_IMAGE21_GRAD_VAE="$PWD/clumsy-transformer/tests/fixtures/generated/qwen_image21_vae/reference-vae"
for dev in cpu cuda; do
  CLUMSY_DEVICE="$dev" CLUMSY_DEVICE_LOCK=wait cargo test --locked -p clumsy-transformer \
    --no-default-features --features cuda,clumsy-tensor/vendor-math,ggml,image-io \
    --test qwen_image21_edit_backward fixed_rgba_reconstruction_backward \
    -- --ignored --exact --nocapture || exit 1
done
```

This test reconstructs a fixed 32×32 RGBA image through the posterior mean,
checks finite gradients for every first-frame encoder and decoder parameter,
and requires one AdamW step to change both the encoder input and decoder output
convolution weights. It is a training-path check, not a gradient-parity or
reconstruction-quality benchmark.

With the same complete VAE, replace `fixed_rgba_reconstruction_backward` with
`fixed_rgba_pointwise_adapters` to check each adapter separately. On a
32×48 RGBA input, training `quant_conv`, either mid-block attention projection
or a `conv_shortcut` changes the posterior-mean latents; with the original
latents held fixed, training `post_quant_conv` or the decoder's counterparts
changes the decoded pixels. Each check resets B and compares the output bytes
with the independently loaded frozen component. A load that targets the 3×3
`decoder.conv_in` must fail. `fixed_rgba_decoder_adapter_reload` instead takes
one AdamW step on the 32×32 reconstruction loss with only `post_quant_conv`
adapted. It saves the factors, zeros B to check the base reconstruction, then
requires a fresh decoder using the saved factors to reproduce the trained pixels
byte-for-byte on the same latents. With `ggml`, `fixed_rgba_decoder_pointwise_qat`
trains only the full `post_quant_conv.weight` master. It compares the exported
kernel bytes with Q8_0 encoding of the master's channel matrix, checks the
other decoder weights against the dense source, and reopens the decoder-only
file to reproduce the post-step reconstruction.

The two-layer fixture uses two 128-wide heads, `[16,56,56]` rotary axes and 64
input/output/context channels. It has a 2×4 grid with three text rows at t=0.73,
a 4×2 grid with nine text rows at t=0, and an 8×10 grid with five text rows at
t=0.5. Weights are saved and reloaded by Diffusers. The driver asserts FP32
nonpersistent timestep frequencies after loading; a blanket `.to(bfloat16)` on
the entire reference model would round that buffer and alter the model equation
([upstream issue](https://github.com/huggingface/diffusers/issues/14935)).

CUDA references preserve the upstream explicit boolean text mask and normal
PyTorch dispatch. Torch 2.13.0+cu130 on RTX 4080 selected efficient attention for
that text mask and Flash for unmasked image attention. Forcing Flash globally
rejects the text mask; the exporter records actual ATen operator names rather
than replacing the upstream mask. No trained weights or processor assets are
downloaded by this recipe.

The short rectangular CUDA test covers all 55 intermediates/output tensors per
case. Independent floating boundaries use the
[shared BF16/F32 policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
Current CUDA/HIP reference tests pass all seeded velocity cases, including the
85-token case and standalone single-/multiple-reference edit layouts.

F32 sinusoid and RoPE comparisons retain their F32 gate. Complete diagnostics
report all three cases without substituting for the enforcing reference check.

Structural checks cover text causality and isolation from image/timestep,
bidirectional target attention, strided inputs, input limits, target-only storage
ownership, early host-cap rejection and progress reset/retry. Q8_0 tests encode
14 attention/feed-forward matrices and assert actual archive and resident block
payloads of 34 bytes per 32 values. Input/output, text conditioning, timestep,
modulation and normalization weights remain dense. Q8-versus-dense velocity
differences are separate quantization diagnostics, not same-weight parity.

The [velocity guide](../../../docs/src/models/image-velocity.md) and runnable
`qwen_image_velocity` example describe the component boundary. These checks
do not qualify trained-image quality, scheduler/VAE, visual conditioning, prefix
caches or serving. See [native HIP coverage](../../MANUAL_TESTS.md#native-hip-non-text-checks) for its
separate numerical reference and functional checks.

## Qwen-Image 2.1 FlowMatch Euler scheduler

Use the pinned Diffusers environment from the preceding DiT recipe:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-scheduler
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen_image21_scheduler -- \
  --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml \
  --test qwen_image21_scheduler --test qwen_image21_dit -- \
  --include-ignored --nocapture --test-threads=1
```

The generator reuses the seeded DiT checkpoint, prepares it if necessary, and
downloads only original scheduler/model metadata and licenses from revision
`d26bb61231c349cf6b7896fa83353113880e1ba3`. Its scheduler and unchanged pipeline
helpers come from Diffusers `d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`.
It records Torch, NumPy and Diffusers versions, GPU name, actual attention
operators and the time-frequency buffer dtype. No trained weights are acquired.

Seven schedules cover target lengths 8, 256, 2048, 4096, 8192 and 16384,
including 40-, 7- and 2-step recipes. Every sigma, raw time and BF16 normalized
model time is checked. Each schedule also has separate BF16 and F32 small
operator samples, with independent reference velocities and all chained
updates. The small operator shape deliberately differs from the schedule's
target geometry. The full composition uses the two-layer DiT, a 2×4 latent
grid and three text rows for 40 uncached no-CFG updates. Replaying its saved velocities
isolates Euler parity from the DiT's existing numerical limitations.

The recorded Torch 2.13.0+cu130, NumPy 2.5.5 and RTX 4080 runs matched every
schedule value and all 21,318 isolated updated elements exactly on CPU/CUDA.
Recorded-velocity Euler controls remain separate from the DiT's reference
comparison. The scheduler fixture's BF16 updates use the shared BF16 reference
budget, while its F32 updates keep the original F32 gate. Schedule values and
state assertions retain their exact contracts. Separately, the full-pipeline
reference test's recorded-velocity replay still compares every updated sample
with exact bytes.

To distinguish velocity drift from an Euler error, compare a same-input DiT
call and replay the saved velocity separately. Composition comparisons use the
[shared BF16/F32 policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
The current 40-step CUDA/HIP denoising reference tests pass. Euler reference
checks pass on CPU, CUDA and HIP with the current BF16 reference budget and
unchanged F32 gate.

State checks cover matching shapes/dtypes/devices, strided inputs, inference
inputs, independent cursors, pending-future cancellation and retry, unchanged
initial tensors, completed-state errors and final ownership after model release.
Cancellation is checked before multiplication, after Euler temporaries exist,
and during a DiT execution scope, including lease cleanup and retry. Native
publication awaits the existing execution-owner completion boundary; no hardware
execution fault is injected by these tests.
The existing DiT Q8_0 test also runs 40-step dense and quantized sessions and
reports their final-latent difference separately from reference parity.
Configuration checks reject unsupported
scheduler modes, invalid time/geometry/step limits and collapsed schedules.
The [denoising guide](../../../docs/src/models/image-denoising.md) describes the API and
the runnable `qwen_image_denoising` example. These checks do not qualify trained
image quality, VAE decoding, CFG/Turbo, visual conditioning, caching or serving.
See [native HIP coverage](../../MANUAL_TESTS.md#native-hip-non-text-checks) for its separate checks.

## Qwen-Image 2.1 request-local prefix cache

Use the pinned Diffusers environment from the DiT recipe. This recipe reuses
its seeded checkpoint and the original scheduler metadata; it downloads no
trained weights:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-cache
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-transformer \
  --no-default-features --lib qwen::image2_1::dit::cache::tests -- \
  --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml \
  --lib qwen::image2_1::dit::cache::tests -- \
  --include-ignored --nocapture --test-threads=1
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,ggml \
  --test qwen_image21_dit --test qwen_image21_scheduler -- \
  --include-ignored --nocapture --test-threads=1
```

The generator calls the actual pinned Diffusers `extract` and `cached` paths.
For each existing rectangular/wide case it records the first velocity, cached
K/V, and target-only traces after changing timestep and then image values. It
also runs the complete 40-step cached no-CFG recipe from identical initial
latents. Observation wrappers delegate to the unchanged upstream methods.
Metadata records versions, device, attention operators and the F32 time-frequency
buffer. Independent image/timestep changes at fixed geometry leave every
extracted prefix K/V bit exact in the reference and implementation.

Contract checks cover independent prefix-sized backing, BF16 storage, immutable
cache reuse, conditioning mutation through an alias, dropped input handles,
distinct request caches, target bidirectionality, strided inputs and output
ownership after cache/model release. Admission, geometry (including equal-area
H/W swaps), dtype, device and timestep errors occur before model acquisition.
The three fixture prefixes retain exactly 6,144, 18,432 and 10,240 bytes. Warm
block traces contain only target rows and omit text input projection work;
these tiny cases establish skipped work, not a measured speedup.

Manual CPU polling cancels partial prefill and both first/warm session steps,
including after velocity completion while Euler is pending. The old sample,
cursor and committed cache remain unchanged, leases are released, and retries
match fresh sessions. Native completion uses the existing execution-owner
boundary; these checks do not inject a hardware execution fault.

Independent cache and trajectory comparisons use the
[shared BF16/F32 policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
The current wide-prefix and 40-step cached-session reference tests pass on
CUDA/HIP. Cached-versus-uncached native paths retain their exact or
same-implementation contracts. Compare final latents with and without caching
for each representation separately. Q8_0 versus dense is a quantization
diagnostic. Complete diagnostics report every case and step without
asserting that the independent reference budget passed.

The [cache API](../../../docs/src/models/image-velocity.md#reuse-a-requests-text-prefix)
and [cached session](../../../docs/src/models/image-denoising.md#optional-prefix-cache)
describe the explicit payload cap and snapshot boundary. Append `40 6144` to
the documented denoising example to run its seeded request with caching. These
checks do not qualify trained-image quality, whole-request peak memory,
production performance, CFG, visual prefixes, cache offloading or serving.
See [native HIP coverage](../../MANUAL_TESTS.md#native-hip-non-text-checks) for its separate checks.

## Qwen-Image 2.1 VAE decoder

Use the pinned Diffusers environment from the DiT recipe above:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-vae
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-transformer \
  --no-default-features --lib qwen::image2_1::vae::tests -- \
  --include-ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,image-io,ggml \
  --lib qwen::image2_1::vae::tests -- \
  --include-ignored --nocapture --test-threads=1
```

The generator calls `AutoencoderKLQwenImage21` from Diffusers
`d9586a3dc62cce5091bdb7cff981d725f4a6dfe5` with locally seeded weights. It saves
the initial F32 component and independently casts the upstream model to BF16.
Preparation checks compare all 128 prepared decoder tensors against those
BF16 weights, then compare decoded output and resident bytes with the BF16
component on each backend. They also check source-dtype rejection and
destination no-overwrite behavior. Shared exporter tests cover bounded
conversion, aliases, metadata, tails, scalar/empty tensors and rejected state:

```sh
cargo test --release --locked -p clumsy-nn --no-default-features --features ggml \
  --test streamed_export -- --include-ignored --nocapture --test-threads=1
```

The full decoder fixture reduces the base width to eight while retaining all
five stages, three residual blocks per up stage, 64 latent channels, original
channel statistics, temporal shortcut flags and four output channels. Latent
grids 2x4 and 3x2 produce 32x64 and 48x32 RGBA outputs. Each case records 117
fields, including the input, every convolution/norm/residual/upsampling boundary,
the unclamped output and both range conversions.

Separate actual upstream attention modules retain the original 1152-channel
single head at 2x3 and 5x17 spatial grids. Primitive references cover zero and
near-zero channel norms and channel/pixel rearrangements at every shortcut
ratio. An exact binary convolution fixture distinguishes CPU bias-before-cast
from the CUDA/HIP convolution-output-cast-before-bias boundary. Its scalar
expectation remains exact, independently of the model reference budget. Query
chunk tests keep every key and compare chunked/unchunked execution under their
separate consistency contract. Other
checks cover strided inputs, shape/dtype/device/score-budget rejection,
loading admission, decoder-only materialization, cancellation cleanup, retry
and output ownership after model release.

The generator downloads only the original VAE configuration and licenses at
model revision `d26bb61231c349cf6b7896fa83353113880e1ba3`. Reference metadata
records Torch/Diffusers revisions, execution device and actual selected ATen
attention operators. The full reference uses ordinary upstream execution;
the exact convolution/bias boundary probe is reported separately.

The exact primitive checks pass on CPU, CUDA and HIP with the corrected dtype
adapter. CPU preserves F32 convolution and bias before BF16 narrowing. CUDA/HIP
materialize the BF16 convolution result before bias addition. The same
convolution and add algorithms are shared across backends.

Full decoder and wide-attention reference comparisons use the
[shared BF16/F32 policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
Full decoder and encoder references fail the nominal-tail budget at later
convolutions on CUDA and HIP. The wide encoder passes its independent reference
stages but fails the separate query-chunk consistency check on both GPUs.
Compare the same implementation with different query chunk sizes (for example,
85 rows versus four) against its own bound, not the independent-reference
allowance. See [first failures and counts](../../MANUAL_TESTS.md#current-bounded-qualification).

The [decoder guide](../../../docs/src/models/image-decoding.md) describes the API and
the `qwen_image_decode` preparation and RGBA PNG example. Original F32 components
require explicit preparation; native prepared artifacts and BF16 component
directories use the same dense BF16 resident loader. The
matrix-only GGML Q8_0 exporter does not encode these convolution tensors.
These seeded checks do not qualify trained image quality, full-resolution
performance/memory, tiling, encoding, video or end-to-end serving.
See [native HIP coverage](../../MANUAL_TESTS.md#native-hip-non-text-checks) for its separate checks.

## Qwen-Image 2.1 component residency

`qwen_image21_pipeline` composes the existing Qwen3-VL, Image 2.1 DiT, scheduler
and VAE fixtures. Generate the Qwen3-VL family with its
[own recipe](qwen3_vl.md#qwen3-vl-text-conditioning) and the other three using the instructions
above; no separate checkpoint download or reference generator is needed for
these ownership checks.

```sh
cargo test --release --locked -p clumsy-transformer --no-default-features \
  --test qwen_image21_pipeline cpu_pipeline -- \
  --ignored --skip reference:: --nocapture --test-threads=1
```

For dense and GGML Q8_0 projection composition on CPU and CUDA, use the
[CUDA setup](../../../docs/src/backends/cuda.md), select `CLUMSY_DEVICE=cuda`, and run:

```sh
cargo test --release --locked -p clumsy-transformer --no-default-features \
  --features built-in,cuda,cublaslt,image-io,ggml --test qwen_image21_pipeline \
  -- --ignored --skip reference:: --nocapture --test-threads=1
```

The same-device direct component sequence is the composition oracle. The prompt
`A red cube.` produces 12 retained text rows; two cached denoising steps consume
the existing `[64,2,4]` latent bits and feed the decoder directly. Both paths
must produce identical BF16 RGBA bytes. Q8_0 exports encode the seven supported
projections in each of the two encoder and two DiT blocks; the admission bundles
must retain their actual 34-byte/32-value payloads. VAE weights remain dense.

Lifecycle checks cover phase ordering, request backing sizes, rejection of
in-memory checkpoints before forking, pre-payload denial of a later phase,
early validation, observer failure at every boundary,
cancellation during partial loading and each execution phase, and retry using
the same owner. Native checks observe live pool bytes after component release
and after request cleanup. They do not require reserved pool bytes to decrease.

These are orchestration checks over seeded components, not a new whole-pipeline
Diffusers reference or trained image-quality qualification. Existing strict
component comparisons and their recorded numerical gaps are unchanged. The
[pipeline guide](../../../docs/src/models/image-pipeline.md) explains workspace
declarations, captured sources, cancellation and the runnable RGBA PNG example.

## Qwen-Image 2.1 stock GGUF layouts

`qwen_image21_stock` uses the same four generated component families as the
residency checks above. It creates temporary small GGUF archives with stock
Qwen3-VL names and prefixed/fused Image 2.1 DiT names; it downloads no trained
weights and removes its temporary archives on completion.

The `stock_gguf_lora` tests need only the generated `qwen3_vl` text checkpoint and
`qwen_image21_dit` transformer and velocity inputs, not processor or VAE assets.
They train a text attention output adapter on conditioning. The velocity cases
target each half of a fused DiT gate/up projection and the F32 final scale
projection. Each case checks that only the
selected A/B factors are trainable, exercises two updates, restores frozen
inference output by zeroing B, and rejects full-base GGUF training.

```sh
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features ggml --test qwen_image21_stock stock_gguf_lora \
  -- --ignored --nocapture --test-threads=1
```

For CUDA, add `cuda` to the features and select `CLUMSY_DEVICE=cuda`.
Run both `stock_gguf_lora_velocity` and `stock_gguf_lora_conditioning` with
normal dispatch. Eligible frozen GGUF projections use packed kernels; other
products fall back individually. A fallback warning is not required for either
test to pass.

To check selective full-rank QAT instead, run `stock_gguf_qat_velocity` in the
same test target with `--ignored --exact`. It uses the generated DiT weights and
CPU reference inputs, updates only the packed `proj_out` projection against a
fixed flow target, then compares the post-update BF16 velocity with both the
standalone weights and a single replacement over the original GGUF.

To check the frozen components and pipeline:

```sh
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features image-io,ggml \
  --test qwen_image21_stock cpu_stock -- \
  --ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,image-io,ggml \
  --test qwen_image21_stock cuda_stock -- \
  --ignored --nocapture --test-threads=1
```

The independent native components use identical quantized projection values and
the decoded packed embedding values. Every observed encoder and DiT boundary
must match exactly. The fixture exercises first/last/repeated embedding IDs,
F32 affine storage rounded to BF16, packed timestep/modulation/output projections,
and fused `[gate; up]` binding. It checks packed placement membership, rejects
inconsistent encoder rotary metadata, and confirms that no fused parent is
materialized as an extra resident tensor.

The pipeline opens config-only directories with separate GGUF encoder/DiT and
BF16 VAE files, before any payload is read. Two steps produce `[4,32,64]` RGBA
while the observer requires one live heavy component and three ordered
loads/releases. CPU and CUDA exercise the same adapter path. These checks cover
source resolution, physical representation and execution boundaries; they do
not establish trained-checkpoint quality, a whole-model upstream parity result,
full-resolution capacity or throughput. Native HIP has separate
[coverage and limits](../../MANUAL_TESTS.md#native-hip-non-text-checks). The reference limits below
remain unchanged.

## Qwen-Image 2.1 full pipeline reference

Use the pinned Diffusers installation from the DiT recipe and the image
dependencies from the processor recipe. The preparation command ensures the
compatible seeded components exist, then regenerates the combined references
on CPU and available CUDA. It downloads no trained checkpoint:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py qwen-image21-pipeline
CLUMSY_DEVICE=cpu cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features image-io,fastrace --test qwen_image21_pipeline \
  reference::cpu_pipeline_reference_diagnostics -- --ignored --nocapture --test-threads=1

source tools/cuda-env.sh
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --release --locked -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,image-io,ggml \
  --test qwen_image21_pipeline reference:: -- --ignored --nocapture --test-threads=1
```

The generator invokes the actual pinned `QwenImage21Pipeline.__call__` with
`A red cube.`, 40 original-profile steps, prefix caching, no CFG, and the
existing BF16 `[64,2,4]` initial latent bits. It supplies packed latents and
verifies the first DiT input is unchanged. Observation-only hooks and the
public step callback save 87 tensors: the initial input, conditioning, all
velocities and samples, decoder boundaries and actual returned RGBA. The
upstream `output_type="pt"` result is BF16 `[1,4,32,64]`; the saved sample removes
only the batch dimension to give `[4,32,64]`. No cast or reimplemented
postprocessing creates the answer. Metadata records the actual
device, versions, attention operators, token IDs and schedule.

Clumsy's public component APIs provide corresponding observations. The test
checks exact tokens and schedules, BF16 shapes, finite values and RGBA range.
Every public 40-step `Pipeline` result must also match the observed component
sequence byte for byte. Replaying the saved upstream velocities through Euler
checks every update exactly. Same-input DiT and VAE replays separate local
operator differences from drift already present in conditioning or latents.

Dense independent boundaries use the
[shared BF16/F32 policy](../../../docs/src/development/testing.md#non-text-bf16-and-f32-references).
Exact public/component composition and recorded-velocity Euler assertions remain
separate. Complete diagnostics execute every stage but do not qualify a tensor
whose nominal-tail count, hard element limit or relative-L2 budget fails.

The CUDA and HIP references first fail at `decoder.conv_out` after 40 passing
latent updates. Both exceed the nominal-tail and hard element limits despite
relative L2 below 1%. See the [per-backend measurements](../../MANUAL_TESTS.md#current-bounded-qualification).

Q8_0 diagnostics encode 14 encoder and 14 DiT projection matrices, preserve a
dense BF16 VAE, and check actual encoded admission metadata. They compare both
against dense HF and against local dense execution. The HF comparison includes
quantization and execution differences; neither comparison is a same-weight
Q8_0 Torch parity check.

Both dense and Q8_0 public pipelines match their corresponding local component
sequence for all 16,384 returned RGBA bytes on CPU and CUDA.

This is a tiny seeded full-call reference. Trained image quality, full model
capacity, full-resolution execution, performance, CFG, image editing,
Turbo and serving remain outside its qualification scope. Native HIP has
separate [coverage and limits](../../MANUAL_TESTS.md#native-hip-non-text-checks).
