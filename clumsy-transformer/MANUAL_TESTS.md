# Transformer manual tests

This file holds the recipes that architectures share: decoder and KV state, the reference
environments, text and GGUF fixtures, image input and the cross-architecture qualification lists.
Recipes for one architecture live in that architecture's file, named after its source module:

| Architecture | Recipes |
| --- | --- |
| Qwen3.5 | [qwen/qwen3_5.md](manual-tests/qwen/qwen3_5.md) |
| Qwen3 embeddings | [qwen/qwen3_embedding.md](manual-tests/qwen/qwen3_embedding.md) |
| Qwen3-ASR | [qwen/qwen3_asr.md](manual-tests/qwen/qwen3_asr.md) |
| Qwen3-TTS and its codec | [qwen/qwen3_tts.md](manual-tests/qwen/qwen3_tts.md) |
| Qwen3-VL | [qwen/qwen3_vl.md](manual-tests/qwen/qwen3_vl.md) |
| Qwen-Image 2.1 | [qwen/image2_1.md](manual-tests/qwen/image2_1.md) |
| Whisper | [whisper.md](manual-tests/whisper.md) |
| Gemma 4 | [gemma/gemma4.md](manual-tests/gemma/gemma4.md) |
| SmolLM3 | [smollm/smollm3.md](manual-tests/smollm/smollm3.md) |

Each file mirrors the module's path under `src/`, for example `manual-tests/qwen/qwen3_asr.md` for
`src/qwen/qwen3_asr.rs`. A new architecture gets its own file, and its recipes go there even when they start
from a shared fixture: link back to the shared setup. A recipe whose output another architecture's check uses
stays with the architecture that produces it. Add a recipe here only when a second architecture needs it.

Shared sections such as [GGUF text](#gguf-text-geometry-and-chat) and [text fixtures](#text-fixtures) hold a
few paragraphs for one architecture, where the paragraph leans on the section's own setup or shares a test
with another architecture.

# Complete encoded KV checkpoints

Run the codec byte/parameter and backing-ownership checks, then the decoder
transaction/cursor suite. The generated-model checks reuse the SmolLM3,
Qwen3.5 and Gemma 4 checkpoints from the [text fixture recipe](#text-fixtures).

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-tensor --features ggml --lib encoded_checkpoint -- --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --lib decoder:: -- --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --test smollm3 encoded_cache_selection_budget_and_reset -- --ignored --exact --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --test auto detached_qwen_text_checkpoint -- --ignored --test-threads=1
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --features ggml --test auto shared_lanes_q8_storage_and_continuation -- --ignored --exact
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-tensor --features cuda,built-in,ggml --lib encoded_checkpoint -- --test-threads=1
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer --features cuda,built-in --test smollm3 encoded_cache_selection_budget_and_reset -- --ignored --exact --test-threads=1
```

The Auto Q8_0 check compares each text model's host-restored lane with an
uninterrupted lane using the same codec and token chunks. It checks packed byte
growth across two-token pages, including Gemma's sliding window and Qwen's
separate recurrent state. This is not a Q8_0-versus-BF16 quality comparison.

The suite covers exact partial-page codec bytes, altered TurboQuant-plan
rejection, retained root accounting, hybrid windows/recurrence, namespace
rejection, real later-group write failure and future-drop rollback, live sampler
and forced suffixes, partial UTF-8, prepared input/anchors, and mode boundaries.
FP8 token-equal but byte-different prefixes are reproduced using different append
schedules. Native runs require the selected device; HIP execution is a separate
qualification. These tests do not establish cross-stream overlap or automatic
HTTP transaction preemption.

## Compressed native replay

Use the generated SmolLM3 fixture from the reference recipes below. These cases
reuse its seeded weights and extend only its context configuration. Q8_0 and
TurboQuant K6/V4 compare native replay with independent eager execution of the
same codec, retaining the existing numerical tolerance.

```sh
source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
cargo test --locked --release -p clumsy-transformer \
  --features cuda,hip,cublaslt,fastrace,clumsy-tensor/dynamic --test auto \
  replay_crosses_attention_capacity -- --ignored --nocapture --test-threads=1
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
cargo test --locked --release -p clumsy-tensor \
  --features dynamic,ggml,cuda,hip,cublaslt,vendor-math,fastrace --lib \
  paged::tests::native_compressed_capacity_replay_remaps_pages \
  -- --ignored --exact --nocapture --test-threads=1
```

The model cases derive a real capacity boundary from the selected device,
alternate distinct live histories, and check capture/reuse counts, growth,
held outputs, lane reset and cache-format reset. The Tensor case asserts a
one-to-two split transition at D128 and remaps pages while reusing each graph.
It overwrites the old pages with different valid data, then compares outputs
and complete encoded planes exactly, including TurboQuant norms.

These recipes execute CUDA; the `hip` feature also checks host compilation.
Native HIP execution requires its own matching images and device selection.
Compression quality and workload performance require separate measurements.

## Trained-model KV profiling

Use a local trained SmolLM3 checkpoint for a matched four-format comparison.
The decode example consumes identical supplied token IDs for every format, with
resident weights, 16-token pages and context capacity equal to prompt plus decode
length. It measures the model path through greedy token readback; it does not
measure tokenization, language quality or HTTP serving.

```sh
source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' CLUMSY_KV_CACHE_TYPE=bf16 \
cargo run --locked --release -p clumsy-transformer \
  --features cuda,hip,cublaslt,fastrace,clumsy-tensor/dynamic \
  --example smollm3_decode -- /path/to/SmolLM3-3B replay 1 32 4 2048
```

For a separate diagnostic run, set `CLUMSY_TRACE_FILE=./decode.jsonl` to a
fresh path. Each `decode.step` span carries `repetition` and `step` and covers
append through token readback. Leave file tracing off for timing comparisons.

Repeat with `fp8`, `q8_0` and `turboquant:6:4`, keeping the other arguments fixed.
Use the same trained checkpoint and current native images, and reverse the format
order when confirming a timing difference. Use one CUDA image throughout:
[FP8 attention requires SM89 or later](../docs/src/tensors/paged-attention.md#scaled-fp8-attention).
Qwen and Gemma have different format and generated-token replay eligibility;
this supplied-token runner does not qualify their native replay performance.

JSON includes every step's timing and capture/replay deltas. The steady median
excludes repetition zero, each repetition's first step and all capture steps.
Use at least two repetitions to obtain warm medians. A capture-marked step
includes preparation, recording and actual execution, so its elapsed time is
not isolated graph-recording overhead. Prefill sends the entire prompt in one
append and synchronizes both ends; it excludes loading and persistent allocation.

`kv_allocated_bytes` reports persistent numerical cache backing, including codec
parameters and provisioned spare pages. `kv_capacity_blocks` and `kv_live_blocks`
distinguish allocated capacity from occupied pages. These fields exclude model
weights and temporary execution workspace; they are not total process VRAM.
Profile the built executable separately with Nsight Systems when locating costs,
and use runs outside the profiler for reported latency.

## Live host mode and background backup

The decoder CPU suite above covers shared-page accounting, external checkpoint
leases, hybrid recurrence/window state, sampler and forced-token cursors,
bounded service quanta, arrivals during pressure, and progress while a restore
is held. Native qualification uses the generated SmolLM3 and Qwen3.5 fixtures.
The live test compares a four-page pool with an eight-page reference, including
exact final encoded state and actual D2H/H2D movement.

```sh
source tools/cuda-env.sh --gpu 0
mkdir -p .agents/scratchpad/kv-04-host-backing
nvcc -x cu -cubin -arch=sm_89 clumsy-gpu-driver/tests/completion_kernel.cpp \
  -o .agents/scratchpad/kv-04-host-backing/completion-sm89.cubin
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
CLUMSY_GPU_COMPLETION=cooperative CLUMSY_KV_CACHE_TYPE=bf16 \
CLUMSY_COMPLETION_CUDA_IMAGE="$PWD/.agents/scratchpad/kv-04-host-backing/completion-sm89.cubin" \
cargo test --locked --release -p clumsy-transformer --features cuda,built-in \
  --lib decoder::generation::native_host_tests:: \
  -- --ignored --nocapture --test-threads=1
```

Select the actual CUDA architecture for
the completion cubin. The reset/cancellation fixture observes submitted DMA
behind an incomplete producer event before resetting or dropping its owner;
it requires cooperative completion. It then verifies stale-publication rejection,
source-pin retirement and final native-context release.

`HOST_POLICY` rows report a warmed Pressure/Early/Early/Pressure comparison for
one returning and one one-off retained context. They include foreground TTFT,
token gaps, explicit eviction/restore delay, used and unused backup bytes, and
peak host/job/staging occupancy. These KiB-sized fixtures qualify ownership and
foreground interference; they do not establish full-model throughput gains.
Use `--test multimodal cuda_projected_images -- --ignored --exact --test-threads=1`
with the same CUDA features to qualify projected-feature upload and both live
and detached Qwen3.5/Gemma4 checkpoint continuations.

# Reference fixtures

## Managed disk KV

The decoder suite includes file-backed exact restore, bounded staging, worker
fallback, required-source capacity, publication/read failures, cancellation,
shared prefix copies and nested-fork/window accounting. The disk tests use
task-owned temporary directories under `target/kv-disk-tests`. The Linux
`/dev/full` case exercises a real ENOSPC result without filling the filesystem.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --lib decoder:: -- --test-threads=1
source tools/cuda-env.sh --gpu 0
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE=cuda cargo test --locked --release \
  -p clumsy-transformer --features cuda,fastrace \
  --lib decoder::disk::tests::disk_context_larger_than_staging_native \
  -- --ignored --nocapture --test-threads=1
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE=cuda cargo test --locked --release \
  -p clumsy-transformer --features cuda,fastrace \
  --lib decoder::generation::native_host_tests::disk_early_and_pressure_report_returning_and_one_off_costs \
  -- --ignored --exact --nocapture
```

The native range filter selects both automatic native I/O and an explicitly
forced Poll-worker fallback. Both compare exact final encoded history and
recurrence for a 16 MiB checkpoint using an 8 MiB staging arena. Report actual
route counters, staging occupancy and any unsupported backend separately.
The policy test requires the generated SmolLM3 fixture and emits warmed
Pressure/Early/Early/Pressure rows for returning and one-off contexts. These
rows measure bounded foreground interference and ownership, not large-model or
cold-SSD throughput.

For a CUDA/I/O timeline, build the focused test first and obtain its executable
from Cargo's `--message-format=json` artifact record. Run that executable under
`nsys profile --trace=cuda,osrt --osrt-file-access=true --sample=none
--cpuctxsw=none`, selecting the native fallback test with `--ignored --exact`.
CUDA activity and worker pread/pwrite intervals share the profiler's timeline.
Caller-wait fastrace spans alone do not establish GPU/I/O overlap. Native
io_uring route counters establish actual fixed operation use; they do not show
SSD media busy intervals. See the [profiling guide](../docs/src/development/profiling.md).

## Shared resident KV capacity

The decoder unit tests use small CPU models for byte/page rounding, admission,
prefix sharing, private tails, bounded work, retained resumes and transactional
FP8 updates. The Auto test uses the existing generated SmolLM3 fixture and
compares a three-page shared pool with independent generation, including a
typed impossible-request rejection followed by successful queued work.

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --lib decoder::
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --test decoder_state
CLUMSY_DEVICE_LOCK=wait CLUMSY_DEVICE='cuda(0)' \
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,built-in --test auto shared_byte_budget_matches_independent_generation \
  -- --ignored --nocapture --test-threads=1
```

The native case performs no downloads. Use the same test on CPU by changing the
device and omitting native features. Transfer-specific cases explicitly select
`CacheMode::Host` or configured `Disk`; ordinary resident generation forbids
extra KV preservation.

## Numerical reference policy

Non-text floating comparisons use the
[shared BF16/F32 policy](../docs/src/development/testing.md#non-text-bf16-and-f32-references).
BF16 reference acceptance requires the bounded nominal-tail count, hard element
limit and tensor relative-L2 limit. Genuine F32 comparisons, CPU perplexity
gates, exact contracts and same-implementation consistency checks retain their
separate rules. The explicitly declared BF16-derived F32 Gemma pool uses its
source-precision budget without casting the measured values.

Reports distinguish nominal `outside` count, `allowed_outliers` and
`hard_outside`, and include maximum absolute error, relative L2 and the worst
indexed actual/reference/error/nominal/hard values. `PASS(bounded_tail)` makes
accepted nominal overruns visible.

A test named `strict` enforces its current comparison policy; it does not imply
bit-identical independent floating outputs. Diagnostic completion is not a
qualification pass. Historical counts below were measured with the former
BF16 element gate and must not be presented as results under the current policy.

## Sparse initial-prefill integration

`tests/sparse_prefill_native.rs` checks the bounded SmolLM3 owner binding through
real Auto loading, explicit preparation and ordinary generator execution. Its
deterministic one-layer Q8_0 fixture uses the existing GGUF inference weight
policy with explicit configuration and canonical names; it does not qualify a
trained checkpoint or automatic SmolLM3 GGUF architecture detection.

With current CUDA GGML, NN and pointwise/indexing images supplied:

```sh
CLUMSY_DEVICE='cuda(0)' CLUMSY_DEVICE_LOCK=wait \
CLUMSY_DEVICE_LOCK_PATH=/tmp/clumsy-cuda-0.lock \
CLUMSY_KERNEL_IMAGES=/absolute/path/to/images \
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features cuda,ggml,fastrace --test sparse_prefill_native cuda_sparse_prefill \
  -- --exact --ignored --nocapture --test-threads=1
```

Unset `CLUMSY_KERNEL_AUTOTUNE_CACHE_DIR` for this isolated check. The test clears
the live packed-recipe cache, prepares 32 and 512 tokens, then requires genuine
prediction at 100 tokens for all seven concrete projections with no serving
tuning timers or measurements. It compares changed-input and continued-KV logits
to the same-device heuristic path using the unchanged `3e-5` absolute/relative
consistency gate, checks ragged fallback and explicit bypass, and promotes an
explicitly measured 100-token call to exact reuse. Printed recipe choices and
generator timings distinguish heuristic, prediction and actual-shape search.
The timed interval covers uncached local generator execution through its first
emitted token, including readback and request cleanup; it is not HTTP/SSE TTFT.
Preparation/search time is excluded from the serving samples. Heuristic and
predicted samples alternate; actual-shape samples run afterward and are a
separate reference, not a controlled small-percentage comparison. These
initialized fixture timings do not establish trained-model throughput or
upstream parity.

The `hip_sparse_prefill` entry point has the same contract and requires the
corresponding HIP feature, device, lock and images. CPU
`--features ggml,fastrace --test sparse_prefill` checks shared preparation/serving
scope and excluded routes without qualifying native prediction.

## Current bounded qualification

With the current BF16 policy and corrected GPU convolution/bias boundary, the
selected test outcomes are:

| Selected suite | CPU passed / run | CUDA passed / run | HIP passed / run |
| --- | ---: | ---: | ---: |
| Image references and contracts | 17 / 17 | 15 / 21 | 13 / 21 |
| Audio references and contracts | 6 / 6 | 7 / 10 | 8 / 11 |

The selected sets differ by backend. These are test outcomes, not counts of
independently qualified models. CPU wrappers can print diagnostic tensor
differences while passing their retained perplexity contract. The nine policy
contract tests pass; the exact encoder and decoder VAE primitive tests also pass
on each of CPU, CUDA and HIP.

On both GPUs, the seeded ASR, CustomVoice, VoiceDesign/Base and BF16 speaker
reference tests pass. F32 speaker/frontend checks pass under their unchanged
gate. Complete seeded Qwen3-VL conditioning/visual, DiT including single- and
multiple-reference editing, wide-prefix cache, 40-step cached/uncached denoising
and Euler reference tests pass.

Read the following results against the [reference budgets](../docs/src/development/testing.md#non-text-bf16-and-f32-references).
Passing relative L2 alone does not clear either the nominal-tail or the hard
element limit. Exact speech codes and same-implementation comparisons have
their own gates.

| Surface | Current result |
| --- | --- |
| Full VAE encoder and decoder | On both GPUs the encoder first fails at `encoder.down_blocks.4.resnets.0.conv2` and the decoder at `decoder.up_blocks.0.resnets.1.conv2`. Each has 2 nominal overruns in 512 values (1 allowed) despite relative L2 below 1%. |
| Wide VAE encoder | Independent stages pass. Same-implementation query-chunk consistency fails at 12 of 65,280 coordinates on CUDA and 29 of 65,280 on HIP. |
| Full seeded image pipeline, CUDA | After 40 updates, `decoder.conv_out` first fails: 139 nominal overruns in 8,192 values (8 allowed), 3 hard failures, 0.906073% relative L2. |
| Full seeded image pipeline, HIP | Same boundary: 126 nominal overruns in 8,192 values (8 allowed), 3 hard failures, 0.894518% relative L2. |
| One-/multiple-reference edit pipeline | Both GPUs fail at the first VAE posterior mode: 8 nominal overruns in 1,536 values (1 allowed), no hard failures, 0.765617% relative L2. |
| Gemma vision | CUDA passes. HIP pool comparisons pass, but ordinary/standardized prefill logits fail with 1.061070% / 1.003247% relative L2, plus local-budget failures. |
| Trained ASR | Each GPU fails 9 audio, embedding and teacher-logit stages across 3 cases. HIP English projected audio reaches 2.363188% relative L2 (1% limit). Teacher logits still fail with saved HF audio. Trained CPU qualification is unrun. |
| Trained CustomVoice, CUDA/HIP | Both lack `projected_input` in the independent predictor trace. HIP also fails at `conditioned_talker` with 1.821210% relative L2. |
| Stock CustomVoice, CPU | 10 of 15 saved perplexity cases exceed the 1% gate. Relative changes range from −4.58% to +14.60%. |
| Trained speaker | On both GPUs `samples_1280.blocks.2.tdnn2.conv` fails first: 3 nominal overruns in 2,560 values (2 allowed). Later stages also fail. |
| Trained vision references | Complete reference payloads were unavailable; numerical qualification remains unrun. |

These results do not establish trained image/voice quality or PyTorch ROCm
parity. A passing reference test can retain separately labeled consistency
diagnostics; a diagnostic line is not an enforcing wrapper pass. Exact
functional and lifecycle checks keep their own contracts.

For the [stock F32 codec](manual-tests/qwen/qwen3_tts.md#qwen3-tts-codec-f32),
all 7,680 final PCM samples in the one- and three-frame cases pass on CPU and
CUDA. Both strict tests still fail on intermediates. These counts describe
those two backends only; the HIP test is also manual-only.

| Backend | Failing stages / 344 observations | Element mismatches / 28,845,578 elements | Largest final PCM error |
| --- | ---: | ---: | ---: |
| CPU | 39 | 68,703 | `6.050e-6` |
| CUDA | 30 | 56,274 | `6.229e-6` |

For [CustomVoice](manual-tests/qwen/qwen3_tts.md#qwen3-tts-customvoice-and-synthesis),
the identical-input predictor diagnostic found differences in 18 of 1,024
BF16 values at layer 0 post-attention RMSNorm after matching inputs,
projections and attention. A one-warp shape control matched. This rounding
diagnostic predates the current policy and is not a qualification result.

## Manual-only failing qualifications

Known failing qualifications have both their test registration and `ignore`
attributes commented out. Their implementations, assertions and backend feature
guards remain compiled, with a specific reason beside each entry point. Neither
`--ignored` nor `--include-ignored` can select them. The recorded results above
remain failures; automatic suite completion does not supersede those limits.

The following 36 entry points are manual-only. Backend-prefixed names below
refer to separate functions, not libtest wildcard syntax.

| Owner | Manual entry points | Reason |
| --- | --- | --- |
| [VAE decoder](src/qwen/image2_1/vae/tests.rs) | `cuda_decoder_strict`, `hip_decoder_strict` | Later convolutions exceed the BF16 nominal-tail budget. |
| [VAE encoder](src/qwen/image2_1/vae/encoder/tests.rs) | `cuda_encoder_reference_strict`, `hip_encoder_reference_strict` | Later convolutions exceed the BF16 nominal-tail budget. |
| [Wide VAE encoder](src/qwen/image2_1/vae/encoder/tests.rs) | `cuda_encoder_attention_strict`, `hip_encoder_attention_strict` | Independent references pass, but query-chunk consistency fails its separate tolerance. |
| [Image generation](tests/qwen_image21_pipeline/reference.rs) | `reference::cuda_pipeline_reference_strict`, `reference::hip_pipeline_reference_strict` | `decoder.conv_out` exceeds tail and hard limits after the 40 latent updates pass. |
| [Image editing](tests/qwen_image21_edit_pipeline.rs) | `cuda_edit_pipeline_composition_and_reference`, `hip_edit_pipeline_composition_and_reference`, `cuda_multiple_edit_pipeline_composition_and_reference`, `hip_multiple_edit_pipeline_composition_and_reference` | The first reference's VAE posterior exceeds the nominal-tail budget. |
| [Gemma vision](tests/vision.rs) | `hip_gemma_vision`, `hip_gemma_standardized_vision` | Conditioned logits exceed relative-L2 and hard limits; pooled features pass. |
| [Gemma image training](tests/gemma_image_training.rs) | `cuda_image_answer_reference` | The pinned image gives 1.398% logit relative L2 (1% limit); 89 of 92 gradients miss the stock HF CUDA budget. |
| [Trained ASR](tests/qwen3_asr.rs) | `pretrained_native_boundaries_strict` | CUDA/HIP audio, embedding and teacher-logit boundaries exceed the BF16 budget. |
| [Trained speaker](tests/qwen3_tts_speaker.rs) | `cuda_stock_speaker_bf16_reference_strict`, `hip_stock_speaker_bf16_reference_strict` | Later trained stages fail, beginning at `samples_1280.blocks.2.tdnn2.conv`. |
| [Trained CustomVoice](tests/qwen3_tts_custom_voice.rs) | `cuda_stock_custom_voice_reference_strict`, `hip_stock_custom_voice_reference_strict`, `cpu_stock_custom_voice_reference_perplexity` | GPU predictor traces lack `projected_input`; HIP also has numerical drift. The recorded CPU cases exceed the unchanged 1% perplexity allowance. |
| [Stock greedy codes](tests/qwen3_tts_custom_voice.rs) | `hip_stock_greedy_generation` | Exact speech codes differ at frame 1/codebook 13. The short CUDA greedy check passes and stays registered. |
| [Stock synthesis](tests/qwen3_tts_synthesis.rs) | `cuda_stock_synthesis`, `hip_stock_synthesis` | Exact full-utterance speech codes diverge before PCM comparison. The CUDA run first differs at frame 13/codebook 10. |
| [Stock codec](tests/qwen3_tts_codec.rs) | `cpu_stock_codec_reference_strict`, `cuda_stock_codec_reference_strict`, `hip_stock_codec_reference_strict` | Trained vocoder intermediates exceed the unchanged F32 gate. |
| [Whisper frontend](src/whisper/frontend/tests.rs) and [enforcing diagnostics](src/whisper/frontend/tests/diagnostics.rs) | `hf_frontend_cpu`, `hf_frontend_cuda`, `hf_frontend_hip`, `diagnostics::hf_frontend_cpu_diagnostics`, `diagnostics::hf_frontend_cuda_diagnostics` | FFT/log-mel differences exceed F32 limits. These two diagnostic functions also enforce zero mismatches. |
| [Trained Whisper](tests/whisper_transcription.rs) | `trained_cpu_reference`, `trained_cpu_decoder_with_reference_encoder`, `trained_hip_reference` | Teacher logits exceed the F32 gate, including the CPU control with saved reference encoder output. |
| [Sampling processors](src/qwen/qwen3_tts/generator/sampling.rs) | `actual_hf_probability_processors` | F32 cumulative-probability rounding changes the exact top-p mask at `p_boundary_below`. |

Passing seeded and structural checks remain registered. The separate
`cuda_encoder_attention_reference_strict` and
`hip_encoder_attention_reference_strict` enforce the passing wide-encoder donor
comparisons; query-chunk differences remain diagnostic there and enforcing in
the manual combined checks. Existing manual-only CPU VAE and decoder query-chunk
checks retain their earlier status. Missing trained-image reference payloads
remain unrun coverage, not recorded numerical failures.

To run one manual qualification, restore only that function's commented test and
ignore attributes, prepare its fixtures and backend as its recipe describes, here or in the
[architecture's file](#transformer-manual-tests), then use
an exact filter. For example, after the [HIP setup](#native-hip-non-text-checks)
and re-enabling `hip_gemma_vision`:

```sh
CLUMSY_DEVICE='hip(0)' CLUMSY_DEVICE_LOCK=wait \
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features built-in,ggml,hipblaslt --test vision \
  hip_gemma_vision -- --ignored --exact --nocapture --test-threads=1
```

Confirm that one test ran; a zero-test result is not verification. Comment both
attributes out again after the focused run. The same re-enable step applies to
every command that names an entry in this table, here and in the architecture files.

## Native HIP non-text checks

The HIP wrappers select native AMD execution while consuming the existing
independent reference files. A reference suffix such as `cuda` identifies the
PyTorch donor, not the native device. Keep the saved inputs, dtypes, operation
order and the selected comparison policy; do not replace reference tensors with
native outputs.
The bounded HIP checks use an RX 9070 XT (`gfx1201`, wave32), ROCm 7.2.4 and
hipBLASLt. See [HIP setup](../docs/src/backends/hip.md) for the matching compiler,
headers and runtime.

From the workspace root, prepare the complete model image bundle:

```sh
cargo xtask amdgpu --gfx gfx1201 --wave 32 \
  --all-families --ggml --vendor-math

export CLUMSY_DEVICE='hip(0)'
export CLUMSY_DEVICE_LOCK=wait
export CLUMSY_DEVICE_LOCK_PATH=/tmp/clumsy-hip-0.lock
export CLUMSY_KERNEL_IMAGES="$PWD/target/kernels/vendor-math/images"
```

Use the same absolute lock path for this physical GPU across checkouts. Native
device creation acquires it; do not also wrap the native command in `flock`.
`hipblaslt` includes the host `hip` feature. Q8 composition requires both the
host `ggml` feature and the separate GGML image family. Model execution uses
`CLUMSY_KERNEL_IMAGES`; `CLUMSY_TEST_KERNEL_IMAGES` belongs to benchmark runners.

Prepare the seeded fixtures and optional trained references described in the
[architecture files](#transformer-manual-tests) before running the full batch. Environment-variable
paths must be absolute because Cargo starts tests in the package directory.
The full batch needs these additional prepared roots:

| Family | Reference and checkpoint variables |
| --- | --- |
| Speaker | `CLUMSY_TTS_SPEAKER_F32_REFERENCE`, `CLUMSY_TTS_SPEAKER_BF16_REFERENCE`, `CLUMSY_TTS_SPEAKER_REFERENCE`, `CLUMSY_TTS_SPEAKER_CHECKPOINT` |
| VoiceDesign/Base | `CLUMSY_TTS_VOICES_REFERENCE`, containing both model kinds and the complete traced Base cases |
| CustomVoice | `CLUMSY_TTS_CUSTOM_VOICE_REFERENCE`, `CLUMSY_TTS_CUSTOM_VOICE_CHECKPOINT` |
| Codec | `CLUMSY_TTS_CODEC_REFERENCE`, `CLUMSY_TTS_CODEC_CHECKPOINT` |
| Synthesis | `CLUMSY_TTS_SYNTHESIS_REFERENCE`, with locally resolvable model paths |
| Whisper | `CLUMSY_WHISPER_REFERENCE`, `CLUMSY_WHISPER_CHECKPOINT` |

```sh
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features built-in,ggml,hf-hub,hipblaslt,image-io --no-fail-fast \
  --lib --test image_processors --test vision --test multimodal \
  --test qwen3_vl --test qwen3_vl_visual \
  --test qwen_image21_dit --test qwen_image21_edit_dit \
  --test qwen_image21_pipeline --test qwen_image21_edit_pipeline \
  --test qwen_image21_scheduler --test qwen_image21_stock \
  --test whisper_model --test whisper_transcription \
  --test qwen3_tts_custom_voice --test qwen3_tts_codec \
  --test qwen3_tts_speaker --test qwen3_tts_synthesis --test qwen3_tts_voices \
  hip_ -- --ignored --nocapture --test-threads=1 \
  --skip component_ownership_causality_limits_and_admission

# Manual qualification: first re-enable hf_frontend_hip as described above.
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features built-in,ggml,hf-hub,hipblaslt,image-io \
  --lib whisper::frontend::tests::hf_frontend_hip \
  -- --ignored --exact --nocapture --test-threads=1
```

Libtest uses substring filters. `hip_` selects nested `reference::hip_...`,
`lifecycle::hip_...` among registered tests. Known failing entry points are absent
from that batch. The terminal `_hip` in `hf_frontend_hip` also misses the filter;
after deliberately re-enabling it, use the separate exact command. The explicit skip excludes
an existing CPU-only ownership test whose name also happens to contain `hip_`.
Do not globally skip `hip_stock`: the image stock-layout tests use tiny seeded
GGUF fixtures and belong in component coverage. If trained TTS assets are absent,
select its targets separately with `--skip hip_stock` and mark stock checks unrun.

The library batch covers the image prefix cache and VAE encoder/decoder.
Tests named `*_diagnostics` retain their diagnostic contract, including longer
Qwen3-VL/DiT inputs, VAE attention and complete image generation/edit references.
Composition and GGUF-loader equivalence compare same-device paths; they do not
establish trained quality or whole-model donor parity. Existing strict tests can
return nonzero, and `--no-fail-fast` allows the remaining targets to execute.
Keep each failed gate visible. The CPU BF16 perplexity allowance does not apply
to HIP. Manual-only and diagnostic-only full/wide cases require their own
explicit qualification.

### ASR and trained image checks

Qwen3-ASR uses generic device-selected tests without a `hip_` prefix. Prepare
`CLUMSY_QWEN3_ASR_FRONTEND` and `CLUMSY_QWEN3_ASR_FIXTURE` as the
[Qwen3-ASR recipe](manual-tests/qwen/qwen3_asr.md#qwen3-asr) describes:

```sh
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features built-in,ggml,hf-hub,hipblaslt,image-io --test qwen3_asr \
  -- --ignored --skip cpu_model_reference --nocapture --test-threads=1
```

This includes native frontend, model, cache/window isolation, admission/retry
and trained speech checks, plus a host-only prompt comparison. Add
`--skip pretrained_` only when trained inputs are unavailable. Exact output
tokens/text/language/EOS and strict encoder/logit comparisons are separate tests.

Trained Qwen3.5/Gemma numerical checks also use the selected device. For each
model, set `CLUMSY_IMAGE_MODEL` and `CLUMSY_IMAGE_REFERENCE` as in the ordinary
image-model section. Check the actual reference payload, not just its directory:

```sh
(
python3 - <<'PY' || exit
import json, os
from pathlib import Path
root = Path(os.environ["CLUMSY_IMAGE_REFERENCE"])
assert root.is_absolute(), "use an absolute reference root"
reference = json.loads((root / "reference.json").read_text())
assert (root / reference["tensor_file"]).is_file(), "missing reference tensor payload"
for case in reference["cases"]:
    assert (root / case["rgb_file"]).is_file(), "missing reference RGB input"
PY

cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features built-in,ggml,hf-hub,hipblaslt,image-io --test image_pretrained \
  ordinary_real_checkpoint_still_images -- --ignored --exact --nocapture --test-threads=1
)
```

Run the comparison only after its preflight succeeds. Missing tensor payloads
make it unavailable; they are not native numerical failures. Trained HTTP image
chat and cached follow-ups are separate functional checks described in the
[inference manual](../clumsy-inference/MANUAL_TESTS.md).

### Bounded HIP qualification

The following is the **historical coverage before the BF16 policy and GPU
convolution/bias boundary update**. Functional observations remain tied to those
runs. These old BF16 failure labels are superseded by the
[current bounded qualification](#current-bounded-qualification) where rerun;
F32 and discrete-output contracts have not changed.

| Family | Executed native scope | Limit recorded in those runs |
| --- | --- | --- |
| Qwen3-ASR | Selected English/Mandarin tokens, text, language and EOS; frontend, cache/window and admission/retry pass | Seeded decoder and trained projected-audio/logit strict comparisons fail |
| Whisper | Seeded model and selected trained English transcript/tokens/EOS pass | Low-energy frontend bins and trained teacher-logit comparisons fail |
| CustomVoice | Seeded strict comparison and sampled trained speech pass | Stock conditioning/code comparisons fail; one greedy sample reaches the cap after speaking only its first word on both CUDA and HIP |
| VoiceDesign/Base | Trained preview, speaker preparation/save, WAV/PCM/SSE, restart reuse and selected sample transcripts pass; speech worker lifecycle checks pass | VoiceDesign/Base and BF16 speaker strict comparisons fail; broad voice quality remains unqualified |
| Qwen3.5/Gemma vision | Processors, projected decoding and both trained HTTP image/cached-follow-up checks execute | Seeded Gemma strict differences remain; complete trained reference payloads were unavailable for numerical comparison |
| Qwen-Image | Trained Q8 512-square generation at 40 steps and two-step reference editing produce the inspected red and blue cubes; cleanup passes | Two-step prompt-only generation is blurred; Qwen3-VL/DiT/cache strict differences and diagnostic VAE/full-graph limits remain |
| Codec | Seeded offline/streaming checks pass and trained speech uses the native codec | Trained intermediate strict comparisons fail; finite audio is not waveform parity |

These cases do not establish PyTorch ROCm parity or universal language, voice,
image-quality or performance coverage. PNG structure and visible content do not
prove the native tensor was finite before encoding. The ordinary image-model
export/reload and synthetic Whisper transcription ownership suites still use
CPU explicitly; their native HIP variants remain unverified.

## Optional image decoding

`image-io` is not enabled by default. Its ordinary tests need no Python, model
weights or GPU. They cover lossless RGB/alpha/grayscale conversion, JPEG/WebP EXIF
orientation, file input, malformed data and encoded/decoded size limits:

```sh
cargo test --locked --release -p clumsy-transformer --no-default-features \
  --features image-io --test image_io --test image_io_limits
```

## Native image processor checks

Use the [reference environment](../docs/src/development/testing.md#generated-binary-fixtures)
with Pillow 13.0.0 and torchvision 0.28.0 matching its Torch 2.13 wheel. For a
CUDA 13.0 reference environment, install the extra image dependencies with:

```sh
.venv-test-references/bin/python -m pip install 'Pillow==13.0.0'
.venv-test-references/bin/python -m pip install 'torchvision==0.28.0' \
  --index-url https://download.pytorch.org/whl/cu130
```

For a CPU Torch environment use the `/whl/cpu` index instead. The recipe itself
uses CPU RGB8 Torchvision as the canonical pixel contract, including when Clumsy
runs on CUDA. It downloads no weights and copies no processor implementation.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py image-processors
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test image_processors -- --include-ignored --nocapture
source tools/cuda-env.sh
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test image_processors -- --ignored cuda_reference --nocapture
```

The synthetic cases use asymmetric channel/spatial patterns, mixed sizes and
repeated sizes. They exercise up/down/identity resize, Qwen ties-to-even sizing,
temporal repetition and merge packing, checkpoint-style Qwen geometry, Gemma's
extreme-aspect branch, actual versus padded rows, XY order, normalization modes
and soft-token overrides. Patches compare at `atol=rtol=3e-5`; positions/grids
compare exactly. Each fixture checks rejection below its output-byte limit and
acceptance at that limit. Malformed assets and unsupported input geometry have
ordinary non-fixture tests. Prepared patch values are always F32,
even when the upstream all-transforms-disabled result is U8.

Shared filter/gradient checks are documented under
[antialiased bicubic](../docs/src/tensors/resizing.md#antialiased-bicubic).
These checks do not execute a vision tower or establish image understanding.

## Native vision encoder checks

Use the same reference environment and image dependencies as the processor
checks. The `vision` recipe creates tiny seeded Qwen3.5, Gemma4 E2B and
standardized Gemma4 checkpoints; no pretrained download or labeled image is
required. It invokes the actual Transformers 5.20.1 processors, towers,
projectors and conditional-generation wrappers. CPU answers are always generated;
CUDA answers are generated when a reference GPU is available.

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py vision
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features image-io --test vision \
  -- --include-ignored --test-threads=1 --nocapture
source tools/cuda-env.sh
# Point at the same cuBLASLt build used by the PyTorch reference environment.
export CLUMSY_CUBLASLT_LIBRARY=/path/to/reference/libcublasLt.so
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,image-io --test vision \
  -- --ignored cuda_ --test-threads=1 --nocapture
```

The non-square images have asymmetric color/spatial content. Both towers use
nontrivial normalization state; Qwen has nonzero biases, and Gemma has active
clipping, one F32 bound and an optional nonidentity standardization variant.
Saved module hooks cover patch projection, positions/rotary factors, every
block, pooling/merger and language features. Native independent boundaries use
the [shared BF16/F32 policy](../docs/src/development/testing.md#non-text-bf16-and-f32-references).
The Gemma pool is explicitly marked `Budget::Bf16DerivedReference`: the donor
rounds to BF16 before widening and scaling, so the test keeps its physical F32
dtype and uncast values while using the documented source-precision budget.
Other F32 observations retain the F32 gate. CPU BF16 intermediate/logit
differences remain diagnostics where the existing ≤1% relative perplexity gate
scores text targets. Full and cached prefill are compared exactly, and cached
text continuation is checked
against the upstream wrapper. Visual placeholder targets are excluded.

Current Qwen vision and projected-image checks pass on CUDA/HIP. Both Gemma
variants pass on CUDA. On HIP, the explicitly BF16-derived pool comparisons
pass, but the complete wrappers fail at prefill logits: relative L2 is
1.061070% for ordinary Gemma and 1.003247% for the standardized variant, with
additional local-budget failures. CPU wrappers pass their retained acceptance
rule while reporting tensor differences diagnostically. Trained vision
numerical checks remain unrun where complete reference payloads are missing.

The same tests check image isolation, separate-versus-packed calls, changed
pixel sensitivity, ignored Gemma padding, exact processor positions, invalid
prepared geometry/dtypes, tracked-input rejection, resident-weight admission and
released placement leases. With `image-io`, the first image also goes through lossless PNG
encode/decode before processing. This qualifies the library's pixel-to-decoder
path, not pretrained caption quality, vision quantization or performance.
Native HIP has separate [coverage and limits](#native-hip-non-text-checks).

The shared attention/LayerNorm checks have a separate, ordinary test target:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-tensor \
  --no-default-features --test vision_primitives
source tools/cuda-env.sh
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-tensor \
  --features cuda --test vision_primitives -- --test-threads=1
```

It includes rectangular forward/VJP references, BF16 affine LayerNorm with mixed
cotangents, multiple query tiles and single-query grouped/split attention. The
malformed-WebP allocation regression uses modest 1 MiB declared metadata lengths
at top level, in an ANMF subchunk and inside an ANMF payload. It observes
allocation requests, checking rejection without that allocation rather than
only the eventual decoding error. Valid WebP EXIF rotation and mirroring are
checked independently of the malformed cases.

## Ordinary image model loading and real checkpoints

The generated vision fixtures also exercise the normal loader, without requiring
chat assets to load an image model. They cover early geometry and token admission,
owner isolation, immutable feature reuse, full native export/reload, embedded
processor precedence and Gemma constant roles/storage dtypes:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features image-io --test image_model \
  -- --include-ignored --test-threads=1 --nocapture
```

For trained image qualification, use an existing local Qwen3.5-0.8B or causal
Gemma4 E2B checkpoint and the reference environment above. The reference script
opens the actual checkpoint processor, chat template and conditional-generation
wrapper. It neither downloads nor copies model weights. Set task-specific paths:

```sh
export CLUMSY_IMAGE_MODEL=/mnt/models/Qwen3.5-0.8B
export CLUMSY_IMAGE_REFERENCE=/tmp/clumsy-qwen-image-reference
.venv-test-references/bin/python \
  clumsy-transformer/tests/fixture_generators/image_pretrained.py \
  --model "$CLUMSY_IMAGE_MODEL" --output "$CLUMSY_IMAGE_REFERENCE" --device cuda:0
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features image-io --test image_pretrained \
  ordinary_real_checkpoint_still_images -- --ignored --nocapture --test-threads=1
source tools/cuda-env.sh
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --no-default-features --features built-in,cuda,cublaslt,image-io \
  --test image_pretrained ordinary_real_checkpoint_still_images \
  -- --ignored --nocapture --test-threads=1
```

Repeat with the Gemma checkpoint and a separate reference directory. The two
canonical RGB8 images are square `256×256` and rectangular `192×320`, with distinct
colored shapes. Saved results include first-answer logits, seven teacher-forced
cached continuation rows and an independent fresh replay. The Rust consumer
checks exact template rendering, tokenization, expanded image spans and ordinary
model loading before comparing logits. Native independent comparisons use the
[shared BF16/F32 policy](../docs/src/development/testing.md#non-text-bf16-and-f32-references);
CPU differences remain diagnostics with the ≤1% relative perplexity gate.
Reference metadata records the framework versions and selected device.
Keep the cuBLASLt versions aligned as well: vendor updates can change BF16
partial reductions even for the same reported algorithm and workspace policy.
This bounded check establishes those numerical inputs, not an image-understanding
benchmark or a performance qualification. The separate inference guide covers
actual HTTP continuation and browser acceptance.

## Projected-image decoder checks

Prepare separate Qwen3.5 and causal Gemma4 E2B fixtures without altering existing
text fixtures:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py multimodal
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test multimodal -- --ignored cpu_ --nocapture
```

On NVIDIA, the recipe also saves CUDA references. With current native images:

```sh
source tools/cuda-env.sh
CLUMSY_DEVICE=cuda cargo test --locked --release -p clumsy-transformer \
  --features cuda,cublaslt --test multimodal -- --ignored cuda_ --nocapture
```

The original driver calls the actual Transformers 5.20.1 conditional-generation
wrappers with saved seeded BF16 projected features. It bypasses vision towers;
there are no pretrained downloads or pixel-quality claims. The Qwen fixture
exercises all three MRoPE axes with a non-square grid and a negative continuation
delta. `multimodal/qwen3_5_yarn/` holds that checkpoint again under YaRN, which
slows the rotary pairs of an image row's height and width, with Transformers'
answers for it; the `*_qwen_projected_images_yarn` checks run every Qwen check
below on it and require the logits at least four times nearer to those answers
than to the unscaled checkpoint's.
Gemma uses an out-of-vocabulary visual placeholder to test PAD identity.
Full prefill, split-image chunks, ordinary continuation, alternate image features,
packed lanes, fork/offload, cancellation, reset, Auto routing and native export
round trips are checked. Independent saved embeddings/positions/PLE are asserted,
not just printed. CPU logit comparisons use the documented BF16 perplexity gate;
native independent tensor comparisons use the
[shared BF16/F32 policy](../docs/src/development/testing.md#non-text-bf16-and-f32-references).
Visual next-token targets are masked, with five
scored text labels per schedule including the held-out final label.
Retained generation checks additionally exercise compatible continuation,
committed-token boundaries, eviction/replay, context identity and cancellation.

## Text fixtures

[Install the Python prerequisites](../docs/src/development/testing.md#generated-binary-fixtures) once. From the workspace root:

```sh
cargo xtask fixture
# Gemma 4 target verification without a drafter, across the sliding-window boundary:
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test gemma4 verified_prefix_continues_across_a_shared_sliding_window -- --ignored --exact
# With local google/gemma-4-E2B-it and its paired google/gemma-4-E2B-it-assistant:
CLUMSY_GEMMA_TARGET=/path/to/gemma-4-E2B-it CLUMSY_GEMMA_ASSISTANT=/path/to/gemma-4-E2B-it-assistant \
  CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer --features cublaslt \
  --test gemma4 published_assistant_rejects_and_continues -- --ignored --exact --nocapture
# SmolLM3 CPU reference consumers:
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test smollm3 -- --ignored --skip external_
# SmolLM3 default drafting from a natively exported MTP head:
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --test smollm3_drafting an_exported_mtp_head_drafts_by_default -- --ignored --exact
# SmolLM3 CUDA reference consumer, with matching Clumsy CUDA images:
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cublaslt --test smollm3 \
  -- --ignored --exact cuda_uses_the_same_model_and_cache_path --test-threads=1
```

`tests/fixture.py` owns the seeded checkpoints and independent HF answers under
`tests/fixtures/generated/`; its numerical helpers live in `tests/fixture_generators/`.
Setup reuses completed inputs. CUDA-derived BF16 answers require a reference GPU
during setup, not during CPU consumption. Ordinary Cargo tests ignore the
fixture-dependent comparisons. Tests never run Python or download models.
Choose the named target or `--lib` and function for the contract under test;
for example, use `--test pretrained --features hf-hub` for Hub loading,
`--test tracing --features fastrace` for traces, or `--example auto_ppl --features parquet`
for the perplexity example's tests.

For SmolLM3 YaRN, run the shared text-logit check with mixed rotary and NoPE layers:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py smollm3-yarn
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 smollm3_yarn_logits_match_transformers -- --ignored --exact
CLUMSY_DEVICE='cuda(0)' cargo test --locked --release -p clumsy-transformer \
  --features cuda --test qwen3_5 smollm3_yarn_logits_match_transformers -- --ignored --exact
```

The 64-token prompt extends past the 16 original positions. Whole-prompt and
cached forwards use BF16 KV and compare with HF logits from the same weights.
The unscaled HF logits are a negative control; perplexity alone barely moves
on this tiny checkpoint. This test is for HF weights, not a YaRN GGUF.

For Gemma 4, generate the two per-kind fixtures with `tests/fixture.py gemma4-yarn`
(from `clumsy-transformer/`), then use the same CPU and CUDA commands above with
`gemma4_yarn_logits_match_transformers`. Each fixture selects YaRN for one kind
and compares with an unscaled HF control using identical weights and rotary width.
The sliding-layer case keeps proportional quarter-head rotation in full attention.
Both run 32 positions, past the original 16 positions and the four-token sliding
window, in one forward and in a `30 + 1 + 1` cached schedule.

For source preparation without numerical model admission:

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features hf-hub,ggml --test pretrained \
  preparation -- --include-ignored
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer \
  --no-default-features --features ggml --test qwen_gguf preparation
```

The local mock Hub binds port zero and exercises both Hub runtimes, uncached
acquisition, pinned revisions/subfolders, cache-only checks with no requests,
authentication errors and cancellation/retry. No external Hub or GPU is needed.
The full `pretrained` target also covers native bundles and cached sharded sources;
use `--include-ignored --skip external_` with the generated fixtures present.

## Optional full checkpoints

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py https://huggingface.co/HuggingFaceTB/SmolLM3-3B
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --no-default-features --test smollm3 -- --ignored external_ --test-threads=1
```

The other supported source is `https://huggingface.co/Qwen/Qwen3.5-0.8B`.
Choose a Hub download or an existing local directory (including an HF snapshot)
on first setup. If a Hub ID also names a directory in the working directory, use
`./` before the local path or pass the full Hub URL. Repeat with that same
source for offline reuse. Setup never
refreshes existing weights; missing or outdated reference answers are generated
from the selected checkpoint. A different source requires a new fixture. If a
checkpoint already occupies the download directory without a recorded Hub
origin, pass its local path; setup will not assume it came from the Hub.
Full reference generation needs CUDA and memory for the actual model; the trained
Qwen cached-chunk reference also requires PyTorch Flash SDPA support. The
Qwen fixture tokenizes “The capital of France is the city of” with the known
continuation “ Paris”. The trained test requires eight prompt tokens and the
`5 + 1 + 2` cached schedule. The continuation labels the final logit row but is never
fed to either model. Run the trained-checkpoint CPU perplexity comparison with:

```sh
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer \
  --no-default-features --test qwen3_5 -- --ignored --exact external_full_qwen35_checkpoint --nocapture
```

The same test on a native backend retains its strict logit and state comparisons.
On CUDA it uses a PyTorch Flash SDPA reference for a multi-token cached chunk;
it also checks perplexity and decided top tokens against unmodified HF logits.
See [model reference comparisons](../docs/src/development/testing.md#model-reference-comparisons).
Select the matching features, device and kernel images for that run.
The full loading check is in `auto`; the optional backward smoke is in `--lib`.
No per-model paths, reference directories, placement JSON or test-registration
edits are required. Broad xtask suites exclude `external_` tests.

## GGUF text geometry and chat

To compare all three [embedded tokenizers](../docs/src/models/transformers.md#embedded-gguf-tokenizers),
put these local pairs together in `CLUMSY_GGUF_TOKENIZERS` (an absolute directory).
Name each pair `<stem>.gguf` and `<stem>.json`. Only the test reads the reference
JSON. It compares raw IDs and decoded text with and without special tokens,
checks automatic BOS and generation stops separately, then encodes a rendered
chat prompt. It reads the GGUF header and inventory, not the weights.

| Stem | GGUF repository, revision and file | `tokenizer.json` repository and revision |
| --- | --- | --- |
| `smol` | `ggml-org/SmolLM3-3B-GGUF@4965cb60b150737b68a0408c36aeefb65078f894` · `SmolLM3-Q8_0.gguf` | `HuggingFaceTB/SmolLM3-3B@fcdab600285a1a9288ed2b08a38e2499bb9cca79` |
| `gemma` | `unsloth/gemma-4-E2B-it-GGUF@0314792d7f1f7e229411f620751375812bb9faf2` · `gemma-4-E2B-it-Q8_0.gguf` | `unsloth/gemma-4-E2B-it@d36bdd3855c82a6a1a23f7c459b749f5724ae75d` |
| `qwen` | `unsloth/Qwen3.5-0.8B-GGUF@6ab461498e2023f6e3c1baea90a8f0fe38ab64d0` · `Qwen3.5-0.8B-Q8_0.gguf` | `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` |

```sh
cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf external_gguf_tokenizers_match_references -- --exact --ignored --nocapture
```

Use the Qwen HF reference only for shared tokens and NFC input. The GGUF adds
control tokens and does not normalize combining marks; the separate llama.cpp
comparison below covers GGUF-specific behavior.

To compare a dense Qwen3.5 GGUF header with the corresponding HF text config
without loading weights, set `CLUMSY_QWEN_GGUF` and `CLUMSY_QWEN_HF_CONFIG`
to the absolute paths of the local GGUF file and its matched `config.json`,
respectively, then run:

```sh
cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf -- --ignored --nocapture external_gguf_text_config_matches_hf_geometry external_gguf_chat_matches_qwen35
```

The chat comparison uses the Qwen3.5-0.8B or 9B Q8_0 or Qwen3.8-27B GSQ-RCO
vocabulary and tests the embedded prompt, whitespace, combining marks,
special-token decoding and stop IDs. It does not run a model forward.

For a direct GGUF **weight** comparison, generate a separate two-layer 256/256
fixture with unequal key/value head counts. With the HF CUDA fixture environment,
set `LLAMA_CPP` to a local llama.cpp `ab76459b0` checkout and `GGML_BASE` to
the absolute path of its matching `libggml-base.so`. From the workspace root:

```sh
export CLUMSY_GGUF_REFERENCE="$PWD/clumsy-transformer/tests/fixtures/generated/qwen_gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/qwen_gguf.py "$CLUMSY_GGUF_REFERENCE" "$GGML_BASE"
cargo test --locked -p clumsy-transformer --features ggml --test qwen_gguf_weights external_same_weight_fixed_tokens -- --ignored --exact --nocapture
```

GGML encodes the projection rows. The reference reads those files, independently
decodes the bytes, restores HF head order and saves BF16 HF CUDA logits. The
CPU test compares an ordinary and a reordered projection and gates full-model
perplexity against **same-weight** logits within 1% per format. Original BF16
perplexity and token-distribution KL are separate diagnostics.

To check the SmolLM3 token-ID importer, generate the seeded `smollm3` HF fixture first. Convert those same weights with the pinned llama.cpp above. This compares every fixed-token logit through the direct and Auto loaders, including the converter's permuted Q/K rows and the fourth (NoPE) layer. It does not require a tokenizer or exercise QAT.

```sh
smol="$PWD/clumsy-transformer/tests/fixtures/generated/smollm3"
export CLUMSY_SMOL_GGUF="$smol/smol.gguf"
# Omit --explicit-unscaled to check the equivalent absent GGUF scaling field.
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/smollm3_gguf.py --explicit-unscaled "$smol" "$CLUMSY_SMOL_GGUF"
cargo test --locked -p clumsy-transformer --features ggml --test pretrained smollm3_gguf_preserves_hf_logits -- --ignored --exact
```

For SmolLM3 selective QAT, generate a separate seeded decoder wide enough for Q8_0 blocks. Layer 0's query and key are packed; train only the query. The test checks that its BF16 master changes, frozen weights keep their original bytes, and the standalone checkpoint and base-plus-replacements both reproduce the post-update logits.

```sh
qat_dir=$(mktemp -d "$PWD/clumsy-transformer/tests/fixtures/generated/smol-qat.XXXXXX")
export CLUMSY_SMOL_QAT_GGUF="$qat_dir/qat.gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/smollm3_gguf.py --qat "$qat_dir/hf" "$CLUMSY_SMOL_QAT_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --features ggml --test qwen_gguf_weights smollm3_selective_qat_reloads_decoder_logits -- --ignored --exact
```

With this SmolLM3 fixture (and its adjacent `hf/` directory) and the tiny
`CLUMSY_QWEN_YARN_GGUF` fixture of the [Qwen3.5 YaRN recipe](manual-tests/qwen/qwen3_5.md#qwen35-yarn), exercise single-coordinate rank-one PEFT
updates. The same adapter changes HF logits, but reordered GGUF targets must
fail by name. A coordinate-compatible projection on each GGUF must still work.

```sh
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --features ggml --test qwen_gguf_weights hf_peft_checks_gguf_projection_coordinates -- --ignored --exact
```

With the generated `qwen3_5_dspark` fixture of the
[Qwen3.5 DSpark recipe](manual-tests/qwen/qwen3_5.md#qwen35-dspark-drafting), `smollm3_gguf_accepts_dense_drafter_peft`
in the same test target attaches the dense drafter to this SmolLM3 GGUF and loads
a rank-one adapter into the drafter's query projection.

To check selective source-format QAT on the Qwen3.5 decoder, combine the existing Q4_K fixture with its Q8_0 value projection. The test selects the same logical K/V scopes through LoRA and QAT, checks their distinct trainable leaves, makes a QAT AdamW update, and verifies both native reloads and the patched GGUF bytes.

```sh
export CLUMSY_QWEN_QAT_GGUF="$CLUMSY_GGUF_REFERENCE/mixed-qat.gguf"
PYTHONPATH="$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/qwen_gguf.py "$CLUMSY_GGUF_REFERENCE" --mixed-qat "$CLUMSY_QWEN_QAT_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --features ggml --test qwen_gguf_weights selective_qat_both_exports_reload_decoder_logits -- --ignored --exact
```

For the Gemma 4 text LoRA and selective QAT checks, use the generated tiny `gemma4` safetensors
fixture and the same `LLAMA_CPP` Python environment. This writes a separate
GGUF with a Q8_0 attention output projection. Both checks use token IDs and
`model.layers.0.self_attn.o_proj`. The QAT check updates its one master and
compares all post-step logits after reloading both native export formats.

```sh
gemma=clumsy-transformer/tests/fixtures/generated/gemma4
export CLUMSY_GEMMA_LORA_GGUF="$PWD/$gemma/lora.gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/gemma_lora_gguf.py "$gemma" "$CLUMSY_GEMMA_LORA_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test text_lora gemma4_gguf_lora_step -- --ignored --exact
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf_weights gemma_selective_qat_reloads_decoder_logits -- --ignored --exact
```

To compare the stock embedding binding with exact Gemma keys in both decoder
scopes, generate the alternate layout from the same weights. Only the nested
table has the full vocabulary; header inspection and execution must select it.
The same test updates the scoped model's packed attention output projection,
opens a full native QAT checkpoint without the GGUF, and compares post-step logits.

```sh
export CLUMSY_GEMMA_SCOPED_GGUF="$PWD/$gemma/scoped.gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/gemma_lora_gguf.py --scoped-tokens "$gemma" "$CLUMSY_GEMMA_SCOPED_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf_weights gemma_exact_embedding_scopes_match_stock_logits -- --ignored --exact
```

For Gemma's decoder-wide `model.per_layer_model_projection`, use a block-aligned
input width and a separate checkpoint directory. This check also rejects the
tied token table as a QAT target and compares both post-step reloads.

```sh
ple=$(mktemp -d)
export CLUMSY_GEMMA_PLE_GGUF="$ple/ple.gguf"
PYTHONPATH="$LLAMA_CPP:$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/gemma_lora_gguf.py --ple "$ple/source" "$CLUMSY_GEMMA_PLE_GGUF"
CLUMSY_DEVICE=cpu cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf_weights gemma_ple_qat_reloads_decoder_logits -- --ignored --exact
```

With both `CLUMSY_GEMMA_LORA_GGUF` and `CLUMSY_QWEN_YARN_GGUF`
([Qwen3.5 YaRN recipe](manual-tests/qwen/qwen3_5.md#qwen35-yarn)) set to their tiny
fixtures, compare the imported text configs to the source geometry and check
absent versus wrong-typed EOS fields without loading model weights:

```sh
cargo test --locked -p clumsy-transformer --no-default-features --features ggml --test qwen_gguf tiny_text_headers_match_geometry_and_preserve_eos_policy -- --ignored --exact
```

With the same Gemma fixture, run `--test qwen_gguf_weights gemma_gguf_block_checkpoint_matches_eager`
to compare logits, gradients and updated factors over two steps, including a
shared-KV producer, a consumer and a logical MLP down-projection target. Select the ignored test explicitly.

To measure the memory/time tradeoff on a local Gemma text GGUF, use separate
processes and a sequence length supported by that file. The tiny parity fixture
only supports 32 tokens. With matching CUDA images selected:

```sh
for replay in 0 1; do
  CLUMSY_DEVICE='cuda(0)' CLUMSY_SFT_CHECKPOINT=$replay CLUMSY_SFT_TOKENS=512 \
    cargo test --release --locked -p clumsy-transformer --no-default-features \
      --features ggml,cuda --test text_lora gemma4_checkpoint_measure -- --exact --ignored --nocapture
done
```

Set `CLUMSY_GEMMA_LORA_GGUF` to the same file for both processes. Sample process
VRAM externally; the test prints its PID and synchronized step times. Step zero
is warm-up. The token IDs are deterministic synthetic input, not a quality test.

Compare the two GPU processes' losses at step zero only. The
[paged attention adjoint](../clumsy-kernels/nn/src/flash/backward.rs) adds each
key/value slot's query contributions in no fixed order before BF16 rounding, so
on CUDA/HIP the gradients and every later loss can differ between identical
processes, with replay on or off. On the RTX 4080 the adapter gradient of an
eight-layer fixture repeated exactly through 64 tokens and differed from 128
tokens, by about 2e-3 relative L2 at 512. On an RX 9070 XT (`gfx1201`) the
printed losses of the same fixture repeated at 16 tokens and differed from 32;
by that coarser measure the RTX 4080 again repeated through 64. Each length
was two processes, so a match is an observation, not a guarantee. The CPU
backend visits rows serially, so use `CLUMSY_DEVICE=cpu` when eager and replay
must agree exactly at these lengths.

`gguf_text_sft_adapters` uses the Q8_0 and Q4_K files from the same generator
with `CLUMSY_DEVICE` selecting the backend. It loads the original GGUF, masks
prompt labels, updates one attention output adapter twice with AdamW, and checks
that zeroing B restores the same frozen inference forward. On eligible native GPUs the projections use packed
forward and decode-plus-dense GEMM for the input gradient. This is a training
smoke, not a full-size model memory measurement.
It then loads the trained factors on an inference load of the same GGUF: the logits must equal
the trained model's bytes, and generated tokens must be the same with and without decode replay
and differ from the base model's. On a native device select this test alone or add
`--test-threads=1`: with parallel test threads in one process, decode-step capture fails
intermittently on CUDA.

For one synchronized batch-1 step on a local Qwen3.5 GGUF with its embedded chat
assets, set `CLUMSY_QWEN_GGUF`, `CLUMSY_DEVICE='cuda(0)'` and the matching GGML-enabled
kernel images. Run `cargo test --release --locked -p clumsy-transformer --no-default-features --features ggml,cuda --test qwen_gguf external_gguf_lora_sft_step -- --ignored --exact --nocapture`.
The case uses the first full-attention output projection, rank 16, and a short rendered
question with a supervised reply. Pair its timestamped `SFT_PHASE` boundaries and PID
with a device/process memory sampler for peaks; endpoint free-memory readings alone
are not peak measurements. The reported step time excludes loading and optimizer setup.
Set `CLUMSY_SFT_TOKENS` to extend the masked prompt to an exact total sequence
length without changing the reply targets. Repeat with `CLUMSY_SFT_CHECKPOINT=1`
to enable decoder block recomputation. The `gguf_block_checkpoint_matches_eager`
test in `qwen_gguf_weights` compares logits, factor gradients and two AdamW
updates across both mixer kinds using the seeded Q8_0 fixture.

The same two-step comparison of outputs, factor gradients and updated factors covers the other
replayed paths; each test names its fixture in its `ignore` reason. With an image in the prompt:
`image_block_replay_matches_eager` in `gemma_image_training` (default fixture, not ignored) and
`qwen35_image_block_replay_matches_eager` in `qwen_image_training`. Components opted in with
`set_activation_checkpointing`: `velocity_block_replay_matches_eager` in `qwen_image21_dit` and the
replay pass of `stock_gguf_lora_velocity` in `qwen_image21_stock`, the two
`pooled_embedding_block_replay_matches_eager` tests in `qwen3_embedding`,
`one_clip_decoder_block_replay_matches_eager` in `qwen3_asr_training`,
`fixed_frame_talker_block_replay_matches_eager` in `qwen3_tts_custom_voice`, and
`still_image_block_replay_matches_eager` in `qwen3_vl_training`. Except for the stock GGUF pass,
whose adapters are all inside block 0, each includes an adapter upstream of the replayed blocks
where the model has one. Equal bytes show replay changes no value; they do not measure memory.
The embedding, ASR, talker and Qwen3-VL tests also attach an observer and require a layer's output
without its interior values when replay is on, which an eager pass cannot satisfy. For the DiT,
Qwen3.5 and Gemma 4 nothing in a test distinguishes a replayed pass from an eager one.
The comparisons are exact on CPU. On a native device they are one observation at the fixture's
short length, for the reason given above; recheck a mismatch with `CLUMSY_DEVICE=cpu`.

For an adapter round trip on the same GGUF, additionally set `CLUMSY_PEFT_OUTPUT`
to a new directory under an existing parent and `CLUMSY_PEFT_HF_BASE` to the matching
HF conditional-generation model identifier. After the step, the check saves the
two-file adapter, reopens the GGUF, restores the factors and compares all logits
byte-for-byte. A sibling `.projection.json` contains an F32 test input and
the trained rank-16 adapter's contribution for an independent PEFT comparison;
it is not part of the portable artifact.

The generator also writes two-part versions under `split/` without changing
tensor types, shapes or payload bytes. It reopens them and checks that inventory,
metadata and file-local offsets match the original model. To split existing
generated fixtures without running HF or quantization again:

```sh
PYTHONPATH="$LLAMA_CPP/gguf-py" python clumsy-transformer/tests/fixture_generators/qwen_gguf.py "$CLUMSY_GGUF_REFERENCE" --split-only
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --features ggml --test qwen_gguf_weights split_gguf_matches_monolith_and_reloads_opened_sources -- --ignored --nocapture
```

This Unix-only loading check compares the same Q4_K model and backend with eight
fixed tokens: full forward and cached chunks of five, one and two tokens. Both
paths must match the monolith exactly. It then replaces both copied shard paths
and reloads the retained plan, proving that every opened source is retained;
mutation of an actual opened member must still fail. This is container-layout
equivalence, separate from the HF perplexity gate. The check uses
`CLUMSY_DEVICE`, so native runs need matching features/images and the shared
device lock described in the [testing guide](../docs/src/development/testing.md).

## Optional FP8 references and HF exports

After installing the documented FP8 extras:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py fp8
CLUMSY_DEVICE=cpu cargo test --locked --release -p clumsy-transformer --no-default-features --test fp8_hf_exports --test fp8_model_reference -- --ignored external_ --test-threads=1
```

The recipe reuses the dense training answers from tiny SmolLM3 setup. For each
of E4 and E5 it reuses `tests/fixtures/generated/fp8/<format>-training.{json,safetensors}`
when both files exist, generates them when neither exists, and stops with the
missing filename if only one exists. The training pairs alone do not mark the
HF exports complete. The exporters use seeded tiny models; they do not download
pretrained weights or train on a corpus. The saved-reference checks retain their
numerical tolerances; load-only export checks do not claim model-forward parity.
