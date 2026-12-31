# Clumsy's Transformer

Architecture-specific models, checkpoint configuration/name mapping and
per-request decoder state over `clumsy-nn`. The crate reuses named weights,
archive loading, placement and Tensor execution. Applications own the executor;
the model library does not start a service or install a logger.

Building this crate needs nightly Rust; the [installation guide](../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

## Start with a local model

For a first CPU run without downloading a checkpoint, follow the
[tiny SmolLM3 recipe](../docs/src/models/transformers.md#run-a-local-numerical-model).
The fixture generator needs the Python reference environment. The Rust
[`smollm3_decode` example](examples/smollm3_decode.rs) uses fixed token IDs,
not a tokenizer. See the [local Auto API](../docs/src/models/transformers.md#local-auto-api)
to borrow, append to and reset a cached lane.

For **generated text**, supply a small local chat checkpoint with its tokenizer
and chat template. From the repository root, run [`auto_decode`](examples/auto_decode.rs)
with the prompt, [template date](../docs/src/models/transformers.md#chat-templates)
and maximum number of new tokens:

```sh
CLUMSY_DEVICE=cpu cargo run --locked --release -p clumsy-transformer \
  --no-default-features --example auto_decode -- \
  /path/to/model "Say hello briefly." "01 January 2026" 32
```

The generator prints the decoded text and reports the token count and finish
reason. For Hub resolution or interactive service use, follow the
[pretrained loading guide](../docs/src/models/transformers.md#hub-resolution)
or [inference quickstart](../clumsy-inference/README.md). For other tasks,
[choose a workflow](#choose-a-workflow).
For resident Qwen3.5-0.8B BF16 inference on Vulkan, use the
[WGPU build and run instructions](../docs/src/backends/wgpu.md#qwen35-text-inference).

## Choose a workflow

| Task | Guide | Runnable/source entry |
| --- | --- | --- |
| Load, run full forward or create a cached session | [Transformer loading](../docs/src/models/transformers.md) | [Auto model](src/model.rs), [`auto_decode`](examples/auto_decode.rs) |
| Batch requests and manage prefixes/lanes | [Decoder state](../docs/src/models/decoding.md) | [`TokenDecoder`](src/decoder.rs) |
| Prepare sparse choices through shared token execution | [Shared token tuning](../docs/src/models/decoding.md#shared-token-tuning), [model profiles](../docs/src/kernels/autotune.md#automatic-operation-rows) | [Execution facts and hook](src/decoder/tuning.rs), [`sparse_prefill`](examples/sparse_prefill.rs) |
| Check resident weights and configured state before allocation | [Resource preflight](../docs/src/models/resource-preflight.md) | [`StateSpec::plan`](src/decoder/state.rs), [combined loading check](src/model/loading.rs) |
| Compare eager and native replay | [Supported steps and benchmarks](../docs/src/models/decoding.md#native-decode-replay) | [`decode_replay`](examples/decode_replay.rs), [`smollm3_decode`](examples/smollm3_decode.rs), [Qwen and Gemma parity checks](src/decoder/replay/tests.rs) |
| Import GGUF, S8/GGML or scaled FP8 weights | [Quantized checkpoints](../docs/src/models/quantized-models.md) | [`auto_ppl`](examples/auto_ppl.rs), [pretrained source](src/pretrained.rs) |
| Evaluate weight/KV formats or ragged lanes | [Weight comparisons](../docs/src/models/quantized-models.md), [ragged checks](../docs/src/models/decoding.md#ragged-quality-check) | [`auto_ppl`](examples/auto_ppl.rs) |
| Score a Qwen3.5 BF16 reference that exceeds GPU memory | [Rolling weights for diagnostic forwards and PPL](../docs/src/models/streaming.md#diagnostic-forwards-and-perplexity) | [`quantized_models_ppl`](examples/quantized_models_ppl.rs) |
| Bound weight residency or overlap loading | [Placement](../docs/src/models/placement.md), [streaming](../docs/src/models/streaming.md), [concurrent loading](../docs/src/models/concurrent-loading.md) | [load options](src/model.rs), [loading owner](src/model/loading.rs) |
| Prepare text/chat/Parquet and train a tiny model | [Datasets](../docs/src/training/datasets.md) | [`wikitext_train`](examples/wikitext_train.rs), [causal-LM preparation](src/training.rs) |
| Run the bounded checkpoint SFT smoke | [Model-neutral examples](../docs/src/models/transformers.md#model-neutral-runnable-examples) | [`auto_sft`](examples/auto_sft.rs) |
| Train selected resident layers or matrices | [Full-rank selection](../docs/src/training/resident-models.md#select-full-rank-weights) | [Load options](src/model.rs), [CPU check](tests/text_lora.rs) |
| Train selected Qwen3.5 text weights across replicas and slices | [Mesh training](../docs/src/training/mesh-training.md#qwen35-text-on-slices) | [Decoder binding](src/qwen/qwen3_5/mesh.rs), [training window](tests/qwen3_5_mesh.rs), [measure two slices](examples/qwen3_5_measure.rs) |
| Pipeline untied Qwen3.5 text across devices | [1F1B with replicas and slices, or stage-only DualPipeV](../docs/src/training/mesh-training.md#qwen35-text-on-stages) | [Partitions](src/qwen/qwen3_5/mesh/pipeline.rs), [window and recovery](tests/qwen3_5_mesh/pipeline.rs) |
| Train Linear adapters on a frozen text model | [Resident adapters](../docs/src/training/lora.md#resident-adapters-through-auto-or-placement) | [Native text checks](tests/text_lora.rs), [direct Qwen3.5 GGUF check](tests/qwen_gguf_weights.rs) |
| Apply saved adapter factors during text inference | [Saved factors](../docs/src/training/lora.md#apply-saved-factors-without-training) | [Load options](src/model.rs), [native text checks](tests/text_lora.rs) |
| Load a PEFT LoRA adapter from a directory or the Hub | [PEFT adapters](../docs/src/training/lora.md#load-a-peft-adapter) | [Adapter source](src/pretrained/adapter.rs), [native text checks](tests/text_lora.rs) |
| Train resident groups or resume Smol state | [Resident training](../docs/src/training/resident-models.md) | [Smol training](src/smollm/smollm3/training.rs), [resume check](tests/smollm3_training.rs) |
| Replace a Smol MLP explicitly | [Module substitution](../docs/src/models/modules.md#substituting-a-smollm3-mlp) | [`from_archive_with_mlp`](src/smollm/smollm3.rs) |
| Regenerate the HF-derived MLP component | [Reference/export procedure](manual-tests/smollm/smollm3.md#smollm3-mlp-component-export) | [fixture generator](tests/fixture_generators/smollm3_mlp.py) |
| Save state or export immutable weights | [Saving and export](../docs/src/models/saving.md) | [native checkpoints](../docs/src/models/transformers.md#self-describing-native-checkpoints) |
| Inspect operation timing | [Profiling](../docs/src/development/profiling.md), [inference execution](../docs/src/inference/execution.md) | [`trace_probe`](../clumsy-tensor/examples/trace_probe.rs) |
| Inspect activations for parity | [SmolLM3 parity](tools/smollm3-parity.md) | [`smollm3_trace`](examples/smollm3_trace.rs) |
| Produce pre-final-norm text conditioning for an image model | [Qwen-Image conditioning](../docs/src/models/conditioning.md) | [Text encoder](src/qwen/qwen3_vl.rs), [prompt owner](src/qwen/image2_1.rs), [runnable example](examples/qwen_image_conditioning.rs) |
| Train Qwen3-VL vision or text Linear adapters with a conditioning loss | [Conditioning training](../docs/src/models/conditioning.md) | [Dense checks](tests/qwen3_vl_training.rs), [frozen GGUF text and DiT adapters](tests/qwen_image21_stock.rs) |
| Predict one Qwen-Image 2.1 latent velocity grid, optionally with a denoiser LoRA | [Velocity component and supported adapter layouts](../docs/src/models/image-velocity.md) | [DiT](src/qwen/image2_1/dit.rs), [runnable example](examples/qwen_image_velocity.rs) |
| Denoise a supplied latent with the original 40-step schedule and optional prefix reuse | [Image denoising](../docs/src/models/image-denoising.md) | [Euler state](src/denoising.rs), [Image 2.1 session](src/qwen/image2_1/scheduler.rs), [runnable example](examples/qwen_image_denoising.rs) |
| Decode a normalized latent into RGBA pixels | [VAE decoding](../docs/src/models/image-decoding.md) | [Dense decoder](src/qwen/image2_1/vae.rs), [PNG example](examples/qwen_image_decode.rs) |
| Generate RGBA with one heavy component resident at a time | [Serial pipeline](../docs/src/models/image-pipeline.md) | [Request owner](src/qwen/image2_1/pipeline.rs), [PNG example](examples/qwen_image_pipeline.rs), [independent reference](manual-tests/qwen/image2_1.md#qwen-image-21-full-pipeline-reference) |
| Prepare RGB8 image patches and plan output memory | [Native image processing](../docs/src/models/transformers.md#native-image-processing) | [Shared RGB8/plan types](src/image.rs), [Qwen processor](src/qwen/qwen3_5/image.rs), [Gemma processor](src/gemma/gemma4/image.rs) |
| Encode still images into language features | [Native vision encoders](../docs/src/models/transformers.md#native-vision-encoders) | [Qwen encoder](src/qwen/qwen3_5/vision.rs), [Gemma encoder](src/gemma/gemma4/vision.rs), [pixel-to-decoder checks](MANUAL_TESTS.md#native-vision-encoder-checks) |
| Load a paired image model and serve image/text turns | [Still-image chat](../docs/src/inference/images.md) | [Image owner](src/image/model.rs), [inference service](../clumsy-inference/README.md) |
| Design a voice, prepare its Base prompt and synthesize new text | [Native speech](../docs/src/models/qwen3-tts.md), [speech profiles and UI](../docs/src/inference/audio-speech.md) | [Generator](src/qwen/qwen3_tts/generator.rs), [speaker encoder](src/qwen/qwen3_tts/speaker.rs), [reference checks](manual-tests/qwen/qwen3_tts.md#qwen3-tts-voicedesign-and-saved-speaker-prompts) |

Capabilities differ by model, mode, weight representation and backend.
A successful load or tiny test does not establish full-checkpoint numerical
parity, model quality, capacity or throughput. The Qwen3.5-9B CUDA attention
comparison used BF16 KV; it does not qualify Q8_0. The full SmolLM3-3B HIP
comparison remains an unresolved qualification; see
[reference limits](manual-tests/smollm/smollm3.md#smollm3-reference-boundaries).
Seeded tiny image fixtures do not qualify trained image understanding or real
checkpoint image chat through the service. An image-enabled bundle export
preserves the declared visual weights/constants and exact processor assets;
text-only export does not add an unloaded visual component. See
[portable image bundles](../docs/src/inference/images.md#portable-image-bundles).

The `auto_sft` example is a bounded plain-text training smoke with separate
train/validation inputs. It does not export a checkpoint or provide a chat
training pipeline. The dataset guide covers the separate document-preserving
`wikitext_train` path.

## Discover supported model families

`clumsy_transformer::catalog::families()` provides model-owned descriptions,
source roles, requirements and examples without opening a checkpoint. Auto text
families expose the names, aliases and capabilities of their actual registrations.
Image, speech, transcription and embedding owners contribute their task-specific
descriptions. A conditioning component is identified as a component, and speech
guidance distinguishes Base, CustomVoice and VoiceDesign sources.

Discovery does not establish that a source fits a device or passes its model's
configuration checks. Applications can combine these descriptions with their own
enabled features and `Device::list()` hardware inventory.

Checkpoint fields such as `hidden_act` select a shared
[`clumsy_nn::Activation`](../clumsy-nn/src/activation.rs). Models still own
the gate, projections and any operations their architecture fixes.

## Models and loading

| Model family | Concrete owner |
| --- | --- |
| SmolLM3 | [`smollm::smollm3`](src/smollm/smollm3.rs) |
| Qwen3.5 text | [`qwen::qwen3_5`](src/qwen/qwen3_5.rs) |
| Qwen3 embeddings | [`qwen::qwen3_embedding`](src/qwen/qwen3_embedding.rs), independent last-token embeddings with native BF16 or packed Q8 weights; [dense, LoRA and selected-projection training](../docs/src/models/embeddings.md#offline-training) |
| Gemma 4 text | [`gemma::gemma4`](src/gemma/gemma4.rs) |
| Whisper F32 encoder/decoder | [`whisper`](src/whisper/mod.rs), with separate audio-conditioned transcription |
| Qwen3-ASR native HF BF16 | [`qwen::qwen3_asr`](src/qwen/qwen3_asr.rs), bounded multilingual transcription with request-owned paged decoding; [dense, LoRA and projector QAT transcript training](../docs/src/models/qwen3-asr.md#library-boundaries) |
| Qwen3-TTS 12 Hz | [`qwen::qwen3_tts`](src/qwen/qwen3_tts/mod.rs), CustomVoice presets, 1.7B VoiceDesign descriptions and Base speaker prompts; BF16 generation, native speaker preparation and F32 codec for bounded offline/streaming 24 kHz synthesis |
| Qwen-Image 2.1 | [`qwen::image2_1`](src/qwen/image2_1.rs), with [`qwen::qwen3_vl`](src/qwen/qwen3_vl.rs) text/image conditioning, DiT velocity, FlowMatch Euler denoising, VAE RGBA encoding/decoding and a serial pipeline |

`AutoTransformerModel` selects a registered model from its configuration.
Conditional-generation names select the supported decoder tower. Qwen3.5 and
causal Gemma4 E2B can consume [projected image features](../docs/src/models/transformers.md#projected-image-input)
through shared prepared prompts. Their [native image processors](../docs/src/models/transformers.md#native-image-processing)
prepare RGB8 pixels, and separate [native vision encoders](../docs/src/models/transformers.md#native-vision-encoders)
produce the projected features. Standalone encoders have explicit resident
owners. Set `ModelLoadOptions::images = Some(ImageLoadOptions::default())` to load
the paired processor/encoder/projector through Auto, with visual and text weights
declared in the same placement/preflight path. Ordinary text loading still
acquires only the decoder. `image_input()` exposes the loaded owner's checked
`plan`/`encode`/`prepare` operations and immutable encoded features.
Enable `image-io` to decode PNG/JPEG/WebP bytes or files into the same RGB8
boundary, with EXIF orientation and explicit encoded/decoded size limits.
Routing precedence belongs to
[`TransformerConfig::from_json`](src/model/registry.rs); each concrete model
owns its parser, its admission checks, loading path and capabilities.

Local HF directories, native checkpoints and optional Hub IDs share the
[pretrained source](src/pretrained.rs). Local HF snapshots can use ordinary
symlinks to shared blobs; an extra checkpoint copy is unnecessary.
Model-only loading does not require tokenizer or chat-template files.
`PretrainedSource::prepare().await` acquires weights and validates source metadata
without constructing a numerical model or decoder. Chat acquisition remains
separate; see [source preparation](../docs/src/models/transformers.md#prepare-files-without-constructing-a-model)
for cache-only inspection, reports and admission limits.
For repeated construction from the same opened checkpoint generation,
`PretrainedSource::model_load_plan(options).await` captures a `ModelLoadPlan`.
Each `plan.load(device).await` creates independent numerical owners; the retained
plan holds source/configuration metadata without model or decoder allocations.
See [resolved-model reload](../docs/src/models/transformers.md#reload-a-resolved-model).

Full forward uses independent sequence state. Cached sessions append **new**
tokens to a decoder lane; dropping the session borrow does not reset the lane.
Cached generation is inference-only. SmolLM3 and Qwen3.5 default to Q8_0 attention
pages with `ggml`, or BF16 without it, independently of weight encoding. Select
`ModelLoadOptions::kv_format = Some(KvFormat::Bf16)` for dense history interchange. All inference codecs support exact encoded host checkpoints. See
[cache formats and model defaults](../docs/src/inference/limitations.md#paged-attention-and-cache-formats)
for supported overrides and the [decoder workflow](../docs/src/models/decoding.md)
for lane and snapshot management.

Finite `DecoderConfig::max_cache_bytes` sizes a shared physical pool independently
of the lane/context ceilings. Generation conservatively reserves bounded request
growth and selects fitting work under pressure. `GenerationLimits` bounds batch
tokens and queued inputs. `CacheMode::Resident` is the default; select `Host`
explicitly for snapshot/export/import/offload and the snapshot-based fork.
Detached checkpoints bind to the same immutable `ModelLoadPlan` across reloads.
They include codec parameters, recurrence and prepared image inputs. Manual live
capture additionally preserves sampler, pending token and caller parser state at
an acknowledged API boundary; automatic server parking remains separate. See
[complete encoded checkpoints](../docs/src/models/decoding.md#complete-encoded-checkpoints).


Ordinary generation resets completed lanes. `submit_retained(submission)` returns
request and context IDs for text or prepared prompts. Use
`submission.with_checkpoint(Some(prefix_tokens))` to save an earlier stable prefix.
`resume_context` accepts the full rendered token sequence and reuses only exact
committed state, preserving any image condition and model positions. `release_context` also
cleans queued/running state. This whole-lane continuation is separate from global
token-only prefix reuse, which remains disabled for Qwen recurrence and Gemma
windowed state. See [retained contexts](../docs/src/models/decoding.md#retained-generation-contexts)
for terminal-token, cancellation and capacity behavior.

## Native speech and saved voices

Qwen3-TTS has a separate speech owner with three conditioning choices:
CustomVoice preset speakers, descriptions for 1.7B VoiceDesign, and prepared
speaker embeddings for Base. The initial saved-voice workflow pairs
1.7B VoiceDesign with **0.6B Base**. Generation uses native BF16
talker/predictor weights and the F32 12 Hz decoder, producing mono 24 kHz F32
audio within the existing 24-second bound.

A designed preview becomes a reusable voice by running Base's native speaker
encoder on the accepted waveform and retaining a `PreparedSpeaker` alongside
the reference audio and model identity. New text then uses
`Voice::Speaker(&prompt)`. This first mode is **x-vector-only**; it does not
promise identical prosody or full-ICL voice similarity. The saved embedding is
bound to the Base source/revision and width. Keeping the reference WAV permits
later preparation when the Base model changes.

The [native speech guide](../docs/src/models/qwen3-tts.md#voicedesign-and-reusable-speaker-prompts)
covers typed APIs and admission; the [speech UI/API guide](../docs/src/inference/audio-speech.md#design-preview-and-save-a-voice)
covers profiles, preview/save and client voice IDs. Inference requires no Python
runtime. Independent Python reference producers remain test tooling. See the
[VoiceDesign and speaker reference recipe](manual-tests/qwen/qwen3_tts.md#qwen3-tts-voicedesign-and-saved-speaker-prompts)
for reproducible inputs, unchanged gates and the current qualification boundary.

## Benchmark a request across context lengths

[`auto_bench`](examples/auto_bench.rs) measures generation without chat formatting.
Use `wikitext` for greedy continuations from real passages, `prefill` and
`decode` for fixed synthetic workloads, or [`forward`](examples/auto_bench/forward.rs)
for a JSON file of token IDs. `forward` returns logits to the host by default.
With `--depth 512 --graph-feedback` it forces the same suffix through the
generator and reports a rate only when native replay occurs. The WikiText
comparison can load MTP and DSpark heads separately and measures emitted tokens,
not speculative rows.
The fixed-length runs ignore EOS; normal generation still honors stop tokens.
See the [development machine benchmarks](../docs/src/machines/development-machine.md)
for CUDA and HIP commands, the `baseline (MTP/DSpark)` notation and results.

[`tools/bench-contexts.sh`](tools/bench-contexts.sh) drives `auto_bench request`
with synthetic input token IDs and a fixed number of output tokens. From the
repository root, build once for the chosen backend. For example, on CUDA:

```sh
source tools/cuda-env.sh --gpu 0
cargo build --locked --release -p clumsy-transformer --features cuda --example auto_bench
CLUMSY_DEVICE='cuda(0)' clumsy-transformer/tools/bench-contexts.sh /path/to/checkpoint --kv-format bf16
```

CUDA and HIP use built-in math by default. To benchmark with NVIDIA libdevice
or AMD OCML instead, add `vendor-math` to the backend features and, for HIP,
build matching [device images](../docs/src/inference/serving.md#hip-image-generation).
This does not enable cuBLASLt or hipBLASLt.
Use a local checkpoint for repeatable rows without Hub access. If you built
the example elsewhere, point `AUTO_BENCH` at that executable.

Each preset reserves output tokens **within** the total context budget:

| Profile | Total context | Input : output tokens per request |
|---|---|---|
| Interactive chat | 512; 1,024 | `384:128`, `768:256` |
| Code generation / reasoning | 2,048; 4,096 | `1024:1024`, `2048:2048` |
| RAG / document summary | 8,192 | `7936:256`, `7680:512` |
| Long context | 32,768; 65,536; 131,072 | `32256:512`, `64512:1024`, `130048:1024` |

Each row starts a fresh process and one resident lane. `SKIP` means either
ISL + OSL exceeds the checkpoint's context or the loader rejected the declared
memory requirement (including weights and the full KV state). Rows are not
shortened to fit. On CUDA/HIP the loader checks allocator capacity; use
`--device-headroom-mib` to leave extra room. On CPU, pass `--host-budget-mib`
within available RAM; CPU admission uses that budget, not a free-RAM probe.
Admission does not guarantee space for every execution temporary. Other errors
stop the sweep. The script sets `CLUMSY_DEVICE_LOCK=wait` unless already set.

For each admitted row, the sweep runs a 32-input, 32-output warmup on the same
generator. `WARMUP_START` and `WARMUP_DONE` bracket that request; its time is
excluded. Standalone rows under 64 total tokens warm up with half the row's
total (rounded down) for each length. The benchmark evicts the warmup's prefix
blocks and checks that measured prefill reused zero prompt tokens.
`PREFILL_START` prints **before** the first measured step. Multi-chunk prefill
synchronizes outstanding device work before reporting progress, so a slow log
reader cannot hide that work from the timer. `FIRST_TOKEN` prints as soon as that token arrives,
without waiting for decode. Lines are flushed even through a pipe. Use Ctrl-C
to stop, or select just one pair:

```sh
target/release/examples/auto_bench request /path/to/checkpoint \
  --isl 512 --osl 128 --prefill-chunk 128 --warmup --host-budget-mib 4096
```

The `RESULT` line reports:

| Field | Measurement |
|---|---|
| `ttft_ms` | Time to first token: submission plus generator steps through the first sampled token |
| `prefill_tok_s` | ISL divided by time in those prefill steps, including first-token sampling |
| `tpot_ms` | Mean time per subsequent output token: decode milliseconds divided by OSL − 1 |
| `output_tok_s` | Decode-only rate: (OSL − 1) divided by decode seconds |
| `end_to_end_output_tok_s` | Whole-request output rate: OSL / (TTFT + decode time), with both times in seconds |

These are single-request model measurements: no HTTP queue, chat template,
tokenizer, or prefix-cache hits. Model loading and progress printing are not
timed. Omit `--warmup` on a standalone `request` to include first-use costs.
A short warmup does not exercise every shape a longer request may encounter.

For a tiny numerical check without a model download, prepare the
[reference environment](../docs/src/development/testing.md#generated-binary-fixtures),
then run:

```sh
.venv-test-references/bin/python clumsy-transformer/tests/fixture.py
CLUMSY_DEVICE=cpu CLUMSY_KV_CACHE_TYPE=bf16 \
cargo run --locked --release -p clumsy-transformer --no-default-features \
  --example smollm3_decode -- \
  clumsy-transformer/tests/fixtures/generated/smollm3 eager 1 2 1 4
```

This checks local prefill/cached decode and prints token IDs and timings.
It is a numerical fixture, not a useful chat model.

For model tuning and native replay preparation, the
[`prepare_inference` example](examples/prepare_inference.rs) constructs its own
tiny initialized SmolLM3, runs actual prefill and greedy feedback, then exercises
ordinary generation. It needs no checkpoint download. See
[inference preparation](../docs/src/models/decoding.md#prepare-inference-before-serving)
for policy, temporary request cleanup and targeted replay invalidation, and
[input-coordinate profiles](../docs/src/kernels/autotune.md#model-input-coordinate-profiles)
for declared-axis sweeps and per-family coverage.
The [`sparse_prefill` example](examples/sparse_prefill.rs) uses a real Auto-loaded
SmolLM3 with Q8_0 projections: prepare 32/512-token anchors, then execute an unseen
100-token prompt through the ordinary eager generator. See
[sparse initial prefill](../docs/src/models/decoding.md#sparse-initial-prefill)
for the owner contract, bounded diagnostic points and fallback scope.
The [`workload_observations` example](examples/workload_observations.rs) collects
bounded joint traffic shapes, round-trips a payload-free snapshot and selects
cases plus bounded explicit coverage seeds for later preparation. See
[workload observations](../docs/src/models/decoding.md#observe-workloads-for-later-preparation)
for collection bounds, identity, aging and planner limits.

The [`decode_replay` example](examples/decode_replay.rs) uses the same initialized
Q8_0 model for ordinary single-stream generated feedback. It separates explicit
preparation, first decode, warm replay and capacity transitions, compares eager
and native execution, and reports every token's timing/capture deltas. See
[native decode replay](../docs/src/models/decoding.md#native-decode-replay) for
bounded capacity growth, commands and the fixture's limits.

## Features and runtime

[Cargo.toml](Cargo.toml) owns the feature list. Defaults are `built-in` and
`ggml`; execution remains CPU-only unless a GPU backend is selected.
`cuda`/`hip` enable their backend, while `cublaslt`/`hipblaslt` additionally
select the corresponding vendor GEMM adapter.

`hf-hub` enables repository IDs and offline cache reuse without a Cargo patch.
Local loading needs no Hub feature.
`parquet` enables the optional dataset format.
`image-io` enables PNG/JPEG/WebP decoding; raw RGB8 and numerical image ownership
do not require codec support. The service needs `image-io` plus an explicit
image-enabled load for attachments.
`unpacked-weights` disables default resident packing; training retains
individual mutable weights independently of that inference setting.

Use the [runtime guide](../docs/src/runtime/index.md) to embed local model
futures. Optional `fastrace` instrumentation and the `log` facade leave
collection and reporter/logger installation to the application.
Native transformer entrypoints belong to
[`clumsy-kernels-transformer`](../clumsy-kernels/transformer/README.md).

## Further reading

**[Loading and generation](../docs/src/models/transformers.md)** ·
**[Decoder state](../docs/src/models/decoding.md)** ·
**[DSpark draft scoring](../docs/src/models/decoding.md#dspark-draft-scoring)** ·
**[Still-image chat](../docs/src/inference/images.md)** ·
**[Image-generation text conditioning](../docs/src/models/conditioning.md)** ·
**[Qwen-Image velocity](../docs/src/models/image-velocity.md)** ·
**[Qwen-Image denoising](../docs/src/models/image-denoising.md)** ·
**[Qwen-Image RGBA decoding](../docs/src/models/image-decoding.md)** ·
**[Qwen-Image serial pipeline](../docs/src/models/image-pipeline.md)** ·
**[Whisper transcription](../docs/src/models/whisper.md)** ·
**[Qwen3-ASR transcription](../docs/src/models/qwen3-asr.md)** ·
**[Qwen3 embeddings](../docs/src/models/embeddings.md)** ·
**[Qwen3-TTS synthesis](../docs/src/models/qwen3-tts.md)** ·
**[Training data](../docs/src/training/datasets.md)** ·
**[Inference limits](../docs/src/inference/limitations.md)** ·
**[Reference checks](MANUAL_TESTS.md)**

## License and attribution

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for model/component provenance,
including generated HF material. Original Clumsy code is available under MIT
or Apache-2.0; included upstream portions retain their applicable notices.
