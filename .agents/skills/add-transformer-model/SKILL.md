---
name: add-transformer-model
description: >-
  Add or extend a Clumsy transformer architecture, config parser, weight-loading
  policy or decoder state. Use for AutoTransformerModel architecture routing,
  cached generation, residency groups, placement or model capability admission.
---

# Add a transformer through the architecture registry

Use the user-selected implementation checkout and its `AGENTS.md` for scope and
link resolution. Start with the requested integration and its owner below. Use
[transformer loading](../../../docs/src/models/transformers.md) for registry or
loading work, and [decoder state](../../../docs/src/models/decoding.md) for cached
generation. For speech recognition, use the separate
[Whisper](../../../docs/src/models/whisper.md) or
[Qwen3-ASR task boundary](../../../docs/src/models/qwen3-asr.md). Establish
full-forward and cached-decoding behavior separately.

## Follow the existing owners

| Concern | Owner |
| --- | --- |
| Public Auto API and `TransformerModel` | [model.rs](../../../clumsy-transformer/src/model.rs) |
| Architecture routing and erased config | [model/registry.rs](../../../clumsy-transformer/src/model/registry.rs) |
| Local runtime, lane and generator adapters | [model/runtime.rs](../../../clumsy-transformer/src/model/runtime.rs) |
| Family registration slice | [smollm/mod.rs](../../../clumsy-transformer/src/smollm/mod.rs) |
| Concrete model, typed config and Auto integration | [smollm/smollm3.rs](../../../clumsy-transformer/src/smollm/smollm3.rs), [qwen/qwen3_5.rs](../../../clumsy-transformer/src/qwen/qwen3_5.rs), [gemma/gemma4.rs](../../../clumsy-transformer/src/gemma/gemma4.rs) |
| Token model and state transactions | [decoder.rs](../../../clumsy-transformer/src/decoder.rs) and [decoder/state.rs](../../../clumsy-transformer/src/decoder/state.rs) |
| Resident/streamed materialization | [model/loading.rs](../../../clumsy-transformer/src/model/loading.rs) |
| Residency declarations and placement | [groups.rs](../../../clumsy-nn/src/groups.rs) and [placement](../../../clumsy-nn/src/placement/) |
| Local/Hub resolution and chat assets | [pretrained.rs](../../../clumsy-transformer/src/pretrained.rs) and [chat.rs](../../../clumsy-transformer/src/chat.rs) |
| Recognition dispatch and preflight | [transcription.rs](../../../clumsy-transformer/src/transcription.rs) |
| Recognition and synthesis request admission | [speech.rs](../../../clumsy-transformer/src/speech.rs) |
| Bounded speech model, frontend and generation | [whisper/model.rs](../../../clumsy-transformer/src/whisper/model.rs), [whisper/frontend.rs](../../../clumsy-transformer/src/whisper/frontend.rs) and [whisper/transcription.rs](../../../clumsy-transformer/src/whisper/transcription.rs) |
| Native BF16 ASR and request-owned paged decoding | [qwen3_asr.rs](../../../clumsy-transformer/src/qwen/qwen3_asr.rs) and [qwen3_asr/transcription.rs](../../../clumsy-transformer/src/qwen/qwen3_asr/transcription.rs) |
| Shared audio preprocessing and dense Qwen execution | [audio.rs](../../../clumsy-transformer/src/audio.rs) and [qwen/dense.rs](../../../clumsy-transformer/src/qwen/dense.rs) |
| Fixed-code native-rate speech decoder | [qwen3_tts/codec.rs](../../../clumsy-transformer/src/qwen/qwen3_tts/codec.rs) and [codec guide](../../../docs/src/models/qwen3-tts.md) |
| Qwen3-TTS generation, speaker preparation and synthesis | [qwen3_tts/generator.rs](../../../clumsy-transformer/src/qwen/qwen3_tts/generator.rs) and [qwen3_tts/synthesis.rs](../../../clumsy-transformer/src/qwen/qwen3_tts/synthesis.rs) |

## Select the task boundary

The registered Auto/TokenModel runtime below serves text generation. Use
`transcription::Recognizer` for Whisper and Qwen3-ASR. To preflight before
opening a device, call `validate_request` and consume the returned request
with `transcribe`; the prefix belongs to that checkpoint and sample count.
Whisper's F32 `Model` and task adapter use the shared captured archives,
placement, `ResidentLoading` and request admission. Keep frontend coefficients,
English control/suppression metadata and tokenizer rendering in their speech
owners. Declare known frontend/attention/decoder workspaces and retain numerical
state until device drain after completion, failure or cancellation.

Use the independent [Whisper F32 recipes](../../../clumsy-transformer/manual-tests/whisper.md#whisper-f32)
for seeded model, unmodified HF frontend, synthetic serving and trained audio
evidence. Synthetic model fixtures use small positions/vocabulary; serving
fixtures retain canonical audio/token geometry and intentionally stop by length
after two tokens. Neither establishes trained speech quality. Keep ordinary
English/no-timestamps controls, beginning/permanent suppression and explicit
EOS versus length results. Full-prefix decoding does not establish decoder KV
reuse, timestamps, multilingual support or long-audio seeking.

For Qwen3-ASR, preserve the checkpoint's native
BF16 weights, explicit text head dimension, processor template, forced-language
prefix and direct Conv2d encoder. Reuse the shared F32 frontend core and dense
Qwen stack. Verify audio chunk and attention-window boundaries, full versus
paged decoding, request admission, cancellation and retry with the
[ASR recipes](../../../clumsy-transformer/manual-tests/qwen/qwen3_asr.md#qwen3-asr).
Keep trained transcript agreement separate from strict encoder/logit parity;
functional speech does not waive an existing numerical failure.

## Implement and register the architecture

The Qwen3-TTS codec has a separate fixed-code waveform boundary. Preserve its
native F32 weights and 24 kHz output; the paired BF16 talker/predictor is a
different model component. Its independent donor uses Transformers 4.57.3, so
keep its reference environment separate from Whisper's 5.20.1 environment.
Use the [codec recipe](../../../clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-codec-f32)
for every-intermediate/waveform F32 checks. Fixed-code agreement does not qualify
text-to-speech, streaming or codec encoding. Native TTS output stays at the
codec's sample rate; the shared application
[audio ingress](../../../clumsy-inference/src/audio_input.rs) owns resampling
for speech recognition.
The paired CustomVoice owner uses explicit head dimensions, per-request paged
KV and separate semantic/predictor sampling. The synthesizer admits and releases
BF16 generation before F32 waveform decoding. Use the
[CustomVoice/synthesis recipes](../../../clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-customvoice-and-synthesis)
for its independent generation and waveform checks; the public model guide
records current strict stock limits. Do not treat functional speech as numerical
qualification or silently route this owner through Auto/TokenModel.

1. Establish the exact model/checkpoint, reference revision, requested integration
   surface and available validation evidence before choosing an existing
   architecture as the starting point.
2. Parse a typed config against actual checkpoint semantics. Preserve nested
   text configuration and relevant outer defaults. The architecture parser
   receives the complete config document. Keep the config plain serde data:
   each component checks what it computes with in its own constructor, after
   its tensors have pinned the dimensions it sizes from, and one config-only
   function refuses what the family does not implement. The constructor calls
   that function first and `ModelConfig::supports` forwards to it; SmolLM3's
   `supports` and `build` in `clumsy-transformer/src/smollm/smollm3.rs` show
   the pattern.
3. Build the model with existing NN modules and archive/placement machinery.
   Inspect the version-matched reference's operation order and dtype; use small
   synthetic fixtures before large checkpoints. Put the architecture's manual
   recipes in the file that mirrors its module path under
   `clumsy-transformer/manual-tests/` and add the
   file to the table in the
   [crate guide](../../../clumsy-transformer/MANUAL_TESTS.md#transformer-manual-tests),
   which states what may stay shared.
4. For text generation, implement both `TransformerModel` and `TokenModel` for the current
   `LoadedModel::new` path; its local runtime requires both even with lanes
   disabled. A forward-only Auto integration needs an explicit runtime extension.
   Declare attention-history and recurrent state through the existing
   `CacheState` / state specifications. Preserve transactional publication and
   page ownership.
5. Put the model under `src/<family>/<model>.rs`, including its `Architecture`,
   typed conversion and `ModelConfig`; do not create a separate `auto.rs`.
   Reuse `LoadedModel::new`.
6. Add the registration to the family's `mod.rs` `ARCHITECTURES: &[&Architecture]`.
   Only a new family needs an entry in the central `&[&[&Architecture]]` list.
   Keep model-specific parsing and construction at the model; avoid a growing
   config enum or model-name switches in generic serving code.
   For GGUF text models, register the config importer, tokenizer and additional
   stops together in `GgufRegistration`. Check the [embedded tokenizer](../../../docs/src/models/transformers.md#embedded-gguf-tokenizers)
   against an actual conversion and matching reference. Reuse the shared
   [BPE tables](../../../clumsy-transformer/src/chat/gguf.rs); token-ID loading
   must not require tokenizer construction or a chat template.
7. Advertise only qualified `ModelCapabilities`. Parsing a config does not
   establish Hub convenience, serving, training, streamed weights or encoded KV.
   Before exposing generation, verify config EOS and optional generation-config
   overrides, the real chat template/tokenizer including BOS, and cleanup across
   completed/cancelled requests. Reuse shared pretrained metadata and stop handling.
   `inference_adapters` needs a loader that configures LoRA for inference loads too
   and materializes through `ResidentLoading`, and projection paths that all end in
   the Linear adapter residual, specialized kernels included. Qualify it by comparing
   an inference load given saved factors with the model that trained them, as
   `tests/text_lora.rs` does for Qwen3.5. A PEFT adapter reaches the model through
   `ModelConfig::read_adapter`; override it where projection scopes differ from the
   HF module paths, as Qwen3.5 does for its decoder namespaces.
8. Test routing errors as well as success. The selected `architectures` list
   chooses the first supported registered name; a nonempty unsupported list
   fails. An empty list permits the documented `model_type` fallback.

## Reuse weight and cache infrastructure

Declare `ResidencyGroup` boundaries with `VarBuilder::with_group`; let the
shared loading path collect canonical members, including tied weights.
Use [placement](../../../docs/src/models/placement.md) and
[streaming](../../../docs/src/models/streaming.md) for budgets and executable
subgroups. An oversized indivisible stage must fail clearly; do not invent
tensor slices or handwritten weight inventories to satisfy a budget.

Keep weight packing, quantization and KV policy separate. Weight budgets do not
include KV, activations, workspaces or all staging allocations.

Route text declaration through `TextLoad` and resident materialization through
`ResidentLoading`. For budgeted text inference, pass the execution groups and
planner to `StreamingLoad`. SmolLM3 can split layers at attention/MLP boundaries;
Qwen3.5 needs whole layers and period-aligned windows on one owner. Eligible
native file loads use bounded concurrency by default, independently of default
Cargo features. Preserve that loader and its transfer/prefetch APIs for both
`CompletionMode::Cooperative` and `CompletionMode::Blocking`; only waiting behavior
changes, and blocking mode can reduce overlap. Keep file I/O on the owned runtime
in either mode. Select immutable GPU completion options at owner construction;
default CUDA/HIP constructors read `CLUMSY_GPU_COMPLETION` once, while
explicit options bypass it. Retain supplied owner policies, and let additional placement-selector
owners use their own initialization defaults; use explicit `Placement::new`
owners for programmatic mixed policies. Keep compact 256 MiB packing separate:
`unpacked-weights`, per-load options and explicit placement profiles control it.
For [Qwen3.5-0.8B text on WGPU](../../../docs/src/backends/wgpu.md#qwen35-text-inference),
use individual typed weights and BF16 KV. Check cached state with automatic
transfers off; replay agreement is not an HF reference comparison.
Training retains mutable individual weights. Keep these contracts in sync with
the [loading guide](../../../docs/src/models/transformers.md).

Reset/compaction releases page references for reuse. Other lanes and retained
prefixes can still own those pages; a fixed KV slab need not reduce reported VRAM.
A failed or cancelled transaction must preserve the previously committed state.
For FP8, scale growth can rewrite a partial tail: copy it to a private provisional
page in every pool sharing the page table, then publish only after validation.
Account for spare pages and preserve completed shared prefixes and backward saves.
Keep model, tensor and placement owners local; do not impose `Send + Sync`
through a new executor or HTTP abstraction.

## Verify the advertised integration

Use [auto tests](../../../clumsy-transformer/tests/auto.rs),
[pretrained tests](../../../clumsy-transformer/tests/pretrained.rs),
[decoder state tests](../../../clumsy-transformer/tests/decoder_state.rs) and the
architecture's own numerical tests. A current small reference check is:

```sh
cargo test --locked -p clumsy-transformer --no-default-features \
  --test auto --test smollm3
```

Add the corresponding tests for the new architecture. Check full versus cached
forward results, state bounds, rollback, tied weights, and packed/ordinary
loading where supported. Follow the architecture's native parity recipe and
unchanged tolerances before claiming full-checkpoint support. Native backends
compare every HF element strictly; the CPU BF16 model oracle gates on perplexity
and prints its element-wise result as a diagnostic (see
[model reference comparisons](../../../docs/src/development/testing.md#model-reference-comparisons)).
Whisper's F32 model and frontend instead retain the strict element-wise gate on
both CPU and CUDA. Report each component and trained-checkpoint/backend result
separately; a diagnostic run does not turn a strict mismatch into qualification.

SmolLM3, Qwen3.5 and Gemma4 text use shared local/Hub loading and admit
first-order text training. For paired still-image training, use the
[resident dense BF16 Qwen3.5 and Gemma recipe and its backend limits](../../../docs/src/training/datasets.md#pull-a-labeled-image-from-the-hub).
All three support shared continuous generation and the same `serve <MODEL>`
command. Qwen3.5-0.8B is the first-chat CPU example: eager execution, resident
checkpoint weights on one device, and attention KV selected by the registered
model policy. Preserve per-weight storage dtypes. Distinguish
[on-demand groups from budgeted rolling](../../../docs/src/inference/limitations.md#weight-loading-and-placement).
Check full residency and the
[weight formats and decode conditions](../../../docs/src/models/decoding.md#native-decode-replay)
before advertising native replay. Convolution and DeltaNet
state disable global token-only prefix reuse. Test [retained contexts](../../../docs/src/models/decoding.md#retained-generation-contexts)
with complete numerical checkpoints; attention pages alone cannot restore that history.
Use explicit BF16 to observe dense history. Gemma defaults to BF16 KV;
sliding-window state disables global token-only prefix reuse. Keep
full-checkpoint quality and backend serving qualification explicit. Update the
[limitations](../../../docs/src/inference/limitations.md) when an integration is
implemented and its relevant execution checks pass.

For projected still-image inputs, Qwen3.5 and causal Gemma4 E2B share
`input::PreparedPrompt` and decoder/session/generator prepared entry points.
Keep logical placeholder IDs separate from effective lookup IDs, model-owned
rotary coordinates and physical KV positions. Bind context only at successful
lane commit; preserve it through fork/offload and release it on reset/cancel.
Token-only prefix reuse must not publish or retrieve conditioned histories.
The independent `fixture.py multimodal` recipe calls full upstream wrappers with
saved features; it does not qualify native pixel processing, vision towers or
trained image understanding. Extend those owners and their component metadata
before advertising complete image input. Prepared feature memory is separate
from persistent cache preflight and cache-offload accounting.
