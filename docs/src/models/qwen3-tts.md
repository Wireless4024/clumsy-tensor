# Qwen3-TTS speech synthesis

Qwen3-TTS has a dedicated native speech owner with three typed conditioning
families: **CustomVoice presets**, **1.7B VoiceDesign descriptions**, and **Base
speaker prompts**. The generator uses dense BF16 talker/predictor weights;
the paired 12 Hz speech decoder uses F32. Output stays **mono 24 kHz F32**.
Speech shares archive, placement, memory admission and resident loading with the
other models and remains separate from the text Auto/TokenModel API.

The [speech UI and HTTP API](../inference/audio-speech.md) can design a voice,
preview it, save its reference audio and Base speaker embedding beside an editable
speech profile, and select its stable voice ID in ordinary TTS requests.
Saved voices use **x-vector-only** conditioning. Full ICL reference-code prompting,
speech-tokenizer encoding and longer speech are separate capabilities.
See [qualification limits](#qualification-boundary) for numerical evidence and
remaining limitations.

## CustomVoice synthesis

`Synthesizer::resolve` captures a local bundle/weight file or a Hub repository's
root generator and nested `speech_tokenizer` assets. It checks supported model
modes, the paired codec, tokenizer and physical dtypes without creating an execution device or loading
weight payload. Hub components use one resolved commit. Keep captured local
checkpoint files immutable while the synthesizer exists.
Resolution can download missing Hub assets; `offline` requires cached files.
The talker and residual predictor each have their own `backbone` settings;
their widths need not match. Checkpoint fields stay flat within each stack.
The residual predictor has fifteen codebook embedding tables and output heads.

On a Base model, `with_preset_adapter` attaches a local talker LoRA and the
package's named speaker rows when their shapes and row IDs fit the model.
The package's publisher and Base size label do not establish compatibility.
The resulting synthesizer takes `Voice::Preset`
instead of a Base speaker prompt. See the [Cantonese speech profile example](../inference/audio-speech.md#configure-a-server).

```rust,ignore
use clumsy_nn::Device;
use clumsy_transformer::{PretrainedOptions, qwen::qwen3_tts::{
    SAMPLES_PER_FRAME, SynthesisOptions, Synthesizer, Voice, generator::GenerationOptions,
}};

// Run inside the application's Clumsy runtime.
let source = Synthesizer::resolve("/models/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    PretrainedOptions::default()).await?;
let device = Device::from_env()?;
let speech = source.synthesize("Hello, this is a speech test.", Voice::Preset("ryan"), "english",
    device.clone(), SynthesisOptions {
        generation: GenerationOptions { max_frames: 125, seed: Some(721), ..Default::default() },
        ..Default::default()
    }).await?;
device.synchronize().await?;
assert_eq!(source.sample_rate(), 24_000);
assert_eq!(speech.waveform.samples().len(), speech.waveform.frames() * SAMPLES_PER_FRAME);
```

The synthesizer validates the actual tokenized prompt, stock speaker, language,
and prompt-plus-output context before materialization. Text processing uses the
checkpoint's Qwen2 tokenizer and speech wrapper. It accepts either supplied
`tokenizer.json` or original vocabulary/merges/added-token assets. When rebuilding
from those assets, `add_prefix_space` must be boolean, null, or absent; null and
absence mean false. It does not
apply a local-path-dependent Mistral tokenizer repair to ordinary Qwen assets.

Each request owns fresh BF16 talker/predictor KV and random streams. The offline
path synchronizes and releases the generator before loading the F32 codec. `max_frames` counts
complete sixteen-codebook frames, not semantic predictions or EOS. EOS is
suppressed for the first two semantic decisions and is never sent to the codec.
Reaching the cap reports `Length` without making an unused extra prediction.

Both synthesis modes support at most **300 frames / 24 seconds**, also bounded
by component context. Streaming consumes the complete text request and emits
audio incrementally; it does not accept text arriving in separate messages.
Longer output, full ICL reference-code conditioning, speech-tokenizer waveform
encoding and the 25 Hz diffusion codec remain separate capabilities.

`GenerationOptions` defaults to independent sampled stages with temperature 0.9,
top-k 50 and top-p 1. In Rust, `CodeSelection::Sample` takes `Option<NonZeroUsize>`
for top-k: `None` skips that cutoff. The CLI and speech API use `0` for `None`.
Semantic repetition defaults to 1.05. `CodeSelection::Greedy`
skips sampling warpers for one stage. Pass `GenerationOptions::greedy(max_frames)`
to `generate` for greedy selection at both stages and a reported seed of zero.
Sampling processors operate in F32, with score-threshold
top-k retaining ties and ascending cumulative top-p. A split top-p tie retains
lower token IDs, including equal signed zeros. Native Philox streams provide
same-seed replay for identical logits/options; PyTorch multinomial sequences
and its unspecified tied-sort IDs are not reproduced.

For offline output, `SynthesisOptions` admits the two loading/execution phases independently, including
cache, bounded FA2 split buffers, host selection/rotary backing, temporary pinned
transfers and PCM materialization. `workspace_bytes` adds an application allowance;
this is managed-backing admission, not a process-RSS or driver-overhead limit.
On cancellation an application must drain accepted loading I/O and synchronize
its numerical device before releasing admission. The HTTP owner implements this
through the existing nested runtime and shared FIFO.

## Training on a known codec frame

The generator, speaker encoder and codec each take their module's `LoadOptions`
in `load_with_options(path, device, options)`. Use `Default::default()` for frozen
inference. Set `resident` to `clumsy_transformer::ResidentOptions` to control
weight packing, memory limits and progress. The synthesizer takes that resident
policy directly. Each component reports ready after its own setup.

To train the resident BF16 talker and code predictor weights, use
`generator::Model::load_with_options` with
`generator::LoadOptions { mode: clumsy_nn::LoadMode::Training, ..Default::default() }`.
Add `lora: Some(config)` to train only the
selected Linear factors, for example `talker.codec_head` or
`talker.code_predictor.lm_head.0`. `parameters()` returns the optimizer tensors. For one
known `CodeFrame`, run `condition` and `forward_talker` on the full prompt.
The last prompt logit row predicts `c0`. Pass the corresponding **hidden row**
and the frame to `predictor_logits`: its fifteen rows already align with
`c1..c15`. Do not shift them again or detach the hidden row. An adapter run can
[recompute the talker layers during backward](../training/lora.md#recompute-blocks-instead-of-retaining-activations).

For a joint loss, add the F32 cross-entropy for `c0` to the mean F32
cross-entropy for the fifteen residual targets, then run
`autograd::backward(&loss, None, BackwardMode::Detached).await?`. No
codes are sampled. Generation and mutable KV caches are inference-only; this
objective does not train the waveform decoder or the speaker encoder.

To reopen trained Linear factors, save them with `clumsy_nn::peft::save`, open
the directory with `peft::AdapterFile::open`, and pass `adapter: Some(file)` in
the generator's inference options with the original checkpoint. This uses
the checkpoint's voices as-is: it does not install the speaker rows or change
the voice metadata as `with_preset_adapter` does.

With `ggml`, setting `codec_head_qat: Some(format)` in training mode without LoRA trains only the
BF16 `talker.codec_head.weight` master, encoding it in the selected format for each forward.
Use the known first-code loss above. Export with
`model.placement().export(path, ExportRequest::Qat { mode: QatExport::Full, metadata: &Default::default() }).await?`
and reopen the file with `Model::load_with_options(file, device, Default::default())` beside the original `config.json`.
This generator-only artifact keeps the conditioning tables and code predictor
dense; it does not package a tokenizer, speaker encoder, or waveform decoder.
`Synthesizer::resolve` requires a dense BF16 talker, including the semantic head,
even when the tokenizer and decoder are available beside a packed export.

## Training the Base speaker encoder

For a loss on a speaker embedding, use
`speaker::Encoder::load_with_options` with `mode: clumsy_nn::LoadMode::Training`
to train the resident Base speaker weights. To keep them frozen, set `lora: Some(config)` targeting
any of the encoder's 1×1 channel projections:

| Scope under `speaker_encoder` | Projection |
| --- | --- |
| `blocks.{i}.tdnn1.conv`, `blocks.{i}.tdnn2.conv` | Entry and exit of residual block `i` (1 and above) |
| `blocks.{i}.se_block.conv1`, `blocks.{i}.se_block.conv2` | Squeeze-excitation gate of that block |
| `mfa.conv` | Aggregation, when its configured kernel is 1 (the default) |
| `asp.tdnn.conv`, `asp.conv` | Attentive pooling |
| `fc` | Output embedding |

A speaker convolution is a target exactly when its configured kernel is 1.
With the default kernel sizes that leaves out the first layer (`blocks.0.conv`)
and the dilated Res2Net convolutions, which span several frames. Call `encode`
on a fixed mono 24 kHz waveform, compute the embedding loss in F32, and pass
its gradients to an optimizer over `encoder.parameters()?`. In adapter mode
this returns only the two F32 factors of each selected scope.
To reuse the trained projection, save its factors with `clumsy_nn::peft::save`,
open the adapter with `AdapterFile::open`, and pass `adapter: Some(file)` in the
inference options for the original Base checkpoint. The encoder
then produces embeddings without exposing trainable parameters. A speaker adapter
is not a preset package; it does not change the talker or the synthesizer's
default speaker preparation.

With `ggml`, setting `output_qat: Some(format)` in training mode without LoRA trains
only the BF16 `speaker_encoder.fc.weight`. Each output row's input channel count
must fit whole blocks of the chosen encoder. Forward decodes the packed weight
to BF16; the optimizer updates its dense master. Use
`encoder.placement().export(path, ExportRequest::Qat { mode: QatExport::Full, metadata: &Default::default() }).await?` to save
the speaker encoder, with that projection packed in its native `[out, in, 1]`
shape and all other weights dense. Put the file beside the original
`config.json` and reopen it with `Encoder::load_with_options(file, device, Default::default())`. This is a frozen
speaker-embedding checkpoint, not a combined synthesizer or a training resume.

On the seeded fixed clip, F32 weight gradients match the PyTorch CUDA reference
on CPU and CUDA. BF16 can update the weights, but its CUDA gradients do not
all meet the reference tolerances even when the output embedding matches
exactly. This check does not establish voice quality or full-checkpoint parity.

## VoiceDesign and reusable speaker prompts

`generator::Config` reads the checkpoint's `ModelKind::{CustomVoice,VoiceDesign,Base}`.
The synthesizer checks the prompt controls for that kind when it resolves the bundle,
before accepting requests. `qwen3_tts::Voice` selects a stock preset,
a textual design description or a `PreparedSpeaker`. For the standalone generator,
use `generator::TokenizedVoice` with the complete wrapped instruction IDs instead of
the description. A Base prompt cannot be used with a CustomVoice checkpoint.
VoiceDesign embeds the complete user-role
description before the assistant-role spoken text and omits a preset speaker.
The 1.7B model's learned predictor projection maps the talker's 2048-wide rows to
its 1024-wide predictor; residual code embeddings retain the talker width.

The generator and Base speaker encoder both use the default speaker geometry
when `speaker_encoder_config` is missing, `null` or `{}`. An object overrides
the fields it supplies. The Base checkpoint still needs matching speaker weights.

The first reusable-voice workflow has two independent model sources:

1. Use `Voice::Design(description)` with the VoiceDesign synthesizer to obtain a
   reference waveform and listen to it.
2. Call the Base synthesizer's `prepare_speaker_checked` on the accepted mono
   24 kHz samples. The native ECAPA speaker encoder loads and releases in its own
   admitted phase, without running the speech-tokenizer encoder.
3. Persist `PreparedSpeaker::to_safetensors()` and the model identity together
   with reference WAV and design metadata. The identity comes from the sidecar,
   not the tensor bytes. Pass that identity and the expected width to `from_safetensors`, then
   call ordinary synthesis using `Voice::Speaker(&prompt)` and new text.

`PreparedSpeaker` contains one bounded, finite host embedding. Its F32 file
representation preserves native BF16 values exactly; conditioning casts to the
BF16 talker at the upstream boundary. The synthesizer checks the Base identity
and embedding width before device work. Hub identities use resolved immutable
revisions. Local sources use their canonical path and config/weight length and
modification-time generation; keep their files immutable while open. These
metadata checks detect common local replacements without certifying file content.

Speaker extraction accepts 1,280–576,000 samples for the stock Base encoder.
Its frontend uses 24 kHz, FFT 1024, hop 256, 128 Slaney bands, explicit reflection,
magnitude and natural-log compression. Unlike ASR, it rounds the triangular
filter weights to F32 **before** area normalization. Checkpoint weights
retain their native dtype. The shared speaker convolution follows the reference
backend's bias boundary: CPU adds bias in F32 before narrowing; CUDA materializes
the native convolution output before adding its native-dtype bias.
The caller's reference audio and transient convolution casts are admitted.

X-vector-only mode preserves speaker characteristics through the embedding. It
does not preserve all timing, accent or delivery details of the designed sample,
and does not claim full-ICL voice similarity. Retaining the WAV permits later
preparation for another Base source; prepared embeddings are model-bound.

## Streaming synthesis

`Synthesizer::synthesize_streaming` takes the same text, voice, language, device
and `SynthesisOptions`, followed by `StreamingOptions` and an awaited async
chunk sink. `synthesize_streaming_checked` additionally takes a cancellation
check before the sink. `StreamingOptions::chunk_frames` defaults to **4** and
accepts **1–16**. Four frames contain 7,680 native samples, or 320 ms of audio;
this duration is not a wall-clock latency guarantee. The final chunk may be
shorter. A complete sixteen-codebook frame is the smallest publishable unit.

Each `SynthesisChunk` owns a `Waveform`, an absolute sample offset and the resolved
native seed. As for offline synthesis, `chunk.waveform.samples()` borrows the
immutable mono F32 samples at 24 kHz and `chunk.waveform.frames()` returns the
number of complete codec frames. The sink is awaited before more
generation proceeds, so the caller can apply backpressure. It must consume or
bound retained chunks itself. A sink error stops generation and returns an error.
`SynthesisSummary` reports the final frame/sample totals, seed and EOS/length
reason without retaining the full waveform. Concatenating chunks in order
reconstructs the streaming output; there is no resampling, normalization or
conversion to integer PCM.

Streaming retains the generator and codec together. Its admission plan includes
both model backings, generation state, bounded codec history, chunk working
tensors and readback. It may therefore need more resident weight memory than
offline synthesis. This overlap is explicit; neither model is reloaded for
each chunk. The HTTP owner adds bounded transport reservations and cancellation
for disconnected or stalled consumers.

The codec retains causal convolution input tails and native F32 per-layer
sliding-window K/V, using absolute rotary positions. It decodes only new frames
against that history. No future audio frame is needed and no trailing flush is
required. This preserves the full causal graph rather than resetting positions
and approximating context with the upstream wrapper's 25-frame overlap.
Chunk/full numerical comparisons still use the unchanged F32 gate: mathematical
equivalence does not promise identical floating-point reduction bits.

## Fixed-code decoder

`clumsy_transformer::qwen::qwen3_tts::codec` provides the fixed-code decoder for
Qwen3-TTS Tokenizer 12 Hz. It reconstructs native **mono 24 kHz F32 audio** from
sixteen integer codebooks. This is a speech-specific library owner, separate
from the text Auto/TokenModel runtime.

## Inputs and output

| Boundary | Contract |
| --- | --- |
| `Config::from_json` | Reads waveform decoder settings without constructing the model. Sliding-window settings are grouped in Rust under `decoder_config.transformer` but remain flat in the checkpoint's `decoder_config`. |
| `Codes::new` | Host-owned contiguous `[batch,quantizers,frames]` IDs, nonempty axes and checked storage extent |
| `Codes::from_frames` | Converts a nonempty slice of generated `CodeFrame`s (the whole utterance or just the new chunk) to `[1,16,frames]` codebook order. |
| `Decoder::load_with_options` | Local tokenizer directory or safetensors/index with adjacent `config.json`. Use `codec::LoadOptions` for full F32 training, LoRA or a saved inference adapter. |
| `Decoder::decode` | F32 `[batch,1,frames*1920]`, clamped to `[-1,1]`, on the model's device |
| `Decoder::output_sample_rate` | Native 24,000 Hz; no output resampling |
| `Decoder::decode_observed` | Same calculation with named intermediate tensors for reference checks |
| `Decoder::stream(batch, capacity)` | Inference-only `DecodeStream` with a cumulative frame bound within model context |
| `DecodeStream::decode` / `decode_checked` | Append new code frames and return only their compact waveform, retaining bounded convolution and attention history |

The decoder validates sixteen codebooks and the codebook range before execution.
The stock codebook range is 0–2047. Each frame produces exactly 1,920 samples,
or 80 ms of audio. The actual frame rate is therefore 12.5 frames per second.
The donor's `semantic_codebook_size` metadata does not enlarge the first book:
the executed decoder uses `codebook_size` for all sixteen books.

```rust,ignore
use clumsy_nn::Device;
use clumsy_transformer::qwen::qwen3_tts::codec::{Codes, Decoder};

// Execute inside the application's Clumsy runtime. These arbitrary codes are
// a shape example, not a text-conditioned speech recording.
let decoder = Decoder::load_with_options(
    "/models/qwen3-tts/speech_tokenizer", Device::Cpu, Default::default(),
).await?;
let codes = Codes::new(1, 16, 1, vec![0; 16])?;
let waveform = decoder.decode(&codes).await?;
assert_eq!(waveform.shape(), [1, 1, 1920]);
assert_eq!(decoder.output_sample_rate(), 24_000);
```

To train all decoder weights, set `mode: clumsy_nn::LoadMode::Training`, call `decode`
on fixed integer codes, and compute a loss against a target waveform with the
same shape. Pass the gradients from
`autograd::backward(&loss, None, BackwardMode::Detached).await?` to an optimizer over
`decoder.parameters()?`. Gradients reach the codebook lookup weights as well
as the transformer and vocoder; they do not differentiate the discrete IDs
or train the talker that generated them. With `lora: Some(config)` instead, the
base remains frozen and `parameters()` contains only the selected factors. A
scope is a Linear layer (for example, `decoder.pre_transformer.input_proj`) or
an ungrouped 1×1 convolution: the codebook projections
`decoder.quantizer.rvq_first.output_proj` and `decoder.quantizer.rvq_rest.output_proj`,
and the second convolution of each vocoder residual unit,
`decoder.decoder.{block}.block.{unit}.conv2.conv`. The other causal, depthwise
and transposed convolutions are not adapter targets.

Save the trained factors with `clumsy_nn::peft::save`. Reopen them with
`AdapterFile::open` and set `adapter: Some(file)` in the decoder's inference options.
Use the same tokenizer checkpoint used for training: in a TTS bundle, `codec_path` is
`speech_tokenizer/`. The adapter changes how the decoder turns codes into a waveform,
not how the talker generates those codes.

## Loading and execution

Each `decoder.*` name must resolve to dense, unencoded F32 storage, including
aliases backed by a tensor outside the decoder prefix. Loading rejects
incompatible storage rather than implicitly converting it. The paired CustomVoice
speech generator's BF16 weights are a separate model component.

Both the standalone tokenizer repository and a TTS bundle use `decoder.*`
state keys. In a bundle, `speech_tokenizer/` is a filesystem asset directory,
not another tensor-name prefix. Only executed decoder weights become resident;
the unused audio encoder and quantizer input projections are not declared.

`codec::LoadOptions::resident` controls the weight budget, packing and
loading-phase memory policy. These limits do not include every activation,
workspace or retained observation. Offline calls own full-sequence attention
and waveform tensors. A streaming session owns its bounded cache separately;
dropping it releases that request's history.

`DecodeStream::position` counts successfully published frames. Invalid input is
rejected before state mutation. An error or dropped future after execution starts
poisons the stream; after draining accepted work and synchronizing the device,
call `reset` to discard history and restart from zero. A stream never silently
continues after a partially applied append.

Frame count is bounded by the checkpoint's positional capacity and checked
addressable extents. Applications should impose a smaller audio-duration and
memory limit before constructing requests. At 375 frames (30 seconds), just one
stock final 96-channel activation contains 69.12 million F32 elements, about
276 MB. Keeping all diagnostic observations requires substantially more memory.

Attention is eager F32 with explicit head dimensions, split-half rotary,
learned layer scales and the configured causal sliding window. Waveform synthesis
uses the shared grouped/dilated convolution and transpose-convolution operations,
ConvNeXt, exact GELU and SnakeBeta. No codec-specific device kernel is required.

## Qualification boundary

BF16 references use the
[shared non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
Genuine F32 comparisons, CPU perplexity, exact discrete outputs and
same-implementation checks retain their separate contracts. See the
[qualification matrix](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification)
for measurements and the [manual tests](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#manual-only-failing-qualifications)
for the checks that remain disabled.

**Seeded fixtures.** CustomVoice and VoiceDesign/Base pass CPU perplexity and
CUDA/HIP BF16 references. VoiceDesign/Base includes unequal predictor widths,
speaker changes and cached execution. Speaker F32 and BF16 checks pass on
CPU, CUDA and HIP. The selected CPU/CUDA codec and synthesis checks pass for
captured intermediates and waveform samples. EOS, length and sample rate
have separate functional checks.

**Stock checkpoints are not numerically qualified.**

| Surface | Limit |
| --- | --- |
| Speaker encoder | Trained BF16 checks fail at later convolution stages on CUDA and HIP. An embedding diagnostic alone cannot qualify the encoder. |
| CustomVoice | Stock CPU perplexity exceeds the 1% gate in selected cases. The independent CUDA/HIP predictor trace lacks `projected_input`; HIP also fails numerical comparisons. |
| Generation | The short CUDA greedy control passes, but the HIP control and both GPUs' full-utterance synthesis checks diverge on exact speech codes before PCM comparison. |
| Sampling | Default and combined CUDA processor comparisons pass. At an adversarial cutoff one F32 step below a cumulative boundary, softmax rounding changes top-p membership and fails the exact mask check. |
| Codec | The selected one- and three-frame stock cases pass final PCM on CPU and CUDA, but intermediate values fail the strict F32 gate. HIP stock intermediate checks also fail. |

**Functional evidence.** With the 1.7B VoiceDesign and 0.6B Base checkpoints,
CUDA preview, speaker preparation, saved-voice WAV/PCM/SSE and reuse after
restart work for the selected cases. Qwen3-ASR transcribes both the designed
sample and new text spoken with the saved voice as requested. Whisper also
transcribes the short greedy and seeded sampled CUDA speech as intended.
Neither result measures voice similarity or establishes whole-model parity.

Use the [VoiceDesign/Base and speaker recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-voicedesign-and-saved-speaker-prompts),
[CustomVoice and synthesis recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-customvoice-and-synthesis)
and [codec reference recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_tts.md#qwen3-tts-codec-f32)
to compare captured intermediates and waveform samples against unchanged pinned
Qwen classes. The F32 gate is `3e-5 + 3e-5*abs(reference)` on CPU and CUDA.
The text-model CPU BF16 perplexity allowance does not apply to waveforms.
Fixed arbitrary code frames establish decoder agreement independently of speech quality.
HIP and BF16 codec execution are not qualified by these F32 checks.

The offline API performs an unchunked decode. The upstream application wrapper uses
300-frame chunks with 25-frame left context. Beyond 300 frames its waveform is
not generally identical to a full-sequence decode: chunk boundaries reset
positions and restrict retained context. Clumsy streaming instead preserves
causal state and absolute positions. It does not claim equality to that
approximate wrapper beyond its chunk boundary, nor expand the selected synthesis
duration limit or waive the stock numerical limits above.
