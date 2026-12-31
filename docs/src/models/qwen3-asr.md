# Qwen3-ASR speech transcription

`clumsy_transformer::qwen::qwen3_asr` provides native BF16 audio-conditioned
generation for the HF `Qwen/Qwen3-ASR-0.6B-hf` checkpoint. It shares the F32
spectral frontend with Whisper and the dense Qwen decoder/cache owner with
Qwen3-TTS. `text_config.backbone` contains the dense decoder settings. ASR
reads the Qwen3 rotary rule from `text_config` and saves it as `rope_parameters`.
The class default is 10,000 when no base is supplied; the checkpoint below
explicitly supplies 1,000,000. The decoder builds its frequencies once at load.
The shared `clumsy_transformer::transcription::Recognizer` selects Qwen3-ASR
from checkpoint metadata. The model is not registered
as an ordinary text-only `AutoTransformerModel`.

The selected reference revision is
`7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`, using unmodified Transformers
5.20.1 and PyTorch 2.13.0+cu130. See the [CLI and HTTP guide](../inference/audio-transcription.md)
and [independent reference recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/qwen/qwen3_asr.md#qwen3-asr).

## Library boundaries

| Owner | Contract |
| --- | --- |
| `Config::from_json` | Reads the native HF `audio_config` and `text_config` without building either component. Loading checks the supported modes; the audio encoder checks its chunk and head geometry. |
| `Frontend` | Finite normalized mono 16 kHz F32 waveform to F32 128-bin log-mel features and valid frame count |
| `Model::load` | Native dense BF16 safetensors with adjacent configuration, ordinary placement and resident loading |
| `Model::load_with_options` | Set `LoadOptions::resident` for memory limits and progress, select training or apply a saved adapter. |
| `Model::encode` | BF16 `[128,padded_frames]` to `[audio_rows,text_hidden_size]` |
| `Model::prepare_embeddings` | Replace one contiguous audio-placeholder run with projected audio |
| `Model::forward_embeddings` | Full causal teacher-forced decoder evaluation, all or last-row logits |
| `Model::session` | Request-owned BF16 paged KV with an exact logical capacity |
| `TextProcessor` | Checkpoint template/tokenizer, language selection, placeholder expansion and output parsing |
| `Recognizer::resolve` | Bounded processor metadata and captured file sources, without a numerical device or resident weight payload |
| `Recognizer::validate_request` | Check controls and prepare the decoder prefix for a known sample count before opening a device |
| `Recognizer::transcribe` | Validate and transcribe one bounded recording to text, language, generated IDs, stop reason and duration |

The native HF artifact is distinct from original `thinker.*` exports and
forced-alignment checkpoints. Neither those formats nor GGUF are supported.
The serving `Recognizer` requires dense BF16 weights. The frontend retains F32
arithmetic until encoder input conversion. The tied token embedding and output
projection share one physical weight declaration.

For teacher-forced training, pass fixed BF16 mel frames to `encode`, insert the
result into the audio-placeholder run with `prepare_embeddings`, then call
`forward_embeddings` with `Logits::All`. Use only the rows that predict
transcript tokens (including EOS) for cross-entropy, with targets shifted once.
Pass `LoadOptions { mode: clumsy_nn::LoadMode::Training, ..Default::default() }`
to `Model::load_with_options`. `parameters()` exposes the audio encoder, projector
and text decoder, counting the tied weight once. Set
`lora: Some(clumsy_nn::LoraConfig { targets: Box::new(["model.multi_modal_projector.linear_2".into()]), rank: 4, alpha: 8. })`
to freeze the checkpoint and train only the audio-to-text projector's A and B
factors. Both modes use the same transcript loss. An adapter run can
[recompute the text decoder layers during backward](../training/lora.md#recompute-blocks-instead-of-retaining-activations). The frontend is not
differentiated; mutable KV sessions and the serving `Recognizer` remain inference-only.

With the `ggml` feature, setting `projector_qat: Some(format)` in training mode without LoRA
starts from dense BF16 weights and trains only `model.multi_modal_projector.linear_2.weight`.
The forward pass uses the deployment encoding (tested with `Q8_0`); the optimizer
updates a BF16 master through the same transcript loss. Use
`model.placement().export(&file, clumsy_nn::ExportRequest::Qat { mode: clumsy_nn::QatExport::Full, metadata: &Default::default() }).await?`
to save inference weights, not an adapter or a resumable training checkpoint.
Put the original `config.json` beside the file and reopen it with `Model::load(file, device)`.
Only the projector weight is packed; its bias and the acoustic and language weights stay BF16.

To reattach a local PEFT adapter without training or merging the base, open it
with `clumsy_nn::peft::AdapterFile::open(adapter_dir).await?` and pass the result in
`LoadOptions { adapter: Some(adapter), ..Default::default() }` to
`Model::load_with_options`, or set `TranscribeOptions::adapter` for recognition.
Frozen inference accepts only `model.multi_modal_projector.linear_2`; a file
that also targets another module is rejected in full.

```rust,ignore
use clumsy_nn::Device;
use clumsy_transformer::{PretrainedOptions, transcription::{Recognizer, TranscribeOptions}};

// Execute inside the application's Clumsy runtime.
let source = Recognizer::resolve("/models/qwen3-asr-0.6b-hf", PretrainedOptions::default()).await?;
let request = source.validate_request(mono_16khz_samples.len(), TranscribeOptions {
    max_new_tokens: 128,
    language: Some("th".into()),
    prompt: Some("Clumsy Tensor".into()),
    ..Default::default()
})?;
let device = Device::Cpu;
let result = clumsy_runtime::nested(async {
    request.transcribe(&mono_16khz_samples, device.clone()).await
}).await;
device.synchronize().await?;
let transcription = result?;
```

Library input is 1–480,000 finite samples in `[-1,1]`. The application adapter
accepts bounded WAV/WebM/Opus and normalizes it to this mono 16 kHz boundary.
Output defaults to 128 tokens and accepts 1–512, provided the actual prompt and
output fit the checkpoint context. Batch processing, live audio, long-audio
seeking, translation, timestamps and partial-transcript streaming are unsupported.

## Features, chunks and attention

Signals shorter than 8,000 samples are zero-padded to 0.5 seconds before the
centered reflected STFT. The periodic Hann has length 400, hop 160 and 201
one-sided bins. The shared frontend preserves magnitude-then-square ordering,
Slaney coefficients, log10 floor and `(log_mel + 4) / 4` normalization.

After the final STFT frame is removed, valid frames are
`floor(max(samples,8000)/160)`. Normalized mel features are padded with literal
zeros to a multiple of 100 frames. Each complete chunk goes through all three
stride-two convolutions, GELU and convolution projection before valid output
rows are gathered. Cropping a partial chunk before convolution changes its
boundary conditions and is not equivalent.

For `f` valid frames, audio rows are `13*(f/100) + ceil((f%100)/8)`, using integer
division. The 30-second limit yields 390 rows. Stock encoder attention separates
800-frame windows, each containing 104 projected rows, with a shorter final
window when needed. Position indices restart for each 100-frame convolution
chunk; encoder attention does not mix adjacent inference windows.

## Prompt, language and output

The original BPE/ByteLevel tokenizer and `chat_template.jinja` own role
boundaries. The processor expands exactly one `<|audio_pad|>` marker to the
encoded row count. Optional context/hotwords occupy the system prompt and are
bounded to 4,096 UTF-8 bytes. The processor accepts the checkpoint's 30 language
codes or full names, case-insensitively; surrounding whitespace is not accepted.
The complete code/name mapping is exported as `LANGUAGES`.

Omitting `language` asks the model to generate a language header. A forced
language prefills `language NAME<asr_text>` after the assistant boundary, so
only transcript text is generated. `<asr_text>` is an ordinary tokenizer token
in this artifact and must survive special-token skipping. Parsing separates
the first delimiter and language header, preserves literal later delimiters
and transcript repetitions, and suppresses an incomplete language header.
It does not apply the upstream repetition cleanup.

Generated IDs exclude the full input prompt and include EOS when emitted.
The selected EOS set is `[151643,151645]`. `finish_reason="stop"` means EOS;
`"length"` reports an explicit partial result. A partial result can have empty
text when generation ends before the language/header delimiter. Raw IDs remain
available. Language support in the interface does not establish recognition
accuracy for every accepted language.

## Loading, memory and cleanup

Required sidecars are `config.json`, `processor_config.json`,
`generation_config.json`, `tokenizer.json`, `tokenizer_config.json` and
`chat_template.jinja`. Hub resolution pins subsequent files to the commit
resolved for configuration and requires `model.safetensors`. Local archives
use the ordinary safetensors/index source discovery. Keep captured checkpoint
files immutable while a transcriber exists.

`generation_config.json` must request the greedy decoding this transcriber
runs. Sampling, beam search, the Hub-hosted constrained, contrastive and DoLa
decoding methods, suppression lists, forced tokens, active logits processors,
stop strings, a time limit and token healing are rejected before weights are
opened. That includes the encoder-input repetition penalty and n-gram size,
which Transformers applies to the prompt. Inactive values pass: absent or
`null`, `do_sample: false`, `num_beams: 1`, a penalty or guidance scale of `1`
or `1.0`, a `penalty_alpha` of at most 0, zero n-gram and minimum lengths,
`token_healing: false`, and empty suppression, banned-word, stop-string or
forced-decoder lists, although Transformers raises on an empty banned-word or
stop-string list. Integer controls must be non-negative JSON integers, and
boolean controls JSON booleans. A saved `eos_token_id` must name the same set
as `config.json`, in any order. An absent or `null` saved EOS keeps
`config.json`'s set, whereas Transformers would then stop only at the length
limit.

The cache holds `prompt_tokens + max_new_tokens - 1` logical positions, rounded
to 16-token physical pages. For the selected stock model, a 30-second empty
context prompt has 405 tokens. With the maximum 512-token output, its 916
logical positions round to 928 and require 106,430,464 KV bytes (about 101.5 MiB).
Allocating all 65,536 configured positions would require 7 GiB; requests do not
reserve that full context. Session position publishes after successful work;
an over-capacity append leaves its logical position unchanged, and reset clears
the position before reuse.

Admission includes resident weights and transfer staging, supplied PCM,
frontend/encoder/decoder intermediates, projected audio, prompt embeddings,
last-row logits, decoded text bounds and physical KV pages. Caller workspace
is additional. Phase memory reports are declared-backing checks and availability
snapshots, not process RSS limits or a global device reservation.

Every call owns its numerical model, audio and cache. The server uses the
existing FIFO and text suspend/restore path. Library cancellation must retain
an I/O scope until accepted file operations complete, then synchronize the
device before releasing admission. Dropping the transcription future alone is
insufficient to establish cleanup.

## Numerical qualification limits

BF16 reference comparisons use the
[shared non-text numerical policy](../development/testing.md#non-text-bf16-and-f32-references).
The seeded tiny CUDA and HIP reference tests pass at the captured convolution,
encoder, embedding, full-logit and cached-logit boundaries. Tiny CPU BF16 logits
pass the separate perplexity-within-1% gate. The captured F32 frontend cases
pass on CPU, CUDA and HIP under their unchanged F32 gate. A complete-window
isolation probe also checks a deliberately unwindowed negative control, so an
insensitive BF16 perturbation cannot count as evidence of correct window separation.

The selected trained CUDA cases reproduce exact reference tokens, text,
language and EOS for English, synthesized Mandarin, and forced Chinese with
context. Their F32 features pass. **The trained CUDA and HIP checks fail the
BF16 policy** at the audio, embedding and teacher-logit boundaries for all
three cases. The decoder still differs with saved HF audio features, so the
encoder alone cannot explain the failures.

These bounded functional results do not establish complete numerical parity,
accuracy across 30 languages or long-form quality. Trained CPU qualification
has not been run. See the
[current qualification matrix and reference recipes](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#current-bounded-qualification)
for the executed native scope, reproduction commands and remaining boundaries.
