# Whisper speech transcription

`clumsy_transformer::whisper` provides an audio-conditioned F32 encoder/decoder,
its native log-mel frontend, and bounded English transcription. It uses the
existing archive, placement, loading, tensor and device owners. It has a separate
task-specific API because encoder audio states are part of its input contract.

The first trained checkpoint target is `openai/whisper-tiny.en`, with dense F32
weights. The model does not silently convert its weights, attention or features
to BF16. See [transcription CLI and HTTP](../inference/audio-transcription.md)
for application inputs and [reference checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/whisper.md#whisper-f32)
for reproducible numerical qualification.

## Library boundaries

| Owner | Input and result |
| --- | --- |
| `whisper::Model::load` | Local HF directory or safetensors/index file with adjacent configuration; ordinary resident loading |
| `Model::load_with_options` | Set `whisper::LoadOptions::resident` for memory limits and progress. Set `mode` to `clumsy_nn::LoadMode::Training` to train the dense F32 weights. With `lora: Some(config)`, `Model::parameters()` exposes only the selected Linear adapter factors. |
| `Model::encode` | F32 `[num_mel_bins, 2*max_source_positions]` to `[max_source_positions, d_model]` |
| `Model::decode` | Explicit encoder tensor and decoder-prefix IDs to all logits or the last vocabulary row |
| `Model::prepare_decoder` | Prepare the encoder keys and values once for repeated full-prefix inference on the same audio |
| `Model::forward` | Combined encoder and teacher-forced full-prefix decoder |
| `WhisperFrontend` | F32 mono waveform on its coefficient tensor's owner to F32 `[mel_bins,3000]` |
| `transcription::Recognizer::resolve` | Select Whisper or Qwen3-ASR from checkpoint metadata and capture local or Hub assets without a device or resident weights |
| `Recognizer::transcribe` | Finite normalized mono 16 kHz samples to text, language, generated IDs, stop reason and duration |

The library waveform contract remains 16 kHz. The
[CLI/HTTP adapter](../inference/audio-transcription.md#wav-contract) accepts
bounded 8–48 kHz WAV input and resamples it before calling the library.

The model loads the checkpoint's encoder position table and learned decoder
positions. Attention uses ordinary F32 matmul/softmax, including pre-scaled
queries, causal decoder self-attention and unmasked encoder/cross attention.
The encoder and decoder can have different head counts and feed-forward widths;
decoder cross-attention uses the decoder head count.
The output projection shares the token embedding's canonical weight declaration.
`Logits::Last` slices hidden states before projecting to the vocabulary.
The model retains neither audio nor token history after a call. Transcription
keeps each layer's F32 cross-attention keys and values for one request. Decoder
self-attention still evaluates the full token prefix at every step.

To apply a local PEFT LoRA without merging it into the base, open it with
`clumsy_nn::peft::AdapterFile::open(adapter_dir).await?` and pass the result in
`whisper::LoadOptions { adapter: Some(adapter), ..Default::default() }`
to `Model::load_with_options`, or set `TranscribeOptions::adapter` for recognition.
The directory contains `adapter_config.json` and
`adapter_model.safetensors`. This inference option accepts decoder cross-attention
value projections (`model.decoder.layers.N.encoder_attn.v_proj`); it rejects the
whole adapter if any target is unsupported. Both ordinary and prepared decoding
use the frozen factors. For HTTP, set `decoder_adapter` on the
[transcription server configuration](../inference/audio-transcription.md), not on the upload.

For teacher-forced training, supply fixed mel features and the transcript
without its final token to `Model::forward` with `Logits::All`. Take
cross-entropy against the transcript without its first token. Shift once:
each decoder row predicts the next token. This loss reaches both the audio
encoder and the tied decoder embedding/output weight. `Recognizer` remains
inference-only; greedy token selection and waveform preprocessing are not
part of this training path.

With the `ggml` feature, set `cross_attention_value_qat: Some((layer, format))` in
training mode to update only `model.decoder.layers.{layer}.encoder_attn.v_proj.weight`.
The source is dense F32; the optimizer sees one F32 master, while the forward
pass uses its selected block encoding. Biases and all other weights stay frozen. Export
with `model.placement().export(&path, clumsy_nn::ExportRequest::Qat { mode: clumsy_nn::QatExport::Full, metadata: &Default::default() }).await?`.
Keep the original `config.json` beside the exported file and reopen it with
`Model::load`. This is a standalone deployment checkpoint, not a LoRA adapter
or an optimizer checkpoint.

```rust,ignore
use clumsy_nn::Device;
use clumsy_transformer::{PretrainedOptions, transcription::{Recognizer, TranscribeOptions}};

// Call inside the application's Clumsy runtime.
let source = Recognizer::resolve("/models/whisper-tiny.en", PretrainedOptions::default()).await?;
let device = Device::Cpu;
let result = clumsy_runtime::nested(async {
    source.transcribe(&mono_16khz_samples, device.clone(), TranscribeOptions {
        max_new_tokens: 128,
        ..Default::default()
    }).await
}).await;
// Await the request's file-I/O scope above, then drain the native device.
device.synchronize().await?;
let transcription = result?;
```

`Recognizer` accepts 1–480,000 samples in `[-1,1]`. Whisper requires an English-only
80-mel checkpoint with 3000 feature frames, no timestamps, and greedy single
sequence output. The two-token prefix comes from the checkpoint's start and
no-timestamps identities. Permanent and first-step suppression come from its
generation configuration; EOS becomes available after the first generated token.
Text rendering decodes the complete byte-level token sequence before removing
timestamp text, as in the selected HF tokenizer. It preserves raw generated IDs
and the checkpoint's generation-time suppression rules. Explicit saved task or
language controls are rejected; legacy forced tokens are checked when generation
metadata does not supply them.

Other saved controls that would change HF Whisper's greedy output are rejected
rather than ignored: `num_beams` other than 1, a repetition penalty or guidance
scale other than 1, n-gram blocking, minimum lengths, forced BOS or EOS tokens,
banned words, sequence bias, length decay, watermarking, the Hub-hosted
constrained, contrastive and DoLa decoding methods, stop strings, a time limit,
token healing, and the segment thresholds `no_speech_threshold` and
`logprob_threshold`: segment fallback and skipping are not implemented, and
Transformers 5.20.1 raises on a saved value in its default call. For these
controls `null` counts as absent, a penalty or scale of `1` equals `1.0`, and an
empty banned-word or stop-string list is inactive, although Transformers raises
on either. Integer controls must be non-negative JSON integers and
`token_healing` a JSON boolean, so `1.0`, `-1` or `token_healing: 0` is refused
even where Transformers would treat it as inactive. Saved `do_sample` and
`temperature` are ignored, as in HF Whisper, which takes sampling from its
`temperature` argument. For the same reason `compression_ratio_threshold`, which
only retries a segment at the argument's next temperature, never acts and is not
read. Encoder-input penalties do not act on audio features and are not read.

The returned IDs exclude the control prefix and include EOS when reached.
`finish_reason="stop"` means EOS; `"length"` explicitly identifies a partial
result at the output bound. The bound must fit after the two control tokens;
tiny.en therefore accepts at most 446 new tokens. Omit `language` or pass `en`
or `English` (case-insensitive); the result reports `English`. Caller prompts, beam search,
temperature sampling, multilingual tasks, timestamp output, long-audio seeking,
alignment, quantized weights and token-history caching remain outside this boundary.

## Assets and ownership

Required sidecars are `config.json`, `preprocessor_config.json`,
`generation_config.json`, `tokenizer.json` and `tokenizer_config.json`.
Hub resolution anchors on configuration and pins all subsequent files to that
immutable commit in the normal shared cache. The Hub path currently requires
`model.safetensors`; local sources also use the standard safetensors index
discovery. Hub resolution accepts the normal revision, cache and offline options.
Whisper currently resolves repository-root assets rather than a subfolder.
The tokenizer must use its BPE model and direct ByteLevel decoder. Custom decoder
pipelines are rejected before opening the weight source because they can expand
text beyond the declared byte-level rendering bound.

Captured file sources are forked for each request without reopening a later
pathname generation. Keep those files immutable while a transcriber exists.
Configuration/tokenizer resolution does not retain a device or a resident model.
The inference adapter serializes work through the shared FIFO, releases text at
the request head, and retains cleanup ownership through accepted file-I/O
completion and native device drain. Library callers that support cancellation
should select cancellation against the transcription future **inside** a
request-owned runtime scope, then await the scope and synchronize the device.
Dropping an accepted file read abandons its result but does not release its
staging buffers until the underlying operation completes.

`TranscribeOptions::load` uses the ordinary resident weight budget, loading
blocks, memory policy and progress observer. Request admission additionally
charges supplied samples, frontend intermediates, encoder states, the eager
score/probability tensors, retained cross-attention keys and values, decoder
working tensors and last-row logits.
`workspace_bytes` declares extra backend scratch. These declarations are
availability snapshots and declared-backing checks, not global reservations or
claims about total process RSS and driver memory.

## Feature construction

Short signals are zero-padded to 480,000 samples before centered reflected STFT.
The periodic Hann has length 400, hop is 160 and one-sided output has 201 bins.
The final STFT frame is removed. Rounded complex magnitude is squared, multiplied
by the Slaney mel bank, clamped to `1e-10`, transformed with log10 and floored
at each recording's maximum minus eight. Features are `(log_mel + 4) / 4`.

`clumsy_transformer::mel_filters(80|128)` constructs the coefficients in F64 and narrows after
normalization, matching the selected HF processor's construction. Older
checkpoint JSON may contain a serialized table; the upstream processor
regenerates it, and the native asset layer follows that behavior. The standalone
frontend supports both 80 and 128 banks, but the bounded English transcriber is
qualified separately for its 80-bin checkpoint.

`*_observed` APIs expose ordinary intermediate tensors for independent checks.
Observers do not replace the arithmetic. The shared [spectral operations](../tensors/spectral.md)
keep the signal on its selected execution owner. Numerical qualification,
transcript agreement and elapsed-time measurements are distinct evidence.

## Numerical qualification limits

The selected real-speech `whisper-tiny.en` CUDA case meets the strict F32 feature,
encoder and teacher-logit comparisons and reproduces the reference greedy token
sequence. This does not establish complete frontend parity: pure-tone fixtures
still miss the unchanged strict gate in very low-energy log-mel bins on both CPU
and CUDA. Controlled replay attributes these measured differences to FFT rounding
amplified by the logarithm; no tolerance has been relaxed. The shared Stockham
transform and the reference's MKL/cuFFT transforms have different rounding paths.

The real CPU case meets the feature and encoder comparisons but misses some
near-zero teacher logits at the strict F32 gate, including when the decoder
receives saved HF encoder states. A separate CPU CLI run reproduces the exact
reference greedy IDs, text and EOS; transcript agreement does not waive the
teacher-logit gate. The CPU BF16 perplexity policy does not waive this F32 result.
Recorded native HIP runs passed the seeded model checks and the selected trained
English transcript, tokens and EOS, but missed the F32 gate in low-energy frontend
log-mel bins and in the trained teacher-logit comparison; see the
[HIP checks](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/MANUAL_TESTS.md#native-hip-non-text-checks). See the
[reference recipes and current results](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/manual-tests/whisper.md#whisper-f32)
before treating the overall Whisper numerical qualification as complete.
