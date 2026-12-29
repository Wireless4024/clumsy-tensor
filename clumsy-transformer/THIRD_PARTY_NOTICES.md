# Third-party notices

Original Rust integration and exporter code retain the project's MIT OR
Apache-2.0 license choice. Complete texts are shipped as [LICENSE-MIT](LICENSE-MIT)
and [LICENSE-APACHE](LICENSE-APACHE).

The Apache-2.0 adaptations below include the shared device rotary tables in
`src/rotary/tables.rs` (Gemma 4, Qwen3.5, Qwen3-VL, Qwen3-TTS and Qwen-Image)
and the affine rounding rules in `src/weights/norm.rs` (Gemma 4 and Qwen3.5).

## Encoding policy design research

The separation of a physical codec from a per-model export policy was researched
against llama.cpp's
[`src/llama-quant.cpp` at `94be107ac2f2069d8751950487fa7c117242111f`](https://github.com/ggml-org/llama.cpp/blob/94be107ac2f2069d8751950487fa7c117242111f/src/llama-quant.cpp)
and its [MIT license](https://github.com/ggml-org/llama.cpp/blob/94be107ac2f2069d8751950487fa7c117242111f/LICENSE).
This was design research, not a source import. The final
`src/model/encoding.rs` balanced policy implements the requested progressive
three-band schedule over original model-layer indices, rather than llama.cpp's
sensitive-role/traversal-position rules. Its logical projection eligibility moves
the existing Clumsy checkpoint policy into a typed model owner. No llama.cpp
numerical encoder, positional selection implementation or test vectors are
included. The original Rust policy and integration retain the license choice
stated above; existing numerical codecs retain their own package provenance.

## Optional image decoding

The optional `image-io` adapter calls the public API of separately compiled
[image 0.25.10](https://github.com/image-rs/image/tree/v0.25.10), under
MIT OR Apache-2.0, with only PNG, JPEG and WebP codec features enabled. The
adapter is original integration code. Its linked codec dependencies retain
their own license terms; distributors must account for the selected Cargo graph.

The crate versions named here are the ones `Cargo.lock` records. A manifest
accepts compatible later releases unless it pins one with `=`.

## Optional Hub acquisition

Hub integration uses the public APIs of separately compiled
[hf-hub 1.0.0](https://crates.io/crates/hf-hub/1.0.0), under Apache-2.0,
[Tokio 1.53.3](https://crates.io/crates/tokio/1.53.3), under MIT, and
[futures-util 0.3.34](https://crates.io/crates/futures-util/0.3.34), under
MIT OR Apache-2.0. The Clumsy acquisition wrapper is original integration code;
these dependencies retain their own terms.

Inside this workspace, `hf-hub` is patched to the vendored 1.0.0 source with the
Xet progress-task ownership fix from
[upstream PR #205](https://github.com/huggingface/hf-hub/pull/205), revision
`2b55e860a331a547600e75259165a8837bf6fb42`. The
[vendor inventory](../vendor/hf-hub/THIRD_PARTY_NOTICES.md) records the release
base, modifications and complete upstream license. Cargo's root patch does not
propagate to dependents. Clumsy pins and checks ordinary HTTP downloads when
the public metadata lookup returns Hub headers. Xet and SDK fallback transfers
(including redirects that lose those headers) use the selected client's
guarantees. The vendored fixes for Xet progress cancellation and non-Xet cache
downloads do not apply to the registry client on those paths.

This inventory does not describe the complete optional HF/Xet/TLS dependency
closure. Binary distributors must account for the graph selected in `Cargo.lock`.

## DSpark draft model

`src/dspark.rs` independently implements the low-rank scoring and vocabulary
mapping used by the [Qwen3.5-2B-DSpark-v2 checkpoint](https://huggingface.co/rasyosef/Qwen3.5-2B-DSpark-v2/tree/9e50f02cf757e3693170b84982c7f2f9260371de)
using Clumsy Tensor operations. Its draft network and
`src/dspark/inference.rs` adapt the context-KV precompute and query-block
forward of `vllm/model_executor/models/qwen3_dspark.py` and `qwen3_dflash.py`
from [vLLM 0.34.0](https://github.com/vllm-project/vllm) (Apache-2.0,
copyright contributors to the vLLM project) to the attributed dense Qwen core
and a paged attention history. The checkpoint weights are not shipped.

## Qwen3 text embeddings

`src/qwen/qwen3_embedding.rs` and its `source.rs` are original task, metadata,
GGUF binding, pooling and normalization integration over the existing attributed
dense Qwen core. Their contract follows the official
[Qwen3-Embedding-0.6B model card and metadata](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3)
and [Q8_0 export](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/tree/370f27d7550e0def9b39c1f16d3fbaa13aa67728),
whose cards declare Apache-2.0. These checkpoint assets are not shipped in the
source package. `tests/fixture_generators/qwen3_embedding.py` is an original
reference driver invoking unmodified Transformers 5.20.1 Qwen3Model and
AutoTokenizer with PyTorch. It does not vendor a Python model implementation.

## Qwen3-TTS speech synthesis and codec

The native BF16 CustomVoice/VoiceDesign/Base generator, ECAPA speaker encoder and F32 12 Hz codec adapt the Apache-2.0 Qwen3-TTS source at commit
[`022e286b98fbec7e1e916cb940cdf532cd9f488e`](https://github.com/QwenLM/Qwen3-TTS/tree/022e286b98fbec7e1e916cb940cdf532cd9f488e).
The applicable complete license is shipped as [LICENSE-APACHE](LICENSE-APACHE).

| Donor source | Local destination and adaptation |
| --- | --- |
| [`configuration_qwen3_tts.py`](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/core/models/configuration_qwen3_tts.py) | `generator/config.rs`: typed generator metadata and checked explicit attention geometry |
| [`modeling_qwen3_tts.py`](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/core/models/modeling_qwen3_tts.py) | `src/qwen/dense.rs`, `generator.rs` and `generator/generation.rs`: shared dense Qwen stack and request-owned paged cache; talker, code predictor, frame embedding and generation ordering |
| [`qwen3_tts_model.py`](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/inference/qwen3_tts_model.py) | `generator/text.rs` and `synthesis.rs`: speech text/instruction wrappers and model-family component contracts; native streaming orchestration is original integration code |
| [`configuration_qwen3_tts_tokenizer_v2.py`](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/core/tokenizer_12hz/configuration_qwen3_tts_tokenizer_v2.py) | `src/qwen/qwen3_tts/codec/config.rs`: typed metadata and checked supported geometry |
| [`modeling_qwen3_tts_tokenizer_v2.py`](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/core/tokenizer_12hz/modeling_qwen3_tts_tokenizer_v2.py) | `codec.rs` and `codec/{layers,transformer,stream}.rs`: normalized split RVQ, rotary/sliding transformer, causal convolution, ConvNeXt, SnakeBeta and waveform clamp; original streaming orchestration retains compact causal input history and F32 sliding K/V over the same graph |
| Transformers 4.57.3 [`masking_utils.py`](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py) | `codec/transformer.rs`: eager causal sliding-window bounds and finite minimum mask value |
| Transformers 4.57.3 [`generation/logits_process.py`](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/generation/logits_process.py) | `generator/{generation,sampling}.rs`: semantic control suppression, repetition penalty, temperature, top-k and cumulative top-p filtering |
| Transformers 4.57.3 [`convert_slow_tokenizer.py::Qwen2Converter`](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/convert_slow_tokenizer.py) | `generator/text.rs`: NFC, Qwen2 regex and ByteLevel reconstruction through Rust Tokenizers from local vocabulary, merges and added-token metadata |

The Qwen donor files carry Copyright 2026 The Qwen team, Alibaba Group and the
HuggingFace Inc. team. All rights reserved. The masking source carries Copyright
2025 HuggingFace Inc. team. All rights reserved. Adapted Rust files preserve the
Apache permission/disclaimer and identify the modifications: checked host codes,
native BF16/F32 Tensor/NN composition, ordinary resident placement/loading, explicit
weight leases, paged KV, native Philox draws and diagnostic observations. The
logits-processing source carries Copyright 2024 The HuggingFace Inc. team and
Google DeepMind. The tokenizer converter carries Copyright 2018 The HuggingFace
Inc. team. Qwen2 tokenizer behavior uses the installed `tokenizers` API with
the checkpoint's original vocabulary, merges and added tokens; no Python tokenizer
implementation is vendored. The speaker encoder translation lives in `src/qwen/qwen3_tts/speaker.rs` and
`speaker/{config,frontend,layers}.rs`: native ECAPA TDNN, Res2Net, SE, attentive
statistics pooling and the dedicated magnitude/log-mel frontend. It adapts
`Qwen3TTSSpeakerEncoder`, its layer classes and `extract_speaker_embedding` from
the same modeling/configuration sources. No speech-tokenizer waveform encoder or
custom kernel implementation is copied into this package.

`tests/fixture_generators/qwen3_tts_{codec,custom_voice,synthesis,sampling,speaker,voices}.py` are
original reference drivers. They import unchanged pinned donor classes and actual
Transformers processors and capture module calls without replacing their arithmetic.
Seeded codebooks and weights are saved for native comparison; generated
models, reference tensors and downloaded Python sources remain in ignored paths.
The separate producer environment uses Transformers 4.57.3 and PyTorch; their
licenses apply to those separately installed tools, not to a vendored dependency.
`tests/fixture_generators/qwen3_tts_sources.py` is an original standard-library
acquisition helper for these pinned source, license and model-metadata inputs.

The selected stock reference is the generator and paired `speech_tokenizer` of
[`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/85e237c12c027371202489a0ec509ded67b5e4b5),
revision `85e237c12c027371202489a0ec509ded67b5e4b5`; its model card declares
Apache-2.0. The standalone
[`Qwen/Qwen3-TTS-Tokenizer-12Hz`](https://huggingface.co/Qwen/Qwen3-TTS-Tokenizer-12Hz/tree/7dd38ad4e9bad454aae9cd937d0cd577604fe229)
configuration and header were inspected separately. Trained weights, tokenizer
assets and source downloads are not included in the source package.

The speaker frontend's mel-filter coefficient construction separately adapts
[librosa 0.11.0 `filters.py::mel`](https://github.com/librosa/librosa/blob/0.11.0/librosa/filters.py)
and [`core/convert.py`](https://github.com/librosa/librosa/blob/0.11.0/librosa/core/convert.py).
It preserves the F32 triangle assignment before Slaney area normalization.
The ISC copyright, permission and disclaimer are retained in
`src/qwen/qwen3_tts/speaker/frontend.rs`; this is a separately licensed portion,
reflected by `AND ISC` in the package metadata. No librosa runtime dependency is
introduced.

Additional selected stock sources are
[1.7B VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign/tree/5ecdb67327fd37bb2e042aab12ff7391903235d3)
and [0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/tree/5d83992436eae1d760afd27aff78a71d676296fc),
whose model cards declare Apache-2.0. Weights and generated reference assets
remain outside the distributed source package.

## Qwen3-ASR speech transcription

The native BF16 ASR integration adapts the inspected Hugging Face Transformers
**5.20.1** distribution. Versioned sources identify the donor files; no exact
Git commit is inferred for the installed release.

| Donor source | Local destination and adaptation |
| --- | --- |
| [`configuration_qwen3_asr.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_asr/configuration_qwen3_asr.py) | `src/qwen/qwen3_asr/config.rs`: native HF metadata and checked audio/text geometry |
| [`modeling_qwen3_asr.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_asr/modeling_qwen3_asr.py) | `src/qwen/qwen3_asr.rs` and `qwen3_asr/{config,encoder}.rs`: chunked convolutions, valid lengths, positions, separate attention windows, projector, audio replacement and tied output |
| [`feature_extraction_qwen3_asr.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_asr/feature_extraction_qwen3_asr.py) | `qwen3_asr/frontend.rs`: waveform padding, valid-frame accounting and literal-zero mel padding around the shared F32 frontend |
| [`processing_qwen3_asr.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_asr/processing_qwen3_asr.py) and [`audio_utils.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/audio_utils.py) | `qwen3_asr/text.rs`: language names/codes, checkpoint prompt rendering, placeholder expansion and delimiter interpretation |

The ASR donor files carry Copyright 2026 The HuggingFace Inc. team. All rights
reserved. The audio utility notice is Copyright 2023 The HuggingFace Inc. team
and the librosa & torchaudio authors. These files are Apache-2.0; the complete
license is shipped in [LICENSE-APACHE](LICENSE-APACHE). Adapted Rust files retain
the notices and identify the modifications.

The shared dense decoder/cache in `src/qwen/dense.rs` retains the Qwen3-TTS
provenance above. Shared F32 log-mel arithmetic and Slaney coefficients in
`src/audio.rs` retain the Whisper/Transformers provenance below. ASR adds checked
batch-one composition over these owners without copying another decoder kernel,
FFT implementation or audio codec. Admission, captured archive loading and
service orchestration are original integration code. Output parsing preserves
transcript repetitions instead of applying the donor's repetition cleanup.

`tests/fixture_generators/qwen3_asr.py`, `qwen3_asr_frontend.py` and
`qwen3_asr_pretrained.py` are original drivers invoking actual installed HF
model/processor methods. They capture seeded numerical weights, zero-weight
serving fixtures, frontend/prompt answers and supplied trained-model results.
Generated tensors, checkpoint assets and speech inputs remain in ignored
storage; they are not included in the source package.

The selected trained artifact is
[`Qwen/Qwen3-ASR-0.6B-hf`](https://huggingface.co/Qwen/Qwen3-ASR-0.6B-hf/tree/7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c),
revision `7f1569a48a89f3e3f4dc3a5c9d28bddd903bc76c`. Its model card declares
Apache-2.0. This identifies the native HF model, processor, tokenizer and
template; original `thinker.*` exports have a different contract. English and
Mandarin inputs are attributed under [Optional speech recording](#optional-speech-recording).

## Whisper speech transcription

The F32 Whisper integration adapts the inspected Hugging Face Transformers
**5.20.1** distribution. The following versioned public sources identify the
donor files; no exact Git commit is inferred for that installed release.

| Donor source | Local destination and adaptation |
| --- | --- |
| [`modeling_whisper.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/modeling_whisper.py), [`configuration_whisper.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/configuration_whisper.py) | `src/whisper/model.rs` and `src/whisper/model/layers.rs`: typed configuration, convolutional encoder, pre-normalized self/cross attention, exact GELU, positions and tied decoder output |
| [`feature_extraction_whisper.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/feature_extraction_whisper.py) | `src/audio.rs`: shared F32 magnitude-then-square, mel/log/floor/normalization order and observable intermediates; `src/whisper/frontend.rs` retains the bounded Whisper waveform contract |
| [`audio_utils.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/audio_utils.py) | `src/audio.rs`: Slaney conversion, triangular filters and area normalization in F64 before F32 narrowing; `src/whisper/assets.rs` re-exports the coefficient constructor |
| [`generation_whisper.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/generation_whisper.py), [`tokenization_whisper.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/whisper/tokenization_whisper.py), [`tokenization_utils_base.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/tokenization_utils_base.py), [`tokenization_utils_tokenizers.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/tokenization_utils_tokenizers.py) | `src/whisper/assets.rs`: bounded English control-token policy, checkpoint suppression metadata, timestamp filtering during rendering and tokenizer cleanup |

The model donor notice is:

> Copyright 2022 The OpenAI Authors and The HuggingFace Inc. team. All rights reserved.

The configuration and Whisper tokenizer files carry:

> Copyright 2022 The HuggingFace Inc. team. All rights reserved.

The feature extractor carries Copyright 2022 The HuggingFace Inc. team;
the generation implementation carries Copyright 2024 The HuggingFace Inc. team;
the shared tokenizer utilities carry Copyright 2020 The HuggingFace Inc. team.
The audio utility notice is:

> Copyright 2023 The HuggingFace Inc. team and the librosa & torchaudio authors.

These files are Apache-2.0. The distribution's additional notice is Copyright
2018- The Hugging Face team. All rights reserved. The complete applicable license
is shipped in [LICENSE-APACHE](LICENSE-APACHE), and adapted Rust files retain
their donor permission/disclaimer and modification notices.

Changes include Rust Tensor/NN composition, checked batch-one F32 contracts,
ordinary captured archives and resident placement/loading, explicit encoder
conditioning, full-prefix greedy decoding, bounded request-owned state and
error/cancellation cleanup. The shared native FFT/STFT implementation is owned
by the compute/tensor spectral modules; no PyTorch FFT implementation or CUDA
library is copied into this package. Original integration and API-driver code
retain the project's MIT OR Apache-2.0 choice.

`tests/fixture_generators/whisper_model.py`, `whisper_frontend.py`,
`whisper_serving.py` and `whisper_pretrained.py` are original reference drivers.
They invoke actual HF modules, generation and preprocessing, with pass-through
observations of intermediates. The upstream generation call also uses
[`generation/logits_process.py`](https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/generation/logits_process.py)
(Apache-2.0; Copyright 2024 The HuggingFace Inc. team and Google DeepMind).
The drivers do not contain copied Python model, logit-processor or FFT bodies.
Generated checkpoints and answers remain under ignored `tests/fixtures/generated/`
and are excluded from the source package.

The inspected reference build is PyTorch **2.13.0+cu130**, Git revision
[`cf30153c4c131c8164ee7798e5022d810682e2cb`](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb).
Its [license and dependency notices](https://github.com/pytorch/pytorch/blob/cf30153c4c131c8164ee7798e5022d810682e2cb/LICENSE)
apply to that separately installed tool. The reference records the producer
version/backend and uses eager F32 model attention. Frontend answers observe
each backend's actual Hann and STFT; no replacement coefficients or alternate
forward implementation are injected into the donor.

The original [OpenAI Whisper audio source](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/audio.py)
and [mel-filter archive](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/assets/mel_filters.npz)
were inspected separately at release `v20250625`, revision
`31243bad24cc746f07d4c8bfdd2d974872cb1803`, under
[MIT](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/LICENSE),
Copyright (c) 2022 OpenAI. Those files are not bundled. OpenAI's CPU-created Hann
and packaged mel table are separate provenance/diagnostic references; the
selected numerical oracle remains the unmodified installed HF feature extractor.

The optional trained checkpoint and serving-tokenizer source is
[`openai/whisper-tiny.en`](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063),
revision `87c7102498dcde7456f24cfd30239ca606ed9063`. Its
[model card](https://huggingface.co/openai/whisper-tiny.en/blob/87c7102498dcde7456f24cfd30239ca606ed9063/README.md)
declares Apache-2.0. The source package includes neither trained weights nor
tokenizer assets. The serving fixture creates zero synthetic weights and copies
only the supplied local configuration/tokenizer assets and model card; it does
not read or download the trained weight payload. The small encoder/decoder
fixture is locally seeded and requires no Hub assets.

### Optional speech recording

The English Whisper and Qwen3-ASR qualification recording is LibriSpeech dev-clean
`1272-128104-0000`, 93,680 mono samples at 16 kHz (5.855 seconds). The
[authoritative OpenSLR 12 page](https://www.openslr.org/12/) attributes LibriSpeech
to Vassil Panayotov with Daniel Povey and makes the corpus available under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), using source recordings
from LibriVox. The one-utterance mirror is
[`hf-internal-testing/librispeech_asr_dummy`](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/tree/5be91486e11a2d616f4ec5db8d3fd248585ac07a),
revision `5be91486e11a2d616f4ec5db8d3fd248585ac07a`, configuration `clean`,
validation row 0. The selected transcript and utterance identity are saved with
the source record.

Neither the recording nor its derived WAV is shipped in this package. Keep the
recording's attribution, source/revision, license and any conversion description
with an acquired or redistributed copy. The qualification conversion is FLAC
to mono16k PCM16 WAV without resampling, mixing or trimming. The complete CC BY
4.0 text can be retained from Creative Commons' official
[legal-text repository](https://github.com/creativecommons/cc-legal-tools-data/blob/91780e140892982eb3e0d530591ccbbca0d4690d/docs/licenses/by/4.0/legalcode.txt),
revision `91780e140892982eb3e0d530591ccbbca0d4690d`. The recording's data license
is separate from the source-code and model licenses above.

The optional Mandarin ASR input is `mandarin_voxcpm_zh.wav` from
[`hf-internal-testing/dummy-audio-samples`](https://huggingface.co/datasets/hf-internal-testing/dummy-audio-samples/tree/fc67780d297bce1a105fd36ec8d4b75aa00a7767),
mirror revision `fc67780d297bce1a105fd36ec8d4b75aa00a7767`. The captured mirror
provenance identifies `ref_zh.wav` from
[`adarshxs/voxcpm2-native-generated-audio-user-ref`](https://huggingface.co/datasets/adarshxs/voxcpm2-native-generated-audio-user-ref).
That dataset declares Apache-2.0 and describes VoxCPM2-generated audio; its
metadata identifies the `ref_zh` prompt. This is synthesized speech. No source
repository revision is inferred from the mirror revision.

The acquired sample and derived 16 kHz PCM16 WAV remain in ignored storage with
their provenance. Conversion uses SciPy 1.18.1 `signal.resample_poly` with its
default Kaiser window, ratio 1/3 and rounding to PCM16, yielding 64,000 samples.
Neither audio file ships in this package. Preserve source/mirror identities,
license, provenance and conversion description with any redistributed copy.

## Generated SmolLM3 MLP

`src/gated_mlp.rs` is generated by `tests/fixture_generators/smollm3_mlp.py` from the actual
Hugging Face Transformers **5.20.1** `SmolLM3MLP` forward graph. The inspected donor
is the installed 5.20.1 distribution, file
`transformers/models/smollm3/modeling_smollm3.py`, class `SmolLM3MLP`; its source
and file notice identify Apache-2.0:

https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/smollm3/modeling_smollm3.py

The source file is generated upstream from `modular_smollm3.py`. The imported
topology and explicit constructor relationships retain its notice:

> Copyright 2025 The HuggingFace Inc. team. All rights reserved.

The distribution's Apache-2.0 license also carries:

> Copyright 2018- The Hugging Face team. All rights reserved.

The complete applicable Apache-2.0 text is included in [LICENSE-APACHE](LICENSE-APACHE);
the file-level permission and disclaimer notice is retained in the generated Rust.
The inspected distribution has no additional notice or nested license for this
model. No exact Git commit is asserted for the installed release.

Changes: the supported FX operations and edges are translated to ordinary Rust
calls, with separately authored typed configuration, scoped `VarBuilder` loading,
explicit constructor dimension bindings, native module traits, and last-use
release of intermediate handles. The Python emitter is original project code;
no Python model implementation is copied into it. Native Linear/SiLU/multiply
implementations remain in their existing owners.

The files `recipe.json`, `typed-recipe.json`, `reference.json` and
`reference.safetensors` are generated topology/configuration and test data from the
tiny local checkpoint, not pretrained upstream weights. Generation uses PyTorch
2.13.0+cpu, Transformers 5.20.1 and safetensors 0.8.0. Their purpose is reference
compatibility and archive reconstruction, not a claim of mathematical novelty.
The checked-in JSON examples remain under `tests/fixtures/smollm3/mlp/`; binaries
are generated during setup, not shipped. `tests/fixture.py` prepares
all four files under `tests/fixtures/generated/smollm3/mlp/`, recording their actual
producer versions. The base `smollm3/{config.json,model.safetensors,reference.json}`
bundle is generated by `tests/fixture_generators/smollm3.py`: seed 19 initializes a tiny
local HF model, saves its BF16 parameters, then evaluates the same parameters
in F32 with eager attention for prefix-logit references. This mode constructs
the model locally and does not download pretrained weights.
The separate stock-attention reference `smollm3/reference-bf16-cuda.json`
contains numerical test outputs from that package's tiny local checkpoint, generated
by `tests/fixture_generators/smollm3.py` with PyTorch 2.13.0+cu130 and Transformers 5.20.1
on CUDA. It records native BF16 model execution with BF16 FlashAttention, fresh
prefixes and named cached/batched/replay schedules. The generator calls the actual
HF model and ATen attention primitive; it does not copy their implementation.
The same generator's `--training-fixture` mode writes
`smollm3/training.json` and
`smollm3/training.safetensors` in the generated fixture directory: original full-sequence logits,
shifted/prompt-masked loss and every required parameter
gradient from the actual BF16 HF model and CUDA FlashAttention. PyTorch CUDA
`AdamW` takes one step on F32 master weights using those gradients. The fixture
includes the updated masters, both F32 moments and the rounded BF16 weights.
Its metadata pins PyTorch's revision and Transformers' version. No upstream training loop,
test vectors or autograd implementation are copied.
These are reference-only outputs, not redistributed pretrained model weights.
The independently authored scheduler and trace/replay tools retain MIT OR Apache-2.0.

## Gemma 4 text model

`src/gemma/gemma4.rs` adapts the text configuration, normalization, rotary embedding,
attention, PLE and dense decoder flow from the installed Transformers **5.20.1**
distribution. The donor files are:

- `transformers/models/gemma4/modeling_gemma4.py` and `configuration_gemma4.py`:
  Copyright 2026 the HuggingFace Team. All rights reserved.
- `src/gemma/gemma4/assistant.rs` adapts the assistant projections, shared-KV
  inputs and centroid-filtered vocabulary head from
  `transformers/models/gemma4_assistant/modeling_gemma4_assistant.py`, with the
  proposal recurrence from `transformers/generation/candidate_generator.py`.
  The donors are Copyright 2026 the HuggingFace Team and Copyright 2023 The
  HuggingFace Inc. team, respectively. Both are Apache-2.0. The Rust code reads the target's paged cache and
  returns host token IDs. Checkpoint weights are not distributed here.
- The RMSNorm ancestry in `transformers/models/gemma3n/modeling_gemma3n.py`:
  Copyright 2025 Google Inc. HuggingFace Inc. team. All rights reserved.
- Proportional RoPE in `transformers/modeling_rope_utils.py`:
  Copyright 2024 The HuggingFace Team. All rights reserved.

Public source inventory, pinned to the inspected release rather than an inferred
Git commit:

https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/gemma4
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/gemma3n/modeling_gemma3n.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/modeling_rope_utils.py

These files are Apache-2.0, with the complete permission and disclaimer terms in
[LICENSE-APACHE](LICENSE-APACHE). The distribution additionally carries
Copyright 2018- The Hugging Face team. All rights reserved. No additional model
license or nested notice applies to these implementation files. Pretrained
Gemma weights are not redistributed by this package.

Changes: translated the supported text-only arithmetic into Rust tensor calls;
replaced HF module/cache ownership with explicit request-local state and the
existing Clumsy archive and placement owners. Projected-image composition also
adapts the full wrapper's PAD token identity and PLE preparation. Vision towers,
audio and MoE are not included. The source retains the donor notices and identifies this adaptation.

## Qwen3.5 text model

`src/qwen/qwen3_5.rs`, `src/qwen/qwen3_5/delta.rs` and
`src/gated_delta/{conv,gates,norm,qkv,step}.rs` adapt the text configuration,
zero-centered RMSNorm, partial RoPE factors, attention and gated DeltaNet
sequence processing from the installed Transformers **5.20.1** distribution:

- `transformers/models/qwen3_5/modeling_qwen3_5.py` and `configuration_qwen3_5.py`:
  Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
- The rotary-application ancestry in `transformers/models/glm/modular_glm.py`:
  Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
- `transformers/cache_utils.py` is the reference for convolution history and
  recurrent-state lifetime; the Rust request-state owner is independently written.
- YaRN frequency blending and its attention factor in `transformers/modeling_rope_utils.py`
  (`_compute_yarn_parameters`): Copyright 2024 The HuggingFace Team. All rights reserved.
  The Rust translation in `src/rotary.rs` runs on the host and refuses a YaRN configuration without a factor.
  `tests/fixture_generators/text_yarn.py` is an original driver invoking unmodified
  Transformers Qwen3.5, SmolLM3 and Gemma 4; its generated checkpoints and answers are not shipped.
- The rotary-document standardization in `transformers/modeling_rope_utils.py`
  (`RotaryEmbeddingConfigMixin.convert_rope_params_to_dict` and `standardize_rope_params`):
  Copyright 2024 The HuggingFace Team. All rights reserved.
  `standardize`, `filled` and `name_kind` in `src/rotary.rs` translate its key precedence
  and fill order into a reader of JSON objects, which refuses a rule that is not an object.
  `tests/fixture_generators/rope_oracle.py` is an original driver invoking the unmodified
  Transformers config classes and rotary modules of SmolLM3, Qwen3, Qwen3-ASR, Qwen3-VL,
  Qwen3.5 and Gemma 4. Its output is shipped as `tests/fixtures/rope_oracle.json`: the rules
  Transformers standardized, the frequency tables it built, and the warning and error
  messages it printed, quoted with the members of each printed set sorted.

Pinned public sources:

https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/qwen3_5
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/glm/modular_glm.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/cache_utils.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/modeling_rope_utils.py

The model donor files are Apache-2.0. The complete license is shipped in
[LICENSE-APACHE](LICENSE-APACHE); the distribution also carries Copyright 2018-
The Hugging Face team. All rights reserved. No additional model implementation
license or nested notice was present in the inspected distribution. No exact Git
commit is inferred from the installed release. Pretrained Qwen weights are not
redistributed.

Changes: translated text-only arithmetic to Rust, including chunked cumulative
decay and two unit-lower solves. The convolution, packed QKV, gates, normalization
and individual recurrence steps take explicit operands and select Clumsy kernels
where applicable. The `clumsy-tensor` package documents the split-half rotation
adaptation in its own notices. Short cached
blocks omit padding to 64 rows; cached single-token decode and the rows of a
speculative block use the recurrent formula. Replaced
HF module/cache ownership with request-local state and existing archive/placement
owners. Projected still-image composition adapts `get_vision_position_ids`,
`get_rope_index` and `Qwen3_5TextRotaryEmbedding` from the same donor, with immutable
prompt preparation and per-lane continuation state. The separate vision tower is
described below. Video and external fused-kernel integrations are not included.
Source files retain the applicable notices.

`src/qwen/qwen3_5/mtp.rs` adapts the checkpoint's multi-token prediction head
from the installed vLLM **0.34.0** distribution (Apache-2.0, SPDX file notice
"Copyright contributors to the vLLM project"), since Transformers 5.20.1 does
not implement it:

- `vllm/model_executor/models/qwen3_5_mtp.py`: the pairing of token embeddings
  with target hidden states, their normalization and projection order, the
  single decoder layer and the shared output head of
  `Qwen3_5MultiTokenPredictor.forward`.
- `vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py`: the
  shifted-token input protocol and the feedback of the head's normalized output
  into the next draft step.

https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3_5_mtp.py
https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py

Changes: composed from the Rust Qwen3.5 decoder layer above with a paged
attention history in the request cache; greedy drafts only; one MTP layer that
shares the model's embeddings, with other configurations left unloaded. The
complete license is shipped in [LICENSE-APACHE](LICENSE-APACHE). No vLLM source
or weights are bundled.

## Qwen3.5 and Gemma4 image processors

The still-image processors adapt the installed Transformers **5.20.1** release:

- `src/qwen/qwen3_5/image.rs`: geometry, temporal repetition and merge-block
  packing from `models/qwen2_vl/image_processing_qwen2_vl.py`, Copyright 2024
  The Qwen team, Alibaba Group and The HuggingFace Inc. team. All rights reserved.
- `src/gemma/gemma4/image.rs`: aspect-ratio sizing, raster packing, positions and
  padding from `models/gemma4/image_processing_gemma4.py`, Copyright 2026 the
  HuggingFace Team. All rights reserved. Its patch-conversion ancestry is
  `models/siglip2/image_processing_siglip2.py`, Copyright 2025 The HuggingFace
  Inc. team. All rights reserved.
- The normalization in `src/image.rs`: fused rescale/normalize arithmetic from
  `image_processing_backends.py`, Copyright 2025 The HuggingFace Inc. team.
  All rights reserved. RGB8 ownership and output planning are original integration.

Public source inventory:

https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/gemma4/image_processing_gemma4.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/siglip2/image_processing_siglip2.py
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/image_processing_backends.py

These Apache-2.0 portions retain their notices and the complete terms in
[LICENSE-APACHE](LICENSE-APACHE). No exact Git revision is inferred from the
installed release. Changes: typed Rust configuration and checked geometry,
explicit output-byte admission, shared tensor resizing, native tensor views
and arithmetic, and still RGB8 input only. The separate PIL backend is not
adapted. Kernel filter/rounding provenance belongs to the
[convolution package](../clumsy-kernels/conv/THIRD_PARTY_NOTICES.md).

`tests/fixture_generators/image_processors.py` is an original API driver. It
calls the actual processors on synthetic RGB8 inputs and saves F32 patch
values, I64 grids/positions, soft-token counts and processor assets. The recipe
records Torch, torchvision and Transformers versions and its canonical CPU
Torchvision backend. These are generated test data, not pretrained weights
or copied Python implementations.

## Native Qwen3.5 and Gemma4 vision encoders

`src/qwen/qwen3_5/vision.rs` and `src/qwen/vision.rs` adapt the vision configuration, patch projection,
position interpolation, axial rotary embedding, visual blocks and spatial merger
from the installed Transformers **5.20.1** `models/qwen3_5/modeling_qwen3_5.py` and
`configuration_qwen3_5.py`. Their modular ancestry is
`models/qwen3_vl/modeling_qwen3_vl.py`. These files carry Copyright 2025 The Qwen
Team and The HuggingFace Inc. team. All rights reserved.

`src/gemma/gemma4/vision.rs` adapts the vision configuration, clipped linears,
learned positions, visual blocks, pooling, standardization and projector from the
same release's `models/gemma4/modeling_gemma4.py` and `configuration_gemma4.py`,
Copyright 2026 the HuggingFace Team. All rights reserved. Its patch-position
ancestry includes `models/siglip2/modeling_siglip2.py`, Copyright 2025 The
HuggingFace Inc. team.

Public source inventory:

https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/qwen3_5
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py
https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/gemma4
https://github.com/huggingface/transformers/blob/v5.20.1/src/transformers/models/siglip2/modeling_siglip2.py

These Apache-2.0 portions retain their notices and the complete terms in
[LICENSE-APACHE](LICENSE-APACHE). No exact Git revision is inferred from the
installed release. Changes: typed checked configuration, resident archive and
placement ownership, immutable clipping/standardization tensors, explicit
per-image execution, native shared tensor operations, and projected BF16 outputs.
The implementation accepts still-image inference inputs and omits training,
video and quantized visual weights. No pretrained weights are redistributed.

`tests/fixture_generators/vision.py` is an original API driver of the actual
processors, vision towers and conditional-generation wrappers, using module hooks
to record independent intermediate answers. Its tiny seeded checkpoints and
CPU/CUDA pixel-to-logit answers under `tests/fixtures/generated/vision/` are
generated test data, not copied Python implementations or pretrained weights.

## Block-scaled FP8 checkpoint integration

Auto pretrained loading delegates the supported HF block-FP8 schema to
SourceArchive and ordinary Linear execution. Its independently implemented
checkpoint contract is attributed in
[clumsy-nn's FP8 entry](../clumsy-nn/THIRD_PARTY_NOTICES.md#hf-fine-grained-fp8-checkpoint-contract).
This schema reference does not change the donor versions recorded above for
individual model implementations or imply a matched upstream model runtime.

## Qwen3.5 and Gemma 4 reference fixtures

`tests/fixture_generators/qwen3_5.py` and `tests/fixture_generators/gemma4.py` are original reference
drivers. They call the actual Transformers 5.20.1 models, without copying their
Python implementations. `tests/fixture.py` generates `qwen3_5/` and `gemma4/` under
`tests/fixtures/generated/`: seeded tiny model weights, configuration, and matched
CPU/CUDA BF16 outputs and diagnostic inputs. The recorded reference baseline is
PyTorch 2.13.0+cu130, Transformers 5.20.1 and safetensors 0.8.0; every generation
records its actual versions. Only JSON examples remain in `tests/fixtures/`;
binaries are not shipped. They are reference-only numerical data, not pretrained weights.
The reference drivers use the models' SDPA integration and PyTorch's
`scaled_dot_product_attention`; Qwen's DeltaNet reference is unchanged.
Each reference JSON records the backend, attention implementation and execution schedule. Their model
references are the Gemma source above and:

https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/qwen3_5

`tests/fixture_generators/qwen3_5_peft.py` is another original reference driver. Its
opt-in recipe calls the actual PEFT 0.22.0 (Apache-2.0) `LoraConfig`,
`get_peft_model`, `save_pretrained` and `PeftModel.from_pretrained` on the tiny
Qwen3.5 checkpoint above and generates `qwen3_5_peft/`: the adapter directory
PEFT writes, with seeded factor values, and matched CPU/CUDA BF16 logits with and
without it. No PEFT source is copied and the generated files are not shipped.
PEFT's own notice is at:

https://github.com/huggingface/peft/blob/v0.22.0/LICENSE

`tests/fixture_generators/qwen3_5_mtp.py` is another original reference driver.
Its opt-in recipe adds seeded `mtp.*` weights to the tiny Qwen3.5 checkpoint
above and generates `qwen3_5_mtp/`: that checkpoint and matched CPU/CUDA BF16
outputs of its multi-token prediction head. Transformers does not implement the
head, so the driver calls the actual Transformers `Qwen3_5DecoderLayer` and
`Qwen3_5RMSNorm` and composes them in the order of the vLLM 0.34.0 sources
recorded for `src/qwen/qwen3_5/mtp.rs` above. No vLLM or Transformers source is
copied and the generated files are not shipped.

`tests/fixture_generators/qwen3_5_dspark.py` and `qwen3_5_dspark_training.py`
are original drivers too. The first writes the seeded draft model of
`qwen3_5_dspark/`; the second generates `qwen3_5_dspark_training/`: seeded
inputs, and the training loss and weight gradients PyTorch computes for that
draft model. Transformers does not implement the draft model, so the second
driver calls the actual Transformers `Qwen3Model`, `Qwen3RMSNorm`,
`DynamicCache` and `apply_rotary_pos_emb` and composes them in the order of the
vLLM 0.34.0 sources recorded under [DSpark draft model](#dspark-draft-model). No
vLLM or Transformers source is copied and the generated files are not shipped.

The Qwen implementation's file notice is Copyright 2025 The Qwen Team and The
HuggingFace Inc. team. All rights reserved., under Apache-2.0. The original
fixture drivers retain the project's MIT OR Apache-2.0 license choice.

`tests/fixture_generators/multimodal.py` is another original driver of those full
conditional-generation wrappers. It saves separate seeded projected-feature
inputs, merged embeddings, positions, Gemma PLE, logits and caches in
`tests/fixtures/generated/multimodal/`. It invokes the actual upstream preparation
methods, including the full Qwen position planner before split-image chunks;
it does not copy the Python implementation or distribute pretrained weights.

The GGUF importer in `src/qwen/qwen3_5/gguf.rs` uses the Qwen3.5
[tokenizer.json](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/tokenizer.json)
split expression. `src/smollm/smollm3/gguf.rs` uses the split expression from
[HuggingFaceTB/SmolLM3-3B tokenizer.json](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/fcdab600285a1a9288ed2b08a38e2499bb9cca79/tokenizer.json).
Both expressions are embedded as Rust string literals (Apache-2.0; see
[LICENSE-APACHE](LICENSE-APACHE)). The importer reconstructs BPE from the
user's GGUF. No vocabulary, merges, weights or chat template are bundled.
The independent reference for GGUF tokenization and stop IDs in
`tests/qwen_gguf.rs` is llama.cpp `ab76459b0`, vocab-only.

The GGUF weight loader interprets the Qwen3.5 wire conventions of llama.cpp
`ab76459b0` (`conversion/qwen.py`); no converter source or weights are bundled.
`tests/fixture_generators/qwen_gguf.py` invokes that external converter,
`ggml_quantize_chunk` and `gguf-py`'s decoder to construct same-weight
Transformers references for generated local test data.
It also calls the same external `gguf-py` reader/writer APIs to produce split
fixtures with unchanged tensor payloads and checks the resulting file inventory.
`tests/fixture_generators/qwen3_5_yarn_gguf.py` is an original driver invoking
the same converter's parameter and tensor-layout methods on the generated YaRN
checkpoint. The reader's `qwen35.rope.scaling.*` fields follow llama.cpp
`0a069810` (`gguf-py/gguf/constants.py`, `conversion/base.py`,
`src/llama-model.cpp`, `src/llama-context.cpp` and ggml's
`ggml_rope_yarn_corr_dims`): it takes a file only where that arithmetic equals
Transformers'. No llama.cpp source is copied.


## Qwen3-VL and Qwen-Image conditioning

`src/qwen/qwen3_vl.rs`, `src/qwen/dense.rs`, `src/qwen/qwen3_vl/vision.rs` and the shared DeepStack
extensions in `src/qwen/vision.rs` adapt the text/visual topology, Q/K
normalization, image-row replacement, DeepStack mergers/injection and split-half
multimodal rotary sequence from the installed Hugging Face Transformers
**5.20.1** distribution, file
`transformers/models/qwen3_vl/modeling_qwen3_vl.py` and its configuration module:

https://github.com/huggingface/transformers/tree/v5.20.1/src/transformers/models/qwen3_vl

The donor notice is Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
All rights reserved., under Apache-2.0. The Rust file retains the permission and
disclaimer notice. Changes are NN/Tensor composition, explicit resident
component ownership, independent dense BF16 visual loading, ordered per-image
feature/range validation, compressed per-image MRoPE and DeepStack fusion
and a direct pre-final-RMSNorm output; token generation is omitted. No exact Git commit is asserted for
the installed release.

`src/qwen/image2_1.rs` adapts the text and ordered-reference prompt layouts,
image-slot expansion, empty-prompt handling and system-prefix trimming from Hugging Face Diffusers revision
`d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`:

https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py

Its notice is Copyright 2026 Qwen-Image Team, The HuggingFace Team. All rights
reserved., under Apache-2.0. The Rust file retains that notice. Changes are a
single unpadded prompt, checked limits, explicit ordered retained image ranges and an
independently owned conditioning tensor instead of a runtime norm hook. The complete Apache-2.0 text covering
both adaptations is shipped as [LICENSE-APACHE](LICENSE-APACHE).

`tests/fixture_generators/qwen3_vl.py` and `qwen3_vl_visual.py` are original reference drivers. They call
the installed HF model and processor and executes only the selected, unchanged
text/image-conditioning methods from the pinned Diffusers source. Locally seeded
weights and saved intermediate tensors are generated test data, not pretrained
weights. Reference metadata records the actual PyTorch/Transformers versions,
device, attention backend and upstream revisions. Visual references retain
single-image goldens and unequal-area asymmetric image pairs in both orders.

The fixture downloads processor assets from Qwen/Qwen-Image-2.1 revision
`d26bb61231c349cf6b7896fa83353113880e1ba3` into Git-ignored generated storage.
Those assets are covered by the upstream Qwen RESEARCH LICENSE AGREEMENT,
separately from the Apache-licensed Transformers/Diffusers code. The generator
retains the agreement alongside the assets and the Diffusers license alongside
its reference source. Neither those assets nor the upstream model weights are
included in this source package. Applications supply their own appropriately
licensed checkpoint and tokenizer assets.

## Qwen-Image 2.1 velocity transformer

`src/qwen/image2_1/dit.rs`, `src/qwen/image2_1/dit/cache.rs` and
`src/qwen/image2_1/dit/reference.rs` adapt the topology,
text normalization, timestep embedding/modulation, adjacent-pair rotary positions, block-causal attention and
velocity projection from Hugging Face Diffusers revision
`d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`:

https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/models/transformers/transformer_qwenimage21.py

The donor uses `TimestepEmbedding` from `models/embeddings.py` and `RMSNorm`
from `models/normalization.py` in that same revision. These files are
Apache-2.0; the complete license is included as [LICENSE-APACHE](LICENSE-APACHE).
The transformer notice is Copyright 2026 Qwen-Image Team, The HuggingFace Team.
All rights reserved. The Rust files retain their permission/disclaimer notices.
Changes are Rust NN/Tensor composition, explicit resident ownership, one
unpadded prefix, ordered optional reference blocks and even target grid, real adjacent-pair
RoPE, existing SDPA segments and an independently owned target-only output. Prefix extraction
and reuse retain independent BF16 K/V copies, bind one model/target geometry,
check payload admission, and publish a complete immutable cache after execution.
Warm blocks compute target rows only through the same operators. The reference
layout replaces visual placeholders with fourfold raster latent rows and retains
the donor's per-image rotary frame offsets. Batched/padded inputs are omitted; scheduler
and VAE components are separate.

`tests/fixture_generators/qwen_image21_dit.py` is an original driver that invokes
the actual pinned Diffusers class, saves locally seeded weights and captures
intermediate outputs without replacing its numerical methods. Reference
metadata records the installed revision/version, Torch version, device,
selected ATen attention operators and timestep-frequency buffer dtype. It
downloads no pretrained checkpoint or processor assets. Generated weights and
references remain outside the source package.

`tests/fixture_generators/qwen_image21_cache.py` is an original observation driver
for the same pinned model's actual extraction/cached calls and cached denoising.
It reuses the seeded weights and scheduler metadata described below, records
versions/device/attention operators, and checks exact prefix ownership and
invariance without replacing upstream numerical methods. Generated references
remain outside the source package.

`tests/fixture_generators/qwen_image21_edit_dit.py` is an original observation
driver for the same donor's reference-image blocks, full/extract/cached calls,
rotary offsets and prefix invariance, including asymmetric, reversed-order and
adjacent reference blocks. It reuses the seeded DiT checkpoint and
does not replace the donor's attention or forward implementation.

## FlowMatch Euler and Qwen-Image 2.1 denoising

`src/denoising.rs` adapts uniform-sigma construction, dynamic exponential
shifting, terminal stretching and deterministic Euler arithmetic from Hugging
Face Diffusers revision `d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`:

https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py

The donor notice is Copyright 2025 Stability AI, Katherine Crowson and The
HuggingFace Team. All rights reserved., under Apache-2.0. The Rust file retains
the permission/disclaimer notice. Changes are one supported schedule recipe,
checked immutable schedules, request-owned latent/cursor state, inference input
validation and separate Tensor operations preserving the reference's dtype
boundaries.

`src/qwen/image2_1/scheduler.rs` adapts the resolution shift and BF16 model-time
conversion from `pipelines/qwenimage21/pipeline_qwenimage21.py` in the same
revision. Its Apache-2.0 notice is Copyright 2026 Qwen-Image Team, The HuggingFace
Team. All rights reserved. Changes are validated original-profile settings,
fixed borrowed DiT/conditioning and ordered borrowed reference descriptors,
and a request-local no-CFG session with explicit
initial latents and optional prefix reuse. The session publishes its first
complete cache only with a successful Euler update. The complete Apache-2.0 text
is included as
[LICENSE-APACHE](LICENSE-APACHE).

`tests/fixture_generators/qwen_image21_scheduler.py` is an original driver that
invokes the installed scheduler, selected unchanged pipeline helpers and actual
seeded transformer. It downloads scheduler configuration, model index and the
Qwen RESEARCH LICENSE AGREEMENT from original checkpoint revision
`d26bb61231c349cf6b7896fa83353113880e1ba3`, and retains the Diffusers license with
the generated reference. Those model metadata assets have separate upstream
terms; neither they nor model weights are shipped in this source package.
References record the selected revisions, dependency versions, device/GPU and
actual attention operators. Generated fixtures remain outside the source package.

## Qwen-Image 2.1 VAE encoding and decoding

`src/qwen/image2_1/vae.rs` and `src/qwen/image2_1/vae/encoder.rs` adapt the
first-frame residual encoder/decoder, channel normalization, down/up sampling
rearrangements and attention from Hugging Face
Diffusers revision `d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`:

https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py

Latent channel normalization/denormalization and RGBA range conversion follow
`pipelines/qwenimage21/pipeline_qwenimage21.py` and `image_processor.py` at the
same revision. The model donor notice is Copyright 2026 The Qwen Team and The
HuggingFace Team. All rights reserved., under Apache-2.0; the image processor
notice is Copyright 2026 The HuggingFace Team. All rights reserved. The Rust
file retains the model notice and permission/disclaimer terms. The complete
license is shipped as [LICENSE-APACHE](LICENSE-APACHE).

Changes are Rust Tensor composition with bounded F32-to-BF16 preparation,
independent resident encoder/decoder loading,
single-frame CHW input/output, F32 convolution/bias with one BF16 output cast,
bounded F32 single-head attention and explicit RGBA preservation. General
video, tiling and upstream feature-cache mutation are not included. Encoding
preserves first-frame temporal zero padding and uses deterministic posterior mode.

`tests/fixture_generators/qwen_image21_vae.py` is an original driver invoking
the actual pinned upstream modules. It saves locally seeded weights and
intermediate results without replacing numerical methods. It downloads only
the original VAE configuration and Qwen RESEARCH LICENSE AGREEMENT at model
revision `d26bb61231c349cf6b7896fa83353113880e1ba3`, retaining their separate
terms and the Diffusers license beside generated references. These model
assets, weights and generated fixtures are excluded from the source package.

## Qwen-Image 2.1 complete pipeline reference

`tests/fixture_generators/qwen_image21_pipeline.py` and
`tests/fixture_generators/qwen_image21_edit_pipeline.py` are original observation
drivers of the actual `QwenImage21Pipeline.__call__` in Diffusers revision
`d9586a3dc62cce5091bdb7cff981d725f4a6dfe5`:

https://github.com/huggingface/diffusers/blob/d9586a3dc62cce5091bdb7cff981d725f4a6dfe5/src/diffusers/pipelines/qwenimage21/pipeline_qwenimage21.py

It invokes the Transformers text model and Diffusers DiT, scheduler, VAE and
`image_processor.py` described in this inventory. Hooks and the pipeline's
public callback save inputs, intermediate results and the native BF16 tensor
output without replacing numerical methods. This is a reference-only API
driver; it does not copy the pipeline implementation into the test suite.
Generated weights and initial latents are reused from the locally seeded
component fixtures. The edit driver retains separate one-reference and ordered
two-reference outputs. No trained weights are downloaded.

The processor and original scheduler/VAE metadata remain separately covered by
the Qwen RESEARCH LICENSE AGREEMENT at model revision
`d26bb61231c349cf6b7896fa83353113880e1ba3`. Existing component generators retain
those terms and the Diffusers Apache-2.0 license alongside the inputs. The
complete pipeline's metadata records dependency versions, revisions, component
paths, device, attention operators and observation boundaries. These assets
and all generated references remain outside the source package.
