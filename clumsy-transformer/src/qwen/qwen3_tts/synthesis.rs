//! Captured Qwen3-TTS assets and bounded, native-rate speech synthesis.
use super::{
    ModelIdentity,
    PreparedSpeaker,
    Voice,
    codec,
    generator,
    speaker,
};
use crate::{
    PretrainedOptions,
    pretrained::read_bounded_json,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Placement,
    Result,
    SourceArchive,
    Tensor,
    U24,
    resource::{
        Arena,
        Bundle,
        Phase,
    },
};
use std::path::{
    Path,
    PathBuf,
};

/// Both synthesis modes retain a 300-frame request bound. Every frame is 1,920
/// samples, so this represents 24 seconds at the codec's native 24 kHz rate.
pub const MAX_FRAMES: usize = 300;

#[derive(Clone, Debug, Default)]
pub struct SynthesisOptions {
    pub generation: generator::GenerationOptions,
    /// The same resident weight budget applies separately to each component.
    /// Streaming admits both components together because they remain resident.
    pub load: codec::LoadOptions,
    /// Extra device workspace beyond the declared cache, activation and output
    /// tensors. This does not purport to bound driver overhead or process RSS.
    pub workspace_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct Synthesis {
    /// Actual talker conditioning positions processed for this request.
    pub input_tokens: usize,
    /// Generated codec IDs across all codebooks, including a predicted EOS.
    pub output_tokens: usize,
    /// Finite mono F32 samples in [-1,1], at the codec's original sample rate.
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    pub frames: usize,
    pub finish_reason: generator::FinishReason,
    /// The native request seed, including the resolved seed when none was supplied.
    pub seed: u64,
}

/// Output chunk geometry. Input text is still supplied as one complete request.
#[derive(Clone, Debug)]
pub struct StreamingOptions {
    /// Complete codec frames per output chunk; the final chunk may be shorter.
    pub chunk_frames: usize,
}
impl Default for StreamingOptions {
    fn default() -> Self {
        Self { chunk_frames: 4 }
    }
}
impl StreamingOptions {
    /// Keep one native F32 output chunk bounded to 122,880 bytes at 24 kHz.
    pub const MAX_CHUNK_FRAMES: usize = 16;

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (1..=Self::MAX_CHUNK_FRAMES).contains(&self.chunk_frames),
            "TTS chunk_frames must be in 1..={}",
            Self::MAX_CHUNK_FRAMES
        );
        Ok(())
    }
}

/// A contiguous, nonoverlapping chunk of native mono F32 PCM. The sink owns
/// these samples; retaining them after its callback requires caller admission.
#[derive(Clone, Debug)]
pub struct SynthesisChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
    /// Sample index of this chunk's first value in the complete utterance.
    pub sample_offset: usize,
    pub frames: usize,
    pub seed: u64,
}

/// Successful terminal metadata. A failed or cancelled stream can already have
/// published chunks, but never produces this successful completion result.
#[derive(Clone, Debug)]
pub struct SynthesisSummary {
    /// Actual talker conditioning positions processed for this request.
    pub input_tokens: usize,
    /// Generated codec IDs across all codebooks, including a predicted EOS.
    pub output_tokens: usize,
    pub sample_rate: u32,
    pub frames: usize,
    pub samples: usize,
    pub finish_reason: generator::FinishReason,
    pub seed: u64,
}

/// Immutable text metadata and captured file-backed component archives. Resolve
/// opens no execution device or weight payload. Each request owns its generator,
/// caches and decoder. Offline synthesis releases the generator before loading
/// the codec; streaming admits both components and their live state together.
/// Checkpoint files must remain immutable while the resolver is retained.
pub struct Synthesizer {
    identity: ModelIdentity,
    directory: PathBuf,
    config: generator::Config,
    codec_config: codec::Config,
    text: generator::TextProcessor,
    generator: SourceArchive<'static>,
    decoder: SourceArchive<'static>,
    adapter: Option<super::adapter::PresetAdapter>,
}
impl Synthesizer {
    pub const MAX_FRAMES: usize = MAX_FRAMES;

    /// Resolve a local bundle/weight file or a Hub repository containing the
    /// root Qwen3-TTS model and its nested `speech_tokenizer` decoder. Hub
    /// acquisition pins both components to the same resolved commit.
    pub async fn resolve(identifier: impl AsRef<str>, options: PretrainedOptions) -> Result<Self> {
        let identifier = identifier.as_ref();
        ensure!(
            !identifier.is_empty() && options.subfolder().is_empty(),
            "TTS requires a nonempty root Qwen3-TTS bundle source"
        );
        let local = Path::new(identifier).exists();
        let path = if local {
            Path::new(identifier).canonicalize()?
        } else {
            PathBuf::from(identifier)
        };
        let path = path.as_path();
        let (directory, weights, resolved_revision) = if local {
            ensure!(
                path.is_dir() || path.is_file(),
                "TTS source must be a directory or file"
            );
            let directory = if path.is_dir() {
                path.to_owned()
            } else {
                path.parent().context("TTS source has no parent")?.to_owned()
            };
            (directory, path.to_owned(), None)
        } else {
            ensure!(
                !path.is_absolute() && !identifier.starts_with('.'),
                "local TTS source does not exist"
            );
            Self::hub(identifier, options).await?
        };
        let config = generator::Config::from_json(read_bounded_json(&directory.join("config.json"), 1024 * 1024)?)?;
        let codec_path = directory.join("speech_tokenizer");
        let codec_config = codec::Config::from_json(read_bounded_json(&codec_path.join("config.json"), 1024 * 1024)?)?;
        config.supports()?;
        config.check_prompt_controls()?;
        codec_config.supports()?;
        ensure!(
            codec_config.decoder_config.codebook_size == 2048,
            "Qwen3-TTS requires a paired 2048-entry speech codec"
        );
        let text = generator::TextProcessor::load(&directory, &config)?;
        let generator = SourceArchive::open(&weights).await?;
        let identity = if let Some(revision) = resolved_revision {
            ModelIdentity {
                source: identifier.to_owned(),
                revision,
            }
        } else {
            let mut revision = String::from("local");
            let mut files = vec![directory.join("config.json")];
            files.extend(generator.shards().iter().map(|shard| {
                let file = PathBuf::from(&shard.name);
                if file.is_absolute() { file } else { directory.join(file) }
            }));
            for file in files {
                let metadata = std::fs::metadata(&file)?;
                let modified = metadata.modified()?.duration_since(std::time::UNIX_EPOCH)?.as_nanos();
                revision.push_str(&format!("/{}:{modified}", metadata.len()));
            }
            ModelIdentity {
                source: path.to_string_lossy().into_owned(),
                revision,
            }
        };
        let decoder = SourceArchive::open(codec_path).await?;
        native_source(&generator, "talker.", DType::BF16)?;
        codec::Decoder::validate_source(&decoder)?;
        if config.tts_model_type == generator::ModelKind::Base {
            let speaker = &config.speaker_encoder_config;
            ensure!(
                speaker.enc_dim == config.talker_config.stack.backbone.hidden_size
                    && speaker.enc_dim <= PreparedSpeaker::MAX_DIMENSION,
                "Base speaker width must match the talker and fit a prepared prompt"
            );
            speaker::Encoder::source_dtype(&generator)?;
        }
        Ok(Self {
            identity,
            directory,
            config,
            codec_config,
            text,
            generator,
            decoder,
            adapter: None,
        })
    }

    /// Attach a local Base-to-CustomVoice adapter: only the talker's projections
    /// and named preset embedding rows change. The base and codec stay immutable.
    pub async fn with_preset_adapter(mut self, directory: &Path) -> Result<Self> {
        let adapter = super::adapter::PresetAdapter::open(directory, &mut self.config, &self.generator).await?;
        self.adapter = Some(adapter);
        Ok(self)
    }

    async fn load_generator(
        &self,
        device: Device,
        mut options: codec::LoadOptions,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<generator::Model> {
        let mut policy = crate::ModelLoadOptions::default();
        if let Some(adapter) = &self.adapter {
            options.retained_host_bytes = add(&[options.retained_host_bytes, adapter.host_bytes])?;
            let mut bundle = Bundle::default();
            let host = bundle.backing(
                "factors_and_request",
                Arena::Host { pinned: false },
                add(&[options.retained_host_bytes, adapter.read_scratch])?,
            );
            bundle.component("peft", [host])?;
            bundle
                .evaluate(
                    &[Phase::new("tts_read_adapter", bundle.all_components())],
                    &[],
                    options.phase_memory,
                    |_| Ok(None),
                )?
                .require()?;
            let (config, factors) = adapter.factors.read().await?;
            policy.lora = Some(config);
            policy.lora_factors = Some(factors);
        }
        let mut model = generator::Model::from_archive_admitted(
            self.config.clone(),
            self.generator.fork(),
            device,
            options,
            policy,
            admit,
        )
        .await?;
        model.preset_rows = self.adapter.as_ref().map(|adapter| adapter.rows.clone());
        Ok(model)
    }

    #[cfg(feature = "hf-hub")]
    async fn hub(identifier: &str, options: PretrainedOptions) -> Result<(PathBuf, PathBuf, Option<String>)> {
        let (hub, config) = crate::pretrained::HubFiles::resolve(identifier, options, "config.json").await?;
        generator::Config::from_json(read_bounded_json(&config, 1024 * 1024)?)?.supports()?;
        let codec = hub.file("speech_tokenizer/config.json").await?;
        codec::Config::from_json(read_bounded_json(&codec, 1024 * 1024)?)?.supports()?;
        for name in [
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "speech_tokenizer/model.safetensors",
        ] {
            hub.file(name).await?;
        }
        let weights = hub.file("model.safetensors").await?;
        Ok((
            config.parent().context("TTS Hub config has no directory")?.to_owned(),
            weights,
            Some(hub.revision().to_owned()),
        ))
    }
    #[cfg(not(feature = "hf-hub"))]
    async fn hub(_: &str, _: PretrainedOptions) -> Result<(PathBuf, PathBuf, Option<String>)> {
        anyhow::bail!("Hub TTS IDs require hf-hub; local bundles are supported")
    }

    pub fn identity(&self) -> &ModelIdentity {
        &self.identity
    }
    /// Resolved metadata directory, for keeping editable application profiles
    /// outside checkpoint snapshots even when the requested source is a Hub ID.
    pub fn source_directory(&self) -> &Path {
        &self.directory
    }
    pub fn config(&self) -> &generator::Config {
        &self.config
    }
    pub fn sample_rate(&self) -> u32 {
        self.codec_config.output_sample_rate
    }
    pub fn max_frames(&self) -> usize {
        MAX_FRAMES.min(self.codec_config.decoder_config.transformer.max_position_embeddings)
    }

    /// Validate native-rate reference samples before acquiring an execution device.
    pub fn validate_reference(&self, samples: &[f32], sample_rate: u32) -> Result<()> {
        ensure!(
            self.config.tts_model_type == generator::ModelKind::Base,
            "speaker preparation requires a Base checkpoint"
        );
        self.config
            .speaker_encoder_config
            .validate_samples(samples.len(), sample_rate)?;
        ensure!(
            samples.iter().all(|x| x.is_finite() && x.abs() <= 1.),
            "reference audio must contain finite normalized samples"
        );
        Ok(())
    }

    /// Prepare x-vector-only conditioning. The speaker encoder is loaded and
    /// released as a separate admitted phase; no codec encoder is executed.
    pub async fn prepare_speaker_checked(
        &self,
        samples: &[f32],
        sample_rate: u32,
        device: Device,
        mut options: SynthesisOptions,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<PreparedSpeaker> {
        self.validate_reference(samples, sample_rate)?;
        check()?;
        options.load.phase_memory.validate()?;
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "TTS workspace exceeds addressable extent"
        );
        let config = &self.config.speaker_encoder_config;
        let work = config.working_bytes(samples.len())?;
        options.load.retained_host_bytes = add(&[options.load.retained_host_bytes, bytes(4, &[samples.len()])?])?;
        let encoder = speaker::Encoder::from_archive_admitted(
            config.clone(),
            self.generator.fork(),
            device.clone(),
            options.load.clone(),
            Default::default(),
            |placement| {
                admit(
                    placement,
                    &device,
                    &options,
                    "tts_speaker",
                    work,
                    bytes(4, &[config.enc_dim])?,
                    config.upload_bytes(samples.len())?,
                )
            },
        )
        .await?;
        stage(&options, "tts_speaker");
        let result = async {
            check()?;
            let waveform = Tensor::from_slice_on(samples, &[samples.len()], &device).await?;
            let embedding = encoder.encode(&waveform, sample_rate).await?;
            check()?;
            let embedding = embedding
                .to_dtype(DType::F32)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .contiguous()
                .await?;
            let values = embedding.as_slice::<f32>()?.to_vec();
            PreparedSpeaker::new(self.identity.clone(), values)
        }
        .await;
        let cleanup = device.synchronize().await;
        drop(encoder);
        cleanup?;
        result
    }

    /// Validate text, voice, language and both component contexts without a
    /// numerical device or weight payload. Useful before releasing text residency.
    pub fn validate_request(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        options: &generator::GenerationOptions,
    ) -> Result<()> {
        self.prepare(text, voice, language, options).map(|_| ())
    }
    fn prepare(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        options: &generator::GenerationOptions,
    ) -> Result<(Vec<U24>, Vec<U24>, usize, usize)> {
        options.validate(self.config.talker_config.stack.backbone.max_position_embeddings)?;
        ensure!(
            options.max_frames <= self.max_frames(),
            "TTS max_frames exceeds the bounded synthesis limit"
        );
        let tokens = self.text.encode(text)?;
        let instructions = if let Voice::Design(description) = voice {
            self.text.encode_instruction(description)?
        } else {
            Vec::new()
        };
        if let Voice::Speaker(speaker) = voice {
            speaker.validate(&self.identity, self.config.talker_config.stack.backbone.hidden_size)?;
        }
        let positions =
            generator::prompt_plan(&self.config, &tokens, generator_voice(voice, &instructions), language)?.positions;
        let capacity = positions
            .checked_add(options.max_frames - 1)
            .context("TTS context extent overflow")?;
        ensure!(
            capacity <= self.config.talker_config.stack.backbone.max_position_embeddings,
            "TTS frame limit does not fit after the text prompt"
        );
        Ok((tokens, instructions, positions, capacity))
    }

    /// Synthesize without resampling. An application cancelling this future
    /// must drain its accepted loading I/O (for example, in a nested Clumsy
    /// runtime) and synchronize its device before releasing admission.
    pub async fn synthesize(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        device: Device,
        options: SynthesisOptions,
    ) -> Result<Synthesis> {
        self.synthesize_checked(text, voice, language, device, options, || Ok(()))
            .await
    }
    pub async fn synthesize_checked(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        device: Device,
        mut options: SynthesisOptions,
        mut check: impl FnMut() -> Result<()>,
    ) -> Result<Synthesis> {
        let (tokens, instructions, positions, capacity) = self.prepare(text, voice, language, &options.generation)?;
        options.load.phase_memory.validate()?;
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "TTS workspace exceeds addressable extent"
        );
        check()?;
        let frames = options.generation.max_frames;
        let mut memory = generation_memory(&self.config, &tokens, positions, capacity, frames, text, &device)?;
        memory.host = add(&[memory.host, voice_host_bytes(voice, instructions.len())?])?;
        memory.upload = memory
            .upload
            .max(bytes(4, &[self.config.talker_config.stack.backbone.hidden_size])?);
        let voice = generator_voice(voice, &instructions);
        options.load.retained_host_bytes = add(&[options.load.retained_host_bytes, memory.host])?;
        let model = self
            .load_generator(device.clone(), options.load.clone(), |placement| {
                admit(
                    placement,
                    &device,
                    &options,
                    "tts_generation",
                    memory.work,
                    0,
                    memory.upload,
                )
            })
            .await?;
        stage(&options, "tts_generation");
        let generated = model
            .generate_checked(&tokens, voice, language, options.generation.clone(), &mut check)
            .await;
        // The result is host-owned; no generator or request cache overlaps the
        // decoder's loading/admission phase, including on failure.
        let cleanup = device.synchronize().await;
        drop(model);
        cleanup?;
        let generated = generated?;
        check()?;
        let codes = generated.codec_codes()?;
        let decoder_work = decoder_work(&self.codec_config, generated.frames.len())?;
        let waveform_bytes = bytes(4, &[generated.frames.len(), 1920])?;
        let decoder = codec::Decoder::from_archive_admitted(
            self.codec_config.clone(),
            self.decoder.fork(),
            device.clone(),
            options.load.clone(),
            Default::default(),
            |placement| {
                admit(
                    placement,
                    &device,
                    &options,
                    "tts_waveform",
                    decoder_work,
                    waveform_bytes,
                    0,
                )
            },
        )
        .await?;
        stage(&options, "tts_waveform");
        let result = async {
            check()?;
            let waveform = decoder.decode(&codes).await?;
            let waveform = waveform.to_device(&Device::Cpu).await?.contiguous().await?;
            let samples = waveform.as_slice::<f32>()?.to_vec();
            ensure!(
                samples.len() == generated.frames.len() * 1920
                    && samples.iter().all(|sample| sample.is_finite() && sample.abs() <= 1.),
                "TTS waveform contract changed"
            );
            check()?;
            Ok(Synthesis {
                input_tokens: positions,
                output_tokens: generated.frames.len() * 16
                    + usize::from(generated.finish_reason == generator::FinishReason::Eos),
                samples,
                sample_rate: self.sample_rate(),
                frames: generated.frames.len(),
                finish_reason: generated.finish_reason,
                seed: generated.seed,
            })
        }
        .await;
        let cleanup = device.synchronize().await;
        drop(decoder);
        cleanup?;
        if result.is_ok() {
            stage(&options, "completed");
        }
        result
    }

    /// Stream native F32 audio while complete code frames are still being
    /// generated. The async sink applies backpressure before generation resumes.
    /// A caller that keeps chunks must charge that retained output separately.
    ///
    /// Both model components remain resident, with their combined backing,
    /// caches, chunk workspace and readback admitted before the first chunk.
    /// Dropping this future requires the same accepted-I/O drain and device
    /// synchronization as [`Self::synthesize`].
    pub async fn synthesize_streaming(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        device: Device,
        options: SynthesisOptions,
        streaming: StreamingOptions,
        emit: impl AsyncFnMut(SynthesisChunk) -> Result<()>,
    ) -> Result<SynthesisSummary> {
        self.synthesize_streaming_checked(text, voice, language, device, options, streaming, || Ok(()), emit)
            .await
    }

    /// Checked streaming synthesis. Checks run before loading and between
    /// complete numerical operations, including codec stages. Sink errors and
    /// cancellation stop publication; previously delivered audio remains valid
    /// but is not a successful complete utterance.
    pub async fn synthesize_streaming_checked(
        &self,
        text: &str,
        voice: Voice<'_>,
        language: &str,
        device: Device,
        mut options: SynthesisOptions,
        streaming: StreamingOptions,
        mut check: impl FnMut() -> Result<()>,
        mut emit: impl AsyncFnMut(SynthesisChunk) -> Result<()>,
    ) -> Result<SynthesisSummary> {
        streaming.validate()?;
        let (tokens, instructions, positions, capacity) = self.prepare(text, voice, language, &options.generation)?;
        options.load.phase_memory.validate()?;
        ensure!(
            options.workspace_bytes <= isize::MAX as u64,
            "TTS workspace exceeds addressable extent"
        );
        check()?;
        let frames = options.generation.max_frames;
        let chunk_frames = streaming.chunk_frames.min(frames);
        let mut memory = generation_memory(&self.config, &tokens, positions, capacity, frames, text, &device)?;
        memory.host = add(&[memory.host, voice_host_bytes(voice, instructions.len())?])?;
        memory.upload = memory
            .upload
            .max(bytes(4, &[self.config.talker_config.stack.backbone.hidden_size])?);
        let voice = generator_voice(voice, &instructions);
        options.load.retained_host_bytes = add(&[
            options.load.retained_host_bytes,
            memory.host,
            // Book-major host IDs, per-codebook gather IDs and codec rotary/mask
            // construction coexist with the retained generated frame prefix.
            bytes(8, &[chunk_frames, 16])?,
            self.codec_config.decoder_config.stream_host_bytes(1, chunk_frames)?,
        ])?;
        let model = self
            .load_generator(device.clone(), options.load.clone(), |placement| {
                admit(
                    placement,
                    &device,
                    &options,
                    "tts_streaming/generator_loading",
                    memory.work,
                    0,
                    memory.upload,
                )
            })
            .await?;
        let result = async {
            check()?;
            let decoder = codec::Decoder::from_archive_admitted(
                self.codec_config.clone(),
                self.decoder.fork(),
                device.clone(),
                options.load.clone(),
                Default::default(),
                |placement| {
                    admit_streaming(
                        model.placement(),
                        placement,
                        &device,
                        &options,
                        &self.codec_config,
                        &memory,
                        chunk_frames,
                    )
                },
            )
            .await?;
            stage(&options, "tts_streaming");
            let mut stream = decoder.stream(1, frames)?;
            let check = std::cell::RefCell::new(&mut check);
            let mut emitted = 0;
            let result = async {
                let generated = model
                    .generate_frames_checked(
                        &tokens,
                        voice,
                        language,
                        options.generation.clone(),
                        || (check.borrow_mut())(),
                        async |prefix, seed| {
                            if prefix.len() - emitted == chunk_frames || prefix.len() == frames {
                                emit_chunk(
                                    &mut stream,
                                    &prefix[emitted..],
                                    emitted,
                                    seed,
                                    self.sample_rate(),
                                    || (check.borrow_mut())(),
                                    &mut emit,
                                )
                                .await?;
                                emitted = prefix.len();
                            }
                            Ok(())
                        },
                    )
                    .await?;
                if emitted != generated.frames.len() {
                    emit_chunk(
                        &mut stream,
                        &generated.frames[emitted..],
                        emitted,
                        generated.seed,
                        self.sample_rate(),
                        || (check.borrow_mut())(),
                        &mut emit,
                    )
                    .await?;
                    emitted = generated.frames.len();
                }
                ensure!(stream.position() == emitted, "TTS streaming codec position changed");
                (check.borrow_mut())()?;
                Ok(SynthesisSummary {
                    input_tokens: positions,
                    output_tokens: generated.frames.len() * 16
                        + usize::from(generated.finish_reason == generator::FinishReason::Eos),
                    sample_rate: self.sample_rate(),
                    frames: emitted,
                    samples: emitted * 1920,
                    finish_reason: generated.finish_reason,
                    seed: generated.seed,
                })
            }
            .await;
            // Request state must outlive completion even when a sink rejects a
            // chunk or a checked codec operation stops after provisional writes.
            let cleanup = device.synchronize().await;
            drop(stream);
            drop(decoder);
            cleanup?;
            result
        }
        .await;
        let cleanup = device.synchronize().await;
        drop(model);
        cleanup?;
        if result.is_ok() {
            stage(&options, "completed");
        }
        result
    }
}

async fn emit_chunk(
    decoder: &mut codec::DecodeStream<'_>,
    frames: &[generator::CodeFrame],
    start: usize,
    seed: u64,
    sample_rate: u32,
    mut check: impl FnMut() -> Result<()>,
    emit: &mut impl AsyncFnMut(SynthesisChunk) -> Result<()>,
) -> Result<()> {
    check()?;
    let mut values = Vec::new();
    values.try_reserve_exact(frames.len().checked_mul(16).context("TTS code extent overflow")?)?;
    for book in 0..16 {
        values.extend(frames.iter().map(|frame| frame.codes()[book]));
    }
    let codes = codec::Codes::new(1, 16, frames.len(), values)?;
    let waveform = decoder.decode_checked(&codes, &mut check).await?;
    let host = waveform.to_device(&Device::Cpu).await?.contiguous().await?;
    let samples = host.as_slice::<f32>()?.to_vec();
    ensure!(
        samples.len() == frames.len() * 1920 && samples.iter().all(|sample| sample.is_finite() && sample.abs() <= 1.),
        "TTS streaming waveform contract changed"
    );
    // The sink receives exactly the codec's F32 values, with no resampling,
    // normalization or integer conversion. Release readback backing first.
    drop(host);
    drop(waveform);
    check()?;
    emit(SynthesisChunk {
        samples,
        sample_rate,
        sample_offset: start * 1920,
        frames: frames.len(),
        seed,
    })
    .await
}

fn generator_voice<'a>(voice: Voice<'a>, instructions: &'a [U24]) -> generator::Voice<'a> {
    match voice {
        Voice::Preset(name) => generator::Voice::Preset(name),
        Voice::Design(_) => generator::Voice::Design(instructions),
        Voice::Speaker(value) => generator::Voice::Speaker(value),
    }
}
fn voice_host_bytes(voice: Voice<'_>, instructions: usize) -> Result<u64> {
    match voice {
        Voice::Preset(name) => Ok(name.len() as u64),
        Voice::Design(description) => add(&[description.len() as u64, bytes(8, &[instructions])?]),
        Voice::Speaker(value) => bytes(4, &[value.values().len()]),
    }
}

fn native_source(source: &SourceArchive<'_>, prefix: &str, dtype: DType) -> Result<()> {
    ensure!(
        source.is_file_backed() && !source.is_gguf(),
        "TTS requires captured file-backed safetensors"
    );
    let mut count = 0;
    for (name, tensor) in source.tensors() {
        if name.starts_with(prefix) {
            ensure!(
                tensor.tensor_dtype()? == dtype,
                "TTS tensor {name} must retain native {dtype:?} storage"
            );
            count += 1;
        }
    }
    ensure!(count > 0, "TTS archive has no {prefix} tensors");
    Ok(())
}
fn stage(options: &SynthesisOptions, name: &str) {
    if let Some(progress) = &options.load.progress {
        progress.stage(name);
    }
}

struct GenerationMemory {
    host: u64,
    work: u64,
    upload: u64,
}
fn generation_memory(
    config: &generator::Config,
    tokens: &[U24],
    positions: usize,
    capacity: usize,
    frames: usize,
    text: &str,
    device: &Device,
) -> Result<GenerationMemory> {
    let talker = &config.talker_config.stack.backbone;
    let predictor = &config.talker_config.code_predictor_config.backbone;
    let angles = bytes(4, &[positions, talker.head_dim / 2])?;
    let predictor_angles = bytes(4, &[2, predictor.head_dim / 2])?;
    let upload = [
        angles,
        predictor_angles,
        bytes(8, &[positions])?,
        bytes(4, &[capacity.div_ceil(16)])?,
        4 * 3072,
    ]
    .into_iter()
    .max()
    .unwrap();
    let rotary_host = add(&[angles, bytes(4, &[talker.head_dim / 2])?])?
        .max(add(&[predictor_angles, bytes(4, &[predictor.head_dim / 2])?])?);
    let host = add(&[
        text.len() as u64,
        bytes(8, &[tokens.len()])?,
        bytes(8, &[frames, 16])?,
        // Score row, sorted scores/probabilities and usize ordering indices,
        // or the two rows overlapping during readback and Vec creation.
        bytes(24, &[3072])?,
        // Host batch vectors, writer-set and paged block-table allowance.
        bytes(128, &[positions])?,
        bytes(16, &[capacity.div_ceil(16)])?,
        rotary_host,
    ])?;
    Ok(GenerationMemory {
        host,
        work: generator_work(config, positions, capacity, device)?,
        upload,
    })
}

fn admit_streaming(
    generator: &Placement,
    decoder: &Placement,
    device: &Device,
    options: &SynthesisOptions,
    config: &codec::Config,
    generation: &GenerationMemory,
    chunk_frames: usize,
) -> Result<()> {
    let c = &config.decoder_config;
    let work = add(&[
        generation.work,
        c.stream_state_bytes(1)?,
        c.stream_work_bytes(1, chunk_frames)?,
    ])?;
    let upload = generation.upload.max(c.stream_upload_bytes(1, chunk_frames)?);
    let staging = add(&[
        // Both components use the same cloned execution owner and therefore
        // share its retained transfer cache. Do not charge that cache twice.
        decoder.transfer_staging_bytes(device)?,
        if matches!(device, Device::Cpu) { 0 } else { upload },
    ])?;
    let (bundle, phases, live) = streaming_plan(
        &generator.resource_bundle()?,
        &decoder.resource_bundle()?,
        device,
        options,
        work,
        staging,
        bytes(4, &[chunk_frames, 1920])?,
    )?;
    let report = bundle.evaluate(&phases, &live, options.load.phase_memory, |selector| {
        decoder.resource_capacity(selector)
    })?;
    if let Some(progress) = &options.load.progress {
        progress.memory(bundle, report.clone());
    }
    report.require()
}

fn streaming_plan(
    generator: &Bundle,
    decoder: &Bundle,
    device: &Device,
    options: &SynthesisOptions,
    work: u64,
    staging: u64,
    waveform: u64,
) -> Result<(Bundle, Vec<Phase>, Vec<usize>)> {
    let mut bundle = Bundle::default();
    bundle.append("generator/", generator)?;
    // Placement bundles contain resident weights in device arenas (including
    // the CPU arena), and loading scratch in host arenas. Only the completed
    // generator's weights are already allocated at this second load boundary.
    let mut live: Vec<_> = generator
        .all_backings()
        .filter(|&id| matches!(generator.backings[id].arena, Arena::Device { .. }))
        .collect();
    bundle.append("codec/", decoder)?;
    let host = bundle.backing(
        "request/retained_host",
        Arena::Host { pinned: false },
        options.load.retained_host_bytes,
    );
    live.push(host);
    let staging = bundle.backing("request/transfer_staging", Arena::Host { pinned: true }, staging);
    let work = bundle.backing("request/known_working_tensors", Arena::on(device)?, work);
    let extra = bundle.backing("request/extra_workspace", Arena::on(device)?, options.workspace_bytes);
    bundle.component("request", [host, staging, work, extra])?;
    let phases = output_phases(&mut bundle, "tts_streaming", !matches!(device, Device::Cpu), waveform)?;
    Ok((bundle, phases, live))
}

fn admit(
    placement: &Placement,
    device: &Device,
    options: &SynthesisOptions,
    name: &str,
    work: u64,
    waveform: u64,
    upload: u64,
) -> Result<()> {
    let mut bundle = placement.resource_bundle()?;
    let host = bundle.backing(
        "request/retained_host",
        Arena::Host { pinned: false },
        options.load.retained_host_bytes,
    );
    let staging = bundle.backing(
        "request/weight_staging",
        Arena::Host { pinned: true },
        add(&[
            placement.transfer_staging_bytes(device)?,
            // Awaited request uploads/readbacks serialize temporary slots.
            // Large rotary tables exceed the retained slot; small logit copies
            // can also fall back when both retained slots are occupied.
            if !matches!(device, Device::Cpu) { upload } else { 0 },
        ])?,
    );
    let work = bundle.backing("request/known_working_tensors", Arena::on(device)?, work);
    let extra = bundle.backing("request/extra_workspace", Arena::on(device)?, options.workspace_bytes);
    bundle.component("request", [host, staging, work, extra])?;
    let phases = output_phases(&mut bundle, name, !matches!(device, Device::Cpu), waveform)?;
    let report = bundle.evaluate(&phases, &[host], options.load.phase_memory, |selector| {
        placement.resource_capacity(selector)
    })?;
    if let Some(progress) = &options.load.progress {
        progress.memory(bundle, report.clone());
    }
    report.require()
}

fn output_phases(bundle: &mut Bundle, name: &str, native: bool, waveform: u64) -> Result<Vec<Phase>> {
    let common: Vec<_> = bundle.all_components().collect();
    if waveform == 0 {
        return Ok(vec![Phase::new(name, common)]);
    }
    // On CPU the waveform tensor is already in known_working_tensors. Native
    // readback additionally owns a CPU destination and potentially temporary
    // pinned storage. That slot is released before the sample Vec is allocated.
    let destination = bundle.backing(
        "request/pcm_destination",
        Arena::Host { pinned: false },
        if native { waveform } else { 0 },
    );
    let temporary = bundle.backing(
        "request/pcm_transfer",
        Arena::Host { pinned: true },
        if native { waveform } else { 0 },
    );
    let samples = bundle.backing("request/pcm_samples", Arena::Host { pinned: false }, waveform);
    let readback = bundle.component("request/pcm_readback", [destination, temporary])?;
    let output = bundle.component("request/pcm_output", [destination, samples])?;
    Ok(vec![
        Phase::new(format!("{name}/readback"), common.iter().copied().chain([readback])),
        Phase::new(format!("{name}/output"), common.into_iter().chain([output])),
    ])
}
fn bytes(width: u64, shape: &[usize]) -> Result<u64> {
    shape
        .iter()
        .try_fold(width, |n, &dimension| n.checked_mul(dimension as u64))
        .filter(|&n| n <= isize::MAX as u64)
        .context("TTS working storage extent overflow")
}
fn add(sizes: &[u64]) -> Result<u64> {
    sizes
        .iter()
        .try_fold(0u64, |n, &size| n.checked_add(size))
        .filter(|&n| n <= isize::MAX as u64)
        .context("TTS working storage extent overflow")
}
fn stack_work(c: &generator::StackConfig, rows: usize, capacity: usize, sms: usize) -> Result<u64> {
    // Conservative explicit backing for a layer's hidden/projection/MLP/rotary
    // tensors and FA2 output/split workspace. BF16 storage is charged at F32 width
    // here to cover normalization/cast working values without hidden conversion.
    add(&[
        bytes(4, &[rows, c.backbone.hidden_size, 10])?,
        bytes(4, &[rows, c.backbone.intermediate_size, 3])?,
        bytes(4, &[rows, c.backbone.num_attention_heads, c.backbone.head_dim, 5])?,
        bytes(4, &[rows, c.backbone.num_key_value_heads, c.backbone.head_dim, 4])?,
        attention_work(&c.backbone, rows, rows, sms)?.max(attention_work(&c.backbone, 1, capacity, sms)?),
        bytes(4, &[rows, c.vocab_size])?,
    ])
}
fn attention_work(c: &crate::qwen::dense::Config, rows: usize, keys: usize, sms: usize) -> Result<u64> {
    let tile_rows = if c.head_dim <= 256 { 64 } else { 32 };
    let tiles = rows.div_ceil(tile_rows);
    let work_heads = if rows == 1 {
        let group = c
            .num_attention_heads
            .checked_div(c.num_key_value_heads)
            .context("TTS attention needs KV heads")?;
        c.num_key_value_heads
            .checked_mul(group.div_ceil(tile_rows))
            .context("TTS attention work extent overflow")?
    } else {
        c.num_attention_heads
    };
    // The owner caps split-KV at 128 and one split per key block, and uses one
    // split when query tiles already occupy the device. Sixteen is the smallest
    // exported key tile, so this bounds every successful inference dispatch.
    let splits = if sms == 0
        || tiles
            .checked_mul(work_heads)
            .context("TTS attention tile extent overflow")? as f32
            >= 0.8 * sms as f32
    {
        1
    } else {
        128.min(sms).min(keys.div_ceil(16))
    };
    add(&[
        bytes(2, &[rows, c.num_attention_heads, c.head_dim])?,
        if splits > 1 {
            bytes(
                4,
                &[
                    splits,
                    rows,
                    c.num_attention_heads,
                    c.head_dim
                        .checked_add(1)
                        .context("TTS attention split width overflow")?,
                ],
            )?
        } else {
            0
        },
        bytes(4, &[keys.div_ceil(16)])?,
        bytes(4, &[rows, 3])?,
        bytes(4, &[tiles, 6])?,
    ])
}
fn generator_work(c: &generator::Config, rows: usize, capacity: usize, device: &Device) -> Result<u64> {
    let t = &c.talker_config;
    let p = &t.code_predictor_config;
    let sms = match device {
        Device::Cpu => 0,
        #[cfg(feature = "cuda")]
        Device::Cuda(native) => native.gpu().compute_unit_count as usize * 2,
        #[cfg(feature = "hip")]
        Device::Hip(native) => native.gpu().compute_unit_count as usize * 2,
        _ => anyhow::bail!("TTS workspace planning requires CPU, CUDA or HIP"),
    };
    add(&[
        crate::qwen::dense::Cache::bytes(&t.stack.backbone, capacity)?,
        p.backbone.cache_bytes(16)?,
        bytes(4, &[rows, t.text_hidden_size, 6])?,
        bytes(4, &[16, t.stack.backbone.hidden_size, 3])?,
        stack_work(&t.stack, rows, capacity, sms)?,
        stack_work(p, 2, 16, sms)?,
    ])
}
fn decoder_work(config: &codec::Config, frames: usize) -> Result<u64> {
    let c = &config.decoder_config;
    let t = &c.transformer;
    let mut time = frames.checked_mul(4).context("TTS decoder extent overflow")?;
    let mut convolution = bytes(4, &[time + 64, c.latent_dim, 16])?;
    for (index, &rate) in c.upsample_rates.iter().enumerate() {
        time = time.checked_mul(rate).context("TTS decoder extent overflow")?;
        convolution = convolution.max(bytes(4, &[time + 64, c.decoder_dim >> (index + 1), 16])?);
    }
    add(&[
        convolution,
        bytes(4, &[c.codebook_size, c.codebook_dim])?,
        bytes(4, &[frames, c.codebook_dim, 6])?,
        bytes(4, &[frames, t.hidden_size, 10])?,
        bytes(4, &[frames, t.intermediate_size, 3])?,
        bytes(4, &[frames, t.num_attention_heads, t.head_dim, 6])?,
        bytes(4, &[frames, frames, t.num_attention_heads, 3])?,
        bytes(4, &[frames, 1920])?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use clumsy_nn::resource::MemoryPolicy;
    #[test]
    fn attention_workspace_refuses_zero_kv_heads_without_a_loaded_model() -> Result<()> {
        let c = serde_json::from_value(serde_json::json!({
            "hidden_act":"silu", "hidden_size":32, "intermediate_size":64,
            "num_hidden_layers":2, "num_attention_heads":4, "num_key_value_heads":0,
            "head_dim":16, "max_position_embeddings":32, "rms_norm_eps":1e-6
        }))?;
        assert!(attention_work(&c, 1, 16, 1).is_err());
        Ok(())
    }
    #[test]
    fn streaming_admission_counts_both_models_and_retained_output() -> Result<()> {
        let mut generator = Bundle::default();
        let weight = generator.backing("weight/0", Arena::on(&Device::Cpu)?, 1000);
        generator.component("weights/model", [weight])?;
        let loading = generator.backing("loading/source", Arena::Host { pinned: false }, 17);
        generator.component("loading", [loading])?;
        let mut decoder = Bundle::default();
        let weight = decoder.backing("weight/0", Arena::on(&Device::Cpu)?, 2000);
        decoder.component("weights/model", [weight])?;
        let loading = decoder.backing("loading/source", Arena::Host { pinned: false }, 19);
        decoder.component("loading", [loading])?;
        let mut options = SynthesisOptions {
            load: codec::LoadOptions {
                retained_host_bytes: 50,
                ..Default::default()
            },
            workspace_bytes: 7,
            ..Default::default()
        };
        let (bundle, phases, live) = streaming_plan(&generator, &decoder, &Device::Cpu, &options, 300, 11, 100)?;
        let policy = MemoryPolicy {
            host_bytes: Some(3504),
            pinned_bytes: Some(11),
            ..Default::default()
        };
        let report = bundle.evaluate(&phases, &live, policy, |_| Ok(None))?;
        assert!(report.accepted);
        // Generator+codec weights, both loading bounds, request work, caller
        // retention, shared transfer staging, extra workspace and one PCM Vec.
        assert_eq!(report.peak_host_bytes, 3504);
        assert_eq!(report.peak_pinned_bytes, 11);
        assert_eq!(report.phases[1].additional_host_bytes, 2454);
        // The already loaded generator is retained in the total, but is not
        // charged as a second allocation against current device availability.
        assert_eq!(report.peaks[0].backing_bytes, 3307);
        assert_eq!(report.peaks[0].additional_bytes, 2307);
        for policy in [
            MemoryPolicy {
                host_bytes: Some(3503),
                ..policy
            },
            MemoryPolicy {
                pinned_bytes: Some(10),
                ..policy
            },
        ] {
            assert!(!bundle.evaluate(&phases, &live, policy, |_| Ok(None))?.accepted);
        }
        options.load.retained_host_bytes += 1;
        let (bundle, phases, live) = streaming_plan(&generator, &decoder, &Device::Cpu, &options, 300, 11, 100)?;
        assert!(!bundle.evaluate(&phases, &live, policy, |_| Ok(None))?.accepted);
        Ok(())
    }

    #[test]
    fn waveform_readback_and_publish_have_distinct_peaks() -> Result<()> {
        let waveform = 300 * 1920 * 4;
        let mut bundle = Bundle::default();
        let phases = output_phases(&mut bundle, "tts", true, waveform)?;
        let policy = MemoryPolicy {
            host_bytes: Some(2 * waveform),
            pinned_bytes: Some(waveform),
            ..Default::default()
        };
        let report = bundle.evaluate(&phases, &[], policy, |_| Ok(None))?;
        assert!(report.accepted);
        assert_eq!(report.peak_host_bytes, 4_608_000);
        assert_eq!(report.peak_pinned_bytes, 2_304_000);
        for policy in [
            MemoryPolicy {
                host_bytes: Some(2 * waveform - 1),
                ..policy
            },
            MemoryPolicy {
                pinned_bytes: Some(waveform - 1),
                ..policy
            },
        ] {
            assert!(!bundle.evaluate(&phases, &[], policy, |_| Ok(None))?.accepted);
        }
        let mut cpu = Bundle::default();
        let pcm = cpu.backing("waveform", Arena::on(&Device::Cpu)?, waveform);
        cpu.component("decoder", [pcm])?;
        let phases = output_phases(&mut cpu, "tts", false, waveform)?;
        let report = cpu.evaluate(&phases, &[], policy, |_| Ok(None))?;
        assert_eq!(report.peak_host_bytes, 2 * waveform);
        assert_eq!(report.peak_pinned_bytes, 0);
        Ok(())
    }
}
