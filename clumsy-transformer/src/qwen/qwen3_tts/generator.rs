//! BF16 talker and residual-code predictor for Qwen3-TTS 12 Hz model families.
// Adapted from Qwen3-TTS commit 022e286b98fbec7e1e916cb940cdf532cd9f488e,
// modeling_qwen3_tts.py. See THIRD_PARTY_NOTICES.md.
// Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//     http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Changes: typed native BF16 loading, unpadded tensor inputs, explicit complete
// code frames, separate request histories and observable reference boundaries.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Embedding,
    Linear,
    Module,
    Placement,
    Result,
    SourceArchive,
    Tensor,
    U24,
    embedding,
    linear_b,
};
use clumsy_tensor::operation::shape;
use std::path::Path;
mod config;
mod generation;
mod sampling;
mod text;
use crate::qwen::dense::{
    Cache,
    Transformer,
};
pub use config::{
    Config,
    Dialect,
    ModelKind,
    StackConfig,
    TalkerConfig,
};
pub use generation::{
    FinishReason,
    GeneratedCodes,
    GenerationOptions,
};
pub use sampling::CodeSelection;
pub use text::TextProcessor;

#[cfg(feature = "ggml")]
const CODEC_HEAD: &str = "talker.codec_head";

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub resident: crate::ResidentOptions,
    /// Training without a selection optimizes the full dense component.
    pub mode: clumsy_nn::LoadMode,
    /// Train only the selected adapter factors.
    pub lora: Option<clumsy_nn::LoraConfig>,
    /// Apply captured PEFT factors for frozen inference.
    pub adapter: Option<clumsy_nn::peft::AdapterFile>,
    /// Train only `talker.codec_head` using this deployment encoding in every forward.
    #[cfg(feature = "ggml")]
    pub codec_head_qat: Option<clumsy_compute::encoding::QuantizedFormat>,
}

/// Tokenized conditioning for the native generator. Design IDs use Qwen's
/// complete user-role instruction wrapper; speech IDs use the assistant wrapper.
pub type TokenizedVoice<'a> = super::Voice<'a, &'a [U24]>;

pub(super) enum SourcePolicy<'a> {
    Synthesis,
    Generator(&'a crate::model::ComponentWeights),
}

/// One complete 12 Hz frame in codebook order. Every entry is in 0..2048.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeFrame([u32; 16]);
impl CodeFrame {
    pub fn new(codes: [u32; 16]) -> Result<Self> {
        ensure!(
            codes.iter().all(|&code| code < 2048),
            "TTS frame code outside 2048-entry codebooks"
        );
        Ok(Self(codes))
    }
    pub fn codes(&self) -> &[u32; 16] {
        &self.0
    }
}

/// Dense BF16 `[positions,hidden]` and `[positions,codec_vocabulary]` outputs.
pub struct TalkerOutput {
    pub hidden: Tensor,
    pub logits: Tensor,
}

/// A fresh offline prompt. The pad row is added after each complete code frame.
pub struct Conditioning {
    input: Tensor,
    pad: Tensor,
}
impl Conditioning {
    pub fn embeddings(&self) -> &Tensor {
        &self.input
    }
    pub fn pad_embedding(&self) -> &Tensor {
        &self.pad
    }
}

/// Ordinary resident BF16 generator weights. The independent F32 waveform
/// decoder remains in [`super::codec`]; this owner has no audio encoder.
pub struct Model {
    config: Config,
    device: Device,
    placement: Placement,
    text_embedding: Embedding,
    text_fc1: Linear,
    text_fc2: Linear,
    codec_embedding: Embedding,
    pub(super) preset_rows: Option<super::adapter::PresetRows>,
    talker: Transformer,
    talker_head: Linear,
    predictor: Transformer,
    predictor_projection: Option<Linear>,
    predictor_embeddings: Vec<Embedding>,
    predictor_heads: Vec<Linear>,
    training: Option<clumsy_nn::VarStore>,
}
impl Model {
    pub async fn load_with_options(path: impl AsRef<Path>, device: Device, options: LoadOptions) -> Result<Self> {
        let path = path.as_ref();
        let config = Config::from_json(crate::pretrained::checkpoint_sidecar(path)?)?;
        Self::from_archive(config, SourceArchive::open(path).await?, device, options).await
    }
    pub async fn from_archive(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: LoadOptions,
    ) -> Result<Self> {
        let policy = crate::model::ComponentWeights::speech(options.mode, options.lora, options.adapter)?;
        #[cfg(feature = "ggml")]
        let policy = match options.codec_head_qat {
            Some(format) => policy.qat(CODEC_HEAD, format)?,
            None => policy,
        };
        Self::from_archive_admitted(config, source, device, options.resident, policy, |_| Ok(())).await
    }
    pub(crate) async fn from_archive_admitted(
        config: Config,
        source: SourceArchive<'_>,
        device: Device,
        options: crate::ResidentOptions,
        policy: crate::model::ComponentWeights,
        admit: impl FnOnce(&Placement) -> Result<()>,
    ) -> Result<Self> {
        config.supports()?;
        let load = options.begin(policy.mode)?;
        Self::validate_source(&source, SourcePolicy::Generator(&policy))?;
        load.component("qwen3_tts_generator", source, &device)?
            .load(
                &policy,
                admit,
                |placement| Self::declare(config, placement, device),
                |model| &mut model.training,
            )
            .await
    }

    /// A packed semantic head is a frozen generator export, not a paired
    /// synthesis bundle or a source for training or adapters.
    pub(super) fn validate_source(source: &SourceArchive<'_>, policy: SourcePolicy<'_>) -> Result<()> {
        ensure!(!source.is_gguf(), "Qwen3-TTS requires BF16 safetensors");
        let allow_packed_head = matches!(policy, SourcePolicy::Generator(weights)
            if weights.mode == clumsy_nn::LoadMode::Inference && weights.lora().is_none());
        // Native aliases are generator names too, even when the backing tensor
        // is stored outside `talker.`. Check the representation placement will use.
        let state = source
            .has_schema(clumsy_nn::STATE_METADATA_KEY)
            .then(|| source.saved_state())
            .transpose()?;
        // A paired bundle must contain physical talker weights. A standalone
        // archive may supply every logical name through native aliases.
        let mut physical = source
            .tensors()
            .keys()
            .filter(|name| name.starts_with("talker."))
            .peekable();
        let mut aliases = state
            .iter()
            .flat_map(|s| s.aliases.keys())
            .filter(|name| name.starts_with("talker."))
            .peekable();
        ensure!(
            physical.peek().is_some() || (matches!(policy, SourcePolicy::Generator(_)) && aliases.peek().is_some()),
            "checkpoint has no TTS talker weights"
        );
        for name in physical.chain(aliases) {
            let dense = if let Some(state) = &state {
                let info = state.state_info(name)?;
                if allow_packed_head
                    && name.as_ref() == "talker.codec_head.weight"
                    && info
                        .encoding
                        .is_some_and(|format| clumsy_nn::QuantizedType::has_decoder(format, info.dtype))
                    && info.dtype == DType::BF16
                    && info.name == *name
                    && !state.aliases.values().any(|target| target == name)
                {
                    continue;
                }
                info.dtype == DType::BF16 && info.encoding.is_none()
            } else {
                source.tensor(name)?.tensor_dtype()? == DType::BF16
            };
            ensure!(dense, "TTS tensor {name} must retain BF16 storage");
        }
        Ok(())
    }
    async fn declare(config: Config, placement: Placement, device: Device) -> Result<Self> {
        let v = placement.builder(DType::BF16)?.pp("talker");
        let c = &config.talker_config;
        let h = c.stack.backbone.hidden_size;
        let text_embedding = embedding(
            crate::text_config::checked_vocab_size(c.text_vocab_size)?,
            c.text_hidden_size,
            v.pp("model.text_embedding"),
        )
        .await?;
        let text_fc1 = linear_b(
            c.text_hidden_size,
            c.text_hidden_size,
            true,
            v.pp("text_projection.linear_fc1"),
        )
        .await?
        .with_bf16_bias_before_rounding();
        let text_fc2 = linear_b(c.text_hidden_size, h, true, v.pp("text_projection.linear_fc2"))
            .await?
            .with_bf16_bias_before_rounding();
        let codec_embedding = embedding(c.stack.vocab_size, h, v.pp("model.codec_embedding")).await?;
        let talker = Transformer::load(v.pp("model"), &c.stack.backbone, &c.stack.rope).await?;
        let talker_head = linear_b(h, c.stack.vocab_size, false, v.pp("codec_head")).await?;
        let predictor = Transformer::load(
            v.pp("code_predictor.model"),
            &c.code_predictor_config.backbone,
            &c.code_predictor_config.rope,
        )
        .await?;
        let predictor_width = c.code_predictor_config.backbone.hidden_size;
        ensure!(
            c.code_predictor_config.backbone.max_position_embeddings >= c.stack.num_code_groups,
            "TTS predictor context must hold a complete sixteen-position frame"
        );
        config.check_prompt_controls()?;
        let predictor_projection = if predictor_width != h {
            Some(
                linear_b(h, predictor_width, true, v.pp("code_predictor.small_to_mtp_projection"))
                    .await?
                    .with_bf16_bias_before_rounding(),
            )
        } else {
            None
        };
        let mut predictor_embeddings = Vec::new();
        let mut predictor_heads = Vec::new();
        for i in 0..15 {
            predictor_embeddings.push(
                embedding(
                    c.code_predictor_config.vocab_size,
                    h,
                    v.pp(format!("code_predictor.model.codec_embedding.{i}")),
                )
                .await?,
            );
            predictor_heads.push(
                linear_b(
                    predictor_width,
                    c.code_predictor_config.vocab_size,
                    false,
                    v.pp(format!("code_predictor.lm_head.{i}")),
                )
                .await?,
            );
        }
        Ok(Self {
            config,
            device,
            placement,
            text_embedding,
            text_fc1,
            text_fc2,
            codec_embedding,
            preset_rows: None,
            talker,
            talker_head,
            predictor,
            predictor_projection,
            predictor_embeddings,
            predictor_heads,
            training: None,
        })
    }
    pub fn config(&self) -> &Config {
        &self.config
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn placement(&self) -> &Placement {
        &self.placement
    }
    /// Recompute each talker layer during backward instead of retaining its
    /// activations. Applies to the uncached talker forward of a LoRA training load
    /// and changes no value. The code predictor stays eager: its sequence is one
    /// frame's codebooks. Layer boundaries and rotary tables are still retained, and
    /// an observer receives each replayed layer's output but not its interior values.
    pub fn set_activation_checkpointing(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.placement.lora_config().is_some(),
            "activation checkpointing requires a LoRA training load"
        );
        self.talker.set_activation_checkpointing(enabled);
        Ok(())
    }
    /// Trainable generator weights, excluding the separate speaker and waveform models.
    pub fn parameters(&self) -> Result<clumsy_nn::Parameters> {
        Ok(self
            .training
            .as_ref()
            .context("TTS generator was not loaded for training")?
            .parameters())
    }
    fn require_inference(&self) -> Result<()> {
        ensure!(
            self.training.is_none(),
            "TTS generation and mutable caches are inference-only"
        );
        Ok(())
    }

    fn matrix(&self, tensor: &Tensor, width: usize) -> Result<usize> {
        ensure!(
            tensor.layout().rank() == 2
                && tensor.layout().dim(0) > 0
                && tensor.layout().dim(1) == width
                && tensor.dtype() == DType::BF16
                && tensor.quantization().is_none()
                && tensor.device().same_device(&self.device.as_ref()),
            "TTS requires a nonempty local dense BF16 matrix of the configured width"
        );
        Ok(tensor.layout().dim(0))
    }
    async fn lookup(&self, table: &Embedding, ids: &[u32]) -> Result<Tensor> {
        let ids = Tensor::from_slice_on(ids, &[ids.len()], &self.device).await?;
        table.forward_single(&ids).await
    }
    async fn text(&self, ids: &[u32]) -> Result<Tensor> {
        let input = self.lookup(&self.text_embedding, ids).await?;
        let hidden = self.text_fc1.forward_single(&input).await?;
        let hidden = self
            .config
            .talker_config
            .stack
            .backbone
            .hidden_act
            .forward_single(&hidden)
            .await?;
        self.text_fc2.forward_single(&hidden).await
    }

    /// Consume the complete Qwen assistant wrapper emitted by the speech text
    /// processor. Explicit language and voice names are case-insensitive.
    pub fn condition(
        &self,
        tokens: &[U24],
        voice: TokenizedVoice<'_>,
        language: &str,
    ) -> impl Future<Output = Result<Conditioning>> {
        self.condition_observed(tokens, voice, language, |_, _| {})
    }
    pub async fn condition_observed(
        &self,
        tokens: &[U24],
        voice: TokenizedVoice<'_>,
        language: &str,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Conditioning> {
        let c = &self.config.talker_config;
        let PromptPlan {
            ids,
            metadata,
            speaker_id,
            instructions,
            ..
        } = prompt_plan(&self.config, tokens, voice, language)?;
        let content = &ids[3..ids.len() - 5];
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let role = self.text(&ids[..3]).await?;
            let controls = self
                .text(&[
                    self.config.tts_bos_token_id,
                    self.config.tts_eos_token_id,
                    self.config.tts_pad_token_id,
                ])
                .await?;
            let bos = controls.narrow(0, 0, 1)?;
            let eos = controls.narrow(0, 1, 1)?;
            let pad = controls.narrow(0, 2, 1)?;
            let tags = self.lookup(&self.codec_embedding, &metadata).await?;
            let speaker = match voice {
                TokenizedVoice::Preset(_) => {
                    let id = speaker_id.context("preset has no codec ID")?;
                    Some(if let Some(rows) = &self.preset_rows {
                        let row = rows.get(&id).context("adapter has no row for this preset")?;
                        Tensor::from_slice_on(row, &[1, c.stack.backbone.hidden_size], &self.device)
                            .await?
                            .to_dtype(DType::BF16)
                            .await?
                    } else {
                        self.lookup(&self.codec_embedding, &[id]).await?
                    })
                }
                TokenizedVoice::Speaker(speaker) => Some(
                    Tensor::from_slice_on(speaker.values(), &[1, c.stack.backbone.hidden_size], &self.device)
                        .await?
                        .to_dtype(DType::BF16)
                        .await?,
                ),
                TokenizedVoice::Design(_) => None,
            };
            let meta = if let Some(speaker) = speaker {
                shape::cat(&[&tags, &speaker], 0).await?
            } else {
                tags
            }
            .add(&pad)
            .await?;
            let codec_pad = self.lookup(&self.codec_embedding, &[c.codec_pad_id]).await?;
            let before_text = codec_pad.add(&bos).await?;
            let content = shape::cat(&[&self.text(content).await?, &eos], 0)
                .await?
                .add(&codec_pad)
                .await?;
            let last = self
                .lookup(&self.codec_embedding, &[c.codec_bos_id])
                .await?
                .add(&pad)
                .await?;
            observe("role", &role);
            observe("controls", &controls);
            observe("metadata", &meta);
            observe("before_text", &before_text);
            observe("content", &content);
            observe("last", &last);
            let mut rows = Vec::new();
            if !instructions.is_empty() {
                let instruction = self.text(&instructions).await?;
                observe("instruction", &instruction);
                rows.push(instruction);
            }
            rows.extend([role, meta, before_text, content, last]);
            let input = shape::cat(&rows, 0).await?;
            observe("input", &input);
            Ok(Conditioning { input, pad })
        }
        .await;
        execution.finish().await?;
        result
    }

    pub fn forward_talker(&self, input: &Tensor) -> impl Future<Output = Result<TalkerOutput>> {
        self.forward_talker_observed(input, |_, _| {})
    }
    pub async fn forward_talker_observed(
        &self,
        input: &Tensor,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<TalkerOutput> {
        let count = self.matrix(input, self.config.talker_config.stack.backbone.hidden_size)?;
        ensure!(
            count <= self.config.talker_config.stack.backbone.max_position_embeddings,
            "TTS talker input exceeds context"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.talker_inner(input, None, &mut observe).await;
        execution.finish().await?;
        result
    }
    async fn talker_inner(
        &self,
        input: &Tensor,
        cache: Option<&mut Cache>,
        observe: &mut impl FnMut(&str, &Tensor),
    ) -> Result<TalkerOutput> {
        let hidden = self
            .talker
            .forward(input, &self.config.talker_config.stack.backbone, cache, observe)
            .await?;
        let logits = self.talker_head.forward_single(&hidden).await?;
        observe("logits", &logits);
        Ok(TalkerOutput { hidden, logits })
    }

    /// Return fifteen `[2048]` distributions for c1..c15, given the previous
    /// talker hidden row and teacher codes. The last code is not a predictor input.
    pub fn predictor_logits(
        &self,
        previous_hidden: &Tensor,
        codes: &CodeFrame,
    ) -> impl Future<Output = Result<Tensor>> {
        self.predictor_logits_observed(previous_hidden, codes, |_, _| {})
    }
    pub async fn predictor_logits_observed(
        &self,
        previous_hidden: &Tensor,
        codes: &CodeFrame,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        ensure!(
            self.matrix(previous_hidden, self.config.talker_config.stack.backbone.hidden_size)? == 1,
            "predictor requires one previous talker hidden row"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let mut rows = vec![
                previous_hidden.clone(),
                self.lookup(&self.codec_embedding, &codes.0[..1]).await?,
            ];
            for i in 0..14 {
                rows.push(
                    self.lookup(&self.predictor_embeddings[i], &codes.0[i + 1..i + 2])
                        .await?,
                );
            }
            let input = shape::cat(&rows, 0).await?;
            observe("input", &input);
            let input = self.project_predictor(&input).await?;
            observe("projected_input", &input);
            let hidden = self
                .predictor
                .forward(
                    &input,
                    &self.config.talker_config.code_predictor_config.backbone,
                    None,
                    &mut observe,
                )
                .await?;
            let mut logits = Vec::new();
            for (i, head) in self.predictor_heads.iter().enumerate() {
                let value = head.forward_single(&hidden.narrow(0, i + 1, 1)?).await?;
                observe(&format!("head.{i}"), &value);
                logits.push(value);
            }
            let output = shape::cat(&logits, 0).await?;
            observe("logits", &output);
            Ok(output)
        }
        .await;
        execution.finish().await?;
        result
    }

    /// The same teacher-forced distributions using a fresh sixteen-position
    /// BF16 cache: two-position prefill, then fourteen one-position appends.
    pub fn predictor_cached_logits(
        &self,
        previous_hidden: &Tensor,
        codes: &CodeFrame,
    ) -> impl Future<Output = Result<Tensor>> {
        self.predictor_cached_logits_observed(previous_hidden, codes, |_, _| {})
    }

    /// Observe the same cached prediction without changing its execution or
    /// publication order. Stage names begin with `step.0` through `step.14`.
    pub async fn predictor_cached_logits_observed(
        &self,
        previous_hidden: &Tensor,
        codes: &CodeFrame,
        mut observe: impl FnMut(&str, &Tensor),
    ) -> Result<Tensor> {
        self.require_inference()?;
        ensure!(
            self.matrix(previous_hidden, self.config.talker_config.stack.backbone.hidden_size)? == 1,
            "predictor requires one previous talker hidden row"
        );
        let mut cache = Cache::new(
            &self.config.talker_config.code_predictor_config.backbone,
            16,
            &self.device,
        )
        .await?;
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            let mut logits = Vec::with_capacity(self.predictor_heads.len());
            self.predict_residuals(
                previous_hidden,
                codes.0[0],
                &mut cache,
                || Ok(()),
                |i, name, value| observe(&format!("step.{i}.{name}"), value),
                async |i, output| {
                    logits.push(output);
                    Ok(codes.0[i + 1])
                },
            )
            .await?;
            shape::cat(&logits, 0).await
        }
        .await;
        execution.finish().await?;
        result
    }

    /// Prefill with the talker row and semantic code, then feed back each accepted
    /// residual except the last. A failed selection leaves the KV write private.
    async fn predict_residuals(
        &self,
        previous_hidden: &Tensor,
        mut code: u32,
        cache: &mut Cache,
        mut check: impl FnMut() -> Result<()>,
        mut observe: impl FnMut(usize, &str, &Tensor),
        mut next: impl AsyncFnMut(usize, Tensor) -> Result<u32>,
    ) -> Result<()> {
        for (i, head) in self.predictor_heads.iter().enumerate() {
            check()?;
            let input = if i == 0 {
                let semantic = self.lookup(&self.codec_embedding, &[code]).await?;
                shape::cat(&[previous_hidden, &semantic], 0).await?
            } else {
                self.lookup(&self.predictor_embeddings[i - 1], &[code]).await?
            };
            observe(i, "input", &input);
            let input = self.project_predictor(&input).await?;
            observe(i, "projected_input", &input);
            let hidden = self
                .predictor
                .forward(
                    &input,
                    &self.config.talker_config.code_predictor_config.backbone,
                    Some(cache),
                    &mut |name, value| observe(i, name, value),
                )
                .await?;
            let output = head
                .forward_single(&hidden.narrow(0, hidden.layout().dim(0) - 1, 1)?)
                .await?;
            observe(i, "logits", &output);
            code = next(i, output).await?;
            cache.publish(input.layout().dim(0))?;
        }
        Ok(())
    }

    async fn project_predictor(&self, input: &Tensor) -> Result<Tensor> {
        if let Some(projection) = &self.predictor_projection {
            projection.forward_single(input).await
        } else {
            Ok(input.clone())
        }
    }

    /// Sum all codebook embeddings in F32, round once to BF16, then add the
    /// separate BF16 text/pad row. No weight or transformer is widened.
    pub async fn frame_embedding(&self, codes: &CodeFrame, pad: &Tensor) -> Result<Tensor> {
        ensure!(
            self.matrix(pad, self.config.talker_config.stack.backbone.hidden_size)? == 1,
            "TTS frame requires one pad row"
        );
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = self.frame_inner(codes, pad).await;
        execution.finish().await?;
        result
    }
    async fn frame_inner(&self, codes: &CodeFrame, pad: &Tensor) -> Result<Tensor> {
        let mut rows = vec![self.lookup(&self.codec_embedding, &codes.0[..1]).await?];
        for i in 0..15 {
            rows.push(
                self.lookup(&self.predictor_embeddings[i], &codes.0[i + 1..i + 2])
                    .await?,
            );
        }
        shape::cat(&rows, 0)
            .await?
            .to_dtype(DType::F32)
            .await?
            .sum(0, true)
            .await?
            .to_dtype(DType::BF16)
            .await?
            .add(pad)
            .await
    }

    /// A dedicated unpadded talker history, with native BF16 KV storage.
    pub async fn session(&self, context_limit: usize) -> Result<TalkerSession<'_>> {
        self.require_inference()?;
        Ok(TalkerSession {
            model: self,
            cache: Cache::new(&self.config.talker_config.stack.backbone, context_limit, &self.device).await?,
        })
    }
}

pub(crate) struct PromptPlan {
    ids: Vec<u32>,
    metadata: Vec<u32>,
    speaker_id: Option<u32>,
    instructions: Vec<u32>,
    pub positions: usize,
}
pub(crate) fn prompt_plan(
    config: &Config,
    tokens: &[U24],
    voice: TokenizedVoice<'_>,
    language: &str,
) -> Result<PromptPlan> {
    let c = &config.talker_config;
    let ids = tokens.iter().map(|id| id.get()).collect::<Vec<_>>();
    ensure!(
        ids.len() > 8 && ids.iter().all(|&id| (id as usize) < c.text_vocab_size),
        "TTS text must contain nonempty in-vocabulary content"
    );
    ensure!(
        ids[..3] == [config.im_start_token_id, config.assistant_token_id, text::NEWLINE]
            && ids[ids.len() - 5..]
                == [
                    config.im_end_token_id,
                    text::NEWLINE,
                    config.im_start_token_id,
                    config.assistant_token_id,
                    text::NEWLINE
                ],
        "TTS text needs the complete assistant wrapper"
    );
    let language = language.to_lowercase();
    let (speaker_id, instructions, has_speaker) = match (config.tts_model_type, voice) {
        (ModelKind::CustomVoice, TokenizedVoice::Preset(speaker)) => {
            let speaker = speaker.to_lowercase();
            (
                Some(*c.spk_id.get(&speaker).context("unsupported TTS speaker")?),
                Vec::new(),
                true,
            )
        }
        (ModelKind::VoiceDesign, TokenizedVoice::Design(instruction)) => {
            let ids = instruction.iter().map(|id| id.get()).collect::<Vec<_>>();
            ensure!(
                ids.len() > 5
                    && ids.iter().all(|&id| (id as usize) < c.text_vocab_size)
                    && ids[0] == config.im_start_token_id
                    && ids[ids.len() - 2..] == [config.im_end_token_id, text::NEWLINE],
                "VoiceDesign needs a complete nonempty instruction wrapper"
            );
            (None, ids, false)
        }
        (ModelKind::Base, TokenizedVoice::Speaker(speaker)) => {
            speaker.validate_width(c.stack.backbone.hidden_size)?;
            (None, Vec::new(), true)
        }
        _ => anyhow::bail!("voice conditioning does not match the configured Qwen3-TTS model kind"),
    };
    let mut language_id = if language == "auto" {
        None
    } else {
        Some(*c.codec_language_id.get(&language).context("unsupported TTS language")?)
    };
    if matches!(language.as_str(), "auto" | "chinese")
        && let TokenizedVoice::Preset(speaker) = voice
        && let Some(Dialect::Language(dialect)) = c.spk_is_dialect.get(&speaker.to_lowercase())
    {
        language_id = Some(*c.codec_language_id.get(dialect).context("unknown TTS dialect")?);
    }
    let metadata = if let Some(id) = language_id {
        vec![c.codec_think_id, c.codec_think_bos_id, id, c.codec_think_eos_id]
    } else {
        vec![c.codec_nothink_id, c.codec_think_bos_id, c.codec_think_eos_id]
    };
    let positions = ids
        .len()
        .checked_add(metadata.len())
        .and_then(|n| n.checked_add(usize::from(has_speaker)))
        .and_then(|n| n.checked_add(instructions.len()))
        .and_then(|n| n.checked_sub(2))
        .context("TTS prompt extent overflow")?;
    ensure!(
        positions <= c.stack.backbone.max_position_embeddings,
        "TTS prompt exceeds model context"
    );
    Ok(PromptPlan {
        ids,
        metadata,
        speaker_id,
        instructions,
        positions,
    })
}

/// The model is borrowed; the cache is private to this session. A failed append
/// leaves the preceding valid length unchanged. Reset permits fresh reuse.
pub struct TalkerSession<'a> {
    model: &'a Model,
    cache: Cache,
}
impl TalkerSession<'_> {
    pub fn len(&self) -> usize {
        self.cache.position
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn reset(&mut self) {
        self.cache.reset();
    }
    pub async fn forward(&mut self, input: &Tensor) -> Result<TalkerOutput> {
        let count = self
            .model
            .matrix(input, self.model.config.talker_config.stack.backbone.hidden_size)?;
        self.cache.validate_append(count)?;
        let execution = self.model.placement.prepare_execution(&self.model.device).await?;
        let result = self
            .model
            .talker_inner(input, Some(&mut self.cache), &mut |_, _| {})
            .await;
        execution.finish().await?;
        if result.is_ok() {
            self.cache.publish(count)?;
        }
        result
    }
}

#[cfg(all(test, feature = "ggml"))]
mod tests {
    use super::*;
    use crate::model::ComponentWeights;

    #[clumsy_compute_macros::test]
    async fn packed_head_requires_standalone_frozen_inference() -> Result<()> {
        let store = clumsy_nn::VarStore::new();
        let weight = Tensor::from_slice_on(&[1f32; 32], &[1, 32], &Device::Cpu)
            .await?
            .to_dtype(DType::BF16)
            .await?;
        let packed =
            clumsy_tensor::quantized::quantize_weight_training(&weight, clumsy_nn::QuantizedFormat::Q8_0).await?;
        let head = "talker.codec_head.weight";
        store.insert_quantized_parameter(head, packed)?;
        let bytes = store.to_safetensors().await?;
        let source = SourceArchive::from_bytes(&bytes)?;
        let inference = ComponentWeights::default();
        Model::validate_source(&source, SourcePolicy::Generator(&inference))?;
        let training = ComponentWeights {
            mode: clumsy_nn::LoadMode::Training,
            ..Default::default()
        };
        for policy in [SourcePolicy::Synthesis, SourcePolicy::Generator(&training)] {
            let error = Model::validate_source(&source, policy).unwrap_err();
            assert!(error.to_string().contains(head), "{error:#}");
        }
        store.alias("shared", head)?;
        let bytes = store.to_safetensors().await?;
        assert!(
            Model::validate_source(&SourceArchive::from_bytes(&bytes)?, SourcePolicy::Generator(&inference)).is_err()
        );
        Ok(())
    }
}
