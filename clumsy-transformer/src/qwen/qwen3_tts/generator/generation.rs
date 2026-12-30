//! Bounded, request-owned semantic and residual-code generation.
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
// Changes: explicit complete-frame limits, independent selection, private native
// BF16 caches, awaited complete-frame publication and cooperative cancellation
// boundaries between predictor steps.
use super::{
    Cache,
    CodeFrame,
    CodeSelection,
    Model,
    sampling::{
        Selector,
        semantic_scores,
    },
};
use crate::qwen::qwen3_tts::codec::Codes;
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Module,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::operation::shape;
use std::hash::{
    BuildHasher,
    RandomState,
};

/// Both stages default to temperature 0.9, top-k 50 and top-p 1 from the checkpoint.
/// A seed replays native draws with identical logits and options. It does not
/// reproduce PyTorch's multinomial RNG. The stages own separate Philox streams.
#[derive(Clone, Debug)]
pub struct GenerationOptions {
    pub max_frames: usize,
    pub repetition_penalty: f32,
    pub talker: CodeSelection,
    pub predictor: CodeSelection,
    pub seed: Option<u64>,
}
impl Default for GenerationOptions {
    fn default() -> Self {
        Self {
            max_frames: 125,
            repetition_penalty: Self::DEFAULT_REPETITION_PENALTY as f32,
            talker: CodeSelection::default(),
            predictor: CodeSelection::default(),
            seed: None,
        }
    }
}
impl GenerationOptions {
    /// Keep the published decimal value when reporting defaults; generation uses F32.
    pub const DEFAULT_REPETITION_PENALTY: f64 = 1.05;

    pub(crate) fn validate(&self, context: usize) -> Result<()> {
        GreedyOptions {
            max_frames: self.max_frames,
            repetition_penalty: self.repetition_penalty,
        }
        .validate(context)?;
        self.talker.validate()?;
        self.predictor.validate()
    }
}

/// Both the semantic code and fifteen residual codes use greedy selection.
/// The frame limit counts complete frames, each representing 1,920 samples.
#[derive(Clone, Debug)]
pub struct GreedyOptions {
    pub max_frames: usize,
    /// Applied once to each previously generated semantic ID. Must be positive
    /// and finite; 1 disables the penalty. Residual codebooks have no penalty.
    pub repetition_penalty: f32,
}
impl Default for GreedyOptions {
    fn default() -> Self {
        let generation = GenerationOptions::default();
        Self {
            max_frames: generation.max_frames,
            repetition_penalty: generation.repetition_penalty,
        }
    }
}
impl GreedyOptions {
    pub(crate) fn validate(&self, context: usize) -> Result<()> {
        ensure!(
            self.max_frames > 0 && self.max_frames <= context,
            "TTS max_frames must be positive and fit the talker context"
        );
        ensure!(
            self.repetition_penalty.is_finite() && self.repetition_penalty > 0.,
            "TTS repetition penalty must be positive and finite"
        );
        Ok(())
    }
}
impl From<GreedyOptions> for GenerationOptions {
    fn from(value: GreedyOptions) -> Self {
        Self {
            max_frames: value.max_frames,
            repetition_penalty: value.repetition_penalty,
            talker: CodeSelection::Greedy,
            predictor: CodeSelection::Greedy,
            seed: Some(0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// The next semantic prediction was EOS. EOS is not an audio code frame.
    Eos,
    /// The requested complete-frame limit was reached; no extra prediction ran.
    Length,
}

#[derive(Clone, Debug)]
pub struct GeneratedCodes {
    pub frames: Vec<CodeFrame>,
    pub finish_reason: FinishReason,
    pub seed: u64,
}
impl GeneratedCodes {
    /// Convert frame-major output to the decoder's `[1,16,frames]` code order.
    pub fn codec_codes(&self) -> Result<Codes> {
        let count = self.frames.len();
        let mut codes = Vec::new();
        codes.try_reserve_exact(count.checked_mul(16).context("TTS code extent overflow")?)?;
        for book in 0..16 {
            codes.extend(self.frames.iter().map(|frame| frame.codes()[book]));
        }
        Codes::new(1, 16, count, codes)
    }
}

impl Model {
    pub async fn generate_greedy(
        &self,
        tokens: &[U24],
        voice: super::Voice<'_>,
        language: &str,
        options: GreedyOptions,
    ) -> Result<GeneratedCodes> {
        self.generate_greedy_checked(tokens, voice, language, options, || Ok(()))
            .await
    }

    /// A fresh offline request. `check` may reject before conditioning, between
    /// semantic steps or between residual predictions. An error drains accepted
    /// device work before private caches are released and returns no partial PCM.
    /// Dropping the whole future retains the placement owner's completion-safe
    /// lease cleanup; an application must also drain its accepted loading I/O.
    pub async fn generate_greedy_checked(
        &self,
        tokens: &[U24],
        voice: super::Voice<'_>,
        language: &str,
        options: GreedyOptions,
        check: impl FnMut() -> Result<()>,
    ) -> Result<GeneratedCodes> {
        self.generate_checked(tokens, voice, language, options.into(), check)
            .await
    }

    pub async fn generate(
        &self,
        tokens: &[U24],
        voice: super::Voice<'_>,
        language: &str,
        options: GenerationOptions,
    ) -> Result<GeneratedCodes> {
        self.generate_checked(tokens, voice, language, options, || Ok(())).await
    }

    /// Bounded synthesis with cooperative cancellation between complete
    /// numerical operations. Each invocation starts fresh caches and RNG streams.
    pub async fn generate_checked(
        &self,
        tokens: &[U24],
        voice: super::Voice<'_>,
        language: &str,
        options: GenerationOptions,
        check: impl FnMut() -> Result<()>,
    ) -> Result<GeneratedCodes> {
        self.generate_frames_checked(tokens, voice, language, options, check, async |_, _| Ok(()))
            .await
    }

    /// Publish each newly completed frame through an awaited sink. The borrowed
    /// prefix contains only complete sixteen-codebook frames and remains valid
    /// for that callback. Awaiting the sink applies backpressure before another
    /// semantic prediction, without changing the request's cache or RNG streams.
    ///
    /// A sink error stops generation and drains accepted device work before the
    /// request-owned caches are released. Already published frames cannot be
    /// retracted; the application must report an unsuccessful stream separately.
    pub async fn generate_frames_checked(
        &self,
        tokens: &[U24],
        voice: super::Voice<'_>,
        language: &str,
        options: GenerationOptions,
        mut check: impl FnMut() -> Result<()>,
        mut emit: impl AsyncFnMut(&[CodeFrame], u64) -> Result<()>,
    ) -> Result<GeneratedCodes> {
        self.require_inference()?;
        options.validate(self.config.talker_config.stack.backbone.max_position_embeddings)?;
        check()?;
        let conditioning = self.condition(tokens, voice, language).await?;
        let prompt = conditioning.input.layout().dim(0);
        let capacity = prompt
            .checked_add(options.max_frames - 1)
            .context("TTS context extent overflow")?;
        let mut talker = self.session(capacity).await?;
        let mut predictor = Cache::new(
            &self.config.talker_config.code_predictor_config.backbone,
            16,
            &self.device,
        )
        .await?;
        let seed = options.seed.unwrap_or_else(|| RandomState::new().hash_one(0u64));
        let mut semantic_selector = Selector::new(options.talker, seed, 0);
        let mut residual_selector = Selector::new(options.predictor, seed, 1);
        // Keep both caches and conditioning alive until finish, including an
        // error after a provisional KV write. The guard drops before these owners
        // when an enclosing future is cancelled.
        let execution = self.placement.prepare_execution(&self.device).await?;
        let result = async {
            check()?;
            let mut output = self
                .talker_inner(&conditioning.input, Some(&mut talker.cache), &mut |_, _| {})
                .await?;
            talker.cache.publish(prompt)?;
            let mut frames = Vec::new();
            frames.try_reserve_exact(options.max_frames)?;
            loop {
                check()?;
                let row = output.logits.layout().dim(0) - 1;
                let semantic = {
                    let mut scores = logits(&output.logits.narrow(0, row, 1)?, 3072).await?;
                    semantic_scores(
                        &mut scores,
                        frames.iter().map(|frame: &CodeFrame| frame.codes()[0]),
                        self.config.talker_config.codec_eos_token_id,
                        frames.len(),
                        options.repetition_penalty,
                    )?;
                    semantic_selector.select(&mut scores)?
                };
                if semantic == self.config.talker_config.codec_eos_token_id {
                    return Ok(GeneratedCodes {
                        frames,
                        finish_reason: FinishReason::Eos,
                        seed,
                    });
                }
                let previous = output.hidden.narrow(0, output.hidden.layout().dim(0) - 1, 1)?;
                predictor.reset();
                let frame = self
                    .generate_frame(&previous, semantic, &mut predictor, &mut residual_selector, &mut check)
                    .await?;
                frames.push(frame);
                check()?;
                emit(&frames, seed).await?;
                if frames.len() == options.max_frames {
                    return Ok(GeneratedCodes {
                        frames,
                        finish_reason: FinishReason::Length,
                        seed,
                    });
                }
                check()?;
                let input = self.frame_inner(frames.last().unwrap(), &conditioning.pad).await?;
                output = self
                    .talker_inner(&input, Some(&mut talker.cache), &mut |_, _| {})
                    .await?;
                talker.cache.publish(1)?;
            }
        }
        .await;
        execution.finish().await?;
        result
    }

    async fn generate_frame(
        &self,
        previous: &Tensor,
        semantic: u32,
        cache: &mut Cache,
        selector: &mut Selector,
        check: &mut impl FnMut() -> Result<()>,
    ) -> Result<CodeFrame> {
        let mut codes = [0; 16];
        codes[0] = semantic;
        for index in 0..15 {
            check()?;
            let input = if index == 0 {
                shape::cat(&[previous, &self.lookup(&self.codec_embedding, &[semantic]).await?], 0).await?
            } else {
                self.lookup(&self.predictor_embeddings[index - 1], &codes[index..index + 1])
                    .await?
            };
            let input = self.project_predictor(&input).await?;
            let hidden = self
                .predictor
                .forward(
                    &input,
                    &self.config.talker_config.code_predictor_config.backbone,
                    Some(cache),
                    &mut |_, _| {},
                )
                .await?;
            let scores = self.predictor_heads[index]
                .forward_single(&hidden.narrow(0, hidden.layout().dim(0) - 1, 1)?)
                .await?;
            codes[index + 1] = selector.select(&mut logits(&scores, 2048).await?)?;
            cache.publish(input.layout().dim(0))?;
        }
        CodeFrame::new(codes)
    }
}

async fn logits(value: &Tensor, width: usize) -> Result<Vec<f32>> {
    ensure!(
        value.shape() == [1, width] && value.dtype() == DType::BF16,
        "TTS logit row contract changed"
    );
    let value = value
        .to_dtype(DType::F32)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .contiguous()
        .await?;
    let scores = value.as_slice::<f32>()?.to_vec();
    ensure!(
        scores.iter().all(|score| score.is_finite()),
        "TTS produced nonfinite logits"
    );
    Ok(scores)
}

#[cfg(test)]
fn semantic_code(scores: &[f32], frames: &[CodeFrame], eos: u32, penalty: f32) -> Result<u32> {
    let mut scores = scores.to_vec();
    semantic_scores(
        &mut scores,
        frames.iter().map(|frame| frame.codes()[0]),
        eos,
        frames.len(),
        penalty,
    )?;
    super::sampling::argmax(&scores)
}

#[cfg(test)]
mod tests {
    use super::super::sampling::argmax;
    use super::*;
    #[test]
    fn semantic_controls_penalty_and_eos_are_explicit() -> Result<()> {
        let mut scores = vec![-10.; 3072];
        scores[2150] = 100.;
        scores[2200] = 200.;
        scores[0] = 4.;
        scores[1] = 3.;
        let frame = CodeFrame::new([0; 16])?;
        assert_eq!(semantic_code(&scores, &[], 2150, 2.)?, 0);
        assert_eq!(semantic_code(&scores, std::slice::from_ref(&frame), 2150, 2.)?, 1);
        assert_eq!(semantic_code(&scores, &[frame.clone(), frame], 2150, 2.)?, 2150);
        assert_eq!(argmax(&[1., 1.])?, 0);
        assert!(argmax(&[f32::NAN]).is_err());
        assert!(argmax(&[f32::NEG_INFINITY]).is_err());
        assert!(
            GreedyOptions {
                max_frames: 0,
                ..Default::default()
            }
            .validate(256)
            .is_err()
        );
        assert!(
            GreedyOptions {
                repetition_penalty: f32::NAN,
                ..Default::default()
            }
            .validate(256)
            .is_err()
        );
        Ok(())
    }
}
