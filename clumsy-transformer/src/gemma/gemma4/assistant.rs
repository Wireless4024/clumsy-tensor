//! Gemma's attached prediction head reads the target's committed KV; it never appends its own.
// Copyright 2026 the HuggingFace Team. All rights reserved.
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).
// Changes: resident Rust archive binding, paged cross-attention and host greedy proposal selection.
use super::{
    Bf16RmsNorm,
    Cache,
    Config as Target,
    Layer,
    Model,
    scale_embedding,
    text_rotary,
    weights,
};
use crate::{
    DraftOptions,
    Drafter,
    ModelLoadOptions,
    decoder::{
        DecoderStep,
        KvFormat,
        Proposals,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    KvSequence,
    Linear,
    Module,
    Result,
    SourceArchive,
    Tensor,
    U24,
    VarBuilder,
    Weight,
    linear_b,
};
use clumsy_tensor::operation::shape;
use serde::Deserialize;
use std::cell::OnceCell;

const KEY: &str = "gemma4_assistant.config";
#[derive(Deserialize)]
pub(super) struct Config {
    architectures: Box<[Box<str>]>,
    model_type: Box<str>,
    backbone_hidden_size: usize,
    num_centroids: usize,
    centroid_intermediate_top_k: usize,
    use_ordered_embeddings: bool,
    #[serde(deserialize_with = "assistant_text")]
    text_config: Target,
}
fn assistant_text<'de, D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Target, D::Error> {
    Target::from_json(serde_json::Value::deserialize(de)?).map_err(serde::de::Error::custom)
}
impl Config {
    fn validate(&self, target: &Target) -> Result<()> {
        let c = &self.text_config;
        ensure!(
            self.architectures.iter().any(|a| &**a == "Gemma4AssistantForCausalLM")
                && &*self.model_type == "gemma4_assistant",
            "expected Gemma4AssistantForCausalLM"
        );
        ensure!(
            self.backbone_hidden_size == target.embedding.hidden_size
                && c.embedding.vocab_size == target.embedding.vocab_size
                && c.attention.sliding_window == target.attention.sliding_window
                && c.decoder.max_position_embeddings >= target.decoder.max_position_embeddings,
            "Gemma assistant target geometry mismatch"
        );
        ensure!(
            c.decoder.model_type.as_ref() == "gemma4_text"
                && c.attention.num_hidden_layers > 0
                && c.attention.num_hidden_layers == c.attention.layer_types.len()
                && c.attention.num_kv_shared_layers == c.attention.num_hidden_layers
                && c.ple.hidden_size_per_layer_input == 0
                && c.ple.vocab_size_per_layer_input == 0
                && !c.mlp.use_double_wide_mlp
                && c.embedding.hidden_size > 0
                && c.mlp.intermediate_size > 0
                && !c.decoder.enable_moe_block
                && !c.decoder.attention_bias
                && c.decoder.use_bidirectional_attention.is_none()
                && c.norm.rms_norm_eps.is_finite()
                && c.norm.rms_norm_eps > 0.
                && c.decoder.tie_word_embeddings,
            "unsupported Gemma assistant text configuration"
        );
        ensure!(
            self.use_ordered_embeddings
                && (1..=self.num_centroids).contains(&self.centroid_intermediate_top_k)
                && c.embedding.vocab_size.is_multiple_of(self.num_centroids),
            "invalid Gemma assistant centroid geometry"
        );
        for (i, kind) in c.attention.layer_types.iter().enumerate() {
            let producer = target
                .attention
                .producers()?
                .iter()
                .rposition(|k| k == kind)
                .context("target has no assistant KV producer")?;
            let width = c.attention.head_size(i);
            ensure!(
                width == target.attention.head_size(producer)
                    && c.attention.kv_heads(i) == target.attention.kv_heads(producer)
                    && c.attention.num_attention_heads > 0
                    && c.attention.num_attention_heads.is_multiple_of(c.attention.kv_heads(i)),
                "incompatible assistant KV geometry for {kind}"
            );
            let rotary = |config: &Target| super::frequencies(config.rope.get(kind).context("missing RoPE")?, width);
            ensure!(
                rotary(c)? == rotary(target)?,
                "incompatible assistant rotations for {kind}"
            );
        }
        Ok(())
    }
    pub(super) fn attached(
        source: &mut SourceArchive<'_>,
        target: &Target,
        options: &ModelLoadOptions,
        format: KvFormat,
    ) -> Result<Option<Self>> {
        if options.mode != clumsy_nn::LoadMode::Inference || options.drafting.drafter == Drafter::None {
            source.detach_metadata(KEY);
            return Ok(None);
        }
        ensure!(
            options.drafting.drafter != Drafter::Dspark,
            "Gemma requires a Gemma assistant, not DSpark"
        );
        if source.metadata().document(KEY).is_none() {
            ensure!(
                options.drafting.drafter != Drafter::Mtp,
                "Gemma MTP requires an attached Gemma assistant"
            );
            return Ok(None);
        }
        require_assistant_target(source)?;
        ensure!(
            !matches!(format, KvFormat::Fp8),
            "Gemma assistant requires independent KV row scales"
        );
        let config: Self = source.deserialize_metadata(KEY)?;
        config.validate(target)?;
        Ok(Some(config))
    }
}
fn require_assistant_target(source: &SourceArchive<'_>) -> Result<()> {
    ensure!(
        !source.uses_gguf_layout()?,
        "Gemma assistant requires a safetensors target without GGUF layout"
    );
    Ok(())
}
pub(super) fn adopt(
    target: &Target,
    source: &mut SourceArchive<'_>,
    donor: SourceArchive<'static>,
    json: serde_json::Value,
) -> Result<()> {
    require_assistant_target(source)?;
    let config: Config = serde_json::from_value(json.clone()).context("parse Gemma assistant configuration")?;
    config.validate(target)?;
    ensure!(
        source.adopt(donor, |name| Some(format!("assistant.{name}").into()))? > 0,
        "empty Gemma assistant"
    );
    source.attach_metadata(KEY, json)?;
    Ok(())
}

pub(super) struct Head {
    config: Config,
    pre: Linear,
    post: Linear,
    norm: Bf16RmsNorm,
    layers: Box<[Layer]>,
    centroids: Linear,
    ordering: Weight,
    token_ids: OnceCell<Box<[u32]>>,
    table: Weight,
    pub capacity: usize,
}
impl Head {
    pub(super) async fn load(root: &VarBuilder, config: Config, options: DraftOptions) -> Result<Self> {
        root.pp("assistant")
            .with_group("gemma_assistant", async |v| {
                let c = &config.text_config;
                let h = c.embedding.hidden_size;
                let import = weights::Import::default();
                let mut layers = Vec::with_capacity(c.attention.num_hidden_layers);
                for i in 0..c.attention.num_hidden_layers {
                    layers.push(Layer::build(v.pp(format!("model.layers.{i}")), c, i, &import).await?);
                }
                Ok(Self {
                    pre: linear_b(config.backbone_hidden_size * 2, h, false, v.pp("pre_projection")).await?,
                    post: linear_b(h, config.backbone_hidden_size, false, v.pp("post_projection")).await?,
                    norm: Bf16RmsNorm::load_final(c.norm, v.pp("model.norm")).await?,
                    layers: layers.into_boxed_slice(),
                    centroids: linear_b(h, config.num_centroids, false, v.pp("masked_embedding.centroids")).await?,
                    ordering: v
                        .pp("masked_embedding")
                        .with_dtype(DType::I64)
                        .get_weight(
                            &[c.embedding.vocab_size],
                            "token_ordering",
                            clumsy_nn::WeightOptions::Constant,
                        )
                        .await?,
                    table: v
                        .pp("model.embed_tokens")
                        .get_weight(&[c.embedding.vocab_size, h], "weight", Default::default())
                        .await?,
                    token_ids: OnceCell::new(),
                    capacity: options.max_tokens.unwrap_or(DraftOptions::MTP_TOKENS),
                    config,
                })
            })
            .await
    }
    async fn ordering(&self) -> Result<&[u32]> {
        if let Some(ids) = self.token_ids.get() {
            return Ok(ids);
        }
        let weight = self.ordering.acquire().await?;
        let host = weight.to_device(&Device::Cpu).await?;
        weight.finish().await?;
        let order = host.as_slice::<i64>()?;
        let mut ids = Vec::with_capacity(order.len());
        let mut seen = vec![false; order.len()];
        for &id in order.iter() {
            let id = u32::try_from(id)?;
            ensure!(
                (id as usize) < seen.len() && !std::mem::replace(&mut seen[id as usize], true),
                "invalid Gemma assistant token ordering"
            );
            ids.push(id);
        }
        Ok(self.token_ids.get_or_init(|| ids.into_boxed_slice()))
    }
    async fn winner(&self, hidden: &Tensor) -> Result<U24> {
        let centroid = self
            .centroids
            .forward_single(hidden)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?;
        let scores = centroid.as_slice::<f32>()?;
        let mut groups: Vec<_> = (0..scores.len()).collect();
        groups.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        let order = self.ordering().await?;
        let width = order.len() / groups.len();
        let mut ids = groups[..self.config.centroid_intermediate_top_k]
            .iter()
            .flat_map(|&i| &order[i * width..(i + 1) * width])
            .copied()
            .collect::<Vec<_>>();
        // HF takes argmax in canonical vocabulary order, including on equal scores.
        ids.sort_unstable();
        let ix = Tensor::from_slice_on(&ids, &[ids.len()], &hidden.device().to_owned()).await?;
        let table = self.table.acquire().await?;
        let rows = table.index_select(&ix, 0).await?;
        table.finish().await?;
        let scores = hidden.matmul(&rows.transpose(-2, -1)?, None).await?;
        let best = scores.argmax(1).await?.to_device(&Device::Cpu).await?;
        Ok(U24::new(ids[best.as_slice::<u32>()?[0] as usize]))
    }
    pub(super) async fn propose(
        &self,
        model: &Model,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        count: usize,
    ) -> Result<Option<Proposals>> {
        let [lane] = step.lanes else { return Ok(None) };
        let [mut token] = *lane.tokens else { return Ok(None) };
        if lane.position == 0 || lane.prepared.is_some() || !cache.state.supports_drafted_prefix() {
            return Ok(None);
        }
        let id = cache.feedback.context("missing Gemma assistant feedback slot")?;
        let Some(previous) = cache.state.recurrent(id, lane.lane as usize)? else {
            return Ok(None);
        };
        let mut hidden = previous[0].clone();
        // The target has not evaluated the anchor. All proposal queries rotate at
        // its position but can see only the KV ending one position before it.
        let batches = cache
            .state
            .prepare_histories(
                &[KvSequence {
                    position: lane.position - 1,
                    count: 1,
                    blocks: lane.blocks,
                }],
                lane.position,
            )
            .await?;
        let c = &self.config.text_config;
        let mut out = Vec::with_capacity(count.min(self.capacity));
        for _ in 0..count.min(self.capacity) {
            let ids = Tensor::from_slice_on(&[token], &[1], &model.device).await?;
            let embedding = model
                .embedding
                .lookup_ids(&[token], &ids, model.config.decoder.pad_token_id)
                .await?;
            let embedding = scale_embedding(&embedding, model.config.embedding.hidden_size).await?;
            hidden = self
                .pre
                .forward_single(&shape::cat(&[&embedding, &hidden], 1).await?)
                .await?;
            for (i, layer) in self.layers.iter().enumerate() {
                let kind = &c.attention.layer_types[i];
                let producer = model.config.attention.layer_types[..model.config.attention.shared_start()]
                    .iter()
                    .rposition(|k| k == kind)
                    .context("missing assistant producer")?;
                let id = cache.producers[producer];
                // Admission established that these rotations match the KV producer's.
                let table = &model.rotary_tables[model.rotary_slots[producer]].1;
                let rotary = text_rotary(table, &[lane.position], None, &model.device).await?;
                (hidden, _) = layer
                    .forward(
                        &hidden,
                        None,
                        Some((&mut cache.state.pools[id.pool], id.layer, &batches[id.pool])),
                        None,
                        &rotary,
                        c,
                        i,
                        &mut |_, _| {},
                    )
                    .await?;
            }
            hidden = self.norm.forward_single(&hidden).await?;
            token = self.winner(&hidden).await?;
            out.push(token);
            hidden = self.post.forward_single(&hidden).await?;
        }
        Ok(Some(Proposals::Host(out)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn attachment_compares_effective_rotations() -> Result<()> {
        let target: Target = serde_json::from_str(include_str!("../../../tests/fixtures/gemma4/config.json"))?;
        let mut text_config = target.clone();
        text_config.attention.num_kv_shared_layers = target.attention.num_hidden_layers;
        text_config.ple.hidden_size_per_layer_input = 0;
        text_config.ple.vocab_size_per_layer_input = 0;
        text_config.mlp.use_double_wide_mlp = false;
        let mut head = Config {
            architectures: Box::new(["Gemma4AssistantForCausalLM".into()]),
            model_type: "gemma4_assistant".into(),
            backbone_hidden_size: target.embedding.hidden_size,
            num_centroids: 2,
            centroid_intermediate_top_k: 1,
            use_ordered_embeddings: true,
            text_config,
        };
        head.text_config
            .rope
            .get_mut("sliding_attention")
            .unwrap()
            .scaling
            .factor = Some(1.);
        head.validate(&target)?;
        head.text_config.mlp.use_double_wide_mlp = true;
        assert!(
            head.validate(&target).is_err(),
            "assistant must not double the MLP width"
        );
        head.text_config.mlp.use_double_wide_mlp = false;
        head.text_config.ple.vocab_size_per_layer_input = 1;
        assert!(head.validate(&target).is_err(), "assistant has no PLE vocabulary");
        head.text_config.ple.vocab_size_per_layer_input = 0;
        head.text_config.rope.get_mut("sliding_attention").unwrap().rope_theta *= 2.;
        assert!(head.validate(&target).is_err());
        Ok(())
    }
}
