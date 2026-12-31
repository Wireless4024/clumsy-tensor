//! Deterministic one-layer SmolLM3 with Q8_0 projections and BF16 activations.
//! This exercises real Auto loading/decoding; it is not a trained checkpoint.
#[path = "fixture_gguf.rs"]
mod fixture_gguf;
use clumsy_compute::{
    BF16,
    F16,
    encoding::QuantizedFormat,
};
use clumsy_nn::{
    Device,
    GgufArchive,
    Result,
    tuning::ModelProfile,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    TransformerConfig,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
};
use fixture_gguf::gguf;

pub const HIDDEN: usize = 128;
pub const VOCAB: usize = 256;
pub const LIMIT: usize = 1024;
pub const ANCHORS: [usize; 2] = [32, 512];

pub async fn model(device: Device, profile: Option<ModelProfile>) -> Result<AutoTransformerModel> {
    let embedding: Vec<_> = (0..VOCAB * HIDDEN)
        .map(|i| BF16::from_f32(((i / HIDDEN * 17 + i % HIDDEN * 7) % 31) as f32 / 32. - 0.46875))
        .collect();
    let mut entries = vec![(
        "model.embed_tokens.weight".to_owned(),
        vec![VOCAB, HIDDEN],
        30u32,
        embedding
            .iter()
            .flat_map(|value| value.to_bits().to_le_bytes())
            .collect::<Vec<_>>(),
    )];
    for name in [
        "model.norm.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.0.post_attention_layernorm.weight",
    ] {
        entries.push((
            name.to_owned(),
            vec![HIDDEN],
            30,
            BF16::from_f32(1.).to_bits().to_le_bytes().repeat(HIDDEN),
        ));
    }
    for (salt, (name, n, k)) in [
        ("self_attn.q_proj", HIDDEN, HIDDEN),
        ("self_attn.k_proj", 64, HIDDEN),
        ("self_attn.v_proj", 64, HIDDEN),
        ("self_attn.o_proj", HIDDEN, HIDDEN),
        ("mlp.gate_proj", 256, HIDDEN),
        ("mlp.up_proj", 256, HIDDEN),
        ("mlp.down_proj", HIDDEN, 256),
    ]
    .into_iter()
    .enumerate()
    {
        let format = QuantizedFormat::Q8_0;
        let mut bytes = Vec::with_capacity(n * k / format.block_values() * format.block_bytes());
        for block in 0..n * k / format.block_values() {
            bytes.extend(F16::from_f32(1. / k as f32).to_bits().to_le_bytes());
            bytes.extend(
                (0..format.block_values()).map(|offset| (((block * 13 + offset * 3 + salt * 5) % 9) as i8 - 4) as u8),
            );
        }
        entries.push((format!("model.layers.0.{name}.weight"), vec![n, k], 8, bytes));
    }
    // Use the existing inference weight-source policy: logical BF16 with
    // physical-scale GGML products where supported. Native BF16 reconstruction
    // alone intentionally uses decoded products and cannot exercise this tuner.
    // These are canonical model-order weights, not the converter's permuted GGUF rows.
    let bytes = gguf(None, &entries);
    let source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
    let config = TransformerConfig::from_json(serde_json::json!({
        "model_type": "smollm3", "hidden_size": HIDDEN, "intermediate_size": 256,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": VOCAB, "max_position_embeddings": LIMIT,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu",
        "tie_word_embeddings": true, "eos_token_id": VOCAB - 1,
        "layer_types": ["full_attention"], "no_rope_layers": [1]
    }))?;
    Ok(AutoTransformerModel::from_archive(
        config,
        source,
        device,
        ModelLoadOptions {
            tuning_profile: profile,
            lanes: Some(DecoderConfig {
                lane_count: 2,
                max_seq_len: LIMIT as u32,
                block_size: 16,
                ..Default::default()
            }),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await?
    .without_native_replay())
}

pub fn prompt(tokens: usize, offset: usize) -> Vec<clumsy_nn::U24> {
    (0..tokens)
        .map(|i| clumsy_nn::U24::new((1 + (i * 7 + offset) % (VOCAB - 2)) as u32))
        .collect()
}
