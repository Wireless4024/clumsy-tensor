//! One full-attention Qwen3.5 layer with Q8_0 projections and an untied packed
//! head. This deterministic fixture has no per-model tuning declarations.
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
    U24,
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

pub const HIDDEN: usize = 128;
pub const VOCAB: usize = 384;
pub const LIMIT: usize = 128;

pub fn archive() -> Result<(TransformerConfig, Vec<u8>)> {
    let embedding = (0..VOCAB * HIDDEN)
        .flat_map(|i| {
            BF16::from_f32(((i / HIDDEN * 17 + i % HIDDEN * 7) % 31) as f32 / 32. - 0.46875)
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    let mut entries = vec![("token_embd.weight".to_owned(), vec![VOCAB, HIDDEN], 30, embedding)];
    for (name, width) in [
        ("output_norm.weight", HIDDEN),
        ("blk.0.attn_norm.weight", HIDDEN),
        ("blk.0.post_attention_norm.weight", HIDDEN),
        ("blk.0.attn_q_norm.weight", 32),
        ("blk.0.attn_k_norm.weight", 32),
    ] {
        entries.push((name.to_owned(), vec![width], 0, 1f32.to_le_bytes().repeat(width)));
    }
    for (salt, (name, n, k)) in [
        ("blk.0.attn_q.weight", 256, HIDDEN),
        ("blk.0.attn_k.weight", 64, HIDDEN),
        ("blk.0.attn_v.weight", 64, HIDDEN),
        ("blk.0.attn_output.weight", HIDDEN, HIDDEN),
        ("blk.0.ffn_gate.weight", 256, HIDDEN),
        ("blk.0.ffn_up.weight", 256, HIDDEN),
        ("blk.0.ffn_down.weight", HIDDEN, 256),
        ("output.weight", VOCAB, HIDDEN),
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
        entries.push((name.to_owned(), vec![n, k], 8, bytes));
    }
    let bytes = fixture_gguf::gguf(Some("qwen35"), &entries);
    let config = TransformerConfig::from_json(serde_json::json!({
        "model_type": "qwen3_5_text", "hidden_size": HIDDEN, "intermediate_size": 256,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32,
        "vocab_size": VOCAB, "max_position_embeddings": LIMIT, "eos_token_id": VOCAB - 1,
        "rms_norm_eps": 1e-6, "hidden_act": "silu", "tie_word_embeddings": false,
        "layer_types": ["full_attention"], "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 32, "linear_value_head_dim": 32,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 1.0}
    }))?;
    Ok((config, bytes))
}

pub async fn model(device: Device, profile: Option<ModelProfile>) -> Result<AutoTransformerModel> {
    let (config, bytes) = archive()?;
    let source = GgufArchive::from_bytes(&bytes)?.into_inference_weight_source()?;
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

pub fn prompt(tokens: usize, offset: usize) -> Vec<U24> {
    (0..tokens)
        .map(|i| U24::new((1 + (i * 7 + offset) % (VOCAB - 2)) as u32))
        .collect()
}
