//! Small initialized SmolLM3 for preparation examples and lifecycle checks.
//! The values exercise execution; they are not a trained language checkpoint.
use clumsy_nn::tuning::ModelProfile;
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    VarBuilder,
    VarStore,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ModelLoadOptions,
    TransformerConfig,
    decoder::{
        DecoderConfig,
        KvFormat,
    },
    smollm::smollm3,
};

pub async fn model(device: Device, lanes: u32, tuning_profile: Option<ModelProfile>) -> Result<AutoTransformerModel> {
    let value = serde_json::json!({
        "model_type": "smollm3", "hidden_size": 16, "intermediate_size": 24,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
        "vocab_size": 32, "max_position_embeddings": 32,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "hidden_act": "silu",
        "tie_word_embeddings": true, "eos_token_id": 31,
        "layer_types": ["full_attention"], "no_rope_layers": [1]
    });
    let store = VarStore::new();
    let initialized = smollm3::Model::from_variables(
        smollm3::Config::from_json(value.clone())?,
        VarBuilder::from_store(store.clone(), DType::BF16, Device::Cpu),
    )
    .await?;
    drop(initialized);
    let bytes = store.to_safetensors().await?;
    AutoTransformerModel::from_archive(
        TransformerConfig::from_json(value)?,
        SourceArchive::from_bytes(&bytes)?,
        device,
        ModelLoadOptions {
            tuning_profile,
            lanes: Some(DecoderConfig {
                lane_count: lanes,
                max_seq_len: 16,
                block_size: 8,
                ..Default::default()
            }),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await
}
