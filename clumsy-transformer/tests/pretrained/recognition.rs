//! Recognition preflight needs real tokenizer metadata and a captured archive,
//! but not a generated checkpoint or a numerical model.
use super::*;
use clumsy_transformer::transcription::{
    AdapterKind,
    Recognizer,
    TranscribeOptions,
};
use safetensors::{
    Dtype,
    tensor::TensorView,
};
use serde_json::json;
use tokenizers::{
    AddedToken,
    Tokenizer,
    models::bpe::BPE,
    pre_tokenizers::byte_level::ByteLevel,
};

fn checkpoint<const N: usize>(tokens: [&str; N], dtype: Dtype) -> Result<Directory> {
    let directory = Directory::new()?;
    let mut tokenizer = Tokenizer::new(BPE::default());
    tokenizer.with_decoder(Some(ByteLevel::default()));
    tokenizer.add_special_tokens(&tokens.map(|name| AddedToken::from(name, true)));
    fs::write(directory.0.join("tokenizer.json"), serde_json::to_vec(&tokenizer)?)?;
    fs::write(directory.0.join("tokenizer_config.json"), "{}")?;
    let sentinel = TensorView::new(dtype, vec![1], &[0; 4][..dtype.bitsize() / 8])?;
    fs::write(
        directory.0.join("model.safetensors"),
        safetensors::serialize([("sentinel", sentinel)], None)?,
    )?;
    Ok(directory)
}

pub(super) fn whisper() -> Result<Directory> {
    let directory = checkpoint(
        ["<|endoftext|>", "<|startoftranscript|>", "<|notimestamps|>"],
        Dtype::F32,
    )?;
    let config = json!({
        "model_type":"whisper", "vocab_size":3, "d_model":8, "num_mel_bins":80,
        "encoder_layers":1, "decoder_layers":1, "encoder_attention_heads":1, "decoder_attention_heads":1,
        "encoder_ffn_dim":16, "decoder_ffn_dim":16, "activation_function":"gelu",
        "max_source_positions":1500, "max_target_positions":448, "decoder_start_token_id":1,
        "eos_token_id":0, "pad_token_id":0, "bos_token_id":0
    });
    let processor = json!({
        "feature_extractor_type":"WhisperFeatureExtractor", "feature_size":80, "sampling_rate":16000,
        "hop_length":160, "n_fft":400, "chunk_length":30, "padding_side":"right", "padding_value":0
    });
    let generation = json!({
        "decoder_start_token_id":1, "eos_token_id":0, "pad_token_id":0, "no_timestamps_token_id":2,
        "is_multilingual":false, "suppress_tokens":[], "begin_suppress_tokens":[0]
    });
    fs::write(directory.0.join("config.json"), config.to_string())?;
    fs::write(directory.0.join("preprocessor_config.json"), processor.to_string())?;
    fs::write(directory.0.join("generation_config.json"), generation.to_string())?;
    Ok(directory)
}

#[clumsy_compute_macros::test]
async fn whisper_controls_and_decoder_room_are_checked_before_execution() -> Result<()> {
    let directory = whisper()?;
    let recognizer = Recognizer::resolve(directory.0.to_str().unwrap(), Default::default()).await?;
    let caps = recognizer.capabilities();
    assert_eq!(caps.adapter, AdapterKind::Decoder);
    assert_eq!(caps.languages, &[("en", "English")]);
    assert!(!caps.language_detection && !caps.prompt && !caps.cached_decoding);
    assert_eq!(caps.max_new_tokens, 446);
    let options = |language: Option<&str>, prompt: Option<&str>, max_new_tokens| TranscribeOptions {
        language: language.map(Into::into),
        prompt: prompt.map(Into::into),
        max_new_tokens,
        ..Default::default()
    };
    for language in [None, Some("en"), Some("ENGLISH")] {
        let request = recognizer.validate_request(160, options(language, None, 446))?;
        assert_eq!(request.prefix(), &[U24::new(1), U24::new(2)]);
    }
    for invalid in [
        options(Some("fr"), None, 2),
        options(None, Some("hotwords"), 2),
        options(None, None, 447),
    ] {
        assert!(recognizer.validate_request(160, invalid).is_err());
    }
    let error = recognizer
        .transcribe(&[0.], Device::Cpu, options(None, Some(""), 2))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("context prompt"), "{error:#}");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn asr_preflight_binds_the_rendered_prefix_to_the_audio_extent() -> Result<()> {
    let directory = checkpoint(
        [
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_pad|>",
            "<|audio_start|>",
            "<|audio_end|>",
            "<asr_text>",
            "hint",
        ],
        Dtype::BF16,
    )?;
    let config = json!({
        "model_type":"qwen3_asr", "audio_token_id":2, "pad_token_id":0, "eos_token_id":1,
        "audio_config":{"model_type":"qwen3_asr_encoder","num_mel_bins":128,"d_model":8,
            "encoder_layers":1,"encoder_attention_heads":1,"encoder_ffn_dim":16,
            "downsample_hidden_size":4,"output_dim":8,"n_window":50,"n_window_infer":100,
            "max_position_embeddings":16,"activation_function":"gelu"},
        "text_config":{"model_type":"qwen3","vocab_size":32,"hidden_size":8,"intermediate_size":16,
            "num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":4,
            "max_position_embeddings":32,"hidden_act":"silu"}
    });
    let processor = json!({"processor_class":"Qwen3ASRProcessor", "feature_extractor":{
        "feature_extractor_type":"Qwen3ASRFeatureExtractor", "feature_size":128, "sampling_rate":16000,
        "hop_length":160, "n_fft":400, "chunk_length":30, "min_length":8000, "n_window":50,
        "n_samples":480000, "nb_max_frames":3000, "return_attention_mask":true, "padding_side":"right", "padding_value":0
    }});
    fs::write(directory.0.join("config.json"), config.to_string())?;
    fs::write(directory.0.join("processor_config.json"), processor.to_string())?;
    fs::write(directory.0.join("generation_config.json"), "{}")?;
    fs::write(
        directory.0.join("chat_template.jinja"),
        "{{ messages[0].content }}<|audio_pad|>",
    )?;
    let recognizer = Recognizer::resolve(directory.0.to_str().unwrap(), Default::default()).await?;
    let caps = recognizer.capabilities();
    assert_eq!(caps.adapter, AdapterKind::Projector);
    assert!(caps.language_detection && caps.prompt && caps.cached_decoding);
    assert_eq!(caps.max_new_tokens, 512);
    let options = |max_new_tokens| TranscribeOptions {
        max_new_tokens,
        prompt: Some("hint".into()),
        language: Some("th".into()),
        ..Default::default()
    };
    // One prompt ID, seven audio rows and one forced-language marker. The
    // final predicted token never needs an additional KV position.
    let request = recognizer.validate_request(160, options(24))?;
    assert_eq!(
        request.prefix().iter().map(|id| id.get()).collect::<Vec<_>>(),
        [6, 2, 2, 2, 2, 2, 2, 2, 5]
    );
    assert!(recognizer.validate_request(160, options(25)).is_err());
    let error = request.transcribe(&[0.; 161], Device::Cpu).await.unwrap_err();
    assert!(error.to_string().contains("audio length"), "{error:#}");
    Ok(())
}
