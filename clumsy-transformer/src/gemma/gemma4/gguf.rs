//! Import dense causal Gemma 4 text geometry, including the PLE tables and shared-KV suffix.
use super::{
    Config,
    Rope,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    GgufArchive,
    MetadataSizes,
};

pub(super) fn tokenizer(archive: &GgufArchive<'_>, vocab_size: usize) -> Result<tokenizers::Tokenizer> {
    use anyhow::{
        Error,
        bail,
    };
    use tokenizers::{
        AddedToken,
        SplitDelimiterBehavior,
        decoders::{
            byte_fallback::ByteFallback,
            fuse::Fuse,
            sequence::Sequence,
        },
        models::bpe::BPE,
        normalizers::replace::Replace,
        pre_tokenizers::split::Split,
        processors::template::{
            SpecialToken,
            TemplateProcessing,
        },
    };

    let bpe = crate::chat::gguf::Bpe::read(archive, "gemma4", None)?;
    let unknown = bpe
        .unknown
        .context("missing GGUF tokenizer.ggml.unknown_token_id for gemma4")?;
    let builder = BPE::builder()
        .unk_token(unknown.into())
        .fuse_unk(true)
        .byte_fallback(true);
    let mut bytes = 0;
    let mut has_space = false;
    let mut tokenizer = bpe.build(builder, |token, kind| match kind {
        // The chat stop is <turn|>. The original <eos> remains special even though
        // the conversion marks it NORMAL. Tool and channel markers are special too.
        1 if token != "<eos>" => {
            has_space |= token == "▁";
            Ok(None)
        }
        1 | 3 | 4 => Ok(Some(AddedToken::from(token, true))),
        6 => {
            let hex = |c: &u8| c.is_ascii_hexdigit() && !c.is_ascii_lowercase();
            ensure!(
                matches!(token.as_bytes(), [b'<', b'0', b'x', a, b, b'>'] if hex(a) && hex(b)),
                "invalid gemma4 byte token {token:?}"
            );
            bytes += 1;
            Ok(None)
        }
        _ => bail!("unsupported gemma4 token type {kind}"),
    })?;
    ensure!(
        bytes == 256,
        "incomplete GGUF gemma4 byte fallback table: {bytes} entries"
    );
    // The decoder replaces the space marker before it reassembles fallback bytes.
    ensure!(
        has_space,
        "missing normal gemma4 space token '▁' in tokenizer.ggml.tokens"
    );
    tokenizer.with_normalizer(Some(Replace::new(" ", "▁").map_err(Error::msg)?));
    tokenizer.with_pre_tokenizer(Some(
        Split::new(" ", SplitDelimiterBehavior::MergedWithPrevious, false).map_err(Error::msg)?,
    ));
    tokenizer.with_decoder(Some(Sequence::new(vec![
        Replace::new("▁", " ").map_err(Error::msg)?.into(),
        ByteFallback::default().into(),
        Fuse::new().into(),
    ])));
    if bpe.add_bos {
        let (bos, id) = bpe
            .bos
            .context("GGUF add_bos_token requires tokenizer.ggml.bos_token_id")?;
        ensure!(
            (id as usize) < vocab_size,
            "GGUF automatic BOS ID {id} is outside the model vocabulary ({vocab_size} rows)"
        );
        // The vocabulary spelling can itself be template syntax, such as `$A`.
        let bos = SpecialToken::new("BOS".into(), vec![id], vec![bos.into()]).map_err(Error::msg)?;
        let processor = TemplateProcessing::builder()
            .try_single("BOS $A")
            .map_err(Error::msg)?
            .try_pair("BOS $A $B:1")
            .map_err(Error::msg)?
            .special_tokens(vec![bos])
            .build()
            .map_err(Error::msg)?;
        tokenizer.with_post_processor(Some(processor));
    }
    Ok(tokenizer)
}

pub(super) fn config(a: &GgufArchive<'_>) -> Result<Config> {
    use crate::model::gguf::{
        Eos,
        TextGeometry,
    };
    #[derive(serde::Deserialize)]
    struct TokenIds {
        #[serde(rename = "tokenizer.ggml.bos_token_id")]
        bos_token_id: Option<u32>,
        #[serde(rename = "tokenizer.ggml.padding_token_id")]
        pad_token_id: Option<u32>,
    }
    #[derive(serde::Deserialize)]
    struct Gemma {
        feed_forward_length: MetadataSizes,
        #[serde(rename = "attention.shared_kv_layers")]
        shared: u32,
        #[serde(rename = "attention.sliding_window_pattern")]
        sliding: Box<[bool]>,
        embedding_length_per_layer_input: u32,
        #[serde(rename = "attention.key_length_swa")]
        key_swa: u32,
        #[serde(rename = "attention.value_length_swa")]
        value_swa: u32,
        #[serde(rename = "rope.dimension_count_swa")]
        rotary_swa: u32,
        #[serde(rename = "rope.freq_base_swa")]
        theta_swa: f32,
        #[serde(rename = "rope.scaling.type")]
        scaling_type: Option<Box<str>>,
        #[serde(rename = "attention.sliding_window")]
        window: u32,
        final_logit_softcapping: Option<f32>,
    }
    let common: TextGeometry = a.deserialize_metadata("gemma4")?;
    let fields: Gemma = a.deserialize_metadata("gemma4")?;
    // JSON has no non-finite numbers; a present cap must not turn into null.
    ensure!(
        fields.final_logit_softcapping.is_none_or(f32::is_finite),
        "invalid final logit softcap"
    );
    ensure!(
        fields.scaling_type.as_deref().is_none_or(|kind| kind == "none")
            && !a
                .metadata()
                .keys()
                .any(|key| key.starts_with("gemma4.rope.scaling.") && key.as_ref() != "gemma4.rope.scaling.type"),
        "Gemma GGUF supports global frequency factors, not explicit rotary scaling"
    );
    let tokenizer: TokenIds = a.deserialize_metadata("")?;
    let layers = common.num_hidden_layers as usize;
    let shared = fields.shared as usize;
    ensure!(
        layers > shared && layers <= a.tensors().len(),
        "invalid Gemma shared-KV geometry"
    );
    let sliding = fields.sliding;
    ensure!(sliding.len() == layers, "Gemma layer pattern length mismatch");
    let widths = fields
        .feed_forward_length
        .or_repeat(layers)
        .context("gemma4.feed_forward_length")?;
    let base = widths[0];
    let (prefix, suffix) = widths.split_at(layers - shared);
    let wide = suffix.first().copied().unwrap_or(base);
    let double = wide != base;
    ensure!(
        prefix.iter().all(|&n| n == base)
            && suffix.iter().all(|&n| n == wide)
            && (!double || base.checked_mul(2) == Some(wide)),
        "unsupported Gemma MLP width pattern"
    );
    let scope = super::decoder_scope(a.tensors());
    let table = &a
        .weight_tensor(&format!("{scope}.embed_tokens.weight"))?
        .context("missing GGUF token embedding")?
        .shape;
    let ple = &a
        .weight_tensor(&format!("{scope}.embed_tokens_per_layer.weight"))?
        .context("missing Gemma per-layer token embedding")?
        .shape;
    let h = common.hidden_size as usize;
    let p = fields.embedding_length_per_layer_input as usize;
    ensure!(
        table.len() == 2 && table[1] == h && ple.len() == 2 && Some(ple[1]) == p.checked_mul(layers),
        "invalid Gemma embedding tables"
    );
    let global = common.key_length as usize;
    let local = fields.key_swa as usize;
    ensure!(
        common.value_length == common.key_length
            && common.rotary == common.key_length
            && fields.value_swa == fields.key_swa
            && fields.rotary_swa == fields.key_swa,
        "unsupported Gemma key/value or rotary dimensions"
    );
    ensure!(
        !a.metadata().contains_key("gemma4.expert_count"),
        "Gemma MoE GGUF is not supported"
    );
    let rope = |theta| Rope {
        rope_type: crate::rotary::RopeType::Default,
        rope_theta: theta,
        partial_rotary_factor: None,
        mrope_section: None,
        scaling: Default::default(),
    };
    let prefix = &sliding[..layers - shared];
    let mut separate_value = None;
    for (i, _) in prefix.iter().enumerate().filter(|(_, s)| !**s) {
        let present = a
            .weight_tensor(&format!("{scope}.layers.{i}.self_attn.v_proj.weight"))?
            .is_some();
        ensure!(
            *separate_value.get_or_insert(present) == present,
            "inconsistent Gemma full-attention V projections"
        );
    }
    Ok(serde_json::from_value(serde_json::json!({
        "model_type": super::ARCHITECTURE.model_type,
        "vocab_size": table[0],
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": a.deserialize_metadata::<Eos<Option<u32>>>("")?.eos_token_id,
        "pad_token_id": tokenizer.pad_token_id,
        "vocab_size_per_layer_input": ple[0],
        "hidden_size": h,
        "hidden_size_per_layer_input": p,
        "intermediate_size": base,
        "num_hidden_layers": layers,
        "num_attention_heads": common.num_attention_heads as usize,
        "num_key_value_heads": common.num_key_value_heads as usize,
        "head_dim": local,
        "global_head_dim": global,
        "num_kv_shared_layers": shared,
        "sliding_window": fields.window as usize,
        "max_position_embeddings": common.max_position_embeddings as usize,
        "rms_norm_eps": common.rms_norm_eps,
        "hidden_activation": clumsy_nn::Activation::GeluTanh,
        "tie_word_embeddings": a.weight_tensor("lm_head.weight")?.is_none(),
        "use_double_wide_mlp": double,
        "attention_k_eq_v": !separate_value.unwrap_or(true),
        "final_logit_softcapping": fields.final_logit_softcapping,
        "enable_moe_block": false,
        "attention_bias": false,
        "layer_types": sliding.iter().map(|&s| if s { "sliding_attention" } else { "full_attention" }).collect::<Vec<_>>(),
        "rope_parameters": {"sliding_attention": rope(fields.theta_swa), "full_attention": rope(common.rope_theta)},
    }))?)
}
