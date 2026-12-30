#![cfg(feature = "ggml")]

use anyhow::{
    Context,
    Result,
};
use clumsy_nn::{
    GgufArchive,
    MetadataValue,
};
use clumsy_tensor::autograd::{
    BackwardMode,
    backward,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::ArchiveConfig;
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::qwen::qwen3_5::{
    Config,
    LayerKind,
};
use clumsy_transformer::rotary::{
    RopeScaling,
    RopeType,
};
use std::num::NonZeroUsize;
use std::{
    env,
    fs,
};

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_GGUF and CLUMSY_QWEN_HF_CONFIG to a matched checkpoint pair"]
async fn external_gguf_text_config_matches_hf_geometry() -> Result<()> {
    let archive = GgufArchive::open(env::var("CLUMSY_QWEN_GGUF")?).await?;
    let actual = Config::from_gguf_archive(&archive)?;
    let json = serde_json::from_slice(&fs::read(env::var("CLUMSY_QWEN_HF_CONFIG")?)?)?;
    let mut reference = Config::from_json(json)?;
    let Some(MetadataValue::U32(eos)) = archive.metadata().get("tokenizer.ggml.eos_token_id") else {
        anyhow::bail!("GGUF tokenizer EOS missing")
    };
    println!(
        "GGUF text config: layers={} hidden={} GGUF EOS={} HF text-config EOS={}",
        actual.decoder.num_hidden_layers,
        actual.embedding.hidden_size,
        actual.decoder.eos_token_id,
        reference.decoder.eos_token_id
    );
    // The header carries tokenizer EOS, not a copy of HF text_config.eos_token_id.
    reference.decoder.eos_token_id = *eos;
    assert_eq!(serde_json::to_value(actual)?, serde_json::to_value(reference)?);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Qwen YaRN and Gemma LoRA GGUF fixtures (MANUAL_TESTS.md)"]
async fn tiny_text_headers_match_geometry_and_preserve_eos_policy() -> Result<()> {
    use clumsy_transformer::{
        TransformerConfig,
        gemma::gemma4,
    };
    let parse = |bytes: &[u8]| TransformerConfig::from_gguf_archive(&GgufArchive::from_bytes(bytes)?);
    let eos = b"tokenizer.ggml.eos_token_id";
    for (fixture, source) in [
        ("CLUMSY_QWEN_YARN_GGUF", "qwen3_5_yarn"),
        ("CLUMSY_GEMMA_LORA_GGUF", "gemma4"),
    ] {
        let path = env::var(fixture)?;
        let mut bytes = fs::read(&path)?;
        let original = parse(&bytes)?;
        let json = serde_json::from_slice(&fs::read(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("tests/fixtures/generated/{source}/config.json")),
        )?)?;
        let required = source == "qwen3_5_yarn";
        if required {
            let (typed, weights) = clumsy_transformer::open_archive::<Config>(&path).await?;
            assert_eq!(Some(&typed), original.downcast_ref::<Config>());
            assert!(weights.is_gguf() && weights.stats().payload_bytes == 0);
            let wrong = clumsy_transformer::open_archive::<gemma4::Config>(&path)
                .await
                .err()
                .unwrap();
            assert!(
                wrong
                    .to_string()
                    .contains("expected GGUF architecture gemma4, found qwen35"),
                "{wrong:#}"
            );
            let wrong = clumsy_transformer::open_archive::<clumsy_transformer::smollm::smollm3::Config>(&path)
                .await
                .err()
                .unwrap();
            assert!(
                wrong
                    .to_string()
                    .contains("expected GGUF architecture smollm3, found qwen35"),
                "{wrong:#}"
            );
            let mut hf = Config::from_json(json)?;
            // A GGUF text decoder has no image MRoPE sections.
            hf.rope.mrope_section = None;
            assert_eq!(original.downcast_ref::<Config>(), Some(&hf));
        } else {
            let (typed, weights) = clumsy_transformer::open_archive::<gemma4::Config>(&path).await?;
            assert_eq!(Some(&typed), original.downcast_ref::<gemma4::Config>());
            assert!(weights.is_gguf() && weights.stats().payload_bytes == 0);
            let mut hf = gemma4::Config::from_json(json)?;
            // The token-ID writer emits only EOS. Full-attention width is global,
            // and proportional frequencies are stored as a tensor, not HF attributes.
            hf.decoder.bos_token_id = None;
            hf.decoder.pad_token_id = None;
            hf.attention.global_head_dim = hf.attention.per_layer_config.take().unwrap()[&1].head_dim.unwrap();
            let full = hf.rope.get_mut("full_attention").unwrap();
            full.rope_type = RopeType::Default;
            full.partial_rotary_factor = None;
            assert_eq!(original.downcast_ref::<gemma4::Config>(), Some(&hf));
            let mut invalid = bytes.clone();
            let cap = b"gemma4.final_logit_softcapping";
            let tag = invalid[..GgufArchive::from_bytes(&bytes)?.header_bytes()]
                .windows(cap.len())
                .position(|key| key == cap)
                .context("fixture softcap key")?
                + cap.len();
            assert_eq!(invalid[tag..tag + 4], 6u32.to_le_bytes()); // FLOAT32
            invalid[tag + 4..tag + 8].copy_from_slice(&f32::NAN.to_le_bytes());
            assert!(parse(&invalid).unwrap_err().to_string().contains("softcap"));
        }
        // Extra HF-style names must neither override nor satisfy a GGUF field.
        let family = if required { "qwen35" } else { "gemma4" };
        insert_u32_fields(
            &mut bytes,
            &[
                ("eos_token_id", 1),
                ("bos_token_id", 1),
                ("pad_token_id", 1),
                (&format!("{family}.hidden_size"), 1),
            ],
        );
        let with_extras = parse(&bytes)?;
        if required {
            assert_eq!(with_extras.downcast_ref::<Config>(), original.downcast_ref::<Config>());
        } else {
            let mut expected = original.downcast_ref::<gemma4::Config>().unwrap().clone();
            assert_eq!(with_extras.downcast_ref::<gemma4::Config>(), Some(&expected));
            let mut tokens = bytes.clone();
            insert_u32_fields(
                &mut tokens,
                &[
                    ("tokenizer.ggml.bos_token_id", 2),
                    ("tokenizer.ggml.padding_token_id", 3),
                ],
            );
            expected.decoder.bos_token_id = Some(2);
            expected.decoder.pad_token_id = Some(3);
            assert_eq!(parse(&tokens)?.downcast_ref::<gemma4::Config>(), Some(&expected));
        }
        let header = GgufArchive::from_bytes(&bytes)?.header_bytes();
        let at = bytes[..header]
            .windows(eos.len())
            .position(|s| s == eos)
            .context("fixture EOS key")?;
        let tag = at + eos.len();
        assert_eq!(bytes[tag..tag + 4], 4u32.to_le_bytes()); // UINT32
        // Change only its wire type, then hide the key. Neither edit shifts the payload.
        bytes[tag..tag + 4].copy_from_slice(&6u32.to_le_bytes()); // FLOAT32
        let error = parse(&bytes).unwrap_err().to_string();
        assert!(
            error.contains("tokenizer.ggml.eos_token_id") && error.contains("UINT32"),
            "{error}"
        );
        bytes[at] = b'_';
        if required {
            let error = parse(&bytes).unwrap_err().to_string();
            assert!(
                error.contains("missing") && error.contains("tokenizer.ggml.eos_token_id"),
                "{error}"
            );
        } else {
            let mut expected = original.downcast_ref::<gemma4::Config>().unwrap().clone();
            assert!(expected.decoder.eos_token_id.take().is_some());
            assert_eq!(parse(&bytes)?.downcast_ref::<gemma4::Config>(), Some(&expected));
        }
    }
    Ok(())
}

// Insert metadata at the start of a v3 fixture, preserving its 32-byte tensor alignment.
fn insert_u32_fields(bytes: &mut Vec<u8>, fields: &[(&str, u32)]) {
    let mut entries = Vec::new();
    let push = |entries: &mut Vec<u8>, key: &str, value: u32| {
        entries.extend((key.len() as u64).to_le_bytes());
        entries.extend(key.bytes());
        entries.extend(4u32.to_le_bytes());
        entries.extend(value.to_le_bytes());
    };
    for &(key, value) in fields {
        push(&mut entries, key, value);
    }
    let padding = "_".repeat(32 - (entries.len() + 16) % 32);
    push(&mut entries, &padding, 0);
    let count = u64::from_le_bytes(bytes[16..24].try_into().unwrap()) + fields.len() as u64 + 1;
    bytes[16..24].copy_from_slice(&count.to_le_bytes());
    bytes.splice(24..24, entries);
}

#[test]
fn gguf_registry_distinguishes_unknown_architectures_from_invalid_known_models() -> Result<()> {
    for (architecture, expected) in [
        (None, "missing general metadata"),
        (Some("unknown"), "unsupported GGUF architecture: unknown"),
        (Some("gemma4"), "missing gemma4 metadata"),
        (Some("qwen35"), "missing qwen35 metadata"),
    ] {
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend(0u64.to_le_bytes());
        header.extend(u64::from(architecture.is_some()).to_le_bytes());
        if let Some(name) = architecture {
            let key = "general.architecture";
            header.extend((key.len() as u64).to_le_bytes());
            header.extend(key.bytes());
            header.extend(8u32.to_le_bytes());
            header.extend((name.len() as u64).to_le_bytes());
            header.extend(name.bytes());
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let error = clumsy_transformer::TransformerConfig::from_gguf_archive(&GgufArchive::from_bytes(&header)?)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{architecture:?}: {error}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_TEST_GGUF to a supported local or cached text GGUF"]
async fn external_gguf_generates_from_token_ids() -> Result<()> {
    use clumsy_transformer::{
        ModelLoadOptions,
        PretrainedOptions,
        PretrainedSource,
        U24,
        decoder::{
            DecoderConfig,
            KvFormat,
        },
    };
    let source = PretrainedSource::resolve(
        env::var("CLUMSY_TEST_GGUF")?,
        PretrainedOptions {
            local_files_only: true,
            ..Default::default()
        },
    )
    .await?;
    let vocab = source.config().vocab_size();
    let arch = source.config().architecture();
    let device = clumsy_nn::Device::from_env()?;
    let model = source
        .load_model(
            device,
            ModelLoadOptions {
                lanes: Some(DecoderConfig {
                    max_seq_len: 32,
                    ..Default::default()
                }),
                kv_format: Some(KvFormat::Bf16),
                ..Default::default()
            },
        )
        .await?;
    let mut generator = model
        .without_native_replay()
        .into_generator(NonZeroUsize::new(4).unwrap())?;
    generator.submit(Submission::new([1, 2, 3, 4].map(U24::new).to_vec(), 2))?;
    let mut ids = Vec::new();
    while !generator.is_idle() {
        ids.extend(generator.step().await?.tokens.into_iter().map(|t| t.token.get()));
    }
    assert!(!ids.is_empty() && ids.iter().all(|&id| (id as usize) < vocab));
    println!("{arch}: {ids:?}");
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_GGUF to a local Qwen3.5 text GGUF with its chat tokenizer"]
async fn external_gguf_lora_sft_step() -> Result<()> {
    use clumsy_nn::{
        AdamW,
        AdamWConfig,
        DType,
        Device,
        LoadMode,
        LoraConfig,
        VarBuilder,
        VarStore,
    };
    use clumsy_transformer::{
        Logits,
        ModelLoadOptions,
        PretrainedOptions,
        PretrainedSource,
        U24,
        causal_lm_loss,
        chat::{
            Message,
            Role,
        },
    };
    use std::time::{
        Instant,
        SystemTime,
        UNIX_EPOCH,
    };

    // Synchronize phase boundaries so an external VRAM sampler can attribute
    // peaks. These device-wide snapshots alone are not peaks or process usage.
    async fn mark(device: &Device, phase: &str) -> Result<()> {
        device.synchronize().await?;
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_millis();
        let free = device.memory_info()?.map(|m| m.free_bytes);
        println!(
            "SFT_PHASE unix_ms={now} pid={} phase={phase} free_bytes={free:?}",
            std::process::id()
        );
        Ok(())
    }

    let device = Device::from_env()?;
    mark(&device, "load").await?;
    let source = PretrainedSource::resolve(
        env::var("CLUMSY_QWEN_GGUF")?,
        PretrainedOptions {
            local_files_only: true,
            ..Default::default()
        },
    )
    .await?;
    let cfg = source
        .config()
        .downcast_ref::<Config>()
        .context("expected Qwen3.5 text configuration")?;
    let layer = cfg
        .decoder
        .layer_types
        .iter()
        .position(|&kind| kind == LayerKind::FullAttention)
        .context("no full attention projection")?;
    let target = format!("model.layers.{layer}.self_attn.o_proj");
    let (tokens, labels, supervised) = {
        let tokenizer = source.load_chat_tokenizer().await?;
        let prompt = tokenizer.render(
            &[Message {
                role: Role::User,
                content: "What is two plus two?".into(),
            }],
            false,
            "18 November 2026".parse()?,
        )?;
        let prefix = tokenizer.encode(&prompt)?;
        let tokens = tokenizer.encode(&format!("{prompt}Four.<|im_end|>"))?;
        anyhow::ensure!(
            !prefix.is_empty() && tokens.starts_with(&prefix) && tokens.len() > prefix.len(),
            "prompt/reply token boundary changed"
        );
        let supervised = tokens.len() - prefix.len();
        // Extend only the masked prompt; keep the original chat suffix and all reply targets.
        let tokens = if let Some(length) = env::var_os("CLUMSY_SFT_TOKENS") {
            let length: usize = length.to_str().context("invalid context length")?.parse()?;
            anyhow::ensure!(length >= tokens.len() && length <= cfg.decoder.max_position_embeddings);
            prefix
                .iter()
                .copied()
                .cycle()
                .take(length - tokens.len())
                .chain(tokens)
                .collect()
        } else {
            tokens
        };
        let mut labels = tokens.clone();
        labels[..tokens.len() - supervised].fill(U24::new(U24::MAX));
        (tokens, labels, supervised)
    };
    println!(
        "SFT_CASE batch=1 tokens={} supervised={supervised} rank=16 alpha=32 target={target}",
        tokens.len()
    );
    let model = source
        .load_model(
            device.clone(),
            ModelLoadOptions {
                mode: LoadMode::Training,
                activation_checkpointing: env::var("CLUMSY_SFT_CHECKPOINT").as_deref() == Ok("1"),
                lora: Some(LoraConfig {
                    targets: Box::new([target.as_str().into()]),
                    rank: 16,
                    alpha: 32.,
                }),
                ..Default::default()
            },
        )
        .await
        .context("load resident GGUF and adapter")?;
    mark(&device, "optimizer_init").await?;
    let params = model.parameters()?;
    anyhow::ensure!(params.len() == 2);
    let b = params.get(&format!("{target}.lora.b.weight"))?.variable().clone();
    let mut optimizer = AdamW::new(
        params,
        AdamWConfig::default(),
        VarBuilder::from_store(VarStore::new(), DType::F32, device.clone()),
    )
    .await?;
    mark(&device, "forward_loss").await?;
    let start = Instant::now();
    let logits = model.forward(&tokens, Logits::All).await.context("SFT forward")?;
    let loss = causal_lm_loss(&logits, &labels).await.context("SFT loss")?;
    mark(&device, "backward").await?;
    let gradients = backward(&loss, None, BackwardMode::Detached)
        .await
        .context("SFT backward")?;
    mark(&device, "optimizer_step").await?;
    anyhow::ensure!(optimizer.step(&gradients).await.context("SFT update")? == 2);
    mark(&device, "done").await?;
    let seconds = start.elapsed().as_secs_f64();
    let value = loss.detach().to_device(&Device::Cpu).await?.as_slice::<f32>()?[0];
    let updated = b.tensor().to_device(&Device::Cpu).await?;
    let updated = updated.as_slice::<f32>()?;
    anyhow::ensure!(
        value.is_finite() && updated.iter().all(|v| v.is_finite()) && updated.iter().any(|v| *v != 0.),
        "non-finite loss or invalid B update"
    );
    println!("SFT_RESULT loss={value} synchronized_step_seconds={seconds:.6}");
    if let Some(directory) = env::var_os("CLUMSY_PEFT_OUTPUT") {
        use clumsy_transformer::qwen::qwen3_5::peft;
        let directory = std::path::PathBuf::from(directory);
        let hf_base = env::var("CLUMSY_PEFT_HF_BASE")?;
        drop((loss, logits, gradients, optimizer));
        let adapted = to_le_bytes(&model.forward(&tokens, Logits::All).await?).await?;
        peft::save(&model, &directory, &hf_base, peft::HfTextTower::ConditionalGeneration).await?;
        let store = model.training_state().context("missing factors")?;
        let a = store.get(&format!("{target}.lora.a.weight"))?.detach();
        let width = a.dim(1)?;
        let input: Vec<_> = (0..width).map(|i| ((i % 61) as f32 - 30.) / 32.).collect();
        let x = clumsy_nn::Tensor::from_slice(&input, &[1, width])?
            .to_device(&device)
            .await?;
        let delta = x
            .matmul(&a.transpose(-2, -1)?, None)
            .await?
            .matmul(&b.tensor().detach().transpose(-2, -1)?, None)
            .await?
            .mul_scalar(2f32)
            .await?
            .to_device(&Device::Cpu)
            .await?;
        // Keep the independent comparison input/output outside the portable adapter.
        let reference = directory.with_extension("projection.json");
        let file = fs::OpenOptions::new().write(true).create_new(true).open(reference)?;
        serde_json::to_writer(
            file,
            &serde_json::json!({"input":input,"delta":&*delta.as_slice::<f32>()?}),
        )?;
        drop(model);
        let source = PretrainedSource::resolve(
            env::var("CLUMSY_QWEN_GGUF")?,
            PretrainedOptions {
                local_files_only: true,
                ..Default::default()
            },
        )
        .await?;
        let restored = source
            .load_model(
                device,
                ModelLoadOptions {
                    mode: LoadMode::Training,
                    adapter: Some(
                        clumsy_transformer::AdapterSource::resolve(directory.to_string_lossy(), Default::default())
                            .await?,
                    ),
                    ..Default::default()
                },
            )
            .await?;
        anyhow::ensure!(
            to_le_bytes(&restored.forward(&tokens, Logits::All).await?).await? == adapted,
            "reopened GGUF + PEFT logits changed"
        );
        println!("PEFT_ROUNDTRIP logits_bytes={} identical=true", adapted.len());
    }
    Ok(())
}

/// One `qwen35.rope.scaling.*` value of a test header.
#[derive(Clone, Copy)]
enum Scaling<'a> {
    Count(u32),
    Float(f32),
    Flag(bool),
    Text(&'a str),
}
const UNSCALED: &[(&str, Scaling)] = &[("type", Scaling::Text("none"))];

// Two text blocks with minimal F32 descriptors. Config admission must depend
// on the inventory, not a weight read or the presence of a chat template.
fn text_header(block_count: u32, nextn: u32, scaling: &[(&str, Scaling)], part: Option<u16>) -> Vec<u8> {
    text_fixture("qwen35", block_count, nextn, scaling, part, None)
}

fn text_fixture(
    family: &str,
    block_count: u32,
    nextn: u32,
    scaling: &[(&str, Scaling)],
    part: Option<u16>,
    rows: Option<u64>,
) -> Vec<u8> {
    fn string(out: &mut Vec<u8>, text: &str) {
        out.extend((text.len() as u64).to_le_bytes());
        out.extend(text.bytes());
    }
    let mut meta = Vec::new();
    let mut count = 0u64;
    let mut field = |key: &str, ty: u32, bytes: &[u8]| {
        string(&mut meta, key);
        meta.extend(ty.to_le_bytes());
        meta.extend(bytes);
        count += 1;
    };
    let mut architecture = Vec::new();
    string(&mut architecture, family);
    field("general.architecture", 8, &architecture);
    for (name, value) in scaling {
        let (ty, bytes) = match *value {
            Scaling::Count(count) => (4, count.to_le_bytes().to_vec()),
            Scaling::Float(float) => (6, float.to_le_bytes().to_vec()),
            Scaling::Flag(flag) => (7, vec![flag as u8]),
            Scaling::Text(text) => {
                let mut bytes = Vec::new();
                string(&mut bytes, text);
                (8, bytes)
            }
        };
        field(&format!("{family}.rope.scaling.{name}"), ty, &bytes);
    }
    let mut text_field = |key: &str, value: &str| {
        let mut bytes = Vec::new();
        string(&mut bytes, value);
        field(key, 8, &bytes);
    };
    let mut pieces: Vec<(String, i32)> = Vec::new();
    let merge = if family == "gemma4" {
        text_field("tokenizer.ggml.model", "gemma4");
        text_field(
            "tokenizer.chat_template",
            "{{ bos_token }}{{ messages[0].content }}{{ eos_token }}",
        );
        field("tokenizer.ggml.bos_token_id", 4, &2u32.to_le_bytes());
        field("tokenizer.ggml.unknown_token_id", 4, &3u32.to_le_bytes());
        field("tokenizer.ggml.add_bos_token", 7, &[1]);
        pieces.extend(
            [
                ("<turn|>", 3),
                ("<eos>", 1),
                // The BOS spelling is data, even if it looks like a processor placeholder.
                ("$A", 3),
                ("<unk>", 3),
                ("<|channel>", 4),
                ("▁", 1),
                ("a", 1),
                ("▁a", 1),
            ]
            .map(|(s, t)| (s.to_owned(), t)),
        );
        pieces.extend((0..=255).map(|byte| (format!("<0x{byte:02X}>"), 6)));
        "▁ a"
    } else {
        text_field("tokenizer.ggml.model", "gpt2");
        text_field(
            "tokenizer.ggml.pre",
            if family == "smollm3" { "smaug-bpe" } else { "qwen35" },
        );
        // Only the SmolLM3 split and whole-piece lookup can produce 123 without a merge for it.
        pieces.extend(
            [("<|eos|>", 3), ("<|im_end|>", 3), ("12", 1), ("123", 1), ("<think>", 4)].map(|(s, t)| (s.to_owned(), t)),
        );
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        pieces.extend(alphabet.into_iter().map(|c| (c.to_string(), 1)));
        "1 2"
    };
    let size = pieces.len() as u64;
    let mut vocab = 8u32.to_le_bytes().to_vec();
    let mut types = 5u32.to_le_bytes().to_vec();
    vocab.extend(size.to_le_bytes());
    types.extend(size.to_le_bytes());
    for (token, kind) in pieces {
        string(&mut vocab, &token);
        types.extend(kind.to_le_bytes());
    }
    field("tokenizer.ggml.tokens", 9, &vocab);
    field("tokenizer.ggml.token_type", 9, &types);
    let mut merges = 8u32.to_le_bytes().to_vec();
    merges.extend(1u64.to_le_bytes());
    string(&mut merges, merge);
    field("tokenizer.ggml.merges", 9, &merges);
    field("tokenizer.ggml.eos_token_id", 4, &0u32.to_le_bytes());
    for (key, n) in [
        ("block_count", block_count),
        ("context_length", 16),
        ("embedding_length", 2),
        ("feed_forward_length", 4),
        ("rope.dimension_count", 2),
        ("attention.key_length", 2),
        ("attention.value_length", 2),
        ("attention.head_count", 1),
        ("attention.head_count_kv", 1),
    ] {
        field(&format!("{family}.{key}"), 4, &n.to_le_bytes());
    }
    for (key, value) in [("rope.freq_base", 10000f32), ("attention.layer_norm_rms_epsilon", 1e-5)] {
        field(&format!("{family}.{key}"), 6, &value.to_le_bytes());
    }
    let embedding = [2, rows.unwrap_or(size)];
    let entries: &[(&str, &[u64])] = if family == "gemma4" {
        for (key, n) in [
            ("attention.shared_kv_layers", 0u32),
            ("attention.sliding_window", 8),
            ("attention.key_length_swa", 2),
            ("attention.value_length_swa", 2),
            ("rope.dimension_count_swa", 2),
            ("embedding_length_per_layer_input", 1),
        ] {
            field(&format!("gemma4.{key}"), 4, &n.to_le_bytes());
        }
        field("gemma4.rope.freq_base_swa", 6, &10000f32.to_le_bytes());
        let mut pattern = 7u32.to_le_bytes().to_vec();
        pattern.extend(2u64.to_le_bytes());
        pattern.extend([1, 0]);
        field("gemma4.attention.sliding_window_pattern", 9, &pattern);
        &[
            ("token_embd.weight", &embedding),
            ("per_layer_token_embd.weight", &embedding),
        ]
    } else if family == "smollm3" {
        field("smollm3.vocab_size", 4, &(size as u32).to_le_bytes());
        &[("token_embd.weight", &embedding), ("output_norm.weight", &[2])]
    } else {
        for (key, n) in [
            ("nextn_predict_layers", nextn),
            ("full_attention_interval", 2),
            ("ssm.conv_kernel", 2),
            ("ssm.state_size", 2),
            ("ssm.group_count", 1),
            ("ssm.time_step_rank", 1),
            ("ssm.inner_size", 2),
        ] {
            field(&format!("qwen35.{key}"), 4, &n.to_le_bytes());
        }
        &[
            ("token_embd.weight", &embedding),
            ("blk.0.ssm_a", &[1]),
            ("blk.1.attn_q.weight", &[2, 2]),
        ]
    };
    if let Some(part) = part {
        if part != 0 {
            meta.clear();
            count = 0;
        }
        for (key, value) in [("split.no", part), ("split.count", 2)] {
            string(&mut meta, key);
            meta.extend(2u32.to_le_bytes());
            meta.extend(value.to_le_bytes());
            count += 1;
        }
        string(&mut meta, "split.tensors.count");
        meta.extend(5u32.to_le_bytes());
        meta.extend(3i32.to_le_bytes());
        count += 1;
    }
    let entries = match part {
        None => entries,
        Some(0) => &entries[..2],
        Some(1) => &entries[2..],
        _ => unreachable!(),
    };
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((entries.len() as u64).to_le_bytes());
    bytes.extend(count.to_le_bytes());
    bytes.extend(meta);
    let mut offset = 0u64;
    for (name, dims) in entries {
        string(&mut bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in *dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(0u32.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        offset += (4 * dims.iter().product::<u64>()).next_multiple_of(32);
    }
    bytes.resize(bytes.len().next_multiple_of(32) + offset as usize, 0);
    bytes
}

#[test]
fn gguf_head_width_requirements_follow_the_importer() -> Result<()> {
    for family in ["qwen35", "gemma4", "smollm3"] {
        let mut bytes = text_fixture(family, 2, 0, UNSCALED, None, None);
        // Hide the key without shifting the payload or changing the other fields.
        let key = format!("{family}.attention.key_length");
        let at = bytes
            .windows(key.len())
            .position(|s| s == key.as_bytes())
            .context("fixture head width")?;
        bytes[at] = b'_';
        let config = clumsy_transformer::TransformerConfig::from_gguf_archive(&GgufArchive::from_bytes(&bytes)?);
        if family == "smollm3" {
            config?;
        } else {
            let error = config.unwrap_err().to_string();
            assert!(error.contains("missing") && error.contains(&key), "{error}");
        }
    }
    Ok(())
}

#[test]
fn layer_inventory_and_inactive_feature_declarations() -> Result<()> {
    let config =
        |layers, mtp| Config::from_gguf_archive(&GgufArchive::from_bytes(&text_header(layers, mtp, UNSCALED, None))?);
    let unscaled = config(2, 0)?;
    assert_eq!(
        &*unscaled.decoder.layer_types,
        &[LayerKind::LinearAttention, LayerKind::FullAttention]
    );
    assert_eq!(unscaled.rope.rope_type, RopeType::Default);
    assert!(config(1, 0).unwrap_err().to_string().contains("block_count"));
    assert!(config(2, 1).is_err());
    Ok(())
}

#[test]
fn rope_scaling_fields_select_yarn() -> Result<()> {
    use Scaling::*;
    let rope = |scaling: &[(&str, Scaling)]| {
        Ok::<_, anyhow::Error>(
            Config::from_gguf_archive(&GgufArchive::from_bytes(&text_header(2, 0, scaling, None))?)?.rope,
        )
    };
    let yarn = rope(&[
        ("type", Text("yarn")),
        ("factor", Float(2.)),
        ("original_context_length", Count(8)),
        ("yarn_beta_fast", Float(16.)),
        ("yarn_beta_slow", Float(2.)),
        ("yarn_truncate", Flag(true)),
    ])?;
    assert_eq!(yarn.rope_type, RopeType::Yarn);
    assert_eq!(
        yarn.scaling,
        RopeScaling {
            factor: Some(2.),
            original_max_position_embeddings: Some(8),
            beta_fast: Some(16.),
            beta_slow: Some(2.),
            ..Default::default()
        }
    );
    // The header's context length stands in for an unset trained length.
    let bare = rope(&[("type", Text("yarn")), ("factor", Float(2.))])?;
    assert_eq!(
        bare.scaling,
        RopeScaling {
            factor: Some(2.),
            original_max_position_embeddings: Some(16),
            ..Default::default()
        }
    );
    assert_eq!(rope(&[])?.rope_type, RopeType::Default);
    let refused = |scaling: &[(&str, Scaling)], named: &str| {
        let error = rope(scaling).unwrap_err().to_string();
        assert!(error.contains(named), "{error}");
    };
    refused(&[("type", Text("yarn"))], "factor");
    refused(&[("type", Text("linear")), ("factor", Float(2.))], "linear");
    refused(&[("type", Text("none")), ("factor", Float(2.))], "yarn");
    refused(&[("factor", Float(2.))], "yarn");
    refused(&[("type", Text("yarn")), ("factor", Count(2))], "rope.scaling.factor");
    for field in [
        "yarn_attn_factor",
        "yarn_ext_factor",
        "yarn_log_multiplier",
        "attn_factor",
        "alpha",
    ] {
        refused(
            &[("type", Text("yarn")), ("factor", Float(2.)), (field, Float(1.))],
            field,
        );
    }
    for (field, flag) in [("finetuned", true), ("yarn_truncate", false)] {
        refused(
            &[("type", Text("yarn")), ("factor", Float(2.)), (field, Flag(flag))],
            field,
        );
    }
    // llama.cpp and Transformers read zero or reversed bounds differently.
    for (fast, slow) in [(1., 2.), (32., 0.), (f32::NAN, 1.), (f32::INFINITY, 1.)] {
        refused(
            &[
                ("type", Text("yarn")),
                ("factor", Float(2.)),
                ("yarn_beta_fast", Float(fast)),
                ("yarn_beta_slow", Float(slow)),
            ],
            "bounds",
        );
    }
    Ok(())
}

struct Cleanup(std::path::PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn fixture_directory() -> Result<Cleanup> {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target")
        .join(format!(
            "gguf-prepare-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        ));
    fs::create_dir_all(&root)?;
    Ok(Cleanup(root))
}

#[clumsy_compute_macros::test]
async fn gemma_stops_must_fit_the_model_even_if_the_tokenizer_is_larger() -> Result<()> {
    let dir = fixture_directory()?;
    let path = dir.0.join("gemma.gguf");
    let mut header = text_fixture("gemma4", 2, 0, UNSCALED, None, Some(1));
    insert_u32_fields(&mut header, &[("tokenizer.ggml.eot_token_id", 1)]);
    fs::write(&path, header)?;
    let source = clumsy_transformer::PretrainedSource::resolve(path.to_str().unwrap(), Default::default()).await?;
    assert_eq!(source.config().vocab_size(), 1);
    let stops = source.load_generation_eos().await;
    let plan = source
        .model_load_plan(clumsy_transformer::ModelLoadOptions {
            lanes: Some(Default::default()),
            ..Default::default()
        })
        .await;
    for error in [stops.err(), plan.err()] {
        let error = error.context("accepted unreachable GGUF stop")?;
        assert!(
            format!("{error:#}").contains("outside the model vocabulary"),
            "{error:#}"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn gemma_automatic_bos_must_fit_the_model() -> Result<()> {
    let dir = fixture_directory()?;
    let path = dir.0.join("gemma.gguf");
    // BOS is ID 2. The token table can be larger than the model in both cases.
    for rows in [2, 8] {
        fs::write(&path, text_fixture("gemma4", 2, 0, UNSCALED, None, Some(rows)))?;
        let source = clumsy_transformer::PretrainedSource::resolve(path.to_str().unwrap(), Default::default()).await?;
        let text = source.load_text_tokenizer().await;
        let chat = source.load_chat_tokenizer().await;
        if rows == 2 {
            for error in [text.err(), chat.err()] {
                let error = error.context("accepted unreachable automatic BOS")?;
                assert!(
                    error.to_string().contains("BOS ID 2 is outside the model vocabulary"),
                    "{error:#}"
                );
            }
        } else {
            assert_eq!(text?.encode(" a", true).unwrap().get_ids(), [2, 7]);
            chat?;
        }
        source
            .model_load_plan(clumsy_transformer::ModelLoadOptions {
                lanes: Some(Default::default()),
                ..Default::default()
            })
            .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn gguf_tokenization_uses_family_rules_without_sidecars() -> Result<()> {
    use clumsy_transformer::chat::{
        Message,
        Role,
    };
    let dir = fixture_directory()?;
    let path = dir.0.join("anything.gguf");
    for family in ["qwen35", "smollm3", "gemma4"] {
        fs::write(&path, text_fixture(family, 2, 0, UNSCALED, None, None))?;
        let source = clumsy_transformer::PretrainedSource::resolve(path.to_str().unwrap(), Default::default()).await?;
        let text = source.load_text_tokenizer().await?;
        let ids = |s: &str, special| text.encode(s, special).unwrap().get_ids().to_vec();
        let input = " a\t\n猫!";
        assert_eq!(text.decode(&ids(input, false), false).unwrap(), input);
        if family == "gemma4" {
            assert_eq!(ids(" ", false), [5]);
            assert_eq!(ids(" a", false), [7]);
            assert_eq!(ids(" a", true), [2, 7]);
            let pair = text.encode((" a", "a"), true).unwrap();
            assert_eq!(pair.get_ids(), [2, 7, 6]);
            assert_eq!(pair.get_tokens()[0], "$A");
            assert_eq!(text.decode(&ids("<eos><|channel>a", false), true).unwrap(), "a");
            let chat = source.load_chat_tokenizer().await?;
            let prompt = chat.render(
                &[Message {
                    role: Role::User,
                    content: " a".into(),
                }],
                false,
                "21 December 2026".parse()?,
            )?;
            assert_eq!(prompt, "$A a<turn|>");
            assert_eq!(
                chat.encode(&prompt)?.iter().map(|id| id.get()).collect::<Vec<_>>(),
                [2, 7, 0]
            );
        } else {
            let digits = ids("123", false);
            if family == "smollm3" {
                assert_eq!(digits, [3]);
            } else {
                assert_eq!(digits.len(), 3);
            }
            assert_eq!(ids("123", true), digits);
            assert_eq!(text.decode(&ids("<think><|im_end|>", false), true).unwrap(), "<think>");
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn malformed_gguf_tokenizers_do_not_block_token_ids() -> Result<()> {
    let dir = fixture_directory()?;
    let path = dir.0.join("model.gguf");
    for (family, field, replacement, expected) in [
        ("qwen35", "gpt2", "oops", "tokenizer.ggml.model"),
        ("smollm3", "smaug-bpe", "other-bpe", "tokenizer.ggml.pre"),
        ("smollm3", "<think>", "<|eos|>", "duplicate GGUF token"),
        ("smollm3", "1 2", "1 3", "invalid GGUF BPE tables"),
        ("gemma4", "<0x80>", "<0xZZ>", "invalid gemma4 byte token"),
        ("gemma4", "▁", "▂", "missing normal gemma4 space token"),
    ] {
        let mut header = text_fixture(family, 2, 0, UNSCALED, None, None);
        // Keep the vocabulary and merges consistent when replacing the space marker.
        for offset in 0..=header.len() - field.len() {
            let bytes = &mut header[offset..offset + field.len()];
            if bytes == field.as_bytes() {
                bytes.copy_from_slice(replacement.as_bytes());
            }
        }
        fs::write(&path, header)?;
        let source = clumsy_transformer::PretrainedSource::resolve(path.to_str().unwrap(), Default::default()).await?;
        assert_eq!(source.load_generation_eos().await?.unwrap()[0].get(), 0);
        for error in [
            source.load_text_tokenizer().await.err(),
            source.load_chat_assets().await.err(),
        ] {
            let error = error.context("accepted malformed GGUF tokenizer")?;
            assert!(format!("{error:#}").contains(expected), "{error:#}");
        }
        source
            .model_load_plan(clumsy_transformer::ModelLoadOptions {
                lanes: Some(Default::default()),
                ..Default::default()
            })
            .await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_reports_gguf_inventory_without_model_or_chat_construction() -> Result<()> {
    let dir = fixture_directory()?;
    let root = &dir.0;
    let path = root.join("model.gguf");
    fs::write(&path, text_header(2, 0, UNSCALED, None))?;
    let first = root.join("model-00001-of-00002.gguf");
    let second = root.join("model-00002-of-00002.gguf");
    fs::write(&first, text_header(2, 0, UNSCALED, Some(0)))?;
    fs::write(&second, text_header(2, 0, UNSCALED, Some(1)))?;
    for (path, subfolder, files) in [
        (&path, "", 1),
        (&first, "", 2),
        (&second, "", 2),
        (root, "model-00002-of-00002.gguf", 2),
    ] {
        let source = clumsy_transformer::PretrainedSource::resolve(
            path.to_str().unwrap(),
            clumsy_transformer::PretrainedOptions {
                subfolder: Some(subfolder.into()),
                ..Default::default()
            },
        )
        .await?;
        let prepared = source.prepare().await?;
        assert_eq!(prepared.weight_files, files);
        assert_eq!(prepared.tensors, 3);
        assert_eq!(prepared.weight_bytes, (261 * 2 + 1 + 4) * 4);
        let stops = source.load_generation_eos().await?.context("missing GGUF stops")?;
        assert_eq!(stops.iter().map(|id| id.get()).collect::<Vec<_>>(), [0, 1]);
        let tokenizer = source.load_text_tokenizer().await?;
        assert_eq!(tokenizer.token_to_id("<|im_end|>"), Some(1));
        assert!(tokenizer.get_padding().is_none() && tokenizer.get_truncation().is_none());
        let error = source
            .load_chat_tokenizer()
            .await
            .err()
            .context("accepted absent template")?;
        assert!(error.to_string().contains("tokenizer.chat_template"), "{error:#}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let dir = root.join(std::ffi::OsStr::from_bytes(b"snapshot-\xff"));
        fs::create_dir(&dir)?;
        let anchor = dir.join(first.file_name().unwrap());
        let sibling = dir.join(second.file_name().unwrap());
        fs::rename(first, &anchor)?;
        fs::rename(second, &sibling)?;
        for path in [&anchor, &sibling] {
            let (_, weights) = clumsy_transformer::open_archive::<Config>(path).await?;
            assert_eq!(weights.tensors().len(), 3);
        }
        fs::remove_file(&sibling)?;
        let error = clumsy_transformer::open_archive::<Config>(&anchor).await.err().unwrap();
        assert!(format!("{error:#}").contains("model-00002-of-00002.gguf"), "{error:#}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GGUF_TOKENIZERS to the matched GGUF and tokenizer.json pairs in MANUAL_TESTS.md"]
async fn external_gguf_tokenizers_match_references() -> Result<()> {
    use clumsy_transformer::{
        PretrainedSource,
        chat::{
            Message,
            Role,
        },
    };
    let root = std::path::PathBuf::from(env::var("CLUMSY_GGUF_TOKENIZERS")?);
    for (name, specials, bos, eos) in [
        ("smol", "<|begin_of_text|><think>1</think><|im_end|>", None, 128012),
        ("gemma", "<bos><|channel>abc<channel|><eos><turn|>", Some(2), 106),
        ("qwen", "<|im_start|><think>1</think><|im_end|>", None, 248046),
    ] {
        let source =
            PretrainedSource::resolve(root.join(format!("{name}.gguf")).to_str().unwrap(), Default::default()).await?;
        let reference = tokenizers::Tokenizer::from_file(root.join(format!("{name}.json"))).unwrap();
        let text = source.load_text_tokenizer().await?;
        for input in [
            " \t\r\n   leading  and trailing  ",
            "Café, 世界! 🐦\u{10ffff}",
            "It's 1234567.89?!\n\n",
            specials,
        ] {
            let expected = reference.encode(input, false).unwrap();
            let actual = text.encode(input, false).unwrap();
            assert_eq!(actual.get_ids(), expected.get_ids(), "{name}: {input:?}");
            for skip in [false, true] {
                assert_eq!(
                    text.decode(actual.get_ids(), skip).unwrap(),
                    reference.decode(expected.get_ids(), skip).unwrap(),
                    "{name}: {input:?}, skip={skip}"
                );
            }
        }
        let raw = reference.encode("hello", false).unwrap();
        let automatic: Vec<_> = bos.into_iter().chain(raw.get_ids().iter().copied()).collect();
        assert_eq!(text.encode("hello", true).unwrap().get_ids(), automatic, "{name}");
        assert!(
            source
                .load_generation_eos()
                .await?
                .unwrap()
                .iter()
                .any(|id| id.get() == eos)
        );
        let chat = source.load_chat_tokenizer().await?;
        let rendered = chat.render(
            &[Message {
                role: Role::User,
                content: "Hello, 世界!".into(),
            }],
            false,
            "21 December 2026".parse()?,
        )?;
        assert!(rendered.contains("Hello, 世界!"), "{name}: {rendered:?}");
        let ids: Vec<_> = chat.encode(&rendered)?.iter().map(|id| id.get()).collect();
        assert_eq!(ids, reference.encode(rendered, false).unwrap().get_ids(), "{name}");
        if let Some(bos) = bos {
            assert_eq!(ids.first(), Some(&bos));
            assert_eq!(ids.iter().filter(|&&id| id == bos).count(), 1);
        }
        println!("{name}: reference IDs, decoding, BOS/EOS and embedded chat match");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_GGUF to a Qwen3.5-0.8B/9B Q8_0 or Qwen3.8-27B GSQ-RCO GGUF"]
async fn external_gguf_chat_matches_qwen35() -> Result<()> {
    use clumsy_transformer::{
        PretrainedSource,
        chat::{
            Message,
            Role,
        },
    };
    let source = PretrainedSource::resolve(env::var("CLUMSY_QWEN_GGUF")?, Default::default()).await?;
    let tokenizer = source.load_chat_tokenizer().await?;
    let ids = |text: &str| -> Result<Vec<u32>> { Ok(tokenizer.encode(text)?.iter().map(|t| t.get()).collect()) };
    // llama.cpp ab76459b0, vocab-only, parse_special=true, add_special=false.
    assert_eq!(ids("cafe\u{301}")?, [895, 1795, 52033]);
    assert_eq!(ids(" \t\r\n  ")?, [220, 4326, 256]);
    assert_eq!(ids("<think>x</think>")?, [248068, 87, 248069]);
    let messages = [Message {
        role: Role::User,
        content: "Hello, 世界!".into(),
    }];
    let text = tokenizer.render(&messages, false, "18 November 2026".parse()?)?;
    assert_eq!(
        text,
        "<|im_start|>user\nHello, 世界!<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    assert_eq!(
        ids(&text)?,
        [
            248045, 846, 198, 9419, 11, 220, 96748, 0, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
        ]
    );
    assert_eq!(
        tokenizer.decode(&tokenizer.encode("<|im_start|><think>cafe\u{301}</think><|im_end|>")?)?,
        "<think>cafe\u{301}</think>"
    );
    let stops = source.load_generation_eos().await?.context("expected GGUF stops")?;
    assert_eq!(
        stops.iter().map(|t| t.get()).collect::<Vec<_>>(),
        [248044, 248046, 248063, 248064, 248065]
    );
    Ok(())
}
