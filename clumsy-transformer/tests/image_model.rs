//! Ordinary optional visual loading, portable assets and encoded-image reuse.
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_transformer::TransformerModel;
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    ModelLoadOptions,
    PretrainedOptions,
    PretrainedSource,
    U24,
    chat::{
        ChatAssets,
        ChatTokenizer,
    },
    decoder::{
        DecoderConfig,
        KvFormat,
    },
    image::{
        ImageAssets,
        ImageContextLimit,
        ImageLoadOptions,
        ImageRequestLimits,
        RgbImage,
    },
};
use std::num::NonZeroUsize;
use std::{
    collections::BTreeMap,
    fs,
    path::{
        Path,
        PathBuf,
    },
};

mod fixtures;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Result<Self> {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("image-model-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self(path))
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn options(images: bool) -> ModelLoadOptions {
    ModelLoadOptions {
        lanes: Some(DecoderConfig {
            max_seq_len: 64,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        images: images.then(ImageLoadOptions::default),
        ..Default::default()
    }
}
fn limits() -> ImageRequestLimits {
    ImageRequestLimits {
        max_images: 1,
        max_patch_rows: 256,
        max_output_bytes: 2 * 1024 * 1024,
        max_context_tokens: 64,
    }
}
fn tokenizer_assets(directory: &Path, qwen: bool) -> Result<ChatAssets> {
    let specials = if qwen {
        [("<|vision_start|>", 28), ("<|vision_end|>", 29), ("<|image_pad|>", 30)]
    } else {
        [("<|image>", 28), ("<image|>", 29), ("<|image|>", 40)]
    };
    let mut vocab = std::iter::once(("[UNK]".to_owned(), 0))
        .chain((1..=40).map(|id| (format!("t{id}"), id)))
        .collect::<BTreeMap<_, _>>();
    for (text, id) in specials {
        vocab.remove(&format!("t{id}"));
        vocab.insert(text.to_owned(), id);
    }
    let added = specials.map(|(text, id)| {
        serde_json::json!({
            "id":id,"content":text,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true
        })
    });
    fs::write(
        directory.join("tokenizer.json"),
        serde_json::to_vec(&serde_json::json!({
            "version":"1.0","truncation":null,"padding":null,"added_tokens":added,
            "normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}
        }))?,
    )?;
    fs::write(directory.join("tokenizer_config.json"), "{}")?;
    fs::write(
        directory.join("chat_template.jinja"),
        "{% for message in messages %}{{ message.content }}{% endfor %}",
    )?;
    ChatAssets::load(directory)
}
async fn exact(a: &Tensor, b: &Tensor) -> Result<()> {
    ensure!(a.shape() == b.shape(), "logit shape mismatch");
    let a = a.to_dtype(DType::F32).await?;
    let b = b.to_dtype(DType::F32).await?;
    ensure!(
        a.as_slice::<f32>()? == b.as_slice::<f32>()?,
        "portable image logits changed"
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn visual_metadata_does_not_qualify_or_restrict_projected_text_configs() -> Result<()> {
    let text: serde_json::Value = serde_json::from_str(include_str!("fixtures/gemma4/config.json"))?;
    let config = clumsy_transformer::gemma::gemma4::Config::from_json(serde_json::json!({
        "model_type":"gemma4","text_config":text,"image_token_id":40,"boi_token_id":28,"eoi_token_id":29,
        "vision_config":{"pooling_kernel_size":2}
    }))?;
    assert_eq!(
        config.decoder.image_model.as_ref().unwrap().vision.pooling_kernel_size,
        2
    );
    let vision = config.decoder.image_model.as_ref().unwrap().vision.clone();
    let source = SourceArchive::from_bytes(b"\x08\0\0\0\0\0\0\0{}      ")?;
    let err = clumsy_transformer::gemma::gemma4::VisionEncoder::from_archive(vision, source, Device::Cpu, u64::MAX)
        .await
        .err()
        .expect("Gemma supports only the three-by-three pool");
    assert!(err.to_string().contains("three-by-three pool"), "{err:#}");
    assert_eq!(
        clumsy_transformer::gemma::gemma4::Config::from_json(serde_json::to_value(&config)?)?,
        config
    );
    assert!(ImageAssets::new("[]").is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF vision fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn ordinary_images_reuse_features_and_round_trip_complete_native_state() -> Result<()> {
    for family in ["qwen3_5", "gemma4"] {
        let qwen = family == "qwen3_5";
        let directory = Directory::new()?;
        let source = fixtures::fixture(&format!("vision/{family}"));
        let processor = if qwen {
            "preprocessor_config.json"
        } else {
            "processor_config.json"
        };
        for name in ["config.json", "model.safetensors", processor] {
            fs::copy(source.join(name), directory.0.join(name))?;
        }
        let chat = tokenizer_assets(&directory.0, qwen)?;
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"] {
            fs::remove_file(directory.0.join(name))?;
        }
        let text = AutoTransformerModel::load_with_options(&directory.0, Device::Cpu, options(false)).await?;
        assert!(text.image_input().is_none());
        assert!(
            !text
                .placement()
                .groups()?
                .iter()
                .flat_map(|group| &group.members)
                .any(|name| name.starts_with("model.visual.")
                    || name.starts_with("model.vision_tower.")
                    || name.starts_with("model.embed_vision."))
        );
        let text_path = directory.0.join("text.safetensors");
        text.export(
            &text_path,
            clumsy_transformer::TransformerExport::Bundle {
                assets: &chat,
                buffer_bytes: 4096,
                encoding: None,
                observer: None,
            },
        )
        .await?;
        let text_source = PretrainedSource::resolve(text_path.to_str().unwrap(), PretrainedOptions::default()).await?;
        assert!(text_source.config().image_asset_filename().is_none());
        assert!(text_source.load_image_assets().await.is_err());

        let model = AutoTransformerModel::load_with_options(&directory.0, Device::Cpu, options(true)).await?;
        let owner = model.image_input().context("missing loaded image owner")?;
        owner.validate_tokenizer(&ChatTokenizer::from_assets(&chat)?)?;
        let size = if qwen { [8, 12] } else { [12, 18] };
        let image = RgbImage::new(
            size,
            (0..size[0] * size[1] * 3).map(|i| ((i * 37) % 251) as u8).collect(),
        )?;
        let rendered = if qwen { vec![1, 28, 30, 29, 2] } else { vec![1, 40, 2] }
            .into_iter()
            .map(U24::new)
            .collect::<Vec<_>>();
        let plan = owner.plan(rendered.clone(), &[size], limits())?;
        assert_eq!(plan.visual_rows(), 6);
        assert_eq!(plan.tokens().len(), 10);
        assert_eq!(plan.tokens()[1].get(), 28);
        assert_eq!(plan.tokens()[8].get(), 29);
        let context_limit = owner
            .plan(
                rendered.clone(),
                &[size],
                ImageRequestLimits {
                    max_context_tokens: 9,
                    ..limits()
                },
            )
            .unwrap_err()
            .downcast::<ImageContextLimit>()?;
        assert_eq!(context_limit.required_tokens, 10);
        assert_eq!(context_limit.limit, 9);
        assert!(
            owner
                .plan(
                    rendered.clone(),
                    &[size],
                    ImageRequestLimits {
                        max_patch_rows: plan.patch_rows() - 1,
                        ..limits()
                    }
                )
                .is_err()
        );
        assert!(
            owner
                .plan(
                    rendered.clone(),
                    &[size],
                    ImageRequestLimits {
                        max_output_bytes: plan.output_bytes() - 1,
                        ..limits()
                    }
                )
                .is_err()
        );
        assert!(
            owner
                .plan(
                    rendered.clone(),
                    &[size],
                    ImageRequestLimits {
                        max_images: 0,
                        ..limits()
                    }
                )
                .is_err()
        );
        assert!(owner.plan(vec![U24::new(1)], &[size], limits()).is_err());
        let mut invalid = rendered.clone();
        invalid.push(U24::new(41));
        assert!(owner.plan(invalid, &[size], limits()).is_err());
        let encoded = owner.encode(&plan, std::slice::from_ref(&image)).await?;
        let prompt = owner.prepare(plan, &encoded)?;
        let logits = model.forward_prepared(&prompt, Logits::All).await?;
        let mut shifted = vec![U24::new(3)];
        shifted.extend_from_slice(&rendered);
        let replay = owner.plan(shifted.clone(), &[size], limits())?;
        let replay_prompt = owner.prepare(replay.clone(), &encoded)?;
        let encoded_again = owner.encode(&replay, std::slice::from_ref(&image)).await?;
        let fresh_prompt = owner.prepare(replay, &encoded_again)?;
        exact(
            &model.forward_prepared(&replay_prompt, Logits::All).await?,
            &model.forward_prepared(&fresh_prompt, Logits::All).await?,
        )
        .await?;

        let portable = directory.0.join("visual.safetensors");
        model
            .export(
                &portable,
                clumsy_transformer::TransformerExport::Bundle {
                    assets: &chat,
                    buffer_bytes: 4096,
                    encoding: None,
                    observer: None,
                },
            )
            .await?;
        let archive = SourceArchive::open(&portable).await?;
        assert!(archive.tensors().keys().any(|name| name.starts_with(if qwen {
            "model.visual."
        } else {
            "model.vision_tower."
        })));
        if !qwen {
            let inventory = archive.inspect_state()?;
            let name = "model.vision_tower.encoder.layers.0.self_attn.q_proj.input_min";
            let constant = inventory.state_info(name)?;
            assert_eq!(constant.role, clumsy_nn::Role::Constant);
            let original = SourceArchive::open(source.join("model.safetensors")).await?;
            assert_eq!(constant.dtype, original.tensor(name)?.tensor_dtype()?);
        }
        let native = PretrainedSource::resolve(portable.to_str().unwrap(), PretrainedOptions::default()).await?;
        assert_eq!(
            native.load_image_assets().await?.processor_json(),
            fs::read_to_string(directory.0.join(processor))?
        );
        let mut load = options(true);
        load.images.as_mut().unwrap().assets = Some(ImageAssets::new("{\"image_processor_type\":\"wrong\"}")?);
        let reloaded = native.load_model(Device::Cpu, load).await?;
        let other = reloaded.image_input().context("missing reloaded image owner")?;
        let reloaded_plan = other.plan(rendered, &[size], limits())?;
        assert!(other.prepare(reloaded_plan.clone(), &encoded).is_err());
        let reloaded_encoded = other.encode(&reloaded_plan, std::slice::from_ref(&image)).await?;
        let reloaded_prompt = other.prepare(reloaded_plan, &reloaded_encoded)?;
        exact(
            &logits,
            &reloaded.forward_prepared(&reloaded_prompt, Logits::All).await?,
        )
        .await?;
        let generator = model.into_generator(NonZeroUsize::new(8).unwrap())?;
        assert!(generator.image_input().is_some());
    }
    Ok(())
}
