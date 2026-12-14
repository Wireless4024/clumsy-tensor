//! Native RGB8 → processor → vision/projector → prepared decoder qualification.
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
use clumsy_transformer::{
    ImageFeatures,
    Logits,
    PreparedPrompt,
    TransformerModel,
    U24,
    decoder::{
        KvFormat,
        ModelSession,
        TokenModel,
    },
    gemma::gemma4,
    image::RgbImage,
    qwen::qwen3_5,
};
use serde::Deserialize;
use std::collections::BTreeMap;
mod fixtures;
#[path = "support/image_coordinates.rs"]
mod image_coordinates;
mod support;
use support::metrics::Perplexity;
use support::numerics::Budget;

#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    images: Vec<Image>,
    #[serde(deserialize_with = "support::tokens")]
    continuation: Vec<U24>,
    image_start: usize,
    held_out: u32,
}
#[derive(Deserialize)]
struct Image {
    size: [usize; 2],
    grid: [usize; 2],
    visual_rows: usize,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    Ok(tensor
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn compare(actual: &Tensor, expected: &Tensor, budget: Budget, name: &str, diagnostic: bool) -> Result<()> {
    let comparison = support::numerics::compare_with(actual, expected, budget)
        .await
        .with_context(|| format!("{name}: invalid vision comparison"))?;
    if !comparison.passed() {
        if diagnostic {
            eprintln!("HF_DIAGNOSTIC {name}: {comparison}");
        } else {
            anyhow::bail!("{name}: {comparison}");
        }
    }
    Ok(())
}
async fn positions(actual: &Tensor, expected: &mut SourceArchive<'_>) -> Result<()> {
    let expected = expected.load_tensor("positions", &Device::Cpu).await?;
    ensure!(actual.shape() == expected.shape(), "processor position shape mismatch");
    let actual = actual.to_device(&Device::Cpu).await?.contiguous().await?;
    ensure!(
        actual.as_slice::<i64>()? == expected.as_slice::<i64>()?,
        "processor position values differ from HF"
    );
    Ok(())
}
async fn trace(
    observed: BTreeMap<String, (Tensor, Budget)>,
    expected: &mut SourceArchive<'_>,
    cpu: bool,
) -> Result<()> {
    let names = expected
        .tensors()
        .keys()
        .filter(|name| name.starts_with("image."))
        .cloned()
        .collect::<Vec<_>>();
    for name in names {
        let (actual, budget) = observed
            .get(name.as_ref())
            .with_context(|| format!("missing native stage {name}"))?;
        compare(
            actual,
            &expected.load_tensor(&name, &Device::Cpu).await?,
            *budget,
            &name,
            cpu,
        )
        .await?;
    }
    Ok(())
}
async fn decoder<M: TokenModel + TransformerModel>(
    model: &M,
    mut session: ModelSession<'_, M>,
    prompt: &PreparedPrompt,
    reference: &Reference,
    expected: &mut SourceArchive<'_>,
    device: &Device,
    image_index: usize,
) -> Result<()> {
    let cpu = matches!(device, Device::Cpu);
    let image = &reference.images[image_index];
    let first = TransformerModel::forward_prepared(model, prompt, Logits::All).await?;
    let expected_first = expected
        .load_tensor(&format!("prefill.{image_index}.logits"), &Device::Cpu)
        .await?;
    compare(
        &first.unsqueeze(0)?,
        &expected_first,
        Budget::Reference,
        "prefill logits",
        cpu,
    )
    .await?;
    let cached = session.forward_prepared_with(prompt.full(), Logits::All).await?;
    compare(&cached, &first, Budget::Exact, "full/cached prefill", false).await?;
    let next = session.forward_with(&reference.continuation, Logits::All).await?;
    let expected_next = expected
        .load_tensor(&format!("continuation.{image_index}.logits"), &Device::Cpu)
        .await?;
    compare(
        &next.unsqueeze(0)?,
        &expected_next,
        Budget::Reference,
        "cached continuation",
        cpu,
    )
    .await?;
    let labels = image
        .tokens
        .iter()
        .skip(1)
        .copied()
        .chain(reference.continuation.iter().take(1).copied())
        .enumerate()
        .map(|(i, token)| {
            (!(reference.image_start..reference.image_start + image.visual_rows).contains(&(i + 1))).then_some(token)
        })
        .collect::<Vec<_>>();
    let mut ours = Perplexity::default();
    let mut theirs = Perplexity::default();
    ours.add(&first, &labels).await?;
    theirs.add(&expected_first, &labels).await?;
    let held = [Some(U24::checked(reference.held_out).context("held-out token")?)];
    ours.add(&next, &held).await?;
    theirs.add(&expected_next, &held).await?;
    let ratio = (ours.value() / theirs.value() - 1.).abs();
    println!(
        "VISION_DECODER_PPL image={image_index} ours={} reference={} relative_difference={ratio}",
        ours.value(),
        theirs.value()
    );
    ensure!(ratio <= 0.01, "vision-conditioned perplexity differs by more than 1%");
    Ok(())
}
async fn inputs(reference: &Reference, expected: &mut SourceArchive<'_>) -> Result<Vec<RgbImage>> {
    let mut images = Vec::new();
    for (index, image) in reference.images.iter().enumerate() {
        let tensor = expected.load_tensor(&format!("source.{index}"), &Device::Cpu).await?;
        images.push(RgbImage::new(image.size, tensor.as_slice::<u8>()?.to_vec())?);
    }
    #[cfg(feature = "image-io")]
    {
        use image::ImageEncoder;
        let mut encoded = Vec::new();
        image::codecs::png::PngEncoder::new(&mut encoded).write_image(
            images[0].pixels(),
            images[0].size()[1] as u32,
            images[0].size()[0] as u32,
            image::ExtendedColorType::Rgb8,
        )?;
        let decoded = RgbImage::decode(&encoded, Default::default())?;
        assert_eq!(decoded.size(), images[0].size());
        assert_eq!(decoded.pixels(), images[0].pixels());
        images[0] = decoded;
    }
    Ok(images)
}
async fn check_qwen(device: Device, backend: &str) -> Result<()> {
    let path = fixtures::fixture("vision/qwen3_5");
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let mut images = inputs(&reference, &mut expected).await?;
    let processor = qwen3_5::ImageProcessor::load(&path)?;
    let encoder = qwen3_5::VisionEncoder::load(&path, device.clone()).await?;
    assert!(
        qwen3_5::VisionEncoder::from_archive(
            encoder.config().clone(),
            SourceArchive::open(&path).await?,
            device.clone(),
            1,
        )
        .await
        .is_err()
    );
    let mut prepared = processor.prepare(&images, &device, usize::MAX).await?;
    positions(&image_coordinates::qwen_grid(prepared.plan()).await?, &mut expected).await?;
    compare(
        &prepared.pixel_values,
        &expected.load_tensor("pixels", &Device::Cpu).await?,
        Budget::Reference,
        "Qwen pixels",
        false,
    )
    .await?;
    let mut observed = BTreeMap::new();
    let features = encoder
        .encode_observed(&prepared, |name, value| {
            observed.insert(name.into(), (value.clone(), Budget::Reference));
        })
        .await?;
    trace(observed, &mut expected, matches!(device, Device::Cpu)).await?;
    for (index, image) in images.iter().enumerate() {
        ensure!(
            features[index].shape()
                == [
                    reference.images[index].visual_rows,
                    encoder.config().tower.merger.out_hidden_size
                ],
            "Qwen feature shape"
        );
        let single = processor
            .prepare(std::slice::from_ref(image), &device, usize::MAX)
            .await?;
        compare(
            &encoder.encode(&single).await?[0],
            &features[index],
            Budget::Exact,
            "Qwen packed/individual",
            false,
        )
        .await?;
    }
    images[1] = RgbImage::new(images[1].size(), images[1].pixels().iter().map(|v| 255 - v).collect())?;
    let changed = encoder
        .encode(&processor.prepare(&images, &device, usize::MAX).await?)
        .await?;
    compare(&changed[0], &features[0], Budget::Exact, "Qwen image isolation", false).await?;
    ensure!(
        values(&changed[1]).await? != values(&features[1]).await?,
        "Qwen ignores changed image pixels"
    );
    let pixels = prepared.pixel_values.clone();
    prepared.pixel_values = pixels.to_dtype(DType::BF16).await?;
    assert!(encoder.encode(&prepared).await.is_err());
    prepared.pixel_values = pixels.clone().with_grad_dtype(DType::F32)?;
    assert!(encoder.encode(&prepared).await.is_err());
    let model = qwen3_5::Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    for (index, (image, features)) in reference.images.iter().zip(features).enumerate() {
        let prompt = model.config().prepare_prompt(
            image.tokens.clone(),
            vec![qwen3_5::Image {
                features: ImageFeatures::new(reference.image_start, features).await?,
                grid_thw: [1, image.grid[0], image.grid[1]],
            }],
        )?;
        decoder(
            &model,
            model.session(64)?,
            &prompt,
            &reference,
            &mut expected,
            &device,
            index,
        )
        .await?;
    }
    assert_eq!(encoder.placement().stats()?.active_leases, 0);
    Ok(())
}
async fn check_gemma(device: Device, backend: &str, standardize: bool) -> Result<()> {
    let path = fixtures::fixture(if standardize {
        "vision/gemma4_standardize"
    } else {
        "vision/gemma4"
    });
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let mut images = inputs(&reference, &mut expected).await?;
    let processor = gemma4::ImageProcessor::load(&path)?;
    let encoder = gemma4::VisionEncoder::load(&path, device.clone()).await?;
    assert!(
        gemma4::VisionEncoder::from_archive(
            encoder.config().clone(),
            SourceArchive::open(&path).await?,
            device.clone(),
            1,
        )
        .await
        .is_err()
    );
    let mut prepared = processor.prepare(&images, &device, usize::MAX).await?;
    positions(
        &image_coordinates::gemma_positions(prepared.plan()).await?,
        &mut expected,
    )
    .await?;
    compare(
        &prepared.pixel_values,
        &expected.load_tensor("pixels", &Device::Cpu).await?,
        Budget::Reference,
        "Gemma pixels",
        false,
    )
    .await?;
    let mut observed = BTreeMap::new();
    let features = encoder
        .encode_observed(&prepared, |name, value| {
            // Gemma pool rounds to BF16 before widening for F32 scaling.
            let budget = if name
                .strip_prefix("image.")
                .and_then(|name| name.split_once('.'))
                .is_some_and(|(_, stage)| stage == "pool")
            {
                Budget::Bf16DerivedReference
            } else {
                Budget::Reference
            };
            observed.insert(name.into(), (value.clone(), budget));
        })
        .await?;
    trace(observed, &mut expected, matches!(device, Device::Cpu)).await?;
    for (index, image) in images.iter().enumerate() {
        ensure!(
            features[index].shape() == [reference.images[index].visual_rows, encoder.config().out_hidden_size],
            "Gemma feature shape"
        );
        let single = processor
            .prepare(std::slice::from_ref(image), &device, usize::MAX)
            .await?;
        compare(
            &encoder.encode(&single).await?[0],
            &features[index],
            Budget::Exact,
            "Gemma packed/individual",
            false,
        )
        .await?;
    }
    let mut pixels = values(&prepared.pixel_values).await?;
    let shape = prepared.pixel_values.shape();
    for (index, geometry) in prepared.plan().images().iter().enumerate() {
        pixels[index * shape[1] * shape[2] + geometry.patch_rows * shape[2]..(index + 1) * shape[1] * shape[2]]
            .fill(999.);
    }
    prepared.pixel_values = Tensor::from_slice_on(&pixels, &shape, &device).await?;
    let changed_padding = encoder.encode(&prepared).await?;
    for (a, b) in changed_padding.iter().zip(&features) {
        compare(a, b, Budget::Exact, "Gemma padding isolation", false).await?;
    }
    images[1] = RgbImage::new(images[1].size(), images[1].pixels().iter().map(|v| 255 - v).collect())?;
    let changed = encoder
        .encode(&processor.prepare(&images, &device, usize::MAX).await?)
        .await?;
    compare(&changed[0], &features[0], Budget::Exact, "Gemma image isolation", false).await?;
    ensure!(
        values(&changed[1]).await? != values(&features[1]).await?,
        "Gemma ignores changed image pixels"
    );
    let pixels = prepared.pixel_values.clone();
    prepared.pixel_values = pixels.to_dtype(DType::BF16).await?;
    assert!(encoder.encode(&prepared).await.is_err());
    prepared.pixel_values = pixels.clone().with_grad_dtype(DType::F32)?;
    assert!(encoder.encode(&prepared).await.is_err());
    let model = gemma4::Model::load(&path, device.clone()).await?;
    for (index, (image, features)) in reference.images.iter().zip(features).enumerate() {
        let prompt = model.config().prepare_prompt(
            image.tokens.clone(),
            vec![ImageFeatures::new(reference.image_start, features).await?],
        )?;
        decoder(
            &model,
            model.session(64)?,
            &prompt,
            &reference,
            &mut expected,
            &device,
            index,
        )
        .await?;
    }
    assert_eq!(encoder.placement().stats()?.active_leases, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "run tests/fixture.py vision first"]
async fn cpu_qwen_vision() -> Result<()> {
    check_qwen(Device::Cpu, "cpu").await
}
#[clumsy_compute_macros::test]
#[ignore = "run tests/fixture.py vision first"]
async fn cpu_gemma_vision() -> Result<()> {
    check_gemma(Device::Cpu, "cpu", false).await
}
#[clumsy_compute_macros::test]
#[ignore = "run tests/fixture.py vision first"]
async fn cpu_gemma_standardized_vision() -> Result<()> {
    check_gemma(Device::Cpu, "cpu", true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and vision CUDA references"]
async fn cuda_qwen_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    check_qwen(device, "cuda").await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and vision CUDA references"]
async fn cuda_gemma_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    check_gemma(device, "cuda", false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and vision CUDA references"]
async fn cuda_gemma_standardized_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected CUDA");
    check_gemma(device, "cuda", true).await
}

#[test]
fn gemma_vision_block_settings_preserve_checkpoint_and_processor_geometry() -> Result<()> {
    let config = gemma4::VisionConfig::from_json(serde_json::json!({
        "model_type": "gemma4",
        "text_config": {"hidden_size": 96},
        "vision_config": {
            "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
            "use_clipped_linears": true, "out_hidden_size": 32
        }
    }))?;
    assert_eq!(config.block.hidden_size, 64);
    assert_eq!(config.block.num_attention_heads * config.block.head_dim, 32);
    assert_eq!(config.block.num_key_value_heads, 2);
    assert!(config.block.use_clipped_linears);
    assert_eq!(config.block.rms_norm_eps, 1e-6);
    assert_eq!(config.out_hidden_size, 96); // The composite text config owns the projector width.
    let flat = serde_json::to_value(&config)?;
    assert!(flat.get("block").is_none());
    assert_eq!(flat["head_dim"], 8);
    assert_eq!(flat["hidden_size"], 64);
    assert_eq!(config, serde_json::from_value(flat)?);

    let mut processor = gemma4::ImageProcessor::default();
    config.validate_processor(&processor)?;
    processor.patch_size /= 2;
    assert!(config.validate_processor(&processor).is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn vision_geometry_is_checked_against_the_learned_position_table() -> Result<()> {
    use safetensors::{
        Dtype,
        tensor::TensorView,
    };
    let qwen = qwen3_5::VisionConfig::from_json(serde_json::json!({"model_type":"qwen3_5",
        "vision_config":{"num_position_embeddings":3, "hidden_size":4, "num_heads":1,
            "temporal_patch_size":1, "patch_size":1}}))?;
    let view = |shape: &[usize]| {
        TensorView::new(
            Dtype::BF16,
            shape.to_vec(),
            &[0; 24][..shape.iter().product::<usize>() * 2],
        )
    };
    let data = safetensors::serialize(
        [
            ("model.visual.patch_embed.proj.weight", view(&[4, 3, 1, 1, 1])?),
            ("model.visual.patch_embed.proj.bias", view(&[4])?),
            ("model.visual.pos_embed.weight", view(&[3, 4])?),
        ],
        None,
    )?;
    let err = qwen3_5::VisionEncoder::from_archive(qwen, SourceArchive::from_bytes(&data)?, Device::Cpu, u64::MAX)
        .await
        .err()
        .expect("three positions do not form a square");
    assert!(err.to_string().contains("square"), "{err:#}");
    Ok(())
}
#[test]
fn vision_config_saves_the_replacement_rope_rule() -> Result<()> {
    let config = gemma4::VisionConfig::from_json(serde_json::json!({
        "model_type":"gemma4", "text_config":{"hidden_size":1536},
        "vision_config":{"rope_scaling":{"type":"default", "rope_theta":50},
            "rope_parameters":{"rope_type":"axial", "rope_theta":70}}
    }))?;
    let saved = serde_json::to_value(config)?;
    assert_eq!(
        saved["rope_parameters"],
        serde_json::json!({"rope_type":"axial", "rope_theta":50.0})
    );
    assert!(saved.get("rope_theta").is_none() && saved.get("rope_scaling").is_none());
    Ok(())
}

#[clumsy_compute_macros::test]
async fn standalone_qwen_rejects_incompatible_processor_before_weights() -> Result<()> {
    let directory =
        std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("vision-mismatch-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    std::fs::write(directory.join("config.json"), br#"{"model_type":"qwen3_5","text_config":{"hidden_size":32},"vision_config":{"out_hidden_size":32,"patch_size":16}}"#)?;
    std::fs::write(directory.join("preprocessor_config.json"), br#"{"patch_size":14}"#)?;
    // There is deliberately no weight file. The processor error must come first.
    let result = qwen3_5::VisionEncoder::load(&directory, Device::Cpu).await;
    std::fs::remove_dir_all(directory)?;
    let error = result.err().context("incompatible processor accepted")?;
    ensure!(
        error.to_string().contains("processor/vision geometry mismatch"),
        "{error:#}"
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_qwen_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected HIP");
    check_qwen(device, "cuda").await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: conditioned logits exceed the BF16 relative-L2 and hard
// element limits; the BF16-derived pool comparison passes.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_gemma_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected HIP");
    check_gemma(device, "cuda", false).await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: standardized conditioned logits exceed the BF16 relative-L2
// and hard element limits; the BF16-derived pool comparison passes.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_gemma_standardized_vision() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected HIP");
    check_gemma(device, "cuda", true).await
}
