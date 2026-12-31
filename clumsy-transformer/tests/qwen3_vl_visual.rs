//! Ordered-reference Qwen3-VL vision, DeepStack and Image 2.1 prompt contracts.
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
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    U24,
    image::RgbImage,
    progress::LoadProgress,
    qwen::{
        image2_1::{
            PromptProcessor,
            TextConditioner,
        },
        qwen3_5,
        qwen3_vl::{
            TextEncoder,
            vision::{
                ImageProcessor,
                VisionConfig,
                VisionEncoder,
                VisualFeatures,
            },
        },
    },
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
mod fixtures;
mod support;
use support::metrics::Perplexity;

fn small_config() -> serde_json::Value {
    serde_json::json!({
        "model_type":"qwen3_vl", "image_token_id":200,
        "text_config":{"hidden_size":64,"vocab_size":256,"num_hidden_layers":4},
        "vision_config":{"model_type":"qwen3_vl_vision","depth":3,
            "hidden_size":16,"intermediate_size":32,"num_heads":2,
            "out_hidden_size":64,"num_position_embeddings":16,
            "patch_size":2,"temporal_patch_size":2,"spatial_merge_size":2,
            "deepstack_visual_indexes":[0,1,2]}
    })
}
#[test]
fn vision_config_roundtrips_deepstack_metadata_without_building_a_tower() -> Result<()> {
    let config = VisionConfig::from_json(small_config())?;
    assert_eq!(config.tower.merger.out_hidden_size, 64);
    assert_eq!(&*config.tower.deepstack_visual_indexes, &[0, 1, 2]);
    let flat = serde_json::to_value(&config)?;
    assert_eq!(flat["hidden_size"], 16);
    assert_eq!(flat["spatial_merge_size"], 2);
    assert_eq!(flat["out_hidden_size"], 64);
    assert!(["tower", "block", "merger"].iter().all(|key| flat.get(key).is_none()));
    let roundtrip: VisionConfig = serde_json::from_value(flat)?;
    assert_eq!(roundtrip, config);
    for (key, value) in [
        ("deepstack_visual_indexes", serde_json::json!([0, 0, 2])),
        ("deepstack_visual_indexes", serde_json::json!([2, 1, 0])),
        ("deepstack_visual_indexes", serde_json::json!([0, 1, 3])),
        ("spatial_merge_size", serde_json::json!(0)),
        ("out_hidden_size", serde_json::json!(32)),
        ("model_type", serde_json::json!("qwen3_5_vision")),
    ] {
        let mut invalid = small_config();
        invalid["vision_config"][key] = value;
        let carried = VisionConfig::from_json(invalid.clone())?;
        assert_eq!(
            serde_json::to_value(carried)?[key],
            invalid["vision_config"][key],
            "{key}"
        );
    }
    let mut invalid = small_config();
    invalid["text_config"]["num_hidden_layers"] = 2.into();
    VisionConfig::from_json(invalid)?;
    let mut invalid = small_config();
    invalid["image_token_id"] = 256.into();
    assert_eq!(VisionConfig::from_json(invalid)?.image_token_id, 256);
    // Transformers' Qwen3-VL vision default applies when the key is absent…
    let mut stock = small_config();
    let vision = stock["vision_config"].as_object_mut().unwrap();
    vision.remove("deepstack_visual_indexes");
    vision.insert("depth".into(), 27.into());
    assert_eq!(
        &*VisionConfig::from_json(stock)?.tower.deepstack_visual_indexes,
        &[8, 16, 24]
    );
    // The same default is carried on a three-block config; building the tower
    // is what checks whether the selected blocks exist.
    let mut shallow = small_config();
    shallow["vision_config"]
        .as_object_mut()
        .unwrap()
        .remove("deepstack_visual_indexes");
    assert_eq!(
        &*VisionConfig::from_json(shallow)?.tower.deepstack_visual_indexes,
        &[8, 16, 24]
    );
    let mut qwen35 = small_config();
    qwen35["model_type"] = "qwen3_5".into();
    qwen35["vision_config"]["model_type"] = "qwen3_5_vision".into();
    assert_eq!(
        &*qwen3_5::VisionConfig::from_json(qwen35.clone())?
            .tower
            .deepstack_visual_indexes,
        &[0, 1, 2]
    );
    let fields = qwen35["vision_config"].as_object_mut().unwrap();
    fields.remove("deepstack_visual_indexes");
    fields.remove("model_type");
    fields.remove("num_heads");
    fields.insert("hidden_size".into(), 64.into());
    let config35 = qwen3_5::VisionConfig::from_json(qwen35)?;
    assert_eq!(config35.model_type.as_ref(), "qwen3_5_vision");
    assert_eq!(config35.tower.block.num_heads, 16);
    let flat = serde_json::to_value(&config35)?;
    assert_eq!(flat["hidden_size"], 64);
    assert_eq!(flat["out_hidden_size"], 64);
    assert_eq!(config35, serde_json::from_value(flat)?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn projected_visual_features_reject_invalid_geometry_and_representation() -> Result<()> {
    let config = VisionConfig::from_json(small_config())?;
    let f32 = Tensor::from_slice_on(&[0f32; 6 * 64], &[6, 64], &Device::Cpu).await?;
    let bf16 = f32.to_dtype(DType::BF16).await?;
    let stack = || vec![bf16.clone(); 3].into_boxed_slice();
    let valid = VisualFeatures::new(&config, bf16.clone(), stack(), [1, 4, 6])?;
    assert_eq!(valid.grid_thw(), [1, 4, 6]);
    assert_eq!(valid.spatial_merge_size(), 2);
    assert_eq!(valid.image_token_id(), 200);
    assert_eq!(valid.deepstack().len(), 3);
    let mut projected = config.clone();
    projected.tower.block.num_heads = 0;
    VisualFeatures::new(&projected, bf16.clone(), stack(), [1, 4, 6])?;
    projected.tower.merger.spatial_merge_size = 0;
    assert!(VisualFeatures::new(&projected, bf16.clone(), stack(), [1, 4, 6]).is_err());
    for grid in [[2, 4, 6], [1, 3, 8], [1, 0, 6], [1, 4, 4]] {
        assert!(VisualFeatures::new(&config, bf16.clone(), stack(), grid).is_err());
    }
    assert!(VisualFeatures::new(&config, f32, stack(), [1, 4, 6]).is_err());
    assert!(VisualFeatures::new(&config, bf16.clone(), vec![bf16.clone(); 2].into(), [1, 4, 6]).is_err());
    assert!(VisualFeatures::new(&config, bf16.narrow(1, 0, 32)?, stack(), [1, 4, 6]).is_err());
    Ok(())
}

#[derive(Deserialize)]
struct Case {
    name: String,
    size: [usize; 2],
    prompt: String,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    system_tokens: usize,
    image_rows: [usize; 2],
    grid: [usize; 3],
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct MultiCase {
    name: String,
    sizes: Vec<[usize; 2]>,
    prompt: String,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    system_tokens: usize,
    image_ranges: Vec<[usize; 2]>,
    grids: Vec<[usize; 3]>,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
    multi_cases: Vec<MultiCase>,
    #[serde(deserialize_with = "support::tokens")]
    text_tokens: Vec<U24>,
}
fn fixture() -> PathBuf {
    fixtures::fixture("qwen3_vl_visual")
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
async fn compare(actual: &Tensor, expected: &Tensor, name: &str, strict: bool) -> Result<()> {
    let comparison = support::numerics::compare(actual, expected)
        .await
        .with_context(|| format!("{name}: invalid reference comparison"))?;
    println!(
        "HF_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: HF reference budget exceeded: {comparison}"
    );
    Ok(())
}
async fn reference(device: Device, backend: &str, strict: bool) -> Result<()> {
    let directory = fixture();
    let config_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(directory.join("text_encoder/config.json"))?)?;
    let config = VisionConfig::from_json(config_json.clone())?;
    let processor = ImageProcessor::load(directory.join("processor"))?;
    config.validate_processor(&processor)?;
    let reference: Reference = serde_json::from_slice(&std::fs::read(
        directory.join(format!("reference-bf16-{backend}.json")),
    )?)?;
    let mut expected = SourceArchive::open(directory.join(&reference.tensor_file)).await?;
    let visual = VisionEncoder::load(
        directory.join("text_encoder"),
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let members = visual
        .placement()
        .groups()?
        .into_iter()
        .flat_map(|g| g.members)
        .collect::<Vec<_>>();
    ensure!(
        members.len() == 3 + config.tower.depth * 12 + 6 + config.tower.deepstack_visual_indexes.len() * 6,
        "vision declaration omitted or acquired extra weights"
    );
    ensure!(
        members.iter().all(|name| name.starts_with("model.visual.")),
        "vision acquired language weights"
    );
    let mut features = Vec::new();
    for case in &reference.cases {
        let source = expected
            .load_tensor(&format!("{}.source", case.name), &Device::Cpu)
            .await?;
        let image = RgbImage::new(case.size, source.as_slice::<u8>()?.to_vec())?;
        let mut pixels = processor.prepare(&[image], &device, usize::MAX).await?;
        compare(
            &pixels.pixel_values,
            &expected.load_tensor(&format!("{}.pixels", case.name), &device).await?,
            "processor pixels",
            true,
        )
        .await?;
        let [h, w] = pixels.plan().images()[0].patch_grid;
        assert_eq!([1, h, w], case.grid);
        let valid = pixels.pixel_values.clone();
        pixels.pixel_values = valid.to_dtype(DType::BF16).await?;
        let before = visual.placement().stats()?.outer_acquisitions;
        assert!(visual.encode(&pixels).await.is_err());
        pixels.pixel_values = valid;
        assert_eq!(visual.placement().stats()?.outer_acquisitions, before);
        let mut observed = BTreeMap::new();
        let output = visual
            .encode_observed(&pixels, |name, tensor| {
                observed.insert(name.to_owned(), tensor.clone());
            })
            .await?;
        assert_eq!(output.grid_thw(), case.grid);
        assert_eq!(output.deepstack().len(), 3);
        features.push((output, observed));
    }
    assert_eq!(reference.multi_cases.len(), 2);
    assert_eq!(
        reference.multi_cases[0].sizes,
        reference.multi_cases[1].sizes.iter().rev().copied().collect::<Vec<_>>()
    );
    let mut multiple_features = Vec::new();
    for case in &reference.multi_cases {
        assert_eq!(case.sizes.len(), 2);
        assert_eq!(case.grids.len(), 2);
        assert_eq!(case.image_ranges.len(), 2);
        assert_ne!(
            case.image_ranges[0][1] - case.image_ranges[0][0],
            case.image_ranges[1][1] - case.image_ranges[1][0]
        );
        let mut images = Vec::new();
        for (index, &size) in case.sizes.iter().enumerate() {
            let source = expected
                .load_tensor(&format!("{}.source.{index}", case.name), &Device::Cpu)
                .await?;
            images.push(RgbImage::new(size, source.as_slice::<u8>()?.to_vec())?);
        }
        let mut pixels = processor.prepare(&images, &device, usize::MAX).await?;
        compare(
            &pixels.pixel_values,
            &expected.load_tensor(&format!("{}.pixels", case.name), &device).await?,
            "ordered processor pixels",
            true,
        )
        .await?;
        assert!(
            pixels
                .plan()
                .images()
                .iter()
                .map(|g| [1, g.patch_grid[0], g.patch_grid[1]])
                .eq(case.grids.iter().copied())
        );
        let before = visual.placement().stats()?.outer_acquisitions;
        assert!(visual.encode(&pixels).await.is_err());
        let valid = pixels.pixel_values.clone();
        pixels.pixel_values = valid.to_dtype(DType::BF16).await?;
        assert!(visual.encode_images(&pixels).await.is_err());
        pixels.pixel_values = valid;
        assert_eq!(visual.placement().stats()?.outer_acquisitions, before);
        let mut observed = BTreeMap::new();
        let output = visual
            .encode_images_observed(&pixels, |name, tensor| {
                observed.insert(name.to_owned(), tensor.clone());
            })
            .await?;
        assert_eq!(output.len(), case.grids.len());
        for (image, &grid) in output.iter().zip(&case.grids) {
            assert_eq!(image.grid_thw(), grid);
            assert_eq!(image.deepstack().len(), 3);
        }
        multiple_features.push((output, observed));
    }
    drop(visual);
    let encoder = TextEncoder::load(directory.join("text_encoder"), device.clone()).await?;
    let conditioner = TextConditioner::new(encoder, PromptProcessor::load(directory.join("processor"))?);
    let norm = expected.load_tensor("final_norm_weight", &device).await?;
    let lm_head = expected.load_tensor("lm_head_weight", &device).await?;
    for (case, (features, mut observed)) in reference.cases.iter().zip(features) {
        let range = case.image_rows[0]..case.image_rows[1];
        let prepared = conditioner
            .processor()
            .prepare_images(&case.prompt, 256, &[range.len()])?;
        assert_eq!(prepared.tokens(), case.tokens);
        assert_eq!(prepared.system_tokens(), case.system_tokens);
        assert_eq!(prepared.image_ranges(), std::slice::from_ref(&range));
        assert!(
            conditioner
                .processor()
                .prepare_images(&case.prompt, case.tokens.len() - 1, &[range.len()])
                .is_err()
        );
        for invalid_prompt in ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"] {
            assert!(
                conditioner
                    .processor()
                    .prepare_images(invalid_prompt, 256, &[range.len()])
                    .is_err()
            );
        }
        assert!(conditioner.processor().prepare_images("", 256, &[0]).is_err());
        let before = conditioner.encoder().placement().stats()?.outer_acquisitions;
        for invalid in [0..0, range.start + 1..range.end + 1, range.start..case.tokens.len() + 1] {
            assert!(
                conditioner
                    .encoder()
                    .encode_visuals(
                        &case.tokens,
                        std::slice::from_ref(&(invalid)),
                        std::slice::from_ref(&features)
                    )
                    .await
                    .is_err()
            );
        }
        let mut invalid = case.tokens.clone();
        invalid[range.start] = U24::new(1);
        assert!(
            conditioner
                .encoder()
                .encode_visuals(
                    &invalid,
                    std::slice::from_ref(&(range.clone())),
                    std::slice::from_ref(&features)
                )
                .await
                .is_err()
        );
        assert_eq!(conditioner.encoder().placement().stats()?.outer_acquisitions, before);
        let full = conditioner
            .encoder()
            .encode_visuals_observed(
                &case.tokens,
                std::slice::from_ref(&(range.clone())),
                std::slice::from_ref(&features),
                |name, tensor| {
                    observed.insert(name.to_owned(), tensor.clone());
                },
            )
            .await?;
        for name in &case.trace {
            let local = name
                .strip_prefix(&format!("{}.", case.name))
                .context("reference trace prefix")?;
            compare(
                observed
                    .get(local)
                    .with_context(|| format!("missing native trace {local}"))?,
                &expected.load_tensor(name, &device).await?,
                name,
                strict,
            )
            .await?;
        }
        compare(
            &full,
            &expected
                .load_tensor(&format!("{}.pre_norm", case.name), &device)
                .await?,
            "pre_norm",
            strict,
        )
        .await?;
        let conditioning = conditioner
            .encode_images(&case.prompt, 256, std::slice::from_ref(&features))
            .await?;
        assert_eq!(
            conditioning.image_ranges(),
            std::slice::from_ref(&(range.start - case.system_tokens..range.end - case.system_tokens))
        );
        assert_eq!(conditioning.tokens(), &case.tokens[case.system_tokens..]);
        compare(
            conditioning.hidden_states(),
            &expected
                .load_tensor(&format!("{}.conditioning", case.name), &device)
                .await?,
            "conditioning",
            strict,
        )
        .await?;
        let retained = full.narrow(0, case.system_tokens, conditioning.tokens().len())?;
        assert_eq!(values(conditioning.hidden_states()).await?, values(&retained).await?);
        let normalized = clumsy_nn::normalization::rms_norm(
            &full,
            &norm,
            f64::from(conditioner.encoder().config().layer.rms_norm_eps),
        )
        .await?;
        let logits = normalized.matmul(&lm_head.permute(&[1, 0])?, None).await?;
        let reference_logits = expected.load_tensor(&format!("{}.logits", case.name), &device).await?;
        compare(&logits, &reference_logits, "logits", strict).await?;
        let labels = case
            .tokens
            .iter()
            .skip(1)
            .enumerate()
            .map(|(i, &token)| (!range.contains(&(i + 1))).then_some(token))
            .chain(std::iter::once(None))
            .collect::<Vec<_>>();
        let (mut ours, mut theirs) = (Perplexity::default(), Perplexity::default());
        ours.add(&logits, &labels).await?;
        theirs.add(&reference_logits, &labels).await?;
        let relative = (ours.value() / theirs.value() - 1.).abs();
        println!(
            "QWEN3_VL_VISUAL_PPL {} ours={} reference={} relative_difference={relative}",
            case.name,
            ours.value(),
            theirs.value()
        );
        ensure!(relative <= 0.01, "joint visual/text perplexity differs by more than 1%");
        // The first injection must visibly alter the image rows while preserving
        // every text row at that exact boundary.
        let before = observed.get("layers.0").context("first decoder output")?;
        let after = observed.get("layers.0.deepstack").context("first DeepStack output")?;
        assert_eq!(
            values(&before.narrow(0, 0, range.start)?).await?,
            values(&after.narrow(0, 0, range.start)?).await?
        );
        assert_ne!(
            values(&before.narrow(0, range.start, range.len())?).await?,
            values(&after.narrow(0, range.start, range.len())?).await?
        );
    }
    let mut ordered_outputs = Vec::new();
    for (case, (features, mut observed)) in reference.multi_cases.iter().zip(multiple_features) {
        let ranges = case
            .image_ranges
            .iter()
            .map(|&[start, end]| start..end)
            .collect::<Vec<_>>();
        let visual_rows = ranges.iter().map(|range| range.len()).collect::<Vec<_>>();
        let prepared = conditioner
            .processor()
            .prepare_images(&case.prompt, 256, &visual_rows)?;
        assert_eq!(prepared.tokens(), case.tokens);
        assert_eq!(prepared.system_tokens(), case.system_tokens);
        assert_eq!(prepared.image_ranges(), ranges);
        assert!(
            conditioner
                .processor()
                .prepare_images(&case.prompt, case.tokens.len() - 1, &visual_rows)
                .is_err()
        );
        for rows in [vec![], vec![0, 6], vec![6, 0], vec![usize::MAX, 1]] {
            assert!(conditioner.processor().prepare_images("", 256, &rows).is_err());
        }
        for prompt in ["<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>"] {
            assert!(
                conditioner
                    .processor()
                    .prepare_images(prompt, 256, &visual_rows)
                    .is_err()
            );
        }
        let before = conditioner.encoder().placement().stats()?.outer_acquisitions;
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &[], &[])
                .await
                .is_err()
        );
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &ranges, &features[..1])
                .await
                .is_err()
        );
        assert!(conditioner.encode_images(&case.prompt, 256, &[]).await.is_err());
        for invalid in [
            vec![],
            vec![ranges[1].clone(), ranges[0].clone()],
            vec![ranges[0].start..ranges[0].start, ranges[1].clone()],
            vec![ranges[0].clone(), ranges[0].end - 1..ranges[1].end],
            vec![ranges[0].clone(), ranges[1].start..case.tokens.len() + 1],
            vec![ranges[0].start + 1..ranges[0].end, ranges[1].clone()],
        ] {
            assert!(
                conditioner
                    .encoder()
                    .encode_visuals(&case.tokens, &invalid, &features)
                    .await
                    .is_err()
            );
        }
        for (row, token) in [(0, features[0].image_token_id()), (ranges[0].start, 1)] {
            let mut invalid = case.tokens.clone();
            invalid[row] = U24::new(token);
            assert!(
                conditioner
                    .encoder()
                    .encode_visuals(&invalid, &ranges, &features)
                    .await
                    .is_err()
            );
        }
        let mut swapped = features.clone();
        swapped.swap(0, 1);
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &ranges, &swapped)
                .await
                .is_err()
        );
        let mut fewer_stacks = config_json.clone();
        fewer_stacks["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([0, 1]);
        let mut mismatched = features.clone();
        mismatched[1] = VisualFeatures::new(
            &VisionConfig::from_json(fewer_stacks)?,
            features[1].hidden_states().clone(),
            features[1].deepstack()[..2].into(),
            features[1].grid_thw(),
        )?;
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &ranges, &mismatched)
                .await
                .is_err()
        );
        let mut different_token = config_json.clone();
        different_token["image_token_id"] = (features[1].image_token_id() + 1).into();
        mismatched[1] = VisualFeatures::new(
            &VisionConfig::from_json(different_token)?,
            features[1].hidden_states().clone(),
            features[1].deepstack().into(),
            features[1].grid_thw(),
        )?;
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &ranges, &mismatched)
                .await
                .is_err()
        );
        let mut different_merge = config_json.clone();
        different_merge["vision_config"]["spatial_merge_size"] = 1.into();
        let [time, height, width] = features[1].grid_thw();
        let merge = features[1].spatial_merge_size();
        mismatched[1] = VisualFeatures::new(
            &VisionConfig::from_json(different_merge)?,
            features[1].hidden_states().clone(),
            features[1].deepstack().into(),
            [time, height / merge, width / merge],
        )?;
        assert!(
            conditioner
                .encoder()
                .encode_visuals(&case.tokens, &ranges, &mismatched)
                .await
                .is_err()
        );
        assert_eq!(conditioner.encoder().placement().stats()?.outer_acquisitions, before);
        let full = conditioner
            .encoder()
            .encode_visuals_observed(&case.tokens, &ranges, &features, |name, tensor| {
                observed.insert(name.to_owned(), tensor.clone());
            })
            .await?;
        for name in &case.trace {
            let local = name
                .strip_prefix(&format!("{}.", case.name))
                .context("reference trace prefix")?;
            compare(
                observed
                    .get(local)
                    .with_context(|| format!("missing native trace {local}"))?,
                &expected.load_tensor(name, &device).await?,
                name,
                strict,
            )
            .await?;
        }
        compare(
            &full,
            &expected
                .load_tensor(&format!("{}.pre_norm", case.name), &device)
                .await?,
            "multiple pre_norm",
            strict,
        )
        .await?;
        let conditioning = conditioner.encode_images(&case.prompt, 256, &features).await?;
        assert_eq!(
            conditioning.image_ranges(),
            ranges
                .iter()
                .map(|range| range.start - case.system_tokens..range.end - case.system_tokens)
                .collect::<Vec<_>>()
        );
        assert_eq!(conditioning.tokens(), &case.tokens[case.system_tokens..]);
        compare(
            conditioning.hidden_states(),
            &expected
                .load_tensor(&format!("{}.conditioning", case.name), &device)
                .await?,
            "multiple conditioning",
            strict,
        )
        .await?;
        let retained = full.narrow(0, case.system_tokens, conditioning.tokens().len())?;
        let retained_values = values(conditioning.hidden_states()).await?;
        assert_eq!(retained_values, values(&retained).await?);
        ordered_outputs.push(retained_values);
        let normalized = clumsy_nn::normalization::rms_norm(
            &full,
            &norm,
            f64::from(conditioner.encoder().config().layer.rms_norm_eps),
        )
        .await?;
        let logits = normalized.matmul(&lm_head.permute(&[1, 0])?, None).await?;
        let reference_logits = expected.load_tensor(&format!("{}.logits", case.name), &device).await?;
        compare(&logits, &reference_logits, "multiple logits", strict).await?;
        let labels = case
            .tokens
            .iter()
            .skip(1)
            .enumerate()
            .map(|(index, &token)| (!ranges.iter().any(|range| range.contains(&(index + 1)))).then_some(token))
            .chain(std::iter::once(None))
            .collect::<Vec<_>>();
        let (mut ours, mut theirs) = (Perplexity::default(), Perplexity::default());
        ours.add(&logits, &labels).await?;
        theirs.add(&reference_logits, &labels).await?;
        let relative = (ours.value() / theirs.value() - 1.).abs();
        println!(
            "QWEN3_VL_VISUAL_PPL {} ours={} reference={} relative_difference={relative}",
            case.name,
            ours.value(),
            theirs.value()
        );
        ensure!(relative <= 0.01, "joint visual/text perplexity differs by more than 1%");
        let fused = observed.get("visual_embeddings").context("visual embeddings")?;
        for (range, image) in ranges.iter().zip(&features) {
            assert_eq!(
                values(&fused.narrow(0, range.start, range.len())?).await?,
                values(image.hidden_states()).await?
            );
        }
        // Both image blocks change at the same DeepStack boundary. Every text
        // row, including the gap between images and the suffix, stays exact.
        let before = values(observed.get("layers.0").context("first decoder output")?).await?;
        let after = values(observed.get("layers.0.deepstack").context("first DeepStack output")?).await?;
        let width = conditioner.encoder().config().embedding.hidden_size;
        let mut cursor = 0;
        for range in &ranges {
            assert_eq!(
                before[cursor * width..range.start * width],
                after[cursor * width..range.start * width]
            );
            assert_ne!(
                before[range.start * width..range.end * width],
                after[range.start * width..range.end * width]
            );
            cursor = range.end;
        }
        assert_eq!(before[cursor * width..], after[cursor * width..]);
    }
    assert_ne!(
        ordered_outputs[0], ordered_outputs[1],
        "reversing reference order must change conditioning"
    );
    let text = conditioner.encoder().encode(&reference.text_tokens).await?;
    compare(
        &text,
        &expected.load_tensor("text.pre_norm", &device).await?,
        "unchanged text path",
        strict,
    )
    .await?;
    let text = conditioner.encode("A red cube.", 256).await?;
    assert!(text.image_ranges().is_empty());
    compare(
        text.hidden_states(),
        &expected.load_tensor("text.conditioning", &device).await?,
        "text conditioning",
        strict,
    )
    .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated qwen3_vl_visual HF fixtures"]
async fn cpu_qwen3_vl_visual_reference() -> Result<()> {
    reference(Device::Cpu, "cpu", false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated qwen3_vl_visual HF fixtures"]
async fn cuda_qwen3_vl_visual_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    reference(device, "cuda", true).await
}
#[clumsy_compute_macros::test]
#[ignore = "requires generated qwen3_vl_visual HF fixtures"]
async fn vision_weight_admission_rejects_before_acquiring_payload() -> Result<()> {
    let config = VisionConfig::from_json(serde_json::from_slice(&std::fs::read(
        fixture().join("text_encoder/config.json"),
    )?)?)?;
    let progress = LoadProgress::default();
    let result = VisionEncoder::from_archive(
        config,
        SourceArchive::open(fixture().join("text_encoder")).await?,
        Device::Cpu,
        ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(0),
                ..Default::default()
            },
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )
    .await;
    assert!(result.is_err());
    let snapshot = progress.snapshot();
    assert_eq!(snapshot.completed_groups, 0);
    assert!(snapshot.allocated_weight_bytes.values().all(|&bytes| bytes == 0));
    assert!(
        snapshot
            .memory_admission
            .as_ref()
            .is_some_and(|report| report.require().is_err())
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_qwen3_vl_visual_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    reference(device, "cuda", true).await
}
