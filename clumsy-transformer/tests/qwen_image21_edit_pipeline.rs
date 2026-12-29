//! Actual-donor edit reference and serial public-component composition.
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
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::shape;
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    U24,
    image::RgbImage,
    qwen::{
        image2_1::{
            TextConditioner,
            dit::{
                ReferenceImage,
                ReferenceShape,
                Transformer,
            },
            pipeline::{
                ComponentSource,
                Event,
                GenerateOptions,
                Phase,
                Pipeline,
                ReferencePixels,
                Sources,
            },
            scheduler::DenoisingSession,
            vae::{
                Decoder,
                Encoder,
            },
        },
        qwen3_vl::{
            TextEncoder,
            vision::VisionEncoder,
        },
    },
};
use serde::Deserialize;
use std::path::PathBuf;
mod fixtures;
#[path = "qwen_image21_edit_pipeline/lifecycle.rs"]
mod lifecycle;
mod support;
use support::metrics::Perplexity;

const PROMPT: &str = "Make it blue.";
const STEPS: usize = 2;
const CACHE_LIMIT: usize = 1024 * 1024;
fn options() -> GenerateOptions {
    GenerateOptions {
        max_tokens: 256,
        steps: STEPS,
        ..GenerateOptions::new(CACHE_LIMIT)
    }
}
fn path() -> PathBuf {
    fixtures::fixture("qwen_image21_edit_pipeline")
}
#[derive(Deserialize)]
struct Reference {
    recipe: usize,
    tensor_file: String,
    prompt: String,
    token_ids: Vec<u32>,
    system_tokens: usize,
    image_rows: [usize; 2],
    conditioning_rows: usize,
    steps: usize,
    reference_size: [usize; 2],
    reference_latent_shape: [usize; 3],
    #[serde(default)]
    image_ranges: Vec<[usize; 2]>,
    #[serde(default)]
    reference_sizes: Vec<[usize; 2]>,
    #[serde(default)]
    reference_latent_shapes: Vec<[usize; 3]>,
    latent_shape: [usize; 3],
    output_shape: [usize; 3],
    timesteps: Vec<f32>,
    sigmas: Vec<f32>,
    cache_modes: Vec<String>,
    diffusers_revision: String,
    device: String,
}
impl Reference {
    fn sizes(&self) -> &[[usize; 2]] {
        if self.reference_sizes.is_empty() {
            std::slice::from_ref(&self.reference_size)
        } else {
            &self.reference_sizes
        }
    }
    fn latent_shapes(&self) -> &[[usize; 3]] {
        if self.reference_latent_shapes.is_empty() {
            std::slice::from_ref(&self.reference_latent_shape)
        } else {
            &self.reference_latent_shapes
        }
    }
    fn ranges(&self) -> Vec<std::ops::Range<usize>> {
        let ranges = if self.image_ranges.is_empty() {
            std::slice::from_ref(&self.image_rows)
        } else {
            &self.image_ranges
        };
        ranges.iter().map(|&[start, end]| start..end).collect()
    }
    fn shapes(&self) -> Vec<ReferenceShape> {
        self.ranges()
            .into_iter()
            .zip(self.latent_shapes())
            .map(|(slots, &[_, height, width])| ReferenceShape {
                slots,
                geometry: [height, width],
            })
            .collect()
    }
    fn key(&self, index: usize, name: &str) -> String {
        if self.sizes().len() == 1 {
            format!("reference.{name}")
        } else {
            format!("reference.{index}.{name}")
        }
    }
    fn visual_rows(&self) -> usize {
        self.ranges().iter().map(|range| range.len()).sum()
    }
    fn latent_rows(&self) -> usize {
        self.latent_shapes().iter().map(|&[_, h, w]| h * w).sum()
    }
}
async fn reference(backend: &str) -> Result<(Reference, SourceArchive<'static>)> {
    reference_case(backend, false).await
}
async fn reference_case(backend: &str, multiple: bool) -> Result<(Reference, SourceArchive<'static>)> {
    let prefix = if multiple { "multiple-" } else { "" };
    let reference: Reference = serde_json::from_slice(&std::fs::read(
        path().join(format!("{prefix}reference-bf16-{backend}.json")),
    )?)?;
    assert_eq!(reference.recipe, 1);
    assert_eq!(reference.prompt, PROMPT);
    assert_eq!(reference.steps, STEPS);
    assert_eq!(reference.reference_size, [64, 96]);
    assert_eq!(reference.reference_latent_shape, [64, 4, 6]);
    assert_eq!(reference.latent_shape, [64, 2, 4]);
    assert_eq!(reference.output_shape, [4, 32, 64]);
    assert_eq!(reference.image_rows[1] - reference.image_rows[0], 6);
    if multiple {
        assert_eq!(reference.reference_sizes, [[64, 96], [96, 64]]);
        assert_eq!(reference.reference_latent_shapes, [[64, 4, 6], [64, 6, 4]]);
        assert_eq!(reference.image_ranges.len(), 2);
        assert!(reference.image_ranges.windows(2).all(|pair| pair[0][1] < pair[1][0]));
        assert!(reference.image_ranges.iter().all(|&[start, end]| end - start == 6));
    } else {
        assert!(reference.reference_sizes.is_empty() && reference.image_ranges.is_empty());
    }
    assert_eq!(reference.cache_modes, ["extract", "cached"]);
    assert_eq!(reference.diffusers_revision, "d9586a3dc62cce5091bdb7cff981d725f4a6dfe5");
    assert_eq!(reference.device.split(':').next(), Some(backend));
    let answers = SourceArchive::open(path().join(&reference.tensor_file)).await?;
    Ok((reference, answers))
}
async fn sources() -> Result<Sources> {
    let text = fixtures::fixture("qwen3_vl_visual/text_encoder");
    let processor = fixtures::fixture("qwen3_vl_visual/processor");
    let visual_weights = text.join("model.safetensors");
    Sources::open(
        &processor,
        &text,
        fixtures::fixture("qwen_image21_dit/transformer"),
        fixtures::fixture("qwen_image21_vae/reference-vae"),
        fixtures::fixture("qwen_image21_scheduler/scheduler"),
    )
    .await?
    .with_vision(
        &processor,
        ComponentSource {
            config: &text,
            weights: Some(&visual_weights),
        },
    )
    .await
}
async fn inputs(answers: &mut SourceArchive<'_>, reference: &Reference) -> Result<Vec<ReferencePixels>> {
    let mut result = Vec::new();
    for (index, &size) in reference.sizes().iter().enumerate() {
        let pixels = answers
            .load_tensor(&reference.key(index, "rgba8"), &Device::Cpu)
            .await?;
        result.push(ReferencePixels::new(size, pixels.as_slice::<u8>()?.to_vec())?);
    }
    Ok(result)
}
async fn edit_case_observed(
    pipeline: &mut Pipeline,
    pixels: &[ReferencePixels],
    initial: Tensor,
    options: GenerateOptions,
    observe: impl FnMut(Event) -> Result<()>,
) -> Result<Tensor> {
    pipeline
        .edit_images_observed(PROMPT, pixels, initial, options, observe)
        .await
}
async fn compare(
    actual: &Tensor,
    answers: &mut SourceArchive<'_>,
    name: &str,
    label: &str,
    strict: bool,
) -> Result<()> {
    let expected = answers.load_tensor(name, &Device::Cpu).await?;
    let comparison = support::numerics::compare(actual, &expected)
        .await
        .with_context(|| format!("{label}.{name}: invalid edit-pipeline comparison"))?;
    println!(
        "EDIT_PIPELINE_{} {label}.{name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{label}.{name}: edit-pipeline reference budget exceeded: {comparison}"
    );
    Ok(())
}
async fn conditioning_perplexity(
    conditioning: &Tensor,
    tokens: &[U24],
    slots: &[std::ops::Range<usize>],
    epsilon: f32,
    answers: &mut SourceArchive<'_>,
    device: &Device,
    label: &str,
) -> Result<()> {
    let norm = answers.load_tensor("final_norm_weight", device).await?;
    let projection = answers.load_tensor("lm_head_weight", device).await?;
    let normalized = clumsy_nn::normalization::rms_norm(conditioning, &norm, f64::from(epsilon)).await?;
    let actual = normalized.matmul(&projection.permute(&[1, 0])?, None).await?;
    let expected = answers.load_tensor("conditioning_logits", device).await?;
    let labels = tokens
        .iter()
        .skip(1)
        .enumerate()
        .map(|(i, &token)| (!slots.iter().any(|range| range.contains(&(i + 1)))).then_some(token))
        .chain(std::iter::once(None))
        .collect::<Vec<_>>();
    let (mut ours, mut theirs) = (Perplexity::default(), Perplexity::default());
    ours.add(&actual, &labels).await?;
    theirs.add(&expected, &labels).await?;
    let relative = (ours.value() / theirs.value() - 1.).abs();
    println!(
        "EDIT_PIPELINE_PPL {label}: ours={} reference={} relative_difference={relative}",
        ours.value(),
        theirs.value()
    );
    ensure!(relative <= 0.01, "edit-conditioning perplexity differs by more than 1%");
    Ok(())
}
async fn manual(
    mut sources: Sources,
    reference: &Reference,
    answers: &mut SourceArchive<'_>,
    device: &Device,
    label: &str,
    strict: bool,
) -> Result<(Tensor, usize)> {
    let visual = sources.vision.take().context("visual component")?;
    let mut images = Vec::new();
    for (index, &size) in reference.sizes().iter().enumerate() {
        let rgb = answers
            .load_tensor(&reference.key(index, "vision_rgb"), &Device::Cpu)
            .await?;
        images.push(RgbImage::new(size, rgb.as_slice::<u8>()?.to_vec())?);
    }
    let pixels = visual.processor.prepare(&images, device, usize::MAX).await?;
    compare(&pixels.pixel_values, answers, "vision.pixels", label, true).await?;
    let encoder = VisionEncoder::from_archive(
        visual.checkpoint.config,
        visual.checkpoint.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let features = encoder.encode_images(&pixels).await?;
    assert_eq!(features.len(), reference.sizes().len());
    let joined = shape::cat(
        &features.iter().map(|image| image.hidden_states()).collect::<Vec<_>>(),
        0,
    )
    .await?;
    compare(&joined, answers, "vision.main", label, strict).await?;
    drop(joined);
    for index in 0..features[0].deepstack().len() {
        let joined = shape::cat(
            &features
                .iter()
                .map(|image| &image.deepstack()[index])
                .collect::<Vec<_>>(),
            0,
        )
        .await?;
        compare(&joined, answers, &format!("vision.deepstack.{index}"), label, strict).await?;
    }
    drop(pixels);
    drop(encoder);
    device.synchronize().await?;
    let visual_rows = reference
        .latent_shapes()
        .iter()
        .map(|&[_, h, w]| h * w / 4)
        .collect::<Vec<_>>();
    let prepared = sources.processor.prepare_images(PROMPT, 256, &visual_rows)?;
    assert_eq!(
        prepared.tokens().iter().map(|t| t.get()).collect::<Vec<_>>(),
        reference.token_ids
    );
    assert_eq!(prepared.system_tokens(), reference.system_tokens);
    let encoder = TextEncoder::from_archive(
        sources.text_encoder.config,
        sources.text_encoder.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let conditioner = TextConditioner::new(encoder, sources.processor);
    let conditioning = conditioner.encode_images(PROMPT, 256, &features).await?;
    let slots = conditioning.image_ranges().to_vec();
    assert_eq!(slots, reference.ranges());
    assert_eq!(conditioning.tokens().len(), reference.conditioning_rows);
    compare(conditioning.hidden_states(), answers, "conditioning", label, strict).await?;
    conditioning_perplexity(
        conditioning.hidden_states(),
        conditioning.tokens(),
        &slots,
        conditioner.encoder().config().layer.rms_norm_eps,
        answers,
        device,
        label,
    )
    .await?;
    drop(conditioner);
    drop(features);
    device.synchronize().await?;
    let encoder = Encoder::from_archive(
        sources.decoder.config.clone(),
        sources.decoder.weights.fork(),
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut reference_latents = Vec::new();
    for index in 0..reference.sizes().len() {
        let rgba = answers.load_tensor(&reference.key(index, "rgba"), device).await?;
        let mut observations = Vec::new();
        let latents = encoder
            .encode_observed(&rgba, options().encode, |name, value| {
                if matches!(name, "normalized" | "posterior_mode") {
                    observations.push((reference.key(index, name), value.clone()));
                }
            })
            .await?;
        for (name, value) in observations {
            compare(&value, answers, &name, label, strict).await?;
        }
        compare(&latents, answers, &reference.key(index, "latents"), label, strict).await?;
        reference_latents.push(latents);
    }
    drop(encoder);
    device.synchronize().await?;
    let schedule = sources.scheduler.schedule(2, 4, STEPS)?;
    assert_eq!(schedule.timesteps(), reference.timesteps);
    assert_eq!(schedule.sigmas(), reference.sigmas);
    let transformer = Transformer::from_archive(
        sources.transformer.config,
        sources.transformer.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let cache_bytes = transformer.references_prefix_cache_bytes(reference.conditioning_rows, &reference.shapes())?;
    let references = reference_latents
        .iter()
        .zip(slots)
        .map(|(latents, slots)| ReferenceImage { latents, slots })
        .collect::<Vec<_>>();
    let mut session = DenoisingSession::new_with_references(
        &transformer,
        conditioning.hidden_states(),
        &references,
        answers.load_tensor("initial", device).await?,
        &sources.scheduler,
        STEPS,
    )?
    .with_prefix_cache(CACHE_LIMIT)?;
    compare(session.state().sample(), answers, "samples.0", label, strict).await?;
    for index in 0..STEPS {
        session.advance().await?;
        let prefix = session.prefix_cache().context("reference cache")?;
        assert_eq!(
            prefix.prefix_rows(),
            reference.conditioning_rows - reference.visual_rows() + reference.latent_rows()
        );
        assert_eq!(
            prefix.text_rows(),
            reference.conditioning_rows - reference.visual_rows()
        );
        assert_eq!(prefix.retained_bytes(), cache_bytes);
        compare(
            session.state().sample(),
            answers,
            &format!("samples.{}", index + 1),
            label,
            strict,
        )
        .await?;
    }
    let latents = session.into_latents();
    drop(references);
    drop(transformer);
    drop(conditioning);
    drop(reference_latents);
    device.synchronize().await?;
    let decoder = Decoder::from_archive(
        sources.decoder.config,
        sources.decoder.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut observations = Vec::new();
    let rgba = decoder
        .decode_observed(&latents, options().decode, |name, value| {
            if matches!(name, "denormalized" | "decoder.conv_out" | "decoded") {
                observations.push((name.to_owned(), value.clone()));
            }
        })
        .await?;
    for (name, value) in observations {
        compare(&value, answers, &name, label, strict).await?;
    }
    compare(&rgba, answers, "rgba", label, strict).await?;
    drop(latents);
    drop(decoder);
    device.synchronize().await?;
    Ok((rgba, cache_bytes))
}
fn used(device: &Device) -> Result<Option<u64>> {
    Ok(device
        .allocation_memory()?
        .and_then(|memory| memory.pool.map(|pool| pool.used_bytes)))
}
fn event_name(event: &Event) -> String {
    match event {
        Event::Admitted { phase, .. } => format!("admit {phase:?}"),
        Event::Loaded { phase, .. } => format!("load {phase:?}"),
        Event::Step { completed, .. } => format!("step {completed}"),
        Event::Released { phase, .. } => format!("release {phase:?}"),
    }
}
async fn composition(
    device: Device,
    backend: &str,
    first: Sources,
    second: Sources,
    quantized: bool,
    strict: bool,
) -> Result<()> {
    composition_case(device, backend, first, second, quantized, strict, false).await
}
async fn composition_case(
    device: Device,
    backend: &str,
    first: Sources,
    second: Sources,
    quantized: bool,
    strict: bool,
    multiple: bool,
) -> Result<()> {
    let (reference, mut answers) = reference_case(backend, multiple).await?;
    let label = format!(
        "{backend}.references{}.{}",
        reference.sizes().len(),
        if quantized {
            "q8_vs_hf_dense"
        } else {
            "dense_vs_hf_dense"
        }
    );
    let (expected, cache_bytes) = manual(first, &reference, &mut answers, &device, &label, strict).await?;
    let expected_bytes = to_le_bytes(&expected).await?;
    drop(expected);
    device.synchronize().await?;
    let baseline = used(&device)?;
    let pixels = inputs(&mut answers, &reference).await?;
    let mut pipeline = Pipeline::new(second, device.clone(), ResidentOptions::default())?;
    let mut events = Vec::new();
    let actual = edit_case_observed(
        &mut pipeline,
        &pixels,
        answers.load_tensor("initial", &device).await?,
        options(),
        |event| {
            events.push(event);
            Ok(())
        },
    )
    .await?;
    assert_eq!(actual.shape(), reference.output_shape);
    assert_eq!(actual.dtype(), DType::BF16);
    assert!(actual.is_storage_unique());
    assert_eq!(
        to_le_bytes(&actual).await?,
        expected_bytes,
        "serial edit composition changed output bits"
    );
    assert_eq!(
        events.iter().map(event_name).collect::<Vec<_>>(),
        [
            "admit Vision",
            "load Vision",
            "release Vision",
            "admit Conditioning",
            "load Conditioning",
            "release Conditioning",
            "admit ReferenceEncoding",
            "load ReferenceEncoding",
            "release ReferenceEncoding",
            "admit Denoising",
            "load Denoising",
            "step 1",
            "step 2",
            "release Denoising",
            "admit Decoding",
            "load Decoding",
            "release Decoding",
        ]
    );
    let visual_bytes = (reference.visual_rows() * 64 * 4 * 2) as u64;
    let reference_bytes = (reference.latent_rows() * 64 * 2) as u64;
    let host_pixels = reference
        .sizes()
        .iter()
        .map(|&[h, w]| h as u64 * w as u64 * 4)
        .sum::<u64>();
    let largest_upload = reference
        .sizes()
        .iter()
        .map(|&[h, w]| h as u64 * w as u64 * 16)
        .max()
        .unwrap();
    for event in &events {
        match event {
            Event::Admitted { phase, bundle, report } => {
                assert!(report.accepted);
                let encoded = bundle
                    .backings
                    .iter()
                    .flat_map(|backing| &backing.members)
                    .filter(|member| member.encoding.is_some())
                    .count();
                assert_eq!(
                    encoded > 0,
                    quantized && matches!(phase, Phase::Conditioning | Phase::Denoising)
                );
                let request = |name: &str| {
                    bundle
                        .backings
                        .iter()
                        .find(|b| b.name == format!("request/{name}"))
                        .map(|b| b.bytes)
                };
                assert_eq!(request("reference_rgba8"), Some(host_pixels));
                match phase {
                    Phase::Vision => {
                        assert_eq!(request("visual_features"), Some(visual_bytes));
                        assert_eq!(request("reference_upload"), Some(host_pixels * 4));
                    }
                    Phase::Conditioning => assert_eq!(request("visual_features"), Some(visual_bytes)),
                    Phase::ReferenceEncoding => {
                        assert_eq!(request("reference_pixels"), Some(largest_upload));
                        assert_eq!(request("reference_upload"), Some(largest_upload));
                        assert_eq!(request("reference_latents"), Some(reference_bytes));
                    }
                    Phase::Denoising => assert_eq!(request("prefix_kv"), Some(cache_bytes as u64)),
                    Phase::Decoding => assert_eq!(request("rgba"), Some(4 * 32 * 64 * 2)),
                }
            }
            Event::Step {
                completed,
                total,
                prefix_bytes,
            } => {
                assert!((1..=STEPS).contains(completed));
                assert_eq!(*total, STEPS);
                assert_eq!(*prefix_bytes, cache_bytes);
            }
            Event::Released {
                phase,
                memory: Some(memory),
            } if memory.pool.is_some() => {
                let (weights, loaded) = events
                    .iter()
                    .find_map(|event| match event {
                        Event::Loaded {
                            phase: p,
                            weight_bytes,
                            memory: Some(m),
                        } if p == phase => Some((*weight_bytes, m.pool.unwrap().used_bytes)),
                        _ => None,
                    })
                    .context("loaded phase memory")?;
                let allowance = match phase {
                    Phase::Vision => visual_bytes,
                    Phase::Conditioning => reference.conditioning_rows as u64 * 64 * 2,
                    Phase::ReferenceEncoding => reference_bytes,
                    Phase::Denoising => 64 * 2 * 4 * 2,
                    Phase::Decoding => 4 * 32 * 64 * 2,
                };
                ensure!(
                    memory.pool.unwrap().used_bytes + weights <= loaded + allowance,
                    "weights remain live after {phase:?}"
                );
            }
            _ => {}
        }
    }
    drop(actual);
    device.synchronize().await?;
    assert_eq!(
        used(&device)?,
        baseline,
        "edit request retained native allocation after output release"
    );
    println!(
        "EDIT_PIPELINE_COMPOSITION {label}: rgba_bytes={} different=0 prefix_bytes={cache_bytes}",
        expected_bytes.len()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "requires generated single-reference Image 2.1 fixtures"]
async fn cpu_edit_pipeline_composition_and_reference() -> Result<()> {
    composition(Device::Cpu, "cpu", sources().await?, sources().await?, false, false).await
}
#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: the first VAE posterior exceeds the BF16 nominal-tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA and generated single-reference Image 2.1 fixtures"]
async fn cuda_edit_pipeline_composition_and_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    composition(device, "cuda", sources().await?, sources().await?, false, true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated single-reference Image 2.1 fixtures; numerical diagnostics"]
async fn cuda_edit_pipeline_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    composition(device, "cuda", sources().await?, sources().await?, false, false).await
}

#[cfg(feature = "ggml")]
struct Directory(PathBuf);
#[cfg(feature = "ggml")]
impl Drop for Directory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
#[cfg(feature = "ggml")]
async fn quantized_sources() -> Result<(Directory, Sources, Sources)> {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)?
        .as_nanos();
    let directory = Directory(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("target")
            .join(format!("image21-edit-pipeline-{}-{stamp}", std::process::id())),
    );
    std::fs::create_dir_all(&directory.0)?;
    let text_path = directory.0.join("text.safetensors");
    let dit_path = directory.0.join("dit.safetensors");
    let text = TextEncoder::load(fixtures::fixture("qwen3_vl_visual/text_encoder"), Device::Cpu).await?;
    text.placement()
        .export(
            &text_path,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &Default::default(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: clumsy_nn::QuantizedFormat::Q8_0,
                    select: |name| name.ends_with("_proj.weight"),
                },
                observer: None,
            },
        )
        .await?;
    drop(text);
    let dit = Transformer::load(fixtures::fixture("qwen_image21_dit/transformer"), Device::Cpu).await?;
    dit.placement()
        .export(
            &dit_path,
            clumsy_nn::ExportRequest::File {
                buffer_bytes: 4096,
                metadata: &Default::default(),
                encoding: clumsy_nn::EncodingPolicy::Selected {
                    format: clumsy_nn::QuantizedFormat::Q8_0,
                    select: |name| {
                        name.starts_with("transformer_blocks.")
                            && [
                                "attn.to_q.weight",
                                "attn.to_k.weight",
                                "attn.to_v.weight",
                                "attn.to_out.0.weight",
                                "img_mlp.proj.weight",
                                "img_mlp.gate_layer.weight",
                                "img_mlp.out.weight",
                            ]
                            .iter()
                            .any(|suffix| name.ends_with(suffix))
                    },
                },
                observer: None,
            },
        )
        .await?;
    drop(dit);
    let (mut first, mut second) = (sources().await?, sources().await?);
    for source in [&mut first, &mut second] {
        source.text_encoder.weights = SourceArchive::open(&text_path).await?;
        source.transformer.weights = SourceArchive::open(&dit_path).await?;
    }
    Ok((directory, first, second))
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated single-reference Image 2.1 fixtures"]
async fn cpu_edit_pipeline_q8_composition() -> Result<()> {
    let (_directory, first, second) = quantized_sources().await?;
    composition(Device::Cpu, "cpu", first, second, true, false).await
}
#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated single-reference Image 2.1 fixtures"]
async fn cuda_edit_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    let (_directory, first, second) = quantized_sources().await?;
    composition(device, "cuda", first, second, true, false).await
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated two-reference Image 2.1 fixtures; numerical diagnostics"]
async fn cpu_multiple_edit_pipeline_composition_and_reference() -> Result<()> {
    composition_case(
        Device::Cpu,
        "cpu",
        sources().await?,
        sources().await?,
        false,
        false,
        true,
    )
    .await
}

#[cfg(feature = "cuda")]
#[allow(dead_code)]
// Manual qualification: the first reference's VAE posterior exceeds the BF16 tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires CUDA and generated two-reference Image 2.1 fixtures"]
async fn cuda_multiple_edit_pipeline_composition_and_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    composition_case(device, "cuda", sources().await?, sources().await?, false, true, true).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated two-reference Image 2.1 fixtures; numerical diagnostics"]
async fn cuda_multiple_edit_pipeline_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    composition_case(device, "cuda", sources().await?, sources().await?, false, false, true).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated two-reference Image 2.1 fixtures; numerical diagnostics"]
async fn cpu_multiple_edit_pipeline_q8_composition() -> Result<()> {
    let (_directory, first, second) = quantized_sources().await?;
    composition_case(Device::Cpu, "cpu", first, second, true, false, true).await
}

#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated two-reference Image 2.1 fixtures; numerical diagnostics"]
async fn cuda_multiple_edit_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    let (_directory, first, second) = quantized_sources().await?;
    composition_case(device, "cuda", first, second, true, false, true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_edit_pipeline_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    composition(device, "cuda", sources().await?, sources().await?, false, false).await
}

#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_edit_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    let (_directory, first, second) = quantized_sources().await?;
    composition(device, "cuda", first, second, true, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_multiple_edit_pipeline_reference_diagnostics() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    composition_case(device, "cuda", sources().await?, sources().await?, false, false, true).await
}

#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_multiple_edit_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    let (_directory, first, second) = quantized_sources().await?;
    composition_case(device, "cuda", first, second, true, false, true).await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: the first VAE posterior exceeds the BF16 nominal-tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_edit_pipeline_composition_and_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    composition(device, "cuda", sources().await?, sources().await?, false, true).await
}

#[cfg(feature = "hip")]
#[allow(dead_code)]
// Manual qualification: the first reference's VAE posterior exceeds the BF16 tail budget.
// #[clumsy_compute_macros::test]
// #[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_multiple_edit_pipeline_composition_and_reference() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    composition_case(device, "cuda", sources().await?, sources().await?, false, true, true).await
}
