use super::*;
use crate::qwen::image2_1::scheduler::{
    Config as SchedulerConfig,
    DenoisingSession,
};
use clumsy_nn::{
    BF16,
    Device,
    SourceArchive,
    TensorMut,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use serde::Deserialize;
use std::{
    cell::Cell,
    collections::BTreeMap,
    future::Future,
    path::{
        Path,
        PathBuf,
    },
    pin::Pin,
    task::{
        Context as TaskContext,
        Poll,
        Waker,
    },
};

#[derive(Deserialize)]
struct Step {
    name: String,
    mode: String,
    timestep: f32,
    trace: Vec<String>,
}
#[derive(Deserialize)]
struct Case {
    name: String,
    text_rows: usize,
    height: usize,
    width: usize,
    retained_bytes: usize,
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Reference {
    tensor_file: String,
    cases: Vec<Case>,
}
fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/generated")
        .join(name)
}
fn reference(backend: &str) -> Result<Reference> {
    Ok(serde_json::from_slice(&std::fs::read(
        fixture("qwen_image21_cache").join(format!("reference-bf16-{backend}.json")),
    )?)?)
}
async fn model(device: Device) -> Result<Transformer> {
    Transformer::load(fixture("qwen_image21_dit").join("transformer"), device).await
}
async fn inputs(device: &Device) -> Result<(Tensor, Tensor)> {
    let mut archive = SourceArchive::open(fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors")).await?;
    Ok((
        archive.load_tensor("rect2x4.latents", device).await?,
        archive.load_tensor("rect2x4.conditioning", device).await?,
    ))
}
fn scheduler() -> Result<SchedulerConfig> {
    SchedulerConfig::load(fixture("qwen_image21_scheduler").join("scheduler"))
}
async fn values(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?
        .contiguous()
        .await?
        .as_slice::<f32>()?
        .to_vec())
}
async fn same(actual: &Tensor, expected: &Tensor) -> Result<()> {
    assert_eq!(actual.shape(), expected.shape());
    assert_eq!(actual.dtype(), expected.dtype());
    assert_eq!(to_le_bytes(actual).await?, to_le_bytes(expected).await?);
    Ok(())
}
async fn compare(actual: &Tensor, expected: &Tensor, name: &str, strict: bool) -> Result<()> {
    let comparison = crate::test_numerics::compare(actual, expected).await?;
    println!(
        "IMAGE21_CACHE_{} {name}: {comparison}",
        if strict { "PARITY" } else { "DIAGNOSTIC" }
    );
    ensure!(
        !strict || comparison.passed(),
        "{name}: cached Diffusers reference budget exceeded: {comparison}"
    );
    Ok(())
}
async fn diagnose_internal(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    let comparison =
        crate::test_numerics::compare_with(actual, expected, crate::test_numerics::Budget::SameImplementation).await?;
    println!("IMAGE21_CACHE_INTERNAL_DIAGNOSTIC {name}: {comparison}");
    Ok(())
}

async fn snapshot(cache: &PrefixCache<'_>) -> Result<Vec<Vec<u8>>> {
    let mut result = Vec::new();
    for layer in &cache.layers {
        result.push(to_le_bytes(&layer.key).await?);
        result.push(to_le_bytes(&layer.value).await?);
    }
    Ok(result)
}
async fn traces(
    observed: &BTreeMap<String, Tensor>,
    archive: &mut SourceArchive<'_>,
    case: &Case,
    step: &Step,
    strict: bool,
) -> Result<()> {
    for name in &step.trace {
        let key = format!("{}.{}.{name}", case.name, step.name);
        let actual = observed.get(name).with_context(|| format!("missing observed {key}"))?;
        compare(actual, &archive.load_tensor(&key, &Device::Cpu).await?, &key, strict).await?;
    }
    let rows = if step.mode == "extract" { case.text_rows } else { 0 } + case.height * case.width;
    assert_eq!(observed["joint_input"].layout().dim(0), rows);
    if step.mode == "cached" {
        assert!(!observed.keys().any(|name| name.starts_with("txt_in.")));
        for (name, tensor) in observed
            .iter()
            .filter(|(name, _)| name.starts_with("transformer_blocks."))
        {
            assert_eq!(tensor.layout().dim(0), rows, "target-only work in {name}");
        }
    }
    Ok(())
}
async fn numerical(device: Device, backend: &str, wide: Option<bool>, strict: bool) -> Result<()> {
    let model = model(device.clone()).await?;
    let r = reference(backend)?;
    assert_eq!(
        r.cases.iter().map(|case| case.name.as_str()).collect::<Vec<_>>(),
        ["rect2x4", "rect4x2", "wide8x10"]
    );
    let mut archive = SourceArchive::open(fixture("qwen_image21_cache").join(r.tensor_file)).await?;
    for case in r
        .cases
        .into_iter()
        .filter(|c| wide.is_none_or(|wide| (c.name == "wide8x10") == wide))
    {
        assert_eq!(case.steps.len(), 3);
        let first = &case.steps[0];
        assert_eq!(first.mode, "extract");
        let latents = archive
            .load_tensor(&format!("{}.{}.latents", case.name, first.name), &device)
            .await?;
        let text = archive
            .load_tensor(&format!("{}.conditioning", case.name), &device)
            .await?;
        let mut observed = BTreeMap::new();
        let (velocity, cache) = model
            .prefill_observed(&latents, &text, first.timestep, case.retained_bytes, |name, x| {
                assert!(observed.insert(name.to_owned(), x.clone()).is_none());
            })
            .await?;
        same(&velocity, &model.velocity(&latents, &text, first.timestep).await?).await?;
        assert_eq!(cache.layers.len(), model.config().num_layers);
        assert_eq!(cache.text_rows(), case.text_rows);
        assert_eq!(cache.geometry(), [case.height, case.width]);
        assert_eq!(cache.retained_bytes(), case.retained_bytes);
        let heads = model.config().num_attention_heads;
        let head = model.config().attention_head_dim;
        for (index, layer) in cache.layers.iter().enumerate() {
            let full_key = &observed[&format!("transformer_blocks.{index}.attn.rotary_k")];
            let full_value = observed[&format!("transformer_blocks.{index}.attn.to_v")].reshape(&[
                case.text_rows + case.height * case.width,
                heads,
                head,
            ])?;
            for (kind, retained, full) in [("key", &layer.key, full_key), ("value", &layer.value, &full_value)] {
                assert_eq!(retained.shape(), [case.text_rows, heads, head]);
                assert_eq!(retained.storage().num_bytes(), case.text_rows * heads * head * 2);
                assert!(!retained.shares_storage(full));
                same(retained, &full.narrow(0, 0, case.text_rows)?).await?;
                let key = format!("{}.cache.{index}.{kind}", case.name);
                compare(retained, &archive.load_tensor(&key, &Device::Cpu).await?, &key, strict).await?;
            }
        }
        traces(&observed, &mut archive, &case, first, strict).await?;
        let before = snapshot(&cache).await?;
        for step in &case.steps[1..] {
            assert_eq!(step.mode, "cached");
            let input = archive
                .load_tensor(&format!("{}.{}.latents", case.name, step.name), &device)
                .await?;
            observed.clear();
            let output = cache
                .velocity_observed(&input, step.timestep, |name, x| {
                    assert!(observed.insert(name.to_owned(), x.clone()).is_none());
                })
                .await?;
            traces(&observed, &mut archive, &case, step, strict).await?;
            assert_eq!(snapshot(&cache).await?, before);
            diagnose_internal(
                &output,
                &model.velocity(&input, &text, step.timestep).await?,
                &format!("{}.{}.cached_vs_uncached", case.name, step.name),
            )
            .await?;
        }
        assert_eq!(model.placement().stats()?.active_leases, 0);
    }
    Ok(())
}
async fn contract(device: Device) -> Result<()> {
    let model = model(device.clone()).await?;
    let (latents, text) = inputs(&device).await?;
    let limit = model.prefix_cache_bytes(3)?;
    assert_eq!(limit, 6144);
    assert!(model.prefix_cache_bytes(0).is_err());
    assert!(model.prefix_cache_bytes(8192).is_err());
    assert!(model.prefix_cache_bytes(usize::MAX).is_err());
    let acquisitions = model.placement().stats()?.outer_acquisitions;
    assert!(model.prefill(&latents, &text, 0.73, limit - 1).await.is_err());
    assert_eq!(model.placement().stats()?.outer_acquisitions, acquisitions);
    let mut mutable_text = TensorMut::copy(&text).await?;
    let alias = mutable_text.to_tensor();
    let (first, cache) = model.prefill(&latents, &alias, 0.73, limit).await?;
    let before = snapshot(&cache).await?;
    let expected = cache.velocity(&latents, 0.37).await?;
    let changed = latents.add_scalar(BF16::from_f32(0.25)).await?;
    let (_, image_changed) = model.prefill(&changed, &alias, 0.73, limit).await?;
    assert_eq!(snapshot(&image_changed).await?, before);
    let (_, time_changed) = model.prefill(&latents, &alias, 0.37, limit).await?;
    assert_eq!(snapshot(&time_changed).await?, before);
    drop((image_changed, time_changed));
    mutable_text.fill(BF16::from_f32(0.)).await?;
    let (_, other) = model.prefill(&latents, &alias, 0.73, limit).await?;
    assert_ne!(snapshot(&other).await?, before);
    assert_ne!(
        values(&other.velocity(&latents, 0.37).await?).await?,
        values(&expected).await?
    );
    same(&cache.velocity(&latents, 0.37).await?, &expected).await?;
    drop((other, alias, mutable_text, text));
    assert_eq!(snapshot(&cache).await?, before);

    let strided = latents.transpose(1, 2)?.contiguous().await?.transpose(1, 2)?;
    same(&cache.velocity(&strided, 0.37).await?, &expected).await?;
    let mut last_pixel = TensorMut::copy(&latents).await?;
    last_pixel
        .set_region(
            &[0, 1, 3],
            &creation::full(BF16::from_f32(1.), &[64, 1, 1], &device)
                .await?
                .mul_scalar(BF16::from_f32(4.))
                .await?,
        )
        .await?;
    let influenced = cache.velocity(last_pixel.as_tensor(), 0.37).await?;
    assert_ne!(
        values(&influenced.narrow(1, 0, 1)?.narrow(2, 0, 1)?).await?,
        values(&expected.narrow(1, 0, 1)?.narrow(2, 0, 1)?).await?,
        "cached target attention remains bidirectional"
    );
    let acquisitions = model.placement().stats()?.outer_acquisitions;
    for invalid in [
        latents.transpose(1, 2)?,
        latents.to_dtype(DType::F32).await?,
        latents.with_grad()?,
        creation::full(BF16::from_f32(0.), &[32, 2, 4], &device).await?,
        creation::full(BF16::from_f32(0.), &[1, 64, 2, 4], &device).await?,
    ] {
        assert!(cache.velocity(&invalid, 0.37).await.is_err());
    }
    for invalid in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
        assert!(cache.velocity(&latents, invalid).await.is_err());
    }
    if !matches!(device, Device::Cpu) {
        assert!(
            cache
                .velocity(&latents.to_device(&Device::Cpu).await?, 0.37)
                .await
                .is_err()
        );
    }
    assert_eq!(model.placement().stats()?.outer_acquisitions, acquisitions);
    assert_eq!(model.placement().stats()?.active_leases, 0);
    assert_eq!(snapshot(&cache).await?, before);
    assert_eq!(expected.storage().num_bytes(), 64 * 2 * 4 * 2);
    assert!(!expected.shares_storage(&latents));
    drop(cache);
    drop((model, latents, last_pixel));
    assert!(values(&expected).await?.iter().all(|x| x.is_finite()));
    assert!(values(&first).await?.iter().all(|x| x.is_finite()));
    Ok(())
}
async fn session_reference(device: Device, backend: &str, strict: bool) -> Result<()> {
    let model = model(device.clone()).await?;
    let mut archive = SourceArchive::open(fixture("qwen_image21_cache").join(reference(backend)?.tensor_file)).await?;
    let samples = archive.load_tensor("denoising.samples", &device).await?;
    let text = archive.load_tensor("denoising.conditioning", &device).await?;
    assert_eq!(samples.shape(), [41, 64, 2, 4]);
    let initial = samples.narrow(0, 0, 1)?.squeeze(0)?.copy().await?;
    let config = scheduler()?;
    assert!(
        DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?
            .with_prefix_cache(6143)
            .is_err()
    );
    let mut session = DenoisingSession::new(&model, &text, initial.clone(), &config, 40)?.with_prefix_cache(6144)?;
    let mut independent = DenoisingSession::new(&model, &text, initial, &config, 40)?.with_prefix_cache(6144)?;
    assert!(session.prefix_cache().is_none());
    let mut saved = None;
    for step in 1..=40 {
        session.advance().await?;
        assert_eq!(session.state().step_index(), step);
        let cache = session
            .prefix_cache()
            .context("successful first step did not publish prefix")?;
        assert_eq!(cache.retained_bytes(), 6144);
        let current = snapshot(cache).await?;
        if let Some(before) = &saved {
            assert_eq!(&current, before);
        } else {
            saved = Some(current);
        }
        compare(
            session.state().sample(),
            &samples.narrow(0, step, 1)?.squeeze(0)?,
            &format!("denoising.step{step}"),
            strict,
        )
        .await?;
        assert_eq!(model.placement().stats()?.active_leases, 0);
    }
    assert!(independent.prefix_cache().is_none());
    assert_eq!(independent.state().step_index(), 0);
    independent.advance().await?;
    for (left, right) in session
        .prefix_cache()
        .unwrap()
        .layers
        .iter()
        .zip(&independent.prefix_cache().unwrap().layers)
    {
        assert!(!left.key.shares_storage(&right.key));
        same(&left.key, &right.key).await?;
        same(&left.value, &right.value).await?;
    }
    assert!(independent.with_prefix_cache(6144).is_err());
    let final_bytes = to_le_bytes(session.state().sample()).await?;
    assert!(session.advance().await.is_err());
    assert_eq!(to_le_bytes(session.state().sample()).await?, final_bytes);
    let output = session.into_latents();
    drop((model, text));
    assert_eq!(to_le_bytes(&output).await?, final_bytes);
    Ok(())
}
fn cancel_at<F: Future>(mut future: Pin<&mut F>, mut at: impl FnMut() -> Result<bool>) -> Result<()> {
    let mut context = TaskContext::from_waker(Waker::noop());
    for _ in 0..8192 {
        ensure!(
            matches!(future.as_mut().poll(&mut context), Poll::Pending),
            "operation completed before cancellation checkpoint"
        );
        if at()? {
            return Ok(());
        }
    }
    anyhow::bail!("cancellation checkpoint was not reached")
}
#[test]
#[ignore = "generated pinned Diffusers fixture"]
fn cancelled_prefill_drops_partial_prefix() -> Result<()> {
    let (model, latent, text) = clumsy_runtime::block_on(async {
        let model = model(Device::Cpu).await?;
        let (latent, text) = inputs(&Device::Cpu).await?;
        Ok::<_, anyhow::Error>((model, latent, text))
    })?;
    cancelled_prefill_contract(&model, &latent, &text, &[], 6144)
}
fn cancelled_prefill_contract(
    model: &Transformer,
    latent: &Tensor,
    text: &Tensor,
    references: &[ReferenceImage<'_>],
    limit: usize,
) -> Result<()> {
    let first_block = Cell::new(false);
    {
        let mut future =
            std::pin::pin!(
                model.prefill_with_references_observed(latent, text, references, 0.73, limit, |name, _| {
                    if name == "transformer_blocks.0" {
                        first_block.set(true);
                    }
                })
            );
        cancel_at(future.as_mut(), || Ok(first_block.get()))?;
        assert!(model.placement().stats()?.active_leases > 0);
    }
    assert_eq!(model.placement().stats()?.active_leases, 0);
    clumsy_runtime::block_on(async {
        let (actual, cache) = model
            .prefill_with_references(latent, text, references, 0.73, limit)
            .await?;
        same(
            &actual,
            &model.velocity_with_references(latent, text, references, 0.73).await?,
        )
        .await?;
        assert_eq!(cache.layers.len(), 2);
        Ok::<_, anyhow::Error>(())
    })
}
#[test]
#[ignore = "generated pinned Diffusers fixture"]
fn cancelled_session_preserves_prefix_sample_and_cursor() -> Result<()> {
    let (model, latent, text) = clumsy_runtime::block_on(async {
        let model = model(Device::Cpu).await?;
        let (latent, text) = inputs(&Device::Cpu).await?;
        Ok::<_, anyhow::Error>((model, latent, text))
    })?;
    cancelled_session_contract(&model, &latent, &text, &[], 6144)
}
fn cancelled_session_contract(
    model: &Transformer,
    latent: &Tensor,
    text: &Tensor,
    references: &[ReferenceImage<'_>],
    limit: usize,
) -> Result<()> {
    let config = scheduler()?;
    for warm in [false, true] {
        for after_velocity in [false, true] {
            let mut session =
                DenoisingSession::new_with_references(model, text, references, latent.clone(), &config, 40)?
                    .with_prefix_cache(limit)?;
            let mut fresh =
                DenoisingSession::new_with_references(model, text, references, latent.clone(), &config, 40)?
                    .with_prefix_cache(limit)?;
            if warm {
                clumsy_runtime::block_on(async {
                    session.advance().await?;
                    fresh.advance().await
                })?;
            }
            let before = session.state().sample().clone();
            let cache_before = clumsy_runtime::block_on(async {
                match session.prefix_cache() {
                    Some(cache) => Ok(Some(snapshot(cache).await?)),
                    None => Ok::<_, anyhow::Error>(None),
                }
            })?;
            {
                let mut active = false;
                let mut future = std::pin::pin!(session.advance());
                cancel_at(future.as_mut(), || {
                    let leases = model.placement().stats()?.active_leases;
                    active |= leases > 0;
                    Ok(if after_velocity {
                        active && leases == 0
                    } else {
                        leases > 0
                    })
                })?;
            }
            assert_eq!(model.placement().stats()?.active_leases, 0);
            assert_eq!(session.state().step_index(), usize::from(warm));
            clumsy_runtime::block_on(async {
                same(session.state().sample(), &before).await?;
                match (session.prefix_cache(), cache_before) {
                    (Some(cache), Some(before)) => assert_eq!(snapshot(cache).await?, before),
                    (None, None) => {}
                    _ => anyhow::bail!("cancelled step changed prefix readiness"),
                }
                session.advance().await?;
                fresh.advance().await?;
                same(session.state().sample(), fresh.state().sample()).await?;
                assert_eq!(
                    snapshot(session.prefix_cache().unwrap()).await?,
                    snapshot(fresh.prefix_cache().unwrap()).await?
                );
                Ok::<_, anyhow::Error>(())
            })?;
        }
    }
    Ok(())
}
#[test]
#[ignore = "generated ordered-reference DiT and scheduler fixtures"]
fn cancelled_multiple_reference_prefill_and_session_preserve_ownership() -> Result<()> {
    let (model, latent, text, images) = clumsy_runtime::block_on(async {
        let device = Device::Cpu;
        let model = model(device.clone()).await?;
        let mut archive =
            SourceArchive::open(fixture("qwen_image21_edit_dit").join("reference-bf16-cpu.safetensors")).await?;
        let latent = archive.load_tensor("adjacent2x4_4x6.prefill.latents", &device).await?;
        let text = archive.load_tensor("adjacent2x4_4x6.conditioning", &device).await?;
        let images = [
            archive
                .load_tensor("adjacent2x4_4x6.reference.0.latents", &device)
                .await?,
            archive
                .load_tensor("adjacent2x4_4x6.reference.1.latents", &device)
                .await?,
        ];
        Ok::<_, anyhow::Error>((model, latent, text, images))
    })?;
    let references = [
        ReferenceImage {
            latents: &images[0],
            slots: 2..4,
        },
        ReferenceImage {
            latents: &images[1],
            slots: 4..10,
        },
    ];
    let limit = model.references_prefix_cache_bytes(
        text.layout().dim(0),
        &[
            ReferenceShape {
                slots: 2..4,
                geometry: [2, 4],
            },
            ReferenceShape {
                slots: 4..10,
                geometry: [4, 6],
            },
        ],
    )?;
    cancelled_prefill_contract(&model, &latent, &text, &references, limit)?;
    cancelled_session_contract(&model, &latent, &text, &references, limit)
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_cached_reference_diagnostics() -> Result<()> {
    numerical(Device::Cpu, "cpu", None, false).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_cache_contract() -> Result<()> {
    contract(Device::Cpu).await
}
#[clumsy_compute_macros::test]
#[ignore = "generated pinned Diffusers fixture"]
async fn cpu_cached_session_diagnostics() -> Result<()> {
    session_reference(Device::Cpu, "cpu", false).await
}
#[cfg(feature = "cuda")]
fn cuda() -> Result<Device> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    Ok(device)
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cached_short_strict() -> Result<()> {
    numerical(cuda()?, "cuda", Some(false), true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cached_wide_strict() -> Result<()> {
    numerical(cuda()?, "cuda", Some(true), true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cached_reference_diagnostics() -> Result<()> {
    numerical(cuda()?, "cuda", None, false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cached_session_strict() -> Result<()> {
    session_reference(cuda()?, "cuda", true).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cached_session_diagnostics() -> Result<()> {
    session_reference(cuda()?, "cuda", false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated pinned Diffusers fixture"]
async fn cuda_cache_contract() -> Result<()> {
    contract(cuda()?).await
}

#[cfg(feature = "hip")]
fn hip_device() -> Result<Device> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    Ok(device)
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_cached_short_strict() -> Result<()> {
    numerical(hip_device()?, "cuda", Some(false), true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_cached_reference_diagnostics() -> Result<()> {
    numerical(hip_device()?, "cuda", None, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_cached_session_diagnostics() -> Result<()> {
    session_reference(hip_device()?, "cuda", false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_cache_contract() -> Result<()> {
    contract(hip_device()?).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_cached_wide_strict() -> Result<()> {
    numerical(hip_device()?, "cuda", Some(true), true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and the generated independent CUDA reference fixture"]
async fn hip_cached_session_strict() -> Result<()> {
    session_reference(hip_device()?, "cuda", true).await
}
