//! Admission before payload and cancellation during the two new resident phases.
use super::*;
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_transformer::progress::LoadProgress;
use std::cell::Cell;

#[clumsy_compute_macros::test]
#[ignore = "requires generated single-reference Image 2.1 fixtures"]
async fn cpu_edit_admission_and_retry() -> Result<()> {
    const LIMIT: u64 = 128 * 1024 * 1024;
    let (reference, mut answers) = reference("cpu").await?;
    let pixels = inputs(&mut answers, &reference).await?;
    let progress = LoadProgress::default();
    let mut pipeline = Pipeline::new(
        sources().await?,
        Device::Cpu,
        ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(LIMIT),
                ..Default::default()
            },
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )?;
    let error = pipeline
        .edit_images(
            PROMPT,
            &[],
            answers.load_tensor("initial", &Device::Cpu).await?,
            options(),
            |_| Ok(()),
        )
        .await
        .unwrap_err();
    assert!(error.to_string().contains("at least one reference"), "{error:#}");
    assert_eq!(progress.snapshot().completed_groups, 0);
    for phase in [Phase::Vision, Phase::ReferenceEncoding] {
        let mut bounded = options();
        match phase {
            Phase::Vision => bounded.workspace.vision = LIMIT,
            Phase::ReferenceEncoding => bounded.workspace.reference_encoding = LIMIT,
            _ => unreachable!(),
        }
        let mut events = Vec::new();
        let error = pipeline
            .edit_images(
                PROMPT,
                &pixels,
                answers.load_tensor("initial", &Device::Cpu).await?,
                bounded,
                |event| {
                    events.push(event);
                    Ok(())
                },
            )
            .await
            .unwrap_err();
        ensure!(
            error.downcast_ref::<clumsy_nn::resource::Denied>().is_some(),
            "{error:#}"
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Event::Loaded { phase: p, .. } if *p == phase))
        );
        let snapshot = progress.snapshot();
        assert_eq!(snapshot.completed_groups, 0, "denied phase loaded a payload group");
        let report = snapshot.memory_admission.context("denied phase report")?;
        assert!(!report.accepted);
        assert_eq!(
            report.phases[0].name.as_ref(),
            if phase == Phase::Vision {
                "vision"
            } else {
                "reference_encoding"
            }
        );
        if phase == Phase::Vision {
            assert!(events.is_empty());
        } else {
            assert_eq!(
                events.iter().map(event_name).collect::<Vec<_>>(),
                [
                    "admit Vision",
                    "load Vision",
                    "release Vision",
                    "admit Conditioning",
                    "load Conditioning",
                    "release Conditioning",
                ]
            );
        }
    }
    let mut invalid = options();
    invalid.encode.max_attention_score_bytes = 24 * 4 - 1;
    let mut events = Vec::new();
    assert!(
        pipeline
            .edit_images(
                PROMPT,
                &pixels,
                answers.load_tensor("initial", &Device::Cpu).await?,
                invalid,
                |event| {
                    events.push(event);
                    Ok(())
                }
            )
            .await
            .is_err()
    );
    assert!(
        events.is_empty(),
        "invalid reference attention budget reached residency"
    );
    let output = pipeline
        .edit_images(
            PROMPT,
            &pixels,
            answers.load_tensor("initial", &Device::Cpu).await?,
            options(),
            |_| Ok(()),
        )
        .await?;
    assert_eq!(output.shape(), reference.output_shape);
    assert!(output.is_storage_unique());
    Ok(())
}

fn cancellations(device: Device) -> Result<()> {
    cancellations_case(device, false)
}
fn cancellations_case(device: Device, multiple: bool) -> Result<()> {
    use std::{
        future::Future,
        task::Poll,
    };
    let (mut pipeline, pixels, mut answers) = clumsy_runtime::block_on(async {
        let (reference, mut answers) = reference_case("cpu", multiple).await?;
        let pixels = inputs(&mut answers, &reference).await?;
        Ok::<_, anyhow::Error>((
            Pipeline::new(sources().await?, device.clone(), ResidentOptions::default())?,
            pixels,
            answers,
        ))
    })?;
    let expected = clumsy_runtime::block_on(async {
        to_le_bytes(
            &edit_case_observed(
                &mut pipeline,
                &pixels,
                answers.load_tensor("initial", &device).await?,
                options(),
                |_| Ok(()),
            )
            .await?,
        )
        .await
    })?;
    clumsy_runtime::block_on(device.synchronize())?;
    let baseline = used(&device)?;
    let phases = if multiple {
        vec![
            Phase::Vision,
            Phase::Conditioning,
            Phase::ReferenceEncoding,
            Phase::Denoising,
        ]
    } else {
        vec![Phase::Vision, Phase::ReferenceEncoding]
    };
    for phase in phases {
        let initial = clumsy_runtime::block_on(answers.load_tensor("initial", &device))?;
        let reached = Cell::new(false);
        clumsy_runtime::block_on(async {
            let mut future = std::pin::pin!(edit_case_observed(
                &mut pipeline,
                &pixels,
                initial,
                options(),
                |event| {
                    if matches!(event, Event::Loaded { phase: p, .. } if p == phase) {
                        reached.set(true);
                    }
                    Ok(())
                }
            ));
            std::future::poll_fn(|context| {
                if let Poll::Ready(result) = future.as_mut().poll(context) {
                    return Poll::Ready(Err(anyhow::anyhow!(
                        "edit request finished before cancellation at {phase:?}: {result:?}"
                    )));
                }
                if reached.get() {
                    Poll::Ready(Ok(()))
                } else {
                    Poll::Pending
                }
            })
            .await
        })?;
        assert!(reached.get());
        assert_eq!(
            used(&device)?,
            baseline,
            "cancelled edit retains backing after {phase:?}"
        );
        println!("EDIT_PIPELINE_CANCEL_CLEANUP {device:?} {phase:?}");
    }
    let retried = clumsy_runtime::block_on(async {
        to_le_bytes(
            &edit_case_observed(
                &mut pipeline,
                &pixels,
                answers.load_tensor("initial", &device).await?,
                options(),
                |_| Ok(()),
            )
            .await?,
        )
        .await
    })?;
    assert_eq!(
        retried, expected,
        "retry after reference-phase cancellation changed output bits"
    );
    Ok(())
}
#[test]
#[ignore = "requires generated single-reference Image 2.1 fixtures"]
fn cpu_edit_cancellation_cleanup() -> Result<()> {
    cancellations(Device::Cpu)
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and generated single-reference Image 2.1 fixtures"]
fn cuda_edit_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    cancellations(device)
}

async fn admission_probe(
    pixels: &[ReferencePixels],
    initial: &Tensor,
    phase: Phase,
    limits: GenerateOptions,
) -> Result<(u64, u64)> {
    let mut pipeline = Pipeline::new(sources().await?, Device::Cpu, ResidentOptions::default())?;
    let (mut requested, mut earlier, mut loaded) = (None, 0, false);
    let error = edit_case_observed(&mut pipeline, pixels, initial.copy().await?, limits, |event| {
        match event {
            Event::Admitted { phase: p, report, .. } => {
                if p == phase {
                    requested = Some(report.peak_host_bytes);
                    anyhow::bail!("stop at accepted admission before payload");
                }
                earlier = earlier.max(report.peak_host_bytes);
            }
            Event::Loaded { phase: p, .. } if p == phase => loaded = true,
            _ => (),
        }
        Ok(())
    })
    .await
    .unwrap_err();
    ensure!(
        format!("{error:#}").contains("stop at accepted admission before payload"),
        "{error:#}"
    );
    assert!(!loaded);
    Ok((requested.context("requested phase admission")?, earlier))
}

#[clumsy_compute_macros::test]
#[ignore = "requires generated two-reference Image 2.1 fixtures"]
async fn cpu_multiple_edit_aggregate_admission_and_retry() -> Result<()> {
    let (reference, mut answers) = reference_case("cpu", true).await?;
    let pixels = inputs(&mut answers, &reference).await?;
    let initial = answers.load_tensor("initial", &Device::Cpu).await?;
    let source = sources().await?;
    let total_prefix = source
        .transformer
        .config
        .prefix_cache_bytes(reference.conditioning_rows, &reference.shapes())?;
    let mut single_prefix = 0;
    for &[_, height, width] in reference.latent_shapes() {
        let prompt = source.processor.prepare_images(PROMPT, 256, &[height * width / 4])?;
        let [slots] = prompt.image_ranges() else {
            anyhow::bail!("single-image prompt slots");
        };
        single_prefix = single_prefix.max(source.transformer.config.prefix_cache_bytes(
            prompt.conditioning_tokens().len(),
            &[ReferenceShape {
                slots: slots.start - prompt.system_tokens()..slots.end - prompt.system_tokens(),
                geometry: [height, width],
            }],
        )?);
    }
    assert!(
        single_prefix < total_prefix,
        "fixture must exceed each individual prefix"
    );
    let progress = LoadProgress::default();
    let mut pipeline = Pipeline::new(
        source,
        Device::Cpu,
        ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )?;
    let mut bounded = options();
    bounded.max_prefix_cache_bytes = single_prefix;
    let mut events = Vec::new();
    let error = edit_case_observed(&mut pipeline, &pixels, initial.copy().await?, bounded, |event| {
        events.push(event);
        Ok(())
    })
    .await
    .unwrap_err();
    ensure!(error.to_string().contains("prefix needs"), "{error:#}");
    assert!(events.is_empty(), "aggregate prefix rejection reached a resident phase");
    assert_eq!(progress.snapshot().completed_groups, 0);

    for phase in [Phase::Vision, Phase::ReferenceEncoding] {
        let mut reserves = options();
        // Isolate this phase from earlier component residency without changing
        // either reference's demand. The same reserve is used by all probes.
        match phase {
            Phase::Vision => reserves.workspace.vision = 128 * 1024 * 1024,
            Phase::ReferenceEncoding => reserves.workspace.reference_encoding = 128 * 1024 * 1024,
            _ => unreachable!(),
        }
        let (combined, earlier) = admission_probe(&pixels, &initial, phase, reserves).await?;
        let mut limit = earlier;
        for image in &pixels {
            let (single, _) = admission_probe(std::slice::from_ref(image), &initial, phase, reserves).await?;
            limit = limit.max(single);
        }
        assert!(
            limit < combined,
            "aggregate {phase:?} demand must exceed either image alone"
        );
        let progress = LoadProgress::default();
        let mut bounded = Pipeline::new(
            sources().await?,
            Device::Cpu,
            ResidentOptions {
                phase_memory: clumsy_nn::resource::MemoryPolicy {
                    host_bytes: Some(limit),
                    ..Default::default()
                },
                progress: Some(progress.clone()),
                ..Default::default()
            },
        )?;
        let mut events = Vec::new();
        let error = edit_case_observed(&mut bounded, &pixels, initial.copy().await?, reserves, |event| {
            events.push(event);
            Ok(())
        })
        .await
        .unwrap_err();
        let denied = error
            .downcast_ref::<clumsy_nn::resource::Denied>()
            .context("aggregate phase admission")?;
        assert!(!denied.report.accepted);
        assert_eq!(denied.report.peak_host_bytes, combined);
        assert!(denied.report.peak_host_bytes > limit);
        assert!(!events.iter().any(|event| matches!(event,
            Event::Loaded { phase: p, .. } | Event::Admitted { phase: p, .. } if *p == phase)));
        assert_eq!(
            progress.snapshot().completed_groups,
            0,
            "denied phase read a payload group"
        );
        assert_eq!(
            denied.report.phases[0].name.as_ref(),
            if phase == Phase::Vision {
                "vision"
            } else {
                "reference_encoding"
            }
        );
    }
    let output = edit_case_observed(&mut pipeline, &pixels, initial, options(), |_| Ok(())).await?;
    assert_eq!(output.shape(), reference.output_shape);
    assert!(output.is_storage_unique());
    Ok(())
}

#[test]
#[ignore = "requires generated two-reference Image 2.1 fixtures"]
fn cpu_multiple_edit_cancellation_cleanup() -> Result<()> {
    cancellations_case(Device::Cpu, true)
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and generated two-reference Image 2.1 fixtures"]
fn cuda_multiple_edit_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    cancellations_case(device, true)
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated multiple-reference Image 2.1 fixtures"]
async fn cuda_empty_edit_drains_input_and_retries() -> Result<()> {
    let device = Device::from_env()?;
    let Device::Cuda(native) = &device else {
        anyhow::bail!("select CLUMSY_DEVICE=cuda");
    };
    let (reference, mut answers) = reference_case("cpu", true).await?;
    let pixels = inputs(&mut answers, &reference).await?;
    let progress = LoadProgress::default();
    let mut pipeline = Pipeline::new(
        sources().await?,
        device.clone(),
        ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )?;
    device.synchronize().await?;
    let baseline = used(&device)?;
    // A large queued initialization makes the first-poll drain observable at
    // the native stream. Empty-reference validation must precede model loading.
    let initial = clumsy_tensor::Rng::new(2026)
        .normal(&[64, 1024, 1024], DType::BF16, &device, 0., 1.)
        .await?
        .into_tensor();
    let initialized = native.stream().record_event()?;
    ensure!(!initialized.query()?, "drain fixture requires pending input work");
    let mut events = Vec::new();
    let error = pipeline
        .edit_images(PROMPT, &[], initial, options(), |event| {
            events.push(event);
            Ok(())
        })
        .await
        .unwrap_err();
    let drained_on_return = initialized.query()?;
    // Leave the execution owner drained even when the assertion below fails.
    native.stream().synchronize()?;
    assert!(error.to_string().contains("at least one reference"), "{error:#}");
    assert!(
        drained_on_return,
        "polled empty edit returned before input work drained"
    );
    assert_eq!(used(&device)?, baseline);
    assert!(events.is_empty());
    assert_eq!(progress.snapshot().completed_groups, 0);
    let output = pipeline
        .edit_images(
            PROMPT,
            &pixels,
            answers.load_tensor("initial", &device).await?,
            options(),
            |_| Ok(()),
        )
        .await?;
    assert_eq!(output.shape(), reference.output_shape);
    assert!(output.is_storage_unique());
    Ok(())
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
fn hip_edit_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    cancellations(device)
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
fn hip_multiple_edit_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    cancellations_case(device, true)
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_empty_edit_drains_input_and_retries() -> Result<()> {
    let device = Device::from_env()?;
    let Device::Hip(native) = &device else {
        anyhow::bail!("select CLUMSY_DEVICE=hip");
    };
    let (reference, mut answers) = reference_case("cpu", true).await?;
    let pixels = inputs(&mut answers, &reference).await?;
    let progress = LoadProgress::default();
    let mut pipeline = Pipeline::new(
        sources().await?,
        device.clone(),
        ResidentOptions {
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )?;
    device.synchronize().await?;
    let baseline = used(&device)?;
    // A large queued initialization makes the first-poll drain observable at
    // the native stream. Empty-reference validation must precede model loading.
    let initial = clumsy_tensor::Rng::new(2026)
        .normal(&[64, 1024, 1024], DType::BF16, &device, 0., 1.)
        .await?
        .into_tensor();
    let initialized = native.stream().record_event()?;
    ensure!(!initialized.query()?, "drain fixture requires pending input work");
    let mut events = Vec::new();
    let error = pipeline
        .edit_images(PROMPT, &[], initial, options(), |event| {
            events.push(event);
            Ok(())
        })
        .await
        .unwrap_err();
    let drained_on_return = initialized.query()?;
    // Leave the execution owner drained even when the assertion below fails.
    native.stream().synchronize()?;
    assert!(error.to_string().contains("at least one reference"), "{error:#}");
    assert!(
        drained_on_return,
        "polled empty edit returned before input work drained"
    );
    assert_eq!(used(&device)?, baseline);
    assert!(events.is_empty());
    assert_eq!(progress.snapshot().completed_groups, 0);
    let output = pipeline
        .edit_images(
            PROMPT,
            &pixels,
            answers.load_tensor("initial", &device).await?,
            options(),
            |_| Ok(()),
        )
        .await?;
    assert_eq!(output.shape(), reference.output_shape);
    assert!(output.is_storage_unique());
    Ok(())
}
