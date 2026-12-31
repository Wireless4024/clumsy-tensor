//! Lifecycle composition over the existing independent component fixtures.
use anyhow::ensure;
use clumsy_nn::{
    BF16,
    DType,
    Device,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::creation;
use clumsy_transformer::ResidentOptions;
use clumsy_transformer::{
    progress::LoadProgress,
    qwen::{
        image2_1::{
            TextConditioner,
            dit::Transformer,
            pipeline::{
                Event,
                GenerateOptions,
                Phase,
                Pipeline,
                Sources,
            },
            scheduler::DenoisingSession,
            vae::Decoder,
        },
        qwen3_vl::TextEncoder,
    },
};
use std::cell::Cell;
#[cfg(feature = "ggml")]
use std::path::PathBuf;
mod fixtures;
#[path = "qwen_image21_pipeline/reference.rs"]
mod reference;
mod support;

const PROMPT: &str = "A red cube.";
fn options() -> GenerateOptions {
    GenerateOptions {
        steps: 2,
        ..GenerateOptions::new(24_576)
    }
}
async fn sources() -> Result<Sources> {
    let text = fixtures::fixture("qwen3_vl");
    Sources::open(
        text.join("processor"),
        text.join("text_encoder"),
        fixtures::fixture("qwen_image21_dit").join("transformer"),
        fixtures::fixture("qwen_image21_vae").join("vae"),
        fixtures::fixture("qwen_image21_scheduler").join("scheduler"),
    )
    .await
}
async fn initial(device: &Device) -> Result<Tensor> {
    SourceArchive::open(fixtures::fixture("qwen_image21_dit").join("reference-bf16-cpu.safetensors"))
        .await?
        .load_tensor("rect2x4.latents", device)
        .await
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
async fn manual(sources: Sources, device: &Device) -> Result<Tensor> {
    let encoder = TextEncoder::from_archive(
        sources.text_encoder.config,
        sources.text_encoder.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let conditioner = TextConditioner::new(encoder, sources.processor);
    let conditioning = conditioner.encode(PROMPT, 256).await?;
    assert_eq!(conditioning.tokens().len(), 12);
    device.synchronize().await?;
    drop(conditioner);
    device.synchronize().await?;
    let transformer = Transformer::from_archive(
        sources.transformer.config,
        sources.transformer.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let mut session = DenoisingSession::new(
        &transformer,
        conditioning.hidden_states(),
        initial(device).await?,
        &sources.scheduler,
        2,
    )?
    .with_prefix_cache(24_576)?;
    while !session.state().is_complete() {
        session.advance().await?;
    }
    let latents = session.into_latents();
    drop(transformer);
    drop(conditioning);
    device.synchronize().await?;
    let decoder = Decoder::from_archive(
        sources.decoder.config,
        sources.decoder.weights,
        device.clone(),
        ResidentOptions::default(),
    )
    .await?;
    let rgba = decoder.decode(&latents, Default::default()).await?;
    drop(decoder);
    drop(latents);
    device.synchronize().await?;
    Ok(rgba)
}
async fn composition(device: Device, first: Sources, second: Sources, quantized: bool) -> Result<()> {
    let expected = to_le_bytes(&manual(first, &device).await?).await?;
    device.synchronize().await?;
    let baseline = used(&device)?;
    let mut pipeline = Pipeline::new(second, device.clone(), ResidentOptions::default())?;
    let mut events = Vec::new();
    let actual = pipeline
        .generate(PROMPT, initial(&device).await?, options(), |event| {
            events.push(event);
            Ok(())
        })
        .await?;
    assert_eq!(actual.shape(), &[4, 32, 64]);
    assert_eq!(actual.dtype(), DType::BF16);
    assert!(actual.is_storage_unique());
    assert_eq!(
        to_le_bytes(&actual).await?,
        expected,
        "component composition changed output bits"
    );
    assert_eq!(
        events.iter().map(event_name).collect::<Vec<_>>(),
        [
            "admit Conditioning",
            "load Conditioning",
            "release Conditioning",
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
    for event in &events {
        match event {
            Event::Admitted { phase, bundle, report } => {
                assert!(report.accepted);
                assert_eq!(report.phases.len(), 1);
                let staging = device.transfer_staging_bytes();
                let staged = bundle
                    .backings
                    .iter()
                    .enumerate()
                    .filter(|(_, backing)| backing.name.as_ref() == "request/transfer_staging")
                    .collect::<Vec<_>>();
                assert_eq!(staged.len(), usize::from(staging != 0));
                if let Some((id, backing)) = staged.first() {
                    assert_eq!(backing.bytes, staging);
                    assert!(matches!(
                        backing.arena,
                        clumsy_nn::resource::Arena::Host { pinned: true }
                    ));
                    assert!(
                        bundle
                            .components
                            .iter()
                            .find(|component| component.name.as_ref() == "request")
                            .unwrap()
                            .backings
                            .contains(id)
                    );
                }
                assert!(report.peak_host_bytes >= staging);
                assert!(report.peak_pinned_bytes >= staging);
                let request = |name: &str| {
                    bundle
                        .backings
                        .iter()
                        .find(|b| b.name.as_ref() == format!("request/{name}"))
                        .unwrap()
                        .bytes
                };
                match phase {
                    Phase::Conditioning => {
                        assert_eq!(request("initial_latents"), 1024);
                        assert_eq!(request("conditioning"), 1536);
                    }
                    Phase::Denoising => {
                        assert_eq!(request("conditioning"), 1536);
                        assert_eq!(request("latents"), 1024);
                        assert_eq!(request("prefix_kv"), 24_576);
                    }
                    Phase::Decoding => {
                        assert_eq!(request("latents"), 1024);
                        assert_eq!(request("rgba"), 16_384);
                    }
                    Phase::Vision | Phase::ReferenceEncoding => panic!("generation loaded an editing component"),
                }
                let encoded: Vec<_> = bundle
                    .backings
                    .iter()
                    .flat_map(|b| &b.members)
                    .filter(|m| m.encoding.is_some())
                    .collect();
                assert_eq!(
                    encoded.len(),
                    if quantized && *phase != Phase::Decoding { 14 } else { 0 }
                );
                for member in encoded {
                    assert_eq!(member.encoding, Some(clumsy_compute::encoding::QuantizedFormat::Q8_0));
                    assert_eq!(
                        member.payload_bytes,
                        (member.shape.iter().product::<usize>() / 32 * 34) as u64
                    );
                }
                println!(
                    "PIPELINE_ADMISSION {phase:?} host_bytes={} device={:?}",
                    report.peak_host_bytes, report.phases[0].devices
                );
            }
            Event::Step {
                completed,
                total,
                prefix_bytes,
            } => {
                assert_eq!(*total, 2);
                assert!((1..=2).contains(completed));
                assert_eq!(*prefix_bytes, 24_576);
            }
            Event::Released {
                phase,
                memory: Some(memory),
            } if memory.pool.is_some() => {
                let loaded = events
                    .iter()
                    .find_map(|e| match e {
                        Event::Loaded {
                            phase: p,
                            weight_bytes,
                            memory: Some(m),
                        } if p == phase => Some((*weight_bytes, m.pool.unwrap().used_bytes)),
                        _ => None,
                    })
                    .unwrap();
                let remaining = memory.pool.unwrap().used_bytes;
                let output_allowance = if *phase == Phase::Decoding { 16_384 } else { 1536 };
                assert!(
                    remaining + loaded.0 <= loaded.1 + output_allowance,
                    "weights remain live after {phase:?}"
                );
                println!(
                    "PIPELINE_RELEASE {phase:?} loaded_used={} released_used={remaining} weight_bytes={}",
                    loaded.1, loaded.0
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
        "request retains native allocation after its output is dropped"
    );
    // Reuse the exact owner and captured sources; no component stays resident.
    let again = pipeline
        .generate(PROMPT, initial(&device).await?, options(), |_| Ok(()))
        .await?;
    assert_eq!(to_le_bytes(&again).await?, expected);
    println!(
        "PIPELINE_COMPOSITION {device:?} q8={quantized} rgba_bytes={} different=0",
        expected.len()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn cpu_pipeline_composition() -> Result<()> {
    composition(Device::Cpu, sources().await?, sources().await?, false).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated Image 2.1 component fixtures"]
async fn cuda_pipeline_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    composition(device, sources().await?, sources().await?, false).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn cpu_pipeline_rejection_and_retry() -> Result<()> {
    let progress = LoadProgress::default();
    let mut pipeline = Pipeline::new(
        sources().await?,
        Device::Cpu,
        ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(64 * 1024 * 1024),
                ..Default::default()
            },
            progress: Some(progress.clone()),
            ..Default::default()
        },
    )?;
    let mut invalid = options();
    invalid.max_prefix_cache_bytes -= 1;
    assert!(
        pipeline
            .generate(PROMPT, initial(&Device::Cpu).await?, invalid, |_| Ok(()))
            .await
            .is_err()
    );
    assert_eq!(progress.snapshot().completed_groups, 0);
    assert!(progress.snapshot().resource_bundle.is_none());
    invalid = options();
    invalid.steps = 1;
    assert!(
        pipeline
            .generate(PROMPT, initial(&Device::Cpu).await?, invalid, |_| Ok(()))
            .await
            .is_err()
    );
    invalid = options();
    invalid.max_tokens = 1;
    assert!(
        pipeline
            .generate(PROMPT, initial(&Device::Cpu).await?, invalid, |_| Ok(()))
            .await
            .is_err()
    );
    invalid = options();
    invalid.decode.max_attention_score_bytes = 31;
    assert!(
        pipeline
            .generate(PROMPT, initial(&Device::Cpu).await?, invalid, |_| Ok(()))
            .await
            .is_err()
    );
    let aliased = initial(&Device::Cpu).await?;
    assert!(
        pipeline
            .generate(PROMPT, aliased.clone(), options(), |_| Ok(()))
            .await
            .is_err()
    );
    let f32 = aliased.to_dtype(DType::F32).await?;
    assert!(pipeline.generate(PROMPT, f32, options(), |_| Ok(())).await.is_err());
    assert!(progress.snapshot().resource_bundle.is_none());
    drop(aliased);
    let parent = creation::full(BF16::from_f32(0.), &[512 * 1024], &Device::Cpu).await?;
    // SAFETY: this CPU allocation contains initialized dense BF16 zeros.
    let region =
        unsafe { parent.storage_region(0..1024, clumsy_tensor::StorageFormat::Dense(DType::BF16), &[64, 2, 4])? };
    drop(parent);
    assert!(region.is_storage_unique());
    assert_eq!(region.storage().num_bytes(), 1024);
    let error = pipeline
        .generate(PROMPT, region, options(), |_| Ok(()))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("independent copy"), "{error:#}");
    assert!(progress.snapshot().resource_bundle.is_none());
    // An ordinary strided view still reports its complete parent storage.
    let parent = creation::full(BF16::from_f32(0.), &[64, 4, 4], &Device::Cpu).await?;
    let view = parent.narrow(1, 0, 2)?;
    drop(parent);
    let error = pipeline
        .generate(PROMPT, view, options(), |event| {
            if let Event::Admitted {
                phase: Phase::Conditioning,
                bundle,
                ..
            } = event
            {
                assert_eq!(
                    bundle
                        .backings
                        .iter()
                        .find(|b| b.name.as_ref() == "request/initial_latents")
                        .unwrap()
                        .bytes,
                    2048
                );
                anyhow::bail!("checked full view backing");
            }
            anyhow::bail!("unexpected event");
        })
        .await
        .unwrap_err();
    assert_eq!(error.to_string(), "checked full view backing");
    let mut incompatible = sources().await?;
    incompatible.transformer.config.context_in_dim *= 2;
    assert!(Pipeline::new(incompatible, Device::Cpu, ResidentOptions::default()).is_err());
    let mut incompatible = sources().await?;
    incompatible.transformer.config.out_channels = 32;
    assert!(Pipeline::new(incompatible, Device::Cpu, ResidentOptions::default()).is_err());
    invalid = options();
    invalid.workspace.denoising = 64 * 1024 * 1024;
    let mut events = Vec::new();
    let error = pipeline
        .generate(PROMPT, initial(&Device::Cpu).await?, invalid, |event| {
            events.push(event_name(&event));
            Ok(())
        })
        .await
        .unwrap_err();
    assert!(
        error.downcast_ref::<clumsy_nn::resource::Denied>().is_some(),
        "{error:#}"
    );
    assert_eq!(
        events,
        ["admit Conditioning", "load Conditioning", "release Conditioning"]
    );
    let snapshot = progress.snapshot();
    assert_eq!(
        snapshot.completed_groups, 0,
        "denied DiT must not load any payload group"
    );
    let denied = snapshot.memory_admission.unwrap();
    assert_eq!(denied.phases[0].name.as_ref(), "denoising");
    let denoising_base = denied.peak_host_bytes - invalid.workspace.denoising;
    assert!(
        snapshot
            .resource_bundle
            .unwrap()
            .backings
            .iter()
            .any(|b| b.name.as_ref() == "request/prefix_kv")
    );
    assert_eq!(
        pipeline
            .generate(PROMPT, initial(&Device::Cpu).await?, options(), |_| Ok(()))
            .await?
            .shape(),
        &[4, 32, 64]
    );
    let mut bounded_options = options();
    bounded_options.workspace.denoising = 32 * 1024 * 1024;
    let limit = denoising_base + bounded_options.workspace.denoising;
    let mut bounded = Pipeline::new(
        sources().await?,
        Device::Cpu,
        ResidentOptions {
            phase_memory: clumsy_nn::resource::MemoryPolicy {
                host_bytes: Some(limit),
                ..Default::default()
            },
            ..Default::default()
        },
    )?;
    let mut encoder_bytes = 0;
    bounded
        .generate(PROMPT, initial(&Device::Cpu).await?, bounded_options, |event| {
            match event {
                Event::Loaded {
                    phase: Phase::Conditioning,
                    weight_bytes,
                    ..
                } => encoder_bytes = weight_bytes,
                Event::Admitted {
                    phase: Phase::Denoising,
                    report,
                    ..
                } => {
                    assert_eq!(report.peak_host_bytes, limit);
                    assert!(
                        encoder_bytes > 0 && report.peak_host_bytes + encoder_bytes > limit,
                        "overlapping the encoder would exceed the same limit"
                    );
                }
                _ => {}
            }
            Ok(())
        })
        .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn cpu_pipeline_rejects_in_memory_checkpoints() -> Result<()> {
    for component in ["text_encoder", "transformer", "decoder"] {
        let mut sources = sources().await?;
        let path = match component {
            "text_encoder" => fixtures::fixture("qwen3_vl").join("text_encoder/model.safetensors"),
            "transformer" => {
                fixtures::fixture("qwen_image21_dit").join("transformer/diffusion_pytorch_model.safetensors")
            }
            _ => fixtures::fixture("qwen_image21_vae").join("vae/diffusion_pytorch_model.safetensors"),
        };
        let bytes = std::fs::read(path)?;
        let retained = bytes.len() as u64;
        let owned = SourceArchive::from_bytes(&bytes)?.into_owned();
        drop(bytes);
        match component {
            "text_encoder" => sources.text_encoder.weights = owned,
            "transformer" => sources.transformer.weights = owned,
            _ => sources.decoder.weights = owned,
        }
        let progress = LoadProgress::default();
        let result = Pipeline::new(
            sources,
            Device::Cpu,
            ResidentOptions {
                retained_host_bytes: retained,
                phase_memory: clumsy_nn::resource::MemoryPolicy {
                    host_bytes: Some(3 * retained),
                    ..Default::default()
                },
                progress: Some(progress.clone()),
                ..Default::default()
            },
        );
        let Err(error) = result else {
            panic!("memory-backed {component} accepted before fork");
        };
        assert!(error.to_string().contains("file-backed"), "{component}: {error:#}");
        assert_eq!(progress.snapshot().completed_groups, 0);
        assert!(progress.snapshot().resource_bundle.is_none());
    }
    Ok(())
}

async fn failures(device: Device) -> Result<()> {
    let mut pipeline = Pipeline::new(sources().await?, device.clone(), ResidentOptions::default())?;
    let expected = to_le_bytes(
        &pipeline
            .generate(PROMPT, initial(&device).await?, options(), |_| Ok(()))
            .await?,
    )
    .await?;
    device.synchronize().await?;
    let baseline = used(&device)?;
    for stop in [
        "admit Conditioning",
        "load Conditioning",
        "release Conditioning",
        "admit Denoising",
        "load Denoising",
        "step 1",
        "step 2",
        "release Denoising",
        "admit Decoding",
        "load Decoding",
        "release Decoding",
    ] {
        let error = pipeline
            .generate(PROMPT, initial(&device).await?, options(), |event| {
                ensure!(event_name(&event) != stop, "injected observer failure at {stop}");
                Ok(())
            })
            .await
            .unwrap_err();
        assert!(error.to_string().contains("injected observer failure"), "{error:#}");
        assert_eq!(used(&device)?, baseline, "cleanup failed at {stop}");
        println!("PIPELINE_FAILURE_CLEANUP {device:?} {stop}");
    }
    assert_eq!(
        to_le_bytes(
            &pipeline
                .generate(PROMPT, initial(&device).await?, options(), |_| Ok(()))
                .await?
        )
        .await?,
        expected
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn cpu_pipeline_failure_cleanup() -> Result<()> {
    failures(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated Image 2.1 component fixtures"]
async fn cuda_pipeline_failure_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    failures(device).await
}

fn cancellations(device: Device) -> Result<()> {
    use std::{
        future::Future,
        task::Poll,
    };
    let progress = LoadProgress::default();
    let mut pipeline = clumsy_runtime::block_on(async {
        Pipeline::new(
            sources().await?,
            device.clone(),
            ResidentOptions {
                progress: Some(progress.clone()),
                ..Default::default()
            },
        )
    })?;
    let expected = clumsy_runtime::block_on(async {
        to_le_bytes(
            &pipeline
                .generate(PROMPT, initial(&device).await?, options(), |_| Ok(()))
                .await?,
        )
        .await
    })?;
    clumsy_runtime::block_on(device.synchronize())?;
    let baseline = used(&device)?;
    for stop in [
        "partial load",
        "load Conditioning",
        "load Denoising",
        "step 1",
        "load Decoding",
    ] {
        let latents = clumsy_runtime::block_on(initial(&device))?;
        let reached = Cell::new(false);
        clumsy_runtime::block_on(async {
            let mut future = std::pin::pin!(pipeline.generate(PROMPT, latents, options(), |event| {
                reached.set(if stop == "partial load" {
                    matches!(
                        event,
                        Event::Admitted {
                            phase: Phase::Conditioning,
                            ..
                        }
                    )
                } else {
                    event_name(&event) == stop
                });
                Ok(())
            }));
            std::future::poll_fn(|context| {
                if let Poll::Ready(result) = future.as_mut().poll(context) {
                    return Poll::Ready(Err(anyhow::anyhow!(
                        "request finished before cancellation at {stop}: {result:?}"
                    )));
                }
                let load = progress.snapshot();
                if reached.get()
                    && (stop != "partial load"
                        || (load.completed_groups > 0 && load.completed_groups < load.total_groups))
                {
                    return Poll::Ready(Ok(()));
                }
                Poll::Pending
            })
            .await
        })?;
        assert_eq!(
            used(&device)?,
            baseline,
            "cancelled request retains native backing at {stop}"
        );
        println!("PIPELINE_CANCEL_CLEANUP {device:?} {stop}");
    }
    let retried = clumsy_runtime::block_on(async {
        to_le_bytes(
            &pipeline
                .generate(PROMPT, initial(&device).await?, options(), |_| Ok(()))
                .await?,
        )
        .await
    })?;
    assert_eq!(retried, expected);
    Ok(())
}
#[test]
#[ignore = "generated Image 2.1 component fixtures"]
fn cpu_pipeline_cancellation_cleanup() -> Result<()> {
    cancellations(Device::Cpu)
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and generated Image 2.1 component fixtures"]
fn cuda_pipeline_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    cancellations(device)
}

#[cfg(feature = "ggml")]
struct Directory(PathBuf);
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn pipeline_rejects_packed_vae_at_construction() -> Result<()> {
    let dir =
        Directory(PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("pipeline-vae-{}", std::process::id())));
    std::fs::create_dir_all(&dir.0)?;
    let path = dir.0.join("vae.safetensors");
    let store = clumsy_nn::VarStore::new();
    let kernel = clumsy_tensor::quantized::quantize_direct(
        &creation::full(BF16::from_f32(0.), &[64, 64, 1, 1], &Device::Cpu).await?,
        clumsy_nn::QuantizedFormat::Q8_0,
    )
    .await?;
    store.insert_quantized_parameter("backing", kernel)?;
    store.alias("post_quant_conv.weight", "backing")?;
    store.save(&path).await?;
    let mut sources = sources().await?;
    sources.decoder.weights = SourceArchive::open(path).await?;
    let err = Pipeline::new(sources, Device::Cpu, ResidentOptions::default())
        .err()
        .expect("packed VAE admitted");
    assert!(err.to_string().contains("dense BF16 VAE"), "{err:#}");
    Ok(())
}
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
            .join(format!("image21-pipeline-{}-{stamp}", std::process::id())),
    );
    std::fs::create_dir_all(&directory.0)?;
    let encoder_path = directory.0.join("encoder.safetensors");
    let dit_path = directory.0.join("dit.safetensors");
    let encoder = TextEncoder::load(fixtures::fixture("qwen3_vl").join("text_encoder"), Device::Cpu).await?;
    encoder
        .placement()
        .export(
            &encoder_path,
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
    drop(encoder);
    let transformer = Transformer::load(fixtures::fixture("qwen_image21_dit").join("transformer"), Device::Cpu).await?;
    transformer
        .placement()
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
    drop(transformer);
    let mut first = sources().await?;
    let mut second = sources().await?;
    for source in [&mut first, &mut second] {
        source.text_encoder.weights = SourceArchive::open(&encoder_path).await?;
        source.transformer.weights = SourceArchive::open(&dit_path).await?;
    }
    Ok((directory, first, second))
}
#[cfg(feature = "ggml")]
async fn quantized(device: Device) -> Result<()> {
    let (_directory, first, second) = quantized_sources().await?;
    composition(device, first, second, true).await
}
#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "generated Image 2.1 component fixtures"]
async fn cpu_pipeline_q8_composition() -> Result<()> {
    quantized(Device::Cpu).await
}
#[cfg(all(feature = "ggml", feature = "cuda"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and generated Image 2.1 component fixtures"]
async fn cuda_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "select CLUMSY_DEVICE=cuda");
    quantized(device).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_pipeline_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    composition(device, sources().await?, sources().await?, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_pipeline_failure_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    failures(device).await
}

#[cfg(feature = "hip")]
#[test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
fn hip_pipeline_cancellation_cleanup() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    cancellations(device)
}

#[cfg(all(feature = "ggml", feature = "hip"))]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_pipeline_q8_composition() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "select CLUMSY_DEVICE=hip");
    quantized(device).await
}
