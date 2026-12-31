use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    PlacementProfile,
    Residency,
    Result,
    SourceArchive,
    Tensor,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::{
    DecoderConfig,
    LaneInput,
    TokenDecoder,
};
use clumsy_transformer::gemma::gemma4::{
    Config,
    Model,
};
use clumsy_transformer::{
    AutoTransformerModel,
    Logits,
    U24,
};
use serde::Deserialize;
use std::num::NonZeroUsize;
use std::{
    collections::BTreeMap,
    path::{
        Path,
        PathBuf,
    },
};
mod fixtures;
mod support;

#[test]
fn malformed_composite_config_returns_an_error() {
    for text in [
        serde_json::json!([]),
        serde_json::json!(3),
        serde_json::json!("bad"),
        serde_json::json!(false),
        serde_json::Value::Null,
    ] {
        assert!(Config::from_json(serde_json::json!({"image_token_id": 40, "text_config": text})).is_err());
    }
}

#[test]
fn explicit_empty_rope_scaling_wipes_both_gemma_rules() -> Result<()> {
    let mut json: serde_json::Value = serde_json::from_str(include_str!("fixtures/gemma4/config.json"))?;
    for empty in [serde_json::Value::Null, serde_json::json!({})] {
        json["rope_scaling"] = empty;
        let config = Config::from_json(json.clone())?;
        assert!(config.rope.is_empty(), "explicit scaling replaces the whole rule map");
    }
    Ok(())
}

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    schedules: BTreeMap<String, Vec<usize>>,
    device: String,
    tensor_file: String,
}
fn fixture() -> PathBuf {
    fixtures::fixture("gemma4")
}

#[clumsy_compute_macros::test]
#[ignore = "requires the published E2B-it target and assistant weights"]
async fn published_assistant_rejects_and_continues() -> Result<()> {
    use clumsy_transformer::{
        DraftOptions,
        Drafter,
        ModelLoadOptions,
        decoder::KvFormat,
    };
    let base = PathBuf::from(std::env::var("CLUMSY_GEMMA_TARGET")?);
    let head = PathBuf::from(std::env::var("CLUMSY_GEMMA_ASSISTANT")?);
    let device = Device::from_env()?;
    let options = |kind, path| ModelLoadOptions {
        draft_model: path,
        drafting: DraftOptions {
            drafter: kind,
            max_tokens: Some(4),
        },
        lanes: Some(DecoderConfig {
            block_size: 8,
            max_seq_len: 48,
            ..Default::default()
        }),
        kv_format: Some(KvFormat::Bf16),
        ..Default::default()
    };
    // Explicit MTP needs a head; Auto may omit it but cannot ignore a named,
    // incompatible donor. Neither failure should be an incidental I/O error.
    for (kind, path, reason) in [
        (Drafter::Mtp, None, "Gemma MTP requires an attached Gemma assistant"),
        (
            Drafter::Auto,
            Some(head.clone()),
            "Gemma assistant target geometry mismatch",
        ),
    ] {
        let error = AutoTransformerModel::load_with_options(fixture(), device.clone(), options(kind, path))
            .await
            .err()
            .context("incompatible or absent assistant was not rejected")?;
        ensure!(
            error.chain().any(|cause| cause.to_string().contains(reason)),
            "unexpected attachment error: {error:#}"
        );
    }
    // The first prompt is plain text; the second uses the target's chat template:
    // "List the first five prime numbers, separated by commas."
    let primes = &[
        2, 105, 2364, 107, 1613, 506, 1171, 3493, 8355, 4945, 236764, 15914, 684, 162760, 236761, 106, 107, 105, 4368,
        107,
    ];
    // Correct the comma after the first prime to a space, then leave all
    // subsequent choices to the target. Both generators receive the correction.
    let cases: &[(&[u32], Option<u32>)] = &[
        (&[2, 818, 5279, 529, 7001, 563], None),
        (primes, None),
        (primes, Some(236743)),
    ];
    let mut baseline = Vec::new();
    for donor in [None, Some(head)] {
        let attached = donor.is_some();
        let source = clumsy_transformer::PretrainedSource::resolve(
            base.to_str().unwrap(),
            clumsy_transformer::PretrainedOptions {
                local_files_only: true,
                ..Default::default()
            },
        )
        .await?;
        let model = source.load_model(device.clone(), options(Drafter::Auto, donor)).await?;
        // Honor all generation_config.json stops, including the end-of-turn token.
        let mut generator = model.into_generator(NonZeroUsize::new(48).unwrap())?;
        let (mut proposed, mut accepted) = (0, 0);
        for (i, &(prompt, correction)) in cases.iter().enumerate() {
            let id = generator.submit(Submission::new(prompt.iter().copied().map(U24::new).collect(), 24))?;
            let mut stream = Vec::new();
            while !generator.is_idle() {
                let step = generator.step().await?;
                ensure!(step.failed.is_empty(), "generation failed: {:?}", step.failed);
                if stream.len() == 1
                    && let Some(token) = correction
                {
                    assert_eq!(step.tokens[0].token.get(), token);
                    assert!(step.tokens[0].finish.is_none());
                    if attached {
                        assert_eq!(step.tokens.len(), 1, "the first proposal must be rejected");
                        assert!(step.processed_tokens > 1, "expected a verified draft block");
                    }
                }
                if !stream.is_empty() && step.tokens.last().is_some_and(|t| t.finish.is_none()) {
                    proposed += step.processed_tokens - 1;
                    accepted += step.tokens.len() - 1;
                }
                stream.extend(step.tokens.into_iter().map(|t| (t.token.get(), t.finish)));
                if stream.len() == 1
                    && let Some(token) = correction
                {
                    generator.force_tokens(id, &[U24::new(token)])?;
                }
            }
            eprintln!("Gemma attached={attached} prompt={i}: {stream:?}");
            ensure!(
                !stream.is_empty() && stream.last().is_some_and(|t| t.1.is_some()),
                "unfinished or empty stream"
            );
            if correction.is_some() {
                assert!(stream.len() > 2, "expected unforced continuation after the correction");
            }
            if attached {
                assert_eq!(stream, baseline[i]);
            } else {
                baseline.push(stream);
            }
        }
        eprintln!("Gemma attached={attached}: nonterminal proposals={proposed} accepted={accepted}");
        if attached {
            assert!(accepted > 0, "expected accepted proposals");
        } else {
            assert_eq!(proposed, 0);
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "seeded Gemma 4 text fixture: tests/fixture.py"]
async fn verified_prefix_continues_across_a_shared_sliding_window() -> Result<()> {
    use clumsy_transformer::decoder::{
        CacheState,
        DecoderStep,
        LaneStep,
        TokenModel,
    };
    use clumsy_transformer::gemma::gemma4::Cache;

    let model = Model::load(fixture(), Device::from_env()?).await?;
    assert_eq!(model.draft_head(), clumsy_transformer::DraftHeadInfo::None);
    assert_eq!(model.config().attention.sliding_window, 4);
    assert_eq!(model.config().attention.num_kv_shared_layers, 2);
    let layout = DecoderConfig {
        block_size: 2,
        max_seq_len: 10,
        ..Default::default()
    }
    .cache_layout()?;
    let mut trial = model.allocate_cache(layout).await?;
    let mut clean = model.allocate_cache(layout).await?;
    fn lane(position: u32, tokens: &[U24]) -> [LaneStep<'_>; 1] {
        [LaneStep {
            lane: 0,
            position,
            tokens,
            blocks: &[0, 1, 2, 3, 4],
            prepared: None,
            prepared_prefix: None,
        }]
    }
    let append = async |cache: &mut Cache, position, tokens: &[U24]| -> Result<Tensor> {
        let lanes = lane(position, tokens);
        let step = DecoderStep {
            lanes: &lanes,
            block_size: layout.block_size,
            max_seq_len: 10,
        };
        let rows =
            clumsy_nn::no_grad(model.forward_batch(cache, &step, Logits::All, None::<fn(String, &Tensor)>)).await?;
        cache.storage_mut().commit();
        Ok(rows)
    };
    let prefix = [1, 4, 8].map(U24::new);
    for cache in [&mut trial, &mut clean] {
        append(cache, 0, &prefix).await?;
    }
    let proposed = [9, 7, 6, 4, 8].map(U24::new);
    let lanes = lane(3, &proposed);
    let step = DecoderStep {
        lanes: &lanes,
        block_size: layout.block_size,
        max_seq_len: 10,
    };
    let rows = clumsy_nn::no_grad(model.forward_drafted(&mut trial, &step, None)).await?;
    assert_eq!(rows.layout().dim(0), proposed.len());
    let kept = &proposed[..2]; // anchor plus one proposal; rejected rows straddle the tail page.
    assert!(model.keep_drafted(&mut trial, &proposed[1..3]).await.is_err());
    model.keep_drafted(&mut trial, kept).await?;
    trial.storage_mut().commit();
    assert!(model.keep_drafted(&mut trial, kept).await.is_err());
    let expected = append(&mut clean, 3, kept).await?;
    compare(&rows.narrow(0, 0, kept.len())?, &expected, 0., "verified prefix logits").await?;
    let correction = [11].map(U24::new);
    compare(
        &append(&mut trial, 5, &correction).await?,
        &append(&mut clean, 5, &correction).await?,
        0.,
        "continuation after rejection",
    )
    .await
}
async fn compare(actual: &Tensor, expected: &Tensor, tolerance: f32, name: &str) -> Result<()> {
    let a = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let b = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    ensure!(a.numel() == b.numel(), "{name}: output extent mismatch");
    let a = a.as_slice::<f32>()?;
    let b = b.as_slice::<f32>()?;
    let failed: Vec<_> = a
        .iter()
        .zip(b.iter())
        .enumerate()
        .filter(|(_, (a, b))| !a.is_finite() || (*a - *b).abs() > tolerance + tolerance * b.abs())
        .collect();
    ensure!(
        failed.is_empty(),
        "{name}: {}/{} failing elements, first {:?}, atol=rtol={tolerance}",
        failed.len(),
        a.len(),
        failed.first()
    );
    Ok(())
}
async fn check_batched_decoder(device: Device) -> Result<()> {
    let model = Model::load(fixture(), device.clone()).await?;
    let budget = model
        .placement()
        .report()?
        .groups
        .iter()
        .map(|g| g.weight_bytes)
        .max()
        .unwrap();
    let profile = PlacementProfile {
        default_residency: Residency::Streamed,
        host_cache_bytes: 1 << 20,
        ..Default::default()
    };
    let streamed = Model::load_with_placement(fixture(), device.clone(), budget, Some(&profile)).await?;
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 16,
        block_size: 2,
        ..Default::default()
    };
    let mut decoders = [
        TokenDecoder::new(&model, config).await?,
        TokenDecoder::new(&streamed, config).await?,
    ];
    let mut independent = [model.session(16)?, model.session(16)?];
    let a = [1, 3, 10, 17, 24, 31, 6, 13, 2, 9, 16, 23, 30, 5, 12, 19].map(U24::new);
    let mut b = a;
    b.reverse();
    // Both fresh and cached six-token chunks exceed the local window. Shared
    // suffix layers must see the producer's whole attention-visible chunk.
    assert!(6 > model.config().attention.sliding_window);
    for decoder in &decoders {
        assert_eq!(
            decoder.info(0)?.history_groups,
            model.config().attention.num_hidden_layers - model.config().attention.num_kv_shared_layers
        );
    }
    let steps: &[(&[LaneInput<'_>], Logits)] = &[
        (
            &[
                LaneInput {
                    lane: 1,
                    tokens: &b[..2],
                },
                LaneInput {
                    lane: 0,
                    tokens: &a[..6],
                },
            ],
            Logits::All,
        ),
        (
            &[
                LaneInput {
                    lane: 0,
                    tokens: &a[6..7],
                },
                LaneInput {
                    lane: 1,
                    tokens: &b[2..3],
                },
            ],
            Logits::Last,
        ),
        (
            &[
                LaneInput {
                    lane: 1,
                    tokens: &b[3..9],
                },
                LaneInput {
                    lane: 0,
                    tokens: &a[7..8],
                },
            ],
            Logits::All,
        ),
        (
            &[LaneInput {
                lane: 1,
                tokens: &b[9..10],
            }],
            Logits::Last,
        ),
        (
            &[
                LaneInput {
                    lane: 1,
                    tokens: &b[..5],
                },
                LaneInput {
                    lane: 0,
                    tokens: &a[8..9],
                },
            ],
            Logits::All,
        ),
        (
            &[
                LaneInput {
                    lane: 0,
                    tokens: &a[9..10],
                },
                LaneInput {
                    lane: 1,
                    tokens: &b[5..6],
                },
            ],
            Logits::Last,
        ),
    ];
    for (step, &(inputs, logits)) in steps.iter().enumerate() {
        let untouched = decoders
            .iter()
            .map(|decoder| Ok((decoder.info(0)?, decoder.block_table(0)?.to_vec())))
            .collect::<Result<Vec<_>>>()?;
        if step == 4 {
            independent[1].reset();
            for (decoder, (info, blocks)) in decoders.iter_mut().zip(&untouched) {
                decoder.reset(1)?;
                assert_eq!((decoder.info(1)?.seq_len, decoder.info(1)?.active_bytes), (0, 0));
                assert_eq!(&decoder.info(0)?, info);
                assert_eq!(decoder.block_table(0)?, blocks);
            }
        }
        let mut expected = Vec::new();
        for input in inputs {
            expected.push(
                independent[input.lane as usize]
                    .forward_with(input.tokens, logits)
                    .await?,
            );
        }
        let rows: usize = inputs.iter().map(|lane| lane.tokens.len()).sum();
        for (mode, (decoder, (info, blocks))) in decoders.iter_mut().zip(&untouched).enumerate() {
            let mut embeddings = 0;
            let mut ple = 0;
            let mut layers = 0;
            let actual = decoder
                .append_with_observed(inputs, logits, |name, tensor| {
                    if name == "embedding" {
                        embeddings += 1;
                        assert_eq!(tensor.layout().dim(0), rows);
                    }
                    if name == "ple" {
                        ple += 1;
                        assert_eq!(
                            tensor.layout().dims().collect::<Vec<_>>(),
                            [
                                rows,
                                model.config().attention.num_hidden_layers,
                                model.config().ple.hidden_size_per_layer_input
                            ]
                        );
                    }
                    if name.ends_with(".input_norm") {
                        layers += 1;
                        assert_eq!(tensor.layout().dim(0), rows);
                    }
                })
                .await?;
            assert_eq!(
                (embeddings, ple, layers),
                (1, 1, model.config().attention.num_hidden_layers)
            );
            assert_eq!(
                actual.layout().dims().collect::<Vec<_>>(),
                [
                    if logits == Logits::All { rows } else { inputs.len() },
                    model.config().embedding.vocab_size
                ]
            );
            let mut offset = 0;
            for (input, reference) in inputs.iter().zip(&expected) {
                let rows = reference.layout().dim(0);
                compare(
                    &actual.narrow(0, offset, rows)?,
                    reference,
                    3e-5,
                    &format!(
                        "packed vs independent {device:?} streamed={} step {step} lane {}",
                        mode == 1,
                        input.lane
                    ),
                )
                .await?;
                assert_eq!(
                    decoder.info(input.lane)?.seq_len as usize,
                    independent[input.lane as usize].len()
                );
                offset += rows;
            }
            if step == 3 {
                assert_eq!(&decoder.info(0)?, info);
                assert_eq!(decoder.block_table(0)?, blocks);
            }
        }
        assert_eq!(
            streamed
                .placement()
                .stats()?
                .resident_weight_bytes
                .values()
                .sum::<u64>(),
            0
        );
    }
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_gemma4_packed_ragged_lanes() -> Result<()> {
    check_batched_decoder(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_gemma4_packed_ragged_lanes() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_batched_decoder(device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_gemma4_packed_ragged_lanes() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_batched_decoder(device).await
}
async fn inspect_trace(trace: Vec<(String, Tensor)>, path: &Path, backend: &str, tolerance: f32) -> Result<()> {
    let mut donor = SourceArchive::open(path.join(format!("trace-bf16-{backend}.safetensors"))).await?;
    let output = std::env::var_os("GEMMA4_TRACE_OUTPUT");
    let mut saved = Vec::new();
    for (point, tensor) in trace {
        let source = match point.as_str() {
            "embedding" => "model.embed_tokens.output".into(),
            "norm" => "model.norm.output".into(),
            "head" => "lm_head.output".into(),
            _ => {
                let parts: Vec<_> = point.split('.').collect();
                if parts.len() < 2 || parts[0] != "layer" {
                    continue;
                }
                let suffix = match parts.get(2).copied() {
                    None => "output",
                    Some("input_norm") => "input_layernorm.output",
                    Some("pre_mlp_input") => "pre_feedforward_layernorm.input",
                    Some("pre_mlp_norm") => "pre_feedforward_layernorm.output",
                    Some("attention") => "self_attn.o_proj.output",
                    Some("mlp") => "mlp.output",
                    _ => continue,
                };
                format!("model.layers.{}.{suffix}", parts[1])
            }
        };
        let value = donor.load_tensor(&source, &Device::Cpu).await?;
        let tensor = tensor.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
        if let Err(error) = compare(&tensor, &value, tolerance, &point).await {
            eprintln!("TRACE {error}");
        } else if let Err(error) = compare(&tensor, &value, 0., &point).await {
            eprintln!("TRACE exact-only diagnostic {error}");
        }
        if output.is_some() {
            let bytes: Vec<u8> = tensor
                .as_slice::<f32>()?
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            saved.push((point, tensor.layout().dims().collect::<Vec<_>>(), bytes));
        }
    }
    if let Some(output) = output {
        let views = saved
            .iter()
            .map(|(name, shape, bytes)| {
                Ok((
                    name.as_str(),
                    safetensors::tensor::TensorView::new(safetensors::Dtype::F32, shape.clone(), bytes)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        std::fs::write(output, safetensors::serialize(views, None)?)?;
    }
    Ok(())
}
async fn check(device: Device, backend: &str, tolerance: f32) -> Result<()> {
    let path = fixture();
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let model = Model::load(&path, device.clone()).await?;
    let mut auto = AutoTransformerModel::load(
        &path,
        device.clone(),
        clumsy_transformer::decoder::DecoderConfig {
            max_seq_len: reference.tokens.len() as u32,
            ..Default::default()
        },
    )
    .await?;
    let budget = model
        .placement()
        .report()?
        .groups
        .iter()
        .map(|g| g.weight_bytes)
        .max()
        .unwrap();
    let profile = PlacementProfile {
        default_residency: Residency::Streamed,
        host_cache_bytes: 1 << 20,
        ..Default::default()
    };
    let streamed = Model::load_with_placement(&path, device.clone(), budget, Some(&profile)).await?;
    for schedule in ["fresh", "cached", "single"] {
        let chunks = &reference.schedules[schedule];
        let mut resident = model.session(reference.tokens.len())?;
        auto.reset(0)?;
        let mut stream = streamed.session(reference.tokens.len())?;
        let mut offset = 0;
        for (step, &count) in chunks.iter().enumerate() {
            let name = format!("{schedule}.{step}");
            let tokens = &reference.tokens[offset..offset + count];
            let mut trace = Vec::new();
            let actual = resident
                .forward_with_observed(tokens, Logits::All, |name, tensor| trace.push((name, tensor.clone())))
                .await?;
            if std::env::var_os("CLUMSY_MODEL_TRACE").is_some() && name == "fresh.0" {
                inspect_trace(trace, &path, backend, tolerance).await?;
            }
            let target = expected.load_tensor(&format!("{name}.logits"), &Device::Cpu).await?;
            compare(
                &actual,
                &target,
                tolerance,
                &format!("Clumsy {device:?} vs HF {} {name}", reference.device),
            )
            .await?;
            compare(
                &auto.session(0)?.forward(tokens).await?,
                &actual.narrow(0, count - 1, 1)?,
                3e-5,
                &format!("Auto last vs direct {name}"),
            )
            .await?;
            if name == "fresh.0" {
                let all = clumsy_nn::no_grad(auto.forward(tokens, Logits::All)).await?;
                assert!(!all.requires_grad());
                compare(&all, &actual, 0., "Auto all vs direct").await?;
            }
            compare(
                &stream.forward_with(tokens, Logits::All).await?,
                &actual,
                0.,
                &format!("streamed vs resident {device:?} {name}"),
            )
            .await?;
            offset += count;
            assert_eq!(resident.len(), offset);
            assert_eq!(stream.len(), offset);
            assert_eq!(
                streamed
                    .placement()
                    .stats()?
                    .resident_weight_bytes
                    .values()
                    .sum::<u64>(),
                0
            );
        }
        resident.reset();
        assert!(resident.is_empty());
        auto.reset(0)?;
        assert!(auto.session(0)?.is_empty());
        assert!(resident.forward(&[]).await.is_err());
        assert!(
            resident
                .forward(&[U24::new(model.config().embedding.vocab_size as u32)])
                .await
                .is_err()
        );
        assert!(resident.is_empty());
        let mut independent = model.session(1)?;
        let first = independent.forward(&reference.tokens[..1]).await?;
        compare(
            &auto.session(0)?.forward(&reference.tokens[..1]).await?,
            &first,
            3e-5,
            "Auto reset and independent session",
        )
        .await?;
        compare(
            &resident.forward(&reference.tokens[..1]).await?,
            &first,
            0.,
            "reset and independent session",
        )
        .await?;
        assert!(independent.forward(&[U24::new(1)]).await.is_err());
        assert_eq!(independent.len(), 1);
    }
    let mut invalid: Config = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    invalid.attention.num_kv_shared_layers = invalid.attention.num_hidden_layers;
    assert!(
        Model::from_archive(
            invalid.clone(),
            SourceArchive::open(&path).await?,
            device.clone(),
            u64::MAX,
            None
        )
        .await
        .is_err()
    );
    invalid.attention.num_kv_shared_layers = 2;
    invalid.embedding.hidden_size += 1;
    assert!(
        Model::from_archive(invalid, SourceArchive::open(&path).await?, device, u64::MAX, None)
            .await
            .is_err()
    );
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn cpu_gemma4_prefill_cached_reset_and_streaming() -> Result<()> {
    check(Device::Cpu, "cpu", 3e-5).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and the selected model operation images"]
async fn cuda_gemma4_prefill_cached_reset_and_streaming() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check(device, "cuda", 3e-5).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_gemma4_prefill_cached_reset_and_streaming() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check(device, "cuda", 1e-2).await
}
