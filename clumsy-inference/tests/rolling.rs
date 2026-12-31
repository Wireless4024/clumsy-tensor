mod fixtures;

use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    DType,
    Device,
    Residency,
    Tensor,
    U24,
};
use clumsy_transformer::decoder::KvFormat;
use clumsy_transformer::qwen::qwen3_5::{
    ForwardPoint,
    LayerKind,
    Model,
    RollingOptions,
    WeightSource,
};
async fn equal(actual: &Tensor, expected: &Tensor) -> Result<()> {
    let actual = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    let expected = expected.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    ensure!(
        actual.layout().dims().eq(expected.layout().dims()),
        "rolling shape changed"
    );
    ensure!(
        actual.as_slice::<f32>()? == expected.as_slice::<f32>()?,
        "rolling changed stored values or forward arithmetic"
    );
    Ok(())
}
async fn check(device: Device) -> Result<()> {
    let path = fixtures::fixture("qwen3_5");
    let resident = Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let metadata = resident.placement().report()?;
    let base = metadata
        .groups
        .iter()
        .filter(|g| g.kind.as_ref() != "decoder_layer")
        .map(|g| g.weight_bytes)
        .sum::<u64>();
    let layer_bytes = metadata
        .groups
        .iter()
        .filter(|g| g.kind.as_ref() == "decoder_layer")
        .map(|g| g.weight_bytes)
        .sum::<u64>();
    let layer_capacity = metadata
        .groups
        .iter()
        .filter(|g| g.kind.as_ref() == "decoder_layer")
        .map(|g| g.weight_bytes + 16 * g.members.len() as u64)
        .max()
        .unwrap();
    let budget = base + 4 * layer_capacity;
    for source in [WeightSource::Pinned { budget: 1 << 20 }, WeightSource::Disk] {
        let mut options = RollingOptions::new(1 << 20);
        options.kv_format = Some(KvFormat::Bf16);
        options.source = source;
        options.loading.slot_bytes = 4096;
        let rolling = Model::load_rolling(&path, device.clone(), budget, options).await?;
        let report = rolling.streaming_report().unwrap();
        assert_eq!(report.slots, 4);
        assert_eq!(report.clusters.len(), 2);
        assert!(
            report
                .clusters
                .iter()
                .all(|c| c.groups.len() == 1 && c.capacity_bytes <= report.slot_allowance.unwrap())
        );
        assert!(report.placement.groups.iter().all(|g| g.residency
            == if g.kind.as_ref() == "decoder_layer" {
                Residency::Streamed
            } else {
                Residency::Resident
            }));
        let before = rolling.placement().stats()?;
        assert_eq!(before.resident_weight_bytes["model"], report.resident_bytes["model"]);
        assert_eq!(
            before.cache.host_bytes,
            if matches!(source, WeightSource::Disk) {
                0
            } else {
                report.host_payload_bytes
            }
        );
        let mut expected = resident.session(8)?;
        let mut actual = rolling.session(8)?;
        let tokens = [1, 3, 10, 17, 24, 31, 6, 13].map(U24::new);
        for tokens in [&tokens[..5], &tokens[5..6], &tokens[6..]] {
            let mut reference_state = Vec::new();
            let mut rolling_state = Vec::new();
            let reference = expected
                .forward_with_observed(tokens, Logits::All, |name, value| {
                    if matches!(name, ForwardPoint::State(..)) {
                        reference_state.push((name, value.clone()));
                    }
                })
                .await?;
            let output = actual
                .forward_with_observed(tokens, Logits::All, |name, value| {
                    if matches!(name, ForwardPoint::State(..)) {
                        rolling_state.push((name, value.clone()));
                    }
                })
                .await?;
            equal(&output, &reference).await?;
            assert_eq!(reference_state.len(), rolling_state.len());
            for ((name, value), (other, target)) in rolling_state.iter().zip(&reference_state) {
                assert_eq!(name, other);
                equal(value, target).await?;
            }
            assert_eq!(actual.len(), expected.len());
        }
        let warm = rolling.placement().stats()?;
        assert!(warm.cache.peak_allocated_bytes.iter().all(|&n| n <= budget));
        assert_eq!(warm.active_leases, 0);
        assert_eq!(
            warm.source.requested_bytes - before.source.requested_bytes,
            if matches!(source, WeightSource::Disk) {
                layer_bytes
            } else {
                0
            }
        );
        rolling.placement().trim_evictable()?;
        assert_eq!(
            rolling.placement().stats()?.resident_weight_bytes["model"],
            report.resident_bytes["model"]
        );
        actual.reset();
        expected.reset();
        equal(
            &actual.forward(&[U24::new(1)]).await?,
            &expected.forward(&[U24::new(1)]).await?,
        )
        .await?;
        let reloaded = rolling.placement().stats()?;
        assert_eq!(
            reloaded.source.requested_bytes - warm.source.requested_bytes,
            if matches!(source, WeightSource::Disk) {
                layer_bytes
            } else {
                0
            }
        );
        assert_eq!(
            reloaded.cache.miss_bytes - warm.cache.miss_bytes,
            report.clusters.iter().map(|c| c.capacity_bytes).sum::<u64>()
        );
        assert_eq!(reloaded.cache.host_bytes, before.cache.host_bytes);
        assert_eq!(
            reloaded.cache.staging_bytes,
            if matches!(source, WeightSource::Disk) { 8192 } else { 0 }
        );
        assert!(actual.forward(&[]).await.is_err());
        assert_eq!(actual.len(), 1);
        use clumsy_transformer::{
            Logits,
            decoder::{
                DecoderConfig,
                LaneInput,
                TokenDecoder,
            },
        };
        let mut batch = TokenDecoder::new(
            &rolling,
            DecoderConfig {
                lane_count: 2,
                max_seq_len: 8,
                block_size: 2,
                ..Default::default()
            },
        )
        .await?;
        let mut independent = [resident.session(8)?, resident.session(8)?];
        let mut other = tokens;
        other.reverse();
        for inputs in [
            [
                LaneInput {
                    lane: 1,
                    tokens: &other[..2],
                },
                LaneInput {
                    lane: 0,
                    tokens: &tokens[..4],
                },
            ],
            [
                LaneInput {
                    lane: 0,
                    tokens: &tokens[4..5],
                },
                LaneInput {
                    lane: 1,
                    tokens: &other[2..5],
                },
            ],
        ] {
            let output = batch
                .append_with(&inputs, Logits::All)
                .await?
                .to_device(&Device::Cpu)
                .await?
                .to_dtype(DType::F32)
                .await?;
            let mut offset = 0;
            for input in inputs {
                let expected = independent[input.lane as usize]
                    .forward_with(input.tokens, Logits::All)
                    .await?
                    .to_device(&Device::Cpu)
                    .await?
                    .to_dtype(DType::F32)
                    .await?;
                let actual = output.narrow(0, offset, input.tokens.len())?;
                ensure!(
                    actual.layout().dims().eq(expected.layout().dims()),
                    "packed rolling shape changed"
                );
                ensure!(
                    actual
                        .as_slice::<f32>()?
                        .iter()
                        .zip(expected.as_slice::<f32>()?.iter())
                        .all(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() <= 3e-5 + 3e-5 * b.abs()),
                    "packed rolling {device:?} {source:?} lane {} differs from independent resident",
                    input.lane
                );
                assert_eq!(
                    batch.info(input.lane)?.seq_len as usize,
                    independent[input.lane as usize].len()
                );
                offset += input.tokens.len();
            }
        }
    }
    #[cfg(feature = "ggml")]
    {
        use clumsy_transformer::{
            Logits,
            decoder::{
                DecoderConfig,
                LaneInput,
                TokenDecoder,
            },
        };
        let direct = Model::load(&path, device.clone()).await?;
        let c = direct.config();
        let token_bytes = c
            .decoder
            .layer_types
            .iter()
            .filter(|&&kind| kind == LayerKind::FullAttention)
            .count()
            * 2
            * c.attention.num_key_value_heads
            * c.attention.head_dim.div_ceil(32)
            * 34;
        let tokens = [1, 3, 10, 17].map(U24::new);
        for (source, kv_format) in [
            (WeightSource::Pinned { budget: 1 << 20 }, None),
            (WeightSource::Disk, Some(KvFormat::Q8_0)),
        ] {
            let mut options = RollingOptions::new(1 << 20);
            options.source = source;
            options.kv_format = kv_format;
            let rolling = Model::load_rolling(&path, device.clone(), budget, options).await?;
            let mut decoder = TokenDecoder::owned(
                rolling,
                DecoderConfig {
                    max_seq_len: 8,
                    ..Default::default()
                },
            )
            .await?;
            let mut reference = direct.session(8)?;
            for chunk in [&tokens[..3], &tokens[3..]] {
                let before = decoder.info(0)?;
                if before.seq_len > 0 {
                    let error = reference.forward_observed(chunk, |_, _| {}).await.unwrap_err();
                    assert!(format!("{error:#}").contains("select BF16 KV"), "{error:#}");
                    assert_eq!(reference.len(), before.seq_len as usize);
                }
                let output = decoder
                    .append_with(&[LaneInput { lane: 0, tokens: chunk }], Logits::All)
                    .await?;
                equal(&output, &reference.forward_with(chunk, Logits::All).await?).await?;
                if before.seq_len > 0 {
                    assert_eq!(decoder.info(0)?.active_bytes - before.active_bytes, token_bytes as u64);
                }
            }
        }
    }
    assert!(
        Model::load_rolling(&path, device.clone(), base, RollingOptions::new(1 << 20))
            .await
            .is_err()
    );
    assert!(
        Model::load_rolling(&path, device, budget, RollingOptions::new(1))
            .await
            .is_err()
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn cpu_qwen_rolling_sources_and_state() -> Result<()> {
    check(Device::Cpu).await
}

async fn check_smollm3(device: Device) -> Result<()> {
    use clumsy_transformer::decoder::{
        DecoderConfig,
        KvFormat,
    };
    use clumsy_transformer::{
        AutoTransformerModel,
        Logits,
        ModelLoadOptions,
        WeightStreaming,
    };
    let path = fixtures::fixture("smollm3");
    let lanes = DecoderConfig {
        max_seq_len: 16,
        ..Default::default()
    };
    let options = ModelLoadOptions {
        lanes: Some(lanes),
        kv_format: Some(KvFormat::Bf16),
        placement: if matches!(device, Device::Cpu) {
            "model.layers.[0..2]=cpu".into()
        } else {
            format!("model.embed_tokens=cpu;model.layers.[0..2]={device}")
        },
        ..Default::default()
    };
    let mut resident = AutoTransformerModel::load_with_options(&path, device.clone(), options.clone()).await?;
    let base = if matches!(device, Device::Cpu) { 1056 } else { 32 };
    let tokens = [1, 3, 10, 17, 24, 31, 6, 13].map(U24::new);
    for (slot_bytes, blocks) in [(3 * 3904, 2), (3904, 4), (2336, 8)] {
        for source in [WeightSource::Disk, WeightSource::Pinned { budget: 1 << 20 }] {
            let budget = base + 2 * slot_bytes;
            let mut streamed = AutoTransformerModel::load_with_options(
                &path,
                device.clone(),
                ModelLoadOptions {
                    weight_streaming: Some(WeightStreaming {
                        budget_bytes: budget,
                        slots: 2,
                        source,
                    }),
                    ..options.clone()
                },
            )
            .await?;
            let report = streamed.placement().report()?;
            assert_eq!(
                report
                    .blocks
                    .iter()
                    .filter(|block| block.members.keys().any(|name| name.starts_with("model.layers.")))
                    .count(),
                blocks
            );
            equal(
                &streamed.forward(&tokens[..5], Logits::All).await?,
                &resident.forward(&tokens[..5], Logits::All).await?,
            )
            .await?;
            let mut actual = streamed.session(0)?;
            let mut expected = resident.session(0)?;
            for tokens in [&tokens[..5], &tokens[5..6], &tokens[6..]] {
                equal(&actual.forward(tokens).await?, &expected.forward(tokens).await?).await?;
            }
            actual.reset();
            expected.reset();
            equal(
                &actual.forward(&tokens[..1]).await?,
                &expected.forward(&tokens[..1]).await?,
            )
            .await?;
            let stats = streamed.placement().stats()?;
            assert_eq!(stats.active_leases, 0);
            assert!(stats.cache.peak_allocated_bytes[0] <= budget);
            if blocks > 2 {
                assert!(stats.cache.evictions > 0);
                assert!(stats.cache.reused_allocations > 0);
            }
            assert_eq!(stats.cache.host_bytes == 0, matches!(source, WeightSource::Disk));
            resident.session(0)?.reset();
        }
    }
    let error = AutoTransformerModel::load_with_options(
        &path,
        device,
        ModelLoadOptions {
            weight_streaming: Some(WeightStreaming {
                budget_bytes: base + 2 * 1568,
                slots: 2,
                source: WeightSource::Disk,
            }),
            ..options
        },
    )
    .await
    .err()
    .expect("oversized leaf must fail")
    .to_string();
    assert!(
        error.contains("indivisible streaming group model.layers.0.mlp"),
        "{error}"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "generated model fixtures: see clumsy-inference/MANUAL_TESTS.md"]
async fn cpu_smollm3_budgeted_sources_and_cached_decode() -> Result<()> {
    check_smollm3(Device::Cpu).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated model fixtures, CUDA and selected model operation images"]
async fn cuda_smollm3_budgeted_sources_and_cached_decode() -> Result<()> {
    check_smollm3(Device::cuda(0)?).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated model fixtures, native HIP and current kernel images"]
async fn hip_smollm3_budgeted_sources_and_cached_decode() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check_smollm3(device).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated model fixtures, CUDA and selected model operation images"]
async fn cuda_qwen_rolling_sources_and_state() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check(device).await
}
#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires generated model fixtures, native HIP and current kernel images"]
async fn hip_qwen_rolling_sources_and_state() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    check(device).await
}
