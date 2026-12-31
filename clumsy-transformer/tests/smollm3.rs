use anyhow::Context;
use clumsy_nn::{
    DType,
    Device,
    LoadMode,
    ModelSpec,
    Module,
    ModuleConfiguration,
    ModuleRegistry,
    ModuleSpec,
    Result,
    SerializableModule,
    SourceArchive,
    Tensor,
    TensorMut,
    VarBuilder,
    VarStore,
};
#[cfg(any(feature = "cuda", feature = "hip"))]
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::chat::{
    ChatDate,
    ChatTokenizer,
    Message,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::decoder::{
    Admission,
    ContinuousBatcher,
    DecoderConfig,
    FinishReason,
    KvFormat,
    LaneInput,
    TokenDecoder,
    U24,
};
use clumsy_transformer::gated_mlp::{
    Mlp,
    MlpConfig,
};
use clumsy_transformer::smollm::smollm3::{
    Cache,
    Config,
    ForwardPoint,
    Model,
    ROPE,
};
use serde::Deserialize;
use std::num::NonZeroUsize;
mod fixtures;
mod support;

/// The one physical buffer of a single-pool BF16, FP8 or Q8_0 KV cache. A
/// TurboQuant pool keeps two.
fn single_storage(cache: &Cache) -> Tensor {
    let mut storages = cache.storages();
    assert_eq!(storages.len(), 1, "expected one KV buffer");
    storages.remove(0)
}

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    prefix_logits: Vec<Vec<f32>>,
    device: String,
    dtype: String,
    bf16_attention: bool,
    scheduled_logits: std::collections::BTreeMap<String, Vec<Vec<f32>>>,
}
impl Reference {
    fn tolerance(&self, actual: &Tensor) -> f32 {
        #[cfg(feature = "hip")]
        if matches!(actual.device(), clumsy_nn::DeviceRef::Hip(_))
            && actual.dtype() == DType::BF16
            && self.dtype == "bfloat16"
            && self.device.split(':').next() == Some("cuda")
        {
            return 1e-2;
        }
        let _ = actual;
        3e-5
    }
}
fn checkpoint() -> Result<(Config, SourceArchive<'static>)> {
    Ok((
        Config::from_json(fixtures::json("smollm3/config.json")?)?,
        fixtures::archive("smollm3/model.safetensors")?,
    ))
}
fn fixture() -> Result<(Config, SourceArchive<'static>, Reference)> {
    let (config, source) = checkpoint()?;
    Ok((config, source, fixtures::json("smollm3/reference-bf16-cuda.json")?))
}
async fn matches(actual: &Tensor, expected: &[f32], tolerance: f32) -> Result<()> {
    let cpu = actual.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
    assert_eq!(cpu.numel(), expected.len());
    for (index, (&actual, &expected)) in cpu.as_slice::<f32>()?.iter().zip(expected).enumerate() {
        anyhow::ensure!(
            actual.is_finite() && (actual - expected).abs() <= tolerance + tolerance * expected.abs(),
            "logit {index}: actual={actual}, reference={expected}, atol=rtol={tolerance}"
        );
    }
    Ok(())
}
async fn matches_schedule(actual: &Tensor, reference: &Reference, name: &str, ends: &[usize]) -> Result<()> {
    assert_eq!(actual.dtype(), DType::BF16);
    let scheduled = reference.scheduled_logits.get(name).with_context(|| {
        format!("missing BF16 schedule {name}; regenerate with clumsy-transformer/tests/fixture.py")
    })?;
    anyhow::ensure!(scheduled.len() == ends.len(), "wrong reference row count for {name}");
    let vocab = reference.prefix_logits[0].len();
    assert_eq!(actual.shape(), [ends.len(), vocab]);
    for (row, &end) in ends.iter().enumerate() {
        let expected = &scheduled[row];
        matches(&actual.narrow(0, row, 1)?, expected, reference.tolerance(actual))
            .await
            .with_context(|| format!("{name}, row {row}, prefix {end}"))?;
    }
    Ok(())
}
async fn check_model<M: Module>(model: &Model<M>, reference: &Reference) -> Result<()> {
    let dtype = DType::BF16;
    assert_eq!(model.dtype(), dtype);
    anyhow::ensure!(
        reference.dtype == "bfloat16" && reference.bf16_attention,
        "model/reference dtype mismatch; regenerate with clumsy-transformer/tests/fixture.py"
    );
    let limit = reference.tokens.len();
    for end in 1..=limit {
        let mut fresh = model.session(limit)?;
        let logits = fresh
            .forward_observed(&reference.tokens[..end], |_, value| assert_eq!(value.dtype(), dtype))
            .await?;
        assert_eq!(logits.dtype(), dtype);
        assert_eq!(logits.shape(), [1, model.config().embedding.vocab_size]);
        matches(&logits, &reference.prefix_logits[end - 1], reference.tolerance(&logits))
            .await
            .with_context(|| format!("fresh prefix {end}: {:?}", &reference.tokens[..end]))?;
    }
    let mut cached = model.session(limit)?;
    for (start, end) in [(0, 2), (2, 3), (3, 5), (5, 6)] {
        matches_schedule(
            &cached.forward(&reference.tokens[start..end]).await?,
            reference,
            &format!("cached-{end}"),
            &[end],
        )
        .await
        .with_context(|| format!("cached chunk {start}..{end}: {:?}", &reference.tokens[start..end]))?;
        assert_eq!(cached.len(), end);
    }
    assert!(cached.forward(&[U24::new(1)]).await.is_err());
    assert_eq!(cached.len(), limit);
    cached.reset();
    assert!(cached.is_empty());
    assert!(cached.forward(&[]).await.is_err());
    assert!(
        cached
            .forward(&[U24::new(model.config().embedding.vocab_size as u32)])
            .await
            .is_err()
    );
    assert!(cached.is_empty());
    matches_schedule(
        &cached.forward(&reference.tokens[..3]).await?,
        reference,
        "reset-3",
        &[3],
    )
    .await?;
    assert_eq!(cached.len(), 3);
    assert!(cached.forward(&[U24::new(U24::MAX)]).await.is_err());
    assert_eq!(cached.len(), 3);
    matches_schedule(
        &cached.forward(&reference.tokens[3..4]).await?,
        reference,
        "reset-4",
        &[4],
    )
    .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn bf16_reference_prefill_cached_chunks_and_reset() -> Result<()> {
    let (config, source, reference) = fixture()?;
    let model: Model<Mlp> = Model::from_archive(config, source, Device::Cpu)
        .await?
        .with_kv_format(KvFormat::Bf16);
    check_model(&model, &reference).await
}

#[test]
fn kv_format_configuration() -> Result<()> {
    assert_eq!(
        KvFormat::default(),
        if cfg!(feature = "ggml") {
            KvFormat::Q8_0
        } else {
            KvFormat::Bf16
        }
    );
    for (text, format) in [
        ("bf16", KvFormat::Bf16),
        ("fp8", KvFormat::Fp8),
        ("q8_0", KvFormat::Q8_0),
        ("turboquant:8:8", KvFormat::TurboQuant { k: 8, v: 8 }),
        ("turboquant:6:4", KvFormat::TurboQuant { k: 6, v: 4 }),
        ("turboquant:1:8", KvFormat::TurboQuant { k: 1, v: 8 }),
    ] {
        assert_eq!(text.parse::<KvFormat>()?, format);
        assert_eq!(format.to_string(), text);
    }
    for text in [
        "",
        "q8",
        "turboquant:8",
        "turboquant:0:8",
        "turboquant:8:9",
        "turboquant:6:4:2",
    ] {
        assert!(text.parse::<KvFormat>().is_err(), "{text}");
    }
    Ok(())
}

#[test]
fn kv_format_environment() -> Result<()> {
    // Subprocess environments avoid mutating process state under parallel tests.
    if let Ok(expected) = std::env::var("_CLUMSY_TEST_KV_FORMAT") {
        let actual = KvFormat::from_env();
        match expected.as_str() {
            "default" => assert_eq!(actual?, KvFormat::default()),
            "invalid" => assert!(actual.unwrap_err().to_string().contains("CLUMSY_KV_CACHE_TYPE")),
            value => assert_eq!(actual?, value.parse::<KvFormat>()?),
        }
        return Ok(());
    }
    for value in [
        None,
        Some("bf16"),
        Some("fp8"),
        Some("q8_0"),
        Some("turboquant:6:4"),
        Some("invalid"),
    ] {
        let mut command = std::process::Command::new(std::env::current_exe()?);
        command
            .args(["--exact", "kv_format_environment"])
            .env("_CLUMSY_TEST_KV_FORMAT", value.unwrap_or("default"))
            .env_remove("CLUMSY_KV_CACHE_TYPE");
        if let Some(value) = value {
            command.env("CLUMSY_KV_CACHE_TYPE", value);
        }
        let output = command.output()?;
        assert!(
            output.status.success(),
            "{value:?}: {}{}",
            clumsy_simd::utf8::from_utf8_lossy(&output.stdout),
            clumsy_simd::utf8::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn encoded_cache_selection_budget_and_reset() -> Result<()> {
    let (config, source) = checkpoint()?;
    let tokens = [1, 2, 3, 4, 5].map(U24::new);
    let dim = config.attention.head_dim();
    let mut model = Model::from_archive(config, source, Device::from_env()?).await?;
    assert_eq!(model.kv_format(), KvFormat::default());
    let config = DecoderConfig {
        max_seq_len: tokens.len() as u32,
        block_size: 2,
        cache_mode: clumsy_transformer::decoder::CacheMode::Host,
        ..Default::default()
    };
    for format in [
        None,
        Some(KvFormat::TurboQuant { k: 8, v: 8 }),
        Some(KvFormat::TurboQuant { k: 6, v: 4 }),
        Some(KvFormat::Fp8),
        Some(KvFormat::Bf16),
    ] {
        if let Some(format) = format {
            model = model.with_kv_format(format);
        }
        let format = model.kv_format();
        let mut decoder = TokenDecoder::new(&model, config).await?;
        let storage = decoder.cache().storages();
        let expected_storage = match format {
            KvFormat::Bf16 => vec![DType::BF16],
            KvFormat::Fp8 | KvFormat::Q8_0 => vec![DType::U8],
            KvFormat::TurboQuant { .. } => vec![DType::U8, DType::F32],
            other => anyhow::bail!("no expected cache storage for {other:?}"),
        };
        assert_eq!(storage.iter().map(Tensor::dtype).collect::<Vec<_>>(), expected_storage);
        let payload = storage
            .iter()
            .map(|value| value.numel() * value.dtype().size_in_bytes())
            .sum::<usize>();
        let parameters = match format {
            KvFormat::TurboQuant { k, v } => (2 * dim * dim + (1usize << k) + (1usize << v)) * 4,
            _ => 0,
        };
        assert_eq!(decoder.usage().allocated_bytes as usize, payload + parameters);
        assert_eq!(
            decoder.usage().kv_bytes_by_device.values().sum::<u64>() as usize,
            payload + parameters
        );
        let too_small = DecoderConfig {
            max_cache_bytes: parameters as u64,
            ..config
        };
        assert!(TokenDecoder::new(&model, too_small).await.is_err());
        let rounded = TokenDecoder::new(
            &model,
            DecoderConfig {
                max_cache_bytes: decoder.usage().allocated_bytes - 1,
                ..config
            },
        )
        .await?;
        assert_eq!(rounded.usage().capacity_blocks + 1, decoder.usage().capacity_blocks);
        let mut expected = None;
        for pass in 0..2 {
            decoder.clear();
            decoder
                .append(&[LaneInput {
                    lane: 0,
                    tokens: &tokens[..3],
                }])
                .await?;
            if pass == 1 {
                decoder.offload(0).await?;
                let saved = decoder.usage().host_bytes;
                assert!(saved > 0);
                assert_eq!(decoder.info(0)?.host_bytes, saved, "{format:?}");
                decoder.restore(0).await?;
                // The restored lane keeps its host copy as a backup without charging it again.
                assert_eq!(decoder.usage().host_bytes, saved, "{format:?}");
                assert_eq!(decoder.info(0)?.host_bytes, saved, "{format:?}");
                // Continue from the restored pages alone.
                decoder.evict_host(0)?;
                assert_eq!(decoder.usage().host_bytes, 0, "{format:?}");
            }
            let logits = decoder
                .append(&[LaneInput {
                    lane: 0,
                    tokens: &tokens[3..],
                }])
                .await?
                .to_device(&Device::Cpu)
                .await?;
            assert!(
                logits
                    .as_slice::<clumsy_nn::BF16>()?
                    .iter()
                    .all(|value| value.to_f32().is_finite())
            );
            let bits = logits
                .as_slice::<clumsy_nn::BF16>()?
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>();
            if let Some(expected) = &expected {
                assert_eq!(&bits, expected);
            } else {
                expected = Some(bits);
            }
        }
    }
    let model = model.with_kv_format(KvFormat::TurboQuant { k: 0, v: 8 });
    assert!(TokenDecoder::new(&model, config).await.is_err());
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn obsolete_prefix_eviction_preserves_shared_lanes_and_cached_branches() -> Result<()> {
    let (config, source, reference) = fixture()?;
    let model = Model::from_archive(config, source, Device::Cpu).await?;
    let tokens = &reference.tokens;
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 6,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let allocated = decoder.usage().allocated_bytes;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens[..4],
        }])
        .await?;
    assert_eq!(decoder.reuse_prefix(1, &tokens[..2])?, 2);
    let shared = decoder.block_table(1)?.to_vec();
    decoder.reset(0)?;
    assert_eq!(decoder.evict_prefix(&tokens[..4], 0), 1);
    assert_eq!(decoder.block_table(1)?, shared);
    assert_eq!(decoder.usage().live_references, 1);
    let other = [21, 22, 23, 24].map(U24::new);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &other,
        }])
        .await?;
    let actual = decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &tokens[2..],
        }])
        .await?;
    let mut control = model.session(6)?;
    control.forward(&tokens[..2]).await?;
    let expected = control.forward(&tokens[2..]).await?.to_dtype(DType::F32).await?;
    matches(&actual, &expected.as_slice::<f32>()?, 3e-5).await?;
    assert_eq!(decoder.usage().allocated_bytes, allocated);
    decoder.clear();
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens[..4],
        }])
        .await?;
    decoder.reset(0)?;
    let branch = [tokens[0], tokens[1], U24::new(17), U24::new(18)];
    assert_eq!(decoder.reuse_prefix(1, &branch)?, 2);
    decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &branch[2..],
        }])
        .await?;
    decoder.reset(1)?;
    assert_eq!(
        decoder.evict_prefix(&tokens[..4], 0),
        1,
        "another cached branch must keep its ancestor"
    );
    assert_eq!(decoder.reuse_prefix(0, &branch)?, 4);
    decoder.reset(0)?;
    assert_eq!(
        decoder.evict_prefix(&branch, 2),
        1,
        "idle session protection retains complete leading blocks"
    );
    assert_eq!(decoder.reuse_prefix(1, &tokens[..2])?, 2);
    decoder.reset(1)?;
    assert_eq!(decoder.evict_prefix(&tokens[..2], 0), 1);
    assert_eq!(decoder.usage().cached_blocks, 0);
    assert_eq!(decoder.usage().allocated_bytes, allocated);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "requires explicit CLUMSY_DEVICE/CLUMSY_PLACEMENT and current native kernel images"]
async fn placed_model_preserves_cached_chunks_and_reset() -> Result<()> {
    let (config, source, reference) = fixture()?;
    let profile = clumsy_nn::PlacementProfile::from_spec(&std::env::var("CLUMSY_PLACEMENT")?)?;
    let placement = clumsy_nn::Placement::from_profile(source, Device::from_env()?, &profile, None)?;
    let model = Model::from_variables(config, placement.builder(DType::BF16)?)
        .await?
        .with_kv_format(KvFormat::Bf16);
    let report = placement.resolve(Some(&profile))?;
    eprintln!("PLACED_CACHE {}", report.to_json()?);
    placement.materialize_resident().await?;
    check_model(&model, &reference).await?;
    assert_eq!(placement.stats()?.active_leases, 0);
    Ok(())
}

async fn check_batched_decoder(model: &Model, reference: &Reference) -> Result<()> {
    let tokens = &reference.tokens;
    let mut decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            lane_count: 3,
            max_seq_len: 6,
            block_size: 2,
            ..Default::default()
        },
    )
    .await?;
    let storage = single_storage(decoder.cache());
    assert_eq!(storage.dtype(), DType::BF16);
    assert_eq!(decoder.usage().capacity_blocks, 9);
    let config = model.config();
    assert_eq!(
        storage.numel(),
        config.decoder.num_hidden_layers
            * 2
            * 18
            * config.attention.num_key_value_heads.get()
            * config.attention.head_dim()
    );
    let mut embeddings = 0;
    let mut layers = 0;
    let mut qkv = 0;
    let logits = decoder
        .append_observed(
            &[
                LaneInput {
                    lane: 0,
                    tokens: &tokens[..4],
                },
                LaneInput {
                    lane: 1,
                    tokens: &tokens[..2],
                },
            ],
            |point, tensor| match point {
                ForwardPoint::Embedding => {
                    embeddings += 1;
                    assert_eq!(tensor.layout().dim(0), 6);
                }
                ForwardPoint::LayerOutput(_) => {
                    layers += 1;
                    assert_eq!(tensor.layout().dim(0), 6);
                }
                ForwardPoint::Query(_) | ForwardPoint::Key(_) | ForwardPoint::Value(_) => {
                    qkv += 1;
                    let heads = if matches!(point, ForwardPoint::Query(_)) {
                        config.attention.num_attention_heads.get()
                    } else {
                        config.attention.num_key_value_heads.get()
                    };
                    assert_eq!(
                        tensor.layout().dims().collect::<Vec<_>>(),
                        [6, heads, config.attention.head_dim()]
                    );
                }
                ForwardPoint::FinalNorm | ForwardPoint::Logits => {
                    assert_eq!(tensor.layout().dim(0), 2)
                }
            },
        )
        .await?;
    assert_eq!((embeddings, layers), (1, model.config().decoder.num_hidden_layers));
    assert_eq!(qkv, 3 * model.config().decoder.num_hidden_layers);
    matches_schedule(&logits, reference, "batch-prefill", &[4, 2]).await?;
    assert_eq!(decoder.block_table(0)?[0], decoder.block_table(1)?[0]);
    assert_eq!(decoder.usage().live_blocks, 2);
    assert_eq!(decoder.usage().live_references, 3);
    let logits = decoder
        .append(&[
            LaneInput {
                lane: 0,
                tokens: &tokens[4..5],
            },
            LaneInput {
                lane: 1,
                tokens: &tokens[2..],
            },
        ])
        .await?;
    matches_schedule(&logits, reference, "batch-append", &[5, 6]).await?;
    assert_eq!(decoder.reuse_prefix(2, &tokens[..4])?, 4);
    assert_eq!(decoder.block_table(2)?, &decoder.block_table(0)?[..2]);
    let logits = decoder
        .append(&[LaneInput {
            lane: 2,
            tokens: &tokens[4..],
        }])
        .await?;
    matches_schedule(&logits, reference, "batch-reuse", &[6]).await?;
    assert_eq!(decoder.block_table(2)?, decoder.block_table(1)?);
    let live = decoder.block_table(0)?.to_vec();
    // Recycle more unique prefixes than the fixed pool can retain, with other lanes pinned.
    for token in 16..20 {
        decoder.reset(2)?;
        let prompt = [U24::new(token); 6];
        let logits = decoder
            .append(&[LaneInput {
                lane: 2,
                tokens: &prompt,
            }])
            .await?;
        let expected = model
            .session(6)?
            .forward(&prompt)
            .await?
            .to_device(&Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?;
        matches(&logits, &expected.as_slice::<f32>()?, 3e-5).await?;
        assert_eq!(decoder.block_table(0)?, live);
        assert!(storage.shares_storage(&single_storage(decoder.cache())));
        assert_eq!(decoder.usage().capacity_blocks, 9);
    }
    let before = decoder.usage();
    assert!(
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens[..2]
            }])
            .await
            .is_err()
    );
    assert_eq!(decoder.info(0)?.seq_len, 5);
    assert_eq!(decoder.usage(), before);
    let logits = decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens[5..],
        }])
        .await?;
    matches_schedule(&logits, reference, "batch-tail", &[6]).await?;
    for lane in 0..3 {
        decoder.reset(lane)?;
    }
    assert_eq!(decoder.usage().live_blocks, 0);
    assert_eq!(decoder.reuse_prefix(1, &tokens[..4])?, 4);
    let logits = decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &tokens[4..],
        }])
        .await?;
    matches_schedule(&logits, reference, "batch-reset-reuse", &[6]).await?;
    assert!(storage.shares_storage(&single_storage(decoder.cache())));
    Ok(())
}

async fn greedy_tokens(model: &Model, prompt: &[U24], count: usize) -> Result<Vec<U24>> {
    let mut session = model.session(prompt.len() + count)?;
    let mut logits = session.forward(prompt).await?;
    let mut tokens = Vec::new();
    for index in 0..count {
        let token = extreme_index(&logits, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?[0];
        tokens.push(U24::new(token));
        if token == model.config().decoder.eos_token_id || index + 1 == count {
            break;
        }
        logits = session.forward(&[U24::new(token)]).await?;
    }
    Ok(tokens)
}

async fn check_continuous_batcher(device: Device, replay: bool) -> Result<()> {
    let (config, source, reference) = fixture()?;
    let model = Model::from_archive(config, source, device).await?;
    let model = if replay {
        model.without_native_replay().with_native_replay()?
    } else {
        model.without_native_replay()
    };
    check_generation(&model, &reference).await
}
async fn check_generation(model: &Model, reference: &Reference) -> Result<()> {
    let tokens = &reference.tokens;
    let expected = greedy_tokens(model, &reference.tokens[..3], 4).await?;
    assert_eq!(expected.len(), 4);
    let short = greedy_tokens(model, &reference.tokens[..5], 1).await?;
    let mut batcher = ContinuousBatcher::new(
        model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            block_size: 2,
            ..Default::default()
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    let storage = single_storage(batcher.decoder().cache());
    let a = batcher.submit(Submission::new(tokens[..3].to_vec(), 4))?;
    let b = batcher.submit(Submission::new(tokens[..5].to_vec(), 1))?;
    let first = batcher.step().await?;
    assert_eq!(
        first.admitted,
        [
            Admission {
                request: a,
                lane: 0,
                cached_tokens: 0
            },
            Admission {
                request: b,
                lane: 1,
                cached_tokens: 0
            },
        ]
    );
    assert_eq!(first.processed_tokens, 4);
    assert!(first.tokens.is_empty());
    assert_eq!(batcher.decoder().block_table(0)?, batcher.decoder().block_table(1)?);
    let second = batcher.step().await?;
    assert_eq!(second.processed_tokens, 3);
    assert_eq!(second.tokens.len(), 1);
    assert_eq!(
        (
            second.tokens[0].request,
            second.tokens[0].token,
            second.tokens[0].finish
        ),
        (a, expected[0], None)
    );
    let third = batcher.step().await?;
    assert_eq!(third.tokens.len(), 2);
    assert_eq!((third.tokens[0].request, third.tokens[0].token), (a, expected[1]));
    assert_eq!(
        (third.tokens[1].request, third.tokens[1].token, third.tokens[1].finish),
        (b, short[0], Some(FinishReason::TokenLimit))
    );
    let c = batcher.submit(Submission::new(tokens[..3].to_vec(), 2))?;
    let fourth = batcher.step().await?;
    assert_eq!(
        fourth.admitted,
        [Admission {
            request: c,
            lane: 1,
            cached_tokens: 2
        }]
    );
    assert_eq!(fourth.processed_tokens, 2); // C reuses its first full prefix block.
    assert_eq!(fourth.tokens.len(), 2);
    assert_eq!((fourth.tokens[0].request, fourth.tokens[0].token), (a, expected[2]));
    assert_eq!((fourth.tokens[1].request, fourth.tokens[1].token), (c, expected[0]));
    assert_eq!(
        batcher.decoder().block_table(0)?[0],
        batcher.decoder().block_table(1)?[0]
    );
    assert_eq!(batcher.decoder().usage().reused_tokens, 2);
    assert!(batcher.cancel(a));
    assert!(!batcher.cancel(a));
    let queued = batcher.submit(Submission::new(tokens[..3].to_vec(), 1))?;
    assert!(batcher.cancel(queued));
    let last = batcher.step().await?;
    assert!(last.admitted.is_empty());
    assert_eq!(last.tokens.len(), 1);
    assert_eq!(
        (last.tokens[0].request, last.tokens[0].token, last.tokens[0].finish),
        (c, expected[1], Some(FinishReason::TokenLimit))
    );
    assert!(batcher.is_idle());
    assert_eq!(batcher.decoder().usage().live_blocks, 0);
    assert!(storage.shares_storage(&single_storage(batcher.decoder().cache())));
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn batching_shared_prefix_and_fixed_slab_work_together() -> Result<()> {
    let (config, source, reference) = fixture()?;
    check_batched_decoder(
        &Model::from_archive(config, source, Device::Cpu)
            .await?
            .with_kv_format(KvFormat::Bf16),
        &reference,
    )
    .await?;
    check_continuous_batcher(Device::Cpu, false).await
}

#[cfg(any(feature = "cuda", feature = "hip"))]
async fn check_native_replay(model: Model, reference: &Reference, format: KvFormat) -> Result<()> {
    let model = model.with_kv_format(format);
    let tokens = &reference.tokens;
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 8,
        block_size: 4,
        ..Default::default()
    };
    let mut decoder = TokenDecoder::new(&model, config).await?;
    let mut eager = TokenDecoder::new(&model, config).await?;
    macro_rules! compare {
        ($actual:expr,$name:expr,$ends:expr,$inputs:expr) => {
            if format == KvFormat::Bf16 {
                matches_schedule($actual, reference, $name, $ends).await?;
            }
            let expected = eager.append_observed($inputs, |_, _| {}).await?;
            assert_eq!(
                to_le_bytes($actual).await?,
                to_le_bytes(&expected).await?,
                "{format:?} exact replay versus eager, {}",
                $name
            );
            let expected = expected
                .reshape(&[expected.numel()])?
                .to_device(&Device::Cpu)
                .await?
                .to_dtype(DType::F32)
                .await?;
            matches(
                &($actual).reshape(&[($actual).numel()])?,
                &expected.as_slice::<f32>()?,
                reference.tolerance($actual),
            )
            .await
            .with_context(|| format!("{format:?} replay versus eager, {}", $name))?;
        };
    }
    let storage = single_storage(decoder.cache());
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[..2],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[..1],
        },
    ];
    let prefill = decoder.append(&inputs).await?;
    compare!(&prefill, "replay-prefill", &[2, 1], &inputs);
    assert_eq!(decoder.cache().replay_stats().captures, 0);
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[2..3],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[1..2],
        },
    ];
    let first = decoder.append(&inputs).await?;
    compare!(&first, "replay-first", &[3, 2], &inputs);
    let first_snapshot = first.copy().await?;
    let pages = [decoder.block_table(0)?[0], decoder.block_table(1)?[0]];
    assert_eq!(decoder.cache().replay_stats().captures, 1);
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[3..4],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[2..3],
        },
    ];
    let second = decoder.append(&inputs).await?;
    assert_eq!(decoder.cache().replay_stats().replays, 1);
    if format == KvFormat::Fp8 {
        for lane in 0..2 {
            assert_ne!(
                decoder.block_table(lane)?[0],
                pages[lane as usize],
                "FP8 partial tail must remap during replay"
            );
        }
    }
    assert!(!first.shares_storage(&second));
    let saved = first_snapshot
        .reshape(&[first_snapshot.numel()])?
        .to_device(&Device::Cpu)
        .await?
        .to_dtype(DType::F32)
        .await?;
    matches(&first.reshape(&[first.numel()])?, &saved.as_slice::<f32>()?, 0.).await?;
    compare!(&second, "replay-second", &[4, 3], &inputs);
    let mut observed = 0;
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[4..5],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[3..4],
        },
    ];
    let logits = decoder.append_observed(&inputs, |_, _| observed += 1).await?;
    compare!(&logits, "replay-observed", &[5, 4], &inputs);
    assert_eq!(observed, 4 * model.config().decoder.num_hidden_layers + 3);
    assert_eq!(decoder.cache().replay_stats().captures, 1);
    assert_eq!(decoder.cache().replay_stats().replays, 1);
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[5..],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[4..5],
        },
    ];
    let grown = decoder.append(&inputs).await?;
    assert_eq!(decoder.cache().replay_stats().captures, 1);
    assert_eq!(decoder.cache().replay_stats().replays, 2);
    compare!(&grown, "replay-grown", &[6, 5], &inputs);
    decoder.reset(0)?;
    eager.reset(0)?;
    assert_eq!(decoder.reuse_prefix(0, &tokens[..4])?, 4);
    assert_eq!(eager.reuse_prefix(0, &tokens[..4])?, 4);
    assert_eq!(decoder.block_table(0)?[0], decoder.block_table(1)?[0]);
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &tokens[4..5],
        },
        LaneInput {
            lane: 1,
            tokens: &tokens[5..],
        },
    ];
    let reused = decoder.append(&inputs).await?;
    assert_eq!(decoder.cache().replay_stats().replays, 3);
    compare!(&reused, "replay-reused", &[5, 6], &inputs);
    let stats = decoder.cache().replay_stats();
    assert!(
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(model.config().embedding.vocab_size as u32)]
            }])
            .await
            .is_err()
    );
    assert_eq!(decoder.cache().replay_stats(), stats);
    assert_eq!(decoder.info(0)?.seq_len, 5);
    assert!(storage.shares_storage(&single_storage(decoder.cache())));
    assert_eq!(eager.cache().replay_stats().captures, 0);
    println!(
        "SMOLLM3_NATIVE_REPLAY_PASS {format:?}: eager parity, remapped pages, capacity growth, preserved output snapshots"
    );
    Ok(())
}

fn imported_mlp() -> Result<ModuleSpec> {
    fixtures::json("smollm3/mlp/recipe.json")
}

#[test]
fn mlp_recipe_requires_an_explicit_activation() -> Result<()> {
    let exported: ModuleSpec = serde_json::from_str(include_str!("fixtures/smollm3/mlp/typed-recipe.json"))?;
    assert_eq!(
        serde_json::from_value::<MlpConfig>(exported.config)?,
        MlpConfig {
            hidden_size: 16.try_into().unwrap(),
            intermediate_size: 24.try_into().unwrap(),
            hidden_act: clumsy_nn::Activation::SiluNative,
        }
    );
    assert!(
        serde_json::from_value::<MlpConfig>(serde_json::json!({
            "hidden_size": 16, "intermediate_size": 24,
        }))
        .is_err()
    );
    Ok(())
}

#[test]
fn composed_config_edits_shared_checkpoint_keys_atomically() -> Result<()> {
    use serde_json::{
        Value,
        json,
    };
    let mut config = Config::from_json(serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?)?;
    config.edit_hf(|doc| doc["hidden_size"] = json!(32))?;
    assert_eq!(config.decoder.hidden_size, 32);
    assert_eq!(config.embedding.hidden_size, 32);
    assert_eq!(config.norm.hidden_size, 32);
    assert_eq!(config.mlp.hidden_size.get(), 32);
    assert_eq!(config.attention.hidden_size.get(), 32);
    assert_eq!(config.attention.head_dim(), 8);
    let flat = serde_json::to_value(&config)?;
    assert_eq!(flat["hidden_size"], 32);
    assert_eq!(flat["intermediate_size"], config.mlp.intermediate_size.get());
    assert!(
        ["decoder", "attention", "mlp", "embedding", "norm"]
            .iter()
            .all(|key| flat.get(key).is_none())
    );
    assert_eq!(flat["num_attention_heads"], 4);
    assert_eq!(flat["num_key_value_heads"], 2);
    let round_trip: Config = serde_json::from_value(flat.clone())?;
    assert_eq!(serde_json::to_value(round_trip)?, flat);
    for key in ["intermediate_size", "num_attention_heads", "num_key_value_heads"] {
        assert!(config.edit_hf(|doc| doc[key] = Value::from(0)).is_err(), "{key}");
        assert_eq!(serde_json::to_value(&config)?, flat);
    }
    // Cross-field constraints belong to construction, not editing or export.
    let mut carried = config.clone();
    carried.edit_hf(|doc| {
        doc["rms_norm_eps"] = json!(0);
        doc["head_dim"] = json!(4);
    })?;
    assert_eq!(carried.norm.rms_norm_eps, 0.);
    assert_eq!(serde_json::to_value(carried)?["head_dim"], 4);
    config.decoder.hidden_size = 16;
    let conflict = serde_json::to_string(&config).unwrap_err().to_string();
    for field in ["hidden_size", "decoder", "mlp"] {
        assert!(conflict.contains(field), "{conflict}");
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn checkpoint_activation_selects_the_executed_mlp() -> Result<()> {
    async fn logits(name: &str) -> Result<Vec<f32>> {
        let mut config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
        config.edit_hf(|doc| doc["hidden_act"] = name.into())?;
        let model = Model::from_archive(
            config,
            fixtures::archive("smollm3/model.safetensors")?,
            Device::from_env()?,
        )
        .await?
        .with_kv_format(KvFormat::Bf16);
        let output = model.session(1)?.forward(&[U24::new(1)]).await?;
        let cpu = output.to_device(&Device::Cpu).await?.to_dtype(DType::F32).await?;
        Ok(cpu.as_slice::<f32>()?.to_vec())
    }
    let silu = logits("silu").await?;
    assert_eq!(silu, logits("swish").await?);
    let relu = logits("relu").await?;
    assert_eq!(silu.len(), relu.len());
    assert!(relu.iter().all(|x| x.is_finite()));
    assert!(silu.iter().zip(relu).any(|(s, r)| (s - r).abs() > 1e-4));
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn typed_and_graph_mlp_archives_match_same_input_hf_cpu_references() -> Result<()> {
    #[derive(Deserialize)]
    struct MlpReference {
        lengths: Vec<usize>,
    }
    let reference: MlpReference = fixtures::json("smollm3/mlp/reference.json")?;
    let (config, mut source) = checkpoint()?;
    let store = VarStore::new();
    for name in ["gate_proj.weight", "up_proj.weight", "down_proj.weight"] {
        let value = source
            .load_tensor(&format!("model.layers.0.mlp.{name}"), &Device::Cpu)
            .await?
            .to_dtype(DType::F32)
            .await?;
        store.insert_parameter(name, TensorMut::copy(&value).await?)?;
    }
    let exported: ModuleSpec = serde_json::from_str(include_str!("fixtures/smollm3/mlp/typed-recipe.json"))?;
    let mlp_config: MlpConfig = serde_json::from_value(exported.config.clone())?;
    // The exported operator pins native SiLU; the HF checkpoint selects the build default.
    assert_eq!(mlp_config.hidden_size, config.mlp.hidden_size);
    assert_eq!(mlp_config.intermediate_size, config.mlp.intermediate_size);
    // A different checkpoint layout feeds the same module constructor and weights.
    #[derive(clumsy_nn::ModelConfiguration)]
    struct NestedConfig {
        #[config(at("block", "ffn"), keys("hidden_size", "intermediate_size", "hidden_act"))]
        ffn: MlpConfig,
    }
    let nested_json = serde_json::json!({"block": {"ffn": mlp_config}});
    let nested: NestedConfig = serde_json::from_value(nested_json.clone())?;
    assert_eq!(serde_json::to_value(&nested)?, nested_json);
    let typed: Mlp = nested
        .ffn
        .load(VarBuilder::from_store(store.clone(), DType::F32, Device::Cpu))
        .await?;
    assert_eq!(typed.config(), &mlp_config);
    assert_eq!(
        typed.spec()?.kind,
        "transformers.models.smollm3.modeling_smollm3.SmolLM3MLP"
    );
    assert_eq!(typed.spec()?, exported);
    let mut registry = ModuleRegistry::with_builtins()?;
    registry.register::<Mlp>()?;
    let mut models = Vec::new();
    for root in [exported, imported_mlp()?] {
        let spec = ModelSpec::new(root, DType::F32);
        let model = clumsy_nn::Model::from_json(
            &spec.to_json()?,
            store.clone(),
            Device::Cpu,
            &registry,
            clumsy_nn::Rng::new(0),
        )
        .await?;
        assert_eq!(model.store().len(), 3);
        let loaded = clumsy_nn::Model::from_safetensors(
            &model.to_safetensors().await?,
            Device::Cpu,
            LoadMode::Inference,
            &registry,
        )
        .await?;
        assert_eq!(loaded.spec(), &spec);
        models.extend([model, loaded]);
    }
    let mut tensors = fixtures::archive("smollm3/mlp/reference.safetensors")?;
    for length in reference.lengths {
        let input = tensors.load_tensor(&format!("input_{length}"), &Device::Cpu).await?;
        let expected = tensors.load_tensor(&format!("output_{length}"), &Device::Cpu).await?;
        let direct: Tensor = typed.forward_single(&input).await?;
        let mut actuals = vec![direct];
        for model in &models {
            actuals.push(model.forward_single(&input).await?.remove(0));
        }
        for actual in actuals {
            assert!(actual.layout().dims().eq(expected.layout().dims()));
            matches(&actual, expected.as_slice::<f32>()?.as_ref(), 3e-5).await?;
        }
    }
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn mlp_recipes_use_the_model_prefill_and_cache_path() -> Result<()> {
    let config = Config::from_json(fixtures::json("smollm3/config.json")?)?;
    let typed = ModuleSpec::typed::<Mlp>(config.mlp)?;
    for recipe in [typed, imported_mlp()?] {
        let (config, source, reference) = fixture()?;
        check_model(
            &Model::from_archive_with_mlp(config, source, Device::Cpu, recipe)
                .await?
                .with_kv_format(KvFormat::Bf16),
            &reference,
        )
        .await?;
    }
    let (config, source) = checkpoint()?;
    let mut invalid = imported_mlp()?;
    invalid.config["outputs"] = serde_json::json!([]);
    invalid.config["output_names"] = serde_json::json!([]);
    assert!(
        Model::from_archive_with_mlp(config, source, Device::Cpu, invalid)
            .await
            .is_err()
    );
    // The selected module requests its own weights; the model does not preload an MLP inventory.
    let model_bytes = fixtures::read("smollm3/model.safetensors")?;
    let tensors = safetensors::SafeTensors::deserialize(&model_bytes)?;
    let bytes = safetensors::serialize(
        tensors
            .tensors()
            .into_iter()
            .filter(|(name, _)| !name.contains(".mlp.")),
        None,
    )?;
    let (config, _, reference) = fixture()?;
    let model = Model::from_archive_with_mlp(
        config,
        SourceArchive::from_bytes(&bytes)?,
        Device::Cpu,
        clumsy_nn::builtin::IDENTITY.spec()?,
    )
    .await?;
    drop(bytes);
    assert_eq!(
        model.session(1)?.forward(&reference.tokens[..1]).await?.numel(),
        model.config().embedding.vocab_size
    );
    Ok(())
}

#[test]
fn rope_config_exports_one_spelling_and_edits_as_transformers_reads() -> Result<()> {
    use clumsy_transformer::rotary::{
        Frequencies,
        RopeType,
    };
    use serde_json::json;
    let mut config = Config::from_json(serde_json::from_str(include_str!("fixtures/smollm3/config.json"))?)?;
    let dim = config.attention.head_dim();
    // The stock file states a root base and a null `rope_scaling`; the export states the rule alone.
    let round_trip = |config: &Config| -> Result<_> {
        let flat = serde_json::to_value(config)?;
        for gone in ["rope", "rope_theta", "rope_scaling", "original_max_position_embeddings"] {
            assert!(flat.get(gone).is_none(), "{gone}");
        }
        let decoded: Config = serde_json::from_value(flat.clone())?;
        assert_eq!(serde_json::to_value(&decoded)?, flat);
        assert_eq!(serde_json::to_value(Config::from_json(flat.clone())?)?, flat);
        Frequencies::from_config(&ROPE, &decoded.rope, dim)
    };
    assert_eq!(
        serde_json::to_value(&config)?["rope_parameters"],
        json!({"rope_type": "default", "rope_theta": 10000.})
    );
    let default = round_trip(&config)?;
    assert_eq!(default.attention, 1.);
    // A root trained context overrides the rule's, and the rule's base beats a root one.
    config.edit_hf(|doc| {
        doc["rope_theta"] = json!(999.);
        doc["original_max_position_embeddings"] = json!(16);
        doc["rope_parameters"] = json!({"rope_type":"yarn", "factor":8., "rope_theta":10000.,
            "original_max_position_embeddings":1024, "attention_factor":2.});
    })?;
    assert_eq!(config.rope.rope_theta, 10000.);
    assert_eq!(config.rope.scaling.original_max_position_embeddings, Some(16));
    let scaled = round_trip(&config)?;
    assert_ne!(scaled.inverse, default.inverse);
    assert_eq!(scaled.attention, 2.);
    // A filled `rope_scaling` replaces the rule whole: the base falls back to the class default.
    config.edit_hf(|doc| {
        doc["rope_scaling"] = json!({"type":"yarn", "factor":8., "original_max_position_embeddings":16,
            "attention_factor":2.})
    })?;
    assert_eq!(
        (config.rope.rope_type, config.rope.rope_theta),
        (RopeType::Yarn, 2_000_000.)
    );
    assert_ne!(round_trip(&config)?, scaled);
    // A kind this model does not run is data until a rotary is built from it.
    config.edit_hf(|doc| doc["rope_parameters"]["rope_type"] = json!("linear"))?;
    assert_eq!(serde_json::to_value(&config)?["rope_parameters"]["rope_type"], "linear");
    let refused = round_trip(&config).unwrap_err().to_string();
    assert!(refused.contains("not implemented"), "{refused}");
    // A spelling Transformers has no kind for is not a rule, and a failed edit changes nothing.
    let modern = serde_json::to_value(&config)?;
    assert!(
        config
            .edit_hf(|doc| doc["rope_parameters"]["rope_type"] = json!("bogus"))
            .is_err()
    );
    assert_eq!(serde_json::to_value(&config)?, modern);
    Ok(())
}

/// Parsing accepts any document it can type. The constructor refuses what the
/// model does not implement and what its components cannot compute with.
#[clumsy_compute_macros::test]
async fn construction_refuses_what_parsing_carries() -> Result<()> {
    use serde_json::{
        Value,
        json,
    };
    let build = async |key: &str, value: Value| {
        let mut document = json!({
            "model_type": "smollm3", "hidden_size": 32, "intermediate_size": 32,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "vocab_size": 32, "max_position_embeddings": 32, "rms_norm_eps": 1e-6,
            "hidden_act": "silu", "tie_word_embeddings": true, "eos_token_id": 31,
        });
        document[key] = value;
        let config = Config::from_json(document).expect("parsing accepts the document");
        let variables = VarBuilder::from_store(VarStore::new(), DType::BF16, Device::Cpu);
        Model::from_variables(config, variables).await.map(drop)
    };
    build("eos_token_id", json!(31)).await?;
    for (key, value, message) in [
        ("model_type", json!("qwen3_5_text"), "expected model_type=smollm3"),
        ("tie_word_embeddings", json!(false), "expected tied embeddings"),
        ("mlp_bias", json!(true), "biased SmolLM3 projections"),
        ("attention_bias", json!(true), "biased attention projections"),
        ("hidden_size", json!(17), "grouped-query head geometry"),
        ("num_key_value_heads", json!(3), "grouped-query head geometry"),
        ("hidden_size", json!(20), "even hidden_size"),
        ("head_dim", json!(4), "even hidden_size"),
        ("use_sliding_window", json!(true), "sliding attention"),
        (
            "layer_types",
            json!(["full_attention", "sliding_attention"]),
            "only full_attention layers",
        ),
        ("eos_token_id", json!(32), "EOS token"),
        ("no_rope_layers", json!([1]), "no_rope_layers"),
        ("no_rope_layer_interval", json!(0), "no_rope_layer_interval"),
        ("rms_norm_eps", json!(0), "epsilon"),
        ("rope_parameters", json!({"rope_type": "linear"}), "not implemented"),
    ] {
        let error = build(key, value).await.unwrap_err();
        assert!(format!("{error:#}").contains(message), "{key}: {error:#}");
    }
    // Transformers reads each flag by its truth, and only the layers it has.
    build("no_rope_layers", json!([2, 0, 1])).await
}

#[clumsy_compute_macros::test]
#[ignore = "generated HF fixtures: see clumsy-transformer/MANUAL_TESTS.md"]
async fn wrong_checkpoint_geometry_is_rejected() -> Result<()> {
    let (mut config, source) = checkpoint()?;
    config.edit_hf(|doc| doc["hidden_size"] = 32.into())?;
    assert!(Model::from_archive(config, source, Device::Cpu).await.is_err());
    Ok(())
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and qualified built-in kernel images"]
async fn cuda_uses_the_same_model_and_cache_path() -> Result<()> {
    let (config, source, reference) = fixture()?;
    let device = Device::cuda(0)?;
    let model = Model::from_archive(config, source, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    check_model(&model, &reference).await?;
    check_batched_decoder(&model, &reference).await?;
    check_continuous_batcher(device, false).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_uses_the_same_model_and_cache_path() -> Result<()> {
    let (config, source, reference) = fixture()?;
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    let model = Model::from_archive(config, source, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16);
    check_model(&model, &reference).await?;
    check_batched_decoder(&model, &reference).await?;
    check_continuous_batcher(device, false).await
}

#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=cuda and current CLUMSY_KERNEL_IMAGES"]
async fn cuda_native_decode_replay_updates_inputs_and_preserves_outputs() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    for format in [KvFormat::Bf16, KvFormat::Fp8] {
        let (config, source, reference) = fixture()?;
        check_native_replay(
            Model::from_archive(config, source, device.clone()).await?,
            &reference,
            format,
        )
        .await?;
    }
    check_continuous_batcher(device, true).await
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires CLUMSY_DEVICE=hip and current CLUMSY_KERNEL_IMAGES"]
async fn hip_native_decode_replay_updates_inputs_and_preserves_outputs() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    for format in [KvFormat::Bf16, KvFormat::Fp8] {
        let (config, source, reference) = fixture()?;
        check_native_replay(
            Model::from_archive(config, source, device.clone()).await?,
            &reference,
            format,
        )
        .await?;
    }
    check_continuous_batcher(device, true).await
}

#[clumsy_compute_macros::test]
#[ignore = "full model: python clumsy-transformer/tests/fixture.py https://huggingface.co/HuggingFaceTB/SmolLM3-3B"]
async fn external_checkpoint_matches_transformers() -> Result<()> {
    let directory = fixtures::fixture("HuggingFaceTB/SmolLM3-3B");
    let reference = fixtures::fixture("references/smollm3");
    let reference: Reference = serde_json::from_slice(&std::fs::read(reference.join("reference.json"))?)?;
    let device = Device::from_env()?;
    eprintln!(
        "Clumsy {:?} vs HF {}: tokens {:?}",
        device, reference.device, reference.tokens
    );
    let model = Model::load(directory, device).await?.with_kv_format(KvFormat::Bf16);
    check_model(&model, &reference).await.context("checkpoint session")?;
    check_batched_decoder(&model, &reference)
        .await
        .context("checkpoint batched decoder")?;
    #[cfg(any(feature = "cuda", feature = "hip"))]
    {
        let native = match model.device() {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => true,
            #[cfg(feature = "hip")]
            Device::Hip(_) => true,
            _ => false,
        };
        if native {
            check_native_replay(model, &reference, KvFormat::Bf16).await?;
        }
    }
    Ok(())
}

#[derive(Deserialize)]
struct ChatReference {
    messages: Vec<Message>,
    enable_thinking: bool,
    today: ChatDate,
    rendered: String,
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    decoded: String,
}
#[test]
#[ignore = "full model: python clumsy-transformer/tests/fixture.py https://huggingface.co/HuggingFaceTB/SmolLM3-3B"]
fn external_chat_template_matches_transformers() -> Result<()> {
    let tokenizer = ChatTokenizer::load(fixtures::fixture("HuggingFaceTB/SmolLM3-3B"))?;
    let reference = fixtures::fixture("references/smollm3");
    let cases: Vec<ChatReference> = serde_json::from_slice(&std::fs::read(reference.join("chat.json"))?)?;
    assert_eq!(cases.len(), 4);
    for case in cases {
        let rendered = tokenizer.render(&case.messages, case.enable_thinking, case.today)?;
        assert_eq!(rendered, case.rendered);
        assert_eq!(tokenizer.encode(&rendered)?, case.tokens);
        assert_eq!(tokenizer.decode(&case.tokens)?, case.decoded);
    }
    assert!(tokenizer.render(&[], false, "26 October 2026".parse()?).is_err());
    Ok(())
}
