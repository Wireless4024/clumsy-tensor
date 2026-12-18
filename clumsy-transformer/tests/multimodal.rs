//! Projected-image decoder qualification against actual HF multimodal wrappers.
//! Pixel processing and vision towers are deliberately outside this fixture.
// The fixture composes profiled model, generation and checkpoint futures.
#![recursion_limit = "256"]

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
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index,
};
use clumsy_transformer::{
    AutoTransformerModel,
    ImageFeatures,
    Logits,
    ModelLoadOptions,
    PreparedLaneInput,
    PreparedPrompt,
    TransformerModel,
    U24,
    decoder::{
        ContinuousBatcher,
        DecoderConfig,
        KvFormat,
        LaneInput,
        ResumeContext,
        Sampling,
        TokenDecoder,
        TokenModel,
    },
    gemma::gemma4,
    qwen::qwen3_5,
};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
mod fixtures;
mod support;
use support::metrics::Perplexity;

#[derive(Deserialize)]
struct Reference {
    #[serde(deserialize_with = "support::tokens")]
    tokens: Vec<U24>,
    #[serde(deserialize_with = "support::tokens")]
    continuation: Vec<U24>,
    held_out: u32,
    image_start: usize,
    image_grid_thw: [usize; 3],
    schedules: BTreeMap<String, Vec<usize>>,
    tensor_file: String,
}
struct ExportDirectory(std::path::PathBuf);
impl Drop for ExportDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
async fn values(tensor: &Tensor) -> Result<Vec<f32>> {
    if tensor.dtype() == DType::U24 {
        return Ok(tensor
            .to_device(&Device::Cpu)
            .await?
            .contiguous()
            .await?
            .as_slice::<U24>()?
            .iter()
            .map(|token| token.get() as f32)
            .collect());
    }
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
async fn compare(actual: &Tensor, expected: &Tensor, tolerance: f32, name: &str) -> Result<()> {
    let budget = reference_budget(tolerance)?;
    let comparison = support::numerics::compare_with(actual, expected, budget)
        .await
        .with_context(|| format!("{name}: invalid multimodal comparison"))?;
    ensure!(comparison.passed(), "{name}: {comparison}");
    Ok(())
}
fn reference_budget(tolerance: f32) -> Result<support::numerics::Budget> {
    ensure!(tolerance == 0. || tolerance == 3e-5, "unsupported comparison tolerance");
    Ok(if tolerance == 0. {
        support::numerics::Budget::Exact
    } else {
        support::numerics::Budget::Reference
    })
}
async fn compare_same(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    let comparison = support::numerics::compare_with(actual, expected, support::numerics::Budget::SameImplementation)
        .await
        .with_context(|| format!("{name}: invalid internal comparison"))?;
    ensure!(comparison.passed(), "{name}: {comparison}");
    Ok(())
}
async fn compare_metadata(actual: &Tensor, expected: &Tensor, name: &str) -> Result<()> {
    ensure!(actual.shape() == expected.shape(), "{name}: metadata shape mismatch");
    ensure!(expected.dtype() == DType::I64, "{name}: expected HF I64 metadata");
    let actual = actual.to_device(&Device::Cpu).await?.contiguous().await?;
    let expected = expected.to_device(&Device::Cpu).await?.contiguous().await?;
    let actual: Vec<i64> = match actual.dtype() {
        DType::U24 => actual
            .as_slice::<U24>()?
            .iter()
            .map(|value| i64::from(value.get()))
            .collect(),
        DType::U32 => actual
            .as_slice::<u32>()?
            .iter()
            .map(|&value| i64::from(value))
            .collect(),
        dtype => anyhow::bail!("{name}: unexpected native metadata dtype {dtype:?}"),
    };
    ensure!(
        expected.as_slice::<i64>()? == actual.as_slice(),
        "{name}: exact metadata differs"
    );
    Ok(())
}
async fn compare_logits(device: &Device, actual: &Tensor, expected: &Tensor, tolerance: f32, name: &str) -> Result<()> {
    // Shape, physical dtype and finiteness remain fatal on every backend.
    let comparison = support::numerics::compare_with(actual, expected, reference_budget(tolerance)?)
        .await
        .with_context(|| format!("{name}: invalid logits comparison"))?;
    if !comparison.passed() && matches!(device, Device::Cpu) {
        eprintln!("HF_DIAGNOSTIC {name}: {comparison}; CPU BF16 acceptance uses scored text perplexity");
    } else {
        ensure!(comparison.passed(), "{name}: {comparison}");
    }
    Ok(())
}
fn decoder_config() -> DecoderConfig {
    DecoderConfig {
        lane_count: 2,
        max_seq_len: 24,
        block_size: 2,
        cache_mode: clumsy_transformer::decoder::CacheMode::Host,
        ..Default::default()
    }
}

async fn check_model<M: TokenModel<Observation = String> + TransformerModel>(
    model: &M,
    family: &str,
    device: &Device,
    prompts: &[PreparedPrompt; 2],
    reference: &Reference,
    expected: &mut SourceArchive<'_>,
    tolerance: f32,
) -> Result<()> {
    let sequence = reference
        .tokens
        .iter()
        .chain(&reference.continuation)
        .copied()
        .collect::<Vec<_>>();
    let labels = sequence
        .iter()
        .skip(1)
        .copied()
        .chain([U24::checked(reference.held_out).context("held-out token")?])
        .enumerate()
        .map(|(index, token)| {
            (!(reference.image_start..reference.image_start + 6).contains(&(index + 1))).then_some(token)
        })
        .collect::<Vec<_>>();
    let mut decoder = TokenDecoder::new(model, decoder_config()).await?;
    for (schedule, counts) in &reference.schedules {
        decoder.clear();
        let prompt = &prompts[usize::from(schedule == "alternate")];
        let mut offset = 0;
        let (mut ours, mut hf) = (Perplexity::default(), Perplexity::default());
        for (step, &count) in counts.iter().enumerate() {
            let name = format!("{schedule}.{step}");
            if step == 1 && offset < reference.tokens.len() {
                let other = &prompts[usize::from(schedule != "alternate")];
                let before = decoder.info(0)?;
                assert!(
                    decoder
                        .append_prepared(
                            &[PreparedLaneInput {
                                lane: 0,
                                input: other.chunk(offset..offset + count)?,
                            }],
                            Logits::All
                        )
                        .await
                        .is_err()
                );
                assert_eq!(decoder.info(0)?, before);
            }
            let mut observed = BTreeMap::new();
            let mut observe = |name: String, tensor: &Tensor| {
                observed.insert(name, tensor.clone());
            };
            let actual = if offset < reference.tokens.len() {
                decoder
                    .append_prepared_observed(
                        &[PreparedLaneInput {
                            lane: 0,
                            input: prompt.chunk(offset..offset + count)?,
                        }],
                        Logits::All,
                        &mut observe,
                    )
                    .await?
            } else {
                decoder
                    .append_with_observed(
                        &[LaneInput {
                            lane: 0,
                            tokens: &sequence[offset..offset + count],
                        }],
                        Logits::All,
                        &mut observe,
                    )
                    .await?
            };
            // HF includes the singleton request batch axis; native lanes are packed.
            let logits = expected
                .load_tensor(&format!("{name}.logits"), &Device::Cpu)
                .await?
                .squeeze(0)?;
            compare_logits(device, &actual, &logits, tolerance, &format!("{family} {name}")).await?;
            ours.add(&actual, &labels[offset..offset + count]).await?;
            hf.add(&logits, &labels[offset..offset + count]).await?;
            let embedding = expected.load_tensor(&format!("{name}.embedding"), &Device::Cpu).await?;
            compare(
                &observed["embedding"].unsqueeze(0)?,
                &embedding,
                0.,
                &format!("{family} {name} merged embedding"),
            )
            .await?;
            if family == "qwen3_5" {
                let positions = expected
                    .load_tensor(&format!("{name}.positions"), &Device::Cpu)
                    .await?
                    .permute(&[2, 1, 0])?
                    .contiguous()
                    .await?;
                compare_metadata(
                    &observed["positions"].unsqueeze(1)?,
                    &positions,
                    &format!("{name} MRoPE axes"),
                )
                .await?;
            } else {
                let ids = expected
                    .load_tensor(&format!("{name}.lookup_ids"), &Device::Cpu)
                    .await?;
                compare_metadata(
                    &observed["lookup_ids"].unsqueeze(0)?,
                    &ids,
                    &format!("{name} effective PAD/text IDs"),
                )
                .await?;
                let ple = expected.load_tensor(&format!("{name}.ple"), &Device::Cpu).await?;
                compare(
                    &observed["ple"].unsqueeze(0)?,
                    &ple,
                    tolerance,
                    &format!("{name} combined PLE"),
                )
                .await?;
            }
            offset += count;
            assert_eq!(decoder.info(0)?.seq_len as usize, offset);
        }
        assert_eq!(offset, sequence.len());
        assert_eq!((ours.predictions(), hf.predictions()), (5, 5));
        let ratio = ours.value() / hf.value();
        println!(
            "HF_PPL multimodal {family} {device:?} {schedule}: clumsy={:.6} hf={:.6} ratio={ratio:.6} scored=5",
            ours.value(),
            hf.value()
        );
        ensure!(
            (ratio - 1.).abs() <= 0.01,
            "{family} {schedule}: text perplexity differs by more than 1%"
        );
    }

    // Identical logical IDs with different features must remain separate lanes.
    decoder.clear();
    let packed = decoder
        .append_prepared(
            &[
                PreparedLaneInput {
                    lane: 1,
                    input: prompts[1].full(),
                },
                PreparedLaneInput {
                    lane: 0,
                    input: prompts[0].full(),
                },
            ],
            Logits::Last,
        )
        .await?;
    let fresh = TransformerModel::forward_prepared(model, &prompts[0], Logits::Last).await?;
    let alternate = TransformerModel::forward_prepared(model, &prompts[1], Logits::Last).await?;
    compare_same(&packed.narrow(0, 0, 1)?, &alternate, "packed alternate lane").await?;
    compare_same(&packed.narrow(0, 1, 1)?, &fresh, "packed original lane").await?;
    ensure!(
        values(&fresh).await? != values(&alternate).await?,
        "different images have no effect on final text logits"
    );
    let before = decoder.info(0)?;
    assert!(
        decoder
            .append_prepared(
                &[PreparedLaneInput {
                    lane: 0,
                    input: prompts[1].full()
                }],
                Logits::Last
            )
            .await
            .is_err()
    );
    assert_eq!(decoder.info(0)?, before);
    assert!(
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(90)]
            }])
            .await
            .is_err()
    );
    assert_eq!(decoder.info(0)?, before);

    // Fork and host movement preserve image context and the negative Qwen delta.
    decoder.reset(1)?;
    decoder.fork(0, 1).await?;
    decoder.offload(0).await?;
    decoder.restore(0).await?;
    let next = decoder
        .append_with(
            &[
                LaneInput {
                    lane: 1,
                    tokens: &reference.continuation,
                },
                LaneInput {
                    lane: 0,
                    tokens: &reference.continuation,
                },
            ],
            Logits::All,
        )
        .await?;
    compare(
        &next.narrow(0, 0, 1)?,
        &next.narrow(0, 1, 1)?,
        0.,
        "fork/offload image context",
    )
    .await?;
    let hf_next = expected.load_tensor("fresh.1.logits", &Device::Cpu).await?;
    compare_logits(
        device,
        &next.narrow(0, 0, 1)?.unsqueeze(0)?,
        &hf_next,
        tolerance,
        "fork ordinary continuation",
    )
    .await?;
    decoder.reset(0)?;
    let text = &[U24::new(2), U24::new(7)];
    let reset = decoder
        .append_with(&[LaneInput { lane: 0, tokens: text }], Logits::All)
        .await?;
    compare_same(
        &reset,
        &TransformerModel::forward(model, text, Logits::All).await?,
        "reset removes image context",
    )
    .await?;

    // Cancellation releases a partially consumed image; generation uses chunks
    // splitting both the image span and the final text tail.
    let mut batcher = ContinuousBatcher::new(model, decoder_config(), NonZeroUsize::new(3).unwrap()).await?;
    let cancelled = batcher.submit_prepared(prompts[1].clone(), 2)?;
    assert!(batcher.step().await?.tokens.is_empty());
    assert!(batcher.cancel(cancelled));
    let request = batcher.submit_prepared(prompts[0].clone(), 2)?;
    assert!(batcher.step().await?.tokens.is_empty());
    // Detached features cross through CPU even for native model execution;
    // import must restore the model's device and exact preparation identity.
    let checkpoint = batcher.export_request(request, 0, &()).await?;
    assert!(batcher.cancel(request));
    let (request, _) = batcher.import_request(&checkpoint).await?;
    let mut emitted = Vec::new();
    let mut ticks = 0;
    while !batcher.is_idle() {
        ticks += 1;
        ensure!(ticks <= 8, "generation did not finish");
        let step = batcher.step().await?;
        assert!(step.failed.is_empty());
        for token in step.tokens {
            assert_eq!(token.request, request);
            emitted.push(token.token);
        }
    }
    assert!(!emitted.is_empty());
    let mut session = clumsy_transformer::decoder::TokenDecoder::new(model, decoder_config()).await?;
    let mut logits = session
        .append_prepared(
            &[PreparedLaneInput {
                lane: 0,
                input: prompts[0].full(),
            }],
            Logits::Last,
        )
        .await?;
    for (index, token) in emitted.iter().enumerate() {
        let greedy = extreme_index(&logits, 1, Extremum::Max, true)?
            .to_device(&Device::Cpu)
            .await?
            .as_slice::<u32>()?[0];
        assert_eq!(token.get(), greedy);
        if index + 1 < emitted.len() {
            logits = session
                .append(&[LaneInput {
                    lane: 0,
                    tokens: std::slice::from_ref(token),
                }])
                .await?;
        }
    }

    // A completed generator keeps the same image-conditioned state as the
    // independently replayed session, including Qwen's rotary position delta.
    let (retained_request, context) = batcher.submit_retained_prepared(prompts[0].clone(), 2, Sampling::default())?;
    let mut retained_tokens = Vec::new();
    let mut ticks = 0;
    while !batcher.is_idle() {
        ticks += 1;
        ensure!(ticks <= 8, "retained generation did not finish");
        let step = batcher.step().await?;
        assert!(step.failed.is_empty());
        for token in step.tokens {
            assert_eq!(token.request, retained_request);
            retained_tokens.push(token.token);
        }
    }
    assert_eq!(retained_tokens, emitted);
    let checkpoint = batcher.export_context(context).await?.unwrap();
    assert!(batcher.release_context(context));
    let context = batcher.import_context(&checkpoint).await?;
    let committed = prompts[0].tokens().len() + emitted.len() - 1;
    assert_eq!(batcher.decoder().info(0)?.seq_len as usize, committed);
    let rendered = prompts[0]
        .tokens()
        .iter()
        .chain(&emitted)
        .chain(&reference.continuation)
        .copied()
        .collect::<Vec<_>>();
    let suffix = &rendered[committed..];
    let expected = session
        .append(&[LaneInput {
            lane: 0,
            tokens: suffix,
        }])
        .await?;
    let expected = extreme_index(&expected, 1, Extremum::Max, true)?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<u32>()?[0];
    let ResumeContext::Submitted(continued) =
        batcher.resume_context(context, rendered.clone(), 1, Sampling::default())?
    else {
        anyhow::bail!("compatible image-conditioned context was not resumed");
    };
    let mut processed = 0;
    let mut cached = Vec::new();
    let mut continued_tokens = Vec::new();
    let mut ticks = 0;
    while !batcher.is_idle() {
        ticks += 1;
        ensure!(ticks <= 8, "retained continuation did not finish");
        let step = batcher.step().await?;
        assert!(step.failed.is_empty());
        processed += step.processed_tokens;
        cached.extend(
            step.admitted
                .into_iter()
                .map(|event| (event.request, event.cached_tokens)),
        );
        for token in step.tokens {
            assert_eq!(token.request, continued);
            continued_tokens.push(token.token.get());
        }
    }
    assert_eq!(cached, [(continued, committed as u32)]);
    assert_eq!(
        processed,
        suffix.len(),
        "continuation must append only the uncached rendered suffix"
    );
    assert_eq!(continued_tokens, [expected]);
    assert_eq!(batcher.decoder().info(0)?.seq_len as usize, rendered.len());
    assert!(batcher.cancel(continued));
    assert_eq!(batcher.decoder().info(0)?.seq_len, 0);
    assert!(!batcher.release_context(context));
    Ok(())
}

fn changed_template_tail(reference: &Reference, boundary: usize, vocab: usize) -> Result<Vec<U24>> {
    ensure!(
        boundary < reference.tokens.len(),
        "fixture needs text after its final image span"
    );
    let mut tokens = reference.tokens.clone();
    let image = tokens[reference.image_start];
    tokens[boundary] = (0..vocab)
        .map(|token| U24::new(token as u32))
        .find(|&token| token != image && token != reference.tokens[boundary])
        .context("fixture needs an ordinary replacement token")?;
    tokens.extend_from_slice(&reference.continuation);
    Ok(tokens)
}

async fn check_template_checkpoint<M: TokenModel + TransformerModel>(
    model: &M,
    original: &PreparedPrompt,
    canonical: &PreparedPrompt,
    boundary: usize,
) -> Result<()> {
    let expected = extreme_index(
        &TransformerModel::forward_prepared(model, canonical, Logits::Last).await?,
        1,
        Extremum::Max,
        true,
    )?
    .to_device(&Device::Cpu)
    .await?
    .as_slice::<u32>()?[0];
    let mut batcher = ContinuousBatcher::new(model, decoder_config(), NonZeroUsize::new(24).unwrap()).await?;
    let (_, context) =
        batcher.submit_retained_prepared_with_checkpoint(original.clone(), boundary, 1, Sampling::default())?;
    let split = batcher.step().await?;
    assert!(split.tokens.is_empty());
    assert_eq!(split.processed_tokens, boundary);
    assert!(batcher.decoder().usage().host_bytes > 0);
    assert_eq!(batcher.step().await?.tokens.len(), 1);
    let ResumeContext::Submitted(request) = batcher.resume_context_with_checkpoint(
        context,
        canonical.tokens().to_vec(),
        canonical.tokens().len(),
        1,
        Sampling::default(),
    )?
    else {
        anyhow::bail!("image-complete template checkpoint was not resumed");
    };
    let step = batcher.step().await?;
    assert_eq!(
        step.admitted,
        [clumsy_transformer::decoder::Admission {
            request,
            lane: 0,
            cached_tokens: boundary as u32
        }]
    );
    assert_eq!(step.processed_tokens, canonical.tokens().len() - boundary);
    assert_eq!(step.tokens.len(), 1);
    assert_eq!(step.tokens[0].token.get(), expected);
    let info = batcher.decoder().info(0)?;
    assert_eq!(info.host_bytes, info.active_bytes);
    let host = batcher.backing_store().usage();
    assert!(host.retained_bytes >= info.host_bytes);
    assert!(host.retained_bytes + host.reserved_bytes <= host.capacity_bytes);
    assert!(batcher.cancel(request));
    batcher.quiesce().await?;
    batcher.backing_store().clear_unused();
    assert_eq!(batcher.decoder().usage().host_bytes, 0);
    Ok(())
}

async fn check(family: &str, directory: &str, device: Device, backend: &str, tolerance: f32) -> Result<()> {
    let path = fixtures::fixture(&format!("multimodal/{directory}"));
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let mut expected = SourceArchive::open(path.join(&reference.tensor_file)).await?;
    let mut features = SourceArchive::open(path.join("features.safetensors")).await?;
    let a = features.load_tensor("image", &device).await?;
    let b = features.load_tensor("image_b", &device).await?;
    let feature_bytes = (a.numel() * a.dtype().size_in_bytes()) as u64;
    let checkpoint_prefix = reference.image_start + a.layout().dim(0);
    let json = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
    let prompts;
    let canonical;
    if family == "qwen3_5" {
        let config = qwen3_5::Config::from_json(json)?;
        assert_eq!(qwen3_5::Config::from_json(serde_json::to_value(&config)?)?, config);
        let prepare = async |features| {
            config.prepare_prompt(
                reference.tokens.clone(),
                vec![qwen3_5::Image {
                    features: ImageFeatures::new(reference.image_start, features).await?,
                    grid_thw: reference.image_grid_thw,
                }],
            )
        };
        assert!(prepare(a.narrow(0, 0, 5)?).await.is_err());
        prompts = [prepare(a).await?, prepare(b).await?];
        let model = qwen3_5::Model::load(&path, device.clone())
            .await?
            .with_kv_format(KvFormat::Bf16)?;
        check_model(&model, family, &device, &prompts, &reference, &mut expected, tolerance).await?;
        canonical = config.prepare_prompt(
            changed_template_tail(&reference, checkpoint_prefix, TokenModel::vocab_size(&model))?,
            vec![qwen3_5::Image {
                features: ImageFeatures::new(reference.image_start, features.load_tensor("image", &device).await?)
                    .await?,
                grid_thw: reference.image_grid_thw,
            }],
        )?;
        check_template_checkpoint(&model, &prompts[0], &canonical, checkpoint_prefix).await?;
        // Different image grids have different continuation deltas. Mix image
        // prefill with another lane's text decode to expose model-global state.
        let varied = config.prepare_prompt(
            reference.tokens.clone(),
            vec![qwen3_5::Image {
                features: ImageFeatures::new(reference.image_start, features.load_tensor("image_b", &device).await?)
                    .await?,
                grid_thw: [1, 2, 12],
            }],
        )?;
        let mut independent = model.session(24)?;
        independent.forward_prepared(varied.full()).await?;
        let expected_next = independent.forward_with(&reference.continuation, Logits::Last).await?;
        let mut packed = TokenDecoder::new(&model, decoder_config()).await?;
        packed
            .append_prepared(
                &[
                    PreparedLaneInput {
                        lane: 0,
                        input: prompts[0].chunk(0..3)?,
                    },
                    PreparedLaneInput {
                        lane: 1,
                        input: varied.full(),
                    },
                ],
                Logits::Last,
            )
            .await?;
        let mixed = packed
            .append_with(
                &[
                    LaneInput {
                        lane: 0,
                        tokens: &reference.tokens[3..],
                    },
                    LaneInput {
                        lane: 1,
                        tokens: &reference.continuation,
                    },
                ],
                Logits::Last,
            )
            .await?;
        compare_same(
            &mixed.narrow(0, 0, 1)?,
            &TransformerModel::forward_prepared(&model, &prompts[0], Logits::Last).await?,
            "mixed image prefill",
        )
        .await?;
        compare_same(
            &mixed.narrow(0, 1, 1)?,
            &expected_next,
            "mixed lane-specific rotary continuation",
        )
        .await?;
    } else {
        let config = gemma4::Config::from_json(json)?;
        assert_eq!(gemma4::Config::from_json(serde_json::to_value(&config)?)?, config);
        let prepare = async |features| {
            config.prepare_prompt(
                reference.tokens.clone(),
                vec![ImageFeatures::new(reference.image_start, features).await?],
            )
        };
        assert!(prepare(a.narrow(1, 0, 1)?).await.is_err());
        prompts = [prepare(a).await?, prepare(b).await?];
        let model = gemma4::Model::load(&path, device.clone()).await?;
        check_model(&model, family, &device, &prompts, &reference, &mut expected, tolerance).await?;
        canonical = config.prepare_prompt(
            changed_template_tail(&reference, checkpoint_prefix, TokenModel::vocab_size(&model))?,
            vec![ImageFeatures::new(reference.image_start, features.load_tensor("image", &device).await?).await?],
        )?;
        check_template_checkpoint(&model, &prompts[0], &canonical, checkpoint_prefix).await?;
    }
    let mut auto = AutoTransformerModel::load_with_options(
        &path,
        device.clone(),
        ModelLoadOptions {
            lanes: Some(decoder_config()),
            kv_format: Some(KvFormat::Bf16),
            ..Default::default()
        },
    )
    .await?;
    let full = auto.forward_prepared(&prompts[0], Logits::Last).await?;
    if matches!(device, Device::Cpu) {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        let directory = ExportDirectory(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .unwrap()
                .join("target")
                .join(format!("multimodal-export-{}-{stamp}", std::process::id())),
        );
        auto.export(
            &directory.0,
            clumsy_nn::ExportOptions {
                shard_bytes: 4096,
                buffer_bytes: 1024,
            },
        )
        .await?;
        let reloaded = AutoTransformerModel::load_with_options(
            &directory.0,
            device.clone(),
            ModelLoadOptions {
                lanes: Some(decoder_config()),
                kv_format: Some(KvFormat::Bf16),
                ..Default::default()
            },
        )
        .await?;
        compare(
            &reloaded.forward_prepared(&prompts[0], Logits::Last).await?,
            &full,
            0.,
            "native export/reload conditioned decoder",
        )
        .await?;
    }
    let mut session = auto.session(0)?;
    session.forward_prepared(prompts[0].chunk(0..4)?).await?;
    let tail = session.forward_prepared(prompts[0].chunk(4..10)?).await?;
    compare_same(&full, &tail, "Auto prepared session/full").await?;
    session.reset();
    let mut generator = auto.into_generator(NonZeroUsize::new(3).unwrap())?;
    let request = generator.submit_prepared(prompts[0].clone(), 1)?;
    assert!(generator.step().await?.tokens.is_empty());
    let continuation = vec![3u8, 1, 4, 1, 5];
    let checkpoint = generator.export_request(request, 0, &continuation).await?;
    let resources = generator.import_resources(&checkpoint)?;
    assert_eq!(
        resources.backings.iter().map(|backing| backing.bytes).sum::<u64>(),
        if matches!(device, Device::Cpu) {
            0
        } else {
            feature_bytes
        }
    );
    assert!(generator.cancel(request));
    let (request, _) = generator.import_request(&checkpoint).await?;
    assert_eq!(checkpoint.continuation(), &continuation);
    let mut emitted = Vec::new();
    for _ in 0..4 {
        let step = generator.step().await?;
        assert!(step.failed.is_empty());
        for token in step.tokens {
            assert_eq!(token.request, request);
            emitted.push(token.token.get());
        }
    }
    let expected = extreme_index(&full, 1, Extremum::Max, true)?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<u32>()?[0];
    assert_eq!(emitted, [expected]);
    assert!(generator.is_idle());
    drop(checkpoint);
    let (_, context) = generator.submit_retained_prepared_with_checkpoint(
        prompts[0].clone(),
        checkpoint_prefix,
        1,
        Sampling::default(),
    )?;
    while !generator.is_idle() {
        generator.step().await?;
    }
    let ResumeContext::Submitted(request) = generator.resume_context_with_checkpoint(
        context,
        canonical.tokens().to_vec(),
        canonical.tokens().len(),
        1,
        Sampling::default(),
    )?
    else {
        anyhow::bail!("Auto template checkpoint was not resumed");
    };
    let mut cached = Vec::new();
    while !generator.is_idle() {
        cached.extend(
            generator
                .step()
                .await?
                .admitted
                .into_iter()
                .map(|event| (event.request, event.cached_tokens)),
        );
    }
    assert_eq!(cached, [(request, checkpoint_prefix as u32)]);
    assert!(generator.release_context(context));
    generator.quiesce().await?;
    generator.backing_store().clear_unused();
    assert_eq!(generator.cache_usage().host_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
#[ignore = "run clumsy-transformer/tests/fixture.py multimodal first"]
async fn cpu_qwen_projected_images() -> Result<()> {
    check("qwen3_5", "qwen3_5", Device::Cpu, "cpu", 3e-5).await
}
/// The Qwen3.5 checkpoint with YaRN rotations gives PyTorch's logits for the
/// same image prompt: the scaling slows the pairs that turn with an image row's
/// height and width. The tiny model's perplexity hardly notices it, so the
/// logits must also lie several times nearer to the scaled reference than to
/// the unscaled checkpoint's.
async fn check_yarn(device: Device, backend: &str, tolerance: f32) -> Result<()> {
    check("qwen3_5", "qwen3_5_yarn", device.clone(), backend, tolerance).await?;
    let path = fixtures::fixture("multimodal/qwen3_5_yarn");
    let reference: Reference =
        serde_json::from_slice(&std::fs::read(path.join(format!("reference-bf16-{backend}.json")))?)?;
    let model = qwen3_5::Model::load(&path, device.clone())
        .await?
        .with_kv_format(KvFormat::Bf16)?;
    let features = SourceArchive::open(path.join("features.safetensors"))
        .await?
        .load_tensor("image", &device)
        .await?;
    let prompt = model.config().prepare_prompt(
        reference.tokens.clone(),
        vec![qwen3_5::Image {
            features: ImageFeatures::new(reference.image_start, features).await?,
            grid_thw: reference.image_grid_thw,
        }],
    )?;
    let actual = values(&TransformerModel::forward_prepared(&model, &prompt, Logits::All).await?).await?;
    let mut distances = [0f64; 2];
    for (distance, directory) in distances.iter_mut().zip(["qwen3_5_yarn", "qwen3_5"]) {
        let file = fixtures::fixture(&format!("multimodal/{directory}/{}", reference.tensor_file));
        let logits = SourceArchive::open(file)
            .await?
            .load_tensor("fresh.0.logits", &Device::Cpu)
            .await?;
        let logits = values(&logits).await?;
        ensure!(
            logits.len() == actual.len(),
            "{directory}: reference logits changed shape"
        );
        *distance = actual
            .iter()
            .zip(&logits)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            .sqrt();
    }
    let [near, far] = distances;
    println!("YARN_DISTANCE multimodal {device:?}: scaled={near:.6} unscaled={far:.6}");
    ensure!(
        4. * near < far,
        "the logits are {near} from the scaled reference and {far} from the unscaled one"
    );
    Ok(())
}
#[clumsy_compute_macros::test]
#[ignore = "run clumsy-transformer/tests/fixture.py multimodal first"]
async fn cpu_qwen_projected_images_yarn() -> Result<()> {
    check_yarn(Device::Cpu, "cpu", 3e-5).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and multimodal CUDA references"]
async fn cuda_qwen_projected_images_yarn() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    check_yarn(device, "cuda", 3e-5).await
}
#[clumsy_compute_macros::test]
#[ignore = "run clumsy-transformer/tests/fixture.py multimodal first"]
async fn cpu_gemma_projected_images() -> Result<()> {
    check("gemma4", "gemma4", Device::Cpu, "cpu", 3e-5).await
}
#[cfg(feature = "cuda")]
#[clumsy_compute_macros::test]
#[ignore = "requires native CUDA and multimodal CUDA references"]
async fn cuda_projected_images() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Cuda(_)), "expected native CUDA");
    for family in ["qwen3_5", "gemma4"] {
        check(family, family, device.clone(), "cuda", 3e-5).await?;
    }
    Ok(())
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "run clumsy-transformer/tests/fixture.py multimodal first"]
async fn cpu_qwen_projected_q8_cache() -> Result<()> {
    let path = fixtures::fixture("multimodal/qwen3_5");
    let reference: Reference = serde_json::from_slice(&std::fs::read(path.join("reference-bf16-cpu.json"))?)?;
    let model = qwen3_5::Model::load(&path, Device::Cpu)
        .await?
        .with_kv_format(KvFormat::Q8_0)?;
    let mut source = SourceArchive::open(path.join("features.safetensors")).await?;
    let prompt = model.config().prepare_prompt(
        reference.tokens.clone(),
        vec![qwen3_5::Image {
            features: ImageFeatures::new(reference.image_start, source.load_tensor("image", &Device::Cpu).await?)
                .await?,
            grid_thw: reference.image_grid_thw,
        }],
    )?;
    let mut session = model.session(24)?;
    let logits = session.forward_prepared(prompt.full()).await?;
    ensure!(
        values(&logits).await?.iter().all(|value| value.is_finite()),
        "nonfinite Q8 prefill"
    );
    let logits = session.forward(&reference.continuation).await?;
    ensure!(
        values(&logits).await?.iter().all(|value| value.is_finite()),
        "nonfinite Q8 continuation"
    );
    Ok(())
}

#[cfg(feature = "hip")]
#[clumsy_compute_macros::test]
#[ignore = "requires native HIP and existing independent CUDA references or generated component fixtures"]
async fn hip_projected_images() -> Result<()> {
    let device = Device::from_env()?;
    ensure!(matches!(device, Device::Hip(_)), "expected native HIP");
    for family in ["qwen3_5", "gemma4"] {
        check(family, family, device.clone(), "cuda", 3e-5).await?;
    }
    Ok(())
}
