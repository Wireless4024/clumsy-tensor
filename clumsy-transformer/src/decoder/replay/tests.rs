use crate::decoder::{
    Append,
    CacheState,
    ContinuousBatcher,
    DecoderConfig,
    DecoderStep,
    LaneInput,
    LaneStep,
    ReplayStats,
    TokenDecoder,
    TokenModel,
};
use crate::qwen::qwen3_5::{
    Config,
    ForwardPoint,
    Model,
};
use anyhow::{
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    Tensor,
    U24,
};
use clumsy_tensor::bytes::to_le_bytes;
use std::num::NonZeroUsize;
use std::time::Instant;

// Use the decoder transaction used by generated feedback, not a private model
// forward. Alternate physical lanes, cross a page and reuse a reset lane.
async fn trajectory<M: TokenModel>(model: &M, replay: bool) -> Result<Vec<Vec<u8>>> {
    let mut decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            lane_count: 2,
            block_size: 4,
            max_seq_len: 12,
            ..Default::default()
        },
    )
    .await?;
    for (lane, prompt) in [[1, 2], [5, 6]].into_iter().enumerate() {
        decoder
            .append(&[LaneInput {
                lane: lane as u32,
                tokens: &prompt.map(U24::new),
            }])
            .await?;
    }
    assert_eq!(decoder.cache().replay_stats(), ReplayStats::default());
    let mut results = Vec::new();
    let mut held = None;
    for (lane, token) in [(0, 7), (1, 8), (0, 9), (0, 11), (0, 13), (1, 17)] {
        if token == 17 {
            decoder.reset(lane)?;
            decoder
                .append(&[LaneInput {
                    lane,
                    tokens: &[U24::new(23), U24::new(29)],
                }])
                .await?;
        }
        let logits = decoder
            .append_inner(
                &[LaneInput {
                    lane,
                    tokens: &[U24::new(token)],
                }],
                &[],
                Append::<fn(M::Observation, &Tensor)>::Generated,
                crate::decoder::workload::Traffic::Preparation(crate::decoder::workload::WorkloadRole::Generated),
            )
            .await?;
        results.push(to_le_bytes(&logits).await?);
        held.get_or_insert(logits);
    }
    assert_eq!(
        to_le_bytes(&held.unwrap()).await?,
        results[0],
        "previous logits were overwritten"
    );
    assert_eq!(
        decoder.cache().replay_stats(),
        if replay {
            ReplayStats {
                captures: 1,
                replays: 5,
            }
        } else {
            ReplayStats::default()
        }
    );
    Ok(results)
}

async fn generate(model: &impl TokenModel, replay: bool) -> Result<Vec<U24>> {
    let decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            max_seq_len: 32,
            block_size: 32,
            ..Default::default()
        },
    )
    .await?;
    // Count a fixed number of feedback steps, even if a small fixture predicts EOS.
    let mut batcher = ContinuousBatcher::from_decoder(decoder, NonZeroUsize::new(4).unwrap(), Some(vec![]))?;
    batcher.submit([1, 2, 3, 4].map(U24::new).to_vec(), 12)?;
    let mut ids = Vec::new();
    let mut times = Vec::new();
    while !batcher.is_idle() {
        let start = Instant::now();
        let step = batcher.step().await?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
        ids.extend(step.tokens.into_iter().map(|t| t.token));
    }
    ensure!(ids.len() == 12 && times.len() == 12, "short generation");
    let stats = batcher.decoder().cache().replay_stats();
    assert_eq!(
        stats,
        if replay {
            ReplayStats {
                captures: 1,
                replays: 10,
            }
        } else {
            ReplayStats::default()
        }
    );
    eprintln!(
        "replay={replay} prefill_ms={:.2} first_decode_ms={:.2} warmed_ms/token={:.2} {stats:?} ids={ids:?}",
        times[0],
        times[1],
        times[2..].iter().sum::<f64>() / 10.
    );
    Ok(ids)
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_GGUF, CLUMSY_DEVICE and matching CLUMSY_KERNEL_IMAGES; needs resident packed weights"]
async fn resident_qwen_decode_replay() -> Result<()> {
    check(load_gguf_qwen().await?).await
}

#[cfg(feature = "ggml")]
#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_GGUF, CLUMSY_DEVICE and matching CLUMSY_KERNEL_IMAGES; needs resident packed weights"]
async fn resident_qwen_speculative_replay() -> Result<()> {
    check_speculative(load_gguf_qwen().await?).await
}

#[cfg(feature = "ggml")]
async fn load_gguf_qwen() -> Result<Model> {
    let (config, archive) = crate::open_archive::<Config>(std::env::var("CLUMSY_QWEN_GGUF")?).await?;
    Model::from_archive(config, archive, Device::from_env()?, u64::MAX, None)
        .await?
        .with_kv_format(crate::decoder::KvFormat::from_env()?)
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to a resident local HF checkpoint and select a native device"]
async fn resident_hf_qwen_replay() -> Result<()> {
    check(load_hf_qwen().await?).await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to a resident local HF checkpoint and select a native device"]
async fn resident_hf_qwen_speculative_replay() -> Result<()> {
    check_speculative(load_hf_qwen().await?).await
}

async fn check_speculative(mut model: Model) -> Result<()> {
    let captured = speculative(&model, true).await?;
    model.disable_native_replay();
    for (i, (got, expected)) in captured.iter().zip(speculative(&model, false).await?).enumerate() {
        ensure!(*got == expected, "replay/eager speculative output {i} differs");
    }
    Ok(())
}

// Three blocks of one size: a prefix kept from the capturing launch, a prefix
// kept from a replayed launch, then a replayed block published whole. Decode
// steps then surround one-token blocks that differ only in their requested
// layer outputs. Returns every logit and layer output.
async fn speculative(model: &Model, replay: bool) -> Result<Vec<Vec<u8>>> {
    const MAX_SEQ_LEN: u32 = 16;
    const BLOCK_SIZE: u32 = 16;
    let layout = DecoderConfig {
        max_seq_len: MAX_SEQ_LEN,
        block_size: BLOCK_SIZE,
        ..Default::default()
    }
    .cache_layout()?;
    let mut cache = model.allocate_cache(layout).await?;
    fn lane(position: u32, tokens: &[U24]) -> [LaneStep<'_>; 1] {
        [LaneStep {
            lane: 0,
            position,
            tokens,
            blocks: &[0],
            prepared: None,
            prepared_prefix: None,
        }]
    }
    fn step<'a>(lanes: &'a [LaneStep<'a>]) -> DecoderStep<'a> {
        DecoderStep {
            lanes,
            block_size: BLOCK_SIZE,
            max_seq_len: MAX_SEQ_LEN,
        }
    }
    let expect = |cache: &crate::qwen::qwen3_5::Cache, captures, replays| {
        assert_eq!(
            cache.replay_stats(),
            if replay {
                ReplayStats { captures, replays }
            } else {
                ReplayStats::default()
            }
        );
    };
    let prefix = [1, 4, 8, 2].map(U24::new);
    clumsy_nn::no_grad(model.forward_batch(
        &mut cache,
        &step(&lane(0, &prefix)),
        crate::Logits::Last,
        None::<fn(ForwardPoint, &Tensor)>,
    ))
    .await?;
    cache.storage_mut().commit();
    let mut results = Vec::new();
    let mut position = prefix.len() as u32;
    // The layer count selects the final normalized hidden state.
    let outputs = [0, 1, model.config().decoder.num_hidden_layers];
    // (tokens, a block's layer outputs or a decode step, rows kept, captures,
    // replays). Only an equal token count with equal outputs shares a recording.
    for (tokens, layers, kept, captures, replays) in [
        (&[9, 7, 6][..], Some(&outputs[..]), 2, 1, 0),
        (&[11, 3, 5], Some(&outputs[..]), 1, 1, 1),
        (&[4, 8, 2], Some(&outputs[..]), 3, 1, 2),
        (&[13], None, 1, 2, 2),
        (&[5], Some(&outputs[1..2]), 1, 3, 2),
        (&[6], Some(&outputs[..1]), 1, 4, 2),
        (&[7], None, 1, 5, 2),
    ] {
        let tokens: Vec<_> = tokens.iter().copied().map(U24::new).collect();
        let lanes = lane(position, &tokens);
        if let Some(layers) = layers {
            let block = clumsy_nn::no_grad(model.forward_speculative(&mut cache, &step(&lanes), layers)).await?;
            ensure!(block.hidden.len() == layers.len(), "missing layer output");
            results.push(to_le_bytes(&block.logits).await?);
            for hidden in &block.hidden {
                results.push(to_le_bytes(hidden).await?);
            }
            if kept < tokens.len() {
                cache.keep_rows(&block, kept).await?;
            }
        } else {
            let logits = clumsy_nn::no_grad(model.forward_generated_token(&mut cache, &step(&lanes))).await?;
            results.push(to_le_bytes(&logits).await?);
        }
        expect(&cache, captures, replays);
        cache.storage_mut().commit();
        position += kept as u32;
    }
    Ok(results)
}

async fn load_hf_qwen() -> Result<Model> {
    let path = std::path::PathBuf::from(std::env::var("CLUMSY_QWEN_MODEL")?);
    let config =
        crate::TransformerConfig::from_json(serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?)?;
    let source = config.adapt_source(clumsy_nn::SourceArchive::open(path).await?)?;
    let model = Model::from_archive(
        config
            .downcast_ref::<Config>()
            .expect("expected Qwen3.5 config")
            .clone(),
        source,
        Device::from_env()?,
        u64::MAX,
        None,
    )
    .await?
    .with_kv_format(crate::decoder::KvFormat::from_env()?)?;
    Ok(model)
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_MODEL to a local dense checkpoint and select a native device"]
async fn resident_dense_gemma_replay() -> Result<()> {
    check(crate::gemma::gemma4::Model::load(std::env::var("CLUMSY_GEMMA_MODEL")?, Device::from_env()?).await?).await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_QWEN_MODEL to a local HF fixture and select a native device"]
async fn resident_hf_qwen_transfer_replay() -> Result<()> {
    check_transfers(load_hf_qwen().await?).await
}

#[clumsy_compute_macros::test]
#[ignore = "set CLUMSY_GEMMA_MODEL to a local dense fixture and select a native device"]
async fn resident_dense_gemma_transfer_replay() -> Result<()> {
    check_transfers(crate::gemma::gemma4::Model::load(std::env::var("CLUMSY_GEMMA_MODEL")?, Device::from_env()?).await?)
        .await
}

async fn check_transfers(mut model: impl TokenModel) -> Result<()> {
    let captured = transfer_trajectory(&model, true).await?;
    model.disable_native_replay();
    assert_eq!(captured, transfer_trajectory(&model, false).await?);
    Ok(())
}

async fn check(mut model: impl TokenModel) -> Result<()> {
    let captured = trajectory(&model, true).await?;
    ensure!(
        captured.windows(2).any(|pair| pair[0] != pair[1]),
        "constant feedback logits"
    );
    let ids = generate(&model, true).await?;
    model.disable_native_replay();
    for (i, (got, expected)) in captured.iter().zip(trajectory(&model, false).await?).enumerate() {
        ensure!(*got == expected, "replay/eager logits differ at feedback step {i}");
    }
    assert_eq!(ids, generate(&model, false).await?);
    Ok(())
}

async fn transfer_trajectory<M: TokenModel>(model: &M, replay: bool) -> Result<Vec<Vec<u8>>> {
    let mut decoder = TokenDecoder::new(
        model,
        DecoderConfig {
            lane_count: 2,
            block_size: 8,
            max_seq_len: 16,
            cache_mode: crate::decoder::CacheMode::Host,
            ..Default::default()
        },
    )
    .await?;
    for lane in 0..2 {
        decoder
            .append(&[LaneInput {
                lane,
                tokens: &[U24::new(1), U24::new(2)],
            }])
            .await?;
    }
    let mut results = Vec::new();
    let logits = decoder
        .append_inner(
            &[LaneInput {
                lane: 0,
                tokens: &[U24::new(3)],
            }],
            &[],
            Append::<fn(M::Observation, &Tensor)>::Generated,
            crate::decoder::workload::Traffic::Preparation(crate::decoder::workload::WorkloadRole::Generated),
        )
        .await?;
    results.push(to_le_bytes(&logits).await?);
    let before = decoder.cache().replay_stats();
    // Hold actual prepared source permissions across decode so the eager branch
    // cannot disappear merely because a tiny background copy finishes quickly.
    let frozen = decoder
        .cache()
        .storage()
        .prepare_checkpoint(
            1,
            decoder.block_table(1)?,
            2,
            &decoder.host,
            &decoder.pool.versions(decoder.block_table(1)?),
            &decoder.lanes[1].identity,
        )
        .await?;
    assert!(decoder.cache().storage().has_transfers());
    let logits = decoder
        .append_inner(
            &[LaneInput {
                lane: 0,
                tokens: &[U24::new(4)],
            }],
            &[],
            Append::<fn(M::Observation, &Tensor)>::Generated,
            crate::decoder::workload::Traffic::Preparation(crate::decoder::workload::WorkloadRole::Generated),
        )
        .await?;
    results.push(to_le_bytes(&logits).await?);
    assert_eq!(
        decoder.cache().replay_stats(),
        before,
        "an active range must use eager execution"
    );
    drop(frozen);
    assert!(!decoder.cache().storage().has_transfers());
    let logits = decoder
        .append_inner(
            &[LaneInput {
                lane: 0,
                tokens: &[U24::new(5)],
            }],
            &[],
            Append::<fn(M::Observation, &Tensor)>::Generated,
            crate::decoder::workload::Traffic::Preparation(crate::decoder::workload::WorkloadRole::Generated),
        )
        .await?;
    results.push(to_le_bytes(&logits).await?);
    assert_eq!(
        decoder.cache().replay_stats(),
        if replay {
            ReplayStats {
                captures: 1,
                replays: 1,
            }
        } else {
            ReplayStats::default()
        },
        "the retained graph must be reusable after transfer retirement"
    );
    Ok(results)
}
