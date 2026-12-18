use super::super::{
    DecoderConfig,
    DecoderStep,
    LaneInput,
    TokenDecoder,
    TokenModel,
};
use super::*;
use clumsy_nn::U24;
use clumsy_tensor::operation::shape;
use std::cell::Cell;

struct Model {
    mode: Cell<u8>,
}
impl TokenModel for Model {
    type Cache = LaneStorage;
    type Observation = ();
    fn vocab_size(&self) -> usize {
        8
    }
    fn max_seq_len(&self) -> usize {
        8
    }
    fn eos_token(&self) -> Option<U24> {
        None
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<LaneStorage> {
        let mut spec = StateSpec::default();
        spec.history_with_format(Device::Cpu, 1, 8, None, KvFormat::Fp8);
        spec.history(Device::Cpu, 1, 8, None);
        LaneStorage::new(layout, spec).await
    }
    async fn forward_batch(
        &self,
        cache: &mut LaneStorage,
        step: &DecoderStep<'_>,
        logits: crate::Logits,
        _: Option<impl FnMut((), &Tensor)>,
    ) -> Result<Tensor> {
        let mut outputs = Vec::new();
        for lane in step.lanes {
            let sequence = [KvSequence {
                position: lane.position,
                count: lane.tokens.len(),
                blocks: lane.blocks,
            }];
            let batches = cache
                .prepare_histories(&sequence, lane.position + lane.tokens.len() as u32)
                .await?;
            let values = lane
                .tokens
                .iter()
                .flat_map(|token| std::iter::repeat_n((1u32 << token.get()) as f32, 8))
                .collect::<Vec<_>>();
            let projection = Tensor::from_slice_on(&values, &[lane.tokens.len(), 1, 8], &Device::Cpu).await?;
            let dense = projection.to_dtype(DType::BF16).await?;
            cache.pools[0]
                .append_kv(0, &batches[0], &projection, &projection)
                .await?;
            cache.pools[1].append_kv(0, &batches[1], &dense, &dense).await?;
            let output = cache.pools[0]
                .attention(0, &batches[0], &projection, 0.01, None)
                .await?
                .reshape(&[lane.tokens.len(), 8])?;
            outputs.push(if logits == crate::Logits::Last {
                output.narrow(0, lane.tokens.len() - 1, 1)?
            } else {
                output
            });
        }
        match self.mode.get() {
            1 => anyhow::bail!("failure after provisional page writes"),
            2 => std::future::pending::<()>().await,
            3 => return Tensor::from_vec(vec![0f32], &[1, 1]),
            _ => {}
        }
        shape::cat(&outputs.iter().collect::<Vec<_>>(), 0).await
    }
}
async fn page(storage: &LaneStorage, index: u32) -> Result<(Vec<u8>, Vec<BF16>)> {
    let fp8 = storage.pools[0].storages()[0]
        .narrow(2, index as usize, 1)?
        .copy()
        .await?;
    let bf16 = storage.pools[1].storages()[0]
        .narrow(2, index as usize * 4, 4)?
        .copy()
        .await?;
    Ok((fp8.as_slice::<u8>()?.to_vec(), bf16.as_slice::<BF16>()?.to_vec()))
}
#[clumsy_compute_macros::test]
async fn one_shared_fp8_spare_runs_fitting_subsets_and_rejects_a_full_batch_before_copy() -> Result<()> {
    use crate::decoder::{
        CapacityError,
        ContinuousBatcher,
        Sampling,
    };
    let model = Model { mode: Cell::new(0) };
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 8,
        block_size: 4,
        max_cache_bytes: 3 * 224,
        ..Default::default()
    };
    let mut decoder = TokenDecoder::new(&model, config).await?;
    let a = [U24::new(1)];
    let b = [U24::new(2)];
    decoder
        .append(&[LaneInput { lane: 0, tokens: &a }, LaneInput { lane: 1, tokens: &b }])
        .await?;
    let old = [decoder.block_table(0)?[0], decoder.block_table(1)?[0]];
    let saved = [
        page(decoder.cache(), old[0]).await?,
        page(decoder.cache(), old[1]).await?,
    ];
    let before = decoder.usage();
    let error = decoder
        .append(&[LaneInput { lane: 0, tokens: &a }, LaneInput { lane: 1, tokens: &b }])
        .await
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<CapacityError>(),
        Some(CapacityError::Waiting {
            required: 2,
            available: 1
        })
    ));
    assert_eq!(decoder.usage(), before);
    for lane in 0..2 {
        assert_eq!(decoder.block_table(lane as u32)?[0], old[lane]);
        assert_eq!(page(decoder.cache(), old[lane]).await?, saved[lane]);
    }
    decoder.clear();
    let mut batcher = ContinuousBatcher::from_decoder(decoder, std::num::NonZeroUsize::new(8).unwrap(), None)?;
    let (first, _) = batcher.submit_retained(a.to_vec(), 3, Sampling::default())?;
    let (second, _) = batcher.submit_retained(b.to_vec(), 3, Sampling::default())?;
    batcher.force_tokens(first, &[U24::new(3); 3])?;
    batcher.force_tokens(second, &[U24::new(4); 3])?;
    assert_eq!(batcher.step().await?.processed_tokens, 2);
    let mut emitted = [1, 1];
    for _ in 0..4 {
        let step = batcher.step().await?;
        assert_eq!(step.processed_tokens, 1);
        assert_eq!(step.tokens.len(), 1);
        emitted[usize::from(step.tokens[0].request == second)] += 1;
    }
    assert_eq!(emitted, [3, 3]);
    assert!(batcher.is_idle());
    assert_eq!(batcher.decoder().usage().live_blocks, 2);
    assert_eq!(batcher.decoder().usage().host_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn fp8_tail_publication_is_atomic_across_pools() -> Result<()> {
    assert_eq!("fp8".parse::<KvFormat>()?, KvFormat::Fp8);
    assert_eq!(KvFormat::Fp8.to_string(), "fp8");
    let model = Model { mode: Cell::new(0) };
    let config = DecoderConfig {
        lane_count: 2,
        max_seq_len: 8,
        block_size: 4,
        max_cache_bytes: 1344,
        ..Default::default()
    };
    assert!(
        TokenDecoder::new(
            &model,
            DecoderConfig {
                max_cache_bytes: 223,
                ..config
            }
        )
        .await
        .is_err()
    );
    let mut decoder = TokenDecoder::new(&model, config).await?;
    assert_eq!(decoder.usage().allocated_bytes, 1344);
    assert_eq!(decoder.usage().capacity_blocks, 6);
    let initial = [U24::new(0), U24::new(1), U24::new(2)];
    decoder
        .append(&[
            LaneInput {
                lane: 0,
                tokens: &initial,
            },
            LaneInput {
                lane: 1,
                tokens: &initial,
            },
        ])
        .await?;
    let old = [decoder.block_table(0)?[0], decoder.block_table(1)?[0]];
    let saved = [
        page(decoder.cache(), old[0]).await?,
        page(decoder.cache(), old[1]).await?,
    ];
    let before = [decoder.info(0)?, decoder.info(1)?];
    let usage = decoder.usage();
    let large = [U24::new(7)];
    let inputs = [
        LaneInput {
            lane: 0,
            tokens: &large,
        },
        LaneInput {
            lane: 1,
            tokens: &large,
        },
    ];
    for mode in [1, 3, 2] {
        model.mode.set(mode);
        if mode == 2 {
            let mut pending = std::pin::pin!(decoder.append(&inputs));
            let mut context = std::task::Context::from_waker(std::task::Waker::noop());
            assert!(std::future::Future::poll(pending.as_mut(), &mut context).is_pending());
        } else {
            assert!(decoder.append(&inputs).await.is_err());
        }
        assert_eq!([decoder.info(0)?, decoder.info(1)?], before);
        for lane in 0..2 {
            assert_eq!(decoder.block_table(lane as u32)?[0], old[lane]);
            assert_eq!(page(decoder.cache(), old[lane]).await?, saved[lane]);
        }
        assert_eq!(decoder.usage(), usage);
    }
    model.mode.set(0);
    decoder.append(&inputs).await?;
    let current = decoder.block_table(0)?[0];
    assert_ne!(current, old[0]);
    assert_eq!(
        current,
        decoder.block_table(1)?[0],
        "equal complete prefixes share the published page"
    );
    let (_, dense) = page(decoder.cache(), current).await?;
    for part in 0..2 {
        for row in 0..3 {
            for d in 0..8 {
                assert_eq!(dense[part * 32 + row * 8 + d].to_f32(), (1u32 << row) as f32);
            }
        }
    }
    let shared = page(decoder.cache(), current).await?;
    let next = [U24::new(1)];
    decoder.append(&[LaneInput { lane: 0, tokens: &next }]).await?;
    assert_eq!(
        page(decoder.cache(), current).await?,
        shared,
        "complete prefix remains immutable"
    );
    // Consume the last logical page, then grow both tails while all committed
    // pages remain leased. The explicitly budgeted spare pages make this possible.
    decoder.append(&[LaneInput { lane: 1, tokens: &next }]).await?;
    let tail = [U24::new(2), U24::new(3), U24::new(4)];
    decoder
        .append(&[
            LaneInput { lane: 0, tokens: &tail },
            LaneInput { lane: 1, tokens: &tail },
        ])
        .await?;
    assert_eq!(decoder.info(0)?.seq_len, 8);
    assert_eq!(decoder.info(1)?.seq_len, 8);
    assert_eq!(decoder.usage().allocated_bytes, 1344);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn exact_checkpoint_pages_are_not_replaced_by_token_equal_prefixes() -> Result<()> {
    let model = Model { mode: Cell::new(0) };
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 8,
            block_size: 4,
            cache_mode: super::super::CacheMode::Host,
            ..Default::default()
        },
    )
    .await?;
    for _ in 0..4 {
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(0)],
            }])
            .await?;
    }
    let checkpoint = decoder.export_checkpoint(0, None).await?;
    let expected = page(decoder.cache(), decoder.block_table(0)?[0]).await?;
    decoder.clear();
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &[U24::new(0); 4],
        }])
        .await?;
    let existing = decoder.block_table(0)?[0];
    let other_schedule = page(decoder.cache(), existing).await?;
    assert_ne!(
        other_schedule.0, expected.0,
        "append schedules must actually produce distinct scales"
    );
    decoder.import_checkpoint(1, &checkpoint).await?;
    let restored = decoder.block_table(1)?[0];
    assert_ne!(restored, existing);
    assert_eq!(page(decoder.cache(), restored).await?, expected);
    assert_eq!(page(decoder.cache(), existing).await?, other_schedule);
    for _ in 0..4 {
        decoder
            .append(&[LaneInput {
                lane: 1,
                tokens: &[U24::new(0)],
            }])
            .await?;
    }
    assert_ne!(decoder.block_table(1)?[1], existing);
    assert_eq!(page(decoder.cache(), decoder.block_table(1)?[1]).await?, expected);
    assert_eq!(decoder.block_table(1)?[0], restored);
    assert_eq!(page(decoder.cache(), restored).await?, expected);
    assert!(decoder.lanes[1].prefix.is_none());
    // Imported suffixes must not accidentally be indexed as root prefixes.
    decoder.reset(0)?;
    assert_eq!(decoder.reuse_prefix(0, &[U24::new(1); 4])?, 0);
    // Existing lane-local ordered offload/restore follows the same exact path.
    let before = page(decoder.cache(), decoder.block_table(1)?[1]).await?;
    decoder.offload(1).await?;
    decoder.restore(1).await?;
    assert_eq!(page(decoder.cache(), decoder.block_table(1)?[0]).await?, expected);
    assert_eq!(page(decoder.cache(), decoder.block_table(1)?[1]).await?, before);
    Ok(())
}
