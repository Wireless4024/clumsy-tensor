use super::*;
use crate::{
    Logits,
    decoder::{
        BackingStore,
        CacheLayout,
        CacheMode,
        CacheState,
        DecoderStep,
        HistoryId,
        LaneStorage,
        StateSpec,
    },
};
use std::cell::RefCell;

#[derive(Default)]
struct HistoryModel {
    calls: RefCell<Vec<(u32, u32, Vec<U24>)>>,
    window: Option<usize>,
}
struct Cache {
    storage: LaneStorage,
    history: HistoryId,
}
impl CacheState for Cache {
    fn storage(&self) -> &LaneStorage {
        &self.storage
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.storage
    }
}
impl TokenModel for HistoryModel {
    type Cache = Cache;
    type Observation = ();
    fn vocab_size(&self) -> usize {
        8
    }
    fn max_seq_len(&self) -> usize {
        32
    }
    fn eos_token(&self) -> Option<U24> {
        None
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Cache> {
        let mut spec = StateSpec::default();
        let history = spec.history(Device::Cpu, 1, 16, self.window);
        Ok(Cache {
            storage: LaneStorage::new(layout, spec).await?,
            history,
        })
    }
    async fn forward_batch(
        &self,
        cache: &mut Cache,
        step: &DecoderStep<'_>,
        output: Logits,
        _: Option<impl FnMut((), &Tensor)>,
    ) -> Result<Tensor> {
        assert_eq!(output, Logits::Last);
        let mut logits = vec![0f32; step.lanes.len() * 8];
        for (row, lane) in step.lanes.iter().enumerate() {
            self.calls
                .borrow_mut()
                .push((lane.lane, lane.position, lane.tokens.to_vec()));
            let values = lane
                .tokens
                .iter()
                .flat_map(|token| std::iter::repeat_n(clumsy_nn::BF16::from_f32(token.get() as f32), 16))
                .collect();
            let values = Tensor::from_vec(values, &[lane.tokens.len(), 1, 16])?;
            cache
                .storage
                .write_history(cache.history, lane.blocks, lane.position as usize, [&values, &values])
                .await?;
            logits[row * 8 + lane.tokens.last().unwrap().get() as usize] = 1.;
        }
        Tensor::from_vec(logits, &[step.lanes.len(), 8])
    }
}
fn config(lanes: u32, pages: u64) -> DecoderConfig {
    DecoderConfig {
        lane_count: lanes,
        max_seq_len: 32,
        block_size: 2,
        max_cache_bytes: pages * 128,
        ..Default::default()
    }
}
fn tokens(values: &[u32]) -> Vec<U24> {
    values.iter().copied().map(U24::new).collect()
}

async fn assert_history(decoder: &TokenDecoder<'_, HistoryModel>, lane: u32, expected: &[U24]) -> Result<()> {
    let [keys, values] = decoder
        .cache
        .storage
        .history(decoder.cache.history, decoder.block_table(lane)?, 0, expected.len())
        .await?;
    let expected = expected
        .iter()
        .flat_map(|token| std::iter::repeat_n(clumsy_nn::BF16::from_f32(token.get() as f32), 16))
        .collect::<Vec<_>>();
    for tensor in [keys, values] {
        assert_eq!(tensor.as_slice::<clumsy_nn::BF16>()?, expected);
    }
    Ok(())
}

async fn prefix_chain_under_pressure(transfer_lease: bool) -> Result<()> {
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(&model, config(2, 3)).await?;
    let original = tokens(&[1, 2, 3, 4, 5, 6]);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &original,
        }])
        .await?;
    let lease = if transfer_lease {
        Some(decoder.pool.lease(decoder.block_table(0)?)?)
    } else {
        None
    };
    decoder.reset(0)?;
    if transfer_lease {
        assert_eq!(decoder.pool.available(), 0);
        assert!(decoder.pool.allocate().is_err());
    }
    drop(lease);
    assert_eq!(decoder.pool.available(), 3);
    let unrelated = tokens(&[7, 7]);
    decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &unrelated,
        }])
        .await?;
    let reused = decoder.reuse_prefix(0, &original)?;
    eprintln!("prefix pressure: transfer_lease={transfer_lease}, reused={reused}/6 tokens");
    assert_eq!(reused, 4, "one allocation should discard only the suffix page");
    assert_history(&decoder, 0, &original[..4]).await?;
    assert_history(&decoder, 1, &unrelated).await?;
    assert_eq!(decoder.usage().live_blocks, 3);
    assert_eq!(decoder.pool.available(), 0);
    decoder.reset(1)?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &original[4..],
        }])
        .await?;
    assert_history(&decoder, 0, &original).await?;
    assert_eq!(decoder.usage().live_blocks, 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn ordinary_eviction_preserves_prefix_chain() -> Result<()> {
    prefix_chain_under_pressure(false).await
}

#[clumsy_compute_macros::test]
async fn ordinary_eviction_preserves_prefix_after_transfer_lease() -> Result<()> {
    prefix_chain_under_pressure(true).await
}

#[clumsy_compute_macros::test]
async fn ordinary_eviction_preserves_cached_and_live_branches() -> Result<()> {
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(&model, config(3, 5)).await?;
    let original = tokens(&[1, 2, 3, 4, 5, 6]);
    let branch = tokens(&[1, 2, 4, 3, 6, 5]);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &original,
        }])
        .await?;
    assert_eq!(decoder.reuse_prefix(1, &branch)?, 2);
    decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &branch[2..],
        }])
        .await?;
    let live_blocks = decoder.block_table(1)?.to_vec();
    decoder.reset(0)?;
    let unrelated = tokens(&[7, 7]);
    decoder
        .append(&[LaneInput {
            lane: 2,
            tokens: &unrelated,
        }])
        .await?;
    assert_eq!(decoder.block_table(1)?, live_blocks);
    assert_history(&decoder, 1, &branch).await?;
    assert_history(&decoder, 2, &unrelated).await?;
    assert_eq!(decoder.reuse_prefix(0, &original)?, 4);
    assert_history(&decoder, 0, &original[..4]).await?;
    decoder.reset(1)?;
    assert_eq!(decoder.reuse_prefix(1, &branch)?, 6);
    assert_eq!(decoder.usage().live_blocks, 5);
    assert_eq!(decoder.usage().live_references, 6);
    decoder.reset(0)?;
    assert_eq!(decoder.evict_prefix(&original, 0), 1);
    assert_history(&decoder, 1, &branch).await?;
    decoder.reset(1)?;
    assert_eq!(decoder.evict_prefix(&branch, 0), 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preservation_live_requests_oversubscribe_and_keep_exact_forced_cursors() -> Result<()> {
    for mode in [CacheMode::Host, CacheMode::Disk] {
        let directory = crate::decoder::disk::tests::Fixture::new("live");
        let model = HistoryModel::default();
        let mut batcher = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                cache_mode: mode,
                max_host_bytes: crate::decoder::CacheBudget::Bytes(if mode == CacheMode::Host { 1024 } else { 0 }),
                ..config(2, 4)
            },
            NonZeroUsize::new(2).unwrap(),
        )
        .await?;
        if mode == CacheMode::Disk {
            batcher.set_backing_store(BackingStore::disk(directory.config(4096)).await?)?;
        }
        let first = batcher.submit(Submission::new(tokens(&[1, 2, 3]), 6))?;
        let second = batcher.submit(Submission::new(tokens(&[4, 5, 6]), 6))?;
        let expected = [tokens(&[1, 2, 3, 4, 5, 6]), tokens(&[6, 5, 4, 3, 2, 1])];
        batcher.force_tokens(first, &expected[0])?;
        batcher.force_tokens(second, &expected[1])?;
        let mut actual = [Vec::new(), Vec::new()];
        let mut simultaneous = false;
        for _ in 0..32 {
            if batcher.is_idle() {
                break;
            }
            let step = batcher.step().await?;
            assert!(
                !step.processed_tokens.eq(&0),
                "live host progress must not spin empty steps"
            );
            simultaneous |= batcher.generation_usage().running_requests == 2;
            assert!(step.failed.is_empty());
            for token in step.tokens {
                actual[usize::from(token.request != first)].push(token.token);
            }
            assert!(batcher.decoder.usage().live_blocks <= 4);
            let usage = batcher.backing_store().usage();
            assert!(usage.retained_bytes + usage.reserved_bytes <= usage.capacity_bytes);
        }
        assert!(simultaneous);
        assert!(batcher.is_idle());
        assert_eq!(actual, expected);
        assert!(batcher.generation_usage().park_operations > 0);
        assert!(batcher.generation_usage().restore_operations > 0);
        batcher.quiesce().await?;
        assert_eq!(batcher.decoder.cache.storage().transfer_jobs(), 0);
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn waiting_disk_prefix_is_restored_only_on_admission() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("waiting-prefix");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(2, 4)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    // Each six-token request can reserve the disk budget, but not both at once.
    let store = BackingStore::disk(directory.config(768)).await?;
    batcher.set_backing_store(store.clone())?;
    let prefix = tokens(&[1, 2]);
    let (_, context) = batcher.submit_retained(Submission::new(prefix.clone(), 1))?;
    batcher.step().await?;
    batcher.export_context(context).await?.unwrap();
    assert!(batcher.release_context(context));
    assert_eq!(batcher.evict_prefix(&prefix, 0), 1);
    let before = store.disk_status().unwrap();
    batcher.submit(Submission::new(tokens(&[7]), 6))?;
    let waiting = batcher.submit(Submission::new(tokens(&[1, 2, 3]), 4))?;
    for _ in 0..2 {
        let step = batcher.step().await?;
        assert!(step.failed.is_empty() && step.admitted.iter().all(|event| event.request != waiting));
    }
    assert!(batcher.generation_usage().pressure_waits >= 2);
    let blocked = store.disk_status().unwrap();
    assert_eq!(blocked["io"], before["io"]);
    assert_eq!(blocked["prefix_matches"], 0);
    assert_eq!(blocked["prefix_restores"], 0);
    let mut reused = None;
    while !batcher.is_idle() {
        let step = batcher.step().await?;
        assert!(step.failed.is_empty());
        if let Some(event) = step.admitted.iter().find(|event| event.request == waiting) {
            reused = Some(event.cached_tokens);
        }
    }
    assert_eq!(reused, Some(2));
    assert_eq!(store.disk_status().unwrap()["prefix_restores"], 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_replaced_checkpoint_allows_single_file_export() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("replaced-checkpoint");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(1, 4)
        },
        NonZeroUsize::new(8).unwrap(),
    )
    .await?;
    let mut disk = directory.config(8192);
    disk.capacity_files = 1;
    batcher.set_backing_store(BackingStore::disk(disk).await?)?;
    let sampling = Sampling::default();
    let (_, context) = batcher.submit_retained(
        Submission::new(tokens(&[1, 2, 3]), 1)
            .with_sampling(sampling)
            .with_checkpoint(Some(2)),
    )?;
    while !batcher.is_idle() {
        assert!(batcher.step().await?.failed.is_empty());
    }
    assert_eq!(batcher.backing_store().disk_status().unwrap()["files"]["used"], 1);

    // The cached first page can outlive the checkpoint. The full history fits in one run.
    let prompt = tokens(&[1, 2, 3, 4, 5]);
    assert!(matches!(
        batcher.resume_context(
            context,
            Submission::new(prompt.clone(), 1)
                .with_sampling(sampling)
                .with_checkpoint(Some(4))
        )?,
        ResumeContext::Submitted(_)
    ));
    while !batcher.is_idle() {
        assert!(batcher.step().await?.failed.is_empty());
    }
    let complete = batcher.export_context(context).await?.unwrap();
    assert_eq!(complete.tokens(), prompt);
    assert_eq!(batcher.backing_store().disk_status().unwrap()["files"]["peak"], 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_file_capacity_failure_is_request_local_and_generation_continues() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("file-capacity-generation");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(2, 4)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    let mut disk = directory.config(1024 * 1024);
    disk.capacity_files = 1;
    batcher.set_backing_store(BackingStore::disk(disk).await?)?;
    let ids = [
        batcher.submit(Submission::new(tokens(&[1, 2, 3]), 6))?,
        batcher.submit(Submission::new(tokens(&[4, 5, 6]), 6))?,
    ];
    let expected = [tokens(&[1, 2, 3, 4, 5, 6]), tokens(&[6, 5, 4, 3, 2, 1])];
    for (id, output) in ids.into_iter().zip(&expected) {
        batcher.force_tokens(id, output)?;
    }
    let mut actual = [Vec::new(), Vec::new()];
    let mut finished = [false; 2];
    let mut failed = Vec::new();
    for _ in 0..64 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        for (id, error) in step.failed {
            assert_eq!(
                error.downcast_ref::<CapacityError>(),
                Some(&CapacityError::BackingFiles {
                    required_files: 2,
                    capacity_files: 1,
                })
            );
            failed.push(id);
        }
        for token in step.tokens {
            let index = ids.iter().position(|id| *id == token.request).unwrap();
            actual[index].push(token.token);
            finished[index] |= token.finish.is_some();
        }
    }
    assert!(batcher.is_idle());
    assert_eq!(failed.len(), 1);
    let survivor = ids.iter().position(|id| *id != failed[0]).unwrap();
    assert_eq!(actual[survivor], expected[survivor]);
    assert!(finished[survivor]);
    let status = batcher.backing_store().disk_status().unwrap();
    assert_eq!(status["files"]["peak"], 1);
    assert!(status["files"]["admission_failures"].as_u64().unwrap() >= 1);
    assert_eq!(status["files"]["open_failures"], 0);
    let fresh = batcher.submit(Submission::new(tokens(&[7]), 2))?;
    let mut output = Vec::new();
    let mut finished = false;
    for _ in 0..8 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        assert!(step.failed.is_empty());
        for token in step.tokens {
            assert_eq!(token.request, fresh);
            output.push(token.token);
            finished |= token.finish.is_some();
        }
    }
    assert!(batcher.is_idle() && finished);
    assert_eq!(output, tokens(&[7, 7]));
    batcher.quiesce().await?;
    assert_eq!(batcher.decoder.cache.storage().transfer_jobs(), 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preservation_shared_prefix_and_restored_pages_reuse_one_lower_copy() -> Result<()> {
    for mode in [CacheMode::Host, CacheMode::Disk] {
        let directory = crate::decoder::disk::tests::Fixture::new("shared");
        let model = HistoryModel::default();
        let mut decoder = TokenDecoder::new(
            &model,
            DecoderConfig {
                cache_mode: mode,
                ..config(2, 6)
            },
        )
        .await?;
        if mode == CacheMode::Disk {
            decoder.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
        }
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens(&[1, 2, 3, 4]),
            }])
            .await?;
        decoder.download(0).await?;
        assert_eq!(decoder.backing_store().usage().retained_bytes, 256);
        assert_eq!(decoder.reuse_prefix(1, &tokens(&[1, 2]))?, 2);
        decoder
            .append(&[LaneInput {
                lane: 1,
                tokens: &tokens(&[5, 6]),
            }])
            .await?;
        let before = decoder.cache.storage().transfer_stats();
        decoder.download(1).await?;
        assert_eq!(
            decoder.cache.storage().transfer_stats().host_copy_bytes - before.host_copy_bytes,
            128
        );
        assert_eq!(decoder.backing_store().usage().retained_bytes, 384);
        decoder.offload(0).await?;
        decoder.restore(0).await?;
        let before = decoder.cache.storage().transfer_stats();
        let io_before = decoder.backing_store().disk_status().map(|status| status["io"].clone());
        decoder.offload(0).await?;
        assert_eq!(decoder.cache.storage().transfer_stats(), before);
        assert_eq!(
            decoder.backing_store().disk_status().map(|status| status["io"].clone()),
            io_before,
            "unchanged re-eviction must perform zero file I/O"
        );
        decoder.restore(0).await?;
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &tokens(&[7, 1]),
            }])
            .await?;
        let before = decoder.cache.storage().transfer_stats();
        decoder.download(0).await?;
        assert_eq!(
            decoder.cache.storage().transfer_stats().host_copy_bytes - before.host_copy_bytes,
            128,
            "restored sealed pages keep their compatible backing identity"
        );
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn direct_append_capacity_separates_splittable_pressure_from_impossible_context() -> Result<()> {
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(&model, config(4, 1)).await?;
    let one = tokens(&[1]);
    let batch = [LaneInput { lane: 0, tokens: &one }, LaneInput { lane: 3, tokens: &one }];
    assert!(matches!(
        decoder
            .append(&batch)
            .await
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::Waiting {
            required: 2,
            available: 1
        })
    ));
    assert!(model.calls.borrow().is_empty());
    assert_eq!(decoder.usage().live_blocks, 0);
    decoder.append(&batch[1..]).await?;
    let before = decoder.info(3)?;
    assert!(matches!(
        decoder
            .append(&batch[..1])
            .await
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::Waiting { .. })
    ));
    assert_eq!(decoder.info(3)?, before);
    decoder.reset(3)?;
    decoder.append(&batch[..1]).await?;
    assert!(matches!(
        decoder
            .append(&[LaneInput {
                lane: 1,
                tokens: &tokens(&[1, 2, 3])
            }])
            .await
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::Impossible {
            required: 2,
            capacity: 1
        })
    ));
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bounded_growth_serializes_pressure_and_reclaims_only_actual_pages() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(&model, config(4, 3), NonZeroUsize::new(2).unwrap()).await?;
    batcher.set_limits(GenerationLimits {
        max_batch_tokens: 2,
        ..Default::default()
    })?;
    let (first, _) = batcher.submit_retained(Submission::new(tokens(&[1, 2, 3]), 4))?;
    let second = batcher.submit(Submission::new(tokens(&[1, 2, 4]), 4))?;
    let error = batcher.submit(Submission::new(tokens(&[1; 7]), 1)).unwrap_err();
    assert_eq!(
        error.downcast_ref::<CapacityError>(),
        Some(&CapacityError::Impossible {
            required: 4,
            capacity: 3
        })
    );
    assert_eq!(batcher.generation_usage().queued_tokens, 6);
    let mut emitted = [0, 0];
    let mut first_finished = false;
    let mut reused = false;
    for _ in 0..20 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        assert!((1..=2).contains(&step.processed_tokens));
        assert!(step.failed.is_empty());
        if let Some(event) = step.admitted.iter().find(|event| event.request == second) {
            assert!(first_finished);
            reused = event.cached_tokens == 2;
        }
        for event in step.tokens {
            let index = usize::from(event.request != first);
            emitted[index] += 1;
            if event.request == first && event.finish.is_some() {
                first_finished = true;
            }
        }
        let usage = batcher.decoder().usage();
        assert_eq!(usage.allocated_bytes, 384);
        assert_eq!(usage.host_bytes, 0);
        assert_eq!(usage.reused_tokens, if reused { 2 } else { 0 });
        assert!(usage.live_blocks + batcher.generation_usage().reserved_blocks <= 3);
    }
    assert!(batcher.is_idle());
    assert_eq!(emitted, [4, 4]);
    assert!(reused);
    assert!(batcher.generation_usage().pressure_waits > 0);
    assert!(batcher.generation_usage().retained_evictions > 0);
    assert_eq!(batcher.generation_usage().queued_tokens, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn shared_prefix_uses_one_page_and_divergent_tails_keep_private_growth() -> Result<()> {
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(&model, config(4, 3)).await?;
    // Logical lane 3 indexes beyond the three-page physical pool.
    decoder
        .append(&[LaneInput {
            lane: 3,
            tokens: &tokens(&[1, 2]),
        }])
        .await?;
    decoder.reset(3)?;
    let mut batcher = ContinuousBatcher::from_decoder(decoder, NonZeroUsize::new(8).unwrap(), None)?;
    let (first, _) = batcher.submit_retained(Submission::new(tokens(&[1, 2, 3]), 2))?;
    let (second, _) = batcher.submit_retained(Submission::new(tokens(&[1, 2, 3]), 2))?;
    batcher.force_tokens(first, &tokens(&[4, 5]))?;
    batcher.force_tokens(second, &tokens(&[6, 7]))?;
    let first_step = batcher.step().await?;
    assert_eq!(
        first_step.admitted,
        [
            Admission {
                request: first,
                lane: 0,
                cached_tokens: 2
            },
            Admission {
                request: second,
                lane: 1,
                cached_tokens: 2
            },
        ]
    );
    let usage = batcher.decoder().usage();
    assert_eq!((usage.live_blocks, usage.live_references), (3, 4));
    let last = batcher.step().await?;
    assert_eq!(
        last.tokens.iter().map(|event| event.token.get()).collect::<Vec<_>>(),
        [5, 7]
    );
    assert!(batcher.is_idle());
    let a = batcher.decoder().block_table(0)?;
    let b = batcher.decoder().block_table(1)?;
    assert_eq!(a[0], b[0]);
    assert_ne!(a[1], b[1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn bounded_queue_and_waiting_resume_preserve_the_retained_source() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(&model, config(2, 3), NonZeroUsize::new(8).unwrap()).await?;
    batcher.set_limits(GenerationLimits {
        max_queued_requests: 1,
        max_queued_tokens: 4,
        ..Default::default()
    })?;
    let (_, context) = batcher.submit_retained(Submission::new(tokens(&[1, 2]), 1))?;
    batcher.step().await?;
    let before = batcher.decoder.info(0)?;
    let queued = batcher.submit(Submission::new(tokens(&[3]), 2))?;
    let error = batcher
        .resume_context(context, Submission::new(tokens(&[1, 2, 3]), 3))
        .unwrap_err();
    assert!(matches!(
        error.downcast_ref::<CapacityError>(),
        Some(CapacityError::Waiting { .. })
    ));
    assert_eq!(batcher.decoder.info(0)?, before);
    assert!(matches!(
        batcher
            .submit(Submission::new(tokens(&[4]), 1))
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::QueueFull { .. })
    ));
    assert_eq!(batcher.decoder.info(0)?, before);
    assert!(batcher.cancel(queued));
    assert_eq!(batcher.generation_usage().queued_tokens, 0);
    assert!(matches!(
        batcher
            .submit(Submission::new(tokens(&[1; 5]), 1))
            .unwrap_err()
            .downcast_ref::<CapacityError>(),
        Some(CapacityError::QueueFull { .. })
    ));
    let ResumeContext::Submitted(id) = batcher.resume_context(context, Submission::new(tokens(&[1, 2, 3]), 3))? else {
        panic!("waiting resume damaged its source");
    };
    assert_eq!(
        batcher.step().await?.admitted,
        [Admission {
            request: id,
            lane: 0,
            cached_tokens: 2
        }]
    );
    assert!(batcher.cancel(id));
    assert_eq!(batcher.generation_usage().reserved_blocks, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn rotating_work_quanta_preserve_forced_tokens_and_sampling_streams() -> Result<()> {
    async fn run(limit: usize) -> Result<(Vec<Vec<U24>>, Vec<u32>)> {
        let model = HistoryModel::default();
        let mut batcher = ContinuousBatcher::new(&model, config(2, 8), NonZeroUsize::new(8).unwrap()).await?;
        batcher.set_limits(GenerationLimits {
            max_batch_tokens: limit,
            ..Default::default()
        })?;
        let sampling = Sampling::new(0.8, 1., Some(42))?;
        let ids = [
            batcher.submit(Submission::new(tokens(&[1, 2, 3]), 4).with_sampling(sampling))?,
            batcher.submit(Submission::new(tokens(&[4, 5, 6]), 4).with_sampling(sampling))?,
        ];
        batcher.force_tokens(ids[0], &tokens(&[5]))?;
        batcher.force_tokens(ids[1], &tokens(&[6]))?;
        let mut output = vec![Vec::new(), Vec::new()];
        for _ in 0..20 {
            if batcher.is_idle() {
                break;
            }
            let step = batcher.step().await?;
            assert!(step.processed_tokens > 0 && step.processed_tokens <= limit);
            for event in step.tokens {
                output[usize::from(event.request == ids[1])].push(event.token);
            }
        }
        assert!(batcher.is_idle());
        let calls = model.calls.borrow().iter().map(|call| call.0).collect();
        Ok((output, calls))
    }
    let serial = run(1).await?;
    let batched = run(16).await?;
    assert_eq!(serial.0, batched.0);
    assert_eq!(serial.0.iter().map(Vec::len).collect::<Vec<_>>(), [4, 4]);
    assert_eq!(&serial.1[..6], &[0, 1, 0, 1, 0, 1]);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn resident_mode_forbids_host_copies_even_with_an_unlimited_host_budget() -> Result<()> {
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(&model, config(2, 3)).await?;
    assert!(decoder.download(0).await.is_err());
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[1, 2]),
        }])
        .await?;
    let before = decoder.info(0)?;
    assert!(decoder.offload(0).await.is_err());
    assert!(decoder.fork(0, 1).await.is_err());
    assert_eq!(decoder.info(0)?, before);
    assert_eq!(decoder.usage().host_bytes, 0);
    let mut host = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Host,
            ..config(1, 2)
        },
        NonZeroUsize::new(8).unwrap(),
    )
    .await?;
    let (_, context) = host.submit_retained(Submission::new(tokens(&[1, 2]), 1))?;
    host.step().await?;
    let checkpoint = host.export_context(context).await?.unwrap();
    let mut resident = ContinuousBatcher::new(&model, config(1, 2), NonZeroUsize::new(8).unwrap()).await?;
    assert!(resident.import_context(&checkpoint).await.is_err());
    assert!(resident.is_idle());
    assert_eq!(resident.decoder.usage().host_bytes, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn live_import_reserves_committed_pages_and_remaining_growth_against_other_requests() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            lane_count: 2,
            max_seq_len: 32,
            block_size: 2,
            max_cache_bytes: 512,
            cache_mode: CacheMode::Host,
            ..Default::default()
        },
        NonZeroUsize::new(3).unwrap(),
    )
    .await?;
    assert_eq!(batcher.decoder().usage().capacity_blocks, 4);
    let id = batcher.submit(Submission::new([1, 2, 3].map(U24::new).to_vec(), 4))?;
    assert_eq!(batcher.step().await?.tokens.len(), 1);
    assert_eq!(batcher.step().await?.tokens.len(), 1);
    let checkpoint = batcher.export_request(id, 2, &()).await?;
    assert_eq!(checkpoint.tokens().len(), 4);
    assert!(batcher.cancel(id));
    let competing = batcher.submit(Submission::new(vec![U24::new(5)], 3))?;
    batcher.step().await?;
    assert_eq!(batcher.decoder().usage().live_blocks, 1);
    let before = batcher.decoder().usage();
    let error = batcher.import_request(&checkpoint).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<CapacityError>(),
        Some(&CapacityError::Waiting {
            required: 4,
            available: 3
        })
    );
    assert_eq!(batcher.decoder().usage(), before);
    assert!(batcher.cancel(competing));
    let (restored, _) = batcher.import_request(&checkpoint).await?;
    assert_ne!(restored, id);
    let mut emitted = 0;
    while !batcher.is_idle() {
        emitted += batcher.step().await?.tokens.len();
    }
    assert_eq!(emitted, 2, "already emitted output must not be repeated");
    Ok(())
}

#[clumsy_compute_macros::test]
async fn host_window_drops_expired_page_allocations_without_splitting_dma() -> Result<()> {
    let model = HistoryModel {
        window: Some(8),
        ..Default::default()
    };
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Host,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(512),
            block_size: 4,
            ..config(1, 8)
        },
    )
    .await?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[1, 2, 3, 4, 5, 6, 7, 1]),
        }])
        .await?;
    let before = decoder.cache.storage().transfer_stats();
    decoder.download(0).await?;
    assert_eq!(decoder.backing_store().usage().retained_bytes, 512);
    assert_eq!(
        decoder.cache.storage().transfer_stats().operations - before.operations,
        2,
        "adjacent pages share one DMA run for each K/V plane"
    );
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[2, 3, 4, 5]),
        }])
        .await?;
    let before = decoder.cache.storage().transfer_stats();
    decoder.download(0).await?;
    decoder.backing_store().clear_unused();
    assert_eq!(decoder.backing_store().usage().retained_bytes, 512);
    assert_eq!(
        decoder.cache.storage().transfer_stats().host_copy_bytes - before.host_copy_bytes,
        256
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_window_charges_whole_extents_and_preserves_resident_state_on_budget_failure() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("window");
    let model = HistoryModel {
        window: Some(8),
        ..Default::default()
    };
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            block_size: 4,
            ..config(1, 8)
        },
    )
    .await?;
    let store = BackingStore::disk(directory.config(512)).await?;
    decoder.set_backing_store(store.clone())?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[1, 2, 3, 4, 5, 6, 7, 1]),
        }])
        .await?;
    // Keep an external owner: an unpinned extent can be reclaimed and the window rewritten.
    let pinned = decoder.begin_download(0).await?.await?.into_result()?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[2, 3, 4, 5]),
        }])
        .await?;
    let before = decoder.info(0)?;
    assert_eq!(
        decoder.download(0).await.unwrap_err().downcast_ref::<CapacityError>(),
        Some(&CapacityError::BackingBudget {
            required_bytes: 768,
            capacity_bytes: 512,
        })
    );
    assert_eq!(decoder.info(0)?, before);
    assert_eq!(before.residency, crate::decoder::LaneResidency::Device);
    drop(pinned);
    store.set_capacity(1024)?;
    decoder.download(0).await?;
    store.clear_unused();
    assert_eq!(
        store.usage().retained_bytes,
        768,
        "half an old extent still retains all 512 bytes"
    );
    assert_eq!(decoder.cache.storage().backing_capacity_bytes(32, true)?, 1536);
    decoder.offload(0).await?;
    assert_eq!(decoder.info(0)?.residency, crate::decoder::LaneResidency::Disk);
    assert_eq!(decoder.info(0)?.host_bytes, 0);
    decoder.restore(0).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_nested_forks_count_interior_file_overhang_once() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("nested-forks");
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            ..config(2, 24)
        },
    )
    .await?;
    decoder.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[1, 2, 3, 4, 5, 6, 7, 1]),
        }])
        .await?;
    decoder.download(0).await?;
    assert_eq!(decoder.reuse_prefix(1, &tokens(&[1, 2]))?, 2);
    decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &tokens(&[5, 6, 7, 1, 2, 3, 4, 5]),
        }])
        .await?;
    decoder.download(1).await?;
    decoder.reset(0)?;
    assert_eq!(decoder.reuse_prefix(0, &tokens(&[1, 2, 5, 6]))?, 4);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &tokens(&[3, 4, 5, 6, 7, 1, 2, 3]),
        }])
        .await?;
    decoder.download(0).await?;
    decoder.reset(1)?;
    decoder.backing_store().clear_unused();
    let copies =
        decoder
            .cache
            .storage()
            .history_copies(12, &decoder.host, &decoder.pool.versions(decoder.block_table(0)?));
    assert_eq!(BackingStore::file_overhang(copies.clone()), 768);
    assert_eq!(
        BackingStore::file_overhang(copies.iter().chain(&copies).cloned()),
        768,
        "shared required coverage is deduplicated across consumers"
    );
    assert_eq!(decoder.host.usage().retained_bytes, 1536);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_nested_forks_restore_when_physical_files_exceed_transfer_capacity() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("fork-restore");
    let model = HistoryModel::default();
    let mut decoder = TokenDecoder::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            ..config(2, 32)
        },
    )
    .await?;
    decoder.set_backing_store(BackingStore::disk(directory.config(32768)).await?)?;
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &[U24::new(1); 30],
        }])
        .await?;
    decoder.download(0).await?;
    let mut active = 0usize;
    for prefix_len in [2, 4, 6, 8, 10] {
        let next = 1 - active;
        let prefix = decoder.lanes[active].tokens[..prefix_len].to_vec();
        assert_eq!(decoder.reuse_prefix(next as u32, &prefix)?, prefix_len as u32);
        decoder
            .append(&[LaneInput {
                lane: next as u32,
                tokens: &vec![U24::new((prefix_len / 2 + 1) as u32); 30 - prefix_len],
            }])
            .await?;
        decoder.download(next as u32).await?;
        decoder.reset(active as u32)?;
        decoder.backing_store().clear_unused();
        active = next;
    }
    assert!(decoder.backing_store().usage().retained_bytes > 8192);
    let before = decoder.lanes[active].tokens.clone();
    let blocks = decoder.block_table(active as u32)?.to_vec();
    let expected = decoder
        .cache
        .storage_mut()
        .download(active, &blocks, before.len())
        .await?;
    decoder.offload(active as u32).await?;
    decoder.restore(active as u32).await?;
    assert_eq!(decoder.lanes[active].tokens, before);
    assert_eq!(
        decoder.info(active as u32)?.residency,
        crate::decoder::LaneResidency::Device
    );
    let blocks = decoder.block_table(active as u32)?.to_vec();
    let actual = decoder
        .cache
        .storage_mut()
        .download(active, &blocks, before.len())
        .await?;
    let bytes = |checkpoint: &crate::decoder::state::StateCheckpoint| {
        checkpoint
            .tensors()
            .map(|tensor| Ok(tensor.as_slice::<u8>()?.to_vec()))
            .collect::<Result<Vec<_>>>()
    };
    assert_eq!(bytes(&actual)?, bytes(&expected)?);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_retained_resume_reserves_inherited_file_overhang() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("resume-overhang");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(2, 12)
        },
        NonZeroUsize::new(32).unwrap(),
    )
    .await?;
    batcher.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
    let prompts = [
        tokens(&[1, 2, 3, 4, 5, 6, 7, 1]),
        tokens(&[1, 2, 5, 6, 7, 1, 2, 3, 4, 5]),
        tokens(&[1, 2, 5, 6, 3, 4, 5, 6, 7, 1, 2, 3]),
    ];
    let mut previous = None;
    for prompt in &prompts {
        let (_, context) = batcher.submit_retained(Submission::new(prompt.clone(), 1))?;
        while !batcher.is_idle() {
            assert!(batcher.step().await?.failed.is_empty());
        }
        let lane = batcher
            .lanes
            .iter()
            .position(|slot| slot.context() == Some(context))
            .unwrap();
        batcher.decoder.download(lane as u32).await?;
        if let Some(previous) = previous {
            assert!(batcher.release_context(previous));
        }
        batcher.backing_store().clear_unused();
        previous = Some(context);
    }
    assert_eq!(batcher.backing_store().usage().retained_bytes, 1536);
    batcher.backing_store().set_capacity(4500)?;
    batcher.submit(Submission::new(tokens(&[7]), 20))?;
    assert!(batcher.step().await?.failed.is_empty());
    let context = previous.unwrap();
    let lane = batcher
        .lanes
        .iter()
        .position(|slot| slot.context() == Some(context))
        .unwrap();
    let before = batcher.decoder.info(lane as u32)?;
    let mut continuation = prompts[2].clone();
    continuation.push(U24::new(4));
    let result = batcher.resume_context(context, Submission::new(continuation, 1));
    assert!(
        matches!(
            result
                .as_ref()
                .err()
                .and_then(|error| error.downcast_ref::<CapacityError>()),
            Some(CapacityError::Waiting { .. })
        ),
        "resume must preserve the inherited file charge: {result:?}"
    );
    assert_eq!(batcher.decoder.info(lane as u32)?, before);
    assert!(matches!(batcher.lanes[lane], Slot::Retained(_)));
    // The same fork can also arrive at the queue head. Its nominal promise
    // fits alongside the running stream, but the inherited files do not.
    let mut fork = prompts[2].clone();
    fork.push(U24::new(4));
    let waiting = batcher.submit(Submission::new(fork, 1))?;
    let reused = batcher.decoder.usage().reused_tokens;
    let step = batcher.step().await?;
    assert!(step.failed.is_empty());
    assert!(step.admitted.iter().all(|event| event.request != waiting));
    assert_eq!(batcher.decoder.usage().reused_tokens, reused);
    assert_eq!(batcher.generation_usage().queued_requests, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_focus_pressure_drops_shared_coverage_before_admission() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("focus-overhang");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(2, 5)
        },
        NonZeroUsize::new(8).unwrap(),
    )
    .await?;
    // Two eight-token promises (1024 bytes each) plus one uncovered page.
    batcher.set_backing_store(BackingStore::disk(directory.config(2176)).await?)?;
    let prompt = tokens(&[1, 2, 3, 4, 5, 6, 7, 1]);
    let (_, context) = batcher.submit_retained(Submission::new(prompt.clone(), 1))?;
    let lane = batcher.step().await?.admitted[0].lane;
    batcher.decoder.download(lane).await?;
    assert!(batcher.release_context(context));

    // The running fork uses one page of the file. Pinning three for the next
    // turn would cover enough bytes but leave too few pages for the focus.
    batcher.submit(Submission::new(tokens(&[1, 2, 7, 7]), 5))?;
    assert_eq!(batcher.step().await?.admitted[0].cached_tokens, 2);
    batcher.submit(Submission::new(prompt, 1))?;
    let step = batcher.step().await?;
    assert!(step.failed.is_empty());
    assert!(step.admitted.is_empty(), "must charge all three uncovered pages");
    assert_eq!(batcher.generation_usage().queued_requests, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn disk_pending_backup_promotion_joins_one_payload_write() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("promote");
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Disk,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(0),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(2, 8)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    batcher.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
    batcher.submit_retained(Submission::new(tokens(&[1, 2, 3, 4, 5, 6, 7, 1]), 1))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let before = batcher.decoder.cache.storage().transfer_stats();
    batcher.decoder.config.host_backup_policy = crate::decoder::HostBackupPolicy::Early;
    batcher.start_optional().await?;
    assert_eq!(batcher.decoder.cache.storage().transfer_jobs(), 1);
    batcher.join_backup(0).await?;
    assert_eq!(batcher.generation_usage().promoted_backups, 1);
    assert_eq!(
        batcher.decoder.cache.storage().transfer_stats().host_copy_bytes - before.host_copy_bytes,
        512
    );
    let io = batcher.backing_store().disk_status().unwrap()["io"].clone();
    batcher.decoder.offload(0).await?;
    assert_eq!(batcher.backing_store().disk_status().unwrap()["io"], io);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn host_external_checkpoint_occupancy_delays_and_then_releases_admission() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Host,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(1024),
            ..config(2, 4)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    let (_, old) = batcher.submit_retained(Submission::new(tokens(&[7; 8]), 1))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let exported = batcher.export_context(old).await?.unwrap();
    assert!(batcher.release_context(old));
    assert_eq!(exported.host_bytes(), 512);
    let ids = [
        batcher.submit(Submission::new(tokens(&[1, 2, 3]), 6))?,
        batcher.submit(Submission::new(tokens(&[4, 5, 6]), 6))?,
    ];
    let expected = [tokens(&[1, 2, 3, 4, 5, 6]), tokens(&[6, 5, 4, 3, 2, 1])];
    for (id, output) in ids.into_iter().zip(&expected) {
        batcher.force_tokens(id, output)?;
    }
    let first = batcher.step().await?;
    assert!(first.tokens.is_empty());
    assert_eq!(batcher.generation_usage().running_requests, 1);
    assert_eq!(batcher.generation_usage().queued_requests, 1);
    drop(exported);
    batcher.backing_store().clear_unused();
    let mut actual = [Vec::new(), Vec::new()];
    for turn in 0..32 {
        if batcher.is_idle() {
            break;
        }
        let step = batcher.step().await?;
        if turn == 0 {
            assert_eq!(batcher.generation_usage().running_requests, 2);
        }
        assert!(step.failed.is_empty());
        for event in step.tokens {
            actual[usize::from(event.request == ids[1])].push(event.token);
        }
    }
    assert!(batcher.is_idle());
    assert_eq!(actual, expected);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn early_backup_retries_unchanged_boundary_after_backing_release() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Host,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(1536),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(1, 8)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    let (_, old) = batcher.submit_retained(Submission::new(tokens(&[7; 8]), 1))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let competing = batcher.export_context(old).await?.unwrap();
    assert!(batcher.release_context(old));
    assert_eq!(competing.host_bytes(), 512);
    let store = batcher.backing_store();
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, 512);

    let prompt = tokens(&[1, 2, 3, 4, 5, 6, 7, 1]);
    batcher.submit_retained(Submission::new(prompt.clone(), 1))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let identity = batcher.decoder.lanes[0].identity.clone();
    let end = batcher.decoder.lanes[0].tokens.len();
    let before = batcher.generation_usage().backup_operations;
    batcher.decoder.config.host_backup_policy = crate::decoder::HostBackupPolicy::Early;
    assert!(batcher.has_maintenance());
    batcher.maintenance().await?;
    assert!(batcher.decoder.lanes[0].checkpoint.is_none());
    assert_eq!(batcher.generation_usage().backup_operations, before);
    for _ in 0..16 {
        assert!(!batcher.has_maintenance(), "unchanged pressure must not spin");
        batcher.maintenance().await?;
    }
    assert_eq!(batcher.generation_usage().backup_operations, before);

    drop(competing);
    store.clear_unused();
    println!(
        "early retry: budget={}, half={}, retained={}, end={end}, has_maintenance={}",
        store.usage().capacity_bytes,
        store.usage().capacity_bytes / 2,
        store.usage().retained_bytes,
        batcher.has_maintenance(),
    );
    assert_eq!(store.usage().retained_bytes, 0);
    assert!(std::rc::Rc::ptr_eq(&identity, &batcher.decoder.lanes[0].identity));
    assert_eq!(batcher.decoder.lanes[0].tokens.len(), end);
    assert!(
        batcher.has_maintenance(),
        "released backing capacity must re-enable the unchanged boundary"
    );
    batcher.maintenance().await?;
    assert_eq!(batcher.generation_usage().backup_operations, before + 1);
    assert_eq!(store.usage().retained_bytes, 512);
    assert!(batcher.decoder.lanes[0].checkpoint.is_some());
    assert!(!batcher.has_maintenance());
    assert_history(&batcher.decoder, 0, &prompt).await?;
    batcher.decoder.offload(0).await?;
    batcher.decoder.restore(0).await?;
    assert_history(&batcher.decoder, 0, &prompt).await?;
    Ok(())
}

async fn early_backup_batcher(
    model: &HistoryModel,
    store: BackingStore,
) -> Result<(ContinuousBatcher<'_, HistoryModel>, Vec<U24>)> {
    let mut batcher = ContinuousBatcher::new(
        model,
        DecoderConfig {
            cache_mode: if store.is_disk() {
                CacheMode::Disk
            } else {
                CacheMode::Host
            },
            max_host_bytes: crate::decoder::CacheBudget::Bytes(store.host_usage().capacity_bytes),
            host_backup_policy: crate::decoder::HostBackupPolicy::Pressure,
            ..config(1, 8)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    batcher.set_backing_store(store)?;
    let prompt = tokens(&[1, 2, 3, 4, 5, 6, 7, 1]);
    batcher.submit_retained(Submission::new(prompt.clone(), 1))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    batcher.decoder.config.host_backup_policy = crate::decoder::HostBackupPolicy::Early;
    Ok((batcher, prompt))
}

#[clumsy_compute_macros::test]
async fn early_backup_retry_tracks_capacity_not_publication_or_counters() -> Result<()> {
    use crate::decoder::backing::{
        CopyKey,
        CopyValue,
    };
    let model = HistoryModel::default();
    let store = BackingStore::new(1024);
    let (mut batcher, prompt) = early_backup_batcher(&model, store.clone()).await?;
    let owner = std::rc::Rc::new(());
    let ready_key = CopyKey::recurrent(&owner, 1);
    let (retained, writer) = store.request(ready_key.clone(), 256)?;
    let (pending, pending_writer) = store.request(CopyKey::recurrent(&owner, 2), 128)?;
    batcher.maintenance().await?;
    assert!(!batcher.has_maintenance());
    assert_eq!(store.usage().reserved_bytes, 384);

    writer.unwrap().publish(CopyValue::Recurrent(Box::new([Some(Box::new([
        clumsy_nn::StoredTensor::host(Tensor::from_vec(vec![7u8; 256], &[256])?)?,
    ]))])))?;
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (256, 128));
    assert!(!batcher.has_maintenance(), "publication frees no capacity");
    let (extra, extra_writer) = store.request(CopyKey::recurrent(&owner, 3), 128)?;
    assert!(
        !batcher.has_maintenance(),
        "worsening capacity cannot reopen a deferral"
    );
    drop((extra_writer, extra));
    let (hit, writer) = store.request(ready_key, 256)?;
    assert!(writer.is_none());
    drop(hit);
    assert!(store.usage().failures > 0 && store.usage().hits > 0);
    for _ in 0..16 {
        assert!(
            !batcher.has_maintenance(),
            "accounting counters are not released capacity"
        );
        batcher.maintenance().await?;
    }

    drop((pending_writer, pending));
    store.clear_unused();
    assert_eq!(store.usage().retained_bytes, 256);
    assert_eq!(store.usage().reserved_bytes, 0);
    assert!(batcher.has_maintenance(), "a partial release permits reconsideration");
    batcher.maintenance().await?;
    for _ in 0..16 {
        assert!(
            !batcher.has_maintenance(),
            "insufficient release must settle after one reconsideration"
        );
        batcher.maintenance().await?;
    }
    assert_eq!(batcher.generation_usage().backup_operations, 0);
    store.set_capacity(1536)?;
    assert!(
        batcher.has_maintenance(),
        "an increased optional limit permits reconsideration"
    );
    batcher.maintenance().await?;
    assert_eq!(batcher.generation_usage().backup_operations, 1);
    assert_eq!(batcher.generation_usage().optional_backup_bytes, 512);
    assert_eq!(store.usage().retained_bytes, 768);
    assert!(!batcher.has_maintenance());
    assert_history(&batcher.decoder, 0, &prompt).await?;
    drop(retained);
    store.clear_unused();
    for _ in 0..16 {
        assert!(
            !batcher.has_maintenance(),
            "a completed backup must not be submitted twice"
        );
        batcher.maintenance().await?;
    }
    assert_eq!(batcher.generation_usage().backup_operations, 1);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn early_backup_retries_disk_file_slots_without_byte_release() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("early-file-retry");
    let model = HistoryModel::default();
    let mut config = directory.config(8192);
    config.capacity_files = 1;
    let store = BackingStore::disk(config).await?;
    let (mut batcher, prompt) = early_backup_batcher(&model, store.clone()).await?;
    let reserved = store.disk_backend().unwrap().reserve_files(&store, 1)?;
    let queue = batcher.decoder.cache.storage().transfer_queue()?;
    let active = queue.reserve(0)?;
    batcher.start_optional().await?;
    assert_eq!(batcher.generation_usage().backup_operations, 0);
    assert_eq!(store.disk_status().unwrap()["files"]["admission_failures"], 0);
    drop(active);
    assert!(
        batcher.has_maintenance(),
        "the active-job gate must not consume an attempt"
    );
    batcher.maintenance().await?;
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    assert_eq!(store.disk_status().unwrap()["files"]["admission_failures"], 1);
    assert_eq!(queue.jobs(), 0);
    for _ in 0..16 {
        assert!(
            !batcher.has_maintenance(),
            "preflight rollback must not reopen its own attempt"
        );
        batcher.maintenance().await?;
    }
    assert_eq!(store.disk_status().unwrap()["files"]["admission_failures"], 1);
    drop(reserved);
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    assert!(
        batcher.has_maintenance(),
        "file slots can recover without a byte change"
    );
    batcher.maintenance().await?;
    assert_eq!(batcher.generation_usage().backup_operations, 1);
    assert_eq!(store.usage().retained_bytes, 512);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 1);
    assert_eq!(queue.jobs(), 0);
    assert!(!batcher.has_maintenance());
    let io = store.disk_status().unwrap()["io"].clone();
    batcher.decoder.offload(0).await?;
    assert_eq!(store.disk_status().unwrap()["io"], io);
    batcher.decoder.restore(0).await?;
    assert_history(&batcher.decoder, 0, &prompt).await?;
    assert!(!batcher.has_maintenance());
    Ok(())
}

#[cfg(unix)]
#[clumsy_compute_macros::test]
async fn early_backup_failure_does_not_retry_its_own_release() -> Result<()> {
    let directory = crate::decoder::disk::tests::Fixture::new("early-failed-copy");
    let displaced = crate::decoder::disk::tests::Fixture::new("early-displaced-copy");
    let model = HistoryModel::default();
    let store = BackingStore::disk(directory.config(8192)).await?;
    let (mut batcher, prompt) = early_backup_batcher(&model, store.clone()).await?;
    batcher.start_optional().await?;
    assert_eq!(batcher.generation_usage().backup_operations, 1);
    assert_eq!(batcher.decoder.cache.storage().transfer_jobs(), 1);
    // Spawn queues the transfer on this local runtime. Move its parent before
    // yielding, so the real create fails while the directory lock stays held.
    std::fs::rename(&directory.0, &displaced.0)?;
    batcher.maintenance().await?;
    std::fs::rename(&displaced.0, &directory.0)?;
    assert_eq!(batcher.generation_usage().copy_failures, 1);
    assert_eq!(store.disk_status().unwrap()["files"]["open_failures"], 1);
    assert_eq!(store.disk_status().unwrap()["files"]["used"], 0);
    assert_eq!((store.usage().retained_bytes, store.usage().reserved_bytes), (0, 0));
    assert!(batcher.decoder.lanes[0].checkpoint.is_none());
    assert_history(&batcher.decoder, 0, &prompt).await?;
    for _ in 0..16 {
        assert!(
            !batcher.has_maintenance(),
            "failed submitted work cannot use its own release to retry"
        );
        batcher.maintenance().await?;
    }
    assert_eq!(batcher.generation_usage().backup_operations, 1);
    assert_eq!(batcher.decoder.cache.storage().transfer_jobs(), 0);
    // Explicit demand still succeeds for the same boundary after the path is
    // restored; optional attempt history must not block required preservation.
    batcher.decoder.offload(0).await?;
    batcher.decoder.restore(0).await?;
    assert_history(&batcher.decoder, 0, &prompt).await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn host_live_import_falls_back_to_all_resident_promises() -> Result<()> {
    let model = HistoryModel::default();
    let mut batcher = ContinuousBatcher::new(
        &model,
        DecoderConfig {
            cache_mode: CacheMode::Host,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(512),
            ..config(2, 4)
        },
        NonZeroUsize::new(2).unwrap(),
    )
    .await?;
    let old = batcher.submit(Submission::new(tokens(&[4, 5]), 5))?;
    assert_eq!(batcher.step().await?.tokens.len(), 1);
    let checkpoint = batcher.export_request(old, 1, &()).await?;
    assert!(batcher.cancel(old));
    batcher.submit(Submission::new(tokens(&[1, 2]), 5))?;
    batcher.step().await?;
    let before = batcher.decoder.usage();
    let error = batcher.import_request(&checkpoint).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<CapacityError>(),
        Some(&CapacityError::Waiting {
            required: 5,
            available: 3
        })
    );
    assert_eq!(batcher.decoder.usage(), before);
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    batcher.import_request(&checkpoint).await?;
    let mut outputs = 0;
    while !batcher.is_idle() {
        outputs += batcher.step().await?.tokens.len();
    }
    assert_eq!(outputs, 4);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preservation_service_quanta_rotate_and_new_arrivals_cannot_starve_waiters() -> Result<()> {
    for mode in [CacheMode::Host, CacheMode::Disk] {
        let directory = crate::decoder::disk::tests::Fixture::new("service-quanta");
        let model = HistoryModel::default();
        let host = DecoderConfig {
            cache_mode: mode,
            max_host_bytes: crate::decoder::CacheBudget::Bytes(if mode == CacheMode::Host { 1024 } else { 0 }),
            ..config(2, 4)
        };
        let mut batcher = ContinuousBatcher::new(&model, host, NonZeroUsize::new(2).unwrap()).await?;
        if mode == CacheMode::Disk {
            batcher.set_backing_store(BackingStore::disk(directory.config(4096)).await?)?;
        }
        batcher.set_limits(GenerationLimits {
            max_batch_tokens: 1,
            ..Default::default()
        })?;
        batcher.submit(Submission::new(tokens(&[1, 2, 3]), 6))?;
        batcher.submit(Submission::new(tokens(&[4, 5, 6]), 6))?;
        while !batcher.is_idle() {
            assert!(batcher.step().await?.failed.is_empty());
        }
        let order = model.calls.borrow().iter().map(|call| call.0).collect::<Vec<_>>();
        assert_eq!(&order[..12], &[0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1]);
        assert!(batcher.generation_usage().restore_operations > 0);
        batcher.quiesce().await?;
        if mode == CacheMode::Disk {
            let io = batcher.decoder.cache.storage().transfer_queue()?.file_io_stats();
            assert!(
                io.iter()
                    .flat_map(|stats| [stats.fixed, stats.ordinary, stats.worker, stats.standard])
                    .any(|route| route.reads > 0)
            );
        }
        drop(batcher);

        let directory = crate::decoder::disk::tests::Fixture::new("new-arrivals");
        let model = HistoryModel::default();
        let mut batcher = ContinuousBatcher::new(&model, host, NonZeroUsize::new(2).unwrap()).await?;
        if mode == CacheMode::Disk {
            batcher.set_backing_store(BackingStore::disk(directory.config(4096)).await?)?;
        }
        batcher.set_limits(GenerationLimits {
            max_batch_tokens: 1,
            ..Default::default()
        })?;
        batcher.submit(Submission::new(tokens(&[1, 2, 3]), 6))?;
        batcher.step().await?;
        batcher.step().await?;
        for _ in 0..4 {
            let short = batcher.submit(Submission::new(tokens(&[4]), 1))?;
            let mut done = false;
            for _ in 0..20 {
                let step = batcher.step().await?;
                if step
                    .tokens
                    .iter()
                    .any(|event| event.request == short && event.finish.is_some())
                {
                    done = true;
                    break;
                }
            }
            assert!(done);
        }
        assert!(model.calls.borrow().iter().filter(|call| call.0 == 0).count() > 2);
        batcher.cancel_all();
        batcher.quiesce().await?;
    }
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preservation_ready_lane_computes_during_a_blocked_restore() -> Result<()> {
    for mode in [CacheMode::Host, CacheMode::Disk] {
        let directory = crate::decoder::disk::tests::Fixture::new("blocked-restore");
        let model = HistoryModel::default();
        let mut batcher = ContinuousBatcher::new(
            &model,
            DecoderConfig {
                cache_mode: mode,
                max_host_bytes: crate::decoder::CacheBudget::Bytes(if mode == CacheMode::Host { 2048 } else { 0 }),
                ..config(2, 8)
            },
            NonZeroUsize::new(2).unwrap(),
        )
        .await?;
        if mode == CacheMode::Disk {
            batcher.set_backing_store(BackingStore::disk(directory.config(8192)).await?)?;
        }
        batcher.submit(Submission::new(tokens(&[1, 2, 3]), 4))?;
        let other = batcher.submit(Submission::new(tokens(&[4, 5, 6]), 4))?;
        assert_eq!(batcher.step().await?.processed_tokens, 4);
        batcher.decoder.offload(0).await?;
        let pause = std::rc::Rc::new(super::super::state::RestorePause::default());
        batcher.decoder.cache.storage.restore_pause = Some(pause.clone());
        batcher.prepare_host_focus().await?;
        pause.wait_until_entered().await?;
        let entered = pause.entered();
        let progressed = clumsy_runtime::time::timeout(std::time::Duration::from_secs(5), batcher.step()).await;
        let still_parked = !batcher.decoder.lanes[0].resident && batcher.restoring(0);
        pause.release();
        batcher.decoder.cache.storage.restore_pause = None;
        batcher.quiesce().await?;
        assert!(entered && still_parked);
        let step = progressed.context("ready lane waited for unrelated restore")??;
        assert_eq!(step.processed_tokens, 1);
        assert_eq!(step.tokens.len(), 1);
        assert_eq!(step.tokens[0].request, other);
    }
    Ok(())
}
