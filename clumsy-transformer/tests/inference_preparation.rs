use clumsy_nn::{
    Device,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::bytes::to_le_bytes;
use clumsy_tensor::tuning::{
    ModelProfile,
    ModelProfileReport,
};
use clumsy_tensor::{
    TuningLevel,
    TuningPolicy,
    tuning,
};
use clumsy_transformer::decoder::Submission;
use clumsy_transformer::{
    Logits,
    decoder::{
        CacheLayout,
        CacheState,
        CapacityError,
        DecoderConfig,
        DecoderStep,
        LaneInput,
        LaneStorage,
        ModelTuning,
        PreparationCase,
        PreparationPhase,
        ReplayStats,
        StateSpec,
        TokenDecoder,
        TokenLane,
        TokenModel,
        TokenWorkload,
        workload::{
            WorkloadRole,
            WorkloadRoute,
        },
    },
};
use std::num::NonZeroUsize;
use std::{
    cell::{
        Cell,
        RefCell,
    },
    future::Future,
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
};
#[path = "../examples/support/tiny_preparation_model.rs"]
mod tiny;

#[derive(Clone, Copy, Default)]
enum Failure {
    #[default]
    None,
    Error,
    Pending,
}
#[derive(Debug)]
struct Call {
    generated: bool,
    lanes: Vec<(u32, u32, Vec<U24>)>,
    policy: TuningPolicy,
}
#[derive(Default)]
struct Probe {
    calls: RefCell<Vec<Call>>,
    tuning_calls: RefCell<Vec<(WorkloadRoute, Vec<TokenLane>)>>,
    failure: Cell<Failure>,
    invalidations: Rc<Cell<usize>>,
}
struct Cache {
    storage: LaneStorage,
    invalidations: Rc<Cell<usize>>,
}
impl CacheState for Cache {
    fn storage(&self) -> &LaneStorage {
        &self.storage
    }
    fn storage_mut(&mut self) -> &mut LaneStorage {
        &mut self.storage
    }
    fn reset_execution(&mut self) {
        self.invalidations.set(self.invalidations.get() + 1);
    }
}
impl Probe {
    async fn execute(&self, step: &DecoderStep<'_>, logits: Logits, generated: bool) -> Result<Tensor> {
        self.calls.borrow_mut().push(Call {
            generated,
            lanes: step
                .lanes
                .iter()
                .map(|lane| (lane.lane, lane.position, lane.tokens.to_vec()))
                .collect(),
            policy: tuning::requested_policy(),
        });
        if generated {
            match self.failure.get() {
                Failure::None => {}
                Failure::Error => anyhow::bail!("feedback failure"),
                Failure::Pending => std::future::pending::<()>().await,
            }
        }
        let mut output = Vec::new();
        for lane in step.lanes {
            let count = if logits == Logits::Last { 1 } else { lane.tokens.len() };
            let next = (lane.tokens.last().unwrap().get() as usize + 1) % 8;
            for _ in 0..count {
                output.extend((0..8).map(|index| if index == next { 1f32 } else { 0. }));
            }
        }
        let rows = output.len() / 8;
        Tensor::from_vec(output, &[rows, 8])
    }
}
impl TokenModel for Probe {
    type Cache = Cache;
    type Observation = ();
    fn tuning(&self, workload: &TokenWorkload<'_>) -> ModelTuning<'_> {
        self.tuning_calls
            .borrow_mut()
            .push((workload.route, workload.lanes().collect()));
        ModelTuning::Automatic
    }
    fn vocab_size(&self) -> usize {
        8
    }
    fn max_seq_len(&self) -> usize {
        32
    }
    fn eos_token(&self) -> Option<U24> {
        Some(U24::new(4))
    }
    async fn allocate_cache(&self, layout: CacheLayout) -> Result<Cache> {
        let mut spec = StateSpec::default();
        spec.history(Device::Cpu, 1, 4, None);
        Ok(Cache {
            storage: LaneStorage::new(layout, spec).await?,
            invalidations: self.invalidations.clone(),
        })
    }
    async fn forward_batch(
        &self,
        _cache: &mut Cache,
        step: &DecoderStep<'_>,
        logits: Logits,
        _observe: Option<impl FnMut((), &Tensor)>,
    ) -> Result<Tensor> {
        self.execute(step, logits, false).await
    }
    async fn forward_generated_token(&self, _cache: &mut Cache, step: &DecoderStep<'_>) -> Result<Tensor> {
        self.execute(step, Logits::Last, true).await
    }
}
fn config() -> DecoderConfig {
    DecoderConfig {
        lane_count: 3,
        block_size: 2,
        max_seq_len: 16,
        ..Default::default()
    }
}
fn case() -> PreparationCase {
    PreparationCase {
        prompts: vec![vec![U24::new(1), U24::new(2), U24::new(3)]],
        prefill_chunk_size: NonZeroUsize::new(2).unwrap(),
        decode_steps: 2,
    }
}
async fn retain_other_state(decoder: &mut TokenDecoder<'_, Probe>) -> Result<()> {
    decoder
        .append(&[LaneInput {
            lane: 2,
            tokens: &[U24::new(1), U24::new(2)],
        }])
        .await?;
    decoder.reset(2)?;
    decoder
        .append(&[LaneInput {
            lane: 1,
            tokens: &[U24::new(3)],
        }])
        .await?;
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_uses_real_feedback_and_retains_other_requests_and_prefixes() -> Result<()> {
    let probe = Probe::default();
    let mut decoder = TokenDecoder::new(&probe, config()).await?;
    retain_other_state(&mut decoder).await?;
    let before = decoder.usage();
    let table = decoder.block_table(1)?.to_vec();
    probe.calls.borrow_mut().clear();
    probe.tuning_calls.borrow_mut().clear();
    let cases = [case()];
    let report = tuning::do_tuning(TuningLevel::Parameters, || decoder.prepare_inference(&cases)).await?;
    assert_eq!(report.replay, ReplayStats::default());
    assert_eq!(report.cases[0].lanes, [0]);
    assert_eq!(report.cases[0].prefill_tokens, 3);
    assert_eq!(report.cases[0].prefill_batches, 2);
    assert_eq!(report.cases[0].generated_steps, 2);
    assert_eq!(report.cases[0].batched_feedback_steps, 0);
    let steps = &report.cases[0].steps;
    assert_eq!(
        steps
            .iter()
            .map(|step| step.lanes[0].shape.new_tokens)
            .collect::<Vec<_>>(),
        [2, 1, 1, 1]
    );
    assert_eq!(
        steps
            .iter()
            .map(|step| step.lanes[0].shape.context_tokens)
            .collect::<Vec<_>>(),
        [0, 2, 3, 4]
    );
    assert_eq!(steps[2].phase, PreparationPhase::GeneratedFeedback);
    assert_eq!(
        probe
            .tuning_calls
            .borrow()
            .iter()
            .map(|(route, lanes)| {
                assert_eq!(lanes.len(), 1);
                let lane = lanes[0];
                assert!(!lane.conditioned);
                (
                    *route,
                    lane.shape.role,
                    lane.shape.context_tokens,
                    lane.shape.new_tokens,
                )
            })
            .collect::<Vec<_>>(),
        [
            (WorkloadRoute::Append, WorkloadRole::Supplied, 0, 2),
            (WorkloadRoute::Append, WorkloadRole::Supplied, 2, 1),
            (WorkloadRoute::Generated, WorkloadRole::Generated, 3, 1),
            (WorkloadRoute::Generated, WorkloadRole::Generated, 4, 1),
        ]
    );
    {
        let calls = probe.calls.borrow();
        assert_eq!(calls.len(), 4);
        assert!(
            calls
                .iter()
                .all(|call| call.policy == TuningPolicy::Enabled(TuningLevel::Parameters))
        );
        assert!(!calls[0].generated && !calls[1].generated);
        assert!(calls[2].generated && calls[3].generated);
        assert_eq!(calls[2].lanes, [(0, 3, vec![U24::new(4)])]);
        assert_eq!(calls[3].lanes, [(0, 4, vec![U24::new(5)])]);
    }
    assert_eq!(decoder.info(0)?.seq_len, 0);
    assert_eq!(decoder.info(1)?.seq_len, 1);
    assert_eq!(decoder.block_table(1)?, table);
    assert_eq!(decoder.usage(), before);
    assert_eq!(probe.invalidations.get(), 1);
    decoder.invalidate_replay();
    assert_eq!(probe.invalidations.get(), 2);
    assert_eq!(decoder.info(1)?.seq_len, 1);
    assert_eq!(decoder.reuse_prefix(2, &[U24::new(1), U24::new(2)])?, 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_validates_all_cases_and_distinguishes_batched_feedback() -> Result<()> {
    let probe = Probe::default();
    let mut decoder = TokenDecoder::new(&probe, config()).await?;
    let mut invalid = case();
    invalid.prompts[0][0] = U24::new(8);
    assert!(decoder.prepare_inference(&[case(), invalid]).await.is_err());
    assert!(probe.calls.borrow().is_empty());
    assert_eq!(probe.invalidations.get(), 0);
    let batched = PreparationCase {
        prompts: vec![vec![U24::new(1)], vec![U24::new(2), U24::new(3), U24::new(4)]],
        prefill_chunk_size: NonZeroUsize::new(2).unwrap(),
        decode_steps: 2,
    };
    let cases = [batched];
    let report = tuning::without_tuning(|| decoder.prepare_inference(&cases)).await?;
    assert_eq!(report.cases[0].generated_steps, 0);
    assert_eq!(report.cases[0].batched_feedback_steps, 2);
    assert_eq!(
        report.cases[0].steps[0]
            .lanes
            .iter()
            .map(|lane| lane.shape.new_tokens)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(report.cases[0].steps[1].lanes[0].shape.context_tokens, 2);
    assert!(
        probe
            .calls
            .borrow()
            .iter()
            .all(|call| !call.generated && call.policy == TuningPolicy::Bypass)
    );
    assert!((0..3).all(|lane| decoder.info(lane).unwrap().seq_len == 0));
    assert_eq!(decoder.usage().live_blocks, 0);
    assert_eq!(decoder.usage().cached_blocks, 0);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_releases_temporary_state_after_failure_and_cancellation() -> Result<()> {
    let probe = Probe::default();
    let mut decoder = TokenDecoder::new(&probe, config()).await?;
    retain_other_state(&mut decoder).await?;
    let before = decoder.usage();
    probe.failure.set(Failure::Error);
    assert!(
        decoder
            .prepare_inference(&[case()])
            .await
            .unwrap_err()
            .to_string()
            .contains("feedback failure")
    );
    assert_eq!(decoder.usage(), before);
    assert_eq!(decoder.info(0)?.seq_len, 0);
    assert_eq!(decoder.info(1)?.seq_len, 1);
    probe.failure.set(Failure::Pending);
    let cases = [case()];
    let mut future = Box::pin(decoder.prepare_inference(&cases));
    assert!(matches!(
        future.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    drop(future);
    assert!(probe.calls.borrow().last().unwrap().generated);
    assert_eq!(decoder.usage(), before);
    assert_eq!(decoder.info(0)?.seq_len, 0);
    assert_eq!(decoder.info(1)?.seq_len, 1);
    assert_eq!(decoder.reuse_prefix(2, &[U24::new(1), U24::new(2)])?, 2);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn preparation_capacity_failure_preserves_unused_prefixes() -> Result<()> {
    let probe = Probe::default();
    let mut decoder = TokenDecoder::new(
        &probe,
        DecoderConfig {
            lane_count: 1,
            block_size: 2,
            max_seq_len: 2,
            ..Default::default()
        },
    )
    .await?;
    let prefix = [U24::new(1), U24::new(2)];
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &prefix,
        }])
        .await?;
    decoder.reset(0)?;
    let before = decoder.usage();
    let cases = [PreparationCase {
        prompts: vec![vec![U24::new(3)]],
        prefill_chunk_size: NonZeroUsize::MIN,
        decode_steps: 0,
    }];
    let error = decoder.prepare_inference(&cases).await.unwrap_err();
    assert_eq!(
        error.downcast_ref::<CapacityError>(),
        Some(&CapacityError::Waiting {
            required: 1,
            available: 0,
        }),
        "{error:#}"
    );
    assert_eq!(decoder.usage(), before);
    assert_eq!(decoder.info(0)?.seq_len, 0);
    assert_eq!(decoder.reuse_prefix(0, &prefix)?, 2);
    Ok(())
}

async fn actual_model(device: Device, native: bool) -> Result<()> {
    let profile = ModelProfile::new();
    // Explicit attachment is construction policy, even when this load is
    // polled under execution bypass. No whole-model caller scope is needed.
    let mut model = tuning::without_tuning(|| tiny::model(device.clone(), 2, Some(profile.clone()))).await?;
    assert!(profile.report().groups.is_empty());
    if native {
        model = model.with_native_replay().await?;
    }
    let prompt = [U24::new(1), U24::new(3)];
    let live_prompt = [U24::new(2), U24::new(7)];
    let continuation = [U24::new(5), U24::new(9)];
    tuning::without_tuning(|| async {
        model
            .append(
                &[LaneInput {
                    lane: 1,
                    tokens: &live_prompt,
                }],
                Logits::Last,
            )
            .await
    })
    .await?;
    // Two-token supplied appends use the same eager route before and after
    // preparation. Snapshot the logits before restoring the original request.
    let expected_logits = tuning::without_tuning(|| async {
        to_le_bytes(
            &model
                .append(
                    &[LaneInput {
                        lane: 1,
                        tokens: &continuation,
                    }],
                    Logits::Last,
                )
                .await?,
        )
        .await
    })
    .await?;
    model.reset(1)?;
    tuning::without_tuning(|| async {
        model
            .append(
                &[LaneInput {
                    lane: 1,
                    tokens: &live_prompt,
                }],
                Logits::Last,
            )
            .await
    })
    .await?;
    let before = model.cache_usage()?;
    let cases = [PreparationCase {
        prompts: vec![prompt.to_vec()],
        prefill_chunk_size: NonZeroUsize::new(2).unwrap(),
        decode_steps: 2,
    }];
    #[cfg(feature = "fastrace")]
    let measurements_before = tuning_counts();
    let report = tuning::do_tuning(TuningLevel::Parameters, || model.prepare_inference(&cases)).await?;
    let coverage = profile.report();
    assert!(
        coverage.groups.iter().any(|group| group.name.is_empty()),
        "Auto root must cover direct operations"
    );
    assert!(
        coverage
            .groups
            .iter()
            .any(|group| group.name == "model.layers.0.mlp.gate_proj"),
        "archive construction must retain layer groups"
    );
    let first_counts = profile_counts(&coverage);
    assert!(first_counts[3] > 0, "real model must report its unenrolled families");
    if native {
        assert!(first_counts[0] > 0, "real native model must report measured selections");
        assert!(
            first_counts[1] > 0,
            "resource recording/capture should reuse exact selections"
        );
    } else {
        assert_eq!(first_counts[0], 0);
    }
    assert_eq!(
        coverage.packed_profiles, 0,
        "dense fixture has no packed operations to enroll"
    );
    assert!(
        coverage
            .workloads
            .iter()
            .any(|workload| workload.partition.phase == "prefill"
                && workload.axis == "tokens"
                && workload.points.iter().any(|point| point.extent == 2))
    );
    assert!(
        coverage
            .workloads
            .iter()
            .any(|workload| workload.partition.phase == "decode"
                && workload.axis == "tokens"
                && workload.points.iter().any(|point| point.extent == 1))
    );
    #[cfg(feature = "fastrace")]
    if native {
        assert!(
            tuning_counts().1 > measurements_before.1,
            "real model preparation measured no enrolled operation"
        );
    }
    assert_eq!(model.info(0)?.seq_len, 0);
    assert_eq!(model.info(1)?.seq_len, 2);
    assert_eq!(model.cache_usage()?, before);
    assert_eq!(report.cases[0].generated_steps, 2);
    assert_eq!(
        report.replay,
        if native {
            ReplayStats {
                captures: 1,
                replays: 1,
            }
        } else {
            ReplayStats::default()
        }
    );
    // Leave the first graph retained: preparation itself must invalidate it
    // before the next eager selection and capture pass.
    #[cfg(feature = "fastrace")]
    let reuse_before = tuning_counts();
    let repeated = tuning::do_tuning(TuningLevel::Parameters, || model.prepare_inference(&cases)).await?;
    let reused_counts = profile_counts(&profile.report());
    assert_eq!(reused_counts[0], first_counts[0]);
    if native {
        assert!(reused_counts[1] > first_counts[1]);
    }
    #[cfg(feature = "fastrace")]
    assert_eq!(
        tuning_counts(),
        reuse_before,
        "compatible re-preparation should reuse exact selections"
    );
    assert_eq!(repeated.replay, report.replay);
    assert_eq!(model.info(1)?.seq_len, 2);
    assert_eq!(model.cache_usage()?, before);
    let actual_logits = tuning::without_tuning(|| async {
        to_le_bytes(
            &model
                .append(
                    &[LaneInput {
                        lane: 1,
                        tokens: &continuation,
                    }],
                    Logits::Last,
                )
                .await?,
        )
        .await
    })
    .await?;
    assert_eq!(
        actual_logits, expected_logits,
        "preparation changed unrelated request logits"
    );
    model.reset(1)?;
    let stats = model.session(0)?.replay_stats();
    let mut generator = model.into_generator(NonZeroUsize::new(2).unwrap())?;
    let request = generator.submit(Submission::new(prompt.to_vec(), 3))?;
    generator.force_tokens(request, &[U24::new(4), U24::new(5), U24::new(6)])?;
    let mut tokens = Vec::new();
    #[cfg(feature = "fastrace")]
    let serving_before = tuning_counts();
    while !generator.is_idle() {
        let step = generator.step().await?;
        assert!(step.failed.is_empty());
        tokens.extend(step.tokens.into_iter().map(|token| token.token));
    }
    assert_eq!(tokens, [U24::new(4), U24::new(5), U24::new(6)]);
    #[cfg(feature = "fastrace")]
    assert_eq!(
        tuning_counts(),
        serving_before,
        "normal serving must not time alternatives"
    );
    let after = generator.replay_stats();
    assert_eq!(after.captures, stats.captures);
    assert_eq!(after.replays, stats.replays + if native { 2 } else { 0 });
    assert_eq!(generator.cache_usage().live_blocks, 0);
    assert_eq!(profile_counts(&profile.report())[0], reused_counts[0]);
    eprintln!(
        "INFERENCE_PREPARATION device={device:?} report={report:?} repeated={repeated:?} serving={after:?} automatic_invalidation=true unrelated_logits_equal=true coverage={coverage:?}"
    );
    Ok(())
}

// Measured, exact, heuristic and unenrolled remain distinct; none is inferred
// from graph counts or from the requested effort alone.
fn profile_counts(report: &ModelProfileReport) -> [u64; 4] {
    let mut counts = [0; 4];
    for family in report.groups.iter().flat_map(|group| &group.families) {
        counts[0] += family.counts.measured;
        counts[1] += family.counts.exact_cache;
        counts[2] += family.counts.heuristic;
        counts[3] += family.counts.unenrolled;
        assert_eq!(
            family.counts.predicted, 0,
            "dense BF16 fixture has no eligible packed axis for prediction"
        );
    }
    counts
}

#[cfg(feature = "fastrace")]
fn tuning_counts() -> (u64, u64) {
    let counts = clumsy_nn::profiling::discovery_counters();
    (counts.tuning_timers, counts.tuning_measurements)
}

#[clumsy_compute_macros::test]
async fn actual_smollm3_cpu_preparation_and_generation() -> Result<()> {
    actual_model(Device::Cpu, false).await
}

#[clumsy_compute_macros::test]
async fn actual_archive_profile_scopes_full_forward_and_borrowed_session() -> Result<()> {
    let profile = ModelProfile::new();
    let mut model = tuning::without_tuning(|| tiny::model(Device::Cpu, 1, Some(profile.clone()))).await?;
    use clumsy_transformer::decoder::workload::{
        WorkloadConfig,
        WorkloadIdentity,
        WorkloadObserver,
        WorkloadRoute,
    };
    let traffic = WorkloadObserver::new(
        WorkloadIdentity::new("tiny", model.lane_config()?),
        WorkloadConfig::default(),
    )?;
    model.set_workload_observer(Some(traffic.clone()))?;
    let tokens = [U24::new(1), U24::new(3)];
    tuning::without_tuning(|| model.forward(&tokens, Logits::Last)).await?;
    assert!(
        profile.report().groups.is_empty(),
        "attached profile must still honor execution bypass"
    );
    let unrelated = ModelProfile::new();
    unrelated
        .context()
        .scope(|| model.forward(&tokens, Logits::Last))
        .await?;
    assert!(
        unrelated.report().groups.is_empty(),
        "a loaded model retains its own profile owner"
    );
    let before = profile_counts(&profile.report());
    assert!(before[3] > 0);
    {
        let mut session = model.session(0)?;
        session.forward(&tokens).await?;
        assert_eq!(session.len(), tokens.len());
        session.reset();
    }
    let after = profile_counts(&profile.report());
    assert!(
        after[3] > before[3],
        "borrowed session must retain the model execution scope"
    );
    assert_eq!(after[0], 0);
    assert_eq!(model.info(0)?.seq_len, 0);
    let snapshot = traffic.snapshot();
    assert_eq!(snapshot.totals.steps, 3);
    assert_eq!(
        snapshot
            .entries
            .iter()
            .filter(|entry| entry.shape.route == WorkloadRoute::Forward)
            .map(|entry| entry.counts.samples())
            .sum::<u64>(),
        2
    );
    assert_eq!(
        snapshot
            .entries
            .iter()
            .filter(|entry| entry.shape.route == WorkloadRoute::Append)
            .map(|entry| entry.counts.samples())
            .sum::<u64>(),
        1
    );
    Ok(())
}

#[clumsy_compute_macros::test]
async fn traffic_excludes_preparation_failures_and_cancelled_appends() -> Result<()> {
    use clumsy_transformer::decoder::{
        ContinuousBatcher,
        workload::{
            WorkloadConfig,
            WorkloadIdentity,
            WorkloadObserver,
            WorkloadRole,
        },
    };
    let probe = Probe::default();
    let observer = WorkloadObserver::new(WorkloadIdentity::new("probe", config()), WorkloadConfig::default())?;
    let mut decoder = TokenDecoder::new(&probe, config()).await?;
    decoder.set_workload_observer(Some(observer.clone()))?;
    let before = observer.snapshot();
    decoder.prepare_inference(&[case()]).await?;
    probe.failure.set(Failure::Error);
    assert!(decoder.prepare_inference(&[case()]).await.is_err());
    probe.failure.set(Failure::Pending);
    {
        let cases = [case()];
        let mut future = std::pin::pin!(decoder.prepare_inference(&cases));
        assert!(
            future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }
    assert_eq!(observer.snapshot(), before);
    probe.failure.set(Failure::None);
    assert!(
        decoder
            .append(&[LaneInput {
                lane: 0,
                tokens: &[U24::new(9)]
            }])
            .await
            .is_err()
    );
    assert_eq!(observer.snapshot(), before);
    drop(decoder);
    let mut batcher = ContinuousBatcher::new(&probe, config(), NonZeroUsize::new(2).unwrap()).await?;
    batcher.set_workload_observer(Some(observer.clone()))?;
    let request = batcher.submit(Submission::new(vec![U24::new(1); 3], 4))?;
    assert!(batcher.step().await?.tokens.is_empty());
    batcher.step().await?;
    assert_eq!(observer.snapshot().totals.steps, 2);
    assert!(
        observer
            .snapshot()
            .entries
            .iter()
            .all(|entry| entry.shape.lanes[0].role == WorkloadRole::Supplied)
    );
    probe.failure.set(Failure::Pending);
    {
        let mut future = std::pin::pin!(batcher.step());
        assert!(
            future
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }
    assert_eq!(observer.snapshot().totals.steps, 2);
    probe.failure.set(Failure::None);
    batcher.step().await?;
    assert_eq!(observer.snapshot().totals.steps, 3);
    probe.failure.set(Failure::Error);
    assert!(batcher.step().await.is_err());
    assert_eq!(observer.snapshot().totals.steps, 3);
    assert!(batcher.cancel(request));
    assert_eq!(observer.snapshot().totals.steps, 3);
    Ok(())
}

#[clumsy_compute_macros::test]
async fn observed_joint_plan_reaches_actual_preparation_routes() -> Result<()> {
    use clumsy_transformer::decoder::{
        ContinuousBatcher,
        workload::{
            PlannedWorkloadOrigin,
            PreparationBudget,
            SeedReservation,
            WorkloadConfig,
            WorkloadIdentity,
            WorkloadLane,
            WorkloadObserver,
            WorkloadShape,
        },
    };
    let probe = Probe::default();
    let identity = WorkloadIdentity::new("probe", config());
    let collection = WorkloadConfig::default();
    let observer = WorkloadObserver::new(identity.clone(), collection)?;
    let mut batcher = ContinuousBatcher::new(&probe, config(), NonZeroUsize::new(8).unwrap()).await?;
    batcher.set_workload_observer(Some(observer.clone()))?;
    batcher.submit(Submission::new(vec![U24::new(1); 3], 2))?;
    batcher.submit(Submission::new(vec![U24::new(1); 7], 2))?;
    while !batcher.is_idle() {
        batcher.step().await?;
    }
    let json = observer.snapshot().to_json()?;
    let restored = WorkloadObserver::from_json(&identity, collection, &json)?;
    let snapshot = restored.snapshot();
    let plan = snapshot.plan_with_seeds(
        PreparationBudget {
            max_cases: 3,
            max_tokens: 30,
            max_lanes: 2,
            prefill_chunk_size: NonZeroUsize::new(8).unwrap(),
        },
        &[WorkloadShape {
            route: WorkloadRoute::Append,
            all_logits: false,
            conditioned: false,
            lanes: Box::new([WorkloadLane {
                new_tokens: 8,
                ..Default::default()
            }]),
        }],
        Some(SeedReservation {
            max_cases: NonZeroUsize::MIN,
            max_tokens: std::num::NonZeroU64::new(8).unwrap(),
        }),
    )?;
    assert_eq!(plan.tokens, 30);
    assert_eq!(plan.seeds.covered, 1);
    assert_eq!(plan.cases[0].origin, PlannedWorkloadOrigin::Seed);
    let cases = plan.materialize(|n| Ok(vec![U24::new(1); n]))?;
    let mut decoder = TokenDecoder::new(&probe, config()).await?;
    decoder.set_workload_observer(Some(restored.clone()))?;
    let report = tuning::do_tuning(clumsy_tensor::TuningLevel::Plans, || decoder.prepare_inference(&cases)).await?;
    let seeded = &report.cases[0].steps[0];
    assert_eq!(seeded.lanes.len(), 1);
    assert_eq!(
        (seeded.lanes[0].shape.context_tokens, seeded.lanes[0].shape.new_tokens),
        (0, 8)
    );
    let initial = &report.cases[1].steps[0];
    assert_eq!(
        initial
            .lanes
            .iter()
            .map(|lane| (lane.shape.context_tokens, lane.shape.new_tokens))
            .collect::<Vec<_>>(),
        [(0, 3), (0, 7)]
    );
    let feedback = report.cases[2].steps.last().unwrap();
    assert_eq!(feedback.phase, PreparationPhase::BatchedFeedback);
    assert_eq!(
        feedback
            .lanes
            .iter()
            .map(|lane| (lane.shape.context_tokens, lane.shape.new_tokens))
            .collect::<Vec<_>>(),
        [(3, 1), (7, 1)]
    );
    assert_eq!(restored.snapshot(), snapshot);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &[U24::new(1); 4],
        }])
        .await?;
    decoder.reset(0)?;
    assert_eq!(decoder.reuse_prefix(0, &[U24::new(1); 3])?, 2);
    decoder
        .append(&[LaneInput {
            lane: 0,
            tokens: &[U24::new(1)],
        }])
        .await?;
    assert_eq!(restored.snapshot().totals.steps, snapshot.totals.steps + 2);
    assert!(
        restored
            .snapshot()
            .entries
            .iter()
            .any(|entry| entry.shape.lanes.len() == 1
                && entry.shape.lanes[0].context_tokens == 2
                && entry.shape.lanes[0].new_tokens == 1)
    );
    Ok(())
}

#[cfg(all(feature = "cuda", feature = "fastrace"))]
#[clumsy_compute_macros::test]
#[ignore = "requires CUDA and current model-support kernel images"]
async fn actual_smollm3_cuda_preparation_captures_then_replays() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Cuda(_)));
    actual_model(device, true).await
}

#[cfg(all(feature = "hip", feature = "fastrace"))]
#[clumsy_compute_macros::test]
#[ignore = "requires HIP and current model-support kernel images"]
async fn actual_smollm3_hip_preparation_captures_then_replays() -> Result<()> {
    let device = Device::from_env()?;
    assert!(matches!(device, Device::Hip(_)));
    actual_model(device, true).await
}
