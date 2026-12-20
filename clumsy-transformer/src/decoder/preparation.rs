//! Representative inference runs over temporary lanes in the existing decoder.
use super::{
    Append,
    CacheState,
    Lane,
    LaneInput,
    ReplayStats,
    TokenDecoder,
    TokenModel,
    workload::{
        Traffic,
        WorkloadRole,
    },
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_nn::tuning::{
    WorkloadPartition,
    WorkloadStep,
    with_workload_step,
};
use clumsy_nn::{
    Device,
    Result,
    Tensor,
    U24,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index_on_owner,
};

/// One representative text workload, executed before the next case begins.
/// Prompts may have different lengths. Feedback always uses greedy tokens from
/// the preceding model result; EOS does not shorten this fixed preparation run.
#[derive(Clone, Debug)]
pub struct PreparationCase {
    pub prompts: Vec<Vec<U24>>,
    pub prefill_chunk_size: std::num::NonZeroUsize,
    /// Number of feedback tokens actually appended after prefill. Use at least
    /// two to exercise first-decode preparation and a subsequent eligible replay.
    pub decode_steps: u32,
}

/// The actual model entry used for this preparation step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparationPhase {
    Prefill,
    GeneratedFeedback,
    BatchedFeedback,
}

/// Input geometry before a step. Context is committed KV length, independent of
/// the newly appended tokens and the number of active lanes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparationLane {
    pub lane: u32,
    pub new_tokens: usize,
    pub context_tokens: u32,
}

/// Per-lane facts remain explicit for ragged input; no summed/flattened row count
/// substitutes for a declared model input axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparationStep {
    pub phase: PreparationPhase,
    pub lanes: Vec<PreparationLane>,
}
impl PreparationStep {
    // Called only by the active, non-bypassed profile scope. Physical lane IDs
    // remain diagnostics: resource rebinding does not change the input contract.
    fn workload(&self) -> WorkloadStep {
        let (phase, route) = match self.phase {
            PreparationPhase::Prefill => ("prefill", "supplied"),
            PreparationPhase::GeneratedFeedback => ("decode", "generated"),
            PreparationPhase::BatchedFeedback => ("decode", "batched"),
        };
        let axis = self
            .lanes
            .first()
            .filter(|first| self.lanes.iter().all(|lane| lane.new_tokens == first.new_tokens))
            .map(|first| ("tokens".to_owned(), first.new_tokens as u64));
        let mut context = vec![
            ("batch".to_owned(), self.lanes.len().to_string()),
            ("route".to_owned(), route.to_owned()),
            (
                "kv_context".to_owned(),
                format!(
                    "{:?}",
                    self.lanes.iter().map(|lane| lane.context_tokens).collect::<Vec<_>>()
                ),
            ),
        ];
        if axis.is_none() {
            context.push((
                "new_tokens".to_owned(),
                format!(
                    "{:?}",
                    self.lanes.iter().map(|lane| lane.new_tokens).collect::<Vec<_>>()
                ),
            ));
        }
        WorkloadStep {
            partition: WorkloadPartition {
                phase: phase.to_owned(),
                context,
            },
            axis,
        }
    }
}

/// Work that actually reached the decoder's execution routes. These counts do
/// not imply that every operation has tunable alternatives or was measured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparationCaseReport {
    /// Temporary physical lane indices, released before preparation returns.
    pub lanes: Vec<u32>,
    pub prefill_tokens: usize,
    pub prefill_batches: usize,
    /// Calls through `TokenModel::forward_generated_token`, used for one lane.
    pub generated_steps: u32,
    /// Multi-lane feedback uses ordinary `forward_batch`, like the batcher.
    /// This does not qualify an architecture's single-lane generated route.
    pub batched_feedback_steps: u32,
    pub replay: ReplayStats,
    pub steps: Vec<PreparationStep>,
}

/// Execution coverage, separate from the enclosing tuning profile's selection
/// report. The decoder retains at most one native graph: a later incompatible
/// lane-count/KV-capacity signature replaces it, even within preparation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PreparationReport {
    pub cases: Vec<PreparationCaseReport>,
    pub replay: ReplayStats,
}

impl<M: TokenModel> TokenDecoder<'_, M> {
    /// Run representative prefill and actual generated feedback in empty,
    /// enabled, resident lanes. Inherits the current task-local tuning effort
    /// and model-profile scope; wrap this call in `clumsy_tensor::tuning::do_tuning`
    /// to request measured search. Explicit bypass remains effective.
    ///
    /// Every case is validated before the old native executable is invalidated.
    /// Temporary lanes are reset on success, error and cancellation and never
    /// publish reusable prefixes. Other requests, prefixes and parameters remain
    /// owned by this decoder. Existing unused prefixes are protected for the
    /// case; insufficient free capacity returns the ordinary allocation error.
    ///
    /// Eligible native decode uses the existing eager pass before recording;
    /// later compatible feedback replays it. Only one graph is retained, and
    /// resetting the temporary lanes retains that executable for normal serving.
    pub async fn prepare_inference(&mut self, cases: &[PreparationCase]) -> Result<PreparationReport> {
        ensure!(!cases.is_empty(), "inference preparation needs at least one case");
        let available = self
            .lanes
            .iter()
            .enumerate()
            .filter(|(_, lane)| {
                lane.tokens.is_empty()
                    && lane.enabled
                    && lane.resident
                    && lane.prefix.is_none()
                    && lane.prepared.is_none()
                    && lane.snapshot.is_none()
                    && lane.checkpoint.is_none()
            })
            .map(|(index, _)| index as u32)
            .collect::<Vec<_>>();
        for case in cases {
            ensure!(!case.prompts.is_empty(), "preparation case needs at least one prompt");
            ensure!(
                case.prompts.len() <= available.len(),
                "preparation needs {} empty enabled resident lanes, found {}",
                case.prompts.len(),
                available.len()
            );
            let mut total = 0usize;
            for prompt in &case.prompts {
                ensure!(!prompt.is_empty(), "preparation prompt must not be empty");
                let end = prompt
                    .len()
                    .checked_add(case.decode_steps as usize)
                    .context("preparation context overflow")?;
                ensure!(
                    end <= self.config.max_seq_len as usize,
                    "preparation prompt and feedback exceed decoder context"
                );
                ensure!(
                    prompt
                        .iter()
                        .all(|token| (token.get() as usize) < self.model.vocab_size()),
                    "preparation token outside model vocabulary"
                );
                total = total
                    .checked_add(prompt.len())
                    .context("preparation token count overflow")?;
            }
        }
        self.invalidate_replay();
        let before = self.cache.replay_stats();
        let mut report = PreparationReport::default();
        for case in cases {
            let mut temporary = TemporaryLanes::new(self, available[..case.prompts.len()].to_vec());
            report.cases.push(temporary.run(case).await?);
        }
        report.replay = replay_difference(self.cache.replay_stats(), before);
        Ok(report)
    }
}

struct TemporaryLanes<'decoder, 'model, M: TokenModel> {
    decoder: &'decoder mut TokenDecoder<'model, M>,
    lanes: Vec<u32>,
    protected_prefixes: Vec<usize>,
}
impl<'decoder, 'model, M: TokenModel> TemporaryLanes<'decoder, 'model, M> {
    fn new(decoder: &'decoder mut TokenDecoder<'model, M>, lanes: Vec<u32>) -> Self {
        let protected_prefixes = decoder
            .pool
            .0
            .borrow()
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| block.prefix.is_some())
            .map(|(index, _)| index)
            .collect::<Vec<_>>();
        for &block in &protected_prefixes {
            decoder.pool.pin(block);
        }
        for &lane in &lanes {
            decoder.lanes[lane as usize].publish_prefixes = false;
        }
        Self {
            decoder,
            lanes,
            protected_prefixes,
        }
    }

    async fn run(&mut self, case: &PreparationCase) -> Result<PreparationCaseReport> {
        let before = self.decoder.cache.replay_stats();
        let mut report = PreparationCaseReport {
            lanes: self.lanes.clone(),
            prefill_tokens: case.prompts.iter().map(Vec::len).sum(),
            prefill_batches: 0,
            generated_steps: 0,
            batched_feedback_steps: 0,
            replay: ReplayStats::default(),
            steps: Vec::new(),
        };
        let mut positions = vec![0usize; self.lanes.len()];
        let mut next = vec![U24::new(0); self.lanes.len()];
        loop {
            let pending = case
                .prompts
                .iter()
                .enumerate()
                .filter_map(|(index, prompt)| {
                    let start = positions[index];
                    (start < prompt.len()).then(|| {
                        let end = start.saturating_add(case.prefill_chunk_size.get()).min(prompt.len());
                        (index, end)
                    })
                })
                .collect::<Vec<_>>();
            if pending.is_empty() {
                break;
            }
            let inputs = pending
                .iter()
                .map(|&(index, end)| LaneInput {
                    lane: self.lanes[index],
                    tokens: &case.prompts[index][positions[index]..end],
                })
                .collect::<Vec<_>>();
            let step = self.step(PreparationPhase::Prefill, &inputs);
            let tokens = with_workload_step(
                || step.workload(),
                || async {
                    let logits = self
                        .decoder
                        .append_inner(
                            &inputs,
                            &[],
                            Append::Supplied(crate::Logits::Last, None::<fn(M::Observation, &Tensor)>),
                            Traffic::Preparation(WorkloadRole::Supplied),
                        )
                        .await?;
                    if case.decode_steps > 0 {
                        Ok(Some(greedy_tokens(&logits).await?))
                    } else {
                        Ok(None)
                    }
                },
            )
            .await?;
            report.steps.push(step);
            report.prefill_batches += 1;
            for (row, &(index, end)) in pending.iter().enumerate() {
                positions[index] = end;
                if let Some(tokens) = &tokens {
                    next[index] = tokens[row];
                }
            }
        }
        for _ in 0..case.decode_steps {
            let inputs = self
                .lanes
                .iter()
                .zip(&next)
                .map(|(&lane, token)| LaneInput {
                    lane,
                    tokens: std::slice::from_ref(token),
                })
                .collect::<Vec<_>>();
            let (phase, append) = if self.lanes.len() == 1 {
                report.generated_steps += 1;
                (PreparationPhase::GeneratedFeedback, Append::Generated)
            } else {
                report.batched_feedback_steps += 1;
                (
                    PreparationPhase::BatchedFeedback,
                    Append::Supplied(crate::Logits::Last, None::<fn(M::Observation, &Tensor)>),
                )
            };
            let step = self.step(phase, &inputs);
            next = with_workload_step(
                || step.workload(),
                || async {
                    let logits = self
                        .decoder
                        .append_inner(&inputs, &[], append, Traffic::Preparation(WorkloadRole::Generated))
                        .await?;
                    greedy_tokens(&logits).await
                },
            )
            .await?;
            report.steps.push(step);
        }
        report.replay = replay_difference(self.decoder.cache.replay_stats(), before);
        Ok(report)
    }

    fn step(&self, phase: PreparationPhase, inputs: &[LaneInput<'_>]) -> PreparationStep {
        PreparationStep {
            phase,
            lanes: inputs
                .iter()
                .map(|input| PreparationLane {
                    lane: input.lane,
                    new_tokens: input.tokens.len(),
                    context_tokens: self.decoder.lanes[input.lane as usize].tokens.len() as u32,
                })
                .collect(),
        }
    }
}
impl<M: TokenModel> Drop for TemporaryLanes<'_, '_, M> {
    fn drop(&mut self) {
        for &lane in &self.lanes {
            self.decoder.release(lane);
            self.decoder.lanes[lane as usize] = Lane::default();
        }
        for &block in &self.protected_prefixes {
            self.decoder.pool.release(block);
        }
    }
}

async fn greedy_tokens(logits: &Tensor) -> Result<Vec<U24>> {
    extreme_index_on_owner(logits, 1, Extremum::Max, true)
        .await?
        .to_device(&Device::Cpu)
        .await?
        .as_slice::<u32>()?
        .iter()
        .map(|&index| U24::checked(index).context("preparation argmax does not fit U24"))
        .collect()
}

fn replay_difference(after: ReplayStats, before: ReplayStats) -> ReplayStats {
    ReplayStats {
        captures: after.captures - before.captures,
        replays: after.replays - before.replays,
    }
}
