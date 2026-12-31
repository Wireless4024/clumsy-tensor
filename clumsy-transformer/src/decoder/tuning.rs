//! Borrowed token execution facts and a shared model tuning boundary.
use super::{
    DecoderStep,
    LaneStep,
    TokenModel,
    workload::{
        TokenLane,
        Traffic,
        WorkloadRoute,
    },
};
use crate::{
    Logits,
    PreparedPrompt,
};
pub use clumsy_nn::tuning::ModelTuning;
use clumsy_nn::{
    Result,
    Tensor,
    U24,
};
use core::future::Future;

/// Metadata at a validated decoder call, or an outer fresh-state Auto forward.
/// It borrows the current inputs without retaining tokens, tensors or cache state.
pub struct TokenWorkload<'a> {
    pub route: WorkloadRoute,
    pub logits: Logits,
    step: &'a DecoderStep<'a>,
    traffic: &'a Traffic<'a>,
}
impl<'a> TokenWorkload<'a> {
    pub(super) fn new(
        step: &'a DecoderStep<'a>,
        traffic: &'a Traffic<'a>,
        route: WorkloadRoute,
        logits: Logits,
    ) -> Self {
        Self {
            route,
            logits,
            step,
            traffic,
        }
    }
    pub fn lanes(&self) -> impl ExactSizeIterator<Item = TokenLane> + '_ {
        self.step.lanes.iter().enumerate().map(|(index, lane)| {
            let rows = match self.traffic {
                Traffic::Drafted(rows) => *rows,
                _ => lane.tokens.len(),
            };
            TokenLane::new(
                lane.lane,
                self.traffic.role(index),
                lane.position,
                rows,
                lane.prepared.is_some(),
            )
        })
    }
}

/// Full forwards retain their existing autograd semantics. This helper scopes
/// policy only; it neither allocates inference lanes nor adds no_grad.
pub(crate) async fn full_forward<M: TokenModel, F: Future<Output = Result<Tensor>>>(
    model: &M,
    tokens: &[U24],
    prepared: Option<&PreparedPrompt>,
    logits: Logits,
    forward: impl FnOnce() -> F,
) -> Result<Tensor> {
    let lanes = [LaneStep::fresh(tokens, prepared, &[])];
    let step = DecoderStep {
        block_size: 0,
        max_seq_len: u32::try_from(tokens.len())?,
        lanes: &lanes,
    };
    let traffic = Traffic::Supplied;
    let facts = TokenWorkload::new(&step, &traffic, WorkloadRoute::Forward, logits);
    model.tuning(&facts).scope(forward).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{
        CacheLayout,
        LaneStorage,
    };
    use clumsy_tensor::autograd::{
        BackwardMode,
        backward,
    };
    use std::cell::Cell;

    #[derive(Default)]
    struct FullForward(Cell<usize>);
    impl TokenModel for FullForward {
        type Cache = LaneStorage;
        type Observation = ();
        fn tuning(&self, workload: &TokenWorkload<'_>) -> ModelTuning<'_> {
            self.0.set(self.0.get() + 1);
            assert_eq!(workload.route, WorkloadRoute::Forward);
            assert_eq!(workload.logits, Logits::All);
            assert_eq!(
                workload.lanes().collect::<Vec<_>>(),
                [TokenLane::new(
                    0,
                    crate::decoder::workload::WorkloadRole::Supplied,
                    0,
                    3,
                    false
                )]
            );
            ModelTuning::Exact
        }
        fn vocab_size(&self) -> usize {
            8
        }
        fn max_seq_len(&self) -> usize {
            8
        }
        fn eos_token(&self) -> Option<U24> {
            None
        }
        async fn allocate_cache(&self, _: CacheLayout) -> Result<LaneStorage> {
            unreachable!("full forwards do not allocate decoder state")
        }
        async fn forward_batch(
            &self,
            _: &mut LaneStorage,
            _: &DecoderStep<'_>,
            _: Logits,
            _: Option<impl FnMut((), &Tensor)>,
        ) -> Result<Tensor> {
            unreachable!("full forwards do not use cached inference")
        }
    }

    #[clumsy_compute_macros::test]
    async fn full_forward_scopes_metadata_without_disabling_autograd() -> Result<()> {
        let model = FullForward::default();
        let value = Tensor::from_slice(&[2f64], &[])?.with_grad()?;
        let tokens = [U24::new(1); 3];
        let output = full_forward(&model, &tokens, None, Logits::All, || value.mul(&value)).await?;
        assert_eq!(model.0.get(), 1);
        assert!(output.requires_grad());
        let gradients = backward(&output, None, BackwardMode::Detached).await?;
        assert_eq!(gradients.get(&value)?.unwrap().as_slice::<f64>()?, [4.]);
        Ok(())
    }
}
