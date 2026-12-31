//! One FIFO per outgoing route. Send credit is granted by a receive, so
//! neither work nor an incoming transfer can wait behind a blocked send.
use super::*;
use futures_util::future::{
    FutureExt,
    LocalBoxFuture,
    poll_fn,
};
use std::task::Poll;

#[derive(Default)]
pub(super) struct Links {
    sends: [VecDeque<LocalBoxFuture<'static, Result<()>>>; 2],
    // Outward activation and returning cotangent at the local fold.
    turn: [Option<Tensor>; 2],
    ahead: Option<Tensor>,
}

impl Links {
    /// Poll only the front of each FIFO. Never surrender a send's buffer
    /// (or start another send on that route) before the carrier is done.
    fn progress(&mut self, cx: &mut std::task::Context<'_>) -> Result<()> {
        for queue in &mut self.sends {
            while let Some(send) = queue.front_mut() {
                if send.as_mut().poll(cx)?.is_pending() {
                    break;
                }
                drop(queue.pop_front());
            }
        }
        Ok(())
    }

    pub fn pending(&self) -> usize {
        self.sends.iter().map(VecDeque::len).sum()
    }

    pub async fn drive<T>(&mut self, work: impl Future<Output = Result<T>>) -> Result<T> {
        let mut work = std::pin::pin!(work);
        poll_fn(|cx| {
            self.progress(cx)?;
            work.as_mut().poll(cx)
        })
        .await
    }

    pub async fn send(
        &mut self,
        exchange: &Rc<dyn Exchange>,
        key: ExchangeKey,
        payload: Tensor,
        backward: bool,
    ) -> Result<()> {
        if key.sender() == key.receiver() {
            ensure!(
                self.turn[usize::from(backward)].replace(payload).is_none(),
                "pipeline turn still occupied"
            );
            return Ok(());
        }
        let side = usize::from(key.receiver().index(MeshAxis::Stage) > key.sender().index(MeshAxis::Stage));
        // The V pairs two operations. A rank can owe both packets before
        // its peer asks for the first. Hold no more than one such pair.
        if self.sends[side].len() == 2 {
            poll_fn(|cx| {
                self.progress(cx)?;
                if self.sends[side].len() == 2 {
                    Poll::Pending
                } else {
                    Poll::Ready(Ok::<_, Error>(()))
                }
            })
            .await?;
        }
        let exchange = exchange.clone();
        self.sends[side].push_back(async move { exchange.send(key, &payload).await }.boxed_local());
        // Start the send before returning to the issuer, in particular before W.
        poll_fn(|cx| Poll::Ready(self.progress(cx))).await
    }

    pub async fn receive(&mut self, plan: &PipelinePlan, action: Action, pass: u64) -> Result<Option<Tensor>> {
        let part = &plan.local[action.leg];
        let backward = action.op != PipelineOp::Forward;
        if action.op == PipelineOp::Weights || (!backward && part.index == 0) || (backward && part.last) {
            return Ok(None);
        }
        let row = part.row(action.batch, plan);
        let label = if backward {
            let Some(label) = row.cotangent(row.outputs()[0]) else {
                return Ok(None);
            };
            label
        } else {
            row.values()[0].label.clone()
        };
        let key = plan.key(pass, action, false);
        if key.sender() == key.receiver() {
            return Ok(Some(
                self.turn[usize::from(backward)]
                    .take()
                    .context("missing local hand-off")?,
            ));
        }
        let receive = async |key, label: ValueLabel| {
            let dims = label
                .local_dims(plan.coord)
                .context("missing local pipeline boundary")?;
            plan.exchange
                .receive(
                    key,
                    Landing {
                        dtype: label.format.value_dtype(),
                        dims: &dims,
                        device: &plan.device,
                    },
                )
                .await
        };
        // During fill, each upstream rank sends one more outward forward
        // before switching to return-leg gradients. At an interior rank
        // this packet precedes the first such gradient on the same route.
        if action.leg == 1 && part.index > plan.ranks && backward && action.batch == 0 {
            let batch = part.index; // 2R - 1 - rank
            let forward = Action {
                leg: 0,
                batch,
                op: PipelineOp::Forward,
            };
            let input = &plan.local[0].row(batch, plan).values()[0].label;
            self.ahead = Some(
                self.drive(receive(plan.key(pass, forward, false), input.clone()))
                    .await?,
            );
        } else if action.leg == 0
            && !backward
            && let Some(value) = self.ahead.take()
        {
            return Ok(Some(value));
        }
        self.drive(receive(key, label)).await.map(Some)
    }

    pub async fn drain(&mut self) -> Result<()> {
        ensure!(
            self.turn.iter().all(Option::is_none) && self.ahead.is_none(),
            "unconsumed pipeline hand-off"
        );
        poll_fn(|cx| {
            self.progress(cx)?;
            if self.pending() == 0 {
                Poll::Ready(Ok(()))
            } else {
                Poll::Pending
            }
        })
        .await
    }
}
