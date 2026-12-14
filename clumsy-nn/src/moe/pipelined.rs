//! One selected group ahead, using existing admission and pending-load lifetimes.
use super::{
    ExpertRouting,
    MoeStats,
    RoutedOutput,
    asynchronous,
};
use crate::{
    Module,
    ModuleOutput,
    PreparedGroup,
    Result,
    Tensor,
    WeightLoader,
    placement::AdmissionBlocked,
};
use anyhow::{
    Context,
    ensure,
};
use std::{
    future::{
        Future,
        poll_fn,
    },
    pin::pin,
    task::Poll,
};

/// Scheduling decisions, not proof of physical I/O/compute overlap or speedup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineStats {
    pub ahead_admissions: usize,
    pub capacity_fallbacks: usize,
}

impl ExpertRouting {
    /// Read ahead only the next selected module in each bounded token batch.
    /// The fixed expert table must match this routing's expert count. Typed and
    /// erased modules must return one dense F32 Tensor and declare one group.
    ///
    /// At most current and next groups are protected/pending. Their unique bytes,
    /// other live users and protected weights must fit normal placement admission.
    /// Capacity refusal falls back before payload I/O; other failures propagate.
    /// No expert prediction, new stream, cache, worker or numerical policy exists.
    /// Allocation/eviction and packing occur before current compute submission.
    /// The next read and current completion are then polled on the owning thread.
    /// Same-owner uploads retain stream ordering; this is not copy/compute DMA
    /// overlap. Blocking GPU completion preserves this API and its ordering,
    /// while native waits can prevent overlap with other host work.
    ///
    /// <https://docs.rs/futures-util/latest/futures_util/future/fn.try_join.html>
    pub async fn execute_pipelined<M: Module>(
        &self,
        input: &Tensor,
        output_features: usize,
        max_routed_rows: usize,
        loader: &WeightLoader,
        experts: &[M],
    ) -> Result<(RoutedOutput, PipelineStats)> {
        ensure!(
            experts.len() == self.expert_count(),
            "expert table differs from routing expert count"
        );
        let mut output = self.start(input, output_features, max_routed_rows).await?;
        let owner = input.device().to_owned();
        let mut pipeline = PipelineStats::default();
        let mut stats = MoeStats {
            routed_rows: self.choices.len(),
            ..Default::default()
        };
        let mut first = 0;
        while first < self.tokens() {
            let mut batch = self.batch(first, max_routed_rows);
            stats.token_batches += 1;
            let mut current = batch.next(input).await?;
            let mut ready: Option<PreparedGroup> = None;
            while let Some(job) = current {
                let module = &experts[job.id];
                let group = module
                    .placement_group(std::slice::from_ref(&job.input))?
                    .context("selected expert has no single placement group")?;
                let prepared = match ready.take() {
                    Some(held) => held,
                    None => loader.prepare(&group).await?,
                };
                // Pack and allocate the next request before enqueueing current
                // compute; synchronous native allocation must not drain that work.
                let next = batch.next(input).await?;
                let run = async {
                    let result = group
                        .execute(std::slice::from_ref(&job.input), false, async |inputs| {
                            module.forward(inputs).await
                        })
                        .await;
                    prepared.finish().await?;
                    let result = result.with_context(|| format!("execute selected expert {}", job.id))?;
                    ensure!(
                        result.as_tensors().len() == 1,
                        "selected expert must return exactly one Tensor"
                    );
                    Ok::<_, crate::Error>(result.as_tensors()[0].clone())
                };
                let value = if let Some(next) = &next {
                    let group = experts[next.id]
                        .placement_group(std::slice::from_ref(&next.input))?
                        .context("selected expert has no single placement group")?;
                    let mut loading = pin!(loader.prepare(&group));
                    // One real poll both performs admission/allocation and starts
                    // I/O. A statistics snapshot is not an admission decision.
                    match poll_fn(|cx| Poll::Ready(loading.as_mut().poll(cx))).await {
                        Poll::Ready(Err(error)) if error.downcast_ref::<AdmissionBlocked>().is_some() => {
                            pipeline.capacity_fallbacks += 1;
                            run.await?
                        }
                        Poll::Ready(Err(error)) => return Err(error),
                        Poll::Ready(Ok(held)) => {
                            pipeline.ahead_admissions += 1;
                            ready = Some(held);
                            run.await?
                        }
                        Poll::Pending => {
                            pipeline.ahead_admissions += 1;
                            let (held, value) = futures_util::future::try_join(loading, run).await?;
                            ready = Some(held);
                            value
                        }
                    }
                } else {
                    run.await?
                };
                batch.accept(job, value, output_features, &owner, &mut stats).await?;
                current = next;
            }
            first = batch
                .combine(self, &mut output, output_features, &owner, &mut stats)
                .await?;
        }
        let result = RoutedOutput {
            output: output.into_tensor(),
            stats,
        };
        let result = if self.tokens() == 0 {
            result
        } else {
            asynchronous::finish(result, &owner).await?
        };
        Ok((result, pipeline))
    }
}
