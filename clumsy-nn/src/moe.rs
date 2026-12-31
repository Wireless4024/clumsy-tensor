//! Demand-only scheduling from an already computed router result. No router,
//! placement policy, prefetch prediction or device allocator lives in this module.
use crate::{
    DType,
    Device,
    Result,
    Tensor,
    TensorMut,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::DynLayout;
use clumsy_tensor::operation::shape;
use std::collections::BTreeMap;
mod pipelined;
pub use pipelined::PipelineStats;

/// One selected expert and its unmodified mixing coefficient. Repeated choices,
/// zero weights and negative finite weights are legal; there is no normalization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertChoice {
    pub expert: usize,
    pub weight: f32,
}
/// Compact host router result. Offsets delimit each token's ordered choices.
/// This is transient scheduling data, not checkpoint or placement metadata.
#[derive(Clone, Debug)]
pub struct ExpertRouting {
    experts: usize,
    offsets: Box<[usize]>,
    choices: Box<[ExpertChoice]>,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeStats {
    pub token_batches: usize,
    pub expert_calls: usize,
    pub routed_rows: usize,
    pub evaluated_rows: usize,
    pub peak_buffered_rows: usize,
}
pub struct RoutedOutput {
    pub output: Tensor,
    pub stats: MoeStats,
}
impl ExpertRouting {
    /// Offsets must start at zero, be monotone, and end at choices.len(). There
    /// may be zero choices for a token. IDs and finite coefficients are checked
    /// before any Tensor allocation or expert execution.
    pub fn new(experts: usize, offsets: Vec<usize>, choices: Vec<ExpertChoice>) -> Result<Self> {
        ensure!(experts != 0, "routing requires at least one expert");
        ensure!(
            offsets.first() == Some(&0)
                && offsets.last() == Some(&choices.len())
                && offsets.windows(2).all(|w| w[0] <= w[1]),
            "invalid token routing offsets"
        );
        ensure!(
            choices.iter().all(|r| r.expert < experts && r.weight.is_finite()),
            "invalid expert ID or nonfinite routing coefficient"
        );
        Ok(Self {
            experts,
            offsets: offsets.into_boxed_slice(),
            choices: choices.into_boxed_slice(),
        })
    }
    pub fn tokens(&self) -> usize {
        self.offsets.len() - 1
    }
    pub fn expert_count(&self) -> usize {
        self.experts
    }
    pub fn choices(&self, token: usize) -> Result<&[ExpertChoice]> {
        ensure!(token < self.tokens(), "routing token out of bounds");
        Ok(&self.choices[self.offsets[token]..self.offsets[token + 1]])
    }
    /// Execute row-separable, inference-only F32 experts in bounded token batches.
    /// The callback invokes the existing typed/erased module, including its group
    /// preparation hook. One expert is active at a time; the selected expert union
    /// need not fit in the weight cache. Capacity failure is never hidden by retry.
    ///
    /// max_routed_rows bounds routing-output buffering and each packed expert
    /// input. One token's full choice list must fit; it is never truncated. Outputs
    /// are combined on the input owner in the router's original per-token order,
    /// starting from +0, using separate multiply and add operations. Expert order
    /// cannot reassociate that sum. Repeated token/expert pairs compute once but
    /// contribute separately with their original weights and positions.
    ///
    /// The full input/output, callback's internal workspace and native staging
    /// remain separate accounts. The callback may borrow across suspension;
    /// no speculative loads or activation readback for routing are introduced.
    pub async fn execute(
        &self,
        input: &Tensor,
        output_features: usize,
        max_routed_rows: usize,
        mut expert: impl AsyncFnMut(usize, &Tensor) -> Result<Tensor>,
    ) -> Result<RoutedOutput> {
        let (mut output, owner) = self.start(input, output_features, max_routed_rows).await?;
        let mut stats = MoeStats {
            routed_rows: self.choices.len(),
            ..Default::default()
        };
        let mut first = 0;
        while first < self.tokens() {
            let mut batch = self.batch(first, max_routed_rows);
            stats.token_batches += 1;
            while let Some(job) = batch.next(input).await? {
                let value = expert(job.id, &job.input)
                    .await
                    .with_context(|| format!("execute selected expert {}", job.id))?;
                batch.accept(job, value, output_features, &owner, &mut stats).await?;
            }
            first = batch
                .combine(self, &mut output, output_features, &owner, &mut stats)
                .await?;
        }
        self.finish(output, stats, &owner).await
    }
    async fn finish(&self, output: TensorMut, stats: MoeStats, owner: &Device) -> Result<RoutedOutput> {
        let result = RoutedOutput {
            output: output.into_tensor(),
            stats,
        };
        if self.tokens() == 0 {
            return Ok(result);
        }
        owner.retain_until_complete(result).await
    }
    async fn start(
        &self,
        input: &Tensor,
        output_features: usize,
        max_routed_rows: usize,
    ) -> Result<(TensorMut, Device)> {
        ensure!(
            input.layout().rank() == 2 && input.layout().dim(0) == self.tokens(),
            "routing/input token shape mismatch"
        );
        ensure!(
            input.dtype() == DType::F32 && input.quantization().is_none() && !input.requires_grad(),
            "routed execution requires untracked dense F32 input"
        );
        ensure!(
            max_routed_rows != 0 && self.offsets.windows(2).all(|w| w[1] - w[0] <= max_routed_rows),
            "routing batch limit cannot fit one token's choices"
        );
        clumsy_tensor::capture::reject("routed expert execution inside capture")?;
        let input_width = input.layout().dim(1);
        for (rows, width) in [
            (self.tokens(), output_features),
            (self.choices.len().min(max_routed_rows), input_width),
            (self.choices.len().min(max_routed_rows), output_features),
        ] {
            rows.checked_mul(width)
                .and_then(|n| n.checked_mul(size_of::<f32>()))
                .filter(|&n| n <= isize::MAX as usize)
                .context("routed activation extent overflow")?;
        }
        let owner = input.device().to_owned();
        let output = if self.tokens() == 0 {
            TensorMut::from_slice_on::<f32>(&[], &[0, output_features], &owner).await?
        } else {
            ensure!(
                owner.supports_retained_completion(),
                "cannot await routed output on unsupported device {owner}"
            );
            TensorMut::full(0f32, &[self.tokens(), output_features], &owner).await?
        };
        Ok((output, owner))
    }
    fn batch(&self, first: usize, max_routed_rows: usize) -> Batch {
        let base = self.offsets[first];
        let mut end = first;
        while end < self.tokens() && end - first < max_routed_rows && self.offsets[end + 1] - base <= max_routed_rows {
            end += 1;
        }
        // Grouping uses only compact CPU router metadata, never activation values.
        let mut batches: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
        for token in first..end {
            for at in self.offsets[token]..self.offsets[token + 1] {
                batches
                    .entry(self.choices[at].expert)
                    .or_default()
                    .push((token, at - base));
            }
        }
        Batch {
            first,
            end,
            base,
            batches: batches.into_iter(),
            values: vec![None; self.offsets[end] - base],
            buffered: 0,
        }
    }
}

// Both execution modes share packing, validation, alias handling and ordered
// accumulation.
struct Job {
    id: usize,
    input: Tensor,
    destinations: Vec<(usize, usize)>,
}
struct Batch {
    first: usize,
    end: usize,
    base: usize,
    batches: std::collections::btree_map::IntoIter<usize, Vec<(usize, usize)>>,
    values: Vec<Option<Tensor>>,
    buffered: usize,
}
impl Batch {
    async fn next(&mut self, input: &Tensor) -> Result<Option<Job>> {
        let Some((id, assignments)) = self.batches.next() else {
            return Ok(None);
        };
        let mut tokens = Vec::new();
        let mut destinations = Vec::new();
        for (token, at) in assignments {
            if tokens.last() != Some(&token) {
                tokens.push(token);
            }
            destinations.push((at, tokens.len() - 1));
        }
        Ok(Some(Job {
            id,
            input: shape::gather_rows(input, &tokens).await?,
            destinations,
        }))
    }
    async fn accept(
        &mut self,
        job: Job,
        value: Tensor,
        output_features: usize,
        owner: &Device,
        stats: &mut MoeStats,
    ) -> Result<()> {
        let rows = job.input.layout().dim(0);
        ensure!(
            value.dtype() == DType::F32
                && value.quantization().is_none()
                && !value.requires_grad()
                && value.layout().dims().eq([rows, output_features]),
            "expert {} returned an incompatible output",
            job.id
        );
        drop(job.input);
        // Do not retain a weight replica or transfer an unrelated parent backing.
        let value = if value.is_storage_unique()
            && value.start_offset() == 0
            && value.layout().is_contiguous()
            && value.storage().num_bytes() == value.numel() * size_of::<f32>()
        {
            value
        } else {
            value.copy().await?
        };
        let value = value.to_device(owner).await?;
        stats.expert_calls += 1;
        stats.evaluated_rows += rows;
        self.buffered += rows;
        let row_layout = DynLayout::contiguous(&[1, output_features])?;
        for (at, row) in job.destinations {
            self.values[at] = Some(value.view(row_layout.clone(), row * output_features)?);
        }
        Ok(())
    }
    async fn combine(
        self,
        routing: &ExpertRouting,
        output: &mut TensorMut,
        output_features: usize,
        owner: &Device,
        stats: &mut MoeStats,
    ) -> Result<usize> {
        stats.peak_buffered_rows = stats.peak_buffered_rows.max(self.buffered);
        for token in self.first..self.end {
            if routing.offsets[token] == routing.offsets[token + 1] {
                continue;
            }
            let mut sum = TensorMut::full(0f32, &[1, output_features], owner).await?;
            for at in routing.offsets[token]..routing.offsets[token + 1] {
                let weighted = self.values[at - self.base]
                    .as_ref()
                    .context("missing selected expert result")?
                    .apply(clumsy_compute::ops::UMul(routing.choices[at].weight))
                    .await?;
                sum.add_assign(&weighted).await?;
            }
            output.set_rows(&[token], sum.as_tensor()).await?;
        }
        Ok(self.end)
    }
}
