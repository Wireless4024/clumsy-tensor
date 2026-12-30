//! Proposed IDs stay on their producer's device through target verification.
//! Only the scheduler needs both the proposals and the target's greedy choices.
use super::*;
use clumsy_nn::{
    DType,
    Embedding,
};
use clumsy_tensor::operation::reduction::{
    Extremum,
    extreme_index_on_owner,
};
use clumsy_tensor::operation::shape;

pub enum Proposals {
    Host(Vec<U24>),
    Device(DeviceProposals),
}

pub struct DeviceProposals {
    ids: Tensor,
    vocab: usize,
}

impl DeviceProposals {
    pub fn count(&self) -> usize {
        self.ids.numel()
    }
    /// Only the validated DSpark target-ID map or argmax over the target vocabulary
    /// may construct this. The bound travels with the IDs until embedding lookup.
    pub(crate) fn from_head(ids: Tensor, vocab: usize) -> Result<Self> {
        ensure!(
            ids.dtype() == DType::U32 && ids.layout().rank() == 1,
            "expected a vector of proposal IDs"
        );
        Ok(Self { ids, vocab })
    }
    async fn host_ids(&self) -> Result<Vec<U24>> {
        let host = self.ids.to_device(&Device::Cpu).await?;
        Ok(host.as_slice::<u32>()?.iter().copied().map(U24::new).collect())
    }
    /// Embed a head's previous choices as inputs to its next prediction.
    pub(crate) async fn feedback(&self, table: &crate::weights::TokenTable, device: &Device) -> Result<Tensor> {
        match table {
            crate::weights::TokenTable::Dense(table) => self.gather(table, None).await,
            crate::weights::TokenTable::Packed(_) => table.lookup(&self.host_ids().await?, device).await,
        }
    }
    pub(crate) fn embed(&self, table: &Embedding, anchor: U24) -> impl Future<Output = Result<Tensor>> {
        self.gather(table, Some(anchor))
    }
    async fn gather(&self, table: &Embedding, anchor: Option<U24>) -> Result<Tensor> {
        let lease = table.weight().acquire().await?;
        let result = async {
            ensure!(
                self.vocab <= lease.layout().dim(0)
                    && anchor.is_none_or(|t| crate::input::token_in_vocab(t, self.vocab)),
                "draft vocabulary exceeds embedding table"
            );
            let device = lease.device().to_owned();
            let ids = self.ids.to_device(&device).await?;
            let ids = match anchor {
                Some(t) => {
                    let first = Tensor::from_slice_on(&[t.get()], &[1], &device).await?;
                    shape::cat(&[&first, &ids], 0).await?
                }
                None => ids,
            };
            // SAFETY: the checked anchor and the head's bounded IDs index this table.
            unsafe { lease.index_select_unchecked(&ids, 0).await }
        }
        .await;
        lease.finish().await?;
        result
    }
}

impl Proposals {
    pub fn count(&self) -> usize {
        match self {
            Self::Host(ids) => ids.len(),
            Self::Device(d) => d.ids.numel(),
        }
    }
    /// Packed embedding tables decode host-selected rows; dense tables can gather
    /// from the head's IDs on device, regardless of how it produced them.
    pub(crate) async fn from_head(ids: Tensor, vocab: usize, table: &crate::weights::TokenTable) -> Result<Self> {
        let ids = DeviceProposals::from_head(ids, vocab)?;
        match table {
            crate::weights::TokenTable::Packed(_) => Ok(Self::Host(ids.host_ids().await?)),
            crate::weights::TokenTable::Dense(_) => Ok(Self::Device(ids)),
        }
    }
    /// The target needs its ordinary host lane only when IDs are already on host.
    pub(crate) fn host_tail(&self) -> &[U24] {
        match self {
            Self::Host(ids) => ids,
            Self::Device(_) => &[],
        }
    }
    pub(crate) async fn choices(self, logits: &Tensor) -> Result<(Vec<U24>, Vec<u32>)> {
        let winners = extreme_index_on_owner(logits, 1, Extremum::Max, true).await?;
        match self {
            Self::Host(ids) => Ok((ids, winners.to_device(&Device::Cpu).await?.as_slice::<u32>()?.to_vec())),
            Self::Device(d) => {
                let n = d.ids.numel();
                let rows = winners.reshape(&[n + 1])?;
                let packed = shape::cat(&[&d.ids.to_device(&rows.device().to_owned()).await?, &rows], 0).await?;
                let host = packed.to_device(&Device::Cpu).await?;
                let values = host.as_slice::<u32>()?;
                let (ids, choices) = values.split_at(n);
                Ok((ids.iter().copied().map(U24::new).collect(), choices.to_vec()))
            }
        }
    }
}
