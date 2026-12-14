//! A draft head selects target features at load time. The layer keeps only the
//! destination slot; tensors belong to the individual forward or replay output.
use anyhow::{
    Context,
    Result,
};
use clumsy_nn::Tensor;
use std::ops::Deref;

#[derive(Clone, Copy)]
pub(crate) enum DraftInputs<'a> {
    Layers(&'a [usize]),
    FinalNorm,
}

impl DraftInputs<'_> {
    pub(crate) fn wrap_layer<L>(self, index: usize, inner: L) -> DraftLayer<L> {
        let slot = match self {
            Self::Layers(layers) => layers.iter().position(|&i| i == index),
            Self::FinalNorm => None,
        };
        DraftLayer { inner, slot }
    }

    pub(crate) fn capture(self) -> Box<[Option<Tensor>]> {
        let slots = match self {
            Self::Layers(layers) => layers.len(),
            Self::FinalNorm => 1,
        };
        vec![None; slots].into_boxed_slice()
    }

    pub(crate) fn final_norm(self) -> bool {
        matches!(self, Self::FinalNorm)
    }

    pub(crate) fn collect(slots: Box<[Option<Tensor>]>) -> Result<Box<[Tensor]>> {
        slots
            .into_iter()
            .collect::<Option<_>>()
            .context("requested draft feature was not produced")
    }
}

pub(crate) struct DraftLayer<L> {
    inner: L,
    slot: Option<usize>,
}

impl<L> DraftLayer<L> {
    pub(crate) fn capture_output(&self, hidden: &Tensor, slots: &mut [Option<Tensor>]) {
        if let Some(slot) = self.slot {
            slots[slot] = Some(hidden.clone());
        }
    }
}

impl<L> Deref for DraftLayer<L> {
    type Target = L;

    fn deref(&self) -> &L {
        &self.inner
    }
}
