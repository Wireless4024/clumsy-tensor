//! A draft head selects target features at load time. The layer keeps only the
//! destination slot; tensors belong to the individual forward or replay output.
use super::{
    HistoryId,
    LaneStep,
    StateSpec,
};
use crate::{
    DraftOptions,
    Drafter,
    ModelLoadOptions,
    dspark::{
        self,
        inference::{
            Attached,
            Target,
        },
    },
    model::ModelConfig,
};
use anyhow::{
    Context,
    Result,
    ensure,
};
use clumsy_nn::{
    Device,
    LoadMode,
    SourceArchive,
    Tensor,
    VarBuilder,
};
use std::{
    ops::Deref,
    rc::Rc,
};

/// An explicit donor has already resolved `Auto` to the donor's kind. Only a
/// checkpoint without a donor needs the target's embedded-head policy.
#[derive(Clone, Copy)]
pub(crate) enum EmbeddedHeads {
    DsparkThenMtp,
    OneStepMtp,
}

/// Read before the placement takes ownership of the archive. In particular,
/// don't probe unsupported MTP tensors: a probe can retain them for export.
pub(crate) struct HeadMetadata {
    options: DraftOptions,
    draft: Option<dspark::Config>,
    foreign_mtp: Option<Rc<str>>,
}

impl HeadMetadata {
    pub(crate) fn read(
        source: &mut SourceArchive<'_>,
        load: &ModelLoadOptions,
        policy: EmbeddedHeads,
        reads: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let mut options = load.drafting;
        if load.mode != LoadMode::Inference || load.weight_streaming.is_some() {
            options.drafter = Drafter::None;
        }
        let selected = match options.drafter {
            Drafter::Auto => matches!(policy, EmbeddedHeads::DsparkThenMtp),
            Drafter::Dspark => true,
            Drafter::Mtp | Drafter::None => false,
        };
        let draft = Attached::metadata(source, selected)?;
        let mut foreign_mtp = None;
        if draft.is_none() && matches!(options.drafter, Drafter::Auto | Drafter::Mtp) {
            if matches!(policy, EmbeddedHeads::OneStepMtp) {
                options.max_tokens = Some(1);
            }
            foreign_mtp = source
                .tensors()
                .keys()
                .find(|name| name.strip_prefix("mtp.").is_some_and(|key| !reads(key)))
                .cloned();
        }
        Ok(Self {
            options,
            draft,
            foreign_mtp,
        })
    }

    pub(crate) async fn attach<M>(
        self,
        root: &VarBuilder,
        config: &impl ModelConfig,
        width: usize,
        load_mtp: impl AsyncFnOnce(VarBuilder, bool) -> Result<Option<M>>,
    ) -> Result<DraftHead<M>> {
        if let Some(draft) = self.draft {
            let target = Target {
                width,
                layers: config.layer_count(),
                vocab: config.vocab_size(),
                max_positions: config.max_seq_len(),
            };
            let head = Attached::load(root, &draft, target, self.options).await?;
            return Ok(DraftHead::Dspark(Box::new(head)));
        }
        let required = match self.options.drafter {
            Drafter::None => return Ok(DraftHead::None),
            Drafter::Dspark => anyhow::bail!("DSpark drafting needs a DSpark draft model"),
            Drafter::Mtp => true,
            Drafter::Auto => false,
        };
        if let Some(name) = self.foreign_mtp {
            ensure!(!required, "unsupported MTP tensor {name}");
            log::warn!("MTP head is not loaded: unsupported tensor {name}");
            return Ok(DraftHead::None);
        }
        Ok(match load_mtp(root.pp("mtp"), required).await? {
            Some(head) => DraftHead::Mtp(
                Box::new(head),
                self.options.max_tokens.unwrap_or(DraftOptions::MTP_TOKENS),
            ),
            None => DraftHead::None,
        })
    }
}

pub(crate) enum DraftHead<M> {
    None,
    Mtp(Box<M>, usize),
    Dspark(Box<Attached>),
}

#[derive(Clone, Copy)]
pub(crate) enum HeadState<M> {
    None,
    Mtp(M),
    Dspark(HistoryId),
}

impl<M> DraftHead<M> {
    pub(crate) fn active(&self) -> bool {
        !matches!(self, Self::None)
    }

    pub(crate) fn info(&self) -> crate::DraftHeadInfo {
        match self {
            Self::None => crate::DraftHeadInfo::None,
            Self::Mtp(_, n) => crate::DraftHeadInfo::Mtp(*n),
            Self::Dspark(head) => crate::DraftHeadInfo::Dspark(head.limit),
        }
    }

    pub(crate) fn inputs(&self) -> DraftInputs<'_> {
        match self {
            Self::None => DraftInputs::Layers(&[]),
            Self::Mtp(..) => DraftInputs::FinalNorm,
            Self::Dspark(head) => DraftInputs::Layers(&head.taps),
        }
    }

    pub(crate) fn declare<S>(
        &self,
        spec: &mut StateSpec,
        device: &Device,
        mtp: impl FnOnce(&mut StateSpec) -> S,
    ) -> HeadState<S> {
        match self {
            Self::None => HeadState::None,
            Self::Mtp(..) => HeadState::Mtp(mtp(spec)),
            Self::Dspark(head) => HeadState::Dspark(head.declare_history(spec, device)),
        }
    }

    pub(crate) async fn context(&self, captured: &[Tensor]) -> Result<Tensor> {
        match self {
            Self::None => anyhow::bail!("no draft head to consume features"),
            Self::Mtp(..) => Ok(captured[0].clone()),
            Self::Dspark(head) => head.context_from_layers(captured).await,
        }
    }
}

/// A verification forward is provisional. Keep only the accepted rows of
/// every tap, before projecting DSpark context or updating MTP feedback.
pub(crate) struct Pending<T> {
    pub lane: u32,
    pub position: u32,
    pub hidden: Box<[Tensor]>,
    pub target: T,
}

impl<T> Pending<T> {
    pub(crate) fn new(lane: &LaneStep<'_>, hidden: Box<[Tensor]>, target: T) -> Self {
        Self {
            lane: lane.lane,
            position: lane.position,
            hidden,
            target,
        }
    }

    pub(crate) fn take(staged: &mut Option<Self>, rows: usize) -> Result<Self> {
        let mut kept = staged.take().context("no drafted block is staged")?;
        let count = kept.hidden.first().context("missing draft features")?.layout().dim(0);
        ensure!((1..=count).contains(&rows), "kept rows outside the drafted block");
        if rows < count {
            for layer in &mut kept.hidden {
                *layer = layer.narrow(0, 0, rows)?;
            }
        }
        Ok(kept)
    }
}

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
