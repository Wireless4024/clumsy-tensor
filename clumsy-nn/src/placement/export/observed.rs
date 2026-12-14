//! Owned export observations. Callbacks never receive a tensor or placement owner.
use crate::{
    QuantizedFormat,
    Result,
};
use serde::Serialize;
use std::sync::{
    Arc,
    Mutex,
    atomic::{
        AtomicBool,
        Ordering,
    },
};

/// A model policy's decision for one logical name. The exporter reconciles aliases.
#[derive(Clone, Debug)]
pub struct ExportDecision {
    pub encoding: Option<QuantizedFormat>,
    pub role: Option<Box<str>>,
    pub layer: Option<usize>,
    pub reason: Box<str>,
}
impl ExportDecision {
    pub fn retain(reason: impl Into<Box<str>>) -> Self {
        Self {
            encoding: None,
            role: None,
            layer: None,
            reason: reason.into(),
        }
    }
    pub fn encode(encoding: QuantizedFormat, reason: impl Into<Box<str>>) -> Self {
        Self {
            encoding: Some(encoding),
            role: None,
            layer: None,
            reason: reason.into(),
        }
    }
}

/// Canonical storage decisions in write order; aliases share their target's bytes.
#[derive(Clone, Debug, Serialize)]
pub struct ExportTensorPlan {
    pub name: Box<str>,
    pub aliases: Box<[Box<str>]>,
    pub shape: Box<[usize]>,
    pub dtype: Box<str>,
    pub source_encoding: Option<QuantizedFormat>,
    pub target_encoding: Option<QuantizedFormat>,
    pub newly_quantized: bool,
    pub role: Option<Box<str>>,
    pub layer: Option<usize>,
    pub reason: Box<str>,
    pub source_bytes: u64,
    pub output_bytes: u64,
}
#[derive(Clone, Debug, Serialize)]
pub struct ExportPlan {
    pub tensors: Box<[ExportTensorPlan]>,
    pub quantized_tensors: usize,
    pub payload_bytes: u64,
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportStage {
    #[default]
    Resolving,
    Loading,
    Planning,
    Writing,
    Publishing,
    Published,
}
#[derive(Clone, Debug, Default, Serialize)]
pub struct ExportStatus {
    pub stage: ExportStage,
    pub plan: Option<Arc<ExportPlan>>,
    pub current_tensor: Option<Box<str>>,
    pub completed_tensors: usize,
    pub completed_bytes: u64,
}

/// Observations are synchronous and contain only detached metadata. Cancellation
/// is cooperative between tensors and immediately before publication. A published
/// artifact remains successful even when cancellation arrives afterward.
pub trait ExportObserver {
    fn observe(&self, status: &ExportStatus);
    fn is_cancelled(&self) -> bool;
}

/// One operation's thread-safe progress and cancellation handle. Clones share
/// metadata only; creating a handle never transfers a model or tensor to a thread.
#[derive(Clone, Debug, Default)]
pub struct ExportControl {
    status: Arc<Mutex<ExportStatus>>,
    cancelled: Arc<AtomicBool>,
}
impl ExportControl {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
    pub fn snapshot(&self) -> ExportStatus {
        self.status.lock().unwrap_or_else(|error| error.into_inner()).clone()
    }
    /// Source/loading owners can report their stage before invoking the exporter.
    pub fn stage(&self, stage: ExportStage) {
        self.status.lock().unwrap_or_else(|error| error.into_inner()).stage = stage;
    }
    pub fn check_cancelled(&self) -> Result<()> {
        check_cancelled(Some(self))
    }
}
impl ExportObserver for ExportControl {
    fn observe(&self, status: &ExportStatus) {
        *self.status.lock().unwrap_or_else(|error| error.into_inner()) = status.clone();
    }
    fn is_cancelled(&self) -> bool {
        self.is_cancelled()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ExportCancelled;
impl std::fmt::Display for ExportCancelled {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("export cancelled before publication")
    }
}
impl std::error::Error for ExportCancelled {}

pub(super) fn check_cancelled(observer: Option<&dyn ExportObserver>) -> Result<()> {
    if observer.is_some_and(ExportObserver::is_cancelled) {
        return Err(ExportCancelled.into());
    }
    Ok(())
}
pub(super) fn observe(observer: Option<&dyn ExportObserver>, status: &ExportStatus) {
    if let Some(observer) = observer {
        observer.observe(status);
    }
}
