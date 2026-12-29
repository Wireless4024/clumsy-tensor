//! Bounded immutable export: publish a complete file or replace the shard index last.
use super::{
    Placement,
    Runtime,
};
use crate::model::archive::ValueSource;
use crate::{
    DType,
    LoraState,
    ModelSpec,
    QuantizedFormat,
    Result,
    Role,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    path::{
        Path,
        PathBuf,
    },
    rc::Rc,
};

mod observed;
mod plan;
mod write;
pub use observed::{
    ExportCancelled,
    ExportControl,
    ExportDecision,
    ExportObserver,
    ExportPlan,
    ExportStage,
    ExportStatus,
    ExportTensorPlan,
};

#[derive(Clone, Copy, Debug)]
pub struct ExportOptions {
    pub shard_bytes: usize,
    /// HF export and compound block-FP8 source validation require at least four bytes.
    pub buffer_bytes: usize,
}
impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            shard_bytes: 64 << 20,
            buffer_bytes: 1 << 20,
        }
    }
}
/// Inference artifacts never include the floating-point masters or optimizer state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QatExport {
    /// Copy frozen weights alongside the updated projections.
    Full,
    /// Only updated projections, bound to the original GGUF by content.
    TrainableOnly,
}

/// How a native file treats its dense BF16 projection matrices. Existing
/// encodings cannot be requantized. An unselected alias protects the shared
/// weight; conflicting selected encodings and empty selections are errors.
#[derive(Clone, Copy)]
pub enum EncodingPolicy<'a> {
    Copy,
    Selected {
        format: QuantizedFormat,
        select: fn(&str) -> bool,
    },
    /// Decide from logical metadata, independently of stored bytes.
    Custom(&'a dyn Fn(&StateInfo) -> Result<ExportDecision>),
}

type HostMetadata = BTreeMap<String, Rc<str>>;

/// The destination layout and operation travel together. Sharded requests take
/// a directory. Single-file requests take a new path (not .json or .gguf).
/// The copy buffer does not bound headers, metadata, or one tensor's encoder
/// input, output and scratch. Unchanged device replicas are never downloaded.
#[derive(Clone, Copy)]
pub enum ExportRequest<'a> {
    /// Native shards with opaque host metadata.
    Shards {
        options: ExportOptions,
        metadata: &'a HostMetadata,
    },
    /// Native shards with a compatible caller-supplied reconstruction recipe.
    Model {
        options: ExportOptions,
        model: &'a ModelSpec,
    },
    /// One native file. Staged reads support unaligned encoded offsets here.
    /// Progress and cancellation do not change which copies are admissible.
    /// Cancellation is observed between tensors and before atomic publication.
    File {
        buffer_bytes: usize,
        metadata: &'a HostMetadata,
        encoding: EncodingPolicy<'a>,
        observer: Option<&'a dyn ExportObserver>,
    },
    /// Prepare a dense BF16 native artifact without materializing resident weights.
    /// Dense F32 tensors are rounded once using the shared BF16 conversion;
    /// existing BF16 tensors are copied. Other dtypes, encoded values and
    /// gradient declarations are rejected before publication. Aliases retain
    /// their canonical sharing. The destination must not exist.
    ///
    /// Conversion uses one reusable source buffer (at least four bytes),
    /// narrowing each chunk in place. Header metadata is outside that bound.
    /// Source descriptors, resident replicas and loading policy remain unchanged.
    Bf16 {
        buffer_bytes: usize,
        metadata: &'a HostMetadata,
    },
    /// One file of trained projections in deployment formats, optionally with frozen weights.
    #[cfg(feature = "ggml")]
    Qat {
        mode: QatExport,
        metadata: &'a HostMetadata,
    },
    /// Export a LoRA load with materialized factors as immutable state without adapters:
    /// each adapted weight is written as `W + scale * (B @ A)` and every other value is
    /// copied as in [`Self::Shards`].
    /// The update is computed in F32 on the CPU from the current factors and rounded
    /// once to the stored BF16 or F32, so an update far below a BF16 weight's spacing
    /// is lost. A packed base is decoded to F32, merged and packed in its own format
    /// again, which quantizes the sum a second time: an update below that format's
    /// step for the weight is rounded away, in part or entirely, without an error.
    /// `ExportReport::merged` measures that for each weight; the caller judges it.
    /// Packing needs a format this build decodes and encodes from values alone,
    /// without a shared header or external scale policy.
    /// Factors and optimizer state are not written, and the loaded model keeps its
    /// adapters. A target is rejected by name before anything is written if its base
    /// weight is dense in a type other than BF16 or F32, is packed in a format without
    /// such an encoder, or is shared by more than one layer.
    /// Each merged tensor is held whole in host memory, outside `buffer_bytes`.
    Merge {
        options: ExportOptions,
        metadata: &'a HostMetadata,
    },
    /// Export supported external FP8 inventories without requantization. Imported sources keep
    /// their complete physical inventory, including unused dense vision tensors.
    /// Native 128x128 block-FP8 sources require the explicit schema from `with_state`;
    /// their payload and F32 scale ranges are serialized as separate HF tensors
    /// with scale_fmt="float". Imported UE8M0 sources retain their original bytes.
    /// Native MXFP8 sources cannot be exported through this external format path.
    /// Native alias maps are rejected because this HF scheme cannot encode them.
    /// The original model JSON preserves architecture fields outside text config.
    /// This immutable-source operation cannot save canonical training updates.
    /// Only the supplied HF config is written, not native documents such as an
    /// attached drafter config. Its tensors alone do not enable auto-discovery.
    HfFp8 {
        options: ExportOptions,
        config: &'a serde_json::Value,
    },
}

#[derive(Clone, Debug, Serialize)]
pub struct ExportReport {
    /// Published entry point: the shard index, or the file for single-file export.
    pub index: PathBuf,
    pub tensors: usize,
    /// Canonical tensors newly quantized by this export; dense casts do not count.
    pub quantized_tensors: usize,
    /// Weights written with their adapter update folded in, in write order, each with
    /// what the stored rounding kept of its update. Empty unless the export merges.
    pub merged: Vec<MergedWeight>,
    pub shards: usize,
    pub payload_bytes: u64,
    pub buffer_bytes: usize,
    /// The entry point is already published if this is Some; never delete its data.
    pub directory_sync_error: Option<String>,
}
/// One merged weight, measured so the caller can judge the result: a merged export
/// succeeds however much of an update rounding removes.
#[derive(Clone, Debug, Serialize)]
pub struct MergedWeight {
    /// Canonical name of the stored weight.
    pub name: Rc<str>,
    /// Frobenius norm of the update `scale * (B @ A)`.
    pub update_norm: f64,
    /// Frobenius norm of the stored weight minus the F32 sum `W + scale * (B @ A)`,
    /// with a packed `W` decoded to F32. Zero for an F32 base: the sum is the
    /// reference, so what F32 addition itself drops is not counted.
    pub rounding_norm: f64,
}
impl MergedWeight {
    /// `rounding_norm / update_norm`, or `None` for a zero update. Near zero, the
    /// stored weight holds the update. At one or above, it is no closer to the
    /// adapted weight than the unmerged base was.
    pub fn rounding_ratio(&self) -> Option<f64> {
        (self.update_norm > 0.).then_some(self.rounding_norm / self.update_norm)
    }
}

struct ExportValue {
    info: StateInfo,
    source: ValueSource,
    bytes: usize,
    action: Action,
    source_encoding: Option<QuantizedFormat>,
    decision: Option<ExportDecision>,
}

enum Action {
    Copy,
    Bf16,
    Encode(QuantizedFormat),
    #[cfg(feature = "ggml")]
    Qat {
        master: crate::Tensor,
        format: QuantizedFormat,
    },
    Merge(LoraState),
}

struct Prepared {
    values: Box<[ExportValue]>,
    metadata: BTreeMap<String, serde_json::Value>,
    total: u64,
    quantized_tensors: usize,
}

enum Layout<'a> {
    File {
        buffer_bytes: usize,
    },
    Shards {
        options: ExportOptions,
        hf_config: Option<&'a serde_json::Value>,
    },
}
impl Layout<'_> {
    fn buffer_bytes(&self) -> usize {
        match self {
            Self::File { buffer_bytes } => *buffer_bytes,
            Self::Shards { options, .. } => options.buffer_bytes,
        }
    }
}
impl<'a> ExportRequest<'a> {
    fn layout(self, directory: &Path) -> Result<Layout<'a>> {
        let layout = match self {
            Self::Shards { options, .. } | Self::Model { options, .. } | Self::Merge { options, .. } => {
                Layout::Shards {
                    options,
                    hf_config: None,
                }
            }
            Self::HfFp8 { options, config } => {
                ensure!(
                    options.buffer_bytes >= 4,
                    "HF FP8 export validation requires a buffer of at least four bytes"
                );
                Layout::Shards {
                    options,
                    hf_config: Some(config),
                }
            }
            Self::File { buffer_bytes, .. } => Layout::File { buffer_bytes },
            Self::Bf16 { buffer_bytes, .. } => {
                ensure!(
                    buffer_bytes >= 4,
                    "BF16 preparation requires a buffer of at least four bytes"
                );
                Layout::File { buffer_bytes }
            }
            #[cfg(feature = "ggml")]
            Self::Qat { .. } => Layout::File {
                buffer_bytes: ExportOptions::default().buffer_bytes,
            },
        };
        ensure!(
            layout.buffer_bytes() != 0 && !matches!(layout, Layout::Shards {options, ..} if options.shard_bytes == 0),
            "export bounds must be nonzero"
        );
        if matches!(layout, Layout::File { .. }) {
            ensure!(
                !directory
                    .extension()
                    .is_some_and(|extension| extension == "json" || extension == "gguf"),
                "single-file export cannot use an index or GGUF suffix; use .safetensors"
            );
            ensure!(
                !directory.try_exists()?,
                "export destination already exists: {}",
                directory.display()
            );
        }
        Ok(layout)
    }
}

impl Placement {
    /// Export declared logical weights and positive presence dependencies.
    /// Native copies keep aliases, codecs and metadata. GGUF requires the full,
    /// unchanged inventory; tensorwide HF FP8 requires [`ExportRequest::HfFp8`].
    /// Use the authoritative VarStore for ordinary resident training updates.
    /// A new shard index replaces the old one last; earlier generations stay intact.
    // Exclusive runtime ownership spans admission, source reads and publication.
    #[allow(clippy::await_holding_refcell_ref)]
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.export"))]
    pub async fn export(&self, path: impl AsRef<Path>, request: ExportRequest<'_>) -> Result<ExportReport> {
        let path = path.as_ref();
        let observer = match request {
            ExportRequest::File { observer, .. } => observer,
            _ => None,
        };
        let mut progress = ExportStatus {
            stage: ExportStage::Planning,
            ..Default::default()
        };
        observed::observe(observer, &progress);
        observed::check_cancelled(observer)?;
        let layout = request.layout(path)?;
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        let plan = self
            .plan_export(&mut runtime, request, layout.buffer_bytes(), &mut progress)
            .await?;
        plan.write(&mut runtime.source, path, layout, observer, progress).await
    }
}
