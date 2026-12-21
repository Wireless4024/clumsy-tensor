//! Bounded immutable export: publish a complete file or replace the shard index last.
use super::Placement;
use crate::model::archive::{
    ValueSource,
    expand_ue8m0_scales,
};
use crate::{
    DType,
    LoraState,
    ModelSpec,
    QuantizedFormat,
    Result,
    Role,
    SourceRange,
    StateInfo,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use safetensors::tensor::{
    Metadata,
    TensorInfo,
};
use serde::Serialize;
use std::{
    collections::BTreeMap,
    fs::{
        self,
        File,
        OpenOptions,
    },
    io::Write,
    path::{
        Path,
        PathBuf,
    },
    rc::Rc,
    sync::Arc,
};

mod observed;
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
struct ExportValue {
    info: StateInfo,
    source: ValueSource,
    bytes: usize,
    quantize: Option<QuantizedFormat>,
    cast_f32: bool,
    merge: Option<Merge>,
    source_encoding: Option<QuantizedFormat>,
    decision: Option<ExportDecision>,
}
#[derive(Clone, Copy)]
enum ExportTransform<'a> {
    #[cfg(feature = "ggml")]
    Qat(QatExport),
    Encode(Option<&'a EncodingPolicy<'a>>, Option<&'a dyn ExportObserver>),
    Bf16,
    Merge,
}
/// Model-owned selection receives logical metadata, independently of stored bytes.
pub type EncodingPolicy<'a> = dyn Fn(&StateInfo) -> Result<ExportDecision> + 'a;
/// Inference artifacts never include the floating-point masters or optimizer state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QatExport {
    /// Copy frozen weights alongside the updated projections.
    Full,
    /// Only updated projections, bound to the original GGUF by content.
    TrainableOnly,
}
fn alignment(info: &StateInfo) -> usize {
    if let Some(encoding) = info.encoding {
        encoding.storage_alignment()
    } else {
        match info.dtype {
            DType::FloatExpansion32 { .. } | DType::BigDecimal { .. } => 4,
            DType::FloatExpansion64 { .. } => 8,
            _ => info.dtype.size_in_bytes(),
        }
    }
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
struct Generation {
    path: PathBuf,
    published: bool,
}
impl Drop for Generation {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}
impl Generation {
    fn create(root: &Path) -> Result<Self> {
        for number in 1..=100_000 {
            let path = root.join(format!("generation-{number}"));
            match fs::create_dir(&path) {
                Ok(()) => {
                    return Ok(Self { path, published: false });
                }
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error).context("create checkpoint generation"),
            }
        }
        anyhow::bail!("checkpoint generation name limit reached")
    }
}
impl Placement {
    #[cfg(feature = "ggml")]
    pub async fn export_weight_qat(
        &self,
        path: &Path,
        mode: QatExport,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<ExportReport> {
        self.export_impl(
            path,
            ExportOptions::default(),
            None,
            None,
            metadata,
            true,
            Some(ExportTransform::Qat(mode)),
        )
        .await
    }
    /// Export declared logical weights and positive presence dependencies without
    /// acquiring them or downloading unchanged device replicas. A compatible
    /// optional recipe is caller supplied; no placement/group profile is written.
    /// The caller owns the output directory. Earlier generations are kept intact.
    /// Imported tensorwide HF FP8 requires HF export because native state cannot
    /// preserve its per-row activation-scaling policy.
    /// GGUF conventions require the complete, unchanged inventory. Its typed
    /// header and logical bindings travel with the native state.
    #[allow(clippy::await_holding_refcell_ref)] // Exclusive runtime ownership spans eligibility checks, source reads and generation publication.
    pub async fn export(
        &self,
        directory: impl AsRef<Path>,
        options: ExportOptions,
        model: Option<&ModelSpec>,
    ) -> Result<ExportReport> {
        self.export_impl(directory.as_ref(), options, model, None, &BTreeMap::new(), false, None)
            .await
    }
    /// Export native immutable state with caller-supplied host metadata.
    /// Metadata is opaque here; aliases, codecs and bounded publication use the
    /// same path as `export`. Training updates must be saved from their VarStore.
    /// Imported tensorwide HF FP8 has the same native-export restriction as `export`.
    pub async fn export_with_metadata(
        &self,
        directory: impl AsRef<Path>,
        options: ExportOptions,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<ExportReport> {
        self.export_impl(directory.as_ref(), options, None, None, metadata, false, None)
            .await
    }
    /// Export one self-contained native file with opaque host metadata. The path
    /// must not exist; .json and .gguf are reserved for other archive readers.
    /// Source checks, aliases/codecs and bounded copying are shared
    /// with sharded export; no additional full-weight snapshot is made.
    /// Encoded payload offsets may be unaligned; staged loading supports these files.
    /// Header/host metadata is separate from the weight-copy buffer and must fit the
    /// Safetensors metadata bound.
    pub async fn export_file_with_metadata(
        &self,
        path: impl AsRef<Path>,
        buffer_bytes: usize,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<ExportReport> {
        self.export_impl(
            path.as_ref(),
            ExportOptions {
                shard_bytes: usize::MAX,
                buffer_bytes,
            },
            None,
            None,
            metadata,
            true,
            None,
        )
        .await
    }
    /// Prepare a dense BF16 native artifact without materializing resident weights.
    /// Dense F32 tensors are rounded once using the shared BF16 conversion;
    /// existing BF16 tensors are copied. Other dtypes, encoded values and
    /// gradient declarations are rejected before publication. Aliases retain
    /// their canonical sharing. The destination must not exist.
    ///
    /// Conversion uses one reusable source buffer (at least four bytes),
    /// narrowing each chunk in place. Header metadata is outside that bound.
    /// Source descriptors, resident replicas and loading policy remain unchanged.
    pub async fn export_file_as_bf16(
        &self,
        path: impl AsRef<Path>,
        buffer_bytes: usize,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<ExportReport> {
        ensure!(
            buffer_bytes >= 4,
            "BF16 preparation requires a buffer of at least four bytes"
        );
        self.export_impl(
            path.as_ref(),
            ExportOptions {
                shard_bytes: usize::MAX,
                buffer_bytes,
            },
            None,
            None,
            metadata,
            true,
            Some(ExportTransform::Bf16),
        )
        .await
    }
    /// Encode selected dense BF16 matrices while publishing one native file.
    /// A canonical weight is selected only if its name and every alias pass
    /// `select`; protected aliases therefore keep shared storage unchanged.
    /// Existing encodings, incompatible row geometry or gradient declarations,
    /// and an empty selection fail before publication.
    /// CPU quantization uses one tensor's input/output and encoder scratch in
    /// addition to the copy buffer; it does not snapshot all model weights.
    pub async fn export_file_with_quantization(
        &self,
        path: impl AsRef<Path>,
        buffer_bytes: usize,
        metadata: &BTreeMap<String, Rc<str>>,
        quantization: QuantizedFormat,
        select: fn(&str) -> bool,
    ) -> Result<ExportReport> {
        clumsy_tensor::Direct::validate(quantization)?;
        let policy = |info: &StateInfo| {
            Ok(if select(&info.name) {
                ExportDecision::encode(quantization, "selected projection")
            } else {
                ExportDecision::retain("outside the selected projections")
            })
        };
        self.export_file_with_policy(path, buffer_bytes, metadata, Some(&policy), None)
            .await
    }
    /// Export one native file using a per-name encoding policy and detached
    /// progress observations. Unselected aliases protect their canonical weight;
    /// conflicting selected alias encodings are rejected. `None` copies unchanged
    /// state. A nonempty policy must select at least one eligible dense BF16 matrix.
    ///
    /// Cancellation is observed between tensors and immediately before the atomic
    /// publication. The copy buffer does not bound one tensor's encoder storage.
    pub async fn export_file_with_policy(
        &self,
        path: impl AsRef<Path>,
        buffer_bytes: usize,
        metadata: &BTreeMap<String, Rc<str>>,
        policy: Option<&EncodingPolicy<'_>>,
        observer: Option<&dyn ExportObserver>,
    ) -> Result<ExportReport> {
        self.export_impl(
            path.as_ref(),
            ExportOptions {
                shard_bytes: usize::MAX,
                buffer_bytes,
            },
            None,
            None,
            metadata,
            true,
            Some(ExportTransform::Encode(policy, observer)),
        )
        .await
    }
    /// Export a LoRA load with materialized factors as immutable state without adapters:
    /// each adapted weight is written as `W + scale * (B @ A)` and every other value is
    /// copied as in `export_with_metadata`.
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
    pub async fn export_merged_with_metadata(
        &self,
        directory: impl AsRef<Path>,
        options: ExportOptions,
        metadata: &BTreeMap<String, Rc<str>>,
    ) -> Result<ExportReport> {
        self.export_impl(
            directory.as_ref(),
            options,
            None,
            None,
            metadata,
            false,
            Some(ExportTransform::Merge),
        )
        .await
    }
    /// Export supported external FP8 inventories without requantization. Imported sources keep
    /// their complete physical inventory, including unused dense vision tensors.
    /// Native 128x128 block-FP8 sources require the explicit schema from `with_state`;
    /// their payload and F32 scale ranges are serialized as separate HF tensors
    /// with scale_fmt="float". Imported UE8M0 sources retain their original bytes.
    /// Native MXFP8 sources cannot be exported through this external format path.
    /// Native alias maps are rejected because this HF scheme cannot encode them.
    /// The original model JSON preserves architecture fields outside text config.
    /// This immutable-source operation cannot save canonical training updates.
    pub async fn export_hf_fp8(
        &self,
        directory: impl AsRef<Path>,
        options: ExportOptions,
        original_config: &serde_json::Value,
    ) -> Result<ExportReport> {
        self.export_impl(
            directory.as_ref(),
            options,
            None,
            Some(original_config),
            &BTreeMap::new(),
            false,
            None,
        )
        .await
    }
    #[allow(clippy::await_holding_refcell_ref)]
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "placement.export"))]
    async fn export_impl(
        &self,
        directory: &Path,
        options: ExportOptions,
        model: Option<&ModelSpec>,
        hf_config: Option<&serde_json::Value>,
        host_metadata: &BTreeMap<String, Rc<str>>,
        single_file: bool,
        transform: Option<ExportTransform<'_>>,
    ) -> Result<ExportReport> {
        let observer = match transform {
            Some(ExportTransform::Encode(_, observer)) => observer,
            _ => None,
        };
        let mut progress = ExportStatus {
            stage: ExportStage::Planning,
            ..Default::default()
        };
        observed::observe(observer, &progress);
        observed::check_cancelled(observer)?;
        ensure!(
            options.shard_bytes != 0 && options.buffer_bytes != 0,
            "export bounds must be nonzero"
        );
        ensure!(
            hf_config.is_none() || options.buffer_bytes >= 4,
            "HF FP8 export validation requires a buffer of at least four bytes"
        );
        if single_file {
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
        let mut runtime = self
            .inner
            .runtime
            .try_borrow_mut()
            .context("placement store is borrowed")?;
        runtime.ready()?;
        #[cfg(feature = "ggml")]
        let qat = match transform {
            Some(ExportTransform::Qat(mode)) => Some(mode),
            _ => None,
        };
        #[cfg(not(feature = "ggml"))]
        let qat: Option<QatExport> = None;
        if qat.is_some() {
            ensure!(
                qat != Some(QatExport::TrainableOnly) || runtime.source.is_original_gguf(),
                "trainable-only QAT export requires an original GGUF; use Full for a dense base"
            );
            ensure!(
                runtime.pending_qat_scopes.is_some() && runtime.training.is_some(),
                "QAT export requires materialized projection masters"
            );
        }
        let copy_gguf = runtime.source.is_gguf() && qat.is_none();
        ensure!(
            !copy_gguf || (transform.is_none() && hf_config.is_none()),
            "GGUF export requires unchanged weights in a native container"
        );
        let tensorwide = hf_config.is_none()
            && runtime
                .source
                .hf_fp8_config()
                .is_some_and(crate::HfFp8Config::is_tensorwide);
        ensure!(
            !tensorwide || !matches!(transform, Some(ExportTransform::Merge)),
            "merged export cannot preserve the HF tensorwide FP8 activation policy, and the HF exporter copies \
             weights without adapters"
        );
        ensure!(
            !tensorwide,
            "native export cannot preserve the HF tensorwide FP8 activation policy; use export_hf_fp8"
        );
        ensure!(
            runtime.training.is_none() || qat.is_some(),
            "immutable source export cannot save resident training updates; export the authoritative VarStore instead"
        );
        ensure!(
            runtime.groups.iter().all(|g| g.active == 0),
            "finish active groups before exporting"
        );
        runtime.source.check_generation().await?;
        let mut values = if let Some(json) = hf_config {
            ensure!(
                runtime.source.hf_fp8_config().is_some() || runtime.aliases.is_empty(),
                "native HF FP8 export cannot represent alias mappings; use canonical HF names or native export"
            );
            let config =
                crate::HfFp8Config::from_model_json(json)?.context("HF FP8 export requires quantization_config")?;
            let schema = runtime.schema.clone();
            hf_values(&mut runtime.source, schema.as_ref(), &config, options.buffer_bytes).await?
        } else {
            runtime
                .entries
                .iter()
                .map(|e| (e.info.name.clone(), (e.info.clone(), e.source.clone())))
                .collect::<BTreeMap<_, _>>()
        };
        for name in runtime.presence.iter().filter(|_| hf_config.is_none()) {
            if values.contains_key(name) {
                continue;
            }
            let value = if let Some((info, range)) = runtime.regions.get(name) {
                (info.clone(), ValueSource::Contiguous(range.clone()))
            } else {
                let info = if let Some(schema) = &runtime.schema {
                    schema
                        .get(name)
                        .context("presence dependency missing from logical schema")?
                        .clone()
                } else {
                    let physical = runtime.source.tensor(name)?;
                    let dtype = DType::ALL
                        .into_iter()
                        .find(|d| crate::checkpoint::file_dtype(*d).ok() == Some(physical.dtype))
                        .context("unsupported presence dependency dtype")?;
                    StateInfo {
                        name: name.clone(),
                        role: Role::Parameter,
                        dtype,
                        shape: physical.shape.clone(),
                        encoding: None,
                        policy: None,
                        gradient_dtype: None,
                        held: None,
                    }
                };
                (info, ValueSource::Contiguous(runtime.source.range(name)?))
            };
            values.insert(name.clone(), value);
        }
        ensure!(!values.is_empty(), "no logical weights to export");
        if copy_gguf {
            let inventory = runtime.source.inspect_state()?;
            ensure!(
                inventory.state.len() == values.len()
                    && inventory.state.iter().all(|original| {
                        values.get(&original.name).is_some_and(|(info, _)| {
                            info.dtype == original.dtype
                                && info.shape == original.shape
                                && info.encoding == original.encoding
                        })
                    }),
                "GGUF export requires the complete original logical schema"
            );
        }
        for (info, value) in values.values() {
            match value {
                ValueSource::Contiguous(_) => {}
                ValueSource::TensorFp8 { .. } => {
                    anyhow::bail!("native export cannot preserve the HF tensorwide FP8 activation policy");
                }
                ValueSource::BlockFp8 {
                    scales, scale_dtype, ..
                } => {
                    let Some(clumsy_compute::encoding::QuantizedFormat::BlockScaledF8E4M3FN(layout)) = info.encoding
                    else {
                        anyhow::bail!("compound FP8 export lacks its native format");
                    };
                    validate_fp8_scales(
                        &mut runtime.source,
                        scales,
                        *scale_dtype,
                        layout.scale_count()?,
                        options.buffer_bytes,
                    )
                    .await?;
                }
            }
        }
        let mut metadata_out = host_metadata.clone();
        // The GGUF layout record changes how a model binds names and interprets weights.
        // A dense-source export uses ordinary native tensor names and packed storage.
        if let Some(layout) = runtime.qat.as_ref().filter(|_| runtime.dense_qat_format.is_none()) {
            let mut layout = layout.clone();
            if qat == Some(QatExport::TrainableOnly) {
                values.retain(|name, _| layout.selected.contains(name));
                layout.base_sha256 = Some(runtime.source.gguf_digest().await?);
            }
            metadata_out.insert(
                crate::model::archive::qat::KEY.into(),
                serde_json::to_string(&layout)?.into(),
            );
        }
        let mut aliases = runtime
            .aliases
            .iter()
            .filter(|(_, target)| values.contains_key(*target))
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect::<BTreeMap<_, _>>();
        if qat == Some(QatExport::Full) {
            for (alias, physical) in runtime.source.weight_bindings().iter() {
                if values.contains_key(physical) {
                    aliases.insert(alias.clone(), physical.clone());
                }
            }
        }
        let mut values = values
            .into_values()
            .map(|(info, source)| ExportValue {
                bytes: source.len(),
                source_encoding: info.encoding,
                info,
                source,
                quantize: None,
                cast_f32: false,
                merge: None,
                decision: None,
            })
            .collect::<Vec<_>>();
        if let (Some(QatExport::Full), Some(format), Some(layout)) = (qat, runtime.dense_qat_format, &runtime.qat) {
            for value in values.iter_mut().filter(|v| layout.selected.contains(&v.info.name)) {
                value.bytes = format.bytes_for_shape(&value.info.shape)?;
                value.info.encoding = Some(format);
                value.info.gradient_dtype = None;
            }
        }
        if matches!(transform, Some(ExportTransform::Merge)) {
            let setup = self.inner.lora.try_borrow().context("adapter state is busy")?;
            let targets = setup
                .as_ref()
                .context("merged export requires a LoRA load")?
                .merge_targets()?;
            for (entry, (scope, state)) in targets {
                let stored = &runtime.entries[entry];
                ensure!(
                    stored.uses == 1,
                    "cannot merge LoRA target {scope}: {} layers share weight {}",
                    stored.uses,
                    stored.info.name
                );
                let value = values
                    .iter_mut()
                    .find(|value| value.info.name == stored.info.name)
                    .with_context(|| format!("LoRA target {scope} has no exported weight"))?;
                let info = &value.info;
                ensure!(
                    info.role == Role::Parameter && matches!(value.source, ValueSource::Contiguous(_)),
                    "cannot merge LoRA target {scope} into {}: the base weight must be a parameter stored as one tensor",
                    info.name
                );
                let repack = match info.encoding {
                    None => {
                        ensure!(
                            matches!(info.dtype, DType::BF16 | DType::F32),
                            "cannot merge LoRA target {scope} into {}: a dense base weight must be BF16 or F32",
                            info.name
                        );
                        None
                    }
                    Some(format) => {
                        ensure!(
                            format.supports_decode(DType::F32),
                            "{} has no F32 decoder",
                            format.name()
                        );
                        clumsy_tensor::Direct::validate(format).map_err(|reason| {
                            anyhow::anyhow!("cannot merge LoRA target {scope} into {}: {reason}", info.name)
                        })?;
                        Some(format)
                    }
                };
                value.merge = Some(Merge { state, repack });
            }
            ensure!(
                values.iter().any(|value| value.merge.is_some()),
                "no installed LoRA factors to merge"
            );
        }
        let mut quantized_tensors = 0;
        if let Some(ExportTransform::Encode(Some(policy), _)) = transform {
            for value in &mut values {
                let info = &mut value.info;
                let mut decision = policy(info)?;
                if decision.encoding.is_some() {
                    let selected_aliases = aliases
                        .iter()
                        .filter(|(_, target)| *target == &info.name)
                        .map(|(alias, _)| {
                            let mut logical = info.clone();
                            logical.name = alias.clone();
                            Ok((alias, policy(&logical)?))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    if let Some((alias, _)) = selected_aliases
                        .iter()
                        .find(|(_, selected)| selected.encoding.is_none())
                    {
                        decision.encoding = None;
                        decision.reason = format!("retained because alias {alias} is protected or unselected").into();
                    } else {
                        for (alias, selected) in selected_aliases {
                            ensure!(
                                selected.encoding == decision.encoding,
                                "conflicting export encodings for canonical weight {} and alias {alias}",
                                info.name
                            );
                        }
                    }
                }
                let encoding = decision.encoding;
                value.decision = Some(decision);
                let Some(format) = encoding else { continue };
                clumsy_tensor::Direct::validate(format)
                    .with_context(|| format!("unsupported export encoding for weight {}", info.name))?;
                ensure!(
                    info.encoding.is_none(),
                    "cannot requantize already encoded weight {}",
                    info.name
                );
                ensure!(
                    info.role == Role::Parameter && info.dtype == DType::BF16 && info.shape.len() == 2,
                    "quantized export requires a dense BF16 projection matrix: {}",
                    info.name
                );
                value.bytes = format
                    .bytes_for_shape(&info.shape)
                    .with_context(|| format!("weight {} has incompatible {} row geometry", info.name, format.name()))?;
                info.encoding = Some(format);
                info.validate_gradient()?;
                value.quantize = Some(format);
                quantized_tensors += 1;
            }
            ensure!(quantized_tensors != 0, "no eligible projection weights to quantize");
        }
        if matches!(transform, Some(ExportTransform::Bf16)) {
            for value in &mut values {
                let info = &mut value.info;
                ensure!(
                    info.encoding.is_none()
                        && matches!(info.dtype, DType::F32 | DType::BF16)
                        && info.gradient_dtype.is_none()
                        && matches!(value.source, ValueSource::Contiguous(_)),
                    "BF16 preparation requires dense F32/BF16 immutable state without gradients: {}",
                    info.name
                );
                if info.dtype == DType::F32 {
                    let elements = info
                        .shape
                        .iter()
                        .try_fold(1usize, |n, &d| n.checked_mul(d))
                        .context("BF16 preparation tensor extent overflow")?;
                    ensure!(
                        elements.checked_mul(4) == Some(value.bytes),
                        "F32 source extent does not match shape"
                    );
                    value.cast_f32 = true;
                    value.bytes /= 2;
                    info.dtype = DType::BF16;
                }
            }
        }
        let state = values.iter().map(|value| value.info.clone()).collect::<Vec<_>>();
        ensure!(
            state.iter().all(|s| s.role != Role::Buffer),
            "streamed export supports immutable values only"
        );
        let mut metadata = BTreeMap::new();
        if hf_config.is_none() {
            if qat.is_none()
                && let Some(encoded) = runtime.source.metadata().encode(&metadata_out)?
            {
                metadata.insert(
                    crate::ArchiveMetadata::KEY.to_owned(),
                    serde_json::Value::String(encoded),
                );
            }
            metadata.insert(
                crate::STATE_METADATA_KEY.to_owned(),
                serde_json::Value::String(crate::checkpoint::immutable_schema(&state, &aliases, &metadata_out)?),
            );
        }
        if let Some(model) = model {
            metadata.insert(
                crate::MODEL_METADATA_KEY.to_owned(),
                serde_json::Value::String(crate::model::immutable_schema(model, &state, &aliases)?),
            );
        }
        // Native alignment first minimizes shard breaks without serialized gaps.
        values.sort_by_key(|value| (std::cmp::Reverse(alignment(&value.info)), value.info.name.clone()));
        let total = values
            .iter()
            .try_fold(0u64, |n, value| n.checked_add(value.bytes as u64))
            .context("export extent overflow")?;
        if observer.is_some() {
            let tensors = values
                .iter()
                .map(|value| {
                    let decision = value
                        .decision
                        .clone()
                        .unwrap_or_else(|| ExportDecision::retain("copied unchanged"));
                    ExportTensorPlan {
                        name: value.info.name.as_ref().into(),
                        aliases: aliases
                            .iter()
                            .filter(|(_, target)| *target == &value.info.name)
                            .map(|(alias, _)| alias.as_ref().into())
                            .collect(),
                        shape: value.info.shape.clone().into_boxed_slice(),
                        dtype: format!("{:?}", value.info.dtype).into(),
                        source_encoding: value.source_encoding,
                        target_encoding: value.info.encoding,
                        newly_quantized: value.quantize.is_some(),
                        role: decision.role,
                        layer: decision.layer,
                        reason: decision.reason,
                        source_bytes: value.source.len() as u64,
                        output_bytes: value.bytes as u64,
                    }
                })
                .collect();
            progress.plan = Some(Arc::new(ExportPlan {
                tensors,
                quantized_tensors,
                payload_bytes: total,
            }));
            observed::observe(observer, &progress);
            observed::check_cancelled(observer)?;
        }
        metadata.insert("total_size".into(), serde_json::json!(total));
        let root = if single_file {
            directory
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or(Path::new("."))
        } else {
            directory
        };
        fs::create_dir_all(root)?;
        if let Some(config) = hf_config {
            // HF selects this file before a shard index, even if both exist.
            ensure!(
                !root.join("model.safetensors").exists(),
                "HF export destination contains a monolithic model.safetensors; choose an empty or sharded destination"
            );
            let path = root.join("config.json");
            if path.exists() {
                let existing: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
                ensure!(
                    existing == *config,
                    "HF export destination has a different model configuration"
                );
            } else {
                ensure!(
                    !root.join("model.safetensors.index.json").exists() && !root.join("model.safetensors").exists(),
                    "HF export cannot replace weights without a matching destination configuration"
                );
            }
        }
        let mut generation = Generation::create(root)?;
        let folder = generation
            .path
            .file_name()
            .context("missing generation directory name")?
            .to_string_lossy()
            .into_owned();
        let buffer_len = options.buffer_bytes.min(
            values
                .iter()
                .filter(|value| value.quantize.is_none() && value.merge.is_none())
                .map(|value| value.source.len())
                .max()
                .unwrap_or(0),
        );
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(buffer_len)?;
        buffer.resize(buffer_len, 0);
        let mut index = BTreeMap::new();
        let mut merged = Vec::new();
        let mut shards = 0usize;
        let mut start = 0;
        while start < values.len() {
            let mut end = start;
            let mut size = 0usize;
            while end < values.len() {
                let next = values[end].bytes;
                let sum = size.checked_add(next).context("shard extent overflow")?;
                // Shards preserve storage alignment without changing tensor bytes.
                // A single file instead permits staged reads of unaligned values.
                if !single_file
                    && end > start
                    && (sum > options.shard_bytes || !size.is_multiple_of(alignment(&values[end].info)))
                {
                    break;
                }
                size = sum;
                end += 1;
            }
            shards += 1;
            let file_name = format!("part-{shards}.safetensors");
            let path = generation.path.join(&file_name);
            let mut file = OpenOptions::new().write(true).create_new(true).open(&path)?;
            let mut offset = 0usize;
            let mut header = Vec::new();
            for value in &values[start..end] {
                let info = &value.info;
                let (dtype, shape) = if info.encoding.is_some() {
                    (safetensors::Dtype::U8, vec![value.bytes])
                } else {
                    crate::checkpoint::file_layout(info.dtype, &info.shape)?
                };
                let next = offset
                    .checked_add(value.bytes)
                    .context("tensor export offset overflow")?;
                header.push((
                    info.name.to_string(),
                    TensorInfo {
                        dtype,
                        shape,
                        data_offsets: (offset, next),
                    },
                ));
                offset = next;
                if !single_file {
                    index.insert(info.name.clone(), format!("{folder}/{file_name}"));
                }
            }
            let file_metadata = single_file.then(|| {
                metadata
                    .iter()
                    .map(|(key, value)| {
                        (
                            key.clone(),
                            value.as_str().map(str::to_owned).unwrap_or_else(|| value.to_string()),
                        )
                    })
                    .collect()
            });
            let mut header = serde_json::to_vec(&Metadata::new(file_metadata, header)?)?;
            // Include the eight-byte length prefix when aligning the payload base.
            let header_alignment = alignment(&values[start].info).max(8);
            let padded = header
                .len()
                .checked_add(8)
                .and_then(|n| n.checked_next_multiple_of(header_alignment))
                .context("header size overflow")?
                - 8;
            ensure!(
                padded as u64 <= crate::model::archive::MAX_HEADER,
                "export header exceeds safetensors metadata bound"
            );
            header.resize(padded, b' ');
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            for value in &values[start..end] {
                if observer.is_some() {
                    progress.stage = ExportStage::Writing;
                    progress.current_tensor = Some(value.info.name.as_ref().into());
                    observed::observe(observer, &progress);
                    observed::check_cancelled(observer)?;
                }
                #[cfg(feature = "ggml")]
                if qat.is_some()
                    && runtime
                        .qat
                        .as_ref()
                        .is_some_and(|q| q.selected.contains(&value.info.name))
                {
                    let master = runtime
                        .training
                        .as_ref()
                        .context("missing QAT masters")?
                        .get(&value.info.name)?;
                    let encoded = clumsy_tensor::quantized::encoded_bytes(
                        &clumsy_tensor::quantized::quantize_weight_training(
                            &master.detach(),
                            value.info.encoding.context("missing source encoding")?,
                        )
                        .await?,
                    )
                    .await?;
                    ensure!(
                        encoded.len() == value.bytes,
                        "encoded QAT extent mismatch for {}",
                        value.info.name
                    );
                    file.write_all(&encoded)?;
                    quantized_tensors += 1;
                    continue;
                }
                if let Some(merge) = &value.merge {
                    merged.push(merge_value(&mut runtime.source, value, merge, &mut file).await?);
                } else if let Some(quantization) = value.quantize {
                    quantize_value(&mut runtime.source, value, quantization, &mut file).await?;
                } else if value.cast_f32 {
                    cast_f32_to_bf16(&mut runtime.source, &value.source, &mut file, &mut buffer).await?;
                } else {
                    copy_value(&mut runtime.source, &value.source, &mut file, &mut buffer).await?;
                }
                if observer.is_some() {
                    progress.completed_tensors += 1;
                    progress.completed_bytes += value.bytes as u64;
                    progress.current_tensor = None;
                    observed::observe(observer, &progress);
                    observed::check_cancelled(observer)?;
                }
            }
            file.sync_all()?;
            start = end;
        }
        runtime.source.check_generation().await?;
        progress.stage = ExportStage::Publishing;
        observed::observe(observer, &progress);
        observed::check_cancelled(observer)?;
        if let Some(config) = hf_config
            && !root.join("config.json").exists()
        {
            let pending_config = generation.path.join("config.pending.json");
            let mut file = OpenOptions::new().write(true).create_new(true).open(&pending_config)?;
            serde_json::to_writer_pretty(&mut file, config)?;
            file.write_all(b"\n")?;
            file.sync_all()?;
            drop(file);
            fs::rename(pending_config, root.join("config.json"))?;
        }
        let index = if single_file {
            // Linking a complete sibling file publishes without replacing any
            // existing destination. The temporary generation is then removed.
            fs::hard_link(generation.path.join("part-1.safetensors"), directory)
                .context("publish single-file checkpoint without overwriting")?;
            directory.to_owned()
        } else {
            let pending = generation.path.join("index.pending.json");
            let mut file = OpenOptions::new().write(true).create_new(true).open(&pending)?;
            serde_json::to_writer(&mut file, &serde_json::json!({"metadata":metadata,"weight_map":index}))?;
            file.write_all(b"\n")?;
            ensure!(
                file.metadata()?.len() <= crate::model::archive::MAX_HEADER,
                "export index exceeds safetensors metadata bound"
            );
            file.sync_all()?;
            drop(file);
            #[cfg(unix)]
            {
                File::open(&generation.path)?.sync_all()?;
                File::open(root)?.sync_all()?;
            }
            let index = root.join("model.safetensors.index.json");
            fs::rename(&pending, &index)?;
            generation.published = true;
            index
        };
        // Publication is the cancellation boundary. A later request cannot turn
        // a complete artifact into a failed or cancelled export.
        progress.stage = ExportStage::Published;
        observed::observe(observer, &progress);
        drop(generation);
        #[cfg(unix)]
        let directory_sync_error = File::open(root)
            .and_then(|file| file.sync_all())
            .err()
            .map(|e| e.to_string());
        #[cfg(not(unix))]
        let directory_sync_error = Some("directory durability was not qualified on this platform".into());
        Ok(ExportReport {
            index,
            tensors: values.len(),
            quantized_tensors,
            merged,
            shards,
            payload_bytes: total,
            buffer_bytes: buffer.len(),
            directory_sync_error,
        })
    }
}
async fn cast_f32_to_bf16(
    source: &mut crate::SourceArchive<'_>,
    value: &ValueSource,
    file: &mut File,
    buffer: &mut Vec<u8>,
) -> Result<()> {
    let ValueSource::Contiguous(range) = value else {
        anyhow::bail!("BF16 preparation requires contiguous dense source bytes");
    };
    let capacity = buffer.len() / 4 * 4;
    ensure!(
        range.is_empty() || capacity > 0,
        "BF16 preparation buffer cannot hold an F32 scalar"
    );
    let mut at = 0;
    while at < range.len() {
        let count = capacity.min(range.len() - at);
        source
            .read_owned_range(&range.subrange(at..at + count)?, buffer)
            .await?;
        for index in 0..count / 4 {
            let bytes = buffer[index * 4..index * 4 + 4].try_into().unwrap();
            let value = crate::BF16::from_f32(f32::from_le_bytes(bytes));
            buffer[index * 2..index * 2 + 2].copy_from_slice(&value.to_bits().to_le_bytes());
        }
        file.write_all(&buffer[..count / 2])?;
        at += count;
    }
    Ok(())
}
async fn copy_range(
    source: &mut crate::SourceArchive<'_>,
    range: &SourceRange,
    file: &mut File,
    buffer: &mut Vec<u8>,
) -> Result<()> {
    let mut at = 0;
    while at < range.len() {
        let size = buffer.len().min(range.len() - at);
        let part = range.subrange(at..at + size)?;
        source.read_owned_range(&part, buffer).await?;
        file.write_all(&buffer[..size])?;
        at += size;
    }
    Ok(())
}

async fn quantize_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ExportValue,
    quantization: QuantizedFormat,
    file: &mut File,
) -> Result<()> {
    let ValueSource::Contiguous(range) = &value.source else {
        anyhow::bail!("quantized export requires dense source bytes: {}", value.info.name);
    };
    let mut bytes = vec![0; range.len()];
    source.read_owned_range(range, &mut bytes).await?;
    let dense = from_le_bytes(&bytes, value.info.dtype, &value.info.shape, &crate::Device::Cpu).await?;
    drop(bytes);
    let encoded = clumsy_tensor::quantized::quantize_direct(&dense, quantization)
        .await
        .with_context(|| format!("quantize weight {} as {quantization:?}", value.info.name))?;
    drop(dense);
    let bytes = clumsy_tensor::quantized::encoded_bytes(&encoded).await?;
    ensure!(
        bytes.len() == value.bytes,
        "quantized export extent changed: {}",
        value.info.name
    );
    file.write_all(&bytes)?;
    Ok(())
}

/// Factors folded into one exported weight, and the encoder that packs the sum when the base is packed.
struct Merge {
    state: LoraState,
    repack: Option<QuantizedFormat>,
}

/// Write `W + scale * (B @ A)` in the stored representation and shape of `value`.
/// A packed base is decoded to F32 first and the sum is packed again in its format.
/// Returns how far the stored values are from the F32 sum, beside the update's size.
async fn merge_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ExportValue,
    merge: &Merge,
    file: &mut File,
) -> Result<MergedWeight> {
    use clumsy_compute::ops::UMul;
    let norm = |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>().sqrt();
    let state = &merge.state;
    let ValueSource::Contiguous(range) = &value.source else {
        anyhow::bail!("merged export requires dense source bytes: {}", value.info.name);
    };
    let cpu = crate::Device::Cpu;
    let mut bytes = vec![0; range.len()];
    source.read_owned_range(range, &mut bytes).await?;
    let base = match value.info.encoding {
        None => {
            from_le_bytes(&bytes, value.info.dtype, &value.info.shape, &cpu)
                .await?
                .to_dtype(DType::F32)
                .await?
        }
        Some(format) => clumsy_tensor::quantized::dequantize::<f32>(
            &clumsy_tensor::quantized::from_encoded_format(format, &bytes, &cpu).await?,
        )
        .await?
        .reshape(value.info.shape.as_slice())?,
    };
    drop(bytes);
    let a = state.a().detach().to_device(&cpu).await?;
    let b = state.b().detach().to_device(&cpu).await?;
    // A pointwise convolution stores trailing unit axes; the product has the same elements.
    let delta = b
        .matmul(&a, None)
        .await?
        .apply(UMul(state.scaling() as f32))
        .await?
        .reshape(value.info.shape.as_slice())
        .with_context(|| format!("LoRA factors do not match the shape of {}", value.info.name))?;
    let update_norm = norm(&mut delta.as_slice::<f32>()?.iter().map(|value| f64::from(*value)));
    let merged = base.add_same_shape(&delta).await?;
    drop((base, delta));
    let (bytes, stored) = if let Some(repack) = merge.repack {
        ensure!(
            merged.as_slice::<f32>()?.iter().all(|value| value.is_finite()),
            "non-finite merged weight {}",
            value.info.name
        );
        let packed = clumsy_tensor::quantized::quantize_direct(&merged, repack)
            .await
            .with_context(|| format!("pack merged weight {}", value.info.name))?;
        (
            clumsy_tensor::quantized::encoded_bytes(&packed).await?,
            clumsy_tensor::quantized::dequantize::<f32>(&packed).await?,
        )
    } else {
        // Rounding to BF16 can overflow a finite F32 sum, so check what is stored.
        let stored = merged.to_dtype(value.info.dtype).await?;
        let values = stored.to_dtype(DType::F32).await?;
        ensure!(
            values.as_slice::<f32>()?.iter().all(|value| value.is_finite()),
            "non-finite merged weight {}",
            value.info.name
        );
        (to_le_bytes(&stored).await?, values)
    };
    ensure!(
        bytes.len() == value.bytes,
        "merged export extent changed: {}",
        value.info.name
    );
    let rounding_norm = norm(
        &mut stored
            .as_slice::<f32>()?
            .iter()
            .zip(merged.as_slice::<f32>()?.iter())
            .map(|(stored, merged)| f64::from(*stored) - f64::from(*merged)),
    );
    file.write_all(&bytes)?;
    Ok(MergedWeight {
        name: value.info.name.clone(),
        update_norm,
        rounding_norm,
    })
}

async fn copy_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ValueSource,
    file: &mut File,
    buffer: &mut Vec<u8>,
) -> Result<()> {
    match value {
        ValueSource::Contiguous(range) => copy_range(source, range, file, buffer).await,
        ValueSource::TensorFp8 { .. } => {
            anyhow::bail!("native export cannot preserve the HF tensorwide FP8 activation policy")
        }
        ValueSource::BlockFp8 {
            payload,
            scales,
            scale_dtype,
            header,
            scales_offset,
            bytes,
        } => {
            let payload_end = header
                .len()
                .checked_add(payload.len())
                .context("FP8 export payload extent overflow")?;
            let padding = scales_offset
                .checked_sub(payload_end)
                .context("FP8 export scale offset precedes payload")?;
            let scale_bytes = scales
                .len()
                .checked_mul(if *scale_dtype == DType::F8E8M0FNU { 4 } else { 1 })
                .context("FP8 export scale extent overflow")?;
            ensure!(
                padding < 16 && scales_offset.checked_add(scale_bytes) == Some(*bytes),
                "invalid compound FP8 export extent"
            );
            file.write_all(header)?;
            copy_range(source, payload, file, buffer).await?;
            file.write_all(&[0u8; 15][..padding])?;
            if *scale_dtype == DType::F8E8M0FNU {
                ensure!(
                    buffer.len() >= 4,
                    "UE8M0 export requires a buffer of at least four bytes"
                );
                let mut at = 0;
                while at < scales.len() {
                    let count = (buffer.len() / 4).min(scales.len() - at);
                    source
                        .read_owned_range(&scales.subrange(at..at + count)?, buffer)
                        .await?;
                    expand_ue8m0_scales(&mut buffer[..count * 4])?;
                    file.write_all(&buffer[..count * 4])?;
                    at += count;
                }
                Ok(())
            } else {
                copy_range(source, scales, file, buffer).await
            }
        }
    }
}

async fn validate_fp8_scales(
    source: &mut crate::SourceArchive<'_>,
    range: &SourceRange,
    dtype: DType,
    scale_count: usize,
    buffer_bytes: usize,
) -> Result<()> {
    ensure!(
        matches!(dtype, DType::F32 | DType::F8E8M0FNU)
            && scale_count.checked_mul(dtype.size_in_bytes()) == Some(range.len()),
        "FP8 export scale extent mismatch"
    );
    ensure!(
        buffer_bytes >= 4,
        "FP8 export validation requires a buffer of at least four bytes"
    );
    let width = dtype.size_in_bytes();
    let capacity = buffer_bytes / width * width;
    let mut buffer = vec![0u8; capacity.min(range.len())];
    let mut done = 0;
    while done < range.len() {
        let count = buffer.len().min(range.len() - done);
        source
            .read_owned_range(&range.subrange(done..done + count)?, &mut buffer)
            .await?;
        if dtype == DType::F8E8M0FNU {
            ensure!(
                buffer[..count]
                    .iter()
                    .all(|&code| clumsy_compute::F8E8M0FNU::from_bits(code).is_finite()),
                "FP8 UE8M0 scale must be finite"
            );
        } else {
            ensure!(
                buffer[..count].as_chunks::<4>().0.iter().all(|bytes| {
                    let scale = f32::from_le_bytes(*bytes);
                    scale.is_finite() && scale > 0.
                }),
                "FP8 scale must be finite and positive"
            );
        }
        done += count;
    }
    Ok(())
}

async fn hf_values(
    source: &mut crate::SourceArchive<'_>,
    schema: Option<&BTreeMap<Rc<str>, StateInfo>>,
    config: &crate::HfFp8Config,
    buffer_bytes: usize,
) -> Result<BTreeMap<Rc<str>, (StateInfo, ValueSource)>> {
    use clumsy_compute::encoding::QuantizedFormat;
    let imported = source.hf_fp8_config().is_some();
    if imported {
        ensure!(
            source.hf_fp8_config() == Some(config),
            "HF FP8 export configuration differs from imported source"
        );
    } else {
        ensure!(
            !config.is_mxfp8(),
            "HF MXFP8 export requires an imported compressed-tensors source"
        );
        ensure!(
            !config.is_tensorwide(),
            "native HF FP8 export requires 128x128 weight blocks; tensorwide export requires an imported HF source"
        );
        ensure!(
            schema.is_some(),
            "native HF FP8 export requires an explicit Placement::with_state schema"
        );
        ensure!(
            config.scale_dtype() == DType::F32,
            "native HF FP8 export requires scale_fmt=\"float\"; UE8M0 export requires an imported UE8M0 source"
        );
    }
    let physical = source.tensors().clone();
    let mut values = BTreeMap::new();
    let mut weights = 0usize;
    let info = |name: Rc<str>, dtype, shape| StateInfo {
        name,
        role: Role::Parameter,
        dtype,
        shape,
        encoding: None,
        policy: None,
        gradient_dtype: None,
        held: None,
    };
    for (name, tensor) in physical {
        let range = source.range(&name)?;
        if imported {
            if let Some(weight) = source.hf_fp8_weight(&name).cloned() {
                let (scales, dtype, count) = match (weight.format, weight.source) {
                    (QuantizedFormat::ScaledF8E4M3FN, ValueSource::TensorFp8 { scales, .. }) => (scales, DType::F32, 1),
                    (
                        QuantizedFormat::BlockScaledF8E4M3FN(layout),
                        ValueSource::BlockFp8 {
                            scales, scale_dtype, ..
                        },
                    ) => (scales, scale_dtype, layout.scale_count()?),
                    _ => anyhow::bail!("compound FP8 source and native format disagree"),
                };
                validate_fp8_scales(source, &scales, dtype, count, buffer_bytes).await?;
                weights += 1;
            }
            values.insert(
                name.clone(),
                (
                    info(name, tensor.tensor_dtype()?, tensor.shape),
                    ValueSource::Contiguous(range),
                ),
            );
            continue;
        }
        let state = schema
            .and_then(|s| s.get(&name))
            .with_context(|| format!("native HF export lacks schema for {name}"))?;
        ensure!(state.name == name, "native HF export schema name mismatch");
        if let Some(encoding) = state.encoding {
            let QuantizedFormat::BlockScaledF8E4M3FN(layout) = encoding else {
                anyhow::bail!("HF FP8 export cannot represent native encoding for {name}");
            };
            let module = name
                .strip_suffix(".weight")
                .with_context(|| format!("HF FP8 payload must be a weight: {name}"))?;
            ensure!(!config.excludes(module), "excluded module stores FP8 weight: {name}");
            let rows = layout.rows as usize;
            let columns = layout.columns as usize;
            ensure!(
                layout.grid == clumsy_compute::encoding::Fp8Grid::Cell128
                    && rows > 0
                    && columns > 0
                    && rows.is_multiple_of(128)
                    && columns.is_multiple_of(128)
                    && state.shape == [rows, columns],
                "unsupported native HF FP8 geometry for {name}"
            );
            ensure!(
                tensor.dtype == safetensors::Dtype::U8
                    && tensor.shape == [layout.byte_len()?]
                    && range.len() == layout.byte_len()?,
                "native FP8 physical extent/dtype mismatch for {name}"
            );
            let mut header = vec![0u8; buffer_bytes.min(32)];
            let mut offset = 0;
            while offset < 32 {
                let count = header.len().min(32 - offset);
                source
                    .read_owned_range(&range.subrange(offset..offset + count)?, &mut header)
                    .await?;
                layout.validate_fragment(offset, &header[..count])?;
                offset += count;
            }
            drop(header);
            let payload = range.subrange(32..32 + layout.values()?)?;
            let scales = range.subrange(layout.scale_offset()?..layout.byte_len()?)?;
            validate_fp8_scales(source, &scales, DType::F32, layout.scale_count()?, buffer_bytes).await?;
            let scale_name: Rc<str> = format!("{module}.weight_scale_inv").into();
            ensure!(
                values
                    .insert(
                        name.clone(),
                        (
                            info(name.clone(), DType::F8E4M3FN, vec![rows, columns]),
                            ValueSource::Contiguous(payload)
                        )
                    )
                    .is_none(),
                "duplicate HF weight name: {name}"
            );
            ensure!(
                values
                    .insert(
                        scale_name.clone(),
                        (
                            info(scale_name.clone(), DType::F32, vec![rows / 128, columns / 128]),
                            ValueSource::Contiguous(scales)
                        )
                    )
                    .is_none(),
                "duplicate HF scale name: {scale_name}"
            );
            weights += 1;
        } else {
            ensure!(
                tensor.tensor_dtype()? == state.dtype && tensor.shape == state.shape,
                "native dense dtype/shape mismatch for {name}"
            );
            ensure!(
                !matches!(state.dtype, DType::F8E4M3FN | DType::F8E5M2) && !name.ends_with(".weight_scale_inv"),
                "unpaired native FP8 tensor: {name}"
            );
            ensure!(
                values
                    .insert(
                        name.clone(),
                        (
                            info(name.clone(), state.dtype, state.shape.clone()),
                            ValueSource::Contiguous(range)
                        )
                    )
                    .is_none(),
                "duplicate HF export name: {name}"
            );
        }
    }
    ensure!(weights != 0, "HF FP8 export contains no FP8 weights");
    Ok(values)
}
