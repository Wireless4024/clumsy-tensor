//! Resolve eligibility, aliases, host records and exactly one action per tensor
//! before opening any generation files.
use super::{
    Action,
    DType,
    EncodingPolicy,
    ExportDecision,
    ExportPlan,
    ExportRequest,
    ExportStatus,
    ExportTensorPlan,
    ExportValue,
    HostMetadata,
    Placement,
    Prepared,
    QatExport,
    QuantizedFormat,
    Result,
    Role,
    Runtime,
    StateInfo,
    ValueSource,
    observed,
};
use crate::{
    SourceRange,
    StateAliases,
};
use anyhow::{
    Context,
    ensure,
};
use std::{
    collections::BTreeMap,
    rc::Rc,
    sync::Arc,
};

type Inventory = BTreeMap<Rc<str>, (StateInfo, ValueSource)>;

impl ExportRequest<'_> {
    async fn inventory(self, runtime: &mut Runtime, qat: Option<QatExport>, buffer_bytes: usize) -> Result<Inventory> {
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
        let copy = matches!(
            self,
            ExportRequest::Shards { .. }
                | ExportRequest::Model { .. }
                | ExportRequest::File {
                    encoding: EncodingPolicy::Copy,
                    ..
                }
        );
        ensure!(
            !copy_gguf || copy,
            "GGUF export requires unchanged weights in a native container"
        );
        let tensorwide = !matches!(self, Self::HfFp8 { .. })
            && runtime
                .source
                .hf_fp8_config()
                .is_some_and(crate::HfFp8Config::is_tensorwide);
        ensure!(
            !tensorwide || !matches!(self, Self::Merge { .. }),
            "merged export cannot preserve the HF tensorwide FP8 activation policy, and the HF exporter copies \
             weights without adapters"
        );
        ensure!(
            !tensorwide,
            "native export cannot preserve the HF tensorwide FP8 activation policy; use ExportRequest::HfFp8"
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
        if let Self::HfFp8 { config: json, .. } = self {
            ensure!(
                runtime.source.hf_fp8_config().is_some() || runtime.aliases().next().is_none(),
                "native HF FP8 export cannot represent alias mappings; use canonical HF names or native export"
            );
            let config =
                crate::HfFp8Config::from_model_json(json)?.context("HF FP8 export requires quantization_config")?;
            let schema = runtime.schema.clone();
            hf_values(&mut runtime.source, schema.as_deref(), &config, buffer_bytes).await
        } else {
            native_inventory(runtime, copy_gguf, buffer_bytes).await
        }
    }
}

impl Placement {
    pub(super) async fn plan_export(
        &self,
        runtime: &mut Runtime,
        request: ExportRequest<'_>,
        buffer_bytes: usize,
        progress: &mut ExportStatus,
    ) -> Result<Prepared> {
        #[cfg(feature = "ggml")]
        let qat = match request {
            ExportRequest::Qat { mode, .. } => Some(mode),
            _ => None,
        };
        #[cfg(not(feature = "ggml"))]
        let qat: Option<QatExport> = None;
        let mut inventory = request.inventory(runtime, qat, buffer_bytes).await?;
        ensure!(!inventory.is_empty(), "no logical weights to export");
        let external = matches!(request, ExportRequest::HfFp8 { .. });
        let mut host = match request {
            ExportRequest::Shards { metadata, .. }
            | ExportRequest::Merge { metadata, .. }
            | ExportRequest::File { metadata, .. }
            | ExportRequest::Bf16 { metadata, .. } => metadata.clone(),
            #[cfg(feature = "ggml")]
            ExportRequest::Qat { metadata, .. } => metadata.clone(),
            ExportRequest::HfFp8 { .. } | ExportRequest::Model { .. } => HostMetadata::new(),
        };
        if !external {
            retain_layout(runtime, qat, &mut inventory, &mut host).await?;
        }
        let mut aliases = runtime
            .aliases()
            .filter(|(_, target)| inventory.contains_key(*target))
            .map(|(a, b)| (a.clone(), b.clone()))
            .collect::<BTreeMap<_, _>>();
        if qat == Some(QatExport::Full) {
            for (alias, physical) in runtime.source.weight_bindings().iter() {
                if inventory.contains_key(physical) {
                    aliases.insert(alias.clone(), physical.clone());
                }
            }
        }
        let mut values = inventory
            .into_values()
            .map(|(info, source)| ExportValue {
                bytes: source.len(),
                source_encoding: info.encoding,
                info,
                source,
                action: Action::Copy,
                decision: None,
            })
            .collect::<Vec<_>>();
        match request {
            ExportRequest::Merge { .. } => self.plan_merge(runtime, &mut values)?,
            ExportRequest::Bf16 { .. } => plan_bf16(&mut values)?,
            #[cfg(feature = "ggml")]
            ExportRequest::Qat { .. } => plan_qat(runtime, &mut values)?,
            ExportRequest::File { encoding, .. } => plan_encoding(&mut values, &aliases, encoding)?,
            ExportRequest::Shards { .. } | ExportRequest::Model { .. } | ExportRequest::HfFp8 { .. } => {}
        }
        let mut metadata = BTreeMap::new();
        if !external {
            let state = values.iter().map(|value| value.info.clone()).collect::<Vec<_>>();
            ensure!(
                state.iter().all(|s| s.role != Role::Buffer),
                "streamed export supports immutable values only"
            );
            if qat.is_none()
                && let Some(encoded) = runtime.source.metadata().encode(&host)?
            {
                metadata.insert(
                    crate::ArchiveMetadata::KEY.to_owned(),
                    serde_json::Value::String(encoded),
                );
            }
            metadata.insert(
                crate::STATE_METADATA_KEY.to_owned(),
                serde_json::Value::String(crate::checkpoint::immutable_schema(&state, &aliases, &host)?),
            );
            if let ExportRequest::Model { model, .. } = request {
                metadata.insert(
                    crate::MODEL_METADATA_KEY.to_owned(),
                    serde_json::Value::String(crate::model::immutable_schema(model, &state, &aliases)?),
                );
            }
        }
        // Native alignment first minimizes shard breaks without serialized gaps.
        values.sort_by_key(|value| {
            (
                std::cmp::Reverse(value.info.storage_format().storage_alignment()),
                value.info.name.clone(),
            )
        });
        let total = values
            .iter()
            .try_fold(0u64, |n, value| n.checked_add(value.bytes as u64))
            .context("export extent overflow")?;
        let quantized_tensors = values.iter().filter(|v| v.action.quantizes()).count();
        if let ExportRequest::File {
            observer: Some(observer),
            ..
        } = request
        {
            progress.plan = Some(Arc::new(ExportPlan {
                tensors: values.iter().map(|value| value.describe(&aliases)).collect(),
                quantized_tensors,
                payload_bytes: total,
            }));
            observed::observe(Some(observer), progress);
            observed::check_cancelled(Some(observer))?;
        }
        metadata.insert("total_size".into(), serde_json::json!(total));
        Ok(Prepared {
            values: values.into_boxed_slice(),
            metadata,
            total,
            quantized_tensors,
        })
    }

    fn plan_merge(&self, runtime: &Runtime, values: &mut [ExportValue]) -> Result<()> {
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
            match info.encoding {
                None => {
                    ensure!(
                        matches!(info.dtype, DType::BF16 | DType::F32),
                        "cannot merge LoRA target {scope} into {}: a dense base weight must be BF16 or F32",
                        info.name
                    );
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
                }
            };
            value.action = Action::Merge(state);
        }
        ensure!(
            values.iter().any(|value| matches!(value.action, Action::Merge(_))),
            "no installed LoRA factors to merge"
        );
        Ok(())
    }
}

impl Action {
    fn quantizes(&self) -> bool {
        match self {
            Self::Encode(_) => true,
            #[cfg(feature = "ggml")]
            Self::Qat { .. } => true,
            _ => false,
        }
    }
}
impl ExportValue {
    fn describe(&self, aliases: &StateAliases) -> ExportTensorPlan {
        let decision = self
            .decision
            .clone()
            .unwrap_or_else(|| ExportDecision::retain("copied unchanged"));
        ExportTensorPlan {
            name: self.info.name.as_ref().into(),
            aliases: aliases
                .iter()
                .filter(|(_, target)| *target == &self.info.name)
                .map(|(alias, _)| alias.as_ref().into())
                .collect(),
            shape: self.info.shape.clone().into_boxed_slice(),
            dtype: format!("{:?}", self.info.dtype).into(),
            source_encoding: self.source_encoding,
            target_encoding: self.info.encoding,
            newly_quantized: self.action.quantizes(),
            role: decision.role,
            layer: decision.layer,
            reason: decision.reason,
            source_bytes: self.source.len() as u64,
            output_bytes: self.bytes as u64,
        }
    }
}

async fn native_inventory(runtime: &mut Runtime, copy_gguf: bool, buffer_bytes: usize) -> Result<Inventory> {
    let mut values = runtime
        .entries
        .iter()
        .map(|e| (e.info.name.clone(), (e.info.clone(), e.source.clone())))
        .collect::<BTreeMap<_, _>>();
    for name in &runtime.presence {
        if values.contains_key(name) {
            continue;
        }
        let value = if let Some((info, range)) = runtime.regions.get(name) {
            (info.clone(), ValueSource::Contiguous(range.clone()))
        } else {
            let info = if let Some(schema) = &runtime.schema {
                schema.state_info(name)?.clone()
            } else {
                let physical = runtime.source.tensor(name)?;
                let dtype = physical.tensor_dtype()?;
                StateInfo::dense(name.clone(), Role::Parameter, dtype, physical.shape.to_vec())
            };
            (info, ValueSource::Contiguous(runtime.source.range(name)?))
        };
        values.insert(name.clone(), value);
    }
    if copy_gguf {
        let inventory = runtime.source.saved_state()?;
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
                let Some(QuantizedFormat::BlockScaledF8E4M3FN(layout)) = info.encoding else {
                    anyhow::bail!("compound FP8 export lacks its native format");
                };
                validate_fp8_scales(
                    &mut runtime.source,
                    scales,
                    *scale_dtype,
                    layout.scale_count()?,
                    buffer_bytes,
                )
                .await?;
            }
        }
    }
    Ok(values)
}

async fn retain_layout(
    runtime: &Runtime,
    qat: Option<QatExport>,
    values: &mut Inventory,
    metadata_out: &mut HostMetadata,
) -> Result<()> {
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
    Ok(())
}

#[cfg(feature = "ggml")]
fn plan_qat(runtime: &Runtime, values: &mut [ExportValue]) -> Result<()> {
    let training = runtime.training.as_ref().context("missing QAT masters")?;
    let layout = runtime.qat.as_ref().context("missing projection layout")?;
    for value in values.iter_mut().filter(|v| layout.selected.contains(&v.info.name)) {
        if let Some(format) = runtime.dense_qat_format {
            value.bytes = format.bytes_for_shape(&value.info.shape)?;
            value.info.encoding = Some(format);
            value.info.gradient_dtype = None;
        }
        let format = value.info.encoding.context("missing source encoding")?;
        let master = training.get(&value.info.name)?;
        value.action = Action::Qat { master, format };
    }
    Ok(())
}

fn plan_encoding(values: &mut [ExportValue], aliases: &StateAliases, encoding: EncodingPolicy<'_>) -> Result<()> {
    let selected;
    let policy: &dyn Fn(&StateInfo) -> Result<ExportDecision> = match encoding {
        EncodingPolicy::Copy => return Ok(()),
        EncodingPolicy::Custom(policy) => policy,
        EncodingPolicy::Selected { format, select } => {
            clumsy_tensor::Direct::validate(format)?;
            selected = move |info: &StateInfo| {
                Ok(if select(&info.name) {
                    ExportDecision::encode(format, "selected projection")
                } else {
                    ExportDecision::retain("outside the selected projections")
                })
            };
            &selected
        }
    };
    for value in values.iter_mut() {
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
        value.action = Action::Encode(format);
    }
    ensure!(
        values.iter().any(|value| value.action.quantizes()),
        "no eligible projection weights to quantize"
    );
    Ok(())
}

fn plan_bf16(values: &mut [ExportValue]) -> Result<()> {
    for value in values {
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
            value.action = Action::Bf16;
            value.bytes /= 2;
            info.dtype = DType::BF16;
        }
    }
    Ok(())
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
    for chunk in range.chunks(capacity) {
        let (_, part) = chunk?;
        let count = part.len();
        source.read_owned_range(&part, &mut buffer).await?;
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
    }
    Ok(())
}

async fn hf_values(
    source: &mut crate::SourceArchive<'_>,
    schema: Option<&crate::SavedState>,
    config: &crate::HfFp8Config,
    buffer_bytes: usize,
) -> Result<Inventory> {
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
    let info = |name, dtype, shape| StateInfo::dense(name, Role::Parameter, dtype, shape);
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
                    info(name, tensor.tensor_dtype()?, tensor.shape.into_vec()),
                    ValueSource::Contiguous(range),
                ),
            );
            continue;
        }
        let state = schema.context("native HF export lacks a schema")?.state_info(&name)?;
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
                    && tensor.shape.as_ref() == [layout.byte_len()?]
                    && range.len() == layout.byte_len()?,
                "native FP8 physical extent/dtype mismatch for {name}"
            );
            let mut header = vec![0u8; buffer_bytes.min(32)];
            for chunk in range.subrange(0..32)?.chunks(header.len()) {
                let (offset, part) = chunk?;
                source.read_owned_range(&part, &mut header).await?;
                layout.validate_fragment(offset, &header[..part.len()])?;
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
                tensor.tensor_dtype()? == state.dtype && tensor.shape.as_ref() == state.shape,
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
