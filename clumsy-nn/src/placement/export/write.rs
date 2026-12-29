//! Assemble aligned headers and the index before streaming payloads. Only
//! completed generations can reach the publication step.
use super::{
    Action,
    DType,
    ExportObserver,
    ExportReport,
    ExportStage,
    ExportStatus,
    ExportValue,
    Layout,
    LoraState,
    MergedWeight,
    Prepared,
    QuantizedFormat,
    Result,
    ValueSource,
    observed,
};
use crate::{
    SourceArchive,
    model::archive::resize_scratch,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_tensor::bytes::{
    expand_ue8m0_scales,
    from_le_bytes,
    to_le_bytes,
};
use safetensors::tensor::{
    Metadata,
    TensorInfo,
};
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
};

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

struct Part<'a> {
    path: PathBuf,
    header: Box<[u8]>,
    values: &'a [ExportValue],
}

struct Output<'a> {
    parts: Box<[Part<'a>]>,
    index: Option<Box<[u8]>>,
}

impl Prepared {
    fn parts(&self, layout: &Layout<'_>, generation: &Generation) -> Result<Output<'_>> {
        let single_file = matches!(layout, Layout::File { .. });
        let values = &self.values;
        let metadata = &self.metadata;
        let folder = generation
            .path
            .file_name()
            .context("missing generation directory name")?
            .to_string_lossy()
            .into_owned();
        let mut index = BTreeMap::new();
        let mut parts = Vec::new();
        let mut start = 0;
        while start < values.len() {
            let mut end = start;
            let mut size = 0usize;
            while end < values.len() {
                let next = values[end].bytes;
                let sum = size.checked_add(next).context("shard extent overflow")?;
                // Shards preserve storage alignment without changing tensor bytes.
                // A single file instead permits staged reads of unaligned values.
                if let Layout::Shards { options, .. } = layout
                    && end > start
                    && (sum > options.shard_bytes
                        || !size.is_multiple_of(values[end].info.storage_format().storage_alignment()))
                {
                    break;
                }
                size = sum;
                end += 1;
            }
            let shards = parts.len() + 1;
            let file_name = format!("part-{shards}.safetensors");
            let path = generation.path.join(&file_name);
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
            let header_alignment = values[start].info.storage_format().storage_alignment().max(8);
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
            parts.push(Part {
                path,
                header: header.into_boxed_slice(),
                values: &values[start..end],
            });
            start = end;
        }
        let index = if single_file {
            None
        } else {
            let mut bytes = serde_json::to_vec(&serde_json::json!({"metadata":metadata,"weight_map":index}))?;
            bytes.push(b'\n');
            ensure!(
                bytes.len() as u64 <= crate::model::archive::MAX_HEADER,
                "export index exceeds safetensors metadata bound"
            );
            Some(bytes.into_boxed_slice())
        };
        Ok(Output {
            parts: parts.into_boxed_slice(),
            index,
        })
    }

    pub(super) async fn write(
        self,
        source: &mut SourceArchive<'_>,
        directory: &Path,
        layout: Layout<'_>,
        observer: Option<&dyn ExportObserver>,
        mut progress: ExportStatus,
    ) -> Result<ExportReport> {
        let (root, hf_config) = match &layout {
            Layout::File { .. } => (
                directory
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new(".")),
                None,
            ),
            Layout::Shards { hf_config, .. } => (directory, *hf_config),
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
                let existing: serde_json::Value = crate::Sidecar::Config.json(&path)?;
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
        let Output { parts, index } = self.parts(&layout, &generation)?;
        let buffer_len = layout.buffer_bytes().min(
            self.values
                .iter()
                .filter(|value| matches!(value.action, Action::Copy | Action::Bf16))
                .map(|value| value.source.len())
                .max()
                .unwrap_or(0),
        );
        let mut buffer = Vec::new();
        resize_scratch(&mut buffer, buffer_len)?;
        let mut merged = Vec::new();
        let shards = parts.len();
        for Part { path, header, values } in parts {
            let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
            file.write_all(&(header.len() as u64).to_le_bytes())?;
            file.write_all(&header)?;
            for value in values {
                if observer.is_some() {
                    progress.stage = ExportStage::Writing;
                    progress.current_tensor = Some(value.info.name.as_ref().into());
                    observed::observe(observer, &progress);
                    observed::check_cancelled(observer)?;
                }
                value.write(source, &mut file, &mut buffer, &mut merged).await?;
                if observer.is_some() {
                    progress.completed_tensors += 1;
                    progress.completed_bytes += value.bytes as u64;
                    progress.current_tensor = None;
                    observed::observe(observer, &progress);
                    observed::check_cancelled(observer)?;
                }
            }
            file.sync_all()?;
        }
        source.check_generation().await?;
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
        let index = if let Some(index) = index {
            let pending = generation.path.join("index.pending.json");
            let mut file = OpenOptions::new().write(true).create_new(true).open(&pending)?;
            file.write_all(&index)?;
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
        } else {
            // Linking a complete sibling file publishes without replacing any
            // existing destination. The temporary generation is then removed.
            fs::hard_link(generation.path.join("part-1.safetensors"), directory)
                .context("publish single-file checkpoint without overwriting")?;
            directory.to_owned()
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
            tensors: self.values.len(),
            quantized_tensors: self.quantized_tensors,
            merged,
            shards,
            payload_bytes: self.total,
            buffer_bytes: buffer.len(),
            directory_sync_error,
        })
    }
}

impl ExportValue {
    async fn write(
        &self,
        source: &mut SourceArchive<'_>,
        file: &mut File,
        buffer: &mut Vec<u8>,
        merged: &mut Vec<MergedWeight>,
    ) -> Result<()> {
        let bytes = match &self.action {
            Action::Copy => return copy_value(source, &self.source, file, buffer).await,
            Action::Bf16 => return cast_f32_to_bf16(source, &self.source, file, buffer).await,
            Action::Encode(format) => quantize_value(source, self, *format).await?,
            Action::Merge(state) => {
                let (bytes, report) = merge_value(source, self, state).await?;
                merged.push(report);
                bytes
            }
            #[cfg(feature = "ggml")]
            Action::Qat { master, format } => {
                let encoded = clumsy_tensor::quantized::quantize_weight_training(&master.detach(), *format).await?;
                clumsy_tensor::quantized::encoded_bytes(&encoded).await?
            }
        };
        ensure!(bytes.len() == self.bytes, "export extent changed: {}", self.info.name);
        file.write_all(&bytes)?;
        Ok(())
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
    for chunk in range.chunks(capacity) {
        let (_, part) = chunk?;
        let count = part.len();
        source.read_owned_range(&part, buffer).await?;
        for index in 0..count / 4 {
            let bytes = buffer[index * 4..index * 4 + 4].try_into().unwrap();
            let value = crate::BF16::from_f32(f32::from_le_bytes(bytes));
            buffer[index * 2..index * 2 + 2].copy_from_slice(&value.to_bits().to_le_bytes());
        }
        file.write_all(&buffer[..count / 2])?;
    }
    Ok(())
}

async fn quantize_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ExportValue,
    quantization: QuantizedFormat,
) -> Result<Vec<u8>> {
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
    clumsy_tensor::quantized::encoded_bytes(&encoded).await
}

/// Compute `W + scale * (B @ A)` in the stored representation and shape of `value`.
/// A packed base is decoded to F32 first and the sum is packed again in its format.
/// Returns how far the stored values are from the F32 sum, beside the update's size.
async fn merge_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ExportValue,
    state: &LoraState,
) -> Result<(Vec<u8>, MergedWeight)> {
    use clumsy_compute::ops::UMul;
    let norm = |values: &mut dyn Iterator<Item = f64>| values.map(|value| value * value).sum::<f64>().sqrt();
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
    let (bytes, stored) = if let Some(repack) = value.info.encoding {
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
    let rounding_norm = norm(
        &mut stored
            .as_slice::<f32>()?
            .iter()
            .zip(merged.as_slice::<f32>()?.iter())
            .map(|(stored, merged)| f64::from(*stored) - f64::from(*merged)),
    );
    Ok((
        bytes,
        MergedWeight {
            name: value.info.name.clone(),
            update_norm,
            rounding_norm,
        },
    ))
}

async fn copy_value(
    source: &mut crate::SourceArchive<'_>,
    value: &ValueSource,
    file: &mut File,
    buffer: &mut Vec<u8>,
) -> Result<()> {
    match value {
        ValueSource::Contiguous(range) => source.copy_range(range, file, buffer).await,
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
            source.copy_range(payload, file, buffer).await?;
            file.write_all(&[0u8; 15][..padding])?;
            if *scale_dtype == DType::F8E8M0FNU {
                ensure!(
                    buffer.len() >= 4,
                    "UE8M0 export requires a buffer of at least four bytes"
                );
                for chunk in scales.chunks(buffer.len() / 4) {
                    let (_, part) = chunk?;
                    source.read_owned_range(&part, buffer).await?;
                    let expanded = &mut buffer[..part.len() * 4];
                    expand_ue8m0_scales(expanded)?;
                    file.write_all(expanded)?;
                }
                Ok(())
            } else {
                source.copy_range(scales, file, buffer).await
            }
        }
    }
}
