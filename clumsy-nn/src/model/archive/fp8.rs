//! HF fine-grained FP8 and compressed-tensors MXFP8 weight adapters.
//! The physical inventory stays intact; only declared logical weights are paired.
use super::{
    SourceArchive,
    SourceRange,
};
use crate::Result;
use anyhow::{
    Context,
    ensure,
};
use clumsy_compute::encoding::{
    Fp8BlockLayout,
    Fp8Grid,
    QuantizedFormat,
};
use safetensors::Dtype;
use std::{
    collections::BTreeMap,
    rc::Rc,
};

mod config;
pub use config::HfFp8Config;

#[derive(Clone, Debug)]
pub(crate) enum ValueSource {
    Contiguous(SourceRange),
    TensorFp8 {
        payload: SourceRange,
        scales: SourceRange,
        bytes: usize,
    },
    BlockFp8 {
        payload: SourceRange,
        scales: SourceRange,
        scale_dtype: crate::DType,
        header: [u8; 32],
        scales_offset: usize,
        bytes: usize,
    },
}
impl ValueSource {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Contiguous(range) => range.len(),
            Self::TensorFp8 { bytes, .. } | Self::BlockFp8 { bytes, .. } => *bytes,
        }
    }
    pub(crate) fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub(crate) fn ranges(&self) -> impl Iterator<Item = &SourceRange> {
        let (first, second) = match self {
            Self::Contiguous(range) => (range, None),
            Self::TensorFp8 { payload, scales, .. } | Self::BlockFp8 { payload, scales, .. } => (payload, Some(scales)),
        };
        std::iter::once(first).chain(second)
    }
}
#[derive(Clone, Debug)]
pub(crate) struct HfFp8Weight {
    pub(crate) format: QuantizedFormat,
    pub(crate) source: ValueSource,
}
#[derive(Clone)]
pub(crate) struct HfFp8Source {
    pub(crate) config: HfFp8Config,
    pub(crate) weights: BTreeMap<Rc<str>, HfFp8Weight>,
}
impl HfFp8Source {
    fn validate_name(&self, name: &str) -> Result<()> {
        if self.config.is_mxfp8() {
            ensure!(
                ![
                    ".weight_scale_inv",
                    ".weight_packed",
                    ".weight_zero_point",
                    ".weight_g_idx",
                    ".weight_scale_2",
                    ".weight_global_scale",
                    ".input_scale",
                    ".input_zero_point",
                    ".output_scale",
                    ".output_zero_point",
                ]
                .iter()
                .any(|suffix| name.ends_with(suffix)),
                "unsupported MXFP8 quantization tensor: {name}"
            );
        }
        if let Some(module) = name.strip_suffix(self.config.scale_suffix()) {
            ensure!(
                self.weights.contains_key(format!("{module}.weight").as_str()),
                "orphan or unsupported HF FP8 scale tensor: {name}"
            );
        }
        Ok(())
    }
    pub(super) fn validate_dense_addition(&self, name: &str, dtype: Dtype) -> Result<()> {
        ensure!(
            !matches!(dtype, Dtype::F8_E4M3 | Dtype::F8_E5M2),
            "cannot attach an unpaired FP8 payload as a dense tensor: {name}"
        );
        self.validate_name(name)
    }
}

impl<'a> SourceArchive<'a> {
    /// Pair the supported external tensors without reading payloads. UE8M0 scale
    /// grids expand exactly to F32 during materialization; weight codes stay intact.
    /// Dense tensors retain their physical dtype and source range.
    pub fn with_hf_fp8(mut self, config: &HfFp8Config) -> Result<Self> {
        config.validate()?;
        if let Some(existing) = &self.hf_fp8 {
            ensure!(existing.config == *config, "conflicting HF FP8 source configuration");
            return Ok(self);
        }
        ensure!(
            !self.index_metadata.contains_key(crate::STATE_METADATA_KEY)
                && !self.index_metadata.contains_key(super::MODEL_METADATA_KEY)
                && !self
                    .shards
                    .iter()
                    .any(|shard| shard.metadata.contains_key(crate::STATE_METADATA_KEY)
                        || shard.metadata.contains_key(super::MODEL_METADATA_KEY)),
            "HF FP8 interpretation conflicts with native checkpoint metadata"
        );
        let mut weights = BTreeMap::new();
        for (name, physical) in &self.tensors {
            ensure!(
                physical.dtype != Dtype::F8_E5M2,
                "unsupported HF FP8 payload dtype for {name}"
            );
            if physical.dtype != Dtype::F8_E4M3 {
                continue;
            }
            let module = name
                .strip_suffix(".weight")
                .with_context(|| format!("HF FP8 payload must be a weight: {name}"))?;
            ensure!(!config.excludes(module), "excluded module stores FP8 weight: {name}");
            ensure!(
                config.targets(module),
                "FP8 weight is outside configured targets: {name}"
            );
            ensure!(physical.shape.len() == 2, "HF FP8 weight must be rank two: {name}");
            let (rows, columns) = (physical.shape[0], physical.shape[1]);
            ensure!(
                rows > 0 && columns > 0,
                "HF FP8 weight dimensions must be positive: {name}"
            );
            let scale_name = format!("{module}{}", config.scale_suffix());
            let scales = self.tensor(&scale_name)?;
            let weight = if config.is_tensorwide() {
                ensure!(
                    scales.dtype == Dtype::F32 && matches!(scales.shape.as_slice(), [] | [1] | [1, 1]),
                    "HF tensorwide FP8 scale dtype/shape mismatch for {scale_name}"
                );
                HfFp8Weight {
                    format: QuantizedFormat::ScaledF8E4M3FN,
                    source: ValueSource::TensorFp8 {
                        payload: self.range(name)?,
                        scales: self.range(&scale_name)?,
                        bytes: QuantizedFormat::ScaledF8E4M3FN.bytes_for_shape(&physical.shape)?,
                    },
                }
            } else {
                let layout = if config.is_mxfp8() {
                    ensure!(
                        columns.is_multiple_of(32),
                        "MXFP8 weight columns must be multiples of 32: {name}"
                    );
                    ensure!(
                        scales.dtype == config.scale_file_dtype()? && scales.shape == [rows, columns / 32],
                        "MXFP8 scale dtype/shape mismatch for {scale_name}"
                    );
                    Fp8BlockLayout::new(rows, columns, Fp8Grid::Row32)?
                } else {
                    ensure!(
                        rows.is_multiple_of(128) && columns.is_multiple_of(128),
                        "HF block FP8 weight dimensions must be multiples of 128: {name}"
                    );
                    ensure!(
                        scales.dtype == config.scale_file_dtype()? && scales.shape == [rows / 128, columns / 128],
                        "HF FP8 scale dtype/shape mismatch for {scale_name}"
                    );
                    Fp8BlockLayout::new(rows, columns, Fp8Grid::Cell128)?
                };
                HfFp8Weight {
                    format: QuantizedFormat::BlockScaledF8E4M3FN(layout),
                    source: ValueSource::BlockFp8 {
                        payload: self.range(name)?,
                        scales: self.range(&scale_name)?,
                        scale_dtype: config.scale_dtype(),
                        header: layout.header()?,
                        scales_offset: layout.scale_offset()?,
                        bytes: layout.byte_len()?,
                    },
                }
            };
            weights.insert(name.clone(), weight);
        }
        let paired = HfFp8Source {
            config: config.clone(),
            weights,
        };
        for name in self.tensors.keys() {
            paired.validate_name(name)?;
        }
        ensure!(
            !paired.weights.is_empty(),
            "HF FP8 configuration has no supported FP8 weights"
        );
        self.hf_fp8 = Some(paired);
        Ok(self)
    }
    pub(crate) fn hf_fp8_weight(&self, name: &str) -> Option<&HfFp8Weight> {
        self.hf_fp8.as_ref()?.weights.get(name)
    }
    /// Logical encoding of a weight paired by `with_hf_fp8`. An unadapted
    /// physical FP8 payload has no such encoding, regardless of its shape.
    pub fn hf_fp8_encoding(&self, name: &str) -> Option<QuantizedFormat> {
        self.hf_fp8_weight(name).map(|weight| weight.format)
    }
    pub(crate) fn hf_fp8_config(&self) -> Option<&HfFp8Config> {
        Some(&self.hf_fp8.as_ref()?.config)
    }
    pub(crate) async fn read_value_at(
        &mut self,
        source: &ValueSource,
        destination: &mut Vec<u8>,
        offset: usize,
    ) -> Result<()> {
        match source {
            ValueSource::Contiguous(range) => self.read_owned_range_at(range, destination, offset).await,
            ValueSource::TensorFp8 { payload, scales, bytes } => {
                let end = offset.checked_add(*bytes).context("value destination overflow")?;
                ensure!(destination.len() >= end, "value destination range length mismatch");
                destination[offset..end].fill(0);
                self.read_owned_range_at(scales, destination, offset).await?;
                self.read_owned_range_at(payload, destination, offset + 16).await?;
                QuantizedFormat::ScaledF8E4M3FN.validate_header_bytes(&destination[offset..offset + 16])?;
                Ok(())
            }
            ValueSource::BlockFp8 {
                payload,
                scales,
                scale_dtype,
                header,
                scales_offset,
                bytes,
            } => {
                let end = offset.checked_add(*bytes).context("value destination overflow")?;
                ensure!(destination.len() >= end, "value destination range length mismatch");
                destination[offset..end].fill(0);
                destination[offset..offset + header.len()].copy_from_slice(header);
                self.read_owned_range_at(payload, destination, offset + header.len())
                    .await?;
                self.read_owned_range_at(scales, destination, offset + scales_offset)
                    .await?;
                if *scale_dtype == crate::DType::F8E8M0FNU {
                    expand_ue8m0_scales(&mut destination[offset + scales_offset..end])?;
                }
                Ok(())
            }
        }
    }
}

/// The first quarter contains stored UE8M0 bytes; the whole slice is their F32
/// destination. Reverse traversal preserves unread codes without a second buffer.
pub(crate) fn expand_ue8m0_scales(bytes: &mut [u8]) -> Result<()> {
    ensure!(bytes.len().is_multiple_of(4), "UE8M0 scale destination extent mismatch");
    for index in (0..bytes.len() / 4).rev() {
        let scale = clumsy_compute::F8E8M0FNU::from_bits(bytes[index]);
        ensure!(scale.is_finite(), "FP8 UE8M0 scale must be finite");
        bytes[4 * index..4 * index + 4].copy_from_slice(&scale.to_f32().to_le_bytes());
    }
    Ok(())
}
