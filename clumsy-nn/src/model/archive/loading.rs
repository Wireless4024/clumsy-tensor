//! Placement reuses the file keys retained by archive inventory validation.
use super::{
    Source,
    SourceArchive,
    SourceRange,
    ValueSource,
};
use crate::{
    IoPolicy,
    Result,
};
use anyhow::{
    Context,
    ensure,
};
use clumsy_runtime::fs::Metadata;
use clumsy_tensor::{
    FileRange,
    Fp8FileRegion,
    StorageFormat,
    file_io::IoReport,
};

impl SourceArchive<'_> {
    /// Whether the retained source supports the reusable asynchronous file loader.
    /// Borrowed bytes keep their existing import path. This checks
    /// policy/ownership without reading payload.
    pub fn supports_async_loading(&self) -> bool {
        self.validate_loading().is_ok()
    }
    pub(crate) fn validate_loading(&self) -> Result<()> {
        ensure!(
            self.io_options.policy != IoPolicy::DirectRequired,
            "asynchronous model loading stages through host buffers; direct-required policy is rejected"
        );
        ensure!(
            self.is_file_backed(),
            "asynchronous model loading requires file-backed shards; use resident loading for borrowed bytes"
        );
        Ok(())
    }
    pub(crate) fn loading_range(
        &self,
        range: &SourceRange,
        destination: usize,
        format: StorageFormat,
    ) -> Result<FileRange> {
        ensure!(
            std::rc::Rc::ptr_eq(&self.owner, &range.owner),
            "range belongs to another source generation"
        );
        let Source::File {
            file, length, modified, ..
        } = &self.sources[range.shard]
        else {
            anyhow::bail!("loading requires a file-backed shard");
        };
        Ok(FileRange {
            file: file.clone(),
            expected: Metadata {
                length: *length,
                modified: *modified,
                is_file: true,
            },
            offset: range.offset,
            destination: destination
                ..destination
                    .checked_add(range.length)
                    .context("loading destination overflow")?,
            format,
        })
    }
    pub(crate) fn record_loading_read(&mut self, report: IoReport, failed: bool) {
        self.stats.requested_bytes = self.stats.requested_bytes.saturating_add(report.requested_bytes);
        self.stats.payload_bytes = self.stats.payload_bytes.saturating_add(report.completed_bytes);
        self.io_stats.record(report, failed);
    }
    pub(crate) fn loading_value(
        &self,
        source: &ValueSource,
        format: clumsy_tensor::StorageFormat,
        destination: usize,
    ) -> Result<(Vec<FileRange>, Vec<Fp8FileRegion>)> {
        match source {
            ValueSource::Contiguous(range) => Ok((vec![self.loading_range(range, destination, format)?], Vec::new())),
            ValueSource::TensorFp8 { payload, scales, bytes } => {
                let encoding = clumsy_tensor::QuantizedFormat::ScaledF8E4M3FN;
                ensure!(
                    format == StorageFormat::Encoded(encoding)
                        && scales.len() == 4
                        && *bytes == encoding.bytes_for_shape(&[payload.len()])?,
                    "compound FP8 source and native layout disagree"
                );
                destination
                    .checked_add(*bytes)
                    .context("FP8 loading destination overflow")?;
                Ok((
                    vec![
                        self.loading_range(scales, destination, StorageFormat::Dense(crate::DType::F32))?,
                        self.loading_range(
                            payload,
                            destination + encoding.header_bytes(),
                            StorageFormat::Dense(crate::DType::F8E4M3FN),
                        )?,
                    ],
                    vec![Fp8FileRegion::Tensor {
                        offset: destination,
                        values: payload.len(),
                    }],
                ))
            }
            ValueSource::BlockFp8 {
                payload,
                scales,
                scale_dtype,
                header,
                scales_offset,
                bytes,
            } => {
                let StorageFormat::Encoded(clumsy_tensor::QuantizedFormat::BlockScaledF8E4M3FN(layout)) = format else {
                    anyhow::bail!("compound FP8 source requires block-scaled FP8 format");
                };
                ensure!(
                    payload.len() == layout.values()?
                        && matches!(scale_dtype, crate::DType::F32 | crate::DType::F8E8M0FNU)
                        && scales.len() == layout.scale_count()? * scale_dtype.size_in_bytes()
                        && *scales_offset == layout.scale_offset()?
                        && *bytes == layout.byte_len()?
                        && *header == layout.header()?,
                    "compound FP8 source and native layout disagree"
                );
                destination
                    .checked_add(*bytes)
                    .context("FP8 loading destination overflow")?;
                Ok((
                    vec![
                        self.loading_range(
                            payload,
                            destination + header.len(),
                            StorageFormat::Dense(crate::DType::F8E4M3FN),
                        )?,
                        self.loading_range(scales, destination + scales_offset, StorageFormat::Dense(*scale_dtype))?,
                    ],
                    vec![Fp8FileRegion::Block {
                        offset: destination,
                        layout,
                    }],
                ))
            }
        }
    }
}
