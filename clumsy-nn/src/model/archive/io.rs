//! Runtime-only file policy and bounded aggregate diagnostics; never serialized into weights.
use super::{
    ArchiveReadStats,
    Source,
    SourceArchive,
};
use crate::{
    IoOptions,
    IoProvider,
    Result,
};
use anyhow::ensure;
use clumsy_runtime::{
    IoBufMut,
    fs::{
        File,
        Metadata,
        OpenOptions,
        ReadRequest,
    },
};
use clumsy_tensor::file_io::{
    IoError,
    IoReport,
    IoRoute,
};
use std::cell::Cell;

impl ArchiveReadStats {
    // Charge before yielding: cancellation must not reopen policy selection.
    fn request(&mut self, bytes: u64) {
        self.requests = self.requests.saturating_add(1);
        self.requested_bytes = self.requested_bytes.saturating_add(bytes);
    }
    fn complete(&mut self, report: IoReport, failed: bool) {
        self.payload_bytes = self.payload_bytes.saturating_add(report.completed_bytes);
        self.errors = self.errors.saturating_add(u64::from(failed));
        self.last_provider = Some(report.provider.name());
        self.last_route = Some(report.route.name());
        self.last_requested_policy = Some(report.requested.policy.name());
        self.last_direct = report.direct;
        self.last_reason = report.reason;
    }
    pub(super) fn record(&mut self, report: IoReport, failed: bool) {
        self.request(report.requested_bytes);
        self.complete(report, failed);
    }
}
impl SourceArchive<'_> {
    /// Explicit file-I/O policy only. Reading weights never discovers policy
    /// in headers or adjacent files. Every route is portable staging.
    /// Select before reading payload; headers always use the ordinary parser path.
    pub fn with_io_options(mut self, options: IoOptions) -> Result<Self> {
        ensure!(
            !self.io_prepared && self.stats.requested_bytes == 0,
            "select I/O policy before preparing sources or reading payload"
        );
        options.validate()?;
        self.io_options = options;
        Ok(self)
    }
    pub fn io_options(&self) -> IoOptions {
        self.io_options
    }
    /// Check source generations and route settings without reading payload or
    /// allocating a Tensor. Success is not a throughput guarantee; each actual
    /// read still validates generation/progress.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.prepare_io"))]
    pub async fn prepare_io(&mut self) -> Result<Vec<IoReport>> {
        let mut reports = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            reports.push(match source {
                Source::Bytes { .. } => borrowed_report(self.io_options, 0),
                Source::File { file, stat, .. } => {
                    check_generation(file, *stat).await?;
                    IoReport::portable(self.io_options, 0)
                }
            });
        }
        self.io_prepared |= self.sources.iter().any(|source| matches!(source, Source::File { .. }));
        Ok(reports)
    }
}
pub(super) fn failure_report(error: &anyhow::Error, options: IoOptions, bytes: usize) -> IoReport {
    let mut report = error
        .downcast_ref::<IoError>()
        .map_or_else(|| IoReport::new(options, bytes), |error| *error.report);
    report.requested_bytes = bytes as u64;
    report
}
pub(super) fn borrowed_report(options: IoOptions, bytes: usize) -> IoReport {
    let mut report = IoReport::new(options, bytes);
    report.provider = IoProvider::Portable;
    report.route = IoRoute::PortableHost;
    report.direct = Some(false);
    report.completed_bytes = bytes as u64;
    report.reason = Some("borrowed immutable source bytes");
    report
}
pub(super) async fn open(path: &std::path::Path) -> Result<File> {
    // Parsing and placement retain this same key and its backend-selected limit.
    let mut options = OpenOptions::new();
    options.read(true);
    Ok(options.open(path).await?)
}
pub(super) async fn check_generation(file: &File, expected: Metadata) -> Result<()> {
    ensure!(
        file.metadata().await? == expected,
        "source generation changed after inventory validation"
    );
    Ok(())
}
/// Move only owned storage across the runtime boundary. On cancellation the
/// caller's slot is empty; the backend retains any buffer still accessed by I/O.
pub(super) fn read_exact(
    file: &File,
    offset: u64,
    bytes: &mut Vec<u8>,
    length: usize,
    options: IoOptions,
) -> impl Future<Output = Result<IoReport>> {
    read_exact_into(file, offset, bytes, 0..length, options, None)
}
async fn read_exact_into(
    file: &File,
    offset: u64,
    bytes: &mut Vec<u8>,
    destination: core::ops::Range<usize>,
    options: IoOptions,
    expected: Option<Metadata>,
) -> Result<IoReport> {
    let mut request = ReadRequest::new((), file.clone(), offset, std::mem::take(bytes).slice_mut(destination));
    request.expected = expected;
    let read = request.read().await;
    let report = IoReport::from_read(options, &read);
    *bytes = read.buffer.into_inner();
    read.result.map_err(|error| IoError::new(report, error.to_string()))?;
    Ok(report)
}
/// Resident loading already owns the archive scratch; public range reads borrow
/// caller storage and only need owned staging when the selected backend can yield.
pub(super) enum Destination<'a> {
    Owned(&'a mut Vec<u8>, core::ops::Range<usize>),
    Borrowed(&'a mut [u8], &'a mut Vec<u8>),
}
impl Destination<'_> {
    fn bytes_mut(&mut self) -> &mut [u8] {
        match self {
            Self::Owned(bytes, range) => &mut bytes[range.clone()],
            Self::Borrowed(bytes, _) => bytes,
        }
    }
    fn range(&self) -> core::ops::Range<usize> {
        match self {
            Self::Owned(_, range) => range.clone(),
            Self::Borrowed(bytes, _) => 0..bytes.len(),
        }
    }
    fn owned(&mut self) -> Result<&mut Vec<u8>> {
        match self {
            Self::Owned(bytes, _) => Ok(bytes),
            Self::Borrowed(bytes, scratch) => {
                resize_scratch(scratch, bytes.len())?;
                Ok(scratch)
            }
        }
    }
    fn publish(&mut self, completed: usize) {
        if let Self::Borrowed(bytes, scratch) = self {
            bytes[..completed].copy_from_slice(&scratch[..completed]);
        }
    }
}
pub(crate) fn resize_scratch(scratch: &mut Vec<u8>, length: usize) -> Result<()> {
    if scratch.len() < length {
        scratch.try_reserve_exact(length - scratch.len())?;
    }
    scratch.resize(length, 0);
    Ok(())
}

impl Source<'_> {
    /// Borrow immutable memory directly. File reads stage in caller-owned scratch.
    pub(super) async fn bytes<'s>(
        &'s self,
        offset: u64,
        length: usize,
        scratch: &'s mut Vec<u8>,
        options: IoOptions,
        stats: &Cell<ArchiveReadStats>,
    ) -> Result<&'s [u8]> {
        if let Self::Bytes { bytes, .. } = self {
            let mut current = stats.get();
            current.record(borrowed_report(options, length), false);
            stats.set(current);
            return Ok(&bytes[offset as usize..offset as usize + length]);
        }
        resize_scratch(scratch, length)?;
        self.read(offset, Destination::Owned(scratch, 0..length), options, stats)
            .await?;
        Ok(scratch)
    }

    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.read"))]
    pub(super) async fn read(
        &self,
        offset: u64,
        mut destination: Destination<'_>,
        options: IoOptions,
        stats: &Cell<ArchiveReadStats>,
    ) -> Result<()> {
        let bytes = destination.range().len();
        let mut current = stats.get();
        current.request(bytes as u64);
        stats.set(current);
        let result = self.read_into(offset, &mut destination, options).await;
        let report = match &result {
            Ok(report) => *report,
            Err(error) => failure_report(error, options, bytes),
        };
        // Independent direct GGUF reads may have finished while this one yielded.
        let mut current = stats.get();
        current.complete(report, result.is_err());
        stats.set(current);
        if matches!(self, Self::File { .. }) {
            destination.publish(report.completed_bytes as usize);
        }
        result.map(|_| ())
    }

    async fn read_into(&self, offset: u64, destination: &mut Destination<'_>, options: IoOptions) -> Result<IoReport> {
        let target = destination.range();
        let bytes_len = target.len();
        match self {
            Source::Bytes { bytes, .. } => {
                destination
                    .bytes_mut()
                    .copy_from_slice(&bytes[offset as usize..offset as usize + bytes_len]);
                Ok(borrowed_report(options, bytes_len))
            }
            Source::File { file, stat, failed, .. } => {
                let report = IoReport::portable(options, bytes_len);
                if failed.get() {
                    return Err(
                        IoError::new(report, "reader is failed; do not retry a partially completed request").into(),
                    );
                }
                let buffer = destination.owned()?;
                let result = read_exact_into(file, offset, buffer, target, options, Some(*stat)).await;
                if result.is_err() {
                    failed.set(true);
                }
                result
            }
        }
    }
}

#[cfg(test)]
mod tests;
