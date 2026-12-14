//! Runtime-only file policy and bounded aggregate diagnostics; never serialized into weights.
use super::{
    Source,
    SourceArchive,
    SourceRange,
};
use crate::{
    IoOptions,
    IoPolicy,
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
use serde::Serialize;

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct SourceIoStats {
    pub requests: u64,
    pub requested_bytes: u64,
    pub completed_bytes: u64,
    pub errors: u64,
    pub portable_bytes: u64,
    pub last_provider: Option<&'static str>,
    pub last_route: Option<&'static str>,
    pub last_requested_policy: Option<&'static str>,
    pub last_direct: Option<bool>,
    pub last_reason: Option<&'static str>,
}
impl SourceIoStats {
    pub(super) fn record(&mut self, report: IoReport, failed: bool) {
        self.requests = self.requests.saturating_add(1);
        self.requested_bytes = self.requested_bytes.saturating_add(report.requested_bytes);
        self.completed_bytes = self.completed_bytes.saturating_add(report.completed_bytes);
        self.errors = self.errors.saturating_add(u64::from(failed));
        self.portable_bytes = self.portable_bytes.saturating_add(report.completed_bytes);
        self.last_provider = Some(report.provider.name());
        self.last_route = Some(report.route.name());
        self.last_requested_policy = Some(report.requested.policy.name());
        self.last_direct = report.direct;
        self.last_reason = report.reason;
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
    pub fn io_stats(&self) -> SourceIoStats {
        self.io_stats
    }
    /// Check source generations and route settings without reading payload or
    /// allocating a Tensor. Success is not a throughput guarantee; each actual
    /// read still validates generation/progress.
    #[cfg_attr(feature = "fastrace", fastrace::trace(name = "archive.prepare_io"))]
    pub async fn prepare_io(&mut self) -> Result<Vec<IoReport>> {
        let mut reports = Vec::with_capacity(self.sources.len());
        for source in &self.sources {
            reports.push(match source {
                Source::Bytes(_) => borrowed_report(self.io_options, 0),
                Source::File {
                    file, length, modified, ..
                } => {
                    check_generation(file, *length, *modified).await?;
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
pub(super) async fn check_generation(file: &File, length: u64, modified: Option<std::time::SystemTime>) -> Result<()> {
    let stat = file.metadata().await?;
    ensure!(
        stat.length == length && stat.modified == modified,
        "source generation changed after inventory validation"
    );
    Ok(())
}
/// Move only owned storage across the runtime boundary. On cancellation the
/// caller's slot is empty; the backend retains any buffer still accessed by I/O.
pub(super) async fn read_exact(
    file: &File,
    offset: u64,
    bytes: &mut Vec<u8>,
    length: usize,
    options: IoOptions,
) -> Result<IoReport> {
    read_exact_into(file, offset, bytes, 0..length, options, None).await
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
                if scratch.len() < bytes.len() {
                    scratch.try_reserve_exact(bytes.len() - scratch.len())?;
                }
                scratch.resize(bytes.len(), 0);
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
pub(super) async fn read(
    source: &mut Source<'_>,
    range: &SourceRange,
    mut destination: Destination<'_>,
    options: IoOptions,
) -> Result<IoReport> {
    match source {
        Source::Bytes(bytes) => {
            ensure!(
                options.policy != IoPolicy::DirectRequired,
                "direct-required policy cannot read borrowed source bytes"
            );
            destination
                .bytes_mut()
                .copy_from_slice(&bytes[range.offset as usize..range.offset as usize + range.length]);
            Ok(borrowed_report(options, range.length))
        }
        Source::File {
            file,
            length,
            modified,
            failed,
            ..
        } => {
            let report = IoReport::portable(options, range.length);
            if *failed {
                return Err(
                    IoError::new(report, "reader is failed; do not retry a partially completed request").into(),
                );
            }
            let target = destination.range();
            let buffer = destination.owned()?;
            let expected = Metadata {
                length: *length,
                modified: *modified,
                is_file: true,
            };
            let result = read_exact_into(file, range.offset, buffer, target, options, Some(expected)).await;
            let completed = match &result {
                Ok(report) => report.completed_bytes,
                Err(error) => failure_report(error, options, range.length).completed_bytes,
            };
            destination.publish(completed as usize);
            if result.is_err() {
                *failed = true;
            }
            result
        }
    }
}

#[cfg(test)]
mod tests;
