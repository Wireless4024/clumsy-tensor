//! I/O policy for portable loaders and GPU byte transfers. Archive
//! `IoReport`s describe portable reads; byte transfers report actual routes
//! through `clumsy_runtime::transfer::TransferReport`.
//! Success means every requested byte is available; errors carry observed progress.
use alloc::{
    boxed::Box,
    string::String,
};

/// `Portable` restricts payload I/O to host memory. `Auto` lets a GPU
/// transfer select a compatible route before payload submission.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IoProvider {
    #[default]
    Auto,
    Portable,
}
impl IoProvider {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Portable => "portable",
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IoPolicy {
    #[default]
    Auto,
    Staged,
    /// Never substitute staging. Portable archive loaders reject this option;
    /// GPU transfers require a native file read or local fabric registration.
    /// This does not guarantee a copy-free path inside the provider.
    DirectRequired,
}
impl IoPolicy {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Staged => "staged",
            Self::DirectRequired => "direct-required",
        }
    }
}
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IoOptions {
    pub provider: IoProvider,
    pub policy: IoPolicy,
}
impl IoOptions {
    /// Validate for a portable-only consumer, before opening or reading files.
    pub fn validate(self) -> IoResult<()> {
        if self.policy == IoPolicy::DirectRequired {
            return Err(IoError::new(
                IoReport::new(self, 0),
                "no direct route has been qualified; direct-required cannot use staging",
            ));
        }
        Ok(())
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IoRoute {
    NotSubmitted,
    PortableHost,
}
impl IoRoute {
    pub const fn name(self) -> &'static str {
        match self {
            Self::NotSubmitted => "not-submitted",
            Self::PortableHost => "portable-host",
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IoReport {
    pub requested: IoOptions,
    pub provider: IoProvider,
    pub route: IoRoute,
    pub requested_bytes: u64,
    pub completed_bytes: u64,
    pub submitted: bool,
    /// File payload route and copies; fixed host I/O is still not GPU-direct I/O.
    pub io: clumsy_runtime::fs::IoStats,
    /// None before submission; every portable read reports `Some(false)`.
    pub direct: Option<bool>,
    pub reason: Option<&'static str>,
}
impl IoReport {
    pub fn new(requested: IoOptions, bytes: usize) -> Self {
        Self {
            requested,
            provider: requested.provider,
            route: IoRoute::NotSubmitted,
            requested_bytes: bytes as u64,
            completed_bytes: 0,
            submitted: false,
            io: clumsy_runtime::fs::IoStats::default(),
            direct: None,
            reason: None,
        }
    }
    pub fn portable(options: IoOptions, bytes: usize) -> Self {
        let mut report = Self::new(options, bytes);
        report.provider = IoProvider::Portable;
        report.route = IoRoute::PortableHost;
        report.direct = Some(false);
        if options.provider == IoProvider::Auto {
            report.reason = Some("portable baseline");
        }
        report
    }
    pub fn from_read<K, B>(options: IoOptions, read: &clumsy_runtime::fs::IoCompletion<K, B>) -> Self {
        let mut report = if read.submitted {
            Self::portable(options, read.requested_bytes)
        } else {
            Self::new(options, read.requested_bytes)
        };
        report.completed_bytes = read.completed_bytes as u64;
        report.submitted = read.submitted;
        report.io = read.io;
        report
    }
}
#[derive(Debug, thiserror::Error)]
#[error("file I/O: {message}; completed {completed}/{requested} bytes",completed=.report.completed_bytes,requested=.report.requested_bytes)]
pub struct IoError {
    pub report: Box<IoReport>,
    pub message: String,
}
impl IoError {
    pub fn new(report: IoReport, message: impl Into<String>) -> Self {
        Self {
            report: Box::new(report),
            message: message.into(),
        }
    }
}
pub type IoResult<T> = core::result::Result<T, IoError>;

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    use alloc::string::ToString;
    #[test]
    fn direct_required_is_rejected_before_submission() {
        for provider in [IoProvider::Auto, IoProvider::Portable] {
            let error = IoOptions {
                provider,
                policy: IoPolicy::DirectRequired,
            }
            .validate()
            .unwrap_err();
            assert!(!error.report.submitted);
            assert_eq!(error.report.route, IoRoute::NotSubmitted);
            assert_eq!(error.report.completed_bytes, 0);
            assert_eq!(
                error.to_string(),
                format!("file I/O: {}; completed 0/0 bytes", error.message)
            );
        }
        for provider in [IoProvider::Auto, IoProvider::Portable] {
            let options = IoOptions {
                provider,
                policy: IoPolicy::Staged,
            };
            options.validate().unwrap();
            let report = IoReport::portable(options, 8);
            assert_eq!(report.provider, IoProvider::Portable);
            assert_eq!(report.route, IoRoute::PortableHost);
            assert_eq!(report.direct, Some(false));
            assert_eq!(report.reason.is_some(), provider == IoProvider::Auto);
        }
    }
}
