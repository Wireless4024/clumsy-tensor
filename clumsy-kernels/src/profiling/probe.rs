//! Bounded summaries and optional raw export of owned fastrace records.

use std::{
    collections::BTreeMap,
    ffi::OsString,
    fs::OpenOptions,
    io,
    path::Path,
    string::String,
    sync::{
        Arc,
        Mutex,
    },
    vec::Vec,
};

use clumsy_gpu_driver::profiling::record;
use fastrace::collector::{
    Reporter,
    SpanRecord,
};

mod json;
use json::JsonFile;
pub use json::TraceFileStatus;

/// Optional JSON Lines output path read by TraceProbe::from_env.
pub const TRACE_FILE_ENV: &str = "CLUMSY_TRACE_FILE";

/// Maximum UTF-8 byte length of each retained group identity field.
///
/// Oversized fields reject a sample instead of truncating distinct identities
/// into the same group. Together with the group limit this bounds retained data.
pub const MAX_TRACE_KEY_BYTES: usize = 256;

/// An application-owned, bounded aggregate of reported host and GPU durations.
///
/// Clones share the same state. Install a clone as a fastrace reporter to collect
/// summaries alone, or use TraceProbe::reporter to also forward original records
/// to a console reporter or exporter. Libraries do not install this globally.
///
/// Records are aggregated when received, without retaining trace IDs or waiting
/// for parents. A child reported after its root has finished is a normal sample.
/// Snapshots describe records received so far; they neither poll native events
/// nor flush fastrace. Aggregation visits each supplied record once; optional
/// file output streams the same batch without retaining its records.
#[derive(Clone, Debug)]
pub struct TraceProbe {
    state: Arc<Mutex<ProbeState>>,
    file: Arc<Mutex<Option<JsonFile>>>,
}

impl TraceProbe {
    /// Keep at most max_groups distinct host and GPU groups combined.
    ///
    /// Groups are admitted in reporting order, with a record's host group before
    /// its GPU group. Once full, existing groups continue accumulating while new
    /// groups are counted as drops. Zero retains only aggregate accounting.
    /// This constructor does not read the environment or open a trace file.
    pub fn new(max_groups: usize) -> Self {
        Self {
            state: Arc::new(Mutex::new(ProbeState {
                max_groups,
                host: BTreeMap::new(),
                gpu: BTreeMap::new(),
                stats: TraceProbeStats::default(),
            })),
            file: Arc::new(Mutex::new(None)),
        }
    }

    /// Construct a probe and optionally export every raw record as JSON Lines.
    ///
    /// CLUMSY_TRACE_FILE is read once. An absent variable disables file output;
    /// an empty value is InvalidInput. The path must be new and its parent must
    /// exist. Opening errors are returned before a reporter can be installed.
    /// This method does not install the probe or enable fastrace collection.
    pub fn from_env(max_groups: usize) -> io::Result<Self> {
        Self::new(max_groups).with_env_value(std::env::var_os(TRACE_FILE_ENV))
    }

    fn with_env_value(self, value: Option<OsString>) -> io::Result<Self> {
        match value {
            None => Ok(self),
            Some(path) if path.is_empty() => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                std::format!("{TRACE_FILE_ENV} must name a new file; remove the variable to disable output"),
            )),
            Some(path) => self.with_json_file(Path::new(&path)),
        }
    }

    /// Export all received records to a newly created JSON Lines file.
    ///
    /// Existing paths are never overwritten. A probe can configure one file,
    /// shared by all its clones; configuring it again is AlreadyExists. Group
    /// limits affect summaries only and never filter raw records from the file.
    /// A bounded buffer is flushed after each batch, without fsync. File I/O
    /// runs on the reporter thread after releasing the aggregate-state lock.
    /// The first write error disables this sink and is available in file_status.
    /// Native intervals also link to a new `.gpu` file beside the JSONL. A
    /// failure of that optional index sets `gpu.detail=unavailable` on the
    /// line without disabling JSON or affecting downstream reporters.
    pub fn with_json_file(self, path: impl AsRef<Path>) -> io::Result<Self> {
        let path = path.as_ref();
        if path.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "trace file path must not be empty",
            ));
        }
        let mut output = self.file.lock().unwrap_or_else(|error| error.into_inner());
        if output.is_some() {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "this probe already has a trace file",
            ));
        }
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|error| {
                io::Error::new(
                    error.kind(),
                    std::format!("create trace file {}: {error}", path.display()),
                )
            })?;
        *output = Some(JsonFile::new(path.to_path_buf(), file));
        drop(output);
        Ok(self)
    }

    /// Whether a file was configured and has not failed during writing.
    pub fn file_enabled(&self) -> bool {
        self.file
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .as_ref()
            .is_some_and(JsonFile::enabled)
    }

    /// Copy file accounting, retaining the first error after output is disabled.
    ///
    /// None means no file was configured. This status describes writes accepted
    /// and flushed to the operating system, not durable storage synchronization.
    pub fn file_status(&self) -> Option<TraceFileStatus> {
        self.file
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .as_ref()
            .map(JsonFile::status)
    }

    /// Aggregate each batch, then forward it unchanged to the supplied reporter.
    ///
    /// The wrapper releases its aggregation lock before calling the reporter.
    /// The supplied reporter remains responsible for its own I/O and latency.
    pub fn reporter<R: Reporter>(&self, inner: R) -> TraceProbeReporter<R> {
        TraceProbeReporter {
            probe: self.clone(),
            inner,
        }
    }

    /// Copy the current summaries in stable lexical group order.
    pub fn snapshot(&self) -> TraceSnapshot {
        let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
        TraceSnapshot {
            max_groups: state.max_groups,
            host: state
                .host
                .iter()
                .map(|(name, duration)| HostSpanSummary {
                    name: name.clone(),
                    count: duration.count,
                    total_ns: duration.total_ns,
                    max_ns: duration.max_ns,
                })
                .collect(),
            gpu: state
                .gpu
                .iter()
                .map(|(key, duration)| GpuSpanSummary {
                    backend: key.backend.clone(),
                    device: key.device.clone(),
                    owner: key.owner.clone(),
                    stream: key.stream.clone(),
                    operation: key.operation.clone(),
                    kind: key.kind.clone(),
                    count: duration.count,
                    total_ns: duration.total_ns,
                    max_ns: duration.max_ns,
                })
                .collect(),
            stats: state.stats,
        }
    }

    fn record_batch(&self, spans: &mut [SpanRecord]) {
        {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            increment(&mut state.stats.batches);
            if spans.is_empty() {
                increment(&mut state.stats.empty_batches);
            }
            for span in spans.iter() {
                increment(&mut state.stats.records);
                state.record_host(span.name.as_ref(), span.duration_ns);
                state.record_gpu(span);
            }
        }
        if let Some(file) = self.file.lock().unwrap_or_else(|error| error.into_inner()).as_mut() {
            file.report(spans);
        }
    }
}

impl Reporter for TraceProbe {
    fn report(&mut self, mut spans: Vec<SpanRecord>) {
        self.record_batch(&mut spans);
    }
}

/// A reporter that adds bounded summaries before forwarding the original batch.
#[derive(Debug)]
pub struct TraceProbeReporter<R> {
    probe: TraceProbe,
    inner: R,
}

impl<R: Reporter> Reporter for TraceProbeReporter<R> {
    fn report(&mut self, mut spans: Vec<SpanRecord>) {
        self.probe.record_batch(&mut spans);
        self.inner.report(spans);
    }
}

/// An owned view of the records observed so far, with no native GPU resources.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TraceSnapshot {
    /// Combined upper bound on the number of host and GPU rows.
    pub max_groups: usize,
    /// Host lifetimes, grouped by span name, including GPU completion lifetimes.
    pub host: Vec<HostSpanSummary>,
    /// Native event durations, grouped by GPU identity and operation.
    pub gpu: Vec<GpuSpanSummary>,
    /// Accounting for received, accepted, rejected, and erroneous measurements.
    pub stats: TraceProbeStats,
}

/// Reported host lifetimes for one span name.
///
/// These durations can include waiting and delayed completion observation. GPU
/// completion host lifetimes are not native GPU execution measurements. The
/// arithmetic mean in nanoseconds is total_ns divided by count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostSpanSummary {
    pub name: String,
    pub count: u64,
    pub total_ns: u128,
    pub max_ns: u64,
}

/// Native GPU durations parsed exclusively from the gpu.elapsed_ns property.
///
/// Optional identity fields remain absent when the producer omits them. Operation
/// falls back to the span name. Owner and stream identities are process-local.
/// The arithmetic mean in nanoseconds is total_ns divided by count.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuSpanSummary {
    pub backend: Option<String>,
    pub device: Option<String>,
    pub owner: Option<String>,
    pub stream: Option<String>,
    pub operation: String,
    pub kind: Option<String>,
    pub count: u64,
    pub total_ns: u128,
    pub max_ns: u64,
}

/// Cumulative reporter accounting. All counters saturate on overflow.
///
/// Host and GPU drops count valid samples excluded by capacity or oversized
/// identity fields; the two reason counters count those same dropped samples.
/// GPU errors and missing/invalid values are separate from capacity drops. Native
/// events skipped before reporting are available through the driver's stats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TraceProbeStats {
    pub batches: u64,
    pub empty_batches: u64,
    pub records: u64,
    pub host_samples: u64,
    pub gpu_samples: u64,
    pub host_dropped: u64,
    pub gpu_dropped: u64,
    pub capacity_drops: u64,
    pub oversized_key_drops: u64,
    /// Records explicitly marked gpu.status=error, even if elapsed is absent.
    pub gpu_errors: u64,
    /// GPU completion records without elapsed and without an explicit error.
    pub gpu_missing_elapsed: u64,
    /// Duplicate, non-decimal, overlong (more than 20 digits), or out-of-range values.
    pub gpu_invalid_elapsed: u64,
}

#[derive(Debug)]
struct ProbeState {
    max_groups: usize,
    host: BTreeMap<String, DurationSummary>,
    gpu: BTreeMap<GpuKey, DurationSummary>,
    stats: TraceProbeStats,
}

impl ProbeState {
    fn at_capacity(&self) -> bool {
        self.host.len().saturating_add(self.gpu.len()) >= self.max_groups
    }

    fn record_host(&mut self, name: &str, duration_ns: u64) {
        if name.len() > MAX_TRACE_KEY_BYTES {
            increment(&mut self.stats.host_dropped);
            increment(&mut self.stats.oversized_key_drops);
            return;
        }
        if let Some(duration) = self.host.get_mut(name) {
            duration.add(duration_ns);
        } else if self.at_capacity() {
            increment(&mut self.stats.host_dropped);
            increment(&mut self.stats.capacity_drops);
            return;
        } else {
            self.host.insert(String::from(name), DurationSummary::new(duration_ns));
        }
        increment(&mut self.stats.host_samples);
    }

    fn record_gpu(&mut self, span: &SpanRecord) {
        let properties = GpuProperties::read(span);
        if span.name.as_ref() != record::COMPLETION && properties.elapsed.is_none() && properties.status.is_none() {
            return;
        }
        if properties.status == Some("error") {
            increment(&mut self.stats.gpu_errors);
            return;
        }
        let Some(elapsed) = properties.elapsed else {
            increment(&mut self.stats.gpu_missing_elapsed);
            return;
        };
        let duration_ns = if !properties.duplicate_elapsed
            && !elapsed.is_empty()
            && elapsed.len() <= 20
            && elapsed.bytes().all(|byte| byte.is_ascii_digit())
        {
            elapsed.parse::<u64>().ok()
        } else {
            None
        };
        let Some(duration_ns) = duration_ns else {
            increment(&mut self.stats.gpu_invalid_elapsed);
            return;
        };
        let Some(key) = properties.key(span.name.as_ref()) else {
            increment(&mut self.stats.gpu_dropped);
            increment(&mut self.stats.oversized_key_drops);
            return;
        };
        if let Some(duration) = self.gpu.get_mut(&key) {
            duration.add(duration_ns);
        } else if self.at_capacity() {
            increment(&mut self.stats.gpu_dropped);
            increment(&mut self.stats.capacity_drops);
            return;
        } else {
            self.gpu.insert(key, DurationSummary::new(duration_ns));
        }
        increment(&mut self.stats.gpu_samples);
    }
}

#[derive(Debug, Default)]
struct DurationSummary {
    count: u64,
    total_ns: u128,
    max_ns: u64,
}

impl DurationSummary {
    fn new(duration_ns: u64) -> Self {
        let mut summary = Self::default();
        summary.add(duration_ns);
        summary
    }

    fn add(&mut self, duration_ns: u64) {
        increment(&mut self.count);
        self.total_ns = self.total_ns.saturating_add(u128::from(duration_ns));
        self.max_ns = self.max_ns.max(duration_ns);
    }
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GpuKey {
    backend: Option<String>,
    device: Option<String>,
    owner: Option<String>,
    stream: Option<String>,
    operation: String,
    kind: Option<String>,
}

#[derive(Default)]
struct GpuProperties<'a> {
    backend: Option<&'a str>,
    device: Option<&'a str>,
    owner: Option<&'a str>,
    stream: Option<&'a str>,
    operation: Option<&'a str>,
    kind: Option<&'a str>,
    status: Option<&'a str>,
    elapsed: Option<&'a str>,
    duplicate_elapsed: bool,
}

impl<'a> GpuProperties<'a> {
    fn read(span: &'a SpanRecord) -> Self {
        let mut properties = Self::default();
        for (key, value) in &span.properties {
            let value = value.as_ref();
            match key.as_ref() {
                record::BACKEND => properties.backend = Some(value),
                record::DEVICE => properties.device = Some(value),
                record::OWNER => properties.owner = Some(value),
                record::STREAM => properties.stream = Some(value),
                record::OPERATION => properties.operation = Some(value),
                record::KIND => properties.kind = Some(value),
                record::STATUS => properties.status = Some(value),
                record::ELAPSED_NS => {
                    properties.duplicate_elapsed |= properties.elapsed.replace(value).is_some();
                }
                _ => {}
            }
        }
        properties
    }

    fn key(&self, span_name: &str) -> Option<GpuKey> {
        let operation = self.operation.unwrap_or(span_name);
        if [
            self.backend,
            self.device,
            self.owner,
            self.stream,
            Some(operation),
            self.kind,
        ]
        .into_iter()
        .flatten()
        .any(|value| value.len() > MAX_TRACE_KEY_BYTES)
        {
            return None;
        }
        Some(GpuKey {
            backend: self.backend.map(String::from),
            device: self.device.map(String::from),
            owner: self.owner.map(String::from),
            stream: self.stream.map(String::from),
            operation: String::from(operation),
            kind: self.kind.map(String::from),
        })
    }
}

fn increment(counter: &mut u64) {
    *counter = counter.saturating_add(1);
}

#[cfg(test)]
mod tests;
