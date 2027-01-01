//! Streaming export preserves raw records independently of summary admission.

use std::{
    boxed::Box,
    fmt,
    io::{
        self,
        BufWriter,
        Write,
    },
    path::PathBuf,
    string::{
        String,
        ToString,
    },
    writeln,
};

use clumsy_gpu_driver::profiling::Attachment;
use fastrace::collector::{
    EventRecord,
    SpanContext,
    SpanRecord,
};
use serde::{
    Serialize,
    Serializer,
    ser::{
        SerializeSeq,
        SerializeStruct,
    },
};

const BUFFER_BYTES: usize = 64 * 1024;

/// Cumulative status of an explicitly configured raw JSON Lines file.
///
/// Counters saturate. A failed batch may have a partial prefix in the file, so
/// the entire batch is affected rather than claimed as successfully written.
/// Further batches are skipped by this sink; aggregation and other reporters
/// continue. Completed writes are flushed to the OS, without fsync guarantees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceFileStatus {
    pub path: PathBuf,
    /// Records in batches whose writes and final buffer flush succeeded.
    pub records_written: u64,
    /// Records in the first failed batch, including any unattempted remainder.
    pub records_affected: u64,
    /// Records received after the first failure disabled further file writes.
    pub records_skipped: u64,
    /// The first write/flush error. A failed final line can be incomplete.
    pub error: Option<String>,
}

pub(super) struct JsonFile {
    writer: Option<BufWriter<Box<dyn Write + Send>>>,
    detail: Attachment,
    status: TraceFileStatus,
}

impl fmt::Debug for JsonFile {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("JsonFile")
            .field("status", &self.status)
            .finish()
    }
}

impl JsonFile {
    pub(super) fn new(path: PathBuf, writer: impl Write + Send + 'static) -> Self {
        Self {
            writer: Some(BufWriter::with_capacity(BUFFER_BYTES, Box::new(writer))),
            detail: Attachment::default(),
            status: TraceFileStatus {
                path,
                records_written: 0,
                records_affected: 0,
                records_skipped: 0,
                error: None,
            },
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.writer.is_some()
    }

    pub(super) fn status(&self) -> TraceFileStatus {
        self.status.clone()
    }

    pub(super) fn report(&mut self, spans: &mut [SpanRecord]) {
        let count = u64::try_from(spans.len()).unwrap_or(u64::MAX);
        let Some(writer) = self.writer.as_mut() else {
            self.status.records_skipped = self.status.records_skipped.saturating_add(count);
            return;
        };
        match write_batch(writer, spans, &mut self.detail, &self.status.path) {
            Ok(()) => {
                self.status.records_written = self.status.records_written.saturating_add(count);
            }
            Err(error) => {
                // BufWriter's destructor normally retries buffered writes. Take
                // it apart so disabling this sink discards its remaining bytes.
                if let Some(writer) = self.writer.take() {
                    let _ = writer.into_parts();
                }
                self.status.records_affected = self.status.records_affected.saturating_add(count);
                self.status.error = Some(error.to_string());
                // This reporter must not recursively emit log/fastrace events,
                // and a broken stderr must not panic on the collector thread.
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "Clumsy trace file {} disabled after a write error: {error}",
                    self.status.path.display(),
                );
            }
        }
    }
}

fn write_batch(
    writer: &mut impl Write,
    spans: &mut [SpanRecord],
    detail: &mut Attachment,
    path: &std::path::Path,
) -> io::Result<()> {
    for span in spans {
        detail
            .with_detail(path, span, |span| serde_json::to_writer(&mut *writer, &RawSpan(span)))
            .map_err(|error| io::Error::new(error.io_error_kind().unwrap_or(io::ErrorKind::Other), error))?;
        writer.write_all(b"\n")?;
    }
    writer.flush()
}

struct TraceId(u128);
impl Serialize for TraceId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("{:032x}", self.0))
    }
}

struct SpanId(u64);
impl Serialize for SpanId {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(&format_args!("{:016x}", self.0))
    }
}

struct RawSpan<'a>(&'a SpanRecord);
impl Serialize for RawSpan<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let span = self.0;
        let mut record = serializer.serialize_struct("SpanRecord", 9)?;
        record.serialize_field("trace_id", &TraceId(span.trace_id.0))?;
        record.serialize_field("span_id", &SpanId(span.span_id.0))?;
        record.serialize_field("parent_id", &SpanId(span.parent_id.0))?;
        record.serialize_field("begin_time_unix_ns", &span.begin_time_unix_ns)?;
        record.serialize_field("duration_ns", &span.duration_ns)?;
        record.serialize_field("name", span.name.as_ref())?;
        record.serialize_field("properties", &span.properties)?;
        record.serialize_field("events", &Events(&span.events))?;
        record.serialize_field("links", &Links(&span.links))?;
        record.end()
    }
}

struct Events<'a>(&'a [EventRecord]);
impl Serialize for Events<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut events = serializer.serialize_seq(Some(self.0.len()))?;
        for event in self.0 {
            events.serialize_element(&RawEvent(event))?;
        }
        events.end()
    }
}

struct RawEvent<'a>(&'a EventRecord);
impl Serialize for RawEvent<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let event = self.0;
        let mut record = serializer.serialize_struct("EventRecord", 3)?;
        record.serialize_field("name", event.name.as_ref())?;
        record.serialize_field("timestamp_unix_ns", &event.timestamp_unix_ns)?;
        record.serialize_field("properties", &event.properties)?;
        record.end()
    }
}

struct Links<'a>(&'a [SpanContext]);
impl Serialize for Links<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut links = serializer.serialize_seq(Some(self.0.len()))?;
        for link in self.0 {
            links.serialize_element(&RawLink(link))?;
        }
        links.end()
    }
}

struct RawLink<'a>(&'a SpanContext);
impl Serialize for RawLink<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let link = self.0;
        let mut record = serializer.serialize_struct("SpanContext", 3)?;
        record.serialize_field("trace_id", &TraceId(link.trace_id.0))?;
        record.serialize_field("span_id", &SpanId(link.span_id.0))?;
        record.serialize_field("sampled", &link.sampled)?;
        record.end()
    }
}

#[cfg(test)]
mod tests;
