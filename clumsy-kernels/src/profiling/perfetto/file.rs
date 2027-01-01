//! The two JSONL reporters use the same wire record, including hex IDs and
//! ordered (possibly duplicate) property pairs. Reconstitute the live input.
use super::{
    Process,
    Recording,
};
use fastrace::collector::{
    EventRecord,
    SpanContext,
    SpanId,
    SpanRecord,
    TraceId,
};
use serde::Deserialize;
use std::{
    borrow::Cow,
    fs::{
        self,
        File,
    },
    io::{
        self,
        BufRead,
        BufReader,
        BufWriter,
        Write,
    },
    path::Path,
};

impl Recording {
    /// Read a TraceProbe file or all `.jsonl` files in one gang directory.
    /// Each file is one process. Native timestamps, IDs and sampled metrics are
    /// inline: the optional `.gpu` index is not required or opened.
    pub fn read(input: impl AsRef<Path>) -> io::Result<Self> {
        let input = input.as_ref();
        let mut files = Vec::new();
        if input.is_dir() {
            for entry in fs::read_dir(input)? {
                let path = entry?.path();
                if path.extension().is_some_and(|ext| ext == "jsonl") && path.is_file() {
                    files.push(path);
                }
            }
            if files.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "no .jsonl files in gang directory",
                ));
            }
            files.sort_unstable();
        } else {
            files.push(input.to_path_buf());
        }
        let processes = files.iter().map(|path| read_process(path)).collect::<io::Result<_>>()?;
        Ok(Self { processes })
    }

    /// Create a new native Perfetto file. Existing files, including the input,
    /// are never overwritten.
    pub fn write_file(&self, output: impl AsRef<Path>) -> io::Result<()> {
        let mut file = BufWriter::new(File::create_new(output)?);
        self.write_to(&mut file)?;
        file.flush()
    }
}

fn read_process(path: &Path) -> io::Result<Process> {
    let mut spans = Vec::new();
    for (i, line) in BufReader::new(File::open(path)?).lines().enumerate() {
        let at_line =
            |kind, e: &dyn std::fmt::Display| io::Error::new(kind, format!("{}:{}: {e}", path.display(), i + 1));
        let line = line.map_err(|e| at_line(e.kind(), &e))?;
        let span = serde_json::from_str::<Span>(&line)
            .and_then(Span::into_record)
            .map_err(|e| at_line(io::ErrorKind::InvalidData, &e))?;
        spans.push(span);
    }
    Ok(Process::new(
        &path.file_name().unwrap_or_default().to_string_lossy(),
        spans,
    ))
}

type Pairs = Vec<(Cow<'static, str>, Cow<'static, str>)>;

#[derive(Deserialize)]
struct Span {
    trace_id: String,
    span_id: String,
    parent_id: String,
    begin_time_unix_ns: u64,
    duration_ns: u64,
    name: String,
    properties: Pairs,
    events: Vec<Event>,
    links: Vec<Link>,
}

#[derive(Deserialize)]
struct Event {
    name: String,
    timestamp_unix_ns: u64,
    properties: Pairs,
}

#[derive(Deserialize)]
struct Link {
    trace_id: String,
    span_id: String,
    sampled: bool,
}

impl Span {
    fn into_record(self) -> serde_json::Result<SpanRecord> {
        use serde::de::Error;
        let trace = |id: &str| {
            u128::from_str_radix(id, 16)
                .map(TraceId)
                .map_err(serde_json::Error::custom)
        };
        let span = |id: &str| {
            u64::from_str_radix(id, 16)
                .map(SpanId)
                .map_err(serde_json::Error::custom)
        };
        Ok(SpanRecord {
            trace_id: trace(&self.trace_id)?,
            span_id: span(&self.span_id)?,
            parent_id: span(&self.parent_id)?,
            begin_time_unix_ns: self.begin_time_unix_ns,
            duration_ns: self.duration_ns,
            name: self.name.into(),
            properties: self.properties,
            events: self
                .events
                .into_iter()
                .map(|e| EventRecord {
                    name: e.name.into(),
                    timestamp_unix_ns: e.timestamp_unix_ns,
                    properties: e.properties,
                })
                .collect(),
            links: self
                .links
                .into_iter()
                .map(|link| {
                    Ok(SpanContext {
                        trace_id: trace(&link.trace_id)?,
                        span_id: span(&link.span_id)?,
                        sampled: link.sampled,
                    })
                })
                .collect::<serde_json::Result<_>>()?,
        })
    }
}
