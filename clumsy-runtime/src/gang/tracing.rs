//! One trace across the processes of a job.
//!
//! The launcher's span of a job begins the trace. Every incarnation of a gang is a span under
//! it, and the launcher answers each arrival with the context of that span, so what a member
//! does goes under the incarnation it is a member of. Each of these spans is the root of a
//! collection of its own: the process it ends in reports it when it ends, and a process that
//! is killed loses the spans it had not reported.
//!
//! Tracing decides nothing: no deadline, order or liveness reads a span.

use std::{
    fmt::{
        self,
        Write as _,
    },
    fs::{
        self,
        File,
    },
    io::{
        self,
        BufWriter,
        Write,
    },
    path::{
        Path,
        PathBuf,
    },
    time::Duration,
};

use fastrace::{
    Event,
    Span,
    collector::{
        Config,
        EventRecord,
        Reporter,
        SpanRecord,
    },
    prelude::SpanContext,
};

use super::{
    Bootstrap,
    Identity,
    lifeline,
};

/// The directory a program [reports](report_spans_from_env) its spans into, when it is set.
pub const SPANS_ENV: &str = "CLUMSY_GANG_SPANS";

/// How long a span that has ended waits to be written, at most.
const REPORTED: Duration = Duration::from_millis(50);

/// A span of the launcher: a job, or one incarnation of one of its gangs.
pub(super) struct Scope {
    span: Span,
    /// Whether anything collects the span: what nothing collects is not put into words.
    collected: bool,
}

impl Scope {
    fn of(span: Span) -> Self {
        let collected = SpanContext::from_span(&span).is_some();
        Self { span, collected }
    }

    /// The span of the job `name` of `gangs` gangs, which begins a trace.
    pub fn job(name: &str, gangs: u32) -> Self {
        let span = Span::root("gang.job", SpanContext::random())
            .with_properties(|| [("job", name.to_owned()), ("gangs", gangs.to_string())]);
        Self::of(span)
    }

    /// The span of the incarnation `gang` of a gang of this job, in the job's trace.
    pub fn incarnation(&self, gang: &Identity) -> Self {
        let Some(job) = SpanContext::from_span(&self.span) else {
            return Self::of(Span::noop());
        };
        let span = Span::root("gang.incarnation", job).with_properties(|| {
            [
                ("job", gang.job.to_string()),
                ("gang", gang.gang.to_string()),
                ("epoch", gang.epoch.to_string()),
                ("incarnation", gang.incarnation.to_string()),
            ]
        });
        Self::of(span)
    }

    /// Note that `what` is so of the span's subject now.
    pub fn say(&self, what: fmt::Arguments<'_>) {
        if self.collected {
            self.span.add_event(Event::new(what.to_string()));
        }
    }

    /// The context a member is answered, so that its spans go under this one. Empty when
    /// nothing collects the span.
    pub fn context(&self) -> Box<str> {
        SpanContext::from_span(&self.span)
            .map(|context| context.encode_w3c_traceparent().into())
            .unwrap_or_default()
    }
}

/// A span `name` of what the member `bootstrap` seats does, under the incarnation the
/// launcher answered it with. It collects nothing for a member no launcher answered, and for
/// one whose launcher traces nothing or said so in a way this build does not read.
pub(super) fn member(name: &'static str, bootstrap: &Bootstrap) -> Span {
    let context = lifeline::traced(bootstrap).and_then(SpanContext::decode_w3c_traceparent);
    let Some(context) = context else {
        return Span::noop();
    };
    Span::root(name, context).with_properties(|| {
        [
            ("job", bootstrap.gang.job.to_string()),
            ("gang", bootstrap.gang.gang.to_string()),
            ("epoch", bootstrap.gang.epoch.to_string()),
            ("incarnation", bootstrap.gang.incarnation.to_string()),
            ("slot", bootstrap.slot.to_string()),
        ]
    })
}

/// Report the spans of this process into the directory [`SPANS_ENV`] names, when it names
/// one: see [`report_spans_into`]. The answer is the file, or `None` when the variable is not set.
pub fn report_spans_from_env() -> io::Result<Option<PathBuf>> {
    match std::env::var_os(SPANS_ENV) {
        Some(directory) if !directory.is_empty() => report_spans_into(Path::new(&directory)).map(Some),
        _ => Ok(None),
    }
}

/// Report the spans of this process into a file of its own in `directory`, which is made
/// when it is not there, and answer the file. Its name is the host and the process, so the
/// launcher and the members of a gang may share one directory, on one host or on a file
/// system several hosts share.
///
/// A line of the file is one span, as a JSON object: `trace_id`, `span_id` and `parent_id`
/// in hexadecimal, `begin_time_unix_ns`, `duration_ns`, `name`, `properties` as pairs of
/// texts, `events` and `links`. A span is written once the span it is collected under has
/// ended: call [`flush_spans`] before the process leaves.
///
/// This turns the collector of the process on, which is a program's choice: a library does
/// not call it. A build without `fastrace/enable` collects nothing, and the file stays empty.
pub fn report_spans_into(directory: &Path) -> io::Result<PathBuf> {
    fs::create_dir_all(directory)?;
    let name = format!("{}-{}.jsonl", lifeline::host(), std::process::id());
    let path = directory.join(name);
    let file = BufWriter::new(File::create(&path)?);
    let config = Config::default().report_interval(REPORTED);
    fastrace::set_reporter(Lines { file: Some(file) }, config);
    Ok(path)
}

/// Have every span that may be reported by now written. A span whose collection has not
/// ended stays behind.
pub fn flush_spans() {
    fastrace::flush();
}

/// A file of spans, one to a line.
struct Lines {
    /// Until a line could not be written: the lines after it are left out.
    file: Option<BufWriter<File>>,
}

impl Reporter for Lines {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        let Some(file) = &mut self.file else {
            return;
        };
        let mut lines = String::new();
        for span in &spans {
            line(&mut lines, span);
        }
        // What cannot be written is left out: a trace decides nothing.
        if file.write_all(lines.as_bytes()).and_then(|()| file.flush()).is_err() {
            self.file = None;
        }
    }
}

/// Write `span` to `to` as one line.
fn line(to: &mut String, span: &SpanRecord) {
    let _ = write!(
        to,
        "{{\"trace_id\":\"{:032x}\",\"span_id\":\"{:016x}\",\"parent_id\":\"{:016x}\",\
         \"begin_time_unix_ns\":{},\"duration_ns\":{},\"name\":",
        span.trace_id.0, span.span_id.0, span.parent_id.0, span.begin_time_unix_ns, span.duration_ns,
    );
    text(to, &span.name);
    to.push_str(",\"properties\":");
    pairs(to, &span.properties);
    to.push_str(",\"events\":[");
    for (at, event) in span.events.iter().enumerate() {
        if at > 0 {
            to.push(',');
        }
        let EventRecord {
            name,
            timestamp_unix_ns,
            properties,
        } = event;
        to.push_str("{\"name\":");
        text(to, name);
        let _ = write!(to, ",\"timestamp_unix_ns\":{timestamp_unix_ns},\"properties\":");
        pairs(to, properties);
        to.push('}');
    }
    to.push_str("],\"links\":[");
    for (at, link) in span.links.iter().enumerate() {
        if at > 0 {
            to.push(',');
        }
        let _ = write!(
            to,
            "{{\"trace_id\":\"{:032x}\",\"span_id\":\"{:016x}\",\"sampled\":{}}}",
            link.trace_id.0, link.span_id.0, link.sampled,
        );
    }
    to.push_str("]}\n");
}

/// Write `pairs` to `to` as a JSON array of pairs of texts.
fn pairs<K: AsRef<str>, V: AsRef<str>>(to: &mut String, pairs: &[(K, V)]) {
    to.push('[');
    for (at, (key, value)) in pairs.iter().enumerate() {
        if at > 0 {
            to.push(',');
        }
        to.push('[');
        text(to, key.as_ref());
        to.push(',');
        text(to, value.as_ref());
        to.push(']');
    }
    to.push(']');
}

/// Write `text` to `to` as a JSON text.
fn text(to: &mut String, text: &str) {
    to.push('"');
    for character in text.chars() {
        match character {
            '"' => to.push_str("\\\""),
            '\\' => to.push_str("\\\\"),
            '\n' => to.push_str("\\n"),
            '\r' => to.push_str("\\r"),
            '\t' => to.push_str("\\t"),
            control if u32::from(control) < 0x20 => {
                let _ = write!(to, "\\u{:04x}", u32::from(control));
            }
            other => to.push(other),
        }
    }
    to.push('"');
}

#[cfg(test)]
mod tests {
    use fastrace::collector::{
        SpanId,
        TraceId,
    };

    use super::*;

    #[test]
    fn a_span_is_one_line_of_json() {
        let span = SpanRecord {
            trace_id: TraceId(0x0af7_6519_16cd_43dd_8448_eb21_1c80_319c),
            span_id: SpanId(0xb7ad_6b71_6920_3331),
            parent_id: SpanId(7),
            begin_time_unix_ns: 12,
            duration_ns: 34,
            name: "gang.join".into(),
            properties: vec![("slot".into(), "1".into()), ("said".into(), "a \"b\"\n\\\u{1}".into())],
            events: vec![EventRecord {
                name: "slot 0 seated".into(),
                timestamp_unix_ns: 56,
                properties: vec![("k".into(), "v".into())],
            }],
            links: vec![SpanContext::new(TraceId(1), SpanId(2))],
        };
        let mut written = String::new();
        line(&mut written, &span);
        assert_eq!(
            written,
            concat!(
                "{\"trace_id\":\"0af7651916cd43dd8448eb211c80319c\",\"span_id\":\"b7ad6b7169203331\",",
                "\"parent_id\":\"0000000000000007\",\"begin_time_unix_ns\":12,\"duration_ns\":34,",
                "\"name\":\"gang.join\",\"properties\":[[\"slot\",\"1\"],",
                "[\"said\",\"a \\\"b\\\"\\n\\\\\\u0001\"]],",
                "\"events\":[{\"name\":\"slot 0 seated\",\"timestamp_unix_ns\":56,",
                "\"properties\":[[\"k\",\"v\"]]}],",
                "\"links\":[{\"trace_id\":\"00000000000000000000000000000001\",",
                "\"span_id\":\"0000000000000002\",\"sampled\":true}]}\n",
            )
        );
    }
}
