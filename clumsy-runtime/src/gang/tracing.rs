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
    cell::{
        Cell,
        RefCell,
    },
    fmt::{
        self,
        Write as _,
    },
    fs::{
        self,
        File,
        OpenOptions,
    },
    io::{
        self,
        BufWriter,
        Write,
    },
    path::Path,
    sync::mpsc,
    thread,
    time::{
        Duration,
        Instant,
        SystemTime,
        UNIX_EPOCH,
    },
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
    route::Scope as RouteScope,
};

/// The directory a program [reports](report_spans_from_env) its spans into, when it is set.
pub const SPANS_ENV: &str = "CLUMSY_GANG_SPANS";

/// How long a span that has ended waits to be written, at most.
const REPORTED: Duration = Duration::from_millis(50);

/// How long a process waits for its spans to be written before it goes on.
const FLUSHED: Duration = Duration::from_secs(1);

/// A span of the launcher: a job, or one incarnation of one of its gangs.
pub(super) struct Scope {
    span: Span,
    /// Whether this build collects spans. One that does not puts nothing into words.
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

    /// Note that `what` was so of the span's subject at `at`. An event has the time it is
    /// noted at, so the time it was so is its property `seen_unix_ns`.
    pub fn seen(&self, at: Instant, what: fmt::Arguments<'_>) {
        if !self.collected {
            return;
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let seen = now.saturating_sub(at.elapsed()).as_nanos();
        let event = Event::new(what.to_string()).with_property(|| ("seen_unix_ns", seen.to_string()));
        self.span.add_event(event);
    }

    /// The context a member is answered, so that its spans go under this one. Empty in a
    /// build that collects no spans. A build that collects them answers it whether or not
    /// the process reports them: the reporter is the program's.
    pub fn context(&self) -> Box<str> {
        SpanContext::from_span(&self.span)
            .map(|context| context.encode_w3c_traceparent().into())
            .unwrap_or_default()
    }
}

/// The incarnation this process was seated in as a member, as the parent of its spans, and
/// who the member is. `None` for a process no launcher answered, and for one whose launcher
/// answered no context or one this build does not read.
fn seated() -> Option<(SpanContext, &'static Bootstrap)> {
    let (bootstrap, context) = lifeline::traced()?;
    Some((SpanContext::decode_w3c_traceparent(context)?, bootstrap))
}

/// Who the member `bootstrap` seats is, as the properties of a span.
fn member(bootstrap: &Bootstrap) -> [(&'static str, String); 5] {
    [
        ("job", bootstrap.gang.job.to_string()),
        ("gang", bootstrap.gang.gang.to_string()),
        ("epoch", bootstrap.gang.epoch.to_string()),
        ("incarnation", bootstrap.gang.incarnation.to_string()),
        ("slot", bootstrap.slot.to_string()),
    ]
}

/// A span `name` of what the member `bootstrap` seats does to join its gang, under the
/// incarnation the launcher answered it with. It collects nothing for a process that did not
/// arrive as that member.
pub(super) fn joining(name: &'static str, bootstrap: &Bootstrap) -> Span {
    match seated() {
        Some((incarnation, seated)) if seated.gang == bootstrap.gang && seated.slot == bootstrap.slot => {
            Span::root(name, incarnation).with_properties(|| member(bootstrap))
        }
        _ => Span::noop(),
    }
}

/// A span `name` of what this process does now.
///
/// In a process that was seated as a member and answered a context by its launcher, the
/// span is in the trace of its job: under the span its caller runs in, when the caller has
/// made a span of that trace the local parent of its thread, and else under the incarnation
/// the member was seated in, where it says which member that is. A local parent of another
/// trace, as a program's own root is, is kept as a link of the span. In any other process,
/// a member whose launcher answered no context among them, the span goes under the local
/// parent of its thread, and collects nothing when there is none.
///
/// The span is the root of a collection of its own, so it is written when it ends and not
/// when the span above it does: a process that is killed has written what had ended.
pub fn span(name: &'static str) -> Span {
    let above = SpanContext::current_local_parent();
    match (seated(), above) {
        (Some((incarnation, _)), Some(above)) if above.trace_id == incarnation.trace_id => Span::root(name, above),
        (Some((incarnation, bootstrap)), above) => {
            let span = Span::root(name, incarnation).with_properties(|| member(bootstrap));
            match above {
                Some(above) => span.with_link(above),
                None => span,
            }
        }
        (None, Some(above)) => Span::root(name, above),
        (None, None) => Span::noop(),
    }
}

/// What one exchange with a peer over a route did, which its span says once the exchange has
/// ended or was dropped.
pub(super) struct Exchange {
    span: Span,
    began: Instant,
    /// How long the exchange waited for its turn, once it has it.
    turn: Cell<Option<Duration>>,
    waited: Cell<Duration>,
    moved: Cell<usize>,
    /// How the exchange ended, once it has: the error, for one that failed.
    ended: RefCell<Option<Option<Box<str>>>>,
}

impl Exchange {
    /// The exchange `name` over a route of `scope` with the peer in the slot `peer`, which
    /// begins now: `bytes` bytes under the name `what`, which `named` calls it by. The two
    /// ends are named as the causes of the scope name them.
    pub fn begin(
        name: &'static str,
        scope: &dyn RouteScope,
        peer: u32,
        named: &'static str,
        what: &[u8],
        bytes: usize,
    ) -> Self {
        let span = span(name).with_properties(|| {
            [
                ("here", scope.here()),
                ("there", scope.there(peer)),
                (named, label(what)),
                ("bytes", bytes.to_string()),
            ]
        });
        Self {
            span,
            began: Instant::now(),
            turn: Cell::default(),
            waited: Cell::default(),
            moved: Cell::default(),
            ended: RefCell::default(),
        }
    }

    /// The exchange has its turn on the route from here on.
    pub fn turned(&self) {
        self.turn.set(Some(self.began.elapsed()));
    }

    /// Count how long `wait` takes as a wait of the exchange on its peer.
    pub async fn waiting<T>(&self, wait: impl Future<Output = T>) -> T {
        /// A wait that counts when it ends, also when it is dropped part-way.
        struct Wait<'a>(&'a Cell<Duration>, Instant);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() + self.1.elapsed());
            }
        }
        let _wait = Wait(&self.waited, Instant::now());
        wait.await
    }

    /// `bytes` more bytes have moved.
    pub fn moved(&self, bytes: usize) {
        self.moved.set(self.moved.get() + bytes);
    }

    /// The exchange ended as `ended`.
    pub fn ended<T>(&self, ended: &io::Result<T>) {
        let failed = ended.as_ref().err().map(|error| error.to_string().into());
        *self.ended.borrow_mut() = Some(failed);
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        let ended = match self.ended.take() {
            Some(None) => "done".to_owned(),
            Some(Some(error)) => format!("failed: {error}"),
            None => "dropped".to_owned(),
        };
        // An exchange that is dropped before its turn waited for it until now.
        let turn = self.turn.get().unwrap_or_else(|| self.began.elapsed());
        self.span.add_properties(|| {
            [
                ("moved", self.moved.get().to_string()),
                ("turn_ns", turn.as_nanos().to_string()),
                ("wait_ns", self.waited.get().as_nanos().to_string()),
                ("ended", ended),
            ]
        });
    }
}

/// What a transfer or an agreement is named by, as a span says it: text as it is, and
/// anything else in hexadecimal.
fn label(what: &[u8]) -> String {
    let plain = |byte: &u8| byte.is_ascii_graphic() || *byte == b' ';
    match std::str::from_utf8(what) {
        Ok(text) if !text.is_empty() && what.iter().all(plain) => text.to_owned(),
        _ => what
            .iter()
            .fold(String::with_capacity(2 * what.len()), |mut hex, byte| {
                let _ = write!(hex, "{byte:02x}");
                hex
            }),
    }
}

/// Report the spans of this process into the directory [`SPANS_ENV`] names, when it names
/// one: see [`report_spans_into`]. The answer is the file, or `None` when the variable is
/// not set.
pub fn report_spans_from_env() -> io::Result<Option<Box<Path>>> {
    match std::env::var_os(SPANS_ENV) {
        Some(directory) if !directory.is_empty() => report_spans_into(Path::new(&directory)).map(Some),
        _ => Ok(None),
    }
}

/// Report every span of this process, those of a gang and any other, into a new file of its
/// own in `directory`, which is made when it is not there, and answer the file. Its name is
/// the host, the process and the time it was made, so the launcher and the members of a job
/// may share one directory, on one host or on a file system several hosts share, and a file
/// that is there is not written over. A directory that is not absolute is looked for from
/// where each process runs.
///
/// A line of the file is one span, as a JSON object: `trace_id`, `span_id` and `parent_id`
/// in hexadecimal, `begin_time_unix_ns`, `duration_ns`, `name`, `properties` as pairs of
/// texts, `events` and `links`. A span is written once the span it is collected under has
/// ended: call [`flush_spans`] before the process leaves. Once a line could not be written
/// the file is left as it is, and one line on standard error says so.
///
/// A process has one reporter: this one takes the place of any the program chose before,
/// and one chosen later takes its place. Choosing it is a program's to do, and no library
/// calls this. A build without `fastrace/enable` collects nothing, and the file stays empty.
pub fn report_spans_into(directory: &Path) -> io::Result<Box<Path>> {
    let at = |error: io::Error| {
        let told = format!("the spans in {}: {error}", directory.display());
        io::Error::new(error.kind(), told)
    };
    fs::create_dir_all(directory).map_err(at)?;
    let made = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let name = format!(
        "{}-{}-{:x}.jsonl",
        lifeline::host(),
        std::process::id(),
        made.as_nanos()
    );
    let path: Box<Path> = directory.join(name).into();
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(at)?;
    let lines = Lines {
        file: Some(BufWriter::new(file)),
        path: path.clone(),
    };
    fastrace::set_reporter(lines, Config::default().report_interval(REPORTED));
    Ok(path)
}

/// Have every span that may be written by now written, and wait a second for that at most.
/// A span whose collection has not ended stays behind, and so does what a file system that
/// does not answer keeps waiting.
///
/// A member that leaves over an error tells its launcher why [first](super::leaving): the
/// launcher counts the time until it hears.
pub fn flush_spans() {
    let (done, flushed) = mpsc::channel();
    let flush = thread::Builder::new().name("clumsy-spans".into()).spawn(move || {
        fastrace::flush();
        let _ = done.send(());
    });
    // A thread that did not start writes nothing, and one that ends without a word leaves
    // nothing to wait for.
    if flush.is_ok() {
        let _ = flushed.recv_timeout(FLUSHED);
    }
}

/// A file of spans, one to a line.
struct Lines {
    /// Until a line could not be written: the lines after it are left out.
    file: Option<BufWriter<File>>,
    path: Box<Path>,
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
        let written = file.write_all(lines.as_bytes()).and_then(|()| file.flush());
        let Err(error) = written else {
            return;
        };
        // A buffer that is dropped is written once more: taken apart, it is not.
        if let Some(file) = self.file.take() {
            let _ = file.into_parts();
        }
        // This is the collector's thread, where a log or a span would come back here, and a
        // standard error that is gone is no reason to end the process.
        let _ = writeln!(
            io::stderr().lock(),
            "clumsy gang: the spans at {} are no longer written: {error}",
            self.path.display()
        );
    }
}

/// Write `span` to `to` as one line. The fields, their order and their forms are those of
/// the raw records `clumsy-kernels` streams to its trace file, so one reader takes both.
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
