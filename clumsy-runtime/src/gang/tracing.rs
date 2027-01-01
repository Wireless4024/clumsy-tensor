//! One trace across the processes of a job.
//!
//! A launcher begins a job with a span, which begins the trace, and every incarnation of a
//! gang with a span under that one. It answers each arrival with the context of the span its
//! incarnation began with, so what a member does goes under the incarnation it is a member
//! of. A member that announces a pass does so in a span, and the announcement carries its
//! context, so what every member does of the pass in a [span of that pass](pass_span) goes
//! under that one span. A window of one gang or several is opened in a span the same
//! way, and carries it to every member of every gang it is sealed with.
//!
//! A context that crosses to another process is that of a span that ends at once or soon:
//! the one a job or an incarnation began with, an announcement. The span another process
//! writes under is then written a moment after it was made, and does not wait for the job,
//! the incarnation or the pass to end. What lasts, a job and an incarnation as the launcher
//! has them, is a span of its own beside them, written when it ends.
//!
//! Each of these spans is the root of a collection of its own: the process it ends in
//! reports it when it ends, and a process that is killed loses the spans it had not
//! reported.
//!
//! Tracing decides nothing: no deadline, order or liveness reads a span.

use std::{
    cell::Cell,
    collections::VecDeque,
    fmt::{
        self,
        Write as _,
    },
    fs::{
        self,
        File,
        OpenOptions,
    },
    future::poll_fn,
    io::{
        self,
        BufWriter,
        Write,
    },
    path::Path,
    pin::pin,
    sync::{
        Mutex,
        PoisonError,
        mpsc,
    },
    thread,
    time::{
        Duration,
        Instant,
        SystemTime,
        UNIX_EPOCH,
    },
};
use zerocopy::{
    FromBytes,
    IntoBytes,
    byteorder::big_endian::{
        U64,
        U128,
    },
};

use fastrace::{
    Event,
    Span,
    collector::{
        Config,
        EventRecord,
        Reporter,
        SpanId,
        SpanRecord,
        TraceId,
    },
    prelude::SpanContext,
};

use super::{
    Bootstrap,
    Finding,
    Identity,
    Member,
    Outcome,
    Verdict,
    Window,
    lifeline,
    route::{
        Above,
        Scope as RouteScope,
    },
};

/// The directory a program [reports](report_spans_from_env) its spans into, when it is set.
pub const SPANS_ENV: &str = "CLUMSY_GANG_SPANS";

/// How long a span that has ended waits to be written, at most.
const REPORTED: Duration = Duration::from_millis(50);

/// How long a process that leaves waits for its spans to be written before it goes on.
const FLUSHED: Duration = Duration::from_secs(1);

/// How long a member whose work is done waits for its spans to be written, at most. The
/// trace of a whole run takes longer to write than what a member that leaves has left, and
/// the wait only has to end.
const ENDED: Duration = Duration::from_secs(30);

/// How long a process waits for the file of its spans to be made before it goes on without.
const OPENED: Duration = Duration::from_secs(1);

/// What a launcher traces of one subject: a job, or one incarnation of one of its gangs.
///
/// The subject is two spans. One ends as the subject begins, and what goes under the
/// subject goes under that one: a launcher that is lost later has written it. The other
/// lasts as long as the launcher has the subject, holds what the launcher says of it and is
/// written when it ends.
pub(super) struct Scope {
    /// The span that lasts.
    span: Span,
    /// The span the subject began with, which has ended. `None` in a build that collects no
    /// spans: it puts nothing into words.
    began: Option<SpanContext>,
}

impl Scope {
    /// The spans `begins` and `lasts` of a subject under `above`, which each say `named`.
    fn of<const N: usize>(
        begins: &'static str,
        lasts: &'static str,
        above: SpanContext,
        named: impl Fn() -> [(&'static str, String); N],
    ) -> Self {
        let began = SpanContext::from_span(&Span::root(begins, above).with_properties(&named));
        let span = match began {
            Some(began) => Span::root(lasts, began).with_properties(&named),
            None => Span::noop(),
        };
        Self { span, began }
    }

    /// The spans of the job `name` of `gangs` gangs, which begin a trace.
    pub fn job(name: &str, gangs: u32) -> Self {
        let named = || [("job", name.to_owned()), ("gangs", gangs.to_string())];
        Self::of("gang.job.begins", "gang.job", SpanContext::random(), named)
    }

    /// The spans of the incarnation `gang` of a gang of this job, in the job's trace.
    pub fn incarnation(&self, gang: &Identity) -> Self {
        let Some(job) = self.began else {
            return Self {
                span: Span::noop(),
                began: None,
            };
        };
        let named = || {
            [
                ("job", gang.job.to_string()),
                ("gang", gang.gang.to_string()),
                ("epoch", gang.epoch.to_string()),
                ("incarnation", gang.incarnation.to_string()),
            ]
        };
        Self::of("gang.incarnation.begins", "gang.incarnation", job, named)
    }

    /// Note that `what` is so of the subject now.
    pub fn say(&self, what: fmt::Arguments<'_>) {
        if self.began.is_some() {
            self.span.add_event(Event::new(what.to_string()));
        }
    }

    /// Note that `what` was so of the subject at `at`. An event has the time it is noted
    /// at, so the time it was so is its property `seen_unix_ns`.
    pub fn seen(&self, at: Instant, what: fmt::Arguments<'_>) {
        if self.began.is_none() {
            return;
        }
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let seen = now.saturating_sub(at.elapsed()).as_nanos();
        let event = Event::new(what.to_string()).with_property(|| ("seen_unix_ns", seen.to_string()));
        self.span.add_event(event);
    }

    /// The context a member is answered, so that its spans go under the span the subject
    /// began with. Empty in a build that collects no spans. A build that collects them
    /// answers it whether or not the process reports them: the reporter is the program's.
    pub fn context(&self) -> Box<str> {
        self.began
            .map(|began| began.encode_w3c_traceparent().into())
            .unwrap_or_default()
    }
}

/// The span the incarnation this process was seated in began with, as the parent of the
/// member's spans, and who the member is. `None` for a process no launcher answered, and for
/// one whose launcher answered no context or one this build does not read.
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

/// A span `name` of what the member `bootstrap` seats does to join its gang, under the span
/// its incarnation began with, which the launcher answered it. It collects nothing for a
/// process that did not arrive as that member.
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
/// made a span of that trace the local parent of its thread, and else under the span the
/// member's incarnation began with, where it says which member that is. A local parent of another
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

/// The passes this process has announced or taken from a peer, the windows it has opened or
/// heard of, and the span each was announced or opened under, the latest last. A window is
/// here under its number, as the pass a member runs under it. A number is known until it
/// is announced or opened again or enough later ones have come: running the pass does not
/// end that, since its way back asks after its way forward has ended.
static PASSES: Mutex<VecDeque<(u64, SpanContext)>> = Mutex::new(VecDeque::new());

/// How many passes and windows a process knows the span of at a time: more than it has
/// under way.
const PASSES_KEPT: usize = 64;

/// From here on the pass or the window `pass` of this process is under `above`, or under no
/// span of an announcement or an opening when there is none.
fn announced(pass: u64, above: Option<SpanContext>) {
    let mut passes = PASSES.lock().unwrap_or_else(PoisonError::into_inner);
    // A number that comes again is another pass.
    passes.retain(|(known, _)| *known != pass);
    if let Some(above) = above {
        if passes.len() == PASSES_KEPT {
            passes.pop_front();
        }
        passes.push_back((pass, above));
    }
}

/// This process takes the pass `pass`, which a peer announced under `above`, or the window
/// of that number, which its hub opened under it.
pub(super) fn taken(pass: u64, above: &Above) {
    announced(pass, above.context());
}

/// The span the pass `pass` of this process was announced under, or the window of that
/// number opened under, when it was under one.
fn above(pass: u64) -> Option<SpanContext> {
    let passes = PASSES.lock().unwrap_or_else(PoisonError::into_inner);
    let known = passes.iter().find(|(known, _)| *known == pass);
    known.map(|(_, above)| *above)
}

/// What an [`Above`] holds, as it crosses: big-endian fields with nothing between them. The
/// lowest bit of `sampled` says whether the span is.
#[derive(FromBytes, IntoBytes)]
#[repr(C)]
struct Spanned {
    trace: U128,
    span: U64,
    sampled: u8,
}

impl Above {
    fn of(span: SpanContext) -> Self {
        Self(zerocopy::transmute!(Spanned {
            trace: U128::new(span.trace_id.0),
            span: U64::new(span.span_id.0),
            sampled: span.sampled.into(),
        }))
    }

    /// The span, when the announcement names one: no trace has the number zero.
    fn context(&self) -> Option<SpanContext> {
        let spanned: Spanned = zerocopy::transmute!(self.0);
        let trace = spanned.trace.get();
        let span = SpanContext::new(TraceId(trace), SpanId(spanned.span.get()));
        (trace != 0).then_some(span.sampled(spanned.sampled & 1 == 1))
    }
}

/// A span `name` of what this process does of the pass `pass`, or of the window of that
/// number in a job.
///
/// It goes under the span the pass was announced under, by this process or to it, or the
/// span the window was [opened](super::Publisher::open) under. That puts what every member
/// does of one pass or one window under one span, in the trace of the member that announced
/// or opened it. That span ends once the announcement or the window was handed on and not
/// with the pass, so a member that is lost during the pass has written it, unless it is
/// lost within a moment of announcing or opening. The span says which member this process
/// is, when it arrived at a launcher as one, and keeps a local parent of its thread as a
/// link.
///
/// A number that no span was announced or opened for goes where [`span`] puts it: no member
/// announced the pass, or the one that did collects no spans. Passes and windows share
/// their numbers here, and the last announcement or opening of a number is the one that
/// counts, also for a pass that takes the number later and is not announced: give such a
/// pass a number that no announced pass and no window had. A window's number is the
/// cohort's, which counts from zero.
pub fn pass_span(name: &'static str, pass: u64) -> Span {
    let Some(above) = above(pass) else {
        return span(name);
    };
    let span = Span::root(name, above);
    let span = match lifeline::standing() {
        Some(bootstrap) => span.with_properties(|| member(bootstrap)),
        None => span,
    };
    match SpanContext::current_local_parent() {
        Some(local) if local != above => span.with_link(local),
        _ => span,
    }
}

/// Poll a fallible operation under its local parent span. A success records
/// `came_to` properties. Every exit records `ended`: `done`, `failed: …`, or
/// `dropped`, even when the future is dropped before the first poll.
pub fn under_span<T, E: fmt::Display>(
    span: Span,
    future: impl Future<Output = Result<T, E>>,
    came_to: impl FnOnce(&T) -> Vec<(&'static str, String)>,
) -> impl Future<Output = Result<T, E>> {
    let step = Step::new(span);
    async move {
        let mut future = pin!(future);
        let result = poll_fn(|context| {
            let _parent = step.span.set_local_parent();
            future.as_mut().poll(context)
        })
        .await;
        if let Ok(value) = &result {
            step.span.add_properties(|| came_to(value));
        }
        step.ended(&result);
        result
    }
}

/// One outcome guard for announcements, windows, exchanges and local steps.
pub(super) struct Step {
    span: Span,
    finished: Cell<bool>,
}

impl Step {
    fn new(span: Span) -> Self {
        Self {
            span,
            finished: Cell::new(false),
        }
    }

    pub fn ended<T, E: fmt::Display>(&self, result: &Result<T, E>) {
        self.span.add_property(|| {
            (
                "ended",
                match result {
                    Ok(_) => "done".to_owned(),
                    Err(error) => format!("failed: {error:#}"),
                },
            )
        });
        self.finished.set(true);
    }

    /// The announcement of the pass `pass` with a note of `bytes` bytes, which begins now.
    /// From here on the pass is under its span in this process as well.
    pub fn announcing(pass: u64, bytes: usize) -> Self {
        let span = span("gang.announce").with_properties(|| [("pass", pass.to_string()), ("bytes", bytes.to_string())]);
        announced(pass, SpanContext::from_span(&span));
        Self::new(span)
    }

    /// The opening of `window`, which takes the gangs `back` into the cohort and begins now.
    /// From here on what this process does of the window, under the window's number as a
    /// [pass](pass_span), is under its span.
    pub fn opening(window: &Window, back: &[Member]) -> Self {
        let span = span("gang.window").with_properties(|| {
            [
                ("window", window.number.to_string()),
                ("generation", window.generation.to_string()),
                ("state", window.state.to_string()),
                ("gangs", window.sealed.len().to_string()),
                ("bytes", window.note.len().to_string()),
            ]
        });
        if !back.is_empty() {
            let gangs: Vec<String> = back.iter().map(|member| member.gang.to_string()).collect();
            span.add_property(|| ("taken_back", gangs.join(",")));
        }
        announced(window.number, SpanContext::from_span(&span));
        Self::new(span)
    }

    /// The span as carried to the peers in an announcement or window.
    pub fn above(&self) -> Above {
        SpanContext::from_span(&self.span).map_or(Above::NONE, Above::of)
    }

    /// The step `name` of joining the other gangs of the job, which begins now.
    pub fn joining(name: &'static str) -> Self {
        Self::new(span(name))
    }

    /// The step `name` of closing `window`, which begins now, under the span the window was
    /// opened under.
    pub fn closing(name: &'static str, window: &Window) -> Self {
        let span = pass_span(name, window.number).with_properties(|| {
            [
                ("window", window.number.to_string()),
                ("generation", window.generation.to_string()),
            ]
        });
        Self::new(span)
    }

    /// The member found `finding` in the window itself.
    pub fn found(self, finding: Finding) -> Self {
        let found = match finding {
            Finding::Holds => "holds",
            Finding::Veto => "veto",
        };
        self.span.add_property(|| ("finding", found));
        self
    }

    /// The member says its finding with a note of `bytes` bytes.
    pub fn noted(self, bytes: usize) -> Self {
        self.span.add_property(|| ("bytes", bytes.to_string()));
        self
    }

    /// Take the step `step`, and say how it ended.
    pub async fn over<T>(self, step: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        let ended = step.await;
        self.ended(&ended);
        ended
    }

    /// Take the step `step`, which ends with the decision on the window, and say the verdict
    /// and how many bytes the note on it has.
    pub async fn decided(self, step: impl Future<Output = io::Result<Outcome>>) -> io::Result<Outcome> {
        let decided = step.await;
        if let Ok(decided) = &decided {
            let verdict = match decided.verdict {
                Verdict::Commit => "commit",
                Verdict::Skip => "skip",
                Verdict::Void => "void",
            };
            let said = [
                ("verdict", verdict.to_owned()),
                ("bytes", decided.note.len().to_string()),
            ];
            self.span.add_properties(|| said);
        }
        self.ended(&decided);
        decided
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        if !self.finished.get() {
            self.span.add_property(|| ("ended", "dropped"));
        }
    }
}

/// What one exchange with a peer over a route did, which its span says once the exchange has
/// ended or was dropped.
pub(super) struct Exchange {
    step: Step,
    began: Instant,
    /// How long the exchange waited for its turn, once it has it.
    turn: Cell<Option<Duration>>,
    waited: Cell<Duration>,
    moved: Cell<usize>,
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
            step: Step::new(span),
            began: Instant::now(),
            turn: Cell::default(),
            waited: Cell::default(),
            moved: Cell::default(),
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
        self.step.ended(ended);
    }
}

impl Drop for Exchange {
    fn drop(&mut self) {
        // An exchange that is dropped before its turn waited for it until now.
        let turn = self.turn.get().unwrap_or_else(|| self.began.elapsed());
        self.step.span.add_properties(|| {
            [
                ("moved", self.moved.get().to_string()),
                ("turn_ns", turn.as_nanos().to_string()),
                ("wait_ns", self.waited.get().as_nanos().to_string()),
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
/// Native GPU intervals link to an optional [binary index](crate::gpu_trace::Attachment)
/// beside the JSONL. Its failure leaves inline values and `gpu.detail=unavailable`.
///
/// The file is made on a thread of its own and waited for a second at most. A directory
/// that has not answered by then is an error, the process reports no spans, and a file that
/// is made after all is taken away again if the process still runs.
///
/// A process has one reporter: this one takes the place of any the program chose before,
/// and one chosen later takes its place. Choosing it is a program's to do, and no library
/// calls this. A build without `fastrace/enable` collects nothing, and the file stays empty.
pub fn report_spans_into(directory: &Path) -> io::Result<Box<Path>> {
    let at = |error: io::Error| {
        let told = format!("the spans in {}: {error}", directory.display());
        io::Error::new(error.kind(), told)
    };
    // Nothing is kept between the two ends: the file is either taken here or still with the
    // thread that made it.
    let (made, opened) = mpsc::sync_channel(0);
    let within: Box<Path> = directory.into();
    let open = thread::Builder::new().name("clumsy-spans".into()).spawn(move || {
        // Nobody waits for a file that comes late, and it would stay empty.
        if let Err(mpsc::SendError(Ok((path, _)))) = made.send(open(&within)) {
            let _ = fs::remove_file(path);
        }
    });
    open.map_err(at)?;
    let slow = |gone| match gone {
        mpsc::RecvTimeoutError::Timeout => {
            io::Error::new(io::ErrorKind::TimedOut, format!("no answer within {OPENED:?}"))
        }
        mpsc::RecvTimeoutError::Disconnected => io::Error::other("nothing came of making the file"),
    };
    let (path, file) = opened.recv_timeout(OPENED).map_err(slow).flatten().map_err(at)?;
    let lines = Lines {
        file: Some(BufWriter::new(file)),
        detail: crate::gpu_trace::Attachment::default(),
        path: path.clone(),
    };
    fastrace::set_reporter(lines, Config::default().report_interval(REPORTED));
    Ok(path)
}

/// Make a new file for the spans of this process in `directory`, and the directory when it
/// is not there.
fn open(directory: &Path) -> io::Result<(Box<Path>, File)> {
    fs::create_dir_all(directory)?;
    let made = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let name = format!(
        "{}-{}-{:x}.jsonl",
        lifeline::host(),
        std::process::id(),
        made.as_nanos()
    );
    let path: Box<Path> = directory.join(name).into();
    let file = OpenOptions::new().write(true).create_new(true).open(&path)?;
    Ok((path, file))
}

/// Have every span that may be written by now written, and wait a second for that at most.
/// A span whose collection has not ended stays behind, and so does what a file system that
/// does not answer keeps waiting.
///
/// A member calls this or [`flush_spans_when_done`], and not `fastrace::flush`, which waits
/// until the spans are written however long that takes. A launcher does not hang up on a
/// member that has [finished](super::Attempt::finish) and still shows signs of life, so a
/// member that waited without end would hold its job without end.
///
/// A member that leaves over an error tells its launcher why [first](super::leaving): the
/// launcher counts the time until it hears.
pub fn flush_spans() {
    flush_within(FLUSHED);
}

/// Have every span that may be written by now written, as a program does once its work is
/// done and the trace of a whole run may be waiting. A process that no launcher seated
/// waits until that is done. A member waits thirty seconds at most, for the reason
/// [`flush_spans`] gives, and what is not written by then stays behind.
pub fn flush_spans_when_done() {
    match lifeline::standing() {
        Some(_) => flush_within(ENDED),
        None => fastrace::flush(),
    }
}

/// Flush on a thread of its own and wait for it, `longest` at most.
fn flush_within(longest: Duration) {
    let (done, flushed) = mpsc::channel();
    let flush = thread::Builder::new().name("clumsy-spans".into()).spawn(move || {
        fastrace::flush();
        let _ = done.send(());
    });
    // A thread that did not start writes nothing, and one that ends without a word leaves
    // nothing to wait for.
    if flush.is_ok() {
        let _ = flushed.recv_timeout(longest);
    }
}

/// A file of spans, one to a line.
struct Lines {
    /// Until a line could not be written: the lines after it are left out.
    file: Option<BufWriter<File>>,
    detail: crate::gpu_trace::Attachment,
    path: Box<Path>,
}

impl Reporter for Lines {
    fn report(&mut self, spans: Vec<SpanRecord>) {
        let Some(file) = &mut self.file else {
            return;
        };
        let mut lines = String::new();
        for mut span in spans {
            self.detail
                .with_detail(&self.path, &mut span, |span| line(&mut lines, span));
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
    fn an_announcement_carries_the_span_it_is_under() {
        let span = SpanContext::new(
            TraceId(0x0af7_6519_16cd_43dd_8448_eb21_1c80_319c),
            SpanId(0xb7ad_6b71_6920_3331),
        );
        for span in [span, span.sampled(false)] {
            let carried = Above::of(span);
            assert_eq!(carried.0[..2], [0x0a, 0xf7]);
            assert_eq!(carried.0[16..18], [0xb7, 0xad]);
            assert_eq!(carried.context(), Some(span));
        }
        assert_eq!(Above::NONE.context(), None);

        // A pass is under the span it was last announced under, and under none once it is
        // announced without one.
        let pass = u64::MAX - 7;
        taken(pass, &Above::of(span));
        assert_eq!(above(pass), Some(span));
        taken(pass, &Above::NONE);
        assert_eq!(above(pass), None);
        // No more are kept than a process has under way: the earliest give way. The numbers
        // are far from those of any other test of this process.
        let (first, last) = (pass - 2 * PASSES_KEPT as u64, pass - 1);
        for pass in first..=last {
            taken(pass, &Above::of(span));
        }
        assert!(PASSES.lock().unwrap().len() <= PASSES_KEPT);
        assert_eq!((above(first), above(last)), (None, Some(span)));
    }

    #[test]
    fn device_intervals_link_to_the_process_file() {
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../target");
        let (path, file) = open(&directory).unwrap();
        let mut lines = Lines {
            path: path.clone(),
            file: Some(BufWriter::new(file)),
            detail: Default::default(),
        };
        let attachment = path.with_extension("jsonl.gpu");
        lines.report(vec![SpanRecord {
            name: "gang.join".into(),
            ..Default::default()
        }]);
        assert!(!attachment.exists());
        let interval = |name: &'static str, id, extra: &[(&'static str, &'static str)]| SpanRecord {
            trace_id: TraceId(0xfeed),
            span_id: SpanId(id),
            name: name.into(),
            properties: [
                ("gpu.provider", "rocprofiler-sdk"),
                ("gpu.device", "2"),
                ("gpu.clock_id", "5"),
                ("gpu.start_ns", "70"),
                ("gpu.end_ns", "80"),
            ]
            .into_iter()
            .chain(extra.iter().copied())
            .map(|(k, v)| (k.into(), v.into()))
            .collect(),
            ..Default::default()
        };
        lines.report(vec![interval(
            "gpu.activity",
            11,
            &[
                ("gpu.kind", "kernel"),
                ("gpu.submission", "123"),
                ("gpu.correlation", "456"),
                ("rocprofiler.agent", "1"),
                ("rocprofiler.queue", "2"),
                ("rocprofiler.kernel", "3"),
                ("rocprofiler.dispatch", "4"),
            ],
        )]);
        lines.report(vec![interval(
            "gpu.counter",
            12,
            &[
                ("GRBM_GUI_ACTIVE", "3"),
                ("GRBM_COUNT", "8"),
                ("gpu.active_cycles_pct", "37.5"),
            ],
        )]);
        drop(lines);
        let json = fs::read_to_string(&path).unwrap();
        let bytes = fs::read(&attachment).unwrap();
        fs::remove_file(&path).unwrap();
        fs::remove_file(attachment).unwrap();
        assert!(json.contains(r#"["gpu.detail","v1:16:112"]"#));
        assert!(json.contains(r#"["gpu.detail","v1:128:112"]"#));
        assert!(json.contains(r#"["gpu.active_cycles_pct","37.5"]"#));
        assert_eq!(bytes.len(), 240);
        assert_eq!(&bytes[..16], b"CLMSYGPU\x01\0\0\0\x70\0\0\0");
        let words = |start| {
            let (words, _) = bytes[start..start + 112].as_chunks::<8>();
            words.iter().copied().map(u64::from_le_bytes).collect::<Vec<_>>()
        };
        assert_eq!(
            words(16),
            [2 << 32 | 1, 2, 0xfeed, 0, 11, 5, 70, 80, 123, 456, 1, 2, 3, 4]
        );
        assert_eq!(
            words(128),
            [
                2 << 32 | 3,
                2,
                0xfeed,
                0,
                12,
                5,
                70,
                80,
                3f64.to_bits(),
                8f64.to_bits(),
                0,
                0,
                0,
                0
            ]
        );
    }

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

    #[test]
    fn the_bytes_of_a_span_above_are_its_fields_in_order() {
        let (trace, span) = (
            0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10_u128,
            0x1112_1314_1516_1718_u64,
        );
        let above = Above::of(SpanContext::new(TraceId(trace), SpanId(span)).sampled(true));
        let mut bytes = trace.to_be_bytes().to_vec();
        bytes.extend(span.to_be_bytes());
        bytes.push(1);
        assert_eq!(above.0[..], bytes[..]);
        assert_eq!(align_of::<Spanned>(), 1);
        let read = above
            .context()
            .map(|read| (read.trace_id.0, read.span_id.0, read.sampled));
        assert_eq!(read, Some((trace, span, true)));
        assert!(Above::NONE.context().is_none());
    }
}
