//! A route moves the bytes of a transfer over one session: one transfer each way at a time,
//! chunk by chunk, and never a chunk the receiver has not asked for.

#[cfg(feature = "fastrace")]
use super::tracing;
use super::{
    attempt::{
        Announced,
        Shared,
        within,
    },
    refuse,
};
use crate::{
    IoBufMut,
    JoinHandle,
    Slice,
    buf::ReadBuffers,
    sync::LocalSemaphore,
    tagged::{
        MessageDestination,
        TaggedEndpoint,
    },
    transfer::{
        ByteSource,
        TransferReport,
    },
};
use futures_channel::oneshot;
use futures_util::{
    FutureExt as _,
    TryFutureExt as _,
    future::join,
};
use std::{
    cell::Cell,
    fmt,
    future::Future,
    io,
    ops::Range,
    pin::pin,
    rc::Rc,
    time::{
        Duration,
        Instant,
    },
};

// The tags of a session, in each direction. One transfer at a time each way keeps them few.
const CONTROL: u64 = 0;
const AGREE: u64 = 1;
const CREDIT: u64 = 2;
const DATA: u64 = 3;
/// The largest tag a route uses.
pub(super) const TAGS: u64 = DATA;

/// The most bytes that cross in one chunk, and so the most that are in flight to a receiver
/// that does not read: a session's inbox holds several chunks.
pub(super) const CHUNK: usize = 4 << 20;
const LABEL_MAX: usize = 256;
const AGREE_MAX: usize = 1 << 16;
const GOODBYE: &[u8] = b"goodbye";
/// What announces a pass, before its number, the span it is announced under and its note.
const BEGIN: &[u8] = b"begin";
/// The longest note a pass is announced with, in bytes.
pub const NOTE_MAX: usize = 1 << 12;

/// The span a pass is announced under, as the announcement carries it: the trace in sixteen
/// bytes, the span in eight and whether it is sampled in one, each number big-endian. All
/// zero when no span stands for the announcement, which is what a build that collects no
/// spans says of every pass. Every build carries it, so members of two builds are one gang.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Above(pub [u8; Self::BYTES]);

impl Above {
    pub const BYTES: usize = 16 + 8 + 1;
    /// No span stands for the announcement.
    pub const NONE: Self = Self([0; Self::BYTES]);
}

/// Where one transfer lands. The route asks for the destination of each chunk in order and
/// hands it back once it holds its bytes, before it asks for the next.
pub trait Landing {
    type Chunk: MessageDestination;

    /// The destination of the bytes `range` of the transfer.
    fn chunk(&mut self, range: Range<usize>) -> io::Result<Self::Chunk>;

    /// `chunk` holds its bytes.
    fn landed(&mut self, chunk: Self::Chunk) -> io::Result<()>;
}

/// Lands a transfer in one host buffer.
pub struct HostLanding(Option<Vec<u8>>);

impl HostLanding {
    pub fn new(bytes: usize) -> Self {
        Self(Some(Vec::with_capacity(bytes)))
    }

    /// The bytes that have landed.
    pub fn into_bytes(self) -> Vec<u8> {
        self.0.unwrap_or_default()
    }
}

impl Landing for HostLanding {
    type Chunk = Slice<Vec<u8>>;

    fn chunk(&mut self, range: Range<usize>) -> io::Result<Self::Chunk> {
        let mut buffer = self
            .0
            .take()
            .ok_or_else(|| io::Error::other("a chunk of the buffer is still out"))?;
        if range.start != buffer.len() || range.end > buffer.bytes_total() {
            return Err(io::Error::other("a chunk does not follow the bytes that have landed"));
        }
        Ok(buffer.slice_mut(range))
    }

    fn landed(&mut self, chunk: Self::Chunk) -> io::Result<()> {
        self.0 = Some(chunk.into_inner());
        Ok(())
    }
}

/// The two ends of a route did not mean the same transfer. The receiver names what it waits
/// for before a byte moves, so nothing has landed under the wrong name.
#[derive(Debug)]
pub struct Mismatch {
    /// The slot that waits for `asked`.
    pub receiver: u32,
    /// The label and length this member sends.
    pub sent: (Box<[u8]>, u64),
    /// The label and length the receiver waits for, and the offset it is at.
    pub asked: (Box<[u8]>, u64, u64),
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            receiver,
            sent: (sent, sent_bytes),
            asked: (asked, asked_bytes, offset),
        } = self;
        write!(
            f,
            "slot {receiver} waits for transfer {} of {asked_bytes} bytes at byte {offset}, and is sent transfer {} of \
             {sent_bytes} bytes",
            Label(asked),
            Label(sent),
        )
    }
}

impl std::error::Error for Mismatch {}

struct Label<'a>(&'a [u8]);

impl fmt::Display for Label<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
    }
}

/// A label both ends can name in a credit.
fn named(label: &[u8]) -> io::Result<()> {
    if label.len() > LABEL_MAX {
        return Err(io::Error::other("a transfer label is too long"));
    }
    Ok(())
}

/// What a route answers to: who ends when an exchange fails, and how long a wait on the peer
/// may take.
pub(super) trait Scope {
    /// This end, as a cause names it.
    fn here(&self) -> String;
    /// The other end, which is in the slot `slot`, as a cause names it.
    fn there(&self, slot: u32) -> String;
    /// Whether the scope still carries anything.
    fn check(&self) -> io::Result<()>;
    /// End the scope for `cause`.
    fn poison(&self, cause: &str);
    /// End the scope over `error`, and give the error to report.
    fn failed(&self, error: io::Error) -> io::Error;
    /// How long a wait on the peer may take. `None` waits for as long as the session stands.
    fn deadline(&self) -> Option<Duration>;
    /// A wait on the peer began or ended well.
    fn moved(&self);
    /// How long this process has not run so far, which no wait on the peer counts.
    fn away(&self) -> Duration;
    /// A chunk of `bytes` of a transfer has left for the peer.
    fn sent(&self, bytes: usize);
    /// A chunk of `bytes` of a transfer has landed from the peer.
    fn received(&self, bytes: usize);
    /// The peer has announced a pass under the span `above`.
    fn announce(&self, pass: Announced, above: Above);
    /// The peer has said goodbye.
    fn part(&self);
}

impl Scope for Shared {
    fn here(&self) -> String {
        format!("slot {}", self.slot)
    }

    fn there(&self, slot: u32) -> String {
        format!("slot {slot}")
    }

    fn check(&self) -> io::Result<()> {
        Shared::check(self)
    }

    fn poison(&self, cause: &str) {
        Shared::poison(self, cause);
    }

    fn failed(&self, error: io::Error) -> io::Error {
        Shared::failed(self, error)
    }

    fn deadline(&self) -> Option<Duration> {
        Some(self.pass_deadline)
    }

    fn moved(&self) {
        Shared::moved(self);
    }

    fn away(&self) -> Duration {
        Shared::away(self)
    }

    fn sent(&self, bytes: usize) {
        Shared::sent(self, bytes);
    }

    fn received(&self, bytes: usize) {
        Shared::received(self, bytes);
    }

    fn announce(&self, pass: Announced, above: Above) {
        Shared::announce(self, pass, above);
    }

    fn part(&self) {
        Shared::part(self);
    }
}

/// The way to one peer: another slot of the gang, or the same slot of another gang.
pub struct Route {
    scope: Rc<dyn Scope>,
    peer: u32,
    endpoint: Rc<TaggedEndpoint>,
    chunk: usize,
    /// Where a chunk waits between its source and the session.
    staging: ReadBuffers,
    sending: LocalSemaphore,
    receiving: LocalSemaphore,
    agreeing: LocalSemaphore,
    watcher: JoinHandle<()>,
    goodbye: Cell<Option<oneshot::Receiver<()>>>,
}

impl Route {
    pub(super) fn open(scope: Rc<dyn Scope>, peer: u32, endpoint: TaggedEndpoint, staging: ReadBuffers) -> Self {
        let endpoint = Rc::new(endpoint);
        let (heard, goodbye) = oneshot::channel();
        let watcher = crate::spawn(watch(endpoint.clone(), scope.clone(), peer, heard));
        Self {
            chunk: CHUNK.min(endpoint.max_message()).min(staging.slot_bytes()),
            scope,
            peer,
            endpoint,
            staging,
            sending: LocalSemaphore::new(1),
            receiving: LocalSemaphore::new(1),
            agreeing: LocalSemaphore::new(1),
            watcher,
            goodbye: Cell::new(Some(goodbye)),
        }
    }

    /// The slot at the other end.
    pub fn peer(&self) -> u32 {
        self.peer
    }

    /// Send the whole of `source` as the transfer `label`.
    ///
    /// The peer names the transfer it waits for before each chunk. A peer that waits for
    /// another label or length ends the attempt with a [`Mismatch`], and so does every other
    /// failure, a wait past the deadline and a send dropped part-way.
    pub async fn send(&self, label: &[u8], source: &impl ByteSource) -> io::Result<()> {
        let total = source.byte_len();
        #[cfg(feature = "fastrace")]
        let traced = tracing::Exchange::begin("gang.send", &*self.scope, self.peer, "label", label, total);
        let _turn = self.sending.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let chunks = async {
            named(label)?;
            let mut report = TransferReport {
                requested_bytes: total,
                ..Default::default()
            };
            loop {
                let offset = report.completed_bytes;
                let asked = async {
                    let space = Vec::with_capacity(16 + LABEL_MAX);
                    let (read, credit) = self.endpoint.recv_tagged(CREDIT, space).await;
                    read.map(|_| credit)
                };
                let asked = self.within("to be asked for a chunk", asked);
                #[cfg(feature = "fastrace")]
                let asked = traced.waiting(asked);
                let asked = asked.await?;
                let Some((lengths, asked_label)) = asked.split_at_checked(16) else {
                    return Err(io::Error::other("a credit is too short"));
                };
                let asked_total = u64::from_be_bytes(lengths[..8].try_into().unwrap());
                let asked_offset = u64::from_be_bytes(lengths[8..].try_into().unwrap());
                if (asked_label, asked_total, asked_offset) != (label, total as u64, offset as u64) {
                    return Err(io::Error::other(Mismatch {
                        receiver: self.peer,
                        sent: (label.into(), total as u64),
                        asked: (asked_label.into(), asked_total, asked_offset),
                    }));
                }
                let length = self.chunk.min(total - offset);
                let chunk = async {
                    let slot = self.staging.acquire_async(length).await?;
                    let slot = report.stage(source, slot).await?;
                    self.endpoint.send_tagged(DATA, slot).await.0
                };
                self.within("to hand over a chunk", chunk).await?;
                self.scope.sent(length);
                #[cfg(feature = "fastrace")]
                traced.moved(length);
                report.completed_bytes += length;
                if report.completed_bytes >= total {
                    return Ok(());
                }
            }
        };
        let sent = self.guarded("sending to", chunks).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&sent);
        sent
    }

    /// Receive the transfer `label` of exactly `bytes` into `landing`.
    ///
    /// Each chunk is asked for only once its destination waits for it, so nothing is in
    /// flight that has nowhere to land. Every failure, a wait past the deadline and a receive
    /// dropped part-way end the attempt.
    pub async fn receive(&self, label: &[u8], bytes: usize, landing: &mut impl Landing) -> io::Result<()> {
        #[cfg(feature = "fastrace")]
        let traced = tracing::Exchange::begin("gang.receive", &*self.scope, self.peer, "label", label, bytes);
        let _turn = self.receiving.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let chunks = async {
            named(label)?;
            let mut offset = 0;
            loop {
                let length = self.chunk.min(bytes - offset);
                let destination = landing.chunk(offset..offset + length)?;
                let mut credit = Vec::with_capacity(16 + label.len());
                credit.extend((bytes as u64).to_be_bytes());
                credit.extend((offset as u64).to_be_bytes());
                credit.extend(label);
                // The receive is polled first, so it waits before the credit leaves.
                let posted = self.endpoint.recv_into(DATA, length, destination);
                let asked = self.endpoint.send_tagged(CREDIT, credit);
                let chunk = self.within("for a chunk it asked for", join(posted, asked).map(Ok));
                #[cfg(feature = "fastrace")]
                let chunk = traced.waiting(chunk);
                let (landed, asked) = chunk.await?;
                asked.0?;
                landed.result?;
                landing.landed(landed.destination)?;
                self.scope.received(length);
                #[cfg(feature = "fastrace")]
                traced.moved(length);
                offset += length;
                if offset >= bytes {
                    return Ok(());
                }
            }
        };
        let received = self.guarded("receiving from", chunks).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&received);
        received
    }

    /// Check that the peer holds the same bytes under the name `what`: a digest of a plan,
    /// for one. Both ends call it in the same order. A peer that holds other bytes is
    /// [refused](super::Refusal), and the attempt ends.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        #[cfg(feature = "fastrace")]
        let traced = {
            let (what, bytes) = (what.as_bytes(), ours.len());
            tracing::Exchange::begin("gang.agree", &*self.scope, self.peer, "what", what, bytes)
        };
        let _turn = self.agreeing.acquire().await;
        #[cfg(feature = "fastrace")]
        traced.turned();
        let compared = async {
            if ours.len() > AGREE_MAX {
                return Err(io::Error::other(format!("the {what} is too long to agree on")));
            }
            let said = self.endpoint.send_tagged(AGREE, ours.to_vec());
            let heard = self.endpoint.recv_tagged(AGREE, Vec::with_capacity(AGREE_MAX));
            let both = self.within("to agree", join(said, heard).map(Ok));
            #[cfg(feature = "fastrace")]
            let both = traced.waiting(both);
            let ((said, _), (heard, theirs)) = both.await?;
            said?;
            heard?;
            if *theirs != *ours {
                let (here, there) = (self.scope.here(), self.scope.there(self.peer));
                return Err(refuse(format!("{there} holds another {what} than {here}")));
            }
            Ok(())
        };
        let agreed = self.guarded("agreeing with", compared).await;
        #[cfg(feature = "fastrace")]
        traced.ended(&agreed);
        agreed
    }

    /// Tell the peer that the pass `pass` begins under the span `above`, with `note`, which
    /// is no longer than [`NOTE_MAX`].
    pub(super) async fn announce(&self, pass: u64, above: &Above, note: &[u8]) -> io::Result<()> {
        let told = async {
            let mut begin = Vec::with_capacity(BEGIN.len() + 8 + Above::BYTES + note.len());
            begin.extend(BEGIN);
            begin.extend(pass.to_be_bytes());
            begin.extend(above.0);
            begin.extend(note);
            let sent = self.endpoint.send_tagged(CONTROL, begin).map(|(sent, _)| sent);
            self.within("to announce a pass", sent).await
        };
        self.guarded("announcing a pass to", told).await
    }

    /// Say goodbye and wait for the peer's.
    pub(super) async fn farewell(&self) -> io::Result<()> {
        let goodbye = self.goodbye.take();
        let parted = async {
            let goodbye = goodbye.ok_or_else(|| io::Error::other("goodbye was said before"))?;
            self.endpoint.send_tagged(CONTROL, GOODBYE.to_vec()).await.0?;
            let early = |_| io::Error::other("the session ended before its goodbye");
            self.within("for its goodbye", goodbye.map_err(early)).await
        };
        self.guarded("parting from", parted).await
    }

    /// Run one exchange with the peer. Its failure, or its future dropped before it ends,
    /// ends what the route answers to: the session is then part-way through and carries
    /// nothing more.
    async fn guarded<T>(&self, doing: &'static str, exchange: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        struct Underway<'a>(&'a Route, &'static str, bool);
        impl Drop for Underway<'_> {
            fn drop(&mut self) {
                let Self(route, doing, ended) = self;
                if !*ended {
                    let (here, there) = (route.scope.here(), route.scope.there(route.peer));
                    route.scope.poison(&format!("{here} gave up {doing} {there}"));
                }
            }
        }
        self.scope.check()?;
        let mut underway = Underway(self, doing, false);
        let outcome = exchange.await;
        underway.2 = true;
        outcome.map_err(|error| {
            let typed = error
                .get_ref()
                .is_some_and(|inner| inner.is::<Mismatch>() || inner.is::<super::Refusal>());
            let error = if typed {
                error
            } else {
                let (here, there) = (self.scope.here(), self.scope.there(self.peer));
                io::Error::new(error.kind(), format!("{here} {doing} {there}: {error}"))
            };
            self.scope.failed(error)
        })
    }

    /// Bound a wait on the peer by the deadline of what the route answers to, when it has one.
    /// The deadline counts the time this process runs, as every deadline of a pass
    /// [does](within).
    pub(super) async fn within<T>(&self, what: &str, wait: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        let started = Instant::now();
        let Some(deadline) = self.scope.deadline() else {
            self.scope.moved();
            let outcome = wait.await;
            if outcome.is_ok() {
                self.scope.moved();
            }
            return outcome;
        };
        // A member that begins a wait has come out of what it computed before it, so the wait
        // is counted apart from that: each has the deadline of its own.
        self.scope.moved();
        let mut wait = pin!(wait);
        let away = || self.scope.away();
        let before = away();
        let mut outcome = within(away, deadline, wait.as_mut()).await;
        if outcome.is_none() {
            // The deadline also ran while this thread was busy elsewhere, in a kernel of its
            // own for one. What it waits for may sit unread in the socket, so now that the
            // thread is free the wait gets a short while more.
            let grace = (deadline / 8).min(Duration::from_millis(250));
            outcome = within(away, grace, wait).await;
        }
        let Some(outcome) = outcome else {
            let stopped = away().saturating_sub(before);
            let waited = started.elapsed().saturating_sub(stopped);
            let stopped = match stopped {
                Duration::ZERO => String::new(),
                stopped => format!(", and did not run for {stopped:?} besides"),
            };
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("it waited {waited:?} {what}{stopped}"),
            ));
        };
        // A wait on the peer that ends well is a sign that this member is not stuck.
        if outcome.is_ok() {
            self.scope.moved();
        }
        outcome
    }
}

impl Drop for Route {
    fn drop(&mut self) {
        self.watcher.abort();
    }
}

/// Take the passes the peer announces until its goodbye. A session that ends without one ends
/// what the route answers to, whether or not anything waits on it at the time.
async fn watch(endpoint: Rc<TaggedEndpoint>, scope: Rc<dyn Scope>, peer: u32, heard: oneshot::Sender<()>) {
    let cause = loop {
        let space = Vec::with_capacity(BEGIN.len() + 8 + Above::BYTES + NOTE_MAX);
        let (read, said) = endpoint.recv_tagged(CONTROL, space).await;
        if let Err(error) = read {
            let there = scope.there(peer);
            break format!("the session with {there} ended before its goodbye: {error}");
        }
        if said == GOODBYE {
            scope.part();
            // Nobody waits for it yet when this member has more to do.
            let _ = heard.send(());
            return;
        }
        let begun = said.strip_prefix(BEGIN).and_then(|begun| begun.split_first_chunk());
        let begun = begun.and_then(|(pass, begun)| Some((pass, begun.split_first_chunk()?)));
        let Some((pass, (above, note))) = begun else {
            break format!("{} said something no route knows", scope.there(peer));
        };
        let pass = Announced {
            pass: u64::from_be_bytes(*pass),
            from: peer,
            note: note.into(),
        };
        scope.announce(pass, Above(*above));
    };
    scope.poison(&cause);
}
