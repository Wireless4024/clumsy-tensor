//! A cohort is the gangs of one job that compute the same thing side by side, joined slot by
//! slot to one of them, the hub.
//!
//! Every member of another gang, a [spoke](Spoke), holds one session to the member of the hub
//! gang in its own slot. The hub's member in slot 0 is the [publisher](Publisher): it opens
//! numbered [windows](Window) and alone decides what each comes to. Every other member of the
//! hub is a [relay](Relay): it holds one session to the publisher, passes what the publisher
//! says on to the spokes in its slot, and tells the publisher what it finds there.
//!
//! In a window the hub can [broadcast](Publisher::broadcast) entries to the spokes of
//! each slot. A full slot can also [exchange unequal shards](Publisher::shards)
//! over the hub links. The members of a slot [reduce](Publisher::reduce) entries together:
//! one takes the shares and sends the result back. The publisher need not be on the
//! path between two spokes. Each spoke [reports](Spoke::report), each relay
//! [reports on its slot](Relay::report), and the publisher [decides](Publisher::decide)
//! once for every slot. A report carries a short note of its member's, and before anyone
//! hears a decision the publisher's program is handed the verdict and every note, to
//! write down what it must.
//!
//! Once a cohort has gathered, the loss of a spoke is a value at the hub and never the end of
//! the hub's attempt. Surviving members complete the row, possibly with partial results,
//! and the window is void for every member once it is decided, whichever slot the gang
//! was lost in. A gang that is out in one slot is out in all: before the publisher opens a
//! window, every member of the hub closes its session with each gang the publisher knows to
//! be out, and the window opens without them under the next generation. A relay says to the
//! publisher whom it holds whenever that changes, so a gang that a relay finds out after it
//! reported on a window is out before the next one. When the relay's word is still on its
//! way as that window opens, the gang is sealed into it, and it is void for it. The hub
//! times a spoke: each of its waits on one has the deadline of a pass. A
//! spoke waits for the hub as long as the session stands, and a spoke that loses its hub ends
//! its own attempt. The publisher and a relay wait for each other the same way, and either
//! ends its attempt when it loses the other.
//!
//! A gang that was lost can come back as a later incarnation. Every member of the hub goes on
//! answering where it listened, and holds the member in its slot of a later incarnation of a
//! gang of the job that calls: its session with the earlier incarnation ends there, and the
//! caller is held to everything the cohort [agreed](Publisher::agree). A member that still
//! gathers seats the caller instead, in the place of the earlier incarnation. Every relay
//! says to the publisher whom it holds in its slot, once it has gathered and whenever that
//! changes, and the publisher goes by what each said last. A gang that the publisher and
//! every relay hold this way [asks](Publisher::asking), and is no part of any window until
//! the publisher's program [takes it back](Publisher::admit). One the publisher seats is in
//! its first window: the publisher's gather lasts until every relay that has gathered holds
//! that gang too. The next window is then sealed with a gang that was taken back under a
//! generation of its own, and each member of the hub makes the caller it holds a session of
//! that window. Nobody waits for a caller there: a gang that was lost in a slot since the
//! member there said that it holds it is out of the cohort, which voids the window and puts
//! the gang out again. The cohort checks nothing of what a gang that comes back holds: to
//! bring it to the state the next window opens on is the program's. A gang that asks waits
//! as long as the hub's end of the cohort stands. A hub that finishes without it closes its
//! session with no goodbye, and its attempt fails.
//!
//! What crosses holds no tensor: counters, a verdict, notes and bytes whose meaning is the
//! program's.

use super::{
    Attempt,
    Counterpart,
    HostLanding,
    Identity,
    Route,
    attempt::{
        Announced,
        Shared,
    },
    refuse,
    route::{
        Above,
        NOTE_MAX,
        Scope,
    },
    slots::{
        CardChoice,
        RouteChoice,
        TransportChoice,
    },
    wire::{
        Reader,
        Writer,
        malformed,
        receive_frame,
        send_frame,
    },
};
use crate::{
    JoinHandle,
    net::{
        TcpListener,
        TcpStream,
    },
};
use futures_util::{
    future::{
        Either,
        join as both,
        join_all,
        select,
        try_join,
    },
    stream::{
        FuturesUnordered,
        StreamExt,
    },
};
use std::{
    cell::{
        Cell,
        OnceCell,
        RefCell,
    },
    collections::VecDeque,
    future::{
        Future,
        poll_fn,
    },
    io::{
        self,
        Write as _,
    },
    net::Shutdown,
    pin::pin,
    rc::Rc,
    task::{
        Poll,
        Waker,
    },
    time::Duration,
};
use zerocopy::{
    IntoBytes,
    byteorder::big_endian::{
        U32,
        U64,
    },
};

mod reduction;
mod shards;

pub use shards::Shards;

const PREAMBLE: &str = "clumsy cohort session 7";

// What one end says to the other, ahead of its fields.
const OPEN: u8 = 1;
const OUTCOME: u8 = 2;
const EXPEL: u8 = 3;
const REPORT: u8 = 4;
const COLUMN: u8 = 5;
const HOLDS: u8 = 6;
const INCOMPLETE: u8 = 7;

// Which way a transfer of a window goes.
const TERM: u8 = 0;
const SUM: u8 = 1;
const READY: u8 = 2;
const BROADCAST: u8 = 3;
const GATHER: u8 = 4;
const SCATTER: u8 = 5;

/// One incarnation of one gang.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Member {
    pub gang: u32,
    pub incarnation: u64,
}

/// One round of the cohort, as the hub opened it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Window {
    /// Changes whenever the membership does: when gangs are expelled, and when gangs are
    /// taken back.
    pub generation: u64,
    /// The windows of a hub are numbered in order.
    pub number: u64,
    /// The gangs that take part, in the order of their numbers. The hub's own is among them.
    pub sealed: Box<[Member]>,
    /// The version of the state every member computes the window from.
    pub state: u64,
    /// What the hub says of the window. Its meaning is the program's.
    pub note: Box<[u8]>,
}

/// What a window comes to.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Verdict {
    /// Every sealed gang holds the window's results and applies them.
    Commit,
    /// The membership stands and nobody applies the window.
    Skip,
    /// A sealed gang was lost inside the window, and nobody applies it.
    Void,
}

/// The hub's decision on one window.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Outcome {
    pub window: u64,
    pub verdict: Verdict,
    /// What the hub says of its decision. Its meaning is the program's.
    pub note: Box<[u8]>,
}

/// What a member found in a window's results.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Finding {
    Holds,
    /// The member would not apply the window.
    Veto,
}

/// What the publisher holds of a window once it is decided and before any member hears: the
/// verdict, and the note of every member of a sealed gang that stands.
pub struct Reports<'a> {
    verdict: Verdict,
    notes: &'a [(Member, u32, Box<[u8]>)],
}

impl Reports<'_> {
    /// What the window comes to. The program reads it and cannot change it.
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// The note of each member that reported, with its gang and its slot, in the order of the
    /// gangs' numbers and then of the slots. The publisher's own is among them. A gang that is
    /// out of the cohort has none, so the notes of a [void](Verdict::Void) window are not
    /// those of every sealed gang.
    pub fn notes(&self) -> impl Iterator<Item = (Member, u32, &[u8])> {
        self.notes.iter().map(|(member, slot, note)| (*member, *slot, &**note))
    }
}

// What a relay's word holds beside the notes: its tag, the window, its finding and two counts.
const COLUMN_FIXED: usize = 1 + 8 + 1 + 4 + 4;
// What a relay's word holds of each gang beside its note: the gang as one that is out, and
// the gang and the length of its note.
const COLUMN_EACH: usize = 12 + 4 + 4;

/// The longest note a report carries in a job of `gangs` gangs. A relay says the notes of
/// every gang in its slot in one word, which holds [`NOTE_MAX`](super::NOTE_MAX) bytes, so
/// the more gangs a job has the shorter each note is. In a job of more than 204 gangs that
/// word can outgrow what one holds with no note in it at all.
pub fn report_note_max(gangs: u32) -> usize {
    let each = (NOTE_MAX - COLUMN_FIXED) / gangs.max(1) as usize;
    each.saturating_sub(COLUMN_EACH)
}

// What a window's word holds beside its note: its tag, its generation, its number, its state
// and the count of its gangs.
const OPEN_FIXED: usize = 1 + 8 + 8 + 8 + 4;
// What a window's word holds of each gang it is sealed with: its number and its incarnation.
const OPEN_EACH: usize = 4 + 8;
// What an outcome's word holds beside its note: its tag, its window and its verdict.
const OUTCOME_FIXED: usize = 1 + 8 + 1;

/// The longest note a window is opened with in a job of `gangs` gangs. A window is said in
/// one word with the gangs it is sealed with, and the bound is that of a window sealed with
/// every gang, so a note that fits once fits whichever gangs stand.
pub fn window_note_max(gangs: u32) -> usize {
    NOTE_MAX.saturating_sub(OPEN_FIXED + OPEN_EACH * gangs as usize)
}

/// The longest note an outcome carries, which is said in one word with its window and its
/// verdict.
pub const OUTCOME_NOTE_MAX: usize = NOTE_MAX - OUTCOME_FIXED;

/// A member's own check of a note it says in a job of `gangs` gangs, where `what` holds
/// `longest` bytes of one. A note that is too long ends the attempt of the member that says
/// it, as any failure of that member does: its gang's with it, and for a member of the hub
/// the job's epoch. The note is checked where it is said, so no member hears it.
fn short(own: &Shared, what: &str, gangs: u32, longest: usize, note: &[u8]) -> io::Result<()> {
    if note.len() > longest {
        let long = format!(
            "the note of {what} takes {} bytes, and in a job of {gangs} gangs it holds {longest}",
            note.len()
        );
        return Err(own.failed(io::Error::other(long)));
    }
    Ok(())
}

/// The windows whose outcome a member has taken. An outcome is taken once: one that comes
/// again, or for an earlier window, changes nothing.
#[derive(Default)]
struct Ledger(Cell<Option<u64>>);

impl Ledger {
    fn take(&self, window: u64) -> bool {
        if self.0.get().is_some_and(|last| window <= last) {
            return false;
        }
        self.0.set(Some(window));
        true
    }
}

/// What the other end of a cohort session is to this one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Peer {
    /// A member of a spoke gang, at a member of the hub. Its loss is a value there, and each
    /// wait on it has the deadline of a pass.
    Spoke,
    /// The hub's member in the same slot, at a member of a spoke gang. Its loss ends the
    /// spoke's attempt, and a wait on it lasts as long as the session stands.
    Hub,
    /// Another member of the hub gang: a relay at the publisher, the publisher at a relay.
    /// The loss of either ends the attempt of the other, and a wait on it lasts as long as
    /// the session stands.
    Own,
    /// A route between spokes, scoped to a window. Only the control sessions decide membership.
    Direct,
}

/// One end of a cohort session: what its route answers to.
struct End {
    own: Rc<Shared>,
    session: TcpStream,
    /// The gang at the other end.
    peer: Member,
    /// The slot of the member at the other end.
    slot: u32,
    kind: Peer,
    lost: OnceCell<Box<str>>,
    /// How many times the peer has said something. What is said is numbered, so both ends
    /// hold the same order.
    heard: Cell<u64>,
    /// What the peer has said and nobody has heard yet, each word with the span it was said
    /// under.
    said: RefCell<VecDeque<(Announced, Above)>>,
    /// At the publisher, [whom the relay at the other end holds](Seats::held) in its slot, as
    /// it said last. Nothing until it has said so, which it does once it has gathered.
    holds: RefCell<Option<Box<[u64]>>>,
    parted: Cell<bool>,
    waiting: RefCell<Option<Waker>>,
}

impl End {
    fn lost(&self) -> bool {
        self.lost.get().is_some()
    }

    /// The peer is out of the cohort: its session ended, or it said goodbye.
    fn gone(&self) -> bool {
        self.lost() || self.parted.get()
    }

    /// Whether the relay at the other end holds `member` in its slot, as it said last. A
    /// relay that has not said whom it holds still gathers, and `silent` is the answer for it.
    fn names(&self, member: Member, silent: bool) -> bool {
        let at = (member.gang as usize).checked_sub(1);
        match &*self.holds.borrow() {
            Some(holds) => at.and_then(|at| holds.get(at)) == Some(&member.incarnation),
            None => silent,
        }
    }

    /// The other end, as a cause names it.
    fn there(&self) -> String {
        match self.kind {
            Peer::Own => format!("slot {} of the hub", self.slot),
            Peer::Spoke | Peer::Hub | Peer::Direct => format!("gang {} slot {}", self.peer.gang, self.slot),
        }
    }

    fn standing(&self) -> io::Result<()> {
        self.own.check()?;
        match self.lost.get() {
            Some(cause) => Err(io::Error::other(format!(
                "the session with {} carries nothing any more: {cause}",
                self.there()
            ))),
            None => Ok(()),
        }
    }

    /// End the session for `cause`. The first cause is the one kept.
    fn lose(&self, cause: &str) {
        if self.lost.set(cause.into()).is_err() {
            return;
        }
        let _ = self.session.shutdown(Shutdown::Both);
        match self.kind {
            Peer::Spoke => {
                let line = format!(
                    "clumsy gang: {} slot {} lost gang {}: {cause}\n",
                    self.own.gang, self.own.slot, self.peer.gang
                );
                let _ = io::stderr().write_all(line.as_bytes());
                // Whom this member holds has changed, for whoever waits on that.
                self.own.wake();
            }
            Peer::Hub => self.own.poison(&format!("the hub is gone: {cause}")),
            Peer::Direct => self.own.wake(),
            Peer::Own => self.own.poison(&format!("{} is gone: {cause}", self.there())),
        }
        self.wake();
    }

    fn wake(&self) {
        if let Some(waiting) = self.waiting.take() {
            waiting.wake();
        }
    }

    /// What the peer says next, or nothing once it has said goodbye. What it said before the
    /// session ended is still heard.
    async fn next(&self) -> io::Result<Option<(Announced, Above)>> {
        poll_fn(|cx| {
            if let Some(said) = self.said.borrow_mut().pop_front() {
                return Poll::Ready(Ok(Some(said)));
            }
            if let Err(ended) = self.standing() {
                return Poll::Ready(Err(ended));
            }
            if self.parted.get() {
                return Poll::Ready(Ok(None));
            }
            *self.waiting.borrow_mut() = Some(cx.waker().clone());
            Poll::Pending
        })
        .await
    }
}

impl Scope for End {
    fn here(&self) -> String {
        format!("gang {} slot {}", self.own.gang.gang, self.own.slot)
    }

    fn there(&self, _slot: u32) -> String {
        End::there(self)
    }

    fn check(&self) -> io::Result<()> {
        self.standing()
    }

    fn ended(&self) -> super::route::Ended<'_> {
        Box::pin(self.own.until(|_| self.standing().err()))
    }

    fn poison(&self, cause: &str) {
        self.lose(cause);
    }

    fn failed(&self, error: io::Error) -> io::Error {
        if let Err(ended) = self.standing() {
            return super::attempt::LateRefusal::default().answer(ended, error);
        }
        self.lose(&error.to_string());
        error
    }

    fn deadline(&self) -> Option<Duration> {
        matches!(self.kind, Peer::Spoke | Peer::Direct).then_some(self.own.pass_deadline)
    }

    fn moved(&self) {
        self.own.moved();
    }

    fn away(&self) -> Duration {
        self.own.away()
    }

    fn sent(&self, bytes: usize) {
        self.own.sent(bytes);
    }

    fn received(&self, bytes: usize) {
        self.own.received(bytes);
    }

    fn announce(&self, pass: Announced, above: Above) {
        if pass.pass != self.heard.replace(self.heard.get() + 1) {
            return self.lose("a cohort session lost its order");
        }
        // The publisher asks whom its relays hold while it hears nobody, between two windows
        // for one. So that word is taken as it comes, and no wait on the session sees it.
        if (self.kind, self.own.slot) == (Peer::Own, 0) && pass.note.first() == Some(&HOLDS) {
            match held(&pass.note[1..]) {
                Ok(holds) => {
                    self.holds.replace(Some(holds));
                    self.own.wake();
                }
                Err(error) => self.lose(&error.to_string()),
            }
            return;
        }
        self.said.borrow_mut().push_back((pass, above));
        self.wake();
    }

    fn part(&self) {
        self.parted.set(true);
        self.wake();
        // Whom this member holds has changed, for whoever waits on that.
        self.own.wake();
    }
}

/// One cohort session and what has crossed it.
struct Link {
    end: Rc<End>,
    /// Where the peer joined. A spoke can disappear between readiness and the hub's
    /// introduction; asking a disconnected socket then would fail the hub itself.
    address: std::net::SocketAddr,
    route: Route,
    /// How many times this end has said something. What is said is numbered, so both ends
    /// hold the same order.
    told: Cell<u64>,
    /// The span the word last heard was said under. A window is opened under one, in a
    /// build that has spans, and no other word is under any.
    above: Cell<Above>,
    /// The gang is expelled: the member here has closed its session with it, or parted from
    /// it when it had said goodbye.
    expelled: Cell<bool>,
    /// This end has said goodbye.
    left: Cell<bool>,
    /// How many of its member's agreements a spoke has been held to, and whether a wait is
    /// holding it to the next.
    agreed: Cell<usize>,
    agreeing: Cell<bool>,
}

impl Link {
    /// Open the session with the member in `slot` of the gang `peer`, which is `kind` to this
    /// one. Each session has the slots of its own, so a peer that takes nothing holds up no
    /// other.
    async fn open(own: &Rc<Shared>, session: TcpStream, peer: Member, slot: u32, kind: Peer) -> io::Result<Self> {
        let end = Rc::new(End {
            own: own.clone(),
            session: session.clone(),
            peer,
            slot,
            kind,
            lost: OnceCell::new(),
            heard: Cell::new(0),
            said: RefCell::default(),
            holds: RefCell::default(),
            parted: Cell::new(false),
            waiting: RefCell::default(),
        });
        Ok(Self {
            address: session.peer_addr()?,
            route: Route::over(
                end.clone(),
                slot,
                session,
                RouteChoice::default(),
                TransportChoice::default(),
                CardChoice::default(),
                // What a cohort carries lies in host memory at both of its ends.
                None,
            )
            .await?,
            end,
            told: Cell::new(0),
            above: Cell::new(Above::NONE),
            expelled: Cell::new(false),
            left: Cell::new(false),
            agreed: Cell::new(0),
            agreeing: Cell::new(false),
        })
    }

    /// Say `said`, which [fits](fits) one word, to the peer.
    async fn say(&self, said: Vec<u8>) -> io::Result<()> {
        self.say_under(said, &Above::NONE).await
    }

    /// Say `said`, which [fits](fits) one word, to the peer, as said under the span `above`.
    ///
    /// Two tasks may say words on one session, as a relay's program and the task that
    /// [says whom it holds](tell) do: a word takes its number and asks for its turn to be
    /// written in one step, and the turns are given in the order they were asked for.
    async fn say_under(&self, said: Vec<u8>, above: &Above) -> io::Result<()> {
        let number = self.told.replace(self.told.get() + 1);
        self.route.announce(number, above, &said).await
    }

    /// What the peer says next, or nothing once it has said goodbye.
    async fn hear(&self) -> io::Result<Option<Box<[u8]>>> {
        let Some((said, above)) = self.end.next().await? else {
            return Ok(None);
        };
        self.above.set(above);
        Ok(Some(said.note))
    }

    /// Say goodbye and wait for the peer's own. A link parts once.
    async fn part(&self) {
        if !self.left.replace(true) {
            let _ = self.route.farewell().await;
        }
    }

    /// The report on `window` from this spoke, which has the deadline of a pass to say it:
    /// the state it computed from, what it found and its note, which is no longer than
    /// `longest`. A spoke that says anything else, or nothing in time, is lost.
    async fn reported(&self, window: u64, longest: usize) -> Option<Report> {
        let heard = match self.route.within("for a report", self.hear()).await {
            Ok(heard) => heard,
            Err(late) if late.kind() == io::ErrorKind::TimedOut => {
                self.end.lose("it did not report within the deadline of a pass");
                return None;
            }
            Err(_) => return None,
        };
        let read = |said: &[u8]| {
            let mut from = Reader(said);
            let tag = from.u8().ok()?;
            if !matches!(tag, REPORT | INCOMPLETE) || from.u64().ok()? != window {
                return None;
            }
            let (state, found) = (from.u64().ok()?, finding(from.u8().ok()?).ok()?);
            Some((state, found, Box::<[u8]>::from(from.0), tag == INCOMPLETE))
        };
        match heard.and_then(|said| read(&said)) {
            Some((_, _, note, _)) if note.len() > longest => {
                let long = note.len();
                self.end.lose(&format!(
                    "its note on window {window} takes {long} bytes, and a report holds {longest}"
                ));
                None
            }
            None => {
                self.end.lose(&format!("it did not report on window {window}"));
                None
            }
            report => report,
        }
    }

    /// What this relay says of `window` in its slot: what it found there, the gangs that are
    /// out of the cohort there, and the note of each gang that reported there, its own among
    /// them. A relay that says anything else ends this member's attempt.
    async fn column(&self, window: u64) -> io::Result<Said> {
        let read = |said: Option<Box<[u8]>>| {
            let said = said.ok_or_else(|| malformed("a relay parted inside a window"))?;
            let mut from = Reader(&said);
            if (from.u8()?, from.u64()?) != (COLUMN, window) {
                return Err(malformed("a relay did not report on the window that is open"));
            }
            let found = finding(from.u8()?)?;
            let out = (0..from.u32()?).map(|_| member(&mut from));
            let out = out.collect::<io::Result<Vec<Member>>>()?;
            let mut notes = Vec::new();
            for _ in 0..from.u32()? {
                let gang = from.u32()?;
                notes.push((gang, from.bytes()?.into()));
            }
            from.end()?;
            Ok((found, out, notes))
        };
        read(self.hear().await?).map_err(|error| self.end.failed(error))
    }
}

/// One end says no more than [`NOTE_MAX`] bytes in one word, and `said` is the word for
/// `what`.
fn fits(said: &[u8], what: &str) -> io::Result<()> {
    if said.len() > NOTE_MAX {
        let long = format!("{what} takes {} bytes to say, and a word holds {NOTE_MAX}", said.len());
        return Err(io::Error::other(long));
    }
    Ok(())
}

/// The bytes that name one entry of a window on a route, one way: big-endian fields with nothing
/// between them.
#[derive(IntoBytes)]
#[repr(C)]
struct Label {
    way: u8,
    generation: U64,
    number: U64,
    entry: U32,
}

fn label(way: u8, window: &Window, entry: u32) -> [u8; 21] {
    zerocopy::transmute!(Label {
        way,
        generation: U64::new(window.generation),
        number: U64::new(window.number),
        entry: U32::new(entry),
    })
}

fn expel(member: Member) -> Vec<u8> {
    let mut said = vec![EXPEL];
    said.extend(member.gang.to_be_bytes());
    said.extend(member.incarnation.to_be_bytes());
    said
}

fn outcome(outcome: &Outcome) -> Vec<u8> {
    let mut said = vec![OUTCOME];
    said.extend(outcome.window.to_be_bytes());
    said.push(match outcome.verdict {
        Verdict::Commit => 0,
        Verdict::Skip => 1,
        Verdict::Void => 2,
    });
    said.extend(&*outcome.note);
    said
}

fn open(window: &Window) -> Vec<u8> {
    let mut said = vec![OPEN];
    said.extend(window.generation.to_be_bytes());
    said.extend(window.number.to_be_bytes());
    said.extend(window.state.to_be_bytes());
    said.extend((window.sealed.len() as u32).to_be_bytes());
    for member in &window.sealed {
        said.extend(member.gang.to_be_bytes());
        said.extend(member.incarnation.to_be_bytes());
    }
    said.extend(&*window.note);
    said
}

fn member(from: &mut Reader<'_>) -> io::Result<Member> {
    Ok(Member {
        gang: from.u32()?,
        incarnation: from.u64()?,
    })
}

/// The first field in which two gangs are not of one cohort.
fn apart(ours: &Identity, theirs: &Identity) -> Option<&'static str> {
    [
        ("job", ours.job != theirs.job),
        ("job epoch", ours.epoch != theirs.epoch),
        ("slot count", ours.slots != theirs.slots),
        ("credential", ours.credential != theirs.credential),
    ]
    .into_iter()
    .find_map(|(field, differs)| differs.then_some(field))
}

/// The other end of a session that has not carried anything yet: its gang, its slot and the
/// hub or reducer it means.
async fn introduced(session: &TcpStream, ours: &Identity) -> io::Result<(Member, u32, Member)> {
    let fields = receive_frame(session).await?;
    let mut from = Reader(&fields);
    if &*from.text()? != PREAMBLE {
        return Err(malformed("the other end does not open a cohort session"));
    }
    let theirs = Identity::read(&mut from)?;
    let slot = from.u32()?;
    let meant = member(&mut from)?;
    from.end()?;
    if let Some(field) = apart(ours, &theirs) {
        return Err(io::Error::other(format!(
            "the other end's {field} is not that of {ours}"
        )));
    }
    let theirs = Member {
        gang: theirs.gang,
        incarnation: theirs.incarnation,
    };
    Ok((theirs, slot, meant))
}

fn preamble(ours: &Identity, slot: u32, meant: Member) -> Vec<u8> {
    let mut out = Writer::default();
    out.text(PREAMBLE);
    ours.write(&mut out);
    out.u32(slot);
    out.u32(meant.gang);
    out.u64(meant.incarnation);
    out.frame()
}

fn of(gang: &Identity) -> Member {
    Member {
        gang: gang.gang,
        incarnation: gang.incarnation,
    }
}

/// The state, finding and note, and whether a direct route failed during the window.
type Report = (u64, Finding, Box<[u8]>, bool);

/// What a relay says of a window in its slot: what it found there, the gangs that are out
/// there, and the note of each gang that reported there.
type Said = (Finding, Vec<Member>, Vec<(u32, Box<[u8]>)>);

fn report(window: u64, state: u64, finding: Finding, note: &[u8], incomplete: bool) -> Vec<u8> {
    let mut said = vec![if incomplete { INCOMPLETE } else { REPORT }];
    said.extend(window.to_be_bytes());
    said.extend(state.to_be_bytes());
    said.push(finding as u8);
    said.extend(note);
    said
}

fn column(window: u64, finding: Finding, out: &[Member], notes: &[(u32, &[u8])]) -> Vec<u8> {
    let mut said = vec![COLUMN];
    said.extend(window.to_be_bytes());
    said.push(finding as u8);
    said.extend((out.len() as u32).to_be_bytes());
    for member in out {
        said.extend(member.gang.to_be_bytes());
        said.extend(member.incarnation.to_be_bytes());
    }
    said.extend((notes.len() as u32).to_be_bytes());
    for (gang, note) in notes {
        said.extend(gang.to_be_bytes());
        said.extend((note.len() as u32).to_be_bytes());
        said.extend(*note);
    }
    said
}

/// What a relay says it holds in its slot: the incarnation of each gang but the hub's, in the
/// order of the gangs' numbers, and 0 for a gang it holds none of. It is what the slot holds
/// now, and takes the place of what the relay said before. A [column](column) says which
/// gangs were out in a window, and a verdict is made of that alone: a gang that comes to a
/// slot inside a window it was no part of there is held, and the window lacks its share.
fn holds(held: &[u64]) -> Vec<u8> {
    let mut said = vec![HOLDS];
    for incarnation in held {
        said.extend(incarnation.to_be_bytes());
    }
    said
}

/// Whom a relay [says it holds](holds), without the word's tag.
fn held(said: &[u8]) -> io::Result<Box<[u64]>> {
    let (held, rest) = said.as_chunks::<8>();
    if !rest.is_empty() {
        return Err(malformed("a relay did not say whom it holds"));
    }
    Ok(held
        .iter()
        .map(|incarnation| u64::from_be_bytes(*incarnation))
        .collect())
}

fn finding(said: u8) -> io::Result<Finding> {
    match said {
        0 => Ok(Finding::Holds),
        1 => Ok(Finding::Veto),
        _ => Err(malformed("a finding no member of a cohort knows")),
    }
}

/// What the publisher says to those that follow it, and a relay after it.
enum Word {
    Open(Window),
    Outcome(Outcome),
    Expel(Member),
}

fn word(said: &[u8]) -> io::Result<Word> {
    let mut from = Reader(said);
    Ok(match from.u8()? {
        OPEN => {
            let (generation, number, state) = (from.u64()?, from.u64()?, from.u64()?);
            let sealed = (0..from.u32()?).map(|_| member(&mut from));
            Word::Open(Window {
                generation,
                number,
                sealed: sealed.collect::<io::Result<_>>()?,
                state,
                note: from.0.into(),
            })
        }
        OUTCOME => {
            let window = from.u64()?;
            let verdict = match from.u8()? {
                0 => Verdict::Commit,
                1 => Verdict::Skip,
                2 => Verdict::Void,
                _ => return Err(malformed("a verdict no member of a cohort knows")),
            };
            Word::Outcome(Outcome {
                window,
                verdict,
                note: from.0.into(),
            })
        }
        EXPEL => {
            let expelled = member(&mut from)?;
            from.end()?;
            Word::Expel(expelled)
        }
        _ => return Err(malformed("a word no member of a cohort knows")),
    })
}

/// Wait until the sessions `joining` opens stand, for no longer than `deadline`. A member
/// that is `late` ends its attempt. Nobody expects it to move anything while the others
/// come, so it is idle meanwhile.
async fn joined<T>(
    own: &Rc<Shared>,
    deadline: Duration,
    joining: impl Future<Output = io::Result<T>>,
    late: &str,
) -> io::Result<T> {
    let _idle = own.waiting();
    let Some(joined) = own.within(deadline, joining).await else {
        let late = format!("gang {} slot {} {late}", own.gang.gang, own.slot);
        return Err(own.failed(io::Error::new(io::ErrorKind::TimedOut, late)));
    };
    joined.map_err(|error| own.failed(error))
}

/// Whom a member of the hub seats: what the caller is to it, its gang and its slot.
type Place = (Peer, u32, u32);

/// What a member of the hub has seated while it gathers.
#[derive(Default)]
struct Seated {
    /// Each place a caller has, and the incarnation that called for it last.
    taken: Vec<(Place, u64)>,
    /// The sessions that were opened: no more than one for a place, and that one of the
    /// incarnation the place is taken by.
    links: Vec<Link>,
}

/// Answer one caller of a member of the hub: a spoke in this member's slot, or, at the
/// publisher, another member of the hub gang. A caller is answered when nobody of its own
/// incarnation or of a later one has its place among `seated`, and has it from then on
/// unless its session fails to open. A later incarnation of a gang says that the earlier one
/// is over: this member's session with the earlier one ends as the later one takes the
/// place, which is empty until the later one's session stands.
async fn answer(own: &Rc<Shared>, session: TcpStream, gangs: u32, seated: &RefCell<Seated>) -> io::Result<()> {
    session.set_nodelay(true)?;
    let hub = of(&own.gang);
    let (caller, slot, meant) = introduced(&session, &own.gang).await?;
    let kind = if caller == hub { Peer::Own } else { Peer::Spoke };
    let known = match kind {
        Peer::Own => own.slot == 0 && (1..own.gang.slots).contains(&slot),
        _ => slot == own.slot && (1..gangs).contains(&caller.gang),
    };
    let place = (kind, caller.gang, slot);
    let later = "a later incarnation of its gang called";
    {
        let mut seated = seated.borrow_mut();
        let held = |(held, by): &(Place, u64)| *held == place && *by >= caller.incarnation;
        if !known || meant != hub || seated.taken.iter().any(held) {
            return Err(io::Error::other("the caller is no member this one still waits for"));
        }
        seated.taken.retain(|(held, _)| *held != place);
        seated.taken.push((place, caller.incarnation));
        let earlier = |link: &mut Link| (link.end.kind, link.end.peer.gang, link.end.slot) == place;
        for earlier in seated.links.extract_if(.., earlier) {
            earlier.end.lose(later);
        }
    }
    let opened = async {
        send_frame(&session, preamble(&own.gang, own.slot, hub)).await?;
        Link::open(own, session.clone(), caller, slot, kind).await
    };
    let opened = opened.await;
    let mut seated = seated.borrow_mut();
    let taken = (place, caller.incarnation);
    match opened {
        Ok(link) if seated.taken.contains(&taken) => {
            own.adopt(link.end.session.clone());
            seated.links.push(link);
            Ok(())
        }
        // The place went to a later incarnation while this session opened.
        Ok(link) => {
            link.end.lose(later);
            Err(io::Error::other(later))
        }
        Err(error) => {
            seated.taken.retain(|held| *held != taken);
            Err(error)
        }
    }
}

/// Take the sessions a member of the hub gathers: one from the member in its slot of each
/// other gang of the job, which has `gangs` of them, and at the publisher one from each other
/// member of the hub. A caller that is none of them, or that fails before its session stands,
/// is left out, and whoever it stood for may call again. A gang that the launcher starts
/// again meanwhile calls as a later incarnation: it is seated in the place of the earlier
/// one, whose session ends here. The callers are answered side by side, so one that says
/// nothing holds up no other.
///
/// The publisher's gather is whole only once every gang that stands in its slot is one that
/// each relay which has said whom it holds [names](End::names). A relay says so when it has
/// gathered, and one that gathered an earlier incarnation of a gang than the publisher seated
/// holds the later one once that has called it. So the first window is sealed with no gang a
/// relay is known not to hold. A relay that still gathers has said nothing, and is not waited
/// for.
async fn seat(own: &Rc<Shared>, listener: &TcpListener, gangs: u32) -> io::Result<Vec<Link>> {
    let relays = if own.slot == 0 { own.gang.slots - 1 } else { 0 };
    let expected = (gangs - 1 + relays) as usize;
    let seated = RefCell::new(Seated::default());
    let whole = || {
        let seated = seated.borrow();
        let of = |kind: Peer| seated.links.iter().filter(move |link| link.end.kind == kind);
        let named = |spoke: &Link| of(Peer::Own).all(|relay| relay.end.names(spoke.end.peer, true));
        seated.links.len() == expected && of(Peer::Spoke).filter(|spoke| !spoke.end.gone()).all(named)
    };
    let mut callers = FuturesUnordered::new();
    // One accept stays in flight across the callers it is raced with: dropping it could lose
    // a connection that was already taken.
    let mut accepting = Box::pin(listener.accept());
    while !whole() {
        let caller = {
            let arrives = pin!(async {
                if callers.is_empty() {
                    return Some(accepting.as_mut().await);
                }
                match select(accepting.as_mut(), callers.next()).await {
                    Either::Left((caller, _)) => Some(caller),
                    // A caller that was answered took its seat itself, and one that was not
                    // is left out.
                    Either::Right(_) => None,
                }
            });
            // What a relay says it holds, and the loss of a session, make the gather whole
            // with no caller.
            let settles = pin!(own.until(|_| whole().then_some(())));
            match select(arrives, settles).await {
                Either::Left((caller, _)) => caller,
                Either::Right(_) => break,
            }
        };
        if let Some(caller) = caller {
            callers.push(answer(own, caller?.0, gangs, &seated));
            accepting.set(listener.accept());
        }
    }
    drop(callers);
    Ok(seated.into_inner().links)
}

/// Take the listener a member of the hub holds for its cohort, which it gathers once.
fn listener(attempt: &Attempt) -> io::Result<TcpListener> {
    attempt.among().listener.take().ok_or_else(|| {
        refuse("this member holds no listener for a cohort: it is no member of a hub that has yet to gather")
    })
}

/// The spokes a member of the hub holds in its slot.
struct Seats {
    /// One session per spoke gang of the cohort, in the order of the gangs' numbers.
    links: RefCell<Vec<Rc<Link>>>,
    /// The callers this member holds since its cohort gathered: each a later incarnation of
    /// a gang of the job, which was held to every agreement of this member before it came
    /// here, and no part of any window until it is sealed into one.
    askers: RefCell<Vec<Rc<Link>>>,
    /// What this member agreed with every gang, in order.
    agreed: RefCell<Vec<(Box<str>, Box<[u8]>)>>,
    /// The latest incarnation of each gang whose member has introduced itself to this one,
    /// by the gang's number.
    seen: RefCell<Box<[u64]>>,
}

impl Seats {
    /// Hold `link` to every agreement of this member that it has not been held to, in their
    /// order. One wait at a time holds a link, and it goes on to what is agreed meanwhile.
    async fn catch_up(&self, link: &Link) {
        /// Ends the hold when the wait ends, whether it ran out or was dropped.
        struct Holding<'a>(&'a Cell<bool>);
        impl Drop for Holding<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        if link.agreeing.replace(true) {
            return;
        }
        let _holding = Holding(&link.agreeing);
        loop {
            let at = link.agreed.get();
            let Some((what, ours)) = self.agreed.borrow().get(at).cloned() else {
                return;
            };
            if link.route.agree(&what, &ours).await.is_err() {
                return;
            }
            link.agreed.set(at + 1);
        }
    }

    /// Whom this member holds in its slot, which a relay [says](holds) to the publisher: the
    /// incarnation of each gang but the hub's, by the order of the gangs' numbers, and 0 for a
    /// gang it holds none of. A gang is held by a session of the column that stands, or by a
    /// caller that stands, which is of a later incarnation.
    ///
    /// A session of the column counts whether or not it has been held to every agreement yet:
    /// a member makes its agreements with the gangs it gathered, and holds them all the while.
    fn held(&self, gangs: u32) -> Box<[u64]> {
        let mut held: Box<[u64]> = (1..gangs).map(|_| 0).collect();
        let (links, askers) = (self.links.borrow(), self.askers.borrow());
        for link in links.iter().chain(askers.iter()).filter(|link| !link.end.gone()) {
            if let Some(held) = held.get_mut(link.end.peer.gang as usize - 1) {
                *held = link.end.peer.incarnation.max(*held);
            }
        }
        held
    }

    /// Make the asker `member` a link of the column, in the order of the gangs' numbers and
    /// in the place of its gang's earlier incarnation. Whether such an asker stood.
    fn take_back(&self, member: Member) -> bool {
        let mut askers = self.askers.borrow_mut();
        let Some(at) = askers
            .iter()
            .position(|asker| asker.end.peer == member && !asker.end.gone())
        else {
            return false;
        };
        let asker = askers.remove(at);
        let mut links = self.links.borrow_mut();
        links.retain(|link| link.end.peer.gang != member.gang);
        let before = links.partition_point(|link| link.end.peer.gang < member.gang);
        links.insert(before, asker);
        true
    }
}

/// Answer the callers of a member of the hub whose cohort has gathered, for as long as its
/// end of the cohort stands. The callers are answered side by side, so one that says nothing
/// holds up no other.
async fn answer_late(own: Rc<Shared>, listener: TcpListener, gangs: u32, seats: Rc<Seats>) {
    let mut callers = FuturesUnordered::new();
    // One accept stays in flight across the callers it is raced with: dropping it could lose
    // a connection that was already taken.
    let mut accepting = Box::pin(listener.accept());
    loop {
        let caller = if callers.is_empty() {
            Some(accepting.as_mut().await)
        } else {
            match select(accepting.as_mut(), callers.next()).await {
                Either::Left((caller, _)) => Some(caller),
                Either::Right(_) => None,
            }
        };
        match caller {
            Some(Ok((session, _))) => {
                callers.push(hold(&own, session, gangs, &seats));
                accepting.set(listener.accept());
            }
            // A listener that fails answers nobody any more. Those it has taken are still
            // answered, and the cohort that stands goes on.
            Some(Err(error)) => {
                let line = format!(
                    "clumsy gang: {} slot {} answers no gang that calls from here on: {error}\n",
                    own.gang, own.slot
                );
                let _ = io::stderr().write_all(line.as_bytes());
                while callers.next().await.is_some() {}
                return;
            }
            None => {}
        }
    }
}

/// Hold one caller of a member of the hub whose cohort has gathered: the member in this slot
/// of a later incarnation of a gang of the job than any this member has answered. A later
/// incarnation says that the earlier one is gone, so this member's session with the earlier
/// one ends here. The caller is answered as one that was gathered is, and is held to every
/// agreement of this member. It is a caller this member [holds](Seats::held) from then on,
/// unless a still later incarnation of its gang has called meanwhile, and is no part of any
/// window until it is sealed into one. Anyone else is left out, and so is a caller whose
/// session does not stand within the deadline of a pass.
async fn hold(own: &Rc<Shared>, session: TcpStream, gangs: u32, seats: &Seats) {
    let opened = async {
        session.set_nodelay(true)?;
        let hub = of(&own.gang);
        let (caller, slot, meant) = introduced(&session, &own.gang).await?;
        let known = slot == own.slot && (1..gangs).contains(&caller.gang) && meant == hub;
        if !known || caller.incarnation <= seats.seen.borrow()[caller.gang as usize] {
            return Err(io::Error::other(
                "the caller is no later incarnation of a gang of this cohort",
            ));
        }
        seats.seen.borrow_mut()[caller.gang as usize] = caller.incarnation;
        let earlier = |held: &RefCell<Vec<Rc<Link>>>| {
            let held = held.borrow();
            let of_gang = held.iter().filter(|link| link.end.peer.gang == caller.gang);
            of_gang.cloned().collect::<Vec<_>>()
        };
        for link in earlier(&seats.links).into_iter().chain(earlier(&seats.askers)) {
            link.end.lose("a later incarnation of its gang called");
        }
        seats.askers.borrow_mut().retain(|asker| !asker.end.gone());
        send_frame(&session, preamble(&own.gang, own.slot, hub)).await?;
        Link::open(own, session.clone(), caller, slot, Peer::Spoke).await
    };
    let Some(Ok(link)) = own.within(own.pass_deadline, opened).await else {
        return;
    };
    own.adopt(link.end.session.clone());
    seats.catch_up(&link).await;
    let caller = link.end.peer;
    if seats.seen.borrow()[caller.gang as usize] != caller.incarnation {
        link.end.lose("a later incarnation of its gang called");
    }
    if link.end.gone() {
        return;
    }
    seats.askers.borrow_mut().push(Rc::new(link));
    // Whom this member holds has changed, for whoever waits on that.
    own.wake();
}

/// One member of the hub and the spokes in its slot.
struct Column {
    own: Rc<Shared>,
    seats: Rc<Seats>,
    /// How many gangs the job has.
    gangs: u32,
    /// Answers the gangs that call once the cohort has gathered.
    answering: JoinHandle<()>,
}

impl Drop for Column {
    fn drop(&mut self) {
        self.answering.abort();
    }
}

impl Column {
    /// The column of a member that gathered `links`, and that answers on `listener` from
    /// here on.
    fn new(own: Rc<Shared>, mut links: Vec<Link>, gangs: u32, listener: TcpListener) -> Self {
        links.sort_by_key(|link| link.end.peer.gang);
        let mut seen: Box<[u64]> = (0..gangs).map(|_| 0).collect();
        for link in &links {
            seen[link.end.peer.gang as usize] = link.end.peer.incarnation;
        }
        let seats = Rc::new(Seats {
            links: RefCell::new(links.into_iter().map(Rc::new).collect()),
            askers: RefCell::default(),
            agreed: RefCell::default(),
            seen: RefCell::new(seen),
        });
        let answering = crate::spawn(answer_late(own.clone(), listener, gangs, seats.clone()));
        Self {
            own,
            seats,
            gangs,
            answering,
        }
    }

    /// The links of the gangs `window` is sealed with, in the order of the gangs' numbers.
    fn sealed(&self, window: &Window) -> Vec<Rc<Link>> {
        let links = self.seats.links.borrow();
        let sealed = links.iter().filter(|link| window.sealed.contains(&link.end.peer));
        sealed.cloned().collect()
    }

    /// Make a session of the column of every caller this member holds that `window` is sealed
    /// with. The answer names the gangs the window is sealed with that this member holds no
    /// session to: each is not there in this slot, and nobody is waited for.
    ///
    /// The publisher seals a window with a gang only while every member of the hub that has
    /// said whom it holds names it. So a gang that is not there was lost since this member
    /// last said whom it holds, or the window was sealed while this member still gathered,
    /// with another incarnation of the gang than the one that called here.
    fn join(&self, window: &Window) -> Box<[Member]> {
        let (own, seats) = (&self.own, &self.seats);
        let held = |member: &Member| seats.links.borrow().iter().any(|link| link.end.peer == *member);
        let others = window.sealed.iter().filter(|member| member.gang != own.gang.gang);
        let missing = others.filter(|member| !held(member) && !seats.take_back(**member));
        missing.copied().collect()
    }

    /// The gangs that are out of the cohort in this slot and not expelled yet: their session
    /// ended, or they said goodbye.
    fn out(&self) -> Vec<Member> {
        let links = self.seats.links.borrow();
        let out = links.iter().filter(|link| link.end.gone() && !link.expelled.get());
        out.map(|link| link.end.peer).collect()
    }

    /// Expel `member`: part from its gang in this slot, or close the session with it when it
    /// has not said goodbye, and tell the gangs that stand. A caller that is held of it is
    /// held no longer.
    async fn expel(&self, member: Member) {
        let links = self.seats.links.borrow().clone();
        for asker in self
            .seats
            .askers
            .borrow()
            .iter()
            .filter(|asker| asker.end.peer == member)
        {
            asker.end.lose("its gang is expelled from the cohort");
        }
        self.seats.askers.borrow_mut().retain(|asker| asker.end.peer != member);
        if let Some(link) = links.iter().find(|link| link.end.peer == member) {
            link.expelled.set(true);
            if link.end.parted.get() && !link.end.lost() {
                link.part().await;
            } else {
                link.end.lose("its gang is expelled from the cohort");
            }
        }
        let stand = links.iter().filter(|link| !link.end.gone());
        join_all(stand.map(|link| link.say(expel(member)))).await;
    }

    /// Say `said` to every gang of `window`, as said under the span `above`.
    async fn tell(&self, window: &Window, said: &[u8], above: &Above) {
        let sealed = self.sealed(window);
        join_all(sealed.iter().map(|link| link.say_under(said.to_vec(), above))).await;
    }

    /// Check that every gang that stands holds `ours` under the name `what` in this slot,
    /// and every caller this member holds. A gang that holds other bytes is lost here and
    /// [refused](super::Refusal) at its own end. The agreement is kept: a caller that is
    /// still being held to the earlier ones, and a gang that calls later, are held to it in
    /// their turn.
    async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.own.check()?;
        let seats = &self.seats;
        seats.agreed.borrow_mut().push((what.into(), ours.into()));
        let held = |held: &RefCell<Vec<Rc<Link>>>| {
            let held = held.borrow();
            let stand = held.iter().filter(|link| !link.end.gone());
            stand.cloned().collect::<Vec<_>>()
        };
        let (links, askers) = (held(&seats.links), held(&seats.askers));
        join_all(links.iter().chain(&askers).map(|link| seats.catch_up(link))).await;
        self.own.check()
    }

    /// Whether every gang of `window` reports in this slot that the window holds, computed
    /// from the window's state, and the note of each gang that reported, in the order of the
    /// gangs' numbers. Each report is awaited for the deadline of a pass.
    async fn reports(&self, window: &Window) -> (bool, Vec<(u32, Box<[u8]>)>) {
        let longest = report_note_max(self.gangs);
        let sealed = self.sealed(window);
        let heard = sealed.iter().map(|link| async move {
            let report = link.reported(window.number, longest).await;
            (link.end.peer.gang, report)
        });
        let (mut held, mut notes) = (true, Vec::new());
        let mut incomplete = false;
        for (gang, report) in join_all(heard).await {
            let Some((state, found, note, short)) = report else {
                held = false;
                continue;
            };
            incomplete |= short;
            held &= state == window.state && found == Finding::Holds;
            notes.push((gang, note));
        }
        // A broken spoke-to-spoke route must void the window even if both control sessions
        // survived. Lose the unreachable reducer in that case, not every caller that lost it.
        if incomplete && sealed.iter().all(|link| !link.end.gone()) {
            let reducer = window.reducer(self.own.slot);
            if let Some(link) = sealed.iter().find(|link| link.end.peer == reducer) {
                link.end.lose("the slot could not complete a direct reduction");
            }
        }
        (held, notes)
    }

    /// Part from every gang that stands, and answer no caller any more. A caller that is
    /// still held was never taken back: its session ends without a goodbye, so its gang ends
    /// as one that lost its hub.
    async fn part(&self) {
        self.answering.abort();
        for asker in self.seats.askers.take() {
            asker.end.lose("the hub finished without its gang");
        }
        let links = self.seats.links.borrow().clone();
        join_all(links.iter().map(|link| link.part())).await;
    }
}

/// The end of the member that decides for a cohort: the member in slot 0 of the hub gang.
pub struct Publisher {
    column: Column,
    /// One session per other member of the hub gang, in the order of their slots.
    relays: Box<[Link]>,
    /// The gangs that were found out of the cohort in some slot, until they are expelled.
    out: RefCell<Vec<Member>>,
    /// The gangs that were expelled.
    expelled: RefCell<Vec<Member>>,
    /// The gangs that ask and that the next window is to be sealed with.
    admitted: RefCell<Vec<Member>>,
    generation: Cell<u64>,
    /// The number of the next window.
    next: Cell<u64>,
}

impl Publisher {
    /// Take one session from the member in slot 0 of each other gang of the job, and one from
    /// each other member of the hub gang. A caller that is none of them, or that fails before
    /// its session stands, is left out, and whoever it stood for may call again. A gang that
    /// is lost and started again meanwhile is seated as the incarnation that called last. The
    /// gather lasts until every relay that has gathered holds each gang this member seated,
    /// so that the first window is sealed with no gang such a relay does not hold. A relay
    /// that still gathers is not waited for. A gather that is not whole within the job's
    /// rendezvous deadline, counted from here, ends this member's attempt.
    ///
    /// The member is the one in slot 0 of gang 0, and gathers
    /// once: any other is [refused](super::Refusal).
    pub async fn gather(attempt: &Attempt) -> io::Result<Self> {
        let gathering = Self::gathering(attempt);
        #[cfg(feature = "fastrace")]
        let gathering = super::tracing::Step::joining("gang.gather").over(gathering);
        gathering.await
    }

    /// [`gather`](Self::gather), which the span of the step is around.
    async fn gathering(attempt: &Attempt) -> io::Result<Self> {
        let own = attempt.shared().clone();
        own.check()?;
        if own.slot != 0 {
            return Err(refuse("the publisher of a cohort is the member in slot 0 of the hub"));
        }
        let among = attempt.among();
        let listener = listener(attempt)?;
        let seated = seat(&own, &listener, among.gangs);
        let late = "did not hear from every member it gathers";
        let links = joined(&own, among.deadline, seated, late).await?;
        let (mut relays, spokes): (Vec<Link>, Vec<Link>) =
            links.into_iter().partition(|link| link.end.kind == Peer::Own);
        relays.sort_by_key(|link| link.end.slot);
        Ok(Self {
            column: Column::new(own, spokes, among.gangs, listener),
            relays: relays.into(),
            out: RefCell::default(),
            expelled: RefCell::default(),
            admitted: RefCell::default(),
            generation: Cell::new(0),
            next: Cell::new(0),
        })
    }

    /// Whether every relay [holds](Seats::held) `member` in its slot, as each said last. A
    /// relay that has not said whom it holds still gathers, and `silent` is the answer for it.
    fn held(&self, member: Member, silent: bool) -> bool {
        self.relays.iter().all(|relay| relay.end.names(member, silent))
    }

    /// The gangs that stand in this slot and that some relay has said it does not hold.
    fn unheld(&self) -> Vec<Member> {
        let links = self.column.seats.links.borrow();
        let stand = links.iter().filter(|link| !link.end.gone() && !link.expelled.get());
        let unheld = stand
            .map(|link| link.end.peer)
            .filter(|member| !self.held(*member, true));
        unheld.collect()
    }

    /// The gangs that stand, in the order of their numbers: those that are not known to be
    /// out of the cohort in any slot, by what was found in a window or by what a relay says
    /// it holds. The hub's own is among them.
    pub fn standing(&self) -> Box<[Member]> {
        let out = self.out.borrow();
        let links = self.column.seats.links.borrow();
        let stands = |link: &&Rc<Link>| {
            let member = link.end.peer;
            !link.end.gone() && !link.expelled.get() && !out.contains(&member) && self.held(member, true)
        };
        let mut standing: Vec<Member> = links.iter().filter(stands).map(|link| link.end.peer).collect();
        standing.push(of(&self.column.own.gang));
        standing.sort_by_key(|member| member.gang);
        standing.into()
    }

    /// The gangs that ask to be taken back, in the order of their numbers: of each, the
    /// later incarnation whose members have called since the cohort gathered and that every
    /// member of the hub holds. This member holds the caller of its own slot, which stands and
    /// holds what this member agreed with every gang, and every relay has said that it holds
    /// the one of its slot the same way. A gang that asks is no part of any window, and waits
    /// for as long as this member's end of the cohort stands.
    ///
    /// The members of a gang call at different times. Until the last of them is held the gang
    /// does not ask, and a gang that is gone again in one slot asks no longer once the member
    /// of the hub there has said so.
    pub fn asking(&self) -> Box<[Member]> {
        let askers = self.column.seats.askers.borrow();
        let asking = askers.iter().filter(|asker| !asker.end.gone());
        let asking = asking
            .map(|asker| asker.end.peer)
            .filter(|member| self.held(*member, false));
        let mut asking: Vec<Member> = asking.collect();
        asking.sort_by_key(|member| member.gang);
        asking.into()
    }

    /// Take `member`, which [asks](Self::asking), back: the next window is sealed with it if
    /// it still asks when the window opens. The answer is whether it asks now.
    ///
    /// Nothing is checked of what the gang holds. Every member of the hub makes the caller it
    /// holds of the gang a session of the window, and waits for none: a gang that was lost in
    /// a slot after the member there last said that it holds it is out of the cohort there.
    /// The window is then void, as it is for any gang lost inside it, and the gang is
    /// expelled before the next one.
    pub fn admit(&self, member: Member) -> bool {
        let asks = self.asking().contains(&member);
        let mut admitted = self.admitted.borrow_mut();
        if asks && !admitted.contains(&member) {
            admitted.push(member);
        }
        asks
    }

    /// Say `said` to every relay. A relay that cannot be told ends this member's attempt.
    async fn relay(&self, said: &[u8], above: &Above) {
        join_all(self.relays.iter().map(|relay| relay.say_under(said.to_vec(), above))).await;
    }

    /// Open the next window on the state of version `state`, with a `note` on it.
    ///
    /// Every gang that was found out of the cohort since the last window was opened, in any
    /// slot, is expelled first: every member of the hub closes its session with it, the gangs
    /// that stand are told so, and the window opens under the next generation. A gang that a
    /// relay no longer [holds](Seats::held) is such a gang. A gang lost from here on makes the
    /// window void.
    ///
    /// The window is said in one word, its sealed gangs and its note included, so the note
    /// is no longer than [`window_note_max`] allows the job. A longer one ends this member's
    /// attempt with nothing opened.
    pub async fn open(&self, state: u64, note: &[u8]) -> io::Result<Window> {
        let own = &self.column.own;
        own.check()?;
        let gangs = self.column.gangs;
        short(own, "a window", gangs, window_note_max(gangs), note)?;
        loop {
            let mut lost = self.out.take();
            lost.extend(self.column.out());
            lost.extend(self.unheld());
            lost.retain(|member| !self.expelled.borrow().contains(member));
            lost.sort_by_key(|member| (member.gang, member.incarnation));
            lost.dedup();
            if lost.is_empty() {
                break;
            }
            self.generation.set(self.generation.get() + 1);
            for member in lost {
                self.expelled.borrow_mut().push(member);
                // A gang that cannot be told is lost as well, and is expelled in the next round.
                both(self.column.expel(member), self.relay(&expel(member), &Above::NONE)).await;
            }
        }
        own.check()?;
        // The gangs that are taken back join under a generation of their own: those that every
        // member of the hub still holds. Nothing is waited for between this look and the seal.
        let seats = &self.column.seats;
        let back = self.admitted.take().into_iter();
        let back = back.filter(|member| self.held(*member, false) && seats.take_back(*member));
        let back: Box<[Member]> = back.collect();
        if !back.is_empty() {
            self.generation.set(self.generation.get() + 1);
        }
        let window = Window {
            generation: self.generation.get(),
            number: self.next.get(),
            sealed: self.standing(),
            state,
            note: note.into(),
        };
        let said = open(&window);
        // The note fits by its bound. The gangs of a job too large to name in one word do not.
        fits(&said, "a window with its gangs").map_err(|error| own.failed(error))?;
        self.next.set(window.number + 1);
        // The window is opened in a span that ends here, and every member of every gang it is
        // sealed with is handed that span with the window.
        #[cfg(feature = "fastrace")]
        let opening = super::tracing::Opening::begin(&window, &back);
        #[cfg(feature = "fastrace")]
        let above = opening.above();
        #[cfg(not(feature = "fastrace"))]
        let above = Above::NONE;
        both(self.column.tell(&window, &said, &above), self.relay(&said, &above)).await;
        let told = own.check();
        #[cfg(feature = "fastrace")]
        opening.ended(&told);
        told?;
        Ok(window)
    }

    /// Send one payload from this slot of gang 0 to the corresponding slot of
    /// each other sealed gang. Like reductions, broadcasts run in entry order;
    /// losing a spoke voids the window without stranding the remaining gangs.
    pub async fn broadcast(&self, window: &Window, entry: u32, bytes: &[u8]) -> io::Result<()> {
        self.column.broadcast(window, entry, bytes).await
    }

    /// Reduce `entry` of `window` across corresponding slots. Every member supplies a
    /// `share` of the same length and the same `fold`. The runtime picks one member in
    /// the slot to fold **all** shares, including its own, in gang order. The result is
    /// as long as a share. All members reduce the entries of a window in the same order.
    ///
    /// When a spoke folds, the hub passes the [point](Attempt::point)
    /// `window.hub.result.before` before requesting the result, independently
    /// of sending its share.
    ///
    /// A lost member voids the window. The others still complete the row; their results
    /// may be partial and must not be applied before the verdict.
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        share: Vec<u8>,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.column.reduce(window, entry, share, fold).await
    }

    /// Check that the member in slot 0 of every gang that stands holds `ours` under the name
    /// `what`: a digest of a plan, for one. Both ends call it in the same order. A gang that
    /// holds other bytes is lost here and [refused](super::Refusal) at its own end.
    ///
    /// A gang that calls later is held to every agreement in the same order, as it makes its
    /// own. A program agrees before its first window: a gang that already waits for a window
    /// answers no agreement made from then on, and is lost to it at the deadline of a pass,
    /// which is how long the agreement then takes.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.column.agree(what, ours).await
    }

    /// Decide `window` and tell every member of every sealed gang that stands, the hub's
    /// through its relays. `own` is what this member found and `note` what it says of it, as
    /// a [report](Spoke::report) says both for any other member.
    ///
    /// Each sealed gang's report in this slot is awaited for the deadline of a pass, and each
    /// relay's on its own slot for as long as the relay takes. The window is
    /// [void](Verdict::Void) when a sealed gang is out of the cohort in any slot,
    /// [skipped](Verdict::Skip) when a member of the hub or a report vetoes it or a member
    /// computed from another state, and [committed](Verdict::Commit) otherwise.
    ///
    /// `record` is called once, when the verdict stands and before any member hears it, with
    /// the verdict and every note. It is where the program writes down what must outlast the
    /// decision, and what it returns is the note on the outcome. A record that fails ends
    /// this member's attempt with nothing said, so no member applies a window whose record
    /// was not made. This member runs meanwhile, unless the record has it wait
    /// [idle](Attempt::idle): a record that moves nothing for longer than a launcher waits on
    /// a running member is ended by it.
    ///
    /// A gang the outcome does not reach is lost, and the outcome stands. The outcome is said
    /// in one word, its note included, so the note is no longer than [`OUTCOME_NOTE_MAX`]. A
    /// longer one ends this member's attempt after its record was made.
    pub async fn decide(
        &self,
        window: &Window,
        own: Finding,
        note: &[u8],
        record: impl AsyncFnOnce(&Reports<'_>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Outcome> {
        let deciding = self.deciding(window, own, note, record);
        #[cfg(feature = "fastrace")]
        let deciding = super::tracing::Step::closing("gang.decide", window)
            .found(own)
            .decided(deciding);
        deciding.await
    }

    /// [`decide`](Self::decide), which the span of the step is around.
    async fn deciding(
        &self,
        window: &Window,
        own: Finding,
        note: &[u8],
        record: impl AsyncFnOnce(&Reports<'_>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Outcome> {
        let me = &self.column.own;
        me.check()?;
        let gangs = self.column.gangs;
        short(me, "a report", gangs, report_note_max(gangs), note)?;
        let (held, heard) = self.column.reports(window).await;
        let mut held = held && own == Finding::Holds;
        let hub = of(&me.gang);
        let mut notes: Vec<(u32, u32, Box<[u8]>)> = vec![(hub.gang, 0, note.into())];
        notes.extend(heard.into_iter().map(|(gang, note)| (gang, 0, note)));
        // A relay hears its spokes first, each for the deadline of a pass. How long that takes
        // is the relay's to answer for, and nobody expects this member to move anything.
        let columns = {
            let _idle = me.waiting();
            join_all(self.relays.iter().map(|relay| relay.column(window.number))).await
        };
        let mut out = self.column.out();
        for (relay, column) in self.relays.iter().zip(columns) {
            let (found, gone, said) = column?;
            held &= found == Finding::Holds;
            out.extend(gone);
            notes.extend(said.into_iter().map(|(gang, note)| (gang, relay.end.slot, note)));
        }
        me.check()?;
        let verdict = if window.sealed.iter().any(|member| out.contains(member)) {
            Verdict::Void
        } else if held {
            Verdict::Commit
        } else {
            Verdict::Skip
        };
        // A note is of a sealed gang that stands: a gang that is out has none.
        let sealed = |gang: u32| window.sealed.iter().find(|member| member.gang == gang);
        let mut noted = Vec::with_capacity(notes.len());
        for (gang, slot, note) in notes {
            let member =
                *sealed(gang).ok_or_else(|| me.failed(malformed("a note of a gang the window is not sealed with")))?;
            if !out.contains(&member) {
                noted.push((member, slot, note));
            }
        }
        noted.sort_by_key(|(member, slot, _)| (member.gang, *slot));
        self.out.borrow_mut().extend(out);
        let reports = Reports { verdict, notes: &noted };
        let note = record(&reports).await.map_err(|error| me.failed(error))?;
        me.check()?;
        short(me, "an outcome", self.column.gangs, OUTCOME_NOTE_MAX, &note)?;
        let decided = Outcome {
            window: window.number,
            verdict,
            note: note.into(),
        };
        let said = outcome(&decided);
        both(
            self.column.tell(window, &said, &Above::NONE),
            self.relay(&said, &Above::NONE),
        )
        .await;
        me.check()?;
        Ok(decided)
    }

    /// Part from every relay, as long as each takes to part, and from every gang that stands.
    /// A gang that still [asks](Self::asking) gets no goodbye: its session is closed, and its
    /// attempt fails.
    pub async fn finish(&self) -> io::Result<()> {
        let me = &self.column.own;
        me.check()?;
        // A relay parts once it has taken the goodbye. How long that takes is the relay's to
        // answer for, and nobody expects this member to move anything.
        {
            let _idle = me.waiting();
            both(self.column.part(), join_all(self.relays.iter().map(Link::part))).await;
        }
        me.check()
    }
}

/// The end of a member that follows another: a spoke the hub's member in its slot, a relay
/// the publisher.
struct Follower {
    own: Rc<Shared>,
    link: Rc<Link>,
    decided: Ledger,
}

impl Follower {
    /// Wait on the other end. This member is idle meanwhile: how long the other end takes is
    /// that end's to answer for, and nobody expects this member to move anything.
    async fn idle<T>(&self, wait: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        let _idle = self.own.waiting();
        wait.await
    }

    /// The next word that asks something of this member, as long as that takes, or nothing
    /// once the other end has said goodbye. An outcome this member took before asks nothing
    /// of it, and one it has not taken is taken here. A word that does not read ends this
    /// member's attempt.
    async fn next(&self) -> io::Result<Option<Word>> {
        loop {
            let Some(said) = self.idle(self.link.hear()).await? else {
                return Ok(None);
            };
            let word = word(&said).map_err(|error| self.own.failed(error))?;
            if let Word::Outcome(decided) = &word
                && !self.decided.take(decided.window)
            {
                continue;
            }
            return Ok(Some(word));
        }
    }

    /// End this member's attempt for `cause`: a word that leaves it no part.
    fn out(&self, cause: impl Into<String>) -> io::Error {
        self.own.failed(io::Error::other(cause.into()))
    }
}

/// Say to the publisher [whom a relay holds](Seats::held) in its slot: at once, and again
/// whenever that is no longer what was said last, until the relay is `quiet` or its attempt
/// has ended.
///
/// The publisher keeps a gang in its windows, and takes one back, only while every relay
/// holds it, and its program may ask at any time, also when no window is open. So this is
/// said by a task of the relay's own, wherever the relay's program is, and only when whom the
/// slot holds has changed: a window that changes no membership has no word of it.
async fn tell(own: Rc<Shared>, seats: Rc<Seats>, publisher: Rc<Link>, gangs: u32, quiet: Rc<Cell<bool>>) {
    let mut told: Option<Box<[u64]>> = None;
    loop {
        let changed = own.until(|own| {
            if quiet.get() || own.check().is_err() {
                return Some(None);
            }
            let held = seats.held(gangs);
            (told.as_ref() != Some(&held)).then_some(Some(held))
        });
        let Some(held) = changed.await else {
            return;
        };
        let said = holds(&held);
        told = Some(held);
        let fits = fits(&said, "whom a relay holds").map_err(|error| own.failed(error));
        if fits.is_err() || publisher.say(said).await.is_err() {
            return;
        }
    }
}

/// The end of a member of the hub gang that is not the publisher. It passes what the
/// publisher says on to the spokes in its slot, and tells the publisher what it finds there.
pub struct Relay {
    column: Column,
    publisher: Follower,
    /// The gangs the open window is sealed with that this member holds no session to.
    absent: RefCell<Box<[Member]>>,
    /// Set once this member finishes: [whom it holds](tell) is said no more.
    quiet: Rc<Cell<bool>>,
    /// Says to the publisher whom this member holds, until this member finishes.
    telling: Cell<Option<JoinHandle<()>>>,
}

impl Drop for Relay {
    fn drop(&mut self) {
        // A relay that finished has waited for the task. One that did not has an attempt that
        // is over, or ends here.
        if let Some(telling) = self.telling.take() {
            telling.abort();
        }
    }
}

impl Relay {
    /// Call the publisher, and take one session from the member in this slot of each other
    /// gang of the job. A caller that is no such member, or that fails before its session
    /// stands, is left out, and its gang may call again. A gang that is lost and started
    /// again meanwhile is seated as the incarnation that called last. A gather that is not
    /// whole within the job's rendezvous deadline, counted from here, ends this member's
    /// attempt.
    ///
    /// The member is one of gang 0 in another slot than 0, and
    /// gathers once: any other is [refused](super::Refusal).
    pub async fn gather(attempt: &Attempt) -> io::Result<Self> {
        let gathering = Self::gathering(attempt);
        #[cfg(feature = "fastrace")]
        let gathering = super::tracing::Step::joining("gang.gather").over(gathering);
        gathering.await
    }

    /// [`gather`](Self::gather), which the span of the step is around.
    async fn gathering(attempt: &Attempt) -> io::Result<Self> {
        let own = attempt.shared().clone();
        own.check()?;
        if own.slot == 0 {
            return Err(refuse("the member in slot 0 of the hub is the publisher of its cohort"));
        }
        let among = attempt.among();
        let listener = listener(attempt)?;
        let hub = of(&own.gang);
        let listens = attempt.table().seats()[0].cohort.clone();
        let called = async {
            let listens = listens.ok_or_else(|| refuse("the publisher did not say where it listens"))?;
            let session = TcpStream::connect(&*listens).await?;
            session.set_nodelay(true)?;
            // The call ends with the attempt from here on, also while nobody has answered.
            own.adopt(session.clone());
            send_frame(&session, preamble(&own.gang, own.slot, hub)).await?;
            if introduced(&session, &own.gang).await? != (hub, 0, hub) {
                return Err(io::Error::other("the listener is not the publisher of this hub"));
            }
            Link::open(&own, session, hub, 0, Peer::Own).await
        };
        let gathered = try_join(seat(&own, &listener, among.gangs), called);
        let late = "did not hear from the publisher and every spoke gang";
        let (links, link) = joined(&own, among.deadline, gathered, late).await?;
        let link = Rc::new(link);
        let column = Column::new(own.clone(), links, among.gangs, listener);
        let quiet = Rc::new(Cell::new(false));
        let telling = tell(
            own.clone(),
            column.seats.clone(),
            link.clone(),
            among.gangs,
            quiet.clone(),
        );
        Ok(Self {
            publisher: Follower {
                own,
                link,
                decided: Ledger::default(),
            },
            column,
            absent: RefCell::default(),
            quiet,
            telling: Cell::new(Some(crate::spawn(telling))),
        })
    }

    /// Wait for the publisher to open a window, as long as that takes, and pass it on to the
    /// gangs it is sealed with. Nothing once the publisher has said goodbye. A gang the
    /// publisher expels meanwhile is expelled in this slot too. A gang the window is sealed
    /// with and this member holds as a [caller](Publisher::asking) becomes a session of this
    /// slot, and one it holds no session to is [reported](Self::report) out of the cohort
    /// here. Nobody is waited for: the publisher sealed the window on what this member said
    /// it holds, or while this member still gathered.
    pub async fn opened(&self) -> io::Result<Option<Window>> {
        loop {
            let Some(word) = self.publisher.next().await? else {
                return Ok(None);
            };
            match word {
                Word::Open(window) => {
                    // The span the publisher opened the window under goes on as it came.
                    let above = self.publisher.link.above.get();
                    #[cfg(feature = "fastrace")]
                    super::tracing::taken(window.number, &above);
                    self.absent.replace(self.column.join(&window));
                    self.column.tell(&window, &open(&window), &above).await;
                    self.column.own.check()?;
                    return Ok(Some(window));
                }
                Word::Expel(member) => self.column.expel(member).await,
                Word::Outcome(_) => {
                    let other = "the publisher said something other than the next window";
                    return Err(self.publisher.out(other));
                }
            }
        }
    }

    /// Broadcast from this slot, as [the publisher does in its own](Publisher::broadcast).
    pub async fn broadcast(&self, window: &Window, entry: u32, bytes: &[u8]) -> io::Result<()> {
        self.column.broadcast(window, entry, bytes).await
    }

    /// Reduce the entry `entry` of `window` in this member's slot, as
    /// [the publisher does in its own](Publisher::reduce).
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        share: Vec<u8>,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.column.reduce(window, entry, share, fold).await
    }

    /// Check that the member in this slot of every gang that stands holds `ours` under the
    /// name `what`, as [the publisher does in its own](Publisher::agree).
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.column.agree(what, ours).await
    }

    /// Tell the publisher what `window` came to in this slot: whether this member, which
    /// computed it from the state of version `state`, and every sealed gang's report hold it,
    /// which gangs are out of the cohort here, and what each member here says of the window,
    /// this one with `note`. Each sealed gang's report is awaited for the deadline of a pass.
    /// A note longer than [a report carries](report_note_max) ends this member's attempt.
    pub async fn report(&self, window: &Window, state: u64, finding: Finding, note: &[u8]) -> io::Result<()> {
        let reporting = self.reporting(window, state, finding, note);
        #[cfg(feature = "fastrace")]
        let reporting = super::tracing::Step::closing("gang.report", window)
            .found(finding)
            .noted(note.len())
            .over(reporting);
        reporting.await
    }

    /// [`report`](Self::report), which the span of the step is around.
    async fn reporting(&self, window: &Window, state: u64, finding: Finding, note: &[u8]) -> io::Result<()> {
        let own = &self.column.own;
        own.check()?;
        let gangs = self.column.gangs;
        short(own, "a report", gangs, report_note_max(gangs), note)?;
        let (held, heard) = self.column.reports(window).await;
        let held = held && state == window.state;
        own.check()?;
        let mut out = self.column.out();
        out.extend(self.absent.borrow().iter().copied());
        let found = if held { finding } else { Finding::Veto };
        let mut notes = vec![(own.gang.gang, note)];
        notes.extend(heard.iter().map(|(gang, note)| (*gang, &**note)));
        let said = column(window.number, found, &out, &notes);
        fits(&said, "a relay's report").map_err(|error| own.failed(error))?;
        self.publisher.link.say(said).await
    }

    /// Wait for the publisher's decision on `window`, as long as that takes, and pass it on
    /// to the gangs the window is sealed with. Any other word ends this member's attempt.
    pub async fn outcome(&self, window: &Window) -> io::Result<Outcome> {
        let hearing = self.hearing(window);
        #[cfg(feature = "fastrace")]
        let hearing = super::tracing::Step::closing("gang.outcome", window).decided(hearing);
        hearing.await
    }

    /// [`outcome`](Self::outcome), which the span of the step is around.
    async fn hearing(&self, window: &Window) -> io::Result<Outcome> {
        let number = window.number;
        let Some(word) = self.publisher.next().await? else {
            return Err(self
                .publisher
                .out(format!("the publisher parted inside window {number}")));
        };
        let decided = match word {
            Word::Outcome(decided) if decided.window == number => decided,
            _ => {
                return Err(self
                    .publisher
                    .out(format!("the publisher did not decide window {number} next")));
            }
        };
        self.column.tell(window, &outcome(&decided), &Above::NONE).await;
        self.column.own.check()?;
        Ok(decided)
    }

    /// Part from the publisher, as long as that takes, and from every gang that stands. A
    /// caller that is still held and was never taken back gets no goodbye: its session is
    /// closed.
    pub async fn finish(&self) -> io::Result<()> {
        self.column.own.check()?;
        // The gangs part from here on, which is no loss to say, and the goodbye is the last
        // word of this member's on its session with the publisher: the task that says whom
        // this member holds has ended before either.
        self.quiet.set(true);
        self.column.own.wake();
        if let Some(telling) = self.telling.take() {
            let _ = telling.await;
        }
        let publisher = self.publisher.idle(async {
            self.publisher.link.part().await;
            Ok(())
        });
        let (_, parted) = both(self.column.part(), publisher).await;
        parted?;
        self.column.own.check()
    }
}

/// A spoke's end of a cohort, at one member of a gang that is not the hub.
pub struct Spoke {
    hub: Follower,
    /// Data routes for this slot and this window only, and whether any failed.
    direct: Cell<Option<Box<[Link]>>>,
    incomplete: Cell<bool>,
    /// How many gangs the job has.
    gangs: u32,
}

impl Spoke {
    /// Call the hub's member in this slot, where the bootstrap says it listens. A hub that
    /// has not answered within the job's rendezvous deadline, counted from here, ends this
    /// member's attempt. A member that was handed no hub is [refused](super::Refusal).
    ///
    /// A hub answers a gang that started again as it answers the first incarnation, and
    /// nothing tells the two apart here. A member of the hub that still gathers seats it. One
    /// that has gathered holds it, and once every member of the hub holds the gang's member
    /// in its slot the gang [asks](Publisher::asking) to be taken back: its first
    /// [window](Self::opened) is the first one the publisher seals with it.
    ///
    /// The member passes the [point](Attempt::point) `cohort.call.before` before it calls.
    pub async fn call(attempt: &Attempt) -> io::Result<Self> {
        let calling = Self::calling(attempt);
        #[cfg(feature = "fastrace")]
        let calling = super::tracing::Step::joining("gang.call").over(calling);
        calling.await
    }

    /// [`call`](Self::call), which the span of the step is around.
    async fn calling(attempt: &Attempt) -> io::Result<Self> {
        let own = attempt.shared().clone();
        own.check()?;
        let among = attempt.among();
        let Some(Counterpart { incarnation, address }) = &among.hub else {
            return Err(refuse("this member was handed no hub to call"));
        };
        own.point("cohort.call.before").await?;
        let hub = Member {
            gang: 0,
            incarnation: *incarnation,
        };
        let called = async {
            let session = TcpStream::connect(&**address).await?;
            session.set_nodelay(true)?;
            // The call ends with the attempt from here on, also while the hub has not answered.
            own.adopt(session.clone());
            send_frame(&session, preamble(&own.gang, own.slot, hub)).await?;
            if introduced(&session, &own.gang).await? != (hub, own.slot, hub) {
                return Err(io::Error::other("the listener is not the hub's member in this slot"));
            }
            Link::open(&own, session, hub, own.slot, Peer::Hub).await
        };
        let link = Rc::new(joined(&own, among.deadline, called, "was not answered by its hub").await?);
        Ok(Self {
            hub: Follower {
                own,
                link,
                decided: Ledger::default(),
            },
            gangs: among.gangs,
            direct: Cell::default(),
            incomplete: Cell::default(),
        })
    }

    fn me(&self) -> Member {
        of(&self.hub.own.gang)
    }

    /// What the hub says next of another gang than this one, or nothing once the hub has said
    /// goodbye. A hub that expels this gang ends this member's attempt.
    async fn next(&self) -> io::Result<Option<Word>> {
        loop {
            match self.hub.next().await? {
                Some(Word::Expel(member)) if member == self.me() => {
                    return Err(self.hub.out("the hub expelled this gang"));
                }
                Some(Word::Expel(_)) => {}
                word => return Ok(word),
            }
        }
    }

    /// Wait for the hub to open a window, as long as that takes. Nothing once the hub has
    /// said goodbye. A window sealed without this gang ends its attempt, and so does a word
    /// of the hub's that does not read. A gang that asks to be taken back hears of no window
    /// until one is sealed with it. When the hub finishes first, the gang's member in a slot
    /// where the hub's member held it loses its hub. Where the hub's member had seated it, the
    /// gang's member hears the goodbye, unless the end of its own gang reaches it first.
    pub async fn opened(&self) -> io::Result<Option<Window>> {
        match self.next().await? {
            None => Ok(None),
            Some(Word::Open(window)) if window.sealed.contains(&self.me()) => {
                self.direct.take();
                self.incomplete.set(false);
                #[cfg(feature = "fastrace")]
                super::tracing::taken(window.number, &self.hub.link.above.get());
                Ok(Some(window))
            }
            Some(Word::Open(window)) => {
                let without = format!("window {} is sealed without this gang", window.number);
                Err(self.hub.out(without))
            }
            Some(_) => Err(self.hub.out("the hub said something other than the next window")),
        }
    }

    /// Receive the [broadcast](Publisher::broadcast) from this slot of gang 0.
    pub async fn broadcast(&self, window: &Window, entry: u32, bytes: usize) -> io::Result<Vec<u8>> {
        let mut landing = HostLanding::new(bytes);
        let tag = label(BROADCAST, window, entry);
        self.hub
            .idle(self.hub.link.route.receive(&tag, bytes, &mut landing))
            .await?;
        Ok(landing.into_bytes())
    }

    /// Reduce `entry` of `window` in this slot, as [the publisher does](Publisher::reduce).
    ///
    /// The member passes the [point](Attempt::point) `window.share.before` before joining in,
    /// and `window.result.after` once it holds the result.
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        share: Vec<u8>,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.hub.own.point("window.share.before").await?;
        let reduced = self.reducing(window, entry, share, fold).await?;
        self.hub.own.point("window.result.after").await?;
        Ok(reduced)
    }

    /// Check that the hub's member in this slot holds `ours` under the name `what`, as long
    /// as the hub takes to say what it holds. Both ends call it in the same order. A hub that
    /// holds other bytes [refuses](super::Refusal) this member.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.hub.idle(self.hub.link.route.agree(what, ours)).await
    }

    /// Report what this member found in `window`, which it computed from the state of
    /// version `state`, with a `note` on it whose meaning is the program's. The publisher's
    /// program is handed every note when the window is decided. A note longer than
    /// [a report carries](report_note_max) ends this member's attempt.
    pub async fn report(&self, window: &Window, state: u64, finding: Finding, note: &[u8]) -> io::Result<()> {
        let reporting = self.reporting(window, state, finding, note);
        #[cfg(feature = "fastrace")]
        let reporting = super::tracing::Step::closing("gang.report", window)
            .found(finding)
            .noted(note.len())
            .over(reporting);
        reporting.await
    }

    /// [`report`](Self::report), which the span of the step is around.
    async fn reporting(&self, window: &Window, state: u64, finding: Finding, note: &[u8]) -> io::Result<()> {
        short(&self.hub.own, "a report", self.gangs, report_note_max(self.gangs), note)?;
        let said = report(window.number, state, finding, note, self.incomplete.get());
        self.hub.link.say(said).await
    }

    /// Wait for the decision on `window`, as long as that takes. A word of the hub's that is
    /// neither that nor one that changes nothing here ends this member's attempt.
    ///
    /// The member passes the [point](Attempt::point) `window.outcome.after` once it has the
    /// decision.
    pub async fn outcome(&self, window: &Window) -> io::Result<Outcome> {
        let hearing = self.hearing(window);
        #[cfg(feature = "fastrace")]
        let hearing = super::tracing::Step::closing("gang.outcome", window).decided(hearing);
        hearing.await
    }

    /// [`outcome`](Self::outcome), which the span of the step is around.
    async fn hearing(&self, window: &Window) -> io::Result<Outcome> {
        let number = window.number;
        let decided = match self.next().await? {
            Some(Word::Outcome(decided)) if decided.window == number => decided,
            Some(_) => return Err(self.hub.out(format!("the hub did not decide window {number} next"))),
            None => return Err(self.hub.out(format!("the hub parted inside window {number}"))),
        };
        self.hub.own.point("window.outcome.after").await?;
        Ok(decided)
    }

    /// Say goodbye to the hub and wait for its own, as long as that takes.
    pub async fn finish(&self) -> io::Result<()> {
        self.hub.idle(self.hub.link.route.farewell()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spoke's end of the session with its hub answers for the spoke's attempt as well.
    #[test]
    fn a_session_whose_attempt_ended_answers_a_late_refusal_as_the_build_says() {
        let answered = crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let address = listener.local_addr()?.to_string();
            let (session, _hub) = try_join(TcpStream::connect(&*address), listener.accept()).await?;
            let own = Rc::new(Shared::alone());
            let end = End {
                own: own.clone(),
                session,
                peer: Member {
                    gang: 0,
                    incarnation: 1,
                },
                slot: 0,
                kind: Peer::Hub,
                lost: OnceCell::new(),
                heard: Cell::new(0),
                said: RefCell::default(),
                holds: RefCell::default(),
                parted: Cell::new(false),
                waiting: RefCell::default(),
            };
            // The member's attempt ended, and what the hub said is looked at after.
            own.poison("a deadline passed");
            let refused = end.failed(refuse("the hub holds another plan"));
            let other = end.failed(io::Error::other("unexpected end of file"));
            io::Result::Ok((refused, other))
        });
        let (refused, other) = answered.unwrap();
        let refuses = super::super::attempt::LateRefusal::default() == super::super::attempt::LateRefusal::Refuses;
        assert_eq!(super::super::refusal(&refused).is_some(), refuses);
        // Anything else that comes late is what the closed session looks like.
        assert!(other.to_string().ends_with("a deadline passed"), "{other}");
    }

    #[test]
    fn whom_a_relay_holds_is_said_and_read_back() {
        let said = holds(&[7, 0, 9]);
        assert_eq!((said[0], said.len()), (HOLDS, 1 + 3 * 8));
        assert_eq!(*held(&said[1..]).unwrap(), [7, 0, 9]);
        // A word that ends inside an incarnation does not read.
        assert!(held(&said[1..said.len() - 1]).is_err());
        // The word of the largest job whose window fits one word fits one as well.
        fits(&holds(&[u64::MAX; 337]), "whom a relay holds").unwrap();
    }

    #[test]
    fn an_outcome_is_taken_once() {
        let decided = Ledger::default();
        assert!(decided.take(0));
        // The same outcome again, a skip for one, changes nothing.
        assert!(!decided.take(0));
        assert!(decided.take(1));
        assert!(decided.take(3));
        // Nor does one for a window that was passed.
        assert!(!decided.take(2));
        assert!(!decided.take(3));
    }

    #[test]
    fn a_window_names_its_transfers() {
        let window = Window {
            generation: 2,
            number: 9,
            sealed: [].into(),
            state: 0,
            note: [].into(),
        };
        let next = Window {
            generation: 3,
            ..window.clone()
        };
        assert_ne!(label(TERM, &window, 1), label(SUM, &window, 1));
        assert_ne!(label(TERM, &window, 1), label(TERM, &window, 2));
        assert_ne!(label(TERM, &window, 1), label(TERM, &next, 1));
    }

    #[test]
    fn the_longest_notes_fit_one_word_whatever_the_gangs() {
        for gangs in [2, 3, 8, 64, 204] {
            let member = |gang| Member { gang, incarnation: 1 };
            // A relay's word at its fullest: a note at the bound from every gang, and every
            // spoke gang named as one that is out besides.
            let note = vec![0; report_note_max(gangs)];
            let out: Vec<Member> = (1..gangs).map(member).collect();
            let notes: Vec<(u32, &[u8])> = (0..gangs).map(|gang| (gang, &note[..])).collect();
            fits(&column(7, Finding::Holds, &out, &notes), "a relay's report").unwrap();
            fits(&report(7, 3, Finding::Holds, &note, false), "a report").unwrap();
            // A window that is sealed with every gang, and an outcome, fill their words.
            let window = Window {
                generation: 1,
                number: 7,
                sealed: (0..gangs).map(member).collect(),
                state: 3,
                note: vec![0; window_note_max(gangs)].into(),
            };
            assert_eq!(open(&window).len(), NOTE_MAX, "{gangs} gangs");
            let decided = Outcome {
                window: 7,
                verdict: Verdict::Commit,
                note: vec![0; OUTCOME_NOTE_MAX].into(),
            };
            assert_eq!(outcome(&decided).len(), NOTE_MAX);
        }
    }

    #[test]
    fn the_bytes_of_a_label_are_the_way_and_then_its_window_and_entry() {
        let window = Window {
            generation: 0x0102_0304_0506_0708,
            number: 0x1112_1314_1516_1718,
            sealed: [].into(),
            state: 0,
            note: [].into(),
        };
        let mut bytes = vec![TERM];
        bytes.extend(0x0102_0304_0506_0708_u64.to_be_bytes());
        bytes.extend(0x1112_1314_1516_1718_u64.to_be_bytes());
        bytes.extend(0x2122_2324_u32.to_be_bytes());
        assert_eq!(label(TERM, &window, 0x2122_2324)[..], bytes[..]);
        assert_eq!(align_of::<Label>(), 1);
    }
}
