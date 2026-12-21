//! A cohort is the gangs of one job that compute the same thing side by side, joined slot by
//! slot to one of them, the hub.
//!
//! Every member of another gang, a [spoke](Spoke), holds one session to the member of the hub
//! gang in its own slot. The hub's member in slot 0 is the [publisher](Publisher): it opens
//! numbered [windows](Window) and alone decides what each comes to. Every other member of the
//! hub is a [relay](Relay): it holds one session to the publisher, passes what the publisher
//! says on to the spokes in its slot, and tells the publisher what it finds there.
//!
//! In a window each spoke [sends its shares](Spoke::share), the hub's member in its slot
//! [reduces](Publisher::reduce) them with its own and sends each result back, each spoke
//! [reports](Spoke::report), each relay [reports on its slot](Relay::report), and the
//! publisher [decides](Publisher::decide) once for every slot.
//!
//! Once a cohort has gathered, the loss of a spoke is a value at the hub and never the end of
//! the hub's attempt. A transfer that began runs to its end with the lost gang's term left
//! out, and the window is void for every member once it is decided, whichever slot the gang
//! was lost in. A gang that is out in one slot is out in all: before the publisher opens a
//! window, every member of the hub closes its session with each gang the publisher knows to
//! be out, and the window opens without them under the next generation. A gang that a relay
//! finds out after it reported on a window is still sealed into the next one, which is void
//! for it. The hub times a spoke: each of its waits on one has the deadline of a pass. A
//! spoke waits for the hub as long as the session stands, and a spoke that loses its hub ends
//! its own attempt. The publisher and a relay wait for each other the same way, and either
//! ends its attempt when it loses the other.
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
        STAGING_SLOTS,
        Shared,
    },
    lifeline::Stage,
    refuse,
    route::{
        CHUNK,
        NOTE_MAX,
        Scope,
        TAGS,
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
    buf::ReadBuffers,
    net::{
        TcpListener,
        TcpStream,
    },
    tagged::{
        Policy,
        TaggedEndpoint,
        Transport,
    },
    time::timeout,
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
    rc::Rc,
    task::{
        Poll,
        Waker,
    },
    time::Duration,
};

const PREAMBLE: &str = "clumsy cohort session 1";

// What one end says to the other, ahead of its fields.
const OPEN: u8 = 1;
const OUTCOME: u8 = 2;
const EXPEL: u8 = 3;
const REPORT: u8 = 4;
const COLUMN: u8 = 5;

// Which way a transfer of a window goes.
const TO_HUB: u8 = 0;
const FROM_HUB: u8 = 1;

/// One incarnation of one gang.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Member {
    pub gang: u32,
    pub incarnation: u64,
}

/// One round of the cohort, as the hub opened it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Window {
    /// Changes whenever the membership does.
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
    said: RefCell<VecDeque<Announced>>,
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

    /// The other end, as a cause names it.
    fn there(&self) -> String {
        match self.kind {
            Peer::Own => format!("slot {} of the hub", self.slot),
            Peer::Spoke | Peer::Hub => format!("gang {} slot {}", self.peer.gang, self.slot),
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
            }
            Peer::Hub => self.own.poison(&format!("the hub is gone: {cause}")),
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
    async fn next(&self) -> io::Result<Option<Announced>> {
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

    fn poison(&self, cause: &str) {
        self.lose(cause);
    }

    fn failed(&self, error: io::Error) -> io::Error {
        if let Err(ended) = self.standing() {
            return ended;
        }
        self.lose(&error.to_string());
        error
    }

    fn deadline(&self) -> Option<Duration> {
        (self.kind == Peer::Spoke).then_some(self.own.pass_deadline)
    }

    fn moved(&self) {
        self.own.moved();
    }

    fn announce(&self, pass: Announced) {
        self.said.borrow_mut().push_back(pass);
        self.wake();
    }

    fn part(&self) {
        self.parted.set(true);
        self.wake();
    }
}

/// One cohort session and what has crossed it.
struct Link {
    end: Rc<End>,
    route: Route,
    /// How many times each end has said something. What is said is numbered, so both ends
    /// hold the same order.
    told: Cell<u64>,
    heard: Cell<u64>,
    /// The gang is expelled: the member here has closed its session with it, or parted from
    /// it when it had said goodbye.
    expelled: Cell<bool>,
    /// This end has said goodbye.
    left: Cell<bool>,
}

impl Link {
    /// Open the session with the member in `slot` of the gang `peer`, which is `kind` to this
    /// one. Each session stages its chunks apart, so a peer that takes nothing holds up no
    /// other.
    async fn open(own: &Rc<Shared>, session: TcpStream, peer: Member, slot: u32, kind: Peer) -> io::Result<Self> {
        let end = Rc::new(End {
            own: own.clone(),
            session: session.clone(),
            peer,
            slot,
            kind,
            lost: OnceCell::new(),
            said: RefCell::default(),
            parted: Cell::new(false),
            waiting: RefCell::default(),
        });
        let endpoint = TaggedEndpoint::open(session, Policy::TcpOnly).await?;
        if endpoint.transport() != Transport::Tcp {
            return Err(io::Error::other("a cohort session did not open over framed TCP"));
        }
        if endpoint.max_tag() < TAGS {
            return Err(refuse(format!(
                "the session with {} has too few tags for a route",
                end.there()
            )));
        }
        let staging = ReadBuffers::new(CHUNK, STAGING_SLOTS)?;
        Ok(Self {
            route: Route::open(end.clone(), slot, endpoint, staging),
            end,
            told: Cell::new(0),
            heard: Cell::new(0),
            expelled: Cell::new(false),
            left: Cell::new(false),
        })
    }

    /// Say `said`, which [fits](fits) one word, to the peer.
    async fn say(&self, said: Vec<u8>) -> io::Result<()> {
        let number = self.told.replace(self.told.get() + 1);
        self.route.announce(number, &said).await
    }

    /// What the peer says next, or nothing once it has said goodbye.
    async fn hear(&self) -> io::Result<Option<Box<[u8]>>> {
        let Some(said) = self.end.next().await? else {
            return Ok(None);
        };
        if said.pass != self.heard.replace(self.heard.get() + 1) {
            return Err(self.end.failed(malformed("a cohort session lost its order")));
        }
        Ok(Some(said.note))
    }

    /// Say goodbye and wait for the peer's own. A link parts once.
    async fn part(&self) {
        if !self.left.replace(true) {
            let _ = self.route.farewell().await;
        }
    }

    /// The report on `window` from this spoke, which has the deadline of a pass to say it. A
    /// spoke that says anything else, or nothing in time, is lost.
    async fn reported(&self, window: u64) -> Option<(u64, Finding)> {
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
            if (from.u8().ok()?, from.u64().ok()?) != (REPORT, window) {
                return None;
            }
            let report = (from.u64().ok()?, finding(from.u8().ok()?).ok()?);
            from.end().ok()?;
            Some(report)
        };
        let report = heard.and_then(|said| read(&said));
        if report.is_none() {
            self.end.lose(&format!("it did not report on window {window}"));
        }
        report
    }

    /// What this relay says of `window` in its slot: what it found there, and the gangs that
    /// are out of the cohort there. A relay that says anything else ends this member's
    /// attempt.
    async fn column(&self, window: u64) -> io::Result<(Finding, Vec<Member>)> {
        let read = |said: Option<Box<[u8]>>| {
            let said = said.ok_or_else(|| malformed("a relay parted inside a window"))?;
            let mut from = Reader(&said);
            if (from.u8()?, from.u64()?) != (COLUMN, window) {
                return Err(malformed("a relay did not report on the window that is open"));
            }
            let found = finding(from.u8()?)?;
            let out = (0..from.u32()?).map(|_| member(&mut from));
            let out = out.collect::<io::Result<Vec<Member>>>()?;
            from.end()?;
            Ok((found, out))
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

fn label(way: u8, window: &Window, entry: u32) -> [u8; 21] {
    let mut label = [way; 21];
    label[1..9].copy_from_slice(&window.generation.to_be_bytes());
    label[9..17].copy_from_slice(&window.number.to_be_bytes());
    label[17..].copy_from_slice(&entry.to_be_bytes());
    label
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
/// hub it means.
async fn introduced(session: &TcpStream, ours: &Identity) -> io::Result<(Member, u32, Member)> {
    let fields = receive_frame(session).await?;
    let mut from = Reader(&fields);
    if &*from.text()? != PREAMBLE {
        return Err(malformed("the other end does not open a cohort session"));
    }
    let theirs = Identity::read(&mut from)?;
    let slot = from.u32()?;
    let hub = member(&mut from)?;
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
    Ok((theirs, slot, hub))
}

fn preamble(ours: &Identity, slot: u32, hub: Member) -> Vec<u8> {
    let mut out = Writer::default();
    out.text(PREAMBLE);
    ours.write(&mut out);
    out.u32(slot);
    out.u32(hub.gang);
    out.u64(hub.incarnation);
    out.frame()
}

fn of(gang: &Identity) -> Member {
    Member {
        gang: gang.gang,
        incarnation: gang.incarnation,
    }
}

fn report(window: u64, state: u64, finding: Finding) -> Vec<u8> {
    let mut said = vec![REPORT];
    said.extend(window.to_be_bytes());
    said.extend(state.to_be_bytes());
    said.push(finding as u8);
    said
}

fn column(window: u64, finding: Finding, out: &[Member]) -> Vec<u8> {
    let mut said = vec![COLUMN];
    said.extend(window.to_be_bytes());
    said.push(finding as u8);
    said.extend((out.len() as u32).to_be_bytes());
    for member in out {
        said.extend(member.gang.to_be_bytes());
        said.extend(member.incarnation.to_be_bytes());
    }
    said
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
    own.stage(Stage::Idle);
    let Ok(joined) = timeout(deadline, joining).await else {
        let late = format!("gang {} slot {} {late}", own.gang.gang, own.slot);
        return Err(own.failed(io::Error::new(io::ErrorKind::TimedOut, late)));
    };
    let joined = joined.map_err(|error| own.failed(error))?;
    own.stage(Stage::Running);
    Ok(joined)
}

/// Whom a member of the hub seats: what the caller is to it, its gang and its slot.
type Place = (Peer, u32, u32);

/// Answer one caller of a member of the hub: a spoke in this member's slot, or, at the
/// publisher, another member of the hub gang. A caller is answered when nobody holds its
/// place among `taken`, and holds it from then on unless its session fails to open.
async fn answer(own: &Rc<Shared>, session: TcpStream, gangs: u32, taken: &RefCell<Vec<Place>>) -> io::Result<Link> {
    session.set_nodelay(true)?;
    let hub = of(&own.gang);
    let (caller, slot, meant) = introduced(&session, &own.gang).await?;
    let kind = if caller == hub { Peer::Own } else { Peer::Spoke };
    let known = match kind {
        Peer::Own => own.slot == 0 && (1..own.gang.slots).contains(&slot),
        _ => slot == own.slot && (1..gangs).contains(&caller.gang),
    };
    let place = (kind, caller.gang, slot);
    if !known || meant != hub || taken.borrow().contains(&place) {
        return Err(io::Error::other("the caller is no member this one still waits for"));
    }
    taken.borrow_mut().push(place);
    let opened = async {
        send_frame(&session, preamble(&own.gang, own.slot, hub)).await?;
        Link::open(own, session.clone(), caller, slot, kind).await
    };
    let opened = opened.await;
    if opened.is_err() {
        taken.borrow_mut().retain(|held| *held != place);
    }
    opened
}

/// Take the sessions a member of the hub gathers: one from the member in its slot of each
/// other gang of the job, which has `gangs` of them, and at the publisher one from each other
/// member of the hub. A caller that is none of them, or that fails before its session stands,
/// is left out, and whoever it stood for may call again. The callers are answered side by
/// side, so one that says nothing holds up no other.
async fn seat(own: &Rc<Shared>, listener: &TcpListener, gangs: u32) -> io::Result<Vec<Link>> {
    let relays = if own.slot == 0 { own.gang.slots - 1 } else { 0 };
    let expected = (gangs - 1 + relays) as usize;
    let mut links: Vec<Link> = Vec::with_capacity(expected);
    let taken = RefCell::new(Vec::with_capacity(expected));
    let mut callers = FuturesUnordered::new();
    // One accept stays in flight across the callers it is raced with: dropping it could lose
    // a connection that was already taken.
    let mut accepting = Box::pin(listener.accept());
    while links.len() < expected {
        let next = if callers.is_empty() {
            Either::Left(accepting.as_mut().await)
        } else {
            match select(accepting.as_mut(), callers.next()).await {
                Either::Left((caller, _)) => Either::Left(caller),
                Either::Right((answered, _)) => Either::Right(answered),
            }
        };
        match next {
            Either::Left(caller) => {
                callers.push(answer(own, caller?.0, gangs, &taken));
                accepting.set(listener.accept());
            }
            Either::Right(Some(Ok(link))) => {
                own.adopt(link.end.session.clone());
                links.push(link);
            }
            Either::Right(_) => {}
        }
    }
    Ok(links)
}

/// Take the listener a member of the hub holds for its cohort, which it gathers once.
fn listener(attempt: &Attempt) -> io::Result<TcpListener> {
    attempt.among().listener.take().ok_or_else(|| {
        refuse("this member holds no listener for a cohort: it is no member of a hub that has yet to gather")
    })
}

/// One member of the hub and the spokes in its slot.
struct Column {
    own: Rc<Shared>,
    /// One session per spoke gang, in the order of the gangs' numbers.
    links: Box<[Link]>,
}

impl Column {
    fn new(own: Rc<Shared>, mut links: Vec<Link>) -> Self {
        links.sort_by_key(|link| link.end.peer.gang);
        Self {
            own,
            links: links.into(),
        }
    }

    fn sealed<'a>(&'a self, window: &'a Window) -> impl Iterator<Item = &'a Link> + Clone {
        self.links.iter().filter(|link| window.sealed.contains(&link.end.peer))
    }

    /// The gangs that are out of the cohort in this slot and not expelled yet: their session
    /// ended, or they said goodbye.
    fn out(&self) -> impl Iterator<Item = Member> + '_ {
        let out = self.links.iter().filter(|link| link.end.gone() && !link.expelled.get());
        out.map(|link| link.end.peer)
    }

    /// Expel `member`: part from its gang in this slot, or close the session with it when it
    /// has not said goodbye, and tell the gangs that stand.
    async fn expel(&self, member: Member) {
        if let Some(link) = self.links.iter().find(|link| link.end.peer == member) {
            link.expelled.set(true);
            if link.end.parted.get() && !link.end.lost() {
                link.part().await;
            } else {
                link.end.lose("its gang is expelled from the cohort");
            }
        }
        let stand = self.links.iter().filter(|link| !link.end.gone());
        join_all(stand.map(|link| link.say(expel(member)))).await;
    }

    /// Say `said` to every gang of `window`.
    async fn tell(&self, window: &Window, said: &[u8]) {
        join_all(self.sealed(window).map(|link| link.say(said.to_vec()))).await;
    }

    async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        bytes: usize,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.own.check()?;
        let asked = label(TO_HUB, window, entry);
        let taken = self.sealed(window).map(|link| async {
            let mut landing = HostLanding::new(bytes);
            link.route.receive(&asked, bytes, &mut landing).await.ok()?;
            Some((link.end.peer.gang, landing.into_bytes()))
        });
        let shares: Vec<(u32, Vec<u8>)> = join_all(taken).await.into_iter().flatten().collect();
        let reduced = fold(shares).await.map_err(|error| self.own.failed(error))?;
        if reduced.len() != bytes {
            let length = format!("the reduction of entry {entry} is not as long as a share");
            return Err(self.own.failed(io::Error::other(length)));
        }
        let given = label(FROM_HUB, window, entry);
        join_all(self.sealed(window).map(|link| link.route.send(&given, &reduced))).await;
        self.own.check()?;
        Ok(reduced)
    }

    /// Check that every gang that stands holds `ours` under the name `what` in this slot. A
    /// gang that holds other bytes is lost here and [refused](super::Refusal) at its own end.
    async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.own.check()?;
        let stand = self.links.iter().filter(|link| !link.end.gone());
        join_all(stand.map(|link| link.route.agree(what, ours))).await;
        self.own.check()
    }

    /// Whether every gang of `window` reports in this slot that the window holds, computed
    /// from the window's state. Each report is awaited for the deadline of a pass.
    async fn holds(&self, window: &Window) -> bool {
        let reports = join_all(self.sealed(window).map(|link| link.reported(window.number))).await;
        let held = |report: &Option<(u64, Finding)>| *report == Some((window.state, Finding::Holds));
        reports.iter().all(held)
    }

    /// Part from every gang that stands.
    async fn part(&self) {
        join_all(self.links.iter().map(Link::part)).await;
    }
}

/// The end of the member that decides for a cohort: the member in slot 0 of the hub gang.
pub struct Publisher {
    column: Column,
    /// One session per other member of the hub gang, in the order of their slots.
    relays: Box<[Link]>,
    /// The gangs that were found out of the cohort in some slot, until they are expelled.
    out: RefCell<Vec<Member>>,
    generation: Cell<u64>,
    /// The number of the next window.
    next: Cell<u64>,
}

impl Publisher {
    /// Take one session from the member in slot 0 of each other gang of the job, and one from
    /// each other member of the hub gang. A caller that is none of them, or that fails before
    /// its session stands, is left out, and whoever it stood for may call again. A gather
    /// that has not seated them all within the job's rendezvous deadline, counted from here,
    /// ends this member's attempt.
    ///
    /// The member is the one in slot 0 of the hub, gang 0 of a job of several, and gathers
    /// once: any other is [refused](super::Refusal).
    pub async fn gather(attempt: &Attempt) -> io::Result<Self> {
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
            column: Column::new(own, spokes),
            relays: relays.into(),
            out: RefCell::default(),
            generation: Cell::new(0),
            next: Cell::new(0),
        })
    }

    /// The gangs that stand, in the order of their numbers: those that are not known to be
    /// out of the cohort in any slot. The hub's own is among them.
    pub fn standing(&self) -> Box<[Member]> {
        let out = self.out.borrow();
        let stands = |link: &&Link| !link.end.gone() && !link.expelled.get() && !out.contains(&link.end.peer);
        let mut standing: Vec<Member> = self
            .column
            .links
            .iter()
            .filter(stands)
            .map(|link| link.end.peer)
            .collect();
        standing.push(of(&self.column.own.gang));
        standing.sort_by_key(|member| member.gang);
        standing.into()
    }

    /// Say `said` to every relay. A relay that cannot be told ends this member's attempt.
    async fn relay(&self, said: &[u8]) {
        join_all(self.relays.iter().map(|relay| relay.say(said.to_vec()))).await;
    }

    /// Open the next window on the state of version `state`, with a `note` on it.
    ///
    /// Every gang that was found out of the cohort since the last window was opened, in any
    /// slot, is expelled first: every member of the hub closes its session with it, the gangs
    /// that stand are told so, and the window opens under the next generation. A gang lost
    /// from here on makes the window void.
    ///
    /// The window is said in one word, its sealed gangs and its note included. A word holds
    /// [`NOTE_MAX`](super::NOTE_MAX) bytes, and a window that takes more ends this member's
    /// attempt.
    pub async fn open(&self, state: u64, note: &[u8]) -> io::Result<Window> {
        let own = &self.column.own;
        own.check()?;
        loop {
            let mut lost = self.out.take();
            lost.extend(self.column.out());
            let expelled = |member: &Member| {
                self.column
                    .links
                    .iter()
                    .any(|link| link.end.peer == *member && link.expelled.get())
            };
            lost.retain(|member| !expelled(member));
            lost.sort_by_key(|member| member.gang);
            lost.dedup();
            if lost.is_empty() {
                break;
            }
            self.generation.set(self.generation.get() + 1);
            for member in lost {
                // A gang that cannot be told is lost as well, and is expelled in the next round.
                both(self.column.expel(member), self.relay(&expel(member))).await;
            }
        }
        own.check()?;
        let window = Window {
            generation: self.generation.get(),
            number: self.next.get(),
            sealed: self.standing(),
            state,
            note: note.into(),
        };
        let said = open(&window);
        fits(&said, "a window with its note").map_err(|error| own.failed(error))?;
        self.next.set(window.number + 1);
        both(self.column.tell(&window, &said), self.relay(&said)).await;
        own.check()?;
        Ok(window)
    }

    /// Reduce the entry `entry` of `window` in this member's slot: take a share of `bytes`
    /// bytes from every other sealed gang, hand `fold` the shares by gang in the order of the
    /// gangs' numbers, and send what it gives, which is as long as a share, back to each of
    /// those gangs. The hub's own share is the fold's to add: its gang is the first in that
    /// order.
    ///
    /// The share of a lost gang is left out, and the transfer still runs to its end for the
    /// others. Both ends reduce the entries of a window in the same order.
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        bytes: usize,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.column.reduce(window, entry, bytes, fold).await
    }

    /// Check that the member in slot 0 of every gang that stands holds `ours` under the name
    /// `what`: a digest of a plan, for one. Both ends call it in the same order. A gang that
    /// holds other bytes is lost here and [refused](super::Refusal) at its own end.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.column.agree(what, ours).await
    }

    /// Decide `window` and tell every member of every sealed gang that stands, the hub's
    /// through its relays.
    ///
    /// Each sealed gang's report in this slot is awaited for the deadline of a pass, and each
    /// relay's on its own slot for as long as the relay takes. The window is
    /// [void](Verdict::Void) when a sealed gang is out of the cohort in any slot,
    /// [skipped](Verdict::Skip) when a member of the hub or a report vetoes it or a member
    /// computed from another state, and [committed](Verdict::Commit) otherwise. A gang the
    /// outcome does not reach is lost, and the outcome stands.
    ///
    /// The outcome is said in one word, its note included. A word holds
    /// [`NOTE_MAX`](super::NOTE_MAX) bytes, and an outcome that takes more ends this member's
    /// attempt before anything is decided.
    pub async fn decide(&self, window: &Window, own: Finding, note: &[u8]) -> io::Result<Outcome> {
        let me = &self.column.own;
        me.check()?;
        let mut decided = Outcome {
            window: window.number,
            verdict: Verdict::Void,
            note: note.into(),
        };
        fits(&outcome(&decided), "an outcome with its note").map_err(|error| me.failed(error))?;
        let mut held = self.column.holds(window).await && own == Finding::Holds;
        // A relay hears its spokes first, each for the deadline of a pass. How long that takes
        // is the relay's to answer for, and nobody expects this member to move anything.
        me.stage(Stage::Idle);
        let columns = join_all(self.relays.iter().map(|relay| relay.column(window.number))).await;
        me.stage(Stage::Running);
        let mut out: Vec<Member> = self.column.out().collect();
        for column in columns {
            let (found, gone) = column?;
            held &= found == Finding::Holds;
            out.extend(gone);
        }
        me.check()?;
        decided.verdict = if window.sealed.iter().any(|member| out.contains(member)) {
            Verdict::Void
        } else if held {
            Verdict::Commit
        } else {
            Verdict::Skip
        };
        self.out.borrow_mut().extend(out);
        let said = outcome(&decided);
        both(self.column.tell(window, &said), self.relay(&said)).await;
        me.check()?;
        Ok(decided)
    }

    /// Part from every relay, as long as each takes to part, and from every gang that stands.
    pub async fn finish(&self) -> io::Result<()> {
        let me = &self.column.own;
        me.check()?;
        // A relay parts once it has taken the goodbye. How long that takes is the relay's to
        // answer for, and nobody expects this member to move anything.
        me.stage(Stage::Idle);
        both(self.column.part(), join_all(self.relays.iter().map(Link::part))).await;
        me.stage(Stage::Running);
        me.check()
    }
}

/// The end of a member that follows another: a spoke the hub's member in its slot, a relay
/// the publisher.
struct Follower {
    own: Rc<Shared>,
    link: Link,
    decided: Ledger,
}

impl Follower {
    /// Wait on the other end. This member is idle meanwhile: how long the other end takes is
    /// that end's to answer for, and nobody expects this member to move anything.
    async fn idle<T>(&self, wait: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        self.own.stage(Stage::Idle);
        let waited = wait.await?;
        self.own.stage(Stage::Running);
        Ok(waited)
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

/// The end of a member of the hub gang that is not the publisher. It passes what the
/// publisher says on to the spokes in its slot, and tells the publisher what it finds there.
pub struct Relay {
    column: Column,
    publisher: Follower,
}

impl Relay {
    /// Call the publisher, and take one session from the member in this slot of each other
    /// gang of the job. A caller that is no such member, or that fails before its session
    /// stands, is left out, and its gang may call again. A gather that is not whole within
    /// the job's rendezvous deadline, counted from here, ends this member's attempt.
    ///
    /// The member is one of the hub, gang 0 of a job of several, in another slot than 0, and
    /// gathers once: any other is [refused](super::Refusal).
    pub async fn gather(attempt: &Attempt) -> io::Result<Self> {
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
        Ok(Self {
            publisher: Follower {
                own: own.clone(),
                link,
                decided: Ledger::default(),
            },
            column: Column::new(own, links),
        })
    }

    /// Wait for the publisher to open a window, as long as that takes, and pass it on to the
    /// gangs it is sealed with. Nothing once the publisher has said goodbye. A gang the
    /// publisher expels meanwhile is expelled in this slot too.
    pub async fn opened(&self) -> io::Result<Option<Window>> {
        loop {
            let Some(word) = self.publisher.next().await? else {
                return Ok(None);
            };
            match word {
                Word::Open(window) => {
                    self.column.tell(&window, &open(&window)).await;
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

    /// Reduce the entry `entry` of `window` in this member's slot, as
    /// [the publisher does in its own](Publisher::reduce).
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        bytes: usize,
        fold: impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.column.reduce(window, entry, bytes, fold).await
    }

    /// Check that the member in this slot of every gang that stands holds `ours` under the
    /// name `what`, as [the publisher does in its own](Publisher::agree).
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.column.agree(what, ours).await
    }

    /// Tell the publisher what `window` came to in this slot: whether this member, which
    /// computed it from the state of version `state`, and every sealed gang's report hold it,
    /// and which gangs are out of the cohort here. Each sealed gang's report is awaited for
    /// the deadline of a pass.
    pub async fn report(&self, window: &Window, state: u64, finding: Finding) -> io::Result<()> {
        let own = &self.column.own;
        own.check()?;
        let held = self.column.holds(window).await && state == window.state;
        own.check()?;
        let out: Vec<Member> = self.column.out().collect();
        let found = if held { finding } else { Finding::Veto };
        let said = column(window.number, found, &out);
        fits(&said, "a relay's report").map_err(|error| own.failed(error))?;
        self.publisher.link.say(said).await
    }

    /// Wait for the publisher's decision on `window`, as long as that takes, and pass it on
    /// to the gangs the window is sealed with. Any other word ends this member's attempt.
    pub async fn outcome(&self, window: &Window) -> io::Result<Outcome> {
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
        self.column.tell(window, &outcome(&decided)).await;
        self.column.own.check()?;
        Ok(decided)
    }

    /// Part from the publisher, as long as that takes, and from every gang that stands.
    pub async fn finish(&self) -> io::Result<()> {
        self.column.own.check()?;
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
}

impl Spoke {
    /// Call the hub's member in this slot, where the bootstrap says it listens. A hub that
    /// has not answered within the job's rendezvous deadline, counted from here, ends this
    /// member's attempt. A member that was handed no hub is [refused](super::Refusal).
    pub async fn call(attempt: &Attempt) -> io::Result<Self> {
        let own = attempt.shared().clone();
        own.check()?;
        let among = attempt.among();
        let Some(Counterpart { incarnation, address }) = &among.hub else {
            return Err(refuse("this member was handed no hub to call"));
        };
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
        let link = joined(&own, among.deadline, called, "was not answered by its hub").await?;
        Ok(Self {
            hub: Follower {
                own,
                link,
                decided: Ledger::default(),
            },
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
    /// of the hub's that does not read.
    pub async fn opened(&self) -> io::Result<Option<Window>> {
        match self.next().await? {
            None => Ok(None),
            Some(Word::Open(window)) if window.sealed.contains(&self.me()) => Ok(Some(window)),
            Some(Word::Open(window)) => {
                let without = format!("window {} is sealed without this gang", window.number);
                Err(self.hub.out(without))
            }
            Some(_) => Err(self.hub.out("the hub said something other than the next window")),
        }
    }

    /// Send `share` as this gang's part of the entry `entry` of `window`, and take what the
    /// hub reduced the shares to. Both ends reduce the entries of a window in the same order.
    pub async fn share(&self, window: &Window, entry: u32, share: &[u8]) -> io::Result<Vec<u8>> {
        let mut landing = HostLanding::new(share.len());
        let (asked, given) = (label(TO_HUB, window, entry), label(FROM_HUB, window, entry));
        let route = &self.hub.link.route;
        let sent = route.send(&asked, &share);
        let taken = route.receive(&given, share.len(), &mut landing);
        self.hub.idle(try_join(sent, taken)).await?;
        Ok(landing.into_bytes())
    }

    /// Check that the hub's member in this slot holds `ours` under the name `what`, as long
    /// as the hub takes to say what it holds. Both ends call it in the same order. A hub that
    /// holds other bytes [refuses](super::Refusal) this member.
    pub async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        self.hub.idle(self.hub.link.route.agree(what, ours)).await
    }

    /// Report what this member found in `window`, which it computed from the state of
    /// version `state`.
    pub async fn report(&self, window: &Window, state: u64, finding: Finding) -> io::Result<()> {
        self.hub.link.say(report(window.number, state, finding)).await
    }

    /// Wait for the decision on `window`, as long as that takes. A word of the hub's that is
    /// neither that nor one that changes nothing here ends this member's attempt.
    pub async fn outcome(&self, window: &Window) -> io::Result<Outcome> {
        let number = window.number;
        match self.next().await? {
            Some(Word::Outcome(decided)) if decided.window == number => Ok(decided),
            Some(_) => Err(self.hub.out(format!("the hub did not decide window {number} next"))),
            None => Err(self.hub.out(format!("the hub parted inside window {number}"))),
        }
    }

    /// Say goodbye to the hub and wait for its own, as long as that takes.
    pub async fn finish(&self) -> io::Result<()> {
        self.hub.idle(self.hub.link.route.farewell()).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_ne!(label(TO_HUB, &window, 1), label(FROM_HUB, &window, 1));
        assert_ne!(label(TO_HUB, &window, 1), label(TO_HUB, &window, 2));
        assert_ne!(label(TO_HUB, &window, 1), label(TO_HUB, &next, 1));
    }
}
