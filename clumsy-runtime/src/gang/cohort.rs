//! A cohort is the gangs of one job that compute the same thing side by side, joined slot by
//! slot to one of them, the hub.
//!
//! Every member of another gang, a spoke, holds one session to the member of the hub gang in
//! its own slot. The hub opens numbered [windows](Window). In a window each spoke
//! [sends its shares](Spoke::share), the hub [reduces](Hub::reduce) them with its own and
//! sends each result back, each spoke [reports](Spoke::report), and the hub alone
//! [decides](Hub::decide) what the window comes to.
//!
//! Once a cohort has gathered, the loss of a spoke is a value at the hub and never the end of
//! the hub's attempt. A transfer that began runs to its end with the lost gang's term left
//! out, and the window is void once it is decided. The next window is opened without the lost
//! gang, under the next generation. The hub times a spoke: each of its waits on one has the
//! deadline of a pass. A spoke waits for the hub as long as the session stands, and a spoke
//! that loses its hub ends its own attempt.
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
    net::TcpStream,
    tagged::{
        Policy,
        TaggedEndpoint,
        Transport,
    },
    time::timeout,
};
use futures_util::future::{
    join_all,
    try_join,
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

/// One end of a cohort session: what its route answers to.
struct End {
    own: Rc<Shared>,
    session: TcpStream,
    peer: Member,
    /// The hub's end outlives its session. A spoke's end takes its attempt along.
    hub: bool,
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

    fn standing(&self) -> io::Result<()> {
        self.own.check()?;
        match self.lost.get() {
            Some(cause) => Err(io::Error::other(format!(
                "the session with gang {} carries nothing any more: {cause}",
                self.peer.gang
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
        if self.hub {
            let line = format!(
                "clumsy gang: {} slot {} lost gang {}: {cause}\n",
                self.own.gang, self.own.slot, self.peer.gang
            );
            let _ = io::stderr().write_all(line.as_bytes());
        } else {
            self.own.poison(&format!("the hub is gone: {cause}"));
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
    fn slot(&self) -> u32 {
        self.own.slot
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
        self.hub.then_some(self.own.pass_deadline)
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
    /// The gang's expulsion has begun: the hub tells the gangs that stand, or has told them.
    expelled: Cell<bool>,
}

impl Link {
    async fn open(
        own: &Rc<Shared>,
        session: TcpStream,
        peer: Member,
        hub: bool,
        staging: &ReadBuffers,
    ) -> io::Result<Self> {
        let end = Rc::new(End {
            own: own.clone(),
            session: session.clone(),
            peer,
            hub,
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
                "the session with gang {} has too few tags for a route",
                peer.gang
            )));
        }
        Ok(Self {
            route: Route::open(end.clone(), own.slot, endpoint, staging.clone()),
            end,
            told: Cell::new(0),
            heard: Cell::new(0),
            expelled: Cell::new(false),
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

    /// The report of `window` from this spoke, within `deadline`. A spoke that says anything
    /// else, or nothing in time, is lost.
    async fn reported(&self, window: u64, deadline: Duration) -> Option<(u64, Finding)> {
        let Ok(heard) = timeout(deadline, self.hear()).await else {
            self.end.lose("it did not report within the deadline of a pass");
            return None;
        };
        let read = |said: &[u8]| {
            let mut from = Reader(said);
            if (from.u8().ok()?, from.u64().ok()?) != (REPORT, window) {
                return None;
            }
            let state = from.u64().ok()?;
            let finding = match from.u8().ok()? {
                0 => Finding::Holds,
                1 => Finding::Veto,
                _ => return None,
            };
            Some((state, finding))
        };
        let report = heard.ok().flatten().and_then(|said| read(&said));
        if report.is_none() {
            self.end.lose(&format!("it did not report on window {window}"));
        }
        report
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

/// The hub's end of a cohort, at one member of the hub gang.
pub struct Hub {
    own: Rc<Shared>,
    /// One session per spoke gang, in the order of the gangs' numbers.
    links: Box<[Link]>,
    generation: Cell<u64>,
    /// The number of the next window.
    next: Cell<u64>,
}

impl Hub {
    /// Take one session from the member in this slot of each other gang of the job. A caller
    /// that is no such member, or that fails before its session stands, is left out, and its
    /// gang may call again. Callers are answered one at a time. A gather that has not seated
    /// every other gang within the job's rendezvous deadline, counted from here, ends this
    /// member's attempt.
    ///
    /// The member is one of the hub, gang 0 of a job of several, and gathers once: any other
    /// is [refused](super::Refusal).
    pub async fn gather(attempt: &Attempt) -> io::Result<Self> {
        let own = attempt.shared().clone();
        own.check()?;
        let among = attempt.among();
        let (gangs, deadline) = (among.gangs, among.deadline);
        let listener = among.listener.take().ok_or_else(|| {
            refuse("this member holds no listener for the other gangs: it is no member of a hub that has yet to gather")
        })?;
        let hub = of(&own.gang);
        let seated = async {
            let mut links: Vec<Link> = Vec::new();
            while links.len() + 1 < gangs as usize {
                let (session, _) = listener.accept().await?;
                session.set_nodelay(true)?;
                let Ok((spoke, slot, meant)) = introduced(&session, &own.gang).await else {
                    continue;
                };
                let known = links.iter().any(|link| link.end.peer.gang == spoke.gang);
                if slot != own.slot || meant != hub || spoke.gang == hub.gang || spoke.gang >= gangs || known {
                    continue;
                }
                if send_frame(&session, preamble(&own.gang, own.slot, hub)).await.is_err() {
                    continue;
                }
                // Each session stages its chunks apart, so a spoke that takes nothing holds
                // up no other.
                let staging = ReadBuffers::new(CHUNK, STAGING_SLOTS)?;
                if let Ok(link) = Link::open(&own, session, spoke, true, &staging).await {
                    own.adopt(link.end.session.clone());
                    links.push(link);
                }
            }
            io::Result::Ok(links)
        };
        // Nobody expects this member to move anything while the other gangs come.
        own.stage(Stage::Idle);
        let Ok(links) = timeout(deadline, seated).await else {
            let late = format!("gang {} slot {} did not hear from every spoke gang", hub.gang, own.slot);
            return Err(own.failed(io::Error::new(io::ErrorKind::TimedOut, late)));
        };
        let mut links = links.map_err(|error| own.failed(error))?;
        links.sort_by_key(|link| link.end.peer.gang);
        own.stage(Stage::Running);
        Ok(Self {
            own,
            links: links.into(),
            generation: Cell::new(0),
            next: Cell::new(0),
        })
    }

    /// The gangs that stand, in the order of their numbers. The hub's own is among them.
    pub fn standing(&self) -> Box<[Member]> {
        let live = self.links.iter().filter(|link| !link.end.gone());
        let mut standing: Vec<Member> = live.map(|link| link.end.peer).collect();
        standing.push(of(&self.own.gang));
        standing.sort_by_key(|member| member.gang);
        standing.into()
    }

    fn sealed<'a>(&'a self, window: &'a Window) -> impl Iterator<Item = &'a Link> + Clone {
        self.links.iter().filter(|link| window.sealed.contains(&link.end.peer))
    }

    /// Open the next window on the state of version `state`, with a `note` on it.
    ///
    /// Every gang that was lost or said goodbye since the last window is expelled first: the
    /// gangs that stand are told so, and the window opens under the next generation. A gang
    /// lost from here on makes the window void.
    ///
    /// The window is said in one word with its sealed gangs and its note, which is no longer
    /// than [`NOTE_MAX`](super::NOTE_MAX). A longer one ends this member's attempt.
    pub async fn open(&self, state: u64, note: &[u8]) -> io::Result<Window> {
        self.own.check()?;
        loop {
            let lost = self.links.iter().filter(|link| link.end.gone());
            let lost: Vec<Member> = lost
                .filter(|link| !link.expelled.replace(true))
                .map(|link| link.end.peer)
                .collect();
            if lost.is_empty() {
                break;
            }
            self.generation.set(self.generation.get() + 1);
            for member in lost {
                // A gang that cannot be told is lost as well, and is expelled in the next round.
                let stand = self.links.iter().filter(|link| !link.end.gone());
                join_all(stand.map(|link| link.say(expel(member)))).await;
            }
        }
        let window = Window {
            generation: self.generation.get(),
            number: self.next.get(),
            sealed: self.standing(),
            state,
            note: note.into(),
        };
        let said = open(&window);
        fits(&said, "a window with its note").map_err(|error| self.own.failed(error))?;
        self.next.set(window.number + 1);
        join_all(self.sealed(&window).map(|link| link.say(said.clone()))).await;
        self.own.check()?;
        Ok(window)
    }

    /// Reduce the entry `entry` of `window`: take a share as long as `own` from every sealed
    /// gang, hand `fold` the shares by gang in the order of the gangs' numbers, the hub's own
    /// among them, and send what it gives, which is as long as a share, back to every sealed
    /// gang.
    ///
    /// The share of a lost gang is left out, and the transfer still runs to its end for the
    /// others. Both ends reduce the entries of a window in the same order.
    pub async fn reduce(
        &self,
        window: &Window,
        entry: u32,
        own: &[u8],
        fold: impl FnOnce(&[(u32, Vec<u8>)]) -> io::Result<Vec<u8>>,
    ) -> io::Result<Vec<u8>> {
        self.own.check()?;
        let bytes = own.len();
        let asked = label(TO_HUB, window, entry);
        let taken = self.sealed(window).map(|link| async {
            let mut landing = HostLanding::new(bytes);
            link.route.receive(&asked, bytes, &mut landing).await.ok()?;
            Some((link.end.peer.gang, landing.into_bytes()))
        });
        let mut shares: Vec<(u32, Vec<u8>)> = join_all(taken).await.into_iter().flatten().collect();
        shares.push((self.own.gang.gang, own.to_vec()));
        shares.sort_by_key(|(gang, _)| *gang);
        let reduced = fold(&shares).map_err(|error| self.own.failed(error))?;
        if reduced.len() != bytes {
            let length = format!("the reduction of entry {entry} is not as long as a share");
            return Err(self.own.failed(io::Error::other(length)));
        }
        let given = label(FROM_HUB, window, entry);
        join_all(self.sealed(window).map(|link| link.route.send(&given, &reduced))).await;
        self.own.check()?;
        Ok(reduced)
    }

    /// Decide `window` and tell every sealed gang that stands.
    ///
    /// Each sealed gang's report is awaited for the deadline of a pass. The window is
    /// [void](Verdict::Void) when a sealed gang is lost, [skipped](Verdict::Skip) when this
    /// member or a report vetoes it or a gang computed from another state, and
    /// [committed](Verdict::Commit) otherwise. A gang the outcome does not reach is lost, and
    /// the outcome stands.
    ///
    /// The outcome is said in one word with its note, which is no longer than
    /// [`NOTE_MAX`](super::NOTE_MAX). A longer one ends this member's attempt before anything
    /// is decided.
    pub async fn decide(&self, window: &Window, own: Finding, note: &[u8]) -> io::Result<Outcome> {
        self.own.check()?;
        let mut decided = Outcome {
            window: window.number,
            verdict: Verdict::Void,
            note: note.into(),
        };
        fits(&outcome(&decided), "an outcome with its note").map_err(|error| self.own.failed(error))?;
        let deadline = self.own.pass_deadline;
        let reports = join_all(self.sealed(window).map(|link| link.reported(window.number, deadline))).await;
        self.own.check()?;
        let held = |report: &Option<(u64, Finding)>| *report == Some((window.state, Finding::Holds));
        decided.verdict = if self.sealed(window).any(|link| link.end.lost()) {
            Verdict::Void
        } else if own == Finding::Veto || !reports.iter().all(held) {
            Verdict::Skip
        } else {
            Verdict::Commit
        };
        join_all(self.sealed(window).map(|link| link.say(outcome(&decided)))).await;
        self.own.check()?;
        Ok(decided)
    }

    /// Part from every gang that stands.
    pub async fn finish(&self) -> io::Result<()> {
        self.own.check()?;
        join_all(self.links.iter().map(|link| link.route.farewell())).await;
        self.own.check()
    }
}

/// A spoke's end of a cohort, at one member of a gang that is not the hub.
pub struct Spoke {
    own: Rc<Shared>,
    link: Link,
    decided: Ledger,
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
            let staging = ReadBuffers::new(CHUNK, STAGING_SLOTS)?;
            Link::open(&own, session, hub, false, &staging).await
        };
        // The hub answers its callers one at a time, and how long that takes is not this
        // member's to answer for.
        own.stage(Stage::Idle);
        let Ok(link) = timeout(among.deadline, called).await else {
            let late = format!("gang {} slot {} was not answered by its hub", own.gang.gang, own.slot);
            return Err(own.failed(io::Error::new(io::ErrorKind::TimedOut, late)));
        };
        let link = link.map_err(|error| own.failed(error))?;
        own.stage(Stage::Running);
        Ok(Self {
            own,
            link,
            decided: Ledger::default(),
        })
    }

    /// Wait on the hub. This member is idle meanwhile: how long the hub takes is the hub's to
    /// answer for, and nobody expects this member to move anything.
    async fn idle<T>(&self, wait: impl Future<Output = io::Result<T>>) -> io::Result<T> {
        self.own.stage(Stage::Idle);
        let waited = wait.await?;
        self.own.stage(Stage::Running);
        Ok(waited)
    }

    fn me(&self) -> Member {
        of(&self.own.gang)
    }

    /// End this member's attempt over `error`: a word of the hub's that leaves it no part,
    /// or one of its own that is too long to say.
    fn out(&self, error: io::Error) -> io::Error {
        self.own.failed(error)
    }

    /// Whether the hub's word `said` asks nothing more of this member: the expulsion of
    /// another gang, or an outcome it took before. An outcome it has not taken is taken here.
    fn passes(&self, said: &[u8]) -> io::Result<bool> {
        let mut from = Reader(said);
        match from.u8()? {
            EXPEL if member(&mut from)? == self.me() => Err(io::Error::other("the hub expelled this gang")),
            EXPEL => Ok(true),
            OUTCOME => Ok(!self.decided.take(from.u64()?)),
            _ => Ok(false),
        }
    }

    /// The window the hub's word `said` opens, or nothing when the word [passes](Self::passes).
    fn window(&self, said: &[u8]) -> io::Result<Option<Window>> {
        if self.passes(said)? {
            return Ok(None);
        }
        let mut from = Reader(said);
        if from.u8()? != OPEN {
            return Err(io::Error::other("the hub said something other than the next window"));
        }
        let (generation, number, state) = (from.u64()?, from.u64()?, from.u64()?);
        let sealed = (0..from.u32()?).map(|_| member(&mut from));
        let window = Window {
            generation,
            number,
            sealed: sealed.collect::<io::Result<_>>()?,
            state,
            note: from.0.into(),
        };
        if !window.sealed.contains(&self.me()) {
            return Err(io::Error::other(format!("window {number} is sealed without this gang")));
        }
        Ok(Some(window))
    }

    /// The hub's decision on `window` in its word `said`, or nothing when the word
    /// [passes](Self::passes).
    fn decision(&self, said: &[u8], window: u64) -> io::Result<Option<Outcome>> {
        let mut from = Reader(said);
        if (from.u8()?, from.u64()?) == (OUTCOME, window) && self.decided.take(window) {
            let verdict = match from.u8()? {
                0 => Verdict::Commit,
                1 => Verdict::Skip,
                2 => Verdict::Void,
                _ => return Err(io::Error::other("the hub gave a verdict no spoke knows")),
            };
            return Ok(Some(Outcome {
                window,
                verdict,
                note: from.0.into(),
            }));
        }
        if !self.passes(said)? {
            return Err(io::Error::other(format!("the hub did not decide window {window} next")));
        }
        Ok(None)
    }

    /// Wait for the hub to open a window, as long as that takes. Nothing once the hub has
    /// said goodbye. A window sealed without this gang ends its attempt, and so does a word
    /// of the hub's that does not read.
    pub async fn opened(&self) -> io::Result<Option<Window>> {
        loop {
            let Some(said) = self.idle(self.link.hear()).await? else {
                return Ok(None);
            };
            if let Some(window) = self.window(&said).map_err(|error| self.out(error))? {
                return Ok(Some(window));
            }
        }
    }

    /// Send `share` as this gang's part of the entry `entry` of `window`, and take what the
    /// hub reduced the shares to. Both ends reduce the entries of a window in the same order.
    pub async fn share(&self, window: &Window, entry: u32, share: &[u8]) -> io::Result<Vec<u8>> {
        let mut landing = HostLanding::new(share.len());
        let (asked, given) = (label(TO_HUB, window, entry), label(FROM_HUB, window, entry));
        let sent = self.link.route.send(&asked, &share);
        let taken = self.link.route.receive(&given, share.len(), &mut landing);
        self.idle(try_join(sent, taken)).await?;
        Ok(landing.into_bytes())
    }

    /// Report what this gang found in `window`, which it computed from the state of version
    /// `state`, with a `note` on it. The report is said in one word with its note, which is
    /// no longer than [`NOTE_MAX`](super::NOTE_MAX). A longer one ends this member's attempt.
    pub async fn report(&self, window: u64, state: u64, finding: Finding, note: &[u8]) -> io::Result<()> {
        let mut said = vec![REPORT];
        said.extend(window.to_be_bytes());
        said.extend(state.to_be_bytes());
        said.push(match finding {
            Finding::Holds => 0,
            Finding::Veto => 1,
        });
        said.extend(note);
        fits(&said, "a report with its note").map_err(|error| self.out(error))?;
        self.link.say(said).await
    }

    /// Wait for the hub's decision on `window`, as long as that takes. A word of the hub's
    /// that is neither that nor one that changes nothing here ends this member's attempt.
    pub async fn outcome(&self, window: u64) -> io::Result<Outcome> {
        loop {
            let Some(said) = self.idle(self.link.hear()).await? else {
                let parted = format!("the hub parted inside window {window}");
                return Err(self.out(io::Error::other(parted)));
            };
            if let Some(decided) = self.decision(&said, window).map_err(|error| self.out(error))? {
                return Ok(decided);
            }
        }
    }

    /// Say goodbye to the hub and wait for its own.
    pub async fn finish(&self) -> io::Result<()> {
        self.link.route.farewell().await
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
