//! A member's side of one attempt: it joins its gang, starts with it and ends with it.

use super::{
    Bootstrap,
    Counterpart,
    Entries,
    Hello,
    Identity,
    Route,
    Seat,
    Table,
    lifeline::{
        Lifeline,
        Stage,
    },
    meeting::{
        FromMeeting,
        ToMeeting,
    },
    refuse,
    route::{
        Above,
        NOTE_MAX,
    },
    slots::{
        CardChoice,
        Lender,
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
    net::{
        TcpListener,
        TcpStream,
    },
    sync::LocalSemaphore,
    time::{
        sleep,
        timeout,
        timeout_at,
    },
};
use futures_util::{
    StreamExt,
    TryFutureExt as _,
    future::{
        Either,
        select,
        try_join,
        try_join_all,
    },
    stream::FuturesUnordered,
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
    pin::{
        Pin,
        pin,
    },
    rc::Rc,
    task::{
        Poll,
        Waker,
    },
    time::{
        Duration,
        Instant,
    },
};

const PREAMBLE: &str = "clumsy gang session 4";
/// How often a member that holds at a point looks whether its launcher has released it.
const HELD: Duration = Duration::from_millis(10);

/// What the routes of one attempt share: its deadline and its end.
pub(super) struct Shared {
    pub gang: Identity,
    pub slot: u32,
    pub pass_deadline: Duration,
    /// What lends memory of the card this member runs on, to its route with every other
    /// member of its gang.
    pub lender: Option<Rc<dyn Lender>>,
    poisoned: OnceCell<Box<str>>,
    /// Every session that ends with the attempt.
    sessions: RefCell<Vec<TcpStream>>,
    /// The member's lifeline to its launcher, when it arrived at one.
    lifeline: Option<Lifeline>,
    /// The points this member holds at, by name.
    holds: Box<[Box<str>]>,
    /// The passes peers have announced and this member has not taken, each with the span it
    /// was announced under.
    announced: RefCell<VecDeque<(Announced, Above)>>,
    /// A peer has said goodbye.
    parting: Cell<bool>,
    /// Who waits for a peer to say something or for the attempt to end, each wait under a
    /// number of its own.
    waiting: RefCell<Vec<(u64, Waker)>>,
    /// The number of the next wait.
    waits: Cell<u64>,
}

/// A member's place among the gangs of its job.
pub(super) struct Among {
    /// How many gangs the job has.
    pub gangs: u32,
    /// The hub's member in this slot, for a member of another gang.
    pub hub: Option<Counterpart>,
    /// Where a member of the hub listens for the other gangs, until its hub takes it.
    pub listener: Cell<Option<TcpListener>>,
    /// How long the gangs of the job have to join each other.
    pub deadline: Duration,
}

/// A pass a peer has announced.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Announced {
    /// The number of the pass.
    pub pass: u64,
    /// The slot that announced it.
    pub from: u32,
    /// What the announcer says of the pass. Its meaning is the program's.
    pub note: Box<[u8]>,
}

impl Shared {
    /// A member of a gang of one that no launcher stands by and that holds no session.
    #[cfg(test)]
    pub fn alone() -> Self {
        Self {
            gang: Identity {
                job: "tests".into(),
                epoch: 1,
                gang: 1,
                incarnation: 1,
                slots: 1,
                credential: "word".into(),
            },
            slot: 0,
            pass_deadline: Duration::from_secs(1),
            lender: None,
            poisoned: OnceCell::new(),
            sessions: RefCell::default(),
            lifeline: None,
            holds: Box::default(),
            announced: RefCell::default(),
            parting: Cell::new(false),
            waiting: RefCell::default(),
            waits: Cell::new(0),
        }
    }

    /// Count a wait on a peer that begins or ends well, for whoever watches that this member
    /// is not stuck.
    pub fn moved(&self) {
        if let Some(lifeline) = &self.lifeline {
            lifeline.moved();
        }
    }

    /// How long this process has not run since it arrived at its launcher: it was stopped as
    /// a whole, or its host starved it. A process no launcher stands by does not know.
    pub fn away(&self) -> Duration {
        self.lifeline.as_ref().map_or(Duration::ZERO, Lifeline::away)
    }

    /// Wait for `wait`, for no longer than this process runs for `deadline`. See [`within`].
    pub async fn within<T>(&self, deadline: Duration, wait: impl Future<Output = T>) -> Option<T> {
        within(|| self.away(), deadline, pin!(wait)).await
    }

    /// Count `bytes` of a transfer that have left for a peer, for the record a launcher keeps.
    pub fn sent(&self, bytes: usize) {
        if let Some(lifeline) = &self.lifeline {
            lifeline.sent(bytes);
        }
    }

    /// Count `bytes` of a transfer that have landed from a peer, for the record a launcher
    /// keeps.
    pub fn received(&self, bytes: usize) {
        if let Some(lifeline) = &self.lifeline {
            lifeline.received(bytes);
        }
    }

    /// A peer has announced `pass` under the span `above`.
    pub fn announce(&self, pass: Announced, above: Above) {
        self.announced.borrow_mut().push_back((pass, above));
        self.wake();
    }

    /// A peer has said goodbye: the gang parts.
    pub fn part(&self) {
        self.parting.set(true);
        self.wake();
    }

    /// Ask every [wait](Self::until) again.
    pub fn wake(&self) {
        for (_, waiting) in self.waiting.take() {
            waiting.wake();
        }
    }

    /// Wait until `ready` gives something. It is asked again whenever a peer announces a pass
    /// or says goodbye, when the attempt ends, and when it is [woken](Self::wake).
    pub async fn until<T>(&self, mut ready: impl FnMut(&Self) -> Option<T>) -> T {
        /// Takes a wait off the list when it ends, found or dropped.
        struct Listed<'a>(&'a Shared, u64);
        impl Drop for Listed<'_> {
            fn drop(&mut self) {
                let Self(shared, wait) = *self;
                shared.waiting.borrow_mut().retain(|(listed, _)| *listed != wait);
            }
        }
        let wait = self.waits.replace(self.waits.get() + 1);
        let _listed = Listed(self, wait);
        poll_fn(|cx| {
            if let Some(found) = ready(self) {
                return Poll::Ready(found);
            }
            let mut waiting = self.waiting.borrow_mut();
            match waiting.iter_mut().find(|(listed, _)| *listed == wait) {
                Some((_, waker)) => waker.clone_from(cx.waker()),
                None => waiting.push((wait, cx.waker().clone())),
            }
            Poll::Pending
        })
        .await
    }

    pub fn stage(&self, stage: Stage) {
        if let Some(lifeline) = &self.lifeline {
            lifeline.stage(stage);
        }
    }

    /// This member is idle for as long as what comes back lives, and runs again after it if
    /// it ran until now.
    fn idling(&self) -> Idling<'_> {
        let runs = self.lifeline.as_ref().is_some_and(Lifeline::idles);
        Idling { own: self, runs }
    }

    /// This member is idle for as long as what comes back lives, and runs after it whatever
    /// it did until now: a wait of the runtime's own, on a peer whose time is that peer's to
    /// answer for.
    pub fn waiting(&self) -> Idling<'_> {
        self.stage(Stage::Idle);
        Idling { own: self, runs: true }
    }

    /// Wait for `wait` as [`Attempt::idle`] says.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> io::Result<T> {
        self.check()?;
        let _idle = self.idling();
        let ended = self.until(|shared| shared.check().err());
        match select(pin!(wait), pin!(ended)).await {
            Either::Left((outcome, _)) => Ok(outcome),
            Either::Right((ended, _)) => Err(ended),
        }
    }

    /// Pass the point `name` as [`Attempt::point`] says.
    pub async fn point(&self, name: &str) -> io::Result<()> {
        // Nobody asked this member to hold anywhere: every member of a job that is not run
        // to see how it takes a fault.
        if self.holds.is_empty() {
            return Ok(());
        }
        let armed = self.holds.iter().any(|held| **held == *name);
        let Some(lifeline) = self.lifeline.as_ref().filter(|_| armed) else {
            return Ok(());
        };
        self.check()?;
        lifeline.hold(name).map_err(|error| self.failed(error))?;
        let released = async {
            while !lifeline.released() {
                sleep(HELD).await;
            }
        };
        self.idle(released).await
    }

    /// End the attempt. The first cause is the one kept and reported, on standard error where
    /// a supervisor reads it: every session closes at once, and a frame that carried the
    /// cause would race that close.
    pub fn poison(&self, cause: &str) {
        if self.poisoned.set(cause.into()).is_err() {
            return;
        }
        // One write: the members of a gang share a standard error, and their lines would
        // run into each other piece by piece.
        let line = format!(
            "clumsy gang: {} slot {} ends its attempt: {cause}\n",
            self.gang, self.slot
        );
        let _ = io::stderr().write_all(line.as_bytes());
        for session in &*self.sessions.borrow() {
            let _ = session.shutdown(Shutdown::Both);
        }
        self.wake();
    }

    /// `session` ends with the attempt from here on. One that comes after the attempt ended
    /// is closed at once.
    pub fn adopt(&self, session: TcpStream) {
        if self.poisoned.get().is_some() {
            let _ = session.shutdown(Shutdown::Both);
        }
        self.sessions.borrow_mut().push(session);
    }

    pub fn check(&self) -> io::Result<()> {
        match self.poisoned.get() {
            Some(cause) => Err(io::Error::other(format!(
                "the attempt carries nothing any more: {cause}"
            ))),
            None => Ok(()),
        }
    }

    /// End the attempt over `error`. The error comes back unless the attempt had ended
    /// before: then `error` is what the closed sessions look like, and the first cause is the
    /// answer, but for a [refusal](super::Refusal) the build [lets through](LateRefusal).
    pub fn failed(&self, error: io::Error) -> io::Error {
        if let Err(ended) = self.check() {
            return LateRefusal::default().answer(ended, error);
        }
        self.poison(&error.to_string());
        error
    }
}

/// A wait a member is idle for. When it is over, a member that is to run after it runs:
/// when the wait ended, and when whoever awaited it gave it up, so that no member is left
/// idle by a wait nobody is in any more. One that did not run before a wait of its own
/// stays idle, and an attempt that has ended runs nothing more and stays as it is.
pub(super) struct Idling<'a> {
    own: &'a Shared,
    runs: bool,
}

impl Idling<'_> {
    /// The member stays idle after this wait: nothing of a pass follows it.
    pub fn stays(mut self) {
        self.runs = false;
    }
}

impl Drop for Idling<'_> {
    fn drop(&mut self) {
        if self.runs && self.own.poisoned.get().is_none() {
            self.own.stage(Stage::Running);
        }
    }
}

/// Wait for `wait`, for no longer than this process runs for `deadline`. `away` says how long
/// the process has not run so far, and what is added to that during the wait is not counted:
/// a job that is stopped as a whole stops whoever the wait is on as well, and nothing came
/// any nearer in that time. `None` once the deadline has passed.
pub(super) async fn within<T>(
    away: impl Fn() -> Duration,
    deadline: Duration,
    mut wait: Pin<&mut impl Future<Output = T>>,
) -> Option<T> {
    let (began, before) = (Instant::now(), away());
    let mut left = deadline;
    loop {
        if let Ok(outcome) = timeout(left, wait.as_mut()).await {
            return Some(outcome);
        }
        let ran = began.elapsed().saturating_sub(away().saturating_sub(before));
        if ran >= deadline {
            return None;
        }
        left = deadline - ran;
    }
}

/// What a member answers with when it is [refused](super::Refusal) after its attempt, or
/// the session the refusal came over, has ended for another cause.
/// `clumsy.gang.late_refusal` selects it when this crate is built.
///
/// A refusal is late in two ways. What a peer said had arrived, and the member looked at it
/// after its attempt had ended. Or a closure of the program's refused while a peer was
/// lost, as the one that writes a window's outcome down does over a lineage that another
/// epoch has followed. A word that is still on its way when the attempt ends is never
/// found: the attempt shuts its sessions as it ends, nothing is compared, and either
/// choice answers the first cause.
///
/// The cause the attempt ended over stays the one it is poisoned with under either choice.
#[clumsy_compute_macros::clumsy_config("clumsy.gang.late_refusal")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(super) enum LateRefusal {
    /// The refusal: another attempt would be refused too. The job ends with it, and no
    /// restart is spent.
    #[default]
    Refuses,
    /// The cause the attempt ended over. The gang fails as any other does, a restart is
    /// spent when one is left, and the next attempt is refused when it finds out in time.
    /// Over a lineage that another launcher has gone on with, no next attempt starts.
    Ended,
}

impl LateRefusal {
    /// What comes back of `ended`, the cause an attempt or a session ended over before, and
    /// `error`, what was found after it.
    pub(super) fn answer(self, ended: io::Error, error: io::Error) -> io::Error {
        match self {
            Self::Refuses if super::refusal(&error).is_some() => error,
            _ => ended,
        }
    }
}

#[cfg(test)]
mod late {
    use super::{
        LateRefusal,
        Shared,
    };
    use crate::gang::{
        Refusal,
        refusal,
    };
    use std::io;

    #[test]
    fn the_build_says_what_a_late_refusal_answers() {
        let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
        let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
            .find(|(key, _)| key.trim() == "clumsy.gang.late_refusal")
            .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
        let built = format!("{:?}", LateRefusal::default());
        // The test reads the environment it runs in, which is the one its crate was built in
        // when Cargo runs it. A choice of null is no choice.
        match asked.as_deref().filter(|asked| *asked != "null") {
            Some(asked) => assert_eq!(
                built, asked,
                "CLUMSY_CONFIG_SET must rebuild what a late refusal answers"
            ),
            // A file may choose as well. Without one the source says.
            None if std::env::var_os("CLUMSY_CONFIG").is_none() => assert_eq!(built, "Refuses"),
            None => {}
        }
    }

    #[test]
    fn an_attempt_that_ended_answers_a_late_refusal_as_the_build_says() {
        let own = Shared::alone();
        own.poison("a deadline passed");
        let answered = own.failed(io::Error::other(Refusal::new("another plan")));
        assert_eq!(
            refusal(&answered).is_some(),
            LateRefusal::default() == LateRefusal::Refuses
        );
        // Anything else that comes late is what the closed sessions look like.
        let other = own.failed(io::Error::other("unexpected end of file")).to_string();
        assert!(other.ends_with("a deadline passed"), "{other}");
        // What the attempt ended over is still its cause.
        let ended = own.check().unwrap_err().to_string();
        assert!(ended.ends_with("a deadline passed"), "{ended}");
    }

    #[test]
    fn each_choice_answers_a_late_refusal_its_own_way() {
        let ended = || io::Error::other("the attempt carries nothing any more");
        let refused = || io::Error::other(Refusal::new("another plan"));
        assert!(refusal(&LateRefusal::Refuses.answer(ended(), refused())).is_some());
        assert!(refusal(&LateRefusal::Ended.answer(ended(), refused())).is_none());
        // Anything else that comes late is what the closed sessions look like.
        let other = io::Error::other("unexpected end of file");
        assert_eq!(
            LateRefusal::Refuses.answer(ended(), other).to_string(),
            ended().to_string()
        );
    }
}

/// One member's part in one attempt of its gang.
///
/// A member [joins](join), prepares what it will run, [starts](Self::start) with the others,
/// moves bytes over its [routes](Self::route) and [finishes](Self::finish). An attempt that
/// is dropped before it finished ends for every member.
///
/// A member runs from its start to its finish unless it says otherwise, and a member that
/// runs is expected to reach a wait on a peer within the deadline of a pass. One that serves
/// requests is [idle](Self::idle) between them. It [begins](Self::begin) each pass a request
/// takes, and its peers wait to be [announced](Self::announced) one.
pub struct Attempt {
    shared: Rc<Shared>,
    table: Table,
    routes: Box<[Option<Route>]>,
    among: Among,
    meeting: TcpStream,
    until: Instant,
    /// One parting at a time: a goodbye is said once on each session.
    parting: LocalSemaphore,
    finished: Cell<bool>,
}

/// Join the gang `bootstrap` names: arrive at its meeting point, take the table and open one
/// session with every other member.
///
/// `published` adds to the job-wide settings what only the running program knows, the
/// identity of its build for one. A member whose job-wide settings are not those of every
/// other member is [refused](super::Refusal). The whole rendezvous, up to the word to go, has
/// the bootstrap's deadline.
///
/// A program that runs on a card hands in the `lender` of its memory. Two members of the gang
/// that both did and that share the slots of their route then try to [lend each other](Lender)
/// memory of their cards. Where they can, a transfer whose [source](super::Source) and
/// [landing](super::Landing) are on those cards passes through no host memory, and a
/// [route](super::Route::apart) says why where they cannot.
pub async fn join(bootstrap: &Bootstrap, published: &Entries, lender: Option<Rc<dyn Lender>>) -> io::Result<Attempt> {
    // The span is held, not entered: nothing below runs under it as a local parent.
    #[cfg(feature = "fastrace")]
    let _joining = super::tracing::joining("gang.join", bootstrap);
    let until = Instant::now() + bootstrap.rendezvous_deadline;
    match timeout_at(until, gather(bootstrap, published, until, lender)).await {
        Ok(joined) => joined,
        Err(_) => Err(late(bootstrap.slot, "the gang was not complete and in session")),
    }
}

fn late(slot: u32, what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!("slot {slot} reached its rendezvous deadline: {what}"),
    )
}

async fn gather(
    bootstrap: &Bootstrap,
    published: &Entries,
    until: Instant,
    lender: Option<Rc<dyn Lender>>,
) -> io::Result<Attempt> {
    let Bootstrap { gang, slot, .. } = bootstrap;
    let slot = *slot;
    // A member that arrived at a launcher reports to it from here on.
    let lifeline = Lifeline::of(bootstrap);
    let meeting = TcpStream::connect(&*bootstrap.rendezvous).await?;
    meeting.set_nodelay(true)?;
    // Peers reach this member the way it reaches the meeting point.
    let listener = TcpListener::bind((meeting.local_addr()?.ip(), 0)).await?;
    // A member of the hub listens for the other gangs from before it meets its own: they are
    // started once every member of the hub has said where.
    let cohort = match (gang.gang, bootstrap.gangs) {
        (0, 2..) => Some(TcpListener::bind((meeting.local_addr()?.ip(), 0)).await?),
        _ => None,
    };
    let listens = cohort.as_ref().map(TcpListener::local_addr).transpose()?;
    let job = bootstrap.job.and(published)?;
    let hello = Hello {
        gang: gang.clone(),
        slot,
        seat: Seat {
            session: listener.local_addr()?.to_string().into(),
            job: job.clone(),
            member: bootstrap.member.clone(),
            cohort: listens.map(|listens| listens.to_string().into()),
        },
    };
    send_frame(&meeting, ToMeeting::Hello(hello).frame()).await?;
    let table = match heard(&meeting, "the table").await? {
        FromMeeting::Table(table) => table,
        FromMeeting::Refused(reason) => {
            return Err(refuse(format!("the meeting point turned slot {slot} away: {reason}")));
        }
        FromMeeting::Go => return Err(malformed("the word to go came before the table")),
    };
    if table.seats().len() != gang.slots as usize {
        return Err(malformed("the table does not seat every slot"));
    }
    for (peer, seat) in table.seats().iter().enumerate() {
        if let Some(setting) = seat.job.differs(&job) {
            return Err(refuse(format!(
                "slot {peer} and slot {slot} differ in the job-wide setting `{setting}`"
            )));
        }
    }

    // The higher slot of a pair calls the lower.
    let calls = (0..slot).map(|peer| call(gang, slot, peer, &table.seats()[peer as usize].session));
    let (called, answered) = try_join(try_join_all(calls), answer_higher(&listener, gang, slot)).await?;
    let mut sessions: Vec<(u32, TcpStream)> = called.into_iter().chain(answered).collect();
    sessions.sort_by_key(|(peer, _)| *peer);

    let shared = Rc::new(Shared {
        gang: gang.clone(),
        slot,
        pass_deadline: bootstrap.pass_deadline,
        lender,
        poisoned: OnceCell::new(),
        sessions: RefCell::new(sessions.iter().map(|(_, session)| session.clone()).collect()),
        lifeline,
        holds: bootstrap.holds.clone(),
        announced: RefCell::default(),
        parting: Cell::new(false),
        waiting: RefCell::default(),
        waits: Cell::new(0),
    });
    let opened = sessions.into_iter().map(|(peer, session)| {
        Route::over(
            shared.clone(),
            peer,
            session,
            RouteChoice::default(),
            TransportChoice::default(),
            CardChoice::default(),
            shared.lender.clone(),
        )
        .map_ok(move |route| (peer, route))
    });
    let mut routes: Vec<Option<Route>> = (0..gang.slots).map(|_| None).collect();
    for (peer, route) in try_join_all(opened).await? {
        routes[peer as usize] = Some(route);
    }
    Ok(Attempt {
        shared,
        table,
        routes: routes.into(),
        among: Among {
            gangs: bootstrap.gangs,
            hub: bootstrap.hub.clone(),
            listener: Cell::new(cohort),
            deadline: bootstrap.rendezvous_deadline,
        },
        meeting,
        until,
        parting: LocalSemaphore::new(1),
        finished: Cell::new(false),
    })
}

/// What the meeting point says next. A meeting point that closes instead has given up on the
/// gang, at its own deadline or because a member left.
async fn heard(meeting: &TcpStream, awaited: &str) -> io::Result<FromMeeting> {
    let fields = receive_frame(meeting).await.map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("the meeting point closed before {awaited} came: {error}"),
        )
    })?;
    FromMeeting::read(&fields)
}

fn preamble(gang: &Identity, from: u32, to: u32) -> Vec<u8> {
    let mut out = Writer::default();
    out.text(PREAMBLE);
    gang.write(&mut out);
    out.u32(from);
    out.u32(to);
    out.frame()
}

/// The slots a caller or an answerer names, once it has shown this gang's identity. It is
/// compared on the raw stream, before the session can carry anything.
async fn introduced(session: &TcpStream, gang: &Identity) -> io::Result<(u32, u32)> {
    let fields = receive_frame(session).await?;
    let mut from = Reader(&fields);
    if &*from.text()? != PREAMBLE {
        return Err(malformed("the other end does not open a gang session"));
    }
    let theirs = Identity::read(&mut from)?;
    let slots = (from.u32()?, from.u32()?);
    from.end()?;
    match gang.differs(&theirs) {
        Some(field) => Err(io::Error::other(format!(
            "the other end's {field} is not that of {gang}"
        ))),
        None => Ok(slots),
    }
}

async fn call(gang: &Identity, slot: u32, peer: u32, address: &str) -> io::Result<(u32, TcpStream)> {
    let session = TcpStream::connect(address).await?;
    // A frame is two writes, and the second must not wait for the first to be acknowledged.
    session.set_nodelay(true)?;
    send_frame(&session, preamble(gang, slot, peer)).await?;
    if introduced(&session, gang).await? != (peer, slot) {
        return Err(io::Error::other(format!(
            "the listener of slot {peer} answered as another slot"
        )));
    }
    Ok((peer, session))
}

async fn answer(gang: &Identity, slot: u32, session: TcpStream) -> io::Result<(u32, TcpStream)> {
    session.set_nodelay(true)?;
    let (peer, called) = introduced(&session, gang).await?;
    if called != slot || peer <= slot || peer >= gang.slots {
        return Err(io::Error::other("the caller is no higher slot of this gang"));
    }
    send_frame(&session, preamble(gang, slot, peer)).await?;
    Ok((peer, session))
}

/// Take one session from every higher slot. A caller that is not one, a member of an earlier
/// incarnation for one, is left out and the others are still awaited.
async fn answer_higher(listener: &TcpListener, gang: &Identity, slot: u32) -> io::Result<Vec<(u32, TcpStream)>> {
    let expected = (gang.slots - 1 - slot) as usize;
    let mut sessions: Vec<(u32, TcpStream)> = Vec::with_capacity(expected);
    let mut callers = FuturesUnordered::new();
    // One accept stays in flight across the callers it is raced with: dropping it could lose
    // a connection that was already taken.
    let mut accepting = Box::pin(listener.accept());
    while sessions.len() < expected {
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
                callers.push(answer(gang, slot, caller?.0));
                accepting.set(listener.accept());
            }
            Either::Right(Some(Ok((peer, session)))) if sessions.iter().all(|(known, _)| *known != peer) => {
                sessions.push((peer, session));
            }
            Either::Right(_) => {}
        }
    }
    Ok(sessions)
}

impl Attempt {
    pub fn gang(&self) -> &Identity {
        &self.shared.gang
    }

    pub fn slot(&self) -> u32 {
        self.shared.slot
    }

    pub(super) fn shared(&self) -> &Rc<Shared> {
        &self.shared
    }

    pub(super) fn among(&self) -> &Among {
        &self.among
    }

    /// What every member published, by slot.
    pub fn table(&self) -> &Table {
        &self.table
    }

    /// The route to `peer`, which is another slot of the gang.
    pub fn route(&self, peer: u32) -> io::Result<&Route> {
        let route = self.routes.get(peer as usize).and_then(Option::as_ref);
        route.ok_or_else(|| io::Error::other(format!("slot {} has no route to slot {peer}", self.slot())))
    }

    /// Report this member bound and wait until every member is. What must hold before
    /// anything runs is settled before this is called: nothing follows it but the passes.
    pub async fn start(&self) -> io::Result<()> {
        self.shared.check()?;
        let told = async {
            send_frame(&self.meeting, ToMeeting::Bound.frame()).await?;
            match heard(&self.meeting, "the word to go").await? {
                // The attempt may have ended while this member waited for the word.
                FromMeeting::Go => self.shared.check().map(|()| self.shared.stage(Stage::Running)),
                FromMeeting::Refused(reason) => Err(refuse(format!("the meeting point refused the start: {reason}"))),
                FromMeeting::Table(_) => Err(malformed("the table came twice")),
            }
        };
        let told = match timeout_at(self.until, told).await {
            Ok(told) => told,
            Err(_) => Err(late(self.slot(), "not every member was bound")),
        };
        told.map_err(|error| self.shared.failed(error))
    }

    /// Wait for `wait`, which may take as long as it likes: a request to come from outside
    /// the gang, its client to take what it is sent, or work of this member's own that no
    /// pass bounds, such as reading or writing a checkpoint. This member is idle for as long
    /// as the wait takes, and nobody expects it to move anything meanwhile. Its launcher does
    /// not take a member that is idle for stuck, so one that stalls in the wait is found only
    /// by a peer that waits on it within a deadline. A member that ran before the wait runs
    /// again when the wait ends or is given up, and its launcher judges it as it judges any
    /// member that runs. The wait is no wait on a peer and counts as none. An attempt that
    /// ends meanwhile ends the wait with its cause.
    pub async fn idle<T>(&self, wait: impl Future<Output = T>) -> io::Result<T> {
        self.shared.idle(wait).await
    }

    /// Pass the point `name`: a place where this member hands one piece of its work on to
    /// the next, which whoever launches a job may [ask](super::Hold) its members to hold at.
    /// The runtime names its own points, and a program names the ones between its own pieces.
    ///
    /// A member that was not asked to hold here goes straight on. One that was tells its
    /// launcher that it holds at `name` and is [idle](Self::idle) until the launcher has it
    /// go on: what awaits the point goes no further, its launcher does not take the member
    /// for stuck, and a peer whose wait on it has a deadline still gives up at that
    /// deadline. An attempt that ends meanwhile ends the hold with its cause. A member that
    /// no launcher stands by holds nowhere.
    ///
    /// A member passes one point at a time and waits it out. The launcher releases a member
    /// once for each hold it hears of, so a hold that is dropped before its release, or two
    /// that are awaited at once, may take each other's release.
    ///
    /// A point does nothing else. What happens to a member that holds, a kill or a cable
    /// pulled, is done to it from outside.
    pub async fn point(&self, name: &str) -> io::Result<()> {
        self.shared.point(name).await
    }

    /// Wait for `wait`, for no longer than this process runs for `deadline`: the bound of
    /// work that the member's peers wait on. The time the process was stopped for is not
    /// counted, as no wait on a peer counts it, so a job that is stopped as a whole and
    /// continued does not run out of time by that. A stop of up to a second is counted, and
    /// so is every stop of a member that no launcher stands by, which does not know of one.
    /// `None` once the deadline has passed.
    pub async fn within<T>(&self, deadline: Duration, wait: impl Future<Output = T>) -> Option<T> {
        self.shared.within(deadline, wait).await
    }

    /// Announce the pass `pass` to every peer, with a `note` on it whose meaning is the
    /// program's: what a peer must know of a request to run its part, for one. It is no longer
    /// than [`NOTE_MAX`](super::NOTE_MAX). The member that accepts a request announces each
    /// pass the request takes. From here on it runs, and each of its waits on a peer has the
    /// deadline of a pass.
    pub async fn begin(&self, pass: u64, note: &[u8]) -> io::Result<()> {
        self.shared.check()?;
        self.shared.stage(Stage::Running);
        // A gang of one has nobody to tell, and its notes are held to the same length.
        if note.len() > NOTE_MAX {
            let long = format!("the note of pass {pass} is longer than {NOTE_MAX} bytes");
            return Err(self.shared.failed(io::Error::other(long)));
        }
        // The announcement is a span that ends here and not with the pass, so the span the
        // members put their parts of the pass under is written while the pass still runs.
        #[cfg(feature = "fastrace")]
        let announcing = super::tracing::Announcing::begin(pass, note.len());
        #[cfg(feature = "fastrace")]
        let above = announcing.above();
        #[cfg(not(feature = "fastrace"))]
        let above = Above::NONE;
        let routes = self.routes.iter().flatten();
        let told = try_join_all(routes.map(|route| route.announce(pass, &above, note)));
        let told = told.await.map(drop);
        #[cfg(feature = "fastrace")]
        announcing.ended(&told);
        told
    }

    /// Wait for the next pass a peer announces, as long as that takes: until then this member
    /// is idle. From the announcement on it runs, and each of its waits on a peer has the
    /// deadline of a pass. It runs as well when the wait is given up before a pass is
    /// announced. Nothing when a peer has said goodbye instead: the gang parts, and what is
    /// left to this member is to [finish](Self::finish).
    pub async fn announced(&self) -> io::Result<Option<Announced>> {
        self.shared.check()?;
        let idle = self.shared.waiting();
        let next = |shared: &Shared| {
            if let Err(ended) = shared.check() {
                return Some(Err(ended));
            }
            // What was announced before the goodbye is still run.
            let announced = shared.announced.borrow_mut().pop_front();
            announced.map(Some).or(shared.parting.get().then_some(None)).map(Ok)
        };
        let Some((announced, above)) = self.shared.until(next).await? else {
            // The gang parts: no pass follows.
            idle.stays();
            return Ok(None);
        };
        // What this member does of the pass in a span of that pass goes under the span it
        // was announced under.
        #[cfg(feature = "fastrace")]
        super::tracing::taken(announced.pass, &above);
        #[cfg(not(feature = "fastrace"))]
        let _ = above;
        Ok(Some(announced))
    }

    /// End the attempt for every member, with `cause`.
    pub fn poison(&self, cause: &str) {
        self.shared.poison(cause);
    }

    /// The attempt has not ended.
    pub fn check(&self) -> io::Result<()> {
        self.shared.check()
    }

    /// Part from every peer: say goodbye on each session and wait for the peer's. A session
    /// that ends without one is a failure, so a member that leaves early is told apart from
    /// one that is done. An attempt parts once: a call that finds a parting under way waits
    /// for it and ends as it did.
    pub async fn finish(&self) -> io::Result<()> {
        let _turn = self.parting.acquire().await;
        if !self.finished.get() {
            try_join_all(self.routes.iter().flatten().map(Route::farewell)).await?;
            self.finished.set(true);
            self.shared.stage(Stage::Finished);
        }
        Ok(())
    }
}

impl Drop for Attempt {
    fn drop(&mut self) {
        if !self.finished.get() {
            self.shared
                .poison("the member left its attempt before the attempt finished");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deadline counts the time its process ran: what the process was away for meanwhile
    /// is waited out again, and a wait that ends in that time has ended in time.
    #[test]
    fn a_deadline_does_not_count_the_time_its_process_did_not_run() {
        const DEADLINE: Duration = Duration::from_millis(60);
        const AWAY: Duration = Duration::from_millis(100);
        crate::run(async {
            // A process that was never away waits for as long as the deadline says, and is
            // asked as its wait begins and as its deadline passes.
            let asked = Cell::new(0);
            let never_away = || {
                asked.set(asked.get() + 1);
                Duration::ZERO
            };
            let never = pin!(std::future::pending::<()>());
            assert!(within(never_away, DEADLINE, never).await.is_none());
            assert_eq!(asked.get(), 2);

            // One that was away while it waited waits that time out again.
            asked.set(0);
            let away = || {
                asked.set(asked.get() + 1);
                if asked.get() == 1 { Duration::ZERO } else { AWAY }
            };
            let began = Instant::now();
            let never = pin!(std::future::pending::<()>());
            assert!(within(away, DEADLINE, never).await.is_none());
            assert!(began.elapsed() >= DEADLINE + AWAY, "{:?}", began.elapsed());

            // What comes in the time that is waited out again has come in time.
            asked.set(0);
            let late = pin!(sleep(DEADLINE + AWAY / 2));
            assert!(within(away, DEADLINE, late).await.is_some());
        });
    }

    /// A caller that learned of this listener from a table of the incarnation before gets no
    /// session, and the caller of this incarnation still gets its own.
    #[test]
    fn a_caller_of_an_earlier_incarnation_gets_no_session() {
        let gang = Identity {
            job: "tests".into(),
            epoch: 1,
            gang: 0,
            incarnation: 2,
            slots: 2,
            credential: "word".into(),
        };
        let ghost = Identity {
            incarnation: 1,
            ..gang.clone()
        };
        let met = crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let address = listener.local_addr()?.to_string();
            let calls = async {
                let unanswered = call(&ghost, 1, 0, &address).await;
                assert!(unanswered.is_err(), "the ghost was answered");
                call(&gang, 1, 0, &address).await
            };
            let (answered, (called, _)) = try_join(answer_higher(&listener, &gang, 0), calls).await?;
            let answered: Vec<u32> = answered.into_iter().map(|(peer, _)| peer).collect();
            io::Result::Ok((answered, called))
        });
        assert_eq!(met.unwrap(), ([1].to_vec(), 0));
    }
}
