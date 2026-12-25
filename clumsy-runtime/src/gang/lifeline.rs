//! The lifeline between a launcher and each member of a gang: how a member arrives and is
//! seated, how the launcher learns that the member is alive and moving and how it left, and
//! how a member learns that its launcher is gone.
//!
//! A program that was started with an [`Invitation`] opens one connection to its launcher
//! before it meets the others. It says the words of the invitation, the host it runs on and
//! the process it is there, and the launcher answers with the member's [`Bootstrap`]: a seat
//! is dealt when its member arrives. From then on the member beats at a steady pace from a
//! thread of its own, so a member whose owner thread is busy or stuck still beats. A beat
//! carries the member's [`Stage`], a count of the waits on a peer it has begun or ended well,
//! how many bytes its transfers have sent and received, and a number of its own, which the
//! launcher sends back from a thread of its own.
//!
//! A member that finds the connection closed, or that has heard no echo of a beat it sent in
//! the last two seconds it ran, knows that nobody stands by it any more: it leaves at once,
//! without waiting on its owner thread. That is also how a launcher ends a member, wherever
//! the member runs: it hangs up.
//!
//! How a member left is what its lifeline says. One that leaves badly [says so](leaving)
//! before it goes, and why. A lifeline that closes once its member has finished says the
//! member left well, and one that closes before that with no word says the member was lost.
//!
//! Neither end holds against the other the time it did not run itself: a job that is stopped
//! and continued as a whole goes on.

use super::{
    Bootstrap,
    Invitation,
    elsewhere,
    refuse,
    wire::{
        Reader,
        Writer,
        read_frame,
    },
};
#[cfg(unix)]
use std::os::{
    fd::{
        AsRawFd as _,
        RawFd,
    },
    unix::net::UnixStream as Wake,
};
use std::{
    collections::VecDeque,
    io::{
        self,
        ErrorKind,
        Read as _,
        Write as _,
    },
    net::{
        IpAddr,
        Shutdown,
        SocketAddr,
        TcpListener,
        TcpStream,
        ToSocketAddrs as _,
    },
    sync::{
        Arc,
        Condvar,
        Mutex,
        MutexGuard,
        OnceLock,
        PoisonError,
        atomic::{
            AtomicBool,
            AtomicU8,
            AtomicU64,
            Ordering::Relaxed,
        },
    },
    thread::{
        self,
        JoinHandle,
    },
    time::{
        Duration,
        Instant,
    },
};
use zerocopy::{
    FromBytes,
    Immutable,
    IntoBytes,
    byteorder::big_endian::U64,
};

/// What a program says first when it arrives.
const OPENING: &str = "clumsy arrival 1";
/// What a launcher answers an arrival it seats, before the bootstrap.
const SEATED: u8 = 1;
/// What a member says is a beat, its last word, or the point it holds at, each behind its tag.
const BEAT_TAG: u8 = 1;
const WORD_TAG: u8 = 2;
const HOLD_TAG: u8 = 3;
/// A beat as it crosses: big-endian fields with nothing between them. They are its tag, the
/// stage of the member, a count of what it moved, the bytes it sent and received, and the number
/// of the beat.
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Beat {
    tag: u8,
    stage: u8,
    moved: U64,
    sent: U64,
    received: U64,
    number: U64,
}
const BEAT_BYTES: usize = size_of::<Beat>();
/// No arrival and no last word is longer.
const SAID_MAX: usize = 1 << 16;
/// How much of why it leaves a member says.
const WHY_MAX: usize = 4096;
/// What a launcher sends in place of an echo before it hangs up on a member: the gang has
/// ended, and the member leaves without a word of its own.
const DISMISSED: u64 = u64::MAX;
/// What a launcher sends in place of an echo to a member that holds at a point: the member
/// goes on from there.
const RELEASED: u64 = u64::MAX - 1;
/// How often a member beats.
const BEAT: Duration = Duration::from_millis(100);
/// How many beats a member remembers the sending of while their echoes are out.
const UNECHOED: usize = 64;
/// How long either end may go without running before what it knows of the other is stale,
/// and before a member takes the time for one that no wait of its own counts.
const AWAY: Duration = Duration::from_secs(1);
/// How long a member may send no beat before its launcher takes it for stopped, and how long
/// a member may hear no echo before it takes its launcher for gone. A member beats ten times
/// a second from a thread of its own, whatever its owner thread does, and so does a launcher
/// echo.
pub(super) const SILENCE: Duration = Duration::from_secs(2);
/// How long a member that leaves because nobody stands by it waits for its line about that
/// to be written.
const SAY: Duration = Duration::from_millis(200);
/// How long a program waits for its launcher to take its arrival.
const ARRIVAL: Duration = Duration::from_secs(10);
/// How long the launcher's thread waits for something to arrive before it looks anyway.
const LOOK: Duration = Duration::from_millis(50);

/// Where a member is in its attempt.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Stage {
    /// It has not been told to go.
    Preparing = 0,
    /// It runs a pass. A member that neither begins nor ends a wait on a peer for long here
    /// is stuck.
    Running = 1,
    /// It has parted from the gang, and stays so whatever it does next, which is its own. Its
    /// silence does not fail its gang any more, and a lifeline that closes from here on says
    /// it left well. Only when every member has finished is one that has been silent for
    /// long, with its lifeline still open, hung up on.
    Finished = 2,
    /// It is at something that may take as long as it likes, and nobody expects it to move
    /// anything meanwhile: a request to come from outside its gang, a word of its cohort,
    /// which the publisher and the relays of the hub gang wait for from each other too, or
    /// whatever else its program [waits out](super::Attempt::idle).
    Idle = 3,
}

/// A member's end of the connection, for what it says.
struct Line {
    launcher: TcpStream,
    /// The number of the last beat.
    number: u64,
    /// When the beats were sent whose echoes are out, oldest first.
    sent: VecDeque<(u64, Instant)>,
}

/// What a member's beats say. Its owner thread writes it and its beating thread reads it.
struct Pulse {
    slot: u32,
    stage: AtomicU8,
    moved: AtomicU64,
    /// The bytes of the transfers this member has sent to its peers and received from them.
    bytes_out: AtomicU64,
    bytes_in: AtomicU64,
    /// The launcher has released this member since it last said that it holds at a point.
    released: AtomicBool,
    /// When the beating thread last ran, and how long this process had not run by then.
    awake: Mutex<Awake>,
    /// Both threads say things to the launcher, one piece at a time.
    line: Mutex<Line>,
}

/// What a member knows of the time it did not run. Its beating thread takes a turn ten times
/// a second whatever else the process does, so a longer gap between two of its turns is taken
/// for time that no thread of the process ran: it was stopped as a whole, or its host starved
/// it.
struct Awake {
    /// When the beating thread last ran.
    woke: Instant,
    /// The gaps longer than [`AWAY`] that the beating thread has come back from.
    away: Duration,
}

impl Awake {
    /// The beating thread runs at `now`. How long it had not run for, which counts as time
    /// the process was away when it is longer than [`AWAY`].
    fn wake(&mut self, now: Instant) -> Duration {
        let gap = now.duration_since(core::mem::replace(&mut self.woke, now));
        if gap > AWAY {
            self.away += gap;
        }
        gap
    }

    /// How long the process has not run by `now`. A gap that the beating thread has yet to
    /// come back from counts already, so whichever thread runs first after a stop knows of
    /// it.
    fn away(&self, now: Instant) -> Duration {
        let gap = now.duration_since(self.woke);
        if gap > AWAY { self.away + gap } else { self.away }
    }
}

impl Pulse {
    fn line(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn awake(&self) -> MutexGuard<'_, Awake> {
        self.awake.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Send one beat.
    fn beat(&self) -> io::Result<()> {
        let mut line = self.line();
        line.number += 1;
        let number = line.number;
        let beat = Beat {
            tag: BEAT_TAG,
            stage: self.stage.load(Relaxed),
            moved: U64::new(self.moved.load(Relaxed)),
            sent: U64::new(self.bytes_out.load(Relaxed)),
            received: U64::new(self.bytes_in.load(Relaxed)),
            number: U64::new(number),
        };
        if line.sent.len() == UNECHOED {
            line.sent.pop_front();
        }
        line.sent.push_back((number, Instant::now()));
        line.launcher.write_all(beat.as_bytes())
    }

    /// When beat `number` was sent, if its echo was still out. The beats before it are not
    /// waited for any more.
    fn sent(&self, number: u64) -> Option<Instant> {
        let mut line = self.line();
        while let Some((sent, at)) = line.sent.pop_front() {
            if sent == number {
                return Some(at);
            }
            if sent > number {
                line.sent.push_front((sent, at));
                break;
            }
        }
        None
    }
}

/// A member's end of its lifeline.
#[derive(Clone)]
pub(super) struct Lifeline(Arc<Pulse>);

/// How this process stands with its launcher, once it has [arrived](arrive).
struct Standing {
    invitation: Invitation,
    bootstrap: Bootstrap,
    lifeline: Lifeline,
    /// The trace the launcher has this member's work under, as it was answered: empty when the
    /// launcher's build collects no spans. A build that traces nothing keeps it unread.
    #[cfg_attr(not(feature = "fastrace"), expect(dead_code))]
    trace: Box<str>,
}

/// The member this process arrived as, and the trace the launcher has its work under, in the
/// text the launcher answered. `None` for a process that did not arrive at a launcher, and
/// for one whose launcher answered no trace.
#[cfg(feature = "fastrace")]
pub(super) fn traced() -> Option<(&'static Bootstrap, &'static str)> {
    let standing = STANDING.get()?;
    (!standing.trace.is_empty()).then_some((&standing.bootstrap, &*standing.trace))
}

/// The member this process arrived as, whatever its launcher answered of a trace.
#[cfg(feature = "fastrace")]
pub(super) fn standing() -> Option<&'static Bootstrap> {
    STANDING.get().map(|standing| &standing.bootstrap)
}

/// A process is one member: it arrives once.
static STANDING: OnceLock<Standing> = OnceLock::new();
/// One arrival at a time.
static ARRIVING: Mutex<()> = Mutex::new(());

impl Lifeline {
    /// The lifeline this process holds as the member `bootstrap` seats, if it arrived as
    /// that member. A member that did not arrive at a launcher has nobody standing by.
    pub fn of(bootstrap: &Bootstrap) -> Option<Self> {
        let standing = STANDING.get()?;
        let seated = &standing.bootstrap;
        (seated.gang == bootstrap.gang && seated.slot == bootstrap.slot).then(|| standing.lifeline.clone())
    }

    /// Say where this member is, unless it has finished: that is where it stays. That it has
    /// finished is said at once, because how its lifeline closes is read by it, and a member
    /// may be gone before its next beat.
    pub fn stage(&self, stage: Stage) {
        let _ = self.put(stage);
        if stage == Stage::Finished {
            // A launcher that is gone is the beating thread's to find.
            let _ = self.0.beat();
        }
    }

    /// Say that this member is idle, unless it has finished. Whether it ran until now.
    pub fn idles(&self) -> bool {
        self.put(Stage::Idle) == Some(Stage::Running as u8)
    }

    /// Put a member that has not finished at `stage`. The stage it was at, if it moved.
    fn put(&self, stage: Stage) -> Option<u8> {
        let moves = |at: u8| (at != Stage::Finished as u8).then_some(stage as u8);
        self.0.stage.try_update(Relaxed, Relaxed, moves).ok()
    }

    /// Count a wait on a peer that begins or ends well: a sign that this member is not stuck.
    pub fn moved(&self) {
        self.0.moved.fetch_add(1, Relaxed);
    }

    /// How long this process has not run since it arrived, in stops of more than [`AWAY`]
    /// each.
    pub fn away(&self) -> Duration {
        self.0.awake().away(Instant::now())
    }

    /// Count `bytes` of a transfer that have left for a peer.
    pub fn sent(&self, bytes: usize) {
        self.0.bytes_out.fetch_add(bytes as u64, Relaxed);
    }

    /// Count `bytes` of a transfer that have landed from a peer.
    pub fn received(&self, bytes: usize) {
        self.0.bytes_in.fetch_add(bytes as u64, Relaxed);
    }

    /// Tell the launcher that this member holds at `point` until it is
    /// [released](Self::released).
    pub fn hold(&self, point: &str) -> io::Result<()> {
        let mut held = Writer::default();
        held.text(point);
        let mut said = vec![HOLD_TAG];
        said.extend(held.frame());
        // A launcher releases a member once for each time the member says it holds, so a
        // release that comes from here on is of this hold, as long as the member awaits one
        // point at a time.
        self.0.released.store(false, Relaxed);
        self.0.line().launcher.write_all(&said)
    }

    /// Whether the launcher has released this member since it last said that it
    /// [holds](Self::hold).
    pub fn released(&self) -> bool {
        self.0.released.load(Relaxed)
    }
}

/// Tell the launcher that stands by this process that the process leaves its gang badly:
/// [refused](super::Refusal), which another attempt would be as well, or failed, and `why`.
/// A program says so before it exits, because its launcher does not read the status of a
/// process that another host or another program started. A process no launcher stands by
/// tells nobody.
pub fn leaving(refused: bool, why: &str) {
    let Some(Standing {
        lifeline: Lifeline(pulse),
        ..
    }) = STANDING.get()
    else {
        return;
    };
    let mut end = why.len().min(WHY_MAX);
    while !why.is_char_boundary(end) {
        end -= 1;
    }
    let mut word = Writer::default();
    word.u8(u8::from(refused));
    word.text(&why[..end]);
    let mut said = vec![WORD_TAG];
    said.extend(word.frame());
    // A launcher that is gone hears nothing, and this process is leaving anyway.
    let _ = pulse.line().launcher.write_all(&said);
}

/// What a launcher wakes its thread over. A gang runs on unix hosts, and no other host makes
/// one.
#[cfg(not(unix))]
type Wake = TcpStream;

/// The two ends a launcher wakes its thread over.
fn waker() -> io::Result<(Wake, Wake)> {
    #[cfg(unix)]
    return Wake::pair();
    #[cfg(not(unix))]
    Err(elsewhere())
}

/// The name of this host, as it tells a member's host from another in what a launcher says.
#[cfg(not(unix))]
pub(super) fn host() -> Box<str> {
    "a host without a name".into()
}

/// The name of this host, as it tells a member's host from another in what a launcher says.
#[cfg(unix)]
pub(super) fn host() -> Box<str> {
    let mut name = [0u8; 256];
    // SAFETY: the buffer is writable for the length given, which leaves its last byte zero.
    let named = unsafe { libc::gethostname(name.as_mut_ptr().cast(), name.len() - 1) } == 0;
    let length = name.iter().position(|byte| *byte == 0).unwrap_or(0);
    match std::str::from_utf8(&name[..length]) {
        Ok(name) if named && !name.is_empty() => name.into(),
        _ => "a host without a name".into(),
    }
}

/// Arrive at the launcher `invitation` names, and start to beat. A process that has arrived
/// is told again what it was answered.
pub(super) fn arrive(invitation: &Invitation) -> io::Result<Bootstrap> {
    if cfg!(not(unix)) {
        return Err(elsewhere());
    }
    let _arriving = ARRIVING.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(standing) = STANDING.get() {
        if standing.invitation == *invitation {
            return Ok(standing.bootstrap.clone());
        }
        return Err(io::Error::other("this process has arrived at another gang already"));
    }
    let at = |error: io::Error| {
        let told = format!(
            "the launcher at {} did not take this program: {error}",
            invitation.launcher
        );
        io::Error::new(error.kind(), told)
    };
    let mut launcher = connect(&invitation.launcher).map_err(at)?;
    launcher.set_nodelay(true)?;
    launcher.set_read_timeout(Some(ARRIVAL))?;
    let mut arrival = Writer::default();
    arrival.text(OPENING);
    arrival.text(&invitation.credential);
    arrival.u64(invitation.incarnation);
    arrival.u8(u8::from(invitation.slot.is_some()));
    arrival.u32(invitation.slot.unwrap_or(0));
    arrival.text(&host());
    arrival.u32(std::process::id());
    launcher.write_all(&arrival.frame()).map_err(at)?;
    let answer = read_frame(&mut launcher).map_err(at)?;
    let mut answer = Reader(&answer);
    if answer.u8()? != SEATED {
        let reason = answer.text()?;
        return Err(refuse(format!("the launcher turned this program away: {reason}")));
    }
    let bootstrap = Bootstrap::read(&mut answer)?;
    let trace = answer.text()?;
    answer.end()?;

    let echoes = launcher.try_clone()?;
    let pulse = Arc::new(Pulse {
        slot: bootstrap.slot,
        stage: AtomicU8::new(Stage::Preparing as u8),
        moved: AtomicU64::new(0),
        bytes_out: AtomicU64::new(0),
        bytes_in: AtomicU64::new(0),
        released: AtomicBool::new(false),
        awake: Mutex::new(Awake {
            woke: Instant::now(),
            away: Duration::ZERO,
        }),
        line: Mutex::new(Line {
            launcher,
            number: 0,
            sent: VecDeque::with_capacity(UNECHOED),
        }),
    });
    let standing = Standing {
        invitation: invitation.clone(),
        bootstrap: bootstrap.clone(),
        lifeline: Lifeline(pulse.clone()),
        trace,
    };
    // Nothing else sets it, and one arrival runs at a time.
    let _ = STANDING.set(standing);
    let beats = thread::Builder::new().name("clumsy-lifeline".into());
    // The answer is the first thing the launcher was heard to say.
    let echoed = Instant::now();
    beats.spawn(move || {
        beat(echoes, &pulse, echoed);
    })?;
    Ok(bootstrap)
}

fn connect(address: &str) -> io::Result<TcpStream> {
    let mut last = io::Error::new(ErrorKind::InvalidInput, "its address names nothing");
    for address in address.to_socket_addrs()? {
        match TcpStream::connect_timeout(&address, ARRIVAL) {
            Ok(launcher) => return Ok(launcher),
            Err(error) => last = error,
        }
    }
    Err(last)
}

/// Beat until the launcher is gone. `echoed` is when the launcher was last known to stand by:
/// when the newest beat was sent that it has echoed.
fn beat(mut launcher: TcpStream, pulse: &Pulse, mut echoed: Instant) -> ! {
    let mut echoes: Vec<u8> = Vec::new();
    loop {
        let now = Instant::now();
        // A member that did not run for a while was stopped or starved, and so was its
        // launcher if it was stopped with it. The time it was away is not held against the
        // launcher, and what the launcher had been silent for before it is.
        let away = pulse.awake().wake(now);
        if away > AWAY {
            echoed = (echoed + away).min(now);
        }
        if now.duration_since(echoed) > SILENCE {
            orphaned(pulse.slot, &format!("has not heard its launcher for {SILENCE:?}"));
        }
        if pulse.beat().is_err() {
            orphaned(pulse.slot, "lost its launcher");
        }
        // The wait for the next beat is a read of what the launcher sends meanwhile.
        let next = now + BEAT;
        loop {
            let left = next.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            let _ = launcher.set_read_timeout(Some(left.max(Duration::from_millis(1))));
            let mut part = [0; 64];
            match launcher.read(&mut part) {
                Ok(0) => orphaned(pulse.slot, "lost its launcher"),
                Ok(read) => echoes.extend(&part[..read]),
                Err(error) => match error.kind() {
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted => {}
                    _ => orphaned(pulse.slot, "lost its launcher"),
                },
            }
            let (whole, _) = echoes.as_chunks::<8>();
            for echo in whole {
                let number = u64::from_be_bytes(*echo);
                if number == DISMISSED {
                    leave();
                }
                if number == RELEASED {
                    pulse.released.store(true, Relaxed);
                    continue;
                }
                if let Some(sent) = pulse.sent(number) {
                    echoed = echoed.max(sent);
                }
            }
            let taken = whole.len() * 8;
            echoes.drain(..taken);
        }
    }
}

/// Leave at once: nobody stands by this member any more. This does not return through the
/// owner thread, which may be the reason the launcher gave the member up.
fn orphaned(slot: u32, how: &str) -> ! {
    let line = format!("clumsy gang: slot {slot} {how} and leaves\n");
    // Standard error may be held by an owner thread that is stuck in a write to it, or be
    // full with nobody reading: the line is written by a thread of its own, and the member
    // leaves whether or not it got through.
    let said = thread::Builder::new().spawn(move || {
        let _ = io::stderr().write_all(line.as_bytes());
    });
    let until = Instant::now() + SAY;
    while said.as_ref().is_ok_and(|said| !said.is_finished()) && Instant::now() < until {
        thread::sleep(Duration::from_millis(1));
    }
    // The spans that have ended are written, for as long as that is waited for anywhere. One
    // that the owner thread is still in ends with the process and is not.
    #[cfg(feature = "fastrace")]
    super::tracing::flush_spans();
    leave()
}

/// End this process without running anything more of it.
fn leave() -> ! {
    // SAFETY: `_exit` ends the process without running anything of it, and takes any status.
    #[cfg(unix)]
    unsafe {
        libc::_exit(1)
    }
    #[cfg(not(unix))]
    std::process::abort()
}

/// One member as its launcher knows it.
pub(super) struct Known {
    /// The host the member said it runs on.
    pub host: Box<str>,
    /// The process the member said it is on that host.
    pub process: u32,
    /// Where its lifeline comes from.
    pub address: SocketAddr,
    stage: u8,
    moved: u64,
    /// The bytes of its transfers the member has sent to its peers and received from them,
    /// as its last beat said.
    pub sent: u64,
    pub received: u64,
    heard_at: Instant,
    moved_at: Instant,
    /// What the member said of its leaving: whether it was refused, and why.
    pub word: Option<(bool, Box<str>)>,
    /// The member's end of the lifeline has closed.
    pub gone: bool,
    /// The launcher hung up on the member before its end closed and before it said a word:
    /// how it left says nothing about the gang.
    pub dismissed: bool,
    /// The point the member said it holds at, until the launcher releases it.
    pub held: Option<Box<str>>,
}

/// Something the launcher's thread saw of the member in a slot, and when.
pub(super) struct Seen {
    pub at: Instant,
    pub slot: u32,
    pub what: Saw,
}

/// What the launcher's thread tells of a member as it happens.
pub(super) enum Saw {
    /// The member arrived and was seated.
    Seated,
    /// The member said it holds at this point.
    Holds(Box<str>),
    /// The member said it has parted from its gang.
    Finished,
    /// The member's end of the lifeline closed.
    Gone,
}

impl Known {
    /// The member has parted from its gang.
    pub fn finished(&self) -> bool {
        self.stage == Stage::Finished as u8
    }

    /// The member finished and its lifeline closed after that, with no word.
    pub fn left_well(&self) -> bool {
        self.gone && !self.dismissed && self.word.is_none() && self.finished()
    }

    /// The member said it leaves badly, or its lifeline closed on its own before the member
    /// had finished.
    pub fn left_badly(&self) -> bool {
        self.word.is_some() || (self.gone && !self.dismissed && !self.finished())
    }

    /// The member is still there, as far as its lifeline says.
    pub fn here(&self) -> bool {
        !self.gone
    }

    /// How the member left, as far as its lifeline says, in the words that follow "it" or
    /// its slot.
    pub fn left(&self) -> String {
        // What a member said may run over several lines, and this is part of one.
        let said = |why: &str| why.replace(['\n', '\r'], " ");
        let how = match &self.word {
            Some((true, why)) => Some(format!("was refused: {}", said(why))),
            Some((false, why)) => Some(format!("failed: {}", said(why))),
            None => self.finished().then(|| "finished".to_owned()),
        };
        // What a member said or did before it stayed is kept.
        match (how, self.here()) {
            (Some(how), false) => how,
            (Some(how), true) => format!("{how}, and was not seen gone"),
            (None, true) => "was not seen gone".to_owned(),
            (None, false) if self.dismissed => "was hung up on".to_owned(),
            (None, false) => "left without a word".to_owned(),
        }
    }
}

/// What the launcher's thread knows of the members of one gang incarnation.
pub(super) struct Watch {
    /// By slot: the member seated there, once one has arrived.
    pub members: Box<[Option<Known>]>,
    /// When the thread last looked: its members are judged as of then.
    looked_at: Instant,
    /// The first program that said the words of this incarnation and could not be seated,
    /// and why.
    pub turned_away: Option<Box<str>>,
    /// What ended the thread, when something did.
    pub error: Option<io::Error>,
    /// What the thread saw of the members and the launcher has not taken, oldest first.
    pub seen: Vec<Seen>,
    /// The slots whose members the launcher has go on from the point they hold at.
    release: Vec<u32>,
    /// The launcher has ended the gang: its members are told and hung up on.
    dismiss: bool,
    /// The launcher is done with the lifelines.
    close: bool,
    /// How many looks the launcher has asked for, and the last of them that was taken.
    asked: u64,
    taken: u64,
}

impl Watch {
    /// The first member that does not show it is alive and moving, and in what way: one that
    /// has been silent for `silence`, or one that runs and has neither begun nor ended a wait
    /// on a peer for `still`. The one member of a gang of one has no peer in its gang: it is
    /// judged by its waits from the first one it begins, on a member of another gang. A slot
    /// nobody has arrived for is not judged here, and neither is a member that has finished:
    /// between its last beat and the close of its lifeline its host takes the process apart,
    /// for as long as that has memory to give back.
    pub fn stuck(&self, silence: Duration, still: Duration) -> Option<String> {
        // A member is judged as of the last look, which is where time the launcher was away
        // is taken off: a launcher stopped since then would count that against its members.
        let now = self.looked_at;
        (0..).zip(&*self.members).find_map(|(slot, known): (u32, _)| {
            let known = known.as_ref().filter(|known| known.here() && !known.finished())?;
            let Known { process, host, .. } = known;
            if now.duration_since(known.heard_at) > silence {
                return Some(format!(
                    "slot {slot} has been silent for {silence:?}, process {process} on {host}"
                ));
            }
            let judged = known.stage == Stage::Running as u8 && (self.members.len() > 1 || known.moved > 0);
            (judged && now.duration_since(known.moved_at) > still)
                .then(|| format!("slot {slot} runs and has moved nothing for {still:?}, process {process} on {host}"))
        })
    }

    /// Whether every member has finished and said nothing of leaving badly, and each of them
    /// whose lifeline is still open has been silent for `quiet`. Such a member runs no more:
    /// its host is still taking it apart, or the host or the way to it is gone.
    pub fn quiet(&self, quiet: Duration) -> bool {
        let now = self.looked_at;
        let gone_quiet = |known: &Option<Known>| {
            let known = known.as_ref().filter(|known| known.finished() && known.word.is_none());
            known.is_some_and(|known| !known.here() || now.duration_since(known.heard_at) > quiet)
        };
        self.members.iter().all(gone_quiet)
    }
}

/// The launcher's end of the lifelines of one gang incarnation. A thread of its own takes
/// the arrivals, seats them, hears the beats and echoes them, so a launcher that is busy
/// with another gang still stands by this one.
pub(super) struct Lifelines {
    address: Box<str>,
    watch: Arc<(Mutex<Watch>, Condvar)>,
    /// A byte here has the thread look at once.
    wake: Wake,
    thread: Option<JoinHandle<()>>,
}

impl Lifelines {
    /// Listen at `address` of this host for the members `seats` has a bootstrap for, by
    /// slot. Every member is answered `trace` beside its bootstrap: the trace its work goes
    /// under, or nothing.
    pub fn open(seats: Box<[Bootstrap]>, trace: Box<str>, address: IpAddr) -> io::Result<Self> {
        let listener = TcpListener::bind((address, 0))?;
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?.to_string().into();
        let (wake, woken) = waker()?;
        wake.set_nonblocking(true)?;
        woken.set_nonblocking(true)?;
        let watch = Watch {
            members: seats.iter().map(|_| None).collect(),
            looked_at: Instant::now(),
            turned_away: None,
            error: None,
            seen: Vec::new(),
            release: Vec::new(),
            dismiss: false,
            close: false,
            asked: 0,
            taken: 0,
        };
        let watch = Arc::new((Mutex::new(watch), Condvar::new()));
        let keeper = Keeper {
            listener: Some(listener),
            woken,
            lines: seats.iter().map(|_| None).collect(),
            seats,
            trace,
            strangers: Vec::new(),
            dismissed: false,
            watch: watch.clone(),
        };
        let thread = thread::Builder::new().name("clumsy-lifelines".into());
        let thread = Some(thread.spawn(move || keeper.keep())?);
        Ok(Self {
            address,
            watch,
            wake,
            thread,
        })
    }

    /// Where a program arrives, as `host:port`.
    pub fn address(&self) -> &str {
        &self.address
    }

    /// What is known of the members.
    pub fn watch(&self) -> MutexGuard<'_, Watch> {
        self.watch.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wake(&self) {
        // A wake that is already waiting is enough.
        let _ = (&self.wake).write(&[0]);
    }

    /// Whether the thread has ended, which it does over an [error](Watch::error) of its own
    /// before the launcher is done with it. It has let go of every member then: they leave,
    /// and nothing more is seen of them.
    pub fn ended(&self) -> bool {
        self.thread.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Wait until everything that has reached this host by now is taken in: an arrival, a
    /// beat, a last word, a lifeline that closed.
    pub fn settle(&self) {
        let mut watch = self.watch();
        watch.asked += 1;
        let asked = watch.asked;
        self.wake();
        // A thread that has ended takes no more looks.
        while watch.taken < asked && !self.ended() {
            let (waited, _) = self
                .watch
                .1
                .wait_timeout(watch, LOOK)
                .unwrap_or_else(PoisonError::into_inner);
            watch = waited;
        }
    }

    /// Have the member in `slot` go on from the point it holds at. A member that holds
    /// nowhere is told nothing.
    pub fn release(&self, slot: u32) {
        self.watch().release.push(slot);
        self.wake();
    }

    /// End the gang for its members: no program arrives any more, and each member that is
    /// there is told that the gang has ended and hung up on. A member that runs leaves at
    /// once, and its end of the lifeline closes when it has.
    pub fn dismiss(&self) {
        self.watch().dismiss = true;
        self.settle();
    }
}

impl Drop for Lifelines {
    fn drop(&mut self) {
        self.watch().close = true;
        self.wake();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// What a program said when it arrived.
struct Arrival {
    credential: Box<str>,
    incarnation: u64,
    claim: Option<u32>,
    host: Box<str>,
    process: u32,
}

impl Arrival {
    /// The arrival at the start of `said` and where what follows it begins, once all of it
    /// has come. An error is something no arrival begins with.
    fn read(said: &[u8]) -> io::Result<Option<(Self, usize)>> {
        let Some(header) = said.first_chunk::<4>() else {
            return Ok(None);
        };
        let length = u32::from_be_bytes(*header) as usize;
        if length > SAID_MAX {
            return Err(io::Error::new(ErrorKind::InvalidData, "an arrival is too long"));
        }
        let Some(fields) = said.get(4..4 + length) else {
            return Ok(None);
        };
        let mut from = Reader(fields);
        if &*from.text()? != OPENING {
            return Err(io::Error::new(ErrorKind::InvalidData, "no arrival"));
        }
        let credential = from.text()?;
        let incarnation = from.u64()?;
        let claim = (from.u8()? != 0, from.u32()?);
        let arrival = Self {
            credential,
            incarnation,
            claim: claim.0.then_some(claim.1),
            host: from.text()?,
            process: from.u32()?,
        };
        from.end()?;
        Ok(Some((arrival, 4 + length)))
    }
}

/// The thread that keeps the lifelines of one gang incarnation.
struct Keeper {
    /// Until the gang has ended.
    listener: Option<TcpListener>,
    woken: Wake,
    /// By slot: what a launcher answers the member it seats there.
    seats: Box<[Bootstrap]>,
    /// What every member is answered beside its bootstrap: the trace its work goes under.
    trace: Box<str>,
    /// Connections that have not said all of their arrival: where each comes from and what
    /// it has said.
    strangers: Vec<(TcpStream, SocketAddr, Vec<u8>)>,
    /// By slot: the lifeline of the member seated there until its end closes, and the part of
    /// a beat or a word that has come.
    lines: Box<[Option<(TcpStream, Vec<u8>)>]>,
    dismissed: bool,
    watch: Arc<(Mutex<Watch>, Condvar)>,
}

impl Keeper {
    fn keep(mut self) {
        let watch = self.watch.clone();
        let (watch, looked) = &*watch;
        loop {
            self.wait();
            let mut watch = watch.lock().unwrap_or_else(PoisonError::into_inner);
            if watch.close {
                return;
            }
            let asked = watch.asked;
            let failed = self.look(&mut watch).err();
            let ended = failed.is_some();
            watch.error = failed;
            watch.taken = asked;
            looked.notify_all();
            if ended {
                return;
            }
        }
    }

    /// Wait until something has arrived, for a short while at most.
    #[cfg(not(unix))]
    fn wait(&self) {
        thread::sleep(LOOK);
    }

    /// Wait until something has arrived, for a short while at most.
    #[cfg(unix)]
    fn wait(&self) {
        let listener = self.listener.iter().map(TcpListener::as_raw_fd);
        let strangers = self.strangers.iter().map(|(stranger, ..)| stranger.as_raw_fd());
        let lines = self.lines.iter().flatten().map(|(line, _)| line.as_raw_fd());
        let waited = [self.woken.as_raw_fd()].into_iter().chain(listener);
        let mut waited: Vec<libc::pollfd> = waited
            .chain(strangers)
            .chain(lines)
            .map(|fd: RawFd| libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        // SAFETY: the descriptors are open for the call and the array is as long as is said.
        // What came is read from every one of them afterwards, so the answer is not needed.
        unsafe {
            libc::poll(
                waited.as_mut_ptr(),
                waited.len() as libc::nfds_t,
                LOOK.as_millis() as i32,
            )
        };
    }

    /// Take what has arrived since the last look. It does not wait.
    fn look(&mut self, watch: &mut Watch) -> io::Result<()> {
        let mut woken = [0; 64];
        while matches!((&self.woken).read(&mut woken), Ok(1..)) {}
        if let Some(listener) = &self.listener {
            loop {
                match listener.accept() {
                    Ok((stranger, from)) => {
                        stranger.set_nonblocking(true)?;
                        stranger.set_nodelay(true)?;
                        self.strangers.push((stranger, from, Vec::new()));
                    }
                    Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                    // A connection that ended or failed before it was taken is none: its error
                    // is of the way to that one program, and not of the listener.
                    Err(error) if passing(&error) => {}
                    Err(error) => return Err(error),
                }
            }
        }
        let now = Instant::now();
        // A launcher that did not look for a while was stopped or starved itself, and so
        // were its members if they were stopped with it. The time it was away is not held
        // against them, and what they had been silent or still for before it is.
        let away = now.duration_since(core::mem::replace(&mut watch.looked_at, now));
        if away > AWAY {
            for known in watch.members.iter_mut().flatten() {
                known.heard_at = (known.heard_at + away).min(now);
                known.moved_at = (known.moved_at + away).min(now);
            }
        }
        for (mut stranger, from, mut said) in core::mem::take(&mut self.strangers) {
            let open = arrived(&mut stranger, &mut said);
            match Arrival::read(&said) {
                // Not all of it has come.
                Ok(None) if open => self.strangers.push((stranger, from, said)),
                // Whoever closes before it has arrived, or says something else, is nobody.
                Ok(None) | Err(_) => {}
                Ok(Some((arrival, rest))) => self.seat(watch, stranger, from, arrival, &said[rest..], now),
            }
        }
        for (slot, line) in self.lines.iter_mut().enumerate() {
            let Some((lifeline, said)) = line else {
                continue;
            };
            let known = watch.members[slot].as_mut().expect("a lifeline has its member");
            let open = arrived(lifeline, said);
            let was = (known.finished(), known.held.clone());
            let whole = heard(known, lifeline, said, now);
            let mut saw = |what| {
                let slot = slot as u32;
                watch.seen.push(Seen { at: now, slot, what });
            };
            if let Some(point) = known.held.clone().filter(|_| known.held != was.1) {
                saw(Saw::Holds(point));
            }
            if known.finished() && !was.0 {
                saw(Saw::Finished);
            }
            if !whole || !open {
                known.gone = true;
                *line = None;
                saw(Saw::Gone);
            }
        }
        let Watch { release, members, .. } = &mut *watch;
        release.retain(|slot| {
            let slot = *slot as usize;
            let (Some(known), Some((lifeline, _))) = (&mut members[slot], &self.lines[slot]) else {
                return false;
            };
            if known.held.is_none() {
                return false;
            }
            // A member whose line takes no more is asked again at the next look.
            let told = (&*lifeline).write(&RELEASED.to_be_bytes());
            if told.is_ok_and(|told| told == RELEASED.to_be_bytes().len()) {
                known.held = None;
            }
            known.held.is_some()
        });
        if watch.dismiss && !self.dismissed {
            self.dismissed = true;
            self.listener = None;
            self.strangers.clear();
            for (slot, line) in self.lines.iter().enumerate() {
                let Some((lifeline, _)) = line else {
                    continue;
                };
                let known = watch.members[slot].as_mut().expect("a lifeline has its member");
                known.dismissed = known.word.is_none();
                // A member that does not read this is one that does not run: the hang-up
                // reaches it when it does.
                let _ = (&*lifeline).write(&DISMISSED.to_be_bytes());
                let _ = lifeline.shutdown(Shutdown::Write);
            }
        }
        Ok(())
    }

    /// Answer `arrival`, which `stranger` said from `from` before `rest`: with its seat when
    /// it says the words of this incarnation and a slot is there for it, and with why not
    /// otherwise.
    fn seat(
        &mut self,
        watch: &mut Watch,
        stranger: TcpStream,
        from: SocketAddr,
        arrival: Arrival,
        rest: &[u8],
        now: Instant,
    ) {
        let Arrival {
            credential,
            incarnation,
            claim,
            host,
            process,
        } = arrival;
        let turn_away = |reason: &str| {
            let mut refused = Writer::default();
            refused.u8(0);
            refused.text(reason);
            let _ = (&stranger).write_all(&refused.frame());
        };
        let gang = &self.seats[0].gang;
        // A stray, or a program that was started for an incarnation that is over: it is
        // told so, and the gang goes on without it.
        if credential != gang.credential {
            turn_away("it does not hold the credential of this job");
            return;
        }
        if incarnation != gang.incarnation {
            turn_away(&format!(
                "it was started for incarnation {incarnation}, and this is {gang}"
            ));
            return;
        }
        let slot = match claim {
            Some(claim) => match watch.members.get(claim as usize) {
                Some(None) => Ok(claim as usize),
                Some(Some(Known { process, host, .. })) => Err(format!(
                    "it claims slot {claim}, which process {process} on {host} holds"
                )),
                None => Err(format!("it claims slot {claim}, and the gang has {} slots", gang.slots)),
            },
            None => {
                let free = watch.members.iter().position(Option::is_none);
                free.ok_or_else(|| "every slot of the gang is taken".to_owned())
            }
        };
        let slot = match slot {
            Ok(slot) => slot,
            Err(reason) => {
                turn_away(&reason);
                watch.turned_away.get_or_insert_with(|| {
                    format!("process {process} on {host} arrived and was turned away: {reason}").into()
                });
                return;
            }
        };
        let mut seated = Writer::default();
        seated.u8(SEATED);
        self.seats[slot].write(&mut seated);
        seated.text(&self.trace);
        // A program that is gone before it is answered has not arrived.
        if (&stranger).write_all(&seated.frame()).is_err() {
            return;
        }
        watch.members[slot] = Some(Known {
            host,
            process,
            address: from,
            stage: Stage::Preparing as u8,
            moved: 0,
            sent: 0,
            received: 0,
            heard_at: now,
            moved_at: now,
            word: None,
            gone: false,
            dismissed: false,
            held: None,
        });
        watch.seen.push(Seen {
            at: now,
            slot: slot as u32,
            what: Saw::Seated,
        });
        self.lines[slot] = Some((stranger, rest.to_vec()));
    }
}

/// Whether `error` of an `accept` is of the connection that was waiting, which is gone, and
/// not of the listener, which goes on.
fn passing(error: &io::Error) -> bool {
    use ErrorKind::{
        ConnectionAborted,
        ConnectionReset,
        HostUnreachable,
        Interrupted,
        NetworkDown,
        NetworkUnreachable,
        TimedOut,
    };
    let kind = error.kind();
    let of_the_way = matches!(
        kind,
        ConnectionReset | HostUnreachable | NetworkDown | NetworkUnreachable | TimedOut
    );
    // The errors of a protocol or a host that Linux hands on from the connection as well.
    #[cfg(target_os = "linux")]
    let of_the_way = of_the_way
        || matches!(
            error.raw_os_error(),
            Some(libc::EPROTO | libc::ENOPROTOOPT | libc::EHOSTDOWN | libc::ENONET | libc::EOPNOTSUPP)
        );
    of_the_way || matches!(kind, Interrupted | ConnectionAborted)
}

/// Take the beats, the last word and the point the member holds at out of `said`, which the
/// member `known` sent over `lifeline`, and echo the newest beat. False when the member says
/// something that is none of them: nothing more is read from it.
fn heard(known: &mut Known, lifeline: &TcpStream, said: &mut Vec<u8>, now: Instant) -> bool {
    let mut taken = 0;
    let mut newest = None;
    let whole = loop {
        let rest = &said[taken..];
        match rest.first() {
            None => break true,
            Some(&BEAT_TAG) => {
                let Ok((beat, _)) = Beat::read_from_prefix(rest) else {
                    break true;
                };
                let (stage, moved) = (beat.stage, beat.moved.get());
                // A member that sent no beat for a while did not run, and counts none of that
                // time against a wait of its own: the wait ends that much later, and is not
                // held against the member before it does.
                let away = now.duration_since(known.heard_at);
                if away > AWAY {
                    known.moved_at = (known.moved_at + away).min(now);
                }
                if moved != known.moved || stage != known.stage {
                    known.moved_at = now;
                }
                (known.stage, known.moved, known.heard_at) = (stage, moved, now);
                (known.sent, known.received) = (beat.sent.get(), beat.received.get());
                newest = Some(beat.number);
                taken += BEAT_BYTES;
            }
            Some(&(WORD_TAG | HOLD_TAG)) => {
                let Some(header) = rest.get(1..5) else {
                    break true;
                };
                let length = u32::from_be_bytes(header.try_into().expect("a length")) as usize;
                if length > SAID_MAX {
                    break false;
                }
                let Some(fields) = rest.get(5..5 + length) else {
                    break true;
                };
                let mut said = Reader(fields);
                if rest[0] == HOLD_TAG {
                    let Ok(point) = said.text() else {
                        break false;
                    };
                    known.held = Some(point);
                } else {
                    let (Ok(refused), Ok(why)) = (said.u8(), said.text()) else {
                        break false;
                    };
                    // What a member says once the launcher has hung up on it says nothing
                    // about the gang, and its first word is the one that counts.
                    if !known.dismissed && known.word.is_none() {
                        known.word = Some((refused != 0, why));
                    }
                }
                taken += 5 + length;
            }
            Some(_) => break false,
        }
    };
    // A member that does not read is one that does not run: its echo is not owed.
    if let Some(number) = newest {
        let mut lifeline = lifeline;
        let _ = lifeline.write(number.as_bytes());
    }
    said.drain(..taken);
    whole
}

/// Add to `said` what `from` has sent and not yet given. False once it has closed.
fn arrived(from: &mut TcpStream, said: &mut Vec<u8>) -> bool {
    let mut part = [0; 256];
    loop {
        match from.read(&mut part) {
            Ok(0) => return false,
            Ok(read) => said.extend(&part[..read]),
            Err(error) if error.kind() == ErrorKind::Interrupted => {}
            Err(error) => return error.kind() == ErrorKind::WouldBlock,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A member at `stage` that was last heard `silent` ago.
    fn known(now: Instant, stage: Stage, silent: Duration) -> Known {
        Known {
            host: "a host".into(),
            process: 1,
            address: "127.0.0.1:1".parse().unwrap(),
            stage: stage as u8,
            moved: 0,
            sent: 0,
            received: 0,
            heard_at: now - silent,
            moved_at: now - silent,
            word: None,
            gone: false,
            dismissed: false,
            held: None,
        }
    }

    /// A member counts a gap between two turns of its beating thread as time it was away
    /// once the gap is longer than a moment, and knows of one that thread has yet to come
    /// back from.
    #[test]
    fn a_member_knows_how_long_it_did_not_run() {
        let began = Instant::now();
        let mut awake = Awake {
            woke: began,
            away: Duration::ZERO,
        };
        let short = began + AWAY / 2;
        assert_eq!(awake.away(short), Duration::ZERO);
        assert_eq!(awake.wake(short), AWAY / 2);
        assert_eq!(awake.away(short), Duration::ZERO);
        // The owner thread runs first after a stop, and then the beating thread does.
        let long = short + AWAY * 3;
        assert_eq!(awake.away(long), AWAY * 3);
        assert_eq!(awake.wake(long), AWAY * 3);
        assert_eq!(awake.away(long), AWAY * 3);
        assert_eq!(awake.away(long + AWAY / 2), AWAY * 3);
    }

    #[test]
    fn the_bytes_of_a_beat_are_its_fields_in_order() {
        let beat = Beat {
            tag: BEAT_TAG,
            stage: 7,
            moved: U64::new(0x0102_0304_0506_0708),
            sent: U64::new(0x1112_1314_1516_1718),
            received: U64::new(0x2122_2324_2526_2728),
            number: U64::new(0x3132_3334_3536_3738),
        };
        let mut bytes = vec![BEAT_TAG, 7];
        bytes.extend(0x0102_0304_0506_0708_u64.to_be_bytes());
        bytes.extend(0x1112_1314_1516_1718_u64.to_be_bytes());
        bytes.extend(0x2122_2324_2526_2728_u64.to_be_bytes());
        bytes.extend(0x3132_3334_3536_3738_u64.to_be_bytes());
        assert_eq!(beat.as_bytes(), bytes);
        assert_eq!((BEAT_BYTES, align_of::<Beat>()), (34, 1));
        assert!(Beat::read_from_prefix(&bytes[..BEAT_BYTES - 1]).is_err());
    }

    /// A beat that comes after a silence is of a member that did not run meanwhile: the
    /// silence is not counted to the time the member has moved nothing for.
    #[test]
    fn a_member_that_was_away_is_not_stuck_for_that_time() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let lifeline = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let now = Instant::now();
        let beat = |known: &mut Known| {
            let mut said = vec![BEAT_TAG; BEAT_BYTES];
            said[1] = known.stage;
            said[2..10].copy_from_slice(&known.moved.to_be_bytes());
            assert!(heard(known, &lifeline, &mut said, now));
        };
        let still = Duration::from_secs(10);
        let mut member = known(now, Stage::Running, AWAY / 2);
        member.moved_at = now - still;
        beat(&mut member);
        assert_eq!(now.duration_since(member.moved_at), still);
        let mut member = known(now, Stage::Running, AWAY * 3 / 2);
        member.moved_at = now - still;
        beat(&mut member);
        assert_eq!(now.duration_since(member.moved_at), still - AWAY * 3 / 2);
    }

    fn watch(now: Instant, members: impl IntoIterator<Item = Known>) -> Watch {
        Watch {
            members: members.into_iter().map(Some).collect(),
            looked_at: now,
            turned_away: None,
            error: None,
            seen: Vec::new(),
            release: Vec::new(),
            dismiss: false,
            close: false,
            asked: 0,
            taken: 0,
        }
    }

    #[test]
    fn a_member_that_has_finished_is_waited_for_until_it_is_silent_for_long() {
        let (short, long) = (Duration::from_secs(3), Duration::from_secs(31));
        let (silence, quiet) = (Duration::from_secs(2), Duration::from_secs(30));
        // The instants below are in the past of a clock that has run for a while.
        let now = Instant::now() + Duration::from_secs(60);
        let finished = |silent| known(now, Stage::Finished, silent);
        let gone = || Known {
            gone: true,
            ..finished(long)
        };

        // Silence fails a gang over a member that runs, and not over one that has finished.
        let running = watch(now, [known(now, Stage::Running, short), gone()]);
        assert!(
            running
                .stuck(silence, long)
                .is_some_and(|cause| cause.contains("slot 0 has been silent"))
        );
        assert!(!running.quiet(quiet));
        let parting = watch(now, [finished(short), gone()]);
        assert_eq!(parting.stuck(silence, long), None);
        // It is waited for while it beats or has not been silent for long.
        assert!(!parting.quiet(quiet));
        assert!(!watch(now, [finished(long), finished(Duration::ZERO)]).quiet(quiet));
        // Every member finished, and each one that is there has been silent for long.
        let quiet_now = watch(now, [finished(long), gone()]);
        assert_eq!(quiet_now.stuck(silence, long), None);
        assert!(quiet_now.quiet(quiet));
        // A member that said it left badly is no part of a gang that finished.
        let said = Known {
            word: Some((false, "why".into())),
            ..gone()
        };
        assert!(!watch(now, [finished(long), said]).quiet(quiet));
        // Nor is a slot nobody arrived for.
        let mut absent = watch(now, [finished(long), gone()]);
        absent.members[1] = None;
        assert!(!absent.quiet(quiet));
    }
}
