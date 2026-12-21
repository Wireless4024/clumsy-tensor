//! The lifeline between a launcher and each member it started: how the launcher learns that a
//! member is alive and moving, and how a member learns that its launcher is gone.
//!
//! A member opens one connection to its launcher before it meets the others, says who it is
//! and then beats at a steady pace from a thread of its own, so a member whose owner thread
//! is busy or stuck still beats. A beat carries the member's [`Stage`] and a count of the
//! waits on a peer it has begun or ended well. The launcher sends nothing. A member that finds
//! the connection closed before it has finished knows that nobody stands by it any more: it
//! leaves at once, without waiting on its owner thread.

use super::{
    Bootstrap,
    Identity,
};
use std::{
    io::{
        self,
        ErrorKind,
        Read as _,
        Write as _,
    },
    net::{
        Ipv4Addr,
        TcpListener,
        TcpStream,
    },
    sync::{
        Arc,
        atomic::{
            AtomicU8,
            AtomicU64,
            Ordering::Relaxed,
        },
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// What a member says first, before its incarnation, slot and credential.
const OPENING: &[u8; 16] = b"clumsy lifeline1";
/// The opening, the incarnation, the slot and the length of the credential.
const INTRODUCTION: usize = OPENING.len() + 8 + 4 + 4;
/// A stage and a count.
const BEAT_BYTES: usize = 1 + 8;
/// How often a member beats.
const BEAT: Duration = Duration::from_millis(100);
/// How long a launcher may go without a look before what it knows of its members is stale.
const AWAY: Duration = Duration::from_secs(1);

/// Where a member is in its attempt.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Stage {
    /// It has not been told to go.
    Preparing = 0,
    /// It runs a pass. A member that neither begins nor ends a wait on a peer for long here
    /// is stuck.
    Running = 1,
    /// It has parted from the gang. What it does next is its own.
    Finished = 2,
    /// It is at something that may take as long as it likes, and nobody expects it to move
    /// anything meanwhile: a request to come from outside its gang, a word of its cohort,
    /// which the publisher and the relays of the hub gang wait for from each other too, or
    /// whatever else its program [waits out](super::Attempt::idle).
    Idle = 3,
}

/// What a member's beats say. Its owner thread writes it and its beating thread reads it.
#[derive(Default)]
struct Pulse {
    stage: AtomicU8,
    moved: AtomicU64,
}

/// A member's end of its lifeline.
pub(super) struct Lifeline(Arc<Pulse>);

impl Lifeline {
    /// Open the lifeline `bootstrap` names and start to beat. A member that was started
    /// without one has nobody standing by.
    pub fn open(bootstrap: &Bootstrap) -> io::Result<Option<Self>> {
        let Some(address) = &bootstrap.lifeline else {
            return Ok(None);
        };
        let mut launcher = TcpStream::connect(&**address)?;
        launcher.set_nodelay(true)?;
        // The launcher sends nothing, so a read is the wait for the next beat: it ends early
        // only when the launcher is gone.
        launcher.set_read_timeout(Some(BEAT))?;
        let gang = &bootstrap.gang;
        let length = u32::try_from(gang.credential.len()).map_err(io::Error::other)?;
        let mut introduction = Vec::with_capacity(INTRODUCTION + gang.credential.len());
        introduction.extend(OPENING);
        introduction.extend(gang.incarnation.to_le_bytes());
        introduction.extend(bootstrap.slot.to_le_bytes());
        introduction.extend(length.to_le_bytes());
        introduction.extend(gang.credential.as_bytes());
        launcher.write_all(&introduction)?;

        let pulse = Arc::new(Pulse::default());
        let (beating, slot) = (pulse.clone(), bootstrap.slot);
        let beats = thread::Builder::new().name("clumsy-lifeline".into());
        beats.spawn(move || beat(launcher, &beating, slot))?;
        Ok(Some(Self(pulse)))
    }

    pub fn stage(&self, stage: Stage) {
        self.0.stage.store(stage as u8, Relaxed);
    }

    /// Say that this member is idle. Whether it ran until now.
    pub fn idles(&self) -> bool {
        self.0.stage.swap(Stage::Idle as u8, Relaxed) == Stage::Running as u8
    }

    /// Count a wait on a peer that begins or ends well: a sign that this member is not stuck.
    pub fn moved(&self) {
        self.0.moved.fetch_add(1, Relaxed);
    }
}

fn beat(mut launcher: TcpStream, pulse: &Pulse, slot: u32) {
    loop {
        let stage = pulse.stage.load(Relaxed);
        let mut beat = [stage; BEAT_BYTES];
        beat[1..].copy_from_slice(&pulse.moved.load(Relaxed).to_le_bytes());
        let sent = launcher.write_all(&beat);
        if stage == Stage::Finished as u8 {
            return;
        }
        let gone = sent.is_err()
            || match launcher.read(&mut [0]) {
                // A closed lifeline. A launcher has nothing to say either.
                Ok(_) => true,
                Err(error) => !matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ),
            };
        if gone {
            orphaned(slot);
        }
    }
}

/// Leave at once: nobody stands by this member any more. This does not return through the
/// owner thread, which may be the reason the launcher gave the member up.
fn orphaned(slot: u32) -> ! {
    let line = format!("clumsy gang: slot {slot} lost its launcher and leaves\n");
    let _ = io::stderr().write_all(line.as_bytes());
    #[cfg(unix)]
    // SAFETY: `_exit` ends the process without running anything of it, and takes any status.
    unsafe {
        libc::_exit(1)
    }
    #[cfg(not(unix))]
    std::process::abort()
}

/// One member as its launcher last heard it.
struct Heard {
    lifeline: TcpStream,
    /// The part of a beat that has arrived.
    partial: Vec<u8>,
    stage: u8,
    moved: u64,
    heard_at: Instant,
    moved_at: Instant,
}

/// The launcher's end of the lifelines of one attempt.
pub(super) struct Lifelines {
    listener: TcpListener,
    gang: Identity,
    /// Connections that have not said who they are.
    strangers: Vec<(TcpStream, Vec<u8>)>,
    /// By slot.
    members: Box<[Option<Heard>]>,
    looked_at: Instant,
}

impl Lifelines {
    /// Listen for the members of `gang` on this host.
    pub fn open(gang: Identity) -> io::Result<Self> {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        listener.set_nonblocking(true)?;
        let members = (0..gang.slots).map(|_| None).collect();
        Ok(Self {
            listener,
            gang,
            strangers: Vec::new(),
            members,
            looked_at: Instant::now(),
        })
    }

    /// Where a member opens its lifeline.
    pub fn address(&self) -> io::Result<Box<str>> {
        Ok(self.listener.local_addr()?.to_string().into())
    }

    /// Take what has arrived since the last look. It does not wait.
    pub fn look(&mut self) -> io::Result<()> {
        loop {
            match self.listener.accept() {
                Ok((stranger, _)) => {
                    stranger.set_nonblocking(true)?;
                    self.strangers.push((stranger, Vec::new()));
                }
                Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        let now = Instant::now();
        // A launcher that did not look for a while was stopped or starved itself, and so
        // were its members if they were stopped with it. The time it was away is not held
        // against them, and what they had been silent or still for before it is.
        let away = now.duration_since(core::mem::replace(&mut self.looked_at, now));
        if away > AWAY {
            for heard in self.members.iter_mut().flatten() {
                heard.heard_at = (heard.heard_at + away).min(now);
                heard.moved_at = (heard.moved_at + away).min(now);
            }
        }
        for (mut stranger, mut said) in core::mem::take(&mut self.strangers) {
            let open = arrived(&mut stranger, &mut said);
            match self.introduced(&said) {
                // Not all of it has come.
                None if open => self.strangers.push((stranger, said)),
                // A stranger, a member of another incarnation or a slot that has a lifeline:
                // closing it tells whoever opened it that nobody here stands by it.
                None | Some(None) => {}
                Some(Some((slot, beats))) => {
                    self.members[slot] = Some(Heard {
                        lifeline: stranger,
                        partial: said[beats..].to_vec(),
                        stage: Stage::Preparing as u8,
                        moved: 0,
                        heard_at: now,
                        moved_at: now,
                    });
                }
            }
        }
        for heard in self.members.iter_mut().flatten() {
            arrived(&mut heard.lifeline, &mut heard.partial);
            let (beats, _) = heard.partial.as_chunks::<BEAT_BYTES>();
            for [stage, moved @ ..] in beats {
                let moved = u64::from_le_bytes(*moved);
                if moved != heard.moved || *stage != heard.stage {
                    heard.moved_at = now;
                }
                (heard.stage, heard.moved, heard.heard_at) = (*stage, moved, now);
            }
            let whole = beats.len() * BEAT_BYTES;
            heard.partial.drain(..whole);
        }
        Ok(())
    }

    /// Who `said` introduces, once all of an introduction has come: the slot and where its
    /// beats begin, or nobody this attempt stands by.
    fn introduced(&self, said: &[u8]) -> Option<Option<(usize, usize)>> {
        let fixed = said.get(..INTRODUCTION)?;
        let (opening, rest) = fixed.split_at(OPENING.len());
        let incarnation = u64::from_le_bytes(rest[..8].try_into().expect("an incarnation"));
        let slot = u32::from_le_bytes(rest[8..12].try_into().expect("a slot")) as usize;
        let length = u32::from_le_bytes(rest[12..].try_into().expect("a length")) as usize;
        let credential = self.gang.credential.as_bytes();
        if opening != OPENING || incarnation != self.gang.incarnation || length != credential.len() {
            return Some(None);
        }
        let beats = INTRODUCTION + length;
        let theirs = said.get(INTRODUCTION..beats)?;
        let free = self.members.get(slot).is_some_and(Option::is_none);
        Some((theirs == credential && free).then_some((slot, beats)))
    }

    /// A member of this attempt has left: how it left is the launcher's to judge, and its
    /// lifeline says nothing more.
    pub fn left(&mut self, slot: u32) {
        self.members[slot as usize] = None;
    }

    /// The first member that does not show it is alive and moving, and in what way: one that
    /// has been silent for `silence`, or one that runs and has neither begun nor ended a wait
    /// on a peer for `still`. The one member of a gang of one has no peer in its gang: it is
    /// judged by its waits from the first one it begins, on a member of another gang. A
    /// member that has not opened its lifeline is not judged here.
    pub fn stuck(&self, silence: Duration, still: Duration) -> Option<String> {
        // A member is judged as of the last look, which is where time the launcher was away
        // is taken off: a launcher stopped since then would count that against its members.
        let now = self.looked_at;
        (0..).zip(&*self.members).find_map(|(slot, heard): (u32, _)| {
            let heard = heard.as_ref().filter(|heard| heard.stage != Stage::Finished as u8)?;
            if now.duration_since(heard.heard_at) > silence {
                return Some(format!("slot {slot} has been silent for {silence:?}"));
            }
            let judged = heard.stage == Stage::Running as u8 && (self.members.len() > 1 || heard.moved > 0);
            (judged && now.duration_since(heard.moved_at) > still)
                .then(|| format!("slot {slot} runs and has moved nothing for {still:?}"))
        })
    }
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
