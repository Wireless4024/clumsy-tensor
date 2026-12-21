//! A launcher's side of a gang: it starts every member as a process of this host, hosts their
//! meeting point and stands by until they have left.

use super::{
    Bootstrap,
    EXIT_REFUSED,
    Entries,
    Identity,
    meeting::Meeting,
};
use std::{
    hash::{
        BuildHasher,
        Hasher,
        RandomState,
    },
    io,
    net::{
        Ipv4Addr,
        TcpListener,
    },
    process::{
        Child,
        Command,
        ExitStatus,
        Stdio,
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// How often the launcher looks at its members.
const TICK: Duration = Duration::from_millis(2);
/// How long the members that are left may end on their own once the gang has failed, before
/// they are killed. The member that knows why is not always the first to leave: its peers see
/// their sessions close and may be gone before it, and the meeting point sees it go before it
/// has put down what it holds and left. The wait ends as soon as every member has left.
const SETTLE: Duration = Duration::from_secs(2);
/// How long a killed member has to be gone.
const REAP: Duration = Duration::from_secs(5);

/// One gang to start on this host.
#[derive(Clone, Debug)]
pub struct Job {
    /// The name its members know the job by.
    pub name: Box<str>,
    /// How long the members have to meet, prepare and start.
    pub rendezvous_deadline: Duration,
    /// How long a member waits on a peer inside a pass.
    pub pass_deadline: Duration,
    /// Settings every member is handed alike.
    pub settings: Entries,
    /// Settings of each member, by slot. There is one member for each.
    pub members: Box<[Entries]>,
}

/// How a gang ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum End {
    /// The gang started and every member left well.
    Finished,
    /// A member was [refused](super::Refusal) and left with [`EXIT_REFUSED`]. Starting the
    /// gang again would end the same. The slot is the lowest that left so.
    Refused { slot: u32 },
    /// The gang did not start, or a member left badly. The reason names every member that
    /// left badly on its own: which of them was the first is not something a launcher sees.
    Failed(Box<str>),
}

/// Start `program` once per member of `job`, each with its [`Bootstrap`] in its environment,
/// and stand by until the gang has ended.
///
/// The members inherit standard output and error, and read nothing from standard input. A
/// member that leaves badly, or before the gang has started, ends the gang, and so does a gang
/// that does not start within its rendezvous deadline. The members that are left then get a
/// short while to end on their own and are killed after it. None is left when this returns
/// a gang's end.
///
/// The gang runs once: one that failed is not started again. `program` keeps the bootstrap of
/// the last member in its environment.
///
/// An error is the launcher's own. It could not listen, start every member, kill one or see
/// a killed member gone, and says nothing about how the gang would have ended.
pub fn launch(job: &Job, program: &mut Command) -> io::Result<End> {
    let slots = u32::try_from(job.members.len()).ok().filter(|slots| *slots > 0);
    let slots =
        slots.ok_or_else(|| io::Error::other("a gang has at least one member and a count that fits its slots"))?;
    // The members are processes of this host, so the meeting point listens to it alone.
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    let rendezvous: Box<str> = listener.local_addr()?.to_string().into();
    let gang = Identity {
        job: job.name.clone(),
        epoch: 1,
        gang: 0,
        incarnation: 1,
        slots,
        credential: credential(),
    };
    let mut meeting = Some(Meeting::open(listener, gang.clone(), job.rendezvous_deadline)?);

    let mut members = Members(Vec::with_capacity(job.members.len()));
    for (slot, settings) in (0..).zip(&job.members) {
        let bootstrap = Bootstrap {
            gang: gang.clone(),
            slot,
            rendezvous: rendezvous.clone(),
            rendezvous_deadline: job.rendezvous_deadline,
            pass_deadline: job.pass_deadline,
            lifeline: None,
            job: job.settings.clone(),
            member: settings.clone(),
        };
        // A gang started in part is no gang: the members that did start go with the error.
        bootstrap.hand_to(program);
        let child = program.stdin(Stdio::null()).spawn();
        let child =
            child.map_err(|error| io::Error::new(error.kind(), format!("slot {slot} did not start: {error}")))?;
        members.0.push(Member {
            slot,
            child,
            left: None,
            killed: false,
        });
    }

    let mut started = false;
    // What ended the gang besides a member that left badly, if anything did.
    let failed: Option<Option<String>> = loop {
        match &mut meeting {
            Some(gathering) => match gathering.step(TICK) {
                // The meeting point has nothing more to say once every member was told to go.
                Ok(true) => {
                    started = true;
                    meeting = None;
                }
                Ok(false) => {}
                Err(error) => break Some(Some(format!("the gang did not start: {error}"))),
            },
            None => thread::sleep(TICK),
        }
        members.look()?;
        if members.left_badly().next().is_some() {
            break Some(None);
        }
        // No member can have run its part before the word to go.
        if let Some(early) = members.0.iter().find(|member| member.left.is_some() && !started) {
            break Some(Some(format!("slot {} left before the gang started", early.slot)));
        }
        if members.0.iter().all(|member| member.left.is_some()) {
            break None;
        }
    };
    drop(meeting);
    let Some(failed) = failed else {
        return Ok(End::Finished);
    };

    let settled = Instant::now() + SETTLE;
    while members.0.iter().any(|member| member.left.is_none()) && Instant::now() < settled {
        thread::sleep(TICK);
        members.look()?;
    }
    members.clear()?;
    if let Some(slot) = members.refused() {
        return Ok(End::Refused { slot });
    }
    let badly = members
        .left_badly()
        .map(|(slot, status)| format!("slot {slot} left with {status}"));
    let badly = badly.collect::<Vec<_>>().join(", ");
    let reason = match failed {
        Some(failed) if badly.is_empty() => failed,
        Some(failed) => format!("{failed}; {badly}"),
        None => badly,
    };
    Ok(End::Failed(reason.into()))
}

/// A credential for one job. It differs from job to job, which keeps a stray process out, and
/// is not made to withstand anyone who means to get in.
fn credential() -> Box<str> {
    let word = || RandomState::new().build_hasher().finish();
    format!("{:016x}{:016x}", word(), word()).into()
}

struct Member {
    slot: u32,
    child: Child,
    /// How the member left, once it has.
    left: Option<ExitStatus>,
    /// The launcher ended it, so how it left says nothing about the gang.
    killed: bool,
}

/// The members the launcher has started. Whichever way the launcher leaves, none that a kill
/// can end outlives it.
struct Members(Vec<Member>);

impl Members {
    /// Note the members that have left since the last look.
    fn look(&mut self) -> io::Result<()> {
        for member in self.0.iter_mut().filter(|member| member.left.is_none()) {
            member.left = member.child.try_wait()?;
        }
        Ok(())
    }

    /// The slots that left badly on their own.
    fn left_badly(&self) -> impl Iterator<Item = (u32, ExitStatus)> + '_ {
        let badly = |member: &Member| {
            let status = member.left.filter(|status| !status.success() && !member.killed)?;
            Some((member.slot, status))
        };
        self.0.iter().filter_map(badly)
    }

    /// The lowest slot that left refused.
    fn refused(&self) -> Option<u32> {
        let refused = |member: &&Member| {
            let code = member.left.and_then(|status| status.code());
            !member.killed && code == Some(i32::from(EXIT_REFUSED))
        };
        self.0.iter().find(refused).map(|member| member.slot)
    }

    /// Kill every member that has not left and see each of them gone. A member that cannot
    /// be killed does not keep the others alive, and is the error once they are gone.
    fn clear(&mut self) -> io::Result<()> {
        // The kills that failed.
        let mut kills = Vec::new();
        for member in self.0.iter_mut().filter(|member| member.left.is_none()) {
            match member.child.kill() {
                Ok(()) => member.killed = true,
                Err(error) => kills.push((member.slot, error)),
            }
        }
        let unkilled = |slot: Option<u32>| {
            let (slot, error) = kills
                .iter()
                .find(|(failed, _)| slot.is_none_or(|slot| slot == *failed))?;
            Some(io::Error::new(
                error.kind(),
                format!("slot {slot} could not be killed: {error}"),
            ))
        };
        let gone = Instant::now() + REAP;
        loop {
            self.look()?;
            // A member that left just before the kill reached it, with a status or by a signal
            // of its own, left on its own. One that a kill ended is taken for ended by this
            // launcher: whose kill it was does not show.
            #[cfg(unix)]
            for member in self.0.iter_mut().filter(|member| member.killed) {
                use std::os::unix::process::ExitStatusExt as _;
                member.killed = member.left.is_none_or(|status| status.signal() == Some(libc::SIGKILL));
            }
            let Some(member) = self.0.iter().find(|member| member.left.is_none()) else {
                // A kill that failed leaves the launcher unsure of what it started, even
                // when the member has left since.
                return unkilled(None).map_or(Ok(()), Err);
            };
            if Instant::now() >= gone {
                let slot = member.slot;
                // Nothing more is tried: another wait would not end what this one did not.
                self.0.clear();
                return Err(unkilled(Some(slot)).unwrap_or_else(|| {
                    let lingers = format!("slot {slot} was killed and is not gone after {REAP:?}");
                    io::Error::new(io::ErrorKind::TimedOut, lingers)
                }));
            }
            thread::sleep(TICK);
        }
    }
}

impl Drop for Members {
    fn drop(&mut self) {
        // The launcher is leaving over an error of its own if anyone is still here.
        let _ = self.clear();
    }
}
