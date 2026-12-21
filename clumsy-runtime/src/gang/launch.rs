//! A launcher's side of a gang: it starts every member as a process of this host, hosts their
//! meeting point and stands by until they have left. A gang that fails is ended as a whole,
//! and started again as a new incarnation as often as its job allows.

use super::{
    Bootstrap,
    Counterpart,
    EXIT_REFUSED,
    Entries,
    Identity,
    Ledger,
    lifeline::Lifelines,
    meeting::{
        Meeting,
        Seat,
        Table,
    },
    refuse,
};
use std::{
    fs,
    hash::{
        BuildHasher,
        Hasher,
        RandomState,
    },
    io::{
        self,
        Write as _,
    },
    net::{
        Ipv4Addr,
        TcpListener,
    },
    path::Path,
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
/// How long a member may send no beat before it is taken for stopped. A member beats ten
/// times a second from a thread of its own, whatever its owner thread does.
const SILENCE: Duration = Duration::from_secs(2);

/// One job to start on this host: a gang, or several gangs with the same members that run
/// side by side.
#[derive(Clone, Debug)]
pub struct Job {
    /// The name its members know the job by.
    pub name: Box<str>,
    /// How long the members of a gang have to meet, prepare and start, and how long the gangs
    /// of a job then have to join each other.
    pub rendezvous_deadline: Duration,
    /// How long a member waits on a peer inside a pass.
    pub pass_deadline: Duration,
    /// Settings every member is handed alike.
    pub settings: Entries,
    /// Settings of each member, by slot. Every gang has one member for each.
    pub members: Box<[Entries]>,
    /// How many gangs the job has. Gang 0 is the hub the others join.
    pub gangs: u32,
    /// How many times a gang that failed is started again, over all the gangs of the job.
    pub restarts: u32,
    /// The directory of the lineage the job keeps what it resumes from in, made when it is
    /// not there. Every epoch of the job is recorded in its [ledger](Ledger) before a member
    /// of the epoch starts and takes its number from there, so a job launched again on the
    /// directory goes on after the epochs it finds. Without one a job numbers its epochs from
    /// 1 and keeps nothing.
    pub lineage: Option<Box<Path>>,
    /// The epoch and the window of the lineage that the first epoch of this launch resumes
    /// from, in place of what its ledger [says](Ledger::latest) an epoch after the last
    /// resumes from. A later epoch of the launch resumes from what the ledger says.
    pub base: Option<(u64, u64)>,
}

/// How a job ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum End {
    /// Every gang started and every member left well.
    Finished,
    /// A member was [refused](super::Refusal) and left with [`EXIT_REFUSED`]. Starting its
    /// gang again would end the same. The slot is the lowest of its gang that left so.
    Refused { gang: u32, slot: u32 },
    /// A gang did not start, a member left badly, or one stopped showing that it is alive
    /// and moving, and the job had no restart left, or the gang was due to start again when
    /// the hub gang had finished, which costs none. The reason names every member of that
    /// gang that left badly on its own: which of them was the first is not something a
    /// launcher sees.
    Failed(Box<str>),
}

/// Start `program` once per member of each gang of `job`, each with its [`Bootstrap`] in its
/// environment, and stand by until the job has ended.
///
/// The members inherit standard output and error, and read nothing from standard input. A
/// gang fails as a whole. A member ends it that leaves badly or before the gang has started,
/// that sends no beat for two seconds, or that runs a pass and neither begins nor ends a wait
/// on a peer for the pass deadline and two seconds more; so does a gang that does not start
/// within its rendezvous deadline. A member of a gang of one has no peer until it waits on a
/// member of another gang, and a member that is idle between passes is expected to move
/// nothing: neither is judged by its waits. The members that are left then get a short while to end on their own and
/// are killed after it. None is left when this returns a job's end.
///
/// The hub gang is started first, and the other gangs once every member of the hub has said
/// where it listens for them. Each member of another gang is handed the address of the hub's
/// member in its slot.
///
/// A gang that failed is started again while the job has [restarts](Job::restarts) left, as a new
/// incarnation: every member is a new process, and what is left of the old incarnation can neither
/// join nor reach it. A gang other than the hub starts again alone, two seconds after its members
/// are gone, and calls the hub that stands, whose program may
/// [take it back](super::Publisher::admit). A gang that is due to start again when the hub gang
/// has finished is not started and costs no restart: there is no cohort to come back to, and the
/// job [fails](End::Failed) over the first such gang once every other gang has ended. When the
/// hub fails, every gang of the job ends and starts again under the next job epoch, a gang that
/// was starting again alone among them. A gang that fell while the hub was failing, or within the
/// two seconds before the hub was seen to, goes with the hub and costs no restart of its own.
/// Each restart is one line on standard error. A job with a gang that was
/// [refused](End::Refused) ends there. `program` keeps the bootstrap of the last member in its
/// environment.
///
/// A job with a [lineage](Job::lineage) has each of its epochs recorded in the [ledger](Ledger)
/// of the lineage before a member of the epoch starts. The record names the complete window
/// the epoch resumes from, which is also one line on standard error. A [base](Job::base) with
/// no mark in the lineage is [refused](super::Refusal) before anything starts.
///
/// An error is the launcher's own. It could not listen, start every member, kill one, see a
/// killed member gone, or read or write the ledger of its lineage, and says nothing about how
/// the job would have ended. It ends the job: a launcher that does not know what it left
/// behind starts nothing more. An error that is a [refusal](super::refusal) is of what the job
/// was given, before any member started: a lineage whose path is not UTF-8, or a base that the
/// lineage holds no mark of or that came without a lineage.
pub fn launch(job: &Job, program: &mut Command) -> io::Result<End> {
    let slots = u32::try_from(job.members.len()).ok().filter(|slots| *slots > 0);
    let slots =
        slots.ok_or_else(|| io::Error::other("a gang has at least one member and a count that fits its slots"))?;
    if job.gangs == 0 {
        return Err(io::Error::other("a job has at least one gang"));
    }
    let mut ledger = None;
    let mut placed = job.clone();
    match &job.lineage {
        Some(path) => {
            // The members are handed the path as text, and need not start where the launcher did.
            let at = |error: io::Error| {
                let told = format!("the lineage at {}: {error}", path.display());
                io::Error::new(error.kind(), told)
            };
            let path = std::path::absolute(path).map_err(at)?;
            if path.to_str().is_none() {
                return Err(refuse(format!(
                    "the path of the lineage {} is not UTF-8",
                    path.display()
                )));
            }
            fs::create_dir_all(&path).map_err(at)?;
            ledger = Some(Ledger::open(&path)?);
            placed.lineage = Some(path.into());
        }
        None if job.base.is_some() => {
            return Err(refuse(
                "a job resumes from a window of its lineage, and this job has none",
            ));
        }
        None => {}
    }
    let job = &placed;
    let mut base = job.base;
    let mut first = Identity {
        job: job.name.clone(),
        epoch: 0,
        gang: 0,
        incarnation: 0,
        slots,
        // One per job: what keeps a member of an earlier incarnation out is the incarnation.
        credential: credential(),
    };
    let mut restarts = job.restarts;
    loop {
        first.epoch = match &mut ledger {
            Some(ledger) => begin(job, ledger, base.take())?,
            None => first.epoch + 1,
        };
        if let Some(ended) = epoch(job, &mut first, &mut restarts, program)? {
            return Ok(ended);
        }
    }
}

/// Record the next epoch of `job` in the ledger of its lineage, and say on standard error what
/// the epoch resumes from. The answer is the number of the epoch.
fn begin(job: &Job, ledger: &mut Ledger, base: Option<(u64, u64)>) -> io::Result<u64> {
    let started = ledger.mint(base)?;
    let from = match &started.base {
        Some(base) => format!("resumes from window {} of epoch {}", base.window, base.epoch),
        None => "starts from nothing".into(),
    };
    let root = ledger.root().display();
    // One write: the members share this standard error.
    let line = format!(
        "clumsy gang: epoch {} of job {} {from} in the lineage at {root}\n",
        started.epoch, job.name
    );
    let _ = io::stderr().write_all(line.as_bytes());
    Ok(started.epoch)
}

/// Run one epoch of `job` to its end. Nothing when its hub failed and the job has started
/// to spend a restart on the next epoch. `last` names the epoch and the incarnation that was
/// handed out last: no two gangs of a job are of one incarnation.
fn epoch(job: &Job, last: &mut Identity, restarts: &mut u32, program: &mut Command) -> io::Result<Option<End>> {
    let mut next = |gang: u32| {
        last.incarnation += 1;
        Identity { gang, ..last.clone() }
    };
    // By gang. A gang is here from its start to its end.
    let mut gangs: Box<[Option<Running>]> = (0..job.gangs).map(|_| None).collect();
    let mut finished: Box<[bool]> = gangs.iter().map(|_| false).collect();
    // By gang: one other than the hub that failed, why, and until when the hub may turn out
    // to be failing with it.
    let mut fallen: Box<[Option<(Identity, Box<str>, Instant)>]> = gangs.iter().map(|_| None).collect();
    // The first gang that failed once the hub gang had finished, and why.
    let mut left: Option<Box<str>> = None;
    let hub = next(0);
    gangs[0] = Some(Running::start(job, hub.clone(), None, program)?);
    // Where the members of the hub listen for the other gangs, by slot, once all have said.
    let mut counterparts: Option<Box<[Box<str>]>> = (job.gangs == 1).then(Box::default);
    loop {
        for number in 0..job.gangs {
            let Some(running) = &mut gangs[number as usize] else {
                continue;
            };
            let Some(ended) = running.tick(job)? else {
                continue;
            };
            let gang = gangs[number as usize].take().map(|running| running.gang);
            let gang = gang.expect("the gang that ended");
            let reason = match ended {
                End::Finished => {
                    finished[number as usize] = true;
                    continue;
                }
                End::Refused { .. } => return clear(&mut gangs).map(|()| Some(ended)),
                End::Failed(reason) => reason,
            };
            if number == 0 {
                let ended = spend(job, restarts, &gang, &reason);
                return clear(&mut gangs).map(|()| ended);
            }
            // The member that knows why is not always the first to leave: a hub member that
            // fails closes its sessions with the other gangs before its process is gone, so
            // one of them can be seen to fall a moment before the hub is.
            fallen[number as usize] = Some((gang, reason, Instant::now() + SETTLE));
        }
        let hub_fails = gangs[0].as_ref().is_some_and(|hub| hub.failing.is_some());
        for number in 1..job.gangs {
            let held = fallen[number as usize].take_if(|(.., until)| hub_fails || Instant::now() >= *until);
            // A gang that fell with the hub goes with it, and costs no restart of its own.
            let Some((gang, reason, _)) = held.filter(|_| !hub_fails) else {
                continue;
            };
            // A hub gang that has finished leaves no cohort to come back to, so the gang is
            // not started again: the job ends with it once every gang that still runs has
            // ended.
            if finished[0] {
                left.get_or_insert_with(|| format!("gang {}: {reason}", gang.gang).into());
                continue;
            }
            if let Some(ended) = spend(job, restarts, &gang, &reason) {
                return clear(&mut gangs).map(|()| Some(ended));
            }
            let addresses = counterparts.as_deref().expect("a gang that ran was handed its hub");
            let started = Running::start(job, next(number), Some((hub.incarnation, addresses)), program)?;
            gangs[number as usize] = Some(started);
        }
        if counterparts.is_none() {
            let table = gangs[0].as_ref().and_then(|hub| hub.table.as_ref());
            if let Some(table) = table {
                let addresses: Box<[Box<str>]> = table.seats().iter().map(counterpart).collect::<io::Result<_>>()?;
                for number in 1..job.gangs {
                    let started = Running::start(job, next(number), Some((hub.incarnation, &addresses)), program)?;
                    gangs[number as usize] = Some(started);
                }
                counterparts = Some(addresses);
            }
        }
        if finished.iter().all(|finished| *finished) {
            return Ok(Some(End::Finished));
        }
        let running = gangs.iter().any(Option::is_some) || fallen.iter().any(Option::is_some);
        if let Some(reason) = left.take_if(|_| !running) {
            return Ok(Some(End::Failed(reason)));
        }
        thread::sleep(TICK);
    }
}

/// Spend a restart on `gang`, which failed over `reason`, and say so. The answer is how the job
/// ends when none is left to spend.
fn spend(job: &Job, restarts: &mut u32, gang: &Identity, reason: &str) -> Option<End> {
    let several = job.gangs > 1;
    if *restarts == 0 {
        let reason = if several {
            format!("gang {}: {reason}", gang.gang)
        } else {
            reason.into()
        };
        return Some(End::Failed(reason.into()));
    }
    *restarts -= 1;
    let again = if gang.gang == 0 && several {
        "failed, and every gang of the job starts again"
    } else {
        "failed and starts again"
    };
    // One write: the members share this standard error.
    let line = format!("clumsy gang: {gang} {again}: {reason}\n");
    let _ = io::stderr().write_all(line.as_bytes());
    None
}

/// End every gang that is still there, and see each of their members gone.
fn clear(gangs: &mut [Option<Running>]) -> io::Result<()> {
    let cleared: Vec<io::Result<()>> = gangs
        .iter_mut()
        .filter_map(Option::take)
        .map(|mut running| running.members.clear())
        .collect();
    cleared.into_iter().collect()
}

/// One incarnation of a gang, from the start of its members to its end.
struct Running {
    gang: Identity,
    /// The meeting point, until every member was told to go.
    meeting: Option<Meeting>,
    members: Members,
    // The lifelines outlast the members, which are declared before them: one that lost its
    // lifeline would leave on its own, and how it left would say nothing about the gang.
    lifelines: Lifelines,
    started: bool,
    /// What the members published, once every one of them has arrived.
    table: Option<Table>,
    /// Once the gang has failed: what ended it besides a member that left badly, if anything
    /// did, and until when the members that are left may end on their own.
    failing: Option<(Option<Box<str>>, Instant)>,
}

impl Running {
    /// Start every member of `gang`, which is one incarnation of a gang of `job`. A gang
    /// other than the hub is handed `hub`: the hub's incarnation, and where its members
    /// listen for the other gangs, by slot.
    fn start(job: &Job, gang: Identity, hub: Option<(u64, &[Box<str>])>, program: &mut Command) -> io::Result<Self> {
        // The members are processes of this host, so the meeting point listens to it alone.
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
        let rendezvous: Box<str> = listener.local_addr()?.to_string().into();
        let meeting = Meeting::open(listener, gang.clone(), job.rendezvous_deadline)?;
        let lifelines = Lifelines::open(gang.clone())?;
        let lifeline = lifelines.address()?;

        let mut members = Members(Vec::with_capacity(job.members.len()));
        for (slot, settings) in (0..).zip(&job.members) {
            let bootstrap = Bootstrap {
                gang: gang.clone(),
                slot,
                gangs: job.gangs,
                hub: hub.map(|(incarnation, addresses)| Counterpart {
                    incarnation,
                    address: addresses[slot as usize].clone(),
                }),
                rendezvous: rendezvous.clone(),
                rendezvous_deadline: job.rendezvous_deadline,
                pass_deadline: job.pass_deadline,
                lifeline: Some(lifeline.clone()),
                // A launch hands on a path it has seen to be text.
                lineage: job.lineage.as_deref().and_then(Path::to_str).map(Into::into),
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
        Ok(Self {
            gang,
            meeting: Some(meeting),
            lifelines,
            members,
            started: false,
            table: None,
            failing: None,
        })
    }

    /// Look at the gang once, without waiting on it. The answer is how the gang ended, once
    /// it has and none of its members is left.
    fn tick(&mut self, job: &Job) -> io::Result<Option<End>> {
        if let Some((_, settled)) = &self.failing {
            self.members.look()?;
            if self.members.0.iter().any(|member| member.left.is_none()) && Instant::now() < *settled {
                return Ok(None);
            }
            return self.failed().map(Some);
        }
        if let Some(gathering) = &mut self.meeting {
            let gathered = gathering.step(Duration::ZERO);
            if self.table.is_none() {
                self.table = gathering.table();
            }
            match gathered {
                // The meeting point has nothing more to say once every member was told to go.
                Ok(true) => {
                    self.started = true;
                    self.meeting = None;
                }
                Ok(false) => {}
                Err(error) => return Ok(self.fail(Some(format!("the gang did not start: {error}")))),
            }
        }
        self.members.look()?;
        for member in self.members.0.iter().filter(|member| member.left.is_some()) {
            self.lifelines.left(member.slot);
        }
        self.lifelines.look()?;
        if self.members.left_badly().next().is_some() {
            return Ok(self.fail(None));
        }
        // No member can have run its part before the word to go.
        let early = |member: &&Member| member.left.is_some() && !self.started;
        if let Some(early) = self.members.0.iter().find(early) {
            let early = format!("slot {} left before the gang started", early.slot);
            return Ok(self.fail(Some(early)));
        }
        if self.members.0.iter().all(|member| member.left.is_some()) {
            self.meeting = None;
            return Ok(Some(End::Finished));
        }
        // A wait on a peer ends at the pass deadline by itself, and a member counts when it
        // begins one. One that has done neither for a while longer is stuck outside a wait.
        if let Some(stuck) = self.lifelines.stuck(SILENCE, job.pass_deadline + SILENCE) {
            return Ok(self.fail(Some(stuck)));
        }
        Ok(None)
    }

    /// The gang has failed over `cause`, or over a member that left badly when there is none.
    /// Its members get a short while to end on their own.
    fn fail(&mut self, cause: Option<String>) -> Option<End> {
        self.meeting = None;
        self.failing = Some((cause.map(Into::into), Instant::now() + SETTLE));
        None
    }

    /// End a gang that failed: see every member gone and say how it ended.
    fn failed(&mut self) -> io::Result<End> {
        self.members.clear()?;
        if let Some(slot) = self.members.refused() {
            let gang = self.gang.gang;
            return Ok(End::Refused { gang, slot });
        }
        let badly = self
            .members
            .left_badly()
            .map(|(slot, status)| format!("slot {slot} left with {status}"));
        let badly = badly.collect::<Vec<_>>().join(", ");
        let reason = match self.failing.take().and_then(|(cause, _)| cause) {
            Some(cause) if badly.is_empty() => cause.into(),
            Some(cause) => format!("{cause}; {badly}"),
            None => badly,
        };
        Ok(End::Failed(reason.into()))
    }
}

/// Where a member of the hub listens for the members of the other gangs in its slot.
fn counterpart(seat: &Seat) -> io::Result<Box<str>> {
    let listens = seat.cohort.clone();
    listens.ok_or_else(|| io::Error::other("a member of the hub did not say where it listens for the other gangs"))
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

/// The members the launcher has started. Whichever way the launcher leaves, it has killed
/// each of them, and none outlives it that a kill ends within the wait for it.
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
    /// be killed does not keep the others alive. One that is still there at the end of the
    /// wait is the error, and is left as it is: nothing more is tried on it.
    fn clear(&mut self) -> io::Result<()> {
        // The kills that failed.
        let mut kills = Vec::new();
        for member in self.0.iter_mut().filter(|member| member.left.is_none()) {
            match member.child.kill() {
                Ok(()) => member.killed = true,
                Err(error) => kills.push((member.slot, error)),
            }
        }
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
            let mut here = self.0.iter().filter(|member| member.left.is_none());
            // A kill that failed on a member that has left since cost nothing.
            let Some(lingers) = here.next() else {
                return Ok(());
            };
            if Instant::now() >= gone {
                // A member that could not be killed says more than one that was and lingers.
                let unkilled = |member: &Member| kills.iter().find(|(slot, _)| *slot == member.slot);
                let error = match unkilled(lingers).or_else(|| here.find_map(unkilled)) {
                    Some((slot, error)) => {
                        io::Error::new(error.kind(), format!("slot {slot} could not be killed: {error}"))
                    }
                    None => {
                        let slot = lingers.slot;
                        let lingers = format!("slot {slot} was killed and is not gone after {REAP:?}");
                        io::Error::new(io::ErrorKind::TimedOut, lingers)
                    }
                };
                // Another wait would not end what this one did not.
                self.0.clear();
                return Err(error);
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
