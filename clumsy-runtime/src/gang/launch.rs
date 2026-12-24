//! A launcher's side of a gang: it runs the program that starts the members, seats each
//! member that arrives, hosts their meeting point and stands by until they have left. A gang
//! that fails is ended as a whole, and started again as a new incarnation as often as its job
//! allows.

#[cfg(feature = "fastrace")]
use super::tracing;
use super::{
    Bootstrap,
    Counterpart,
    Entries,
    Fabric,
    Identity,
    Invitation,
    Ledger,
    lifeline::{
        self,
        Known,
        Lifelines,
        SILENCE,
        Saw,
        Seen,
    },
    meeting::{
        Meeting,
        Seat,
        Table,
    },
    refuse,
};
#[cfg(target_os = "linux")]
use crate::pages::ThreadPolicy;
use crate::topology::{
    CpuSet,
    Topology,
};
use std::{
    fmt,
    fs::{
        self,
        File,
    },
    hash::{
        BuildHasher,
        Hasher,
        RandomState,
    },
    io::{
        self,
        Write as _,
    },
    net::TcpListener,
    path::Path,
    process::{
        Child,
        Command,
        ExitStatus,
        Stdio,
    },
    rc::Rc,
    sync::atomic::{
        AtomicU64,
        Ordering::Relaxed,
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// How often the launcher looks at its gangs.
const TICK: Duration = Duration::from_millis(2);
/// How long the members that are left may end on their own once the gang has failed, before
/// the launcher hangs up on them. The member that knows why is not always the first to leave:
/// its peers see their sessions close and may be gone before it, and the meeting point sees it
/// go before it has put down what it holds and left. It is also how long the runs of the
/// program have to end once every member has left well. Either wait ends as soon as nobody is
/// left.
const SETTLE: Duration = Duration::from_secs(2);
/// How long a gang whose members have all finished waits for one of them that is silent and
/// whose lifeline is still open: a process that its host is taking apart, which takes as long
/// as the process has memory to give back, or one whose host or the way to it is gone. The
/// launcher then hangs up on it like on any member, and it is [lost](End::Lost) if it is
/// not seen gone.
const QUIET: Duration = Duration::from_secs(30);
/// How long the members and the runs of the program have to be gone on their own once the
/// launcher has hung up, before it asks the runs that are left to end.
const LEAVE: Duration = Duration::from_millis(500);
/// How long a run of the program that was asked to end has before it is killed.
const TERM: Duration = Duration::from_secs(1);
/// How long after the hang-up every member and every run of the program has to be gone.
const REAP: Duration = Duration::from_secs(5);
/// How many times this process was told to [release] what holds.
static RELEASES: AtomicU64 = AtomicU64::new(0);

/// A [point](super::Attempt::point) the members of a job hold at when they reach it.
///
/// A job is given holds to see how it takes a fault at a place that is otherwise passed in
/// no time: the member waits there for as long as whoever runs the job needs to do something
/// to it. A hold changes no deadline. A member that holds is idle to its launcher, and a peer
/// whose wait on it has a deadline gives up at that deadline, like on any member that is
/// slow.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Hold {
    /// The name of the point. A name no member passes holds nobody.
    pub point: Box<str>,
    /// The one slot whose member holds there, in every gang. Without one every member does,
    /// and so does the launcher at a point of its own.
    pub slot: Option<u32>,
    /// How long a member holds there before its launcher has it go on. Without a time it
    /// holds until the launcher is told to [release] what holds.
    pub lasts: Option<Duration>,
}

/// Have everything go on that [holds](Hold) in the jobs this process launches: each member
/// that has said it holds at a point, and a launcher that holds at a point of its own. What
/// comes to hold after this waits to be released again.
///
/// It adds to a count and does nothing else, so a signal handler may call it.
pub fn release() {
    RELEASES.fetch_add(1, Relaxed);
}

/// Where a launcher writes its trace.
struct Sink {
    /// When the launcher began: the times of the trace count from here.
    began: Instant,
    file: File,
}

/// One subject's lines in the [trace](Job::trace) of a launcher, which writes none when its
/// job asked for no trace.
#[derive(Clone)]
struct Trace {
    sink: Option<Rc<Sink>>,
    subject: Rc<str>,
    /// The spans of the subject. The one that lasts ends with the last copy of these lines.
    #[cfg(feature = "fastrace")]
    scope: Rc<tracing::Scope>,
}

impl Trace {
    /// The trace of `job`, which begins now.
    fn open(job: &Job) -> io::Result<Self> {
        let sink = match &job.trace {
            Some(path) => {
                let at = |error: io::Error| {
                    let told = format!("the trace at {}: {error}", path.display());
                    io::Error::new(error.kind(), told)
                };
                let file = File::create(path).map_err(at)?;
                Some(Rc::new(Sink {
                    began: Instant::now(),
                    file,
                }))
            }
            None => None,
        };
        let subject = format!("job {}", job.name).into();
        Ok(Self {
            sink,
            subject,
            #[cfg(feature = "fastrace")]
            scope: Rc::new(tracing::Scope::job(&job.name, job.gangs)),
        })
    }

    /// The lines about the incarnation `gang` of a gang of the job, in the same trace.
    fn of(&self, gang: &Identity) -> Self {
        Self {
            sink: self.sink.clone(),
            subject: gang.to_string().into(),
            #[cfg(feature = "fastrace")]
            scope: Rc::new(self.scope.incarnation(gang)),
        }
    }

    /// What a member of the subject is answered beside its bootstrap, so that its spans go
    /// under the span the subject began with: nothing in a build that traces nothing.
    fn context(&self) -> Box<str> {
        #[cfg(feature = "fastrace")]
        return self.scope.context();
        #[cfg(not(feature = "fastrace"))]
        Box::default()
    }

    /// Write that `what` is so of the subject now.
    fn say(&self, what: fmt::Arguments<'_>) {
        #[cfg(feature = "fastrace")]
        self.scope.say(what);
        self.write(Instant::now(), what);
    }

    /// Write that `what` was so of the subject at `at`, which is not later than now.
    fn at(&self, at: Instant, what: fmt::Arguments<'_>) {
        #[cfg(feature = "fastrace")]
        self.scope.seen(at, what);
        self.write(at, what);
    }

    /// One line of the file: `what`, with the seconds from when the launcher began to `at`.
    /// A line that cannot be written is left out: a trace decides nothing.
    fn write(&self, at: Instant, what: fmt::Arguments<'_>) {
        let Some(sink) = &self.sink else {
            return;
        };
        let since = at.saturating_duration_since(sink.began).as_secs_f64();
        let line = format!("{since:.6} {}: {what}\n", self.subject);
        let _ = (&sink.file).write_all(line.as_bytes());
    }
}

/// One job to start: a gang, or several gangs with the same members that run side by side.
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
    /// How many times the program is run for each gang incarnation. Without a number it is
    /// run once per slot, which is a gang whose members are processes of this host. A program
    /// that starts every member of a gang itself, a step of a batch system for one, is run
    /// once.
    pub starts: Option<u32>,
    /// Whether each run of the program keeps to a memory node of its own: it runs on the
    /// CPUs of the node that the launcher's process may use, and a page it is first to write
    /// is on the node and on no other. A run is started so and hands it on to all it starts,
    /// so a member is on its node as on a machine that has nothing else: it counts the node's
    /// CPUs as all there are, and a member that runs out of the node's memory is short of
    /// memory. A page of a file that was in memory before stays where it is, so the runs of
    /// one program share its text. The runs take the
    /// [nodes](Topology::usable_memory_nodes) in order, gang by gang, and an incarnation of
    /// a gang that starts again takes the nodes its gang had. A job with more runs than the
    /// launcher has such nodes is [refused](super::Refusal), as is one on a system that is
    /// not Linux and one on a host that does not let a thread set its CPUs and its memory
    /// policy. Without this a run may use what the launcher may.
    pub memory_node_per_run: bool,
    /// The network the members reach each other and the launcher over. The launcher listens
    /// at the one address this host has inside it, and a member that listens for its sessions
    /// outside it is [refused](super::Refusal).
    pub fabric: Fabric,
    /// Whether the launcher says on standard error who the members of each gang incarnation
    /// were, once the incarnation has ended: one line per slot, with the process and the host
    /// the member said it is, the address its lifeline came from, where it listened for its
    /// sessions, the bytes its transfers sent and received as its last beat said, and how it
    /// left. A process that ran the program without arriving is on no line.
    pub record: bool,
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
    /// The points the members hold at. Each member that reaches one says so to the launcher,
    /// which says it on standard error, one line for each, and has the member go on when the
    /// hold has [lasted](Hold::lasts) or everything that holds is [released](release). Of
    /// two holds at one point, the one that names the member's slot is the one it holds by.
    pub holds: Box<[Hold]>,
    /// A file the launcher writes what it learns of the job to, as it learns it, made anew
    /// for each launch. A line is the seconds since the launcher began, on its own clock,
    /// then what the line is about and what happened to it: the job and each gang as it
    /// begins and ends, an epoch that begins, a run of the program that starts or leaves, a
    /// member that is seated, told to go, holds, is released, finishes or is gone, a gang
    /// that fails and over what, the hang-up, and a member that is not seen gone. What the
    /// launcher's thread of the lifelines saw has the time it saw it and is written when the
    /// launcher next looks at that gang, which is seconds later while it ends another: the
    /// lines are in order of time once they are sorted by it. A launch that ends in an error
    /// of the launcher's own says no end of its gangs.
    pub trace: Option<Box<Path>>,
}

/// How a job ended.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum End {
    /// Every gang started, and every member finished and was seen gone.
    Finished,
    /// A member was [refused](super::Refusal) and [said so](super::leaving). Starting its
    /// gang again would end the same. The slot is the lowest of its gang that left so.
    Refused { gang: u32, slot: u32 },
    /// A gang did not start, a member left badly, or one stopped showing that it is alive
    /// and moving, and the job had no restart left, or the gang was due to start again when
    /// the hub gang had finished, which costs none. The reason names every member of that
    /// gang that left badly on its own: which of them was the first is not something a
    /// launcher sees.
    Failed(Box<str>),
    /// The job ended, and a member of it was not seen gone: the launcher hung up on it and
    /// its lifeline did not close in the five seconds after. It was stopped, or its host or
    /// the way to it is gone, which do not look apart from here. The reason names each such
    /// member by its slot, its process, its host and its address, and what the job was
    /// ending over. Nothing is started again while a member is unaccounted for.
    Lost(Box<str>),
}

/// Run `program` for each gang of `job`, with an [`Invitation`] in its environment, and stand
/// by until the job has ended.
///
/// A run is told in `CLUMSY_GANG` as well which gang of the job it starts the members of. The
/// number is the same in every incarnation of that gang, so a run can choose by it where its
/// members start, the first time and each time the gang starts again.
///
/// The program is run [`starts`](Job::starts) times for each gang incarnation, as processes
/// of this host that inherit standard output and error and read nothing from standard input.
/// Whatever they start, on this host or on another inside the job's [fabric](Job::fabric),
/// each process that takes the invitation [arrives](Invitation::arrive) at this launcher and
/// is seated: in the slot it claims, or in the lowest that is free. A run of the program
/// lasts as long as the members it started.
///
/// How a member left is what its lifeline says: a launcher sees the status of its own runs
/// of the program and of nothing they started. A member that leaves badly
/// [says so](super::leaving), and one whose lifeline closes before it has finished is taken
/// to have left badly as well.
///
/// A gang fails as a whole. A member ends it that leaves badly or before the gang has
/// started, that has not finished and sends no beat for two seconds, or that runs a pass and
/// neither begins nor ends a wait on a peer for the pass deadline and two seconds more; so
/// does a program that arrives and cannot be seated, a run of the program that ends before
/// the gang has started, and a gang that does not start within its rendezvous deadline. A
/// member of a gang of one has no peer until it waits on a member of another gang, and a
/// member that is idle between passes is expected to move nothing: neither is judged by its
/// waits. The members that are left then get a short while to end on their own. After it the
/// launcher hangs up on each, which ends a member that runs wherever it is, and then ends its
/// own runs of the program that are left: it asks half a second after the hang-up and kills
/// a second after that.
///
/// A member that has finished stays finished and is not judged by its beats any more: its
/// host takes the process apart between the last of them and the close of its lifeline. When
/// every member has finished and one of them has been silent for thirty seconds with its
/// lifeline still open, the launcher hangs up on it as on any member.
///
/// Once every member of a gang has finished and left, the runs of the program have two
/// seconds to end, and one that left badly on its own fails the gang like a member that did.
/// No run of the program is left when this returns a job's end. A member whose lifeline has
/// not closed five seconds after the launcher hung up is not seen gone, and the job ends as
/// [lost](End::Lost) over it.
///
/// The hub gang is started first, and the other gangs once every member of the hub has said
/// where it listens for them. Each member of another gang is handed the address of the hub's
/// member in its slot.
///
/// A gang that failed is started again while the job has [restarts](Job::restarts) left, as a new
/// incarnation: the program is run again, and what is left of the old incarnation can neither
/// arrive at, join nor reach the new one. A gang other than the hub starts again alone, two
/// seconds after its members are gone, and calls the hub that stands, whose program may
/// [take it back](super::Publisher::admit). A gang that is due to start again when the hub gang
/// has finished is not started and costs no restart: there is no cohort to come back to, and the
/// job [fails](End::Failed) over the first such gang once every other gang has ended. When the
/// hub fails, every gang of the job ends and starts again under the next job epoch, a gang that
/// was starting again alone among them. A gang that fell while the hub was failing, or within the
/// two seconds before the hub was seen to, goes with the hub and costs no restart of its own.
/// Each restart is one line on standard error. A gang that was started again and fails before
/// it has started also says what it was started again after. An attempt that does not start
/// passes on the cause it was started after, so that is what ended the last attempt that had
/// started, or the first when none had: an attempt of the gang's own, or of the hub's once the
/// hub has started every gang again. A host that is gone is named by the attempt that lost it,
/// and can be what keeps the next from starting. In a job of several gangs that cause begins
/// with the gang it is of. A job with a gang that was [refused](End::Refused) ends there, and
/// what a refused member said is a line on standard error as well. A member of a gang that has not ended may have said
/// so when another gang's failure ends the job, or the hub's failure its epoch: the job then ends as refused too,
/// and no restart is spent. `program` keeps the invitation of the last gang incarnation in its
/// environment, and the number of its gang.
///
/// On Linux the host kills a run of `program` that is still there when the thread that called
/// is gone, as it is once the launcher was killed. `program` keeps that request as well. It
/// holds for the run alone: not for what the run starts, and not for a run that changes its
/// user on the way, as `sudo` does.
///
/// A job with a [lineage](Job::lineage) has each of its epochs recorded in the [ledger](Ledger)
/// of the lineage before a member of the epoch starts. The record names the complete window
/// the epoch resumes from, which is also one line on standard error. A [base](Job::base) with
/// no mark in the lineage is [refused](super::Refusal) before anything starts.
///
/// An error is the launcher's own. It could not listen, run the program, end a run of it or
/// see one gone, or read or write the ledger of its lineage, and says nothing about how the
/// job would have ended. It ends the job: a launcher that does not know what it left behind
/// starts nothing more. An error that is a [refusal](super::refusal) is of what the job was
/// given, before anything started: a [fabric](Job::fabric) this host has no one address in,
/// more runs than the launcher has [memory nodes](Job::memory_node_per_run) to keep each to
/// its own or a host that lets it keep no thread to one, a lineage whose path is not UTF-8,
/// or a base that the lineage holds no mark of or that came without a lineage.
pub fn launch(job: &Job, program: &mut Command) -> io::Result<End> {
    let slots = u32::try_from(job.members.len()).ok().filter(|slots| *slots > 0);
    let slots =
        slots.ok_or_else(|| io::Error::other("a gang has at least one member and a count that fits its slots"))?;
    if job.gangs == 0 {
        return Err(io::Error::other("a job has at least one gang"));
    }
    if job.starts == Some(0) {
        return Err(io::Error::other(
            "a gang takes at least one run of its program to start",
        ));
    }
    // A job with more runs than there are memory nodes to keep each to its own is refused
    // before anything starts, and so is a fabric this host has no one address in.
    let homes = homes(job, slots)?;
    job.fabric.local()?;
    let trace = Trace::open(job)?;
    trace.say(format_args!("begins: gangs {}, slots {slots}", job.gangs));
    let ended = epochs(job, slots, homes.as_deref(), &trace, program);
    match &ended {
        Ok(ended) => trace.say(format_args!("ends: {}", Told(ended))),
        Err(error) => trace.say(format_args!("ends over an error of its launcher: {error}")),
    }
    ended
}

/// The memory node each run of `job` keeps to, with the CPUs of the node the run may use:
/// the runs of gang 0 first, then those of each gang after it, so run `run` of gang `gang`
/// has entry `gang * runs + run` where a gang has `runs` runs. Nothing when the job keeps
/// its runs to no node. A job with more runs than nodes is refused, and so is one whose
/// launcher the host does not let keep a thread to the first of them.
fn homes(job: &Job, slots: u32) -> io::Result<Option<Box<[(u32, CpuSet)]>>> {
    if !job.memory_node_per_run {
        return Ok(None);
    }
    if !cfg!(target_os = "linux") {
        return Err(refuse("keeping a run to a memory node of its own takes Linux"));
    }
    let nodes = Topology::snapshot().usable_memory_nodes();
    let runs = u64::from(job.gangs) * u64::from(job.starts.unwrap_or(slots));
    if runs > nodes.len() as u64 {
        let given = nodes.iter().map(|(node, cpus)| format!("node {node} with CPUs {cpus}"));
        let given = given.collect::<Vec<_>>().join(", ");
        let has = match nodes.len() {
            0 => "no memory node that it may use a CPU of".to_owned(),
            1 => format!("one memory node to give: {given}"),
            nodes => format!("{nodes} memory nodes to give: {given}"),
        };
        let counted = if runs == 1 {
            "1 run".to_owned()
        } else {
            format!("{runs} runs")
        };
        return Err(refuse(format!(
            "the job has {counted} of its program to keep to a memory node each, and its launcher has {has}"
        )));
    }
    // A host that lets no thread be kept to a node says so here, where nothing has started.
    #[cfg(target_os = "linux")]
    if let Some((node, cpus)) = nodes.first() {
        Kept::to(*node, cpus).map_err(|error| {
            refuse(format!(
                "the launcher cannot keep a thread to memory node {node} and CPUs {cpus}, as it would each run: {error}"
            ))
        })?;
    }
    Ok(Some(nodes))
}

/// The calling thread kept to one memory node until this is dropped: to the CPUs it is
/// handed, and to the memory of the node. A process the thread starts meanwhile is born so,
/// and stays so whatever becomes of the thread.
#[cfg(target_os = "linux")]
struct Kept {
    /// The CPUs the thread had, once it has been moved off them.
    cpus: Option<CpuSet>,
    /// The memory policy the thread ran under, once it has been put under another.
    memory: Option<ThreadPolicy>,
}

#[cfg(target_os = "linux")]
impl Kept {
    fn to(node: u32, cpus: &CpuSet) -> io::Result<Self> {
        let (had, under) = (CpuSet::of_current_thread()?, ThreadPolicy::current()?);
        let mut kept = Self {
            cpus: None,
            memory: None,
        };
        // A step that fails leaves the one before it to be given back, and no other.
        cpus.pin_current_thread()?;
        kept.cpus = Some(had);
        ThreadPolicy::bound_to(&[node])?.apply()?;
        kept.memory = Some(under);
        Ok(kept)
    }
}

#[cfg(target_os = "linux")]
impl Drop for Kept {
    fn drop(&mut self) {
        // Each is given back on its own: one that the host keeps does not hold the other.
        let cpus = self.cpus.as_ref().and_then(|cpus| {
            let error = cpus.pin_current_thread().err()?;
            Some(format!("the CPUs {cpus} it had: {error}"))
        });
        let memory = self.memory.as_ref().and_then(|memory| {
            let error = memory.apply().err()?;
            Some(format!("the memory policy it had: {error}"))
        });
        for kept in [cpus, memory].into_iter().flatten() {
            // One write: the members share this standard error.
            let line = format!("clumsy gang: the launcher's thread did not get back {kept}\n");
            let _ = io::stderr().write_all(line.as_bytes());
        }
    }
}

/// How a job or a gang ended, as a trace says it.
struct Told<'a>(&'a End);

impl fmt::Display for Told<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            End::Finished => f.write_str("finished"),
            End::Refused { gang, slot } => write!(f, "gang {gang} slot {slot} was refused"),
            End::Failed(reason) => write!(f, "failed: {reason}"),
            End::Lost(reason) => write!(f, "lost: {reason}"),
        }
    }
}

/// Run the epochs of `job`, whose gangs have `slots` members, to the end of the job. Each
/// run keeps to its entry of `homes` when the job has them.
fn epochs(
    job: &Job,
    slots: u32,
    homes: Option<&[(u32, CpuSet)]>,
    trace: &Trace,
    program: &mut Command,
) -> io::Result<End> {
    #[cfg(target_os = "linux")]
    tie(program);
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
    // What ended the hub's last attempt that had started, or its first when none had: what the
    // gangs of the next epoch are started again after.
    let mut again = None;
    loop {
        first.epoch = match &mut ledger {
            Some(ledger) => begin(job, trace, ledger, base.take())?,
            None => first.epoch + 1,
        };
        trace.say(format_args!("epoch {} begins", first.epoch));
        if let Some(ended) = epoch(job, homes, trace, &mut first, &mut restarts, &mut again, program)? {
            return Ok(ended);
        }
    }
}

/// Hold the launcher of `job` at its own point `name`, when the job asks for that: say so
/// on standard error, and go on when the hold has lasted or what holds is released.
fn hold(job: &Job, trace: &Trace, name: &str) {
    let own = |hold: &&Hold| *hold.point == *name && hold.slot.is_none();
    let Some(hold) = job.holds.iter().find(own) else {
        return;
    };
    let taken = RELEASES.load(Relaxed);
    // One write: the members share this standard error.
    let line = format!("clumsy gang: the launcher of job {} holds at {name}\n", job.name);
    let _ = io::stderr().write_all(line.as_bytes());
    trace.say(format_args!("its launcher holds at {name}"));
    let until = hold.lasts.and_then(|lasts| Instant::now().checked_add(lasts));
    while RELEASES.load(Relaxed) == taken && until.is_none_or(|until| Instant::now() < until) {
        thread::sleep(TICK);
    }
    trace.say(format_args!("its launcher is released from {name}"));
}

/// Have the host kill each run of `program` once its launcher is gone. A run learns of that
/// in no other way when it is no member, and neither does a member that is stopped: its
/// lifeline is a thread of its own. The host ties a run to the thread that starts it, which
/// is inside [`launch`] for as long as a run lasts. A program that changes its user on the
/// way, as `sudo` does, sheds the tie, and so does whatever a run starts.
#[cfg(target_os = "linux")]
fn tie(program: &mut Command) {
    use std::os::unix::process::CommandExt as _;
    let launcher = libc::pid_t::try_from(std::process::id()).ok();
    // SAFETY: between the fork and the program this makes two system calls and allocates
    // nothing.
    unsafe {
        program.pre_exec(move || {
            if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) != 0 {
                return Err(io::Error::last_os_error());
            }
            // A launcher that went before the tie was made is not told of by it.
            if Some(libc::getppid()) != launcher {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            Ok(())
        });
    }
}

/// Record the next epoch of `job` in the ledger of its lineage, and say on standard error what
/// the epoch resumes from. The answer is the number of the epoch.
fn begin(job: &Job, trace: &Trace, ledger: &mut Ledger, base: Option<(u64, u64)>) -> io::Result<u64> {
    let started = ledger.mint_past(base, || hold(job, trace, "mint.looked"))?;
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
fn epoch(
    job: &Job,
    homes: Option<&[(u32, CpuSet)]>,
    trace: &Trace,
    last: &mut Identity,
    restarts: &mut u32,
    again: &mut Option<Box<str>>,
    program: &mut Command,
) -> io::Result<Option<End>> {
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
    // By gang: what ended the last attempt that had started, the gang's own or the hub's, with
    // which every gang starts again, or the first attempt when none had.
    let mut after: Box<[Option<Box<str>>]> = gangs.iter().map(|_| again.clone()).collect();
    let hub = next(0);
    gangs[0] = Some(Running::start(job, homes, trace, hub.clone(), None, program)?);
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
            let started = running.started;
            let gang = gangs[number as usize].take().map(|running| running.gang.clone());
            let gang = gang.expect("the gang that ended");
            let reason = match ended {
                End::Finished => {
                    finished[number as usize] = true;
                    continue;
                }
                End::Refused { .. } | End::Lost(_) => return close(&mut gangs, ended).map(Some),
                End::Failed(reason) => reason,
            };
            // A gang that failed and then does not start may be kept from it by what it failed over:
            // a host that is gone is named by the incarnation that lost it, and by none after.
            let earlier = after[number as usize].take().filter(|_| !started);
            let (reason, carried): (Box<str>, Box<str>) = match earlier {
                Some(earlier) => (
                    format!("{reason}; the gang had been started again after: {earlier}").into(),
                    earlier,
                ),
                // The cause goes on to other gangs when the hub starts again with them, so
                // it says whose it is.
                None if job.gangs > 1 => (reason.clone(), format!("gang {number}: {reason}").into()),
                None => (reason.clone(), reason),
            };
            after[number as usize] = Some(carried.clone());
            if number == 0 {
                // A restart is spent and said once the other gangs are seen gone: a member of
                // one that is not ends the job, as does one that had said it was refused, and
                // nothing starts again.
                let over = if job.gangs > 1 {
                    format!("gang 0: {reason}").into()
                } else {
                    reason.clone()
                };
                *again = Some(carried);
                return Ok(match close(&mut gangs, End::Failed(over))? {
                    End::Failed(_) => spend(job, trace, restarts, &gang, &reason),
                    ended => Some(ended),
                });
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
            if let Some(ended) = spend(job, trace, restarts, &gang, &reason) {
                return close(&mut gangs, ended).map(Some);
            }
            let addresses = counterparts.as_deref().expect("a gang that ran was handed its hub");
            let hub = Some((hub.incarnation, addresses));
            let started = Running::start(job, homes, trace, next(number), hub, program)?;
            gangs[number as usize] = Some(started);
        }
        // A hub that is failing ends its epoch: the gangs that would call it are not started.
        if counterparts.is_none() && !hub_fails {
            let table = gangs[0].as_ref().and_then(|hub| hub.table.as_ref());
            if let Some(table) = table {
                let addresses: Box<[Box<str>]> = table.seats().iter().map(counterpart).collect::<io::Result<_>>()?;
                for number in 1..job.gangs {
                    let hub = Some((hub.incarnation, &*addresses));
                    let started = Running::start(job, homes, trace, next(number), hub, program)?;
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
fn spend(job: &Job, trace: &Trace, restarts: &mut u32, gang: &Identity, reason: &str) -> Option<End> {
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
    trace.say(format_args!("gang {} {again}", gang.gang));
    None
}

/// End every gang that is still there. The job ends as `ended`, with two exceptions. A job
/// that was ending as [failed](End::Failed) ends as [refused](End::Refused) when a member of
/// one of those gangs had told the launcher that it was: it would be refused in every attempt,
/// so no restart is spent on it. And when a member of one of those gangs is not seen gone the
/// job ends as [lost](End::Lost), and the reason says what it was ending over.
fn close(gangs: &mut [Option<Running>], ended: End) -> io::Result<End> {
    let mut lost = Vec::new();
    let mut failed = None;
    let mut refused = None;
    for mut running in gangs.iter_mut().filter_map(Option::take) {
        let cleared = running.clear();
        running.trace.say(format_args!("ends with its epoch"));
        if let Some(slot) = running.refused() {
            refused = refused.or(Some((running.gang.gang, slot)));
        }
        match cleared {
            Ok(Some(unseen)) => lost.push(format!("gang {}: {unseen}", running.gang.gang)),
            Ok(None) => {}
            Err(error) => failed = failed.or(Some(error)),
        }
    }
    if let Some(error) = failed {
        return Err(error);
    }
    let ended = match (ended, refused) {
        (End::Failed(_), Some((gang, slot))) => End::Refused { gang, slot },
        (ended, _) => ended,
    };
    if lost.is_empty() {
        return Ok(ended);
    }
    let lost = lost.join("; ");
    let over = match ended {
        End::Lost(first) => return Ok(End::Lost(format!("{first}; {lost}").into())),
        End::Failed(reason) => reason.into(),
        End::Refused { gang, slot } => format!("gang {gang} slot {slot} was refused"),
        End::Finished => "nothing".to_owned(),
    };
    Ok(End::Lost(format!("{lost}; the job was ending over: {over}").into()))
}

/// One incarnation of a gang, from the first run of its program to its end.
struct Running {
    gang: Identity,
    /// The meeting point, until every member was told to go.
    meeting: Option<Meeting>,
    starts: Starts,
    lifelines: Lifelines,
    started: bool,
    /// What the members published, once every one of them has arrived.
    table: Option<Table>,
    /// Once the gang has failed: what ended it besides a member that left badly, if anything
    /// did, and until when the members that are left may end on their own.
    failing: Option<(Option<Box<str>>, Instant)>,
    /// Once every member has left well, or has finished and is silent: until when the runs of
    /// the program may end on their own.
    parting: Option<Instant>,
    /// How many runs of the program had left when the lifelines were last asked to take in
    /// everything that had come.
    left: usize,
    /// The gang has been [ended](Self::clear).
    cleared: bool,
    /// Whether the launcher [says](Job::record) who the members were once the gang has ended.
    record: bool,
    /// The points the job has its members [hold](Job::holds) at.
    holds: Box<[Hold]>,
    /// The members that hold: the slot, the point, and when the hold has lasted.
    holding: Vec<(u32, Box<str>, Option<Instant>)>,
    /// How many times this process had been told to [release] what holds when the gang last
    /// looked.
    released: u64,
    trace: Trace,
}

impl Running {
    /// Run the program for `gang`, which is one incarnation of a gang of `job`. A gang
    /// other than the hub is handed `hub`: the hub's incarnation, and where its members
    /// listen for the other gangs, by slot. Each run keeps to its entry of `homes`, which
    /// [`homes`] made for the job, when the job has them.
    fn start(
        job: &Job,
        homes: Option<&[(u32, CpuSet)]>,
        trace: &Trace,
        gang: Identity,
        hub: Option<(u64, &[Box<str>])>,
        program: &mut Command,
    ) -> io::Result<Self> {
        let trace = trace.of(&gang);
        // The meeting point and the lifelines listen where a member's sessions reach this host.
        let address = job.fabric.local()?;
        let listener = TcpListener::bind((address, 0))?;
        let rendezvous: Box<str> = listener.local_addr()?.to_string().into();
        let meeting = Meeting::open(listener, gang.clone(), job.rendezvous_deadline)?.within(job.fabric);
        let seat = |(slot, settings): (u32, &Entries)| Bootstrap {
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
            // A launch hands on a path it has seen to be text.
            lineage: job.lineage.as_deref().and_then(Path::to_str).map(Into::into),
            job: job.settings.clone(),
            member: settings.clone(),
            holds: job
                .holds
                .iter()
                .filter(|hold| hold.slot.is_none_or(|of| of == slot))
                .map(|hold| hold.point.clone())
                .collect(),
        };
        let seats = (0..).zip(&job.members).map(seat).collect();
        let lifelines = Lifelines::open(seats, trace.context(), address)?;
        trace.say(format_args!(
            "begins, its lifelines at {} and its meeting point at {rendezvous}",
            lifelines.address()
        ));
        let invitation = Invitation {
            launcher: lifelines.address().into(),
            incarnation: gang.incarnation,
            credential: gang.credential.clone(),
            slot: None,
        };
        invitation.hand_to(program);
        Invitation::name_gang(program, gang.gang);

        let runs = job.starts.unwrap_or(gang.slots);
        let mut starts = Starts {
            host: lifeline::host(),
            runs: Vec::with_capacity(runs as usize),
            unkilled: Vec::new(),
            trace: trace.clone(),
        };
        for run in 0..runs {
            let home = homes.map(|homes| &homes[(gang.gang * runs + run) as usize]);
            // A gang started in part is no gang: the runs that did start go with the error.
            let child = Self::run(program, home).map_err(|error| {
                io::Error::new(error.kind(), format!("run {run} of the program did not start: {error}"))
            })?;
            match home {
                Some((node, cpus)) => trace.say(format_args!(
                    "run {run} of its program is process {}, kept to memory node {node} and CPUs {cpus}",
                    child.id()
                )),
                None => trace.say(format_args!("run {run} of its program is process {}", child.id())),
            }
            starts.runs.push(Start {
                child,
                left: None,
                ended: false,
            });
        }
        Ok(Self {
            gang,
            meeting: Some(meeting),
            starts,
            lifelines,
            started: false,
            table: None,
            failing: None,
            parting: None,
            left: 0,
            cleared: false,
            record: job.record,
            holds: job.holds.clone(),
            holding: Vec::new(),
            released: RELEASES.load(Relaxed),
            trace,
        })
    }

    /// Start one run of `program`, kept to the memory node and the CPUs of `home` when it
    /// has one. The run takes what the thread that starts it has, so the thread is kept to
    /// the node for as long as the start takes.
    fn run(program: &mut Command, home: Option<&(u32, CpuSet)>) -> io::Result<Child> {
        #[cfg(target_os = "linux")]
        let _kept = match home {
            Some((node, cpus)) => Some(Kept::to(*node, cpus).map_err(|error| {
                let told = format!("its launcher was not kept to memory node {node} and CPUs {cpus}: {error}");
                io::Error::new(error.kind(), told)
            })?),
            None => None,
        };
        // No job keeps a run to a node anywhere else.
        #[cfg(not(target_os = "linux"))]
        let _ = home;
        program.stdin(Stdio::null()).spawn()
    }

    /// Have the members go on whose hold has lasted or was released, then take in what the
    /// lifelines saw of the members since the last look. A release is of what holds when it
    /// is taken: a member that says it holds from here on waits for the next.
    fn heed(&mut self) {
        let Self {
            gang,
            lifelines,
            holds,
            holding,
            released,
            trace,
            ..
        } = self;
        let now = Instant::now();
        let releases = RELEASES.load(Relaxed);
        let all = releases != core::mem::replace(released, releases);
        holding.retain(|(slot, point, until)| {
            let due = all || until.is_some_and(|until| now >= until);
            if due {
                lifelines.release(*slot);
                trace.at(now, format_args!("slot {slot} is released from {point}"));
            }
            !due
        });
        // The thread of the lifelines echoes no beat while its watch is held, so what was
        // seen is taken out under the lock and written once the lock is let go.
        let seen: Vec<(Seen, String)> = {
            let mut watch = lifelines.watch();
            let seen = core::mem::take(&mut watch.seen);
            let told = |seen: Seen| {
                let known = watch.members[seen.slot as usize]
                    .as_ref()
                    .expect("a member that was seen");
                let Known {
                    process, host, address, ..
                } = known;
                let more = match seen.what {
                    Saw::Seated => format!("process {process} on {host} at {address}"),
                    Saw::Gone => known.left(),
                    Saw::Holds(_) | Saw::Finished => String::new(),
                };
                (seen, more)
            };
            seen.into_iter().map(told).collect()
        };
        for (Seen { at, slot, what }, more) in seen {
            match what {
                Saw::Seated => trace.at(at, format_args!("slot {slot} is seated, {more}")),
                Saw::Holds(point) => {
                    // One write: the members share this standard error.
                    let line = format!("clumsy gang: {gang} slot {slot} holds at {point}\n");
                    let _ = io::stderr().write_all(line.as_bytes());
                    trace.at(at, format_args!("slot {slot} holds at {point}"));
                    // A hold of the one slot goes before a hold of every slot.
                    let asked = |hold: &&Hold| *hold.point == *point && hold.slot.is_none_or(|of| of == slot);
                    let asked = holds.iter().filter(asked).max_by_key(|hold| hold.slot.is_some());
                    // A time too long to count to is no time.
                    let until = asked
                        .and_then(|hold| hold.lasts)
                        .and_then(|lasts| at.checked_add(lasts));
                    holding.push((slot, point, until));
                }
                Saw::Finished => trace.at(at, format_args!("slot {slot} has finished")),
                Saw::Gone => {
                    holding.retain(|(held, ..)| *held != slot);
                    trace.at(at, format_args!("slot {slot} is gone: it {more}"));
                }
            }
        }
    }

    /// A gang that ended as `ended` says so in the trace.
    fn ended(&self, ended: io::Result<End>) -> io::Result<Option<End>> {
        if let Ok(ended) = &ended {
            self.trace.say(format_args!("ends: {}", Told(ended)));
        }
        ended.map(Some)
    }

    /// Look at the gang once, without waiting on it. The answer is how the gang ended, once
    /// it has and no run of its program is left.
    fn tick(&mut self, job: &Job) -> io::Result<Option<End>> {
        self.heed();
        self.starts.look()?;
        // The thread of the lifelines ended over an error of its own and let go of every
        // member: what the gang looks like from here on says nothing about it.
        if let Some(error) = self.lifelines.watch().error.take() {
            return Err(error);
        }
        if let Some((_, settled)) = &self.failing {
            let here = self.lifelines.watch().members.iter().flatten().any(Known::here);
            if (here || self.starts.running()) && Instant::now() < *settled {
                return Ok(None);
            }
            let ended = self.failed();
            return self.ended(ended);
        }
        if let Some(parted) = self.parting {
            if self.starts.running() && Instant::now() < parted {
                return Ok(None);
            }
            let ended = self.parted();
            return self.ended(ended);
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
                    self.trace.say(format_args!("every member is told to go"));
                }
                Ok(false) => {}
                Err(error) => return Ok(self.fail(Some(format!("the gang did not start: {error}")))),
            }
        }
        // A run of the program that has ended had members that arrived and left, or none:
        // what they said last is taken in before the run is read as anything.
        let ended = self.starts.runs.iter().find_map(|start| start.left);
        let left = self.starts.runs.iter().filter(|start| start.left.is_some()).count();
        if left != core::mem::replace(&mut self.left, left) {
            self.lifelines.settle();
        }
        let watch = self.lifelines.watch();
        let mut fails = watch.turned_away.as_deref().map(|turned| Some(turned.to_owned()));
        if watch.members.iter().flatten().any(Known::left_badly) {
            // The members that left badly are named once the gang has ended.
            fails = fails.or(Some(None));
        }
        if fails.is_none() && !self.started {
            // The runs of the program last as long as their members, so no more of them come
            // once one has ended.
            fails = ended.map(|status| {
                let which = if self.starts.runs.len() == 1 { "the" } else { "a" };
                let nobody = watch.members.iter().all(Option::is_none);
                Some(if nobody {
                    format!("{which} run of the program left with {status} and no member arrived")
                } else {
                    format!("{which} run of the program left with {status} before the gang started")
                })
            });
        }
        // A member that has finished and is silent with its lifeline open is not waited for
        // without end: the gang is ended as one whose members have left, and that member is
        // lost if hanging up on it does not show it gone.
        let left = |known: &Option<Known>| known.as_ref().is_some_and(Known::left_well);
        let parted = self.started && (watch.members.iter().all(left) || watch.quiet(QUIET));
        // A wait on a peer ends at the pass deadline by itself, and a member counts when it
        // begins one. One that has done neither for a while longer is stuck outside a wait.
        let stuck = watch.stuck(SILENCE, job.pass_deadline + SILENCE);
        drop(watch);
        // What the gang was judged by just now is written before the verdict.
        if fails.is_some() || stuck.is_some() || parted {
            self.heed();
        }
        if let Some(cause) = fails.or(stuck.map(Some)) {
            return Ok(self.fail(cause));
        }
        if parted {
            self.meeting = None;
            self.parting = Some(Instant::now() + SETTLE);
            self.trace.say(format_args!("every member has finished"));
        }
        Ok(None)
    }

    /// The gang has failed over `cause`, or over a member that left badly when there is none.
    /// Its members get a short while to end on their own.
    fn fail(&mut self, cause: Option<String>) -> Option<End> {
        let over = cause.as_deref().unwrap_or("a member left badly");
        self.trace.say(format_args!("fails: {over}"));
        self.meeting = None;
        self.failing = Some((cause.map(Into::into), Instant::now() + SETTLE));
        None
    }

    /// End a gang that failed: see every member gone and say how it ended.
    fn failed(&mut self) -> io::Result<End> {
        let lost = self.clear()?;
        let watch = self.lifelines.watch();
        let mut badly = Vec::new();
        for (slot, known) in (0..).zip(&*watch.members) {
            let Some(known) = known.as_ref().filter(|known| known.left_badly()) else {
                continue;
            };
            let status = self.starts.status(known);
            let left = match status.filter(|status| !status.success()) {
                Some(status) => format!("slot {slot} left with {status}"),
                None => format!("slot {slot} left"),
            };
            match &known.word {
                Some((_, why)) => badly.push(format!("{left}: {why}")),
                // No member can have run its part before the word to go.
                None if !self.started => badly.push(format!("{left} before the gang started")),
                None if status.is_some_and(|status| !status.success()) => badly.push(left),
                None if status.is_some() => badly.push(format!("{left} before it had finished")),
                None => {
                    let Known { process, host, .. } = known;
                    badly.push(format!("{left} without a word, process {process} on {host}"));
                }
            }
        }
        drop(watch);
        let cause = self.failing.take().and_then(|(cause, _)| cause);
        let badly = badly.join(", ");
        let reason = match cause {
            Some(cause) if badly.is_empty() => cause.into(),
            Some(cause) => format!("{cause}; {badly}"),
            None => badly,
        };
        // What a refused member said is a line whichever way the gang ends.
        let refused = self.refused();
        if let Some(lost) = lost {
            return Ok(End::Lost(format!("{lost}; the gang was ending over: {reason}").into()));
        }
        if let Some(slot) = refused {
            let gang = self.gang.gang;
            return Ok(End::Refused { gang, slot });
        }
        Ok(End::Failed(reason.into()))
    }

    /// The lowest slot of a member that told the launcher it was [refused](End::Refused),
    /// which it would be in every attempt. Each such member is one line on standard error.
    fn refused(&self) -> Option<u32> {
        let watch = self.lifelines.watch();
        let mut refused = None;
        for (slot, known) in (0..).zip(&*watch.members) {
            let Some((true, why)) = known.as_ref().and_then(|known| known.word.as_ref()) else {
                continue;
            };
            // One write: the members share this standard error.
            let line = format!("clumsy gang: {} slot {slot} was refused: {why}\n", self.gang);
            let _ = io::stderr().write_all(line.as_bytes());
            refused = refused.or(Some(slot));
        }
        refused
    }

    /// End a gang whose members have all finished: see them and the runs of its program gone,
    /// and say how it ended.
    fn parted(&mut self) -> io::Result<End> {
        if let Some(lost) = self.clear()? {
            return Ok(End::Lost(
                format!("{lost}; every member of the gang had finished").into(),
            ));
        }
        let watch = self.lifelines.watch();
        let badly = self.starts.left_badly().map(|(start, status)| {
            let own = |known: &Option<Known>| known.as_ref().is_some_and(|known| start.is(&self.starts.host, known));
            match watch.members.iter().position(own) {
                Some(slot) => format!("slot {slot} left with {status}"),
                None => format!("a run of the program left with {status} once every member had finished"),
            }
        });
        let badly = badly.collect::<Vec<_>>().join(", ");
        if badly.is_empty() {
            Ok(End::Finished)
        } else {
            Ok(End::Failed(badly.into()))
        }
    }

    /// End the gang: hang up on every member that is there and see each of them gone, then
    /// end the runs of the program that are left and see those gone. A run that cannot be
    /// ended does not keep the others alive, and one that is still there at the end of the
    /// wait is the error. The answer names the members that were not seen gone, if any.
    fn clear(&mut self) -> io::Result<Option<Box<str>>> {
        let unseen = self.hang_up();
        if self.record {
            self.say_record();
        }
        unseen
    }

    /// Say on standard error who the members of the gang were, as the lifelines have it: one
    /// line per slot.
    fn say_record(&self) {
        let watch = self.lifelines.watch();
        let seats = self.table.as_ref().map(Table::seats);
        for (slot, known) in watch.members.iter().enumerate() {
            let line = match known {
                Some(known) => {
                    let Known {
                        process,
                        host,
                        address,
                        sent,
                        received,
                        ..
                    } = known;
                    let listened = seats.and_then(|seats| seats.get(slot));
                    let listened = listened.map(|seat| format!(", listened at {}", seat.session));
                    let listened = listened.unwrap_or_default();
                    let left = known.left();
                    format!(
                        "was process {process} on {host} at {address}{listened}, sent {sent} bytes, received \
                         {received} bytes and {left}"
                    )
                }
                None => "was not taken".to_owned(),
            };
            // One write for each: the members share this standard error.
            let line = format!("clumsy gang: record of {}: slot {slot} {line}\n", self.gang);
            let _ = io::stderr().write_all(line.as_bytes());
        }
    }

    /// Hang up on every member and end the runs of the program, as [`clear`](Self::clear)
    /// says.
    fn hang_up(&mut self) -> io::Result<Option<Box<str>>> {
        self.cleared = true;
        self.meeting = None;
        self.lifelines.dismiss();
        self.trace.say(format_args!("its members are hung up on"));
        // A member that was there is told to leave, and leaves with a status that is the
        // launcher's doing, itself or through whatever started it.
        let dismissed = |known: &Known| known.dismissed;
        if self.lifelines.watch().members.iter().flatten().any(dismissed) {
            self.starts.look()?;
            self.starts.ending();
        }
        let hung_up = Instant::now();
        let (mut asked, mut killed) = (false, false);
        loop {
            self.heed();
            self.starts.look()?;
            // A thread of the lifelines that ended over an error of its own let go of every
            // member with it. They leave, nothing more is seen of them, and the error is
            // what the launcher has to say.
            let blind = self.lifelines.ended();
            let here = |(slot, known): (usize, &Option<Known>)| {
                let Known {
                    process, host, address, ..
                } = known.as_ref().filter(|known| known.here() && !blind)?;
                Some(format!("slot {slot}, process {process} on {host} at {address},"))
            };
            let mut watch = self.lifelines.watch();
            let here: Vec<String> = watch.members.iter().enumerate().filter_map(here).collect();
            if here.is_empty() && !self.starts.running() {
                let on_its_own = || io::Error::other("the thread that keeps the lifelines of a gang ended on its own");
                let error = watch.error.take();
                drop(watch);
                // The member that went last may have been seen gone since the gang was heeded.
                self.heed();
                return match error {
                    Some(error) => Err(error),
                    None if blind => Err(on_its_own()),
                    None => Ok(None),
                };
            }
            drop(watch);
            let waited = hung_up.elapsed();
            if waited >= LEAVE && !asked {
                asked = true;
                self.starts.ask();
            }
            if waited >= LEAVE + TERM && !killed {
                killed = true;
                self.starts.kill();
            }
            if waited >= REAP {
                self.heed();
                self.starts.gone()?;
                if let Some(error) = self.lifelines.watch().error.take() {
                    return Err(error);
                }
                let unseen = format!("{} not seen gone {REAP:?} after the launcher hung up", here.join(" "));
                if !here.is_empty() {
                    self.trace.say(format_args!("{unseen}"));
                }
                return Ok((!here.is_empty()).then(|| unseen.into()));
            }
            thread::sleep(TICK);
        }
    }
}

impl Drop for Running {
    fn drop(&mut self) {
        // The launcher is leaving over an error of its own if the gang is still here.
        if !self.cleared {
            let _ = self.clear();
        }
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

/// One run of the program.
struct Start {
    child: Child,
    /// How the run left, once it has.
    left: Option<ExitStatus>,
    /// The launcher asked it to end or killed it before it was seen to have left: how it
    /// left says nothing about the gang.
    ended: bool,
}

impl Start {
    /// Whether this run is itself the member `known`: the process the member said it is, on
    /// this host, which is `host`.
    fn is(&self, host: &str, known: &Known) -> bool {
        *known.host == *host && known.process == self.child.id()
    }
}

/// The runs of the program for one gang incarnation. Whichever way the launcher leaves, it
/// has killed each of them, and none outlives it that a kill ends within the wait for it.
struct Starts {
    /// The name of this host.
    host: Box<str>,
    runs: Vec<Start>,
    /// The kills that failed, by run.
    unkilled: Vec<(usize, io::Error)>,
    trace: Trace,
}

impl Starts {
    /// Note the runs that have left since the last look.
    fn look(&mut self) -> io::Result<()> {
        for (run, start) in (0..).zip(&mut self.runs) {
            if start.left.is_some() {
                continue;
            }
            start.left = start.child.try_wait()?;
            if let Some(status) = start.left {
                let run: usize = run;
                self.trace
                    .say(format_args!("run {run} of its program left with {status}"));
            }
        }
        Ok(())
    }

    /// Whether a run has not left.
    fn running(&self) -> bool {
        self.runs.iter().any(|start| start.left.is_none())
    }

    /// How the run left that is itself the member `known`, once it has left on its own.
    fn status(&self, known: &Known) -> Option<ExitStatus> {
        let own = self.runs.iter().find(|start| start.is(&self.host, known))?;
        own.left.filter(|_| !own.ended)
    }

    /// The runs that left badly on their own.
    fn left_badly(&self) -> impl Iterator<Item = (&Start, ExitStatus)> + '_ {
        self.runs.iter().filter_map(|start| {
            let status = start.left.filter(|status| !status.success() && !start.ended)?;
            Some((start, status))
        })
    }

    /// The launcher is ending the runs that have not left: how they leave from here on says
    /// nothing about the gang.
    fn ending(&mut self) {
        for start in self.runs.iter_mut().filter(|start| start.left.is_none()) {
            start.ended = true;
        }
    }

    /// Ask every run that has not left to end.
    fn ask(&mut self) {
        for (run, start) in (0..).zip(&mut self.runs) {
            if start.left.is_some() {
                continue;
            }
            let run: usize = run;
            self.trace.say(format_args!("run {run} of its program is asked to end"));
            start.ended = true;
            // SAFETY: a signal to a child of this process that it has not waited for, so the
            // number still names that child.
            #[cfg(unix)]
            unsafe {
                libc::kill(start.child.id() as libc::pid_t, libc::SIGTERM)
            };
        }
    }

    /// Kill every run that has not left.
    fn kill(&mut self) {
        for (run, start) in self.runs.iter_mut().enumerate() {
            if start.left.is_some() {
                continue;
            }
            self.trace.say(format_args!("run {run} of its program is killed"));
            start.ended = true;
            if let Err(error) = start.child.kill() {
                self.unkilled.push((run, error));
            }
        }
    }

    /// Every run has left, or the first that has not is the error: one that could not be
    /// killed says more than one that was and lingers. Nothing more is tried on either.
    fn gone(&mut self) -> io::Result<()> {
        let mut here = (0..).zip(&self.runs).filter(|(_, start)| start.left.is_none());
        let Some((lingers, _)) = here.next() else {
            return Ok(());
        };
        let unkilled = |run: usize| self.unkilled.iter().find(|(of, _)| *of == run);
        let error = match unkilled(lingers).or_else(|| here.find_map(|(run, _)| unkilled(run))) {
            Some((run, error)) => io::Error::new(
                error.kind(),
                format!("run {run} of the program could not be killed: {error}"),
            ),
            None => {
                let lingers = format!("run {lingers} of the program was killed and is not gone after {REAP:?}");
                io::Error::new(io::ErrorKind::TimedOut, lingers)
            }
        };
        // Another wait would not end what this one did not.
        self.runs.clear();
        Err(error)
    }
}

impl Drop for Starts {
    fn drop(&mut self) {
        // The launcher is leaving over an error of its own if a run is still here.
        self.kill();
        let gone = Instant::now() + REAP;
        while self.look().is_ok() && self.running() && Instant::now() < gone {
            thread::sleep(TICK);
        }
    }
}
