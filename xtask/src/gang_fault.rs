//! Hurts one gang from outside and times how it ends, beside what the guide says that fault
//! must come to: `docs/src/runtime/gangs.md`, "What ends a gang".
//!
//! The launcher, the members and whatever starts them are real processes, and the harness is
//! no part of the gang. It knows what anyone standing beside the job knows: the launcher's
//! status, what everyone wrote, and which processes are there.

use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use clap::{
    Args,
    ValueEnum,
};
use std::{
    env,
    fs,
    io::{
        BufRead,
        BufReader,
        Read,
    },
    path::{
        Path,
        PathBuf,
    },
    process::{
        Child,
        Command,
        ExitStatus,
        Stdio,
    },
    sync::{
        Arc,
        Mutex,
        PoisonError,
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

/// The member that is hurt. In two namespaces it is the one that shares none with the
/// launcher.
const HURT: usize = 1;
/// The bytes a member sends each of its peers in one round, as `gang_paces` has it.
const BLOCK: u64 = 1024;
/// The rounds of a gang that is left alone, and of one that is hurt: the second would run for
/// a minute.
const ROUNDS: u64 = 20;
const ROUNDS_HURT: u64 = 600;
/// How long a gang has run when it is hurt.
const WARM: Duration = Duration::from_millis(500);
/// How long the members have to meet: a place that does not work fails soon.
const MEET: Duration = Duration::from_secs(20);
/// How long the members of the control have to meet, which they never do.
const MEET_NEVER: Duration = Duration::from_secs(3);

/// The guide's failure budget is the time to see the fault, [`OTHERS`] for the other members
/// to end on their own, and [`GONE`] for every member to be gone once the launcher has hung
/// up.
const OTHERS: Duration = Duration::from_secs(2);
const GONE: Duration = Duration::from_secs(5);
/// A member that is stopped or cut off is seen after this long, and so is a launcher by its
/// members.
const SILENT: Duration = Duration::from_secs(2);
/// A launcher that is killed is seen by each member after this long.
const HUNG_UP: Duration = Duration::from_millis(100);
/// What a row may take over its budget: the signs of life are a tenth of a second apart, the
/// launcher looks for them twenty times a second, and a process takes a moment to be gone.
const SLACK: Duration = Duration::from_millis(500);
/// How long the harness waits past a budget before it gives the row up.
const PATIENCE: Duration = Duration::from_secs(10);
/// How long the processes around the members have to go once the job has ended.
const STRAGGLE: Duration = Duration::from_secs(2);

/// The network the two namespaces share, and the address of each.
const NETWORK: &str = "10.80.0.0/24";
const ADDRESSES: [&str; 2] = ["10.80.0.1", "10.80.0.2"];
/// What the name of a namespace of the harness starts with. The process that made it follows.
const OWN: &str = "gangfault-";

#[derive(Args, Debug)]
pub struct Options {
    /// Where the members run.
    #[arg(value_enum)]
    place: Place,
    /// What is done to the gang. Without one, every fault the place has, in turn.
    #[arg(value_enum)]
    fault: Option<Fault>,
    /// What starts the members [host: launcher, netns: run].
    #[arg(long, value_enum)]
    started_by: Option<Starter>,
    /// Print what the launcher and the members wrote for every row, not only for one that
    /// failed.
    #[arg(long)]
    verbose: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Place {
    /// Every process on this host, over its loopback.
    Host,
    /// The launcher and one member in one network namespace, the other member in a second,
    /// and a virtual pair between them. Takes `sudo` without a password and `ip`.
    Netns,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Fault {
    /// Nothing: the gang runs to its end, and its record shows that one gang ran.
    #[value(name = "none")]
    Unhurt,
    /// A member is killed.
    KillMember,
    /// A member is stopped, and stays stopped.
    StopMember,
    /// The launcher is killed, after a member was stopped where the launcher started them.
    KillLauncher,
    /// The launcher is stopped alone, and continued once its members are gone.
    StopLauncher,
    /// The link of the second namespace is taken down.
    CutLink,
    /// The link of the second namespace is taken down and every process in it is killed.
    KillNode,
}

impl Fault {
    /// Whether the fault can be done in `place`.
    fn fits(self, place: Place) -> bool {
        place == Place::Netns || !matches!(self, Self::CutLink | Self::KillNode)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, ValueEnum)]
enum Starter {
    /// The launcher runs the member once per slot.
    Launcher,
    /// The launcher runs one shell, and the shell starts every member.
    Run,
}

/// The word a value is named by on the command line.
fn word<T: ValueEnum>(value: T) -> String {
    let named = value.to_possible_value();
    named.map(|named| named.get_name().to_owned()).unwrap_or_default()
}

pub fn run(root: &Path, options: Options) -> Result<()> {
    ensure!(
        cfg!(target_os = "linux"),
        "gang-fault finds processes in /proc and makes network namespaces with `ip`: it runs on Linux"
    );
    let Options {
        place,
        fault,
        started_by,
        verbose,
    } = options;
    let starter = started_by.unwrap_or(match place {
        Place::Host => Starter::Launcher,
        Place::Netns => Starter::Run,
    });
    ensure!(
        place == Place::Host || starter == Starter::Run,
        "a launcher starts no process in another network namespace: the place netns takes --started-by run"
    );
    let faults: Vec<Fault> = match fault {
        Some(fault) => {
            ensure!(
                fault.fits(place),
                "{} takes two namespaces: the place netns",
                word(fault)
            );
            vec![fault]
        }
        None => {
            let all = Fault::value_variants().iter().copied();
            all.filter(|fault| fault.fits(place)).collect()
        }
    };
    let (gang, member) = build(root)?;
    let namespaces = match place {
        Place::Host => None,
        Place::Netns => Some(Namespaces::make()?),
    };
    let harness = Harness {
        gang,
        member,
        place,
        starter,
        namespaces,
        user: user()?,
        verbose,
    };
    let mut failed = Vec::new();
    for fault in faults {
        if !harness.row(fault)? {
            failed.push(word(fault));
        }
    }
    ensure!(
        failed.is_empty(),
        "the gang did not end as the guide says it does under: {}",
        failed.join(", ")
    );
    Ok(())
}

/// Build the launcher and the member the harness hurts, and say where they are.
fn build(root: &Path) -> Result<(String, String)> {
    let mut cargo = Command::new(super::tool("CARGO", "cargo"));
    cargo
        .current_dir(root)
        .args(["build", "--locked", "--package", "clumsy-runtime"]);
    cargo.args(["--bin", "clumsy-gang", "--example", "gang_paces"]);
    let status = cargo.status().context("cargo did not run")?;
    ensure!(status.success(), "the launcher and its member did not build");
    let target = env::var_os("CARGO_TARGET_DIR").map_or_else(|| "target".into(), PathBuf::from);
    let built = |file: &str| {
        let path = root.join(&target).join("debug").join(file);
        ensure!(path.is_file(), "{} was built and is not there", path.display());
        let text = path.to_str().map(str::to_owned);
        text.with_context(|| format!("{} is not text", path.display()))
    };
    Ok((built("clumsy-gang")?, built("examples/gang_paces")?))
}

/// The number of the user this process runs as, which a process in a namespace runs as too.
fn user() -> Result<String> {
    let status = fs::read_to_string("/proc/self/status").context("/proc/self/status does not read")?;
    let own = status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:")?.split_whitespace().next());
    own.map(str::to_owned).context("/proc/self/status names no user")
}

/// Run `words` as root and give what it wrote.
fn sudo(words: &[&str]) -> Result<String> {
    let output = Command::new("sudo").arg("-n").args(words).output();
    let output = output.context("`sudo` did not run")?;
    ensure!(
        output.status.success(),
        "sudo {}: {}",
        words.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Send the signal `name` to `processes`, as root when one of them is not this user's.
fn signal(as_root: bool, name: &str, processes: &[u32]) -> Result<()> {
    if processes.is_empty() {
        return Ok(());
    }
    let mut shell = Command::new(if as_root { "sudo" } else { "sh" });
    if as_root {
        shell.args(["-n", "sh"]);
    }
    shell.args(["-c", "kill -s \"$0\" \"$@\"", name]);
    shell.args(processes.iter().map(u32::to_string));
    let output = shell.output().context("the shell that sends a signal did not run")?;
    ensure!(
        output.status.success(),
        "signal {name} to {processes:?}: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(())
}

/// Two network namespaces of this harness and the virtual pair between them. The first has
/// the launcher and slot 0, the second slot 1. Both see the same files and the same
/// processes, so what was built here runs in either.
struct Namespaces {
    names: [String; 2],
}

impl Namespaces {
    /// The device of the pair in each namespace.
    const DEVICES: [&str; 2] = ["fault0", "fault1"];

    fn make() -> Result<Self> {
        sudo(&["true"]).context("two network namespaces take `sudo` without a password")?;
        let listed = Command::new("ip").args(["netns", "list"]).output();
        let listed = listed.context("two network namespaces take the `ip` command of iproute2")?;
        // A harness that was killed left its namespaces, and whatever it had stopped in them.
        for line in String::from_utf8_lossy(&listed.stdout).lines() {
            let name = line.split_whitespace().next().unwrap_or_default();
            if maker(name).is_some_and(|maker| !harness(maker)) {
                remove(name);
            }
        }
        let own = std::process::id();
        let made = Self {
            names: [0, 1].map(|side| format!("{OWN}{own}-{side}")),
        };
        let [first, second] = &made.names;
        let [here, there] = Self::DEVICES;
        sudo(&["ip", "netns", "add", first])?;
        sudo(&["ip", "netns", "add", second])?;
        sudo(&[
            "ip", "link", "add", here, "netns", first, "type", "veth", "peer", "name", there, "netns", second,
        ])?;
        for ((name, device), address) in made.names.iter().zip(Self::DEVICES).zip(ADDRESSES) {
            let prefix = NETWORK.split_once('/').map_or("24", |(_, prefix)| prefix);
            sudo(&["ip", "-n", name, "link", "set", "lo", "up"])?;
            sudo(&[
                "ip",
                "-n",
                name,
                "addr",
                "add",
                &format!("{address}/{prefix}"),
                "dev",
                device,
            ])?;
            sudo(&["ip", "-n", name, "link", "set", device, "up"])?;
        }
        Ok(made)
    }

    /// The words that run what follows them in the namespace `side`, as `user`.
    fn enter(&self, side: usize, user: &str) -> Vec<String> {
        let words = [
            "sudo",
            "-n",
            "ip",
            "netns",
            "exec",
            &self.names[side],
            "sudo",
            "-n",
            "-u",
        ];
        let mut words: Vec<String> = words.map(str::to_owned).into();
        words.extend([format!("#{user}"), "--".to_owned()]);
        words
    }

    /// Take the link of the second namespace down, or put it up again.
    fn link(&self, up: bool) -> Result<()> {
        let state = if up { "up" } else { "down" };
        sudo(&["ip", "-n", &self.names[HURT], "link", "set", Self::DEVICES[HURT], state])?;
        Ok(())
    }

    /// Kill every process in the second namespace, which has at least the member.
    fn kill(&self) -> Result<()> {
        let name = &self.names[HURT];
        let processes = inside(name)?;
        ensure!(!processes.is_empty(), "no process is in the namespace {name}");
        signal(true, "KILL", &processes)
    }
}

impl Drop for Namespaces {
    fn drop(&mut self) {
        for name in &self.names {
            remove(name);
        }
    }
}

/// The process that made the namespace `name`, when a harness made it.
fn maker(name: &str) -> Option<u32> {
    let (maker, side) = name.strip_prefix(OWN)?.split_once('-')?;
    matches!(side, "0" | "1").then(|| maker.parse().ok())?
}

/// Whether the process `id` is a harness that runs.
fn harness(id: u32) -> bool {
    Process::read(id).is_some_and(|(process, _)| process.name == "xtask")
}

/// The processes in the namespace `name`.
fn inside(name: &str) -> Result<Vec<u32>> {
    let listed = sudo(&["ip", "netns", "pids", name])?;
    Ok(listed.lines().filter_map(|line| line.trim().parse().ok()).collect())
}

/// Remove the namespace `name` with whatever is in it. A namespace that is gone already
/// takes nothing with it.
fn remove(name: &str) {
    let _ = signal(true, "KILL", &inside(name).unwrap_or_default());
    let _ = sudo(&["ip", "netns", "del", name]);
}

/// A process as `/proc` shows it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Process {
    id: u32,
    parent: u32,
    /// When it started, in ticks since the host did: with it the number names one process.
    started: u64,
    name: String,
}

impl Process {
    /// The process `id` and its state, when there is one.
    fn read(id: u32) -> Option<(Self, char)> {
        Self::parse(id, &fs::read_to_string(format!("/proc/{id}/stat")).ok()?)
    }

    /// Read `stat`, the line `/proc/ID/stat` holds: the name is in brackets and may itself
    /// hold brackets and spaces, and the fields after it are counted from the state, the
    /// third.
    fn parse(id: u32, stat: &str) -> Option<(Self, char)> {
        let (head, tail) = stat.rsplit_once(") ")?;
        let name = head.split_once(" (")?.1.to_owned();
        let mut fields = tail.split(' ');
        let state = fields.next()?.chars().next()?;
        let parent = fields.next()?.parse().ok()?;
        // The parent is the fourth field and the start the twenty-second.
        let started = fields.nth(17)?.parse().ok()?;
        let process = Self {
            id,
            parent,
            started,
            name,
        };
        Some((process, state))
    }

    /// Whether the process is still there. One that has ended and waits to be reaped holds
    /// nothing and is gone.
    fn here(&self) -> bool {
        Self::read(self.id).is_some_and(|(now, state)| now.started == self.started && !matches!(state, 'Z' | 'X'))
    }
}

/// `root` and every process under it.
fn below(root: u32) -> Vec<Process> {
    let entries = fs::read_dir("/proc").into_iter().flatten().flatten();
    let ids = entries.filter_map(|entry| entry.file_name().to_str()?.parse().ok());
    let all: Vec<Process> = ids.filter_map(|id| Some(Process::read(id)?.0)).collect();
    let mut tree: Vec<Process> = all.iter().filter(|process| process.id == root).cloned().collect();
    let mut next = 0;
    while let Some(parent) = tree.get(next).map(|process| process.id) {
        tree.extend(all.iter().filter(|process| process.parent == parent).cloned());
        next += 1;
    }
    tree
}

/// The member a line of `gang_paces` is from, by slot and process, when it is the line a
/// member writes as its gang starts.
fn started(line: &str) -> Option<(usize, u32)> {
    let (slot, rest) = line.strip_prefix("slot ")?.split_once(" is process ")?;
    let (process, _) = rest.split_once(" and runs ")?;
    Some((slot.parse().ok()?, process.parse().ok()?))
}

/// What the launcher and the members write, line by line, as it comes.
#[derive(Clone, Default)]
struct Told(Arc<Mutex<Vec<(bool, String)>>>);

impl Told {
    /// Take the lines of `from`, which is standard error when `error` says so.
    fn listen(&self, from: impl Read + Send + 'static, error: bool) {
        let told = self.clone();
        // The thread ends with the last process that holds the other end.
        thread::spawn(move || {
            for line in BufReader::new(from).split(b'\n') {
                let Ok(line) = line else { break };
                let line = String::from_utf8_lossy(&line).into_owned();
                told.0
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .push((error, line));
            }
        });
    }

    /// The lines so far, of standard error or of standard output.
    fn lines(&self, error: bool) -> Vec<String> {
        let told = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let of = told.iter().filter(|(of, _)| *of == error);
        of.map(|(_, line)| line.clone()).collect()
    }

    /// Wait until nothing more comes for a moment: what a process wrote before it ended is
    /// here then.
    fn settle(&self) {
        let count = || self.0.lock().unwrap_or_else(PoisonError::into_inner).len();
        let mut last = count();
        for _ in 0..20 {
            thread::sleep(Duration::from_millis(50));
            let now = count();
            if now == core::mem::replace(&mut last, now) {
                break;
            }
        }
    }

    fn print(&self) {
        for (error, line) in &*self.0.lock().unwrap_or_else(PoisonError::into_inner) {
            println!("        {} {line}", if *error { "err|" } else { "out|" });
        }
    }
}

/// One launcher with everything under it.
struct Job {
    root: Child,
    told: Told,
    /// Every process of the job, as it was when the job was last looked at.
    tree: Vec<Process>,
    /// Some of them are root's: the ones `sudo` puts between a namespace and its process.
    as_root: bool,
}

impl Job {
    /// Wait until `done`, looking again every few milliseconds, and say when it was.
    fn wait<T>(
        &mut self,
        what: &str,
        within: Duration,
        mut done: impl FnMut(&mut Self) -> Result<Option<T>>,
    ) -> Result<(T, Instant)> {
        let from = Instant::now();
        loop {
            if let Some(done) = done(self)? {
                return Ok((done, Instant::now()));
            }
            if from.elapsed() > within {
                self.told.print();
                bail!("{what} within {within:?}");
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    /// The process of each member, by slot, once both have said that the gang started.
    fn members(&mut self) -> Result<[u32; 2]> {
        let both = |job: &mut Self| {
            let lines = job.told.lines(false);
            let of = |slot: usize| {
                lines
                    .iter()
                    .filter_map(|line| started(line))
                    .find(|(of, _)| *of == slot)
            };
            if let (Some((_, first)), Some((_, second))) = (of(0), of(1)) {
                return Ok(Some([first, second]));
            }
            if let Some(status) = job.root.try_wait()? {
                job.told.settle();
                job.told.print();
                bail!("the launcher left with {status} before its gang started");
            }
            Ok(None)
        };
        Ok(self.wait("the gang did not start", MEET + PATIENCE, both)?.0)
    }

    /// Look at the job: every process it has now is one of its own from here on.
    fn look(&mut self) {
        self.tree = below(self.root.id());
    }

    /// The launcher itself, which is under what entered its namespace when there is one.
    fn launcher(&self) -> Result<u32> {
        let launcher = self.tree.iter().find(|process| process.name == "clumsy-gang");
        launcher.map(|process| process.id).context("the job has no launcher")
    }

    /// `process` and what is above it in the job, up to the launcher when it is under one.
    fn chain(&self, process: u32) -> Vec<u32> {
        let mut chain = vec![process];
        let of = |id: u32| self.tree.iter().find(|process| process.id == id);
        while let Some(above) = chain.last().and_then(|last| of(of(*last)?.parent)) {
            if above.name == "clumsy-gang" {
                break;
            }
            chain.push(above.id);
        }
        chain
    }

    fn signal(&self, name: &str, processes: &[u32]) -> Result<()> {
        signal(self.as_root, name, processes)
    }

    /// How the top of the job left, and when it was seen to.
    fn ended(&mut self, within: Duration) -> Result<(ExitStatus, Instant)> {
        let ended = self.wait("the launcher did not end", within, |job| Ok(job.root.try_wait()?))?;
        self.told.settle();
        Ok(ended)
    }

    /// When none of `processes` is there any more.
    fn gone(&mut self, what: &str, processes: &[u32], within: Duration) -> Result<Instant> {
        let gone = |job: &mut Self| {
            // The top of the job is reaped by whoever waits for it, which is the harness.
            job.root.try_wait()?;
            let here = |process: &&Process| processes.contains(&process.id) && process.here();
            Ok(job.tree.iter().find(here).is_none().then_some(()))
        };
        Ok(self.wait(what, within, gone)?.1)
    }

    /// Every process of the job, as numbers.
    fn all(&self) -> Vec<u32> {
        self.tree.iter().map(|process| process.id).collect()
    }

    /// The processes of the job that are still there after [`STRAGGLE`], or as soon as none
    /// is left other than `but`.
    fn left(&mut self, but: &[u32]) -> Vec<Process> {
        let others: Vec<u32> = self.all().into_iter().filter(|id| !but.contains(id)).collect();
        // Running out of time is an answer here, and what is left says the rest.
        let _ = self.root.try_wait();
        let until = Instant::now() + STRAGGLE;
        let here = |job: &Self, of: &[u32]| -> Vec<Process> {
            let here = |process: &&Process| of.contains(&process.id) && process.here();
            job.tree.iter().filter(here).cloned().collect()
        };
        while !here(self, &others).is_empty() && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
        let all = self.all();
        here(self, &all)
    }

    /// The last thing the launcher said of how its job ended.
    fn cause(&self) -> String {
        let lines = self.told.lines(true);
        let said = lines.iter().rev().find(|line| line.starts_with("clumsy-gang: "));
        said.cloned().unwrap_or_default()
    }

    /// The launcher's record: what it says of each slot.
    fn record(&self) -> Vec<(usize, String)> {
        let lines = self.told.lines(true);
        let of = |line: &String| {
            let (_, of) = line.split_once("clumsy gang: record of ")?.1.split_once(": slot ")?;
            let (slot, said) = of.split_once(' ')?;
            Some((slot.parse().ok()?, said.to_owned()))
        };
        lines.iter().filter_map(of).collect()
    }

    /// How many lines of the members' say `what`.
    fn said(&self, what: &str) -> usize {
        let lines = self.told.lines(true);
        lines
            .iter()
            .filter(|line| line.starts_with("clumsy gang: slot ") && line.contains(what))
            .count()
    }
}

impl Drop for Job {
    fn drop(&mut self) {
        // Whatever the row left is ended here, stopped or not, so no row leaves a process to
        // the next.
        // A top that was waited for has given its number back, and the host may have handed
        // it to another process since.
        let mut all = match self.root.try_wait() {
            Ok(None) => below(self.root.id()),
            _ => Vec::new(),
        };
        all.append(&mut self.tree);
        let here: Vec<u32> = all
            .iter()
            .filter(|process| process.here())
            .map(|process| process.id)
            .collect();
        let _ = signal(self.as_root, "KILL", &here);
        let until = Instant::now() + STRAGGLE;
        while matches!(self.root.try_wait(), Ok(None)) && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
    }
}

/// What a row found, check by check.
#[derive(Default)]
struct Found {
    checks: Vec<(String, bool)>,
}

impl Found {
    fn check(&mut self, what: impl Into<String>, holds: bool) {
        self.checks.push((what.into(), holds));
    }

    /// That `took` is within `budget`, which the guide gives for `what`.
    fn within(&mut self, what: &str, took: Duration, budget: Duration) {
        let holds = took <= budget + SLACK;
        // A time over its budget that still holds is said to be.
        let over = match holds && took > budget {
            true => format!(", which a row may be over by {:.1} s", SLACK.as_secs_f64()),
            false => String::new(),
        };
        let said = format!(
            "{what} {:.2} s after the fault, and the guide gives it {:.1} s{over}",
            took.as_secs_f64(),
            budget.as_secs_f64()
        );
        self.check(said, holds);
    }
}

struct Harness {
    gang: String,
    member: String,
    place: Place,
    starter: Starter,
    namespaces: Option<Namespaces>,
    user: String,
    verbose: bool,
}

impl Harness {
    /// What the one shell runs that starts every member: slot 0 beside it, and slot 1 where
    /// the place has it. A member that is not `invited` is started without the invitation,
    /// as a carrier that drops the environment starts it.
    fn script(&self, invited: bool) -> String {
        let quoted = |words: Vec<String>| {
            let quoted: Vec<String> = words.iter().map(|word| format!("'{word}'")).collect();
            quoted.join(" ")
        };
        let other = match (&self.namespaces, invited) {
            (None, true) => "CLUMSY_SLOT=1 \"$@\"".to_owned(),
            (None, false) => "(unset CLUMSY_INVITATION; \"$@\")".to_owned(),
            // `sudo` hands on no environment: what the member gets is named.
            (Some(namespaces), true) => format!(
                "{} env CLUMSY_INVITATION=\"$CLUMSY_INVITATION\" CLUMSY_SLOT=1 \"$@\"",
                quoted(namespaces.enter(HURT, &self.user))
            ),
            (Some(namespaces), false) => format!("{} \"$@\"", quoted(namespaces.enter(HURT, &self.user))),
        };
        format!("CLUMSY_SLOT=0 \"$@\" & {other}; wait")
    }

    /// Start a launcher for a gang of two that runs `rounds` rounds.
    fn start(&self, rounds: u64, meet: Duration, invited: bool) -> Result<Job> {
        let mut words = match &self.namespaces {
            Some(namespaces) => namespaces.enter(0, &self.user),
            None => Vec::new(),
        };
        let own = |words: &[&str]| words.iter().map(|word| (*word).to_owned()).collect::<Vec<_>>();
        words.push(self.gang.clone());
        words.extend(own(&["--slots", "2", "--record", "--rendezvous-deadline-ms"]));
        words.push(meet.as_millis().to_string());
        words.extend(own(&[
            "--setting",
            &format!("rounds={rounds}"),
            "--setting",
            "pause-ms=100",
        ]));
        if self.namespaces.is_some() {
            words.extend(own(&["--fabric", NETWORK]));
        }
        match self.starter {
            Starter::Launcher => words.extend(own(&["--", &self.member])),
            Starter::Run => {
                let script = self.script(invited);
                words.extend(own(&["--starts", "1", "--", "sh", "-c", &script, "sh", &self.member]));
            }
        }
        let mut launcher = Command::new(&words[0]);
        launcher.args(&words[1..]).stdin(Stdio::null());
        launcher.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut root = launcher.spawn().context("the launcher did not start")?;
        let told = Told::default();
        told.listen(
            root.stdout.take().context("the launcher has no standard output")?,
            false,
        );
        told.listen(root.stderr.take().context("the launcher has no standard error")?, true);
        let tree = below(root.id());
        Ok(Job {
            root,
            told,
            tree,
            as_root: self.namespaces.is_some(),
        })
    }

    /// Run one gang, do `fault` to it, and say whether it ended as the guide says it does.
    fn row(&self, fault: Fault) -> Result<bool> {
        let by = match self.starter {
            Starter::Launcher => "the launcher",
            Starter::Run => "one run of a shell",
        };
        println!("{} {}: a gang of two, started by {by}", word(self.place), word(fault));
        if let Some(namespaces) = &self.namespaces {
            namespaces.link(true)?;
        }
        let rounds = if fault == Fault::Unhurt { ROUNDS } else { ROUNDS_HURT };
        let mut job = self.start(rounds, MEET, true)?;
        let members = job.members()?;
        let hurt = members[HURT];
        let mut found = Found::default();
        if fault != Fault::Unhurt {
            thread::sleep(WARM);
        }
        job.look();
        let launcher = job.launcher()?;
        let known = |member: &u32| job.tree.iter().any(|process| process.id == *member);
        ensure!(
            members.iter().all(known),
            "a member said it is a process the job does not have"
        );
        let run_started = self.starter == Starter::Run;
        match fault {
            Fault::Unhurt => {
                let (status, _) = job.ended(MEET + PATIENCE)?;
                found.check(
                    format!("the launcher left with status 0 ({status})"),
                    status.code() == Some(0),
                );
                self.one_gang(&job, rounds, &mut found);
                found.check("every process is gone", job.left(&[]).is_empty());
            }
            Fault::KillMember | Fault::StopMember | Fault::CutLink | Fault::KillNode => {
                // What the launcher has to leave with and to say, what its record has to say
                // of the member that was hurt, and how long it has to see the fault.
                let (status, says, recorded, seen): (i32, &[&str], &str, Duration) = match fault {
                    Fault::KillMember if run_started => (
                        1,
                        &["slot 1 left without a word"],
                        "left without a word",
                        Duration::ZERO,
                    ),
                    Fault::KillMember => (
                        1,
                        &["slot 1 left with signal: 9 (SIGKILL)"],
                        "left without a word",
                        Duration::ZERO,
                    ),
                    // The launcher ends a run of its own, and so a member that is one.
                    Fault::StopMember if !run_started => {
                        (1, &["slot 1 has been silent for 2s"], "was hung up on", SILENT)
                    }
                    // A member it did not start, or cannot reach, it can only name.
                    _ => (
                        75,
                        &["slot 1 has been silent for 2s", "not seen gone"],
                        "was not seen gone",
                        SILENT,
                    ),
                };
                let hurt_at = Instant::now();
                match fault {
                    Fault::KillMember => job.signal("KILL", &[hurt])?,
                    Fault::StopMember => job.signal("STOP", &[hurt])?,
                    _ => self
                        .namespaces
                        .as_ref()
                        .context("the fault takes two namespaces")?
                        .link(false)?,
                }
                if fault == Fault::KillNode {
                    self.namespaces
                        .as_ref()
                        .context("the fault takes two namespaces")?
                        .kill()?;
                }
                let budget = seen + OTHERS + GONE;
                let (left, ended_at) = job.ended(budget + PATIENCE)?;
                let took = ended_at.duration_since(hurt_at);
                found.check(
                    format!("the launcher left with status {status} ({left})"),
                    left.code() == Some(status),
                );
                let cause = job.cause();
                for say in says {
                    found.check(format!("its cause says `{say}`"), cause.contains(say));
                }
                found.within("the launcher left", took, budget);
                let record = job.record();
                let of_hurt = record.iter().find(|(slot, _)| *slot == HURT);
                let of_hurt = of_hurt.map(|(_, said)| said.as_str()).unwrap_or_default();
                found.check(
                    format!("its record says slot 1 `{recorded}`"),
                    of_hurt.ends_with(recorded),
                );
                // A stopped member nobody could end is still there, with whatever stands
                // between it and the shell. The shell is the launcher's own run, the last of
                // the chain, and has to be gone. Continued, the member finds its launcher gone.
                let stays = fault == Fault::StopMember && run_started;
                let mut stopped = if stays { job.chain(hurt) } else { Vec::new() };
                stopped.pop();
                let left = job.left(&stopped);
                let others = left.iter().filter(|process| !stopped.contains(&process.id));
                let others: Vec<String> = others
                    .map(|process| format!("{} {}", process.name, process.id))
                    .collect();
                let but = match &*others {
                    [] => String::new(),
                    others => format!(", but for {}", others.join(", ")),
                };
                if stays {
                    found.check(
                        "the stopped member is still there",
                        left.iter().any(|process| process.id == hurt),
                    );
                    found.check(format!("nothing else is there{but}"), others.is_empty());
                    let stopped: Vec<u32> = left.iter().map(|process| process.id).collect();
                    let continued_at = Instant::now();
                    job.signal("CONT", &stopped)?;
                    // The launcher told it to go before it hung up, so it goes without a line.
                    let after = job.gone("the continued member did not leave", &stopped, PATIENCE);
                    let later = after
                        .as_ref()
                        .map_or(f64::NAN, |gone_at| gone_at.duration_since(continued_at).as_secs_f64());
                    found.check(
                        format!("continued, it leaves on its own, {later:.2} s later"),
                        after.is_ok(),
                    );
                } else {
                    found.check(format!("every process is gone{but}"), others.is_empty());
                }
                if fault == Fault::KillNode {
                    // A member that was only cut off lives two seconds more and says so.
                    let said = job.said("slot 1 has not heard its launcher") == 0;
                    found.check("the member that was killed had no time for a line", said);
                }
                if matches!(fault, Fault::CutLink) {
                    let said = job.said("slot 1 has not heard its launcher for 2s and leaves") == 1;
                    found.check("the member that was cut off left on its own and says so", said);
                }
            }
            Fault::KillLauncher => {
                // A member that runs leaves a launcher that is gone by its lifeline. One that
                // is stopped runs nothing, and goes only when the host kills the launcher's
                // own runs with it: the row shows that where the launcher started the members.
                if !run_started {
                    job.signal("STOP", &[hurt])?;
                }
                let hurt_at = Instant::now();
                job.signal("KILL", &[launcher])?;
                let all = job.all();
                let gone_at = job.gone("the job did not go with its launcher", &all, PATIENCE)?;
                let took = gone_at.duration_since(hurt_at);
                job.told.settle();
                if run_started {
                    found.within("every process was gone", took, HUNG_UP);
                    let said = job.said(" lost its launcher and leaves");
                    found.check(format!("both members say they lost their launcher ({said})"), said == 2);
                } else {
                    // The guide gives the launcher's own runs no time at all. The stopped member
                    // decides the row, and the time is held to what any member has.
                    found.within("every process, a stopped member among them, was gone", took, HUNG_UP);
                }
            }
            Fault::StopLauncher => {
                let above = job.chain(launcher);
                let hurt_at = Instant::now();
                job.signal("STOP", &[launcher])?;
                let gone_at = job.gone(
                    "the members did not leave a stopped launcher",
                    &members,
                    SILENT + PATIENCE,
                )?;
                found.within("both members were gone", gone_at.duration_since(hurt_at), SILENT);
                job.told.settle();
                let said = job.said(" has not heard its launcher for 2s and leaves");
                // The first to leave closes its sessions, and its peer may end over that
                // before its own two seconds are up.
                found.check(
                    format!("a member says it has not heard its launcher ({said} of 2)"),
                    said >= 1,
                );
                let continued_at = Instant::now();
                job.signal("CONT", &above)?;
                let (status, ended_at) = job.ended(OTHERS + GONE + PATIENCE)?;
                let continued = format!(
                    "continued, the launcher left with status 1 ({status}), {:.2} s later",
                    ended_at.duration_since(continued_at).as_secs_f64()
                );
                found.check(continued, status.code() == Some(1));
                let cause = job.cause();
                for say in ["slot 0 left", "slot 1 left"] {
                    found.check(format!("its cause says `{say}`"), cause.contains(say));
                }
                found.check("every process is gone", job.left(&[]).is_empty());
            }
        }
        let mut passed = self.report(&job, &found);
        drop(job);
        if fault == Fault::Unhurt && run_started {
            passed &= self.uninvited()?;
        }
        Ok(passed)
    }

    /// The checks that one gang ran, and not two programs alone: each slot is on record once,
    /// as a process of its own that finished, and the bytes of every round went both ways.
    fn one_gang(&self, job: &Job, rounds: u64, found: &mut Found) {
        let record = job.record();
        found.check(
            format!("the record has two lines ({})", record.len()),
            record.len() == 2,
        );
        let process = |said: &str| {
            said.strip_prefix("was process ")?
                .split_once(' ')?
                .0
                .parse::<u32>()
                .ok()
        };
        let processes: Vec<u32> = record.iter().filter_map(|(_, said)| process(said)).collect();
        found.check("two processes", processes.len() == 2 && processes[0] != processes[1]);
        let bytes = rounds * BLOCK;
        let moved = format!("sent {bytes} bytes, received {bytes} bytes and finished");
        for slot in 0..2 {
            let said = record.iter().find(|(of, _)| *of == slot);
            let said = said.map(|(_, said)| said.as_str()).unwrap_or_default();
            found.check(format!("slot {slot} {moved}"), said.ends_with(&moved));
            if self.namespaces.is_some() {
                let from = format!(" at {}:", ADDRESSES[slot]);
                found.check(
                    format!("slot {slot} came from {}", ADDRESSES[slot]),
                    said.contains(&from),
                );
            }
        }
    }

    /// The control: the shell starts the second member without the invitation. That member
    /// runs alone and ends well, and the launcher has to say that no gang ran.
    fn uninvited(&self) -> Result<bool> {
        println!(
            "{} none, the control: the invitation is not handed on to slot 1",
            word(self.place)
        );
        let mut job = self.start(ROUNDS, MEET_NEVER, false)?;
        thread::sleep(WARM);
        job.look();
        let (status, _) = job.ended(MEET_NEVER + GONE + PATIENCE)?;
        let mut found = Found::default();
        found.check(
            format!("the launcher left with status 1 ({status})"),
            status.code() == Some(1),
        );
        let record = job.record();
        let untaken = record
            .iter()
            .any(|(slot, said)| *slot == HURT && said == "was not taken");
        found.check("its record says slot 1 `was not taken`", untaken);
        let alone = job
            .told
            .lines(false)
            .iter()
            .any(|line| line.starts_with("no launcher invited this process"));
        found.check("the program that was not invited says it is alone", alone);
        found.check("every process is gone", job.left(&[]).is_empty());
        Ok(self.report(&job, &found))
    }

    /// Print what a row found, and say whether every check held.
    fn report(&self, job: &Job, found: &Found) -> bool {
        let passed = found.checks.iter().all(|(_, holds)| *holds);
        for (what, holds) in &found.checks {
            println!("  {}  {what}", if *holds { "ok  " } else { "FAIL" });
        }
        if self.verbose || !passed {
            job.told.print();
        } else {
            let cause = job.cause();
            let record = job.record();
            let record = record.iter().map(|(slot, said)| format!("record: slot {slot} {said}"));
            for line in (!cause.is_empty()).then_some(cause).into_iter().chain(record) {
                println!("        {line}");
            }
        }
        passed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_process_is_read_from_its_stat_line() {
        let stat = "4242 (a (odd) name) S 17 4242 4242 0 -1 4194304 1 2 3 4 5 6 7 8 20 0 1 0 987654 1000 10 \
                    18446744073709551615";
        let (process, state) = Process::parse(4242, stat).unwrap();
        assert_eq!(state, 'S');
        assert_eq!(
            process,
            Process {
                id: 4242,
                parent: 17,
                started: 987_654,
                name: "a (odd) name".to_owned(),
            }
        );
        assert!(Process::parse(1, "1 (cut").is_none());
    }

    #[test]
    fn a_member_says_which_process_holds_its_slot() {
        assert_eq!(started("slot 1 is process 77 and runs 600 rounds"), Some((1, 77)));
        assert_eq!(started("slot 1 finished 600 rounds"), None);
    }

    #[test]
    fn a_namespace_names_the_harness_that_made_it() {
        assert_eq!(maker("gangfault-812-0"), Some(812));
        assert_eq!(maker("gangfault-812-1"), Some(812));
        assert_eq!(maker("gangfault-812-2"), None);
        assert_eq!(maker("gang-a"), None);
    }
}
