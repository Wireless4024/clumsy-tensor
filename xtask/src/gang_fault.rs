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

mod guests;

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
/// The two ends of the virtual pair, one in each namespace.
const PAIR: [&str; 2] = ["fault0", "fault1"];
/// The type of the filesystem a namespace is mounted from, as `stat` writes it in hex.
const NSFS: &str = "6e736673";
/// How long each end of a link has to see a carrier. A port takes a few seconds to agree
/// with the other end of its cable, and several times that when it has to try again: a 2.5
/// gigabit pair has been seen to take 8 s most times and 22 s at worst.
const CARRIER: Duration = Duration::from_secs(60);
/// How long Docker waits for whoever still holds the output of a process that has ended,
/// before it hands the status of that process on.
const HELD: Duration = Duration::from_secs(2);
/// The image the containers of the harness run: directories and links, and no file. What
/// runs in one is this machine's `/usr` and what was built here, which it has at [`BUILT`].
const IMAGE: &str = "clumsy-gang-fault-root";
const BUILT: &str = "/gang";
/// The launcher and the member the harness hurts, under where they were built.
const GANG: &str = "clumsy-gang";
const MEMBER: &str = "examples/gang_paces";
/// What the place slurm runs of Slurm and of munge, which signs what its daemons say.
const SLURM: [&str; 5] = [
    "/usr/sbin/munged",
    "/usr/sbin/slurmctld",
    "/usr/sbin/slurmd",
    "/usr/bin/srun",
    "/usr/bin/sinfo",
];
/// How long the two nodes of a cluster have to report to their controller.
const NODES: Duration = Duration::from_secs(60);
/// How long the controller of a cluster has to take a job off its queue once the `srun` that
/// asked for it is gone.
const QUEUED: Duration = Duration::from_secs(60);
/// Makes a container that has this machine's `/usr` and nothing else of it a node of a
/// cluster of two, and the first node its controller. Its words are the names of the two
/// nodes, the key they share, which of them this one is, and their two addresses.
///
/// A daemon of Slurm is started by its plain name: the packages that install it under
/// another name and link the plain one through `/etc/alternatives` are read by that name,
/// and a node daemon started by the other takes no job. A step is counted in a control group
/// under `system.slice`, which a container has to be given.
const NODE: &str = r#"set -e
umask 022
mkdir -p /etc/alternatives /etc/slurm /etc/munge /var/lib/munge /var/log/munge /run/munge
mkdir -p /var/log/slurm /var/spool/slurmd /var/spool/slurmctld /sys/fs/cgroup/system.slice
chmod 755 /etc /run /var /var/log /var/lib /var/spool
chmod 1777 /tmp
for daemon in slurmd slurmctld slurmstepd; do
    if [ -e "/usr/sbin/$daemon-wlm" ]; then ln -sf "/usr/sbin/$daemon-wlm" "/etc/alternatives/$daemon"; fi
done
printf 'root:x:0:0:root:/:/bin/sh\n' > /etc/passwd
printf 'root:x:0:\n' > /etc/group
printf '%s' "$3" > /etc/munge/munge.key
chmod 400 /etc/munge/munge.key
chmod 700 /etc/munge /var/lib/munge /var/log/munge
cat > /etc/slurm/slurm.conf <<END
ClusterName=gangfault
SlurmctldHost=$1($5)
SlurmUser=root
AuthType=auth/munge
StateSaveLocation=/var/spool/slurmctld
SlurmdSpoolDir=/var/spool/slurmd
SlurmctldLogFile=/var/log/slurm/slurmctld.log
SlurmdLogFile=/var/log/slurm/slurmd.log
ProctrackType=proctrack/linuxproc
TaskPlugin=task/none
SelectType=select/cons_tres
MpiDefault=none
ReturnToService=2
NodeName=$1 NodeAddr=$5 CPUs=1
NodeName=$2 NodeAddr=$6 CPUs=1
PartitionName=gang Nodes=ALL Default=YES
END
printf 'CgroupPlugin=cgroup/v2\nIgnoreSystemd=yes\n' > /etc/slurm/cgroup.conf
# The daemon runs as root here, which it takes for a mistake unless it is told otherwise.
/usr/sbin/munged --force 2>/dev/null
if [ "$4" = 0 ]; then /usr/sbin/slurmctld; fi
/usr/sbin/slurmd
"#;

#[derive(Args, Debug)]
pub struct Options {
    /// Where the members run.
    #[arg(value_enum)]
    place: Place,
    /// What is done to the gang. Without one, every fault the place has, in turn.
    #[arg(value_enum)]
    fault: Option<Fault>,
    /// What starts the members [host: launcher, every other place: run].
    #[arg(long, value_enum)]
    started_by: Option<Starter>,
    /// Two ports of this machine that a cable joins: the link of every place but host, in
    /// place of a virtual pair. Both have to be set down, without an address and in no bridge
    /// or bond, and are left so.
    #[arg(long, value_name = "PORT,PORT")]
    wire: Option<String>,
    /// The kernel image the guests of the place guests boot. It has to have virtio block,
    /// virtio net and ext4 built in: the guests load no module.
    #[arg(long, value_name = "FILE")]
    kernel: Option<PathBuf>,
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
    /// The launcher and one member in one container, the other member in a second, which
    /// `docker exec` starts it in, and a virtual pair between them. Takes Docker on this
    /// machine, `sudo` without a password and `ip`.
    Containers,
    /// The two containers as the nodes of a batch system: each runs a node daemon of Slurm,
    /// the first the controller as well, and the launcher there starts both members as one
    /// step, with `srun`. Takes what `containers` takes, and Slurm and munge under `/usr`.
    Slurm,
    /// The launcher and one member in one guest under KVM, the other member in a second: two
    /// machines with a kernel and a clock each, and a link between their emulators. Takes
    /// `/dev/kvm`, `qemu-system-x86_64`, `busybox`, `mke2fs`, `setpriv` and `--kernel`, and no
    /// root.
    Guests,
}

impl Place {
    /// Whether the members run in two containers.
    fn contained(self) -> bool {
        matches!(self, Self::Containers | Self::Slurm)
    }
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
    /// The link of the second namespace or guest is taken down.
    CutLink,
    /// The link of the second namespace is taken down and every process in it is killed. A
    /// guest is gone at once, as a machine that loses its power.
    KillNode,
}

impl Fault {
    /// Whether the fault can be done in `place`.
    fn fits(self, place: Place) -> bool {
        match place {
            Place::Host => !matches!(self, Self::CutLink | Self::KillNode),
            // A guest shows this machine no process to hurt: what is done to it is done to
            // the machine.
            Place::Guests => matches!(self, Self::Unhurt | Self::CutLink | Self::KillNode),
            Place::Netns | Place::Containers | Place::Slurm => true,
        }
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
        wire,
        kernel,
        verbose,
    } = options;
    let starter = started_by.unwrap_or(match place {
        Place::Host => Starter::Launcher,
        Place::Netns | Place::Containers | Place::Slurm | Place::Guests => Starter::Run,
    });
    ensure!(
        place == Place::Host || starter == Starter::Run,
        "a launcher starts no process in another network namespace: every place but host takes --started-by run"
    );
    ensure!(
        !matches!(place, Place::Host | Place::Guests) || wire.is_none(),
        "the place host has no link, and the link of guests is their emulators': --wire takes another place"
    );
    ensure!(
        place == Place::Guests || kernel.is_none(),
        "only the place guests boots a kernel: --kernel takes it"
    );
    ensure!(
        place != Place::Guests || kernel.is_some(),
        "the place guests takes --kernel: the kernel image its guests boot"
    );
    let faults: Vec<Fault> = match fault {
        Some(fault) => {
            ensure!(
                fault.fits(place),
                "{} is not done in the place {}: host has no link to cut and no node to kill, and a guest shows \
                 this machine no process to hurt",
                word(fault),
                word(place)
            );
            vec![fault]
        }
        None => {
            let all = Fault::value_variants().iter().copied();
            all.filter(|fault| fault.fits(place)).collect()
        }
    };
    let built = build(root)?;
    if let Some(kernel) = &kernel {
        let failed = guests::run(&built, kernel, &faults, verbose)?;
        return ended(failed.iter().copied().map(word).collect());
    }
    if place != Place::Host {
        // A port that a harness left in a namespace is back before the ports are looked at.
        sweep(place.contained())?;
    }
    if place == Place::Slurm {
        for program in SLURM {
            ensure!(
                Path::new(program).exists(),
                "this machine has no {program}: the place slurm takes Slurm and munge under /usr, which its \
                 containers see"
            );
        }
    }
    let wire = wire.as_deref().map(ports).transpose()?;
    let user = user()?;
    let mut failed = Vec::new();
    for fault in faults {
        // Every fault gets namespaces of its own: none inherits what another did to them.
        let (namespaces, at) = match place {
            Place::Host => (None, built.as_str()),
            Place::Guests => bail!("the place guests has rows of its own"),
            Place::Netns => (Some(Namespaces::make(None, wire.as_ref(), false)?), built.as_str()),
            Place::Containers | Place::Slurm => {
                let slurm = place == Place::Slurm;
                (Some(Namespaces::make(Some(&built), wire.as_ref(), slurm)?), BUILT)
            }
        };
        let harness = Harness {
            gang: format!("{at}/{GANG}").into(),
            member: format!("{at}/{MEMBER}").into(),
            place,
            starter,
            namespaces,
            user: user.as_str().into(),
            verbose,
        };
        if !harness.row(fault)? {
            failed.push(word(fault));
        }
    }
    ended(failed)
}

/// Whether every row ended as the guide says: `failed` names the faults of the rows that did
/// not.
fn ended(failed: Vec<String>) -> Result<()> {
    ensure!(
        failed.is_empty(),
        "the gang did not end as the guide says it does under: {}",
        failed.join(", ")
    );
    Ok(())
}

/// Build the launcher and the member the harness hurts, and say which directory has them.
fn build(root: &Path) -> Result<String> {
    let mut cargo = Command::new(super::tool("CARGO", "cargo"));
    cargo
        .current_dir(root)
        .args(["build", "--locked", "--package", "clumsy-runtime"]);
    cargo.args(["--bin", "clumsy-gang", "--example", "gang_paces"]);
    let status = cargo.status().context("cargo did not run")?;
    ensure!(status.success(), "the launcher and its member did not build");
    let target = env::var_os("CARGO_TARGET_DIR").map_or_else(|| "target".into(), PathBuf::from);
    let built = root.join(target).join("debug");
    for file in [GANG, MEMBER] {
        let path = built.join(file);
        ensure!(path.is_file(), "{} was built and is not there", path.display());
    }
    let text = built.to_str().map(str::to_owned);
    text.with_context(|| format!("{} is not text", built.display()))
}

/// The two ports `wire` names. A port that is set up, has an address or is part of a bridge
/// or a bond is in use: in a namespace it loses all of that, and the harness gives none of it
/// back.
fn ports(wire: &str) -> Result<[Box<str>; 2]> {
    let ports = wire.split_once(',').filter(|(first, second)| first != second);
    let (first, second) = ports.context("--wire takes two ports of this machine, as PORT,PORT")?;
    for port in [first, second] {
        let shown = call("ip", &["-json", "address", "show", "dev", port]);
        let shown = shown.with_context(|| format!("{port} is no port of this machine"))?;
        let shown: Vec<serde_json::Value> = serde_json::from_str(&shown).context("`ip` wrote no JSON")?;
        let shown = shown.first().with_context(|| format!("`ip` shows no {port}"))?;
        let has = |flag: &str| {
            shown["flags"]
                .as_array()
                .is_some_and(|flags| flags.iter().any(|has| has == flag))
        };
        let addresses = shown["addr_info"].as_array().map_or(0, Vec::len);
        ensure!(
            !has("UP") && addresses == 0 && shown.get("master").is_none(),
            "{port} is in use: the harness takes a port that is set down, has no address and is in no bridge or \
             bond, and leaves it so"
        );
    }
    Ok([first, second].map(Box::from))
}

/// The number of the user this process runs as, which a process in a namespace runs as too.
fn user() -> Result<String> {
    let status = fs::read_to_string("/proc/self/status").context("/proc/self/status does not read")?;
    let own = status
        .lines()
        .find_map(|line| line.strip_prefix("Uid:")?.split_whitespace().next());
    own.map(str::to_owned).context("/proc/self/status names no user")
}

/// Run `program` with `words` and give what it wrote.
fn call(program: &str, words: &[&str]) -> Result<String> {
    let output = Command::new(program).args(words).stdin(Stdio::null()).output();
    let output = output.with_context(|| format!("`{program}` did not run"))?;
    ensure!(
        output.status.success(),
        "{program} {}: {}",
        words.join(" "),
        String::from_utf8_lossy(&output.stderr).trim()
    );
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// Run `words` as root and give what it wrote.
fn sudo(words: &[&str]) -> Result<String> {
    call("sudo", &[&["-n"][..], words].concat())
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

/// Two network namespaces of this harness and the link between them. The first has the
/// launcher and slot 0, the second slot 1.
///
/// Made with `ip`, both see the same files and the same processes, so what was built here
/// runs in either. As containers each has a root, a host name and a count of processes of
/// its own, and its network namespace is given a name here, so that this side works on a
/// container as it does on a namespace it made.
struct Namespaces {
    names: [Box<str>; 2],
    /// The device of the link in each namespace.
    devices: [Box<str>; 2],
    /// Whether each namespace is a container's.
    containers: bool,
    /// Whether the devices are ports of this machine, and no virtual pair.
    wired: bool,
    /// Whether the containers are the two nodes of a Slurm cluster.
    slurm: bool,
}

impl Namespaces {
    /// Make the two, as containers that have the directory `built` when there is one, joined
    /// by the ports of `wire` when there is one, and as the nodes of a cluster when `slurm`.
    fn make(built: Option<&str>, wire: Option<&[Box<str>; 2]>, slurm: bool) -> Result<Self> {
        let own = std::process::id();
        // What is made from here on is taken away again when this is dropped, also when
        // making it fails half way.
        let made = Self {
            names: [0, 1].map(|side| format!("{OWN}{own}-{side}").into()),
            devices: wire.map_or_else(|| PAIR.map(Box::from), Clone::clone),
            containers: built.is_some(),
            wired: wire.is_some(),
            slurm,
        };
        match built {
            Some(built) => made.contain(built)?,
            None => {
                for name in &made.names {
                    sudo(&["ip", "netns", "add", name])?;
                }
            }
        }
        made.join()?;
        if slurm {
            made.cluster()?;
        }
        Ok(made)
    }

    /// Start the daemons of Slurm in the two containers and wait until both nodes have
    /// reported to the controller, which is in the first.
    fn cluster(&self) -> Result<()> {
        let mut key = [0; 32];
        let random = fs::File::open("/dev/urandom").and_then(|mut random| random.read_exact(&mut key));
        random.context("/dev/urandom gave no key for the cluster")?;
        let key: String = key.iter().map(|byte| format!("{byte:02x}")).collect();
        let [first, second] = &self.names;
        for (side, name) in self.names.iter().enumerate() {
            let words = [
                first,
                second,
                key.as_str(),
                &side.to_string(),
                ADDRESSES[0],
                ADDRESSES[1],
            ];
            let made = call(
                "docker",
                &[&["exec", name, "sh", "-c", NODE, "sh"][..], &words[..]].concat(),
            );
            made.with_context(|| format!("{name} was not made a node of the cluster"))?;
        }
        let from = Instant::now();
        loop {
            let nodes = call(
                "docker",
                &["exec", first, "sinfo", "--noheader", "--Node", "--format", "%T"],
            );
            let idle = |nodes: &String| nodes.lines().filter(|state| *state == "idle").count() == 2;
            if nodes.as_ref().is_ok_and(idle) {
                return Ok(());
            }
            ensure!(
                from.elapsed() < NODES,
                "the two nodes did not report to their controller within {NODES:?}: {}",
                nodes.unwrap_or_else(|error| format!("{error:#}")).trim()
            );
            thread::sleep(Duration::from_millis(200));
        }
    }

    /// Start the two containers and give their network namespaces their names.
    fn contain(&self, built: &str) -> Result<()> {
        image(built)?;
        let has = format!("{built}:{BUILT}:ro");
        for (side, name) in self.names.iter().enumerate() {
            let mut run = vec![
                "run",
                "--detach",
                "--network",
                "none",
                "--name",
                name,
                "--hostname",
                name,
            ];
            run.extend(["--volume", "/usr:/usr:ro", "--volume", &has]);
            if self.slurm {
                // A node daemon makes a control group for each step it runs.
                run.push("--privileged");
            }
            if side == 0 {
                // The first starts the member of the second, and asks the daemon to.
                run.extend(["--volume", "/var/run/docker.sock:/var/run/docker.sock"]);
            }
            run.extend([IMAGE, "sleep", "infinity"]);
            call("docker", &run)?;
            let first = first(name)?;
            ensure!(
                runs_here(name, &first),
                "Docker runs {name} as its process {first}, which is not that container on this machine: the \
                 place containers takes a daemon whose processes this machine counts"
            );
            sudo(&["ip", "netns", "attach", name, &first])?;
        }
        let [first, _] = &self.names;
        let gang = format!("{BUILT}/{GANG}");
        call("docker", &["exec", first, &gang, "--help"]).with_context(|| {
            format!("a container does not have {built}: the place containers takes a daemon that sees these files")
        })?;
        let reached = call(
            "docker",
            &["exec", first, "docker", "version", "--format", "{{.Server.Version}}"],
        );
        reached.context(
            "the first container does not reach Docker, which starts the member in the second: that takes \
             `docker` under /usr and the daemon's socket at /var/run/docker.sock",
        )?;
        Ok(())
    }

    /// Join the two namespaces, by the ports of the wire or by a virtual pair, and wait for
    /// each end to see a carrier.
    fn join(&self) -> Result<()> {
        let [first, second] = &self.names;
        let [here, there] = &self.devices;
        if self.wired {
            sudo(&["ip", "link", "set", "dev", here, "netns", first])?;
            sudo(&["ip", "link", "set", "dev", there, "netns", second])?;
        } else {
            sudo(&[
                "ip", "link", "add", here, "netns", first, "type", "veth", "peer", "name", there, "netns", second,
            ])?;
        }
        let ends = || self.names.iter().zip(&self.devices);
        for ((name, device), address) in ends().zip(ADDRESSES) {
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
        let until = Instant::now() + CARRIER;
        loop {
            let mut carried = true;
            for (name, device) in ends() {
                let shown = sudo(&["ip", "-n", name, "-brief", "link", "show", "dev", device])?;
                carried &= shown.contains("LOWER_UP");
            }
            if carried {
                return Ok(());
            }
            ensure!(
                Instant::now() < until,
                "{here} and {there} do not both see a carrier after {CARRIER:?}: no cable joins them"
            );
            thread::sleep(Duration::from_millis(50));
        }
    }

    /// The words that run what follows them in the namespace `side`, as `user` where the
    /// namespace has the users of this machine.
    fn enter(&self, side: usize, user: &str) -> Vec<String> {
        let name = &*self.names[side];
        let user = format!("#{user}");
        let words: &[&str] = match self.containers {
            true => &["docker", "exec", name],
            false => &[
                "sudo", "-n", "ip", "netns", "exec", name, "sudo", "-n", "-u", &user, "--",
            ],
        };
        words.iter().map(|word| (*word).to_owned()).collect()
    }

    /// Take the link of the second namespace down.
    fn cut(&self) -> Result<()> {
        sudo(&[
            "ip",
            "-n",
            &self.names[HURT],
            "link",
            "set",
            &self.devices[HURT],
            "down",
        ])?;
        Ok(())
    }

    /// Kill every process in the second namespace, which has at least the member. A
    /// container is killed by what runs it: the kill a place has of its own.
    fn kill(&self) -> Result<()> {
        let name = &self.names[HURT];
        if self.containers {
            call("docker", &["kill", name])?;
            return Ok(());
        }
        let processes = inside(name)?;
        ensure!(!processes.is_empty(), "no process is in the namespace {name}");
        signal(true, "KILL", &processes)
    }

    /// The number this side counts a process by that the container `side` counts as `inner`.
    fn outer(&self, side: usize, inner: u32) -> Result<u32> {
        let name = &self.names[side];
        let outer = inside(name)?.into_iter().find(|id| counted(*id) == Some(inner));
        outer.with_context(|| format!("{name} has no process {inner}"))
    }
}

impl Drop for Namespaces {
    fn drop(&mut self) {
        for name in &self.names {
            if let Err(kept) = remove(name) {
                eprintln!("{kept:#}");
            }
            if self.containers {
                let _ = call("docker", &["rm", "--force", name]);
            }
        }
    }
}

/// Make the image of the containers when Docker does not have it, from a skeleton beside the
/// directory `built`.
fn image(built: &str) -> Result<()> {
    if call("docker", &["image", "inspect", "--format", "{{.Id}}", IMAGE]).is_ok() {
        return Ok(());
    }
    // A machine has those of these that its loader and its shell take.
    let links = ["/bin", "/sbin", "/lib", "/lib64"];
    let links: Vec<&str> = links.into_iter().filter(|link| Path::new(link).exists()).collect();
    for link in &links {
        let into = fs::read_link(link);
        ensure!(
            into.is_ok_and(|into| into.starts_with("usr") || into.starts_with("/usr")),
            "{link} is no link into /usr on this machine, and a container of the harness has this machine's /usr \
             and nothing else of it"
        );
    }
    let skeleton = Path::new(built).with_file_name("gang-fault-root");
    let text = skeleton.to_str().context("the skeleton of the image is not text")?;
    let _ = fs::remove_dir_all(&skeleton);
    for directory in [
        "proc",
        "dev",
        "sys",
        "tmp",
        "usr",
        "etc",
        "run",
        BUILT.trim_start_matches('/'),
    ] {
        let made = fs::create_dir_all(skeleton.join(directory));
        made.with_context(|| format!("{text}/{directory} was not made"))?;
    }
    // The links are copied as links.
    call("cp", &[&["-P"][..], &links[..], &[text][..]].concat())?;
    let mut tar = Command::new("tar");
    tar.args(["--create", "--owner=0", "--group=0", "--directory", text, "."]);
    let mut tar = tar.stdout(Stdio::piped()).spawn().context("`tar` did not run")?;
    let packed = tar.stdout.take().context("`tar` has no standard output")?;
    let mut import = Command::new("docker");
    let imported = import.args(["import", "-", IMAGE]).stdin(packed).output();
    let imported = imported.context("`docker` did not run")?;
    let packed = tar.wait().context("`tar` was not waited for")?;
    ensure!(
        packed.success() && imported.status.success(),
        "the image {IMAGE} was not made: {}",
        String::from_utf8_lossy(&imported.stderr).trim()
    );
    let _ = fs::remove_dir_all(&skeleton);
    Ok(())
}

/// The process that made the namespace `name`, when a harness made it.
fn maker(name: &str) -> Option<u32> {
    let (maker, side) = name.strip_prefix(OWN)?.split_once('-')?;
    matches!(side, "0" | "1").then(|| maker.parse().ok())?
}

/// Whether the process `id` is a harness that runs.
fn harness(id: u32) -> bool {
    Process::read(id).is_some_and(|(process, _)| &*process.name == "xtask")
}

/// The processes in the namespace `name`.
fn inside(name: &str) -> Result<Vec<u32>> {
    let listed = sudo(&["ip", "netns", "pids", name])?;
    Ok(listed.lines().filter_map(|line| line.trim().parse().ok()).collect())
}

/// The number the process `id` has where it runs: another than `id` when it runs in a
/// container.
fn counted(id: u32) -> Option<u32> {
    inner(&fs::read_to_string(format!("/proc/{id}/status")).ok()?)
}

/// The last of the numbers that `status`, which `/proc` has of a process, says its
/// namespaces count it by: the one its own namespace does.
fn inner(status: &str) -> Option<u32> {
    let numbers = status.lines().find_map(|line| line.strip_prefix("NSpid:"))?;
    numbers.split_whitespace().last()?.parse().ok()
}

/// Remove what a harness that was killed left: its namespaces with whatever it had stopped
/// in them, and its containers when `containers` says to look for them.
fn sweep(containers: bool) -> Result<()> {
    sudo(&["true"]).context("two network namespaces take `sudo` without a password")?;
    let listed = call("ip", &["netns", "list"]);
    let listed = listed.context("two network namespaces take the `ip` command of iproute2")?;
    let stale = |name: &&str| maker(name).is_some_and(|maker| !harness(maker));
    let names = listed.lines().filter_map(|line| line.split_whitespace().next());
    for name in names.filter(stale) {
        remove(name)?;
    }
    if !containers {
        return Ok(());
    }
    let listed = call("docker", &["ps", "--all", "--format", "{{.Names}}"]);
    let listed = listed.context("two containers take Docker on this machine")?;
    for name in listed.lines().map(str::trim).filter(stale) {
        // One that still runs has a network namespace that lost its name here, and a port
        // may be in it.
        let first = first(name).unwrap_or_default();
        if first != "0" && !first.is_empty() {
            if !runs_here(name, &first) {
                // The daemon runs it for a harness that this machine does not count.
                continue;
            }
            sudo(&["ip", "netns", "attach", name, &first])?;
            remove(name)?;
        }
        let _ = call("docker", &["rm", "--force", name]);
    }
    Ok(())
}

/// The first process of the container `name`, as its daemon counts it: 0 when it does not
/// run.
fn first(name: &str) -> Result<String> {
    let first = call("docker", &["inspect", "--format", "{{.State.Pid}}", name])?;
    Ok(first.trim().to_owned())
}

/// Whether the process `first` of this machine is the container `name`: its root says so. A
/// daemon may count processes as another machine does, and the number it gives is then a
/// stranger's here. The harness kills by namespace, and takes no such number.
fn runs_here(name: &str, first: &str) -> bool {
    let host = sudo(&["cat", &format!("/proc/{first}/root/etc/hostname")]);
    host.is_ok_and(|host| host.trim() == name)
}

/// The name of `link`, which `ip` shows in JSON with its details, when it is a port of a
/// machine: a link of no kind that is no loopback. The host hands such a link to the
/// machine's first namespace when its namespace goes, and every other link goes with it.
fn port(link: &serde_json::Value) -> Option<&str> {
    let plain = link.get("linkinfo").is_none() && link["link_type"] != "loopback";
    link["ifname"].as_str().filter(|_| plain)
}

/// Remove the namespace `name` with whatever is in it, but for a port of this machine, which
/// comes back to the namespace of this process. A namespace that is gone already takes
/// nothing with it. One whose port did not come back stays, and is the error.
fn remove(name: &str) -> Result<()> {
    let _ = signal(true, "KILL", &inside(name).unwrap_or_default());
    for device in PAIR {
        let _ = sudo(&["ip", "-n", name, "link", "delete", device]);
    }
    let path = format!("/var/run/netns/{name}");
    if !Path::new(&path).exists() {
        return Ok(());
    }
    // A name is a file with a namespace mounted on it. Where the harness runs in a container
    // that was started again, the file may be all that is left, and nothing is in a file.
    let mounted = sudo(&["stat", "--file-system", "--format", "%t", &path]);
    if mounted.is_ok_and(|kind| kind.trim() != NSFS) {
        let _ = sudo(&["ip", "netns", "del", name]);
        return Ok(());
    }
    // The first namespace of the machine is one a harness that runs in a container is not
    // in: a port that went there is out of its reach.
    let kept = || {
        format!(
            "the namespace {name} is kept, for a port of this machine may be in it: `sudo ip -n {name} link set dev \
             PORT netns $$` brings one back to the shell that says it"
        )
    };
    let links = sudo(&["ip", "-n", name, "-json", "-details", "link", "show"]).with_context(kept)?;
    let links: Vec<serde_json::Value> = serde_json::from_str(&links).with_context(kept)?;
    let own = std::process::id().to_string();
    let moves = |link: &&serde_json::Value| link["link_type"] != "loopback";
    for link in links.iter().filter(moves) {
        let Some(device) = link["ifname"].as_str() else {
            continue;
        };
        let moved = sudo(&["ip", "-n", name, "link", "set", "dev", device, "netns", &own]);
        // A link of a kind that cannot move goes with its namespace, as a tunnel does that
        // the host puts in every namespace. A port would not.
        if port(link).is_some() {
            moved.with_context(kept)?;
        }
    }
    let _ = sudo(&["ip", "netns", "del", name]);
    Ok(())
}

/// A process as `/proc` shows it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Process {
    id: u32,
    parent: u32,
    /// When it started, in ticks since the host did: with it the number names one process.
    started: u64,
    name: Box<str>,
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
        let name = head.split_once(" (")?.1.into();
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

/// The slot a line of the launcher's record is of, and what it says of that slot.
fn recorded(line: &str) -> Option<(usize, &str)> {
    let (_, of) = line.split_once("clumsy gang: record of ")?.1.split_once(": slot ")?;
    let (slot, said) = of.split_once(' ')?;
    Some((slot.parse().ok()?, said))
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
    /// Some of them are root's: the ones `sudo` puts between a namespace and its process, and
    /// every process in a container.
    as_root: bool,
    /// The namespaces of the containers the job runs in, when it does. What runs in a
    /// container is under no process of this side.
    containers: Box<[Box<str>]>,
    /// Whether the containers run the daemons of a batch system, which are the place's and
    /// no part of the job: they outlive it, and so may the one that stands by a step.
    batch: bool,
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
    fn look(&mut self) -> Result<()> {
        self.tree = self.now()?;
        Ok(())
    }

    /// Every process the job has now: the top with what is under it, and what runs in its
    /// containers.
    fn now(&mut self) -> Result<Vec<Process>> {
        // A top that was waited for has given its number back, and the host may have handed
        // it to another process since.
        let mut now = match self.root.try_wait() {
            Ok(None) => below(self.root.id()),
            _ => Vec::new(),
        };
        for name in &self.containers {
            // The process a container was made with is the place's, and no part of the job.
            let inside = inside(name)?.into_iter().filter(|id| counted(*id) != Some(1));
            let daemon = |process: &Process| process.name.starts_with("slurm") || &*process.name == "munged";
            let own = inside.filter_map(|id| Some(Process::read(id)?.0));
            now.extend(own.filter(|process| !(self.batch && daemon(process))));
        }
        Ok(now)
    }

    /// The launcher itself, which is under what entered its namespace when there is one.
    fn launcher(&self) -> Result<u32> {
        let launcher = self.tree.iter().find(|process| &*process.name == "clumsy-gang");
        launcher.map(|process| process.id).context("the job has no launcher")
    }

    /// `process` and what is above it in the job, up to the launcher when it is under one.
    fn chain(&self, process: u32) -> Vec<u32> {
        let mut chain = vec![process];
        let of = |id: u32| self.tree.iter().find(|process| process.id == id);
        while let Some(above) = chain.last().and_then(|last| of(of(*last)?.parent)) {
            if &*above.name == "clumsy-gang" {
                break;
            }
            chain.push(above.id);
        }
        chain
    }

    /// `process` and what is above it in the job, short of the launcher's own run, which is
    /// the process the launcher is the parent of.
    fn carried(&self, process: u32) -> Vec<u32> {
        let launcher = self.launcher().ok();
        let of = |id: u32| self.tree.iter().find(|process| process.id == id);
        let mut carried = Vec::new();
        let mut next = of(process);
        while let Some(at) = next.filter(|at| Some(at.parent) != launcher && Some(at.id) != launcher) {
            carried.push(at.id);
            next = of(at.parent);
        }
        carried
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
        // A process that came since the job was looked at is one of its own too.
        for process in self.now().unwrap_or_default() {
            let same = |known: &Process| known.id == process.id && known.started == process.started;
            if !self.tree.iter().any(same) {
                self.tree.push(process);
            }
        }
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
        let of = lines.iter().filter_map(|line| recorded(line));
        of.map(|(slot, said)| (slot, said.to_owned())).collect()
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
        let mut all = self.now().unwrap_or_default();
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
    gang: Box<str>,
    member: Box<str>,
    place: Place,
    starter: Starter,
    namespaces: Option<Namespaces>,
    user: Box<str>,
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
        if self.place == Place::Slurm {
            // One step is every member, and a member's rank in it is its slot: the first node
            // has rank 0. The batch system hands on the environment of what asked for the step.
            let seat = match invited {
                true => "export CLUMSY_SLOT=$SLURM_PROCID",
                false => "if [ $SLURM_PROCID = 1 ]; then unset CLUMSY_INVITATION; else export CLUMSY_SLOT=0; fi",
            };
            return format!("exec srun --nodes 2 --ntasks 2 sh -c '{seat}; exec \"$@\"' sh \"$@\"");
        }
        let other = match (&self.namespaces, invited) {
            (None, true) => "CLUMSY_SLOT=1 \"$@\"".to_owned(),
            (None, false) => "(unset CLUMSY_INVITATION; \"$@\")".to_owned(),
            // The daemon hands on what it is told to by name, and nothing else.
            (Some(namespaces), _) if namespaces.containers => {
                let handed = if invited {
                    "-e CLUMSY_INVITATION -e CLUMSY_SLOT=1 "
                } else {
                    ""
                };
                format!("docker exec {handed}'{}' \"$@\"", namespaces.names[HURT])
            }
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
        words.push(self.gang.to_string());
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
        let contained = self.contained().map(|namespaces| namespaces.names.clone().into());
        Ok(Job {
            root,
            told,
            tree,
            as_root: self.namespaces.is_some(),
            containers: contained.unwrap_or_default(),
            batch: self.place == Place::Slurm,
        })
    }

    /// The namespaces, when they are containers.
    fn contained(&self) -> Option<&Namespaces> {
        self.namespaces.as_ref().filter(|namespaces| namespaces.containers)
    }

    /// Run one gang, do `fault` to it, and say whether it ended as the guide says it does.
    fn row(&self, fault: Fault) -> Result<bool> {
        let by = match self.starter {
            Starter::Launcher => "the launcher",
            Starter::Run => "one run of a shell",
        };
        let over = match &self.namespaces {
            Some(Namespaces {
                devices: [here, there],
                wired: true,
                ..
            }) => format!(", over the ports {here} and {there}"),
            _ => String::new(),
        };
        println!(
            "{} {}: a gang of two, started by {by}{over}",
            word(self.place),
            word(fault)
        );
        let rounds = if fault == Fault::Unhurt { ROUNDS } else { ROUNDS_HURT };
        let mut job = self.start(rounds, MEET, true)?;
        let mut members = job.members()?;
        let mut found = Found::default();
        if fault != Fault::Unhurt {
            thread::sleep(WARM);
        }
        job.look()?;
        if let Some(namespaces) = self.contained() {
            // A member says the number its container counts it by.
            for (side, member) in members.iter_mut().enumerate() {
                *member = namespaces.outer(side, *member)?;
            }
        }
        let hurt = members[HURT];
        let launcher = job.launcher()?;
        let known = |member: &u32| job.tree.iter().any(|process| process.id == *member);
        ensure!(
            members.iter().all(known),
            "a member said it is a process the job does not have"
        );
        let run_started = self.starter == Starter::Run;
        // A step of a batch system ends with the `srun` that asked for it, which is the
        // launcher's run: the launcher ends a member there as it ends one it started itself.
        // What a member writes comes through that `srun` as well, and is lost with it or
        // with the way to it.
        let batch = self.place == Place::Slurm;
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
                    Fault::StopMember if !run_started || batch => {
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
                        .cut()?,
                }
                if fault == Fault::KillNode {
                    self.namespaces
                        .as_ref()
                        .context("the fault takes two namespaces")?
                        .kill()?;
                }
                if fault == Fault::CutLink && batch {
                    // Its line does not come over a link that is down: its process says when
                    // it left.
                    let lost = "the member that was cut off did not leave";
                    let gone_at = job.gone(lost, &[hurt], SILENT + PATIENCE)?;
                    let took = gone_at.duration_since(hurt_at);
                    found.within("the member that was cut off was gone", took, SILENT);
                }
                let budget = seen + OTHERS + GONE;
                // The launcher has left when its process is gone. Its status comes through
                // what started it, which may hold it back.
                let left_at = job.gone("the launcher did not end", &[launcher], budget + PATIENCE)?;
                let (left, told_at) = job.ended(PATIENCE)?;
                found.check(
                    format!("the launcher left with status {status} ({left})"),
                    left.code() == Some(status),
                );
                let cause = job.cause();
                for say in says {
                    found.check(format!("its cause says `{say}`"), cause.contains(say));
                }
                found.within("the launcher left", left_at.duration_since(hurt_at), budget);
                // Only what a container is entered by holds a status back, and for no longer
                // than it waits for the output.
                let held = if self.contained().is_some() {
                    HELD
                } else {
                    Duration::ZERO
                };
                let late = told_at.duration_since(left_at);
                if late > SLACK {
                    let said = format!(
                        "its status came {:.2} s after it, through what started the launcher, which may hold it for \
                         {:.1} s",
                        late.as_secs_f64(),
                        held.as_secs_f64()
                    );
                    found.check(said, late <= held + SLACK);
                }
                let record = job.record();
                let of_hurt = record.iter().find(|(slot, _)| *slot == HURT);
                let of_hurt = of_hurt.map(|(_, said)| said.as_str()).unwrap_or_default();
                found.check(
                    format!("its record says slot 1 `{recorded}`"),
                    of_hurt.ends_with(recorded),
                );
                // A stopped member nobody could end is still there, with whatever stands
                // between it and the shell. The shell is the launcher's own run and has to be
                // gone.
                let stays = fault == Fault::StopMember && run_started && !batch;
                let mut stopped = if stays { job.carried(hurt) } else { Vec::new() };
                if stays && self.contained().is_some() {
                    // Nothing stands above a member in a container. What waits for it is the
                    // client of the daemon in the first container, which the shell started.
                    let top = job.root.id();
                    let clients = job
                        .tree
                        .iter()
                        .filter(|process| &*process.name == "docker" && process.id != top);
                    stopped.extend(clients.map(|process| process.id));
                }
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
                    let from = Instant::now();
                    let (ends, ended) = match self.contained() {
                        // A container is a place with a kill of its own, which ends what a
                        // launcher could only name.
                        Some(namespaces) => {
                            namespaces.kill()?;
                            (
                                "the kill of its container did not end the stopped member",
                                "its container killed, it is gone",
                            )
                        }
                        // The launcher told it to go before it hung up, so it goes without a
                        // line.
                        None => {
                            job.signal("CONT", &stopped)?;
                            ("the continued member did not leave", "continued, it leaves on its own")
                        }
                    };
                    let after = job.gone(ends, &stopped, PATIENCE);
                    let later = after
                        .as_ref()
                        .map_or(f64::NAN, |gone_at| gone_at.duration_since(from).as_secs_f64());
                    found.check(format!("{ended}, {later:.2} s later"), after.is_ok());
                } else {
                    found.check(format!("every process is gone{but}"), others.is_empty());
                }
                if fault == Fault::KillNode && !batch {
                    // A member that was only cut off lives two seconds more and says so.
                    let said = job.said("slot 1 has not heard its launcher") == 0;
                    found.check("the member that was killed had no time for a line", said);
                }
                if fault == Fault::CutLink && !batch {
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
                }
                if run_started && !batch {
                    let said = job.said(" lost its launcher and leaves");
                    found.check(format!("both members say they lost their launcher ({said})"), said == 2);
                }
                if !run_started {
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
        let reached = !matches!(fault, Fault::CutLink | Fault::KillNode);
        if let Some(namespaces) = self.contained().filter(|_| batch && reached) {
            // A step is the batch system's to end once its `srun` is gone, and the controller
            // says when it has. One with a node it cannot reach keeps the job for as long as
            // it waits for that node.
            let from = Instant::now();
            let queued = || call("docker", &["exec", &namespaces.names[0], "squeue", "--noheader"]);
            let mut left = queued()?;
            while !left.trim().is_empty() && from.elapsed() < QUEUED {
                thread::sleep(Duration::from_millis(100));
                left = queued()?;
            }
            let took = from.elapsed().as_secs_f64();
            found.check(
                format!("the controller has no job left, {took:.2} s after the row"),
                left.trim().is_empty(),
            );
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
        // A process is its number on its host: two containers may count alike.
        let process = |said: &str| Some(said.strip_prefix("was process ")?.split_once(" at ")?.0.to_owned());
        let processes: Vec<String> = record.iter().filter_map(|(_, said)| process(said)).collect();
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
            if let Some(namespaces) = self.contained() {
                let host = &namespaces.names[slot];
                found.check(
                    format!("slot {slot} ran on {host}"),
                    said.contains(&format!(" on {host} at ")),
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
        job.look()?;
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
                name: "a (odd) name".into(),
            }
        );
        assert!(Process::parse(1, "1 (cut").is_none());
    }

    #[test]
    fn a_line_of_the_record_says_which_slot_it_is_of() {
        let line = "clumsy gang: record of job gang epoch 1 gang 0 incarnation 1: slot 1 was process 7 on b at \
                    10.80.0.2:5, listened at 10.80.0.2:6, sent 0 bytes, received 0 bytes and finished";
        let (slot, said) = recorded(line).unwrap();
        assert_eq!(slot, 1);
        assert!(said.starts_with("was process 7 on b") && said.ends_with("and finished"));
        assert_eq!(recorded("clumsy-gang: slot 1 has been silent for 2s"), None);
    }

    #[test]
    fn a_member_says_which_process_holds_its_slot() {
        assert_eq!(started("slot 1 is process 77 and runs 600 rounds"), Some((1, 77)));
        assert_eq!(started("slot 1 finished 600 rounds"), None);
    }

    #[test]
    fn a_process_in_a_container_has_the_number_its_container_counts() {
        assert_eq!(
            inner("Name:\tgang_paces\nNSpid:\t447574\t7\nNSsid:\t447570\t1\n"),
            Some(7)
        );
        assert_eq!(inner("Name:\tgang_paces\nNSpid:\t4242\n"), Some(4242));
        assert_eq!(inner("Name:\tgang_paces\n"), None);
    }

    #[test]
    fn a_port_is_a_link_of_no_kind_that_is_no_loopback() {
        let links = r#"[
            {"ifname": "lo", "link_type": "loopback", "flags": ["LOOPBACK", "UP"]},
            {"ifname": "eno1", "link_type": "ether", "flags": ["BROADCAST"], "parentbus": "pci"},
            {"ifname": "fault0", "link_type": "ether", "linkinfo": {"info_kind": "veth"}},
            {"ifname": "tunl0", "link_type": "ipip", "linkinfo": {"info_kind": "ipip"}}
        ]"#;
        let links: Vec<serde_json::Value> = serde_json::from_str(links).unwrap();
        let ports: Vec<&str> = links.iter().filter_map(port).collect();
        assert_eq!(ports, ["eno1"]);
    }

    #[test]
    fn a_namespace_names_the_harness_that_made_it() {
        assert_eq!(maker("gangfault-812-0"), Some(812));
        assert_eq!(maker("gangfault-812-1"), Some(812));
        assert_eq!(maker("gangfault-812-2"), None);
        assert_eq!(maker("gang-a"), None);
    }
}
