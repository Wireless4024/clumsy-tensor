//! Runs the program that starts the members of one job, a gang or several, stands by them and
//! leaves as the job ended.

use clumsy_runtime::gang::{
    EXIT_LOST,
    EXIT_REFUSED,
    End,
    Entries,
    Fabric,
    Hold,
    Job,
    launch,
    refusal,
    release,
};
use std::{
    env,
    ffi::OsString,
    path::PathBuf,
    process::{
        Command,
        ExitCode,
    },
    time::Duration,
};

const USAGE: &str = "\
usage: clumsy-gang --slots N [OPTION]... -- PROGRAM [ARGUMENT]...

Runs PROGRAM for each gang with an invitation in its environment, and seats
every process that takes the invitation as one member of the gang. PROGRAM
is run once per slot on this host, or as often as --starts says when it
starts the members itself, here or on other hosts: `--starts 1 -- srun -n 4
member` is a gang of one batch step. A run of PROGRAM lasts as long as the
members it started.

Leaves with 0 when every gang started and every member left well, with 78
when a member or the job itself was refused, with 75 when the job ended and
a member was not seen gone, with 1 when the job failed in any other way, and
with 2 when this command line does not read.

  --slots N                    the number of members of a gang
  --starts N                   how many times PROGRAM is run for a gang, each
                               run starting one member or several [--slots]
  --gangs N                    the number of gangs, each with the same
                               members. Gang 0 is the hub the others join [1]
  --memory-node-per-run        keep each run of PROGRAM, and all it starts, to
                               a memory node of its own: the CPUs of the node
                               that this launcher may use, and the node's
                               memory for the pages it writes. A job with more
                               runs than there are such nodes is refused
  --job NAME                   the name the members know the job by [gang]
  --setting NAME=VALUE         a setting every member is handed alike
  --member SLOT:NAME=VALUE     a setting of one member, published to the others
  --fabric NETWORK             the network the members reach each other and
                               this launcher over, as ADDRESS/PREFIX. Every
                               host of the job has one address inside it
                               [127.0.0.0/8]
  --record                     say on standard error who the members of each
                               gang were once it has ended, one line per
                               slot: process, host, address, bytes sent and
                               received, and how the member left
  --rendezvous-deadline-ms MS  how long the members have to meet, prepare and
                               start [60000]
  --pass-deadline-ms MS        how long a member waits on a peer inside a pass
                               [60000]
  --restarts N                 how many times a gang that failed is started
                               again, over all gangs. The hub starts again
                               with every other gang [0]
  --lineage DIRECTORY          where the job keeps what it resumes from, made
                               when it is not there. A job started again on
                               it resumes from the last window its last
                               epoch marked, or from what that epoch did
  --base EPOCH-WINDOW          the marked window of the lineage that the first
                               epoch of this launch resumes from instead
  --hold [SLOT:]POINT[=MS]     have every member, or the member in SLOT, hold
                               at POINT when it reaches it, which is one line
                               on standard error. It goes on after MS, or
                               without MS when this launcher gets SIGUSR1,
                               which releases everything that holds then
  --trace FILE                 write what this launcher learns of the job to
                               FILE as it learns it, one line each, with the
                               seconds since the launcher began
  -h, --help                   print this text
";

/// The exit status of a command line that does not read.
const EXIT_USAGE: u8 = 2;

fn main() -> ExitCode {
    // What follows `--` is the program's own.
    let mut options = env::args_os().skip(1).take_while(|argument| argument != "--");
    if options.any(|option| option == "--help" || option == "-h") {
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let (job, mut program) = match command_line(env::args_os().skip(1)) {
        Ok(read) => read,
        Err(wrong) => {
            eprintln!("clumsy-gang: {wrong}\n\n{USAGE}");
            return ExitCode::from(EXIT_USAGE);
        }
    };
    if !job.holds.is_empty() {
        release_on_signal();
    }
    #[cfg(feature = "fastrace")]
    if let Err(error) = clumsy_runtime::gang::report_spans_from_env() {
        // A launcher that cannot report its spans still runs its job.
        eprintln!("clumsy-gang: its spans are not reported: {error}");
    }
    let ended = ended(&job, &mut program);
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
    ended
}

/// Run `job` with `program`, say how it ended and answer the status to leave with.
fn ended(job: &Job, program: &mut Command) -> ExitCode {
    match launch(job, program) {
        Ok(End::Finished) => ExitCode::SUCCESS,
        Ok(End::Refused { gang, slot }) => {
            let of = if job.gangs > 1 {
                format!("gang {gang} ")
            } else {
                String::new()
            };
            eprintln!("clumsy-gang: {of}slot {slot} was refused, and so would another attempt be");
            ExitCode::from(EXIT_REFUSED)
        }
        Ok(End::Failed(reason)) => {
            eprintln!("clumsy-gang: {reason}");
            ExitCode::FAILURE
        }
        Ok(End::Lost(reason)) => {
            eprintln!("clumsy-gang: {reason}");
            ExitCode::from(EXIT_LOST)
        }
        Err(error) => {
            eprintln!("clumsy-gang: {error}");
            match refusal(&error) {
                Some(_) => ExitCode::from(EXIT_REFUSED),
                None => ExitCode::FAILURE,
            }
        }
    }
}

/// Have SIGUSR1 release everything that holds. A launcher that holds nothing leaves the
/// signal as it found it.
fn release_on_signal() {
    #[cfg(unix)]
    {
        extern "C" fn released(_: libc::c_int) {
            release();
        }
        // SAFETY: the handler adds to a count and does nothing else, and the action is all
        // zeroes but for it and for the flag that has an interrupted system call go on.
        unsafe {
            let mut action: libc::sigaction = core::mem::zeroed();
            action.sa_sigaction = released as extern "C" fn(libc::c_int) as libc::sighandler_t;
            action.sa_flags = libc::SA_RESTART;
            libc::sigaction(libc::SIGUSR1, &action, core::ptr::null_mut());
        }
    }
    // A gang runs on unix hosts, and no other host has a signal to release one by.
    #[cfg(not(unix))]
    let _ = release;
}

/// A hold as `[SLOT:]POINT[=MS]` says it.
fn hold(option: &str, value: &str) -> Result<Hold, String> {
    let wrong = || format!("{option} {value}: not a [SLOT:]POINT[=MS] hold");
    let (place, lasts) = match value.split_once('=') {
        Some((place, lasts)) => (
            place,
            Some(lasts.parse().map(Duration::from_millis).map_err(|_| wrong())?),
        ),
        None => (value, None),
    };
    let (slot, point) = match place.split_once(':') {
        Some((slot, point)) => (Some(slot.parse().map_err(|_| wrong())?), point),
        None => (None, place),
    };
    if point.is_empty() || point.contains(char::is_whitespace) {
        return Err(wrong());
    }
    Ok(Hold {
        point: point.into(),
        slot,
        lasts,
    })
}

fn command_line(mut arguments: impl Iterator<Item = OsString>) -> Result<(Job, Command), String> {
    fn number<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String> {
        value
            .parse()
            .map_err(|_| format!("{option} {value}: not a number it can hold"))
    }
    fn setting<'a>(option: &str, value: &'a str) -> Result<(&'a str, &'a str), String> {
        value
            .split_once('=')
            .ok_or_else(|| format!("{option} {value}: not a NAME=VALUE setting"))
    }

    let mut slots: Option<u32> = None;
    let mut gangs = 1u32;
    let mut starts: Option<u32> = None;
    let mut memory_node_per_run = false;
    let mut name = "gang".to_owned();
    let mut settings = Vec::new();
    let mut of_members = Vec::new();
    let mut fabric = Fabric::LOOPBACK;
    let mut record = false;
    let mut rendezvous_deadline = 60_000u64;
    let mut pass_deadline = 60_000u64;
    let mut restarts = 0u32;
    let mut lineage: Option<PathBuf> = None;
    let mut base: Option<(u64, u64)> = None;
    let mut holds = Vec::new();
    let mut trace: Option<PathBuf> = None;
    let mut separated = false;
    while let Some(option) = arguments.next() {
        let option = option.into_string().map_err(|_| "an option is not text".to_owned())?;
        if option == "--" {
            separated = true;
            break;
        }
        if option == "--record" {
            record = true;
            continue;
        }
        if option == "--memory-node-per-run" {
            memory_node_per_run = true;
            continue;
        }
        let value = arguments.next().and_then(|value| value.into_string().ok());
        let value = value.ok_or_else(|| format!("{option}: its value is missing or not text"))?;
        match &*option {
            "--slots" => slots = Some(number(&option, &value)?),
            "--gangs" => gangs = number(&option, &value)?,
            "--starts" => starts = Some(number(&option, &value)?),
            "--job" => name = value,
            "--fabric" => fabric = value.parse().map_err(|error| format!("{option} {value}: {error}"))?,
            "--setting" => {
                let (name, value) = setting(&option, &value)?;
                settings.push((name.to_owned(), value.to_owned()));
            }
            "--member" => {
                let (slot, assignment) = value
                    .split_once(':')
                    .ok_or_else(|| format!("{option} {value}: not a SLOT:NAME=VALUE setting"))?;
                let (name, value) = setting(&option, assignment)?;
                of_members.push((number::<u32>(&option, slot)?, name.to_owned(), value.to_owned()));
            }
            "--rendezvous-deadline-ms" => rendezvous_deadline = number(&option, &value)?,
            "--pass-deadline-ms" => pass_deadline = number(&option, &value)?,
            "--restarts" => restarts = number(&option, &value)?,
            "--lineage" => lineage = Some(value.into()),
            "--base" => {
                let (epoch, window) = value
                    .split_once('-')
                    .ok_or_else(|| format!("{option} {value}: not an EPOCH-WINDOW"))?;
                base = Some((number(&option, epoch)?, number(&option, window)?));
            }
            "--hold" => holds.push(hold(&option, &value)?),
            "--trace" => trace = Some(value.into()),
            _ => return Err(format!("{option}: no such option")),
        }
    }
    let slots = slots.filter(|slots| *slots > 0).ok_or("--slots is not given or is 0")?;
    if gangs == 0 {
        return Err("--gangs 0: a job has at least one gang".to_owned());
    }
    if starts == Some(0) {
        return Err("--starts 0: a gang takes at least one run of its program to start".to_owned());
    }
    if base.is_some() && lineage.is_none() {
        return Err("--base: a job resumes from a window of its --lineage, and none is given".to_owned());
    }
    let program = arguments.next().filter(|_| separated).ok_or("no program after `--`")?;
    let mut program = Command::new(program);
    program.args(arguments);

    if let Some((slot, ..)) = of_members.iter().find(|(slot, ..)| *slot >= slots) {
        return Err(format!("--member {slot}: a gang of {slots} has no slot {slot}"));
    }
    if let Some(slot) = holds.iter().filter_map(|hold| hold.slot).find(|slot| *slot >= slots) {
        return Err(format!("--hold {slot}: a gang of {slots} has no slot {slot}"));
    }
    let of_member = |slot: u32| {
        let own = of_members.iter().filter(move |(of, ..)| *of == slot);
        Entries::new(own.map(|(_, name, value)| (&**name, &**value)))
            .map_err(|error| format!("--member {slot}: {error}"))
    };
    let job = Job {
        name: name.into(),
        rendezvous_deadline: Duration::from_millis(rendezvous_deadline),
        pass_deadline: Duration::from_millis(pass_deadline),
        settings: Entries::new(settings).map_err(|error| format!("--setting: {error}"))?,
        members: (0..slots).map(of_member).collect::<Result<_, _>>()?,
        gangs,
        starts,
        memory_node_per_run,
        fabric,
        record,
        restarts,
        lineage: lineage.map(Into::into),
        base,
        holds: holds.into(),
        trace: trace.map(Into::into),
    };
    Ok((job, program))
}
