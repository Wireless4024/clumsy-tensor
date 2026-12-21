//! Starts a program as the members of one gang on this host, and leaves as the gang ended.

use clumsy_runtime::gang::{
    EXIT_REFUSED,
    End,
    Entries,
    Job,
    launch,
};
use std::{
    env,
    ffi::OsString,
    process::{
        Command,
        ExitCode,
    },
    time::Duration,
};

const USAGE: &str = "\
usage: clumsy-gang --slots N [OPTION]... -- PROGRAM [ARGUMENT]...

Starts PROGRAM once per slot on this host, each as one member of a gang.
Leaves with 0 when the gang started and every member left well, with 78 when
a member was refused, with 1 when the gang failed in any other way, and with
2 when this command line does not read.

  --slots N                    the number of members
  --job NAME                   the name the members know the job by [gang]
  --setting NAME=VALUE         a setting every member is handed alike
  --member SLOT:NAME=VALUE     a setting of one member, published to the others
  --rendezvous-deadline-ms MS  how long the members have to meet, prepare and
                               start [60000]
  --pass-deadline-ms MS        how long a member waits on a peer inside a pass
                               [60000]
  --restarts N                 how many times a gang that failed is started
                               again [0]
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
    match launch(&job, &mut program) {
        Ok(End::Finished) => ExitCode::SUCCESS,
        Ok(End::Refused { slot }) => {
            eprintln!("clumsy-gang: slot {slot} was refused, and so would another attempt be");
            ExitCode::from(EXIT_REFUSED)
        }
        Ok(End::Failed(reason)) => {
            eprintln!("clumsy-gang: {reason}");
            ExitCode::FAILURE
        }
        Err(error) => {
            eprintln!("clumsy-gang: {error}");
            ExitCode::FAILURE
        }
    }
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
    let mut name = "gang".to_owned();
    let mut settings = Vec::new();
    let mut of_members = Vec::new();
    let mut rendezvous_deadline = 60_000u64;
    let mut pass_deadline = 60_000u64;
    let mut restarts = 0u32;
    let mut separated = false;
    while let Some(option) = arguments.next() {
        let option = option.into_string().map_err(|_| "an option is not text".to_owned())?;
        if option == "--" {
            separated = true;
            break;
        }
        let value = arguments.next().and_then(|value| value.into_string().ok());
        let value = value.ok_or_else(|| format!("{option}: its value is missing or not text"))?;
        match &*option {
            "--slots" => slots = Some(number(&option, &value)?),
            "--job" => name = value,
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
            _ => return Err(format!("{option}: no such option")),
        }
    }
    let slots = slots.filter(|slots| *slots > 0).ok_or("--slots is not given or is 0")?;
    let program = arguments.next().filter(|_| separated).ok_or("no program after `--`")?;
    let mut program = Command::new(program);
    program.args(arguments);

    if let Some((slot, ..)) = of_members.iter().find(|(slot, ..)| *slot >= slots) {
        return Err(format!("--member {slot}: a gang of {slots} has no slot {slot}"));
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
        restarts,
    };
    Ok((job, program))
}
