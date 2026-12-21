//! Gangs whose members are processes: this test binary, started by the `clumsy-gang` launcher.
use clumsy_runtime::gang::{
    Bootstrap,
    EXIT_REFUSED,
    Entries,
    HostLanding,
    join,
    refusal,
};
use futures_util::future::{
    try_join,
    try_join_all,
};
use std::{
    io::{
        self,
        Write as _,
    },
    process::{
        Command,
        Output,
        exit,
    },
    time::{
        Duration,
        Instant,
    },
};

/// The test the launcher runs this binary for.
const MEMBER: &str = "a_member_the_launcher_started";
/// A deadline no test here waits out.
const LONG: &str = "60000";

/// Run this binary as the members of a gang under the launcher, with `options`. Gives what
/// the launcher and its members wrote and how long the launcher took.
fn gang(options: &[&str]) -> (Output, Duration) {
    let began = Instant::now();
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(options)
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .output()
        .unwrap();
    // The members wrote to the launcher's pipes, so they are all gone once the pipes read out.
    (launcher, began.elapsed())
}

fn written(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// The process each slot said it is.
fn processes(output: &Output) -> Vec<(u32, u32)> {
    let said = written(&output.stdout);
    // A test harness that runs on one thread writes the test's name in front of the line.
    let process = |line: &str| {
        let (slot, process) = line.split_once(" is process ")?;
        Some((slot.rsplit(' ').next()?.parse().ok()?, process.parse().ok()?))
    };
    let mut processes: Vec<(u32, u32)> = said.lines().filter_map(process).collect();
    processes.sort();
    processes
}

/// A member's part: it meets its gang, tells every peer which process it is and parts.
async fn member(bootstrap: &Bootstrap, role: &str) -> io::Result<()> {
    let build = if role == "other-build" { "other" } else { "this" };
    let attempt = join(bootstrap, &Entries::new([("build", build)])?).await?;
    let slot = attempt.slot();
    let peers = || (0..attempt.gang().slots).filter(move |peer| *peer != slot);
    for peer in peers() {
        let seat = &attempt.table().seats()[peer as usize];
        println!(
            "slot {slot} meets slot {peer} on {}",
            seat.member.get("device").unwrap_or("nothing")
        );
        attempt.route(peer)?.agree("plan", b"one plan").await?;
    }
    attempt.start().await?;
    if role == "leaves" {
        exit(3);
    }
    let own = std::process::id().to_be_bytes();
    let told = try_join_all(peers().map(|peer| {
        let (attempt, own) = (&attempt, &own);
        async move { attempt.route(peer)?.send(b"process", own).await }
    }));
    let heard = async {
        for peer in peers() {
            let mut landing = HostLanding::new(own.len());
            attempt
                .route(peer)?
                .receive(b"process", own.len(), &mut landing)
                .await?;
            if landing.into_bytes() == own {
                return Err(io::Error::other(format!("slot {peer} is the process of slot {slot}")));
            }
        }
        Ok(())
    };
    try_join(told, heard).await?;
    attempt.finish().await
}

#[test]
fn a_member_the_launcher_started() {
    // Only the launcher hands this process a bootstrap. In a run of the tests it is alone and
    // there is nothing to do.
    let Some(bootstrap) = Bootstrap::from_env().unwrap() else {
        return;
    };
    let role = bootstrap.member.get("role").unwrap_or("member");
    println!("slot {} is process {}", bootstrap.slot, std::process::id());
    match role {
        // A program that takes no notice of its gang.
        "alone" => exit(0),
        // A member that never comes, and would stay long after its gang.
        "absent" => {
            std::thread::sleep(Duration::from_secs(20));
            exit(1)
        }
        _ => {}
    }
    let Err(error) = clumsy_runtime::run(member(&bootstrap, role)) else {
        exit(0)
    };
    // One write, so the lines of the members do not run into each other.
    let line = format!("slot {}: {error}\n", bootstrap.slot);
    io::stderr().write_all(line.as_bytes()).unwrap();
    exit(if refusal(&error).is_some() {
        EXIT_REFUSED.into()
    } else {
        1
    })
}

#[test]
fn processes_meet_move_bytes_and_part() {
    for slots in [2u32, 3] {
        let count = slots.to_string();
        let mut options = vec!["--slots", &count, "--setting", "mesh=1x1x2", "--pass-deadline-ms", LONG];
        let devices: Vec<String> = (0..slots).map(|slot| format!("{slot}:device=card{slot}")).collect();
        for device in &devices {
            options.extend(["--member", device]);
        }
        let (launcher, _) = gang(&options);
        let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
        assert!(launcher.status.success(), "{said}{told}");

        // One process per slot, and none of them this one.
        let processes = processes(&launcher);
        assert_eq!(
            processes.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            (0..slots).collect::<Vec<_>>()
        );
        let mut distinct: Vec<u32> = processes.iter().map(|(_, process)| *process).collect();
        distinct.push(std::process::id());
        distinct.sort();
        distinct.dedup();
        assert_eq!(distinct.len(), slots as usize + 1, "{said}");
        // Every member read what the launcher handed the others.
        for (slot, peer) in (0..slots).flat_map(|slot| (0..slots).map(move |peer| (slot, peer))) {
            let met = said.contains(&format!("slot {slot} meets slot {peer} on card{peer}"));
            assert_eq!(met, slot != peer, "{said}");
        }
    }
}

#[test]
fn a_member_that_leaves_badly_ends_its_gang() {
    let (launcher, took) = gang(&["--slots", "3", "--member", "1:role=leaves", "--pass-deadline-ms", LONG]);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    // The launcher names the member that left. Its peers saw their sessions close and are
    // named beside it when they were gone before the launcher ended them.
    assert!(told.contains("clumsy-gang: "), "{told}");
    assert!(told.contains("slot 1 left with exit status: 3"), "{told}");
    // Nobody waited out the deadline of a pass.
    assert!(took < Duration::from_secs(20), "{took:?}");
}

#[test]
fn a_refused_member_ends_its_job_as_refused() {
    let (launcher, _) = gang(&["--slots", "2", "--member", "1:role=other-build"]);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(EXIT_REFUSED.into()), "{told}");
    assert!(told.contains("differ in the job-wide setting `build`"), "{told}");
    assert!(told.contains("was refused, and so would another attempt be"), "{told}");
}

#[test]
fn a_gang_that_does_not_meet_ends_at_its_deadline() {
    let options = [
        "--slots",
        "2",
        "--member",
        "1:role=absent",
        "--rendezvous-deadline-ms",
        "300",
    ];
    let (launcher, took) = gang(&options);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    // The meeting point and the member that came give up at the same deadline.
    let gave_up =
        told.contains("clumsy-gang: the gang did not start: the gang was not complete at the rendezvous deadline");
    assert!(gave_up || told.contains(" left with exit status: 1"), "{told}");
    // The member that never came was killed: it would have stayed twenty seconds.
    assert!(took < Duration::from_secs(10), "{took:?}");
    #[cfg(target_os = "linux")]
    for (_, process) in processes(&launcher) {
        assert!(!std::path::Path::new(&format!("/proc/{process}")).exists());
    }
}

#[test]
fn a_program_that_ignores_its_gang_is_no_gang() {
    let (launcher, _) = gang(&["--slots", "2", "--member", "0:role=alone", "--member", "1:role=alone"]);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    // Whichever of the two the launcher saw leave first.
    assert!(told.contains("clumsy-gang: slot "), "{told}");
    assert!(told.contains(" left before the gang started"), "{told}");
}

#[test]
fn a_command_line_that_does_not_read_starts_nothing() {
    let launcher = |arguments: &[&str]| {
        let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
        let mut launcher = launcher;
        let output = launcher.args(arguments).output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        written(&output.stderr)
    };
    assert!(launcher(&[]).starts_with("clumsy-gang: --slots is not given or is 0\n\nusage: clumsy-gang --slots N"));
    assert!(launcher(&["--slots", "2"]).starts_with("clumsy-gang: no program after `--`"));
    assert!(
        launcher(&["--slots", "2", "--member", "2:device=card", "--", "true"])
            .starts_with("clumsy-gang: --member 2: a gang of 2 has no slot 2")
    );
    assert!(
        launcher(&["--slots", "2", "--setting", "a,b=1", "--", "true"])
            .starts_with("clumsy-gang: --setting: `a,b` is no name for a setting")
    );
    assert!(
        launcher(&["--slots", "two", "--", "true"]).starts_with("clumsy-gang: --slots two: not a number it can hold")
    );
    assert!(launcher(&["--gang", "2", "--", "true"]).starts_with("clumsy-gang: --gang: no such option"));

    // Asked for its usage anywhere among its options, the launcher prints it and starts
    // nothing. After `--` the word is the program's own.
    let mut asked = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    let output = asked.args(["--slots", "2", "--help", "--", "true"]).output().unwrap();
    assert_eq!(output.status.code(), Some(0));
    assert!(written(&output.stdout).starts_with("usage: clumsy-gang --slots N"));
    assert!(
        launcher(&["--slots", "0", "--", "true", "--help"]).starts_with("clumsy-gang: --slots is not given or is 0")
    );
}
