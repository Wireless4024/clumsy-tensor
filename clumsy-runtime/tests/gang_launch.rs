//! Gangs whose members are processes: this test binary, started by the `clumsy-gang` launcher.
#[cfg(target_os = "linux")]
use clumsy_runtime::topology::{
    CpuSet,
    Topology,
};
use clumsy_runtime::{
    gang::{
        Attempt,
        Base,
        Bootstrap,
        EXIT_REFUSED,
        Entries,
        Finding,
        HostLanding,
        Invitation,
        Ledger,
        Publisher,
        Refusal,
        Relay,
        Spoke,
        Started,
        Verdict,
        arrive,
        join,
        leaving,
        refusal,
    },
    time::{
        sleep,
        timeout,
    },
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
/// The length of a transfer that takes more chunks than a route has slots.
const MUCH: usize = (20 << 20) + 5;
/// A deadline no test here waits out.
const LONG: &str = "60000";
/// The gang incarnation whose program leaves before a member of it arrives, in the
/// environment of the launcher that starts it.
const UNSTARTED: &str = "CLUMSY_TEST_UNSTARTED";
/// How long a request is in coming to a gang that serves: longer than a member that runs may
/// go without a wait on a peer when the deadline of a pass is half a second.
const REQUEST: Duration = Duration::from_secs(3);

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
    let attempt = join(bootstrap, &Entries::new([("build", build)])?, None).await?;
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
    match role {
        "leaves" => exit(3),
        // Killed in the first incarnation of its gang, while its peers wait to hear from it.
        #[cfg(unix)]
        "dies-once" if attempt.gang().incarnation == 1 => signal_self(libc::SIGKILL),
        // Stopped as a whole: no thread of it runs any more.
        #[cfg(unix)]
        "stops" => signal_self(libc::SIGSTOP),
        // An owner thread busy with something that does not end.
        "spins" => loop {
            std::thread::sleep(Duration::from_secs(1));
        },
        // An owner thread that waits for something outside its gang, and is then busy with
        // something that does not end.
        "waits-and-spins" => {
            attempt.idle(sleep(Duration::from_millis(50))).await?;
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        // An owner thread that gives up a wait for something outside its gang, and is then
        // busy with something that does not end.
        "gives-up-a-wait-and-spins" => {
            let wait = attempt.idle(std::future::pending::<()>());
            assert!(timeout(Duration::from_millis(50), wait).await.is_err());
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        // The same of a wait for a pass that no peer announces.
        "gives-up-an-announcement-and-spins" => {
            assert!(timeout(Duration::from_millis(50), attempt.announced()).await.is_err());
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        "serves" => return serves(&attempt).await,
        // An owner thread busy for a while that it spends running: time it is stopped for
        // does not count.
        "computes" => (0..15).for_each(|_| std::thread::sleep(Duration::from_millis(100))),
        // Busy for longer than a member that waits on peers may go without a wait.
        "ponders" => std::thread::sleep(REQUEST),
        // The same, once it has waited for something outside its gang.
        "waits-and-ponders" => {
            attempt.idle(sleep(Duration::from_millis(50))).await?;
            std::thread::sleep(REQUEST);
        }
        // A point its job may hold it at, between the start and what it tells its peers.
        "passes-a-point" => attempt.point("the.point").await?,
        // A transfer of many chunks to and from every peer, which each end can tell from any
        // other.
        "moves-much" => {
            let block = |from: u32| -> Vec<u8> {
                let byte = |at: u32| (at.wrapping_add(from * 7919).wrapping_mul(2_654_435_761) >> 24) as u8;
                (0..MUCH as u32).map(byte).collect()
            };
            let own = block(slot);
            let sent = try_join_all(peers().map(|peer| {
                let (attempt, own) = (&attempt, &own);
                async move { attempt.route(peer)?.send(b"much", own).await }
            }));
            let taken = async {
                for peer in peers() {
                    let route = attempt.route(peer)?;
                    let mut landing = HostLanding::new(MUCH);
                    route.receive(b"much", MUCH, &mut landing).await?;
                    if landing.into_bytes() != block(peer) {
                        return Err(io::Error::other(format!(
                            "slot {slot} took other bytes than slot {peer} sent"
                        )));
                    }
                    println!("slot {slot} took {MUCH} bytes of slot {peer}");
                    match route.staged() {
                        None => println!("slot {slot} shares memory with slot {peer}"),
                        Some(why) => println!("slot {slot} shares no memory with slot {peer}: {why}"),
                    }
                }
                io::Result::Ok(())
            };
            try_join(sent, taken).await?;
        }
        _ => {}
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
    let moved = try_join(told, heard);
    // A program whose work runs in a span of a trace of its own, as one under a runtime
    // that makes such a span does.
    #[cfg(feature = "fastrace")]
    let moved = {
        use fastrace::{
            Span,
            future::FutureExt as _,
            prelude::SpanContext,
        };
        moved.in_span(match role {
            "rooted" => Span::root("program", SpanContext::random()),
            _ => Span::noop(),
        })
    };
    moved.await?;
    attempt.finish().await?;
    match role {
        // Work of its own once it has parted, which nobody bounds.
        "lingers" => attempt.idle(sleep(Duration::from_millis(400))).await?,
        // Stopped as a whole once it has parted, for longer than a member that runs may be
        // silent: a process that its host is slow to take apart shows no more of itself.
        #[cfg(unix)]
        "parts-and-stops" => stop_for("2.5"),
        _ => {}
    }
    Ok(())
}

/// A member of a gang that serves two requests, one pass each. The lowest slot waits for each
/// request, announces its pass and sends every peer the number of it.
async fn serves(attempt: &Attempt) -> io::Result<()> {
    if attempt.slot() == 0 {
        for pass in 1..=2u64 {
            attempt.idle(sleep(REQUEST)).await?;
            let number = pass.to_be_bytes();
            attempt.begin(pass, &number).await?;
            let told = async {
                for peer in 1..attempt.gang().slots {
                    attempt.route(peer)?.send(b"pass", &number).await?;
                }
                io::Result::Ok(())
            };
            of_pass("serves.pass", pass, told).await?;
        }
        return attempt.finish().await;
    }
    while let Some(announced) = attempt.announced().await? {
        let heard = async {
            let mut landing = HostLanding::new(announced.note.len());
            let route = attempt.route(announced.from)?;
            route.receive(b"pass", announced.note.len(), &mut landing).await?;
            io::Result::Ok(landing.into_bytes())
        };
        if of_pass("serves.pass", announced.pass, heard).await? != announced.pass.to_be_bytes() {
            return Err(io::Error::other("a pass is not the one that was announced"));
        }
    }
    attempt.finish().await
}

/// Run `part`, what this member does of the pass `pass`, under a span `name` of that pass in
/// a build that has spans.
async fn of_pass<T>(name: &'static str, pass: u64, part: impl Future<Output = T>) -> T {
    #[cfg(feature = "fastrace")]
    let part = {
        use fastrace::future::FutureExt as _;
        part.in_span(clumsy_runtime::gang::pass_span(name, pass))
    };
    #[cfg(not(feature = "fastrace"))]
    let _ = (name, pass);
    part.await
}

/// Send this process `signal` and wait for what it does.
#[cfg(unix)]
fn signal_self(signal: libc::c_int) {
    // SAFETY: a signal to this process itself, by a number libc names.
    unsafe { libc::raise(signal) };
    std::thread::sleep(Duration::from_secs(1));
}

/// Stop this process as a whole, and have another process continue it a moment later.
#[cfg(unix)]
fn stop_briefly() {
    stop_for("0.3");
}

/// Stop this process as a whole, and have another process continue it `seconds` later.
#[cfg(unix)]
fn stop_for(seconds: &str) {
    // Where the host shows the state of a process, the time is counted from when this one
    // is seen to have stopped.
    let process = std::process::id();
    let stat = format!("/proc/{process}/stat");
    let stopped = format!("while [ -r {stat} ] && ! grep -q ') T' {stat}; do sleep 0.01; done");
    let wake = format!("{stopped}; sleep {seconds}; kill -CONT {process}");
    let mut waker = std::process::Command::new("sh").args(["-c", &wake]).spawn().unwrap();
    // SAFETY: a signal to this process itself, by a number libc names.
    unsafe { libc::raise(libc::SIGSTOP) };
    waker.wait().unwrap();
}

/// Whether process `process` still runs. One that has ended does not: the host shows it as `Z` until it is
/// reaped, and as `X` for the instant the reaping takes.
#[cfg(target_os = "linux")]
fn runs(process: u32) -> bool {
    let Ok(stat) = std::fs::read_to_string(format!("/proc/{process}/stat")) else {
        return false;
    };
    // The state follows the name, which is in the last pair of parentheses.
    !stat
        .rsplit(')')
        .next()
        .is_some_and(|rest| rest.trim_start().starts_with(['Z', 'X']))
}

/// The CPUs the calling thread may run on, and the memory policy the kernel says it runs
/// under.
#[cfg(target_os = "linux")]
fn kept_to() -> (CpuSet, String) {
    // A mapping with no policy of its own is listed under the policy of the thread asked of.
    let maps = std::fs::read_to_string("/proc/thread-self/numa_maps").unwrap();
    let policy = maps.lines().next().and_then(|line| line.split(' ').nth(1)).unwrap();
    (CpuSet::of_current_thread().unwrap(), policy.into())
}

/// What a thread this process starts keeps to: its CPUs, the memory nodes it first writes
/// its pages on, and its memory policy.
#[cfg(target_os = "linux")]
fn home() -> String {
    use clumsy_runtime::pages::{
        PagePolicy,
        Pages,
        page_size,
        residency,
    };
    let started = || {
        let pages = Pages::map(64 * page_size(), 1, PagePolicy::FirstTouch, &[]).unwrap();
        for offset in (0..pages.bytes()).step_by(page_size()) {
            // SAFETY: the offset is inside the mapping, which nothing else uses.
            unsafe { pages.as_ptr().add(offset).write(1) };
        }
        let written = residency(pages.as_ptr(), pages.bytes()).unwrap();
        let mut nodes: Vec<u32> = written.iter().map(|node| node.expect("a written page")).collect();
        nodes.dedup();
        (kept_to(), nodes)
    };
    let ((cpus, policy), nodes) = std::thread::spawn(started).join().unwrap();
    format!("CPUs {cpus}, writes its pages on nodes {nodes:?} and runs under {policy}")
}

#[test]
fn a_member_the_launcher_started() {
    // The program of one gang incarnation leaves before a member of it arrives.
    let invited = Invitation::from_env()
        .ok()
        .flatten()
        .map(|invitation| invitation.incarnation);
    if invited.is_some_and(|invited| std::env::var(UNSTARTED).is_ok_and(|unstarted| unstarted == invited.to_string())) {
        exit(4);
    }
    let bootstrap = match arrive() {
        Ok(Some(bootstrap)) => bootstrap,
        // Only the launcher invites this process. In a run of the tests it is alone and there
        // is nothing to do.
        Ok(None) => return,
        // A program its launcher turned away has nobody to tell.
        Err(error) => {
            let line = format!("no member: {error}\n");
            io::stderr().write_all(line.as_bytes()).unwrap();
            exit(if refusal(&error).is_some() {
                EXIT_REFUSED.into()
            } else {
                1
            })
        }
    };
    // A run is told the gang it starts the members of, which is the gang its member sits in.
    let told = std::env::var("CLUMSY_GANG").ok();
    if told.as_deref() != Some(&*bootstrap.gang.gang.to_string()) {
        let line = format!(
            "a run told gang {told:?} has a member in gang {}\n",
            bootstrap.gang.gang
        );
        io::stderr().write_all(line.as_bytes()).unwrap();
        exit(1);
    }
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::report_spans_from_env().unwrap();
    let role = bootstrap.member.get("role").unwrap_or("member");
    // A member whose spans go to a reporter that takes the first of them and never answers,
    // as a file system that has stopped answering does.
    #[cfg(feature = "fastrace")]
    if role == "spans-stall" {
        struct Stalled;
        impl fastrace::collector::Reporter for Stalled {
            fn report(&mut self, _: Vec<fastrace::collector::SpanRecord>) {
                loop {
                    std::thread::park();
                }
            }
        }
        fastrace::set_reporter(Stalled, fastrace::collector::Config::default());
    }
    println!("slot {} is process {}", bootstrap.slot, std::process::id());
    #[cfg(target_os = "linux")]
    if bootstrap.job.get("says") == Some("home") {
        println!("process {} keeps to {}", std::process::id(), home());
    }
    if let Some(lineage) = &bootstrap.lineage {
        println!("epoch {} is handed the lineage at {lineage}", bootstrap.gang.epoch);
    }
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
    // A job of several gangs says what its members do in a setting they all hold.
    let ran = match bootstrap.job.get("cohort") {
        #[cfg(unix)]
        Some(part @ ("spoke-comes-back" | "spoke-stays-out" | "takes-back")) => {
            clumsy_runtime::run(windows(&bootstrap, part != "spoke-stays-out", part != "takes-back"))
        }
        Some(part) => clumsy_runtime::run(cohort(&bootstrap, part)),
        None => clumsy_runtime::run(member(&bootstrap, role)),
    };
    let Err(error) = ran else {
        #[cfg(feature = "fastrace")]
        clumsy_runtime::gang::flush_spans();
        exit(0)
    };
    // One write, so the lines of the members do not run into each other.
    let line = format!("slot {}: {error}\n", bootstrap.slot);
    io::stderr().write_all(line.as_bytes()).unwrap();
    // The launcher hears how this member leaves from the member, wherever it runs.
    let refused = refusal(&error).is_some();
    leaving(refused, &error.to_string());
    #[cfg(feature = "fastrace")]
    clumsy_runtime::gang::flush_spans();
    exit(if refused { EXIT_REFUSED.into() } else { 1 })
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

/// Whether the routes of this build may share memory, when the environment of the build says:
/// a file of choices may say otherwise, and is not read here.
fn may_share() -> Option<bool> {
    let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
    let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
        .find(|(key, _)| key.trim() == "clumsy.gang.route")
        .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
    match asked.as_deref().filter(|asked| *asked != "null") {
        Some(asked) => Some(asked == "Shared"),
        None => std::env::var_os("CLUMSY_CONFIG").is_none().then_some(true),
    }
}

/// Two processes that one address joins hand their chunks over in memory both map, where the
/// build lets them, and as bytes where it does not: the bytes are the same.
#[cfg(target_os = "linux")]
#[test]
fn processes_on_one_address_move_many_chunks_as_the_build_lets_them() {
    let options = ["--slots", "2", "--pass-deadline-ms", LONG];
    let members = ["--member", "0:role=moves-much", "--member", "1:role=moves-much"];
    let (launcher, _) = gang(&[options.as_slice(), &members].concat());
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    for (slot, peer) in [(0, 1), (1, 0)] {
        assert!(
            said.contains(&format!("slot {slot} took {MUCH} bytes of slot {peer}")),
            "{said}{told}"
        );
        if let Some(shares) = may_share() {
            let shared = said.contains(&format!("slot {slot} shares memory with slot {peer}"));
            assert_eq!(shared, shares, "{said}{told}");
        }
    }
    // A pair that could not share where it may says so; this one could, or was not to.
    assert!(!told.contains("share no memory"), "{told}");
}

/// The text of the field `key` in `span`, one line of a file of spans.
#[cfg(all(unix, feature = "fastrace-enable"))]
fn field<'a>(span: &'a str, key: &str) -> &'a str {
    let opens = format!("\"{key}\":\"");
    let from = span.find(&opens).unwrap_or_else(|| panic!("no {key} in {span}")) + opens.len();
    &span[from..from + span[from..].find('"').unwrap()]
}

/// The property `key` of `span`, one line of a file of spans.
#[cfg(all(unix, feature = "fastrace-enable"))]
fn property<'a>(span: &'a str, key: &str) -> &'a str {
    let opens = format!("[\"{key}\",\"");
    let from = span.find(&opens).unwrap_or_else(|| panic!("no {key} in {span}")) + opens.len();
    &span[from..from + span[from..].find('"').unwrap()]
}

/// What each file of spans in `directory` holds.
#[cfg(all(unix, feature = "fastrace-enable"))]
fn span_files(directory: &std::path::Path) -> Vec<String> {
    let files = std::fs::read_dir(directory).unwrap();
    files
        .map(|file| std::fs::read_to_string(file.unwrap().path()).unwrap())
        .collect()
}

/// A launcher that collects spans answers its members a context whether or not it reports
/// its own: members that report alone are in one trace, under one incarnation that no file
/// holds.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn members_report_under_a_launcher_that_does_not() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-members-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    // The directory is in the environment of the members alone.
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--setting", "mesh=1x1x2", "--pass-deadline-ms", LONG])
        .args(["--member", "0:device=card0", "--member", "1:device=card1"])
        .args(["--", "env"])
        .arg(format!("{}={}", clumsy_runtime::gang::SPANS_ENV, spans.display()))
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env_remove(clumsy_runtime::gang::SPANS_ENV)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    let files = span_files(&spans);
    assert_eq!(files.len(), 2, "{files:?}");
    let joins = files.iter().flat_map(|file| file.lines());
    let joins: Vec<&str> = joins.filter(|span| field(span, "name") == "gang.join").collect();
    let [one, other] = *joins else {
        panic!("not one join to a member: {files:?}");
    };
    assert_eq!(field(one, "trace_id"), field(other, "trace_id"), "{files:?}");
    assert_eq!(field(one, "parent_id"), field(other, "parent_id"), "{files:?}");
    assert_ne!(field(one, "parent_id"), "0000000000000000", "{one}");
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A gang is one trace across its processes. The launcher's file holds the span the job
/// began with, the span the incarnation began with under it, and under each of the two the
/// span of what the launcher had of it for as long as it lasted. What each member did is
/// under the span its incarnation began with, in the member's own file, also where the
/// member's program runs it in a span of another trace.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_gang_is_one_trace_across_its_processes() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--setting", "mesh=1x1x2", "--pass-deadline-ms", LONG])
        .args([
            "--member",
            "0:device=card0",
            "--member",
            "1:device=card1",
            "--member",
            "1:role=rooted",
        ])
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    // One file to a process: the launcher's, and one for each member.
    let files = span_files(&spans);
    assert_eq!(files.len(), 3, "{files:?}");
    let named = |name: &str| -> Vec<&str> {
        let lines = files.iter().flat_map(|file| file.lines());
        lines.filter(|span| field(span, "name") == name).collect()
    };
    let one = |name: &str| -> &str {
        let [span] = *named(name) else {
            panic!("not one {name}: {files:?}");
        };
        span
    };
    let (job, launch) = (one("gang.job"), one("gang.job.begins"));
    let (incarnation, start) = (one("gang.incarnation"), one("gang.incarnation.begins"));
    let joins = named("gang.join");
    assert_eq!(joins.len(), 2, "{files:?}");

    // The span the job began with begins the trace. The job is under it, and so is the span
    // the incarnation began with, which the incarnation is under.
    let trace = field(launch, "trace_id");
    assert_eq!(field(launch, "parent_id"), "0000000000000000", "{launch}");
    for (span, above) in [(job, launch), (start, launch), (incarnation, start)] {
        assert_eq!(field(span, "trace_id"), trace, "{span}");
        assert_eq!(field(span, "parent_id"), field(above, "span_id"), "{span}");
    }
    for span in [start, incarnation] {
        assert_eq!(property(span, "incarnation"), "1", "{span}");
    }
    // What the launcher saw of the incarnation is in the span that lasted as long.
    assert!(incarnation.contains("begins, its lifelines at"), "{incarnation}");
    assert!(job.contains("ends: "), "{job}");

    // Each member joined under the span its incarnation began with, and reported for itself.
    let mut slots = Vec::new();
    for join in joins {
        assert_eq!(field(join, "trace_id"), trace, "{join}");
        assert_eq!(field(join, "parent_id"), field(start, "span_id"), "{join}");
        assert!(
            files.iter().any(|file| file.contains(join) && !file.contains(job)),
            "{files:?}"
        );
        slots.push((0..2).find(|slot| join.contains(&format!("[\"slot\",\"{slot}\"]"))));
    }
    slots.sort();
    assert_eq!(slots, [Some(0), Some(1)]);

    // What a member sends is a span at both ends, which the label and the two ends tie
    // together. Each end says how many bytes moved and how long it waited for its peer.
    let (sends, receives, agreed) = (named("gang.send"), named("gang.receive"), named("gang.agree"));
    assert_eq!((sends.len(), receives.len(), agreed.len()), (2, 2, 2), "{files:?}");
    for send in sends {
        let (here, there) = (property(send, "here"), property(send, "there"));
        let other = |receive: &&&str| (property(receive, "here"), property(receive, "there")) == (there, here);
        let [receive] = *receives.iter().filter(other).collect::<Vec<_>>() else {
            panic!("no one receive for {send}: {files:?}");
        };
        for end in [send, *receive] {
            assert_eq!(field(end, "trace_id"), trace, "{end}");
            assert_eq!(field(end, "parent_id"), field(start, "span_id"), "{end}");
            let moved = (property(end, "label"), property(end, "bytes"), property(end, "moved"));
            assert_eq!(moved, ("process", "4", "4"), "{end}");
            assert_eq!(property(end, "ended"), "done", "{end}");
            property(end, "wait_ns").parse::<u64>().unwrap();
            // The member in slot 1 moves its bytes in a span of a trace of its program's own,
            // which the span of the transfer keeps as a link and is not under.
            let rooted = property(end, "here") == "slot 1";
            assert_eq!(end.contains("\"links\":[]"), !rooted, "{end}");
            assert_eq!(end.matches("\"trace_id\"").count(), if rooted { 2 } else { 1 }, "{end}");
            assert_eq!(end.matches(trace).count(), 1, "{end}");
        }
        // The two ends are two processes.
        assert!(!files.iter().any(|file| file.contains(send) && file.contains(*receive)));
    }
    for agreement in agreed {
        assert_eq!(field(agreement, "parent_id"), field(start, "span_id"), "{agreement}");
        assert_eq!(property(agreement, "what"), "plan", "{agreement}");
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A window of a job of several gangs is one span tree across the gangs. The member of the
/// hub that opens it does so in a span, and what every member of every gang does of the
/// window is under that span, in the file of the member that did it.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_window_is_under_the_span_it_was_opened_under() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-window-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--gangs", "3", "--setting", "cohort=window"])
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    let files = span_files(&spans);
    assert_eq!(files.len(), 7, "{files:?}");
    let named = |name: &str| -> Vec<&str> {
        let lines = files.iter().flat_map(|file| file.lines());
        lines.filter(|span| field(span, "name") == name).collect()
    };
    let [window] = *named("gang.window") else {
        panic!("not one window: {files:?}");
    };
    assert_eq!(
        (property(window, "window"), property(window, "gangs")),
        ("0", "3"),
        "{window}"
    );
    // Each of the six members did its part of the window under the span it was opened under.
    let parts = named("cohort.share");
    let mut members = std::collections::HashSet::new();
    for part in &parts {
        assert_eq!(field(part, "trace_id"), field(window, "trace_id"), "{part}");
        assert_eq!(field(part, "parent_id"), field(window, "span_id"), "{part}");
        members.insert((property(part, "gang"), property(part, "slot")));
    }
    assert_eq!((parts.len(), members.len()), (6, 6), "{parts:?}");
    // What the window came to is under that span as well: the publisher decided it, and
    // every other member reported on it and heard the decision.
    let under = |span: &str| {
        field(span, "trace_id") == field(window, "trace_id") && field(span, "parent_id") == field(window, "span_id")
    };
    let [decide] = *named("gang.decide") else {
        panic!("not one decision: {files:?}");
    };
    assert!(under(decide), "{decide}");
    let said = ["gang", "slot", "finding", "verdict", "ended"].map(|key| property(decide, key));
    assert_eq!(said, ["0", "0", "holds", "commit", "done"], "{decide}");
    let (reports, outcomes) = (named("gang.report"), named("gang.outcome"));
    assert_eq!((reports.len(), outcomes.len()), (5, 5), "{files:?}");
    for report in reports {
        assert!(under(report), "{report}");
        let said = (property(report, "finding"), property(report, "ended"));
        assert_eq!(said, ("holds", "done"), "{report}");
    }
    for outcome in outcomes {
        assert!(under(outcome), "{outcome}");
        let said = (property(outcome, "verdict"), property(outcome, "ended"));
        assert_eq!(said, ("commit", "done"), "{outcome}");
    }
    // How the gangs came together is in the trace of the job: the members of the hub
    // gathered the others, which called them.
    let (gathers, calls) = (named("gang.gather"), named("gang.call"));
    assert_eq!((gathers.len(), calls.len()), (2, 4), "{files:?}");
    for met in gathers.iter().chain(&calls) {
        assert_eq!(field(met, "trace_id"), field(window, "trace_id"), "{met}");
        assert_eq!(property(met, "ended"), "done", "{met}");
        let hub = property(met, "gang") == "0";
        assert_eq!(hub, field(met, "name") == "gang.gather", "{met}");
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A gang that is lost inside a window and taken back into the next is in the trace of each:
/// the first window is decided void, and the one that takes the gang back says so and is
/// decided with it.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_gang_that_is_taken_back_is_in_the_span_of_its_window() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-back-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(job("cohort=spoke-comes-back", &["--restarts", "1"]))
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    let files = span_files(&spans);
    let named = |name: &str| -> Vec<&str> {
        // The last line of the member that was killed may be part-way written.
        let lines = files.iter().flat_map(|file| file.lines());
        let whole = lines.filter(|span| span.ends_with('}'));
        whole.filter(|span| field(span, "name") == name).collect()
    };
    fn of<'a>(spans: Vec<&'a str>, window: &str) -> &'a str {
        let mut of = spans.into_iter().filter(|span| property(span, "window") == window);
        match (of.next(), of.next()) {
            (Some(span), None) => span,
            _ => panic!("not one span of window {window}"),
        }
    }
    let (first, second) = (of(named("gang.window"), "0"), of(named("gang.window"), "1"));
    assert!(!first.contains("taken_back"), "{first}");
    assert_eq!(property(second, "taken_back"), "1", "{second}");
    assert_eq!(property(second, "gangs"), "3", "{second}");
    // The publisher decided each window under the span it opened it under.
    for (window, verdict) in [(first, "void"), (second, "commit")] {
        let decide = of(named("gang.decide"), property(window, "window"));
        assert_eq!(field(decide, "parent_id"), field(window, "span_id"), "{decide}");
        assert_eq!(property(decide, "verdict"), verdict, "{decide}");
    }
    // Both members of the incarnation that came back called their hub, and heard the window
    // that took them back decided. The gangs the launcher starts first are the first three
    // incarnations of the job.
    let back = |span: &&str| property(span, "gang") == "1" && property(span, "incarnation").parse::<u64>().unwrap() > 3;
    let calls = named("gang.call").into_iter().filter(back).count();
    let heard = named("gang.outcome").into_iter().filter(back);
    let heard: Vec<&str> = heard.filter(|span| property(span, "window") == "1").collect();
    assert_eq!((calls, heard.len()), (2, 2), "{files:?}");
    for outcome in heard {
        assert_eq!(field(outcome, "parent_id"), field(second, "span_id"), "{outcome}");
        assert_eq!(property(outcome, "verdict"), "commit", "{outcome}");
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A gang that starts again is in the trace of its launcher: the incarnation that failed
/// with what it failed over, the job's word that the gang starts again, and the incarnation
/// after it. The members of each are under the span their own incarnation began with.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_gang_that_starts_again_is_in_the_trace_of_its_launcher() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-again-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--member", "1:role=dies-once", "--restarts", "1"])
        .args(["--pass-deadline-ms", LONG])
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    let files = span_files(&spans);
    let named = |name: &str| -> Vec<&str> {
        let lines = files.iter().flat_map(|file| file.lines());
        lines.filter(|span| field(span, "name") == name).collect()
    };
    let of = |spans: &[&str], incarnation: &str| -> String {
        let of = |span: &&&str| property(span, "incarnation") == incarnation;
        let [span] = *spans.iter().filter(of).collect::<Vec<_>>() else {
            panic!("not one span of incarnation {incarnation}: {spans:?}");
        };
        (*span).to_owned()
    };
    let ([job], [launch]) = (&*named("gang.job"), &*named("gang.job.begins")) else {
        panic!("not one job: {files:?}");
    };
    let (starts, incarnations) = (named("gang.incarnation.begins"), named("gang.incarnation"));
    assert_eq!((starts.len(), incarnations.len()), (2, 2), "{files:?}");

    // The job says that its gang failed and starts again.
    assert_eq!(job.matches("gang 0 failed and starts again").count(), 1, "{job}");
    // The first incarnation says who went and how, and what it failed over.
    let failed = of(&incarnations, "1");
    assert!(failed.contains("slot 1 is gone: it left without a word"), "{failed}");
    assert!(
        failed.contains(" of its program left with signal: 9 (SIGKILL)"),
        "{failed}"
    );
    assert!(failed.contains("fails: a member left badly"), "{failed}");
    // The second ran to its end.
    let finished = of(&incarnations, "2");
    assert!(finished.contains("every member has finished"), "{finished}");
    assert!(!finished.contains("fails: "), "{finished}");

    let joins = named("gang.join");
    for (incarnation, lasted) in [("1", &failed), ("2", &finished)] {
        let start = of(&starts, incarnation);
        assert_eq!(field(&start, "parent_id"), field(launch, "span_id"), "{start}");
        assert_eq!(field(lasted, "parent_id"), field(&start, "span_id"), "{lasted}");
        // Both members of the second wrote their joining. Of the first, the member that was
        // killed wrote what had ended a while before, and no more.
        let under = |join: &&&str| field(join, "parent_id") == field(&start, "span_id");
        let mut slots: Vec<&str> = joins.iter().filter(under).map(|join| property(join, "slot")).collect();
        slots.sort_unstable();
        slots.dedup();
        assert!(slots.contains(&"0"), "{joins:?}");
        assert!(incarnation == "1" || slots == ["0", "1"], "{joins:?}");
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

/// What the members of a gang wrote is under a span their launcher wrote, also when the
/// launcher is killed: it writes the span a job and an incarnation begin with as they begin.
/// What it had of the job and of the incarnation for as long as they lasted is lost with it.
#[cfg(all(target_os = "linux", feature = "fastrace-enable"))]
#[test]
fn a_killed_launcher_has_written_what_its_members_are_under() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-killed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    // The members are runs of another program, so they outlive the launcher long enough to
    // find it gone by their lifelines.
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "2", "--starts", "1"]);
    launcher.args(["--member", "0:role=spins", "--member", "1:role=spins"]);
    launcher.args(["--", "sh", "-c", r#""$@" & "$@"; wait"#, "sh"]);
    launcher.arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    launcher.env(clumsy_runtime::gang::SPANS_ENV, &spans);
    let (mut launcher, members, _said) = watched(&mut launcher, 2);
    // Both members have joined once each has written so. A line may be part-way written.
    let joined = || {
        let files = span_files(&spans);
        let whole = files
            .iter()
            .flat_map(|file| file.lines())
            .filter(|span| span.ends_with('}'));
        whole.filter(|span| field(span, "name") == "gang.join").count()
    };
    let until = Instant::now() + Duration::from_secs(10);
    while joined() < 2 {
        assert!(Instant::now() < until, "the members have not joined");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(!outlive(&mut launcher, &members), "a member outlived its launcher");

    let files = span_files(&spans);
    assert_eq!(files.len(), 3, "{files:?}");
    let named = |name: &str| -> Vec<&str> {
        // The last line of a process that was killed may be part-way written.
        let lines = files.iter().flat_map(|file| file.lines());
        let whole = lines.filter(|span| span.ends_with('}'));
        whole.filter(|span| field(span, "name") == name).collect()
    };
    let ([launch], [start]) = (&*named("gang.job.begins"), &*named("gang.incarnation.begins")) else {
        panic!("the launcher did not write what its job and its gang began with: {files:?}");
    };
    assert_eq!(field(start, "parent_id"), field(launch, "span_id"), "{start}");
    assert!(
        named("gang.job").is_empty() && named("gang.incarnation").is_empty(),
        "{files:?}"
    );
    let joins = named("gang.join");
    assert_eq!(joins.len(), 2, "{files:?}");
    for join in joins {
        assert_eq!(field(join, "trace_id"), field(launch, "trace_id"), "{join}");
        assert_eq!(field(join, "parent_id"), field(start, "span_id"), "{join}");
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A member whose spans are never taken does not hold its job: it waits a second for them
/// and leaves, and the launcher ends as it does for any gang that has finished.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_member_whose_spans_are_not_taken_does_not_hold_its_job() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-stalled-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let began = Instant::now();
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--member", "1:role=spans-stall"])
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let until = began + Duration::from_secs(20);
    let status = loop {
        if let Some(status) = launcher.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= until {
            launcher.kill().unwrap();
            panic!("the job is held by a member that waits for its spans");
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let took = began.elapsed();
    assert!(status.success(), "{status}");
    // The member did wait: its reporter had not answered.
    assert!(took >= Duration::from_secs(1), "{took:?}");
    std::fs::remove_dir_all(&spans).unwrap();
}

/// A pass is under the span it was announced under, in every process of its gang. The member
/// that announces it does so in a span under the incarnation, which its own file holds, and
/// what each member does of the pass, the announcer among them, is under that span in the
/// file of the member that did it.
#[cfg(all(unix, feature = "fastrace-enable"))]
#[test]
fn a_pass_is_under_the_span_it_was_announced_under() {
    let spans = std::env::temp_dir().join(format!("clumsy-gang-spans-pass-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&spans);
    let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "3", "--pass-deadline-ms", "500"])
        .args([
            "--member",
            "0:role=serves",
            "--member",
            "1:role=serves",
            "--member",
            "2:role=serves",
        ])
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .env(clumsy_runtime::gang::SPANS_ENV, &spans)
        .output()
        .unwrap();
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");

    let files = span_files(&spans);
    assert_eq!(files.len(), 4, "{files:?}");
    let named = |name: &str| -> Vec<&str> {
        let lines = files.iter().flat_map(|file| file.lines());
        lines.filter(|span| field(span, "name") == name).collect()
    };
    let slot = |span: &str| property(span, "slot").parse::<u32>().unwrap();
    let file = |span: &str| files.iter().position(|file| file.contains(span)).unwrap();
    let [incarnation] = *named("gang.incarnation.begins") else {
        panic!("not one incarnation: {files:?}");
    };
    let (announced, parts) = (named("gang.announce"), named("serves.pass"));
    assert_eq!((announced.len(), parts.len()), (2, 6), "{files:?}");
    for pass in ["1", "2"] {
        // The lowest slot announced the pass, under the span its incarnation began with.
        let [announce] = *announced
            .iter()
            .filter(|span| property(span, "pass") == pass)
            .collect::<Vec<_>>()
        else {
            panic!("not one announcement of pass {pass}: {announced:?}");
        };
        assert_eq!(
            field(announce, "trace_id"),
            field(incarnation, "trace_id"),
            "{announce}"
        );
        assert_eq!(
            field(announce, "parent_id"),
            field(incarnation, "span_id"),
            "{announce}"
        );
        assert_eq!((slot(announce), property(announce, "bytes")), (0, "8"), "{announce}");
        assert_eq!(property(announce, "ended"), "done", "{announce}");

        // Every member's part of the pass is under the announcement, in a file of its own.
        let under = |span: &&&str| field(span, "parent_id") == field(announce, "span_id");
        let parts: Vec<&str> = parts.iter().filter(under).copied().collect();
        let mut members: Vec<(u32, usize)> = parts.iter().map(|part| (slot(part), file(part))).collect();
        members.sort();
        assert_eq!(
            members.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
            [0, 1, 2],
            "{parts:?}"
        );
        let written: std::collections::HashSet<usize> = members.iter().map(|(_, file)| *file).collect();
        assert_eq!(written.len(), 3, "{parts:?}");
        assert_eq!(file(announce), members[0].1, "{announce}");
        for part in &parts {
            assert_eq!(field(part, "trace_id"), field(announce, "trace_id"), "{part}");
        }

        // What moved for the pass is under the part of the member that moved it.
        let moved = |way: &str| -> Vec<&str> {
            let under = |span: &&str| {
                parts
                    .iter()
                    .any(|part| field(part, "span_id") == field(span, "parent_id"))
            };
            named(way).into_iter().filter(under).collect()
        };
        let (sends, receives) = (moved("gang.send"), moved("gang.receive"));
        assert_eq!((sends.len(), receives.len()), (2, 2), "{files:?}");
        for transfer in sends.iter().chain(&receives) {
            assert_eq!(property(transfer, "label"), "pass", "{transfer}");
        }
    }
    std::fs::remove_dir_all(&spans).unwrap();
}

#[test]
fn a_member_that_has_finished_stays_finished() {
    // What a member waits out once it has parted is its own, and it has left well.
    let (launcher, _) = gang(&["--slots", "2", "--member", "0:role=lingers"]);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
}

#[cfg(unix)]
#[test]
fn a_member_that_has_finished_is_not_judged_by_its_silence() {
    // Longer than a member that runs may be silent, and it has left well all the same.
    let (launcher, took) = gang(&["--slots", "2", "--member", "1:role=parts-and-stops"]);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    assert!(took >= Duration::from_millis(2500), "{took:?}");
}

#[test]
fn a_gang_that_is_idle_between_its_passes_is_not_taken_for_stuck() {
    let serves: Vec<String> = (0..3).map(|slot| format!("{slot}:role=serves")).collect();
    let mut options = vec!["--slots", "3", "--pass-deadline-ms", "500"];
    for member in &serves {
        options.extend(["--member", member]);
    }
    let (launcher, took) = gang(&options);
    let told = written(&launcher.stderr);
    // The same members would be ended for moving nothing if they ran while they waited.
    assert!(launcher.status.success(), "{told}");
    assert!(took >= 2 * REQUEST, "{took:?}");
}

#[cfg(unix)]
#[test]
fn members_that_move_nothing_after_a_wait_outside_their_gang_end_it() {
    // A member is idle for as long as its wait takes and runs again after it, so the launcher
    // sees that these move nothing as it sees it of members that never waited.
    let spins = [
        "--member",
        "0:role=waits-and-spins",
        "--member",
        "1:role=waits-and-spins",
    ];
    let (launcher, took) = gang(&[&["--slots", "2", "--pass-deadline-ms", "500"], &spins[..]].concat());
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert!(told.contains(" runs and has moved nothing for 2.5s"), "{told}");
    assert!(took < Duration::from_millis(2600) + SETTLE_AND_REAP, "{took:?}");
}

#[cfg(unix)]
#[test]
fn members_that_move_nothing_after_a_wait_they_gave_up_end_their_gang() {
    // A wait that is dropped is over as one that ended is: the member runs again. So it is
    // with a wait of its own, and with a wait for a pass.
    for role in ["gives-up-a-wait-and-spins", "gives-up-an-announcement-and-spins"] {
        let (first, second) = (format!("0:role={role}"), format!("1:role={role}"));
        let spins = ["--member", &first, "--member", &second];
        let (launcher, took) = gang(&[&["--slots", "2", "--pass-deadline-ms", "500"], &spins[..]].concat());
        let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
        assert_eq!(launcher.status.code(), Some(1), "{role}: {said}{told}");
        assert!(told.contains(" runs and has moved nothing for 2.5s"), "{role}: {told}");
        assert!(took < Duration::from_millis(2600) + SETTLE_AND_REAP, "{role}: {took:?}");
    }
}

#[cfg(unix)]
#[test]
fn a_spoke_that_moves_nothing_after_it_gave_up_its_wait_for_a_window_ends_its_gang() {
    // The hub makes its spokes wait for the window. One of them gives the wait up and is
    // busy with something that does not end: it runs, and its launcher finds it.
    let stuck = [
        "--slots",
        "2",
        "--gangs",
        "2",
        "--pass-deadline-ms",
        "500",
        "--setting",
        "cohort=spoke-gives-up",
    ];
    let (launcher, took) = gang(&stuck);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert!(
        told.contains("gang 1: slot 1 runs and has moved nothing for 2.5s"),
        "{told}"
    );
    assert!(took < Duration::from_millis(2600) + SETTLE_AND_REAP, "{took:?}");
}

/// A job of two members that a shell stops as a whole, the launcher with its members, once
/// they have met, and continues three seconds later. The slots of `computing` compute for a
/// second and a half that they run, and the others wait on them.
#[cfg(unix)]
fn stopped_as_a_whole(computing: &[u32], pass_deadline: &str) -> Output {
    use std::io::{
        BufRead as _,
        BufReader,
        Read as _,
    };
    use std::os::unix::process::CommandExt as _;
    let computes: Vec<String> = computing.iter().map(|slot| format!("{slot}:role=computes")).collect();
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", "2", "--pass-deadline-ms", pass_deadline])
        .args(computes.iter().flat_map(|member| ["--member", member]))
        .arg("--")
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .process_group(0)
        .spawn()
        .unwrap();
    let job = -libc::pid_t::try_from(launcher.id()).unwrap();
    // Each member says that it meets the other, and a moment later it computes or waits.
    let mut said = BufReader::new(launcher.stdout.take().unwrap());
    let (mut met, mut line) = (0, String::new());
    while met < 2 {
        line.clear();
        assert_ne!(
            said.read_line(&mut line).unwrap(),
            0,
            "the gang ended before its members met"
        );
        met += usize::from(line.contains(" meets slot "));
    }
    std::thread::sleep(Duration::from_millis(300));
    // SAFETY: signals to the process group this test started, by numbers libc names.
    assert_eq!(unsafe { libc::kill(job, libc::SIGSTOP) }, 0);
    std::thread::sleep(Duration::from_secs(3));
    // SAFETY: as above.
    assert_eq!(unsafe { libc::kill(job, libc::SIGCONT) }, 0);
    // The members write there until they leave.
    let rest = std::thread::spawn(move || said.read_to_end(&mut Vec::new()));
    let launcher = launcher.wait_with_output().unwrap();
    rest.join().unwrap().unwrap();
    launcher
}

/// A shell stops a job as a whole, the launcher with its members. None of them moves anything
/// meanwhile, and that is not held against a member that computes: the stop is longer than
/// one that runs may go without a wait on a peer, or without a sign.
#[cfg(unix)]
#[test]
fn a_gang_that_was_stopped_with_its_launcher_goes_on() {
    let launcher = stopped_as_a_whole(&[0, 1], "500");
    assert!(launcher.status.success(), "{}", written(&launcher.stderr));
}

/// The same of a member that waits on a peer while the job is stopped, for longer than its
/// wait may take: the peer it waits on was stopped as well, and the time neither ran is not
/// counted against the wait.
#[cfg(unix)]
#[test]
fn a_wait_on_a_peer_does_not_count_the_time_its_job_was_stopped() {
    let launcher = stopped_as_a_whole(&[1], "2500");
    assert!(launcher.status.success(), "{}", written(&launcher.stderr));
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

/// A member that was refused would be refused in every attempt, also when the launcher
/// sees the hub fail before the gang of that member has ended.
#[cfg(unix)]
#[test]
fn a_refusal_in_a_gang_decides_when_the_hub_fails_first() {
    let options = [
        "--slots",
        "2",
        "--gangs",
        "2",
        "--restarts",
        "1",
        "--setting",
        "cohort=spoke-refused",
    ];
    let (mut launcher, trace) = tracing("refused-behind", &options);
    let (out, err) = (std::process::Stdio::piped(), std::process::Stdio::piped());
    let launcher = launcher.stdout(out).stderr(err).spawn().unwrap();
    // The gang of the refused member has failed and is given a while to end: its other
    // member is still there.
    let fails =
        |lines: String| (lines.lines()).any(|line| line.contains(" gang 1 incarnation ") && line.contains(": fails: "));
    let until = Instant::now() + Duration::from_secs(30);
    while !std::fs::read_to_string(&trace).is_ok_and(fails) {
        assert!(Instant::now() < until, "gang 1 did not fail");
        std::thread::sleep(Duration::from_millis(2));
    }
    // Inside that while the hub fails as a whole, which the launcher sees at once.
    for slot in 0..2 {
        signal(seated(&trace, 0, slot), libc::SIGKILL);
    }
    let launcher = launcher.wait_with_output().unwrap();
    let lines = std::fs::read_to_string(&trace).unwrap();
    std::fs::remove_file(&trace).unwrap();
    let told = written(&launcher.stderr);
    // The hub ended first: the gang of the refused member ended with its epoch.
    assert!(lines.contains(" gang 1 incarnation 2: ends with its epoch"), "{lines}");
    assert_eq!(launcher.status.code(), Some(EXIT_REFUSED.into()), "{told}");
    let refused = " gang 1 incarnation 2 slot 1 was refused: a part this job cannot give it";
    assert_eq!(told.matches(refused).count(), 1, "{told}");
    assert!(!told.contains(" starts again"), "{told}");
}

/// In a job of several gangs, what a gang was started again after says whose cause it is:
/// the hub's failure starts every gang again.
#[cfg(unix)]
#[test]
fn what_a_gang_was_started_again_after_names_the_gang_that_failed() {
    let options = [
        "--slots",
        "2",
        "--gangs",
        "2",
        "--restarts",
        "1",
        "--setting",
        "cohort=stays",
    ];
    let (mut launcher, trace) = tracing("again-after-hub", &options);
    // Gang 1 of the second epoch is the fourth gang incarnation of the job.
    launcher.env(UNSTARTED, "4");
    let (out, err) = (std::process::Stdio::piped(), std::process::Stdio::piped());
    let launcher = launcher.stdout(out).stderr(err).spawn().unwrap();
    let met = |lines: String| {
        (0..2).all(|slot| {
            let seat = format!(": slot {slot} is seated, process ");
            (lines.lines()).any(|line| line.contains(" gang 1 incarnation ") && line.contains(&seat))
        })
    };
    let until = Instant::now() + Duration::from_secs(30);
    while !std::fs::read_to_string(&trace).is_ok_and(met) {
        assert!(Instant::now() < until, "gang 1 did not meet");
        std::thread::sleep(Duration::from_millis(2));
    }
    signal(seated(&trace, 0, 1), libc::SIGKILL);
    let launcher = launcher.wait_with_output().unwrap();
    std::fs::remove_file(&trace).unwrap();
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert_eq!(told.matches(" starts again").count(), 1, "{told}");
    let last = told.lines().rev().find(|line| line.starts_with("clumsy-gang: "));
    let last = last.expect("the launcher's last word");
    let (ended, earlier) = last
        .split_once("; the gang had been started again after: ")
        .expect(last);
    assert!(ended.starts_with("clumsy-gang: gang 1: "), "{last}");
    assert!(earlier.starts_with("gang 0: "), "{last}");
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

/// The lines of the launcher's record in what it wrote, by slot: what it says of each.
fn recorded(told: &str) -> Vec<(u32, &str)> {
    fn line(line: &str) -> Option<(u32, &str)> {
        let (_, of) = line.split_once("clumsy gang: record of job gang epoch 1 gang 0 incarnation 1: slot ")?;
        let (slot, says) = of.split_once(' ')?;
        Some((slot.parse().ok()?, says))
    }
    told.lines().filter_map(line).collect()
}

#[test]
fn a_launcher_says_who_the_members_of_a_gang_were() {
    let (launcher, _) = gang(&["--slots", "2", "--record"]);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    let record = recorded(&told);
    assert_eq!(
        record.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
        [0, 1],
        "{told}"
    );
    // Each member is the process that said it is in that slot, and sent its peer the four
    // bytes of its process number and received as many.
    let processes = processes(&launcher);
    assert_eq!(
        processes.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(),
        [0, 1],
        "{said}"
    );
    for ((slot, says), (_, process)) in record.iter().zip(processes) {
        let was = format!("was process {process} on ");
        assert!(says.starts_with(&was), "slot {slot}: {told}");
        assert!(says.contains(" at 127.0.0.1:"), "{told}");
        assert!(says.contains(", listened at 127.0.0.1:"), "{told}");
        assert!(
            says.ends_with(", sent 4 bytes, received 4 bytes and finished"),
            "{told}"
        );
    }

    // A gang that failed is on record too: who left without a word, and what the other said.
    let (launcher, _) = gang(&["--slots", "2", "--record", "--member", "1:role=leaves"]);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    let record = recorded(&told);
    assert_eq!(record.len(), 2, "{told}");
    assert!(record[0].1.contains(" bytes and failed: "), "{told}");
    assert!(record[1].1.ends_with(" bytes and left without a word"), "{told}");

    // Without the option the launcher says nothing of a gang that finished.
    let (launcher, _) = gang(&["--slots", "2"]);
    assert_eq!(written(&launcher.stderr), "");
}

#[test]
fn a_program_that_never_arrives_is_no_gang() {
    // The launcher sees its own runs of the program end, and nobody came of them.
    for (starts, which) in [("2", "a"), ("1", "the")] {
        let launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
            .args(["--slots", "2", "--starts", starts, "--", "true"])
            .output()
            .unwrap();
        let told = written(&launcher.stderr);
        assert_eq!(launcher.status.code(), Some(1), "{told}");
        let nobody = format!("clumsy-gang: {which} run of the program left with exit status: 0 and no member arrived");
        assert!(told.contains(&nobody), "{told}");
    }
}

/// Run `script` once under the launcher as what starts every member of a gang of `slots`: a
/// shell that is handed this binary as a member in `"$@"`.
fn started_by(slots: &str, options: &[&str], script: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_clumsy-gang"))
        .args(["--slots", slots, "--starts", "1"])
        .args(options)
        .args(["--", "sh", "-c", script, "sh"])
        .arg(std::env::current_exe().unwrap())
        .args(["--exact", MEMBER, "--nocapture"])
        .output()
        .unwrap()
}

#[test]
fn one_run_of_a_program_starts_every_member() {
    // The members are no children of the launcher: it knows them by their arrival alone.
    let devices = ["--member", "0:device=card0", "--member", "2:device=card2"];
    let launcher = started_by("3", &devices, r#""$@" & "$@" & "$@" & wait"#);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    let processes = processes(&launcher);
    assert_eq!(processes.iter().map(|(slot, _)| *slot).collect::<Vec<_>>(), [0, 1, 2]);
    let mut distinct: Vec<u32> = processes.iter().map(|(_, process)| *process).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 3, "{said}");
    // A setting of a slot reaches whichever process was seated there.
    assert!(said.contains("slot 1 meets slot 0 on card0"), "{said}");
    assert!(said.contains("slot 0 meets slot 2 on card2"), "{said}");
}

#[test]
fn a_program_is_seated_in_the_slot_it_claims() {
    // The first to arrive claims the higher slot, which arrival alone would not give it.
    let script = r#"CLUMSY_SLOT=1 "$@" & echo "first is process $!"; sleep 0.3; CLUMSY_SLOT=0 "$@"; wait"#;
    let launcher = started_by("2", &[], script);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    let first = said.lines().find_map(|line| line.strip_prefix("first is process "));
    let first: u32 = first.expect("the shell said which").parse().unwrap();
    assert!(processes(&launcher).contains(&(1, first)), "{said}");

    // Two programs that claim one slot are no gang, and the launcher says who holds it.
    let launcher = started_by("2", &[], r#"CLUMSY_SLOT=1 "$@" & CLUMSY_SLOT=1 "$@"; wait"#);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(
        told.contains(" arrived and was turned away: it claims slot 1, which process "),
        "{told}"
    );
    // So is one more program than the gang has slots, while a member of the gang is there.
    let busy = ["--member", "0:role=ponders"];
    let launcher = started_by("2", &busy, r#""$@" & "$@" & "$@" & wait"#);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(
        told.contains(" arrived and was turned away: every slot of the gang is taken"),
        "{told}"
    );
}

/// Whether this host lets a thread set the CPUs it runs on and the memory policy it runs
/// under. A sandbox may deny either.
#[cfg(target_os = "linux")]
fn may_keep_a_thread() -> bool {
    let asked = || {
        let size = size_of::<libc::cpu_set_t>();
        let (nothing, default) = (0usize, libc::c_long::from(libc::MPOL_DEFAULT));
        // SAFETY: the first call fills the mask and the second reads it. The policy calls
        // name no address, no mask and no node.
        unsafe {
            let mut cpus: libc::cpu_set_t = core::mem::zeroed();
            libc::sched_getaffinity(0, size, &raw mut cpus) == 0
                && libc::sched_setaffinity(0, size, &raw const cpus) == 0
                && libc::syscall(libc::SYS_get_mempolicy, nothing, nothing, nothing, nothing, nothing) == 0
                && libc::syscall(libc::SYS_set_mempolicy, default, nothing, nothing) == 0
        }
    };
    // A thread of its own, which alone is left with what it asked for.
    std::thread::spawn(asked).join().unwrap()
}

/// Whether this host lets a process ask which memory node a page of its own is on, which is
/// how a member here says where its pages are. A sandbox may deny that and still let a
/// thread be kept to a node.
#[cfg(target_os = "linux")]
fn may_see_its_pages() -> bool {
    let written = 1u8;
    clumsy_runtime::pages::residency(&raw const written, 1).is_ok()
}

/// The memory nodes a launcher here keeps runs to, with the CPUs it gives each. None on a
/// system that describes no node, and none on a host that lets no thread be kept to one,
/// where the launcher refuses a job that asks for it.
#[cfg(target_os = "linux")]
fn kept_nodes() -> Box<[(u32, CpuSet)]> {
    let nodes = Topology::snapshot().usable_memory_nodes();
    if nodes.is_empty() || may_keep_a_thread() {
        return nodes;
    }
    let (launcher, _) = gang(&["--slots", "1", "--memory-node-per-run"]);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(EXIT_REFUSED.into()), "{said}{told}");
    assert_eq!(said, "");
    let (node, cpus) = &nodes[0];
    let cannot = format!("clumsy-gang: the launcher cannot keep a thread to memory node {node} and CPUs {cpus}, ");
    assert!(told.starts_with(&cannot), "{told}");
    Box::default()
}

/// What the member that is `process` says it keeps to, when the launcher kept the process
/// to `node` and `cpus`.
#[cfg(target_os = "linux")]
fn at_home(process: &str, node: u32, cpus: &CpuSet) -> String {
    format!("process {process} keeps to CPUs {cpus}, writes its pages on nodes [{node}] and runs under bind:{node}\n")
}

#[cfg(target_os = "linux")]
#[test]
fn a_run_keeps_to_the_memory_node_its_launcher_gave_it() {
    let nodes = kept_nodes();
    if nodes.is_empty() || !may_see_its_pages() {
        return;
    }
    let count = nodes.len().to_string();
    // The runs take the nodes in order, gang by gang: all in one gang, and one in each gang.
    let mut layouts = vec![("1", &*count)];
    if nodes.len() > 1 {
        layouts.push((&*count, "1"));
    }
    for (gangs, slots) in layouts {
        let options = ["--gangs", gangs, "--slots", slots];
        let homes = ["--memory-node-per-run", "--setting", "says=home"];
        let (mut launcher, trace) = tracing(&format!("homes-{gangs}"), &[&options[..], &homes[..]].concat());
        let launcher = launcher.output().unwrap();
        let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
        assert!(launcher.status.success(), "{said}{told}");
        let lines = std::fs::read_to_string(&trace).unwrap();
        std::fs::remove_file(&trace).unwrap();
        let runs = nodes.len() / gangs.parse::<usize>().unwrap();
        for (at, (node, cpus)) in nodes.iter().enumerate() {
            let (of, run) = (
                format!(" gang {} incarnation ", at / runs),
                format!(": run {} of its program is process ", at % runs),
            );
            let kept = format!(", kept to memory node {node} and CPUs {cpus}");
            let started = |line: &&str| line.contains(&of) && line.contains(&run) && line.ends_with(&kept);
            let started = lines.lines().find(started).unwrap_or_else(|| panic!("{lines}"));
            let process = started.split(" is process ").nth(1).unwrap().split(',').next().unwrap();
            // The member that the run is finds itself where its launcher says it put the run.
            assert!(said.contains(&at_home(process, *node, cpus)), "{said}{lines}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_gang_that_starts_again_has_the_memory_nodes_it_had() {
    let nodes = kept_nodes();
    if nodes.is_empty() {
        return;
    }
    // The member in the last slot is killed in the first incarnation of its gang.
    let (slots, dies) = (nodes.len().to_string(), format!("{}:role=dies-once", nodes.len() - 1));
    let again = ["--slots", &slots, "--member", &dies, "--restarts", "1"];
    let (mut launcher, trace) = tracing("homes-again", &[&again[..], &["--memory-node-per-run"]].concat());
    let launcher = launcher.output().unwrap();
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    let lines = std::fs::read_to_string(&trace).unwrap();
    std::fs::remove_file(&trace).unwrap();
    for (run, (node, cpus)) in nodes.iter().enumerate() {
        let kept = format!(", kept to memory node {node} and CPUs {cpus}");
        for incarnation in [1, 2] {
            let started = format!(" gang 0 incarnation {incarnation}: run {run} of its program is process ");
            let started = |line: &str| line.contains(&started) && line.ends_with(&kept);
            assert!(lines.lines().any(started), "incarnation {incarnation}: {lines}");
        }
    }
}

#[cfg(target_os = "linux")]
#[test]
fn what_a_run_starts_keeps_to_the_memory_node_of_the_run() {
    let nodes = kept_nodes();
    let Some((node, cpus)) = nodes.first().filter(|_| may_see_its_pages()) else {
        return;
    };
    // One run, and both members are of its starting.
    let homes = ["--memory-node-per-run", "--setting", "says=home"];
    let launcher = started_by("2", &homes, r#""$@" & "$@" & wait"#);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    let processes = processes(&launcher);
    assert_eq!(processes.len(), 2, "{said}");
    for (_, process) in processes {
        assert!(said.contains(&at_home(&process.to_string(), *node, cpus)), "{said}");
    }
}

#[cfg(target_os = "linux")]
#[test]
fn a_launcher_has_its_own_cpus_and_memory_back_once_a_run_has_started() {
    use clumsy_runtime::gang::{
        End,
        Fabric,
        Job,
        launch,
    };
    if kept_nodes().is_empty() {
        return;
    }
    let job = Job {
        name: "home".into(),
        rendezvous_deadline: Duration::from_secs(60),
        pass_deadline: Duration::from_secs(60),
        settings: Entries::default(),
        members: [Entries::default()].into(),
        gangs: 1,
        starts: None,
        memory_node_per_run: true,
        fabric: Fabric::LOOPBACK,
        record: false,
        restarts: 0,
        lineage: None,
        base: None,
        holds: Box::default(),
        trace: None,
    };
    let mut program = Command::new(std::env::current_exe().unwrap());
    program.args(["--exact", MEMBER, "--nocapture"]);
    program.stdout(std::process::Stdio::null());
    // The thread that launches is the one that was kept to the node of the run.
    let before = kept_to();
    assert_eq!(launch(&job, &mut program).unwrap(), End::Finished);
    assert_eq!(kept_to(), before);
}

#[test]
fn a_job_with_more_runs_than_memory_nodes_to_keep_them_to_is_refused() {
    #[cfg(target_os = "linux")]
    let nodes = Topology::snapshot().usable_memory_nodes().len();
    // Nowhere else is there a node to keep a run to.
    #[cfg(not(target_os = "linux"))]
    let nodes = 0;
    let more = (nodes + 1).to_string();
    let runs = if nodes == 0 {
        "1 run".to_owned()
    } else {
        format!("{more} runs")
    };
    let trace = std::env::temp_dir().join(format!("clumsy-gang-trace-homeless-{}", std::process::id()));
    let asked = ["--memory-node-per-run", "--trace", trace.to_str().unwrap()];
    // The runs of every gang count, and a job says with `--starts` how many a gang has.
    for options in [
        ["--gangs", "1", "--slots", &*more],
        ["--gangs", &*more, "--slots", "1"],
        ["--starts", &*more, "--slots", "1"],
    ] {
        let (launcher, _) = gang(&[&options[..], &asked[..]].concat());
        let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
        assert_eq!(launcher.status.code(), Some(EXIT_REFUSED.into()), "{said}{told}");
        // Nothing started, and the launcher had not begun the job.
        assert_eq!(said, "");
        assert!(!trace.exists(), "{told}");
        #[cfg(target_os = "linux")]
        assert!(
            told.starts_with(&format!(
                "clumsy-gang: the job has {runs} of its program to keep to a memory node each, and its launcher has "
            )),
            "{told}"
        );
    }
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
    assert!(
        launcher(&["--slots", "2", "--hold", "2:the.point", "--", "true"])
            .starts_with("clumsy-gang: --hold 2: a gang of 2 has no slot 2")
    );
    assert!(
        launcher(&["--slots", "2", "--hold", "the.point=soon", "--", "true"])
            .starts_with("clumsy-gang: --hold the.point=soon: not a [SLOT:]POINT[=MS] hold")
    );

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

/// The failure budget of a gang once its launcher knows of the fault: the members that are
/// left settle for two seconds at most, and a killed member has five to be gone.
#[cfg(unix)]
const SETTLE_AND_REAP: Duration = Duration::from_secs(2 + 5);

#[cfg(unix)]
#[test]
fn a_killed_member_ends_its_gang_and_the_gang_starts_again() {
    let options = [
        "--slots",
        "2",
        "--member",
        "1:role=dies-once",
        "--pass-deadline-ms",
        LONG,
    ];
    // Slot 0 waits on the member that is killed, with a pass deadline it does not reach: it
    // ends because the sessions of the killed member closed, and the launcher sees both go.
    let (launcher, took) = gang(&options);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert!(told.contains("clumsy-gang: "), "{told}");
    assert!(told.contains("slot 1 left with signal: 9 (SIGKILL)"), "{told}");
    assert!(took < SETTLE_AND_REAP, "{took:?}");
    assert_eq!(processes(&launcher).len(), 2);

    // Started again, the gang is two new processes, and nothing is killed in them.
    let (launcher, _) = gang(&[&options[..], &["--restarts", "1"]].concat());
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    assert!(told.contains("slot 1 left with signal: 9 (SIGKILL)"), "{told}");
    let mut distinct: Vec<u32> = processes(&launcher).into_iter().map(|(_, process)| process).collect();
    distinct.sort_unstable();
    distinct.dedup();
    assert_eq!(distinct.len(), 4, "{said}");

    // A gang that fails every time is started again only as often as its job allows.
    let always = ["--slots", "2", "--member", "1:role=leaves", "--restarts", "2"];
    let (launcher, _) = gang(&always);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 2, "{told}");
    assert_eq!(processes(&launcher).len(), 6);
    // Each of its incarnations started, and failed over what its own members did.
    assert!(!told.contains("started again after"), "{told}");

    // A refused gang would be refused again, and is not started again.
    let refused = ["--slots", "2", "--member", "1:role=other-build", "--restarts", "2"];
    let (launcher, _) = gang(&refused);
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(EXIT_REFUSED.into()), "{told}");
    assert!(!told.contains(" starts again"), "{told}");
}

#[cfg(unix)]
#[test]
fn a_gang_that_does_not_start_again_says_what_it_was_started_again_after() {
    // What starts the members does so once. Its second run leaves as the step of a batch
    // system does that finds a node of its job gone or busy: with nothing, and no member
    // comes of it.
    let mark = std::env::temp_dir().join(format!("clumsy-gang-once-{}", std::process::id()));
    let _ = std::fs::remove_file(&mark);
    let script = format!(
        r#"if [ -e '{mark}' ]; then exit 4; fi; : > '{mark}'; CLUMSY_SLOT=0 "$@" & CLUMSY_SLOT=1 "$@"; wait"#,
        mark = mark.display()
    );
    let options = [
        "--member",
        "1:role=dies-once",
        "--pass-deadline-ms",
        LONG,
        "--restarts",
        "1",
    ];
    let launcher = started_by("2", &options, &script);
    std::fs::remove_file(&mark).unwrap();
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    // The last word names the member that was lost, which the run that came to nothing
    // cannot.
    let last = told.lines().rev().find(|line| line.starts_with("clumsy-gang: "));
    let last = last.expect("the launcher's last word");
    let (ended, earlier) = last
        .split_once("; the gang had been started again after: ")
        .expect(last);
    assert_eq!(
        ended,
        "clumsy-gang: the run of the program left with exit status: 4 and no member arrived"
    );
    assert!(earlier.contains("slot 1 left without a word, process "), "{last}");
}

#[cfg(unix)]
#[test]
fn a_member_that_stops_ends_its_gang() {
    let (launcher, took) = gang(&["--slots", "2", "--member", "1:role=stops", "--pass-deadline-ms", LONG]);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert!(told.contains("clumsy-gang: slot 1 has been silent for 2s"), "{told}");
    // Its peer waits on it and would for a minute. Two seconds of silence are the detection.
    assert!(took > Duration::from_secs(2), "{took:?}");
    assert!(took < Duration::from_secs(2) + SETTLE_AND_REAP, "{took:?}");
}

#[cfg(unix)]
#[test]
fn members_that_move_nothing_end_their_gang() {
    // Neither waits on the other, so no wait of theirs reaches its deadline: only the launcher
    // sees that they run and move nothing.
    let spins = ["--member", "0:role=spins", "--member", "1:role=spins"];
    let (launcher, took) = gang(&[&["--slots", "2", "--pass-deadline-ms", "500"], &spins[..]].concat());
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert_eq!(launcher.status.code(), Some(1), "{said}{told}");
    assert!(told.contains(" runs and has moved nothing for 2.5s"), "{told}");
    assert!(took < Duration::from_millis(2500) + SETTLE_AND_REAP, "{took:?}");
}

/// Kill `launcher`, and say whether one of `processes` is still there five seconds later.
#[cfg(target_os = "linux")]
fn outlive(launcher: &mut std::process::Child, processes: &[u32]) -> bool {
    launcher.kill().unwrap();
    launcher.wait().unwrap();
    let gone = Instant::now() + Duration::from_secs(5);
    while processes.iter().any(|process| runs(*process)) && Instant::now() < gone {
        std::thread::sleep(Duration::from_millis(10));
    }
    processes.iter().any(|process| runs(*process))
}

/// A member that another program started finds its launcher gone by its lifeline, and says so.
#[cfg(target_os = "linux")]
#[test]
fn members_leave_when_their_launcher_is_killed() {
    use std::io::Read as _;
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "2", "--starts", "1"]);
    launcher.args(["--member", "0:role=spins", "--member", "1:role=spins"]);
    launcher.args(["--", "sh", "-c", r#""$@" & "$@"; wait"#, "sh"]);
    launcher.arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    let (mut launcher, members, _said) = watched(&mut launcher, 2);
    // A member opens its lifeline before it meets the others, and says who it is before that.
    std::thread::sleep(Duration::from_millis(500));
    assert!(members.iter().all(|member| runs(*member)));

    assert!(!outlive(&mut launcher, &members), "a member outlived its launcher");
    let mut told = String::new();
    launcher.stderr.take().unwrap().read_to_string(&mut told).unwrap();
    assert_eq!(told.matches(" lost its launcher and leaves").count(), 2, "{told}");
}

/// The host kills the runs of a launcher that is gone. A member that is one of them goes with
/// it even when it is stopped and runs nothing, the thread of its lifeline included.
#[cfg(target_os = "linux")]
#[test]
fn a_stopped_member_goes_with_a_launcher_that_is_killed() {
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "2", "--member", "0:role=spins", "--member", "1:role=spins"]);
    launcher.arg("--").arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    let (mut launcher, members, _said) = watched(&mut launcher, 2);
    std::thread::sleep(Duration::from_millis(500));
    assert!(members.iter().all(|member| runs(*member)));

    let stopped = libc::pid_t::try_from(members[1]).unwrap();
    // SAFETY: signals to the member this test had started, by numbers libc names.
    assert_eq!(unsafe { libc::kill(stopped, libc::SIGSTOP) }, 0);
    let outlived = outlive(&mut launcher, &members);
    if outlived {
        // SAFETY: as above.
        unsafe { libc::kill(stopped, libc::SIGKILL) };
    }
    assert!(!outlived, "a stopped member outlived its launcher");
}

/// A run that starts no member has no lifeline to find its launcher gone by: the host kills
/// it.
#[cfg(target_os = "linux")]
#[test]
fn a_run_that_is_no_member_goes_with_a_launcher_that_is_killed() {
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "1", "--starts", "1", "--"]);
    launcher.args(["sh", "-c", r#"echo "slot 0 is process $$"; exec sleep 60"#]);
    let (mut launcher, run, _said) = watched(&mut launcher, 1);
    assert!(runs(run[0]));

    let outlived = outlive(&mut launcher, &run);
    if outlived {
        // SAFETY: a signal to the run this test had started, by a number libc names.
        unsafe { libc::kill(libc::pid_t::try_from(run[0]).unwrap(), libc::SIGKILL) };
    }
    assert!(!outlived, "a run outlived its launcher");
}

/// Start a launcher whose output is read as it comes, and read which process each of its
/// `slots` members says it is, by slot. The members write to the pipe that comes back with
/// them for as long as they run.
#[cfg(target_os = "linux")]
fn watched(launcher: &mut Command, slots: usize) -> (std::process::Child, Vec<u32>, impl std::io::Read) {
    use std::io::{
        BufRead as _,
        BufReader,
    };
    use std::process::Stdio;
    let mut launcher = launcher.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut said = BufReader::new(launcher.stdout.take().unwrap());
    let mut members = vec![0; slots];
    let mut seen = 0;
    while seen < slots {
        let mut line = String::new();
        assert_ne!(said.read_line(&mut line).unwrap(), 0, "the members said who they are");
        if let Some((slot, process)) = line.split_once(" is process ") {
            let slot: usize = slot.rsplit(' ').next().unwrap().parse().unwrap();
            members[slot] = process.trim().parse().unwrap();
            seen += 1;
        }
    }
    (launcher, members, said)
}

/// A launcher that is stopped alone stands by nobody: its members hear no echo, and leave by
/// themselves before it runs again.
#[cfg(target_os = "linux")]
#[test]
fn members_leave_when_their_launcher_stops_alone() {
    use std::io::Read as _;
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "2", "--member", "0:role=spins", "--member", "1:role=spins"]);
    launcher.arg("--").arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    let (mut launcher, members, _said) = watched(&mut launcher, 2);
    std::thread::sleep(Duration::from_millis(500));
    assert!(members.iter().all(|member| runs(*member)));

    let stopped = libc::pid_t::try_from(launcher.id()).unwrap();
    // SAFETY: signals to the launcher this test started, by numbers libc names.
    assert_eq!(unsafe { libc::kill(stopped, libc::SIGSTOP) }, 0);
    let gone = Instant::now() + Duration::from_secs(5);
    while members.iter().any(|member| runs(*member)) && Instant::now() < gone {
        std::thread::sleep(Duration::from_millis(10));
    }
    let outlived = members.iter().any(|member| runs(*member));
    // SAFETY: as above.
    assert_eq!(unsafe { libc::kill(stopped, libc::SIGCONT) }, 0);
    assert!(!outlived, "a member outlived the launcher that stood by it");
    assert_eq!(launcher.wait().unwrap().code(), Some(1));
    let mut told = String::new();
    launcher.stderr.take().unwrap().read_to_string(&mut told).unwrap();
    assert_eq!(
        told.matches(" has not heard its launcher for 2s and leaves").count(),
        2,
        "{told}"
    );
}

/// A member that was stopped and that no kill of the launcher reaches is not seen gone: the
/// job ends as lost and names it, and nothing is started again.
#[cfg(target_os = "linux")]
#[test]
fn a_member_that_is_not_seen_gone_ends_its_job_as_lost() {
    use std::io::Read as _;
    let began = Instant::now();
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args([
        "--slots",
        "2",
        "--starts",
        "1",
        "--restarts",
        "1",
        "--pass-deadline-ms",
        LONG,
    ]);
    launcher.args(["--member", "1:role=stops"]);
    // The stopped member is a child of the shell, which is all the launcher can kill.
    launcher.args([
        "--",
        "sh",
        "-c",
        r#"CLUMSY_SLOT=1 "$@" & CLUMSY_SLOT=0 "$@"; wait"#,
        "sh",
    ]);
    launcher.arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    let (mut launcher, members, _said) = watched(&mut launcher, 2);
    let status = launcher.wait().unwrap();
    let took = began.elapsed();
    // The member still holds the launcher's pipes: they read out once it is gone.
    let lost = libc::pid_t::try_from(members[1]).unwrap();
    let there = runs(members[1]);
    // SAFETY: a signal to the member this test had started, by a number libc names.
    unsafe { libc::kill(lost, libc::SIGKILL) };
    let mut told = String::new();
    launcher.stderr.take().unwrap().read_to_string(&mut told).unwrap();
    assert!(there, "the stopped member was there when its launcher left: {told}");
    assert_eq!(status.code(), Some(75), "{told}");
    let named = format!("clumsy-gang: slot 1, process {} on ", members[1]);
    assert!(told.contains(&named), "{told}");
    assert!(told.contains(" not seen gone 5s after the launcher hung up"), "{told}");
    assert!(
        told.contains("the gang was ending over: slot 1 has been silent for 2s"),
        "{told}"
    );
    assert!(!told.contains(" starts again"), "{told}");
    assert!(!runs(members[0]));
    assert!(
        took < Duration::from_secs(2) + SETTLE_AND_REAP + Duration::from_secs(10),
        "{took:?}"
    );
}

async fn total(shares: Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>> {
    let shares = shares.iter().map(|(_, share)| &share[..]);
    let numbers = shares.map(|share| u64::from_be_bytes(share.try_into().unwrap()));
    Ok(numbers.sum::<u64>().to_be_bytes().to_vec())
}

/// A member of a job of several gangs: it meets its gang, joins the cohort and takes part in
/// one window, to which each gang gives its number and one more.
async fn cohort(bootstrap: &Bootstrap, part: &str) -> io::Result<()> {
    let attempt = join(bootstrap, &Entries::default(), None).await?;
    attempt.start().await?;
    let gang = attempt.gang().clone();
    // The gangs of a job's first epoch are its first incarnations.
    let first = gang.epoch == 1 && gang.incarnation <= u64::from(bootstrap.gangs);
    // What goes wrong at a spoke or at a relay goes wrong at the member in the last slot of
    // its gang, which in the hub of a job of several slots is a relay. What goes wrong at
    // the publisher goes wrong in slot 0.
    let last = attempt.slot() + 1 == gang.slots;
    if part == "spoke-refused" || part == "stays" {
        // In the part where a spoke is refused, one member of gang 1 is. Every other member
        // stays until it is ended, so that its gang neither ends nor fails by itself.
        if part == "spoke-refused" && gang.gang == 1 && last {
            return Err(io::Error::other(Refusal::new("a part this job cannot give it")));
        }
        loop {
            std::thread::sleep(Duration::from_secs(1));
        }
    }
    let share = (u64::from(gang.gang) + 1).to_be_bytes();
    // In the part where the gangs agree before their window, one member of gang 1 holds
    // other bytes than its hub.
    let agrees = part == "spoke-disagrees";
    let plan: &[u8] = if gang.gang == 1 && attempt.slot() == 0 {
        b"two"
    } else {
        b"one"
    };
    let (sum, outcome) = if gang.gang != 0 {
        if gang.gang == 2 {
            // A job that asks for it holds the last gang here, so that its hub has gathered
            // the others and still gathers.
            attempt.point("the.calling").await?;
        }
        let spoke = Spoke::call(&attempt).await?;
        if gang.gang == 1 {
            // And the first gang here, once its hub has answered it.
            attempt.point("the.called").await?;
        }
        if agrees {
            spoke.agree("plan", plan).await?;
        }
        if part == "spoke-gives-up" && last {
            assert!(timeout(Duration::from_millis(50), spoke.opened()).await.is_err());
            loop {
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        let window = spoke
            .opened()
            .await?
            .ok_or_else(|| io::Error::other("the hub parted"))?;
        // Inside the window, so the hub has sealed it with this gang.
        #[cfg(unix)]
        if gang.gang == 1 && last && first {
            match part {
                "spoke-dies-once" => signal_self(libc::SIGKILL),
                "spoke-stops" => signal_self(libc::SIGSTOP),
                "spoke-stops-briefly" => stop_briefly(),
                _ => {}
            }
        }
        let shared = spoke.reduce(&window, 0, share.to_vec(), total);
        let sum = of_pass("cohort.share", window.number, shared).await?;
        spoke.report(&window, window.state, Finding::Holds, b"").await?;
        let outcome = spoke.outcome(&window).await?;
        spoke.finish().await?;
        (sum, outcome)
    } else if attempt.slot() == 0 {
        let hub = Publisher::gather(&attempt).await?;
        #[cfg(unix)]
        if part == "hub-dies-once" && first {
            signal_self(libc::SIGKILL);
        }
        // A hub that completes a window of the epoch a setting names, and dies there.
        #[cfg(unix)]
        if part == "hub-marks-and-dies" && bootstrap.job.get("dies") == Some(&*gang.epoch.to_string()) {
            let lineage = bootstrap.lineage.as_deref().expect("a job that marks keeps a lineage");
            Ledger::open(std::path::Path::new(lineage))?.mark(gang.epoch, 6, "kept")?;
            signal_self(libc::SIGKILL);
        }
        if part == "hub-fails-once" && first {
            // An error of its own: the member closes its sessions and is still there for a
            // while, so the other gangs are seen to fall before the hub is.
            attempt.poison("an error of its own");
            std::thread::sleep(Duration::from_millis(300));
            return Err(io::Error::other("an error of its own"));
        }
        if matches!(part, "slow-hub" | "spoke-gives-up") {
            // Longer than a member that runs may go without a wait on a peer.
            attempt.idle(sleep(REQUEST)).await?;
        }
        if agrees {
            // A job that asks for it holds the publisher here, while its spokes wait for what
            // it holds.
            attempt.point("the.agreeing").await?;
            hub.agree("plan", plan).await?;
        }
        let window = hub.open(0, b"").await?;
        #[cfg(unix)]
        match part {
            "hub-stops-once" if first => signal_self(libc::SIGSTOP),
            "hub-stops-briefly" => stop_briefly(),
            _ => {}
        }
        let reduced = hub.reduce(&window, 0, share.to_vec(), total);
        let sum = of_pass("cohort.share", window.number, reduced).await?;
        let outcome = hub
            .decide(&window, Finding::Holds, b"", async |_| Ok(Vec::new()))
            .await?;
        hub.finish().await?;
        (sum, outcome)
    } else {
        let relay = Relay::gather(&attempt).await?;
        if agrees {
            relay.agree("plan", plan).await?;
        }
        let window = relay
            .opened()
            .await?
            .ok_or_else(|| io::Error::other("the publisher parted"))?;
        #[cfg(unix)]
        if part == "relay-dies-once" && last && first {
            signal_self(libc::SIGKILL);
        }
        let reduced = relay.reduce(&window, 0, share.to_vec(), total);
        let sum = of_pass("cohort.share", window.number, reduced).await?;
        relay.report(&window, window.state, Finding::Holds, b"").await?;
        let outcome = relay.outcome(&window).await?;
        relay.finish().await?;
        (sum, outcome)
    };
    println!(
        "gang {} slot {} of epoch {} holds {} as {:?}",
        gang.gang,
        attempt.slot(),
        gang.epoch,
        u64::from_be_bytes(sum[..].try_into().unwrap()),
        outcome.verdict
    );
    attempt.finish().await
}

/// A member of a job of several gangs whose cohort runs two windows. Gang 1 dies inside the
/// first when it `dies` by itself. The hub opens the second once a gang the launcher started
/// again has called: with that gang when it `takes` it back, and without it otherwise.
#[cfg(unix)]
async fn windows(bootstrap: &Bootstrap, takes: bool, dies: bool) -> io::Result<()> {
    let attempt = join(bootstrap, &Entries::default(), None).await?;
    attempt.start().await?;
    let gang = attempt.gang().clone();
    let slot = attempt.slot();
    let share = (u64::from(gang.gang) + 1).to_be_bytes();
    let holds = |window: u64, sum: &[u8], verdict: Verdict| {
        let sum = u64::from_be_bytes(sum.try_into().unwrap());
        println!(
            "gang {} slot {slot} holds {sum} of window {window} as {verdict:?}",
            gang.gang
        );
    };
    if gang.gang != 0 {
        // The gangs the launcher starts first are the first incarnations of the job.
        let dies = dies && gang.gang == 1 && slot + 1 == gang.slots && gang.incarnation <= u64::from(bootstrap.gangs);
        let spoke = Spoke::call(&attempt).await?;
        while let Some(window) = spoke.opened().await? {
            if dies {
                signal_self(libc::SIGKILL);
            }
            let sum = spoke.reduce(&window, 0, share.to_vec(), total).await?;
            spoke.report(&window, window.state, Finding::Holds, b"").await?;
            holds(window.number, &sum, spoke.outcome(&window).await?.verdict);
        }
        spoke.finish().await?;
    } else if slot == 0 {
        let hub = Publisher::gather(&attempt).await?;
        for number in 0..2 {
            if number == 1 {
                let waited = Instant::now();
                while hub.asking().is_empty() {
                    if waited.elapsed() > Duration::from_secs(30) {
                        return Err(io::Error::other("no gang asked to be taken back"));
                    }
                    attempt.idle(sleep(Duration::from_millis(20))).await?;
                }
                // A job that asks for it holds the publisher here, with a gang that asks.
                attempt.point("the.taking").await?;
                // The gang asks once every member of the hub holds the caller of its slot.
                if takes {
                    assert!(hub.asking().iter().all(|member| hub.admit(*member)));
                }
            }
            let window = hub.open(0, b"").await?;
            if number == 0 {
                // A job that asks for it holds the publisher here, with its first window
                // sealed with every gang it gathered.
                attempt.point("the.sealed").await?;
            }
            let sum = hub.reduce(&window, 0, share.to_vec(), total).await?;
            let outcome = hub
                .decide(&window, Finding::Holds, b"", async |_| Ok(Vec::new()))
                .await?;
            holds(window.number, &sum, outcome.verdict);
        }
        hub.finish().await?;
    } else {
        let relay = Relay::gather(&attempt).await?;
        while let Some(window) = relay.opened().await? {
            let sum = relay.reduce(&window, 0, share.to_vec(), total).await?;
            relay.report(&window, window.state, Finding::Holds, b"").await?;
            holds(window.number, &sum, relay.outcome(&window).await?.verdict);
        }
        relay.finish().await?;
    }
    attempt.finish().await
}

/// How many members said they hold `held`.
fn holders(output: &Output, held: &str) -> usize {
    written(&output.stdout)
        .lines()
        .filter(|line| line.ends_with(held))
        .count()
}

#[test]
fn several_gangs_join_a_cohort_and_reduce_a_window() {
    let (launcher, _) = gang(&["--slots", "2", "--gangs", "3", "--setting", "cohort=window"]);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    // Each slot reduces with the same slot of the other gangs.
    assert_eq!(
        holders(&launcher, "of epoch 1 holds 6 as Commit"),
        6,
        "{}",
        written(&launcher.stdout)
    );
}

#[test]
fn a_run_for_each_gang_starts_the_members_of_the_gang_it_is_told() {
    // A run says which gang it is told and starts both members of it. A member seated in
    // another gang than its run was told leaves badly.
    let options = ["--gangs", "3", "--setting", "cohort=window"];
    let script = r#"echo "a run of gang $CLUMSY_GANG"; "$@" & "$@" & wait"#;
    let launcher = started_by("2", &options, script);
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    for gang in 0..3 {
        let run = format!("a run of gang {gang}\n");
        assert_eq!(said.matches(&run).count(), 1, "{said}");
    }
    assert_eq!(holders(&launcher, "of epoch 1 holds 6 as Commit"), 6, "{said}");
}

#[test]
fn a_spoke_that_waits_for_its_hub_is_not_taken_for_stuck() {
    let slow = [
        "--slots",
        "2",
        "--gangs",
        "2",
        "--pass-deadline-ms",
        "500",
        "--setting",
        "cohort=slow-hub",
    ];
    let (launcher, took) = gang(&slow);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(took >= REQUEST, "the hub did not make its spokes wait: {took:?}");
    assert_eq!(
        holders(&launcher, "holds 3 as Commit"),
        4,
        "{}",
        written(&launcher.stdout)
    );
}

#[test]
fn a_spoke_reducer_waits_for_the_hub_to_take_the_result() {
    // The direct peer can take its result at once. Only the hub withholds its
    // request, for longer than the launcher allows a running member to stand still.
    let (launcher, took) = gang(&job(
        "cohort=window",
        &["--pass-deadline-ms", "500", "--hold", "0:window.hub.result.before=3000"],
    ));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(told.contains("slot 0 holds at window.hub.result.before"), "{told}");
    assert!(took >= REQUEST, "the hub did not hold: {took:?}");
    assert!(launcher.status.success(), "{told}");
    assert_eq!(holders(&launcher, "of epoch 1 holds 6 as Commit"), 6, "{said}{told}");
}

/// The options of a job of three gangs of two members that runs the part `part` of a cohort.
fn job<'a>(part: &'a str, more: &[&'a str]) -> Vec<&'a str> {
    [&["--slots", "2", "--gangs", "3", "--setting", part], more].concat()
}

/// Whether the launcher started every gang of the job again, once and under the next epoch,
/// and each of the six members then committed the window.
fn started_again(launcher: &Output) {
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert_eq!(
        told.matches(" failed, and every gang of the job starts again: ")
            .count(),
        1,
        "{told}"
    );
    assert!(!told.contains(" failed and starts again: "), "{told}");
    // Nothing of the first epoch was decided, and the next one holds every gang.
    assert_eq!(
        holders(launcher, "of epoch 2 holds 6 as Commit"),
        6,
        "{}",
        written(&launcher.stdout)
    );
    assert_eq!(holders(launcher, "Commit"), 6);
}

#[cfg(unix)]
#[test]
fn a_hub_that_dies_starts_every_gang_again() {
    let (launcher, _) = gang(&job("cohort=hub-dies-once", &["--restarts", "1"]));
    started_again(&launcher);

    // Without a restart left the job ends with the hub.
    let (launcher, _) = gang(&job("cohort=hub-dies-once", &[]));
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(told.contains("clumsy-gang: gang 0: "), "{told}");
}

#[cfg(unix)]
#[test]
fn a_relay_that_dies_inside_a_window_starts_every_gang_again() {
    let (launcher, _) = gang(&job("cohort=relay-dies-once", &["--restarts", "1"]));
    started_again(&launcher);
}

#[cfg(unix)]
#[test]
fn a_hub_that_stops_inside_a_window_starts_every_gang_again() {
    let (launcher, _) = gang(&job("cohort=hub-stops-once", &["--restarts", "1"]));
    started_again(&launcher);
    let told = written(&launcher.stderr);
    assert!(told.contains("slot 0 has been silent for 2s"), "{told}");
}

#[cfg(unix)]
#[test]
fn a_member_stopped_for_less_than_its_deadline_changes_nothing() {
    // A spoke that the hub's member in its slot waits for, and the member that decides.
    for part in ["cohort=spoke-stops-briefly", "cohort=hub-stops-briefly"] {
        let (launcher, _) = gang(&job(part, &["--pass-deadline-ms", "1500"]));
        let told = written(&launcher.stderr);
        assert!(launcher.status.success(), "{part}: {told}");
        assert_eq!(
            holders(&launcher, "of epoch 1 holds 6 as Commit"),
            6,
            "{part}: {}",
            written(&launcher.stdout)
        );
    }
}

#[cfg(unix)]
#[test]
fn a_spoke_stopped_past_the_deadline_voids_the_window_in_every_slot() {
    let (launcher, _) = gang(&job("cohort=spoke-stops", &["--pass-deadline-ms", "500"]));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    // Slot 0 reduced the share of every gang and heard every report. Slot 1 lost gang 1 at
    // the deadline of a pass, and the window is void in both.
    assert_eq!(
        holders(&launcher, "slot 0 of epoch 1 holds 6 as Void"),
        3,
        "{said}{told}"
    );
    assert_eq!(
        holders(&launcher, "slot 1 of epoch 1 holds 4 as Void"),
        2,
        "{said}{told}"
    );
    assert_eq!(holders(&launcher, "Commit"), 0, "{said}");
    // The launcher ends the gang of the member that stopped, and the job with it.
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(told.contains("clumsy-gang: gang 1: "), "{told}");
}

#[test]
fn a_hub_that_fails_after_the_other_gangs_fell_costs_one_restart() {
    let fails = [
        "--slots",
        "1",
        "--gangs",
        "3",
        "--restarts",
        "1",
        "--setting",
        "cohort=hub-fails-once",
    ];
    let (launcher, _) = gang(&fails);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    // The gangs that fell with the hub go with it: one restart, and it is the job's.
    assert_eq!(
        told.matches(" failed, and every gang of the job starts again: ")
            .count(),
        1,
        "{told}"
    );
    assert!(!told.contains(" failed and starts again: "), "{told}");
    assert_eq!(
        holders(&launcher, "of epoch 2 holds 6 as Commit"),
        3,
        "{}",
        written(&launcher.stdout)
    );
}

#[test]
fn gangs_of_one_that_join_no_cohort_are_not_taken_for_stuck() {
    let ponders = [
        "--slots",
        "1",
        "--gangs",
        "2",
        "--pass-deadline-ms",
        "100",
        "--member",
        "0:role=ponders",
    ];
    let (launcher, took) = gang(&ponders);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(took >= REQUEST, "the members did not stay busy: {took:?}");
}

#[test]
fn a_gang_of_one_that_waited_outside_itself_is_not_taken_for_stuck() {
    // A wait outside the gang is no wait on a peer: the member has none, and stays one that
    // its launcher does not judge by what it moves.
    let ponders = [
        "--slots",
        "1",
        "--pass-deadline-ms",
        "100",
        "--member",
        "0:role=waits-and-ponders",
    ];
    let (launcher, took) = gang(&ponders);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(took >= REQUEST, "the member did not stay busy: {took:?}");
}

#[cfg(unix)]
#[test]
fn a_spoke_gang_that_dies_voids_its_window_and_is_not_started_again_once_the_hub_finished() {
    let (launcher, _) = gang(&job("cohort=spoke-dies-once", &["--restarts", "1"]));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    // The hub and the gang that stands ran their window to its end without the lost gang,
    // and it is void in both slots, whichever the gang was lost in first.
    let stands = |line: &&str| !line.starts_with("gang 1 ") && line.ends_with(" of epoch 1 holds 4 as Void");
    assert!(said.lines().filter(stands).count() >= 2, "{said}{told}");
    let void = |line: &&str| !line.starts_with("gang 1 ") && line.ends_with(" as Void");
    assert_eq!(said.lines().filter(void).count(), 4, "{said}{told}");
    assert_eq!(holders(&launcher, "Commit"), 0, "{said}");
    // The hub ran its one window and finished before the launcher would have started the
    // gang again. A cohort that is gone takes nobody back: the job ends with that gang, and
    // the restart is not spent on it.
    assert!(!told.contains(" starts again"), "{told}");
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(told.contains("clumsy-gang: gang 1: "), "{told}");
}

#[cfg(unix)]
#[test]
fn a_spoke_gang_that_starts_again_is_taken_back_into_the_next_window() {
    let (launcher, _) = gang(&job("cohort=spoke-comes-back", &["--restarts", "1"]));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    assert!(!told.contains("every gang of the job starts again"), "{told}");
    // The window the gang died in is void in both slots of the hub and of the gang that
    // stands.
    let void = |line: &&str| !line.starts_with("gang 1 ") && line.ends_with(" of window 0 as Void");
    assert_eq!(said.lines().filter(void).count(), 4, "{said}{told}");
    // The next one holds the share of every gang in both slots, that of the gang that came
    // back included.
    assert_eq!(holders(&launcher, " holds 6 of window 1 as Commit"), 6, "{said}{told}");
    assert_eq!(holders(&launcher, "Commit"), 6, "{said}");
}

/// A gang that starts again with its members calling the hub further apart than half the
/// deadline of a pass: the gang asks once the last of them has called, and the window that
/// takes it back holds it in both slots.
#[cfg(unix)]
#[test]
fn a_spoke_gang_whose_members_call_far_apart_is_taken_back_in_one_window() {
    // Every member in slot 1 of a spoke gang holds before it calls its hub, for three quarters
    // of the deadline of a pass. The member in slot 0 calls at once.
    let more = [
        "--restarts",
        "1",
        "--pass-deadline-ms",
        "2000",
        "--hold",
        "1:cohort.call.before=1500",
    ];
    let (launcher, _) = gang(&job("cohort=spoke-comes-back", &more));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    assert!(launcher.status.success(), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    let void = |line: &&str| !line.starts_with("gang 1 ") && line.ends_with(" of window 0 as Void");
    assert_eq!(said.lines().filter(void).count(), 4, "{said}{told}");
    assert_eq!(holders(&launcher, " holds 6 of window 1 as Commit"), 6, "{said}{told}");
    assert_eq!(holders(&launcher, "Commit"), 6, "{said}");
}

#[cfg(unix)]
#[test]
fn a_spoke_gang_that_is_not_taken_back_waits_and_ends_the_job_with_the_hub() {
    let (launcher, _) = gang(&job("cohort=spoke-stays-out", &["--restarts", "2"]));
    let (said, told) = (written(&launcher.stdout), written(&launcher.stderr));
    // The hub and the gang that stands go on without the gang that asks.
    assert_eq!(holders(&launcher, " holds 4 of window 1 as Commit"), 4, "{said}{told}");
    assert_eq!(holders(&launcher, "Commit"), 4, "{said}");
    // The gang falls a second time when the hub finishes without it. A restart is left, and
    // it is not spent: the job ends with that gang.
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    assert!(!told.contains("every gang of the job starts again"), "{told}");
    assert_eq!(launcher.status.code(), Some(1), "{told}");
    assert!(told.contains("clumsy-gang: gang 1: "), "{told}");
}

/// A job with a lineage takes the number of each epoch from the ledger of the lineage, hands
/// every member the directory, and resumes from what the ledger holds complete.
#[cfg(unix)]
#[test]
fn a_job_with_a_lineage_takes_its_epochs_from_the_ledger() {
    let root = std::env::temp_dir().join(format!("clumsy-gang-lineage-{}", std::process::id()));
    drop(std::fs::remove_dir_all(&root));
    let lineage = root.join("made/by/the/launcher");
    let path = lineage.to_str().unwrap();
    let handed =
        |launcher: &Output, epoch: u64| holders(launcher, &format!("epoch {epoch} is handed the lineage at {path}"));

    // The hub dies in the first epoch, so the first launch takes two.
    let (launcher, _) = gang(&job("cohort=hub-dies-once", &["--restarts", "1", "--lineage", path]));
    started_again(&launcher);
    let told = written(&launcher.stderr);
    for epoch in [1, 2] {
        let line = format!("clumsy gang: epoch {epoch} of job gang starts from nothing in the lineage at {path}\n");
        assert!(told.contains(&line), "{told}");
        assert_eq!(handed(&launcher, epoch), 6, "{}", written(&launcher.stdout));
    }
    let ledger = Ledger::open(&lineage).unwrap();
    assert_eq!(ledger.latest().unwrap(), Some((2, None)));

    // A job launched again on the directory goes on after the epochs it finds, from the
    // newest window that is complete.
    ledger.mark(2, 4, "first").unwrap();
    ledger.mark(2, 9, "second").unwrap();
    let (launcher, _) = gang(&job("cohort=window", &["--lineage", path]));
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(
        told.contains("epoch 3 of job gang resumes from window 9 of epoch 2 in the lineage at "),
        "{told}"
    );
    assert_eq!(
        holders(&launcher, "of epoch 3 holds 6 as Commit"),
        6,
        "{}",
        written(&launcher.stdout)
    );
    assert_eq!(handed(&launcher, 3), 6);
    let newest = Some(Base {
        epoch: 2,
        window: 9,
        token: "second".into(),
    });
    assert_eq!(ledger.started(3).unwrap(), Some(Started { epoch: 3, base: newest }));

    // A named window is resumed from in place of the newest.
    let (launcher, _) = gang(&job("cohort=window", &["--lineage", path, "--base", "2-4"]));
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(
        told.contains("epoch 4 of job gang resumes from window 4 of epoch 2 in the lineage at "),
        "{told}"
    );
    let named = Some(Base {
        epoch: 2,
        window: 4,
        token: "first".into(),
    });
    assert_eq!(ledger.latest().unwrap(), Some((4, named)));

    // The named window is the base of the first epoch of its launch alone: an epoch after it
    // resumes from what the one before it marked.
    let dies = [
        "--lineage",
        path,
        "--base",
        "2-4",
        "--restarts",
        "1",
        "--setting",
        "dies=5",
    ];
    let (launcher, _) = gang(&job("cohort=hub-marks-and-dies", &dies));
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(
        told.contains("epoch 5 of job gang resumes from window 4 of epoch 2 in the lineage at "),
        "{told}"
    );
    assert!(
        told.contains("epoch 6 of job gang resumes from window 6 of epoch 5 in the lineage at "),
        "{told}"
    );
    assert_eq!(
        holders(&launcher, "of epoch 6 holds 6 as Commit"),
        6,
        "{}",
        written(&launcher.stdout)
    );
    let kept = Some(Base {
        epoch: 5,
        window: 6,
        token: "kept".into(),
    });
    assert_eq!(
        ledger.started(6).unwrap(),
        Some(Started {
            epoch: 6,
            base: kept.clone()
        })
    );
    assert_eq!(ledger.latest().unwrap(), Some((6, kept)));

    // A named window that is not complete is refused, and starts nothing.
    let (launcher, _) = gang(&job("cohort=window", &["--lineage", path, "--base", "2-5"]));
    let told = written(&launcher.stderr);
    assert_eq!(launcher.status.code(), Some(i32::from(EXIT_REFUSED)), "{told}");
    assert!(
        told.contains("window 5 of epoch 2 is not complete in the lineage at "),
        "{told}"
    );
    assert!(launcher.stdout.is_empty(), "{}", written(&launcher.stdout));
    assert_eq!(ledger.started(7).unwrap(), None);

    // So is a window named to a job that keeps no lineage, by the command line.
    let (launcher, _) = gang(&job("cohort=window", &["--base", "2-4"]));
    assert_eq!(launcher.status.code(), Some(2), "{}", written(&launcher.stderr));
    assert!(launcher.stdout.is_empty(), "{}", written(&launcher.stdout));
    std::fs::remove_dir_all(&root).unwrap();
}

/// Start a launcher and read what it and its members say on standard error until `times`
/// lines have `said` in them. What was read comes back with what is still to be read. What
/// the members print stays in the launcher's pipe: a few lines.
#[cfg(unix)]
fn told_until(
    launcher: &mut Command,
    said: &str,
    times: usize,
) -> (std::process::Child, String, impl std::io::BufRead + use<>) {
    use std::io::BufReader;
    use std::process::Stdio;
    let mut launcher = launcher.stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut rest = BufReader::new(launcher.stderr.take().unwrap());
    let mut told = String::new();
    hear(&mut rest, &mut told, said, times);
    (launcher, told, rest)
}

/// Read what a launcher says from `rest` into `told` until `times` of its lines hold `said`.
#[cfg(unix)]
fn hear(rest: &mut impl std::io::BufRead, told: &mut String, said: &str, times: usize) {
    while told.lines().filter(|line| line.contains(said)).count() < times {
        assert_ne!(rest.read_line(told).unwrap(), 0, "nothing more said {said:?}: {told}");
    }
}

/// The launcher of a job with `options` that writes a trace, and the file it writes it to,
/// which `name` tells apart from the other tests'.
#[cfg(unix)]
fn tracing(name: &str, options: &[&str]) -> (Command, std::path::PathBuf) {
    let trace = std::env::temp_dir().join(format!("clumsy-gang-trace-{name}-{}", std::process::id()));
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(options);
    launcher.arg("--trace").arg(&trace);
    launcher.arg("--").arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    (launcher, trace)
}

/// The process that `trace` says was seated last in `slot` of gang `gang`, whichever
/// incarnation of the gang that is.
#[cfg(unix)]
fn seated(trace: &std::path::Path, gang: u32, slot: u32) -> libc::pid_t {
    let lines = std::fs::read_to_string(trace).unwrap();
    let (of, seat) = (
        format!(" gang {gang} incarnation "),
        format!(": slot {slot} is seated, process "),
    );
    let seated = lines.lines().rfind(|line| line.contains(&of) && line.contains(&seat));
    let seated = seated.unwrap_or_else(|| panic!("{lines}"));
    let process = seated.split(" process ").nth(1).unwrap().split(' ').next().unwrap();
    process.parse().unwrap()
}

/// Send `signal` to `process`, which this test started or its launcher did.
#[cfg(unix)]
fn signal(process: impl TryInto<libc::pid_t>, signal: libc::c_int) {
    let process = process.try_into().ok().expect("a process has a number libc can name");
    // SAFETY: a signal libc names, to a process of this test's own job.
    assert_eq!(unsafe { libc::kill(process, signal) }, 0);
}

/// Wait for `launcher` to end: its status, what its members wrote and all it said, after
/// `told`.
#[cfg(unix)]
fn ended(
    mut launcher: std::process::Child,
    mut rest: impl std::io::Read,
    mut told: String,
) -> (Option<i32>, String, String) {
    use std::io::Read as _;
    rest.read_to_string(&mut told).unwrap();
    let mut said = String::new();
    launcher.stdout.take().unwrap().read_to_string(&mut said).unwrap();
    (launcher.wait().unwrap().code(), said, told)
}

/// The seconds at which the line of `trace` that ends with `what` was written, and the
/// number of the line.
#[cfg(unix)]
fn traced(trace: &str, what: &str) -> (f64, usize) {
    let found = trace.lines().position(|line| line.ends_with(what));
    let found = found.unwrap_or_else(|| panic!("no line ends with {what:?}: {trace}"));
    let seconds = trace.lines().nth(found).unwrap().split(' ').next().unwrap();
    (seconds.parse().unwrap(), found)
}

/// A member holds at a point its job names for its slot, which its launcher says, and goes
/// on when the launcher is told to release what holds. The member in the other slot passes
/// the point, and the trace of the launcher has the gang from its start to its end.
#[cfg(unix)]
#[test]
fn a_member_holds_at_a_point_until_its_launcher_releases_it() {
    use std::io::Read as _;
    let trace = std::env::temp_dir().join(format!("clumsy-gang-trace-{}", std::process::id()));
    let mut launcher = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    launcher.args(["--slots", "2", "--pass-deadline-ms", "10000", "--hold", "1:the.point"]);
    launcher.args(["--member", "0:role=passes-a-point", "--member", "1:role=passes-a-point"]);
    launcher.arg("--trace").arg(&trace);
    launcher.arg("--").arg(std::env::current_exe().unwrap());
    launcher.args(["--exact", MEMBER, "--nocapture"]);
    let (mut launcher, mut told, mut rest) = told_until(&mut launcher, " slot 1 holds at the.point", 1);
    let held = Duration::from_millis(300);
    std::thread::sleep(held);
    // SAFETY: a signal to the launcher this test started, by a number libc names.
    assert_eq!(
        unsafe { libc::kill(libc::pid_t::try_from(launcher.id()).unwrap(), libc::SIGUSR1) },
        0
    );
    rest.read_to_string(&mut told).unwrap();
    assert!(launcher.wait().unwrap().success(), "{told}");
    assert_eq!(told.matches(" holds at ").count(), 1, "{told}");

    let lines = std::fs::read_to_string(&trace).unwrap();
    std::fs::remove_file(&trace).unwrap();
    let gang = "job gang epoch 1 gang 0 incarnation 1";
    let order = [
        "job gang: begins: gangs 1, slots 2".to_owned(),
        "job gang: epoch 1 begins".to_owned(),
        format!("{gang}: every member is told to go"),
        format!("{gang}: slot 1 holds at the.point"),
        format!("{gang}: slot 1 is released from the.point"),
        format!("{gang}: slot 1 has finished"),
        format!("{gang}: slot 1 is gone: it finished"),
        format!("{gang}: every member has finished"),
        format!("{gang}: ends: finished"),
        "job gang: ends: finished".to_owned(),
    ];
    let at: Vec<(f64, usize)> = order.iter().map(|what| traced(&lines, what)).collect();
    assert!(at.is_sorted_by_key(|(_, line)| *line), "{lines}");
    assert!(at[4].0 - at[3].0 >= held.as_secs_f64(), "{lines}");
    // Each member was seated, and each run of the program left well.
    for what in [
        "is seated, process",
        "of its program is process",
        "left with exit status: 0",
    ] {
        assert_eq!(lines.matches(what).count(), 2, "{lines}");
    }
    assert!(!lines.contains("slot 0 holds"), "{lines}");
}

/// A hold with a time ends by itself. The members that hold are idle for longer than a
/// member that runs may go without a wait on a peer, and their launcher does not take them
/// for stuck.
#[cfg(unix)]
#[test]
fn a_hold_lasts_as_long_as_it_is_asked_to() {
    let trace = std::env::temp_dir().join(format!("clumsy-gang-trace-lasts-{}", std::process::id()));
    let (launcher, took) = gang(&[
        "--slots",
        "2",
        "--pass-deadline-ms",
        "500",
        "--hold",
        "the.point=3000",
        "--member",
        "0:role=passes-a-point",
        "--member",
        "1:role=passes-a-point",
        "--trace",
        trace.to_str().unwrap(),
    ]);
    let told = written(&launcher.stderr);
    assert!(launcher.status.success(), "{told}");
    assert!(took >= Duration::from_secs(3), "{took:?}");
    assert_eq!(told.matches(" holds at the.point").count(), 2, "{told}");
    let lines = std::fs::read_to_string(&trace).unwrap();
    std::fs::remove_file(&trace).unwrap();
    for slot in 0..2 {
        let held = traced(&lines, &format!("slot {slot} holds at the.point")).0;
        let released = traced(&lines, &format!("slot {slot} is released from the.point")).0;
        assert!((3.0..4.0).contains(&(released - held)), "{lines}");
    }
}

/// A launcher that holds at its own point, between its look at the epochs of a lineage and
/// the link of its record, lets another launcher come between. The other begins the epoch
/// and runs it, and the one that held begins nothing: the name of its record is taken.
#[cfg(unix)]
#[test]
fn of_two_launchers_on_one_lineage_the_one_that_links_second_begins_nothing() {
    use std::io::Read as _;
    let root = std::env::temp_dir().join(format!("clumsy-gang-two-launchers-{}", std::process::id()));
    drop(std::fs::remove_dir_all(&root));
    let path = root.to_str().unwrap();
    let mut first = Command::new(env!("CARGO_BIN_EXE_clumsy-gang"));
    first.args(["--slots", "1", "--lineage", path, "--hold", "mint.looked"]);
    first.arg("--").arg(std::env::current_exe().unwrap());
    first.args(["--exact", MEMBER, "--nocapture"]);
    let (mut first, mut told, mut rest) = told_until(&mut first, "the launcher of job gang holds at mint.looked", 1);
    assert!(!root.join("start-1").exists());

    let (second, _) = gang(&["--slots", "1", "--lineage", path]);
    let began = written(&second.stderr);
    assert!(second.status.success(), "{began}");
    assert!(began.contains("epoch 1 of job gang starts from nothing"), "{began}");

    // SAFETY: a signal to the launcher this test started, by a number libc names.
    assert_eq!(
        unsafe { libc::kill(libc::pid_t::try_from(first.id()).unwrap(), libc::SIGUSR1) },
        0
    );
    rest.read_to_string(&mut told).unwrap();
    assert_eq!(first.wait().unwrap().code(), Some(1), "{told}");
    assert!(told.contains("start-1 is already in the lineage at "), "{told}");
    assert!(!told.contains("epoch 1 of job gang"), "{told}");
    assert!(!root.join("start-2").exists());
    std::fs::remove_dir_all(&root).unwrap();
}

/// Run a job of three gangs of two whose cohort runs one window, hold the four members of
/// the spoke gangs at `point`, kill the one in slot 1 of gang 1 there and release the others.
/// Gives what the members printed and what the launcher said.
#[cfg(unix)]
fn a_spoke_killed_at(point: &str) -> (String, String) {
    let options = job("cohort=window", &["--pass-deadline-ms", "10000", "--hold", point]);
    let (mut launcher, trace) = tracing(point, &options);
    let (launcher, mut told, mut rest) = told_until(&mut launcher, &format!(" holds at {point}"), 4);
    // The launcher's trace says which process a member is, whichever gang it is of.
    signal(seated(&trace, 1, 1), libc::SIGKILL);
    // The member that holds beside it is released only once it has seen its peer gone: one
    // that went on first would still give its share.
    hear(&mut rest, &mut told, " gang 1 incarnation 2 slot 0 ends its attempt", 1);
    signal(launcher.id(), libc::SIGUSR1);
    let (status, said, told) = ended(launcher, rest, told);
    // The job ends over the gang that lost a member: its hub has finished by the time the
    // launcher would start the gang again.
    assert_eq!(status, Some(1), "{said}{told}");
    assert!(told.contains("clumsy-gang: gang 1: "), "{told}");
    std::fs::remove_file(&trace).unwrap();
    (said, told)
}

/// How many members of the gangs that stand, the hub and gang 2, said they hold `held`.
#[cfg(unix)]
fn stand(said: &str, held: &str) -> usize {
    let stands = |line: &&str| !line.starts_with("gang 1 ") && line.ends_with(held);
    said.lines().filter(stands).count()
}

/// A member killed before its gang has sent a share: the window runs to its end for the
/// gangs that stand, with the lost term left out in both slots, and is void.
#[cfg(unix)]
#[test]
fn a_spoke_killed_before_its_share_voids_the_window() {
    let (said, told) = a_spoke_killed_at("window.share.before");
    assert_eq!(stand(&said, " of epoch 1 holds 4 as Void"), 4, "{said}{told}");
    assert_eq!(said.matches("Commit").count(), 0, "{said}{told}");
}

/// A member killed once it holds the result: every gang held the whole sum, and nobody
/// applies it.
#[cfg(unix)]
#[test]
fn a_spoke_killed_after_the_result_voids_the_window() {
    let (said, told) = a_spoke_killed_at("window.result.after");
    assert_eq!(stand(&said, " of epoch 1 holds 6 as Void"), 4, "{said}{told}");
    assert_eq!(said.matches("Commit").count(), 0, "{said}{told}");
}

/// A member killed once it has the outcome: the window stays committed for the gangs that
/// stand.
#[cfg(unix)]
#[test]
fn a_spoke_killed_after_the_outcome_leaves_the_window_committed() {
    let (said, told) = a_spoke_killed_at("window.outcome.after");
    assert_eq!(stand(&said, " of epoch 1 holds 6 as Commit"), 4, "{said}{told}");
    assert_eq!(said.matches("Void").count(), 0, "{said}{told}");
}

/// A gang that loses a member before the hub has gathered its cohort starts again, and the
/// hub gathers the gang that came in its place: the window holds every gang.
#[cfg(unix)]
#[test]
fn a_gang_lost_before_its_hub_has_gathered_starts_again_and_is_gathered() {
    let point = "cohort.call.before";
    let options = job("cohort=window", &["--restarts", "1", "--hold", point]);
    let (mut launcher, trace) = tracing("gathers", &options);
    let holds = format!(" holds at {point}");
    let (launcher, mut told, mut rest) = told_until(&mut launcher, &holds, 4);
    signal(seated(&trace, 1, 1), libc::SIGKILL);
    // The members of the gang that starts in its place hold where the first ones did.
    hear(&mut rest, &mut told, &holds, 6);
    signal(launcher.id(), libc::SIGUSR1);
    let (status, said, told) = ended(launcher, rest, told);
    assert_eq!(status, Some(0), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    assert!(!told.contains("every gang of the job starts again"), "{told}");
    let holds = |line: &&str| line.ends_with(" of epoch 1 holds 6 as Commit");
    assert_eq!(said.lines().filter(holds).count(), 6, "{said}{told}");
    std::fs::remove_file(&trace).unwrap();
}

/// A gang that loses a member while one slot of the hub still gathers, and the other has
/// sealed a window with it.
#[cfg(unix)]
#[test]
fn a_gang_lost_while_one_slot_of_its_hub_gathers_is_taken_back() {
    let more = [
        "--restarts",
        "1",
        "--hold",
        "1:cohort.call.before",
        "--hold",
        "0:the.sealed",
    ];
    let (mut launcher, trace) = tracing("half-gathered", &job("cohort=takes-back", &more));
    let holds = " holds at cohort.call.before";
    let (launcher, mut told, mut rest) = told_until(&mut launcher, holds, 2);
    // The publisher has gathered and holds with its first window open, which it sealed with
    // every gang, while the other member of the hub waits for its callers.
    hear(&mut rest, &mut told, " holds at the.sealed", 1);
    signal(seated(&trace, 1, 1), libc::SIGKILL);
    hear(&mut rest, &mut told, holds, 3);
    signal(launcher.id(), libc::SIGUSR1);
    let (status, said, told) = ended(launcher, rest, told);
    assert_eq!(status, Some(0), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    assert!(!told.contains("every gang of the job starts again"), "{told}");
    // The slot that had gathered sealed the window with the gang that was lost: it is void
    // for the hub and for the gang that stands.
    assert_eq!(stand(&said, " of window 0 as Void"), 4, "{said}{told}");
    // The slot that gathered late holds the gang that came in its place as one it gathered,
    // and the other as one that asks. The next window holds the gang in both.
    let holds = |line: &&str| line.ends_with(" holds 6 of window 1 as Commit");
    assert_eq!(said.lines().filter(holds).count(), 6, "{said}{told}");
    assert_eq!(said.matches("Commit").count(), 6, "{said}{told}");
    std::fs::remove_file(&trace).unwrap();
}

/// A gang that asks to be taken back, with a member that is stopped and not dead: its
/// session stands, so the hub takes the gang into its next window, and nothing comes from
/// that member. The launcher ends the gang over its silence, which voids the window, and the
/// job ends over that gang once its hub has finished.
#[cfg(unix)]
#[test]
fn a_gang_stopped_while_it_is_taken_back_voids_the_window_it_is_taken_into() {
    let options = job(
        "cohort=spoke-comes-back",
        &["--restarts", "2", "--hold", "0:the.taking"],
    );
    let (mut launcher, trace) = tracing("taken-back", &options);
    // The publisher holds once the gang that started again asks: every member of the hub
    // holds its caller, and the gang's members wait for a window.
    let (launcher, told, rest) = told_until(&mut launcher, " holds at the.taking", 1);
    signal(seated(&trace, 1, 0), libc::SIGSTOP);
    signal(launcher.id(), libc::SIGUSR1);
    let (status, said, told) = ended(launcher, rest, told);
    assert_eq!(status, Some(1), "{said}{told}");
    assert!(
        told.contains("clumsy-gang: gang 1: slot 0 has been silent for 2s"),
        "{told}"
    );
    // The window the gang died in and the one it was taken into are void for the hub and for
    // the gang that stands.
    assert_eq!(stand(&said, " of window 0 as Void"), 4, "{said}{told}");
    assert_eq!(stand(&said, " of window 1 as Void"), 4, "{said}{told}");
    assert_eq!(said.matches("Commit").count(), 0, "{said}{told}");
    // The hub has finished by the time the launcher would start the gang a second time, and
    // the restart that is left is not spent.
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    std::fs::remove_file(&trace).unwrap();
}

/// A member that holds other bytes than its hub is refused whenever it looks: also when the
/// hub has compared and shut the session before the member ran again, so that what the hub
/// holds and the end of the session are both there when it does.
#[cfg(unix)]
#[test]
fn a_spoke_that_holds_other_bytes_is_refused_though_its_hub_hung_up_before_it_looked() {
    let more = [
        "--restarts",
        "1",
        "--pass-deadline-ms",
        "5000",
        "--hold",
        "0:the.agreeing",
    ];
    let (mut launcher, trace) = tracing("disagrees", &job("cohort=spoke-disagrees", &more));
    let (launcher, mut told, mut rest) = told_until(&mut launcher, " holds at the.agreeing", 1);
    let spoke = seated(&trace, 1, 0);
    // The publisher holds after it has gathered, so the spoke's call was answered, and what
    // the spoke holds is on its way. The hub's words below say that it got there.
    std::thread::sleep(Duration::from_millis(200));
    signal(spoke, libc::SIGSTOP);
    signal(launcher.id(), libc::SIGUSR1);
    hear(&mut rest, &mut told, " lost gang 1: ", 1);
    assert!(
        told.contains(" slot 0 lost gang 1: gang 1 slot 0 holds another plan than gang 0 slot 0"),
        "{told}"
    );
    // Time for the end of the session to reach the member that is stopped. Nothing shows
    // that it has: were this too short, the member would look before the end is there, as a
    // member that was never stopped does, and be refused all the same.
    std::thread::sleep(Duration::from_millis(50));
    signal(spoke, libc::SIGCONT);
    let (status, said, told) = ended(launcher, rest, told);
    assert_eq!(status, Some(EXIT_REFUSED.into()), "{said}{told}");
    assert!(
        told.contains("slot 0: gang 0 slot 0 holds another plan than gang 1 slot 0"),
        "{told}"
    );
    // A refusal spends no restart.
    assert!(!told.contains(" starts again"), "{told}");
    std::fs::remove_file(&trace).unwrap();
}

/// A gang that members of the hub have seated while they still gather, and that is then
/// lost: the gang the launcher starts in its place is answered by the same members, which
/// seat it where the first one sat, and the window holds every gang.
#[cfg(unix)]
#[test]
fn a_gang_lost_once_its_gathering_hub_has_seated_it_is_seated_again() {
    let more = ["--restarts", "1", "--hold", "the.calling", "--hold", "the.called"];
    let (mut launcher, trace) = tracing("seated", &job("cohort=window", &more));
    // Gang 2 has yet to call, so both members of the hub still gather. Gang 1 was answered.
    let (launcher, mut told, mut rest) = told_until(&mut launcher, " holds at the.calling", 2);
    hear(&mut rest, &mut told, " holds at the.called", 2);
    signal(seated(&trace, 1, 1), libc::SIGKILL);
    hear(&mut rest, &mut told, " lost gang 1: ", 2);
    // The members of the gang that starts in its place hold once the hub has answered them.
    hear(&mut rest, &mut told, " holds at the.called", 4);
    signal(launcher.id(), libc::SIGUSR1);
    let (status, said, told) = ended(launcher, rest, told);
    assert_eq!(status, Some(0), "{said}{told}");
    assert_eq!(told.matches(" failed and starts again: ").count(), 1, "{told}");
    let holds = |line: &&str| line.ends_with(" of epoch 1 holds 6 as Commit");
    assert_eq!(said.lines().filter(holds).count(), 6, "{said}{told}");
    std::fs::remove_file(&trace).unwrap();
}
