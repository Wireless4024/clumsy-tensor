//! The place `guests`: two machines under KVM, each with a kernel and a clock of its own, and
//! one link between their emulators.
//!
//! A guest shows this machine no process. What a row knows is what the guests write on their
//! serial lines: everything the launcher and its members wrote in the first, the launcher's
//! status, and when the member of the second was there and when it was gone. What is done to
//! a guest is what happens to a machine: its link goes down, or it is gone.
use super::{
    ADDRESSES,
    BLOCK,
    BUILT,
    Fault,
    Found,
    GANG,
    GONE,
    HURT,
    MEET,
    MEMBER,
    NETWORK,
    OTHERS,
    OWN,
    PATIENCE,
    ROUNDS,
    ROUNDS_HURT,
    SILENT,
    WARM,
    call,
    recorded,
    started,
};
use anyhow::{
    Context,
    Result,
    bail,
    ensure,
};
use std::{
    env,
    fs,
    io::{
        BufRead,
        BufReader,
        Read,
        Write,
    },
    os::unix::{
        fs::{
            PermissionsExt,
            symlink,
        },
        net::UnixStream,
    },
    path::{
        Path,
        PathBuf,
    },
    process::{
        self,
        Child,
        Command,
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

/// What runs a guest.
const EMULATOR: &str = "qemu-system-x86_64";
/// What a guest has for a userland: its shell, and what starts and finds its member.
const BUSYBOX: &str = "busybox";
/// What makes the guests' image from a directory, as the user the harness runs as.
const MKE2FS: &str = "mke2fs";
/// What ties an emulator to the life of the harness: a harness that is killed leaves no guest
/// running.
const SETPRIV: &str = "setpriv";
/// What the guest's first process and the launcher's run call by name.
const APPLETS: [&str; 4] = ["sh", "nc", "pidof", "sleep"];
/// How long a guest has from the start of its emulator to its first line.
const BOOT: Duration = Duration::from_secs(30);
/// The room the image has over what is put in it, in blocks of 1024 bytes.
const ROOM: u64 = 8192;
/// The name an emulator knows its guest's end of the link by.
const PORT: &str = "port";
/// What a guest writes once its end of the link is set up, as `INIT` has it.
const READY: &str = "guest: ready";
/// What the second guest writes when a member runs in it, and when none does any more.
const THERE: &str = "guest: the member is there";
const AWAY: &str = "guest: the member is gone";
/// What the first guest writes before the launcher's status.
const LEFT: &str = "guest: the launcher left with ";

/// The first process of a guest. The kernel's command line says which side of the link the
/// guest is, its address and its peer's, and what the launcher runs.
///
/// The second guest takes whatever its peer sends it as the lines of a shell, which is how
/// its member is started and how the member's lines come back: the launcher's run lasts as
/// long as that member. A link that is down brings nothing back, so the guest says on its
/// own serial line when a member is there and when it is gone.
const INIT: &str = r#"#!/bin/busybox sh
b=/bin/busybox
$b mount -t proc proc /proc
$b mount -t sysfs sys /sys
$b mount -t devtmpfs dev /dev 2>/dev/null
$b mount -t tmpfs tmp /tmp
for word in $($b cat /proc/cmdline); do
    case $word in
        gang.side=*) side=${word#gang.side=} ;;
        gang.own=*) own=${word#gang.own=} ;;
        gang.peer=*) peer=${word#gang.peer=} ;;
        gang.fabric=*) fabric=${word#gang.fabric=} ;;
        gang.rounds=*) rounds=${word#gang.rounds=} ;;
        gang.meet=*) meet=${word#gang.meet=} ;;
        gang.launcher=*) launcher=${word#gang.launcher=} ;;
        gang.member=*) member=${word#gang.member=} ;;
    esac
done
$b hostname "guest-$side"
if ! { $b ip link set lo up && $b ip addr add "$own" dev eth0 && $b ip link set eth0 up; }; then
    echo "guest: its end of the link was not set up"
    $b poweroff -f
fi
export PATH=/bin HOME=/tmp
echo "guest: ready"
if [ "$side" = 1 ]; then
    (
        seen=0
        while :; do
            if pidof "${member##*/}" >/dev/null; then
                [ $seen = 1 ] || echo "guest: the member is there"
                seen=1
            elif [ $seen = 1 ]; then
                seen=0
                echo "guest: the member is gone"
            fi
            sleep 0.05
        done
    ) &
    exec nc -ll -p 7000 -e /bin/sh
fi
until echo exit | nc -w 1 "$peer" 7000 2>/dev/null; do sleep 0.1; done
"$launcher" --slots 2 --record --rendezvous-deadline-ms "$meet" --fabric "$fabric" \
    --setting "rounds=$rounds" --setting pause-ms=100 --starts 1 -- \
    sh -c 'CLUMSY_SLOT=0 "$@" & echo "export CLUMSY_INVITATION='"'"'$CLUMSY_INVITATION'"'"' CLUMSY_SLOT=1; exec $* 2>&1" | nc "$0" 7000; wait' \
    "$peer" "$member"
echo "guest: the launcher left with $?"
$b poweroff -f
"#;

/// Run every one of `faults` on two guests that boot `kernel`, and say which rows did not end
/// as the guide says.
pub(super) fn run(built: &str, kernel: &Path, faults: &[Fault], verbose: bool) -> Result<Box<[Fault]>> {
    let guests = Guests::make(built, kernel)?;
    let mut failed = Vec::new();
    for fault in faults {
        if !guests.row(*fault, verbose)? {
            failed.push(*fault);
        }
    }
    Ok(failed.into())
}

/// What every guest of one harness boots, in a directory of the harness's own.
struct Guests {
    own: PathBuf,
    setpriv: PathBuf,
    emulator: PathBuf,
    kernel: PathBuf,
}

impl Guests {
    fn make(built: &str, kernel: &Path) -> Result<Self> {
        ensure!(
            kernel.is_file(),
            "{} is no file: --kernel takes the kernel image the guests boot",
            kernel.display()
        );
        let kvm = fs::OpenOptions::new().read(true).write(true).open("/dev/kvm");
        kvm.context("this user cannot open /dev/kvm: the place guests runs its guests under KVM")?;
        let setpriv = program(SETPRIV)?;
        let emulator = program(EMULATOR)?;
        let own = env::temp_dir().join(format!("{OWN}{}-guests", process::id()));
        fs::create_dir(&own).with_context(|| format!("{} was not made", own.display()))?;
        let made = Self {
            own,
            setpriv,
            emulator,
            kernel: kernel.into(),
        };
        made.stage(Path::new(built))?;
        Ok(made)
    }

    fn image(&self) -> PathBuf {
        self.own.join("image")
    }

    /// Make the one image both guests boot, read only: a shell, the launcher, the member and
    /// what they load, each at the path it has on this machine.
    fn stage(&self, built: &Path) -> Result<()> {
        let root = self.own.join("root");
        for directory in ["bin", "dev", "proc", "sys", "tmp"] {
            fs::create_dir_all(root.join(directory))?;
        }
        let put = |from: &Path, to: &str| -> Result<()> {
            let to = root.join(to.trim_start_matches('/'));
            if to.exists() {
                return Ok(());
            }
            if let Some(above) = to.parent() {
                fs::create_dir_all(above)?;
            }
            fs::copy(from, &to).with_context(|| format!("{} was not copied", from.display()))?;
            Ok(())
        };
        let busybox = program(BUSYBOX)?;
        put(&busybox, "bin/busybox")?;
        for applet in APPLETS {
            symlink("busybox", root.join("bin").join(applet))?;
        }
        let init = root.join("init");
        fs::write(&init, INIT)?;
        fs::set_permissions(&init, fs::Permissions::from_mode(0o755))?;
        let programs = [GANG, MEMBER].map(|program| (built.join(program), format!("{BUILT}/{program}")));
        for (from, to) in programs.iter().map(|(from, to)| (from.as_path(), to.as_str())) {
            put(from, to)?;
        }
        for from in programs
            .iter()
            .map(|(from, _)| from.as_path())
            .chain([busybox.as_path()])
        {
            for library in &*libraries(from)? {
                put(Path::new(&**library), library)?;
            }
        }
        let blocks = size(&root)? / 1024 * 12 / 10 + ROOM;
        let mke2fs = program(MKE2FS)?;
        let words = ["-q", "-t", "ext4", "-E", "root_owner=0:0", "-d"];
        let image = self.image();
        let named = [text(&root)?, text(&image)?, &format!("{blocks}k")];
        call(text(&mke2fs)?, &[&words[..], &named[..]].concat())?;
        Ok(())
    }

    fn row(&self, fault: Fault, verbose: bool) -> Result<bool> {
        println!(
            "guests {}: a gang of two, started by one run of a shell, in two guests under KVM",
            super::word(fault)
        );
        let rounds = if fault == Fault::Unhurt { ROUNDS } else { ROUNDS_HURT };
        let mut first = Guest::boot(self, 0, rounds)?;
        let mut second = Guest::boot(self, HURT, rounds)?;
        for slot in 0..2 {
            let said = |line: &str| started(line).is_some_and(|(of, _)| of == slot);
            first.wait("a member did not start", MEET + PATIENCE, said)?;
        }
        second.wait("its member was not seen", PATIENCE, |line| line == THERE)?;
        let mut found = Found::default();
        match fault {
            Fault::Unhurt => {
                let (status, _) = first.left(MEET + PATIENCE)?;
                found.check(format!("the launcher left with status 0 ({status})"), status == 0);
                let record = first.record();
                found.check(
                    format!("the record has two lines ({})", record.len()),
                    record.len() == 2,
                );
                let bytes = rounds * BLOCK;
                let moved = format!("sent {bytes} bytes, received {bytes} bytes and finished");
                for slot in 0..2 {
                    let said = record.iter().find(|(of, _)| *of == slot);
                    let said = said.map(|(_, said)| &**said).unwrap_or_default();
                    found.check(format!("slot {slot} {moved}"), said.ends_with(&moved));
                    let from = format!(" on guest-{slot} at {}:", ADDRESSES[slot]);
                    found.check(
                        format!("slot {slot} ran on guest-{slot} and came from {}", ADDRESSES[slot]),
                        said.contains(&from),
                    );
                }
                let gone = second.wait("its member did not leave", PATIENCE, |line| line == AWAY);
                found.check("the member of the second guest is gone", gone.is_ok());
            }
            Fault::CutLink | Fault::KillNode => {
                thread::sleep(WARM);
                let hurt_at = Instant::now();
                if fault == Fault::CutLink {
                    second.cut()?;
                    // Its line does not come over a link that is down: its guest says when it
                    // left.
                    let lost = "the member that was cut off did not leave";
                    let gone_at = second.wait(lost, SILENT + PATIENCE, |line| line == AWAY)?;
                    let took = gone_at.duration_since(hurt_at);
                    found.within("the member that was cut off was gone", took, SILENT);
                } else {
                    second.kill()?;
                }
                // The launcher reaches nothing in a guest that is cut off or gone, and can
                // only name the member it lost.
                let budget = SILENT + OTHERS + GONE;
                let (status, left_at) = first.left(budget + PATIENCE)?;
                found.check(format!("the launcher left with status 75 ({status})"), status == 75);
                let cause = first.cause();
                for say in ["slot 1 has been silent for 2s", "not seen gone"] {
                    found.check(format!("its cause says `{say}`"), cause.contains(say));
                }
                found.within("the launcher left", left_at.duration_since(hurt_at), budget);
                let record = first.record();
                let of_hurt = record.iter().find(|(slot, _)| *slot == HURT);
                let of_hurt = of_hurt.map(|(_, said)| &**said).unwrap_or_default();
                found.check(
                    "its record says slot 1 `was not seen gone`",
                    of_hurt.ends_with("was not seen gone"),
                );
            }
            _ => bail!(
                "{} is done to a process, and a guest shows this machine none",
                super::word(fault)
            ),
        }
        let off = first.off(PATIENCE);
        found.check("the first guest turned itself off after the launcher", off);
        let passed = found.checks.iter().all(|(_, holds)| *holds);
        for (what, holds) in &found.checks {
            println!("  {}  {what}", if *holds { "ok  " } else { "FAIL" });
        }
        if verbose || !passed {
            for guest in [&first, &second] {
                for (_, line) in &*guest.lines.all() {
                    println!("        guest {}| {line}", guest.side);
                }
            }
        } else {
            let cause = first.cause();
            let record = first.record();
            let record = record
                .iter()
                .map(|(slot, said)| format!("record: slot {slot} {said}").into());
            for line in (!cause.is_empty()).then_some(cause).into_iter().chain(record) {
                println!("        {line}");
            }
        }
        Ok(passed)
    }
}

impl Drop for Guests {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.own);
    }
}

/// What a guest wrote on its serial line and what its emulator said, line by line, with when
/// each came.
#[derive(Clone, Default)]
struct Lines(Arc<Mutex<Vec<(Instant, Box<str>)>>>);

impl Lines {
    fn listen(&self, from: impl Read + Send + 'static) {
        let lines = self.clone();
        // The thread ends with the emulator, which holds the other end.
        thread::spawn(move || {
            for line in BufReader::new(from).split(b'\n') {
                let Ok(line) = line else { break };
                let line = String::from_utf8_lossy(&line);
                // A serial line ends its lines as a terminal does.
                let line = line.trim_end_matches('\r').into();
                let mut lines = lines.0.lock().unwrap_or_else(PoisonError::into_inner);
                lines.push((Instant::now(), line));
            }
        });
    }

    fn all(&self) -> Box<[(Instant, Box<str>)]> {
        let lines = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        lines.as_slice().into()
    }
}

/// One guest: its emulator, which is a process of the harness, and what it wrote.
struct Guest {
    side: usize,
    emulator: Child,
    lines: Lines,
    monitor: PathBuf,
}

impl Guest {
    /// Start the guest of `side` and wait until its end of the link is set up. The first
    /// guest's emulator listens for the second's, so the first is booted first.
    fn boot(place: &Guests, side: usize, rounds: u64) -> Result<Self> {
        let prefix = NETWORK.split_once('/').map_or("", |(_, prefix)| prefix);
        let said = format!(
            "console=ttyS0 quiet panic=-1 root=/dev/vda ro init=/init gang.side={side} gang.own={}/{prefix} \
             gang.peer={} gang.fabric={NETWORK} gang.rounds={rounds} gang.meet={} gang.launcher={BUILT}/{GANG} \
             gang.member={BUILT}/{MEMBER}",
            ADDRESSES[side],
            ADDRESSES[1 - side],
            MEET.as_millis()
        );
        let monitor = place.own.join(format!("monitor-{side}"));
        let listens = if side == 0 { "on" } else { "off" };
        let mut emulator = Command::new(&place.setpriv);
        emulator.args(["--pdeathsig", "KILL"]).arg(&place.emulator);
        emulator.args(["-enable-kvm", "-cpu", "host", "-m", "256", "-smp", "1"]);
        emulator.args(["-display", "none", "-no-reboot", "-serial", "stdio"]);
        emulator.arg("-qmp");
        emulator.arg(format!("unix:{},server=on,wait=off", value(&monitor)?));
        emulator.arg("-kernel").arg(&place.kernel).arg("-append").arg(said);
        emulator.arg("-drive");
        emulator.arg(format!(
            "file={},format=raw,if=virtio,readonly=on",
            value(&place.image())?
        ));
        emulator.arg("-netdev");
        emulator.arg(format!(
            "stream,id=link,server={listens},addr.type=unix,addr.path={}",
            value(&place.own.join("link"))?
        ));
        emulator.arg("-device");
        emulator.arg(format!(
            "virtio-net-pci,netdev=link,id={PORT},mac=52:54:00:80:00:0{}",
            side + 1
        ));
        emulator
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut emulator = emulator
            .spawn()
            .with_context(|| format!("`{EMULATOR}` did not start"))?;
        let lines = Lines::default();
        lines.listen(emulator.stdout.take().context("the emulator has no standard output")?);
        lines.listen(emulator.stderr.take().context("the emulator has no standard error")?);
        let mut guest = Self {
            side,
            emulator,
            lines,
            monitor,
        };
        let lost = "it did not come up, as with a kernel that has no virtio block, virtio net or ext4 built in";
        guest.wait(lost, BOOT, |line| line == READY)?;
        Ok(guest)
    }

    /// Wait for a line that `is` the one waited for, and say when it came. A guest that is
    /// gone writes no more: everything it wrote is said with what was `lost`.
    fn wait(&mut self, lost: &str, within: Duration, is: impl Fn(&str) -> bool) -> Result<Instant> {
        let until = Instant::now() + within;
        let came = |lines: &Lines| lines.all().iter().find(|(_, line)| is(line)).map(|(at, _)| *at);
        loop {
            if let Some(at) = came(&self.lines) {
                return Ok(at);
            }
            let gone = !matches!(self.emulator.try_wait(), Ok(None));
            if gone {
                // Its last lines may still be on their way.
                thread::sleep(Duration::from_millis(200));
                if let Some(at) = came(&self.lines) {
                    return Ok(at);
                }
            }
            if gone || Instant::now() >= until {
                let lines = self.lines.all();
                let wrote: Vec<&str> = lines.iter().map(|(_, line)| &**line).collect();
                let gone = if gone { ", and its emulator is gone" } else { "" };
                bail!("guest {}: {lost}{gone}. It wrote:\n{}", self.side, wrote.join("\n"));
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    /// The status the launcher left with, and when the guest said so.
    fn left(&mut self, within: Duration) -> Result<(i32, Instant)> {
        let at = self.wait("the launcher did not end", within, |line| status(line).is_some())?;
        let lines = self.lines.all();
        let status = lines.iter().find_map(|(_, line)| status(line));
        Ok((status.context("the launcher's status is not a number")?, at))
    }

    /// Whether the guest turned itself off within `within`, which ends its emulator.
    fn off(&mut self, within: Duration) -> bool {
        let until = Instant::now() + within;
        while matches!(self.emulator.try_wait(), Ok(None)) && Instant::now() < until {
            thread::sleep(Duration::from_millis(5));
        }
        matches!(self.emulator.try_wait(), Ok(Some(status)) if status.success())
    }

    /// The last thing the launcher said of how its job ended.
    fn cause(&self) -> Box<str> {
        let lines = self.lines.all();
        let said = lines.iter().rev().find(|(_, line)| line.starts_with("clumsy-gang: "));
        said.map(|(_, line)| line.clone()).unwrap_or_default()
    }

    /// The launcher's record: what it says of each slot.
    fn record(&self) -> Box<[(usize, Box<str>)]> {
        let lines = self.lines.all();
        let of = lines.iter().filter_map(|(_, line)| recorded(line));
        of.map(|(slot, said)| (slot, said.into())).collect()
    }

    /// Take the guest's end of the link down, as a cable that is pulled: its kernel sees the
    /// carrier go, and nothing of either side reaches the other.
    fn cut(&self) -> Result<()> {
        let monitor = UnixStream::connect(&self.monitor).context("the guest's monitor is not there")?;
        monitor.set_read_timeout(Some(PATIENCE))?;
        let mut answers = BufReader::new(monitor.try_clone()?).lines();
        // The monitor answers each thing it is asked with one line that has what it returns.
        let mut ask = |mut to: &UnixStream, what: &str| -> Result<()> {
            to.write_all(what.as_bytes())?;
            loop {
                let answer = answers.next().context("the guest's monitor hung up")?;
                let answer = answer.context("the guest's monitor did not answer")?;
                ensure!(
                    !answer.contains("\"error\""),
                    "the guest's monitor refused {what}: {answer}"
                );
                if answer.contains("\"return\"") {
                    return Ok(());
                }
            }
        };
        ask(&monitor, "{\"execute\":\"qmp_capabilities\"}\n")?;
        ask(
            &monitor,
            &format!("{{\"execute\":\"set_link\",\"arguments\":{{\"name\":\"{PORT}\",\"up\":false}}}}\n"),
        )
    }

    /// End the guest as a machine that loses its power: nothing in it runs another step.
    fn kill(&mut self) -> Result<()> {
        self.emulator.kill().context("the guest's emulator was not killed")
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        let _ = self.emulator.kill();
        let _ = self.emulator.wait();
    }
}

/// The status in the line the first guest writes when its launcher has left.
fn status(line: &str) -> Option<i32> {
    line.strip_prefix(LEFT)?.parse().ok()
}

/// Where this machine has `name`: on the path, or where a system keeps what it expects only
/// root to run.
fn program(name: &str) -> Result<PathBuf> {
    let path = env::var_os("PATH").unwrap_or_default();
    let places = env::split_paths(&path).chain(["/usr/sbin", "/sbin"].map(PathBuf::from));
    let mut found = places.map(|place| place.join(name)).filter(|file| file.is_file());
    let found = found.next();
    found.with_context(|| format!("this machine has no `{name}`, which the place guests takes"))
}

fn text(path: &Path) -> Result<&str> {
    path.to_str().with_context(|| format!("{} is not text", path.display()))
}

/// `path` as a value among an emulator's options, where one comma ends a value and two stand
/// for one.
fn value(path: &Path) -> Result<String> {
    Ok(text(path)?.replace(',', ",,"))
}

/// The libraries `program` loads, by the paths its loader finds them at, and the loader. A
/// program that loads nothing has none, which `ldd` calls a failure.
fn libraries(program: &Path) -> Result<Box<[Box<str>]>> {
    let output = Command::new("ldd").arg(program).stdin(Stdio::null()).output();
    let output = output.context("`ldd` did not run")?;
    let said = String::from_utf8_lossy(&output.stdout);
    ensure!(
        !said.contains("not found"),
        "{} loads what this machine does not have:\n{said}",
        program.display()
    );
    Ok(said.lines().filter_map(loaded).map(Into::into).collect())
}

/// The path one line of `ldd` names: a library the loader found, or the loader itself.
fn loaded(line: &str) -> Option<&str> {
    let line = line.trim();
    let path = line.split_once(" => ").map_or(line, |(_, found)| found);
    let path = path.split(' ').next()?;
    path.starts_with('/').then_some(path)
}

/// The bytes of every file under `directory`.
fn size(directory: &Path) -> Result<u64> {
    let mut bytes = 0;
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            bytes += size(&entry.path())?;
        } else if kind.is_file() {
            bytes += entry.metadata()?.len();
        }
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_of_ldd_names_what_is_loaded_from_a_path() {
        let found = "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0000000000)";
        assert_eq!(loaded(found), Some("/lib/x86_64-linux-gnu/libc.so.6"));
        let loader = "\t/lib64/ld-linux-x86-64.so.2 (0x00007f0000000000)";
        assert_eq!(loaded(loader), Some("/lib64/ld-linux-x86-64.so.2"));
        assert_eq!(loaded("\tlinux-vdso.so.1 (0x00007ffc00000000)"), None);
        assert_eq!(loaded("\tnot a dynamic executable"), None);
    }

    #[test]
    fn a_guest_says_what_its_launcher_left_with() {
        assert_eq!(status("guest: the launcher left with 75"), Some(75));
        assert_eq!(status("guest: ready"), None);
        assert_eq!(status("clumsy-gang: the launcher left with 75"), None);
    }
}
