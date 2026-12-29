//! Device memory lent between two processes on one card. The lender starts this test binary
//! again as the borrower, hands it the descriptor as its standard input and tells it over a
//! socket when to go on, so each test fixes which end lets go first.
#![cfg(all(target_os = "linux", any(feature = "cuda", feature = "hip")))]

use clumsy_gpu_driver::{
    Buffer,
    Device,
    GpuBackend,
    Lent,
    Stream,
};
use std::{
    error::Error,
    io::{
        Read,
        Write,
    },
    os::{
        fd::{
            FromRawFd,
            OwnedFd,
        },
        unix::net::{
            UnixListener,
            UnixStream,
        },
    },
    process::{
        Child,
        Command,
        Stdio,
    },
    rc::Rc,
    time::{
        Duration,
        Instant,
    },
};

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

const LENT: &str = "CLUMSY_TEST_LENT";
/// How long one end waits for the other before the test fails instead of hanging.
const PATIENCE: Duration = Duration::from_secs(60);

fn pattern(bytes: usize, salt: usize) -> Vec<u8> {
    (0..bytes).map(|at| (at * 31 + at / 4096 + salt) as u8).collect()
}

/// A backend whose free device memory a test can read.
trait Vendor: GpuBackend + Sized {
    fn unused(device: &Device<Self>) -> Outcome<usize>;
}
#[cfg(feature = "cuda")]
impl Vendor for clumsy_gpu_driver::Cuda {
    fn unused(device: &Device<Self>) -> Outcome<usize> {
        Ok(device.memory_info()?.0)
    }
}
#[cfg(feature = "hip")]
impl Vendor for clumsy_gpu_driver::Hip {
    fn unused(device: &Device<Self>) -> Outcome<usize> {
        Ok(device.memory_info()?.0)
    }
}

/// What the two processes tell each other, a byte at a time.
struct Talk(UnixStream);

impl Talk {
    fn over(socket: UnixStream) -> Outcome<Self> {
        socket.set_nonblocking(false)?;
        socket.set_read_timeout(Some(PATIENCE))?;
        Ok(Self(socket))
    }

    fn say(&mut self, word: u8) -> Outcome {
        Ok(self.0.write_all(&[word])?)
    }

    fn hear(&mut self, word: u8) -> Outcome {
        let mut heard = [0];
        self.0.read_exact(&mut heard)?;
        assert_eq!(heard[0], word, "the other process is at another step");
        Ok(())
    }
}

/// Start `test` of this binary as the borrower of `lent` in `scenario`, and wait until it
/// has called back.
fn started<B: Vendor>(stream: &Rc<Stream<B>>, test: &str, scenario: &str, lent: Lent) -> Outcome<(Child, Talk)> {
    let path = std::env::temp_dir().join(format!("clumsy-lend-{}-{scenario}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path)?;
    listener.set_nonblocking(true)?;
    let card = stream.context().card()?.map(|byte| format!("{byte:02x}")).concat();
    let description = format!("{scenario}:{}:{card}:{}", lent.bytes, path.display());
    let mut child = Command::new(std::env::current_exe()?)
        .args(["--exact", test, "--ignored", "--nocapture"])
        .env(LENT, description)
        // This process holds the card's development lock for both.
        .env("CLUMSY_DEVICE_LOCK", "off")
        .stdin(Stdio::from(lent.descriptor))
        .spawn()?;
    let until = Instant::now() + PATIENCE;
    let called = loop {
        match listener.accept() {
            Ok((socket, _)) => break Talk::over(socket),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {}
            Err(error) => break Err(error.into()),
        }
        if let Some(status) = child.try_wait()? {
            break Err(format!("the borrower left before it called back: {status}").into());
        }
        if Instant::now() > until {
            break Err("the borrower did not call back".into());
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    let _ = std::fs::remove_file(&path);
    match called {
        Ok(talk) => Ok((child, talk)),
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            Err(error)
        }
    }
}

fn left_well(mut child: Child) -> Outcome {
    let status = child.wait()?;
    assert!(status.success(), "the borrower failed: {status}");
    Ok(())
}

/// Write `pattern(_, salt)` over the whole of `slot` in two copies from this process's own
/// device memory, and read it back through this process's mapping.
fn fill<B: Vendor>(stream: &Rc<Stream<B>>, slot: &Buffer<B, u8>, salt: usize) -> Outcome {
    let bytes = slot.len();
    let source = stream.clone_htod(&pattern(bytes, salt))?;
    let middle = bytes / 2 + 123;
    for range in [0..middle, middle..bytes] {
        let reading = source.lease_read(std::slice::from_ref(&range))?.slice(range.clone())?;
        let (read, written) = clumsy_runtime::block_on(stream.copy(reading, slot.lease_write(range.clone())?)?)?;
        assert_eq!((read.len(), written.len()), (range.len(), range.len()));
    }
    assert!(stream.clone_dtoh(slot)? == pattern(bytes, salt));
    Ok(())
}

/// Lend a slab that is not a whole number of the card's units, let another process fill it
/// and leave, then read it back and release it.
fn filled_by_a_borrower<B: Vendor>(borrower: &str) -> Outcome {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let (slab, lent) = stream.lend((5 << 20) + 4096)?;
    assert!(lent.bytes >= (5 << 20) + 4096);
    assert_eq!(slab.len(), lent.bytes);
    assert_eq!(stream.context().take_allocation_peak(), lent.bytes);
    let (child, mut talk) = started(&stream, borrower, "fills", lent)?;
    talk.hear(b'd')?;
    left_well(child)?;
    assert!(stream.clone_dtoh(&slab)? == pattern(slab.len(), 1));
    drop(slab);
    stream.synchronize()?;
    Ok(())
}

/// A borrower that lets go of a slab and stays holds none of its memory where its runtime
/// gives it back: once the lender lets go as well, the card has it back. Where the runtime
/// keeps what a process borrowed, as [`Device::keeps_borrowed`] says, the card has none of it
/// back while the borrower stays and all of it once the borrower has ended.
fn given_back_by_a_borrower_that_stays<B: Vendor>(borrower: &str) -> Outcome {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let keeps = stream.context().keeps_borrowed()?;
    let before = B::unused(stream.context())?;
    let (slab, lent) = stream.lend(256 << 20)?;
    let bytes = lent.bytes;
    // Every reading below rests on the card counting the slab as taken.
    let counted = before.saturating_sub(B::unused(stream.context())?);
    assert!(
        counted > bytes / 2,
        "the card counts {counted} bytes as taken by a slab of {bytes}"
    );
    let (child, mut talk) = started(&stream, borrower, "returns", lent)?;
    talk.hear(b'd')?;
    // The borrower has let go and still runs, so all that changes from here is the slab.
    let held = B::unused(stream.context())?;
    drop(slab);
    stream.synchronize()?;
    let back = B::unused(stream.context())?.saturating_sub(held);
    talk.say(b'g')?;
    left_well(child)?;
    eprintln!("a borrower that stays gave back {back} of {bytes} bytes; its runtime keeps what it borrowed: {keeps}");
    if !keeps {
        assert!(
            back > bytes / 2,
            "the card has {back} bytes back of the {bytes} that were lent"
        );
        return Ok(());
    }
    assert!(
        back < bytes / 2,
        "the card has {back} bytes back of {bytes} that the borrower's runtime keeps until it ends"
    );
    // A card takes back what a process held a moment after the process has ended. The
    // borrower may have held more of the card than the slab, so the card is held against what
    // it had before the loan.
    let until = Instant::now() + PATIENCE;
    loop {
        let short = before.saturating_sub(B::unused(stream.context())?);
        if short < bytes / 2 {
            eprintln!("once the borrower had ended the card was {short} bytes short of what it had before the loan");
            return Ok(());
        }
        assert!(
            Instant::now() < until,
            "the card is {short} bytes short of what it had before {bytes} were lent to a borrower that has ended"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// A lender that lets go first leaves the memory to its borrower: nothing the lender
/// allocates afterwards is the memory the borrower still writes.
fn kept_by_a_borrower_after_its_lender<B: Vendor>(borrower: &str) -> Outcome {
    let stream = Device::<B>::new(0)?.new_stream()?;
    let (slab, lent) = stream.lend(1 << 20)?;
    let bytes = lent.bytes;
    let (child, mut talk) = started(&stream, borrower, "outlives", lent)?;
    talk.hear(b'm')?;
    drop(slab);
    stream.synchronize()?;
    let own = vec![0xa5u8; bytes];
    let ours = (0..16)
        .map(|_| stream.clone_htod(&own))
        .collect::<Result<Vec<_>, _>>()?;
    stream.synchronize()?;
    talk.say(b'g')?;
    talk.hear(b'd')?;
    for buffer in &ours {
        assert!(
            stream.clone_dtoh(buffer)? == own,
            "the borrower wrote into the lender's new memory"
        );
    }
    left_well(child)
}

/// Map what the lender described and do what its scenario asks of a borrower.
fn borrower<B: Vendor>() -> Outcome {
    let Ok(description) = std::env::var(LENT) else {
        return Ok(());
    };
    let mut fields = description.splitn(4, ':');
    let mut field = |name: &str| fields.next().ok_or(name.to_owned());
    let scenario = field("scenario")?;
    let bytes = field("bytes")?.parse()?;
    let card = field("card")?;
    let mut talk = Talk::over(UnixStream::connect(field("socket")?)?)?;
    // SAFETY: the lender passed the descriptor as this process's standard input.
    let descriptor = unsafe { OwnedFd::from_raw_fd(0) };
    let stream = Device::<B>::new(0)?.new_stream()?;
    assert_eq!(
        stream.context().card()?.map(|byte| format!("{byte:02x}")).concat(),
        card
    );
    // SAFETY: the lender's own description of the memory behind the descriptor.
    let slot = unsafe { stream.borrow(&Lent { descriptor, bytes })? };
    assert_eq!(stream.context().take_allocation_peak(), 0, "the lender owns the slab");
    let release = |slot| {
        drop(slot);
        stream.synchronize()
    };
    match scenario {
        "fills" => {
            fill(&stream, &slot, 1)?;
            release(slot)?;
            talk.say(b'd')?;
        }
        "returns" => {
            release(slot)?;
            talk.say(b'd')?;
            talk.hear(b'g')?;
        }
        "outlives" => {
            talk.say(b'm')?;
            talk.hear(b'g')?;
            fill(&stream, &slot, 3)?;
            talk.say(b'd')?;
            release(slot)?;
        }
        other => return Err(format!("no scenario {other}").into()),
    }
    Ok(())
}

macro_rules! vendor {
    ($backend:ty, $requires:literal, $lends:ident, $outlives:ident, $borrows:ident) => {
        #[test]
        #[ignore = $requires]
        fn $lends() -> Outcome {
            filled_by_a_borrower::<$backend>(stringify!($borrows))
        }
        #[test]
        #[ignore = $requires]
        fn $outlives() -> Outcome {
            kept_by_a_borrower_after_its_lender::<$backend>(stringify!($borrows))
        }
        #[test]
        #[ignore = "started by the lending tests with a descriptor"]
        fn $borrows() -> Outcome {
            borrower::<$backend>()
        }
    };
}

#[cfg(feature = "cuda")]
vendor!(
    clumsy_gpu_driver::Cuda,
    "requires CUDA and room for a second process on the card",
    cuda_lends_to_another_process,
    cuda_borrower_keeps_what_its_lender_let_go,
    cuda_borrows_from_its_launcher
);
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires CUDA and room for a second process on the card"]
fn cuda_has_back_what_a_staying_borrower_let_go() -> Outcome {
    given_back_by_a_borrower_that_stays::<clumsy_gpu_driver::Cuda>("cuda_borrows_from_its_launcher")
}
#[cfg(feature = "hip")]
vendor!(
    clumsy_gpu_driver::Hip,
    "requires HIP and room for a second process on the card",
    hip_lends_to_another_process,
    hip_borrower_keeps_what_its_lender_let_go,
    hip_borrows_from_its_launcher
);
#[cfg(feature = "hip")]
#[test]
#[ignore = "requires HIP and room for a second process on the card"]
fn hip_has_back_what_a_staying_borrower_gives() -> Outcome {
    given_back_by_a_borrower_that_stays::<clumsy_gpu_driver::Hip>("hip_borrows_from_its_launcher")
}
