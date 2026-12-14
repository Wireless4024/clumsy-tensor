//! Boundary-only completion costs on the real local runtime. No per-poll clock,
//! vector growth or custom executor is included in the pure wait measurements.
use super::{
    cuda_launch,
    expected,
};
use clumsy_gpu_driver::{
    Buffer,
    Completion,
    CompletionMode,
    Cuda,
    Device,
    DeviceOptions,
    DeviceReservation,
    Event,
    GpuBackend,
    Module,
    Stream,
};
use clumsy_runtime::{
    AsyncReadAt,
    Runtime,
};
use std::{
    cell::Cell,
    future::{
        Future,
        poll_fn,
    },
    path::Path,
    pin::Pin,
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
    time::{
        Duration,
        Instant,
    },
};

type R<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Output = Buffer<Cuda, u32>;
type Ticket = Completion<Cuda, Output>;

fn cpu_clock(id: libc::clockid_t) -> Duration {
    let mut time = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: clock_gettime writes exactly the initialized timespec storage.
    assert_eq!(unsafe { libc::clock_gettime(id, &mut time) }, 0);
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}
struct Mark {
    wall: Instant,
    thread: Duration,
    process: Duration,
}
#[derive(Default)]
struct Cost {
    wall: Duration,
    thread: Duration,
    process: Duration,
}
impl Mark {
    fn now() -> Self {
        Self {
            wall: Instant::now(),
            thread: cpu_clock(libc::CLOCK_THREAD_CPUTIME_ID),
            process: cpu_clock(libc::CLOCK_PROCESS_CPUTIME_ID),
        }
    }
    fn elapsed(self) -> Cost {
        let thread = cpu_clock(libc::CLOCK_THREAD_CPUTIME_ID) - self.thread;
        let process = cpu_clock(libc::CLOCK_PROCESS_CPUTIME_ID) - self.process;
        Cost {
            wall: self.wall.elapsed(),
            thread,
            process,
        }
    }
}
fn us(time: Duration) -> f64 {
    time.as_secs_f64() * 1e6
}
#[derive(Default)]
struct Counts {
    polls: u64,
    pending: u64,
}
async fn counted(ticket: &mut Ticket, counts: &mut Counts) -> clumsy_gpu_driver::Result<Output> {
    poll_fn(|cx| {
        counts.polls += 1;
        let result = Pin::new(&mut *ticket).poll(cx);
        counts.pending += u64::from(result.is_pending());
        result
    })
    .await
}

// Experimental control only: this intentionally blocks the owner after each
// pending poll to measure a requested one-microsecond OS sleep.
async fn slept(ticket: &mut Ticket, counts: &mut Counts) -> clumsy_gpu_driver::Result<Output> {
    poll_fn(|cx| {
        counts.polls += 1;
        let result = Pin::new(&mut *ticket).poll(cx);
        if result.is_pending() {
            counts.pending += 1;
            std::thread::sleep(Duration::from_micros(1));
        }
        result
    })
    .await
}
struct Fixture {
    device: Rc<Device<Cuda>>,
    stream: Rc<Stream<Cuda>>,
    module: Rc<Module<Cuda>>,
    output: Option<Output>,
    begin: Event<Cuda>,
    end: Event<Cuda>,
}
impl Fixture {
    fn new(image: &Path) -> R<Self> {
        // The in-process reservation is shared with Device::with_options, so
        // admission can be timed separately without taking the OS lock twice.
        let mark = Mark::now();
        let reservation = DeviceReservation::from_env(Cuda::BACKEND.name(), 0)?;
        let admission = mark.elapsed();
        let mark = Mark::now();
        let device = Device::<Cuda>::with_options(
            0,
            DeviceOptions {
                completion: CompletionMode::Cooperative,
            },
        )?;
        let opening = mark.elapsed();
        drop(reservation);
        let stream = device.new_stream()?;
        let image = std::fs::read(image)?;
        let mark = Mark::now();
        // SAFETY: this explicitly supplied image is the completion test fixture.
        let module = Rc::new(unsafe { Module::<Cuda>::load(&device, image)? });
        let loading = mark.elapsed();
        println!(
            "COLD admission_wall_us={:.3} admission_thread_us={:.3} device_wall_us={:.3} device_thread_us={:.3} module_wall_us={:.3} module_thread_us={:.3}",
            us(admission.wall),
            us(admission.thread),
            us(opening.wall),
            us(opening.thread),
            us(loading.wall),
            us(loading.thread)
        );
        // SAFETY: one u32 is initialized by the fixture kernel before reading.
        let output = Some(unsafe { stream.alloc::<u32>(1)? });
        let begin = device.timing_event()?;
        let end = device.timing_event()?;
        stream.synchronize()?;
        Ok(Self {
            device,
            stream,
            module,
            output,
            begin,
            end,
        })
    }
    fn issue(&mut self, iterations: u32) -> R<(Ticket, Cost)> {
        self.stream.synchronize()?;
        let mut fence = self.device.new_event(false)?;
        let mut output = self.output.take().expect("previous output returned");
        let mark = Mark::now();
        self.begin.record(&self.stream)?;
        cuda_launch(&self.stream, &self.module, &mut output, iterations, 7)?;
        self.end.record(&self.stream)?;
        fence.record(&self.stream)?;
        let ticket = fence.into_completion()?.retain(output);
        Ok((ticket, mark.elapsed()))
    }
    fn gpu_us(&self) -> R<f64> {
        Ok(self.begin.try_elapsed_ms(&self.end)?.expect("completed timing markers") as f64 * 1000.)
    }
    fn restore(&mut self, output: Output, iterations: u32) -> R<()> {
        assert_eq!(self.stream.clone_dtoh(&output)?, [expected(7, iterations)]);
        self.output = Some(output);
        Ok(())
    }
    fn replace_output(&mut self) -> R<()> {
        // SAFETY: a later fixture launch initializes this single output.
        self.output = Some(unsafe { self.stream.alloc::<u32>(1)? });
        Ok(())
    }
    fn calibrate(&mut self, target_us: f64) -> R<u32> {
        let mut iterations = 1000;
        for _ in 0..4 {
            let (ticket, _) = self.issue(iterations)?;
            let output = ticket.wait()?;
            let elapsed = self.gpu_us()?;
            self.restore(output, iterations)?;
            println!("CALIBRATE target_us={target_us} iterations={iterations} gpu_us={elapsed:.3}");
            if (0.8..=1.2).contains(&(elapsed / target_us)) {
                break;
            }
            iterations = (iterations as f64 * target_us / elapsed.max(0.1)).clamp(1., u32::MAX as f64) as u32;
        }
        Ok(iterations)
    }
}
#[derive(Clone, Copy)]
enum Mode {
    Await,
    Wait,
    Sleep,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Await => "await",
            Self::Wait => "wait",
            Self::Sleep => "sleep1us",
        }
    }
}
#[derive(Default)]
struct Probe {
    peer_turns: u64,
    peer_gap: Duration,
    timer_lateness: Duration,
    io_latency: Duration,
    timer_before: bool,
    io_before: bool,
}
struct Sample {
    iterations: u32,
    gpu_us: f64,
    pending_at_entry: bool,
    counts: Counts,
    submit: Cost,
    cost: Cost,
    probe: Probe,
}
impl Sample {
    fn print(&self, runtime: &str, mode: Mode, kind: &str, trial: usize) {
        println!(
            "COST,{runtime},{},{kind},{trial},{},{:.3},{},{},{},{:.3},{:.3},{:.3},{:.3},{},{:.3},{:.3},{:.3},{},{}",
            mode.name(),
            self.iterations,
            self.gpu_us,
            u8::from(self.pending_at_entry),
            self.counts.polls,
            self.counts.pending,
            us(self.submit.wall),
            us(self.cost.wall),
            us(self.cost.thread),
            us(self.cost.process),
            self.probe.peer_turns,
            us(self.probe.peer_gap),
            us(self.probe.timer_lateness),
            us(self.probe.io_latency),
            u8::from(self.probe.timer_before),
            u8::from(self.probe.io_before)
        );
    }
}
async fn sample(fixture: &mut Fixture, iterations: u32, ready: bool, mode: Mode) -> R<Sample> {
    let (mut ticket, submit) = fixture.issue(iterations)?;
    if ready {
        fixture.stream.synchronize()?;
    }
    let pending_at_entry = !fixture.end.query()?;
    let mut counts = Counts::default();
    let mark = Mark::now();
    let output = match mode {
        Mode::Await => {
            let output = counted(&mut ticket, &mut counts).await?;
            drop(ticket);
            output
        }
        Mode::Sleep => {
            let output = slept(&mut ticket, &mut counts).await?;
            drop(ticket);
            output
        }
        Mode::Wait => ticket.wait()?,
    };
    let cost = mark.elapsed();
    let gpu_us = fixture.gpu_us()?;
    fixture.restore(output, iterations)?;
    if ready {
        assert!(!pending_at_entry);
        if matches!(mode, Mode::Await) {
            assert_eq!((counts.polls, counts.pending), (1, 0));
        }
    }
    Ok(Sample {
        iterations,
        gpu_us,
        pending_at_entry,
        counts,
        submit,
        cost,
        probe: Probe::default(),
    })
}

async fn mixed(fixture: &mut Fixture, iterations: Option<u32>, path: &Path, mode: Mode) -> R<Sample> {
    let file = clumsy_runtime::fs::File::open(path).await?;
    let (result, buffer) = file.read_at(vec![0u8; 4096], 0).await;
    assert_eq!(result?, 4096);
    let issued = iterations.map(|n| fixture.issue(n)).transpose()?;
    let pending_at_entry = issued.is_some() && !fixture.end.query()?;
    if issued.is_some() {
        assert!(pending_at_entry, "mixed GPU work must start pending");
    }
    let done = Rc::new(Cell::new(false));
    let peer_done = done.clone();
    let peer = clumsy_runtime::spawn(async move {
        let mut turns = 0;
        let mut previous = Instant::now();
        let mut gap = Duration::ZERO;
        while !peer_done.get() {
            let now = Instant::now();
            gap = gap.max(now.duration_since(previous));
            previous = now;
            turns += 1;
            clumsy_runtime::yield_now().await;
        }
        (turns, gap)
    });
    let due = Instant::now() + Duration::from_millis(1);
    let probe_done = done.clone();
    let probe = clumsy_runtime::spawn(async move {
        clumsy_runtime::time::sleep_until(due).await;
        let lateness = Instant::now().saturating_duration_since(due);
        let timer_before = !probe_done.get();
        let start = Instant::now();
        let (result, buffer) = file.read_at(buffer, 0).await;
        let io_latency = start.elapsed();
        let io_before = !probe_done.get();
        assert_eq!(result?, 4096);
        assert!(buffer.iter().all(|&byte| byte == 0x5a));
        Ok::<_, std::io::Error>((lateness, io_latency, timer_before, io_before))
    });
    let mut counts = Counts::default();
    let mark = Mark::now();
    let (output, submit) = if let Some((mut ticket, submit)) = issued {
        let output = match mode {
            Mode::Await => {
                let output = counted(&mut ticket, &mut counts).await?;
                drop(ticket);
                output
            }
            Mode::Sleep => {
                let output = slept(&mut ticket, &mut counts).await?;
                drop(ticket);
                output
            }
            Mode::Wait => ticket.wait()?,
        };
        (Some(output), submit)
    } else {
        clumsy_runtime::time::sleep(Duration::from_millis(10)).await;
        (None, Cost::default())
    };
    done.set(true);
    let cost = mark.elapsed();
    let (peer_turns, peer_gap) = peer.await?;
    let (timer_lateness, io_latency, timer_before, io_before) = probe.await??;
    let gpu_us = if let Some(output) = output {
        let elapsed = fixture.gpu_us()?;
        fixture.restore(output, iterations.unwrap())?;
        elapsed
    } else {
        0.
    };
    Ok(Sample {
        iterations: iterations.unwrap_or(0),
        gpu_us,
        pending_at_entry,
        counts,
        submit,
        cost,
        probe: Probe {
            peer_turns,
            peer_gap,
            timer_lateness,
            io_latency,
            timer_before,
            io_before,
        },
    })
}

async fn drop_cost(fixture: &mut Fixture, iterations: u32, pending: bool) -> R<Sample> {
    let weak = Rc::downgrade(fixture.output.as_ref().unwrap().allocation());
    let (mut ticket, submit) = fixture.issue(iterations)?;
    let mut counts = Counts::default();
    let cost = if pending {
        counts.polls = 1;
        assert!(
            Pin::new(&mut ticket)
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        counts.pending = 1;
        let mark = Mark::now();
        drop(ticket);
        mark.elapsed()
    } else {
        let output = counted(&mut ticket, &mut counts).await?;
        assert_eq!(fixture.stream.clone_dtoh(&output)?, [expected(7, iterations)]);
        let mark = Mark::now();
        drop(output);
        drop(ticket);
        mark.elapsed()
    };
    assert!(fixture.end.query()?);
    assert!(weak.upgrade().is_none(), "drop must release the retained allocation");
    let gpu_us = fixture.gpu_us()?;
    fixture.replace_output()?;
    Ok(Sample {
        iterations,
        gpu_us,
        pending_at_entry: pending,
        counts,
        submit,
        cost,
        probe: Probe::default(),
    })
}

#[test]
#[ignore = "explicit CUDA completion fixture; prints raw CPU/wall/fairness measurements"]
fn cuda_runtime_completion_cost() -> R<()> {
    // SAFETY: this prctl operation only reads the calling thread's timer slack.
    println!("SLEEP_REQUEST ns=1000 timer_slack_ns={}", unsafe {
        libc::prctl(libc::PR_GET_TIMERSLACK)
    });
    for trial in 0..101 {
        let mark = Mark::now();
        std::thread::sleep(Duration::from_micros(1));
        let cost = mark.elapsed();
        println!(
            "SLEEP trial={trial} wall_us={:.3} thread_us={:.3}",
            us(cost.wall),
            us(cost.thread)
        );
    }
    let image = std::env::var("CLUMSY_COMPLETION_CUDA_IMAGE")?;
    let mut fixture = Fixture::new(Path::new(&image))?;
    let lengths = [
        fixture.calibrate(100.)?,
        fixture.calibrate(1000.)?,
        fixture.calibrate(10_000.)?,
    ];
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/completion-cost-io.bin");
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(&path, [0x5au8; 4096])?;
    let mut runtime = Runtime::builder().build()?;
    println!(
        "RUNTIME backend={:?} fallback={:?}",
        runtime.backend(),
        runtime.fallback_reason()
    );
    println!(
        "COST_HEADER,runtime,mode,kind,trial,iterations,gpu_us,pending_at_entry,polls,pending_polls,submit_us,wall_us,thread_us,process_us,peer_turns,peer_gap_us,timer_lateness_us,io_us,timer_before,io_before"
    );
    runtime.block_on(async {
        for (kind, iterations, ready) in [
            ("ready", 0, true),
            ("short", lengths[0], false),
            ("medium", lengths[1], false),
            ("long", lengths[2], false),
        ] {
            for trial in 0..105 {
                let mut modes = [Mode::Await, Mode::Wait, Mode::Sleep];
                modes.rotate_left(trial % 3);
                for mode in modes {
                    let row = sample(&mut fixture, iterations, ready, mode).await?;
                    if trial >= 4 {
                        row.print("standalone", mode, kind, trial - 4);
                    }
                }
            }
        }
        for trial in 0..31 {
            mixed(&mut fixture, None, &path, Mode::Await).await?.print(
                "standalone",
                Mode::Await,
                "peer_baseline",
                trial,
            );
            for mode in [Mode::Await, Mode::Wait, Mode::Sleep] {
                mixed(&mut fixture, Some(lengths[2]), &path, mode)
                    .await?
                    .print("standalone", mode, "mixed", trial);
            }
            for pending in [false, true] {
                drop_cost(&mut fixture, lengths[2], pending).await?.print(
                    "standalone",
                    Mode::Await,
                    if pending { "pending_drop" } else { "ready_drop" },
                    trial,
                );
            }
        }
        R::Ok(())
    })?;
    let tokio = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
    for trial in 0..31 {
        for mode in [Mode::Await, Mode::Wait, Mode::Sleep] {
            let stopped = Cell::new(false);
            let work = async {
                let result = runtime.nested(mixed(&mut fixture, Some(lengths[2]), &path, mode)).await;
                stopped.set(true);
                result
            };
            let outer_peer = async {
                let mut turns = 0;
                while !stopped.get() {
                    turns += 1;
                    tokio::task::yield_now().await;
                }
                turns
            };
            let (result, outer_turns) = tokio.block_on(futures_util::future::join(work, outer_peer));
            result?.print("nested", mode, "mixed", trial);
            println!("OUTER_PEER trial={trial} mode={} turns={outer_turns}", mode.name());
        }
        let weak = Rc::downgrade(fixture.output.as_ref().unwrap().allocation());
        let (mut ticket, submit) = fixture.issue(lengths[2])?;
        let mut counts = Counts::default();
        let cost = tokio.block_on(async {
            let counts = &mut counts;
            let mut nested = Box::pin(runtime.nested(async move { counted(&mut ticket, counts).await }));
            poll_fn(|cx| {
                assert!(nested.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            let mark = Mark::now();
            drop(nested);
            mark.elapsed()
        });
        assert!(fixture.end.query()?);
        assert!(weak.upgrade().is_none());
        let row = Sample {
            iterations: lengths[2],
            gpu_us: fixture.gpu_us()?,
            pending_at_entry: true,
            counts,
            submit,
            cost,
            probe: Probe::default(),
        };
        row.print("nested", Mode::Await, "cancel_drop", trial);
        fixture.replace_output()?;
    }
    // The same runtime remains usable after pending cancellation and draining.
    runtime.block_on(sample(&mut fixture, 0, true, Mode::Await))?;
    std::fs::remove_file(path)?;
    Ok(())
}
