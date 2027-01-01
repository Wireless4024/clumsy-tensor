//! One live device session across local owners. The Linux abstract address
//! also excludes other collectors in the same network namespace, even with
//! remapped ordinals. Never wait for another process to finish profiling.
#[cfg(feature = "cuda")]
use super::cupti::pm;
#[cfg(feature = "hip")]
use super::rocprofiler::grbm;
use super::{
    Backend,
    Clock,
    Collector,
    Failure,
    Result,
    Span,
    SpanContext,
    collector,
    counters_requested,
    record,
};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    ffi::CStr,
    io::ErrorKind,
    os::{
        linux::net::SocketAddrExt,
        unix::net::{
            SocketAddr,
            UnixDatagram,
        },
    },
    sync::mpsc::{
        self,
        Receiver,
        RecvTimeoutError,
        SyncSender,
        TrySendError,
    },
    thread,
    time::{
        Duration,
        Instant,
    },
};

pub(super) type Devices = BTreeMap<usize, Device>;

const PERIOD: Duration = Duration::from_millis(10);
// Match the gang reporter's flush budget. A slow SDK can miss a boundary,
// but must not keep a member waiting indefinitely for its recording.
const WAIT: Duration = Duration::from_secs(1);

pub(super) struct Device {
    target: Target,
    owners: usize,
    // A disconnected worker remembers a failed start until last close.
    worker: Option<Worker>,
}

#[derive(Clone, Copy)]
pub(super) struct Target {
    backend: Backend,
    ordinal: usize,
    card: Option<[u8; 16]>,
}

struct Worker {
    context: SpanContext,
    requests: SyncSender<Drain>,
    stopped: Receiver<()>,
}

struct Drain {
    clock: Option<Clock>,
    // Dropping this single sender acknowledges the read, including on error.
    _done: SyncSender<()>,
}

pub(super) trait Sampler {
    const METRICS: [&'static CStr; 2];
    fn start(&mut self, ordinal: usize) -> Result<()>;
    fn read(&mut self, out: &mut Vec<Interval>) -> Result<()>;
    // PM stops before the final decode; GRBM must still be running to read.
    fn freeze(&mut self) -> Result<()> {
        Ok(())
    }
    fn retire(&mut self) -> Result<()>;
}

struct Session<S: Sampler> {
    target: Target,
    context: SpanContext,
    clock: Option<Clock>,
    live: Option<(S, UnixDatagram)>,
    final_read: bool,
}

pub(super) struct Interval {
    pub start: u64,
    pub end: u64,
    pub cycles: [f64; 2],
}

impl Interval {
    fn percentage(&self) -> Option<f64> {
        let [active, elapsed] = self.cycles;
        if self.start == 0 || self.end <= self.start || !elapsed.is_finite() || elapsed <= 0. {
            return None;
        }
        if !(0.0..=elapsed).contains(&active) {
            return None;
        }
        Some(active / elapsed * 100.)
    }
}

pub(crate) fn open<B: crate::GpuBackend>(native: &B::Native, ordinal: usize) {
    let collector = collector(B::BACKEND);
    if !counters_requested() || !matches!(collector.provider.get(), Some(Ok(_))) {
        return;
    }
    // SAFETY: just opened successfully and still current on this thread.
    let card = unsafe { B::card(native) }.ok();
    let mut devices = collector.counters.lock().unwrap_or_else(|e| e.into_inner());
    devices
        .entry(ordinal)
        .or_insert(Device {
            target: Target {
                backend: B::BACKEND,
                ordinal,
                card,
            },
            owners: 0,
            worker: None,
        })
        .owners += 1;
}

pub(crate) fn close(backend: Backend, ordinal: usize) {
    if !counters_requested() {
        return;
    }
    let mut devices = collector(backend).counters.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = devices.get_mut(&ordinal) else {
        return;
    };
    device.owners -= 1;
    if device.owners != 0 {
        return;
    }
    let device = devices.remove(&ordinal).unwrap();
    drop(devices);
    if let Some(worker) = device.worker {
        // Disconnect even when the last drain is still queued. The worker,
        // not the execution owner, retains the card lease through retirement.
        drop(worker.requests);
        device
            .target
            .wait(worker.context, worker.stopped, Instant::now() + WAIT);
    }
}

pub(super) fn prepare(collector: &Collector, ordinal: usize, parent: SpanContext, clock: Option<Clock>) {
    launch(collector, ordinal, parent, move |target, incoming| {
        target.collect(parent, clock, incoming)
    });
}

fn launch(
    collector: &Collector,
    ordinal: usize,
    parent: SpanContext,
    collect: impl FnOnce(Target, &Receiver<Drain>) -> Result<()> + Send + 'static,
) {
    let mut devices = collector.counters.lock().unwrap_or_else(|e| e.into_inner());
    let Some(device) = devices.get_mut(&ordinal) else {
        return;
    };
    if device.worker.is_some() {
        return;
    }
    let target = device.target;
    let (requests, incoming) = mpsc::sync_channel(1);
    let (done, stopped) = mpsc::sync_channel(0);
    device.worker = Some(Worker {
        context: parent,
        requests,
        stopped,
    });
    drop(devices);

    let spawn = thread::Builder::new().name("clumsy-counters".into()).spawn(move || {
        if let Err(failure) = collect(target, &incoming) {
            target.coverage(parent, Some(failure));
        }
        // Keep pending drain requests until coverage is published, even
        // when acquiring the lease or loading counter symbols failed.
        drop(incoming);
        drop(done);
    });
    if spawn.is_err() {
        target.coverage(parent, Some(Failure("error", 0)));
    }
}

pub(super) fn drain(collector: &Collector, clock: Option<Clock>) {
    let deadline = Instant::now() + WAIT;
    let devices = collector.counters.lock().unwrap_or_else(|e| e.into_inner());
    let mut pending = Vec::new();
    for device in devices.values() {
        let Some(worker) = &device.worker else { continue };
        let (done, ready) = mpsc::sync_channel(0);
        let reply = match worker.requests.try_send(Drain { clock, _done: done }) {
            Ok(()) => Some(ready),
            Err(TrySendError::Full(_)) => None,
            Err(TrySendError::Disconnected(_)) => continue,
        };
        pending.push((device.target, worker.context, reply));
    }
    drop(devices);
    for (target, context, reply) in pending {
        match reply {
            Some(ready) => target.wait(context, ready, deadline),
            None => target.coverage(context, Some(Failure("incomplete", 0))),
        }
    }
}

fn lease(backend: Backend, card: &[u8; 16]) -> Result<UnixDatagram> {
    let name = [b"clumsy-counters:".as_slice(), backend.name().as_bytes(), card].concat();
    SocketAddr::from_abstract_name(name)
        .and_then(|address| UnixDatagram::bind_addr(&address))
        .map_err(|e| {
            Failure(
                match e.kind() {
                    ErrorKind::AddrInUse => "busy",
                    ErrorKind::PermissionDenied => "denied",
                    _ => "error",
                },
                0,
            )
        })
}

type Properties = Vec<(&'static str, Cow<'static, str>)>;

impl Target {
    fn wait(self, context: SpanContext, ready: Receiver<()>, deadline: Instant) {
        if let Err(RecvTimeoutError::Timeout) = ready.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            self.coverage(context, Some(Failure("incomplete", 0)));
        }
    }

    fn collect(self, parent: SpanContext, clock: Option<Clock>, incoming: &Receiver<Drain>) -> Result<()> {
        let card = self.card.as_ref().ok_or(Failure("unsupported", 0))?;
        let lease = lease(self.backend, card)?;
        match self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda => self.run(pm::Sampler::new()?, lease, parent, clock, incoming),
            #[cfg(feature = "hip")]
            Backend::Hip => self.run(grbm::Sampler::new(card)?, lease, parent, clock, incoming),
            #[cfg(not(all(feature = "cuda", feature = "hip")))]
            _ => return Err(Failure("unsupported", 0)),
        }
        Ok(())
    }

    fn run(
        self,
        sampler: impl Sampler,
        lease: UnixDatagram,
        parent: SpanContext,
        clock: Option<Clock>,
        incoming: &Receiver<Drain>,
    ) {
        let mut session = Session {
            target: self,
            context: SpanContext::random(),
            clock,
            live: Some((sampler, lease)),
            final_read: false,
        };
        let sampler = &mut session.live.as_mut().unwrap().0;
        let started = sampler.start(self.ordinal);
        self.coverage(parent, started.err());
        if started.is_err() {
            return;
        }
        loop {
            let request = match incoming.recv_timeout(PERIOD) {
                Ok(request) => Some(request),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => {
                    session.final_read = true;
                    return;
                }
            };
            if let Some(request) = &request {
                session.clock = request.clock.or(session.clock);
            } else if session.clock.is_none_or(|c| c.at.elapsed() >= Duration::from_secs(1)) {
                session.clock = self.calibrate(collector(self.backend), session.context);
            }
            if !self.read(sampler, session.context, session.clock) {
                return;
            }
            drop(request);
        }
    }

    fn calibrate(self, collector: &Collector, context: SpanContext) -> Option<Clock> {
        let provider = collector.provider.get()?.as_ref().ok()?;
        collector.sample(provider, context, Some(self))
    }

    pub(super) fn properties(&self) -> Properties {
        vec![
            (record::PROVIDER, collector(self.backend).name.into()),
            (record::BACKEND, self.backend.name().into()),
            (record::DEVICE, self.ordinal.to_string().into()),
            ("gpu.scope", "device".into()),
        ]
    }

    fn coverage(&self, parent: SpanContext, error: Option<Failure>) {
        drop(Span::root(record::COVERAGE, parent).with_properties(|| {
            let mut props = self.properties();
            if let Some(card) = self.card {
                props.push(("gpu.card", format!("{:032x}", u128::from_be_bytes(card)).into()));
            }
            let Failure(status, code) = error.unwrap_or(Failure("enabled", 0));
            props.push((record::COUNTERS, status.into()));
            if code != 0 {
                props.push(("gpu.provider_error", code.to_string().into()));
            }
            props
        }));
    }

    fn read<S: Sampler>(&self, sampler: &mut S, context: SpanContext, clock: Option<Clock>) -> bool {
        let mut intervals = Vec::new();
        let result = sampler.read(&mut intervals);
        let names = S::METRICS.map(|name| name.to_str().unwrap());
        // Device-wide context gets its own trace, never a submission ID or a
        // parent chosen from the kernels that happened to overlap this read.
        let mut gaps = 0usize;
        for sample in intervals {
            let Some(pct) = sample.percentage() else {
                gaps += 1;
                continue;
            };
            drop(Span::root(record::COUNTER, context).with_properties(|| {
                let mut props = self.properties();
                props.extend([
                    (record::START_NS, sample.start.to_string().into()),
                    (record::END_NS, sample.end.to_string().into()),
                    (names[0], sample.cycles[0].to_string().into()),
                    (names[1], sample.cycles[1].to_string().into()),
                    (record::ACTIVE_PCT, pct.to_string().into()),
                ]);
                if let Some(clock) = clock {
                    clock.align(sample.start, sample.end, &mut props);
                }
                props
            }));
        }
        if gaps != 0 {
            drop(Span::root(record::LOSS, context).with_properties(|| {
                let mut props = self.properties();
                props.push(("gpu.counter_gaps", gaps.to_string().into()));
                props
            }));
        }
        if let Err(failure) = result {
            self.coverage(context, Some(failure));
        }
        result.is_ok()
    }
}

impl<S: Sampler> Drop for Session<S> {
    fn drop(&mut self) {
        // Also runs on partial startup or an aborted read. Only a clean
        // disconnect requests a last sample; never repeat a failed read.
        let (mut sampler, lease) = self.live.take().unwrap();
        let retired = sampler.freeze().and_then(|()| {
            if self.final_read {
                self.target.read(&mut sampler, self.context, self.clock);
            }
            sampler.retire()
        });
        if let Err(Failure(_, code)) = retired {
            // The SDK may still be using the images/configuration. Keep both
            // its storage and exclusion until process exit.
            std::mem::forget((sampler, lease));
            self.target
                .coverage(self.context, Some(Failure("cleanup_failed", code)));
        }
    }
}

#[test]
fn stalled_read_leaves_submissions_free_and_failed_retirement_keeps_the_lease() {
    use fastrace::collector::{
        Config,
        TestReporter,
    };

    struct Stalled {
        entered: SyncSender<()>,
        release: Receiver<()>,
    }
    impl Sampler for Stalled {
        const METRICS: [&'static CStr; 2] = record::CUDA_CYCLES;
        fn start(&mut self, _: usize) -> Result<()> {
            Ok(())
        }
        fn read(&mut self, _: &mut Vec<Interval>) -> Result<()> {
            self.entered.send(()).unwrap();
            self.release.recv_timeout(5 * WAIT).unwrap();
            Err(Failure("error", 1))
        }
        fn retire(&mut self) -> Result<()> {
            Err(Failure("error", 2))
        }
    }

    let _reporter = crate::profiling::TEST_REPORTER.lock().unwrap();
    let (reporter, records) = TestReporter::new();
    fastrace::set_reporter(reporter, Config::default());
    let parent = SpanContext::random();
    let card = parent.trace_id.0.to_be_bytes();
    let collector = Collector::new("cupti");
    collector.counters.lock().unwrap().insert(
        0,
        Device {
            target: Target {
                backend: Backend::Cuda,
                ordinal: 0,
                card: Some(card),
            },
            owners: 1,
            worker: None,
        },
    );
    let (entered, reading) = mpsc::sync_channel(1);
    let (resume, release) = mpsc::sync_channel(1);
    launch(&collector, 0, parent, move |target, incoming| {
        target.run(
            Stalled { entered, release },
            lease(target.backend, &card)?,
            parent,
            None,
            incoming,
        );
        Ok(())
    });
    reading.recv_timeout(WAIT).unwrap();
    // Neither a later submission nor an explicit drain needs the read to
    // finish: this thread is the only one that can let it finish.
    prepare(&collector, 0, parent, None);
    drain(&collector, None);
    resume.send(()).unwrap();
    let worker = collector.counters.lock().unwrap().remove(&0).unwrap().worker.unwrap();
    drop(worker.requests);
    assert_eq!(worker.stopped.recv_timeout(WAIT), Err(RecvTimeoutError::Disconnected));
    assert_eq!(lease(Backend::Cuda, &card).unwrap_err().0, "busy");
    if SpanContext::from_span(&Span::root("enabled", parent)).is_some() {
        fastrace::flush();
        let records = records.lock();
        let coverage = |value: &str| {
            records.iter().find(|s| {
                s.name == record::COVERAGE && s.properties.iter().any(|(k, v)| k == record::COUNTERS && v == value)
            })
        };
        assert!(coverage("incomplete").is_some());
        assert!(
            coverage("cleanup_failed")
                .unwrap()
                .properties
                .iter()
                .any(|(k, v)| k == "gpu.provider_error" && v == "2")
        );
    }
}

#[test]
fn worker_clock_belongs_to_the_device_series() {
    use fastrace::collector::{
        Config,
        TestReporter,
    };

    unsafe extern "C" fn timestamp(out: *mut u64) -> u32 {
        // SAFETY: Pair::read provides a live timestamp output.
        unsafe { out.write(100) };
        0
    }
    let _reporter = crate::profiling::TEST_REPORTER.lock().unwrap();
    let (reporter, records) = TestReporter::new();
    fastrace::set_reporter(reporter, Config::default());
    let context = SpanContext::random();
    if SpanContext::from_span(&Span::root("enabled", context)).is_none() {
        return;
    }
    let collector = Collector::new("cupti");
    collector.provider.get_or_init(|| {
        Ok(super::Provider {
            timestamp,
            push: Ok,
            pop: Ok,
            flush: None,
        })
    });
    let target = Target {
        backend: Backend::Cuda,
        ordinal: 3,
        card: None,
    };
    let clock = target.calibrate(&collector, context).unwrap();
    fastrace::flush();
    let records = records.lock();
    let probe = records.iter().find(|s| s.name == record::CLOCK).unwrap();
    assert_eq!(probe.trace_id, context.trace_id);
    assert_eq!(probe.parent_id.0, 0);
    for (key, value) in [
        ("gpu.scope", "device"),
        (record::DEVICE, "3"),
        (record::CLOCK_ID, &clock.id.to_string()),
    ] {
        assert!(probe.properties.iter().any(|(k, v)| k == key && v == value));
    }
}

#[test]
fn active_fraction_distinguishes_measured_idle_from_invalid_intervals() {
    let pct = |cycles| {
        Interval {
            start: 1,
            end: 2,
            cycles,
        }
        .percentage()
    };
    assert_eq!(pct([0., 8.]), Some(0.));
    assert_eq!(pct([3., 8.]), Some(37.5));
    assert!(
        Interval {
            start: 42,
            end: 42,
            cycles: [5., 10.]
        }
        .percentage()
        .is_none()
    );
    for gap in [[-1., 8.], [0., 0.], [1., -1.], [9., 8.], [f64::NAN, 1.]] {
        assert_eq!(pct(gap), None);
    }
}

#[test]
fn permission_and_availability_are_not_measurements() {
    #[cfg(feature = "cuda")]
    for (code, reason) in [(35, "denied"), (26, "busy"), (27, "unsupported"), (14, "incompatible")] {
        assert_eq!(super::cupti::check(code).unwrap_err().0, reason);
    }
    #[cfg(feature = "hip")]
    for (code, reason) in [(40, "denied"), (12, "busy"), (39, "unsupported"), (18, "incompatible")] {
        assert_eq!(super::rocprofiler::check(code).unwrap_err().0, reason);
    }
}
