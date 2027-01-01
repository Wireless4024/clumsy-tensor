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
    io::ErrorKind,
    os::{
        linux::net::SocketAddrExt,
        unix::net::{
            SocketAddr,
            UnixDatagram,
        },
    },
    time::{
        Duration,
        Instant,
    },
};

pub(super) type Devices = BTreeMap<usize, Device>;

pub(super) struct Device {
    backend: Backend,
    ordinal: usize,
    owners: usize,
    card: Option<[u8; 16]>,
    // Start lazily at the first traced submission, retain a failure rather
    // than competing for the same resource on every subsequent submission.
    session: Option<Result<Session>>,
}

#[derive(Clone, Copy)]
enum Read {
    Periodic,
    Drain,
    Close,
}

struct Session {
    sampler: Sampler,
    _lease: UnixDatagram,
    context: SpanContext,
    clock: Option<Clock>,
    last: Instant,
}

enum Sampler {
    #[cfg(feature = "cuda")]
    Cuda(pm::Sampler),
    #[cfg(feature = "hip")]
    Hip(grbm::Sampler),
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
    let mut devices = collector.counters.lock().unwrap_or_else(|e| e.into_inner());
    devices
        .entry(ordinal)
        .or_insert_with(|| Device {
            backend: B::BACKEND,
            ordinal,
            owners: 0,
            // SAFETY: just opened successfully and still current on this thread.
            card: unsafe { B::card(native) }.ok(),
            session: None,
        })
        .owners += 1;
}

pub(crate) fn close(backend: Backend, ordinal: usize) {
    if !counters_requested() {
        return;
    }
    let mut devices = collector(backend).counters.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = devices.get_mut(&ordinal) {
        device.owners -= 1;
        if device.owners == 0 {
            device.read(Read::Close, None);
            devices.remove(&ordinal);
        }
    }
}

pub(super) fn prepare(collector: &Collector, ordinal: usize, parent: SpanContext, clock: Option<Clock>) {
    let mut devices = collector.counters.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(device) = devices.get_mut(&ordinal) {
        if device.session.is_none() {
            let result = device.start(clock);
            device.coverage(parent, result.as_ref().err().copied());
            device.session = Some(result);
        } else {
            device.read(Read::Periodic, clock);
        }
    }
}

pub(super) fn poll(collector: &Collector, drain: bool, clock: Option<Clock>) {
    if !counters_requested() {
        return;
    }
    let mut devices = if drain {
        collector.counters.lock().unwrap_or_else(|e| e.into_inner())
    } else if let Ok(devices) = collector.counters.try_lock() {
        devices
    } else {
        return;
    };
    for device in devices.values_mut() {
        device.read(if drain { Read::Drain } else { Read::Periodic }, clock);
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

impl Device {
    fn start(&self, clock: Option<Clock>) -> Result<Session> {
        let card = self.card.as_ref().ok_or(Failure("unsupported", 0))?;
        let lease = lease(self.backend, card)?;
        let sampler = match self.backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda => Sampler::Cuda(pm::Sampler::start(self.ordinal)?),
            #[cfg(feature = "hip")]
            Backend::Hip => Sampler::Hip(grbm::Sampler::start(card)?),
            #[cfg(not(all(feature = "cuda", feature = "hip")))]
            _ => return Err(Failure("unsupported", 0)),
        };
        Ok(Session {
            sampler,
            _lease: lease,
            context: SpanContext::random(),
            clock,
            last: Instant::now(),
        })
    }

    fn properties(&self) -> Properties {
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

    fn read(&mut self, read: Read, clock: Option<Clock>) {
        let Some(Ok(session)) = &mut self.session else { return };
        session.clock = clock.or(session.clock);
        if matches!(read, Read::Periodic) && session.last.elapsed() < Duration::from_millis(10) {
            return;
        }
        let mut intervals = Vec::new();
        let (metrics, result) = match &mut session.sampler {
            #[cfg(feature = "cuda")]
            Sampler::Cuda(pm) => {
                let stop = if matches!(read, Read::Close) { pm.stop() } else { Ok(()) };
                (record::CUDA_CYCLES, stop.and_then(|()| pm.read(&mut intervals)))
            }
            #[cfg(feature = "hip")]
            Sampler::Hip(grbm) => (record::HIP_CYCLES, grbm.read(&mut intervals)),
        };
        session.last = Instant::now();
        let clock = session.clock;
        let names = metrics.map(|name| name.to_str().unwrap());
        // Device-wide context gets its own trace, never a submission ID or a
        // parent chosen from the kernels that happened to overlap this read.
        let context = session.context;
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
            self.session = Some(Err(failure));
            self.coverage(context, Some(failure));
        }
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
