//! One process-wide subscription per provider, one external ID per sampled
//! enqueue. Only owned values cross from SDK callbacks back to the application.
//! Never call a provider or fastrace under the inbox lock: a flush can itself
//! wait for a callback, and a reporter can run on a different thread.

use super::{
    gpu::{
        self,
        GpuTraceQueue,
    },
    record,
};
use clumsy_compute::launch::Backend;
use fastrace::{
    Span,
    collector::SpanContext,
};
use std::{
    borrow::Cow,
    collections::{
        BTreeSet,
        VecDeque,
    },
    sync::{
        LazyLock,
        Mutex,
        OnceLock,
    },
    time::{
        Duration,
        Instant,
        SystemTime,
        UNIX_EPOCH,
    },
};

pub(crate) mod counters;
#[cfg(feature = "cuda")]
mod cupti;
#[cfg(feature = "hip")]
mod rocprofiler;

// Neither the number of API calls made by a vendor library nor the delay
// between a submission and its last callback is known at enqueue time.
const LIMIT: usize = 8192;
static CUDA: Collector = Collector::new("cupti");
static HIP: Collector = Collector::new("rocprofiler-sdk");

pub(super) fn collector(backend: Backend) -> &'static Collector {
    match backend {
        Backend::Cuda => &CUDA,
        Backend::Hip => &HIP,
    }
}

#[derive(Clone, Copy, Debug)]
struct Failure(&'static str, u32);
type Result<T> = std::result::Result<T, Failure>;

fn load_error(error: libloading::Error) -> Failure {
    Failure(
        if crate::sys::is_missing_symbol(&error) {
            "incompatible"
        } else {
            "missing"
        },
        0,
    )
}

struct Provider {
    timestamp: unsafe extern "C" fn(*mut u64) -> u32,
    push: fn(u64) -> Result<u64>,
    pop: fn(u64) -> Result<u64>,
    flush: Option<fn() -> Result<()>>,
}

enum Mode {
    Off,
    Activity,
    Counters,
}
static MODE: LazyLock<Mode> = LazyLock::new(|| match std::env::var("CLUMSY_TRACE_GPU").as_deref() {
    Ok("activity") => Mode::Activity,
    Ok("counters") => Mode::Counters,
    _ => Mode::Off,
});

fn counters_requested() -> bool {
    matches!(*MODE, Mode::Counters)
}

pub(crate) fn initialize(backend: Backend) {
    if !matches!(*MODE, Mode::Off) {
        collector(backend).provider.get_or_init(|| match backend {
            #[cfg(feature = "cuda")]
            Backend::Cuda => cupti::start(),
            #[cfg(feature = "hip")]
            Backend::Hip => rocprofiler::start(),
            #[cfg(not(all(feature = "cuda", feature = "hip")))]
            _ => Err(Failure("unsupported", 0)),
        });
    }
}

#[derive(Clone, Copy)]
struct Submission {
    id: u64,
    parent: SpanContext,
    queue: GpuTraceQueue,
    operation: &'static str,
    clock: Option<Clock>,
}

#[derive(Default)]
struct Inbox {
    devices: BTreeSet<usize>,
    recent: VecDeque<Submission>,
    ready: Vec<(Submission, Activity)>,
    dropped: u64,
    unmatched: u64,
    errors: u64,
}

impl Inbox {
    fn remember(&mut self, mut submission: Submission) -> u64 {
        submission.id = self.recent.back().map_or(1, |last| last.id + 1);
        if self.recent.len() == LIMIT {
            self.recent.pop_front();
        }
        self.recent.push_back(submission);
        submission.id
    }

    fn accept(&mut self, external: u64, activity: Activity) {
        if external == 0 {
            return;
        }
        let submission = self
            .recent
            .front()
            .and_then(|first| external.checked_sub(first.id))
            .and_then(|index| self.recent.get(index as usize));
        if let Some(submission) = submission
            && self.ready.len() < LIMIT
            && activity.start != 0
            && activity.end >= activity.start
        {
            self.ready.push((*submission, activity));
        } else {
            self.dropped = self.dropped.saturating_add(1);
        }
    }
}

pub(super) struct Collector {
    name: &'static str,
    provider: OnceLock<Result<Provider>>,
    inbox: LazyLock<Mutex<Inbox>>,
    counters: Mutex<counters::Devices>,
    flushing: Mutex<()>,
}

impl Collector {
    const fn new(name: &'static str) -> Self {
        Self {
            name,
            provider: OnceLock::new(),
            inbox: LazyLock::new(Mutex::default),
            counters: Mutex::new(counters::Devices::new()),
            flushing: Mutex::new(()),
        }
    }

    fn inbox(&self) -> std::sync::MutexGuard<'_, Inbox> {
        self.inbox.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(feature = "cuda")]
    fn lost(&self, count: u64) {
        let mut inbox = self.inbox();
        inbox.dropped = inbox.dropped.saturating_add(count);
    }

    fn error(&self) {
        let mut inbox = self.inbox();
        inbox.errors = inbox.errors.saturating_add(1);
    }

    fn report(&self) {
        let (ready, dropped, unmatched, errors, parent) = {
            let mut inbox = self.inbox();
            let Some(parent) = inbox.recent.back().map(|s| s.parent) else {
                return;
            };
            (
                std::mem::take(&mut inbox.ready),
                std::mem::take(&mut inbox.dropped),
                std::mem::take(&mut inbox.unmatched),
                std::mem::take(&mut inbox.errors),
                parent,
            )
        };
        for (submission, activity) in ready {
            activity.emit(self.name, submission);
        }
        if dropped != 0 || unmatched != 0 || errors != 0 {
            drop(Span::root(record::LOSS, parent).with_properties(|| {
                [
                    (record::PROVIDER, self.name.to_owned()),
                    ("gpu.dropped", dropped.to_string()),
                    ("gpu.unmatched", unmatched.to_string()),
                    ("gpu.errors", errors.to_string()),
                ]
            }));
        }
    }

    pub(super) fn flush(&self) {
        let Some(Ok(provider)) = self.provider.get() else {
            return;
        };
        let _flush = self.flushing.lock().unwrap_or_else(|e| e.into_inner());
        let Some(parent) = self.inbox().recent.back().map(|s| s.parent) else {
            return;
        };
        if let Some(flush) = provider.flush
            && flush().is_err()
        {
            self.error();
        }
        // Drains wait only for the caller's streams. Even with no new
        // submissions, another thread's last probe may predate our execution.
        let clock = self.sample(provider, parent, None);
        self.report();
        drop(_flush);
        if counters_requested() {
            counters::drain(self, clock);
        }
    }

    fn sample(&self, provider: &Provider, parent: SpanContext, device: Option<counters::Target>) -> Option<Clock> {
        let Some(pair) = (0..3)
            .filter_map(|_| Pair::read(provider.timestamp))
            .min_by_key(|p| p.after - p.before)
        else {
            self.error();
            return None;
        };
        let clock = Clock {
            id: gpu::next_id(),
            offset: pair.offset(),
            at: Instant::now(),
        };
        let span = Span::root(record::CLOCK, parent);
        let span = match device {
            Some(target) => span.with_properties(|| target.properties()),
            None => span.with_property(|| (record::PROVIDER, self.name)),
        };
        drop(span.with_properties(|| {
            [
                (record::CLOCK_ID, clock.id.to_string()),
                ("gpu.before_unix_ns", pair.before.to_string()),
                ("gpu.timestamp_ns", pair.timestamp.to_string()),
                ("gpu.after_unix_ns", pair.after.to_string()),
                ("gpu.offset_ns", clock.offset.to_string()),
            ]
        }));
        Some(clock)
    }
}

pub(super) fn report_ready() {
    for collector in [&CUDA, &HIP] {
        if let Some(Ok(_)) = collector.provider.get() {
            collector.report();
        }
    }
}

pub(super) fn flush() {
    CUDA.flush();
    HIP.flush();
}

#[derive(Clone, Copy)]
struct Clock {
    id: u64,
    offset: i128,
    at: Instant,
}

impl Clock {
    fn align(self, start: u64, end: u64, props: &mut Vec<(&'static str, Cow<'static, str>)>) {
        props.push((record::CLOCK_ID, self.id.to_string().into()));
        props.push((
            record::START_UNIX_NS,
            (i128::from(start) + self.offset).to_string().into(),
        ));
        props.push((record::END_UNIX_NS, (i128::from(end) + self.offset).to_string().into()));
    }
}

struct Pair {
    before: u64,
    timestamp: u64,
    after: u64,
}

impl Pair {
    fn read(probe: unsafe extern "C" fn(*mut u64) -> u32) -> Option<Self> {
        let now = || u64::try_from(SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_nanos()).ok();
        let mut timestamp = 0;
        let before = now()?;
        // SAFETY: a version-checked, process-resident timestamp query and a live output.
        let status = unsafe { probe(&mut timestamp) };
        let after = now()?;
        (status == 0 && after >= before).then_some(Self {
            before,
            timestamp,
            after,
        })
    }

    fn offset(&self) -> i128 {
        // CUPTI normally already uses Unix time. Don't shift it by probe jitter.
        if (self.before..=self.after).contains(&self.timestamp) {
            0
        } else {
            i128::from(self.before.midpoint(self.after)) - i128::from(self.timestamp)
        }
    }
}

pub(super) struct Pending {
    collector: &'static Collector,
    provider: &'static Provider,
    id: u64,
}

pub(super) fn prepare(backend: Backend, queue: GpuTraceQueue, operation: &'static str) -> Option<Pending> {
    let collector = collector(backend);
    let result = collector.provider.get()?;
    let parent = SpanContext::current_local_parent()?;
    let (first, previous, ready) = {
        let mut inbox = collector.inbox();
        (
            inbox.devices.insert(queue.device),
            inbox.recent.back().and_then(|s| s.clock),
            !inbox.ready.is_empty(),
        )
    };
    if first {
        drop(Span::root(record::COVERAGE, parent).with_properties(|| {
            let mut props = vec![
                (record::PROVIDER, collector.name.to_owned()),
                (record::BACKEND, queue.backend.to_owned()),
                (record::DEVICE, queue.device.to_string()),
            ];
            match result {
                Ok(_) => props.push(("gpu.activity", "enabled".to_owned())),
                Err(Failure(reason, code)) => {
                    props.push(("gpu.activity", reason.to_string()));
                    if counters_requested() {
                        props.push((record::COUNTERS, reason.to_string()));
                    }
                    if *code != 0 {
                        props.push(("gpu.provider_error", code.to_string()));
                    }
                }
            }
            props
        }));
    }
    let provider = result.as_ref().ok()?;
    if ready {
        collector.report();
    }
    let clock = previous
        .filter(|clock| clock.at.elapsed() < Duration::from_secs(1))
        .or_else(|| collector.sample(provider, parent, None));
    if counters_requested() {
        counters::prepare(collector, queue.device, parent, clock);
    }
    let id = collector.inbox().remember(Submission {
        id: 0,
        parent,
        queue,
        operation,
        clock,
    });
    Some(Pending {
        collector,
        provider,
        id,
    })
}

impl Pending {
    pub(super) fn push(self) -> Option<Correlation> {
        let thread = (self.provider.push)(self.id).map_err(|_| self.collector.error()).ok()?;
        Some(Correlation {
            id: self.id,
            thread,
            collector: self.collector,
            provider: self.provider,
        })
    }
}

pub(super) struct Correlation {
    pub(super) id: u64,
    thread: u64,
    collector: &'static Collector,
    provider: &'static Provider,
}

impl Drop for Correlation {
    fn drop(&mut self) {
        if !matches!((self.provider.pop)(self.thread), Ok(id) if id == self.id) {
            self.collector.error();
        }
    }
}

struct Activity {
    correlation: u64,
    start: u64,
    end: u64,
    location: Location,
    work: Work,
}

enum Location {
    #[cfg(feature = "cuda")]
    Cuda { device: u32, context: u32, stream: u32 },
    #[cfg(feature = "hip")]
    Dispatch {
        agent: u64,
        queue: u64,
        kernel: u64,
        dispatch: u64,
    },
    #[cfg(feature = "hip")]
    Copy { source: u64, destination: u64 },
}

enum Work {
    Kernel { threads: [u64; 3], block: [u32; 3] },
    Copy { direction: &'static str, bytes: u64 },
}

impl Activity {
    fn emit(self, provider: &'static str, submission: Submission) {
        let queue = submission.queue;
        drop(Span::root(record::ACTIVITY, submission.parent).with_properties(|| {
            let mut props: Vec<(&'static str, Cow<'static, str>)> = vec![
                (record::PROVIDER, provider.into()),
                (record::BACKEND, queue.backend.into()),
                (record::DEVICE, queue.device.to_string().into()),
                (record::OWNER, queue.owner.to_string().into()),
                (record::STREAM, queue.stream.to_string().into()),
                (record::OPERATION, submission.operation.into()),
                (record::SUBMISSION, submission.id.to_string().into()),
                (record::CORRELATION, self.correlation.to_string().into()),
                (record::START_NS, self.start.to_string().into()),
                (record::END_NS, self.end.to_string().into()),
            ];
            if let Some(clock) = submission.clock {
                clock.align(self.start, self.end, &mut props);
            }
            match self.location {
                #[cfg(feature = "cuda")]
                Location::Cuda {
                    device,
                    context,
                    stream,
                } => {
                    props.push(("cupti.device", device.to_string().into()));
                    props.push(("cupti.context", context.to_string().into()));
                    props.push(("cupti.stream", stream.to_string().into()));
                }
                #[cfg(feature = "hip")]
                Location::Dispatch {
                    agent,
                    queue,
                    kernel,
                    dispatch,
                } => {
                    props.push(("rocprofiler.agent", agent.to_string().into()));
                    props.push(("rocprofiler.queue", queue.to_string().into()));
                    props.push(("rocprofiler.kernel", kernel.to_string().into()));
                    props.push(("rocprofiler.dispatch", dispatch.to_string().into()));
                }
                #[cfg(feature = "hip")]
                Location::Copy { source, destination } => {
                    props.push(("rocprofiler.src_agent", source.to_string().into()));
                    props.push(("rocprofiler.dst_agent", destination.to_string().into()));
                }
            }
            match self.work {
                Work::Kernel {
                    threads: [x, y, z],
                    block: [a, b, c],
                } => {
                    props.push((record::KIND, "kernel".into()));
                    props.push(("gpu.grid_threads", format!("{x},{y},{z}").into()));
                    props.push(("gpu.block_threads", format!("{a},{b},{c}").into()));
                }
                Work::Copy { direction, bytes } => {
                    props.push((record::KIND, "transfer".into()));
                    props.push((record::DIRECTION, direction.into()));
                    props.push((record::BYTES, bytes.to_string().into()));
                }
            }
            props
        }));
    }
}

#[cfg(test)]
#[test]
fn calibration_respects_a_shared_epoch_and_signed_offsets() {
    let offset = |timestamp| {
        Pair {
            before: 100,
            timestamp,
            after: 110,
        }
        .offset()
    };
    assert_eq!(offset(101), 0);
    assert_eq!(offset(3), 102);
    assert_eq!(offset(120), -15);
}
