//! CUPTI supplies two independent streams of records. A driver/runtime API
//! correlation can label many GPU records (notably a graph replay), and the
//! external ID may arrive in a different buffer, in either order.
use super::{
    Activity,
    CUDA,
    Failure,
    Inbox,
    LIMIT,
    Location,
    Provider,
    Result,
    Work,
    load_error,
};
use crate::sys::profiler::cupti as sys;
use std::{
    alloc::{
        Layout,
        alloc,
        dealloc,
    },
    collections::{
        HashMap,
        VecDeque,
    },
    ffi::c_void,
    ptr,
    sync::{
        LazyLock,
        Mutex,
        OnceLock,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
};

static API: OnceLock<sys::Api> = OnceLock::new();
static LINKS: LazyLock<Mutex<Links>> = LazyLock::new(Mutex::default);
static BUFFERS: AtomicUsize = AtomicUsize::new(0);
const BUFFER: Layout = Layout::new::<[u64; 65_536]>();

pub(super) mod pm;

pub(super) fn check(code: u32) -> Result<()> {
    let reason = match code {
        0 => return Ok(()),
        14 => "incompatible",
        23 | 35 | 40 => "denied",
        26 | 39 => "busy",
        11 | 16 | 17 | 27 | 33 | 41..=46 => "unsupported",
        _ => "error",
    };
    Err(Failure(reason, code))
}

pub(super) fn start() -> Result<Provider> {
    // SAFETY: check the version before using the activity ABI. Keep the table
    // alive through process exit, including if setup fails after registration.
    unsafe {
        let api = sys::Api::new("libcupti.so.13").map_err(load_error)?;
        let mut version = 0;
        check(api.cuptiGetVersion(&mut version))?;
        if version != sys::VERSION {
            return Err(Failure("incompatible", version));
        }
        let api = API.get_or_init(|| api);
        // Claim the subscriber slot before changing any global activity state.
        let mut subscriber = ptr::null_mut();
        check(api.cuptiSubscribe(&mut subscriber, unused, ptr::null_mut()))?;
        if let Err(error) = check(api.cuptiActivityRegisterCallbacks(request, complete)) {
            api.cuptiUnsubscribe(subscriber);
            return Err(error);
        }
        // Native API activity produces the external-correlation records. The
        // serializing KERNEL kind must never be used in a live workload.
        let kinds = [
            sys::EXTERNAL,
            sys::DRIVER,
            sys::RUNTIME,
            sys::MEMCPY,
            sys::CONCURRENT_KERNEL,
        ];
        let mut enabled = 0;
        let setup = (|| {
            for &kind in &kinds {
                check(api.cuptiActivityEnable(kind))?;
                enabled += 1;
            }
            // cuEventQuery, cuCtxSetCurrent and cuStreamIsCapturing submit no
            // work. A readiness loop can otherwise fill every buffer with
            // these calls before the first kernel finishes.
            for cbid in [120, 303, 499] {
                check(api.cuptiActivityEnableDriverApi(cbid, 0))?;
            }
            Ok(())
        })();
        if let Err(error) = setup {
            for &kind in kinds[..enabled].iter().rev() {
                api.cuptiActivityDisable(kind);
            }
            api.cuptiUnsubscribe(subscriber);
            return Err(error);
        }
        Ok(Provider {
            timestamp: api.cuptiGetTimestamp,
            push,
            pop,
            flush: Some(flush),
        })
    }
}

unsafe extern "C" fn unused(_: *mut c_void, _: u32, _: u32, _: *const c_void) {}

fn push(id: u64) -> Result<u64> {
    // SAFETY: enabled domain; the local guard pops it on this same thread.
    check(unsafe {
        API.get()
            .unwrap()
            .cuptiActivityPushExternalCorrelationId(sys::CUSTOM0, id)
    })?;
    Ok(0)
}

fn pop(_: u64) -> Result<u64> {
    let mut id = 0;
    // SAFETY: only called after a successful push; output lives through the call.
    check(unsafe {
        API.get()
            .unwrap()
            .cuptiActivityPopExternalCorrelationId(sys::CUSTOM0, &mut id)
    })?;
    Ok(id)
}

fn flush() -> Result<()> {
    // SAFETY: zero requests only complete records; do not force unfinished work.
    check(unsafe { API.get().unwrap().cuptiActivityFlushAll(0) })?;
    let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
    links.resolve(&mut CUDA.inbox(), true);
    Ok(())
}

unsafe extern "C" fn request(buffer: *mut *mut u8, size: *mut usize, max: *mut usize) {
    // SAFETY: CUPTI supplies writable outputs. Return either no storage or a
    // distinct aligned allocation, reclaimed once by the completion callback.
    unsafe {
        *max = 0;
        *size = 0;
        *buffer = ptr::null_mut();
        if BUFFERS.fetch_add(1, Ordering::Relaxed) < 8 {
            *buffer = alloc(BUFFER);
            if !(*buffer).is_null() {
                *size = BUFFER.size();
                return;
            }
        }
        BUFFERS.fetch_sub(1, Ordering::Relaxed);
        CUDA.error();
    }
}

unsafe extern "C" fn complete(context: *mut c_void, stream: u32, buffer: *mut u8, _: usize, valid: usize) {
    // SAFETY: CUPTI returns the allocation from request and its initialized
    // extent. The iterator starts at null and returns aligned, kind-tagged
    // records valid until we return the buffer. Never keep SDK pointers.
    unsafe {
        if buffer.is_null() {
            return;
        }
        if let Some(api) = API.get() {
            let mut record = ptr::null_mut();
            if valid != 0 {
                loop {
                    match api.cuptiActivityGetNextRecord(buffer, valid, &mut record) {
                        sys::END_OF_BUFFER => break,
                        0 if !record.is_null() => {
                            if matches!(*record, sys::EXTERNAL | sys::MEMCPY | sys::CONCURRENT_KERNEL) {
                                LINKS.lock().unwrap_or_else(|e| e.into_inner()).read(record);
                            }
                        }
                        _ => {
                            CUDA.error();
                            break;
                        }
                    }
                }
                let mut links = LINKS.lock().unwrap_or_else(|e| e.into_inner());
                links.resolve(&mut CUDA.inbox(), false);
            }
            let mut dropped = 0;
            if api.cuptiActivityGetNumDroppedRecords(context, stream, &mut dropped) == 0 {
                CUDA.lost(dropped as u64);
            } else {
                CUDA.error();
            }
        }
        dealloc(buffer, BUFFER);
        BUFFERS.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Links {
    external: HashMap<u32, u64>,
    order: VecDeque<u32>,
    history_truncated: bool,
    pending: VecDeque<Unlinked>,
}

struct Unlinked {
    activity: Activity,
    reported: bool,
}

impl Unlinked {
    fn count_once(&mut self, inbox: &mut Inbox) {
        if !self.reported {
            inbox.unmatched = inbox.unmatched.saturating_add(1);
            self.reported = true;
        }
    }
}

impl Links {
    unsafe fn read(&mut self, record: *const u32) {
        match unsafe { *record } {
            sys::EXTERNAL => {
                let r = unsafe { &*record.cast::<sys::External>() };
                if r.domain == sys::CUSTOM0 && self.external.insert(r.correlation, r.external).is_none() {
                    self.order.push_back(r.correlation);
                    if self.order.len() > LIMIT
                        && let Some(old) = self.order.pop_front()
                    {
                        self.external.remove(&old);
                        self.history_truncated = true;
                    }
                }
            }
            sys::MEMCPY => {
                let r = unsafe { &*record.cast::<sys::Memcpy6>() };
                self.queue(Activity {
                    correlation: r.correlation.into(),
                    start: r.start,
                    end: r.end,
                    location: Location::Cuda {
                        device: r.device,
                        context: r.context,
                        stream: r.stream,
                    },
                    work: Work::Copy {
                        bytes: r.bytes,
                        direction: match r.direction {
                            1 => "h2d",
                            2 => "d2h",
                            8 => "d2d",
                            _ => "other",
                        },
                    },
                });
            }
            sys::CONCURRENT_KERNEL => {
                let r = unsafe { &*record.cast::<sys::Kernel11>() };
                self.queue(Activity {
                    correlation: r.correlation.into(),
                    start: r.start,
                    end: r.end,
                    location: Location::Cuda {
                        device: r.device,
                        context: r.context,
                        stream: r.stream,
                    },
                    work: Work::Kernel {
                        threads: std::array::from_fn(|i| u64::from(r.grid[i]) * u64::from(r.block[i])),
                        block: r.block,
                    },
                });
            }
            _ => {}
        }
    }

    fn queue(&mut self, activity: Activity) {
        if let Some(&id) = self.external.get(&(activity.correlation as u32)) {
            CUDA.inbox().accept(id, activity);
            return;
        }
        if self.pending.len() == LIMIT
            && let Some(mut old) = self.pending.pop_front()
        {
            old.count_once(&mut CUDA.inbox());
        }
        self.pending.push_back(Unlinked {
            activity,
            reported: false,
        });
    }

    fn resolve(&mut self, inbox: &mut Inbox, at_flush: bool) {
        for _ in 0..self.pending.len() {
            let Some(mut record) = self.pending.pop_front() else {
                break;
            };
            if let Some(&id) = self.external.get(&(record.activity.correlation as u32)) {
                inbox.accept(id, record.activity);
            } else {
                // Once tags have rolled out, an execution with a lost tag is
                // indistinguishable from unsampled work. Report the ambiguity
                // at drain, but keep the record for a possible late match.
                if at_flush && self.history_truncated {
                    record.count_once(inbox);
                }
                self.pending.push_back(record);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn late_external_ids_and_evictions_are_accounted_for() {
    use super::{
        GpuTraceQueue,
        SpanContext,
        Submission,
    };
    let mut inbox = Inbox::default();
    let submission = Submission {
        id: 0,
        parent: SpanContext::random(),
        queue: GpuTraceQueue::new("CUDA", 0),
        operation: "graph.replay",
        clock: None,
    };
    let external = inbox.remember(submission);
    let mut links = Links::default();
    let kernel = |correlation, start| Activity {
        correlation,
        start,
        end: start + 1,
        location: Location::Cuda {
            device: 0,
            context: 1,
            stream: 3,
        },
        work: Work::Kernel {
            threads: [1; 3],
            block: [1; 3],
        },
    };
    let tag = |links: &mut Links, correlation| {
        let record = sys::External {
            kind: sys::EXTERNAL,
            domain: sys::CUSTOM0,
            external,
            correlation,
        };
        // SAFETY: the record begins with its CUPTI activity kind.
        unsafe { links.read((&raw const record).cast()) };
    };
    links.queue(kernel(7, 1));
    links.queue(kernel(7, 4));
    links.resolve(&mut inbox, true);
    assert_eq!(inbox.unmatched, 0);
    assert!(inbox.ready.is_empty());
    tag(&mut links, 7);
    links.resolve(&mut inbox, false);
    assert_eq!(inbox.ready.len(), 2);

    // Many native API calls can share one retained submission. One execution
    // arrives after its tag was evicted, another ahead of its tag.
    for correlation in 8..8 + LIMIT as u32 {
        tag(&mut links, correlation);
    }
    links.queue(kernel(7, 7));
    links.queue(kernel(8 + LIMIT as u64, 8));
    links.resolve(&mut inbox, false);
    assert_eq!(inbox.unmatched, 0);
    links.resolve(&mut inbox, true);
    assert_eq!(inbox.unmatched, 2);
    tag(&mut links, 8 + LIMIT as u32);
    links.resolve(&mut inbox, true);
    assert_eq!(inbox.unmatched, 2);
    assert_eq!(inbox.dropped, 0);
    assert_eq!(inbox.ready.len(), 3);

    for _ in 0..LIMIT {
        inbox.remember(submission);
    }
    inbox.accept(external, kernel(8, 9));
    assert_eq!(inbox.dropped, 1);
    assert_eq!(inbox.ready.len(), 3);
}
