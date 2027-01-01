//! Configure completion callbacks before HIP initializes. The SDK copies our
//! thread's external ID into dispatch and memory-copy records directly.
use super::{
    Activity,
    Failure,
    HIP,
    Location,
    Provider,
    Result,
    Work,
    load_error,
};
use crate::sys::profiler::rocprofiler as sys;
use std::{
    ffi::{
        c_char,
        c_void,
    },
    ptr,
    sync::OnceLock,
};

static API: OnceLock<sys::Api> = OnceLock::new();
static CONTEXT: OnceLock<Result<u64>> = OnceLock::new();

pub(super) mod grbm;

pub(super) fn check(code: u32) -> Result<()> {
    let reason = match code {
        0 => return Ok(()),
        12 | 14 | 16 | 31 => "busy",
        8 | 17 | 20 | 23 | 24 | 28 | 34 | 35 | 37..=39 => "unsupported",
        18 => "incompatible",
        40 => "denied",
        _ => "error",
    };
    Err(Failure(reason, code))
}

fn context() -> Result<u64> {
    CONTEXT.get().copied().unwrap_or(Err(Failure("busy", 0)))
}

pub(super) fn start() -> Result<Provider> {
    // SAFETY: only query the stable version until the ABI is known. Install
    // the process-lifetime table before force_configure calls into our tool.
    unsafe {
        let api = sys::Api::new("librocprofiler-sdk.so.1").map_err(load_error)?;
        let mut version = (0, 0, 0);
        check(api.rocprofiler_get_version(&mut version.0, &mut version.1, &mut version.2))?;
        if version != sys::VERSION {
            return Err(Failure("incompatible", 0));
        }
        let api = API.get_or_init(|| api);
        check(api.rocprofiler_force_configure(configure))?;
        context()?;
        Ok(Provider {
            timestamp: api.rocprofiler_get_timestamp,
            push,
            pop,
            flush: None,
        })
    }
}

unsafe extern "C" fn configure(_: u32, _: *const c_char, _: u32, client: *mut sys::Client) -> *mut sys::Configuration {
    static mut CONFIG: sys::Configuration = sys::Configuration {
        size: size_of::<sys::Configuration>(),
        initialize,
        finalize,
        data: ptr::null_mut(),
    };
    // SAFETY: the SDK owns this writable client ID. Both the name and the
    // configuration it receives must stay alive after this callback returns.
    unsafe {
        (*client).name = c"clumsy".as_ptr();
    }
    &raw mut CONFIG
}

unsafe extern "C" fn initialize(_: sys::Finalize, _: *mut c_void) -> i32 {
    let context = CONTEXT.get_or_init(|| {
        let api = API.get().ok_or(Failure("error", 0))?;
        let mut context = 0;
        // SAFETY: configuration is open only in this callback. Use all ops
        // of each kind, no user pointer. Copy completed intervals directly
        // into our bounded inbox, without blocking on a lossless SDK buffer.
        unsafe {
            check(api.rocprofiler_create_context(&mut context))?;
            for kind in [sys::KERNEL_DISPATCH, sys::MEMORY_COPY] {
                check(api.rocprofiler_configure_callback_tracing_service(
                    context,
                    kind,
                    ptr::null(),
                    0,
                    receive,
                    ptr::null_mut(),
                ))?;
            }
            check(api.rocprofiler_start_context(context))?;
        }
        if super::counters_requested() {
            grbm::configure(api);
        }
        Ok(context)
    });
    if context.is_ok() { 0 } else { -1 }
}

unsafe extern "C" fn finalize(_: *mut c_void) {
    if let (Some(api), Some(Ok(context))) = (API.get(), CONTEXT.get()) {
        // SAFETY: called by the SDK at shutdown. The application drains while
        // fastrace is live; do not run a reporter from a process destructor.
        unsafe {
            api.rocprofiler_stop_context(*context);
        }
    }
}

fn push(id: u64) -> Result<u64> {
    let api = API.get().unwrap();
    let mut thread = 0;
    // SAFETY: use the SDK's own thread ID, not Rust's ThreadId or pthread_t.
    unsafe {
        check(api.rocprofiler_get_thread_id(&mut thread))?;
        check(api.rocprofiler_push_external_correlation_id(context()?, thread, id))?;
    }
    Ok(thread)
}

fn pop(thread: u64) -> Result<u64> {
    let mut id = 0;
    // SAFETY: a successful push on the same local guard's host thread.
    check(unsafe {
        API.get()
            .unwrap()
            .rocprofiler_pop_external_correlation_id(context()?, thread, &mut id)
    })?;
    Ok(id)
}

unsafe extern "C" fn receive(header: sys::CallbackRecord, _: *mut u64, _: *mut c_void) {
    // SAFETY: payloads for the two configured kinds are valid for this
    // callback only. Read timestamps at completion, not on enqueue.
    if header.external == 0 {
        return;
    }
    let (r, location, work) = match header.kind {
        sys::KERNEL_DISPATCH if header.operation == sys::DISPATCH_COMPLETE => {
            let r = unsafe { &*header.payload.cast::<sys::Dispatch>() };
            (
                &r.interval,
                Location::Dispatch {
                    agent: r.agent,
                    queue: r.queue,
                    kernel: r.kernel,
                    dispatch: r.dispatch,
                },
                Work::Kernel {
                    threads: r.grid.map(u64::from),
                    block: r.workgroup,
                },
            )
        }
        sys::MEMORY_COPY if header.phase == sys::EXIT => {
            let r = unsafe { &*header.payload.cast::<sys::CopyRecord>() };
            (
                &r.interval,
                Location::Copy {
                    source: r.source,
                    destination: r.destination,
                },
                Work::Copy {
                    bytes: r.bytes,
                    direction: match header.operation {
                        2 => "h2d",
                        3 => "d2h",
                        4 => "d2d",
                        _ => "other",
                    },
                },
            )
        }
        _ => return,
    };
    HIP.inbox().accept(
        header.external,
        Activity {
            correlation: header.internal,
            start: r.start,
            end: r.end,
            location,
            work,
        },
    );
}
