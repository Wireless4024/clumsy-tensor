//! Rayon's global pool on Web Workers sharing one WebAssembly module and memory.
//!
//! Instantiate the owner first. Prepare each compute worker with its own stack
//! and TLS before calling [`init`] on the owner. All instances must bind the
//! same imports; on compute workers the [`crate::BrowserTask`] notification
//! must post a message back to the owner, not poll the local instance.
//! The pool lives until the host terminates the workers and discards the memory.

use std::{
    num::NonZeroUsize,
    sync::{
        Mutex,
        OnceLock,
    },
    time::Duration,
};

static STARTING: Mutex<Vec<rayon::ThreadBuilder>> = Mutex::new(Vec::new());
static CLOCK: OnceLock<extern "C" fn() -> f64> = OnceLock::new();

/// Reserve a downward-growing stack and the linker's TLS block together.
/// On the new instance set `__stack_pointer` to the returned address, then
/// call `__wasm_init_tls` with that same address, before entering Rust.
/// Supply `__tls_size` and `__tls_align` from the linked module. With the
/// wasm32 target's stack-first layout, the initial `__stack_pointer` is the
/// owner's stack size. Reserve at least as much space for each worker.
pub fn worker_memory(stack_bytes: usize, tls_bytes: usize, tls_align: usize) -> usize {
    // The stack must be 16-byte aligned at a WASM call boundary. The global
    // pool never returns its stacks to Rust, even between runtime sessions.
    let align = tls_align.max(16);
    let bytes = stack_bytes
        .checked_add(tls_bytes)
        .and_then(|n| n.checked_add(align - 1))
        .expect("worker memory size");
    let block = Box::leak(Box::<[u8]>::new_uninit_slice(bytes));
    (block.as_mut_ptr() as usize + stack_bytes).next_multiple_of(align)
}

/// Install the ambient pool before first using Rayon. `start(i)` must post a
/// call to [`run`] to a distinct, already prepared worker. This waits for the
/// workers to enter Rayon, so they must not need another turn on the owner.
/// `now` reads `performance.now()` in milliseconds on the calling worker.
pub fn init(
    workers: NonZeroUsize,
    start: extern "C" fn(usize),
    now: extern "C" fn() -> f64,
) -> Result<(), rayon::ThreadPoolBuildError> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(workers.get())
        .spawn_handler(|thread| {
            let index = thread.index();
            STARTING.lock().unwrap().push(thread);
            start(index);
            Ok(())
        })
        .build_global()?;
    // Publish only a primed pool. Before this point an ambient spawn must
    // not accidentally initialize Rayon's undriven single-thread fallback.
    CLOCK.set(now).expect("first global Rayon pool");
    Ok(())
}

/// Enter Rayon's blocking worker loop, once per compute worker. Never call
/// this on the page or on the worker driving the asynchronous runtime.
pub fn run() {
    // Web Workers are interchangeable. Take ownership before running, without
    // keeping the startup lock or sending a raw Rust pointer through JS.
    let thread = STARTING.lock().unwrap().pop().expect("pending Rayon worker");
    thread.run();
}

pub(crate) fn ready() -> bool {
    CLOCK.get().is_some()
}

/// Time one fork or CPU map sample after [`init`]. Start and finish on the
/// same worker: different workers can have different time origins.
pub struct CalibrationInstant(f64);

impl CalibrationInstant {
    /// Read the pool's monotonic millisecond clock on this worker.
    pub fn now() -> Self {
        Self(CLOCK.get().expect("browser Rayon pool initialized")())
    }

    /// Time since this sample started, including any intervening awaits.
    pub fn elapsed(&self) -> Duration {
        Duration::from_secs_f64((Self::now().0 - self.0) / 1000.0)
    }
}
