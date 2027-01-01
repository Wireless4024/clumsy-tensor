//! Local cooperative execution with owned-buffer I/O.
//!
//! On `wasm32`, use `BrowserTask` in a Web Worker or await [`nested`] on a local executor.
//! [`block_on`] can only run work that makes progress within the call. The
//! browser has no OS readiness driver, file workers, sockets or runtime timers.
//!
//! [`run`] and [`block_on`] create Clumsy's runtime. On Linux it uses io_uring
//! when initialization and required capabilities succeed; otherwise bounded file
//! workers use Send staging while application buffer owners remain local. [`Runtime`] exposes explicit
//! backend selection and the fallback reason. Owned TCP and UDP operations use
//! supported ring opcodes; borrowed TCP polls and fallback sockets use readiness.
//! [`nested`] cooperatively embeds this runtime in another executor, including Tokio.
//! [`block_on_bare`] drives one independent future without setting up a runtime.
//!
//! Buffers, file permits and local futures do not need Send or Sync. The driver
//! retains submitted buffers and descriptors through terminal completion, even
//! if an awaiting future is dropped. Task cancellation is not I/O rollback.
//! Runtime shutdown drains its accepted I/O, blocking jobs and [`Teardown`]
//! registrations before releasing their owners. [`spawn_rayon`] submits CPU work
//! directly to a Rayon pool, chosen as [`PoolSelector`] describes; those owned
//! jobs use no file-worker slot, and outside a pool the runtime built they may
//! outlive Clumsy shutdown. [`fork_rayon`] forks work into shares across that
//! pool; dropping its handle waits for the shares that are running. A runtime
//! given CPUs is a [`Domain`] with a pool of its own, pinned inside them, and
//! [`pages`] places and locates memory by the page for it.
//!
//! Files implement [`AsyncReadAt`] and [`AsyncWriteAt`] with absolute offsets.
//! [`transfer()`] moves an exact byte region from memory or a retained file into
//! an owned destination, including the portable path through a reusable slot.
//! [`fs::read_batch`] yields keyed exact-read completions across files, sharing
//! each file's admission and owning its disjoint destination regions.
//! [`TaskLocal`] provides future-scoped local execution context.
//!
//! ```
//! use clumsy_runtime::{run, IoBuf};
//! let bytes = run(async { b"hello".to_vec() });
//! let view = bytes.slice(1..4);
//! assert_eq!(view.as_slice(), b"ell");
//! assert_eq!(view.into_inner(), b"hello");
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
#![feature(local_waker)]

mod bare;
mod blocking;
mod blocking_io;
#[cfg(any(target_arch = "wasm32", test))]
mod browser;
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub mod browser_rayon;
pub mod buf;
mod cache_groups;
mod completion;
mod cooperative;
mod domain;
mod driver;
#[cfg(not(target_arch = "wasm32"))]
mod driver_wait;
mod embedded;
pub mod fs;
#[cfg(not(target_arch = "wasm32"))]
pub mod gang;
#[cfg(feature = "fastrace")]
pub mod gpu_trace;
pub mod io;
#[cfg(not(target_arch = "wasm32"))]
pub mod net;
pub mod pages;
mod pool_selector;
mod rayon_fork;
mod rayon_task;
pub mod signal;
pub mod sync;
#[cfg(not(target_arch = "wasm32"))]
pub mod tagged;
mod task;
pub mod task_local;
mod teardown;
#[cfg(not(target_arch = "wasm32"))]
pub mod time;
pub mod topology;
pub mod transfer;
#[cfg(target_os = "linux")]
mod uring;
pub mod window;
mod worker;

pub use bare::block_on_bare;
pub use blocking::{
    Backend,
    Runtime,
    RuntimeBuilder,
    block_on,
    run,
};
#[cfg(target_arch = "wasm32")]
pub use browser::BrowserTask;
pub use buf::{
    IoBuf,
    IoBufMut,
    Slice,
};
pub use completion::{
    CompletionQueue,
    CompletionRegistration,
    CompletionWake,
};
pub use cooperative::{
    cooperate,
    spin_poll,
    yield_now,
};
pub use domain::{
    Domain,
    ThreadBudget,
};
pub use embedded::nested;
pub use io::{
    AsyncRead,
    AsyncReadAt,
    AsyncWrite,
    AsyncWriteAt,
};
pub use pool_selector::PoolSelector;
pub use rayon_fork::{
    RayonFork,
    fork_rayon,
    fork_rayon_on,
    rayon_fork_overhead,
};
pub use rayon_task::{
    RayonError,
    RayonTask,
    spawn_rayon,
    spawn_rayon_on,
};
pub use task::{
    JoinError,
    JoinHandle,
    can_spawn,
    spawn,
    spawn_detached,
    spawn_local_detached,
};
pub use task_local::TaskLocal;
pub use teardown::{
    Teardown,
    register_teardown,
};
pub use transfer::transfer;
pub use worker::run_blocking;

/// An I/O result paired with the original owned buffer, including on error.
pub type BufResult<T, B> = (std::io::Result<T>, B);
