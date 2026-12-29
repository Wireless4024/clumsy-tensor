//! Hold a real read behind the sole worker so cancellation is ordered by submission, not a timer.
use super::*;
use clumsy_runtime::{
    AsyncReadAt,
    Backend,
    IoBuf,
    IoBufMut,
    Runtime,
};
use std::{
    future::{
        Future,
        poll_fn,
    },
    task::Poll,
};

struct LoadingBuffer {
    bytes: Vec<u8>,
    _owner: Rc<()>,
}
// SAFETY: the Vec owns a stable, fully initialized allocation. Its bytes
// are never aliased or resized, and the Rc owner stays on this thread.
unsafe impl IoBuf for LoadingBuffer {
    fn read_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }
    fn bytes_init(&self) -> usize {
        self.bytes.len()
    }
}
// SAFETY: only this owned buffer can write its allocation. All exposed
// capacity is already initialized and set_init never moves or shrinks it.
unsafe impl IoBufMut for LoadingBuffer {
    fn write_ptr(&mut self) -> *mut u8 {
        self.bytes.as_mut_ptr()
    }
    fn bytes_total(&mut self) -> usize {
        self.bytes.len()
    }
    unsafe fn set_init(&mut self, count: usize) {
        assert!(count <= self.bytes.len());
    }
}
struct ReleaseWorker(Option<std::sync::mpsc::Sender<()>>);
impl ReleaseWorker {
    fn release(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(());
        }
    }
}
impl Drop for ReleaseWorker {
    fn drop(&mut self) {
        self.release();
    }
}
pub fn runtime() -> std::io::Result<Runtime> {
    Runtime::builder()
        .backend(Backend::Poll)
        .blocking_workers(1)
        .blocking_capacity(4)
        .build()
}

pub struct Gate {
    accepted: Rc<Cell<bool>>,
    retained: std::rc::Weak<()>,
    release: std::sync::mpsc::Sender<()>,
}

pub async fn gated_read() -> Result<(impl Future<Output = Result<(), ApiError>>, Gate)> {
    let owner = Rc::new(());
    let retained = Rc::downgrade(&owner);
    let accepted = Rc::new(Cell::new(false));
    let buffer = LoadingBuffer {
        bytes: vec![0; 32],
        _owner: owner,
    };
    // Opening precedes the gate; the actual read must select the
    // current driver when run_request_work first polls it.
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let file = clumsy_runtime::fs::File::open(&path).await?;
    let (release, waiting) = std::sync::mpsc::channel();
    let (started, worker_started) = oneshot::channel();
    let read_accepted = accepted.clone();
    let work = async move {
        let blocker = clumsy_runtime::run_blocking(move || {
            let _ = started.send(());
            // Only a failure watchdog: admission and cancellation
            // are ordered by channels, never by elapsed time.
            waiting.recv_timeout(Duration::from_secs(10)).unwrap();
        });
        let read = async move {
            worker_started.await.map_err(ApiError::internal)?;
            let mut read = Box::pin(file.read_at(buffer, 0));
            // There are four admission slots and no competing
            // reads, so this poll reaches submission immediately.
            // The occupied worker keeps its completion pending.
            poll_fn(|cx| match read.as_mut().poll(cx) {
                Poll::Pending => {
                    read_accepted.set(true);
                    Poll::Ready(Ok(()))
                }
                Poll::Ready((result, _buffer)) => Poll::Ready(Err(ApiError::internal(format!(
                    "gated file read completed unexpectedly: {result:?}"
                )))),
            })
            .await?;
            let (result, buffer) = read.await;
            drop(buffer);
            result.map(|_| ()).map_err(ApiError::internal)
        };
        let (blocked, read) = futures_util::future::join(blocker, read).await;
        blocked.map_err(ApiError::internal)?;
        read
    };
    Ok((
        work,
        Gate {
            accepted,
            retained,
            release,
        },
    ))
}

impl Gate {
    pub async fn cancel(
        self,
        cleanup: impl Future<Output = Result<(), ApiError>>,
        cancel: impl FnOnce(),
        held: impl FnOnce() -> bool,
    ) -> Result<()> {
        let Self {
            accepted,
            retained,
            release,
        } = self;
        let mut cleanup = std::pin::pin!(cleanup);
        // Declared after cleanup so unwinding releases the worker
        // before a nested wrapper's synchronous safety drain.
        let mut release = ReleaseWorker(Some(release));
        poll_fn(|cx| match cleanup.as_mut().poll(cx) {
            Poll::Pending if accepted.get() => Poll::Ready(Ok(())),
            Poll::Pending => Poll::Pending,
            Poll::Ready(result) => Poll::Ready(Err(anyhow::anyhow!(
                "loading fixture completed before read admission: {result:?}"
            ))),
        })
        .await?;
        cancel();
        let completion = futures_util::poll!(&mut cleanup);
        let during = (completion.is_pending(), retained.upgrade().is_some(), held());
        release.release();
        let result = match completion {
            Poll::Ready(result) => result,
            Poll::Pending => cleanup.await,
        };
        assert_eq!(result.unwrap_err().code, "request_cancelled");
        assert_eq!(
            during,
            (true, true, true),
            "pending cleanup, retained buffer, busy FIFO owner"
        );
        assert!(retained.upgrade().is_none(), "read buffer still retained after cleanup");
        Ok(())
    }
}
