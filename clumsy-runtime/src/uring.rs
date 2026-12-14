//! Local single-shot io_uring ownership. A target CQE, never its cancellation
//! CQE or ring closure, establishes when a submitted allocation can be released.
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    driver::RingWait,
    fs::registered::{
        Observation,
        Route,
    },
    sync::pool::Lease,
};
use io_uring::{
    IoUring,
    Probe,
    cqueue,
    opcode,
    squeue,
    types,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    collections::{
        HashMap,
        VecDeque,
    },
    future::Future,
    io,
    os::fd::{
        AsRawFd,
        RawFd,
    },
    pin::Pin,
    rc::Rc,
    sync::Arc,
    task::{
        Context,
        Poll,
        Waker,
    },
    time::Instant,
};

const CANCEL: u64 = 1 << 63;
const TURN_ENTRIES: usize = 256;

pub(crate) mod registered;
pub(crate) mod socket;

#[derive(Default)]
pub(crate) struct Transfer {
    fixed: Option<registered::Region>,
    observation: Option<Observation<'static>>,
    dma_buf: bool,
}
impl Transfer {
    pub(crate) fn host(fixed: Option<registered::Region>, observation: Option<Observation<'static>>) -> Self {
        Self {
            fixed,
            observation,
            dma_buf: false,
        }
    }
    fn route(&self) -> Route {
        if self.dma_buf {
            Route::DmaBuf
        } else if self.fixed.is_some() {
            Route::Fixed
        } else {
            Route::Ordinary
        }
    }
}

struct ResultState<B> {
    buffer: Option<B>,
    result: Option<io::Result<usize>>,
    waker: Option<Waker>,
}

trait Operation {
    fn published(&mut self) {}
    /// File results belong to their caller; a failed wait control belongs to the driver.
    fn finish(&mut self, result: io::Result<usize>) -> io::Result<Option<Waker>>;
}

/// The owner consumes readiness through the poller; the ring only observes its
/// fd. Retain the descriptor through the target CQE, including cancellation.
struct PollInterest {
    poller: Arc<polling::Poller>,
    ready: Rc<Cell<bool>>,
}
impl Operation for PollInterest {
    fn finish(&mut self, result: io::Result<usize>) -> io::Result<Option<Waker>> {
        result?;
        self.ready.set(true);
        Ok(None)
    }
}

/// On kernels without EXT_ARG, the timeout SQE borrows this stable allocation
/// until its target CQE, just like file I/O borrows its buffer.
struct WaitTimeout(types::Timespec);
impl Operation for WaitTimeout {
    fn finish(&mut self, result: io::Result<usize>) -> io::Result<Option<Waker>> {
        match result {
            Ok(_) => Ok(None), // A different CQE satisfied the event count.
            Err(e) if matches!(e.raw_os_error(), Some(libc::ETIME | libc::ECANCELED)) => Ok(None),
            Err(e) => Err(e),
        }
    }
}

struct OwnedOperation<B> {
    state: Rc<RefCell<ResultState<B>>>,
    // These owners remain with the operation even if its awaiting future is gone.
    _file: Arc<std::fs::File>,
    _permit: Lease<()>,
    transfer: Transfer,
    write: bool,
    split: bool,
    published: bool,
}
impl<B> Operation for OwnedOperation<B> {
    fn published(&mut self) {
        self.published = true;
        if let Some(observation) = &self.transfer.observation {
            observation.submitted(self.transfer.route(), self.write);
            if self.split {
                observation.split();
            }
        }
    }
    fn finish(&mut self, result: io::Result<usize>) -> io::Result<Option<Waker>> {
        if self.published
            && let Some(observation) = &self.transfer.observation
        {
            observation.completed(self.transfer.route(), &result);
        }
        let mut state = self.state.borrow_mut();
        state.result = Some(result);
        Ok(state.waker.take())
    }
}

struct Pending {
    entry: squeue::Entry,
    operation: Box<dyn Operation>,
    published: bool,
    cancel_requested: bool,
    cancel_published: bool,
}

/// Completed resource owners. Drop this only after releasing the driver's borrow:
/// an arbitrary buffer destructor or permit wake can reenter the runtime.
#[must_use]
pub(crate) struct Retired {
    _operations: Vec<Box<dyn Operation>>,
}

pub(crate) struct Uring {
    ring: Option<IoUring>,
    probe: Probe,
    registrations: registered::Table,
    operations: HashMap<u64, Pending>,
    queued: VecDeque<u64>,
    retired: Vec<Box<dyn Operation>>,
    wakes: Vec<Waker>,
    // IDs are issued once, never recycled. The high bit identifies cancel CQEs.
    next_id: u64,
    cancels_in_flight: usize,
    stopping: bool,
    failed: Option<String>,
    #[cfg(test)]
    submit_error: Option<i32>,
    #[cfg(test)]
    pub(crate) published_opcodes: std::collections::BTreeSet<u32>,
}

impl Uring {
    pub(crate) fn new(entries: u32) -> io::Result<Self> {
        let ring = IoUring::new(entries)?;
        if !ring.params().is_feature_nodrop() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "io_uring requires lossless completion reporting",
            ));
        }
        let mut probe = Probe::new();
        ring.submitter().register_probe(&mut probe)?;
        let mut required = vec![
            opcode::Read::CODE,
            opcode::Write::CODE,
            opcode::AsyncCancel::CODE,
            opcode::PollAdd::CODE,
        ];
        if !ring.params().is_feature_ext_arg() {
            required.push(opcode::Timeout::CODE);
        }
        for code in required {
            if !probe.is_supported(code) {
                return Err(io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("io_uring opcode {code} is unavailable"),
                ));
            }
        }
        Ok(Self {
            ring: Some(ring),
            registrations: registered::Table::new(
                probe.is_supported(opcode::ReadFixed::CODE) && probe.is_supported(opcode::WriteFixed::CODE),
            ),
            probe,
            operations: HashMap::new(),
            queued: VecDeque::new(),
            retired: Vec::new(),
            wakes: Vec::new(),
            next_id: 1,
            cancels_in_flight: 0,
            stopping: false,
            failed: None,
            #[cfg(test)]
            submit_error: None,
            #[cfg(test)]
            published_opcodes: Default::default(),
        })
    }

    pub(crate) fn watch_poller(&mut self, poller: Arc<polling::Poller>, ready: Rc<Cell<bool>>) -> io::Result<()> {
        let op = Box::new(PollInterest { poller, ready });
        let entry = opcode::PollAdd::new(types::Fd(op.poller.as_raw_fd()), libc::POLLIN as u32).build();
        self.insert(entry, op).map(|_| ()).map_err(|(e, _)| e)
    }

    /// Reuse a quiescent runtime after its previous root future and cleanup ended.
    pub(crate) fn resume(&mut self) -> io::Result<()> {
        if let Some(error) = &self.failed {
            return Err(io::Error::other(error.clone()));
        }
        if !self.operations.is_empty() || self.cancels_in_flight != 0 {
            return Err(io::Error::new(
                io::ErrorKind::WouldBlock,
                "io_uring still has outstanding operations",
            ));
        }
        self.stopping = false;
        Ok(())
    }

    fn insert(
        &mut self,
        entry: squeue::Entry,
        operation: Box<dyn Operation>,
    ) -> Result<u64, (io::Error, Box<dyn Operation>)> {
        let error = if self.stopping {
            Some(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "io_uring runtime is shutting down",
            ))
        } else if let Some(error) = &self.failed {
            Some(io::Error::other(error.clone()))
        } else if self.next_id == CANCEL {
            Some(io::Error::other("io_uring operation identifiers exhausted"))
        } else {
            None
        };
        if let Some(error) = error {
            return Err((error, operation));
        }
        // Reserve before recording anything; no allocation owner is exposed to the
        // kernel until publish marks it retained and copies its SQE into the ring.
        if let Err(error) = self.operations.try_reserve(1) {
            return Err((io::Error::other(error), operation));
        }
        if let Err(error) = self.queued.try_reserve(1) {
            return Err((io::Error::other(error), operation));
        }
        let id = self.next_id;
        self.next_id += 1;
        self.operations.insert(
            id,
            Pending {
                entry: entry.user_data(id),
                operation,
                published: false,
                cancel_requested: false,
                cancel_published: false,
            },
        );
        self.queued.push_back(id);
        Ok(id)
    }

    fn cancel(&mut self, id: u64) {
        if let Some(operation) = self.operations.get_mut(&id) {
            operation.cancel_requested = true;
        }
    }

    fn retire(&mut self, mut pending: Pending, result: io::Result<usize>) -> io::Result<()> {
        let wake = pending.operation.finish(result);
        self.retired.push(pending.operation);
        match wake {
            Ok(wake) => self.wakes.extend(wake),
            // A terminal wait control no longer serves a running session. Its
            // result must not prevent draining other kernel-owned pointers.
            Err(_) if self.stopping => {}
            Err(error) => return Err(error),
        }
        Ok(())
    }

    fn fail(&mut self, message: &str) -> io::Error {
        self.failed = Some(message.to_owned());
        io::Error::other(message.to_owned())
    }

    fn reap(&mut self) -> io::Result<()> {
        for _ in 0..TURN_ENTRIES {
            let completion = self.ring.as_mut().expect("live ring").completion().next();
            let Some(completion) = completion else {
                return Ok(());
            };
            let id = completion.user_data();
            if id & CANCEL != 0 {
                if self.cancels_in_flight == 0 {
                    return Err(self.fail("unexpected io_uring cancellation completion"));
                }
                // ENOENT and EALREADY are ordinary cancellation races. Only the
                // target's terminal completion releases its resources.
                self.cancels_in_flight -= 1;
                continue;
            }
            if cqueue::more(completion.flags()) {
                return Err(self.fail("unexpected multishot completion for single-shot I/O"));
            }
            let Some(pending) = self.operations.get(&id) else {
                return Err(self.fail("unexpected io_uring operation identifier"));
            };
            if !pending.published {
                return Err(self.fail("completion preceded io_uring operation publication"));
            }
            let pending = self.operations.remove(&id).expect("checked operation");
            let result = completion.result();
            let result = if result < 0 {
                Err(io::Error::from_raw_os_error(-result))
            } else {
                Ok(result as usize)
            };
            self.retire(pending, result)?;
        }
        Ok(())
    }

    fn publish(&mut self) -> io::Result<()> {
        for _ in 0..TURN_ENTRIES {
            let Some(&id) = self.queued.front() else {
                break;
            };
            if self.operations[&id].cancel_requested {
                self.queued.pop_front();
                let pending = self.operations.remove(&id).expect("queued operation");
                self.retire(pending, Err(io::Error::from_raw_os_error(libc::ECANCELED)))?;
                continue;
            }
            let pending = self.operations.get_mut(&id).expect("queued operation");
            // Mark retained before publishing, so unwind cannot mistake an SQE
            // visible to the kernel for an unsubmitted operation.
            pending.published = true;
            // SAFETY: the operation table retains each SQE's descriptors and
            // pointed-to storage through its terminal CQE.
            let pushed = unsafe { self.ring.as_mut().expect("live ring").submission().push(&pending.entry) };
            if pushed.is_err() {
                pending.published = false;
                break;
            }
            pending.operation.published();
            #[cfg(test)]
            self.published_opcodes.insert(pending.entry.get_opcode());
            self.queued.pop_front();
        }
        let mut submission = self.ring.as_mut().expect("live ring").submission();
        for (&id, pending) in &mut self.operations {
            if pending.published && pending.cancel_requested && !pending.cancel_published {
                let entry = opcode::AsyncCancel::new(id).build().user_data(id | CANCEL);
                pending.cancel_published = true;
                self.cancels_in_flight += 1;
                // SAFETY: AsyncCancel carries an issued numeric ID, no user
                // pointer; the target owner remains independently retained.
                if unsafe { submission.push(&entry) }.is_err() {
                    pending.cancel_published = false;
                    self.cancels_in_flight -= 1;
                    break;
                }
            }
        }
        Ok(())
    }

    fn enter(&mut self, wait: usize, deadline: Option<Instant>) -> io::Result<bool> {
        loop {
            // A test error is injected after publication and goes through the
            // same error handling as a real io_uring_enter failure.
            let enter = || {
                let ring = self.ring.as_ref().expect("live ring");
                if let Some(deadline) = deadline {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        return ring.submit();
                    }
                    let ts = remaining.into();
                    ring.submitter()
                        .submit_with_args(wait, &types::SubmitArgs::new().timespec(&ts))
                } else {
                    ring.submit_and_wait(wait)
                }
            };
            #[cfg(test)]
            let result = self
                .submit_error
                .take()
                .map_or_else(enter, |errno| Err(io::Error::from_raw_os_error(errno)));
            #[cfg(not(test))]
            let result = enter();
            match result {
                Ok(_) => return Ok(true),
                // Retry a blocking enter only after rechecking owner-thread wait sources.
                Err(error) if error.kind() == io::ErrorKind::Interrupted && wait != 0 => return Ok(false),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if deadline.is_some() && error.raw_os_error() == Some(libc::ETIME) => return Ok(true),
                Err(error)
                    if error.kind() == io::ErrorKind::WouldBlock || error.raw_os_error() == Some(libc::EBUSY) =>
                {
                    return Ok(false);
                }
                Err(error) => {
                    self.failed = Some(format!("io_uring submission failed: {error}"));
                    return Err(error);
                }
            }
        }
    }

    fn submit(&mut self, wait: usize) -> io::Result<bool> {
        self.enter(wait, None)
    }

    fn wait_until(&mut self, deadline: Option<Instant>) -> io::Result<bool> {
        let Some(deadline) = deadline else {
            return self.submit(1);
        };
        if self.ring.as_ref().expect("live ring").params().is_feature_ext_arg() {
            return self.enter(1, Some(deadline));
        }
        self.wait_with_timeout_sqe(deadline)
    }

    fn wait_with_timeout_sqe(&mut self, deadline: Instant) -> io::Result<bool> {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() || self.ring.as_mut().expect("live ring").submission().is_full() {
            return self.submit(0);
        }
        let op = Box::new(WaitTimeout(remaining.into()));
        let entry = opcode::Timeout::new(&op.0).count(1).build();
        let id = self.insert(entry, op).map_err(|(e, _)| e)?;
        self.publish()?;
        // A CQE already present when the timeout starts can release the wait
        // without satisfying its count. Withdraw the timeout if reap leaves it live.
        let submitted = self.submit(usize::from(self.operations[&id].published))?;
        self.cancel(id);
        Ok(submitted)
    }

    /// Publish queued work and consume available CQEs. Call returned wakers and
    /// drop take_retired() only after releasing the RefCell borrow around this call.
    pub(crate) fn turn(&mut self, mut wait: RingWait) -> io::Result<Vec<Waker>> {
        if let Some(error) = &self.failed {
            return Err(io::Error::other(error.clone()));
        }
        self.reclaim_registrations();
        self.reap()?;
        if self.operations.is_empty() && self.cancels_in_flight == 0 {
            return Ok(std::mem::take(&mut self.wakes));
        }
        for _ in 0..4 {
            self.publish()?;
            // Retired owners can wake tasks in their destructors. Never park
            // before returning them, or with work still awaiting publication.
            let progressed = match wait {
                RingWait::Idle(deadline)
                    if self.retired.is_empty() && self.wakes.is_empty() && !self.needs_publish() =>
                {
                    self.wait_until(deadline)?
                }
                _ if self.needs_turn() => self.submit(0)?,
                _ => break, // In-flight interests alone need no nonblocking enter.
            };
            wait = RingWait::No;
            self.reap()?;
            if !progressed || !self.needs_turn() {
                break;
            }
        }
        Ok(std::mem::take(&mut self.wakes))
    }

    fn needs_publish(&self) -> bool {
        !self.queued.is_empty()
            || self
                .operations
                .values()
                .any(|p| p.cancel_requested && !p.cancel_published)
    }

    /// Work that requires another enter rather than an indefinite readiness wait.
    pub(crate) fn needs_turn(&self) -> bool {
        self.needs_publish()
            || self.ring.as_ref().is_some_and(|ring| {
                // SAFETY: this local driver never keeps a queue view across calls;
                // no submission view exists while this method is entered.
                let submission = unsafe { ring.submission_shared() };
                let need_enter = !submission.is_empty() || submission.cq_overflow();
                drop(submission);
                need_enter || !unsafe { ring.completion_shared() }.is_empty()
            })
    }

    pub(crate) fn take_retired(&mut self) -> Retired {
        Retired {
            _operations: std::mem::take(&mut self.retired),
        }
    }

    pub(crate) fn reclaim_registrations(&mut self) {
        if let Some(ring) = &self.ring {
            self.registrations.reclaim(ring);
        }
    }

    pub(crate) fn begin_shutdown(&mut self) {
        self.stopping = true;
        for pending in self.operations.values_mut() {
            pending.cancel_requested = true;
        }
    }

    pub(crate) fn is_drained(&self) -> bool {
        self.operations.is_empty() && self.cancels_in_flight == 0
    }

    /// Stop admission, cancel remaining targets and drain their terminal CQEs and
    /// every submitted cancellation CQE. This can block on native file completion.
    pub(crate) fn shutdown(&mut self) -> io::Result<Vec<Waker>> {
        self.begin_shutdown();
        if let Some(error) = &self.failed {
            return Err(io::Error::other(error.clone()));
        }
        while !self.operations.is_empty() || self.cancels_in_flight != 0 {
            self.reap()?;
            self.publish()?;
            if self.operations.is_empty() && self.cancels_in_flight == 0 {
                break;
            }
            self.submit(usize::from(!self.needs_turn()))?;
        }
        self.reap()?;
        Ok(std::mem::take(&mut self.wakes))
    }

    fn retain_unresolved(&mut self, error: &io::Error) {
        // Keep the ring itself as well: its registrations and queued operations
        // may still refer to these owners. Closing a ring is not a completion proof.
        let unresolved = std::mem::take(&mut self.operations);
        let count = unresolved.len();
        std::mem::forget(unresolved);
        let registrations = std::mem::replace(&mut self.registrations, registered::Table::new(false));
        std::mem::forget(registrations);
        if let Some(ring) = self.ring.take() {
            std::mem::forget(ring);
        }
        eprintln!(
            "clumsy-runtime: retaining io_uring and {count} unresolved operations after shutdown failed: {error}"
        );
    }
}

impl AsRawFd for Uring {
    fn as_raw_fd(&self) -> RawFd {
        self.ring.as_ref().expect("live ring").as_raw_fd()
    }
}
impl Drop for Uring {
    fn drop(&mut self) {
        if self.ring.is_some() {
            match self.shutdown() {
                Ok(wakers) => {
                    drop(wakers);
                    if let Err(error) = self.registrations.unregister(self.ring.as_ref().expect("live ring")) {
                        self.retain_unresolved(&error);
                    }
                }
                Err(error) => self.retain_unresolved(&error),
            }
        }
    }
}

struct Submission<B> {
    driver: Rc<RefCell<Uring>>,
    id: Option<u64>,
    state: Rc<RefCell<ResultState<B>>>,
    limit: usize,
    initialize: Option<unsafe fn(&mut B, usize)>,
}
impl<B> Future for Submission<B> {
    type Output = BufResult<usize, B>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let waker = cx.waker().clone();
        let mut state = this.state.borrow_mut();
        if let Some(mut result) = state.result.take() {
            let mut buffer = state.buffer.take().expect("operation already completed");
            let old_waker = state.waker.take();
            drop(state);
            drop(old_waker);
            this.id = None;
            if let Ok(count) = result {
                if count > this.limit {
                    result = Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "io_uring count exceeds submitted buffer",
                    ));
                } else if let Some(initialize) = this.initialize {
                    // SAFETY: this is a successful target CQE for this read. The
                    // kernel initialized count bytes, bounded by the submitted span.
                    unsafe { initialize(&mut buffer, count) };
                }
            }
            Poll::Ready((result, buffer))
        } else {
            let old_waker = state.waker.replace(waker);
            drop(state);
            drop(old_waker);
            Poll::Pending
        }
    }
}
impl<B> Drop for Submission<B> {
    fn drop(&mut self) {
        let waker = self.state.borrow_mut().waker.take();
        drop(waker);
        if let Some(id) = self.id {
            self.driver.borrow_mut().cancel(id);
        }
    }
}

struct Prepared<B> {
    entry: squeue::Entry,
    limit: usize,
    initialize: Option<unsafe fn(&mut B, usize)>,
    transfer: Transfer,
    write: bool,
    split: bool,
}

// A device read owns a range lease, not a host buffer with an initialized
// prefix. Its descriptor, permit and completion lifetime are identical.
fn start<B: 'static>(
    driver: Rc<RefCell<Uring>>,
    file: Arc<std::fs::File>,
    buffer: B,
    permit: Lease<()>,
    prepared: Prepared<B>,
) -> Submission<B> {
    let Prepared {
        entry,
        limit,
        initialize,
        transfer,
        write,
        split,
    } = prepared;
    enqueue(
        driver,
        |_| entry,
        buffer,
        limit,
        initialize,
        |state| {
            Box::new(OwnedOperation {
                state,
                _file: file,
                _permit: permit,
                transfer,
                write,
                split,
                published: false,
            })
        },
    )
}

fn enqueue<B>(
    driver: Rc<RefCell<Uring>>,
    prepare: impl FnOnce(&mut B) -> squeue::Entry,
    buffer: B,
    limit: usize,
    initialize: Option<unsafe fn(&mut B, usize)>,
    owner: impl FnOnce(Rc<RefCell<ResultState<B>>>) -> Box<dyn Operation>,
) -> Submission<B> {
    let state = Rc::new(RefCell::new(ResultState {
        buffer: Some(buffer),
        result: None,
        waker: None,
    }));
    // Build pointer-bearing headers only after moving their owners into place.
    let entry = prepare(state.borrow_mut().buffer.as_mut().expect("new operation"));
    let operation = owner(state.clone());
    let inserted = driver.borrow_mut().insert(entry, operation);
    let id = match inserted {
        Ok(id) => Some(id),
        Err((error, mut operation)) => {
            // No publication occurred. Complete and dispose on the caller, outside
            // the driver's borrow, preserving the buffer-return-on-error contract.
            drop(operation.finish(Err(error)));
            drop(operation);
            None
        }
    };
    Submission {
        driver,
        id,
        state,
        limit,
        initialize,
    }
}

pub(crate) async fn read<B: IoBufMut>(
    driver: Rc<RefCell<Uring>>,
    file: Arc<std::fs::File>,
    mut buffer: B,
    offset: u64,
    permit: Lease<()>,
    transfer: Transfer,
) -> BufResult<usize, B> {
    let requested = buffer.bytes_total();
    let limit = transfer
        .fixed
        .as_ref()
        .map_or(requested, |region| region.limit)
        .min(u32::MAX as usize);
    let split = transfer.fixed.is_some() && limit < requested;
    let entry = match &transfer.fixed {
        Some(region) => opcode::ReadFixed::new(
            types::Fd(file.as_raw_fd()),
            buffer.write_ptr(),
            limit as u32,
            region.entry.index,
        )
        .offset(offset)
        .build(),
        None => opcode::Read::new(types::Fd(file.as_raw_fd()), buffer.write_ptr(), limit as u32)
            .offset(offset)
            .build(),
    };
    unsafe fn initialize<B: IoBufMut>(buffer: &mut B, count: usize) {
        unsafe { buffer.set_init(count) };
    }
    start(
        driver,
        file,
        buffer,
        permit,
        Prepared {
            entry,
            limit,
            initialize: Some(initialize::<B>),
            transfer,
            write: false,
            split,
        },
    )
    .await
}

pub(crate) async fn write<B: IoBuf>(
    driver: Rc<RefCell<Uring>>,
    file: Arc<std::fs::File>,
    buffer: B,
    offset: u64,
    permit: Lease<()>,
    transfer: Transfer,
) -> BufResult<usize, B> {
    let requested = buffer.bytes_init();
    let limit = transfer
        .fixed
        .as_ref()
        .map_or(requested, |region| region.limit)
        .min(u32::MAX as usize);
    let split = transfer.fixed.is_some() && limit < requested;
    let entry = match &transfer.fixed {
        Some(region) => opcode::WriteFixed::new(
            types::Fd(file.as_raw_fd()),
            buffer.read_ptr(),
            limit as u32,
            region.entry.index,
        )
        .offset(offset)
        .build(),
        None => opcode::Write::new(types::Fd(file.as_raw_fd()), buffer.read_ptr(), limit as u32)
            .offset(offset)
            .build(),
    };
    start(
        driver,
        file,
        buffer,
        permit,
        Prepared {
            entry,
            limit,
            initialize: None,
            transfer,
            write: true,
            split,
        },
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sync::pool::Pool;
    use futures_util::FutureExt;
    use std::{
        cell::Cell,
        os::{
            fd::OwnedFd,
            unix::net::UnixStream,
        },
        path::PathBuf,
        rc::Weak,
        sync::atomic::{
            AtomicUsize,
            Ordering,
        },
        task::Wake,
    };

    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "clumsy-owned-uring-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed),
            ));
            std::fs::write(&path, b"abcd").unwrap();
            Self(path)
        }
        fn file(&self) -> Arc<std::fs::File> {
            Arc::new(std::fs::File::open(&self.0).unwrap())
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    struct RetirementProbe {
        driver: Weak<RefCell<Uring>>,
        id: Rc<Cell<u64>>,
        observed: Rc<Cell<Option<bool>>>,
    }
    impl RetirementProbe {
        fn record(&self) {
            // Record instead of panicking in Drop: this probe also runs while
            // the deliberately panicking waker unwinds the root future.
            let retired = self.driver.upgrade().is_some_and(|driver| {
                driver
                    .try_borrow()
                    .is_ok_and(|driver| self.id.get() != 0 && !driver.operations.contains_key(&self.id.get()))
            });
            self.observed.set(Some(retired));
        }
    }

    struct LocalBuffer {
        bytes: Vec<u8>,
        dropped: Rc<Cell<usize>>,
        thread: std::thread::ThreadId,
        retirement: Option<RetirementProbe>,
        wake_on_drop: Option<Waker>,
    }
    impl LocalBuffer {
        fn new(dropped: &Rc<Cell<usize>>) -> Self {
            Self {
                bytes: vec![9; 8],
                dropped: dropped.clone(),
                thread: std::thread::current().id(),
                retirement: None,
                wake_on_drop: None,
            }
        }
        fn owner(&self) {
            assert_eq!(self.thread, std::thread::current().id());
        }
    }
    impl Drop for LocalBuffer {
        fn drop(&mut self) {
            self.owner();
            if let Some(probe) = &self.retirement {
                probe.record();
            }
            self.dropped.set(self.dropped.get() + 1);
            if let Some(wake) = self.wake_on_drop.take() {
                wake.wake();
            }
        }
    }
    unsafe impl IoBuf for LocalBuffer {
        fn read_ptr(&self) -> *const u8 {
            self.owner();
            self.bytes.as_ptr()
        }
        fn bytes_init(&self) -> usize {
            self.owner();
            self.bytes.len()
        }
    }
    unsafe impl IoBufMut for LocalBuffer {
        fn write_ptr(&mut self) -> *mut u8 {
            self.owner();
            self.bytes.as_mut_ptr()
        }
        fn bytes_total(&mut self) -> usize {
            self.owner();
            self.bytes.capacity()
        }
        unsafe fn set_init(&mut self, count: usize) {
            self.owner();
            unsafe { self.bytes.set_init(count) };
        }
    }
    fn shutdown(driver: &Rc<RefCell<Uring>>) {
        let wakers = driver.borrow_mut().shutdown().unwrap();
        let retired = driver.borrow_mut().take_retired();
        drop(retired);
        for waker in wakers {
            waker.wake();
        }
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_timeout_sqe_expires_or_yields_to_readiness() {
        use std::time::Duration;
        let mut ring = Uring::new(2).unwrap();
        let poller = Arc::new(polling::Poller::new().unwrap());
        let ready = Rc::new(Cell::new(false));
        ring.watch_poller(poller.clone(), ready.clone()).unwrap();
        ring.publish().unwrap();
        ring.submit(0).unwrap();

        // Exercise the no-EXT_ARG path even on a kernel providing EXT_ARG.
        let deadline = Instant::now() + Duration::from_millis(10);
        ring.wait_with_timeout_sqe(deadline).unwrap();
        ring.reap().unwrap();
        assert!(Instant::now() >= deadline);
        assert!(!ready.get());
        assert_eq!(ring.operations.len(), 1, "only the poll interest should remain");

        poller.notify().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        ring.wait_with_timeout_sqe(deadline).unwrap();
        ring.reap().unwrap();
        assert!(ready.get());
        ring.shutdown().unwrap();
        assert!(ring.is_drained());
        assert!(Instant::now() < deadline, "unused timeout delayed shutdown");
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_retirement_wake_prevents_idle_parking() {
        let fixture = Fixture::new();
        let mut runtime = crate::Runtime::builder()
            .backend(crate::Backend::IoUring)
            .task_budget(1)
            .build()
            .unwrap();
        runtime.block_on(async {
            // Force a driver turn to consume startup notifications. Only the
            // later retirement wake may release the pending idle driver wait.
            crate::yield_now().await;
            let driver = crate::driver::uring().unwrap();
            let pool = Pool::new([()]);
            let dropped = Rc::new(Cell::new(0));
            let wake = std::future::poll_fn(|cx| Poll::Ready(cx.waker().clone())).await;
            let mut buffer = LocalBuffer::new(&dropped);
            buffer.wake_on_drop = Some(wake);
            let mut operation = Box::pin(read(
                driver,
                fixture.file(),
                buffer,
                0,
                pool.acquire().await,
                Transfer::default(),
            ));
            std::future::poll_fn(|cx| {
                assert!(operation.as_mut().poll(cx).is_pending());
                Poll::Ready(())
            })
            .await;
            drop(operation);
            let mut watchdog = Box::pin(crate::time::sleep(std::time::Duration::from_millis(250)));
            std::future::poll_fn(|cx| {
                assert!(
                    watchdog.as_mut().poll(cx).is_pending(),
                    "driver parked despite a retirement wake"
                );
                if dropped.get() == 1 {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
            .await;
        });
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_queued_and_published_cancellation_keep_owners() {
        let fixture = Fixture::new();
        for publish in [false, true] {
            let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
            let pool = Pool::new([()]);
            let dropped = Rc::new(Cell::new(0));
            let permit = pool.acquire().now_or_never().unwrap();
            let mut read = Box::pin(read(
                driver.clone(),
                fixture.file(),
                LocalBuffer::new(&dropped),
                0,
                permit,
                Transfer::default(),
            ));
            assert!(read.as_mut().now_or_never().is_none());
            if publish {
                let mut inner = driver.borrow_mut();
                inner.publish().unwrap();
                inner.submit(0).unwrap();
            }
            drop(read);
            // Even if the kernel has already completed, disposal waits for its
            // target CQE to be consumed; abandonment cannot publish the slot early.
            assert_eq!(dropped.get(), 0);
            assert_eq!(pool.checked_out(), 1);
            shutdown(&driver);
            assert_eq!(dropped.get(), 1);
            assert_eq!(pool.checked_out(), 0);
            assert!(driver.borrow().operations.is_empty());
            assert_eq!(driver.borrow().cancels_in_flight, 0);
        }
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_short_read_and_error_return_original_buffer() {
        let fixture = Fixture::new();
        let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
        let pool = Pool::new([()]);
        let dropped = Rc::new(Cell::new(0));
        let buffer = LocalBuffer::new(&dropped);
        let pointer = buffer.bytes.as_ptr();
        let mut read = std::pin::pin!(read(
            driver.clone(),
            fixture.file(),
            buffer,
            0,
            pool.acquire().now_or_never().unwrap(),
            Transfer::default(),
        ));
        assert!(read.as_mut().now_or_never().is_none());
        {
            let mut inner = driver.borrow_mut();
            inner.publish().unwrap();
            inner.submit(1).unwrap();
        }
        let wakers = driver.borrow_mut().turn(RingWait::No).unwrap();
        let retired = driver.borrow_mut().take_retired();
        drop(retired);
        for waker in wakers {
            waker.wake();
        }
        let (result, buffer) = read.as_mut().now_or_never().unwrap();
        assert_eq!(result.unwrap(), 4);
        assert_eq!(buffer.bytes.as_ptr(), pointer);
        assert_eq!(buffer.bytes, [b'a', b'b', b'c', b'd', 9, 9, 9, 9]);
        let mut write = std::pin::pin!(write(
            driver.clone(),
            fixture.file(),
            buffer,
            0,
            pool.acquire().now_or_never().unwrap(),
            Transfer::default(),
        ));
        assert!(write.as_mut().now_or_never().is_none());
        {
            let mut inner = driver.borrow_mut();
            inner.publish().unwrap();
            inner.submit(1).unwrap();
        }
        let wakers = driver.borrow_mut().turn(RingWait::No).unwrap();
        let retired = driver.borrow_mut().take_retired();
        drop(retired);
        for waker in wakers {
            waker.wake();
        }
        let (result, buffer) = write.as_mut().now_or_never().unwrap();
        assert!(result.is_err()); // The descriptor is read-only.
        assert_eq!(buffer.bytes.as_ptr(), pointer);
        drop(buffer);
        assert_eq!(dropped.get(), 1);
        shutdown(&driver);
    }

    fn submit_error_then_real_read(errno: i32, fatal: bool) {
        let fixture = Fixture::new();
        let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
        let pool = Pool::new([()]);
        let dropped = Rc::new(Cell::new(0));
        let buffer = LocalBuffer::new(&dropped);
        let pointer = buffer.bytes.as_ptr();
        let file = fixture.file();
        let fd = file.as_raw_fd();
        let file_owner = Arc::downgrade(&file);
        let mut read = std::pin::pin!(read(
            driver.clone(),
            file,
            buffer,
            0,
            pool.acquire().now_or_never().unwrap(),
            Transfer::default(),
        ));
        assert!(read.as_mut().now_or_never().is_none());
        let id = *driver.borrow().queued.front().unwrap();
        let (result, failure, retained, still_needs_enter) = {
            let mut inner = driver.borrow_mut();
            inner.submit_error = Some(errno);
            let result = inner.turn(RingWait::No);
            // Capture ownership while the fatal state is still set. Reset only
            // this injected state so the original published SQE can complete,
            // and an assertion failure does not deliberately leak a live ring.
            let retained = inner.operations.len() == 1
                && inner.operations.get(&id).is_some_and(|pending| pending.published)
                && inner.queued.is_empty()
                && inner.next_id == id + 1
                && inner.submit_error.is_none()
                && dropped.get() == 0
                && pool.checked_out() == 1
                && file_owner.strong_count() == 1
                && file_owner.upgrade().is_some_and(|file| file.as_raw_fd() == fd);
            let still_needs_enter = inner.needs_turn();
            let failure = inner.failed.take();
            (result, failure, retained, still_needs_enter)
        };
        assert!(retained);
        assert!(still_needs_enter);
        assert_eq!(failure.is_some(), fatal);
        if fatal {
            assert_eq!(result.unwrap_err().raw_os_error(), Some(errno));
        } else {
            assert!(result.unwrap().is_empty());
        }
        // Recovery must submit the already-published request, preserving its ID,
        // descriptor and buffer, rather than replacing it with a fresh read.
        assert_eq!(driver.borrow().operations.keys().copied().collect::<Vec<_>>(), [id]);
        driver.borrow_mut().submit(1).unwrap();
        let wakers = driver.borrow_mut().turn(RingWait::No).unwrap();
        let retired = driver.borrow_mut().take_retired();
        drop(retired);
        for waker in wakers {
            waker.wake();
        }
        assert!(driver.borrow().operations.is_empty());
        assert_eq!(driver.borrow().next_id, id + 1);
        assert!(file_owner.upgrade().is_none());
        assert_eq!(pool.checked_out(), 0);
        assert_eq!(dropped.get(), 0);
        let (result, buffer) = read.as_mut().now_or_never().unwrap();
        assert_eq!(result.unwrap(), 4);
        assert_eq!(buffer.bytes.as_ptr(), pointer);
        assert_eq!(buffer.bytes, [b'a', b'b', b'c', b'd', 9, 9, 9, 9]);
        drop(buffer);
        assert_eq!(dropped.get(), 1);
        shutdown(&driver);
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_transient_submit_error_retains_original_request() {
        submit_error_then_real_read(libc::EAGAIN, false);
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_fatal_submit_error_retains_original_request_until_test_recovery() {
        submit_error_then_real_read(libc::EIO, true);
    }

    struct PanicWake(AtomicUsize);
    impl Wake for PanicWake {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
            panic!("native completion waker panic");
        }
    }

    struct PendingAtUnwind {
        driver: Rc<RefCell<Uring>>,
        id: u64,
        buffer_drops: Rc<Cell<usize>>,
        observed: Rc<Cell<bool>>,
    }
    impl Drop for PendingAtUnwind {
        fn drop(&mut self) {
            let retained = self
                .driver
                .try_borrow()
                .is_ok_and(|driver| driver.operations.get(&self.id).is_some_and(|pending| pending.published));
            self.observed.set(retained && self.buffer_drops.get() == 0);
        }
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_panicking_completion_waker_drains_pending_read_before_buffer_drop() {
        let fixture = Fixture::new();
        let (reader, writer) = UnixStream::pair().unwrap();
        let fd: OwnedFd = reader.into();
        let file = Arc::new(std::fs::File::from(fd));
        let file_owner = Arc::downgrade(&file);
        let pool = Pool::new([(), ()]);
        let pending_drops = Rc::new(Cell::new(0));
        let trigger_drops = Rc::new(Cell::new(0));
        let target = Rc::new(Cell::new(0));
        let retained_at_unwind = Rc::new(Cell::new(false));
        let retired_at_drop = Rc::new(Cell::new(None));
        let panic_wake = Arc::new(PanicWake(AtomicUsize::new(0)));
        let mut observed_driver = None;
        let mut runtime = crate::Runtime::builder()
            .backend(crate::Backend::IoUring)
            .build()
            .unwrap();
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runtime.block_on(async {
                let driver = crate::driver::uring().unwrap();
                observed_driver = Some(driver.clone());
                let mut buffer = LocalBuffer::new(&pending_drops);
                buffer.retirement = Some(RetirementProbe {
                    driver: Rc::downgrade(&driver),
                    id: target.clone(),
                    observed: retired_at_drop.clone(),
                });
                let mut waiting = Box::pin(read(
                    driver.clone(),
                    file,
                    buffer,
                    0,
                    pool.acquire().now_or_never().unwrap(),
                    Transfer::default(),
                ));
                assert!(waiting.as_mut().now_or_never().is_none());
                let id = *driver.borrow().queued.back().unwrap();
                target.set(id);
                {
                    let mut inner = driver.borrow_mut();
                    inner.publish().unwrap();
                    inner.submit(0).unwrap();
                    inner.reap().unwrap();
                    assert!(inner.operations.get(&id).is_some_and(|pending| pending.published));
                }
                // The peer remains open without supplying bytes, so this read
                // must survive the root future's unwind and require cancellation.
                let observe_unwind = PendingAtUnwind {
                    driver: driver.clone(),
                    id,
                    buffer_drops: pending_drops.clone(),
                    observed: retained_at_unwind.clone(),
                };
                let mut trigger = Box::pin(read(
                    driver,
                    fixture.file(),
                    LocalBuffer::new(&trigger_drops),
                    0,
                    pool.acquire().now_or_never().unwrap(),
                    Transfer::default(),
                ));
                let waker = Waker::from(panic_wake.clone());
                assert!(trigger.as_mut().poll(&mut Context::from_waker(&waker)).is_pending());
                std::future::pending::<()>().await;
                drop((waiting, trigger, observe_unwind));
            });
        }));
        let panic = outcome.expect_err("completion waker must unwind through Runtime::block_on");
        assert_eq!(panic.downcast_ref::<&str>(), Some(&"native completion waker panic"));
        assert_eq!(panic_wake.0.load(Ordering::Relaxed), 1);
        assert!(retained_at_unwind.get());
        assert_eq!(retired_at_drop.get(), Some(true));
        assert_eq!(pending_drops.get(), 1);
        assert_eq!(trigger_drops.get(), 1);
        assert_eq!(pool.checked_out(), 0);
        assert!(file_owner.upgrade().is_none());
        let driver = observed_driver.unwrap();
        assert!(driver.borrow().operations.is_empty());
        assert_eq!(driver.borrow().cancels_in_flight, 0);
        drop(writer);
    }

    #[test]
    #[ignore = "requires io_uring; execute the native lifecycle suite explicitly"]
    fn native_shutdown_under_submission_pressure_reclaims_every_owner() {
        let fixture = Fixture::new();
        let driver = Rc::new(RefCell::new(Uring::new(2).unwrap()));
        let pool = Pool::new((0..64).map(|_| ()));
        let dropped = Rc::new(Cell::new(0));
        let mut reads = (0..64)
            .map(|_| {
                let permit = pool.acquire().now_or_never().unwrap();
                Box::pin(read(
                    driver.clone(),
                    fixture.file(),
                    LocalBuffer::new(&dropped),
                    0,
                    permit,
                    Transfer::default(),
                ))
            })
            .collect::<Vec<_>>();
        for read in &mut reads {
            assert!(read.as_mut().now_or_never().is_none());
        }
        {
            let mut inner = driver.borrow_mut();
            inner.publish().unwrap();
            inner.submit(0).unwrap();
            assert!(!inner.queued.is_empty());
        }
        drop(reads);
        assert_eq!(dropped.get(), 0);
        assert_eq!(pool.checked_out(), 64);
        shutdown(&driver);
        assert_eq!(dropped.get(), 64);
        assert_eq!(pool.checked_out(), 0);
        assert_eq!(driver.borrow().cancels_in_flight, 0);
    }
}
