use super::{
    Direction,
    abi::fi_context,
    native::{
        Completion,
        Native,
        memory::Payload,
    },
};
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    driver::Registration,
};
use futures_channel::oneshot;
use std::{
    cell::{
        Cell,
        OnceCell,
        RefCell,
    },
    collections::HashMap,
    io,
    mem,
    rc::Rc,
    task::{
        Context,
        Poll,
        Waker,
    },
};
struct Op {
    _context: Box<fi_context>,
    buffer: Rc<dyn std::any::Any>,
    tx: oneshot::Sender<Completion>,
}
/// An operation that the provider holds. Dropping it asks the provider to cancel, which releases nothing by
/// itself: the queue keeps the buffer until the provider reports the operation's end or the endpoint closes.
pub(super) struct Posted<'a, B> {
    pending: Cancel<'a>,
    buffer: Rc<B>,
}
struct Cancel<'a> {
    queue: &'a CompletionQueue,
    id: usize,
    rx: oneshot::Receiver<Completion>,
}
impl Drop for Cancel<'_> {
    fn drop(&mut self) {
        // A completed context's address can be reused before its future is polled again.
        if let Some(op) = self.queue.ops.borrow().get(&self.id)
            && op.tx.is_connected_to(&self.rx)
        {
            self.queue.native.borrow().cancel(self.id)
        }
    }
}
impl<B> Posted<'_, B> {
    /// Wait for the operation's end, and take the buffer back with it.
    pub(super) async fn done(self) -> (Completion, B) {
        let Self { mut pending, buffer } = self;
        let result = (&mut pending.rx).await.unwrap_or_else(|_| pending.queue.over().into());
        // A failed provider close without a CQ event is not a release barrier.
        // The retained reference prevents even an error return from aliasing it.
        let buffer = Rc::into_inner(buffer).expect("OFI failed to release the submitted buffer on shutdown");
        (result, buffer)
    }
}
/// The table, not the awaiting task, owns every submitted context and byte allocation.
/// Closing the endpoint is the final discard barrier when a peer/session disappears.
pub(crate) struct CompletionQueue {
    reg: Registration,
    wait: Cell<Option<u64>>,
    writable: Cell<Option<u64>>,
    pub(super) native: RefCell<Native>,
    ops: RefCell<HashMap<usize, Op>>,
    armed: RefCell<Option<Waker>>,
    /// Why the queue stopped. The first cause stays, and it is the error of every operation from then on.
    stopped: OnceCell<Box<str>>,
}
impl CompletionQueue {
    pub(super) fn info(&self) -> super::OfiInfo {
        self.native.borrow().info.clone()
    }
    pub(super) fn new(n: Native) -> io::Result<Rc<Self>> {
        let reg = unsafe { Registration::new(n.fd)? };
        let q = Rc::new(Self {
            reg,
            wait: Cell::new(None),
            writable: Cell::new(None),
            native: RefCell::new(n),
            ops: RefCell::default(),
            armed: RefCell::default(),
            stopped: OnceCell::new(),
        });
        q.reg.watch_fabric(Rc::downgrade(&q));
        Ok(q)
    }
    /// The error of an operation the queue carries no more: why it stopped. Only a queue that stops lets go of
    /// an operation without the provider's answer, and it records the cause first.
    pub(super) fn over(&self) -> io::Error {
        io::Error::other(self.stopped.get().map_or("tagged fabric stopped", |cause| &**cause))
    }
    fn progress(&self) -> io::Result<()> {
        for _ in 0..256 {
            let event = self.native.borrow().next()?;
            let Some((id, r)) = event else {
                break;
            };
            let op = self
                .ops
                .borrow_mut()
                .remove(&id)
                .ok_or_else(|| io::Error::other("unexpected OFI completion context"))?;
            // Release the provider's lease before waking the typed owner.
            drop(op.buffer);
            let _ = op.tx.send(r);
        }
        Ok(())
    }
    pub(crate) fn prepare_wait(&self) -> bool {
        if self.stopped.get().is_some() || self.armed.borrow().is_none() {
            return true;
        }
        let r = self.native.borrow().prepare_wait();
        match r {
            Ok(true) => true,
            Ok(false) => {
                if let Some(w) = self.armed.borrow_mut().take() {
                    w.wake()
                }
                false
            }
            Err(error) => {
                self.stop(format!("tagged fabric stopped: {error}"));
                false
            }
        }
    }
    fn poll_events(&self, cx: &mut Context<'_>) -> Poll<()> {
        if self.stopped.get().is_some() {
            return Poll::Ready(());
        }
        let turned = self
            .progress()
            .and_then(|()| self.reg.register_read(cx, &self.wait))
            .and_then(|()| self.reg.register_write(cx, &self.writable));
        if let Err(error) = turned {
            self.stop(format!("tagged fabric stopped: {error}"));
            return Poll::Ready(());
        }
        self.armed.replace(Some(cx.waker().clone()));
        Poll::Pending
    }
    pub(super) fn run(self: Rc<Self>) -> impl Future<Output = ()> {
        struct Session(Rc<CompletionQueue>);
        impl Drop for Session {
            fn drop(&mut self) {
                self.0.stop("tagged fabric events stopped")
            }
        }
        let session = Session(self);
        async move {
            std::future::poll_fn(|cx| session.0.poll_events(cx)).await;
            drop(session);
        }
    }
    pub(super) async fn send<B: IoBuf>(&self, tag: u16, buffer: B) -> BufResult<(), B> {
        let buffer = Rc::new(buffer);
        let ptr = buffer.read_ptr().cast_mut();
        let len = buffer.bytes_init();
        // SAFETY: FI sends only read the stable initialized prefix.
        let (event, buffer) = unsafe {
            self.transfer(tag, buffer, Payload::host(ptr, len, Direction::Send))
                .await
        };
        (event.result, buffer)
    }
    pub(super) async fn recv<B: IoBufMut>(
        &self,
        tag: u16,
        buffer: B,
        cap: usize,
        completed: &mut usize,
    ) -> BufResult<usize, B> {
        let (event, buffer) = match self.post_recv(tag, buffer, cap).await {
            Ok(posted) => posted.done().await,
            Err(refused) => refused,
        };
        (event.received(cap, completed), buffer)
    }
    /// Post a receive of at most `cap` bytes into `buffer`, which has room for them, and return once the provider
    /// holds it: a message that is sent from then on finds it waiting.
    pub(super) async fn post_recv<B: IoBufMut>(
        &self,
        tag: u16,
        buffer: B,
        cap: usize,
    ) -> Result<Posted<'_, B>, (Completion, B)> {
        let mut buffer = Rc::new(buffer);
        let ptr = Rc::get_mut(&mut buffer).unwrap().write_ptr();
        // SAFETY: every caller bounds cap by bytes_total; neither Rc owner
        // accesses the allocation between submission and terminal completion.
        unsafe {
            self.post(tag, buffer, Payload::host(ptr, cap, Direction::Receive))
                .await
        }
    }
    // The submitted range must belong to buffer and be readable for sends or
    // exclusively writable for receives. Never hand that range back on cancel.
    pub(super) async unsafe fn transfer<B: 'static>(
        &self,
        tag: u16,
        buffer: Rc<B>,
        payload: Payload,
    ) -> (Completion, B) {
        // SAFETY: the caller keeps to the contract, which is the one of `post`.
        match unsafe { self.post(tag, buffer, payload).await } {
            Ok(posted) => posted.done().await,
            Err(refused) => refused,
        }
    }
    /// Hand `payload` to the provider under `tag`, and return once the provider holds it. The contract for the
    /// submitted range is [`transfer`](Self::transfer)'s.
    pub(super) async unsafe fn post<B: 'static>(
        &self,
        tag: u16,
        buffer: Rc<B>,
        payload: Payload,
    ) -> Result<Posted<'_, B>, (Completion, B)> {
        let mut context = Box::new(unsafe { mem::zeroed::<fi_context>() });
        let id = (&raw mut *context) as usize;
        let (tx, rx) = oneshot::channel();
        loop {
            if self.stopped.get().is_some() {
                return Err((self.over().into(), Rc::into_inner(buffer).unwrap()));
            }
            // SAFETY: the table retains the context and a separate strong
            // reference to the same allocation even if the future disappears.
            let posted = unsafe { self.native.borrow().post(tag, &payload, &mut *context) };
            let progress = match posted {
                Ok(true) => break,
                Ok(false) => self.progress(),
                Err(error) => Err(error),
            };
            if let Err(error) = progress {
                return Err((error.into(), Rc::into_inner(buffer).unwrap()));
            }
            crate::yield_now().await;
        }
        self.ops.borrow_mut().insert(
            id,
            Op {
                _context: context,
                buffer: buffer.clone(),
                tx,
            },
        );
        Ok(Posted {
            pending: Cancel { queue: self, id, rx },
            buffer,
        })
    }
    /// Stop the queue for `cause`, unless it has stopped: the first cause is the one that stays. It is the error
    /// of every operation that comes after, and of each one the queue held once the endpoint has closed and let
    /// go of its buffer.
    pub(super) fn stop(&self, cause: impl Into<Box<str>>) {
        // A later cause is not even made into text.
        if self.stopped.get().is_some() {
            return;
        }
        let _ = self.stopped.set(cause.into());
        self.reg.clear_read(&self.wait);
        self.reg.clear_write(&self.writable);
        let ops = self.ops.take();
        if self.native.borrow_mut().stop() {
            drop(ops);
        } else {
            // No completion proof: keep provider-writable storage pinned on close failure.
            for (_, op) in ops {
                let Op { _context, buffer, tx } = op;
                mem::forget((_context, buffer));
                drop(tx)
            }
        }
        if let Some(w) = self.armed.borrow_mut().take() {
            w.wake()
        }
    }
}
impl Drop for CompletionQueue {
    fn drop(&mut self) {
        self.stop("tagged queue dropped")
    }
}
