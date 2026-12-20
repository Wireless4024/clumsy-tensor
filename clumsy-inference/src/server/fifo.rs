//! Bounded, cancellation-safe ownership order for logical inference transactions.
//! A ticket lives in Admission, so native cleanup keeps its place after HTTP drops.
use super::*;

pub(super) struct Queue {
    capacity: usize,
    entries: RefCell<VecDeque<Rc<Entry>>>,
    changed: Rc<Notify>,
}
struct Entry {
    acquired: Cell<bool>,
    // Unknown bodies, CPU, and transactions which can change residency fence all GPUs.
    gpu: Cell<Option<DeviceSelector>>,
}
pub(super) struct Ticket {
    queue: Rc<Queue>,
    entry: Rc<Entry>,
}
impl Queue {
    pub fn new(capacity: usize, changed: Rc<Notify>) -> Rc<Self> {
        Rc::new(Self {
            capacity,
            entries: RefCell::new(VecDeque::new()),
            changed,
        })
    }
    pub fn enqueue(self: &Rc<Self>) -> Result<Rc<Ticket>, ApiError> {
        let mut entries = self.entries.borrow_mut();
        if entries.len() >= self.capacity {
            return Err(ApiError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "server_busy",
                "the inference queue is full",
            ));
        }
        let entry = Rc::new(Entry {
            acquired: Cell::new(false),
            gpu: Cell::new(None),
        });
        entries.push_back(entry.clone());
        drop(entries);
        self.changed.notify_waiters();
        Ok(Rc::new(Ticket {
            queue: self.clone(),
            entry,
        }))
    }
    pub fn is_idle(&self) -> bool {
        self.entries.borrow().is_empty()
    }
    pub fn status(&self) -> Value {
        let entries = self.entries.borrow();
        let active = entries.iter().filter(|entry| entry.acquired.get()).count();
        json!({"policy":"fifo", "active":active != 0, "waiting":entries.len() - active, "capacity":self.capacity})
    }
}
impl Ticket {
    pub fn narrow(&self, device: DeviceSelector) {
        if device != DeviceSelector::Cpu {
            assert!(!self.entry.acquired.get() && self.entry.gpu.get().is_none());
            self.entry.gpu.set(Some(device));
            self.queue.changed.notify_waiters();
        }
    }
    // Include earlier waiters, not just current owners: neither a slow upload
    // nor cancellation of the current owner may change same-device order.
    fn can_pass(&self, allows: impl Fn(DeviceSelector) -> bool) -> bool {
        self.queue
            .entries
            .borrow()
            .iter()
            .take_while(|entry| !Rc::ptr_eq(entry, &self.entry))
            .all(|entry| entry.gpu.get().is_some_and(&allows))
    }
    pub fn is_head(&self) -> bool {
        let gpu = self.entry.gpu.get();
        self.can_pass(|earlier| gpu.is_some_and(|device| device != earlier))
    }
    /// Earlier exclusive work can release or replace the worker. Resolve its
    /// actual placement only after that work (including cleanup) has left.
    pub async fn wait_for_placement(&self) {
        loop {
            let changed = self.queue.changed.notified();
            if self.can_pass(|_| true) {
                return;
            }
            changed.await;
        }
    }
    pub async fn wait(&self) {
        loop {
            let changed = self.queue.changed.notified();
            if self.is_head() {
                if !self.entry.acquired.replace(true) {
                    self.queue.changed.notify_waiters();
                }
                return;
            }
            changed.await;
        }
    }
}
impl Drop for Ticket {
    fn drop(&mut self) {
        let mut entries = self.queue.entries.borrow_mut();
        let index = entries
            .iter()
            .position(|entry| Rc::ptr_eq(entry, &self.entry))
            .expect("live FIFO ticket");
        entries.remove(index);
        drop(entries);
        self.queue.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[clumsy_compute_macros::test]
    async fn gpu_fifo_respects_waiters_barriers_and_cleanup_without_blocking_another_gpu() -> Result<()> {
        let queue = Queue::new(4, Rc::new(Notify::new()));
        let upload = queue.enqueue()?;
        let cuda = queue.enqueue()?;
        let hip = queue.enqueue()?;
        hip.narrow(DeviceSelector::Hip(0));
        assert!(cuda.wait_for_placement().now_or_never().is_none());
        assert!(hip.wait().now_or_never().is_none());
        upload.narrow(DeviceSelector::Cuda(0));
        cuda.wait_for_placement().await;
        cuda.narrow(DeviceSelector::Cuda(0));
        assert!(cuda.wait().now_or_never().is_none());
        hip.wait().now_or_never().expect("independent of both CUDA tickets");
        upload.wait().await;
        let barrier = queue.enqueue()?;
        assert!(queue.enqueue().is_err());
        assert_eq!(queue.status()["waiting"], 2);
        let cleanup = upload.clone();
        drop(upload);
        assert!(cuda.wait().now_or_never().is_none());
        drop(cleanup);
        cuda.wait().now_or_never().expect("CUDA cleanup complete");
        drop(hip);
        let retry = queue.enqueue()?;
        retry.narrow(DeviceSelector::Hip(0));
        assert!(barrier.wait().now_or_never().is_none());
        assert!(retry.wait().now_or_never().is_none());
        drop(barrier);
        retry
            .wait()
            .now_or_never()
            .expect("cancelled barrier no longer fences HIP");
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn fifo_follows_enqueue_order_and_last_cleanup_owner() -> Result<()> {
        let queue = Queue::new(3, Rc::new(Notify::new()));
        let first = queue.enqueue()?;
        let second = queue.enqueue()?;
        let third = queue.enqueue()?;
        assert!(third.wait().now_or_never().is_none());
        assert!(second.wait().now_or_never().is_none());
        first.wait().await;
        assert_eq!(queue.status()["waiting"], 2);
        let cleanup = first.clone();
        drop(first);
        assert!(second.wait().now_or_never().is_none());
        drop(cleanup);
        second.wait().await;
        assert!(third.wait().now_or_never().is_none());
        drop(second);
        third.wait().await;
        drop(third);
        assert!(queue.is_idle());
        Ok(())
    }
    #[clumsy_compute_macros::test]
    async fn cancelled_waiters_and_unpolled_head_restore_capacity() -> Result<()> {
        let queue = Queue::new(2, Rc::new(Notify::new()));
        let first = queue.enqueue()?;
        let cancelled = queue.enqueue()?;
        assert!(queue.enqueue().is_err());
        assert!(cancelled.wait().now_or_never().is_none());
        drop(cancelled);
        let next = queue.enqueue()?;
        drop(first);
        next.wait().await;
        drop(next);
        assert!(queue.is_idle());
        Ok(())
    }
}
