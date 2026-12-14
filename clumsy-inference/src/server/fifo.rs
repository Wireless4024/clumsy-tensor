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
    changed: Notify,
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
            changed: Notify::new(),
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
        let active = entries.front().is_some_and(|entry| entry.acquired.get());
        json!({"policy":"fifo", "active":active, "waiting":entries.len() - usize::from(active), "capacity":self.capacity})
    }
}
impl Ticket {
    pub fn is_head(&self) -> bool {
        self.queue
            .entries
            .borrow()
            .front()
            .is_some_and(|entry| Rc::ptr_eq(entry, &self.entry))
    }
    pub async fn wait(&self) {
        loop {
            let changed = self.entry.changed.notified();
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
        let next = (index == 0).then(|| entries.front().cloned()).flatten();
        drop(entries);
        if let Some(next) = next {
            next.changed.notify_waiters();
        }
        self.queue.changed.notify_waiters();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
