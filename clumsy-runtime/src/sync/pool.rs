use crate::sync::{
    LocalSemaphore,
    OwnedPermit,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    ops::{
        Deref,
        DerefMut,
    },
    rc::Rc,
};

/// Shared slots bounded by a local semaphore. A lease returns its slot
/// before releasing its permit, so an awakened acquisition can obtain a slot.
/// Owned leases can follow submitted I/O after the caller drops its future.
pub(crate) struct Pool<T> {
    inner: Rc<Inner<T>>,
}
struct Inner<T> {
    capacity: usize,
    free: RefCell<Vec<T>>,
    semaphore: LocalSemaphore,
    peak: Cell<usize>,
}
impl<T> Pool<T> {
    pub(crate) fn new(values: impl IntoIterator<Item = T>) -> Self {
        let free = values.into_iter().collect::<Vec<_>>();
        Self {
            inner: Rc::new(Inner {
                capacity: free.len(),
                semaphore: LocalSemaphore::new(free.len()),
                free: RefCell::new(free),
                peak: Cell::new(0),
            }),
        }
    }
    pub(crate) fn len(&self) -> usize {
        self.inner.capacity
    }
    pub(crate) fn checked_out(&self) -> usize {
        self.len() - self.inner.free.borrow().len()
    }
    pub(crate) fn peak_checked_out(&self) -> usize {
        self.inner.peak.get()
    }
    fn take(&self, permit: OwnedPermit) -> Lease<T> {
        let value = self
            .inner
            .free
            .borrow_mut()
            .pop()
            .expect("a semaphore permit reserves a free slot");
        self.inner.peak.set(self.inner.peak.get().max(self.checked_out()));
        Lease {
            value: Some(value),
            _permit: permit,
            inner: self.inner.clone(),
        }
    }
    pub(crate) fn try_acquire(&self) -> Option<Lease<T>> {
        self.inner.semaphore.try_acquire().map(|permit| self.take(permit))
    }
    pub(crate) async fn acquire(&self) -> Lease<T> {
        let permit = self.inner.semaphore.acquire().await;
        self.take(permit)
    }
}

pub(crate) struct Lease<T> {
    value: Option<T>,
    _permit: OwnedPermit,
    inner: Rc<Inner<T>>,
}
impl<T> Deref for Lease<T> {
    type Target = T;
    fn deref(&self) -> &T {
        self.value.as_ref().unwrap()
    }
}
impl<T> DerefMut for Lease<T> {
    fn deref_mut(&mut self) -> &mut T {
        self.value.as_mut().unwrap()
    }
}
impl<T> Drop for Lease<T> {
    fn drop(&mut self) {
        self.inner.free.borrow_mut().push(self.value.take().unwrap());
        // Fields drop after this body: publish the slot before _permit wakes a waiter.
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::FutureExt;

    #[test]
    fn leases_return_slots_and_outlive_the_pool() {
        let owner = Rc::new(());
        let pool = Pool::new([(1, owner.clone()), (2, owner.clone())]);
        assert_eq!(pool.len(), 2);
        let first = pool.acquire().now_or_never().unwrap();
        let mut second = pool.acquire().now_or_never().unwrap();
        assert_ne!(first.0, second.0);
        let mut waiting = Box::pin(pool.acquire());
        assert!(waiting.as_mut().now_or_never().is_none());
        second.0 = 3;
        drop(second);
        let second = waiting.now_or_never().unwrap();
        assert_eq!(second.0, 3);
        drop(pool);
        assert_eq!(Rc::strong_count(&owner), 3);
        drop(first);
        assert_eq!(Rc::strong_count(&owner), 3);
        drop(second);
        assert_eq!(Rc::strong_count(&owner), 1);
    }
}
