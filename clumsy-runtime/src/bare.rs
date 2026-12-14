//! Synchronous polling without installing a runtime context.
use std::{
    future::Future,
    pin::pin,
    sync::{
        Arc,
        Condvar,
        Mutex,
    },
    task::{
        Context,
        Poll,
        Wake,
        Waker,
    },
};

#[derive(Default)]
struct Signal {
    notified: Mutex<bool>,
    changed: Condvar,
}
impl Signal {
    fn notify(&self) {
        *self.notified.lock().unwrap() = true;
        self.changed.notify_one();
    }

    fn wait(&self) {
        let mut notified = self.notified.lock().unwrap();
        while !*notified {
            notified = self.changed.wait(notified).unwrap();
        }
        *notified = false;
    }
}
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.notify();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.notify();
    }
}

/// Block on one future without creating an I/O driver, scheduler or helper thread.
///
/// The future and its destructor stay on the calling thread; borrowed and
/// `!Send` futures are supported. Pending work sleeps until its waker is called.
/// Each invocation has its own wake signal, including reentrant calls.
///
/// This does not enter, replace or drive an enclosing Clumsy or Tokio runtime.
/// Existing task-local context and teardown registration remain with their
/// enclosing invocation; this helper creates no cleanup registry of its own.
/// Outside a runtime, native owners retain their final-drop cleanup obligations.
///
/// Use this for synchronous initialization with independently progressing
/// futures. Waiting for a task, timer or I/O that needs the blocked outer
/// executor to run can deadlock. Use [`crate::block_on`] for a full runtime at
/// a synchronous boundary, or await [`crate::nested`] inside another executor.
///
/// ```
/// let value = std::rc::Rc::new(42);
/// let answer = clumsy_runtime::block_on_bare(async {
///     clumsy_runtime::yield_now().await;
///     *value
/// });
/// assert_eq!(answer, 42);
/// ```
pub fn block_on_bare<F: Future>(future: F) -> F::Output {
    let signal = Arc::new(Signal::default());
    let waker = Waker::from(signal.clone());
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        // Never hold the signal lock while polling user code or dropping its
        // future. Wakes during poll remain latched until the following wait.
        match future.as_mut().poll(&mut context) {
            Poll::Ready(output) => return output,
            Poll::Pending => signal.wait(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::{
            Cell,
            RefCell,
        },
        future::poll_fn,
        panic::{
            AssertUnwindSafe,
            catch_unwind,
        },
        rc::Rc,
        sync::{
            atomic::{
                AtomicBool,
                Ordering,
            },
            mpsc,
        },
        thread,
    };

    #[test]
    fn local_borrows_and_self_wakes_need_no_runtime() {
        assert!(crate::driver::teardown_registry().is_none());
        let value = Rc::new(42);
        let output = block_on_bare(async {
            crate::yield_now().await;
            assert!(crate::driver::teardown_registry().is_none());
            &value
        });
        assert!(std::ptr::eq(output, &value));
        assert!(crate::driver::teardown_registry().is_none());
    }

    #[test]
    fn worker_wakes_and_retained_wakers_are_safe() {
        let ready = Arc::new(AtomicBool::new(false));
        let completed = ready.clone();
        let (sender, receiver) = mpsc::channel::<Waker>();
        let worker = thread::spawn(move || {
            let waker = receiver.recv().unwrap();
            completed.store(true, Ordering::Release);
            waker.wake_by_ref();
            waker
        });
        let owner = thread::current().id();
        let mut sender = Some(sender);
        block_on_bare(poll_fn(|cx| {
            assert_eq!(thread::current().id(), owner);
            if ready.load(Ordering::Acquire) {
                return Poll::Ready(());
            }
            if let Some(sender) = sender.take() {
                sender.send(cx.waker().clone()).unwrap();
            }
            Poll::Pending
        }));
        // Late notifications own only their signal, never a borrowed future.
        let late = worker.join().unwrap();
        late.wake_by_ref();
        late.wake();
    }

    #[test]
    fn reentrant_calls_keep_independent_wake_signals() {
        let mut first = true;
        let value = block_on_bare(poll_fn(|cx| {
            if !first {
                return Poll::Ready(17);
            }
            first = false;
            let outer = cx.waker().clone();
            block_on_bare(async {
                crate::yield_now().await;
                outer.wake_by_ref();
                crate::yield_now().await;
            });
            Poll::Pending
        }));
        assert_eq!(value, 17);
    }

    async fn preserves_outer_context() {
        let registry = crate::driver::teardown_registry().unwrap();
        let progressed = Rc::new(Cell::new(false));
        let flag = progressed.clone();
        let mut task = None;
        block_on_bare(async {
            crate::yield_now().await;
            assert!(Rc::ptr_eq(&registry, &crate::driver::teardown_registry().unwrap()));
            task = Some(crate::spawn(async move { flag.set(true) }));
        });
        assert!(!progressed.get(), "bare polling does not run outer tasks");
        task.unwrap().await.unwrap();
        assert!(progressed.get());

        let dropped_on = Rc::new(RefCell::new(None));
        struct OnDrop(Rc<RefCell<Option<thread::ThreadId>>>);
        impl Drop for OnDrop {
            fn drop(&mut self) {
                *self.0.borrow_mut() = Some(thread::current().id());
            }
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            block_on_bare(async {
                let _local = OnDrop(dropped_on.clone());
                crate::yield_now().await;
                panic!("bare root panic");
            });
        }));
        assert!(result.is_err());
        assert_eq!(*dropped_on.borrow(), Some(thread::current().id()));
        assert!(Rc::ptr_eq(&registry, &crate::driver::teardown_registry().unwrap()));
        assert_eq!(crate::spawn(async { 23 }).await.unwrap(), 23);
        crate::time::sleep(std::time::Duration::from_millis(1)).await;
    }

    #[test]
    fn bare_calls_preserve_standalone_runtime_context() {
        crate::Runtime::builder()
            .backend(crate::Backend::Poll)
            .build()
            .unwrap()
            .block_on(preserves_outer_context());
        assert!(crate::driver::teardown_registry().is_none());
    }

    #[test]
    fn bare_calls_preserve_nested_tokio_context() {
        let tokio = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let mut runtime = crate::Runtime::builder().backend(crate::Backend::Poll).build().unwrap();
        tokio.block_on(async {
            runtime.nested(preserves_outer_context()).await;
            block_on_bare(crate::yield_now());
            assert_eq!(tokio::spawn(async { 29 }).await.unwrap(), 29);
            tokio::time::sleep(std::time::Duration::from_millis(1)).await;
        });
        assert!(crate::driver::teardown_registry().is_none());
    }
}
