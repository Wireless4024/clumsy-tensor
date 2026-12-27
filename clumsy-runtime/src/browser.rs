use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
    task::{
        ArcWake,
        waker_ref,
    },
};
use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            Ordering,
        },
    },
    task::{
        Context,
        Poll,
    },
};

/// A local Clumsy session driven by a JavaScript worker's event loop.
///
/// Keep this on the worker that owns the WASM instance. Only the notification
/// crosses into JavaScript; the future, local tasks and cleanup stay in Rust.
/// Dropping the task cancels the session as for [`crate::nested`].
pub struct BrowserTask<T> {
    session: Option<LocalBoxFuture<'static, T>>,
    notify: Arc<Notify>,
}

struct Notify {
    post: extern "C" fn(),
    queued: AtomicBool,
}

impl ArcWake for Notify {
    fn wake_by_ref(this: &Arc<Self>) {
        if !this.queued.swap(true, Ordering::AcqRel) {
            (this.post)();
        }
    }
}

impl<T> BrowserTask<T> {
    /// Queue the first turn. `post` must enqueue a **later** call to [`Self::turn`],
    /// never call it inline. Use a browser task (e.g. `MessageChannel`), not a
    /// chain of microtasks that can starve messages and timers.
    /// With a shared-memory Rayon pool, `post` can run on a compute worker;
    /// route its notification to the worker that owns this task.
    pub fn start(future: impl Future<Output = T> + 'static, post: extern "C" fn()) -> Self {
        let notify = Arc::new(Notify {
            post,
            queued: AtomicBool::new(false),
        });
        Notify::wake_by_ref(&notify);
        Self {
            session: Some(crate::nested(future).boxed_local()),
            notify,
        }
    }

    /// Run at most one scheduler batch. Returns the result once, after cleanup.
    /// On `None`, wait for `post`; an idle session does not request more turns.
    pub fn turn(&mut self) -> Option<T> {
        let session = self.session.as_mut()?;
        // Consume the notification before polling so a wake during this batch
        // can queue the next one. Ignore redundant or late messages.
        if !self.notify.queued.swap(false, Ordering::AcqRel) {
            return None;
        }
        let waker = waker_ref(&self.notify);
        let Poll::Ready(value) = session.as_mut().poll(&mut Context::from_waker(&waker)) else {
            return None;
        };
        self.session = None;
        Some(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        rc::Rc,
        sync::atomic::AtomicUsize,
    };

    #[test]
    fn coalesces_turns_and_returns_local_output_once() {
        static POSTS: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn post() {
            POSTS.fetch_add(1, Ordering::Relaxed);
        }

        let value = Rc::new(42);
        let mut task = BrowserTask::start(async move { value }, post);
        Notify::wake_by_ref(&task.notify);
        assert_eq!(POSTS.load(Ordering::Relaxed), 1);
        assert_eq!(*task.turn().unwrap(), 42);
        assert_eq!(task.turn(), None);
    }
}
