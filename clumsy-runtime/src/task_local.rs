//! Future-scoped local state without a runtime or task registry.
//!
//! A scope owns its value across suspension and installs it only while polling
//! or dropping its inner future. Thread-local storage is only the active-context
//! lookup; it never retains a suspended scope's value between polls.
//! Directly awaited work sees the enclosing scope. There is no automatic
//! propagation to independently scheduled tasks: wrap their futures explicitly.
//! This follows synchronous polling, not executor task identity.
//!
//! ```
//! use std::cell::Cell;
//! use clumsy_runtime::{block_on, task_local};
//!
//! task_local! {
//!     static RECORDING: Cell<bool>;
//! }
//!
//! assert_eq!(RECORDING.try_with(Cell::get), None);
//! block_on(RECORDING.scope(Cell::new(true), async {
//!     assert!(RECORDING.with(Cell::get));
//!     RECORDING.scope(Cell::new(false), async {
//!         assert!(!RECORDING.with(Cell::get));
//!     }).await;
//!     assert!(RECORDING.with(Cell::get));
//! }));
//! assert_eq!(RECORDING.try_with(Cell::get), None);
//! ```

use std::{
    cell::RefCell,
    future::Future,
    pin::Pin,
    rc::Rc,
    task::{
        Context,
        Poll,
    },
    thread::LocalKey,
};

/// Declare static [`TaskLocal`] keys, with attributes and visibility as needed.
///
/// Keys have no default value. Each [`TaskLocal::scope`] or
/// [`TaskLocal::sync_scope`] supplies its own value; callers can use
/// [`TaskLocal::try_with`] for an owner-specific default outside a scope.
#[macro_export]
macro_rules! task_local {
    ($( $(#[$attr:meta])* $vis:vis static $name:ident: $ty:ty; )*) => {
        $(
            $(#[$attr])*
            $vis static $name: $crate::TaskLocal<$ty> = {
                ::std::thread_local! {
                    static VALUE: ::std::cell::RefCell<::std::option::Option<::std::rc::Rc<$ty>>> =
                        const { ::std::cell::RefCell::new(::std::option::Option::None) };
                }
                $crate::TaskLocal::__new(&VALUE)
            };
        )*
    };
}

/// A key for local execution context, declared with [`crate::task_local!`].
///
/// Values may contain `Rc`, `Cell` and `RefCell`. Scopes are local (`!Send` and
/// `!Sync`) regardless of the value's type and use no executor-specific APIs.
/// Access closures borrow the value, not the internal context slot, so nested
/// access and scopes are allowed. Interior-mutability borrow rules still apply
/// to the value itself.
pub struct TaskLocal<T: 'static> {
    inner: &'static LocalKey<RefCell<Option<Rc<T>>>>,
}

impl<T: 'static> TaskLocal<T> {
    #[doc(hidden)]
    pub const fn __new(inner: &'static LocalKey<RefCell<Option<Rc<T>>>>) -> Self {
        Self { inner }
    }

    /// Access the current value, or return `None` without calling `f` when no
    /// scope is active (including when the backing thread local is destroyed).
    ///
    /// A reference to the ambient value cannot escape the access closure.
    ///
    /// ```compile_fail
    /// clumsy_runtime::task_local! { static VALUE: String; }
    /// let borrowed: &String = VALUE.with(|value| value);
    /// ```
    pub fn try_with<R>(&self, f: impl FnOnce(&T) -> R) -> Option<R> {
        let value = self.inner.try_with(|slot| slot.borrow().clone()).ok().flatten()?;
        Some(f(&value))
    }

    /// Access the current value.
    ///
    /// # Panics
    ///
    /// Panics if no scope is active or the backing thread local is destroyed.
    #[track_caller]
    pub fn with<R>(&self, f: impl FnOnce(&T) -> R) -> R {
        self.try_with(f).expect("task-local value is not set")
    }

    /// Run a synchronous closure with `value`, restoring the enclosing context
    /// on return or unwind. Returning a future does not scope its later polls;
    /// use [`Self::scope`] for asynchronous work.
    pub fn sync_scope<R>(&self, value: T, f: impl FnOnce() -> R) -> R {
        self.with_value(Rc::new(value), f)
    }

    /// Wrap a future in its own context. Construction does not activate it.
    ///
    /// The value and its mutations survive `Pending`; the enclosing context is
    /// restored before every poll returns or unwinds. The inner future is also
    /// dropped under this context, on completion or cancellation, even if never
    /// polled. Returned values are not scope-bound after completion.
    ///
    /// Each scope owns an `Rc` value and a pinned boxed future. Neither the
    /// future nor its output needs to be `'static`, `Send` or `Sync`.
    pub fn scope<F: Future>(&'static self, value: T, future: F) -> impl Future<Output = F::Output> {
        Scope {
            key: self,
            value: Rc::new(value),
            future: Some(Box::pin(future)),
        }
    }

    fn with_value<R>(&self, value: Rc<T>, f: impl FnOnce() -> R) -> R {
        let previous = self.inner.with(|slot| slot.replace(Some(value)));
        let _restore = Restore {
            inner: self.inner,
            previous,
        };
        f()
    }
}

struct Restore<T: 'static> {
    inner: &'static LocalKey<RefCell<Option<Rc<T>>>>,
    previous: Option<Rc<T>>,
}
impl<T: 'static> Drop for Restore<T> {
    fn drop(&mut self) {
        let current = self.inner.with(|slot| slot.replace(self.previous.take()));
        // Value destructors may reenter a key; do not run them under a slot borrow.
        drop(current);
    }
}

struct Scope<T: 'static, F> {
    key: &'static TaskLocal<T>,
    value: Rc<T>,
    future: Option<Pin<Box<F>>>,
}
impl<T: 'static, F: Future> Future for Scope<T, F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        this.key.with_value(this.value.clone(), || {
            let result = this
                .future
                .as_mut()
                .expect("task-local scope polled after completion")
                .as_mut()
                .poll(cx);
            // Completed custom futures can still own context-sensitive guards.
            if result.is_ready() {
                this.future = None;
            }
            result
        })
    }
}
impl<T: 'static, F> Drop for Scope<T, F> {
    fn drop(&mut self) {
        if let Some(future) = self.future.take() {
            self.key.with_value(self.value.clone(), || drop(future));
        }
    }
}

#[cfg(test)]
mod tests;
