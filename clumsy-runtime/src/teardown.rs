//! Local native-resource completion, independent of cancelled task futures.
use std::{
    cell::RefCell,
    io,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    rc::Rc,
    task::{
        Context,
        Poll,
    },
};

/// A local resource whose accepted native work must finish before release.
///
/// Register an `Rc` with [`register_teardown`] before submitting work. The
/// registry retains one reference per resource per runtime invocation. It polls
/// resources with no other strong owners during ordinary scheduler turns, and
/// all registered resources when the root future exits. Finishing accepted work
/// must not invalidate a resource still owned by the application: the root may
/// return that owner, which can be registered again in a later invocation.
///
/// These methods run on the execution thread, outside registry borrows. They
/// must share completion state, so a successful finish makes a later blocking
/// finish cheap until new work is submitted. Native destruction belongs in the
/// resource's final `Drop`, with its own synchronous safety barrier for use
/// outside a runtime. Neither method may depend on Clumsy tasks, timers or new
/// I/O: those services close before shutdown drains this registry. Cleanup may
/// register other cleanup owners; shutdown drains them too.
///
/// An error or panic from a finish method does not prove native completion. The
/// registry retains its reference permanently in that case, reports an I/O error,
/// and continues finishing other resources. Implementations must also retain unresolved native
/// resources if their own final-drop safety barrier fails.
pub trait Teardown: 'static {
    /// Check native completion without blocking. Arrange a wake before returning
    /// `Pending`; [`crate::CompletionWake`] supports actively polled native APIs.
    fn poll_finish(&self, cx: &mut Context<'_>) -> Poll<io::Result<()>>;

    /// Finish accepted work synchronously, including after partial polling.
    /// On a browser event loop this barrier covers work that can still access
    /// host resources. Work wholly transferred to WebGPU, with no borrowed WASM
    /// memory, may outlive cancellation. Normal async exit still waits for it.
    fn finish_blocking(&self) -> io::Result<()>;

    /// After a successful finish, report an execution failure not already
    /// returned to the caller. Unlike a failed drain, this does not prevent
    /// release: the native work is known to be terminal.
    fn take_work_error(&self) -> Option<io::Error> {
        None
    }
}

/// Retain a resource in the current runtime invocation's cleanup registry.
///
/// Repeated registration of the same `Rc` is coalesced without allocating a new
/// entry. Returns `false` outside an active Clumsy invocation; the caller keeps
/// responsibility for its resource's final-drop safety barrier. Registration
/// neither creates a task nor starts a thread, and requires no `Send` bound.
/// A later invocation has a fresh registry, so register again when reusing an
/// escaped resource. No registry reference is stored in the resource.
pub fn register_teardown(resource: Rc<dyn Teardown>) -> bool {
    let Some(registry) = crate::driver::teardown_registry() else {
        return false;
    };
    let mut entries = registry.entries.borrow_mut();
    if !entries.iter().any(|entry| Rc::ptr_eq(entry, &resource)) {
        entries.push(resource);
    }
    true
}

#[derive(Default)]
pub(crate) struct Registry {
    entries: RefCell<Vec<Rc<dyn Teardown>>>,
}

impl Registry {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.borrow().is_empty()
    }

    pub(crate) fn poll(&self, cx: &mut Context<'_>, closing: bool) -> io::Result<()> {
        let budget = self.entries.borrow().len();
        let mut index = 0;
        let mut error = None;
        let mut retired = false;
        for _ in 0..budget {
            let resource = {
                let entries = self.entries.borrow();
                let Some(entry) = entries.get(index) else { break };
                if !closing && Rc::strong_count(entry) > 1 {
                    index += 1;
                    continue;
                }
                entry.clone()
            };
            let result = catch_unwind(AssertUnwindSafe(|| resource.poll_finish(cx)))
                .unwrap_or_else(|_| Poll::Ready(Err(io::Error::other("resource teardown panicked"))));
            drop(resource); // The registry still holds the original reference.
            match result {
                Poll::Pending => index += 1,
                Poll::Ready(result) => {
                    retired = true;
                    let removed = self.entries.borrow_mut().swap_remove(index);
                    if let Err(failure) = retire(removed, result) {
                        error.get_or_insert(failure);
                    }
                }
            }
        }
        if index < self.entries.borrow().len() || (retired && !self.is_empty()) {
            // A destructor can release the last application reference to an
            // entry already visited in this batch; give it another turn too.
            cx.waker().wake_by_ref();
        }
        error.map_or(Ok(()), Err)
    }

    pub(crate) fn finish_blocking(&self) -> io::Result<()> {
        let mut error = None;
        loop {
            let resource = self.entries.borrow_mut().pop();
            let Some(resource) = resource else { break };
            let result = catch_unwind(AssertUnwindSafe(|| resource.finish_blocking()))
                .unwrap_or_else(|_| Err(io::Error::other("resource teardown panicked")));
            if let Err(failure) = retire(resource, result) {
                error.get_or_insert(failure);
            }
        }
        error.map_or(Ok(()), Err)
    }
}

fn retire(resource: Rc<dyn Teardown>, completion: io::Result<()>) -> io::Result<()> {
    if let Err(error) = completion {
        // Never release an owner without a completion proof.
        std::mem::forget(resource);
        return Err(error);
    }
    // A final destructor may register more work. Run both callbacks outside
    // registry borrows and contain their panics separately, even during unwind.
    let failure = catch_unwind(AssertUnwindSafe(|| resource.take_work_error()))
        .unwrap_or_else(|_| Some(io::Error::other("resource error reporting panicked")));
    catch_unwind(AssertUnwindSafe(|| drop(resource))).map_err(|_| io::Error::other("resource destructor panicked"))?;
    failure.map_or(Ok(()), Err)
}

impl Drop for Registry {
    fn drop(&mut self) {
        if let Err(error) = self.finish_blocking() {
            eprintln!("clumsy-runtime: resource teardown failed: {error}");
        }
    }
}
