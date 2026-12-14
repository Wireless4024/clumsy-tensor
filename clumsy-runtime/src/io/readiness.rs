//! Local readiness registration for nonblocking descriptors.
use crate::driver::Registration;
use std::{
    cell::Cell,
    io::{
        self,
        IoSlice,
        Read,
        Write,
    },
    rc::Rc,
    task::{
        Context,
        Poll,
    },
};

/// A shared descriptor registered with the current Clumsy runtime.
///
/// The source must already be nonblocking. Readiness only schedules another
/// attempt; every operation first tries its syscall and arms the driver only
/// after `WouldBlock`. No borrowed buffer is retained by the driver.
/// Pending readiness waits require the runtime that creates this value. A
/// syscall that completes immediately needs no entered runtime and remains on
/// the owning thread. Each handle retains only the latest read and write wakers;
/// use separate clones for independent polling consumers. Cloning shares the
/// descriptor, not the wait slots. Dropping a handle withdraws its waits; dropping
/// the last handle unregisters the source before closing its descriptor.
pub struct PollFd<T> {
    inner: Rc<Registered<T>>,
    read_waiter: Cell<Option<u64>>,
    write_waiter: Cell<Option<u64>>,
}

struct Registered<T> {
    // Fields drop in declaration order: the poller must forget the descriptor
    // before its owner can close it and the OS can reuse its numeric value.
    registration: Registration,
    source: T,
}

impl<T> PollFd<T>
where
    T: polling::AsSource,
{
    /// Register an owned nonblocking source in the current runtime.
    pub fn new(source: T) -> io::Result<Self> {
        // The source lives in the same owner as its registration, whose earlier
        // field position guarantees deregistration before source destruction.
        let registration = unsafe { Registration::new(&source.source())? };
        Ok(Self {
            inner: Rc::new(Registered { registration, source }),
            read_waiter: Cell::new(None),
            write_waiter: Cell::new(None),
        })
    }
}

impl<T> Clone for PollFd<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            read_waiter: Cell::new(None),
            write_waiter: Cell::new(None),
        }
    }
}

impl<T> Drop for PollFd<T> {
    fn drop(&mut self) {
        self.clear_read();
        self.clear_write();
    }
}

impl<T> PollFd<T> {
    #[cfg(target_os = "linux")]
    pub(crate) fn socket_ring(&self, code: u8) -> Option<crate::uring::socket::Ring> {
        self.inner.registration.socket_ring(code)
    }
    /// Borrow the source without transferring descriptor ownership.
    ///
    /// Do not close it, change its blocking mode, or register it in another
    /// poller while this owner is alive.
    pub fn get_ref(&self) -> &T {
        &self.inner.source
    }

    pub(crate) fn clear_read(&self) {
        self.inner.registration.clear_read(&self.read_waiter);
    }

    pub(crate) fn clear_write(&self) {
        self.inner.registration.clear_write(&self.write_waiter);
    }

    pub(crate) fn poll_read_with<R>(
        &self,
        cx: &mut Context<'_>,
        mut operation: impl FnMut(&T) -> io::Result<R>,
    ) -> Poll<io::Result<R>> {
        loop {
            match operation(&self.inner.source) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    return match self.inner.registration.register_read(cx, &self.read_waiter) {
                        Ok(()) => Poll::Pending,
                        Err(error) => {
                            self.clear_read();
                            Poll::Ready(Err(error))
                        }
                    };
                }
                result => {
                    self.clear_read();
                    return Poll::Ready(result);
                }
            }
        }
    }

    pub(crate) fn poll_write_with<R>(
        &self,
        cx: &mut Context<'_>,
        mut operation: impl FnMut(&T) -> io::Result<R>,
    ) -> Poll<io::Result<R>> {
        loop {
            match operation(&self.inner.source) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    return match self.inner.registration.register_write(cx, &self.write_waiter) {
                        Ok(()) => Poll::Pending,
                        Err(error) => {
                            self.clear_write();
                            Poll::Ready(Err(error))
                        }
                    };
                }
                result => {
                    self.clear_write();
                    return Poll::Ready(result);
                }
            }
        }
    }

    /// Read into a borrowed, initialized destination on the calling thread.
    pub fn poll_read(&self, cx: &mut Context<'_>, buffer: &mut [u8]) -> Poll<io::Result<usize>>
    where
        for<'a> &'a T: Read,
    {
        self.poll_read_with(cx, |mut source| source.read(buffer))
    }

    /// Write a borrowed slice on the calling thread.
    pub fn poll_write(&self, cx: &mut Context<'_>, buffer: &[u8]) -> Poll<io::Result<usize>>
    where
        for<'a> &'a T: Write,
    {
        self.poll_write_with(cx, |mut source| source.write(buffer))
    }

    /// Write several borrowed slices in one attempt on the calling thread.
    pub fn poll_write_vectored(&self, cx: &mut Context<'_>, buffers: &[IoSlice<'_>]) -> Poll<io::Result<usize>>
    where
        for<'a> &'a T: Write,
    {
        self.poll_write_with(cx, |mut source| source.write_vectored(buffers))
    }
}
