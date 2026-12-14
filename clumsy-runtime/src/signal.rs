//! Process signals delivered through the local readiness driver.
use std::io;

/// Wait for the next Ctrl-C signal.
///
/// On Unix, the first poll installs a SIGINT action and registers a nonblocking
/// socket pair in the current Clumsy runtime. The signal handler only writes a
/// byte; the runtime performs all task wakeups. Dropping the future removes its
/// action. The process-wide signal-hook dispatcher remains installed and does
/// not restore SIGINT's previous/default disposition after the last waiter.
/// On other platforms this returns [`io::ErrorKind::Unsupported`].
#[cfg(unix)]
pub async fn ctrl_c() -> io::Result<()> {
    use crate::io::readiness::PollFd;
    use std::{
        future::poll_fn,
        os::{
            fd::AsRawFd,
            unix::net::UnixStream,
        },
    };

    struct Action(signal_hook_registry::SigId);
    impl Drop for Action {
        fn drop(&mut self) {
            signal_hook_registry::unregister(self.0);
        }
    }

    let (reader, writer) = UnixStream::pair()?;
    reader.set_nonblocking(true)?;
    writer.set_nonblocking(true)?;
    // A handler racing with cancellation must still have an open peer. The
    // captured clone prevents EPIPE/SIGPIPE until the action itself is released.
    let retained_reader = reader.try_clone()?;
    let input = PollFd::new(reader)?;
    let notify = move || {
        let _retained = &retained_reader;
        let byte = 1u8;
        loop {
            // The descriptor is nonblocking, its peer remains owned, and write
            // plus errno access are async-signal-safe. EINTR retries; EAGAIN
            // means an earlier byte already provides the required notification.
            let written = unsafe { libc::write(writer.as_raw_fd(), (&byte as *const u8).cast(), 1) };
            if written >= 0 || errno::errno().0 != libc::EINTR {
                break;
            }
        }
    };
    // SIGINT is supported by the registry. The action only writes a byte and
    // does not allocate, lock application state, or invoke an executor waker.
    let action = unsafe { signal_hook_registry::register(libc::SIGINT, notify)? };
    let _action = Action(action);
    let mut byte = [0u8; 1];
    match poll_fn(|cx| input.poll_read(cx, &mut byte)).await? {
        0 => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "Ctrl-C notification socket closed",
        )),
        _ => Ok(()),
    }
}

#[cfg(not(unix))]
pub async fn ctrl_c() -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Ctrl-C notification requires Unix",
    ))
}
