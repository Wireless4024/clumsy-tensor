//! Local TCP and UDP. Owned operations use single-shot io_uring on supported
//! Linux runtimes. Borrowed polls never submit a pointer to the kernel beyond
//! the call, and remain readiness-based on every backend.
#[cfg(target_os = "linux")]
use {
    crate::{
        sync::LocalSemaphore,
        uring::socket as native,
    },
    io_uring::opcode,
};
#[cfg(test)]
mod socket_tests;
mod udp;
pub use udp::{
    Datagram,
    UdpSocket,
};

pub(crate) fn ip_address(addr: &socket2::SockAddr) -> io::Result<SocketAddr> {
    addr.as_socket()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expected an IP socket address"))
}
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    io::readiness::PollFd,
};
use socket2::{
    Domain,
    Protocol,
    SockRef,
    Socket,
    Type,
};
use std::{
    future::poll_fn,
    io::{
        self,
        IoSlice,
    },
    mem::MaybeUninit,
    net::{
        Shutdown,
        SocketAddr,
        ToSocketAddrs,
    },
    task::{
        Context,
        Poll,
    },
};

/// A TCP listener owned by the current local runtime.
pub struct TcpListener(PollFd<std::net::TcpListener>);

impl TcpListener {
    /// Bind and register a listener. Address resolution runs on the caller.
    pub async fn bind(address: impl ToSocketAddrs) -> io::Result<Self> {
        let listener = std::net::TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok(Self(PollFd::new(listener)?))
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.0.get_ref().local_addr()
    }

    pub async fn accept(&self) -> io::Result<(TcpStream, SocketAddr)> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.0.socket_ring(opcode::Accept::CODE) {
            let (stream, peer) = native::accept(ring, &self.0).await?;
            return Ok((TcpStream::from_std(stream)?, peer));
        }
        let listener = self.0.clone();
        let (stream, address) = poll_fn(|cx| listener.poll_read_with(cx, std::net::TcpListener::accept)).await?;
        Ok((TcpStream::from_std(stream)?, address))
    }
}

/// A clonable TCP stream with local ownership and nonblocking syscalls.
///
/// Clones share the socket and have independent read/write notification slots.
/// Borrowed poll methods retain the latest waker per direction on each clone.
/// Native owned operations retain submitted storage through target completion;
/// cancellation is not rollback. Coordinate borrowed and owned I/O if ordering matters.
/// Concurrent reads consume one byte stream; coordinate them when the protocol
/// requires ordered input.
#[derive(Clone)]
pub struct TcpStream(
    PollFd<std::net::TcpStream>,
    #[cfg(target_os = "linux")] std::rc::Rc<Directions>,
);
#[cfg(target_os = "linux")]
struct Directions {
    read: LocalSemaphore,
    write: LocalSemaphore,
}

impl TcpStream {
    /// Connect without blocking the runtime thread on the handshake.
    /// Address resolution runs on the caller before connection attempts begin.
    pub async fn connect(address: impl ToSocketAddrs) -> io::Result<Self> {
        let addresses = address.to_socket_addrs()?.collect::<Vec<_>>();
        let mut failure = None;
        for address in addresses {
            match Self::connect_address(address).await {
                Ok(stream) => return Ok(stream),
                Err(error) => failure = Some(error),
            }
        }
        Err(failure.unwrap_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "address resolved to no sockets")))
    }

    async fn connect_address(address: SocketAddr) -> io::Result<Self> {
        let socket = Socket::new(Domain::for_address(address), Type::STREAM, Some(Protocol::TCP))?;
        #[cfg(target_os = "linux")]
        if let Some(ring) = crate::driver::uring().filter(|r| r.borrow().supports_socket(opcode::Connect::CODE)) {
            return Self::from_std(native::connect(ring, socket, address).await?);
        }
        socket.set_nonblocking(true)?;
        let pending = match socket.connect(&address.into()) {
            Ok(()) => false,
            Err(error) if connect_pending(&error) => true,
            Err(error) => return Err(error),
        };
        let stream = Self::from_std(socket.into())?;
        if pending {
            poll_fn(|cx| {
                stream.0.poll_write_with(cx, |socket| {
                    if let Some(error) = socket.take_error()? {
                        return Err(error);
                    }
                    match socket.peer_addr() {
                        Ok(_) => Ok(()),
                        Err(error) if error.kind() == io::ErrorKind::NotConnected || connect_pending(&error) => {
                            Err(io::ErrorKind::WouldBlock.into())
                        }
                        Err(error) => Err(error),
                    }
                })
            })
            .await?;
        }
        Ok(stream)
    }

    /// Take ownership of a socket and set its shared blocking mode to nonblocking.
    pub fn from_std(stream: std::net::TcpStream) -> io::Result<Self> {
        stream.set_nonblocking(true)?;
        Ok(Self(
            PollFd::new(stream)?,
            #[cfg(target_os = "linux")]
            std::rc::Rc::new(Directions {
                read: LocalSemaphore::new(1),
                write: LocalSemaphore::new(1),
            }),
        ))
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.0.get_ref().local_addr()
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.0.get_ref().peer_addr()
    }

    pub fn set_nodelay(&self, enabled: bool) -> io::Result<()> {
        self.0.get_ref().set_nodelay(enabled)
    }

    pub fn shutdown(&self, direction: Shutdown) -> io::Result<()> {
        self.0.get_ref().shutdown(direction)
    }

    /// Read into initialized memory without retaining the borrow across polls.
    pub fn poll_read(&self, cx: &mut Context<'_>, buffer: &mut [u8]) -> Poll<io::Result<usize>> {
        if buffer.is_empty() {
            self.0.clear_read();
            return Poll::Ready(Ok(0));
        }
        self.0.poll_read(cx, buffer)
    }

    /// Inspect incoming bytes without consuming them or retaining the borrow.
    pub fn poll_peek(&self, cx: &mut Context<'_>, buffer: &mut [u8]) -> Poll<io::Result<usize>> {
        if buffer.is_empty() {
            self.0.clear_read();
            return Poll::Ready(Ok(0));
        }
        self.0.poll_read_with(cx, |stream| stream.peek(buffer))
    }

    /// Read into possibly uninitialized memory, initializing the returned prefix.
    /// No pointer into the destination survives this call, including on Pending.
    pub fn poll_read_uninit(&self, cx: &mut Context<'_>, buffer: &mut [MaybeUninit<u8>]) -> Poll<io::Result<usize>> {
        if buffer.is_empty() {
            self.0.clear_read();
            return Poll::Ready(Ok(0));
        }
        self.0.poll_read_with(cx, |stream| SockRef::from(stream).recv(buffer))
    }

    pub fn poll_write(&self, cx: &mut Context<'_>, buffer: &[u8]) -> Poll<io::Result<usize>> {
        if buffer.is_empty() {
            self.0.clear_write();
            return Poll::Ready(Ok(0));
        }
        self.0.poll_write(cx, buffer)
    }

    pub fn poll_write_vectored(&self, cx: &mut Context<'_>, buffers: &[IoSlice<'_>]) -> Poll<io::Result<usize>> {
        if buffers.iter().all(|buffer| buffer.is_empty()) {
            self.0.clear_write();
            return Poll::Ready(Ok(0));
        }
        self.0.poll_write_vectored(cx, buffers)
    }

    /// Read an owned destination and return it on success or error.
    pub async fn read<T: IoBufMut>(&self, buffer: T) -> BufResult<usize, T> {
        self.receive(buffer, false).await
    }

    /// Inspect incoming bytes without consuming them, returning the buffer too.
    pub async fn peek<T: IoBufMut>(&self, buffer: T) -> BufResult<usize, T> {
        self.receive(buffer, true).await
    }

    async fn receive<T: IoBufMut>(&self, mut buffer: T, peek: bool) -> BufResult<usize, T> {
        let capacity = buffer.bytes_total();
        if capacity == 0 {
            return (Ok(0), buffer);
        }
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.0.socket_ring(opcode::Recv::CODE) {
            return native::recv(ring, &self.0, self.1.read.acquire().await, buffer, peek).await;
        }
        let stream = self.0.clone();
        let result = poll_fn(|cx| {
            // IoBufMut supplies stable exclusive storage; socket2 only writes to
            // its uninitialized destination and reports the initialized prefix.
            let destination = unsafe { std::slice::from_raw_parts_mut(buffer.write_ptr().cast(), capacity) };
            stream.poll_read_with(cx, |stream| {
                let socket = SockRef::from(stream);
                if peek {
                    socket.peek(destination)
                } else {
                    socket.recv(destination)
                }
            })
        })
        .await;
        if let Ok(count) = result {
            unsafe { buffer.set_init(count) };
        }
        (result, buffer)
    }

    /// Write from an owned initialized prefix and return its ownership.
    pub async fn write<T: IoBuf>(&self, buffer: T) -> BufResult<usize, T> {
        if buffer.bytes_init() == 0 {
            return (Ok(0), buffer);
        }
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.0.socket_ring(opcode::Send::CODE) {
            return native::send(ring, &self.0, self.1.write.acquire().await, buffer).await;
        }
        let stream = self.clone();
        let result = poll_fn(|cx| stream.poll_write(cx, buffer.as_slice())).await;
        (result, buffer)
    }

    /// Complete the whole initialized prefix, preserving the owner on error.
    pub async fn write_all<T: IoBuf>(&self, mut buffer: T) -> BufResult<(), T> {
        let mut written = 0;
        let mut since_yield = 0;
        while written < buffer.bytes_init() {
            let (result, part) = self.write(buffer.slice(written..)).await;
            buffer = part.into_inner();
            match result {
                Ok(0) => return (Err(io::ErrorKind::WriteZero.into()), buffer),
                Ok(count) => {
                    written += count;
                    since_yield += count;
                }
                Err(error) => return (Err(error), buffer),
            }
            if since_yield >= 256 * 1024 && written < buffer.bytes_init() {
                crate::yield_now().await;
                since_yield = 0;
            }
        }
        (Ok(()), buffer)
    }

    /// Append received bytes until EOF, returning partial bytes on error.
    pub async fn read_to_end(&self, mut buffer: Vec<u8>) -> BufResult<usize, Vec<u8>> {
        let initial = buffer.len();
        let mut chunk = Vec::with_capacity(8192);
        let mut since_yield = 0;
        loop {
            let (result, returned) = self.read(chunk).await;
            chunk = returned;
            match result {
                Ok(0) => return (Ok(buffer.len() - initial), buffer),
                Ok(count) => {
                    buffer.extend_from_slice(&chunk[..count]);
                    since_yield += count;
                }
                Err(error) => return (Err(error), buffer),
            }
            if since_yield >= 256 * 1024 {
                crate::yield_now().await;
                since_yield = 0;
            }
        }
    }
}

fn connect_pending(error: &io::Error) -> bool {
    if matches!(error.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted) {
        return true;
    }
    #[cfg(unix)]
    if matches!(error.raw_os_error(), Some(libc::EINPROGRESS | libc::EALREADY)) {
        return true;
    }
    #[cfg(windows)]
    if matches!(error.raw_os_error(), Some(10036 | 10037)) {
        return true;
    }
    false
}

impl crate::AsyncRead for TcpStream {
    async fn read<T: IoBufMut>(&mut self, buffer: T) -> BufResult<usize, T> {
        TcpStream::read(self, buffer).await
    }
}
impl crate::AsyncWrite for TcpStream {
    async fn write<T: IoBuf>(&mut self, buffer: T) -> BufResult<usize, T> {
        TcpStream::write(self, buffer).await
    }
    async fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    #[test]
    fn cancelling_read_releases_local_buffer_and_preserves_stream() {
        struct LocalBuffer {
            bytes: Vec<u8>,
            dropped: Rc<std::cell::Cell<bool>>,
            owner: std::thread::ThreadId,
        }
        // The Vec owns stable initialized storage; moves of this local owner
        // do not change its allocation, and no shared byte aliases are exposed.
        unsafe impl IoBuf for LocalBuffer {
            fn read_ptr(&self) -> *const u8 {
                self.bytes.as_ptr()
            }
            fn bytes_init(&self) -> usize {
                self.bytes.len()
            }
        }
        unsafe impl IoBufMut for LocalBuffer {
            fn write_ptr(&mut self) -> *mut u8 {
                self.bytes.as_mut_ptr()
            }
            fn bytes_total(&mut self) -> usize {
                self.bytes.len()
            }
            unsafe fn set_init(&mut self, count: usize) {
                assert!(count <= self.bytes.len());
            }
        }
        impl Drop for LocalBuffer {
            fn drop(&mut self) {
                assert_eq!(std::thread::current().id(), self.owner);
                self.dropped.set(true);
            }
        }
        crate::run(async {
            crate::time::timeout(std::time::Duration::from_secs(3), async {
                let listener = TcpListener::bind("127.0.0.1:0").await?;
                let client = TcpStream::connect(listener.local_addr()?).await?;
                let (server, _) = listener.accept().await?;
                let dropped = Rc::new(std::cell::Cell::new(false));
                let buffer = LocalBuffer {
                    bytes: vec![0; 16],
                    dropped: dropped.clone(),
                    owner: std::thread::current().id(),
                };
                let started = Rc::new(std::cell::Cell::new(false));
                let waiting = started.clone();
                let reader = server.clone();
                let read = crate::spawn(async move {
                    waiting.set(true);
                    reader.read(buffer).await
                });
                while !started.get() {
                    crate::yield_now().await;
                }
                assert!(!dropped.get());
                assert!(read.cancel().await.is_none());
                assert!(dropped.get(), "cancel must release the local read destination");
                client.write_all(vec![17]).await.0?;
                let (read, byte) = server.read(vec![0u8; 1]).await;
                assert_eq!(read?, 1);
                assert_eq!(byte, [17]);
                Ok::<_, io::Error>(())
            })
            .await
            .expect("TCP read cancellation stalled")
        })
        .unwrap();
    }

    #[test]
    fn only_the_last_stream_clone_closes_the_connection() {
        crate::run(async {
            crate::time::timeout(std::time::Duration::from_secs(3), async {
                let listener = TcpListener::bind("127.0.0.1:0").await?;
                let client = TcpStream::connect(listener.local_addr()?).await?;
                let (server, _) = listener.accept().await?;
                let retained = client.clone();
                drop(client);
                let started = Rc::new(std::cell::Cell::new(false));
                let waiting = started.clone();
                let read = crate::spawn(async move {
                    waiting.set(true);
                    server.read(Vec::with_capacity(1)).await
                });
                while !started.get() {
                    crate::yield_now().await;
                }
                assert!(!read.is_finished(), "a retained clone must keep the peer open");
                drop(retained);
                let (result, buffer) = read.await.expect("peer read task panicked");
                assert_eq!(result?, 0);
                assert!(buffer.is_empty());
                Ok::<_, io::Error>(())
            })
            .await
            .expect("dropping the last TCP clone did not wake EOF")
        })
        .unwrap();
    }

    #[test]
    fn cloned_stream_peeks_wake_independent_tasks() {
        crate::run(async {
            crate::time::timeout(std::time::Duration::from_secs(3), async {
                let listener = TcpListener::bind("127.0.0.1:0").await?;
                let client = TcpStream::connect(listener.local_addr()?).await?;
                let (server, _) = listener.accept().await?;
                let waiting = Rc::new(std::cell::Cell::new(0));
                let mut tasks = Vec::new();
                for _ in 0..2 {
                    let stream = server.clone();
                    let waiting = waiting.clone();
                    tasks.push(crate::spawn(async move {
                        waiting.set(waiting.get() + 1);
                        stream.peek(vec![0u8; 1]).await
                    }));
                }
                while waiting.get() != 2 {
                    crate::yield_now().await;
                }
                client.write_all(vec![42]).await.0?;
                for task in tasks {
                    let (result, byte) = task.await.expect("peek task panicked");
                    assert_eq!(result?, 1);
                    assert_eq!(byte, [42]);
                }
                Ok::<_, io::Error>(())
            })
            .await
            .expect("independent TCP peek tasks stalled")
        })
        .unwrap();
    }

    #[test]
    fn loopback_owned_buffers_peek_and_half_close() {
        crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let client = TcpStream::connect(listener.local_addr()?).await?;
            let (server, _) = listener.accept().await?;
            let payload = b"owned TCP bytes".to_vec();
            let (written, returned) = client.write_all(payload).await;
            written?;
            assert_eq!(returned, b"owned TCP bytes");
            let (count, prefix) = server.peek(vec![0u8; 5]).await;
            let count = count?;
            assert!((1..=5).contains(&count));
            assert_eq!(&prefix[..count], &b"owned"[..count]);
            let (count, first) = server.read(Vec::with_capacity(5)).await;
            let count = count?;
            assert!((1..=5).contains(&count));
            assert_eq!(first.len(), count);
            assert_eq!(&first, &returned[..count]);
            client.shutdown(Shutdown::Write)?;
            let (empty_write, empty_buffer) = client.write(Vec::new()).await;
            assert_eq!(empty_write?, 0);
            assert!(empty_buffer.is_empty());
            let (read, bytes) = server.read_to_end(first).await;
            assert_eq!(read?, returned.len() - count);
            assert_eq!(bytes, returned);
            let (empty, buffer) = server.read(Vec::with_capacity(8)).await;
            assert_eq!(empty?, 0);
            assert!(buffer.is_empty());
            Ok::<_, io::Error>(())
        })
        .unwrap();
    }
}
