//! Single-shot network submissions share the driver's cancellation and retirement table.
use super::{
    Operation,
    ResultState,
    Uring,
    enqueue,
};
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    io::readiness::PollFd,
    sync::OwnedPermit,
};
use io_uring::{
    opcode,
    squeue,
    types,
};
use socket2::{
    SockAddr,
    SockAddrStorage,
    Socket,
};
use std::{
    cell::RefCell,
    io,
    net::{
        SocketAddr,
        TcpListener,
        TcpStream,
        UdpSocket,
    },
    os::fd::{
        AsRawFd,
        FromRawFd,
    },
    ptr,
    rc::Rc,
    task::Waker,
};

pub(crate) type Ring = Rc<RefCell<Uring>>;
impl Uring {
    pub(crate) fn supports_socket(&self, code: u8) -> bool {
        self.probe.is_supported(code)
    }
}

struct Request<T, H> {
    state: Rc<RefCell<ResultState<T>>>,
    _hold: Rc<H>,
    completed: Option<fn(&mut T, usize)>,
}
impl<T, H> Operation for Request<T, H> {
    fn finish(&mut self, result: io::Result<usize>) -> io::Result<Option<Waker>> {
        let mut state = self.state.borrow_mut();
        if let (Ok(n), Some(f)) = (&result, self.completed) {
            f(state.buffer.as_mut().expect("socket operation owns its result"), *n);
        }
        state.result = Some(result);
        Ok(state.waker.take())
    }
}

// Callers build SQEs only from storage retained by `data` or `hold`. In
// particular, abandoning the future does not end the kernel's borrow.
async fn perform<T: 'static, H: 'static>(
    ring: Ring,
    hold: H,
    fd: types::Fd,
    events: i16,
    mut data: T,
    mut entry: impl FnMut(&mut T) -> squeue::Entry,
    completed: Option<fn(&mut T, usize)>,
) -> BufResult<usize, T> {
    let hold = Rc::new(hold);
    loop {
        let (result, returned) = enqueue(ring.clone(), &mut entry, data, usize::MAX, None, |state| {
            Box::new(Request {
                state,
                _hold: hold.clone(),
                completed,
            })
        })
        .await;
        data = returned;
        match result {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => (),
            other => return (other, data),
        }
        // O_NONBLOCK sockets can report EAGAIN; wait before retrying the
        // original opcode. Never replay a successful partial transfer.
        // `data` may itself own the fd (connect). Retain both owners while
        // POLL_ADD is queued or published, just as for the original request.
        let (ready, returned) = enqueue(
            ring.clone(),
            |_| opcode::PollAdd::new(fd, events as u32).build(),
            data,
            usize::MAX,
            None,
            |state| {
                Box::new(Request {
                    state,
                    _hold: hold.clone(),
                    completed: None,
                })
            },
        )
        .await;
        data = returned;
        if let Err(e) = ready {
            return (Err(e), data);
        }
    }
}

pub(crate) async fn accept(ring: Ring, listener: &PollFd<TcpListener>) -> io::Result<(TcpStream, SocketAddr)> {
    let fd = types::Fd(listener.get_ref().as_raw_fd());
    // Adopt the returned fd at target completion, even if the accepting future
    // was cancelled. Dropping the retired result then closes an unclaimed fd.
    let (r, (stream, peer)) = perform(
        ring,
        listener.clone(),
        fd,
        libc::POLLIN,
        (None, Box::new((SockAddrStorage::zeroed(), 0))),
        |(_, peer)| {
            let (addr, len) = peer.as_mut();
            *len = addr.size_of();
            opcode::Accept::new(fd, ptr::from_mut(addr).cast(), len)
                .flags(libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC)
                .build()
        },
        Some(|(slot, _), n| *slot = Some(unsafe { TcpStream::from_raw_fd(n as i32) })),
    )
    .await;
    r?;
    // ACCEPT filled this IP address before exposing the new connection to us;
    // a later reset does not invalidate its saved peer address.
    let (addr, len) = *peer;
    let peer = crate::net::ip_address(&unsafe { SockAddr::new(addr, len) })?;
    Ok((stream.expect("successful accept returned a descriptor"), peer))
}

pub(crate) async fn connect(ring: Ring, socket: Socket, address: SocketAddr) -> io::Result<TcpStream> {
    let fd = types::Fd(socket.as_raw_fd());
    // The fresh socket is blocking until connected; only the kernel drives
    // the handshake. The returned stream is made nonblocking by from_std.
    let (r, (socket, _)) = perform(
        ring,
        (),
        fd,
        libc::POLLOUT,
        (socket, Box::new(SockAddr::from(address))),
        |(_, a)| opcode::Connect::new(fd, a.as_ptr().cast(), a.len()).build(),
        None,
    )
    .await;
    r?;
    Ok(socket.into())
}

pub(crate) async fn recv<B: IoBufMut>(
    ring: Ring,
    socket: &PollFd<TcpStream>,
    permit: OwnedPermit,
    buf: B,
    peek: bool,
) -> BufResult<usize, B> {
    let fd = types::Fd(socket.get_ref().as_raw_fd());
    // A read waiting on an empty stream must be cancellable without lending
    // its destination or consuming the peer's next write after cancellation.
    // Try before waiting: a byte may already be queued below SO_RCVLOWAT.
    // Only the readiness waker survives a failed probe, not the borrowed byte.
    let probe = socket.clone();
    let ready = std::future::poll_fn(|cx| probe.poll_read_with(cx, |stream| stream.peek(&mut [0u8]))).await;
    if let Err(e) = ready {
        return (Err(e), buf);
    }
    let (r, mut buf) = perform(
        ring,
        (socket.clone(), permit),
        fd,
        libc::POLLIN,
        buf,
        |b| {
            let len = b.bytes_total().min(i32::MAX as usize) as u32;
            opcode::Recv::new(fd, b.write_ptr(), len)
                .flags(if peek { libc::MSG_PEEK } else { 0 })
                .build()
        },
        None,
    )
    .await;
    if let Ok(n) = r {
        if n > buf.bytes_total() {
            return (
                Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "receive exceeds buffer capacity",
                )),
                buf,
            );
        }
        // The target CQE reports the prefix written by this RECV.
        unsafe {
            buf.set_init(n);
        }
    }
    (r, buf)
}

pub(crate) async fn send<B: IoBuf>(
    ring: Ring,
    socket: &PollFd<TcpStream>,
    permit: OwnedPermit,
    buf: B,
) -> BufResult<usize, B> {
    let fd = types::Fd(socket.get_ref().as_raw_fd());
    perform(
        ring,
        (socket.clone(), permit),
        fd,
        libc::POLLOUT,
        buf,
        |b| {
            opcode::Send::new(fd, b.read_ptr(), b.bytes_init().min(i32::MAX as usize) as u32)
                .flags(libc::MSG_NOSIGNAL)
                .build()
        },
        None,
    )
    .await
}

// All pointers in the msghdr refer to one stable allocation or the owned
// payload's stable bytes. No stack iovec or address crosses a submission.
struct Message {
    hdr: libc::msghdr,
    iov: libc::iovec,
    addr: SockAddrStorage,
    len: libc::socklen_t,
}
impl Message {
    fn new(addr: Option<SocketAddr>) -> Box<Self> {
        let (addr, len) = match addr {
            Some(a) => {
                let a = SockAddr::from(a);
                let len = a.len();
                (a.as_storage(), len)
            }
            None => {
                let a = SockAddrStorage::zeroed();
                let len = a.size_of();
                (a, len)
            }
        };
        Box::new(Self {
            hdr: unsafe { std::mem::zeroed() },
            iov: libc::iovec {
                iov_base: ptr::null_mut(),
                iov_len: 0,
            },
            addr,
            len,
        })
    }
    fn prepare(&mut self, data: *mut u8, len: usize) -> *mut libc::msghdr {
        self.iov = libc::iovec {
            iov_base: data.cast(),
            iov_len: len,
        };
        self.hdr.msg_name = ptr::addr_of_mut!(self.addr).cast();
        self.hdr.msg_namelen = self.len;
        self.hdr.msg_iov = ptr::addr_of_mut!(self.iov);
        self.hdr.msg_iovlen = 1;
        self.hdr.msg_flags = 0;
        ptr::addr_of_mut!(self.hdr)
    }
}
pub(crate) async fn send_to<B: IoBuf>(
    ring: Ring,
    socket: &PollFd<UdpSocket>,
    buf: B,
    address: SocketAddr,
) -> BufResult<usize, B> {
    let fd = types::Fd(socket.get_ref().as_raw_fd());
    let (r, (buf, _)) = perform(
        ring,
        socket.clone(),
        fd,
        libc::POLLOUT,
        (buf, Message::new(Some(address))),
        |(b, m)| {
            opcode::SendMsg::new(fd, m.prepare(b.read_ptr().cast_mut(), b.bytes_init()))
                .flags(libc::MSG_NOSIGNAL as u32)
                .build()
        },
        None,
    )
    .await;
    (r, buf)
}
pub(crate) async fn recv_from<B: IoBufMut>(
    ring: Ring,
    socket: &PollFd<UdpSocket>,
    buf: B,
) -> BufResult<crate::net::Datagram, B> {
    let fd = types::Fd(socket.get_ref().as_raw_fd());
    let (r, (mut buf, m)) = perform(
        ring,
        socket.clone(),
        fd,
        libc::POLLIN,
        (buf, Message::new(None)),
        |(b, m)| {
            let len = b.bytes_total().min(i32::MAX as usize);
            opcode::RecvMsg::new(fd, m.prepare(b.write_ptr(), len)).build()
        },
        None,
    )
    .await;
    let r = r.and_then(|len| {
        // No MSG_TRUNC input flag: the result is copied bytes, not wire length.
        if len > buf.bytes_total() || m.hdr.msg_namelen > m.len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid recvmsg output length",
            ));
        }
        let truncated = m.hdr.msg_flags & libc::MSG_TRUNC != 0;
        let addr = unsafe { SockAddr::new(m.addr, m.hdr.msg_namelen) };
        let source = crate::net::ip_address(&addr)?;
        unsafe { buf.set_init(len) };
        Ok(crate::net::Datagram { len, source, truncated })
    });
    (r, buf)
}

#[cfg(test)]
async fn completed_accept(
    listener: &crate::net::TcpListener,
) -> std::pin::Pin<Box<impl Future<Output = io::Result<(crate::net::TcpStream, SocketAddr)>> + '_>> {
    use futures_util::FutureExt;
    let mut accept = Box::pin(listener.accept());
    assert!(accept.as_mut().now_or_never().is_none());
    let ring = crate::driver::uring().unwrap();
    let code = u32::from(opcode::Accept::CODE);
    loop {
        let finished = {
            let driver = ring.borrow();
            driver.published_opcodes.contains(&code)
                && !driver.operations.values().any(|p| p.entry.get_opcode() == code)
        };
        if finished {
            return accept;
        }
        crate::yield_now().await;
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires io_uring accept"]
fn native_abandoned_accept_closes_completed_fd() -> io::Result<()> {
    crate::Runtime::builder()
        .backend(crate::Backend::IoUring)
        .build()?
        .block_on(async {
            crate::time::timeout(std::time::Duration::from_secs(3), async {
                let listener = crate::net::TcpListener::bind("127.0.0.1:0").await?;
                let client = crate::net::TcpStream::connect(listener.local_addr()?).await?;
                // Drop without ever polling the completed descriptor out of the future.
                drop(completed_accept(&listener).await);
                assert_eq!(client.read(Vec::with_capacity(1)).await.0?, 0);

                let reset = TcpStream::connect(listener.local_addr()?)?;
                let peer = reset.local_addr()?;
                let accept = completed_accept(&listener).await;
                socket2::SockRef::from(&reset).set_linger(Some(std::time::Duration::ZERO))?;
                drop(reset);
                let (_, accepted_peer) = accept.await?;
                assert_eq!(accepted_peer, peer);
                Ok(())
            })
            .await
            .expect("unclaimed accepted socket did not close")
        })
}
