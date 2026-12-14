use super::*;
use socket2::MaybeUninitSlice;

/// One received IP datagram. `len` is the copied prefix, not the wire length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Datagram {
    pub len: usize,
    pub source: SocketAddr,
    pub truncated: bool,
}

/// A local IP datagram socket. Clones share one bound port.
#[derive(Clone)]
pub struct UdpSocket(PollFd<std::net::UdpSocket>);
impl UdpSocket {
    pub async fn bind(address: impl ToSocketAddrs) -> io::Result<Self> {
        let socket = std::net::UdpSocket::bind(address)?;
        socket.set_nonblocking(true)?;
        Ok(Self(PollFd::new(socket)?))
    }
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.0.get_ref().local_addr()
    }

    /// Send one datagram, including when the initialized payload is empty.
    pub async fn send_to<B: IoBuf>(&self, buffer: B, address: SocketAddr) -> BufResult<usize, B> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.0.socket_ring(opcode::SendMsg::CODE) {
            return native::send_to(ring, &self.0, buffer, address).await;
        }
        let socket = self.0.clone();
        let result = poll_fn(|cx| socket.poll_write_with(cx, |s| s.send_to(buffer.as_slice(), address))).await;
        (result, buffer)
    }
    /// Consume one datagram. A zero-byte message is not EOF; a short buffer
    /// discards only the remainder of this message and reports truncation.
    pub async fn recv_from<B: IoBufMut>(&self, mut buffer: B) -> BufResult<Datagram, B> {
        #[cfg(target_os = "linux")]
        if let Some(ring) = self.0.socket_ring(opcode::RecvMsg::CODE) {
            return native::recv_from(ring, &self.0, buffer).await;
        }
        let socket = self.0.clone();
        let result = poll_fn(|cx| {
            socket.poll_read_with(cx, |s| {
                let cap = buffer.bytes_total().min(i32::MAX as usize);
                let mut scratch = [MaybeUninit::uninit()];
                // A one-byte probe consumes the datagram even when the caller has
                // no space and distinguishes an empty datagram across platforms.
                let dest = if cap == 0 {
                    &mut scratch[..]
                } else {
                    unsafe { std::slice::from_raw_parts_mut(buffer.write_ptr().cast(), cap) }
                };
                let (n, flags, addr) = SockRef::from(s).recv_from_vectored(&mut [MaybeUninitSlice::new(dest)])?;
                Ok(Datagram {
                    len: n.min(cap),
                    source: ip_address(&addr)?,
                    truncated: flags.is_truncated() || n > cap,
                })
            })
        })
        .await;
        if let Ok(packet) = result {
            unsafe {
                buffer.set_init(packet.len);
            }
        }
        (result, buffer)
    }
}
