//! Exact-tag, two-sided messages between a pair of peers. A TCP bootstrap is
//! required even for OFI. Both peers choose the transport before application I/O;
//! an ambiguous send failure is never replayed on a different transport.
use crate::{
    BufResult,
    IoBuf,
    IoBufMut,
    JoinHandle,
    net::TcpStream,
};
use std::{
    io,
    net::Shutdown,
    rc::Rc,
};
mod tcp;
mod transfer;
pub use transfer::MessageDestination;
// Generated C ABI: preserve the SDK's names and unreferenced table members.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[rustfmt::skip]
#[allow(non_camel_case_types, non_upper_case_globals, dead_code, clippy::all)]
mod abi;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod native;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub use native::memory::{
    DeviceMemory,
    RegisteredMessage,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
mod queue;
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
pub(crate) use queue::CompletionQueue;
/// Maximum message size admitted by the protocol (a provider can negotiate less).
pub const MAX_MESSAGE: usize = 16 * 1024 * 1024;
/// Policy supplied independently by each peer during session establishment.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Policy {
    Auto,
    RequireOfi,
    TcpOnly,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Transport {
    Ofi,
    Tcp,
}
/// Local access for one registered message: read on send, write on receive.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Send,
    Receive,
}
/// Local registration to try before staging GPU messages. Neither choice
/// implies that the provider uses RDMA or avoids internal copies.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DeviceRegistration {
    /// A device virtual address and the CUDA or ROCr memory interface.
    Hmem,
    /// A local DMA-BUF and offset using libfabric's 1.20 registration ABI.
    DmaBuf,
}
/// Local provider selected by the live endpoint, not the requested provider filter.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OfiInfo {
    pub provider: Box<str>,
    pub domain: Box<str>,
    pub api_version: (u16, u16),
    /// Available for registration attempts, not proof that a particular
    /// allocation or interface will be accepted.
    pub device_registration: Option<DeviceRegistration>,
}
fn invalid(s: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
const PROTOCOL: &[u8; 5] = b"CTAG\x02";
pub(crate) async fn read_exact(s: &TcpStream, n: usize) -> io::Result<Vec<u8>> {
    let mut out = vec![0; n];
    fill(s, &mut out).await?;
    Ok(out)
}
/// Read as many bytes as `out` holds.
async fn fill(s: &TcpStream, out: &mut [u8]) -> io::Result<()> {
    let r = s.clone();
    let mut at = 0;
    while at < out.len() {
        let k = std::future::poll_fn(|cx| r.poll_read(cx, &mut out[at..])).await?;
        if k == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        at += k;
    }
    Ok(())
}
// A zero vote declines OFI. Otherwise each peer votes with its usable exact-tag width.
async fn agree_max_tag(stream: &TcpStream, local_bits: u8) -> io::Result<u64> {
    stream.write_all(vec![local_bits]).await.0?;
    let peer_bits = read_exact(stream, 1).await?[0];
    if peer_bits > 64 {
        return Err(invalid("invalid tagged transport vote"));
    }
    Ok(match local_bits.min(peer_bits) {
        0 => 0,
        bits => u64::MAX >> (64 - bits),
    })
}
enum Path {
    Tcp(Rc<tcp::Tcp>),
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    Ofi(Rc<CompletionQueue>),
}
/// One local session. Clone an `Rc<TaggedEndpoint>` to issue concurrent operations.
///
/// Cancellation requests do not release posted OFI buffers. If the provider
/// fails to close with operations still outstanding, those allocations are
/// retained and their waiters panic rather than return storage still in use.
pub struct TaggedEndpoint {
    path: Path,
    stream: TcpStream,
    tasks: Box<[JoinHandle<()>]>,
    limit: usize,
    max_tag: u64,
}
impl TaggedEndpoint {
    /// Negotiate over a connected, exclusively owned bootstrap stream on both peers.
    pub async fn open(stream: TcpStream, policy: Policy) -> io::Result<Self> {
        Self::negotiate(stream, policy, None).await
    }
    /// Prefer a tagged `FI_HMEM` provider with the requested local registration
    /// ABI. If local discovery fails, try ordinary host OFI under the same
    /// transport policy. `RequireOfi` requires OFI, not device registration.
    /// Check [`Self::device_registration`] after negotiating with the peer.
    pub async fn open_with_device_memory(
        stream: TcpStream,
        policy: Policy,
        registration: DeviceRegistration,
    ) -> io::Result<Self> {
        Self::negotiate(stream, policy, Some(registration)).await
    }
    async fn negotiate(
        stream: TcpStream,
        policy: Policy,
        registration: Option<DeviceRegistration>,
    ) -> io::Result<Self> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let (offer, mut why, native) = if policy != Policy::TcpOnly {
            match native::Native::open(stream.local_addr()?.ip(), registration) {
                Ok(n) => {
                    if n.identity.len() > 255 || n.addr.len() > 128 {
                        return Err(invalid("oversized provider identity"));
                    }
                    let mut offer = vec![n.identity.len() as u8];
                    offer.extend(&*n.identity);
                    offer.extend((n.limit.min(MAX_MESSAGE) as u32).to_be_bytes());
                    offer.extend(&*n.addr);
                    (offer, None, Some(n))
                }
                Err(e) => (Vec::new(), Some(e), None),
            }
        } else {
            (Vec::new(), None, None)
        };
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = registration;
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let (offer, why) = (Vec::<u8>::new(), None::<io::Error>);
        let mut hello = PROTOCOL.to_vec();
        hello.push(u8::from(policy == Policy::RequireOfi));
        hello.extend((offer.len() as u16).to_be_bytes());
        hello.extend(offer);
        stream.write_all(hello).await.0?;
        let header = read_exact(&stream, 8).await?;
        if &header[..5] != PROTOCOL || header[5] > 1 {
            return Err(invalid("incompatible tagged handshake"));
        }
        let required = header[5] != 0 || policy == Policy::RequireOfi;
        let count = u16::from_be_bytes(header[6..].try_into().unwrap()) as usize;
        if count > 388 {
            return Err(invalid("oversized tagged handshake"));
        }
        let remote = read_exact(&stream, count).await?;
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        drop(remote);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let mut limit = MAX_MESSAGE;
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let cq = if let (Some(mut n), Some(&size)) = (native, remote.first()) {
            let end = 1 + size as usize;
            if remote.len() < end + 4 {
                return Err(invalid("invalid OFI handshake"));
            }
            limit = n
                .limit
                .min(u32::from_be_bytes(remote[end..end + 4].try_into().unwrap()) as usize)
                .min(MAX_MESSAGE);
            if remote[1..end] == *n.identity && n.insert(&remote[end + 4..]) {
                let bits = n.tag_bits;
                match CompletionQueue::new(n) {
                    Ok(q) => Some((q, bits)),
                    Err(e) => {
                        why = Some(e);
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let bits = cq.as_ref().map_or(0, |(_, bits)| *bits);
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let bits = 0;
        let max_tag = agree_max_tag(&stream, bits).await?;
        if max_tag != 0 {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            {
                let (q, _) = cq.unwrap();
                let poll = q.clone();
                let events = crate::spawn(poll.run());
                let control = stream.clone();
                let owner = q.clone();
                let disconnect = crate::spawn(async move {
                    let _ = read_exact(&control, 1).await;
                    owner.shutdown()
                });
                return Ok(Self {
                    path: Path::Ofi(q),
                    stream,
                    tasks: Box::new([events, disconnect]),
                    limit,
                    max_tag,
                });
            }
        }
        if required {
            return Err(
                why.unwrap_or_else(|| io::Error::new(io::ErrorKind::Unsupported, "no common tagged OFI provider"))
            );
        }
        let tcp = tcp::Tcp::new(stream.clone());
        let reader = tcp.clone();
        let task = crate::spawn(reader.run());
        Ok(Self {
            path: Path::Tcp(tcp),
            stream,
            tasks: Box::new([task]),
            limit: MAX_MESSAGE,
            max_tag: u64::MAX,
        })
    }
    pub fn transport(&self) -> Transport {
        match self.path {
            Path::Tcp(_) => Transport::Tcp,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(_) => Transport::Ofi,
        }
    }
    /// Provider, local domain and loaded libfabric API version, or `None` for framed TCP.
    pub fn ofi_info(&self) -> Option<OfiInfo> {
        match &self.path {
            Path::Tcp(_) => None,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(q) => Some(q.info()),
        }
    }
    /// The registration the local provider admitted for attempts, if any.
    pub fn device_registration(&self) -> Option<DeviceRegistration> {
        match &self.path {
            Path::Tcp(_) => None,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(q) => q.native.borrow().info.device_registration,
        }
    }
    pub fn max_message(&self) -> usize {
        self.limit
    }
    /// Largest exact tag accepted in either direction, inclusive. Framed TCP accepts all `u64` tags.
    pub fn max_tag(&self) -> u64 {
        self.max_tag
    }
    fn check_tag(&self, tag: u64) -> io::Result<()> {
        if tag > self.max_tag {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tag exceeds negotiated maximum",
            ));
        }
        Ok(())
    }
    /// Send the initialized prefix as one exact-tag message, returning the buffer
    /// on success or error. Completion permits local reuse, not peer consumption.
    /// Dropping the future does not release a buffer still owned by the provider.
    pub async fn send_tagged<B: IoBuf>(&self, tag: u64, buffer: B) -> BufResult<(), B> {
        if let Err(error) = self.check_tag(tag) {
            return (Err(error), buffer);
        }
        if buffer.bytes_init() > self.limit {
            return (Err(invalid("tagged message too large")), buffer);
        }
        match &self.path {
            Path::Tcp(t) => t.send(tag, buffer).await,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(q) => q.send(tag, buffer).await,
        }
    }
    /// Receive one matching message and return its byte count and the original buffer.
    /// Capacity bounds the message; truncation is an error. A longer initialized
    /// prefix is not shortened: use the count, not the buffer length, for this message.
    /// On error the buffer is reusable but its contents may have changed.
    pub async fn recv_tagged<B: IoBufMut>(&self, tag: u64, buffer: B) -> BufResult<usize, B> {
        self.recv_counted(tag, buffer, &mut 0).await
    }

    async fn recv_counted<B: IoBufMut>(&self, tag: u64, mut buffer: B, completed: &mut usize) -> BufResult<usize, B> {
        if let Err(error) = self.check_tag(tag) {
            return (Err(error), buffer);
        }
        let cap = buffer.bytes_total().min(self.limit);
        let (result, mut buffer) = match &self.path {
            Path::Tcp(t) => {
                let result = t.recv(tag, cap).await.map(|data| {
                    let count = data.len();
                    // SAFETY: recv rejected truncation. The inbox frame is a distinct
                    // allocation and IoBufMut grants exclusive access including spare space.
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.write_ptr(), count) };
                    *completed = count;
                    t.spare(data);
                    count
                });
                (result, buffer)
            }
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(q) => q.recv(tag, buffer, cap, completed).await,
        };
        if let Ok(n) = result {
            // SAFETY: the completed receive initialized exactly this bounded prefix.
            unsafe { buffer.set_init(n) };
        }
        (result, buffer)
    }
}
impl Drop for TaggedEndpoint {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort()
        }
        match &self.path {
            Path::Tcp(t) => t.fail("tagged session closed".into()),
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            Path::Ofi(q) => q.shutdown(),
        }
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::TcpListener;

    #[test]
    fn asymmetric_votes_agree_on_narrower_range() -> io::Result<()> {
        crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let narrow = async {
                let (stream, _) = listener.accept().await?;
                agree_max_tag(&stream, 14).await
            };
            let wide = async { agree_max_tag(&TcpStream::connect(addr).await?, 64).await };
            assert_eq!(futures_util::future::try_join(narrow, wide).await?, (0x3fff, 0x3fff));
            Ok(())
        })
    }
}
