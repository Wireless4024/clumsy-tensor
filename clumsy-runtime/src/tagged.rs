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
    rc::Rc,
};
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
use zerocopy::byteorder::big_endian::U32;
use zerocopy::{
    FromBytes,
    Immutable,
    IntoBytes,
    byteorder::big_endian::U16,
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
    /// Bits of the random stamp that every message of the session carries above its tag: 32 where the tag width
    /// the two ends agreed on, the narrower of their providers', is 48 bits or wider, down to 16 on a width of 32.
    /// A message that carries another stamp matches nothing, and the chance that a stray carries the same one is
    /// one in two to this power.
    pub stamp_bits: u8,
}
fn invalid(s: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}
const PROTOCOL: &[u8; 5] = b"CTAG\x03";
/// How a handshake begins, as it crosses: big-endian fields with nothing between them. What the
/// end offers its peer of its fabric follows, `offered` bytes of it.
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Hello {
    protocol: [u8; 5],
    /// One when the end refuses a session without the fabric, and zero otherwise.
    required: u8,
    offered: U16,
}
const HELLO: usize = size_of::<Hello>();
/// What an offer says between the identity of its fabric and the address of its end, as it
/// crosses: the longest message the end takes, and the number it drew for the session.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Offered {
    limit: U32,
    drawn: U32,
}
/// The tag of the one empty message each end sends as a fabric session opens.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
const OPENING: u16 = 0;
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
// A zero vote declines OFI. Otherwise each peer votes with its usable exact-tag width, and the session takes the
// narrower of the two: its stamp has what that width leaves above the caller's tag.
async fn agree_tag_bits(stream: &TcpStream, local_bits: u8) -> io::Result<u8> {
    stream.write_all(vec![local_bits]).await.0?;
    let peer_bits = read_exact(stream, 1).await?[0];
    if peer_bits > 64 {
        return Err(invalid("invalid tagged transport vote"));
    }
    Ok(local_bits.min(peer_bits))
}
/// 32 random bits, out of which a session takes the stamp of what one end receives. They keep an accident out:
/// a process of an earlier session that is still alive, or a stray endpoint. They are no secret.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
fn draw() -> u32 {
    use std::hash::{
        BuildHasher,
        Hasher,
    };
    std::collections::hash_map::RandomState::new().build_hasher().finish() as u32
}
/// One local session. Clone an `Rc<TaggedEndpoint>` to issue concurrent operations.
///
/// A session has two carriers. Its *words* ([`say`](Self::say), [`hear`](Self::hear)) always cross the stream it
/// was opened on, the one whose peer the caller verified. Its *messages* ([`send_tagged`](Self::send_tagged),
/// [`recv_tagged`](Self::recv_tagged)) cross the fabric when the peers agreed on one, and the stream otherwise.
/// On the stream both share one tag space, so give a tag to words or to messages, not to both. On a fabric a word
/// and a message have no order between them: a word said after a message was sent may be heard first, so do not
/// close on a word while a message is still to be taken.
///
/// Either carrier ending ends the other: the stream is how a session learns that its peer is gone. A fabric that
/// stops fails every message at once and closes this end's half of the stream, so this end says no more. The
/// peer's session ends on that and closes its half, and the words it had already said are heard before this end's
/// words end too. Until the peer has answered, a [`hear`](Self::hear) keeps waiting.
///
/// Cancellation requests do not release posted OFI buffers. If the provider
/// fails to close with operations still outstanding, those allocations are
/// retained and their waiters panic rather than return storage still in use.
pub struct TaggedEndpoint {
    words: Rc<tcp::Tcp>,
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    queue: Option<Rc<CompletionQueue>>,
    tasks: Box<[JoinHandle<()>]>,
    limit: usize,
}
impl TaggedEndpoint {
    /// Negotiate over a connected, exclusively owned bootstrap stream on both peers.
    ///
    /// Two ends that agree on a fabric then send one empty message each way, and `open` returns once it has taken
    /// the peer's and the provider has completed its own, which is not yet the peer taking it. A failure the
    /// provider reports for either ends it with that error, and no policy falls back to framed TCP then: both
    /// ends have agreed on the fabric by that point. Like the rest of the handshake it waits on the peer for as
    /// long as the stream stands, so a caller that cannot wait bounds `open` with a deadline of its own: a fabric
    /// that drops a message in silence, or a provider that keeps a send waiting, is otherwise a wait.
    ///
    /// Two ends that end up with no fabric between them, where one of them requires one, both fail with
    /// [`Unsupported`](io::ErrorKind::Unsupported): they have no provider in common, or one end could open none
    /// of its own for any reason, which that end's error says.
    pub async fn open(stream: TcpStream, policy: Policy) -> io::Result<Self> {
        Self::negotiate(stream, policy, None, 0).await
    }
    /// [`open`](Self::open) a session whose messages must hold `least` bytes each. A fabric whose messages hold
    /// less is no fabric the two ends have in common: both know its limit before either votes, so both decide
    /// the same and neither waits on the other's opening message.
    pub(crate) async fn open_for(stream: TcpStream, policy: Policy, least: usize) -> io::Result<Self> {
        debug_assert!(least <= MAX_MESSAGE);
        Self::negotiate(stream, policy, None, least).await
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
        Self::negotiate(stream, policy, Some(registration), 0).await
    }
    async fn negotiate(
        stream: TcpStream,
        policy: Policy,
        registration: Option<DeviceRegistration>,
        least: usize,
    ) -> io::Result<Self> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let ours = draw();
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        let (offer, mut why, native) = if policy != Policy::TcpOnly {
            match native::Native::open(stream.local_addr()?.ip(), registration) {
                Ok(n) => {
                    if n.identity.len() > 255 || n.addr.len() > 128 {
                        return Err(invalid("oversized provider identity"));
                    }
                    let mut offer = vec![n.identity.len() as u8];
                    offer.extend(&*n.identity);
                    let offered = Offered {
                        limit: U32::new(n.limit.min(MAX_MESSAGE) as u32),
                        drawn: U32::new(ours),
                    };
                    offer.extend(offered.as_bytes());
                    offer.extend(&*n.addr);
                    (offer, None, Some(n))
                }
                Err(e) => (Vec::new(), Some(e), None),
            }
        } else {
            (Vec::new(), None, None)
        };
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let _ = (registration, least);
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let (offer, why) = (Vec::<u8>::new(), None::<io::Error>);
        let hello = Hello {
            protocol: *PROTOCOL,
            required: u8::from(policy == Policy::RequireOfi),
            offered: U16::new(offer.len() as u16),
        };
        let mut hello = hello.as_bytes().to_vec();
        hello.extend(offer);
        stream.write_all(hello).await.0?;
        let header = read_exact(&stream, HELLO).await?;
        let header = Hello::read_from_bytes(&header).ok();
        let Some(header) = header.filter(|h| h.protocol == *PROTOCOL && h.required <= 1) else {
            return Err(invalid("incompatible tagged handshake"));
        };
        let required = header.required != 0 || policy == Policy::RequireOfi;
        let count = header.offered.get() as usize;
        if count > 392 {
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
            let Some(Ok((offered, addr))) = remote.get(end..).map(Offered::read_from_prefix) else {
                return Err(invalid("invalid OFI handshake"));
            };
            let theirs = offered.drawn.get();
            limit = n.limit.min(offered.limit.get() as usize).min(MAX_MESSAGE);
            if remote[1..end] != *n.identity {
                None
            } else if limit < least {
                let short = format!("a message of the fabric holds {limit} bytes, and the session needs {least}");
                why = Some(io::Error::other(short));
                None
            } else if n.insert(addr) {
                let bits = n.tag_bits;
                match CompletionQueue::new(n) {
                    Ok(q) => Some((q, bits, theirs)),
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
        let bits = cq.as_ref().map_or(0, |(_, bits, _)| *bits);
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        let bits = 0;
        let width = agree_tag_bits(&stream, bits).await?;
        if width != 0 {
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            {
                let (q, _, theirs) = cq.unwrap();
                q.native.borrow_mut().stamps(ours, theirs, width)?;
                let words = tcp::Tcp::new(stream.clone());
                let (poll, ended) = (q.clone(), words.clone());
                let events = crate::spawn(async move {
                    poll.clone().run().await;
                    ended.end(poll.over().to_string())
                });
                let (reader, ended) = (words.clone(), q.clone());
                let stream_end = crate::spawn(async move {
                    reader.clone().run().await;
                    ended.stop(reader.over().unwrap_or_else(|| "tagged reader stopped".into()))
                });
                let session = Self {
                    words,
                    queue: Some(q.clone()),
                    tasks: Box::new([events, stream_end]),
                    limit,
                };
                // One empty message each way before the session is handed out, so that a fabric that cannot
                // carry a message between these two endpoints shows here and not under the caller's first
                // transfer. It proves the path and nothing else: what keeps another sender out is the stamp.
                // The first failure ends the opening. The other half is then dropped with the session, whose
                // queue takes back what it had posted, and the peer finds the stream closed.
                let mut taken = 0;
                let heard = async { q.recv(OPENING, Vec::<u8>::new(), 0, &mut taken).await.0 };
                let said = async { q.send(OPENING, Vec::<u8>::new()).await.0 };
                futures_util::future::try_join(heard, said).await?;
                return Ok(session);
            }
        }
        if required {
            let none = "no common tagged OFI provider";
            let none = why.map_or_else(|| none.to_owned(), |why| format!("{none}: {why}"));
            return Err(io::Error::new(io::ErrorKind::Unsupported, none));
        }
        let words = tcp::Tcp::new(stream.clone());
        let reader = words.clone();
        let task = crate::spawn(reader.run());
        Ok(Self {
            words,
            #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
            queue: None,
            tasks: Box::new([task]),
            limit: MAX_MESSAGE,
        })
    }
    /// The fabric queue that carries the session's messages, when the peers agreed on one.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn queue(&self) -> Option<&Rc<CompletionQueue>> {
        self.queue.as_ref()
    }
    /// Stop the session's fabric for `cause`, as a provider that fails stops it.
    #[cfg(all(test, target_os = "linux", target_pointer_width = "64"))]
    pub(crate) fn stop_fabric(&self, cause: &str) {
        self.queue()
            .expect("the session's messages cross no fabric")
            .stop(cause)
    }
    /// What carries the session's messages. Its words cross the stream either way.
    pub fn transport(&self) -> Transport {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if self.queue.is_some() {
            return Transport::Ofi;
        }
        Transport::Tcp
    }
    /// Provider, local domain and loaded libfabric API version, or `None` for framed TCP.
    pub fn ofi_info(&self) -> Option<OfiInfo> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        return self.queue().map(|q| q.info());
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        None
    }
    /// The registration the local provider admitted for attempts, if any.
    pub fn device_registration(&self) -> Option<DeviceRegistration> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        return self.queue()?.native.borrow().info.device_registration;
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        None
    }
    pub fn max_message(&self) -> usize {
        self.limit
    }
    /// Send the initialized prefix as one exact-tag message, returning the buffer
    /// on success or error. Completion permits local reuse, not peer consumption.
    /// Dropping the future does not release a buffer still owned by the provider.
    pub async fn send_tagged<B: IoBuf>(&self, tag: u16, buffer: B) -> BufResult<(), B> {
        if buffer.bytes_init() > self.limit {
            return (Err(invalid("tagged message too large")), buffer);
        }
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(q) = self.queue() {
            return q.send(tag, buffer).await;
        }
        self.words.send(u64::from(tag), buffer).await
    }
    /// Send the initialized prefix as one word on the session's stream, whatever carries its messages. Words of
    /// one session arrive in the order they were said, and one said before the session closed is still heard.
    ///
    /// The stream's bounds are the session's: dropping this future part-way through a word, or a peer that leaves
    /// more words unheard than a session holds, ends the session and its fabric with it.
    pub async fn say<B: IoBuf>(&self, tag: u16, buffer: B) -> BufResult<(), B> {
        if buffer.bytes_init() > MAX_MESSAGE {
            return (Err(invalid("tagged message too large")), buffer);
        }
        self.words.send(u64::from(tag), buffer).await
    }
    /// Take one matching word off the session's stream: [`recv_tagged`](Self::recv_tagged)'s contract, for what
    /// the peer [said](Self::say).
    pub async fn hear<B: IoBufMut>(&self, tag: u16, mut buffer: B) -> BufResult<usize, B> {
        let cap = buffer.bytes_total().min(MAX_MESSAGE);
        self.framed(tag, buffer, cap, &mut 0).await
    }
    /// Receive one matching message and return its byte count and the original buffer.
    /// Capacity bounds the message; truncation is an error. A longer initialized
    /// prefix is not shortened: use the count, not the buffer length, for this message.
    /// On error the buffer is reusable but its contents may have changed.
    pub async fn recv_tagged<B: IoBufMut>(&self, tag: u16, buffer: B) -> BufResult<usize, B> {
        self.recv_counted(tag, buffer, &mut 0).await
    }

    /// Post a receive of one message under `tag` into `buffer` and return once the fabric holds it, so that a
    /// message the peer sends from then on finds it waiting. Only a session whose messages cross a fabric has
    /// something to hand a buffer to: on framed TCP this is [`Unsupported`](io::ErrorKind::Unsupported).
    pub(crate) async fn post_recv<B: IoBufMut>(
        &self,
        tag: u16,
        mut buffer: B,
    ) -> Result<PostedReceive<'_, B>, (io::Error, B)> {
        let cap = buffer.bytes_total().min(self.limit);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(q) = self.queue() {
            return match q.post_recv(tag, buffer, cap).await {
                Ok(posted) => Ok(PostedReceive { posted, cap }),
                Err((refused, buffer)) => {
                    let error = refused.result.err();
                    Err((error.unwrap_or_else(|| invalid("a receive was not posted")), buffer))
                }
            };
        }
        let _ = (tag, cap);
        Err((io::ErrorKind::Unsupported.into(), buffer))
    }

    async fn recv_counted<B: IoBufMut>(&self, tag: u16, mut buffer: B, completed: &mut usize) -> BufResult<usize, B> {
        let cap = buffer.bytes_total().min(self.limit);
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(q) = self.queue() {
            let (result, mut buffer) = q.recv(tag, buffer, cap, completed).await;
            if let Ok(n) = result {
                // SAFETY: the completed receive initialized exactly this bounded prefix.
                unsafe { buffer.set_init(n) };
            }
            return (result, buffer);
        }
        self.framed(tag, buffer, cap, completed).await
    }
    /// Take one frame of the stream under `tag` into `buffer`.
    async fn framed<B: IoBufMut>(
        &self,
        tag: u16,
        mut buffer: B,
        cap: usize,
        completed: &mut usize,
    ) -> BufResult<usize, B> {
        let result = self.words.recv(u64::from(tag), cap).await.map(|data| {
            let count = data.len();
            // SAFETY: recv rejected truncation. The inbox frame is a distinct
            // allocation and IoBufMut grants exclusive access including spare space.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.write_ptr(), count) };
            *completed = count;
            self.words.spare(data);
            count
        });
        if let Ok(n) = result {
            // SAFETY: the completed receive initialized exactly this bounded prefix.
            unsafe { buffer.set_init(n) };
        }
        (result, buffer)
    }
}
/// A receive that the fabric of a session holds for one message: what [`TaggedEndpoint::post_recv`] posted.
/// Dropping it asks the provider to cancel, and the session keeps the buffer until its fabric lets go of it.
pub(crate) struct PostedReceive<'a, B> {
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    posted: queue::Posted<'a, B>,
    #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
    posted: (std::convert::Infallible, std::marker::PhantomData<&'a B>),
    cap: usize,
}
impl<B: IoBufMut> PostedReceive<'_, B> {
    /// Wait for the message: its byte count and the buffer, as [`TaggedEndpoint::recv_tagged`] gives them.
    pub(crate) async fn taken(self) -> BufResult<usize, B> {
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        {
            let (event, mut buffer) = self.posted.done().await;
            let taken = event.received(self.cap, &mut 0);
            if let Ok(n) = taken {
                // SAFETY: the completed receive initialized exactly this bounded prefix.
                unsafe { buffer.set_init(n) };
            }
            (taken, buffer)
        }
        #[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
        {
            let _ = self.cap;
            match self.posted.0 {}
        }
    }
}
impl Drop for TaggedEndpoint {
    fn drop(&mut self) {
        for task in &self.tasks {
            task.abort()
        }
        self.words.fail("tagged session closed".into());
        #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
        if let Some(q) = self.queue() {
            q.stop("tagged session closed")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::TcpListener;

    #[test]
    fn the_bytes_of_a_handshake_are_its_fields_in_order() {
        let hello = Hello {
            protocol: *PROTOCOL,
            required: 1,
            offered: U16::new(0x0102),
        };
        assert_eq!(hello.as_bytes(), [b'C', b'T', b'A', b'G', 3, 1, 1, 2]);
        assert_eq!((HELLO, align_of::<Hello>()), (8, 1));
        assert!(Hello::read_from_bytes(&hello.as_bytes()[..HELLO - 1]).is_err());
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn the_bytes_of_an_offer_are_the_limit_and_then_the_drawn_number() {
        let offered = Offered {
            limit: U32::new(0x0102_0304),
            drawn: U32::new(0x0506_0708),
        };
        let mut offer = offered.as_bytes().to_vec();
        assert_eq!(offer, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(align_of::<Offered>(), 1);
        offer.extend(b"address");
        let Ok((read, address)) = Offered::read_from_prefix(&offer[..]) else {
            panic!("a whole offer is read");
        };
        assert_eq!(
            (read.limit.get(), read.drawn.get(), address),
            (0x0102_0304, 0x0506_0708, &b"address"[..])
        );
        assert!(Offered::read_from_prefix(&offer[..7]).is_err());
    }

    /// The two ends of one session over a stream of this host, each opened under `policy`.
    pub(super) async fn pair(policy: Policy) -> io::Result<(TaggedEndpoint, TaggedEndpoint)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let accepted = async { TaggedEndpoint::open(listener.accept().await?.0, policy).await };
        let connected = async { TaggedEndpoint::open(TcpStream::connect(addr).await?, policy).await };
        futures_util::future::try_join(accepted, connected).await
    }
    /// What `end` hears next under `tag`.
    pub(super) async fn heard(end: &TaggedEndpoint, tag: u16) -> io::Result<Vec<u8>> {
        let (read, word) = end.hear(tag, Vec::with_capacity(16)).await;
        read.map(|_| word)
    }

    #[test]
    fn a_word_said_before_the_close_is_heard() -> io::Result<()> {
        crate::run(async {
            let (leaving, staying) = pair(Policy::TcpOnly).await?;
            leaving.say(1, b"goodbye".to_vec()).await.0?;
            drop(leaving);
            assert_eq!(heard(&staying, 1).await?, b"goodbye");
            assert!(heard(&staying, 1).await.is_err());
            Ok(())
        })
    }

    #[test]
    fn asymmetric_votes_agree_on_the_narrower_width() -> io::Result<()> {
        crate::run(async {
            let listener = TcpListener::bind("127.0.0.1:0").await?;
            let addr = listener.local_addr()?;
            let narrow = async {
                let (stream, _) = listener.accept().await?;
                agree_tag_bits(&stream, 40).await
            };
            let wide = async { agree_tag_bits(&TcpStream::connect(addr).await?, 64).await };
            assert_eq!(futures_util::future::try_join(narrow, wide).await?, (40, 40));
            Ok(())
        })
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn a_stamp_takes_what_the_width_leaves_above_the_tag_and_is_never_nothing() {
        use native::{
            stamp,
            stamp_bits,
        };
        assert_eq!(
            [0, 16, 31, 32, 40, 48, 64].map(stamp_bits),
            [None, None, None, Some(16), Some(24), Some(32), Some(32)]
        );
        for (width, bits) in [(32, 16), (40, 24), (48, 32), (64, 32)] {
            for drawn in [0, 1, 0x8000_0000, u32::MAX] {
                let posted = stamp(drawn, bits) | u64::from(u16::MAX);
                // The caller's tag keeps its 16 bits, the stamp is above them and within the width.
                assert_eq!(posted & 0xffff, 0xffff);
                assert_ne!(stamp(drawn, bits), 0, "a stamp of nothing would let a plain tag match");
                assert_eq!(stamp(drawn, bits) & 0xffff, 0);
                assert_eq!(posted.checked_shr(width).unwrap_or(0), 0, "width {width}");
            }
        }
        // Two draws that differ only in the highest bit a session keeps give two stamps.
        assert_ne!(stamp(1 << 15, 16), stamp(0, 16));
        assert_ne!(stamp(1 << 31, 32), stamp(0, 32));
    }
}
