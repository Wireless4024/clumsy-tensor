use super::{
    MAX_MESSAGE,
    fill,
    invalid,
    read_exact,
};
use crate::{
    BufResult,
    IoBuf,
    net::TcpStream,
    sync::LocalSemaphore,
};
use std::{
    cell::RefCell,
    collections::VecDeque,
    io,
    net::Shutdown,
    rc::Rc,
    task::{
        Poll,
        Waker,
    },
};
use zerocopy::{
    FromBytes,
    Immutable,
    IntoBytes,
    byteorder::big_endian::{
        U32,
        U64,
    },
};
/// What comes before the bytes of a frame, as it crosses: big-endian fields with nothing between
/// them.
#[derive(FromBytes, IntoBytes, Immutable)]
#[repr(C)]
struct Header {
    tag: U64,
    length: U32,
}
const HEADER: usize = size_of::<Header>();
/// A frame of this many bytes or more is read into a buffer the session keeps. An allocator
/// may hand memory of that size out as new pages each time and give them back when it is
/// freed, depending on what the process allocated before, and such pages cost more to take
/// and give back than the frame costs to read.
const KEPT_FRAME: usize = 128 << 10;
/// The most bytes of frames that wait unread in a session's inbox.
const INBOX_BYTES: usize = MAX_MESSAGE * 2;
/// The most bytes of buffers a session keeps between frames: as many as may wait in its
/// inbox, so that the frames of one burst all find the buffers of the burst before.
const KEPT_BYTES: usize = INBOX_BYTES;

/// Take from `spare` a buffer for a frame of `len` bytes: one that holds the frame and is at
/// most twice as long. The inbox counts what its frames carry, so the frames that wait in it
/// hold no more than twice the bytes it is bounded by.
fn kept(spare: &mut VecDeque<Vec<u8>>, len: usize) -> Option<Vec<u8>> {
    let fits = |spare: &Vec<u8>| spare.capacity() >= len && spare.capacity() / 2 <= len;
    let fits = spare.iter().position(fits)?;
    spare.remove(fits)
}

/// Keep `frame` in `spare` for the frames to come, in place of the buffers kept longest ago
/// when there is no room for it beside them: a session keeps buffers for the frames it reads
/// now, not for the ones it read once.
fn keep(spare: &mut VecDeque<Vec<u8>>, frame: Vec<u8>) {
    if !(KEPT_FRAME..=KEPT_BYTES).contains(&frame.capacity()) {
        return;
    }
    let mut held: usize = spare.iter().map(Vec::capacity).sum();
    while held + frame.capacity() > KEPT_BYTES {
        let Some(oldest) = spare.pop_front() else { break };
        held -= oldest.capacity();
    }
    spare.push_back(frame);
}
struct State {
    messages: VecDeque<(u64, Vec<u8>)>,
    size: usize,
    /// The buffers of large frames that were taken, for the frames to come: the one kept
    /// last is at the back.
    spare: VecDeque<Vec<u8>>,
    waiters: Vec<(u64, u64, Waker)>,
    next: u64,
    error: Option<String>,
    /// Why the fabric is ending the session, while frames may still be unread.
    ending: Option<String>,
}
pub(super) struct Tcp {
    socket: TcpStream,
    writes: LocalSemaphore,
    state: RefCell<State>,
}
impl Tcp {
    pub fn new(socket: TcpStream) -> Rc<Self> {
        Rc::new(Self {
            socket,
            writes: LocalSemaphore::new(1),
            state: RefCell::new(State {
                messages: VecDeque::new(),
                size: 0,
                spare: VecDeque::new(),
                waiters: Vec::new(),
                next: 0,
                error: None,
                ending: None,
            }),
        })
    }
    /// End the session for `cause` once what the peer has already written is read. This end writes no more, which
    /// the peer answers by closing, and the reader [fails](Self::fail) the session with `cause` when it reaches
    /// the end: a frame that waits unread in the socket is still taken. A wait for a frame lasts until the peer
    /// has answered, so a peer that does not run keeps it.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    pub fn end(&self, cause: String) {
        let mut s = self.state.borrow_mut();
        if s.error.is_some() || s.ending.is_some() {
            return;
        }
        s.ending = Some(cause);
        drop(s);
        let _ = self.socket.shutdown(Shutdown::Write);
    }
    /// End the session now. Frames that were read stay to be taken, and every wait past them gives the cause:
    /// the fabric's reason when it is already ending the session, and `msg` otherwise.
    pub fn fail(&self, msg: String) {
        let mut s = self.state.borrow_mut();
        if s.error.is_some() {
            return;
        }
        s.error = Some(s.ending.take().unwrap_or(msg));
        let wakes = std::mem::take(&mut s.waiters);
        drop(s);
        let _ = self.socket.shutdown(Shutdown::Both);
        for (_, _, w) in wakes {
            w.wake()
        }
    }
    /// Why the session writes no more, once it is ending or has ended.
    pub fn over(&self) -> Option<String> {
        let s = self.state.borrow();
        s.ending.clone().or_else(|| s.error.clone())
    }
    pub fn run(self: Rc<Self>) -> impl Future<Output = ()> {
        struct Reader(Rc<Tcp>);
        impl Drop for Reader {
            fn drop(&mut self) {
                self.0.fail("tagged reader stopped".into())
            }
        }
        let reader = Reader(self);
        async move {
            if let Err(e) = reader.0.reader().await {
                reader.0.fail(e.to_string())
            }
            drop(reader);
        }
    }
    async fn reader(&self) -> io::Result<()> {
        loop {
            let Ok(header) = Header::read_from_bytes(&read_exact(&self.socket, HEADER).await?) else {
                return Err(invalid("a tagged TCP frame header is cut short"));
            };
            let (tag, len) = (header.tag.get(), header.length.get() as usize);
            if len > MAX_MESSAGE {
                return Err(invalid("tagged message too large"));
            }
            {
                let s = self.state.borrow();
                if s.messages.len() >= 1024 || s.size + len > INBOX_BYTES {
                    return Err(invalid("tagged inbox full"));
                }
            }
            let data = self.frame(len).await?;
            let mut s = self.state.borrow_mut();
            s.size += len;
            s.messages.push_back((tag, data));
            let wakes = s
                .waiters
                .iter()
                .filter(|(_, t, _)| *t == tag)
                .map(|(_, _, w)| w.clone())
                .collect::<Vec<_>>();
            drop(s);
            for w in wakes {
                w.wake()
            }
        }
    }
    /// Read the `len` bytes of a frame, into a [kept](kept) buffer when the frame is large.
    async fn frame(&self, len: usize) -> io::Result<Vec<u8>> {
        if len < KEPT_FRAME {
            return read_exact(&self.socket, len).await;
        }
        let kept = kept(&mut self.state.borrow_mut().spare, len);
        let mut data = kept.unwrap_or_default();
        data.resize(len, 0);
        fill(&self.socket, &mut data).await?;
        Ok(data)
    }
    /// [Keep](keep) the buffer of a large frame that was taken.
    pub fn spare(&self, frame: Vec<u8>) {
        keep(&mut self.state.borrow_mut().spare, frame);
    }
    pub async fn send<B: IoBuf>(&self, tag: u64, data: B) -> BufResult<(), B> {
        let _permit = self.writes.acquire().await;
        // A session that is ending or has ended writes no more, and says why. What the peer of an ending one had
        // written is still to be read, so the refusal leaves the session as it is.
        if let Some(cause) = self.over() {
            return (Err(io::Error::other(cause)), data);
        }
        let header = Header {
            tag: U64::new(tag),
            length: U32::new(data.bytes_init() as u32),
        };
        // Cancelling a partially written frame invalidates the session; never reuse the suffix as a header.
        struct Frame<'a>(Option<&'a Tcp>);
        impl Drop for Frame<'_> {
            fn drop(&mut self) {
                // A session that is ending has closed this half already, and still reads what its peer wrote.
                if let Some(t) = self.0
                    && t.state.borrow().ending.is_none()
                {
                    t.fail("incomplete tagged TCP frame".into())
                }
            }
        }
        let mut guard = Frame(Some(self));
        // A write that fails once the session is ending or has ended met a socket the session itself closed:
        // why the session ends is the answer, and what the socket says of a closed half is not.
        let cut = |error: io::Error| self.over().map_or(error, io::Error::other);
        if let Err(error) = self.socket.write_all(Box::<[u8]>::from(header.as_bytes())).await.0 {
            return (Err(cut(error)), data);
        }
        let (written, data) = self.socket.write_all(data).await;
        if written.is_ok() {
            guard.0 = None;
        }
        (written.map_err(cut), data)
    }
    pub async fn recv(&self, tag: u64, capacity: usize) -> io::Result<Vec<u8>> {
        struct Wait<'a>(&'a Tcp, u64);
        impl Drop for Wait<'_> {
            fn drop(&mut self) {
                let mut s = self.0.state.borrow_mut();
                if let Some(i) = s.waiters.iter().position(|v| v.0 == self.1) {
                    let (_, tag, _) = s.waiters.remove(i);
                    let next = s
                        .messages
                        .iter()
                        .any(|(t, _)| *t == tag)
                        .then(|| s.waiters.iter().find(|(_, t, _)| *t == tag).map(|v| v.2.clone()))
                        .flatten();
                    drop(s);
                    if let Some(w) = next {
                        w.wake()
                    }
                }
            }
        }
        let id = {
            let mut s = self.state.borrow_mut();
            s.next = s.next.checked_add(1).ok_or_else(|| invalid("waiter id exhausted"))?;
            s.next
        };
        let _wait = Wait(self, id);
        std::future::poll_fn(|cx| {
            let mut s = self.state.borrow_mut();
            // A later waiter must not steal an earlier posted receive's frame
            // simply because the executor polled its waker first.
            if !s.waiters.iter().any(|(other, t, _)| *t == tag && *other < id)
                && let Some(i) = s.messages.iter().position(|(t, _)| *t == tag)
            {
                let (_, bytes) = s.messages.remove(i).unwrap();
                s.size -= bytes.len();
                return Poll::Ready(if bytes.len() > capacity {
                    Err(invalid("tagged receive truncated"))
                } else {
                    Ok(bytes)
                });
            }
            if let Some(e) = &s.error {
                return Poll::Ready(Err(io::Error::other(e.clone())));
            }
            if let Some(v) = s.waiters.iter_mut().find(|v| v.0 == id) {
                v.2.clone_from(cx.waker())
            } else {
                s.waiters.push((id, tag, cx.waker().clone()))
            }
            Poll::Pending
        })
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bytes_of_a_header_are_the_tag_and_then_the_length() {
        let header = Header {
            tag: U64::new(0x0102_0304_0506_0708),
            length: U32::new(0x090a_0b0c),
        };
        assert_eq!(header.as_bytes(), [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!((HEADER, align_of::<Header>()), (12, 1));
        let Ok(read) = Header::read_from_bytes(header.as_bytes()) else {
            panic!("a whole header is read");
        };
        assert_eq!(
            (read.tag.get(), read.length.get()),
            (0x0102_0304_0506_0708, 0x090a_0b0c)
        );
        assert!(Header::read_from_bytes(&header.as_bytes()[..HEADER - 1]).is_err());
    }

    fn lengths(spare: &VecDeque<Vec<u8>>) -> Vec<usize> {
        spare.iter().map(Vec::capacity).collect()
    }

    #[test]
    fn a_session_keeps_buffers_for_the_frames_it_reads_now() {
        const MIB: usize = 1 << 20;
        let mut spare = VecDeque::new();
        // A burst of frames as long as an inbox holds leaves all its buffers behind.
        for _ in 0..INBOX_BYTES / (4 * MIB) {
            keep(&mut spare, Vec::with_capacity(4 * MIB));
        }
        assert_eq!(lengths(&spare), [4 * MIB; INBOX_BYTES / (4 * MIB)]);
        // A shorter frame takes none of them, since it would hold four times its bytes, and
        // its own buffer is kept in place of the one kept longest ago.
        assert!(kept(&mut spare, MIB).is_none());
        keep(&mut spare, Vec::with_capacity(MIB));
        assert_eq!(spare.len(), INBOX_BYTES / (4 * MIB));
        assert_eq!(spare.back().map(Vec::capacity), Some(MIB));
        // The next frame of that length finds it, and so does one a little shorter.
        let found = kept(&mut spare, MIB).unwrap();
        assert_eq!(found.capacity(), MIB);
        keep(&mut spare, found);
        assert_eq!(kept(&mut spare, MIB - MIB / 4).map(|found| found.capacity()), Some(MIB));
        // A frame takes a buffer at most twice its length, and never a shorter one.
        assert_eq!(kept(&mut spare, 2 * MIB).map(|found| found.capacity()), Some(4 * MIB));
        assert!(kept(&mut spare, 2 * MIB - 1).is_none());
        assert!(kept(&mut spare, 4 * MIB + 1).is_none());
        // A small frame's buffer is not kept, and neither is one longer than all that is.
        let before = lengths(&spare);
        keep(&mut spare, Vec::with_capacity(KEPT_FRAME - 1));
        keep(&mut spare, Vec::with_capacity(KEPT_BYTES + 1));
        assert_eq!(lengths(&spare), before);
    }
}
