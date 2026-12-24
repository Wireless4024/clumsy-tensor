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
/// A frame of this many bytes or more is read into a buffer the session keeps. Memory of
/// that size is new to the process each time it is allocated, and its pages cost more to
/// take and give back than the frame costs to read.
const KEPT_FRAME: usize = 128 << 10;
/// The most bytes of buffers a session keeps between frames.
const KEPT_BYTES: usize = MAX_MESSAGE;
struct State {
    messages: VecDeque<(u64, Vec<u8>)>,
    size: usize,
    /// The buffers of large frames that were taken, for the frames to come.
    spare: Vec<Vec<u8>>,
    waiters: Vec<(u64, u64, Waker)>,
    next: u64,
    error: Option<String>,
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
                spare: Vec::new(),
                waiters: Vec::new(),
                next: 0,
                error: None,
            }),
        })
    }
    pub fn fail(&self, msg: String) {
        let mut s = self.state.borrow_mut();
        if s.error.is_some() {
            return;
        }
        s.error = Some(msg);
        let wakes = std::mem::take(&mut s.waiters);
        drop(s);
        let _ = self.socket.shutdown(Shutdown::Both);
        for (_, _, w) in wakes {
            w.wake()
        }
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
            let header = read_exact(&self.socket, 12).await?;
            let tag = u64::from_be_bytes(header[..8].try_into().unwrap());
            let len = u32::from_be_bytes(header[8..].try_into().unwrap()) as usize;
            if len > MAX_MESSAGE {
                return Err(invalid("tagged message too large"));
            }
            {
                let s = self.state.borrow();
                if s.messages.len() >= 1024 || s.size + len > MAX_MESSAGE * 2 {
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
    /// Read the `len` bytes of a frame, into a kept buffer when the frame is large. The buffer
    /// is at most twice as long as the frame: the inbox counts what its frames carry, so the
    /// frames that wait in it hold no more than twice the bytes it is bounded by.
    async fn frame(&self, len: usize) -> io::Result<Vec<u8>> {
        if len < KEPT_FRAME {
            return read_exact(&self.socket, len).await;
        }
        let kept = {
            let mut s = self.state.borrow_mut();
            let fits = |spare: &Vec<u8>| spare.capacity() >= len && spare.capacity() / 2 <= len;
            let fits = s.spare.iter().position(fits);
            fits.map(|fits| s.spare.swap_remove(fits))
        };
        let mut data = kept.unwrap_or_default();
        data.resize(len, 0);
        fill(&self.socket, &mut data).await?;
        Ok(data)
    }
    /// Keep the buffer of a large frame that was taken, as far as the session keeps any.
    pub fn spare(&self, frame: Vec<u8>) {
        let mut s = self.state.borrow_mut();
        let kept: usize = s.spare.iter().map(Vec::capacity).sum();
        if frame.capacity() >= KEPT_FRAME && kept + frame.capacity() <= KEPT_BYTES {
            s.spare.push(frame);
        }
    }
    pub async fn send<B: IoBuf>(&self, tag: u64, data: B) -> BufResult<(), B> {
        let _permit = self.writes.acquire().await;
        let mut header = [0; 12];
        header[..8].copy_from_slice(&tag.to_be_bytes());
        header[8..].copy_from_slice(&(data.bytes_init() as u32).to_be_bytes());
        // Cancelling a partially written frame invalidates the session; never reuse the suffix as a header.
        struct Frame<'a>(Option<&'a Tcp>);
        impl Drop for Frame<'_> {
            fn drop(&mut self) {
                if let Some(t) = self.0 {
                    t.fail("incomplete tagged TCP frame".into())
                }
            }
        }
        let mut guard = Frame(Some(self));
        if let Err(error) = self.socket.write_all(Box::<[u8]>::from(header)).await.0 {
            return (Err(error), data);
        }
        let result = self.socket.write_all(data).await;
        if result.0.is_ok() {
            guard.0 = None;
        }
        result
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
