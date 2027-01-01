//! The hand-off: how the payload of one exchange gets from its sender to its receiver.

use core::cell::RefCell;
use core::future::poll_fn;
use core::task::{
    Poll,
    Waker,
};
use std::collections::HashMap;
use std::rc::Rc;

use futures_util::FutureExt as _;
use futures_util::future::LocalBoxFuture;

use super::{
    ExchangeKey,
    MeshAxis,
    MeshCoord,
    Transition,
    ValueLabel,
};
use crate::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use crate::{
    DType,
    Device,
    Result,
    Tensor,
};

/// What the receiver of an exchange expects and where it wants it.
#[derive(Clone, Copy, Debug)]
pub struct Landing<'a> {
    /// The element type of the payload.
    pub dtype: DType,
    /// The shape of the receiver's local tensor.
    pub dims: &'a [usize],
    /// The device the received tensor lives on.
    pub device: &'a Device,
}

impl Landing<'_> {
    // Called by `cohort` and `joined` only, which `wasm32` leaves out.
    #[cfg(not(target_arch = "wasm32"))]
    /// How many bytes a payload of this landing is, or `None` when it is larger than memory.
    pub(super) fn bytes(&self) -> Option<usize> {
        let elements = self.dims.iter().try_fold(1usize, |count, dim| count.checked_mul(*dim));
        self.dtype.storage_bytes(elements?)
    }
}

/// Carries payloads between coordinates under their logical keys.
///
/// A payload is the logical values of a tensor in row-major order, with no header. The
/// receiver derives the [`Landing`] from the agreed row or schedule for that key. What
/// arrives is fresh storage that shares nothing with the sender's tensor, so nothing the
/// sender does afterwards reaches the receiver. A key carries one payload, and one receiver
/// waits for it.
///
/// A carrier may hold a send until its receiver waits, so the sends and the receives of one
/// exchange are polled together.
pub trait Exchange {
    /// Hand the values of `payload` over to the receiver `key` names. The future ends when the
    /// carrier no longer reads `payload`.
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>>;

    /// Wait for the payload `key` names and land it as `landing` says.
    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>>;

    /// Distribute the root's value along one axis, when the carrier owns the
    /// membership of the exchange. Only the root supplies `source`. `None` uses
    /// ordinary pairwise hand-offs to all peers on the axis.
    fn broadcast<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        root: (MeshAxis, u32),
        source: Option<&'a Tensor>,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        let _ = (pass, entry, at, root, source, landing);
        None
    }

    /// The sum of the terms the coordinates along `axis` hold of entry `entry` of pass `pass`,
    /// when this carrier adds such terms in one place and hands every coordinate the result:
    /// `term` is the one of the coordinate `at`, and the sum lands as `landing` says. `None`
    /// when the coordinates hand their terms to each other and each adds them itself, which
    /// is what a carrier does unless it says otherwise.
    ///
    /// Either way the terms are added in ascending index order along the axis.
    fn sum<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        axis: MeshAxis,
        term: &'a Tensor,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        let _ = (pass, entry, at, axis, term, landing);
        None
    }

    /// A carrier-owned all-gather or sum reduce-scatter. `shard` describes the
    /// cut side (input for gather, result for scatter). As with `sum`, `None`
    /// leaves the exchange to the ordinary pairwise hand-offs.
    fn shards<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        transition: &'a Transition,
        shard: &'a ValueLabel,
        source: &'a Tensor,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        let _ = (pass, entry, at, transition, shard, source);
        None
    }

    /// End every hand-off, waiting or still to come, with `cause`. A run that fails or is
    /// dropped part-way calls this, so no coordinate waits for what will never be sent.
    fn poison(&self, cause: &str);
}

/// Poisons the exchange of a pass that does not reach its end.
/// Keep one guard across the gaps between local runs and transfers when
/// several of them form one ordered pass. Call [`Self::end`] on completion.
#[must_use]
pub struct Underway {
    exchange: Rc<dyn Exchange>,
    ended: bool,
}

impl Underway {
    pub fn new(exchange: Rc<dyn Exchange>) -> Self {
        Self { exchange, ended: false }
    }

    /// The pass ended as `outcome` says. A failure poisons the exchange with its cause.
    pub fn end<T>(mut self, outcome: Result<T>) -> Result<T> {
        self.ended = true;
        if let Err(error) = &outcome {
            self.exchange.poison(&format!("{error:#}"));
        }
        outcome
    }
}

impl Drop for Underway {
    fn drop(&mut self) {
        if !self.ended {
            self.exchange
                .poison("a coordinate dropped its run before the run ended");
        }
    }
}

/// A hand-off between coordinates that run as tasks of one thread. A payload crosses as
/// little-endian bytes read back from the sender's device.
#[derive(Debug, Default)]
pub struct LocalExchange {
    inbox: Inbox<ExchangeKey>,
}

/// A keyed rendezvous shared by local hand-offs and worker messages. The sender
/// or receiver can arrive first; never wake a task while holding the borrow.
#[derive(Debug)]
pub(super) struct Inbox<K> {
    state: RefCell<State<K>>,
}

impl<K> Default for Inbox<K> {
    fn default() -> Self {
        Self {
            state: RefCell::new(State {
                slots: HashMap::new(),
                poisoned: None,
            }),
        }
    }
}

#[derive(Debug)]
struct State<K> {
    slots: HashMap<K, Slot>,
    /// Why nothing is carried any more.
    poisoned: Option<Box<str>>,
}

#[derive(Debug)]
enum Slot {
    Ready(Box<[u8]>),
    /// The receiver arrived first.
    Waiting(Waker),
}

impl<K> State<K> {
    fn check(&self) -> Result<()> {
        match &self.poisoned {
            Some(cause) => anyhow::bail!("the exchange carries nothing any more: {cause}"),
            None => Ok(()),
        }
    }
}

impl LocalExchange {
    pub fn new() -> Self {
        Self::default()
    }

    /// The payloads handed over and not yet received.
    pub fn pending(&self) -> usize {
        self.inbox
            .state
            .borrow()
            .slots
            .values()
            .filter(|slot| matches!(slot, Slot::Ready(_)))
            .count()
    }
}

impl<K: Copy + std::fmt::Debug + Eq + std::hash::Hash> Inbox<K> {
    pub(super) fn check(&self) -> Result<()> {
        self.state.borrow().check()
    }

    pub(super) fn put(&self, key: K, bytes: Box<[u8]>) -> Result<()> {
        let before = {
            let mut state = self.state.borrow_mut();
            state.check()?;
            if matches!(state.slots.get(&key), Some(Slot::Ready(_))) {
                anyhow::bail!("{key:?} already carries a payload");
            }
            state.slots.insert(key, Slot::Ready(bytes))
        };
        // The state is released first: a waker may poll its receiver at once.
        if let Some(Slot::Waiting(receiver)) = before {
            receiver.wake();
        }
        Ok(())
    }

    pub(super) async fn take(&self, key: K) -> Result<Box<[u8]>> {
        poll_fn(|context| {
            let mut state = self.state.borrow_mut();
            if let Err(poisoned) = state.check() {
                return Poll::Ready(Err(poisoned));
            }
            match state.slots.remove(&key) {
                Some(Slot::Ready(bytes)) => Poll::Ready(Ok(bytes)),
                Some(Slot::Waiting(_)) | None => {
                    state.slots.insert(key, Slot::Waiting(context.waker().clone()));
                    Poll::Pending
                }
            }
        })
        .await
    }

    pub(super) fn poison(&self, cause: &str) -> bool {
        let waiting: Vec<Waker> = {
            let mut state = self.state.borrow_mut();
            // The first cause is the one that explains the rest.
            if state.poisoned.is_some() {
                return false;
            }
            state.poisoned = Some(cause.into());
            let mut waiting = Vec::new();
            // A payload handed over stays counted by `pending`: no receive takes it any more.
            state.slots.retain(|_, slot| match slot {
                Slot::Ready(_) => true,
                Slot::Waiting(receiver) => {
                    waiting.push(receiver.clone());
                    false
                }
            });
            waiting
        };
        for receiver in waiting {
            receiver.wake();
        }
        true
    }
}

impl Exchange for LocalExchange {
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            self.inbox.check()?;
            self.inbox.put(key, to_le_bytes(payload).await?.into_boxed_slice())
        }
        .boxed_local()
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move {
            let bytes = self.inbox.take(key).await?;
            from_le_bytes(&bytes, landing.dtype, landing.dims, landing.device).await
        }
        .boxed_local()
    }

    fn poison(&self, cause: &str) {
        self.inbox.poison(cause);
    }
}
