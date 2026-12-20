//! The hand-off: how the payload of one exchange gets from its sender to its receiver.

use core::cell::RefCell;
use core::future::{
    Future,
    poll_fn,
};
use core::pin::Pin;
use core::task::{
    Poll,
    Waker,
};
use std::collections::HashMap;

use super::ExchangeKey;
use crate::Result;

/// Carries payloads between coordinates under their logical keys.
///
/// A payload is bytes with no header: the plan entry its key names says what they are. The
/// sender keeps no reference to what it handed over, so nothing it does afterwards reaches the
/// receiver.
pub trait Exchange {
    /// Hand `bytes` over to the receiver `key` names. A key carries one payload.
    fn send(&self, key: ExchangeKey, bytes: Vec<u8>) -> Result<()>;

    /// Wait for the payload `key` names.
    fn receive(&self, key: ExchangeKey) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + '_>>;
}

/// A hand-off between coordinates that run as tasks of one thread.
#[derive(Debug, Default)]
pub struct LocalExchange {
    slots: RefCell<HashMap<ExchangeKey, Slot>>,
}

#[derive(Debug)]
enum Slot {
    Ready(Vec<u8>),
    /// The receiver arrived first.
    Waiting(Waker),
}

impl LocalExchange {
    pub fn new() -> Self {
        Self::default()
    }

    /// The payloads handed over and not yet received.
    pub fn pending(&self) -> usize {
        let slots = self.slots.borrow();
        slots.values().filter(|slot| matches!(slot, Slot::Ready(_))).count()
    }
}

impl Exchange for LocalExchange {
    fn send(&self, key: ExchangeKey, bytes: Vec<u8>) -> Result<()> {
        match self.slots.borrow_mut().insert(key, Slot::Ready(bytes)) {
            Some(Slot::Ready(_)) => anyhow::bail!("{key:?} already carries a payload"),
            Some(Slot::Waiting(receiver)) => receiver.wake(),
            None => {}
        }
        Ok(())
    }

    fn receive(&self, key: ExchangeKey) -> Pin<Box<dyn Future<Output = Result<Vec<u8>>> + '_>> {
        Box::pin(poll_fn(move |context| {
            let mut slots = self.slots.borrow_mut();
            match slots.remove(&key) {
                Some(Slot::Ready(bytes)) => Poll::Ready(Ok(bytes)),
                Some(Slot::Waiting(_)) | None => {
                    slots.insert(key, Slot::Waiting(context.waker().clone()));
                    Poll::Pending
                }
            }
        }))
    }
}
