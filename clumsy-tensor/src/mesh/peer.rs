//! A fixed pair of replicas, each in its own Wasm instance. Control messages
//! follow the order of World calls; tensor transfers may be polled in any order.
use super::{
    Decided,
    Exchange,
    ExchangeKey,
    Landing,
    MeshCoord,
    SemanticPlan,
    Underway,
    handoff::Inbox,
};
use crate::{
    Result,
    Tensor,
    bytes::{
        from_le_bytes,
        to_le_bytes,
    },
};
use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_runtime::window::{
    self,
    Outcome,
    Verdict,
};
use futures_util::{
    FutureExt,
    future::LocalBoxFuture,
};
use serde::{
    Deserialize,
    Serialize,
};
use std::{
    borrow::Cow,
    cell::Cell,
    rc::Rc,
};

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
enum Key {
    Control(u64),
    Tensor { pass: u64, entry: u32 },
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
enum Control<'a> {
    Plan([u8; 32]),
    Start(u32),
    Open {
        number: u64,
        state: u64,
        note: Cow<'a, [u8]>,
    },
    Report {
        number: u64,
        held: bool,
        note: Cow<'a, [u8]>,
    },
    Decision {
        number: u64,
        commit: bool,
        note: Cow<'a, [u8]>,
    },
    Finish,
}

const DATA: u8 = 0;
const CONTROL: u8 = 1;
const ABORT: u8 = 2;

/// Send one binary message. The slices are the payload and its short trailer;
/// the host copies them into one transferable buffer before returning.
type Post = dyn Fn(&[u8], &[u8]) -> Result<()>;

/// One end of a reliable ordered binary channel between two browser workers.
///
/// Give each end to `World::pair`. Forward each complete message to [`Self::deliver`]
/// on the other worker, and call [`Exchange::poison`] on disconnect or cancellation.
/// Use a fresh pair per session. This does not require shared Wasm memory.
pub struct PeerExchange {
    replica: u32,
    post: Box<Post>,
    inbox: Inbox<Key>,
    arrived: Cell<u64>,
    consumed: Cell<u64>,
}

impl PeerExchange {
    /// `replica` is 0 or 1. `post` must send its two slices concatenated, in order.
    pub fn new(replica: u32, post: impl Fn(&[u8], &[u8]) -> Result<()> + 'static) -> Result<Rc<Self>> {
        ensure!(replica < 2, "expected replica 0 or 1");
        Ok(Rc::new(Self {
            replica,
            post: Box::new(post),
            inbox: Inbox::default(),
            arrived: Cell::new(0),
            consumed: Cell::new(0),
        }))
    }

    pub(super) fn coord(&self) -> MeshCoord {
        MeshCoord::new(self.replica, 0, 0)
    }

    /// Accept one message, waking a waiting receiver. A malformed message
    /// ends the session rather than stranding another pending transfer.
    pub fn deliver(&self, message: Vec<u8>) -> Result<()> {
        let result = self.accept(message);
        if let Err(error) = &result {
            self.poison(&format!("{error:#}"));
        }
        result
    }

    fn accept(&self, mut message: Vec<u8>) -> Result<()> {
        let key = match message.pop().context("empty peer message")? {
            DATA => {
                let n = message.len().checked_sub(12).context("short tensor message")?;
                let pass = u64::from_le_bytes(message[n..n + 8].try_into()?);
                let entry = u32::from_le_bytes(message[n + 8..].try_into()?);
                message.truncate(n);
                Key::Tensor { pass, entry }
            }
            CONTROL => {
                let index = self.arrived.get();
                self.arrived.set(index + 1);
                Key::Control(index)
            }
            ABORT => {
                self.inbox.poison(&String::from_utf8_lossy(&message));
                return Ok(());
            }
            other => bail!("unknown peer message {other}"),
        };
        self.inbox.put(key, message.into_boxed_slice())
    }

    fn send_control(&self, value: &Control) -> Result<()> {
        self.inbox.check()?;
        (self.post)(&serde_json::to_vec(value)?, &[CONTROL])
    }

    async fn control(&self) -> Result<Control<'static>> {
        let index = self.consumed.get();
        self.consumed.set(index + 1);
        let bytes = self.inbox.take(Key::Control(index)).await?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    async fn agree_on(self: &Rc<Self>, mine: Control<'_>) -> Result<()> {
        let guard = Underway::new(self.clone());
        self.send_control(&mine)?;
        let expected = match mine {
            Control::Start(replica) => Control::Start(1 - replica),
            same => same,
        };
        ensure!(
            self.control().await? == expected,
            "mesh peers disagree: expected {expected:?}"
        );
        guard.end(Ok(()))
    }

    pub(super) async fn agree(self: &Rc<Self>, plan: &SemanticPlan) -> Result<()> {
        self.agree_on(Control::Plan(plan.digest())).await
    }

    pub(super) async fn start(self: &Rc<Self>) -> Result<()> {
        self.agree_on(Control::Start(self.replica)).await
    }

    pub(super) async fn propose(self: &Rc<Self>, number: u64, state: u64, note: &[u8]) -> Result<()> {
        self.agree_on(Control::Open {
            number,
            state,
            note: note.into(),
        })
        .await
    }

    pub(super) async fn decide(
        self: &Rc<Self>,
        number: u64,
        held: bool,
        note: &[u8],
        record: impl AsyncFnOnce(&Decided<'_>) -> Result<Vec<u8>>,
    ) -> Result<Outcome> {
        let guard = Underway::new(self.clone());
        let (commit, note) = if self.replica == 0 {
            let Control::Report {
                number: other,
                held: ready,
                note: report,
            } = self.control().await?
            else {
                bail!("expected a peer report");
            };
            ensure!(
                other == number && report.len() <= window::report_note_max(2),
                "invalid report for window {number}"
            );
            let commit = held && ready;
            let decided = Decided {
                verdict: if commit { Verdict::Commit } else { Verdict::Skip },
                notes: [(0, 0, note), (1, 0, &*report)].into(),
            };
            let note = record(&decided).await?.into_boxed_slice();
            ensure!(note.len() <= window::OUTCOME_NOTE_MAX, "outcome too large");
            self.send_control(&Control::Decision {
                number,
                commit,
                note: (&*note).into(),
            })?;
            (commit, note)
        } else {
            self.send_control(&Control::Report {
                number,
                held,
                note: note.into(),
            })?;
            let Control::Decision {
                number: other,
                commit,
                note,
            } = self.control().await?
            else {
                bail!("expected a peer decision");
            };
            ensure!(
                other == number && (!commit || held) && note.len() <= window::OUTCOME_NOTE_MAX,
                "invalid decision for window {number}"
            );
            (commit, note.into_owned().into_boxed_slice())
        };
        guard.end(Ok(Outcome {
            window: number,
            verdict: if commit { Verdict::Commit } else { Verdict::Skip },
            note,
        }))
    }

    pub(super) async fn finish(self: &Rc<Self>) -> Result<()> {
        self.agree_on(Control::Finish).await
    }

    fn key(&self, key: ExchangeKey, sending: bool) -> Result<Key> {
        let (here, there) = if sending {
            (key.sender(), key.receiver())
        } else {
            (key.receiver(), key.sender())
        };
        ensure!(
            here == self.coord() && there == MeshCoord::new(1 - self.replica, 0, 0),
            "wrong peer for {key:?}"
        );
        Ok(Key::Tensor {
            pass: key.pass(),
            entry: key.entry(),
        })
    }
}

impl Exchange for PeerExchange {
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        async move {
            self.key(key, true)?;
            let bytes = to_le_bytes(payload).await?;
            self.inbox.check()?;
            let mut trailer = [DATA; 13];
            trailer[..8].copy_from_slice(&key.pass().to_le_bytes());
            trailer[8..12].copy_from_slice(&key.entry().to_le_bytes());
            (self.post)(&bytes, &trailer)
        }
        .boxed_local()
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        async move {
            let bytes = self.inbox.take(self.key(key, false)?).await?;
            from_le_bytes(&bytes, landing.dtype, landing.dims, landing.device).await
        }
        .boxed_local()
    }

    fn poison(&self, cause: &str) {
        if self.inbox.poison(cause) {
            let _ = (self.post)(cause.as_bytes(), &[ABORT]);
        }
    }
}
