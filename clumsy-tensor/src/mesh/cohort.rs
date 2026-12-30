//! Windows of a launched mesh, and the hand-off between gangs when each runs a replica.

use core::cell::{
    OnceCell,
    RefCell,
};
use std::io;
use std::rc::Rc;

use anyhow::Context as _;
use clumsy_runtime::gang::{
    self,
    Finding,
    Outcome,
    Publisher,
    Relay,
    Shards,
    Spoke,
    Verdict,
    Window,
};
use futures_util::FutureExt as _;
use futures_util::future::LocalBoxFuture;

use super::{
    Exchange,
    ExchangeEntry,
    ExchangeKey,
    GangExchange,
    Landing,
    MeshAxis,
    MeshCoord,
    OpClass,
    SemanticPlan,
    Spread,
    Transition,
    ValueLabel,
    exit_status,
    transit,
};
use crate::bytes::{
    from_le_bytes,
    to_le_bytes,
};
use crate::{
    Result,
    Tensor,
};

const REPLICA: MeshAxis = MeshAxis::Replica;

/// What a window came to, as the process that decides it holds it before any other hears:
/// the verdict, and what each process of a gang that stands said with what it found.
pub struct Decided<'a> {
    pub(super) verdict: Verdict,
    pub(super) notes: Box<[(u32, u32, &'a [u8])]>,
}

impl Decided<'_> {
    /// What the window comes to.
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// The note of each process that reported, with its gang and its slot, in the order of
    /// the gangs' numbers and then of the slots. A process alone is gang 0 and slot 0. A gang
    /// that was lost has none, so the notes of a [void](Verdict::Void) window are not those
    /// of every gang it was sealed with.
    pub fn notes(&self) -> impl Iterator<Item = (u32, u32, &[u8])> {
        self.notes.iter().copied()
    }
}

/// A member's end of the cohort of its job.
enum Part {
    Publisher(Publisher),
    Relay(Relay),
    Spoke(Spoke),
}

impl Part {
    async fn shards(&self, window: &Window, entry: u32, shards: Shards<'_>) -> io::Result<Vec<Vec<u8>>> {
        match self {
            Self::Publisher(hub) => hub.shards(window, entry, shards).await,
            Self::Relay(hub) => hub.shards(window, entry, shards).await,
            Self::Spoke(spoke) => spoke.shards(window, entry, shards).await,
        }
    }

    async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        match self {
            Self::Publisher(hub) => hub.agree(what, ours).await,
            Self::Relay(hub) => hub.agree(what, ours).await,
            Self::Spoke(spoke) => spoke.agree(what, ours).await,
        }
    }
}

pub(super) enum Partition {
    Gather,
    ReduceScatter,
    /// Gather the stepped ranges after the verdict, not speculative weights.
    Publish,
}

/// In one gang every payload follows its gang route. With several, gang `g` runs replica
/// `g`. Corresponding slots exchange named weights and sum input cotangents in a window.
pub(super) struct CohortExchange {
    gang: GangExchange,
    /// With several gangs, check mesh and build between gangs as well as inside each one.
    settings: Option<[u8; 32]>,
    /// This member's end of the cohort, once the gangs have joined each other.
    part: OnceCell<Part>,
    /// The digests of the plans this member checked before the gangs joined each other.
    plans: RefCell<Vec<[u8; 32]>>,
    /// The window that is open.
    window: RefCell<Option<Rc<Window>>>,
    /// The seal used for distributing stepped ranges, only until the next window.
    committed: RefCell<Option<Rc<Window>>>,
}

impl CohortExchange {
    pub(super) fn new(gang: GangExchange, settings: Option<[u8; 32]>) -> Self {
        Self {
            gang,
            settings,
            part: OnceCell::new(),
            plans: RefCell::default(),
            window: RefCell::default(),
            committed: RefCell::default(),
        }
    }

    pub(super) fn gang(&self) -> &GangExchange {
        &self.gang
    }

    pub(super) fn several(&self) -> bool {
        self.settings.is_some()
    }

    /// Whether this member opens and decides the windows of its job: the member in slot 0 of
    /// gang 0.
    pub(super) fn opens(&self) -> bool {
        let attempt = self.gang.attempt();
        attempt.gang().gang == 0 && attempt.slot() == 0
    }

    fn part(&self) -> Result<&Part> {
        if let Some(part) = self.part.get() {
            return Ok(part);
        }
        // A start that failed left no part, and its attempt says why.
        self.gang.attempt().check()?;
        Err(refused(
            "the gangs of this World have not joined each other: the World has not started",
        ))
    }

    /// Check with the other members of this gang that they follow `plan`, and with the other
    /// gangs once they have joined. Keep activation exchanges inside a gang.
    pub(super) async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        if !self.several() {
            return self.gang.agree(plan).await;
        }
        crosses(plan)?;
        self.gang.agree(plan).await?;
        let digest = plan.digest();
        match self.part.get() {
            Some(part) => part.agree("plan digest", &digest).await?,
            None => self.plans.borrow_mut().push(digest),
        }
        Ok(())
    }

    /// Start this gang, join the other gangs of the job, and check that every gang holds the
    /// same settings and the plans this member checked, in their order.
    pub(super) async fn start(&self) -> Result<()> {
        if self.part.get().is_some() {
            return Err(refused("a World starts once"));
        }
        self.gang.start().await?;
        let attempt = self.gang.attempt();
        let part = match (attempt.gang().gang, attempt.slot()) {
            (0, 0) => Part::Publisher(Publisher::gather(attempt).await?),
            (0, _) => Part::Relay(Relay::gather(attempt).await?),
            _ => Part::Spoke(Spoke::call(attempt).await?),
        };
        if let Some(settings) = self.settings {
            part.agree("mesh and build", &settings).await?;
            for digest in self.plans.take() {
                part.agree("plan digest", &digest).await?;
            }
        }
        let _ = self.part.set(part);
        Ok(())
    }

    /// The gangs that ask to be taken back, as [`Publisher::asking`] names them. Nothing at a
    /// member that does not open the windows, and nothing before the gangs have joined.
    pub(super) fn asking(&self) -> Box<[gang::Member]> {
        match self.part.get() {
            Some(Part::Publisher(hub)) => hub.asking(),
            _ => [].into(),
        }
    }

    /// Take `member` back into the next window, as [`Publisher::admit`] does. Whether it
    /// asks, which it does of the member that opens the windows alone.
    pub(super) fn admit(&self, member: gang::Member) -> bool {
        matches!(self.part.get(), Some(Part::Publisher(hub)) if hub.admit(member))
    }

    /// Open the next window on the state of version `state`, as [`Publisher::open`] does.
    pub(super) async fn open(&self, state: u64, note: &[u8]) -> Result<Rc<Window>> {
        let Part::Publisher(hub) = self.part()? else {
            return Err(refused("the member in slot 0 of gang 0 opens the windows of a job"));
        };
        self.closed()?;
        self.committed.take();
        let window = Rc::new(hub.open(state, note).await?);
        self.window.replace(Some(window.clone()));
        Ok(window)
    }

    /// Wait for the next window, or for nothing when the job parts instead.
    pub(super) async fn opened(&self) -> Result<Option<Rc<Window>>> {
        let part = self.part()?;
        if let Part::Publisher(_) = part {
            return Err(refused(
                "the member in slot 0 of gang 0 opens the windows of a job itself",
            ));
        }
        self.closed()?;
        self.committed.take();
        let window = match part {
            Part::Publisher(_) => unreachable!("the publisher was refused"),
            Part::Relay(relay) => relay.opened().await?,
            Part::Spoke(spoke) => spoke.opened().await?,
        };
        let window = window.map(Rc::new);
        self.window.replace(window.clone());
        Ok(window)
    }

    /// Say what this member found in `window`, which it computed from the state of version
    /// `state`, with `note` on it, and take the decision on the window. The member that
    /// opened the window decides it, and `record` is called there alone, before any member
    /// hears the decision.
    pub(super) async fn close(
        &self,
        window: &Window,
        state: u64,
        finding: Finding,
        note: &[u8],
        record: impl AsyncFnOnce(&Decided<'_>) -> Result<Vec<u8>>,
    ) -> Result<Outcome> {
        let part = self.part()?;
        let open = self.window.borrow().as_ref().map(|open| open.number);
        if open != Some(window.number) {
            self.gang.attempt().check()?;
            let number = window.number;
            return Err(refused(format!("window {number} is not the window that is open")));
        }
        let decided = match part {
            Part::Publisher(hub) => {
                let own = if state == window.state { finding } else { Finding::Veto };
                let record = async |reports: &gang::Reports<'_>| {
                    let notes = reports.notes().map(|(member, slot, note)| (member.gang, slot, note));
                    let decided = Decided {
                        verdict: reports.verdict(),
                        notes: notes.collect(),
                    };
                    let recorded = record(&decided).await;
                    // What a record is refused for refuses this member: another attempt would
                    // be turned away the same.
                    recorded.map_err(|error| {
                        let said = format!("{error:#}");
                        match exit_status(&error) == gang::EXIT_REFUSED {
                            true => io::Error::new(io::ErrorKind::InvalidInput, gang::Refusal::new(said)),
                            false => io::Error::other(said),
                        }
                    })
                };
                hub.decide(window, own, note, record).await?
            }
            Part::Relay(relay) => {
                relay.report(window, state, finding, note).await?;
                relay.outcome(window).await?
            }
            Part::Spoke(spoke) => {
                spoke.report(window, state, finding, note).await?;
                spoke.outcome(window).await?
            }
        };
        let closed = self.window.take();
        if decided.verdict == Verdict::Commit {
            self.committed.replace(closed);
        }
        Ok(decided)
    }

    /// A peer can be waiting for either a pass announcement or a window. In one gang send
    /// both goodbyes before waiting for either answer.
    pub(super) async fn finish(&self) -> Result<()> {
        self.closed()?;
        if !self.several() {
            futures_util::future::try_join(self.part_cohort(), self.gang.finish()).await?;
            return Ok(());
        }
        self.part_cohort().await?;
        self.gang.finish().await
    }

    async fn part_cohort(&self) -> Result<()> {
        match self.part.get() {
            Some(Part::Publisher(hub)) => hub.finish().await?,
            Some(Part::Relay(relay)) => relay.finish().await?,
            Some(Part::Spoke(spoke)) => spoke.finish().await?,
            None => {}
        }
        Ok(())
    }

    /// The window the pass `pass` exchanges inputs and their cotangents in.
    fn window_of(&self, pass: u64) -> Result<Rc<Window>> {
        let open = self.window.borrow().clone();
        if let Some(window) = open.filter(|window| window.number == pass) {
            return Ok(window);
        }
        self.gang.attempt().check()?;
        Err(refused(format!(
            "pass {pass} exchanges data across gangs outside a window of its number"
        )))
    }

    /// No window is open, as it is before one is opened or awaited and when the member parts.
    /// A window that was left open is [refused](gang::Refusal): going on with one open is
    /// the program's doing, whatever left it open. An attempt that has ended answers with what ended it instead,
    /// since a window whose close failed stays open.
    fn closed(&self) -> Result<()> {
        let Some(open) = self.window.borrow().as_ref().map(|open| open.number) else {
            return Ok(());
        };
        self.gang.attempt().check()?;
        Err(refused(format!("window {open} is open and was not closed")))
    }

    /// The sum of `term` and every other gang's term of entry `entry`, as this member's end of
    /// the cohort comes by it. The term is the one of `at`, which is this member's coordinate:
    /// each slot contributes the term of its own replica.
    async fn across(
        &self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        term: &Tensor,
        landing: Landing<'_>,
    ) -> Result<Tensor> {
        let own = self.gang.coord();
        if at != own {
            return Err(refused(format!(
                "the member at {own} cannot add a term of {at} across gangs: a gang sends the term of its own replica"
            )));
        }
        let window = self.window_of(pass)?;
        let bytes = landing.bytes().context("a cotangent is larger than memory")?;
        let share = to_le_bytes(term).await?;
        if share.len() != bytes {
            return Err(refused("the term and its landing have different lengths"));
        }
        let fold = async |shares| {
            add(shares, landing)
                .await
                .map_err(|error| io::Error::other(format!("{error:#}")))
        };
        let reduced = match self.part()? {
            Part::Publisher(hub) => hub.reduce(&window, entry, share, fold).await?,
            Part::Relay(relay) => relay.reduce(&window, entry, share, fold).await?,
            Part::Spoke(spoke) => spoke.reduce(&window, entry, share, fold).await?,
        };
        from_le_bytes(&reduced, landing.dtype, landing.dims, landing.device).await
    }

    /// The owner is in the one gang every seal includes. Only the slots holding
    /// the result participate; for a pinned norm this can be just one per gang.
    async fn distribute(
        &self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        root: u32,
        source: Option<&Tensor>,
        landing: Landing<'_>,
    ) -> Result<Tensor> {
        if at != self.gang.coord() || root != 0 || source.is_some() != (at.index(REPLICA) == 0) {
            return Err(refused("only the corresponding slot in gang 0 supplies a broadcast"));
        }
        let window = self.window_of(pass)?;
        let bytes = landing.bytes().context("a broadcast is larger than memory")?;
        let part = self.part()?;
        if let Part::Spoke(spoke) = part {
            let value = spoke.broadcast(&window, entry, bytes).await?;
            return from_le_bytes(&value, landing.dtype, landing.dims, landing.device).await;
        }
        let source = source.context("gang 0 holds the broadcast source")?;
        let value = to_le_bytes(source).await?;
        if value.len() != bytes {
            return Err(refused("the broadcast and its landing have different lengths"));
        }
        match part {
            Part::Publisher(hub) => hub.broadcast(&window, entry, &value).await?,
            Part::Relay(relay) => relay.broadcast(&window, entry, &value).await?,
            Part::Spoke(_) => unreachable!(),
        }
        Ok(source.clone())
    }

    // Ordinary exchanges run inside an open window. A committed update is
    // gathered on the same links, but must never accept placeholder bytes.
    pub(super) async fn partition(
        &self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        op: Partition,
        shard: &ValueLabel,
        source: &Tensor,
    ) -> Result<Tensor> {
        let window = match op {
            Partition::Gather | Partition::ReduceScatter => self.window_of(pass)?,
            Partition::Publish => self
                .committed
                .borrow()
                .clone()
                .filter(|w| w.number == pass)
                .context("no committed window for this update")?,
        };
        let Some(Spread::Shard { tensor_axis, pieces }) = shard.layout.spread(REPLICA) else {
            return Err(refused("a shard exchange needs a cut along replicas"));
        };
        let n = pieces.holder_extent();
        if at != self.gang.coord() || window.sealed.len() != n as usize {
            return Err(refused("a shard exchange requires this slot of every replica"));
        }
        let me = at.index(REPLICA);
        let part = self.part()?;
        let device = &source.device().to_owned();
        let dtype = shard.format.value_dtype();
        let shape = |i| shard.local_dims(at.with(REPLICA, i)).context("missing shard");
        let bytes = |i| {
            Landing {
                device,
                dtype,
                dims: &shape(i)?,
            }
            .bytes()
            .context("a shard is larger than memory")
        };
        match op {
            Partition::Gather | Partition::Publish => {
                let local = to_le_bytes(source).await?;
                let lengths = (0..n).map(bytes).collect::<Result<Box<[_]>>>()?;
                let send = Shards::Gather {
                    committed: matches!(op, Partition::Publish),
                    local: &local,
                    lengths: &lengths,
                };
                let received = part.shards(&window, entry, send).await?;
                let mut shards = Vec::with_capacity(received.len());
                for (i, data) in received.into_iter().enumerate() {
                    shards.push(if i as u32 == me {
                        source.clone()
                    } else {
                        from_le_bytes(&data, dtype, &shape(i as u32)?, device).await?
                    });
                }
                transit::assemble(shards, *tensor_axis, pieces).await
            }
            Partition::ReduceScatter => {
                let mut parts = Vec::with_capacity(n as usize);
                for i in 0..n {
                    parts.push(if i == me {
                        Vec::new()
                    } else {
                        let term = transit::take(source, *tensor_axis, &pieces.held_by(i)).await?;
                        to_le_bytes(&term).await?
                    });
                }
                let send = Shards::Scatter {
                    parts: &parts,
                    bytes: bytes(me)?,
                };
                let received = part.shards(&window, entry, send).await?;
                drop(parts);
                let mut sum = None;
                let dims = shape(me)?;
                for (i, data) in received.into_iter().enumerate() {
                    let term = if i as u32 == me {
                        transit::take(source, *tensor_axis, &pieces.held_by(me)).await?
                    } else {
                        from_le_bytes(&data, dtype, &dims, device).await?
                    };
                    sum = Some(transit::add(sum, term).await?);
                }
                sum.context("a mesh axis has a coordinate")
            }
        }
    }

    /// Refuse a payload that would cross between gangs.
    fn in_gang(&self, key: ExchangeKey) -> Result<()> {
        let [from, to] = [key.sender(), key.receiver()].map(|coord: MeshCoord| coord.index(REPLICA));
        if self.several() && from != to {
            return Err(refused(format!(
                "{key:?} crosses between gangs outside a window collective"
            )));
        }
        Ok(())
    }
}

/// What a program does to the hand-off between gangs in every attempt alike: another attempt
/// would meet it again, so the member is [refused](gang::Refusal).
fn refused(reason: impl Into<Box<str>>) -> crate::Error {
    gang::Refusal::new(reason).into()
}

/// The runtime orders all shares, including this member's own, by gang number.
async fn add(shares: Vec<(u32, Vec<u8>)>, landing: Landing<'_>) -> Result<Vec<u8>> {
    let read = |share| from_le_bytes(share, landing.dtype, landing.dims, landing.device);
    let mut sum = read(&shares[0].1).await?;
    for (_, share) in &shares[1..] {
        sum = sum.add(&read(share).await?).await?;
    }
    to_le_bytes(&sum).await
}

fn crosses(plan: &SemanticPlan) -> Result<(), gang::Refusal> {
    for (entry, exchange) in plan.entries().iter().enumerate() {
        let (transition, way, allowed) = match exchange {
            ExchangeEntry::Forward { step } => {
                let step = &plan.steps()[*step as usize];
                let OpClass::Transition(transition) = &step.class else {
                    continue;
                };
                let weights = matches!(
                    transition,
                    Transition::BroadcastFrom { root: 0, .. } | Transition::AllGather { .. }
                ) && plan.named_view(step.operands[0]);
                (transition, "forward", weights)
            }
            // Only the planner creates these, for named replica shards.
            ExchangeEntry::Gather { .. } => continue,
            ExchangeEntry::Backward { value, transition, .. } => {
                let at_input = (value.0 as usize) < plan.inputs() || plan.named_view(*value);
                let summed = at_input
                    && matches!(
                        transition,
                        Transition::AllReduce { .. } | Transition::ReduceScatter { .. }
                    );
                (transition, "back", summed)
            }
        };
        if transition.axis() == REPLICA && !allowed {
            let kind = transition.kind();
            return Err(gang::Refusal::new(format!(
                "entry {entry} of the plan is a {kind:?} along the replica axis on the way {way}, and between the \
                 gangs of a job only named weight transfers and sums of input cotangents cross"
            )));
        }
    }
    Ok(())
}

impl Exchange for CohortExchange {
    fn send<'a>(&'a self, key: ExchangeKey, payload: &'a Tensor) -> LocalBoxFuture<'a, Result<()>> {
        match self.in_gang(key) {
            Ok(()) => self.gang.send(key, payload),
            Err(crossing) => async move { Err(crossing) }.boxed_local(),
        }
    }

    fn receive<'a>(&'a self, key: ExchangeKey, landing: Landing<'a>) -> LocalBoxFuture<'a, Result<Tensor>> {
        match self.in_gang(key) {
            Ok(()) => self.gang.receive(key, landing),
            Err(crossing) => async move { Err(crossing) }.boxed_local(),
        }
    }

    fn broadcast<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        (axis, root): (MeshAxis, u32),
        source: Option<&'a Tensor>,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        (self.several() && axis == REPLICA)
            .then(|| self.distribute(pass, entry, at, root, source, landing).boxed_local())
    }

    fn sum<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        axis: MeshAxis,
        term: &'a Tensor,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        (self.several() && axis == REPLICA).then(|| self.across(pass, entry, at, term, landing).boxed_local())
    }

    fn shards<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        transition: &'a Transition,
        shard: &'a ValueLabel,
        source: &'a Tensor,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        if !self.several() || transition.axis() != REPLICA {
            return None;
        }
        let op = match transition {
            Transition::AllGather { .. } => Partition::Gather,
            Transition::ReduceScatter { .. } => Partition::ReduceScatter,
            _ => return None,
        };
        Some(self.partition(pass, entry, at, op, shard, source).boxed_local())
    }

    fn poison(&self, cause: &str) {
        self.gang.poison(cause);
    }
}
