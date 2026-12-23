//! The hand-off of a job of several gangs, each of which runs one replica of the mesh.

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
    Transition,
    exit_status,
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
    async fn agree(&self, what: &str, ours: &[u8]) -> io::Result<()> {
        match self {
            Self::Publisher(hub) => hub.agree(what, ours).await,
            Self::Relay(hub) => hub.agree(what, ours).await,
            Self::Spoke(spoke) => spoke.agree(what, ours).await,
        }
    }
}

/// A hand-off between the coordinates of a mesh whose replicas are the gangs of one job: gang
/// `g` runs replica `g`, and its slots run the coordinates of that replica.
///
/// Between the members of one gang a payload crosses as a [`GangExchange`] carries it. Between
/// gangs one thing crosses: the sum that brings the cotangent of a region's input to every
/// replica. The member of gang 0 in the same slot adds the terms, its own first and then each
/// other gang's in the order of their numbers, and sends every gang the sum. A gang that was
/// lost adds no term. Such a sum runs inside a [window](Window), under a pass that carries the
/// window's number, so a window carries one run.
pub(super) struct CohortExchange {
    gang: GangExchange,
    /// What every gang of the job must hold alike: the mesh and the build.
    settings: [u8; 32],
    /// This member's end of the cohort, once the gangs have joined each other.
    part: OnceCell<Part>,
    /// The digests of the plans this member checked before the gangs joined each other.
    plans: RefCell<Vec<[u8; 32]>>,
    /// The window that is open.
    window: RefCell<Option<Rc<Window>>>,
}

impl CohortExchange {
    /// The hand-off of a member whose gang runs the replica of its number. `settings` is a
    /// digest of what every gang of the job must hold alike.
    pub(super) fn new(gang: GangExchange, settings: [u8; 32]) -> Self {
        Self {
            gang,
            settings,
            part: OnceCell::new(),
            plans: RefCell::default(),
            window: RefCell::default(),
        }
    }

    pub(super) fn gang(&self) -> &GangExchange {
        &self.gang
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
    /// gangs once they have joined. A plan that moves anything between gangs but the sum of an
    /// input's cotangent is refused.
    pub(super) async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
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
        part.agree("mesh and build", &self.settings).await?;
        for digest in self.plans.take() {
            part.agree("plan digest", &digest).await?;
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
        self.window.take();
        Ok(decided)
    }

    /// Part from the other gangs, if this member joined them, and then from its own.
    pub(super) async fn finish(&self) -> Result<()> {
        self.closed()?;
        match self.part.get() {
            Some(Part::Publisher(hub)) => hub.finish().await?,
            Some(Part::Relay(relay)) => relay.finish().await?,
            Some(Part::Spoke(spoke)) => spoke.finish().await?,
            None => {}
        }
        self.gang.finish().await
    }

    /// The window the pass `pass` adds its cotangents in.
    fn window_of(&self, pass: u64) -> Result<Rc<Window>> {
        let open = self.window.borrow().clone();
        if let Some(window) = open.filter(|window| window.number == pass) {
            return Ok(window);
        }
        self.gang.attempt().check()?;
        Err(refused(format!(
            "pass {pass} adds a cotangent across gangs outside a window of its number"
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
    /// the hub adds what a gang sends as the term of that gang's replica.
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
        let mut sum = None;
        match self.part()? {
            Part::Spoke(spoke) => {
                let share = to_le_bytes(term).await?;
                let reduced = spoke.share(&window, entry, &share).await?;
                return from_le_bytes(&reduced, landing.dtype, landing.dims, landing.device).await;
            }
            Part::Publisher(hub) => {
                hub.reduce(&window, entry, bytes, adding(term, landing, &mut sum))
                    .await?
            }
            Part::Relay(hub) => {
                hub.reduce(&window, entry, bytes, adding(term, landing, &mut sum))
                    .await?
            }
        };
        sum.context("the fold of an entry keeps its sum")
    }

    /// Refuse a payload that would cross between gangs.
    fn in_gang(&self, key: ExchangeKey) -> Result<()> {
        let [from, to] = [key.sender(), key.receiver()].map(|coord: MeshCoord| coord.index(REPLICA));
        if from != to {
            return Err(refused(format!(
                "{key:?} crosses between gangs, where only the sum of an input's cotangent does"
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

/// A fold for a member of gang 0: it adds the shares of the other gangs to `term`, this
/// member's own and the first in the order of the gangs, in the order it is handed them, and
/// keeps the sum in `sum`.
fn adding<'a>(
    term: &'a Tensor,
    landing: Landing<'a>,
    sum: &'a mut Option<Tensor>,
) -> impl AsyncFnOnce(Vec<(u32, Vec<u8>)>) -> io::Result<Vec<u8>> + 'a {
    async move |shares| {
        let added: Result<Vec<u8>> = async {
            let mut added = term.clone();
            for (_, share) in &shares {
                let share = from_le_bytes(share, landing.dtype, landing.dims, landing.device).await?;
                added = added.add(&share).await?;
            }
            let bytes = to_le_bytes(&added).await?;
            *sum = Some(added);
            Ok(bytes)
        }
        .await;
        added.map_err(|error| io::Error::other(format!("{error:#}")))
    }
}

/// Refuse a plan that moves anything along the replica axis but the sum that brings the
/// cotangent of an input to every replica.
fn crosses(plan: &SemanticPlan) -> Result<(), gang::Refusal> {
    for (entry, exchange) in plan.entries().iter().enumerate() {
        let (transition, way, summed) = match exchange {
            ExchangeEntry::Forward { step } => {
                let OpClass::Transition(transition) = &plan.steps()[*step as usize].class else {
                    continue;
                };
                (transition, "forward", false)
            }
            ExchangeEntry::Backward { value, transition, .. } => {
                let at_input = (value.0 as usize) < plan.inputs();
                let summed = at_input && matches!(transition, Transition::AllReduce { .. });
                (transition, "back", summed)
            }
        };
        if transition.axis() == REPLICA && !summed {
            let kind = transition.kind();
            return Err(gang::Refusal::new(format!(
                "entry {entry} of the plan is a {kind:?} along the replica axis on the way {way}, and between the \
                 gangs of a job only the sum of an input's cotangent crosses"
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

    fn sum<'a>(
        &'a self,
        pass: u64,
        entry: u32,
        at: MeshCoord,
        axis: MeshAxis,
        term: &'a Tensor,
        landing: Landing<'a>,
    ) -> Option<LocalBoxFuture<'a, Result<Tensor>>> {
        (axis == REPLICA).then(|| self.across(pass, entry, at, term, landing).boxed_local())
    }

    fn poison(&self, cause: &str) {
        self.gang.poison(cause);
    }
}
