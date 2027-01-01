//! A mesh on one thread, two connected browser workers, or a native job.
#[cfg(target_arch = "wasm32")]
use super::PeerExchange;
#[cfg(not(target_arch = "wasm32"))]
use super::cohort::{
    CohortExchange,
    Partition,
};
use super::{
    Exchange,
    LocalExchange,
    MeshAxis,
    MeshCoord,
    MeshShape,
    SemanticPlan,
    transit,
};
use crate::{
    Device,
    Error,
    Result,
    Tensor,
};
use clumsy_runtime::window::{
    self,
    Finding,
    Outcome,
    Verdict,
    Window,
};
use core::cell::{
    Cell,
    OnceCell,
};
use std::rc::Rc;
#[cfg(not(target_arch = "wasm32"))]
mod native;
#[cfg(not(target_arch = "wasm32"))]
pub use native::{
    exit_status,
    leave,
    leaving,
};

/// The verdict and reports available to the worker or process recording a decision.
pub struct Decided<'a> {
    pub(super) verdict: Verdict,
    pub(super) notes: Box<[(u32, u32, &'a [u8])]>,
}

impl Decided<'_> {
    /// What the window comes to.
    pub fn verdict(&self) -> Verdict {
        self.verdict
    }

    /// Reports in (gang, slot) order. Local execution totals all coordinates in
    /// (0, 0); browser peers report as (replica, 0). A native gang lost during
    /// a [void](Verdict::Void) window has no report.
    pub fn notes(&self) -> impl Iterator<Item = (u32, u32, &[u8])> {
        self.notes.iter().copied()
    }
}

enum Carrier {
    /// Every coordinate is a task of this thread.
    Alone(Rc<LocalExchange>),
    #[cfg(not(target_arch = "wasm32"))]
    /// One coordinate in this process. Slot 0 of gang 0 coordinates the windows.
    Among(Rc<CohortExchange>),
    #[cfg(target_arch = "wasm32")]
    Pair(Rc<PeerExchange>),
}

/// Where a mesh program runs. Without a launcher, [`Self::enter`] runs all
/// coordinates together on one thread with a [`LocalExchange`]. On Wasm,
/// `World::pair` instead connects two workers, one per replica.
///
/// Agree on the plan, start, and poll every local coordinate together. A
/// state-changing step opens one numbered window and applies its updates
/// only on commit. Finish after the last window closes. Native jobs can
/// also serve requests, rejoin a cohort and keep a lineage.
pub struct World {
    mesh: MeshShape,
    carrier: Carrier,
    #[cfg(not(target_arch = "wasm32"))]
    launch: native::Launch,
    /// Next and open window numbers for fixed membership (local or paired).
    windows: Cell<(u64, Option<u64>)>,
    /// Why this fixed membership can no longer decide a window.
    ended: OnceCell<Box<str>>,
}

/// The extents of `mesh` in the order of its axes, as the members of a job publish them.
fn extents(mesh: MeshShape) -> String {
    MeshAxis::ALL.map(|axis| mesh.extent(axis).to_string()).join("x")
}

impl World {
    /// Run every coordinate here, without a process launcher.
    fn local(mesh: MeshShape) -> Self {
        Self {
            mesh,
            carrier: Carrier::Alone(Rc::new(LocalExchange::new())),
            #[cfg(not(target_arch = "wasm32"))]
            launch: native::Launch::default(),
            windows: Cell::default(),
            ended: OnceCell::new(),
        }
    }

    #[cfg(target_arch = "wasm32")]
    /// A Wasm instance has no process launcher. All coordinates are local.
    pub async fn enter(mesh: MeshShape, _device: &Device) -> Result<Self> {
        Ok(Self::local(mesh))
    }

    #[cfg(target_arch = "wasm32")]
    /// Run one replica of a two-replica mesh. Both workers agree on the same
    /// plan and propose the same window. Replica zero records the decision.
    pub fn pair(peer: Rc<PeerExchange>) -> Self {
        Self {
            mesh: MeshShape::new(2, 1, 1).expect("two replicas"),
            carrier: Carrier::Pair(peer),
            windows: Cell::default(),
            ended: OnceCell::new(),
        }
    }

    pub fn mesh(&self) -> MeshShape {
        self.mesh
    }

    /// The coordinates this process runs: every one when it is alone, its own as a member.
    pub fn coords(&self) -> Box<[MeshCoord]> {
        match &self.carrier {
            Carrier::Alone(_) => self.mesh.coords().collect(),
            #[cfg(not(target_arch = "wasm32"))]
            Carrier::Among(cohort) => [cohort.gang().coord()].into(),
            #[cfg(target_arch = "wasm32")]
            Carrier::Pair(peer) => [peer.coord()].into(),
        }
    }

    #[cfg(target_arch = "wasm32")]
    /// The reporter of a window. A local report already covers every coordinate.
    pub fn coord_of(&self, gang: u32, slot: u32) -> Option<MeshCoord> {
        let coord = MeshCoord::new(gang, 0, 0);
        (matches!(self.carrier, Carrier::Pair(_)) && slot == 0 && self.mesh.contains(coord)).then_some(coord)
    }

    /// The hand-off between the coordinates of this World.
    pub fn exchange(&self) -> Rc<dyn Exchange> {
        match &self.carrier {
            Carrier::Alone(exchange) => exchange.clone(),
            #[cfg(not(target_arch = "wasm32"))]
            Carrier::Among(exchange) => exchange.clone(),
            #[cfg(target_arch = "wasm32")]
            Carrier::Pair(peer) => peer.clone(),
        }
    }

    /// After a commit, gather each stepped range of a replicated parameter.
    /// Call in the same order at all owners, before the next window.
    /// In-process replay uses the recorded window number as its pass.
    pub async fn gather_update(
        &self,
        pass: u64,
        plan: &SemanticPlan,
        coord: MeshCoord,
        input: usize,
        part: &Tensor,
    ) -> Result<Tensor> {
        let Some(shard) = plan.update_shard(input) else {
            anyhow::bail!("input {input} has no sharded update");
        };
        anyhow::ensure!(
            plan.mesh() == self.mesh
                && self.mesh.contains(coord)
                && shard.local_dims(coord).is_some_and(|dims| *dims == *part.shape())
                && shard.format == part.format(),
            "wrong update shard for input {input} at {coord}"
        );
        let entry = u32::try_from(plan.entries().len() + input)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(cohort) = self.carrier.cohort().filter(|c| c.several()) {
            return cohort
                .partition(pass, entry, coord, Partition::Publish, &shard, part)
                .await;
        }
        transit::gather_update(self.exchange().as_ref(), pass, entry, coord, &shard, part).await
    }

    /// Check that every process of this World follows `plan`. A member that derived another
    /// row is refused, and with it the gang. Every member checks its rows in the same order,
    /// before the World [starts](Self::start). A process alone has one row.
    ///
    /// A row is a row of one mesh, and that mesh is this World's: a row derived for another
    /// mesh is refused in every process, since its sums would wait for coordinates nobody runs,
    /// or miss the terms of replicas no gang runs.
    ///
    /// The gangs of a job compare their rows when the World starts, and a gang that holds
    /// another row than gang 0 is refused there. Across gangs a window can broadcast
    /// named state from gang 0, gather named shards from a full set of replicas,
    /// and sum input cotangents (all-reduce or reduce-scatter). Other replica-axis
    /// exchanges are refused in every gang.
    ///
    /// A gang that asks to be taken back is held to the same rows in the same
    /// order when its own World starts. A row that is checked after the start is not said to
    /// a gang that already waits for a window, and that gang is lost over it.
    pub async fn agree(&self, plan: &SemanticPlan) -> Result<()> {
        let (row, world) = (plan.mesh(), self.mesh);
        if row != world {
            let (row, world) = (extents(row), extents(world));
            let reason = format!("the row is of a mesh of {row} and the World is of a mesh of {world}");
            return Err(window::Refusal::new(reason).into());
        }
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            #[cfg(not(target_arch = "wasm32"))]
            Carrier::Among(exchange) => exchange.agree(plan).await,
            #[cfg(target_arch = "wasm32")]
            Carrier::Pair(peer) => peer.agree(plan).await,
        }
    }

    /// Wait until every process of this World is ready. The passes follow. The gangs of a job
    /// join each other here, each once its own members are ready. A member that starts its
    /// World again is [refused](window::Refusal).
    pub async fn start(&self) -> Result<()> {
        match &self.carrier {
            Carrier::Alone(_) => Ok(()),
            #[cfg(not(target_arch = "wasm32"))]
            Carrier::Among(exchange) => exchange.start().await,
            #[cfg(target_arch = "wasm32")]
            Carrier::Pair(peer) => peer.start().await,
        }
    }

    /// The replicas `window` has terms of, ascending: those of the gangs it is sealed with in
    /// a job of several gangs, where gang `g` runs replica `g`, and every replica of the mesh
    /// otherwise.
    pub fn replicas(&self, _window: &Window) -> Box<[u32]> {
        #[cfg(not(target_arch = "wasm32"))]
        if self.carrier.cohort().is_some_and(|c| c.several()) {
            return _window.sealed.iter().map(|member| member.gang).collect();
        }
        (0..self.mesh.extent(MeshAxis::Replica)).collect()
    }

    /// Paired workers both call this with identical state and note. In a native job,
    /// open the next window on the state of version `state`, with a `note` on it whose
    /// meaning is the program's. Only the process that opens the windows
    /// calls this. The window carries one pass: one run per coordinate or
    /// one agreed pipeline schedule covering all its microbatches and gangs.
    ///
    /// In a job the window is sealed with the gangs this process knows to stand and those it
    /// took back since the last one. A gang it knows to be lost is left out,
    /// and the sums of the window have no term of its replica: [`replicas`](Self::replicas)
    /// says which it has. A loss that another slot of gang 0 found, and whose word has not
    /// reached this process yet, is not known here: the window is still sealed with that
    /// gang, and is void as well. The gangs are sealed after the note is taken, so a note
    /// cannot say which they are. It can name the gangs the process took back, of which one
    /// that has gone since is not sealed.
    ///
    /// A note is no longer than [`window::window_note_max`] allows the job, and a longer one
    /// ends this member's attempt.
    ///
    /// The window of a process alone is sealed with no gang and has a term of every replica.
    /// Every note of its windows is held to the length it has in a job of one gang for each
    /// replica of the mesh, so a program that runs alone says nothing a job could not. A note
    /// that is longer [ends its windows](Self::close), as a member's attempt ends.
    ///
    /// A window is closed before the next is opened. A process that opens one with a window
    /// still open is [refused](window::Refusal), alone and in a job: going on with one open is
    /// the program's doing, whatever left it open. In a job so is a process that opens one
    /// before the World has [started](Self::start), and one that does not
    /// open the windows.
    pub async fn open(&self, state: u64, note: &[u8]) -> Result<Rc<Window>> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(cohort) = self.carrier.cohort() {
            return cohort.open(state, note).await;
        }
        self.standing()?;
        let (number, open) = self.windows.get();
        if let Some(open) = open {
            return Err(window::Refusal::new(format!("window {open} is open and was not closed")).into());
        }
        self.short("a window", window::window_note_max(self.gangs()), note)?;
        self.windows.set((number + 1, Some(number)));
        #[cfg(target_arch = "wasm32")]
        if let Carrier::Pair(peer) = &self.carrier {
            peer.propose(number, state, note)
                .await
                .map_err(|error| self.end(error))?;
        }
        Ok(Rc::new(Window {
            generation: 0,
            number,
            sealed: [].into(),
            state,
            note: note.into(),
        }))
    }

    /// Close `window`: say what this process found in its results, which it computed from the
    /// state of version `state`, with a `note` on it whose meaning is the program's, and take
    /// the decision on the window. A note is no longer than
    /// [`window::report_note_max`] allows the job.
    ///
    /// The process that opened the window decides it once every process has said what it
    /// found. A window is [committed](window::Verdict::Commit) when every process holds its
    /// results, computed from the window's state. Its results are to be applied then, and
    /// only then: a veto or another state [skips](window::Verdict::Skip) it, and losing a
    /// spoke gang inside the window makes it [void](window::Verdict::Void). Sums can be
    /// partial in that case and must not be applied.
    ///
    /// `record` is called in the process that decides, once, when the verdict stands and
    /// before any other process hears it, with the verdict and [the notes](Decided::notes).
    /// It is where a program writes down what must outlast the decision. What it returns is
    /// the note on the outcome, which is no longer than [`window::OUTCOME_NOTE_MAX`]. When it
    /// fails the process ends its attempt with nothing said, so no process applies a window
    /// whose record was not made. A record that is [refused](window::Refusal) refuses the
    /// process. Every process passes the same `record`, and it is called in one.
    ///
    /// A process alone has no attempt to end. One whose record fails, or that says a note a
    /// job could not, has no windows from then on: the window stays undecided, its record is
    /// not asked for again, and every later call to open, await or close one returns the
    /// cause.
    ///
    /// A window is closed once. A process that closes one that is not the window it has open
    /// is [refused](window::Refusal), alone and in a job.
    pub async fn close(
        &self,
        window: &Window,
        state: u64,
        finding: Finding,
        note: &[u8],
        record: impl AsyncFnOnce(&Decided<'_>) -> Result<Vec<u8>>,
    ) -> Result<Outcome> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(cohort) = self.carrier.cohort() {
            return cohort.close(window, state, finding, note, record).await;
        }
        self.standing()?;
        let (next, open) = self.windows.get();
        if open != Some(window.number) {
            let number = window.number;
            return Err(window::Refusal::new(format!("window {number} is not the window that is open")).into());
        }
        self.short("a report", window::report_note_max(self.gangs()), note)?;
        let held = state == window.state && finding == Finding::Holds;
        #[cfg(target_arch = "wasm32")]
        if let Carrier::Pair(peer) = &self.carrier {
            let outcome = peer
                .decide(window.number, held, note, record)
                .await
                .map_err(|error| self.end(error))?;
            self.windows.set((next, None));
            return Ok(outcome);
        }
        let decided = Decided {
            verdict: if held { Verdict::Commit } else { Verdict::Skip },
            notes: [(0, 0, note)].into(),
        };
        let note = record(&decided).await.map_err(|error| self.end(error))?;
        self.short("an outcome", window::OUTCOME_NOTE_MAX, &note)?;
        self.windows.set((next, None));
        Ok(Outcome {
            window: window.number,
            verdict: decided.verdict,
            note: note.into(),
        })
    }

    /// The gangs of the job a process alone holds its notes to: one for each replica.
    fn gangs(&self) -> u32 {
        self.mesh.extent(MeshAxis::Replica)
    }

    /// Whether a process alone still has windows.
    fn standing(&self) -> Result<()> {
        match self.ended.get() {
            Some(cause) => Err(Error::msg(format!("the windows of this process ended: {cause}"))),
            None => Ok(()),
        }
    }

    /// End the windows of a process alone for `cause`, which is returned.
    fn end(&self, cause: Error) -> Error {
        #[cfg(target_arch = "wasm32")]
        if let Carrier::Pair(peer) = &self.carrier {
            peer.poison(&format!("{cause:#}"));
        }
        let _ = self.ended.set(format!("{cause:#}").into());
        cause
    }

    /// A process alone's check of a note it says, which `what` holds `longest` bytes of in a
    /// job of one gang for each replica. A note that is too long ends its windows.
    fn short(&self, what: &str, longest: usize, note: &[u8]) -> Result<()> {
        if note.len() > longest {
            let (long, replicas) = (note.len(), self.gangs());
            return Err(self.end(Error::msg(format!(
                "the note of {what} takes {long} bytes, and with {replicas} replicas it holds {longest}"
            ))));
        }
        Ok(())
    }

    /// Part from the other processes of this World, once every pass is done and every window
    /// is closed. A window that is still open is [refused](window::Refusal), unless the windows
    /// of the process or its attempt have ended: the program was told of that already. A
    /// program whose step failed leaves with that error and does not finish first: its window
    /// is still open, and the refusal would say nothing of the error.
    pub async fn finish(&self) -> Result<()> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(cohort) = self.carrier.cohort() {
            return cohort.finish().await;
        }
        if let (Some(open), None) = (self.windows.get().1, self.ended.get()) {
            return Err(window::Refusal::new(format!("window {open} is open and was not closed")).into());
        }
        #[cfg(target_arch = "wasm32")]
        if let Carrier::Pair(peer) = &self.carrier {
            peer.finish().await?;
        }
        Ok(())
    }
}
