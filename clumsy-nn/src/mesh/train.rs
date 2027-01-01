//! Training a mesh program one window at a time.
//!
//! A [`Trainer`] is where the processes of a mesh program settle a step: which samples it
//! takes, what its seeds are weighed by, whether it is applied, and where the run stands after
//! it. A process has one, with a [`Seat`] for each coordinate it runs.

use core::cell::RefCell;
use core::ops::Range;
#[cfg(not(target_arch = "wasm32"))]
use core::result::Result as Outcome;
#[cfg(not(target_arch = "wasm32"))]
use core::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::path::Path;
#[cfg(not(target_arch = "wasm32"))]
use std::rc::Rc;

use anyhow::{
    Context,
    bail,
    ensure,
};
#[cfg(not(target_arch = "wasm32"))]
use clumsy_runtime::gang;
use clumsy_runtime::window::{
    self,
    Finding,
};
use clumsy_tensor::mesh::{
    Decided,
    MeshAxis,
    MeshCoord,
    RegionInputs,
    Run,
    SemanticPlan,
    Spread,
    ValueLabel,
    World,
};
use clumsy_tensor::optim::OptimizerElement;
use futures_util::future::try_join_all;
use serde::de::DeserializeOwned;
use serde::{
    Deserialize,
    Serialize,
};

#[cfg(not(target_arch = "wasm32"))]
use super::lineage::{
    self,
    Checkpoint,
    Identity,
    Lineage,
};
#[cfg(not(target_arch = "wasm32"))]
use super::log::{
    Checkpointed,
    Header,
    Line,
    Log,
    Record,
    Writer,
};
#[cfg(feature = "fastrace")]
use super::tracing;
use super::{
    refused,
    refusing,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::Error;
use crate::optim::{
    GradientBytes,
    PreparedStep,
    all_finite,
};
use crate::{
    AdamW,
    DType,
    Result,
    StepControls,
    Tensor,
    VarStore,
};

const REPLICA: MeshAxis = MeshAxis::Replica;

#[cfg(not(target_arch = "wasm32"))]
pub(super) mod pipeline;

/// Where a run of windows stands: how many windows were applied to the state, and how many
/// samples the windows that were decided have passed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Position {
    /// The number of committed windows the state holds.
    pub version: u64,
    /// The index of the next sample no window has taken.
    pub cursor: u64,
}

/// What a window came to, as a log says it.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    /// Every process applied the window.
    Commit,
    /// Nobody applied the window, and its samples are passed.
    Skip,
    /// Nobody applied the window, and its samples are taken again.
    Void,
}

impl From<window::Verdict> for Decision {
    fn from(verdict: window::Verdict) -> Self {
        match verdict {
            window::Verdict::Commit => Self::Commit,
            window::Verdict::Skip => Self::Skip,
            window::Verdict::Void => Self::Void,
        }
    }
}

/// How many bytes the loss of a step takes at most in what a process says of its window: the
/// longest an `f64` and a `u64` are written.
const LOSS_SAID: usize = 56;

/// Reports get shorter with more replicas. A loss is the longest report;
/// a checkpoint sends only the digest, not a coordinate or a list of ranges.
fn roomy(replicas: u32) -> Result<()> {
    let holds = window::report_note_max(replicas);
    ensure!(
        LOSS_SAID <= holds,
        "a mesh of {replicas} replicas leaves what a process says of a window {holds} bytes, and this driver says \
         up to {LOSS_SAID}"
    );
    Ok(())
}

/// What one coordinate of a mesh program trains: the values it holds, and the optimizer of
/// the parameters among them.
pub struct Seat<T> {
    coord: MeshCoord,
    model: VarStore,
    state: VarStore,
    optimizer: AdamW<T>,
}

/// What one window leaves at a seat.
#[derive(Default)]
struct Kept {
    /// Whether the run of the window was sent back.
    returned: bool,
    loss: Option<(f64, u64)>,
    /// A cotangent or a loss here is not finite.
    veto: bool,
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> Seat<T> {
    /// The seat of `coord`. `model` holds what the coordinate holds of the program's values,
    /// and `optimizer` updates the parameters among them and keeps its moments and its record
    /// in `state`. The two stores are what a checkpoint writes of the seat and restores into
    /// it.
    ///
    /// An optimizer whose parameter `model` does not hold under the parameter's name, or
    /// that keeps a moment outside `state`, is [refused](window::Refusal): a checkpoint of the
    /// two stores would not be the state the optimizer steps. A parameter the optimizer
    /// leaves out of its updates has no moments to keep, and encoded moments are kept as
    /// their codes and scales.
    pub fn new(coord: MeshCoord, model: VarStore, state: VarStore, optimizer: AdamW<T>) -> Result<Self> {
        let kept = state.entries();
        let keeps = |moment: &Tensor| kept.iter().any(|(_, entry)| entry.tensor().shares_storage(moment));
        for parameter in optimizer.parameters().iter() {
            let name = parameter.name();
            let trained = parameter.variable().tensor();
            let held = model.contains(name)? && model.get(name)?.shares_storage(trained);
            if !held {
                return Err(refused(format!(
                    "the optimizer at {coord} updates {name}, which the model of the seat does not hold"
                )));
            }
            if !parameter.options().enabled {
                continue;
            }
            let inside = match optimizer.moments(name) {
                Ok((first, second)) => keeps(first) && keeps(second),
                Err(_) => refusing(optimizer.encoded_moments(name))?
                    .components()
                    .into_iter()
                    .all(&keeps),
            };
            if !inside {
                return Err(refused(format!(
                    "the optimizer at {coord} keeps the moments of {name} outside the state of the seat"
                )));
            }
        }
        Ok(Self {
            coord,
            model,
            state,
            optimizer,
        })
    }

    /// Admission failures are program errors, not transient failures of a
    /// reduction or transfer. Both need the input and seat in the diagnostic.
    async fn stage_gradient(
        &self,
        step: &mut PreparedStep<T>,
        input: usize,
        name: &str,
        cotangent: &Tensor,
        budget: &mut u64,
    ) -> Result<bool> {
        let context = || format!("the cotangent of input {input} (parameter {name}) at {}", self.coord);
        let gradient = refusing(self.optimizer.admit(name, cotangent).with_context(context))?;
        // A seat with no samples of its own can still own a reduced shard.
        let veto = !all_finite(cotangent).await.with_context(context)?;
        self.optimizer
            .stage(step, gradient, budget)
            .await
            .with_context(context)?;
        Ok(veto)
    }
}

impl<T> Seat<T> {
    pub fn coord(&self) -> MeshCoord {
        self.coord
    }

    /// The store of the values the coordinate holds.
    pub fn model(&self) -> &VarStore {
        &self.model
    }

    /// The store of what the optimizer keeps.
    pub fn state(&self) -> &VarStore {
        &self.state
    }

    pub fn optimizer(&self) -> &AdamW<T> {
        &self.optimizer
    }
}

/// What a window came to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settled {
    /// The window's number, shared by all runs in the window as their pass.
    pub window: u64,
    pub verdict: Decision,
    /// Where the run stands after the window.
    pub at: Position,
    /// The summed loss and sample count of the replicas that reported a loss, once per
    /// replica. Only a committed window can have one. See [`At::loss`].
    pub loss: Option<(f64, u64)>,
}

/// What the process that opens a window says of it: where its samples start, the controls of
/// its step, how many samples each replica takes, and the gangs it takes back, if any.
#[derive(Serialize)]
struct Open<'a, T> {
    kind: &'static str,
    cursor: u64,
    controls: &'a StepControls<T>,
    takes: &'a [u64],
    #[serde(skip_serializing_if = "Option::is_none")]
    joined: Option<&'a Joined>,
}

/// The gangs a window that takes a step takes back, and the window of the epoch whose
/// checkpoint is the state it is opened on. A gang that is named and has gone since is not
/// sealed with the window.
#[derive(Serialize, Deserialize)]
struct Joined {
    base: u64,
    gangs: Box<[u32]>,
}

#[cfg(not(target_arch = "wasm32"))]
/// What a process takes from the note of a window. The rest it compares, as text, with what
/// it would have said itself.
#[derive(Deserialize)]
struct Opened {
    kind: Box<str>,
    cursor: u64,
    /// How long a process has to write its parts, in a window that takes a checkpoint.
    #[serde(default)]
    within: Option<u64>,
    /// The gangs a window that takes a step takes back. Only the process that opens the
    /// window knows them, so every other one says them as it was told.
    #[serde(default)]
    joined: Option<Joined>,
}

#[cfg(not(target_arch = "wasm32"))]
enum Handed {
    Checkpoint(Duration),
    // An unreadable note is diagnosed at the step, after deciding whether
    // divergence is a startup error or a failure of an existing process.
    Step(Option<Opened>),
}

/// The kind of a window that takes a step.
const STEP: &str = "step";
#[cfg(not(target_arch = "wasm32"))]
/// The kind of a window that takes a checkpoint.
const CHECKPOINT: &str = "checkpoint";

#[cfg(not(target_arch = "wasm32"))]
/// What the process that opens a window says of one that takes a checkpoint: where the run
/// stands, and how many milliseconds a process has to write its parts.
#[derive(Serialize)]
struct Checkpointing {
    kind: &'static str,
    cursor: u64,
    within: u64,
}

#[cfg(not(target_arch = "wasm32"))]
/// What a checkpoint window came to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Saved {
    /// The number of the window.
    pub window: u64,
    /// Where the run stands: a checkpoint moves neither the version nor the cursor.
    pub at: Position,
    /// The token of the window's mark in the lineage, or why the window was given none, cut
    /// to what the note on a window's outcome holds. The log of the epoch has the whole
    /// cause. A run goes on either way, and an epoch after this one resumes from the last
    /// window that has a mark: the ledger of the lineage says which, and a publication that
    /// was given up as its mark was being made may have left one there.
    pub kept: Outcome<Box<str>, Box<str>>,
}

#[cfg(not(target_arch = "wasm32"))]
/// How a process counts to its launcher while it reads and hashes its stores for a
/// checkpoint. `clumsy.mesh.checkpoint.read` selects it when this crate is built.
///
/// What a process reads and hashes grows with its stores and not with a pass. Writing them
/// is bounded by the checkpoint's own time, and publishing them by the deadline of a pass:
/// both are idle under either choice.
#[clumsy_compute_macros::clumsy_config("clumsy.mesh.checkpoint.read")]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum CheckpointRead {
    /// It is idle, as it is while it writes: the read takes as long as the stores need. A
    /// process that stalls in it is found only by a process that waits on it within a
    /// deadline, which nobody does on a process of the gang that opens the windows.
    #[default]
    Idle,
    /// It runs: its launcher takes it for stuck, and ends its gang, when the read goes on
    /// for the deadline of a pass and two seconds more, whether it stalls or its stores are
    /// that large.
    Running,
}

#[cfg(not(target_arch = "wasm32"))]
/// The lineage a driver keeps its log and its checkpoints in.
struct Keeps {
    root: Box<Path>,
    epoch: u64,
    owners: lineage::Owners,
}

#[cfg(not(target_arch = "wasm32"))]
/// How the process that opens the windows takes back the gangs that ask.
struct Admits {
    /// How long a process has to write its parts of the checkpoint a gang is taken back on.
    within: Duration,
    /// How many windows that take a step pass before the next try.
    wait: u64,
    /// How many pass after a try that took nobody back. It doubles with each.
    gap: u64,
}

#[cfg(not(target_arch = "wasm32"))]
impl Admits {
    /// A try to take gangs back has ended, and `took` one or none. After one that took a gang
    /// back the gap is one step again. After one that took none, as many steps as the gap is
    /// pass before the next try, and the gap doubles.
    fn tried(&mut self, took: bool) {
        if took {
            self.gap = 1;
        } else {
            self.wait = self.gap;
            self.gap = self.gap.saturating_mul(2);
        }
    }
}

/// The loss a process says with what it found, and the loss of a window on its outcome.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Said {
    loss: Option<(f64, u64)>,
}

/// Each replica reports its whole loss. Use its first reporting coordinate, in mesh
/// order both locally and on the wire. Every coordinate still has a veto.
fn total(said: impl IntoIterator<Item = (u32, Option<(f64, u64)>)>) -> Option<(f64, u64)> {
    let mut all = None;
    let mut previous = None;
    for (replica, loss) in said {
        let Some((sum, count)) = loss else { continue };
        if previous.replace(replica) == Some(replica) {
            continue;
        }
        let (so_far, counted): (f64, u64) = all.unwrap_or((0.0, 0));
        all = Some((so_far + sum, counted.saturating_add(count)));
    }
    all.filter(|(sum, _)| sum.is_finite())
}

#[cfg(not(target_arch = "wasm32"))]
/// Where the windows of a run come from.
enum Source<T> {
    /// From the World: this process opens them, or waits for the process that does.
    World {
        /// The log of the process that opens the windows, when it keeps one.
        writer: Option<Writer>,
        /// Whether the log's last line is a window, which nothing yet says was heard.
        unheard: bool,
        /// Whether this process has met a window. A position that differs at the first one
        /// would differ in every attempt.
        met: bool,
        /// Whether this process has met a window that takes a step. Controls and takes that
        /// differ at the first one would differ in every attempt.
        stepped: bool,
    },
    /// From a log, in its order.
    Log(std::vec::IntoIter<Record<T>>),
}

/// The step driver of one process of a mesh program.
///
/// Each [step](Self::step) is one window. The replicas take samples from the cursor and
/// every process applies the update or none does. One run per coordinate or one pipeline
/// schedule covers those samples. The loss seeds are weighted by the window's sample count,
/// so the update is that of the mean loss over the participating replicas.
///
/// The run stands at a [`Position`]: the version, which counts the windows that were applied,
/// and the cursor, which counts the samples the decided windows passed. A window that a
/// process [vetoes](Finding::Veto) is skipped, which moves the cursor alone. A window that
/// lost a gang is void, moves nothing, and is taken again by the gangs that stand.
pub struct Trainer<'w, T> {
    world: &'w World,
    /// One seat for each coordinate this process runs, in the World's order.
    seats: Box<[Seat<T>]>,
    /// How many samples each replica takes in a window it has a term of.
    takes: Box<[u64]>,
    at: Position,
    #[cfg(not(target_arch = "wasm32"))]
    source: Source<T>,
    #[cfg(not(target_arch = "wasm32"))]
    /// Where the run keeps its log and its checkpoints, when it keeps any.
    kept: Option<Keeps>,
    #[cfg(not(target_arch = "wasm32"))]
    /// The host memory the last checkpoint was read into, for the next one.
    room: lineage::Room,
    #[cfg(not(target_arch = "wasm32"))]
    /// Set when the program has the driver take back the gangs that ask.
    admits: Option<Admits>,
}

#[cfg(not(target_arch = "wasm32"))]
/// The extents of the World's mesh in the order of its axes.
fn extents(world: &World) -> [u32; 3] {
    MeshAxis::ALL.map(|axis| world.mesh().extent(axis))
}

/// How many samples each replica takes in a window: what it holds of `samples` along tensor
/// axis `axis`.
fn takes(world: &World, samples: &ValueLabel, axis: usize) -> Result<Box<[u64]>> {
    let mesh = world.mesh();
    ensure!(
        samples.layout.mesh() == mesh,
        "the samples are a value of another mesh than the World's"
    );
    let replicas = mesh.extent(REPLICA);
    for other in [MeshAxis::Slice, MeshAxis::Stage] {
        if let Some(Spread::Shard { tensor_axis, .. }) = samples.layout.spread(other)
            && *tensor_axis == axis
            && mesh.extent(other) > 1
        {
            bail!("the samples are cut along {other:?}: only replicas take different samples");
        }
    }
    let takes: Box<[u64]> = match samples.layout.spread(REPLICA) {
        Some(Spread::Shard { tensor_axis, pieces }) => {
            ensure!(
                *tensor_axis == axis,
                "the replicas cut the samples along tensor axis {tensor_axis}, and the samples are counted along \
                 axis {axis}"
            );
            (0..replicas)
                .map(|replica| pieces.held_by(replica).len() as u64)
                .collect()
        }
        _ => {
            ensure!(
                replicas == 1,
                "the samples are not cut along the replica axis, which has {replicas}: every replica takes samples \
                 of its own"
            );
            let extent = samples.dims.get(axis);
            let extent = extent.with_context(|| format!("the samples have no tensor axis {axis}"))?;
            [*extent as u64].into()
        }
    };
    if let Some(replica) = takes.iter().position(|count| *count == 0) {
        bail!("replica {replica} takes no sample");
    }
    Ok(takes)
}

/// The controls the next step of every seat takes, with their text, or else which two seats
/// would take others.
async fn controls<T>(seats: &[Seat<T>]) -> Result<core::result::Result<(StepControls<T>, String), String>>
where
    T: OptimizerElement + Serialize + DeserializeOwned,
{
    let first = &seats[0];
    let controls = first.optimizer.next_controls().await?;
    let said = serde_json::to_string(&controls)?;
    for seat in &seats[1..] {
        let other = serde_json::to_string(&seat.optimizer.next_controls().await?)?;
        if other != said {
            let (here, there) = (first.coord, seat.coord);
            return Ok(Err(format!(
                "the optimizer at {here} takes {said} next and the one at {there} takes {other}"
            )));
        }
    }
    Ok(Ok((controls, said)))
}

impl<'w, T: OptimizerElement + Serialize + DeserializeOwned> Trainer<'w, T> {
    /// A driver for the coordinates this process runs in `world`, one seat for each, that
    /// starts at `from`.
    ///
    /// `samples` describes the whole window: the row's input of samples or, for a pipeline,
    /// `PipelinePlan::samples`, not a microbatch. A replica takes as many samples as
    /// it holds along tensor axis `axis`. Only the replica axis may split the samples:
    /// slices and stages of a replica work on the same range.
    ///
    /// Every optimizer has taken as many steps as `from` has versions. What is wrong with the
    /// seats, the samples or the start is [refused](window::Refusal): another attempt would be
    /// handed the same. So is a mesh of more replicas than leave the report of a process room
    /// for the loss of a step.
    pub fn new(
        world: &'w World,
        seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        from: Position,
    ) -> Result<Self> {
        refusing(roomy(world.mesh().extent(REPLICA)).and_then(|()| Self::seated(world, seats, samples, axis, from)))
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<'w, T: OptimizerElement + Serialize + DeserializeOwned> Trainer<'w, T> {
    /// A driver that takes its windows from `log` instead of opening them: the run of a
    /// process alone that applies what the job of the log applied.
    ///
    /// It starts where the log's epoch started. A window the log says was skipped or void is
    /// passed over without running anything. A committed window is run again, under its own
    /// number as the pass and with the samples and the weight the log gives it, and applied.
    /// Finding in it what the job did not, a cotangent or a loss that is not finite, is an
    /// error.
    ///
    /// A replica the window was sealed without has no samples in it. Its coordinates still
    /// run the row, on anything of the right shape, and what they say of the loss is dropped.
    /// They send no seed back, so the sums have no term of theirs, and they apply the window
    /// as every other coordinate does.
    ///
    /// The log's last window may be one no process heard of: [`Log::heard`] says whether it
    /// was, and the bound of a [step](Self::step) is how a caller leaves it out.
    pub fn replay(
        world: &'w World,
        seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        log: Log<T>,
    ) -> Result<Self> {
        refusing(Self::logged(world, seats, samples, axis, log))
    }

    fn logged(world: &'w World, seats: Vec<Seat<T>>, samples: &ValueLabel, axis: usize, log: Log<T>) -> Result<Self> {
        ensure!(
            world.epoch() == 0,
            "a log is replayed by a process alone, and this one is a member of a job"
        );
        let header = log.header.context(
            "the log ends before its header: its epoch decided no window, and a replay has nowhere to start",
        )?;
        let mut replay = Self::seated(world, seats, samples, axis, header.start)?;
        replay.source = Source::Log(log.windows.into_iter());
        let mesh = extents(world);
        ensure!(
            header.mesh == mesh,
            "the log is of a mesh of {:?} and the World is of a mesh of {mesh:?}",
            header.mesh
        );
        ensure!(
            header.takes == replay.takes,
            "the replicas of the log take {:?} samples and those of this run take {:?}",
            header.takes,
            replay.takes
        );
        Ok(replay)
    }
}

impl<'w, T: OptimizerElement + Serialize + DeserializeOwned> Trainer<'w, T> {
    fn seated(
        world: &'w World,
        mut seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        from: Position,
    ) -> Result<Self> {
        let takes = takes(world, samples, axis)?;
        let mut placed = Vec::with_capacity(seats.len());
        for coord in world.coords().iter() {
            let at = seats.iter().position(|seat| seat.coord == *coord);
            let at = at.with_context(|| format!("this process runs {coord} and was given no seat for it"))?;
            placed.push(seats.swap_remove(at));
        }
        if let Some(stray) = seats.first() {
            bail!("this process does not run {}, and was given a seat for it", stray.coord);
        }
        let trainer = Self {
            world,
            seats: placed.into(),
            takes,
            at: from,
            #[cfg(not(target_arch = "wasm32"))]
            source: Source::World {
                writer: None,
                unheard: false,
                met: false,
                stepped: false,
            },
            #[cfg(not(target_arch = "wasm32"))]
            kept: None,
            #[cfg(not(target_arch = "wasm32"))]
            room: lineage::Room::default(),
            #[cfg(not(target_arch = "wasm32"))]
            admits: None,
        };
        trainer.in_step()?;
        Ok(trainer)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl<'w, T: OptimizerElement + Serialize + DeserializeOwned> Trainer<'w, T> {
    /// A driver that keeps its windows and its checkpoints in `lineage`, and starts where the
    /// epoch of the lineage does. Every process of a program builds it alike, before the
    /// World starts, so that what it reads is read within the time the processes have to
    /// meet.
    ///
    /// An epoch with a [base](Lineage::base) resumes from that checkpoint: every value of
    /// both stores of every seat is restored from it, whatever part of the value the seat
    /// holds, with the record of its optimizer, and the run stands where the checkpoint does.
    /// The seats hold the same values as the checkpoint, described the same way but for what
    /// each holds of them, or the driver is [refused](window::Refusal) and nothing is written. A
    /// process that runs every coordinate also holds every value the checkpoint does. An epoch
    /// without a base starts at sample 0 and at the version its optimizers have counted to.
    ///
    /// A seat can own any subset of the selection, including no parameters.
    /// Each seat declares its ranges before the World starts. A job checks the
    /// combined coverage of a restore at its first window, before doing work.
    ///
    /// Checkpoints cut dense values and frozen Q8_0 rows only. Other encoded
    /// cuts are [refused](window::Refusal) here. So is a mesh whose
    /// reports have no room for the loss of a step, or for the hash of what a coordinate
    /// holds in a checkpoint.
    ///
    /// The process that opens the windows keeps the log of the epoch in the directory of the
    /// lineage, where [`log_path`](super::log_path) names it. Each window is on disk before
    /// any process hears what it came to.
    pub async fn resume(
        world: &'w World,
        seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        lineage: &Lineage,
    ) -> Result<Self> {
        // Before anything is trained up to a checkpoint that could not be written.
        seats.iter().try_for_each(lineage::cuts)?;
        let mut trainer = refusing(Self::resumed(world, seats, samples, axis, lineage).await)?;
        // A log that exists is refused where it is created. Whatever else keeps one from
        // starting is the disk's, and another attempt may not meet it.
        if let (true, Source::World { writer, .. }) = (world.opens(), &mut trainer.source) {
            let base = lineage.base().cloned();
            let header = Header::new(lineage.epoch(), extents(world), trainer.at, &trainer.takes, base);
            *writer = Some(Writer::create(lineage.directory(), &header)?);
        }
        Ok(trainer)
    }

    async fn resumed(
        world: &'w World,
        seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        lineage: &Lineage,
    ) -> Result<Self> {
        roomy(world.mesh().extent(REPLICA))?;
        let (start, checkpoint) = match lineage.base() {
            Some(base) => {
                let checkpoint = Checkpoint::open(lineage.directory(), base.epoch, base.window)?;
                ensure!(
                    *checkpoint.token() == *base.token,
                    "window {} of epoch {} is not marked as it was when epoch {} began",
                    base.window,
                    base.epoch,
                    lineage.epoch()
                );
                checkpoint.restore(&seats, world.epoch() == 0).await?;
                (checkpoint.position(), Some(checkpoint))
            }
            None => {
                let (first, others) = seats.split_first().context("this process was given no seat")?;
                let version = first.optimizer.step_count()?;
                let key = first.optimizer.record_key();
                ensure!(
                    others.iter().all(|seat| seat.optimizer.record_key() == key),
                    "different AdamW metadata keys"
                );
                let records = seats
                    .iter()
                    .map(|seat| {
                        seat.state
                            .get_metadata(&key)
                            .with_context(|| format!("no AdamW host metadata under {key}"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                AdamW::<T>::combined_record(records.iter().map(|record| record.as_ref()), version)?;
                (Position { version, cursor: 0 }, None)
            }
        };
        let mut trainer = Self::seated(world, seats, samples, axis, start)?;
        trainer.kept = Some(Keeps {
            root: lineage.directory().into(),
            epoch: lineage.epoch(),
            owners: lineage::Owners::register(world, lineage, &trainer.seats, checkpoint.as_ref())?,
        });
        Ok(trainer)
    }

    /// Have the driver take back a gang of the job that was lost and that its launcher
    /// started again. Every process of a program says so alike, with the same `within`.
    ///
    /// Such a gang [asks](World::asking) once its processes have built their drivers and
    /// started their World, and waits, unless the process that opens the windows was still
    /// gathering the gangs: then it is gathered with them and asks nothing. When a gang asks as a [step](Self::step) is about to
    /// open its window, the process that opens the windows first takes a
    /// [checkpoint](Self::checkpoint) with `within`, and when that window is marked the step's
    /// window takes the gangs that ask back: its note names them and the checkpoint. A
    /// process of such a gang restores that checkpoint where it meets the window, the first
    /// its driver meets, and takes the step with every other process. What it loaded when it
    /// was built is replaced.
    ///
    /// A checkpoint that gets no mark takes nobody back, and neither does one whose askers
    /// are gone by the time it is marked. A window that takes a gang back and comes out void
    /// may not have either, as when the gang is lost again inside that window: a
    /// gang that stands after such a window stays, whatever voided it. A window in which none
    /// of the gangs it named stands took none back. After each of these the next try waits
    /// one step, and twice as many after each further try in a row that ends this way. Every process stands still for
    /// the checkpoint, and for the restore: a process that is taken back restores and computes its part of the step
    /// within the [deadline of a pass](World::pass_deadline) of the others, or the window is
    /// void and its gang is lost again, which costs the job a restart.
    ///
    /// For a process that is taken back, what goes wrong at its first window is an ordinary
    /// error, which its launcher answers by starting the gang again: a checkpoint that does
    /// not read, a position other than the window's, controls other than the note's. A seat
    /// that does not hold what the checkpoint does is [refused](window::Refusal), as it is
    /// where a driver is [built](Self::resume).
    ///
    /// A driver that keeps no lineage is [refused](window::Refusal), and a replay takes no
    /// notice.
    pub fn admits(&mut self, within: Duration) -> Result<()> {
        if matches!(self.source, Source::Log(_)) {
            return Ok(());
        }
        if self.kept.is_none() {
            return Err(refused(
                "a gang is taken back on a checkpoint of a lineage, and this driver was built without one".into(),
            ));
        }
        self.admits = Some(Admits {
            within,
            wait: 0,
            gap: 1,
        });
        Ok(())
    }

    /// What `window` says of the gang of this process, when its note says that it takes the
    /// gang back.
    fn joins(&self, opened: Option<&Opened>) -> Option<(u64, u64)> {
        let opened = opened?;
        // In a job each gang runs the replica of its number.
        let gang = self.seats.first()?.coord.index(REPLICA);
        let joined = opened.joined.as_ref()?;
        joined.gangs.contains(&gang).then_some((joined.base, opened.cursor))
    }

    /// Whether `window`, which another process opened for a step, takes the gang of this
    /// process back. The process then restores the checkpoint the window's note names and
    /// stands where the checkpoint does, idle to its launcher while it reads.
    async fn restored(&mut self, window: &gang::Window, note: Option<&Opened>) -> Result<bool> {
        let Some((base, cursor)) = self.joins(note) else {
            return Ok(false);
        };
        let number = window.number;
        ensure!(
            matches!(self.source, Source::World { met: false, .. }),
            "window {number} takes the gang of this process back, and the process has met a window before"
        );
        let keeps = self.kept.as_ref().with_context(|| {
            format!("window {number} takes the gang of this process back, and its driver was built without a lineage")
        })?;
        let seats = &self.seats;
        let read = async {
            let checkpoint = Checkpoint::open(&keeps.root, keeps.epoch, base)?;
            checkpoint.restore(seats, false).await?;
            Ok::<_, Error>(checkpoint.position())
        };
        #[cfg(feature = "fastrace")]
        let read = {
            let span = tracing::of_window("mesh.restore", number).with_property(|| ("base", base.to_string()));
            gang::under_span(span, read, |at: &Position| {
                vec![("version", at.version.to_string()), ("cursor", at.cursor.to_string())]
            })
        };
        let at = self.world.idle(read).await??;
        ensure!(
            (at.version, at.cursor) == (window.state, cursor),
            "window {number} is opened on version {} at sample {cursor}, and the checkpoint of window {base} it takes \
             this gang back on is of version {} at sample {}",
            window.state,
            at.version,
            at.cursor
        );
        self.at = at;
        self.in_step()?;
        Ok(true)
    }

    /// Take a checkpoint for the gangs that ask and take them back on it, in the process
    /// that opens the windows and just before it opens one for a step. The answer is what
    /// the note of that window says of them. Nothing when the program did not say so, when
    /// nobody asks, while a try that failed is waited out, and when the checkpoint got no
    /// mark or whoever asked is gone by it.
    async fn taken_back(&mut self) -> Result<Option<Joined>> {
        let world = self.world;
        let Some(admits) = &mut self.admits else {
            return Ok(None);
        };
        if admits.wait > 0 {
            admits.wait -= 1;
            return Ok(None);
        }
        if world.asking().is_empty() {
            return Ok(None);
        }
        let within = admits.within;
        let Some(saved) = self.checkpoint(within).await? else {
            return Ok(None);
        };
        if saved.kept.is_err() {
            self.gave_up();
            return Ok(None);
        }
        // Whoever asks by now finds the checkpoint in the lineage.
        let asking = world.asking();
        let taken = asking.iter().filter(|member| world.admit(**member));
        let gangs: Box<[u32]> = taken.map(|member| member.gang).collect();
        if gangs.is_empty() {
            // Whoever asked has gone since: the checkpoint took nobody back, as one without a
            // mark does.
            self.gave_up();
            return Ok(None);
        }
        Ok(Some(Joined {
            base: saved.window,
            gangs,
        }))
    }

    /// A try to take gangs back took none: the next waits twice as long as this one did.
    fn gave_up(&mut self) {
        if let Some(admits) = &mut self.admits {
            admits.tried(false);
        }
    }

    /// Take a checkpoint of what every seat holds, in a window of its own, and say what it
    /// came to. The version and the cursor stay where they are.
    ///
    /// The process that opens the windows opens this one, and any other waits for it, so
    /// every process of a program calls this at the same place. A process that is in a
    /// [step](Self::step) when the window opens serves it there, and waits on; one whose
    /// last step reached its bound waits for no window, so a checkpoint after the last step
    /// is asked of every process.
    ///
    /// One holder writes each range, off the thread that
    /// serves its routes and within `within` of the process that opened the window. A
    /// process is idle to its launcher while it reads, hashes and writes its stores: a write
    /// ends at `within`, and a process that stalls while it reads or hashes is found only by
    /// a process that waits on it within a deadline. A build with
    /// `clumsy.mesh.checkpoint.read` set to `Running` has the launcher judge the read as it
    /// judges a pass.
    ///
    /// The process that decides the window then sees that the parts are one state and that
    /// every other copy agrees, lists them, and marks the window in the ledger of
    /// the lineage. In a job it gives that up at the deadline of a pass, and is idle to its
    /// launcher until then: the line it writes in the log afterwards has the time of a pass
    /// of its own. What it finds wrong leaves the window without a mark and is the cause in
    /// [`Saved::kept`]: a part that was not written, a value whose copies differ, a value
    /// the parts do not cover, a value its holders know by other aliases, an alias that
    /// names two values. The run goes on either way.
    ///
    /// An epoch [marks its windows](gang::Ledger::mark) while it is the last one of its
    /// lineage. Once another run has begun an epoch in the directory, the process that would
    /// mark the window is [refused](window::Refusal), and this run ends there.
    ///
    /// Nothing is returned by a replay, which writes nothing, and once the process that opens
    /// the windows has parted. A driver that keeps no lineage is [refused](window::Refusal).
    /// So is a process that waits here and whose first window takes a step: its program
    /// calls something else than the process that opens the windows. One that has met a
    /// window before, or whose gang that window [takes back](Self::admits), leaves with an
    /// error.
    pub async fn checkpoint(&mut self, within: Duration) -> Result<Option<Saved>> {
        if matches!(self.source, Source::Log(_)) {
            return Ok(None);
        }
        if self.kept.is_none() {
            return Err(refused(
                "a checkpoint is kept in a lineage, and this driver was built without one".into(),
            ));
        }
        self.in_step()?;
        let world = self.world;
        if !world.opens() {
            let Some(window) = world.opened().await? else {
                return Ok(None);
            };
            let number = window.number;
            let note = match self.handed(&window)? {
                Handed::Checkpoint(within) => return self.served(window, within).await.map(Some),
                Handed::Step(note) => note,
            };
            // A process whose first window is one its program did not ask for calls
            // something else than the process that opens the windows, in every attempt.
            let reason =
                format!("window {number} takes a step, and this process waits for one that takes a checkpoint");
            // A process that is taken back was started by its launcher in the middle of
            // the run, and another attempt finds another window.
            let late = matches!(self.source, Source::World { met: true, .. }) || self.joins(note.as_ref()).is_some();
            return Err(if late { Error::msg(reason) } else { refused(reason) });
        }
        // The last window was closed, so every process that stands has heard of it.
        if let Source::World {
            writer: Some(writer),
            unheard: unheard @ true,
            ..
        } = &mut self.source
        {
            writer.append(&Line::<T>::Heard).await?;
            *unheard = false;
        }
        let note = Checkpointing {
            kind: CHECKPOINT,
            cursor: self.at.cursor,
            within: u64::try_from(within.as_millis()).unwrap_or(u64::MAX),
        };
        let window = world.open(self.at.version, &serde_json::to_vec(&note)?).await?;
        self.served(window, within).await.map(Some)
    }

    /// Decode a peer's note once, whether the window takes a checkpoint or a step.
    ///
    /// A checkpoint is of one position. A process that stands elsewhere than the window was
    /// started for another run when the window is the first it meets, and is
    /// [refused](window::Refusal). Later it has diverged.
    fn handed(&mut self, window: &gang::Window) -> Result<Handed> {
        let Ok(opened) = serde_json::from_slice::<Opened>(&window.note) else {
            return Ok(Handed::Step(None));
        };
        if &*opened.kind != CHECKPOINT {
            return Ok(Handed::Step(Some(opened)));
        }
        let Opened { cursor, within, .. } = opened;
        let Source::World { met, .. } = &mut self.source else {
            unreachable!("a replay takes no window from its World");
        };
        let (number, own) = (window.number, self.at);
        if window.state != own.version || cursor != own.cursor {
            let reason = format!(
                "window {number} takes a checkpoint of version {} at sample {cursor}, and this process holds version \
                 {} at sample {}",
                window.state, own.version, own.cursor
            );
            return Err(if *met { Error::msg(reason) } else { refused(reason) });
        }
        *met = true;
        Ok(Handed::Checkpoint(Duration::from_millis(within.unwrap_or(0))))
    }

    /// Serve `window`, which takes a checkpoint: write what this process writes of it, say
    /// so, and take what the window came to.
    async fn served(&mut self, window: Rc<gang::Window>, within: Duration) -> Result<Saved> {
        #[cfg(feature = "fastrace")]
        let span = {
            let at = self.at;
            tracing::of_window("mesh.checkpoint", window.number)
                .with_properties(|| [("version", at.version.to_string()), ("cursor", at.cursor.to_string())])
        };
        let serving = self.serving(window, within);
        #[cfg(feature = "fastrace")]
        let serving = gang::under_span(span, serving, |saved: &Saved| tracing::kept(&saved.kept));
        serving.await
    }

    /// [`served`](Self::served), which the span of the checkpoint is around.
    async fn serving(&mut self, window: Rc<gang::Window>, within: Duration) -> Result<Saved> {
        let world = self.world;
        let number = window.number;
        let keeps = self.kept.as_mut().ok_or_else(|| {
            refused(format!(
                "window {number} takes a checkpoint, and this driver was built without a lineage to keep one in"
            ))
        })?;
        let identity = Identity {
            root: keeps.root.clone(),
            optimizer: self.seats[0].optimizer.record_key(),
            epoch: keeps.epoch,
            window: number,
            at: self.at,
        };
        let replicas = world.replicas(&window);
        keeps.owners.ready(world, &keeps.root, keeps.epoch)?;
        let writers = keeps.owners.writers(&replicas)?;
        let take = lineage::take(&self.seats, &identity, &mut self.room, &writers);
        let mut taken = match CheckpointRead::default() {
            CheckpointRead::Idle => world.idle(take).await??,
            CheckpointRead::Running => take.await?,
        };
        let written = lineage::put(world, &identity, &mut taken, within, &mut self.room).await?;
        let longest = window::report_note_max(world.mesh().extent(REPLICA));
        let note = lineage::Said::note(&taken, &written, longest)?;
        let Source::World { writer, .. } = &mut self.source else {
            unreachable!("a replay takes no window from its World");
        };
        let line = Checkpointed {
            window: number,
            generation: window.generation,
            state: self.at.version,
            cursor: self.at.cursor,
            kept: Err("".into()),
        };
        // In a job the World identifies every report's author. A process
        // alone has the full digests for all its coordinates here.
        let own: &[_] = if world.epoch() == 0 { &taken.digests } else { &[] };
        let record = async |decided: &Decided<'_>| {
            let read = |(gang, slot, note): (u32, u32, &[u8])| {
                let said = serde_json::from_slice::<lineage::Said>(note);
                said.map(|said| (gang, slot, said))
                    .map_err(|_| -> Box<str> { format!("the note of gang {gang}, slot {slot} does not read").into() })
            };
            let kept = match decided.notes().map(read).collect::<Outcome<Vec<_>, _>>() {
                // A process that holds another version holds another state than the parts.
                _ if decided.verdict() == gang::Verdict::Skip => {
                    Err("a process holds another version of the state than the window was opened on".into())
                }
                Ok(said) => {
                    let publishing =
                        lineage::publish::<T>(world, &identity, &writers, &said, own, world.pass_deadline());
                    #[cfg(feature = "fastrace")]
                    let publishing =
                        gang::under_span(tracing::of_window("mesh.publish", number), publishing, tracing::kept);
                    // The publication is held to the deadline of a pass by itself. Its launcher
                    // counts what follows it, the line of the window in the log, from where the
                    // publication ends.
                    let mut publishing = core::pin::pin!(publishing);
                    match world.idle(publishing.as_mut()).await {
                        Ok(published) => published?,
                        // The attempt ended meanwhile, and what the publication comes to still
                        // counts: a mark that lands is what the next epoch resumes from, and the
                        // refusal of a lineage that another epoch has followed outlasts the
                        // attempt.
                        Err(_) => publishing.await?,
                    }
                }
                Err(cause) => Err(cause),
            };
            // The log says the whole cause, and the outcome what a note holds of it.
            let said = |cause: &str| serde_json::to_vec(&Err::<Box<str>, Box<str>>(cause.into()));
            let outcome = match &kept {
                Ok(_) => serde_json::to_vec(&kept)?,
                Err(cause) => lineage::fitted(cause, gang::OUTCOME_NOTE_MAX, said)?,
            };
            if let Some(writer) = writer {
                writer
                    .append(&Line::<T>::Checkpoint(Checkpointed { kept, ..line }))
                    .await?;
            }
            Ok(outcome)
        };
        let outcome = world
            .close(&window, self.at.version, Finding::Holds, &note, record)
            .await?;
        let kept = serde_json::from_slice(&outcome.note);
        let kept = kept.with_context(|| format!("the note on the outcome of window {number}"))?;
        Ok(Saved {
            window: number,
            at: self.at,
            kept,
        })
    }
}

impl<'w, T: OptimizerElement + Serialize + DeserializeOwned> Trainer<'w, T> {
    /// Where the run stands.
    pub fn position(&self) -> Position {
        self.at
    }

    /// The seats, in the order of the coordinates this process runs.
    pub fn seats(&self) -> &[Seat<T>] {
        &self.seats
    }

    /// The seats, for the driver that goes on from where this one stands.
    pub fn into_seats(self) -> Box<[Seat<T>]> {
        self.seats
    }

    /// The version is this run's own count. The step count of every optimizer goes with it,
    /// and one that does not has taken a step this run knows nothing of. Where a driver is
    /// built that is the program's start, and refused. Later the process has diverged.
    fn in_step(&self) -> Result<()> {
        for seat in &self.seats {
            let steps = seat.optimizer.step_count()?;
            ensure!(
                steps == self.at.version,
                "the optimizer at {} has taken {steps} steps and the run is at version {}",
                seat.coord,
                self.at.version
            );
        }
        Ok(())
    }

    /// Run one window, and say what it came to.
    ///
    /// Pass the agreed `plan` that `each` follows, or `PipelinePlan::plan` for a
    /// pipeline stage's local weight bindings. Before calling `each`, the driver
    /// checks that the sealed gangs still hold every named input range, even when
    /// the run keeps no lineage. Losing the only owner ends this attempt.
    ///
    /// The process that opens the windows opens the next one, and every other process waits
    /// for it. `each` is then called once for every coordinate this process runs, all of them
    /// together: it follows the row under [`At::pass`] on the samples of [`At::samples`], says
    /// the [loss](At::loss), and hands its run and its seeds to [`At::backward`], or runs
    /// its stage with `PipelinePlan`. On commit every seat takes its step.
    ///
    /// Nothing is returned, and `each` is not called, once the run has reached the version or
    /// the cursor of `until`, whichever comes first, or once the process that opens the
    /// windows has parted. A window that is opened takes all of its samples, so the cursor may
    /// end past the bound.
    ///
    /// Where the program has gangs taken back, the process that opens the
    /// windows takes a checkpoint here first when a gang asks, and a process of a gang the
    /// window takes back restores that checkpoint before it runs the step.
    ///
    /// A process that finds a cotangent or a loss that is not finite vetoes the window. What
    /// the program itself gets wrong is [refused](window::Refusal) before the process says
    /// anything of the window, since another attempt would get it wrong again: a coordinate
    /// that sends nothing back, a parameter the optimizer updates that no cotangent comes
    /// back for, a cotangent of other dims or another element type than its parameter
    /// declares or that is not an F32, an F64 or a BF16 tensor, a process whose samples or
    /// version are not those of the first window it meets, and one whose controls are not
    /// those of the first window it meets that takes a step. A process that comes to differ
    /// later has diverged, and leaves with an error. So does one that differs in the window
    /// that takes its gang back, which another attempt may meet otherwise.
    pub async fn step(
        &mut self,
        until: Position,
        plan: &SemanticPlan,
        each: impl AsyncFn(&At<'_, T>) -> Result<()>,
    ) -> Result<Option<Settled>> {
        if plan.mesh() != self.world.mesh() {
            return Err(refused("the step's plan is for another mesh".into()));
        }
        self.in_step()?;
        let reached = self.at.version >= until.version || self.at.cursor >= until.cursor;
        #[cfg(not(target_arch = "wasm32"))]
        match &mut self.source {
            Source::Log(_) if !reached => return self.replayed(plan, &each).await,
            Source::World {
                writer: Some(writer),
                unheard,
                ..
            } if reached && *unheard => {
                // The last window was closed, so every process that stands has heard of it.
                writer.append(&Line::<T>::Heard).await?;
                *unheard = false;
            }
            _ => {}
        }
        if reached {
            return Ok(None);
        }
        self.windowed(plan, &each).await
    }

    // The opener, native members and browser peers must describe the same step.
    fn step_note(&self, cursor: u64, controls: &StepControls<T>, joined: Option<&Joined>) -> Result<String> {
        Ok(serde_json::to_string(&Open {
            kind: STEP,
            cursor,
            controls,
            takes: &self.takes,
            joined,
        })?)
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn next_window(&mut self) -> Result<Option<(Rc<window::Window>, StepControls<T>, Option<Joined>)>> {
        let world = self.world;
        // A window that takes a checkpoint is served where it is met, and the wait goes on
        // for one that takes a step.
        let mut handed = None;
        while !world.opens() && handed.is_none() {
            let Some(window) = world.opened().await? else {
                return Ok(None);
            };
            match self.handed(&window)? {
                Handed::Checkpoint(within) => drop(self.served(window, within).await?),
                Handed::Step(note) => handed = Some((window, note)),
            }
        }
        // A process of a gang that the window takes back comes by the window's state first.
        let back = match &handed {
            Some((window, note)) => self.restored(window, note.as_ref()).await?,
            None => false,
        };
        // What differs at the first step a process meets is how the program was started, and
        // another attempt would start it so again. A process that is taken back was started
        // in the middle of the run: what differs there may not differ in the next attempt.
        let first = matches!(&self.source, Source::World { stepped: false, .. }) && !back;
        let differs = |reason: String| if first { refused(reason) } else { Error::msg(reason) };
        // Read before any gang is taken back: a step that fails here has promised nothing.
        let (controls, _) = controls(&self.seats).await?.map_err(&differs)?;
        let joined = if world.opens() { self.taken_back().await? } else { None };
        let window = if world.opens() {
            let note = self.step_note(self.at.cursor, &controls, joined.as_ref())?;
            world.open(self.at.version, note.as_bytes()).await?
        } else {
            let (window, note) = handed.expect("a process that opens no window was handed one");
            let (number, version) = (window.number, self.at.version);
            if window.state != version {
                let state = window.state;
                return Err(differs(format!(
                    "window {number} is opened on version {state} and this process holds version {version}"
                )));
            }
            // The window's samples start where its note says. A process says the same of
            // the window as the one that opened it, or it is not computing the same step.
            let theirs = String::from_utf8_lossy(&window.note);
            let Some(Opened { cursor, joined, .. }) = note else {
                return Err(differs(format!(
                    "window {number} is opened with {theirs}, which does not read"
                )));
            };
            if first && cursor != self.at.cursor {
                let own = self.at.cursor;
                return Err(refused(format!(
                    "window {number} starts at sample {cursor} and this process starts at sample {own}"
                )));
            }
            let ours = self.step_note(cursor, &controls, joined.as_ref())?;
            if ours.as_bytes() != &*window.note {
                return Err(differs(format!(
                    "window {number} is opened with {theirs} and this process holds {ours}"
                )));
            }
            self.at.cursor = cursor;
            window
        };
        let Source::World { met, stepped, .. } = &mut self.source else {
            unreachable!("a replay takes no window from its World");
        };
        *met = true;
        *stepped = true;
        Ok(Some((window, controls, joined)))
    }

    async fn windowed(
        &mut self,
        plan: &SemanticPlan,
        each: &impl AsyncFn(&At<'_, T>) -> Result<()>,
    ) -> Result<Option<Settled>> {
        let world = self.world;
        #[cfg(not(target_arch = "wasm32"))]
        let Some((window, controls, joined)) = self.next_window().await? else {
            return Ok(None);
        };
        #[cfg(target_arch = "wasm32")]
        let (window, controls) = {
            // Fixed membership: each worker must propose the same step, including
            // its sample range and optimizer controls, before running any seat.
            let (controls, _) = controls(&self.seats).await?.map_err(refused)?;
            let note = self.step_note(self.at.cursor, &controls, None)?;
            (world.open(self.at.version, note.as_bytes()).await?, controls)
        };

        // The cut is derived from the gangs the window is sealed with, never sent: the note
        // was taken before they were sealed.
        let replicas = world.replicas(&window);
        super::binding::check_owners(plan, &replicas)?;
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(keeps) = &mut self.kept {
            keeps.owners.ready(world, &keeps.root, keeps.epoch)?;
            if replicas.len() < self.takes.len() {
                // A lineage also requires the state outside the row, including moments.
                keeps.owners.writers(&replicas)?;
            }
        }
        let cut = replicas
            .iter()
            .map(|replica| [u64::from(*replica), self.takes[*replica as usize]]);
        let cut: Box<[[u64; 2]]> = cut.collect();
        let found = run(&self.seats, window.number, self.at.cursor, &cut, controls, plan, each).await?;
        let finding = if found.veto { Finding::Veto } else { Finding::Holds };
        let note = serde_json::to_vec(&Said {
            loss: found.loss.filter(|_| !found.veto),
        })?;
        let samples = cut.iter().map(|[_, count]| count).sum::<u64>();
        #[cfg(not(target_arch = "wasm32"))]
        let Source::World { writer, unheard, .. } = &mut self.source else {
            unreachable!("a replay takes no window from its World");
        };
        let record = async |decided: &Decided<'_>| {
            let verdict = Decision::from(decided.verdict());
            // A gang that was lost said nothing, so no note of a void window is read, and a
            // window that is skipped has no loss to tell.
            let loss = if verdict == Decision::Commit {
                let read = |(gang, slot, note): (u32, u32, &[u8])| {
                    let said = serde_json::from_slice::<Said>(note);
                    let said = said.with_context(|| format!("the note of gang {gang}, slot {slot}"))?;
                    // A process alone sends one already totalled report.
                    let replica = world.coord_of(gang, slot).map_or(0, |coord| coord.index(REPLICA));
                    Ok((replica, said.loss))
                };
                total(decided.notes().map(read).collect::<Result<Vec<_>>>()?)
            } else {
                None
            };
            #[cfg(not(target_arch = "wasm32"))]
            if let Some(writer) = writer {
                let line = Record {
                    window: window.number,
                    generation: window.generation,
                    state: self.at.version,
                    cursor: self.at.cursor,
                    sealed: window
                        .sealed
                        .iter()
                        .map(|member| [u64::from(member.gang), member.incarnation])
                        .collect(),
                    cut,
                    controls,
                    verdict,
                    loss,
                };
                writer.append(&Line::Window(line)).await?;
                *unheard = true;
            }
            Ok(serde_json::to_vec(&Said { loss })?)
        };
        let outcome = world.close(&window, self.at.version, finding, &note, record).await?;

        let (number, verdict) = (window.number, Decision::from(outcome.verdict));
        let mut loss = None;
        match verdict {
            Decision::Commit => {
                let said = serde_json::from_slice::<Said>(&outcome.note);
                loss = said
                    .with_context(|| format!("the note on the outcome of window {number}"))?
                    .loss;
                apply(&mut self.seats, found.steps, number, world, plan).await?;
                self.at.version += 1;
                self.at.cursor += samples;
                self.in_step()?;
            }
            Decision::Skip => self.at.cursor += samples,
            Decision::Void => {}
        }
        // A window that names gangs to take back took one back when it is not void and one of
        // them stands in it. One that is void, or that every named gang had left before it
        // was sealed, may have taken nobody back. The gangs a void window did take stand in
        // the next window all the same.
        #[cfg(not(target_arch = "wasm32"))]
        if let (Some(joined), Some(admits)) = (&joined, &mut self.admits) {
            let stand = world.replicas(&window);
            let stood = joined.gangs.iter().any(|gang| stand.contains(gang));
            admits.tried(stood && verdict != Decision::Void);
        }
        Ok(Some(Settled {
            window: number,
            verdict,
            at: self.at,
            loss,
        }))
    }

    #[cfg(not(target_arch = "wasm32"))]
    async fn replayed(
        &mut self,
        plan: &SemanticPlan,
        each: &impl AsyncFn(&At<'_, T>) -> Result<()>,
    ) -> Result<Option<Settled>> {
        let Source::Log(records) = &mut self.source else {
            unreachable!("the windows of a World are not replayed");
        };
        let Some(record) = records.next() else {
            return Ok(None);
        };
        let (number, at) = (record.window, self.at);
        ensure!(
            record.state == at.version && record.cursor == at.cursor,
            "the log's window {number} starts from version {} and sample {}, and this run is at version {} and \
             sample {}",
            record.state,
            record.cursor,
            at.version,
            at.cursor
        );
        let mut loss = None;
        // The log's verdict is what is applied: what the job skipped or lost is passed over.
        if record.verdict == Decision::Commit {
            for [replica, count] in &record.cut {
                ensure!(
                    self.takes.get(*replica as usize) == Some(count),
                    "the log's window {number} gives replica {replica} {count} samples, which is not what it takes"
                );
            }
            let (controls, said) = controls(&self.seats).await?.map_err(Error::msg)?;
            let theirs = serde_json::to_string(&record.controls)?;
            ensure!(
                theirs == said,
                "the log's window {number} was computed with {theirs} and this run would take {said}"
            );
            let found = run(&self.seats, number, record.cursor, &record.cut, controls, plan, each).await?;
            ensure!(
                !found.veto,
                "the log says window {number} was committed, and this run finds in it what is not finite"
            );
            apply(&mut self.seats, found.steps, number, self.world, plan).await?;
            loss = found.loss;
        }
        self.at = record.after();
        self.in_step()?;
        Ok(Some(Settled {
            window: number,
            verdict: record.verdict,
            at: self.at,
            loss,
        }))
    }
}

/// What the coordinates of one process found in a window.
struct Found<T: OptimizerElement> {
    steps: Box<[PreparedStep<T>]>,
    veto: bool,
    loss: Option<(f64, u64)>,
}

/// Run `each` at every seat together under the pass `pass`, for a window that starts at the
/// sample `cursor` and gives each replica of `cut` its count of samples, and check what the
/// program left at each seat.
async fn run<T: OptimizerElement + Serialize + DeserializeOwned>(
    seats: &[Seat<T>],
    pass: u64,
    cursor: u64,
    cut: &[[u64; 2]],
    controls: StepControls<T>,
    plan: &SemanticPlan,
    each: &impl AsyncFn(&At<'_, T>) -> Result<()>,
) -> Result<Found<T>> {
    let samples: u64 = cut.iter().map(|[_, count]| count).sum();
    ensure!(samples > 0, "window {pass} takes no sample");
    // One division, the same in every process: the seeds of a window are weighed alike.
    let weight = 1.0 / samples as f64;
    let mut ats = Vec::with_capacity(seats.len());
    for seat in seats {
        let replica = u64::from(seat.coord.index(REPLICA));
        let earlier = cut.iter().filter(|[held, _]| *held < replica);
        let from = cursor + earlier.map(|[_, count]| count).sum::<u64>();
        let count = cut.iter().find(|[held, _]| *held == replica).map(|[_, count]| *count);
        ats.push(At {
            plan,
            kept: RefCell::default(),
            step: RefCell::default(),
            seat,
            pass,
            samples: from..from + count.unwrap_or(0),
            weight: count.map(|_| weight),
            controls,
        });
    }
    // A coordinate waits for its peers inside the row, so the coordinates run together.
    try_join_all(ats.iter().map(|at| each(at))).await?;

    let mut veto = false;
    let mut losses = Vec::with_capacity(ats.len());
    let mut steps = Vec::with_capacity(ats.len());
    for at in ats {
        let (coord, kept) = (at.seat.coord, at.kept.into_inner());
        let Some(step) = at.step.into_inner() else {
            return Err(refused(format!(
                "{coord} sent nothing back in window {pass}: call At::backward or PipelinePlan::run once"
            )));
        };
        if let Some(name) = at.seat.optimizer.missing(&step) {
            return Err(refused(format!(
                "no cotangent came back for the parameter {name}, which the optimizer at {coord} updates: \
                     the row must bind each trained input by name"
            )));
        }
        steps.push(step);
        // A replay seat without samples can still own a reduced gradient.
        veto |= kept.veto;
        if at.weight.is_some() {
            losses.push((coord.index(REPLICA), kept.loss));
        }
    }
    Ok(Found {
        steps: steps.into(),
        veto,
        loss: total(losses),
    })
}

/// Take the step of the committed window `window` at every seat, with what its run left
/// there.
async fn apply<T: OptimizerElement + Serialize + DeserializeOwned>(
    seats: &mut [Seat<T>],
    steps: Box<[PreparedStep<T>]>,
    window: u64,
    world: &World,
    plan: &SemanticPlan,
) -> Result<()> {
    // Local owners exchange their stepped ranges with one another, so poll
    // their commits together just as we do for the row itself.
    try_join_all(seats.iter_mut().zip(steps).map(|(seat, step)| async move {
        let updated = seat.optimizer.parameters().active_len();
        let taken = seat
            .optimizer
            .commit(step, Some((world, plan, seat.coord, window)))
            .await?;
        ensure!(
            taken == updated,
            "window {window} is committed, and the optimizer at {} took {taken} of its {updated} updates",
            seat.coord
        );
        anyhow::Ok(())
    }))
    .await?;
    Ok(())
}

/// `seed` times `weight`, in the seed's own element type.
async fn weighed(seed: &Tensor, weight: f64) -> Result<Tensor> {
    let seed = seed.detach();
    match seed.dtype() {
        DType::F64 => seed.affine(weight, 0f64).await,
        DType::F32 => seed.affine(weight as f32, 0f32).await,
        other => Err(refused(format!(
            "a seed is an F32 or an F64 tensor, and one is {other:?}"
        ))),
    }
}

/// One coordinate's part in one window, as [`Trainer::step`] hands it to the program.
pub struct At<'a, T: OptimizerElement> {
    plan: &'a SemanticPlan,
    kept: RefCell<Kept>,
    step: RefCell<Option<PreparedStep<T>>>,
    seat: &'a Seat<T>,
    pass: u64,
    samples: Range<u64>,
    /// What the seeds of this coordinate are weighed by. Nothing for a replica the window has
    /// no term of.
    weight: Option<f64>,
    controls: StepControls<T>,
}

impl<T: OptimizerElement + Serialize + DeserializeOwned> At<'_, T> {
    pub fn coord(&self) -> MeshCoord {
        self.seat.coord
    }

    /// Bind named inputs to this seat's weights, leaving the program to supply only its
    /// other operands. See [`inputs`](super::inputs).
    pub fn inputs<P: RegionInputs<Option<Tensor>>>(
        &self,
        operand: impl FnMut(usize) -> Result<Option<Tensor>>,
    ) -> Result<P> {
        super::inputs(self.plan, self.coord(), &self.seat.model, operand)
    }

    /// The pass to follow the row under: the window's number. It is not a count of steps: a
    /// window that is void has a number too, and its samples are taken again under the next.
    pub fn pass(&self) -> u64 {
        self.pass
    }

    /// The samples the replica of this coordinate takes in the window, by their index in the
    /// order of the data: the replicas of a window take theirs one after another from its
    /// cursor. Empty for a replica the window has no term of, which a replay alone can meet:
    /// its coordinates run the row on anything of the right shape.
    pub fn samples(&self) -> Range<u64> {
        self.samples.clone()
    }

    /// The controls of the step the window would take, which the optimizer derives itself.
    pub fn controls(&self) -> StepControls<T> {
        self.controls
    }

    /// Report a summed loss over [`Self::samples`]. Multiple calls at one coordinate
    /// contribute to the same sum. If several coordinates hold it, report it at any
    /// or all of them. The first reporting coordinate of each replica in mesh order
    /// supplies its loss once; a nonfinite sum at **any** coordinate vetoes the window.
    pub fn loss(&self, sum: f64) {
        if self.weight.is_none() {
            return;
        }
        let mut kept = self.kept.borrow_mut();
        let (so_far, _) = kept.loss.unwrap_or_default();
        let sum = so_far + sum;
        kept.veto |= !sum.is_finite();
        kept.loss = Some((sum, self.samples.end - self.samples.start));
    }

    /// Prepared gradient payload by location after [`Self::backward`] or
    /// `PipelinePlan::run`, zero before it.
    pub fn gradient_bytes(&self) -> GradientBytes {
        self.step
            .borrow()
            .as_ref()
            .map_or_else(GradientBytes::default, PreparedStep::gradient_bytes)
    }

    /// Send the seeds of `run` back, and keep what returns for the optimizer of this
    /// coordinate.
    ///
    /// `seeds` holds the cotangent of the summed loss of this coordinate's samples for each
    /// output, as [`Run::backward`] takes them. They are weighed here by the number of samples
    /// the window takes over all its replicas, so the program weighs nothing itself. A
    /// coordinate of a replica the window has no term of sends none.
    ///
    /// Named inputs identify the parameters. Each updater retains the row's
    /// gradient through the verdict: the whole sum for ZeRO-1, just its
    /// ranges for ZeRO-2 or ZeRO-3. Call this once per seat and window.
    ///
    /// `gpu_gradient_budget` is the number of bytes this seat may keep on CUDA or HIP
    /// through the verdict, **in addition** to the memory needed with host staging.
    /// Divide available space among seats sharing a card. Each completed gradient
    /// that fits spends its entire backing size; the others go to host RAM. Pass zero
    /// for host staging only. CPU and other providers always hold gradients on the host.
    pub async fn backward<I: RegionInputs, const O: usize>(
        &self,
        run: Run<I, O>,
        seeds: [Option<Tensor>; O],
        mut gpu_gradient_budget: u64,
    ) -> Result<()> {
        self.begin_backward(run.coord(), run.pass(), run.plan())?;
        let mut sent = [const { None }; O];
        if let Some(weight) = self.weight {
            for (sent, seed) in sent.iter_mut().zip(&seeds) {
                if let Some(seed) = seed {
                    *sent = Some(weighed(seed, weight).await?);
                }
            }
        }
        let updates = self.updates(&run)?;
        let optimizer = &self.seat.optimizer;
        let mut step = optimizer.prepare_step(self.controls)?;
        let mut veto = false;
        run.backward_with(sent, async |input, cotangent| {
            let Some(name) = updates[input] else { return Ok(()) };
            veto |= self
                .seat
                .stage_gradient(&mut step, input, name, &cotangent, &mut gpu_gradient_budget)
                .await?;
            Ok(())
        })
        .await?;
        self.finish_backward(step, veto);
        Ok(())
    }

    fn begin_backward(&self, seat: MeshCoord, window: u64, plan: &SemanticPlan) -> Result<()> {
        let (coord, pass) = (self.seat.coord, self.pass);
        if seat != coord || window != pass {
            return Err(refused(format!("the run is not for {coord} in window {pass}")));
        }
        if !core::ptr::eq(plan, self.plan) && plan != self.plan {
            return Err(refused(format!(
                "the run at {coord} follows another plan in window {pass}"
            )));
        }
        let again = core::mem::replace(&mut self.kept.borrow_mut().returned, true);
        if again {
            return Err(refused(format!("{coord} submitted gradients twice in window {pass}")));
        }
        Ok(())
    }

    fn finish_backward(&self, step: PreparedStep<T>, veto: bool) {
        *self.step.borrow_mut() = Some(step);
        self.kept.borrow_mut().veto |= veto;
    }

    fn updates<I: RegionInputs, const O: usize>(&self, run: &Run<I, O>) -> Result<Box<[Option<&str>]>> {
        let coord = self.coord();
        let selected = self.seat.optimizer.parameters();
        let mut updates = vec![None; run.plan().inputs()].into_boxed_slice();
        for (input, update) in updates.iter_mut().enumerate() {
            let Some(binding) = run.plan().binding(input) else {
                continue;
            };
            let name = &*binding.name;
            let stored = &run.plan().values()[input];
            if !stored.tracked || !stored.label.layout.holds(coord) {
                continue;
            }
            let Ok(parameter) = selected.get(name) else {
                return Err(refused(format!(
                    "input {input} is said to be the parameter {name}, which the optimizer at {coord} does not hold"
                )));
            };
            let variable = parameter.variable();
            refusing(
                super::binding::check_variable(variable, name, stored, coord)
                    .with_context(|| format!("input {input} at {coord}")),
            )?;
            if !run.tracks_input(input, variable.tensor()) {
                return Err(refused(format!("input {input} is not the parameter {name} at {coord}")));
            }
            refusing(
                self.seat
                    .optimizer
                    .check_shard(name, run.plan(), coord, input)
                    .with_context(|| format!("input {input} at {coord}")),
            )?;
            // An optimizer exclusion skips the update, not the input's autograd history.
            if parameter.options().enabled {
                *update = Some(parameter.name());
            }
        }
        Ok(updates)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use core::time::Duration;

    use super::{
        Admits,
        CheckpointRead,
        LOSS_SAID,
        Said,
        roomy,
    };

    #[clumsy_compute_macros::test]
    async fn a_wrong_gradient_owner_is_refused_before_staging() -> crate::Result<()> {
        use crate::{
            AdamW,
            AdamWConfig,
            DType,
            Device,
            Tensor,
            TensorMut,
            VarBuilder,
            VarStore,
        };

        let model = VarStore::new();
        model.insert_parameter("p", TensorMut::from_slice(&[2f32], &[1])?)?;
        let state = VarStore::new();
        let adam = AdamW::new(
            model.parameters(),
            AdamWConfig::default(),
            VarBuilder::from_store(state.clone(), DType::F32, Device::Cpu),
        )
        .await?;
        let coord = super::MeshCoord::new(1, 0, 2);
        let seat = super::Seat::new(coord, model, state, adam)?;
        let mut step = seat.optimizer.prepare_step(seat.optimizer.next_controls().await?)?;
        let device = Device::from_env()?;
        let (gradient, cause) = if matches!(device, Device::Cpu) {
            (seat.model.get("p")?, "aliases writable optimizer state")
        } else {
            (
                Tensor::from_slice_on(&[1f32], &[1], &device).await?,
                "execution owner mismatch",
            )
        };
        let error = seat
            .stage_gradient(&mut step, 3, "p", &gradient, &mut 0)
            .await
            .unwrap_err();
        assert!(error.is::<super::gang::Refusal>(), "{error:#}");
        let message = error.to_string();
        for part in ["input 3", "parameter p", &coord.to_string(), cause] {
            assert!(message.contains(part), "{message}");
        }
        assert_eq!(seat.optimizer.missing(&step), Some("p"));
        assert_eq!(seat.optimizer.step_count()?, 0);
        Ok(())
    }

    #[test]
    fn a_mesh_is_refused_when_its_reports_have_no_room_for_what_a_driver_says() {
        // The longest a loss is written: every digit of an `f64` with its sign and exponent,
        // and of a `u64`.
        let longest = serde_json::to_vec(&Said {
            loss: Some((-2.2250738585072014e-308, u64::MAX)),
        });
        assert_eq!(longest.unwrap().len(), LOSS_SAID);
        // 53 replicas leave a report that many bytes, and one more does not.
        roomy(53).unwrap();
        let told = roomy(54).unwrap_err().to_string();
        assert!(
            told.contains("a mesh of 54 replicas leaves") && told.contains("55 bytes"),
            "{told}"
        );
    }

    #[test]
    fn a_try_that_takes_nobody_back_doubles_the_wait_for_the_next() {
        let mut admits = Admits {
            within: Duration::ZERO,
            wait: 0,
            gap: 1,
        };
        // Each try in a row that takes nobody back waits twice as long as the one before.
        for waits in [1, 2, 4] {
            admits.tried(false);
            assert_eq!((admits.wait, admits.gap), (waits, 2 * waits));
        }
        // One that takes a gang back leaves the wait it found, and the next that takes
        // nobody waits one step again.
        admits.tried(true);
        assert_eq!((admits.wait, admits.gap), (4, 1));
        admits.tried(false);
        assert_eq!((admits.wait, admits.gap), (1, 2));
    }

    #[test]
    fn the_build_says_how_a_checkpoint_is_read() {
        let set = std::env::var("CLUMSY_CONFIG_SET").unwrap_or_default();
        let asked = (set.split(',').filter_map(|setting| setting.trim().split_once('=')))
            .find(|(key, _)| key.trim() == "clumsy.mesh.checkpoint.read")
            .map(|(_, choice)| choice.trim().trim_matches(['"', '\'']).to_owned());
        let built = format!("{:?}", CheckpointRead::default());
        // The test reads the environment it runs in, which is the one its crate was built in
        // when Cargo runs it. A choice of null is no choice.
        match asked.as_deref().filter(|asked| *asked != "null") {
            Some(asked) => assert_eq!(built, asked, "CLUMSY_CONFIG_SET must rebuild how a checkpoint is read"),
            // A file may choose as well. Without one the source says.
            None if std::env::var_os("CLUMSY_CONFIG").is_none() => assert_eq!(built, "Idle"),
            None => {}
        }
    }
}
