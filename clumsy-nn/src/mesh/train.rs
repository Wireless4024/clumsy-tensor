//! Training a mesh program one window at a time.
//!
//! A [`Trainer`] is where the processes of a mesh program settle a step: which samples it
//! takes, what its seeds are weighed by, whether it is applied, and where the run stands after
//! it. A process has one, with a [`Seat`] for each coordinate it runs.

use core::cell::RefCell;
use core::ops::Range;
use std::path::Path;

use anyhow::{
    Context,
    bail,
    ensure,
};
use clumsy_runtime::gang::{
    self,
    Finding,
};
use clumsy_tensor::mesh::{
    Decided,
    MeshAxis,
    MeshCoord,
    Run,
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

use super::log::{
    Decision,
    Header,
    Line,
    Log,
    Position,
    Record,
    Writer,
};
use crate::optim::all_finite;
use crate::{
    AdamW,
    DType,
    Error,
    Result,
    StepControls,
    Tensor,
};

const REPLICA: MeshAxis = MeshAxis::Replica;

/// An error of the program's own, which another attempt would meet again in every process. A
/// member of a job that leaves with one ends the job, and no gang is started again for it.
fn refused(reason: String) -> Error {
    gang::Refusal::new(reason).into()
}

/// `made`, with an error of it [refused](gang::Refusal): what is wrong with what a program
/// hands its driver is wrong the same way in every attempt.
fn refusing<T>(made: Result<T>) -> Result<T> {
    made.map_err(|error| match error.is::<gang::Refusal>() {
        true => error,
        false => refused(format!("{error:#}")),
    })
}

/// What one coordinate of a mesh program trains with: the optimizer of the parameters it
/// holds.
pub struct Seat<T> {
    coord: MeshCoord,
    optimizer: AdamW<T>,
    kept: RefCell<Kept>,
}

/// What one window leaves at a seat.
#[derive(Default)]
struct Kept {
    /// Whether the run of the window was sent back.
    returned: bool,
    /// The cotangent of each parameter the seat's optimizer updates, by its name.
    cotangents: Box<[(Box<str>, Tensor)]>,
    loss: Option<(f64, u64)>,
    /// A cotangent or a loss here is not finite.
    veto: bool,
}

impl<T> Seat<T> {
    /// The seat of `coord`, where `optimizer` updates what the coordinate holds of the
    /// parameters.
    pub fn new(coord: MeshCoord, optimizer: AdamW<T>) -> Self {
        Self {
            coord,
            optimizer,
            kept: RefCell::default(),
        }
    }

    pub fn coord(&self) -> MeshCoord {
        self.coord
    }

    pub fn optimizer(&self) -> &AdamW<T> {
        &self.optimizer
    }
}

/// What a window came to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settled {
    /// The window's number, which is the pass its run was followed under.
    pub window: u64,
    pub verdict: Decision,
    /// Where the run stands after the window.
    pub at: Position,
    /// The sum of the losses the coordinates said and the number of samples it is over, for a
    /// committed window in which any said one.
    pub loss: Option<(f64, u64)>,
}

/// What the process that opens a window says of it: where its samples start, the controls of
/// its step and how many samples each replica takes.
#[derive(Serialize)]
struct Open<'a, T> {
    cursor: u64,
    controls: &'a StepControls<T>,
    takes: &'a [u64],
}

/// What a process takes from the note of a window. The rest it compares, as text, with what
/// it would have said itself.
#[derive(Deserialize)]
struct Opened {
    cursor: u64,
}

/// The loss a process says with what it found, and the loss of a window on its outcome.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Said {
    loss: Option<(f64, u64)>,
}

/// The losses of `said`, added in their order. Nothing when nobody said one, and nothing for
/// a sum that is not finite, which a note has no way to say.
fn total(said: impl IntoIterator<Item = Option<(f64, u64)>>) -> Option<(f64, u64)> {
    let mut all = None;
    for (sum, count) in said.into_iter().flatten() {
        let (so_far, counted): (f64, u64) = all.unwrap_or((0.0, 0));
        all = Some((so_far + sum, counted.saturating_add(count)));
    }
    all.filter(|(sum, _)| sum.is_finite())
}

/// Where the windows of a run come from.
enum Source<T> {
    /// From the World: this process opens them, or waits for the process that does.
    World {
        /// The log of the process that opens the windows, when it keeps one.
        writer: Option<Writer>,
        /// Whether the log's last line is a window, which nothing yet says was heard.
        unheard: bool,
        /// Whether this process has met a window. What differs at the first one would differ
        /// in every attempt.
        met: bool,
    },
    /// From a log, in its order.
    Log(std::vec::IntoIter<Record<T>>),
}

/// The step driver of one process of a mesh program.
///
/// Each [step](Self::step) is one window: the samples the replicas take from the cursor, one
/// run of the program's row at every coordinate, and one update that every process applies or
/// none does. The driver weighs the seeds by the number of samples the window takes, so the
/// update is that of the mean loss over the replicas the window has terms of, and the same
/// whether a mesh runs in one process or as a job of gangs.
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
    source: Source<T>,
}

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
    /// `samples` is the label of the row's input of samples, which are counted along its
    /// tensor axis `axis`. A replica takes as many samples in a window as it holds of that
    /// value, so the label the row was derived from is also what cuts the data. A mesh of one
    /// replica takes the whole axis.
    ///
    /// Every optimizer has taken as many steps as `from` has versions. What is wrong with the
    /// seats, the samples or the start is [refused](gang::Refusal): another attempt would be
    /// handed the same.
    pub fn new(
        world: &'w World,
        seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        from: Position,
    ) -> Result<Self> {
        let source = Source::World {
            writer: None,
            unheard: false,
            met: false,
        };
        refusing(Self::seated(world, seats, samples, axis, from, source))
    }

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
        let source = Source::Log(log.windows.into_iter());
        let replay = Self::seated(world, seats, samples, axis, header.start, source)?;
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

    fn seated(
        world: &'w World,
        mut seats: Vec<Seat<T>>,
        samples: &ValueLabel,
        axis: usize,
        from: Position,
        source: Source<T>,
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
        for seat in &placed {
            ensure!(
                seat.optimizer.parameters().active_len() > 0,
                "the optimizer at {} updates no parameter",
                seat.coord
            );
        }
        let trainer = Self {
            world,
            seats: placed.into(),
            takes,
            at: from,
            source,
        };
        trainer.in_step()?;
        Ok(trainer)
    }

    /// Keep a log of the windows in `directory`: [`log_path`](super::log_path) names the
    /// file. The process that opens the windows writes it, and the call does nothing in any
    /// other, so every process of a program makes it alike.
    ///
    /// Each window is on disk before any process hears what it came to. A file that is there
    /// already is another launch's: it is [refused](gang::Refusal), so one directory holds
    /// the windows of one launch.
    pub fn record_in(&mut self, directory: &Path) -> Result<()> {
        let Source::World { writer, .. } = &mut self.source else {
            bail!("a replay keeps no log of its own");
        };
        ensure!(writer.is_none(), "the windows of this run are recorded already");
        if self.world.opens() {
            let header = Header::new(self.world.epoch(), extents(self.world), self.at, &self.takes);
            *writer = Some(Writer::create(directory, &header)?);
        }
        Ok(())
    }

    /// Where the run stands.
    pub fn position(&self) -> Position {
        self.at
    }

    /// The seats, in the order of the coordinates this process runs.
    pub fn seats(&self) -> &[Seat<T>] {
        &self.seats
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
    /// The process that opens the windows opens the next one, and every other process waits
    /// for it. `each` is then called once for every coordinate this process runs, all of them
    /// together: it follows the row under [`At::pass`] on the samples of [`At::samples`], says
    /// the [loss](At::loss), and hands its run and its seeds to [`At::backward`]. The window
    /// is then closed with what the process found, and when every process of the World holds
    /// its results it is committed, and every seat takes its step.
    ///
    /// Nothing is returned, and `each` is not called, once the run has reached the version or
    /// the cursor of `until`, whichever comes first, or once the process that opens the
    /// windows has parted. A window that is opened takes all of its samples, so the cursor may
    /// end past the bound.
    ///
    /// A process that finds a cotangent or a loss that is not finite vetoes the window. What
    /// the program itself gets wrong is [refused](gang::Refusal) before the process says
    /// anything of the window, since another attempt would get it wrong again: a coordinate
    /// that sends nothing back, a parameter the optimizer updates that no cotangent comes
    /// back for, a cotangent of other dims or another element type than its parameter
    /// declares, and a process whose samples, controls or version are not those of the first
    /// window it meets. A process that comes to differ later has diverged, and leaves with an
    /// error.
    pub async fn step(
        &mut self,
        until: Position,
        each: impl AsyncFn(&At<'_, T>) -> Result<()>,
    ) -> Result<Option<Settled>> {
        self.in_step()?;
        let reached = self.at.version >= until.version || self.at.cursor >= until.cursor;
        match &mut self.source {
            Source::Log(_) if reached => Ok(None),
            Source::Log(_) => self.replayed(&each).await,
            Source::World { writer, unheard, .. } if reached => {
                // The last window was closed, so every process that stands has heard of it.
                if let (Some(writer), true) = (writer, *unheard) {
                    writer.append(&Line::<T>::Heard).await?;
                    *unheard = false;
                }
                Ok(None)
            }
            Source::World { .. } => self.windowed(&each).await,
        }
    }

    async fn windowed(&mut self, each: &impl AsyncFn(&At<'_, T>) -> Result<()>) -> Result<Option<Settled>> {
        let world = self.world;
        let Source::World { writer, unheard, met } = &mut self.source else {
            unreachable!("a replay takes no window from its World");
        };
        // What differs at the first window a process meets is how the program was started,
        // and another attempt would start it so again.
        let first = !*met;
        let differs = |reason: String| if first { refused(reason) } else { Error::msg(reason) };
        let (controls, _) = controls(&self.seats).await?.map_err(&differs)?;
        let window = if world.opens() {
            let note = Open {
                cursor: self.at.cursor,
                controls: &controls,
                takes: &self.takes,
            };
            world.open(self.at.version, &serde_json::to_vec(&note)?).await?
        } else {
            let Some(window) = world.opened().await? else {
                return Ok(None);
            };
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
            let Ok(Opened { cursor }) = serde_json::from_slice(&window.note) else {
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
            let note = Open {
                cursor,
                controls: &controls,
                takes: &self.takes,
            };
            let ours = serde_json::to_string(&note)?;
            if ours.as_bytes() != &*window.note {
                return Err(differs(format!(
                    "window {number} is opened with {theirs} and this process holds {ours}"
                )));
            }
            self.at.cursor = cursor;
            window
        };
        *met = true;

        // The cut is derived from the gangs the window is sealed with, never sent: the note
        // was taken before they were sealed.
        let replicas = world.replicas(&window);
        let cut = replicas
            .iter()
            .map(|replica| [u64::from(*replica), self.takes[*replica as usize]]);
        let cut: Box<[[u64; 2]]> = cut.collect();
        let found = run(&self.seats, window.number, self.at.cursor, &cut, controls, each).await?;
        let finding = if found.veto { Finding::Veto } else { Finding::Holds };
        let note = serde_json::to_vec(&Said {
            loss: found.loss.filter(|_| !found.veto),
        })?;
        let sealed = window
            .sealed
            .iter()
            .map(|member| [u64::from(member.gang), member.incarnation]);
        let line = Record {
            window: window.number,
            generation: window.generation,
            state: self.at.version,
            cursor: self.at.cursor,
            sealed: sealed.collect(),
            cut,
            controls,
            verdict: Decision::Void,
            loss: None,
        };
        let samples = line.samples();
        let record = async |decided: &Decided<'_>| {
            let verdict = Decision::from(decided.verdict());
            // A gang that was lost said nothing, so no note of a void window is read, and a
            // window that is skipped has no loss to tell.
            let loss = if verdict == Decision::Commit {
                let read = |(gang, slot, note): (u32, u32, &[u8])| {
                    let said = serde_json::from_slice::<Said>(note);
                    let said = said.with_context(|| format!("the note of gang {gang}, slot {slot}"))?;
                    Ok(said.loss)
                };
                total(decided.notes().map(read).collect::<Result<Vec<_>>>()?)
            } else {
                None
            };
            if let Some(writer) = writer {
                writer.append(&Line::Window(Record { verdict, loss, ..line })).await?;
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
                apply(&mut self.seats, number).await?;
                self.at.version += 1;
                self.at.cursor += samples;
                self.in_step()?;
            }
            Decision::Skip => self.at.cursor += samples,
            Decision::Void => {}
        }
        Ok(Some(Settled {
            window: number,
            verdict,
            at: self.at,
            loss,
        }))
    }

    async fn replayed(&mut self, each: &impl AsyncFn(&At<'_, T>) -> Result<()>) -> Result<Option<Settled>> {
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
            let found = run(&self.seats, number, record.cursor, &record.cut, controls, each).await?;
            ensure!(
                !found.veto,
                "the log says window {number} was committed, and this run finds in it what is not finite"
            );
            apply(&mut self.seats, number).await?;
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
struct Found {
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
    each: &impl AsyncFn(&At<'_, T>) -> Result<()>,
) -> Result<Found> {
    let samples: u64 = cut.iter().map(|[_, count]| count).sum();
    ensure!(samples > 0, "window {pass} takes no sample");
    // One division, the same in every process: the seeds of a window are weighed alike.
    let weight = 1.0 / samples as f64;
    let mut ats = Vec::with_capacity(seats.len());
    for seat in seats {
        *seat.kept.borrow_mut() = Kept::default();
        let replica = u64::from(seat.coord.index(REPLICA));
        let earlier = cut.iter().filter(|[held, _]| *held < replica);
        let from = cursor + earlier.map(|[_, count]| count).sum::<u64>();
        let count = cut.iter().find(|[held, _]| *held == replica).map(|[_, count]| *count);
        ats.push(At {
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
    for at in &ats {
        let (coord, kept) = (at.seat.coord, at.seat.kept.borrow());
        if !kept.returned {
            return Err(refused(format!(
                "{coord} sent nothing back in window {pass}: every coordinate hands its run to `At::backward`"
            )));
        }
        let selected = at.seat.optimizer.parameters();
        for parameter in selected.iter().filter(|parameter| parameter.options().enabled) {
            let name = parameter.name();
            if !kept.cotangents.iter().any(|(known, _)| **known == *name) {
                return Err(refused(format!(
                    "no cotangent came back for the parameter {name}, which the optimizer at {coord} updates: \
                     `At::backward` is told which input each parameter is"
                )));
            }
        }
        // A replica the window has no term of says nothing of it.
        if at.weight.is_some() {
            veto |= kept.veto;
            losses.push(kept.loss);
        }
    }
    Ok(Found {
        veto,
        loss: total(losses),
    })
}

/// Take the step of the committed window `window` at every seat, with what its run left
/// there.
async fn apply<T: OptimizerElement + Serialize + DeserializeOwned>(seats: &mut [Seat<T>], window: u64) -> Result<()> {
    for seat in seats {
        let kept = core::mem::take(seat.kept.get_mut());
        let held = |name: &str| {
            let found = kept.cotangents.iter().find(|(known, _)| **known == *name);
            found.map(|(_, cotangent)| cotangent.clone())
        };
        let updated = seat.optimizer.parameters().active_len();
        let taken = (seat.optimizer)
            .step_with(async |parameter| Ok(held(parameter.name())))
            .await?;
        ensure!(
            taken == updated,
            "window {window} is committed, and the optimizer at {} took {taken} of its {updated} updates",
            seat.coord
        );
    }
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
pub struct At<'a, T> {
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

    /// Say the sum of the losses of `count` samples this coordinate computed. The window's
    /// loss is the sum over every coordinate that says one, in the order of the coordinates,
    /// so a loss that every slice of a replica holds is said at one of them. A sum that is not
    /// finite vetoes the window.
    pub fn loss(&self, sum: f64, count: u64) {
        if self.weight.is_none() {
            return;
        }
        let mut kept = self.seat.kept.borrow_mut();
        let (so_far, counted) = kept.loss.unwrap_or((0.0, 0));
        let sum = so_far + sum;
        kept.veto |= !sum.is_finite();
        kept.loss = Some((sum, counted.saturating_add(count)));
    }

    /// Send the seeds of `run` back, and keep what returns for the optimizer of this
    /// coordinate.
    ///
    /// `seeds` holds the cotangent of the summed loss of this coordinate's samples for each
    /// output, as [`Run::backward`] takes them. They are weighed here by the number of samples
    /// the window takes over all its replicas, so the program weighs nothing itself. A
    /// coordinate of a replica the window has no term of sends none.
    ///
    /// `parameters` says which parameter each input of the row is, by the name the seat's
    /// optimizer knows it under, and nothing for an input that is not trained. A window
    /// carries one run, so a coordinate calls this once in each.
    pub async fn backward<const I: usize, const O: usize>(
        &self,
        run: Run<I, O>,
        seeds: [Option<Tensor>; O],
        parameters: [Option<&str>; I],
    ) -> Result<()> {
        let (coord, pass) = (self.seat.coord, self.pass);
        let again = core::mem::replace(&mut self.seat.kept.borrow_mut().returned, true);
        if again {
            return Err(refused(format!(
                "{coord} sends a second run back in window {pass}, and a window carries one"
            )));
        }
        let mut sent = [const { None }; O];
        if let Some(weight) = self.weight {
            for (sent, seed) in sent.iter_mut().zip(&seeds) {
                if let Some(seed) = seed {
                    *sent = Some(weighed(seed, weight).await?);
                }
            }
        }
        let returned = run.backward(sent).await?;

        let selected = self.seat.optimizer.parameters();
        let mut cotangents: Vec<(Box<str>, Tensor)> = Vec::new();
        let mut veto = false;
        for (input, name) in parameters.iter().enumerate() {
            let Some(name) = name else { continue };
            let Ok(parameter) = selected.get(name) else {
                return Err(refused(format!(
                    "input {input} is said to be the parameter {name}, which the optimizer at {coord} does not hold"
                )));
            };
            if !parameter.options().enabled {
                continue;
            }
            let name = parameter.name();
            if cotangents.iter().any(|(known, _)| **known == *name) {
                return Err(refused(format!("two inputs are said to be the parameter {name}")));
            }
            let Some(cotangent) = &returned[input] else {
                return Err(refused(format!(
                    "nothing came back for input {input} at {coord}, which is the parameter {name}: its optimizer \
                     updates it, so the row tracks it"
                )));
            };
            let held = parameter.variable().tensor();
            if !cotangent.layout().dims().eq(held.layout().dims()) {
                let (came, holds): (Vec<_>, Vec<_>) =
                    (cotangent.layout().dims().collect(), held.layout().dims().collect());
                return Err(refused(format!(
                    "the cotangent of the parameter {name} at {coord} has dims {came:?} and the parameter {holds:?}"
                )));
            }
            let came = cotangent.dtype();
            let declared = refusing(parameter.resolved_gradient_dtype())?;
            if declared.is_some_and(|dtype| dtype != came) {
                return Err(refused(format!(
                    "the cotangent of the parameter {name} at {coord} is {came:?} and its gradient is declared \
                     {declared:?}"
                )));
            }
            if !matches!(came, DType::F32 | DType::F64 | DType::BF16) {
                return Err(refused(format!(
                    "the cotangent of the parameter {name} at {coord} is {came:?}, and a cotangent is an F32, an \
                     F64 or a BF16 tensor"
                )));
            }
            // What a replica the window has no term of receives is the sum of the others'
            // terms, which they check themselves.
            if self.weight.is_some() {
                let finite = all_finite(cotangent).await;
                veto |= !finite.with_context(|| format!("the cotangent of the parameter {name} at {coord}"))?;
            }
            cotangents.push((name.into(), cotangent.clone()));
        }
        let mut kept = self.seat.kept.borrow_mut();
        kept.cotangents = cotangents.into();
        kept.veto |= veto;
        Ok(())
    }
}
