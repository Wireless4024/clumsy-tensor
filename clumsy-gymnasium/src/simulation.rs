//! Persistent, ordered simulation batches with a synchronous Rayon coordinator.
//!
//! The coordinator owns the environments. Channel waits occur on its dedicated
//! thread; Rayon workers only execute finite environment operations. Replies
//! contain owned CPU observations, never tensor or device handles.

use crate::{
    env::Env,
    random::derive_seed,
};
use anyhow::{
    Context,
    Result,
    anyhow,
    bail,
    ensure,
};
use rayon::prelude::*;
use std::{
    future::Future,
    panic::{
        AssertUnwindSafe,
        catch_unwind,
    },
    pin::Pin,
    sync::Arc,
    thread::JoinHandle,
};

/// Where finite environment operations execute.
#[derive(Clone, Debug, Default)]
pub enum Execution {
    /// Execute each lane on the simulation coordinator, in row order.
    Serial,
    /// Use the existing global Rayon pool.
    #[default]
    Rayon,
    /// Use a caller-owned pool without changing the global pool configuration.
    Pool(Arc<rayon::ThreadPool>),
}

/// Persistent environment count, experiment seed, and CPU execution policy.
#[derive(Clone, Debug)]
pub struct SimulationConfig {
    pub num_envs: usize,
    pub seed: u64,
    pub execution: Execution,
}

impl Default for SimulationConfig {
    fn default() -> Self {
        Self {
            num_envs: 64,
            seed: 42,
            execution: Execution::Rayon,
        }
    }
}

/// One transition from every environment, in stable environment-index order.
///
/// `observations` contains the states produced by the actions, including final
/// observations at episode boundaries. No reset occurs while producing a step
/// batch. Consume any final-state values before calling [`Simulation::reset_done`].
#[derive(Clone, Debug, PartialEq)]
pub struct StepBatch<O> {
    pub observations: Vec<O>,
    pub rewards: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    pub episode_ids: Vec<u64>,
}

impl<O> StepBatch<O> {
    /// Number of independent environment transitions in this batch.
    pub fn len(&self) -> usize {
        self.observations.len()
    }

    /// Whether the batch contains no transitions.
    pub fn is_empty(&self) -> bool {
        self.observations.is_empty()
    }

    /// Whether the given environment ended its episode on this step.
    pub fn is_done(&self, index: usize) -> bool {
        self.terminated[index] || self.truncated[index]
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RequestKind {
    Reset,
    ResetDone,
    Step,
}

enum Operation<A> {
    Reset,
    ResetDone,
    Step(Vec<A>),
}

impl<A> Operation<A> {
    fn kind(&self) -> RequestKind {
        match self {
            Self::Reset => RequestKind::Reset,
            Self::ResetDone => RequestKind::ResetDone,
            Self::Step(_) => RequestKind::Step,
        }
    }
}

struct Request<A> {
    id: u64,
    operation: Operation<A>,
}

enum Output<O> {
    Reset(Vec<O>),
    Step(StepBatch<O>),
}

struct Reply<O> {
    id: u64,
    output: Result<Output<O>>,
}

struct Pending<O> {
    id: u64,
    kind: RequestKind,
    receive: Pin<Box<dyn Future<Output = Result<Reply<O>>> + Send>>,
}

/// A bounded asynchronous client for persistent CPU simulations.
///
/// Construction starts one coordinator thread. The factory creates each
/// environment on that thread when the first reset request is processed.
/// Environments and RNG state remain on the coordinator; temporary exclusive
/// borrows can move through Rayon. No `Sync` or `Clone` bound is required on an
/// environment or action.
///
/// There is at most one outstanding request. Dropping a pending [`Self::step`]
/// future retains its receive operation in this client. Use [`Self::finish_step`]
/// to consume the existing reply, rather than submitting the actions again.
/// Reset waits have the corresponding [`Self::finish_reset`] method.
///
/// Dropping the client closes both channel directions and joins the coordinator.
/// This can block until an already-running environment operation finishes. An
/// environment error or unwinding panic invalidates the session: other lanes may
/// already have advanced, so a failed batch cannot be retried.
pub struct Simulation<E>
where
    E: Env + Send + 'static,
    E::Observation: Clone + Send + 'static,
    E::Action: Send + 'static,
{
    commands: kanal::Sender<Request<E::Action>>,
    replies: kanal::AsyncReceiver<Reply<E::Observation>>,
    coordinator: Option<JoinHandle<()>>,
    pending: Option<Pending<E::Observation>>,
    next_request: u64,
    num_envs: usize,
    initialized: bool,
    done: Vec<bool>,
    closed: bool,
}

impl<E> std::fmt::Debug for Simulation<E>
where
    E: Env + Send + 'static,
    E::Observation: Clone + Send + 'static,
    E::Action: Send + 'static,
{
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Simulation")
            .field("num_envs", &self.num_envs)
            .field("initialized", &self.initialized)
            .field("pending", &self.pending.as_ref().map(|pending| pending.kind))
            .field("closed", &self.closed)
            .finish_non_exhaustive()
    }
}

impl<E> Simulation<E>
where
    E: Env + Send + 'static,
    E::Observation: Clone + Send + 'static,
    E::Action: Send + 'static,
{
    /// Start a coordinator with one environment per stable row index.
    ///
    /// `factory` runs only on the coordinator. Factory failures are reported by
    /// the first reset, before any observations are published.
    pub fn new<F>(config: SimulationConfig, factory: F) -> Result<Self>
    where
        F: FnMut(usize) -> Result<E> + Send + 'static,
    {
        ensure!(config.num_envs > 0, "simulation needs at least one environment");
        let num_envs = config.num_envs;
        let (commands, command_receiver) = kanal::bounded(1);
        let (reply_sender, replies) = kanal::bounded(1);
        let coordinator = std::thread::Builder::new()
            .name("clumsy-simulation".to_owned())
            .spawn(move || coordinator(config, factory, command_receiver, reply_sender))
            .context("start simulation coordinator")?;
        Ok(Self {
            commands,
            replies: replies.to_async(),
            coordinator: Some(coordinator),
            pending: None,
            next_request: 0,
            num_envs,
            initialized: false,
            done: vec![false; num_envs],
            closed: false,
        })
    }

    /// Persistent environment count, independent of Rayon worker count.
    pub fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Whether a submitted operation still has an unconsumed reply.
    pub fn has_pending(&self) -> bool {
        self.pending.is_some()
    }

    /// Whether this client was shut down or invalidated by a worker failure.
    pub fn is_closed(&self) -> bool {
        self.closed
    }

    /// Reset all environments to their next logical episode.
    ///
    /// Each row starts at episode zero. Subsequent resets increment that row's
    /// episode counter. Seeds depend on the experiment seed, row index, and
    /// episode counter, never on worker IDs or completion order.
    pub async fn reset(&mut self) -> Result<Vec<E::Observation>> {
        self.begin(Operation::Reset)?;
        self.finish_reset().await
    }

    /// Reset only rows whose previous transition terminated or was truncated.
    ///
    /// Returns current observations for every row. Continuing rows preserve
    /// their state and episode counter. Final observations remain in the
    /// previously returned [`StepBatch`]. Call [`Self::reset`] before first use.
    pub async fn reset_done(&mut self) -> Result<Vec<E::Observation>> {
        ensure!(self.initialized, "reset the simulation before reset_done");
        self.begin(Operation::ResetDone)?;
        self.finish_reset().await
    }

    /// Consume an outstanding reset reply, including after its outer wait was dropped.
    pub async fn finish_reset(&mut self) -> Result<Vec<E::Observation>> {
        let kind = self.pending.as_ref().context("no pending reset")?.kind;
        ensure!(kind != RequestKind::Step, "a step is pending; use finish_step");
        match self.finish(kind).await? {
            Output::Reset(observations) => {
                self.initialized = true;
                self.done.fill(false);
                Ok(observations)
            }
            Output::Step(_) => self.protocol_error("received a step reply for a reset"),
        }
    }

    /// Advance every row once using the corresponding action.
    ///
    /// Action count and completed-episode preconditions are checked before
    /// submission, so these errors do not mutate any environment. A subsequent
    /// environment error invalidates the whole session.
    pub async fn step(&mut self, actions: Vec<E::Action>) -> Result<StepBatch<E::Observation>> {
        ensure!(self.initialized, "reset the simulation before stepping");
        ensure!(
            actions.len() == self.num_envs,
            "expected {} actions, received {}",
            self.num_envs,
            actions.len()
        );
        ensure!(
            !self.done.iter().any(|done| *done),
            "reset completed environments before stepping"
        );
        self.begin(Operation::Step(actions))?;
        self.finish_step().await
    }

    /// Consume an outstanding step reply without submitting the actions again.
    pub async fn finish_step(&mut self) -> Result<StepBatch<E::Observation>> {
        match self.finish(RequestKind::Step).await? {
            Output::Step(batch) => {
                for ((done, terminated), truncated) in self.done.iter_mut().zip(&batch.terminated).zip(&batch.truncated)
                {
                    *done = *terminated || *truncated;
                }
                Ok(batch)
            }
            Output::Reset(_) => self.protocol_error("received a reset reply for a step"),
        }
    }

    /// Close both channels and join the coordinator.
    ///
    /// Closing the reply channel first releases a coordinator that is sending
    /// an unconsumed result. Already-running environment work finishes before
    /// this method returns. Calling this method again is harmless.
    pub fn shutdown(&mut self) -> Result<()> {
        self.close_channels();
        self.pending = None;
        if let Some(coordinator) = self.coordinator.take() {
            coordinator
                .join()
                .map_err(|payload| anyhow!("simulation coordinator panicked: {}", panic_message(payload)))?;
        }
        Ok(())
    }

    fn begin(&mut self, operation: Operation<E::Action>) -> Result<()> {
        ensure!(!self.closed, "simulation session is closed");
        ensure!(
            self.pending.is_none(),
            "an operation is pending; finish its reply before submitting another"
        );
        let id = self.next_request;
        let next = id.checked_add(1).context("simulation request counter exhausted")?;
        let kind = operation.kind();
        let receiver = self.replies.clone();
        // The future owns its receiver and remains pinned in the client. The
        // raw receive future must survive cancellation of an outer step wait.
        let receive = Box::pin(async move { receiver.recv().await.context("simulation reply channel disconnected") });
        self.pending = Some(Pending { id, kind, receive });
        // One request may be outstanding and the channel has capacity one.
        // Nonblocking submission makes acceptance unambiguous if a caller
        // cancels the surrounding async method immediately afterward.
        match self.commands.try_send(Request { id, operation }) {
            Ok(true) => {
                self.next_request = next;
                Ok(())
            }
            Ok(false) => self.protocol_error("simulation command channel unexpectedly full"),
            Err(error) => {
                self.close_channels();
                self.pending = None;
                Err(error).context("simulation command channel disconnected")
            }
        }
    }

    async fn finish(&mut self, kind: RequestKind) -> Result<Output<E::Observation>> {
        let pending = self.pending.as_mut().context("no pending simulation operation")?;
        ensure!(
            pending.kind == kind,
            "pending simulation operation has a different kind"
        );
        let reply = pending.receive.as_mut().await;
        let expected = self
            .pending
            .take()
            .expect("pending receive remains until completion")
            .id;
        let reply = match reply {
            Ok(reply) => reply,
            Err(error) => {
                self.close_channels();
                return Err(error);
            }
        };
        if reply.id != expected {
            return self.protocol_error("simulation reply sequence mismatch");
        }
        if reply.output.is_err() {
            self.close_channels();
        }
        reply.output
    }

    fn protocol_error<T>(&mut self, message: &str) -> Result<T> {
        self.close_channels();
        self.pending = None;
        bail!("{message}")
    }

    fn close_channels(&mut self) {
        self.closed = true;
        let _ = self.replies.close();
        let _ = self.commands.close();
    }
}

impl<E> Drop for Simulation<E>
where
    E: Env + Send + 'static,
    E::Observation: Clone + Send + 'static,
    E::Action: Send + 'static,
{
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

struct Lane<E: Env> {
    env: E,
    observation: Option<E::Observation>,
    episode: Option<u64>,
    done: bool,
}

fn coordinator<E, F>(
    config: SimulationConfig,
    mut factory: F,
    commands: kanal::Receiver<Request<E::Action>>,
    replies: kanal::Sender<Reply<E::Observation>>,
) where
    E: Env + Send + 'static,
    E::Observation: Clone + Send + 'static,
    E::Action: Send + 'static,
    F: FnMut(usize) -> Result<E>,
{
    let mut lanes: Option<Vec<Lane<E>>> = None;
    while let Ok(request) = commands.recv() {
        let output = catch_unwind(AssertUnwindSafe(|| {
            if lanes.is_none() {
                lanes = Some(
                    (0..config.num_envs)
                        .map(|index| {
                            Ok(Lane {
                                env: factory(index).with_context(|| format!("create environment {index}"))?,
                                observation: None,
                                episode: None,
                                done: false,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            process(
                lanes.as_mut().expect("environments initialized"),
                &config,
                request.operation,
            )
        }))
        .unwrap_or_else(|payload| Err(anyhow!("simulation operation panicked: {}", panic_message(payload))));
        let failed = output.is_err();
        if replies.send(Reply { id: request.id, output }).is_err() || failed {
            break;
        }
    }
}

fn process<E>(
    lanes: &mut [Lane<E>],
    config: &SimulationConfig,
    operation: Operation<E::Action>,
) -> Result<Output<E::Observation>>
where
    E: Env + Send,
    E::Observation: Clone + Send,
    E::Action: Send,
{
    match operation {
        Operation::Reset => reset(lanes, config, true).map(Output::Reset),
        Operation::ResetDone => reset(lanes, config, false).map(Output::Reset),
        Operation::Step(actions) => step(lanes, &config.execution, actions).map(Output::Step),
    }
}

fn reset<E>(lanes: &mut [Lane<E>], config: &SimulationConfig, all: bool) -> Result<Vec<E::Observation>>
where
    E: Env + Send,
    E::Observation: Clone + Send,
{
    let reset_lane = |(index, lane): (usize, &mut Lane<E>)| {
        if all || lane.done {
            let episode = match lane.episode {
                Some(episode) => episode.checked_add(1).context("simulation episode counter exhausted")?,
                None => 0,
            };
            let seed = derive_seed(config.seed, index as u64, episode);
            let observation = lane
                .env
                .reset(seed)
                .with_context(|| format!("reset environment {index}"))?;
            lane.observation = Some(observation);
            lane.episode = Some(episode);
            lane.done = false;
        }
        lane.observation
            .clone()
            .context("reset the simulation before reset_done")
    };
    let observations: Vec<Result<E::Observation>> = match &config.execution {
        Execution::Serial => lanes.iter_mut().enumerate().map(reset_lane).collect(),
        Execution::Rayon => lanes.par_iter_mut().enumerate().map(reset_lane).collect(),
        Execution::Pool(pool) => pool.install(|| lanes.par_iter_mut().enumerate().map(reset_lane).collect()),
    };
    observations.into_iter().collect()
}

fn step<E>(lanes: &mut [Lane<E>], execution: &Execution, actions: Vec<E::Action>) -> Result<StepBatch<E::Observation>>
where
    E: Env + Send,
    E::Observation: Clone + Send,
    E::Action: Send,
{
    ensure!(actions.len() == lanes.len(), "action batch length mismatch");
    ensure!(
        lanes.iter().all(|lane| lane.observation.is_some() && !lane.done),
        "reset all uninitialized or completed environments before stepping"
    );
    let step_lane = |(index, (lane, action)): (usize, (&mut Lane<E>, E::Action))| {
        let result = lane
            .env
            .step(action)
            .with_context(|| format!("step environment {index}"))?;
        lane.observation = Some(result.observation.clone());
        lane.done = result.terminated || result.truncated;
        Ok((result, lane.episode.expect("initialized environment has an episode")))
    };
    let transitions: Vec<Result<_>> = match execution {
        Execution::Serial => lanes.iter_mut().zip(actions).enumerate().map(step_lane).collect(),
        Execution::Rayon => lanes
            .par_iter_mut()
            .zip(actions.into_par_iter())
            .enumerate()
            .map(step_lane)
            .collect(),
        Execution::Pool(pool) => pool.install(|| {
            lanes
                .par_iter_mut()
                .zip(actions.into_par_iter())
                .enumerate()
                .map(step_lane)
                .collect()
        }),
    };
    let mut batch = StepBatch {
        observations: Vec::with_capacity(lanes.len()),
        rewards: Vec::with_capacity(lanes.len()),
        terminated: Vec::with_capacity(lanes.len()),
        truncated: Vec::with_capacity(lanes.len()),
        episode_ids: Vec::with_capacity(lanes.len()),
    };
    for transition in transitions {
        let (transition, episode) = transition?;
        batch.observations.push(transition.observation);
        batch.rewards.push(transition.reward);
        batch.terminated.push(transition.terminated);
        batch.truncated.push(transition.truncated);
        batch.episode_ids.push(episode);
    }
    Ok(batch)
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_owned()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "non-string panic payload".to_owned()
    }
}
