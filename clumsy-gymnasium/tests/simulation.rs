use anyhow::{
    Result,
    bail,
    ensure,
};
use clumsy_gymnasium::{
    env::{
        Env,
        Step,
    },
    random::derive_seed,
    simulation::{
        PoolSelector,
        Simulation,
        SimulationConfig,
        StepBatch,
    },
};
use std::{
    future::Future,
    sync::{
        Arc,
        atomic::{
            AtomicBool,
            AtomicUsize,
            Ordering,
        },
        mpsc,
    },
    task::{
        Context,
        Poll,
        Waker,
    },
    time::Duration,
};

struct Counter {
    id: usize,
    seed: u64,
    tick: u64,
    value: u64,
}

impl Counter {
    fn new(id: usize) -> Self {
        Self {
            id,
            seed: 0,
            tick: 0,
            value: 0,
        }
    }

    fn observation(&self) -> [u64; 3] {
        [self.seed, self.tick, self.value]
    }
}

impl Env for Counter {
    type Observation = [u64; 3];
    type Action = u64;

    fn reset(&mut self, seed: u64) -> Result<Self::Observation> {
        self.seed = seed;
        self.tick = 0;
        self.value = 0;
        Ok(self.observation())
    }

    fn step(&mut self, action: u64) -> Result<Step<Self::Observation>> {
        if action == 99 {
            bail!("deliberate environment failure");
        }
        assert_ne!(action, 98, "deliberate environment panic");
        self.tick += 1;
        self.value += action;
        Ok(Step {
            observation: self.observation(),
            reward: self.value as f32,
            terminated: false,
            truncated: self.tick >= (2 + self.id % 3) as u64,
        })
    }
}

fn config(execution: PoolSelector, num_envs: usize) -> SimulationConfig {
    SimulationConfig {
        num_envs,
        seed: 1337,
        execution,
    }
}

async fn trajectory(execution: PoolSelector) -> Result<Vec<StepBatch<[u64; 3]>>> {
    let mut simulation = Simulation::new(config(execution, 7), |id| Ok(Counter::new(id)))?;
    let initial = simulation.reset().await?;
    for (id, observation) in initial.iter().enumerate() {
        assert_eq!(*observation, [derive_seed(1337, id as u64, 0), 0, 0]);
    }
    let mut batches = Vec::new();
    for tick in 0..12 {
        let actions = (0..7).map(|id| ((id + tick) % 5 + 1) as u64).collect();
        let batch = simulation.step(actions).await?;
        let reset = simulation.reset_done().await?;
        for (id, observation) in reset.iter().enumerate() {
            if batch.is_done(id) {
                assert_eq!(
                    *observation,
                    [derive_seed(1337, id as u64, batch.episode_ids[id] + 1), 0, 0]
                );
                assert!(
                    batch.observations[id][1] > 0,
                    "final observation was overwritten by reset"
                );
            } else {
                assert_eq!(*observation, batch.observations[id]);
            }
        }
        batches.push(batch);
    }
    simulation.shutdown()?;
    Ok(batches)
}

#[clumsy_tensor::test]
async fn scheduling_preserves_seeded_trajectories_and_partial_resets() -> Result<()> {
    let serial = trajectory(PoolSelector::Inline).await?;
    for threads in [1, 3] {
        // A caller's pool is named through the runtime that adopts it.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()?;
        let owner = clumsy_runtime::Runtime::builder().adopt_pool(Arc::new(pool)).build()?;
        let bound = PoolSelector::Bound(owner.domain().expect("an adopted pool makes a domain").clone());
        let parallel = trajectory(bound).await?;
        assert_eq!(serial, parallel, "different trajectory with {threads} workers");
    }
    assert_eq!(serial, trajectory(PoolSelector::Ambient).await?);
    Ok(())
}

#[clumsy_tensor::test]
async fn precondition_errors_do_not_advance_or_invalidate_environments() -> Result<()> {
    let mut simulation = Simulation::new(config(PoolSelector::Ambient, 2), |id| Ok(Counter::new(id)))?;
    assert!(simulation.step(vec![1, 1]).await.is_err());
    simulation.reset().await?;
    assert!(simulation.step(vec![1]).await.is_err());
    assert!(!simulation.is_closed());
    let first = simulation.step(vec![1, 2]).await?;
    assert_eq!(first.observations[0][1..], [1, 1]);
    assert_eq!(first.observations[1][1..], [1, 2]);
    let final_batch = simulation.step(vec![1, 2]).await?;
    assert!(final_batch.truncated[0]);
    assert!(!final_batch.terminated[0]);
    assert!(!final_batch.truncated[1]);
    assert!(simulation.step(vec![1, 2]).await.is_err());
    assert!(!simulation.is_closed());
    let next = simulation.reset_done().await?;
    assert_eq!(next[0][1..], [0, 0]);
    assert_eq!(next[1], final_batch.observations[1]);
    assert_eq!(final_batch.observations[0][1..], [2, 2]);
    Ok(())
}

#[clumsy_tensor::test]
async fn environment_failure_and_panic_invalidate_the_session() -> Result<()> {
    for bad_action in [99, 98] {
        let mut simulation = Simulation::new(config(PoolSelector::Ambient, 3), |id| Ok(Counter::new(id)))?;
        simulation.reset().await?;
        let error = simulation.step(vec![1, bad_action, 1]).await.unwrap_err();
        assert!(format!("{error:#}").contains("deliberate environment"));
        assert!(simulation.is_closed());
        assert!(simulation.reset().await.is_err());
        simulation.shutdown()?;
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn factory_failure_is_reported_by_reset() -> Result<()> {
    let mut simulation = Simulation::<Counter>::new(config(PoolSelector::Inline, 2), |id| {
        ensure!(id == 0, "factory failed on second environment");
        Ok(Counter::new(id))
    })?;
    assert!(format!("{:#}", simulation.reset().await.unwrap_err()).contains("factory failed"));
    assert!(simulation.is_closed());
    Ok(())
}

// Receiver is Send but not Sync: this environment also exercises the adapter's
// exclusive-ownership contract without an unnecessary environment Sync bound.
struct Gated {
    gate: Option<mpsc::Receiver<()>>,
    started: mpsc::Sender<()>,
    calls: Arc<AtomicUsize>,
    dropped: Arc<AtomicBool>,
}

impl Env for Gated {
    type Observation = usize;
    type Action = ();

    fn reset(&mut self, _seed: u64) -> Result<usize> {
        Ok(self.calls.load(Ordering::SeqCst))
    }

    fn step(&mut self, (): ()) -> Result<Step<usize>> {
        if let Some(gate) = self.gate.take() {
            self.started.send(())?;
            gate.recv()?;
        }
        let count = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
        Ok(Step {
            observation: count,
            reward: 0.0,
            terminated: false,
            truncated: false,
        })
    }
}

impl Drop for Gated {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::SeqCst);
    }
}

struct ReleaseOnDrop(Option<mpsc::Sender<()>>);

impl ReleaseOnDrop {
    fn release(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(());
        }
    }
}

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.release();
    }
}

#[clumsy_tensor::test]
async fn cancelled_wait_keeps_the_step_and_resume_does_not_duplicate_it() -> Result<()> {
    let (release_tx, release_rx) = mpsc::channel();
    let (started_tx, started_rx) = mpsc::channel();
    let calls = Arc::new(AtomicUsize::new(0));
    let dropped = Arc::new(AtomicBool::new(false));
    let mut environment = Some(Gated {
        gate: Some(release_rx),
        started: started_tx,
        calls: calls.clone(),
        dropped: dropped.clone(),
    });
    let mut simulation = Simulation::new(config(PoolSelector::Ambient, 1), move |_| {
        Ok(environment.take().unwrap())
    })?;
    // This guard is declared after the simulation so assertion unwinds release
    // the worker before Simulation::drop tries to join its coordinator.
    let mut release = ReleaseOnDrop(Some(release_tx));
    simulation.reset().await?;
    let mut wait = Box::pin(simulation.step(vec![()]));
    assert!(matches!(
        wait.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    started_rx.recv_timeout(Duration::from_secs(10))?;
    drop(wait);
    assert!(simulation.has_pending());
    assert!(simulation.step(vec![()]).await.is_err());
    release.release();
    let result = simulation.finish_step().await?;
    assert_eq!(result.observations, [1]);
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(!simulation.has_pending());
    assert_eq!(simulation.step(vec![()]).await?.observations, [2]);
    simulation.shutdown()?;
    assert!(dropped.load(Ordering::SeqCst));
    Ok(())
}

#[clumsy_tensor::test]
async fn shutdown_releases_an_unconsumed_reply_and_joins_the_environment_owner() -> Result<()> {
    let (release_tx, release_rx) = mpsc::channel();
    let (started_tx, started_rx) = mpsc::channel();
    let dropped = Arc::new(AtomicBool::new(false));
    let mut environment = Some(Gated {
        gate: Some(release_rx),
        started: started_tx,
        calls: Arc::new(AtomicUsize::new(0)),
        dropped: dropped.clone(),
    });
    let mut simulation = Simulation::new(config(PoolSelector::Ambient, 1), move |_| {
        Ok(environment.take().unwrap())
    })?;
    let mut release = ReleaseOnDrop(Some(release_tx));
    simulation.reset().await?;
    let mut wait = Box::pin(simulation.step(vec![()]));
    assert!(matches!(
        wait.as_mut().poll(&mut Context::from_waker(Waker::noop())),
        Poll::Pending
    ));
    started_rx.recv_timeout(Duration::from_secs(10))?;
    drop(wait);
    release.release();
    simulation.shutdown()?;
    assert!(dropped.load(Ordering::SeqCst));
    assert!(simulation.is_closed());
    simulation.shutdown()?;
    Ok(())
}

#[test]
fn empty_configuration_is_rejected_without_a_coordinator() {
    assert!(Simulation::new(config(PoolSelector::Ambient, 0), |id| Ok(Counter::new(id))).is_err());
}
