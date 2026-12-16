use anyhow::Result;
use clumsy_gymnasium::{
    Env,
    PoolSelector,
    Simulation,
    SimulationConfig,
    Step,
};
use clumsy_reinforcement_learning::rollout::{
    BatchPolicy,
    PolicyDecision,
    RolloutBatch,
    RolloutCollector,
};
use std::{
    cell::{
        Cell,
        RefCell,
    },
    future::{
        Future,
        pending,
        poll_fn,
    },
    rc::Rc,
    sync::{
        Arc,
        atomic::{
            AtomicUsize,
            Ordering,
        },
    },
    task::Poll,
};

fn close(actual: f32, expected: f32) {
    assert!((actual - expected).abs() < 2e-5, "{actual} differs from {expected}");
}

fn boundary_fixture() -> RolloutBatch<(), ()> {
    RolloutBatch {
        num_envs: 1,
        steps: 4,
        observations: vec![(); 4],
        records: vec![(); 4],
        values: vec![0.5, 0.6, 0.7, 0.8],
        rewards: vec![1.0, 2.0, 3.0, 4.0],
        terminated: vec![false, false, false, true],
        truncated: vec![false, true, false, false],
        // The terminal sentinel must not contribute to a bootstrap.
        next_values: vec![0.6, 10.0, 0.8, 999.0],
        episodes: vec![],
    }
}

#[test]
fn gae_bootstraps_truncation_but_stops_its_trace() -> Result<()> {
    let batch = boundary_fixture();
    let (advantages, returns) = batch.advantages(0.9, 0.8)?;
    for (actual, expected) in advantages.into_iter().zip([8.528, 10.4, 5.324, 3.2]) {
        close(actual, expected);
    }
    for (actual, expected) in returns.into_iter().zip([9.028, 11.0, 6.024, 4.0]) {
        close(actual, expected);
    }
    let (advantages, returns) = batch.advantages_scaled(0.9, 0.8, 0.1)?;
    for (actual, expected) in advantages.into_iter().zip([6.332, 8.6, 0.032, -0.4]) {
        close(actual, expected);
    }
    for (actual, expected) in returns.into_iter().zip([6.832, 9.2, 0.732, 0.4]) {
        close(actual, expected);
    }
    Ok(())
}

#[test]
fn gae_keeps_time_major_environment_traces_separate() -> Result<()> {
    let batch = RolloutBatch {
        num_envs: 2,
        steps: 2,
        observations: vec![(); 4],
        records: vec![(); 4],
        values: vec![0.0; 4],
        rewards: vec![1.0, 10.0, 2.0, 20.0],
        terminated: vec![false; 4],
        truncated: vec![false; 4],
        next_values: vec![0.0; 4],
        episodes: vec![],
    };
    assert_eq!(batch.advantages(0.5, 1.0)?.0, [2.0, 20.0, 2.0, 20.0]);
    Ok(())
}

#[test]
fn gae_rejects_inconsistent_and_nonfinite_input() {
    let mut batch = boundary_fixture();
    assert!(batch.advantages(f32::NAN, 0.8).is_err());
    assert!(batch.advantages(0.9, 1.1).is_err());
    assert!(batch.advantages_scaled(0.9, 0.8, 0.0).is_err());
    assert!(batch.advantages_scaled(0.9, 0.8, f32::INFINITY).is_err());
    batch.records.pop();
    assert!(batch.advantages(0.9, 0.8).is_err());
    batch.records.push(());
    batch.rewards[0] = f32::NAN;
    assert!(batch.advantages(0.9, 0.8).is_err());
}

// Neither actions nor local training records need to implement Clone.
struct Tick;
struct LocalRecord(Rc<()>);

struct CounterEnv {
    count: u32,
    limit: u32,
    terminal: bool,
    reward: f32,
    operations: Option<Arc<AtomicUsize>>,
}

impl Env for CounterEnv {
    type Observation = u32;
    type Action = Tick;

    fn reset(&mut self, _: u64) -> Result<u32> {
        self.count = 0;
        Ok(0)
    }

    fn step(&mut self, _: Tick) -> Result<Step<u32>> {
        anyhow::ensure!(self.count < self.limit, "reset before continuing");
        if let Some(operations) = &self.operations {
            operations.fetch_add(1, Ordering::SeqCst);
        }
        self.count += 1;
        let ended = self.count == self.limit;
        Ok(Step {
            observation: self.count,
            reward: self.reward,
            terminated: ended && self.terminal,
            truncated: ended && !self.terminal,
        })
    }
}

fn simulation(num_envs: usize) -> Result<Simulation<CounterEnv>> {
    Simulation::new(
        SimulationConfig {
            num_envs,
            seed: 42,
            execution: PoolSelector::Ambient,
        },
        |lane| {
            Ok(CounterEnv {
                count: 0,
                limit: if lane == 0 { 3 } else { 2 },
                terminal: lane == 0,
                reward: (lane + 1) as f32,
                operations: None,
            })
        },
    )
}

struct CounterPolicy {
    samples: usize,
    sample_inputs: Vec<Vec<u32>>,
    value_inputs: RefCell<Vec<Vec<u32>>>,
    marker: Rc<()>,
}

impl CounterPolicy {
    fn new() -> Self {
        Self {
            samples: 0,
            sample_inputs: Vec::new(),
            value_inputs: RefCell::new(Vec::new()),
            marker: Rc::new(()),
        }
    }
}

impl BatchPolicy<u32> for CounterPolicy {
    type Action = Tick;
    type Record = LocalRecord;

    async fn sample(&mut self, observations: &[u32]) -> Result<PolicyDecision<Tick, LocalRecord>> {
        self.samples += 1;
        self.sample_inputs.push(observations.to_vec());
        Ok(PolicyDecision {
            actions: observations.iter().map(|_| Tick).collect(),
            values: observations.iter().map(|value| *value as f32 * 10.0).collect(),
            records: observations.iter().map(|_| LocalRecord(self.marker.clone())).collect(),
        })
    }

    async fn values(&self, observations: &[u32]) -> Result<Vec<f32>> {
        self.value_inputs.borrow_mut().push(observations.to_vec());
        Ok(observations.iter().map(|value| *value as f32 * 10.0).collect())
    }
}

#[clumsy_tensor::test]
async fn collection_preserves_episode_boundaries_and_avoids_redundant_value_calls() -> Result<()> {
    let mut collector = RolloutCollector::new(simulation(2)?);
    let mut policy = CounterPolicy::new();
    let batch = collector.collect(&mut policy, 4).await?;
    assert_eq!(batch.observations, [0, 0, 1, 1, 2, 0, 0, 1]);
    assert_eq!(batch.values, [0.0, 0.0, 10.0, 10.0, 20.0, 0.0, 0.0, 10.0]);
    assert_eq!(batch.next_values, [10.0, 10.0, 20.0, 20.0, 0.0, 10.0, 10.0, 20.0]);
    assert_eq!(batch.rewards, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    assert_eq!(
        batch.terminated,
        [false, false, false, false, true, false, false, false]
    );
    assert_eq!(batch.truncated, [false, false, false, true, false, false, false, true]);
    assert_eq!(policy.samples, 4);
    assert_eq!(*policy.value_inputs.borrow(), [vec![2], vec![1, 2]]);
    assert!(batch.records.iter().all(|record| Rc::ptr_eq(&record.0, &policy.marker)));
    let episodes = batch
        .episodes
        .iter()
        .map(|episode| (episode.env_id, episode.episode_id, episode.length, episode.return_))
        .collect::<Vec<_>>();
    assert_eq!(episodes, [(1, 0, 2, 4.0), (0, 0, 3, 3.0), (1, 1, 2, 4.0)]);

    let continuation = collector.collect(&mut policy, 1).await?;
    assert_eq!(continuation.observations, [1, 0]);
    assert!(continuation.episodes.is_empty());
    let endings = collector.collect(&mut policy, 1).await?;
    let episodes = endings
        .episodes
        .iter()
        .map(|episode| (episode.env_id, episode.episode_id, episode.length, episode.return_))
        .collect::<Vec<_>>();
    assert_eq!(episodes, [(0, 1, 3, 3.0), (1, 2, 2, 4.0)]);
    collector.shutdown()?;
    assert!(!collector.is_usable());
    Ok(())
}

#[clumsy_tensor::test]
async fn episodic_collection_resets_all_lanes_and_excludes_incomplete_tails() -> Result<()> {
    let mut collector = RolloutCollector::new(simulation(2)?);
    let mut policy = CounterPolicy::new();
    // Leave both lanes halfway through an episode before changing collection mode.
    let unfinished = collector.collect(&mut policy, 1).await?;
    assert!(unfinished.episodes.is_empty());
    let batch = collector.collect_episodes(&mut policy, 4).await?;
    assert_eq!(policy.sample_inputs[1], [0, 0]);
    assert_eq!(batch.collected_transitions(), 8);
    assert_eq!(batch.len(), 7); // Lane 0 has an unfinished one-transition tail.
    let episodes = batch
        .episodes()
        .iter()
        .map(|episode| (episode.env_id, episode.episode_id, episode.length, episode.return_))
        .collect::<Vec<_>>();
    assert_eq!(episodes, [(1, 1, 2, 4.0), (0, 1, 3, 3.0), (1, 2, 2, 4.0)]);
    let next = collector.collect_episodes(&mut policy, 4).await?;
    assert_eq!(policy.sample_inputs[5], [0, 0]);
    assert_eq!(next.len(), 7);
    assert_eq!(next.episodes().iter().map(|episode| episode.length).sum::<usize>(), 7);
    assert_eq!(next.episodes().iter().map(|episode| episode.return_).sum::<f32>(), 11.0);
    assert!(collector.is_usable());
    collector.shutdown()?;
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_episode_horizons_do_not_reset_a_continuing_collection() -> Result<()> {
    let mut collector = RolloutCollector::with_max_transitions(simulation(2)?, 3)?;
    let mut policy = CounterPolicy::new();
    collector.collect(&mut policy, 1).await?;
    for steps in [0, 2, usize::MAX] {
        assert!(collector.collect_episodes(&mut policy, steps).await.is_err());
    }
    assert_eq!(policy.samples, 1);
    assert!(collector.is_usable());
    let continued = collector.collect(&mut policy, 1).await?;
    assert_eq!(continued.observations, [1, 1]);
    assert_eq!(continued.episodes[0].length, 2);
    collector.shutdown()?;
    Ok(())
}

#[clumsy_tensor::test]
async fn horizon_without_a_complete_episode_is_a_descriptive_collection_failure() -> Result<()> {
    let mut collector = RolloutCollector::new(simulation(2)?);
    let mut policy = CounterPolicy::new();
    let error = collector.collect_episodes(&mut policy, 1).await.err().unwrap();
    assert!(error.to_string().contains("no complete episodes"));
    assert!(!collector.is_usable());
    assert_eq!(policy.samples, 1);
    assert!(collector.collect_episodes(&mut policy, 4).await.is_err());
    assert_eq!(policy.samples, 1);
    collector.shutdown()?;
    Ok(())
}

#[clumsy_tensor::test]
async fn bounded_collection_rejects_invalid_sizes_before_sampling() -> Result<()> {
    let mut collector = RolloutCollector::with_max_transitions(simulation(2)?, 3)?;
    let mut policy = CounterPolicy::new();
    assert!(collector.collect(&mut policy, 0).await.is_err());
    assert!(collector.collect(&mut policy, 2).await.is_err());
    assert!(collector.collect(&mut policy, usize::MAX).await.is_err());
    assert_eq!(policy.samples, 0);
    assert!(collector.is_usable());
    assert_eq!(collector.collect(&mut policy, 1).await?.len(), 2);
    collector.shutdown()?;
    Ok(())
}

struct InvalidPolicy;

impl BatchPolicy<u32> for InvalidPolicy {
    type Action = Tick;
    type Record = ();

    async fn sample(&mut self, _: &[u32]) -> Result<PolicyDecision<Tick, ()>> {
        Ok(PolicyDecision {
            actions: Vec::new(),
            values: Vec::new(),
            records: Vec::new(),
        })
    }

    async fn values(&self, observations: &[u32]) -> Result<Vec<f32>> {
        Ok(vec![0.0; observations.len()])
    }
}

#[clumsy_tensor::test]
async fn policy_errors_invalidate_collection_instead_of_silently_retrying() -> Result<()> {
    for episodic in [false, true] {
        let mut collector = RolloutCollector::new(simulation(1)?);
        let result = if episodic {
            collector.collect_episodes(&mut InvalidPolicy, 2).await.map(|_| ())
        } else {
            collector.collect(&mut InvalidPolicy, 2).await.map(|_| ())
        };
        assert!(result.is_err());
        assert!(!collector.is_usable());
        let mut policy = CounterPolicy::new();
        assert!(collector.collect(&mut policy, 2).await.is_err());
        assert_eq!(policy.samples, 0);
        collector.shutdown()?;
    }
    Ok(())
}

struct PausingPolicy {
    samples: usize,
    paused: Rc<Cell<bool>>,
}

impl BatchPolicy<u32> for PausingPolicy {
    type Action = Tick;
    type Record = ();

    async fn sample(&mut self, observations: &[u32]) -> Result<PolicyDecision<Tick, ()>> {
        self.samples += 1;
        if self.samples == 2 {
            self.paused.set(true);
            return pending().await;
        }
        Ok(PolicyDecision {
            actions: observations.iter().map(|_| Tick).collect(),
            values: vec![0.0; observations.len()],
            records: vec![(); observations.len()],
        })
    }

    async fn values(&self, observations: &[u32]) -> Result<Vec<f32>> {
        Ok(vec![0.0; observations.len()])
    }
}

async fn check_cancelled_collection(episodic: bool) -> Result<()> {
    let operations = Arc::new(AtomicUsize::new(0));
    let worker_operations = operations.clone();
    let simulation = Simulation::new(
        SimulationConfig {
            num_envs: 1,
            seed: 42,
            execution: PoolSelector::Inline,
        },
        move |_| {
            Ok(CounterEnv {
                count: 0,
                limit: 100,
                terminal: false,
                reward: 1.0,
                operations: Some(worker_operations.clone()),
            })
        },
    )?;
    let mut collector = RolloutCollector::new(simulation);
    let paused = Rc::new(Cell::new(false));
    let mut policy = PausingPolicy {
        samples: 0,
        paused: paused.clone(),
    };
    {
        let mut collection = Box::pin(async {
            if episodic {
                collector.collect_episodes(&mut policy, 3).await.map(|_| ())
            } else {
                collector.collect(&mut policy, 3).await.map(|_| ())
            }
        });
        poll_fn(|cx| {
            assert!(collection.as_mut().poll(cx).is_pending());
            if paused.get() { Poll::Ready(()) } else { Poll::Pending }
        })
        .await;
    }
    assert_eq!(operations.load(Ordering::SeqCst), 1);
    assert!(!collector.is_usable());
    assert!(collector.collect(&mut policy, 3).await.is_err());
    assert_eq!(operations.load(Ordering::SeqCst), 1);
    collector.shutdown()?;
    Ok(())
}

#[clumsy_tensor::test]
async fn cancelled_partial_collection_cannot_repeat_an_environment_step() -> Result<()> {
    check_cancelled_collection(false).await
}

#[clumsy_tensor::test]
async fn cancelled_episode_collection_cannot_repeat_an_environment_step() -> Result<()> {
    check_cancelled_collection(true).await
}
