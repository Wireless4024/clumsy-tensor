use super::*;
use anyhow::Context;
use clumsy_nn::{
    BatchBuffer,
    DType,
    Device,
    Parameters,
    Tensor,
    TensorMut,
    VarStore,
};
use clumsy_tensor::operation::creation;
use std::{
    cell::Cell,
    rc::Rc,
};

// Neither observations nor records implement Clone. The record also retains
// local state, proving that policy preparation does not require Send or Sync.
struct Signal {
    feature: f32,
}

struct Choice {
    sample: f32,
    old_log_probability: f32,
    _owner: Rc<()>,
}

struct Workspace {
    features: BatchBuffer<f32>,
    samples: BatchBuffer<f32>,
}

struct Prepared {
    features: Tensor,
    samples: Tensor,
}

#[derive(Clone, Copy)]
enum OutputFault {
    None,
    MatrixValues,
    EmptyValues,
    WrongDtype,
}

struct ToyPolicy {
    store: VarStore,
    device: Device,
    updates: usize,
    packing_calls: Cell<usize>,
    fault: OutputFault,
    value_parameter: &'static str,
}

impl ToyPolicy {
    fn new(fault: OutputFault) -> Result<Self> {
        let store = VarStore::for_training()?;
        store.insert_parameter("slope", TensorMut::from_slice(&[0f32], &[])?)?;
        Ok(Self {
            store,
            device: Device::Cpu,
            updates: 0,
            packing_calls: Cell::new(0),
            fault,
            value_parameter: "slope",
        })
    }
}

impl TrainablePolicy for ToyPolicy {
    type Observation = Signal;
    type Record = Choice;
    type Workspace = Workspace;
    type Batch = Prepared;

    fn parameters(&self) -> Parameters {
        self.store.parameters()
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn log_probability(record: &Choice) -> f32 {
        record.old_log_probability
    }

    async fn new_workspace(&self, capacity: usize) -> Result<Workspace> {
        Ok(Workspace {
            features: BatchBuffer::new(capacity, 1, &self.device).await?,
            samples: BatchBuffer::new(capacity, 1, &self.device).await?,
        })
    }

    async fn pack_batch(
        &self,
        workspace: &mut Workspace,
        observations: &[Signal],
        records: &[Choice],
        indices: &[usize],
    ) -> Result<Prepared> {
        self.packing_calls.set(self.packing_calls.get() + 1);
        let features = workspace.features.rows_mut(indices.len())?;
        let samples = workspace.samples.rows_mut(indices.len())?;
        for (row, &index) in indices.iter().enumerate() {
            features[row] = observations.get(index).context("missing signal")?.feature;
            samples[row] = records.get(index).context("missing choice")?.sample;
        }
        Ok(Prepared {
            features: workspace
                .features
                .upload(indices.len())
                .await?
                .reshape(&[indices.len()])?,
            samples: workspace
                .samples
                .upload(indices.len())
                .await?
                .reshape(&[indices.len()])?,
        })
    }

    async fn evaluate_batch(&self, batch: &Prepared) -> Result<PolicyEvaluation> {
        let rows = batch.features.numel();
        let mean = batch.features.mul(&self.store.get("slope")?).await?;
        let mut log_probability = batch
            .samples
            .sub(&mean)
            .await?
            .sqr()
            .await?
            .mul_scalar(-0.5f32)
            .await?
            .sub_scalar(0.5f32 * (2.0 * std::f32::consts::PI).ln())
            .await?;
        let values = batch.features.mul(&self.store.get(self.value_parameter)?).await?;
        let values = match self.fault {
            OutputFault::MatrixValues => values.reshape(&[rows, 1])?,
            OutputFault::EmptyValues => Tensor::from_slice(&[] as &[f32], &[0])?,
            _ => values,
        };
        if matches!(self.fault, OutputFault::WrongDtype) {
            log_probability = log_probability.to_dtype(DType::F64).await?;
        }
        Ok(PolicyEvaluation {
            log_probability,
            values,
            entropy: creation::full(
                0.5f32 * (2.0 * std::f32::consts::PI * std::f32::consts::E).ln(),
                &[rows],
                &self.device,
            )
            .await?,
        })
    }

    async fn after_optimizer_step(&mut self) -> Result<()> {
        self.updates += 1;
        Ok(())
    }
}

fn rollout() -> RolloutBatch<Signal, Choice> {
    RolloutBatch {
        num_envs: 4,
        steps: 1,
        observations: (0..4).map(|_| Signal { feature: 1.0 }).collect(),
        records: [-1.0f32, 0.0, 1.0, 2.0]
            .into_iter()
            .map(|sample| Choice {
                sample,
                old_log_probability: -0.5 * sample * sample - 0.5 * (2.0 * std::f32::consts::PI).ln(),
                _owner: Rc::new(()),
            })
            .collect(),
        values: vec![0.0; 4],
        rewards: vec![-1.0, -0.5, 1.0, 2.0],
        terminated: vec![true; 4],
        truncated: vec![false; 4],
        next_values: vec![0.0; 4],
        episodes: Vec::new(),
    }
}

// This fixture supplies an explicit loss. Trainer tests exercise scheduling and
// optimizer ownership; PPO's numerical formula is checked in the learning example.
async fn squared_value_loss(evaluation: &PolicyEvaluation, targets: &PpoTargets) -> Result<PpoLoss> {
    let total = evaluation
        .values
        .sub(&targets.returns)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?;
    PpoLoss::from_total(total).await
}

#[clumsy_tensor::test]
async fn arbitrary_observation_and_record_types_train_with_reused_workspace() -> Result<()> {
    let mut policy = ToyPolicy::new(OutputFault::None)?;
    let config = PpoConfig {
        learning_rate: 0.01,
        epochs: 2,
        minibatch_size: 3,
        ..PpoConfig::default()
    };
    let mut trainer = PpoTrainer::new(&policy, squared_value_loss, config, 12).await?;
    let before = policy.store.get("slope")?.get::<f32>(&[])?;
    let rollout = rollout();
    let stats = trainer.update(&mut policy, &rollout).await?;
    assert_eq!(stats.minibatches, 4); // Full batch plus one-row tail, in both epochs.
    assert_eq!(policy.updates, 4);
    assert_eq!(policy.packing_calls.get(), 4);
    assert_eq!(trainer.optimizer().step_count()?, 4);
    assert!(stats.loss.is_finite() && stats.gradient_norm > 0.0);
    assert_ne!(policy.store.get("slope")?.get::<f32>(&[])?, before);
    assert!(trainer.gradient_pool_stats().hits > 0);
    let mut other = ToyPolicy::new(OutputFault::None)?;
    assert!(trainer.update(&mut other, &rollout).await.is_err());
    assert_eq!(other.updates, 0);
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_policy_outputs_fail_before_optimizer_writes() -> Result<()> {
    for fault in [
        OutputFault::MatrixValues,
        OutputFault::EmptyValues,
        OutputFault::WrongDtype,
    ] {
        let mut policy = ToyPolicy::new(fault)?;
        let config = PpoConfig {
            epochs: 1,
            minibatch_size: 4,
            ..PpoConfig::default()
        };
        let mut trainer = PpoTrainer::new(&policy, squared_value_loss, config, 12).await?;
        assert!(trainer.update(&mut policy, &rollout()).await.is_err());
        assert_eq!(policy.store.get("slope")?.get::<f32>(&[])?, 0.0);
        assert_eq!(trainer.optimizer().step_count()?, 0);
        assert_eq!(policy.updates, 0);
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_old_log_probability_fails_before_policy_packing() -> Result<()> {
    let mut policy = ToyPolicy::new(OutputFault::None)?;
    let config = PpoConfig {
        epochs: 1,
        minibatch_size: 4,
        ..PpoConfig::default()
    };
    let mut trainer = PpoTrainer::new(&policy, squared_value_loss, config, 12).await?;
    let mut rollout = rollout();
    rollout.records[0].old_log_probability = f32::NAN;
    assert!(trainer.update(&mut policy, &rollout).await.is_err());
    assert_eq!(policy.packing_calls.get(), 0);
    assert_eq!(trainer.optimizer().step_count()?, 0);
    assert_eq!(policy.updates, 0);
    Ok(())
}

#[clumsy_tensor::test]
async fn explicit_async_objectives_control_the_gradient_and_update() -> Result<()> {
    let mut learned = [0.0; 2];
    for (index, target) in [-1.0f32, 1.0].into_iter().enumerate() {
        let calls = Rc::new(Cell::new(0));
        let observed_calls = calls.clone();
        let objective = async move |evaluation: &PolicyEvaluation, _targets: &PpoTargets| {
            calls.set(calls.get() + 1);
            let total = evaluation
                .values
                .sub_scalar(target)
                .await?
                .sqr()
                .await?
                .mean(.., false)
                .await?;
            PpoLoss::from_total(total).await
        };
        let mut policy = ToyPolicy::new(OutputFault::None)?;
        let mut trainer = PpoTrainer::new(
            &policy,
            objective,
            PpoConfig {
                learning_rate: 0.01,
                max_grad_norm: 10.0,
                epochs: 1,
                minibatch_size: 4,
                ..PpoConfig::default()
            },
            12,
        )
        .await?;
        let stats = trainer.update(&mut policy, &rollout()).await?;
        assert_eq!(observed_calls.get(), 1);
        assert_eq!(policy.updates, 1);
        assert!((stats.loss - 1.0).abs() < 1e-6);
        assert!((stats.gradient_norm - 2.0).abs() < 1e-6);
        learned[index] = policy.store.get("slope")?.get::<f32>(&[])?;
        assert_eq!(learned[index].signum(), target.signum());
    }
    // Same policy, rollout, optimizer and seed; the selected loss alone changes
    // which direction the parameter moves.
    assert!((learned[0] + learned[1]).abs() < 1e-6);
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_custom_losses_fail_before_optimizer_writes() -> Result<()> {
    #[derive(Clone, Copy)]
    enum Fault {
        VectorTotal,
        WrongDtype,
        NanTotal,
        NanMetric,
    }
    for fault in [Fault::VectorTotal, Fault::WrongDtype, Fault::NanTotal, Fault::NanMetric] {
        let objective = async move |evaluation: &PolicyEvaluation, _targets: &PpoTargets| {
            let total = evaluation.values.mean(.., false).await?;
            let mut loss = PpoLoss::from_total(total).await?;
            match fault {
                Fault::VectorTotal => loss.total = loss.total.reshape(&[1])?,
                Fault::WrongDtype => loss.total = loss.total.to_dtype(DType::F64).await?,
                Fault::NanTotal => loss.total = loss.total.mul_scalar(f32::NAN).await?,
                Fault::NanMetric => loss.entropy = loss.entropy.mul_scalar(f32::NAN).await?,
            }
            Ok(loss)
        };
        let mut policy = ToyPolicy::new(OutputFault::None)?;
        let mut trainer = PpoTrainer::new(
            &policy,
            objective,
            PpoConfig {
                epochs: 1,
                minibatch_size: 4,
                ..PpoConfig::default()
            },
            12,
        )
        .await?;
        assert!(trainer.update(&mut policy, &rollout()).await.is_err());
        assert_eq!(policy.store.get("slope")?.get::<f32>(&[])?, 0.0);
        assert_eq!(trainer.optimizer().step_count()?, 0);
        assert_eq!(policy.updates, 0);
    }
    Ok(())
}

#[path = "tests/reinforce.rs"]
mod reinforce;
