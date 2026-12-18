//! A complete custom task: define actions, implement Env, then collect and train.
use anyhow::{
    Result,
    ensure,
};
use clumsy_gymnasium::{
    Env,
    Simulation,
    SimulationConfig,
    Step,
    random::{
        SeededRng,
        derive_seed,
    },
};
use clumsy_nn::{
    DType,
    Device,
    discrete_actions,
    no_grad,
};
use clumsy_reinforcement_learning::{
    DiscreteModel,
    ModelConfig,
    RolloutCollector,
    training::{
        PolicyEvaluation,
        PpoConfig,
        PpoLoss,
        PpoTargets,
        PpoTrainer,
    },
};
use clumsy_tensor::Clamp;
use std::path::Path;

// This declaration also supplies the checked conversion from policy indices.
discrete_actions! {
    enum Movement { Left, Stay, Right }
}

/// Walk along [-2, 2] toward a seeded goal at either endpoint.
#[derive(Default)]
struct ReachTarget {
    position: i32,
    goal: i32,
    steps: usize,
}

impl ReachTarget {
    fn observation(&self) -> [f32; 2] {
        [self.position as f32, self.goal as f32]
    }
}

impl Env for ReachTarget {
    type Observation = [f32; 2];
    type Action = Movement;

    fn reset(&mut self, seed: u64) -> Result<Self::Observation> {
        self.position = 0;
        self.goal = if SeededRng::new(seed).uniform() < 0.5 { -2 } else { 2 };
        self.steps = 0;
        Ok(self.observation())
    }

    fn step(&mut self, action: Movement) -> Result<Step<Self::Observation>> {
        ensure!(self.position != self.goal && self.steps < 8, "reset before stepping");
        let movement = match action {
            Movement::Left => -1,
            Movement::Stay => 0,
            Movement::Right => 1,
        };
        let previous_distance = (self.goal - self.position).abs();
        self.position = (self.position + movement).clamp(-2, 2);
        self.steps += 1;
        let terminated = self.position == self.goal;
        // Progress earns reward, every step costs time, and arrival earns a bonus.
        let reward =
            (previous_distance - (self.goal - self.position).abs()) as f32 - 0.1 + if terminated { 1.0 } else { 0.0 };
        Ok(Step {
            observation: self.observation(),
            reward,
            terminated,
            truncated: !terminated && self.steps == 8,
        })
    }
}

// Edit this objective to change what backward optimizes in this lesson.
async fn ppo_loss(evaluation: &PolicyEvaluation, targets: &PpoTargets) -> Result<PpoLoss> {
    let clip_ratio = 0.2f32;
    let value_weight = 0.5f32;
    let entropy_weight = 0.01f32;

    // Compare the current action probability with the collection policy.
    // The smaller surrogate removes gains from some large probability changes.
    let ratio = evaluation
        .log_probability
        .sub(&targets.old_log_probability)
        .await?
        .exp()
        .await?;
    let clipped = ratio
        .apply(Clamp::new(1.0f32 - clip_ratio, 1.0f32 + clip_ratio)?)
        .await?;
    let policy = ratio
        .mul(&targets.advantages)
        .await?
        .minimum(&clipped.mul(&targets.advantages).await?)
        .await?
        .mean(.., false)
        .await?
        .neg()
        .await?;

    // Fit discounted returns with the value head. Subtracting entropy favors
    // exploration when its coefficient is positive.
    let value = evaluation
        .values
        .sub(&targets.returns)
        .await?
        .sqr()
        .await?
        .mean(.., false)
        .await?
        .mul_scalar(0.5f32)
        .await?;
    let entropy = evaluation.entropy.mean(.., false).await?;
    let total = policy
        .add(&value.mul_scalar(value_weight).await?)
        .await?
        .sub(&entropy.mul_scalar(entropy_weight).await?)
        .await?;

    // This diagnostic is reported, not differentiated.
    let clip_fraction = no_grad(async {
        ratio
            .ne(&clipped)
            .await?
            .to_dtype(DType::F32)
            .await?
            .mean(.., false)
            .await
    })
    .await?;
    Ok(PpoLoss {
        total,
        policy,
        value,
        entropy,
        clip_fraction,
    })
}

async fn evaluate(policy: &DiscreteModel<Movement, 2>) -> Result<(f64, usize)> {
    let mut env = ReachTarget::default();
    let mut rng = SeededRng::new(123);
    let (mut reward, mut successes) = (0.0f64, 0);
    for episode in 0..32 {
        let mut observation = env.reset(derive_seed(123, 0, episode))?;
        loop {
            let action = policy.act(&observation, true, &mut rng).await?;
            let transition = env.step(action)?;
            reward += f64::from(transition.reward);
            if transition.ended() {
                successes += usize::from(transition.terminated);
                break;
            }
            observation = transition.observation;
        }
    }
    Ok((reward / 32.0, successes))
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut policy = DiscreteModel::<Movement, 2>::new(
        ModelConfig {
            hidden: 16,
            observation_scale: [0.5, 0.5],
        },
        42,
        device.clone(),
    )
    .await?;
    let before = evaluate(&policy).await?;
    println!("device={device:?}; ReachTarget actions: Left, Stay, Right");
    println!("before: mean return={:.3}, successes={}/32", before.0, before.1);

    let simulation = Simulation::new(
        SimulationConfig {
            num_envs: 16,
            seed: 42,
            ..Default::default()
        },
        |_| Ok(ReachTarget::default()),
    )?;
    let mut collector = RolloutCollector::new(simulation);
    let mut trainer = PpoTrainer::new(
        &policy,
        ppo_loss,
        PpoConfig {
            learning_rate: 3e-3,
            gamma: 0.95,
            epochs: 4,
            minibatch_size: 128,
            ..Default::default()
        },
        43,
    )
    .await?;
    for update in 1..=20 {
        let rollout = collector.collect(&mut policy, 32).await?;
        let stats = trainer.update(&mut policy, &rollout).await?;
        println!(
            "update={update:02}, transitions={}, loss={:.4}",
            update * 16 * 32,
            stats.loss
        );
    }
    collector.shutdown()?;
    let after = evaluate(&policy).await?;
    println!("after: mean return={:.3}, successes={}/32", after.0, after.1);
    ensure!(after.0 > before.0 || after.1 == 32, "no evaluation improvement");
    std::fs::create_dir_all("target/gymnasium")?;
    let checkpoint = Path::new("target/gymnasium/reach-target-typed.safetensors");
    policy.save(checkpoint).await?;
    device.synchronize().await?;
    println!(
        "REACH_TARGET_LEARNING_PASS optimizer_steps={} checkpoint={}",
        policy.optimizer_steps(),
        checkpoint.display()
    );
    Ok(())
}
