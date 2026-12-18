//! Train CartPole with an explicit clipped PPO objective and value baseline.
use anyhow::Result;
use clumsy_gymnasium::{
    CartPole,
    CartPoleAction,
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

const UPDATES: usize = 100;
const ENVIRONMENTS: usize = 128;
const ROLLOUT_STEPS: usize = 128;
const EVALUATION_EPISODES: usize = 20;
const CENTERING_WEIGHT: f32 = 1.0;

// Survival alone does not distinguish two equally long episodes at different
// cart positions. This lesson asks for balancing near the center as well:
// reward = survival_reward - weight * min((position / track_limit)^2, 1).
// Bounding the cost keeps a terminating overshoot from dominating the return.
// This changes the task reward used by returns/advantages. The simulator is not
// differentiable, so a position penalty added directly to ppo_loss would not
// supply the action credit assignment supplied by these sampled returns.
fn centered_reward(env: &CartPole, transition: &Step<[f32; 4]>) -> Result<f32> {
    let normalized = env.state()[0] / CartPole::POSITION_LIMIT;
    let cost = f64::from(CENTERING_WEIGHT) * normalized.powi(2).min(1.0);
    Ok(transition.reward - cost as f32)
}

// Edit this objective to change what backward optimizes in this lesson.
async fn ppo_loss(evaluation: &PolicyEvaluation, targets: &PpoTargets) -> Result<PpoLoss> {
    let clip_ratio = 0.2f32;
    let value_weight = 0.5f32;
    let entropy_weight = 0.0f32;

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

// Evaluation uses the same reward and fixed reset seeds, without consuming the
// sampler used to collect training data. Episode length and position remain
// useful diagnostics when the reward includes a centering cost.
async fn evaluate(policy: &DiscreteModel<CartPoleAction, 4>) -> Result<(f64, f64, f64)> {
    let mut env = CartPole::new(Default::default())?.with_reward(centered_reward);
    let mut rng = SeededRng::new(20261119);
    // Preserve small centering costs when summing many episodes.
    let (mut reward, mut steps, mut position) = (0.0f64, 0usize, 0.0f64);
    for episode in 0..EVALUATION_EPISODES {
        let mut observation = env.reset(derive_seed(20261119, 0, episode as u64))?;
        loop {
            let action = policy.act(&observation, true, &mut rng).await?;
            let transition = env.step(action)?;
            reward += f64::from(transition.reward);
            position += env.inner().state()[0].abs();
            steps += 1;
            if transition.ended() {
                break;
            }
            observation = transition.observation;
        }
    }
    Ok((
        reward / EVALUATION_EPISODES as f64,
        steps as f64 / EVALUATION_EPISODES as f64,
        position / steps as f64,
    ))
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    let mut policy = DiscreteModel::<CartPoleAction, 4>::new(
        ModelConfig {
            hidden: 64,
            observation_scale: [1.0, 0.25, 4.0, 0.25],
        },
        42,
        device.clone(),
    )
    .await?;
    let before = evaluate(&policy).await?;
    let parameters: usize = policy.parameters().iter().map(|p| p.variable().tensor().numel()).sum();
    println!("device={device:?}; trainable parameters={parameters}; CartPole actions: Left, Right");
    println!(
        "before: return={:.2}, length={:.2}, mean |position|={:.3}",
        before.0, before.1, before.2
    );

    // Each simulation owns its state. Only typed observations and actions cross
    // the channel; the policy and optimizer stay on this tensor execution owner.
    let simulation = Simulation::new(
        SimulationConfig {
            num_envs: ENVIRONMENTS,
            seed: 42,
            ..Default::default()
        },
        |_| Ok(CartPole::new(Default::default())?.with_reward(centered_reward)),
    )?;
    let mut collector = RolloutCollector::new(simulation);
    let mut trainer = PpoTrainer::new(
        &policy,
        ppo_loss,
        PpoConfig {
            learning_rate: 2e-4,
            ..Default::default()
        },
        43,
    )
    .await?;

    for update in 1..=UPDATES {
        let rollout = collector.collect(&mut policy, ROLLOUT_STEPS).await?;
        let stats = trainer.update(&mut policy, &rollout).await?;
        println!(
            "update={update:03}, transitions={}, loss={:.4}, clip_fraction={:.3}",
            update * ENVIRONMENTS * ROLLOUT_STEPS,
            stats.loss,
            stats.clip_fraction
        );
    }
    collector.shutdown()?;
    let after = evaluate(&policy).await?;
    println!(
        "after: return={:.2}, length={:.2}, mean |position|={:.3}",
        after.0, after.1, after.2
    );
    std::fs::create_dir_all("target/gymnasium")?;
    let checkpoint = Path::new("target/gymnasium/cart-pole-typed.safetensors");
    policy.save(checkpoint).await?;
    device.synchronize().await?;
    println!("saved {}", checkpoint.display());
    Ok(())
}

#[cfg(test)]
#[path = "train_cartpole_ppo/tests.rs"]
mod tests;
