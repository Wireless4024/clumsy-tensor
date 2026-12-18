//! Learn standard CartPole with four weights and one visible policy-gradient loss.
use anyhow::Result;
use clumsy_gymnasium::{
    CartPole,
    CartPoleAction,
    Env,
    Simulation,
    SimulationConfig,
    random::{
        SeededRng,
        derive_seed,
    },
};
use clumsy_nn::{
    Device,
    Tensor,
};
use clumsy_reinforcement_learning::{
    LinearPolicy,
    RolloutCollector,
    training::{
        PolicyEvaluation,
        ReinforceConfig,
        ReinforceTargets,
        ReinforceTrainer,
    },
};
use std::path::Path;

const UPDATES: usize = 100;
const ENVIRONMENTS: usize = 32;
// Every fresh lane can finish at least one episode before collection ends.
const ROLLOUT_STEPS: usize = 500;
const EVALUATION_EPISODES: usize = 20;

// L = -mean(log pi(action | observation) * normalized reward-to-go).
// Positive targets increase the probability of the sampled action; negative
// targets decrease it. These targets contain rewards, not a learned critic.
async fn policy_loss(evaluation: &PolicyEvaluation, targets: &ReinforceTargets) -> Result<Tensor> {
    let policy_loss = evaluation
        .log_probability
        .mul(&targets.normalized_returns)
        .await?
        .mean(.., false)
        .await?
        .neg()
        .await?;
    Ok(policy_loss)
}

// Greedy evaluation uses independent, fixed reset seeds. Its return measures
// survival; it is a separate diagnostic from stochastic collection and loss.
async fn evaluate(policy: &LinearPolicy<CartPoleAction, 4>) -> Result<f64> {
    let mut env = CartPole::new(Default::default())?;
    let mut rng = SeededRng::new(20261119);
    let mut reward = 0.0f64;
    for episode in 0..EVALUATION_EPISODES {
        let mut observation = env.reset(derive_seed(20261119, 0, episode as u64))?;
        loop {
            let action = policy.act(&observation, true, &mut rng).await?;
            let transition = env.step(action)?;
            reward += f64::from(transition.reward);
            if transition.ended() {
                break;
            }
            observation = transition.observation;
        }
    }
    Ok(reward / EVALUATION_EPISODES as f64)
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    // A bias-free linear score gives two logits [0, w · observation]. All four
    // weights start at zero: the initial sampling policy chooses either action
    // equally. The seed controls sampling, not a hand-picked controller.
    let mut policy = LinearPolicy::<CartPoleAction, 4>::new(42, device.clone()).await?;
    let parameters: usize = policy.parameters().iter().map(|p| p.variable().tensor().numel()).sum();
    println!("device={device:?}; trainable parameters={parameters}");
    println!("before: mean evaluation return={:.2}", evaluate(&policy).await?);

    let simulation = Simulation::new(
        SimulationConfig {
            num_envs: ENVIRONMENTS,
            seed: 42,
            ..Default::default()
        },
        |_| CartPole::new(Default::default()),
    )?;
    let mut collector = RolloutCollector::new(simulation);
    let mut trainer = ReinforceTrainer::new(
        &policy,
        policy_loss,
        ReinforceConfig {
            learning_rate: 0.1,
            gamma: 1.0,
            max_transitions: ENVIRONMENTS * ROLLOUT_STEPS,
            ..Default::default()
        },
    )
    .await?;

    for update in 1..=UPDATES {
        // Reset, collect with fixed parameters, then consume completed episodes
        // in one full-batch update. A new update requires freshly sampled data.
        let episodes = collector.collect_episodes(&mut policy, ROLLOUT_STEPS).await?;
        let mean_return = episodes
            .episodes()
            .iter()
            .map(|episode| f64::from(episode.return_))
            .sum::<f64>()
            / episodes.episodes().len() as f64;
        let stats = trainer.update(&mut policy, episodes).await?;
        println!(
            "update={update:03}, episodes={}, selected={}/{}, sampled return={mean_return:.2}, loss={:.4}",
            stats.episodes, stats.transitions, stats.collected_transitions, stats.loss,
        );
    }
    collector.shutdown()?;
    println!("after: mean evaluation return={:.2}", evaluate(&policy).await?);
    std::fs::create_dir_all("target/gymnasium")?;
    let checkpoint = Path::new("target/gymnasium/cart-pole-reinforce.safetensors");
    policy.save(checkpoint).await?;
    device.synchronize().await?;
    println!("saved {}", checkpoint.display());
    Ok(())
}
