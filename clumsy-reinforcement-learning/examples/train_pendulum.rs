//! A basic continuous-action PPO loop. Judge control by return, not episode length.
use anyhow::Result;
use clumsy_gymnasium::{
    Env,
    Pendulum,
    Simulation,
    SimulationConfig,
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
    ContinuousModel,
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

const UPDATES: usize = 20;
const ENVIRONMENTS: usize = 32;
const ROLLOUT_STEPS: usize = 128;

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

async fn evaluate(policy: &ContinuousModel<3, 1>) -> Result<f64> {
    let mut env = Pendulum::new(Default::default())?;
    let mut rng = SeededRng::new(20261119);
    let mut reward = 0.0f64;
    for episode in 0..20 {
        let mut observation = env.reset(derive_seed(20261119, 0, episode))?;
        loop {
            let [torque] = policy.act(&observation, true, &mut rng).await?;
            let transition = env.step([torque])?;
            reward += f64::from(transition.reward);
            if transition.ended() {
                break;
            }
            observation = transition.observation;
        }
    }
    Ok(reward / 20.0)
}

#[clumsy_tensor::main]
async fn main() -> Result<()> {
    let device = Device::from_env()?;
    // Three observations and one action. A multi-actuator task changes the
    // action dimension and supplies one [minimum, maximum] pair per component.
    let mut policy = ContinuousModel::<3, 1>::new(
        ModelConfig {
            hidden: 32,
            observation_scale: [1.0, 1.0, 0.125],
        },
        [[-Pendulum::MAX_TORQUE, Pendulum::MAX_TORQUE]],
        42,
        device.clone(),
    )
    .await?;
    println!("device={device:?}; Pendulum action: [torque]");
    println!("before: mean return={:.2}", evaluate(&policy).await?);

    let simulation = Simulation::new(
        SimulationConfig {
            num_envs: ENVIRONMENTS,
            seed: 42,
            ..Default::default()
        },
        |_| Pendulum::new(Default::default()),
    )?;
    let mut collector = RolloutCollector::new(simulation);
    let mut trainer = PpoTrainer::new(
        &policy,
        ppo_loss,
        PpoConfig {
            reward_scale: 0.1,
            ..Default::default()
        },
        43,
    )
    .await?;
    for update in 1..=UPDATES {
        let rollout = collector.collect(&mut policy, ROLLOUT_STEPS).await?;
        let stats = trainer.update(&mut policy, &rollout).await?;
        println!(
            "update={update:02}, transitions={}, loss={:.4}, entropy={:.3}",
            update * ENVIRONMENTS * ROLLOUT_STEPS,
            stats.loss,
            stats.entropy
        );
    }
    collector.shutdown()?;
    println!("after: mean return={:.2}", evaluate(&policy).await?);
    std::fs::create_dir_all("target/gymnasium")?;
    let checkpoint = Path::new("target/gymnasium/pendulum-typed.safetensors");
    policy.save(checkpoint).await?;
    device.synchronize().await?;
    println!("saved {}", checkpoint.display());
    Ok(())
}
