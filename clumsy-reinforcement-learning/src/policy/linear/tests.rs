use super::*;
use clumsy_nn::discrete_actions;
use std::{
    path::PathBuf,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

discrete_actions! { enum Direction { Left, Right } }
discrete_actions! { enum ThreeChoices { Left, Stay, Right } }
discrete_actions! { enum OnlyChoice { Stay } }

#[clumsy_tensor::test]
async fn binary_linear_policy_has_four_zero_weights_and_typed_uniform_sampling() -> Result<()> {
    let mut policy = LinearPolicy::<Direction, 4>::new(42, Device::Cpu).await?;
    let parameters = policy.parameters();
    assert_eq!(parameters.iter().count(), 1);
    assert_eq!(
        parameters.iter().map(|p| p.variable().tensor().numel()).sum::<usize>(),
        4
    );
    assert_eq!(parameters.iter().next().unwrap().name(), "linear.weight");
    let weight = policy.model().store().get("linear.weight")?;
    assert_eq!(weight.shape(), [1, 4]);
    assert_eq!(weight.as_slice::<f32>()?, [0.0; 4]);

    let observations = [[0.25, -0.4, 0.6, -0.8]; 32];
    let decision = policy.sample(&observations).await?;
    let mut same_seed = LinearPolicy::<Direction, 4>::new(42, Device::Cpu).await?;
    assert_eq!(decision.actions, same_seed.sample(&observations).await?.actions);
    assert_eq!(decision.values, [0.0; 32]);
    for (action, record) in decision.actions.iter().zip(&decision.records) {
        assert_eq!(*action, record.raw_action);
        assert!((record.log_probability + std::f32::consts::LN_2).abs() < 1e-6);
    }
    let (log_probability, values, entropy) = policy.evaluate(&observations, &decision.records).await?;
    assert!(
        log_probability
            .as_slice::<f32>()?
            .iter()
            .all(|p| (*p + std::f32::consts::LN_2).abs() < 1e-6)
    );
    assert_eq!(values.as_slice::<f32>()?, [0.0; 32]);
    assert!(
        entropy
            .as_slice::<f32>()?
            .iter()
            .all(|h| (*h - std::f32::consts::LN_2).abs() < 1e-6)
    );
    assert!(LinearPolicy::<Direction, 0>::new(42, Device::Cpu).await.is_err());
    assert!(LinearPolicy::<OnlyChoice, 4>::new(42, Device::Cpu).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn reference_logit_probabilities_and_weight_gradients_match_logistic_formula() -> Result<()> {
    let policy = LinearPolicy::<Direction, 4>::new(7, Device::Cpu).await?;
    let weights = [0.2f32, -0.1, 0.3, 0.4];
    policy
        .model()
        .store()
        .get_mutable("linear.weight")?
        .set_slice(&weights)
        .await?;
    let observations = [[1.0f32, 2.0, -1.0, 0.5], [-0.25, 0.5, 0.75, -1.0]];
    let records = [Direction::Left, Direction::Right].map(|raw_action| PolicyRecord {
        raw_action,
        log_probability: 0.0,
    });
    let (log_probability, values, entropy) = policy.evaluate(&observations, &records).await?;
    assert_eq!(values.as_slice::<f32>()?, [0.0; 2]);
    let mut expected_gradient = [0.0f64; 4];
    for (row, (observation, record)) in observations.iter().zip(&records).enumerate() {
        let score: f64 = observation
            .iter()
            .zip(weights)
            .map(|(&x, w)| f64::from(x) * f64::from(w))
            .sum();
        let right = 1.0 / (1.0 + (-score).exp());
        let chosen = if record.raw_action == Direction::Right {
            right
        } else {
            1.0 - right
        };
        assert!((f64::from(log_probability.as_slice::<f32>()?[row]) - chosen.ln()).abs() < 2e-6);
        let expected_entropy = -right * right.ln() - (1.0 - right) * (1.0 - right).ln();
        assert!((f64::from(entropy.as_slice::<f32>()?[row]) - expected_entropy).abs() < 2e-6);
        let label = f64::from(record.raw_action.to_logit());
        for (expected, &x) in expected_gradient.iter_mut().zip(observation) {
            *expected += (label - right) * f64::from(x);
        }
    }
    let loss = log_probability.sum(.., false).await?;
    let weight = policy.model().store().get("linear.weight")?;
    let gradient = clumsy_tensor::autograd::grad(&loss, &[&weight]).await?;
    for (&actual, expected) in gradient[0].as_slice::<f32>()?.iter().zip(expected_gradient) {
        assert!((f64::from(actual) - expected).abs() < 2e-6, "{actual} vs {expected}");
    }
    // A third action adds one row, while retaining the fixed reference column.
    let policy = LinearPolicy::<ThreeChoices, 2>::new(7, Device::Cpu).await?;
    policy
        .model()
        .store()
        .get_mutable("linear.weight")?
        .set_slice(&[1.0f32, 0.0, -1.0, 0.0])
        .await?;
    assert_eq!(
        policy.act(&[1.0, 0.0], true, &mut SeededRng::new(0)).await?,
        ThreeChoices::Stay
    );
    assert_eq!(
        policy.act(&[-1.0, 0.0], true, &mut SeededRng::new(0)).await?,
        ThreeChoices::Right
    );
    Ok(())
}

struct TemporaryDirectory(PathBuf);
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[clumsy_tensor::test]
async fn shared_checkpoint_roundtrip_retains_only_four_weights() -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/reinforcement-learning-tests")
        .join(format!(
            "linear-policy-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&path)?;
    let directory = TemporaryDirectory(path);
    let path = directory.0.join("policy.safetensors");
    let mut policy = LinearPolicy::<Direction, 4>::new(8, Device::Cpu).await?;
    policy
        .model()
        .store()
        .get_mutable("linear.weight")?
        .set_slice(&[0.2f32, -0.1, 0.3, 0.4])
        .await?;
    policy.after_optimizer_step().await?;
    policy.save(&path).await?;
    let archive = clumsy_nn::SourceArchive::open(&path).await?;
    let inventory = archive.inspect_model()?;
    assert_eq!(inventory.state.len(), 1);
    assert_eq!(inventory.model.unwrap().root.kind, LinearNetwork::KEY);
    let restored = LinearPolicy::<Direction, 4>::load(&path, Device::Cpu).await?;
    assert_eq!(
        restored
            .parameters()
            .iter()
            .map(|p| p.variable().tensor().numel())
            .sum::<usize>(),
        4
    );
    assert_eq!(restored.optimizer_steps(), 1);
    assert_eq!(
        restored.model().store().get("linear.weight")?.as_slice::<f32>()?,
        [0.2f32, -0.1, 0.3, 0.4]
    );
    let observations = [[1.0, 2.0, -1.0, 0.5], [-0.25, 0.5, 0.75, -1.0]];
    assert_eq!(
        policy.distribution(&observations).await?,
        restored.distribution(&observations).await?
    );
    assert!(LinearPolicy::<Direction, 3>::load(&path, Device::Cpu).await.is_err());
    assert!(LinearPolicy::<ThreeChoices, 4>::load(&path, Device::Cpu).await.is_err());
    Ok(())
}
