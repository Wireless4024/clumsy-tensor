use super::heads::{
    action_scale,
    gaussian_log_probability,
    log_action_jacobian,
};
use super::*;
use clumsy_nn::discrete_actions;
use std::{
    path::PathBuf,
    sync::atomic::{
        AtomicU64,
        Ordering,
    },
};

discrete_actions! { enum Choice { Left, Stay, Right } }

fn config() -> ModelConfig<2> {
    ModelConfig {
        hidden: 4,
        observation_scale: [1.0, 0.5],
    }
}
const OBSERVATIONS: [[f32; 2]; 3] = [[0.25, -0.75], [0.5, 0.2], [-0.1, 0.7]];

async fn check_densities<H: PolicyHead>(model: &mut ActorCritic<H, 2>) -> Result<()> {
    let decision = model.sample(&OBSERVATIONS).await?;
    let (log_probability, value, entropy) = model.evaluate(&OBSERVATIONS, &decision.records).await?;
    for (&actual, expected) in log_probability.as_slice::<f32>()?.iter().zip(&decision.records) {
        assert!(
            (actual - expected.log_probability).abs() < 2e-5,
            "{actual} vs {}",
            expected.log_probability
        );
    }
    assert_eq!(value.as_slice::<f32>()?.to_vec(), decision.values);
    assert_eq!(entropy.shape(), [OBSERVATIONS.len()]);
    assert!(
        entropy
            .contiguous()
            .await?
            .as_slice::<f32>()?
            .iter()
            .all(|x| x.is_finite())
    );
    Ok(())
}

#[clumsy_tensor::test]
async fn discrete_sampling_and_reevaluation_agree() -> Result<()> {
    let mut model = DiscreteModel::<Choice, 2>::new(config(), 7, Device::Cpu).await?;
    check_densities(&mut model).await?;
    model.model().store().get_mutable("actor.weight")?.fill(0f32).await?;
    model
        .model()
        .store()
        .get_mutable("actor.bias")?
        .set_slice(&[0.0f32, 0.0, 1.0])
        .await?;
    assert_eq!(
        model.act(&OBSERVATIONS[0], true, &mut SeededRng::new(0)).await?,
        Choice::Right
    );
    Ok(())
}

#[clumsy_tensor::test]
async fn vector_gaussian_sums_density_and_respects_each_control_bound() -> Result<()> {
    let bounds = [[-0.5, 4.5], [-3.0, -1.0]];
    let mut model = ContinuousModel::<2, 2>::new(config(), bounds, 7, Device::Cpu).await?;
    check_densities(&mut model).await?;
    model.model().store().get_mutable("actor.weight")?.fill(0f32).await?;
    model
        .model()
        .store()
        .get_mutable("actor.bias")?
        .set_slice(&[0.7f32, -0.3])
        .await?;
    let observations = [OBSERVATIONS[0]; 64];
    let decision = model.sample(&observations).await?;
    for (action, record) in decision.actions.iter().zip(&decision.records) {
        for (&value, &[min, max]) in action.iter().zip(&bounds) {
            assert!((min..=max).contains(&value));
        }
        let expected = gaussian_log_probability(record.raw_action[0], 0.7, -0.5, 2.5)
            + gaussian_log_probability(record.raw_action[1], -0.3, -0.5, 1.0);
        assert!((record.log_probability - expected).abs() < 2e-5);
    }
    let action = model.act(&OBSERVATIONS[0], true, &mut SeededRng::new(0)).await?;
    assert!((action[0] - (2.0 + 2.5 * 0.7f32.tanh())).abs() < 5e-7);
    assert!((action[1] - (-2.0 - 0.3f32.tanh())).abs() < 5e-7);
    Ok(())
}

async fn check_gradients<H: PolicyHead>(head: H, records: &[PolicyRecord<H::Latent>]) -> Result<()> {
    let model = ActorCritic::<H, 2>::build(config(), head.clone(), 3, Device::Cpu).await?;
    let loss = model.evaluate(&OBSERVATIONS, records).await?.0.sum(.., false).await?;
    let names = if H::CONTINUOUS {
        vec!["actor.bias", "actor.log_std"]
    } else {
        vec!["actor.bias"]
    };
    let parameters = names
        .iter()
        .map(|name| model.model().store().get(name))
        .collect::<Result<Vec<_>>>()?;
    let refs = parameters.iter().collect::<Vec<_>>();
    let gradients = clumsy_tensor::autograd::grad(&loss, &refs).await?;
    for (name, gradient) in names.iter().zip(gradients) {
        for (element, &analytic) in gradient.as_slice::<f32>()?.iter().enumerate() {
            let epsilon = 0.002;
            let mut losses = [0.0; 2];
            for (side, delta) in [epsilon, -epsilon].into_iter().enumerate() {
                let perturbed = ActorCritic::<H, 2>::build(config(), head.clone(), 3, Device::Cpu).await?;
                let mut parameter = perturbed.model().store().get_mutable(name)?;
                let mut values = parameter.as_slice::<f32>()?.to_vec();
                values[element] += delta;
                parameter.set_slice(&values).await?;
                losses[side] = perturbed
                    .evaluate(&OBSERVATIONS, records)
                    .await?
                    .0
                    .sum(.., false)
                    .await?
                    .as_slice::<f32>()?[0];
            }
            let numeric = (losses[0] - losses[1]) / (2.0 * epsilon);
            assert!(
                (analytic - numeric).abs() < 0.002,
                "{name}[{element}]: {analytic} vs {numeric}"
            );
        }
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn typed_head_gradients_match_central_differences() -> Result<()> {
    let discrete = OBSERVATIONS.map(|_| PolicyRecord {
        raw_action: Choice::Right,
        log_probability: 0.0,
    });
    check_gradients(Categorical::<Choice>::default(), &discrete).await?;
    let continuous = OBSERVATIONS.map(|_| PolicyRecord {
        raw_action: [0.4, -0.6],
        log_probability: 0.0,
    });
    check_gradients(Gaussian::new([[-2.0, 2.0], [1.0, 5.0]])?, &continuous).await
}

#[clumsy_tensor::test]
async fn selected_rows_preserve_types_order_and_backing() -> Result<()> {
    let discrete = DiscreteModel::<Choice, 2>::new(config(), 1, Device::Cpu).await?;
    let records = [Choice::Left, Choice::Stay, Choice::Right].map(|raw_action| PolicyRecord {
        raw_action,
        log_probability: 0.0,
    });
    let mut workspace = discrete.new_workspace(4).await?;
    let batch = discrete
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[2, 0, 2])
        .await?;
    assert_eq!(batch.actions.as_slice::<u32>()?, [2, 0, 2]);
    assert_eq!(
        batch.observations.as_slice::<f32>()?,
        [OBSERVATIONS[2], OBSERVATIONS[0], OBSERVATIONS[2]].as_flattened()
    );
    let tail = discrete
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[1])
        .await?;
    assert!(tail.observations.shares_storage(&batch.observations));
    assert!(tail.actions.shares_storage(&batch.actions));
    assert_eq!(tail.observations.shape(), [1, 2]);

    let continuous = ContinuousModel::<2, 2>::new(config(), [[-2.0, 2.0], [1.0, 5.0]], 1, Device::Cpu).await?;
    let records = [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]].map(|raw_action| PolicyRecord {
        raw_action,
        log_probability: 0.0,
    });
    let mut workspace = continuous.new_workspace(4).await?;
    let batch = continuous
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[2, 0, 2])
        .await?;
    assert_eq!(batch.actions.latent.as_slice::<f32>()?, [4.0, 5.0, 0.0, 1.0, 4.0, 5.0]);
    let tail = continuous
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[1])
        .await?;
    assert!(tail.actions.latent.shares_storage(&batch.actions.latent));
    assert!(tail.actions.jacobian.shares_storage(&batch.actions.jacobian));
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_rows_do_not_overwrite_published_backing() -> Result<()> {
    let model = DiscreteModel::<Choice, 2>::new(config(), 1, Device::Cpu).await?;
    let mut records = OBSERVATIONS.map(|_| PolicyRecord {
        raw_action: Choice::Stay,
        log_probability: 0.0,
    });
    let mut workspace = model.new_workspace(2).await?;
    let previous = model
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[0, 1])
        .await?;
    let expected = previous.observations.as_slice::<f32>()?.to_vec();
    let mut malformed = OBSERVATIONS;
    malformed[0][0] = 99.0;
    malformed[1][0] = f32::NAN;
    assert!(
        model
            .pack_batch(&mut workspace, &malformed, &records, &[0, 1])
            .await
            .is_err()
    );
    assert!(
        model
            .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[0, 3])
            .await
            .is_err()
    );
    records[1].log_probability = f32::NAN;
    assert!(
        model
            .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[0, 1])
            .await
            .is_err()
    );
    assert_eq!(previous.observations.as_slice::<f32>()?, expected);

    let model = ContinuousModel::<2, 2>::new(config(), [[-2.0, 2.0], [1.0, 5.0]], 1, Device::Cpu).await?;
    let mut records = OBSERVATIONS.map(|_| PolicyRecord {
        raw_action: [0.2, -0.3],
        log_probability: 0.0,
    });
    let mut workspace = model.new_workspace(2).await?;
    let previous = model
        .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[0, 1])
        .await?;
    let expected = previous.actions.latent.as_slice::<f32>()?.to_vec();
    records[0].raw_action[0] = 99.0;
    records[1].raw_action[1] = f32::NAN;
    assert!(
        model
            .pack_batch(&mut workspace, &OBSERVATIONS, &records, &[0, 1])
            .await
            .is_err()
    );
    assert_eq!(previous.actions.latent.as_slice::<f32>()?, expected);
    Ok(())
}

struct TemporaryDirectory(PathBuf);
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[clumsy_tensor::test]
async fn native_checkpoints_validate_typed_dimensions_and_preserve_predictions() -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/gymnasium-tests")
        .join(format!(
            "typed-policy-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&directory)?;
    let directory = TemporaryDirectory(directory);
    let path = directory.0.join("policy.safetensors");
    let policy = DiscreteModel::<Choice, 2>::new(config(), 19, Device::Cpu).await?;
    policy.save(&path).await?;
    let restored = DiscreteModel::<Choice, 2>::load(&path, Device::Cpu).await?;
    let mut rng = SeededRng::new(3);
    assert_eq!(restored.config(), policy.config());
    assert_eq!(
        policy.act(&OBSERVATIONS[0], true, &mut rng).await?,
        restored.act(&OBSERVATIONS[0], true, &mut rng).await?
    );
    assert!(DiscreteModel::<Choice, 3>::load(&path, Device::Cpu).await.is_err());
    assert!(ContinuousModel::<2, 1>::load(&path, Device::Cpu).await.is_err());
    let policy = ContinuousModel::<2, 2>::new(config(), [[-1.5, 2.5], [2.0, 3.0]], 19, Device::Cpu).await?;
    policy.save(&path).await?;
    let restored = ContinuousModel::<2, 2>::load(&path, Device::Cpu).await?;
    assert_eq!(restored.bounds(), policy.bounds());
    assert_eq!(
        policy.act(&OBSERVATIONS[0], true, &mut rng).await?,
        restored.act(&OBSERVATIONS[0], true, &mut rng).await?
    );
    assert!(ContinuousModel::<2, 1>::load(&path, Device::Cpu).await.is_err());
    Ok(())
}

#[clumsy_tensor::test]
async fn vector_variance_projects_on_load_and_update_then_recovers_inward() -> Result<()> {
    use crate::rollout::RolloutBatch;
    use crate::training::{
        PpoConfig,
        PpoLoss,
        PpoObjective,
        PpoTargets,
        PpoTrainer,
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../target/gymnasium-tests")
        .join(format!(
            "vector-variance-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
    std::fs::create_dir_all(&directory)?;
    let directory = TemporaryDirectory(directory);
    let path = directory.0.join("policy.safetensors");
    let bounds = [[-2.0, 2.0], [-1.0, 1.0]];
    let mut original = ContinuousModel::<2, 2>::new(config(), bounds, 23, Device::Cpu).await?;
    original.optimizer_steps = 37;
    original
        .model()
        .store()
        .get_mutable("actor.log_std")?
        .set_slice(&[LOG_STD_MAX + 0.1, LOG_STD_MIN - 0.1])
        .await?;
    let observations = [[1.0, 0.0]; 2];
    let expected = original.distribution(&observations).await?;
    original.save(&path).await?;
    let mut model = ContinuousModel::<2, 2>::load(&path, Device::Cpu).await?;
    assert_eq!(model.optimizer_steps(), 37);
    assert_eq!(model.distribution(&observations).await?, expected);
    assert_eq!(
        model.model().store().get("actor.log_std")?.as_slice::<f32>()?,
        [LOG_STD_MAX, LOG_STD_MIN]
    );

    // Simulate an optimizer overshoot in both coordinates. Projection changes
    // the stored leaves, rather than leaving them behind a zero-gradient clamp.
    model
        .model()
        .store()
        .get_mutable("actor.log_std")?
        .set_slice(&[LOG_STD_MAX + 0.25, LOG_STD_MIN - 0.25])
        .await?;
    model.after_optimizer_step().await?;
    assert_eq!(model.optimizer_steps(), 38);
    assert_eq!(
        model.model().store().get("actor.log_std")?.as_slice::<f32>()?,
        [LOG_STD_MAX, LOG_STD_MIN]
    );

    let (means, collected_values, log_std) = model.distribution(&observations).await?;
    // Equal observations yield equal values. Prefer the mean in the first
    // coordinate and a two-sigma sample in the second, then reverse both for
    // the negative-reward row: the desired updates point inward at both bounds.
    let latents = [
        [means[0], means[1] + 2.0 * log_std[1].exp()],
        [means[2] + 2.0 * log_std[0].exp(), means[3]],
    ];
    let records = latents
        .into_iter()
        .enumerate()
        .map(|(row, raw_action)| PolicyRecord {
            raw_action,
            log_probability: (0..2)
                .map(|axis| {
                    gaussian_log_probability(
                        raw_action[axis],
                        means[row * 2 + axis],
                        log_std[axis],
                        action_scale(bounds[axis][0], bounds[axis][1]),
                    )
                })
                .sum(),
        })
        .collect::<Vec<_>>();
    let mut objective = async |evaluation: &PolicyEvaluation, targets: &PpoTargets| {
        let ratio = evaluation
            .log_probability
            .sub(&targets.old_log_probability)
            .await?
            .exp()
            .await?;
        let clipped = ratio.apply(Clamp::new(0.8f32, 1.2f32)?).await?;
        let total = ratio
            .mul(&targets.advantages)
            .await?
            .minimum(&clipped.mul(&targets.advantages).await?)
            .await?
            .mean(.., false)
            .await?
            .neg()
            .await?;
        PpoLoss::from_total(total).await
    };
    {
        let (log_probability, values, entropy) = model.evaluate(&observations, &records).await?;
        let evaluation = PolicyEvaluation {
            log_probability,
            values,
            entropy,
        };
        let targets = PpoTargets {
            advantages: Tensor::from_slice(&[1.0f32, -1.0], &[2])?,
            returns: Tensor::from_slice(&[1.0f32, -1.0], &[2])?,
            old_log_probability: Tensor::from_slice(&[records[0].log_probability, records[1].log_probability], &[2])?,
        };
        let loss = objective.loss(&evaluation, &targets).await?;
        let parameter = model.model().store().get("actor.log_std")?;
        let gradients = clumsy_tensor::autograd::grad(&loss.total, &[&parameter]).await?;
        let gradient = gradients[0].as_slice::<f32>()?;
        assert!(
            gradient[0] > 1.9,
            "upper-bound variance needs a nonzero downward update: {}",
            gradient[0]
        );
        assert!(
            gradient[1] < -1.9,
            "lower-bound variance needs a nonzero upward update: {}",
            gradient[1]
        );
    }
    let rollout = RolloutBatch {
        num_envs: 2,
        steps: 1,
        observations: observations.to_vec(),
        records,
        values: collected_values,
        rewards: vec![1.0, -1.0],
        terminated: vec![true; 2],
        truncated: vec![false; 2],
        next_values: vec![0.0; 2],
        episodes: Vec::new(),
    };
    let mut trainer = PpoTrainer::new(
        &model,
        objective,
        PpoConfig {
            learning_rate: 0.05,
            epochs: 1,
            minibatch_size: 2,
            ..PpoConfig::default()
        },
        7,
    )
    .await?;
    let stats = trainer.update(&mut model, &rollout).await?;
    assert_eq!(stats.minibatches, 1);
    assert_eq!(trainer.optimizer().step_count()?, 1);
    assert_eq!(model.optimizer_steps(), 39);
    let actual = model.model().store().get("actor.log_std")?;
    let actual = actual.as_slice::<f32>()?;
    assert!(actual.iter().all(|x| (LOG_STD_MIN..=LOG_STD_MAX).contains(x)));
    assert!(
        actual[0] < LOG_STD_MAX,
        "upper-bound variance did not recover: {}",
        actual[0]
    );
    assert!(
        actual[1] > LOG_STD_MIN,
        "lower-bound variance did not recover: {}",
        actual[1]
    );
    Ok(())
}

#[test]
fn stable_jacobian_and_configuration_bounds() {
    for scale in [0.25, 2.0, 3.25] {
        for latent in [-2.0f32, -0.2, 0.0, 0.7, 2.0] {
            let direct = (scale * (1.0 - latent.tanh().powi(2))).ln();
            assert!((log_action_jacobian(latent, f64::from(scale)) - direct).abs() < 2e-6);
        }
    }
    assert!(gaussian_log_probability(30.0, 30.0, -0.5, 2.0).is_finite());
    assert!(Gaussian::<0>::new([]).is_err());
    assert!(Gaussian::new([[0.0, 0.0]]).is_err());
    assert!(Gaussian::new([[f32::NAN, 1.0]]).is_err());
    assert!(Gaussian::new([[-f32::MAX, f32::MAX]]).is_ok());
    assert!(action_scale(-f32::MAX, f32::MAX).is_finite());
    assert!(ModelConfig::<0>::default().validate().is_err());
}
