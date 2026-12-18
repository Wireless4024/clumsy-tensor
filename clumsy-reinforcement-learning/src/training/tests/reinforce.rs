use super::*;
use crate::rollout::{
    EpisodeBatch,
    EpisodeStats,
};

fn episode_batch() -> EpisodeBatch<Signal, Choice> {
    EpisodeBatch {
        rollout: RolloutBatch {
            num_envs: 2,
            steps: 3,
            observations: (0..6).map(|_| Signal { feature: 1.0 }).collect(),
            records: [1.0f32, 2.0, -1.0, 10.0, 20.0, 30.0]
                .into_iter()
                .map(|sample| Choice {
                    sample,
                    old_log_probability: -0.5 * sample * sample,
                    _owner: Rc::new(()),
                })
                .collect(),
            // These deliberately disagree with reward-to-go. REINFORCE must
            // never subtract a critic prediction or bootstrap its target.
            values: vec![1000.0; 6],
            next_values: vec![10_000.0; 6],
            rewards: vec![1.0, 5.0, 2.0, 9000.0, 10_000.0, 12_000.0],
            terminated: vec![false, false, true, false, false, false],
            truncated: vec![false, true, false, false, false, false],
            episodes: vec![
                EpisodeStats {
                    env_id: 1,
                    episode_id: 0,
                    return_: 5.0,
                    length: 1,
                },
                EpisodeStats {
                    env_id: 0,
                    episode_id: 0,
                    return_: 3.0,
                    length: 2,
                },
            ],
        },
        // Lane 0 ends at row 2, lane 1 at row 1. Later rows are unfinished.
        indices: vec![0, 1, 2],
    }
}

async fn reinforce_loss(evaluation: &PolicyEvaluation, targets: &ReinforceTargets) -> Result<Tensor> {
    evaluation
        .log_probability
        .mul(&targets.normalized_returns)
        .await?
        .mean(.., false)
        .await?
        .neg()
        .await
}

#[clumsy_tensor::test]
async fn complete_episode_targets_train_once_and_leave_unused_critic_idle() -> Result<()> {
    let calls = Rc::new(Cell::new(0));
    let observed_calls = calls.clone();
    let objective = async move |evaluation: &PolicyEvaluation, targets: &ReinforceTargets| {
        calls.set(calls.get() + 1);
        {
            // Gamma 1 gives [3, 5, 2]. Neither the three unused tail zeros nor
            // their large rewards may influence this population normalization.
            let scale = (14.0f64 / 9.0 + 1e-8).sqrt();
            let expected = [-1.0 / 3.0, 5.0 / 3.0, -4.0 / 3.0].map(|value| value / scale);
            let actual = targets.normalized_returns.as_slice::<f32>()?;
            assert_eq!(actual.len(), expected.len());
            for (&actual, expected) in actual.iter().zip(expected) {
                assert!((f64::from(actual) - expected).abs() < 1e-6);
            }
        }
        reinforce_loss(evaluation, targets).await
    };
    let mut policy = ToyPolicy::new(OutputFault::None)?;
    policy
        .store
        .insert_parameter("critic", TensorMut::from_slice(&[7f32], &[])?)?;
    policy.value_parameter = "critic";
    let mut trainer = ReinforceTrainer::new(
        &policy,
        objective,
        ReinforceConfig {
            max_grad_norm: 10.0,
            max_transitions: 6,
            ..ReinforceConfig::default()
        },
    )
    .await?;
    let stats = trainer.update(&mut policy, episode_batch()).await?;
    assert_eq!(stats.transitions, 3);
    assert_eq!(stats.collected_transitions, 6);
    assert_eq!(stats.episodes, 2);
    assert_eq!(observed_calls.get(), 1);
    assert_eq!(policy.packing_calls.get(), 1);
    assert_eq!(policy.updates, 1);
    assert_eq!(trainer.optimizer().step_count()?, 1);
    assert_eq!(trainer.optimizer().parameter_update_count("slope")?, 1);
    assert_eq!(trainer.optimizer().parameter_update_count("critic")?, 0);
    assert_eq!(policy.store.get("critic")?.get::<f32>(&[])?, 7.0);
    assert!(policy.store.get("slope")?.get::<f32>(&[])? > 0.0);
    // At slope zero, d(log probability)/d(slope) is the recorded sample.
    let expected_norm = 13.0 / (9.0 * (14.0f64 / 9.0 + 1e-8).sqrt());
    assert!((stats.gradient_norm - expected_norm).abs() < 1e-6);

    // A new owned batch starts a new update; backward scratch is reusable across
    // calls, while there remains exactly one evaluation and step per call.
    trainer.update(&mut policy, episode_batch()).await?;
    assert_eq!(observed_calls.get(), 2);
    assert_eq!(policy.packing_calls.get(), 2);
    assert_eq!(policy.updates, 2);
    assert_eq!(trainer.optimizer().step_count()?, 2);
    assert_eq!(trainer.optimizer().parameter_update_count("critic")?, 0);
    let (first, second) = trainer.optimizer().moments("critic")?;
    assert_eq!(first.get::<f32>(&[])?, 0.0);
    assert_eq!(second.get::<f32>(&[])?, 0.0);
    assert!(trainer.gradient_pool_stats().hits > 0);
    Ok(())
}

#[clumsy_tensor::test]
async fn invalid_reinforce_scalar_losses_fail_before_optimizer_writes() -> Result<()> {
    #[derive(Clone, Copy)]
    enum Fault {
        Vector,
        WrongDtype,
        Nan,
    }
    for fault in [Fault::Vector, Fault::WrongDtype, Fault::Nan] {
        let objective = async move |evaluation: &PolicyEvaluation, targets: &ReinforceTargets| {
            let total = reinforce_loss(evaluation, targets).await?;
            match fault {
                Fault::Vector => Ok(total.reshape(&[1])?),
                Fault::WrongDtype => Ok(total.to_dtype(DType::F64).await?),
                Fault::Nan => Ok(total.mul_scalar(f32::NAN).await?),
            }
        };
        let mut policy = ToyPolicy::new(OutputFault::None)?;
        let mut trainer = ReinforceTrainer::new(
            &policy,
            objective,
            ReinforceConfig {
                max_transitions: 6,
                ..ReinforceConfig::default()
            },
        )
        .await?;
        assert!(trainer.update(&mut policy, episode_batch()).await.is_err());
        assert_eq!(policy.store.get("slope")?.get::<f32>(&[])?, 0.0);
        assert_eq!(trainer.optimizer().step_count()?, 0);
        assert_eq!(policy.updates, 0);
        let (first, second) = trainer.optimizer().moments("slope")?;
        assert_eq!(first.get::<f32>(&[])?, 0.0);
        assert_eq!(second.get::<f32>(&[])?, 0.0);
    }
    Ok(())
}

#[clumsy_tensor::test]
async fn reinforce_rejects_foreign_policy_and_capacity_before_packing() -> Result<()> {
    let mut policy = ToyPolicy::new(OutputFault::None)?;
    let mut trainer = ReinforceTrainer::new(
        &policy,
        reinforce_loss,
        ReinforceConfig {
            max_transitions: 5,
            ..ReinforceConfig::default()
        },
    )
    .await?;
    let mut other = ToyPolicy::new(OutputFault::None)?;
    let error = trainer.update(&mut other, episode_batch()).await.unwrap_err();
    assert!(error.to_string().contains("different policy"));
    assert_eq!(other.packing_calls.get(), 0);
    assert_eq!(other.store.get("slope")?.get::<f32>(&[])?, 0.0);
    assert_eq!(other.updates, 0);

    // Selected rows fit, but the collected backing exceeds the bound. Reject
    // before allocating full-storage return targets or packing any policy rows.
    let error = trainer.update(&mut policy, episode_batch()).await.unwrap_err();
    assert!(error.to_string().contains("transition capacity"));
    assert_eq!(policy.packing_calls.get(), 0);
    assert_eq!(policy.store.get("slope")?.get::<f32>(&[])?, 0.0);
    assert_eq!(policy.updates, 0);
    assert_eq!(trainer.optimizer().step_count()?, 0);
    Ok(())
}
