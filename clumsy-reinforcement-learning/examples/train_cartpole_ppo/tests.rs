use super::*;
use clumsy_nn::{
    Tensor,
    TensorMut,
    VarStore,
};

#[clumsy_tensor::test]
async fn ppo_loss_matches_explicit_values_and_gradients() -> Result<()> {
    let store = VarStore::for_training()?;
    store.insert_parameter(
        "logp",
        TensorMut::from_slice(&[1.4f32.ln(), 0.6f32.ln(), 1.1f32.ln(), 0.9f32.ln()], &[4])?,
    )?;
    store.insert_parameter("value", TensorMut::from_slice(&[0.5f32, -1.0, 2.0, 0.0], &[4])?)?;
    store.insert_parameter("entropy", TensorMut::from_slice(&[0.1f32, 0.2, 0.3, 0.4], &[4])?)?;
    let evaluation = PolicyEvaluation {
        log_probability: store.get("logp")?,
        values: store.get("value")?,
        entropy: store.get("entropy")?,
    };
    let targets = PpoTargets {
        advantages: Tensor::from_slice(&[1.0f32, -1.0, 2.0, -2.0], &[4])?,
        returns: Tensor::from_slice(&[1.0f32, -0.5, 1.0, 0.0], &[4])?,
        old_log_probability: Tensor::from_slice(&[0.0f32; 4], &[4])?,
    };
    let loss = ppo_loss(&evaluation, &targets).await?;
    // Two ratios clip. The lesson weights the half-squared value error by 0.5
    // and reports entropy without adding it to the optimization objective.
    for (term, expected) in [
        (&loss.total, -0.10625f32),
        (&loss.policy, -0.2),
        (&loss.value, 0.1875),
        (&loss.entropy, 0.25),
        (&loss.clip_fraction, 0.5),
    ] {
        assert_eq!(term.dtype(), DType::F32);
        assert_eq!(term.layout().rank(), 0);
        let actual = term.get::<f32>(&[])?;
        assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
    }
    let gradients = clumsy_tensor::autograd::grad(
        &loss.total,
        &[&evaluation.log_probability, &evaluation.values, &evaluation.entropy],
    )
    .await?;
    for (gradient, expected) in
        gradients
            .iter()
            .zip([[0.0f32, 0.0, -0.55, 0.45], [-0.0625, -0.0625, 0.125, 0.0], [0.0; 4]])
    {
        for (&actual, expected) in gradient.as_slice::<f32>()?.iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-6, "{actual} vs {expected}");
        }
    }
    Ok(())
}

use clumsy_gymnasium::CartPoleConfig;

fn cart_at(state: [f64; 4], max_episode_steps: usize) -> Result<CartPole> {
    let mut cart = CartPole::new(CartPoleConfig { max_episode_steps })?;
    cart.reset_to(state)?;
    Ok(cart)
}

#[test]
fn centered_reward_preserves_dynamics_and_both_episode_flags() -> Result<()> {
    for state in [
        [0.0; 4],
        [1.2, 0.0, 0.0, 0.0],
        [-1.2, 0.0, 0.0, 0.0],
        [2.39, 1.0, 0.0, 0.0],
    ] {
        let mut standard = cart_at(state, 1)?;
        let mut centered = standard.clone().with_reward(centered_reward);
        let original = standard.step(CartPoleAction::Right)?;
        let mapped = centered.step(CartPoleAction::Right)?;
        assert_eq!(mapped.observation, original.observation);
        assert_eq!(mapped.terminated, original.terminated);
        assert_eq!(mapped.truncated, original.truncated);
        assert_eq!(centered.inner().state(), standard.state());
        assert_eq!(original.reward, 1.0);
        let expected = if state[0].abs() == 1.2 {
            0.75
        } else if original.terminated {
            0.0
        } else {
            1.0
        };
        assert_eq!(mapped.reward, expected);
        assert!(mapped.truncated);
        assert!(centered.step(CartPoleAction::Right).is_err());
    }
    Ok(())
}
