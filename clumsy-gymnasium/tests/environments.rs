//! Deterministic equations and episode contracts, independent of policy learning.

use anyhow::Result;
use clumsy_gymnasium::env::{
    Env,
    Step,
};
use clumsy_gymnasium::envs::{
    CartPole,
    CartPoleAction,
    CartPoleConfig,
    Pendulum,
    PendulumConfig,
};
use clumsy_gymnasium::random::{
    SeededRng,
    derive_seed,
};
use clumsy_nn::DiscreteAction;
use rand::seq::SliceRandom;

fn close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} differs from {expected}"
    );
}

#[test]
fn cartpole_zero_state_has_the_expected_euler_step() -> Result<()> {
    let mut env = CartPole::new(CartPoleConfig::default())?;
    env.reset_to([0.0; 4])?;
    let step = env.step(CartPoleAction::Right)?;
    // At theta=0: angular acceleration=-600/41, cart acceleration=400/41.
    // Explicit Euler keeps both positions unchanged on this first step.
    assert_eq!(step.observation[0], 0.0);
    close(step.observation[1], 8.0 / 41.0, 2e-7);
    assert_eq!(step.observation[2], 0.0);
    close(step.observation[3], -12.0 / 41.0, 2e-7);
    assert_eq!(step.reward, 1.0);
    assert!(!step.ended());

    env.reset_to([0.0; 4])?;
    let left = env.step(CartPoleAction::Left)?;
    for (actual, right) in left.observation.into_iter().zip(step.observation) {
        assert_eq!(actual, -right);
    }
    Ok(())
}

#[test]
fn cartpole_preserves_the_terminating_observation_and_reward() -> Result<()> {
    let mut env = CartPole::new(CartPoleConfig::default())?;
    env.reset_to([2.39, 1.0, 0.0, 0.0])?;
    let step = env.step(CartPoleAction::Right)?;
    assert!(step.observation[0] > 2.4);
    assert!(step.terminated);
    assert!(!step.truncated);
    assert_eq!(step.reward, 1.0);
    let state = env.state();
    assert!(env.step(CartPoleAction::Right).is_err());
    assert_eq!(env.state(), state);
    assert_eq!(env.steps(), 1);
    env.reset(5)?;
    assert!(env.step(CartPoleAction::Right).is_ok());
    Ok(())
}

#[test]
fn time_limit_and_termination_can_both_be_true() -> Result<()> {
    let mut env = CartPole::new(CartPoleConfig { max_episode_steps: 1 })?;
    env.reset_to([2.39, 1.0, 0.0, 0.0])?;
    let step = env.step(CartPoleAction::Right)?;
    assert!(step.terminated && step.truncated);
    env.reset_to([0.0; 4])?;
    let step = env.step(CartPoleAction::Left)?;
    assert!(!step.terminated && step.truncated);
    Ok(())
}

#[test]
fn pendulum_uses_previous_state_cost_and_new_clipped_velocity() -> Result<()> {
    let mut env = Pendulum::new(PendulumConfig::default())?;
    env.reset_to([std::f64::consts::FRAC_PI_2, 0.0])?;
    let step = env.step([0.0])?;
    close(step.observation[0], -0.03749121, 2e-7);
    close(step.observation[1], 0.99929696, 2e-7);
    assert_eq!(step.observation[2], 0.75);
    close(step.reward, -2.467401, 3e-7);
    assert!(!step.ended());

    env.reset_to([std::f64::consts::FRAC_PI_2, 8.0])?;
    let clipped_speed = env.step([2.0])?;
    assert_eq!(clipped_speed.observation[2], 8.0);
    let expected_angle = std::f64::consts::FRAC_PI_2 + 8.0 * 0.05;
    close(clipped_speed.observation[0], expected_angle.cos() as f32, 2e-7);
    Ok(())
}

#[test]
fn pendulum_clips_finite_torque_and_only_truncates() -> Result<()> {
    let mut bounded = Pendulum::new(PendulumConfig { max_episode_steps: 2 })?;
    let mut excessive = Pendulum::new(PendulumConfig { max_episode_steps: 2 })?;
    bounded.reset_to([0.0; 2])?;
    excessive.reset_to([0.0; 2])?;
    let step = bounded.step([2.0])?;
    assert_eq!(step, excessive.step([1000.0])?);
    close(step.observation[2], 0.3, 1e-7);
    close(step.reward, -0.004, 1e-8);
    assert!(!step.terminated && !step.truncated);
    let end = bounded.step([-2.0])?;
    assert!(!end.terminated && end.truncated);
    assert!(bounded.step([0.0]).is_err());
    Ok(())
}

#[test]
fn invalid_inputs_do_not_advance_an_environment() -> Result<()> {
    let mut cart = CartPole::new(CartPoleConfig::default())?;
    assert!(cart.step(CartPoleAction::Left).is_err());
    assert_eq!(cart.steps(), 0);

    let mut pendulum = Pendulum::new(PendulumConfig::default())?;
    assert!(pendulum.step([0.0]).is_err());
    pendulum.reset(10)?;
    let state = pendulum.state();
    for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(pendulum.step([invalid]).is_err());
        assert_eq!(pendulum.state(), state);
    }
    assert_eq!(pendulum.steps(), 0);
    assert!(CartPole::new(CartPoleConfig { max_episode_steps: 0 }).is_err());
    assert!(Pendulum::new(PendulumConfig { max_episode_steps: 0 }).is_err());
    assert!(cart.reset_to([0.0, f64::NAN, 0.0, 0.0]).is_err());
    assert!(pendulum.reset_to([0.0, 9.0]).is_err());
    Ok(())
}

#[test]
fn discrete_actions_decode_checked_indices_without_invalid_variants() -> Result<()> {
    assert_eq!(CartPoleAction::ACTIONS, 2);
    for (index, action) in [CartPoleAction::Left, CartPoleAction::Right].into_iter().enumerate() {
        assert_eq!(action.to_logit(), index as u32);
        assert_eq!(CartPoleAction::from_logit(index as u32)?, action);
    }
    for invalid in [2, 255, u32::MAX] {
        assert!(CartPoleAction::from_logit(invalid).is_err());
    }
    Ok(())
}

#[test]
fn seeded_cartpole_replay_preserves_typed_observations() -> Result<()> {
    let mut first = CartPole::new(CartPoleConfig::default())?;
    let mut second = CartPole::new(CartPoleConfig::default())?;
    let initial = first.reset(1234)?;
    assert_eq!(initial, second.reset(1234)?);
    for action in [CartPoleAction::Left, CartPoleAction::Right]
        .into_iter()
        .cycle()
        .take(20)
    {
        let step = first.step(action)?;
        assert_eq!(step, second.step(action)?);
        assert_eq!(first.state(), second.state());
        if step.ended() {
            break;
        }
    }
    assert_eq!(first.reset(1234)?, initial);
    Ok(())
}

#[test]
fn seeded_pendulum_replay_preserves_typed_observations() -> Result<()> {
    let mut first = Pendulum::new(PendulumConfig::default())?;
    let mut second = Pendulum::new(PendulumConfig::default())?;
    let initial = first.reset(1234)?;
    assert_eq!(initial, second.reset(1234)?);
    for action in [[-0.5], [0.5]].into_iter().cycle().take(20) {
        let step = first.step(action)?;
        assert_eq!(step, second.step(action)?);
        assert_eq!(first.state(), second.state());
    }
    assert_eq!(first.reset(1234)?, initial);
    Ok(())
}

#[test]
fn episode_iterators_stop_once_and_expose_the_current_state() -> Result<()> {
    let mut env = CartPole::new(CartPoleConfig { max_episode_steps: 2 })?;
    let mut episode = env.episode(8, [CartPoleAction::Left, CartPoleAction::Right].into_iter().cycle())?;
    assert!(!episode.next().unwrap()?.ended());
    assert_eq!(episode.env().steps(), 1);
    assert!(episode.next().unwrap()?.truncated);
    assert!(episode.next().is_none());
    assert!(episode.next().is_none());

    let mut calls = 0;
    {
        let mut episode = env.rollout(8, |_| {
            calls += 1;
            Ok(CartPoleAction::Left)
        })?;
        assert_eq!(episode.by_ref().collect::<Result<Vec<_>>>()?.len(), 2);
        assert!(episode.next().is_none());
    }
    assert_eq!(calls, 2);

    let mut pendulum = Pendulum::new(PendulumConfig::default())?;
    let mut episode = pendulum.episode(8, [[f32::NAN], [0.0]])?;
    assert!(episode.next().unwrap().is_err());
    assert!(episode.next().is_none());
    Ok(())
}

#[test]
fn action_replay_does_not_require_cloneable_observations_or_send_environments() -> Result<()> {
    struct Observation(u32);
    struct LocalEnv(std::rc::Rc<std::cell::Cell<u32>>);
    impl Env for LocalEnv {
        type Observation = Observation;
        type Action = ();

        fn reset(&mut self, _: u64) -> Result<Observation> {
            self.0.set(0);
            Ok(Observation(0))
        }

        fn step(&mut self, (): ()) -> Result<Step<Observation>> {
            let value = self.0.get() + 1;
            self.0.set(value);
            Ok(Step {
                observation: Observation(value),
                reward: 0.0,
                terminated: value == 2,
                truncated: false,
            })
        }
    }
    let mut env = LocalEnv(std::rc::Rc::new(std::cell::Cell::new(0)));
    let values = env
        .episode(0, [(); 4])?
        .map(|step| step.map(|step| step.observation.0))
        .collect::<Result<Vec<_>>>()?;
    assert_eq!(values, [1, 2]);
    Ok(())
}

#[test]
fn random_stream_contract_is_stable_and_bounded() {
    let mut rng = SeededRng::new(0);
    for index in 0..3 {
        let words = clumsy_compute::rng::block(0, 0, index);
        assert_eq!(rng.next_u64(), clumsy_compute::rng::join(words[0], words[1]));
        assert_eq!(rng.next_u64(), clumsy_compute::rng::join(words[2], words[3]));
    }
    for _ in 0..4096 {
        assert!((0.0..1.0).contains(&rng.uniform()));
        assert!(rng.normal().is_finite());
    }
    let seeds = (0..32)
        .map(|lane| derive_seed(123, lane, 0))
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(seeds.len(), 32);
    assert_ne!(derive_seed(123, 0, 0), derive_seed(123, 0, 1));
    assert_ne!(derive_seed(123, 0, 0), derive_seed(124, 0, 0));
    let mut a = (0..32).collect::<Vec<_>>();
    let mut b = a.clone();
    a.shuffle(&mut SeededRng::new(5));
    b.shuffle(&mut SeededRng::new(5));
    assert_eq!(a, b);
    a.sort_unstable();
    assert_eq!(a, (0..32).collect::<Vec<_>>());
}
