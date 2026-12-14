//! Task objectives change reward while preserving the simulator's transition contract.
use anyhow::Result;
use clumsy_gymnasium::{
    Env,
    Reward,
    Step,
    envs::{
        CartPole,
        CartPoleAction,
        CartPoleConfig,
    },
};
use std::{
    cell::Cell,
    rc::Rc,
};

#[test]
fn identity_reward_and_reset_replay_preserve_standard_transitions() -> Result<()> {
    let mut standard = CartPole::new(CartPoleConfig::default())?;
    let mut identity =
        CartPole::new(CartPoleConfig::default())?.with_reward(|_: &CartPole, step: &Step<[f32; 4]>| Ok(step.reward));
    for seed in [42, 7, 42] {
        let mut observation = standard.reset(seed)?;
        assert_eq!(identity.reset(seed)?, observation);
        for _ in 0..500 {
            let action = if observation[2] > 0.0 {
                CartPoleAction::Right
            } else {
                CartPoleAction::Left
            };
            let step = standard.step(action)?;
            assert_eq!(identity.step(action)?, step);
            if step.ended() {
                break;
            }
            observation = step.observation;
        }
    }
    Ok(())
}

// Neither this observation nor the local environment is Clone or Send.
struct Observation(Rc<Cell<usize>>);
struct LocalAction(usize);
struct LocalEnv {
    steps: Rc<Cell<usize>>,
}
impl Env for LocalEnv {
    type Observation = Observation;
    type Action = LocalAction;
    fn reset(&mut self, _: u64) -> Result<Observation> {
        self.steps.set(0);
        Ok(Observation(self.steps.clone()))
    }
    fn step(&mut self, action: LocalAction) -> Result<Step<Observation>> {
        self.steps.set(self.steps.get() + action.0);
        Ok(Step {
            observation: Observation(self.steps.clone()),
            reward: 1.0,
            terminated: true,
            truncated: true,
        })
    }
}

#[test]
fn reward_closures_borrow_nonclone_local_state_and_reject_nonfinite_output() -> Result<()> {
    let steps = Rc::new(Cell::new(0));
    let mut env = LocalEnv { steps: steps.clone() }.with_reward(|env: &LocalEnv, step: &Step<Observation>| {
        assert_eq!(env.steps.get(), step.observation.0.get());
        Ok(step.reward - env.steps.get() as f32)
    });
    env.reset(0)?;
    let result = env.step(LocalAction(3))?;
    assert_eq!(result.reward, -2.0);
    assert!(result.terminated && result.truncated);
    let inner = env.into_inner();
    let mut invalid = inner.with_reward(|_: &LocalEnv, _: &Step<Observation>| Ok(f32::NAN));
    assert!(invalid.step(LocalAction(2)).is_err());
    assert_eq!(steps.get(), 5); // Callback failure cannot roll back the physical step.
    Ok(())
}

struct EpisodeReward(usize);
impl Reward<LocalEnv> for EpisodeReward {
    fn reset(&mut self) -> Result<()> {
        self.0 = 0;
        Ok(())
    }
    fn reward(&mut self, _: &LocalEnv, _: &Step<Observation>) -> Result<f32> {
        self.0 += 1;
        Ok(self.0 as f32)
    }
}

#[test]
fn named_objective_resets_its_episode_state() -> Result<()> {
    let mut env = LocalEnv {
        steps: Rc::new(Cell::new(0)),
    }
    .with_reward(EpisodeReward(99));
    for seed in [1, 2] {
        env.reset(seed)?;
        assert_eq!(env.step(LocalAction(1))?.reward, 1.0);
    }
    Ok(())
}
