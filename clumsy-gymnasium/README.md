# Clumsy's Gymnasium

Typed environments and parallel CPU simulation. An environment owns ordinary
Rust state and declares the observations and actions that its dynamics accept.
Models, learning objectives, trainers, and runnable lessons live in
[`clumsy-reinforcement-learning`](../clumsy-reinforcement-learning/README.md).

## Step one environment

```rust
use clumsy_gymnasium::{CartPole, CartPoleAction, Env};

let mut cart = CartPole::new(Default::default())?;
let observation = cart.reset(42)?;
let transition = cart.step(CartPoleAction::Left)?;
# let _ = (observation, transition);
# Ok::<(), anyhow::Error>(())
```

CartPole accepts `CartPoleAction::Left` or `CartPoleAction::Right`. Pendulum
accepts `[f32; 1]`, a one-component torque. Their observation types are fixed
arrays. A Pendulum action cannot be passed to CartPole's `step`.

Custom discrete enums use the shared
[`clumsy_nn::DiscreteAction` contract and `discrete_actions!` macro](../clumsy-nn/src/action.rs).
The model converts its selected index at that boundary; the environment receives
an action of the declared type.

## Environment and batch contracts

| Owner | Responsibility |
| --- | --- |
| [`Env`, `Step`](src/env.rs) | One environment's reset, typed step, reward, and episode ending |
| [`CartPole`, `Pendulum`](src/envs.rs) | Concrete classic-control dynamics and observation/action types |
| [`Reward`, `WithReward`](src/reward.rs) | Compose a task reward around existing dynamics |
| [`Simulation`, `StepBatch`](src/simulation.rs) | Persistent environment batches, parallel steps, and explicit resets |
| [`SeededRng`](src/random.rs) | Shared seeded random streams for simulation |

`Step` retains the final observation before reset and distinguishes termination
from a time-limit truncation. A learner decides how those endings affect its
return targets. The detailed reset, cancellation, and channel contracts stay
with the types above.

`Simulation` can drive concrete environments serially or in Rayon:
`SimulationConfig::execution` is a
[`PoolSelector`](../docs/src/runtime/index.md#domains-and-pool-selection). It exchanges
owned CPU observations and actions through bounded Kanal channels; model tensors
stay with the learner. The same environment can be driven locally with `step`,
[`Env::episode`, or `Env::rollout`](src/env.rs).

## Change the task reward

Define a reward in `Env::step`, or compose a function with
`Env::with_reward(reward_function)`. [`Reward`](src/reward.rs) supports closures
and named resettable rewards; the task-specific function belongs with the
experiment that chooses it.

For example, the advanced
[CartPole lesson](../clumsy-reinforcement-learning/examples/train_cartpole_ppo.rs)
defines `centered_reward` beside its training code and uses it for both training
and evaluation. The standard CartPole reward remains unchanged. The
[lesson overview](../docs/src/learn/reinforcement-learning/cartpole.md#improve-the-task-objective)
explains why centering is a separate task-design choice.

## Learn from these environments

Start with the [four-weight CartPole lesson](../docs/src/learn/reinforcement-learning/cartpole.md),
then follow the [PPO progression](../docs/src/learn/reinforcement-learning/ppo-design.md).
The [learning crate overview](../clumsy-reinforcement-learning/README.md) owns the
commands, device selection, example list, and checkpoint scope.

Rendering is deferred. These environments and learning examples require no
graphics context. Classic-control adaptations and licensing are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
