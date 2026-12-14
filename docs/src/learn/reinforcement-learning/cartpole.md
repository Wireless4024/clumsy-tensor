# Balance a cart-pole with four weights

CartPole observes the cart's position and velocity and the pole's angle and
angular velocity. Its action is a Rust enum: `CartPoleAction::Left` or
`CartPoleAction::Right`. The environment accepts only that action type.

Start with
[`train_cartpole.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_cartpole.rs).
It uses `LinearPolicy<CartPoleAction, 4>`: four learned weights, no bias, no
hidden layers, and no critic parameters. The loss expression, collection loop,
evaluation, and checkpoint save are visible in that file.

## Run the example

From the workspace root:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-reinforcement-learning \
  --no-default-features --example train_cartpole
```

For GPU setup and its command, use the
[learning crate overview](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/README.md#run-the-first-lesson).
`Device::from_env()` selects model execution; physics remains on CPU.

## Follow the simple update

The policy samples left/right actions from its linear decision score. Collection
runs under fixed parameters and selects completed episodes. The trainer forms
normalized Monte Carlo returns from their rewards. The example's `policy_loss`
uses those returns to weight the sampled actions' log probabilities.

`ReinforceTrainer::update` consumes that batch and applies one gradient step.
The next step uses newly collected episodes. There is no value bootstrap or
repeated pass through the same data. Read the loss equation beside the tensor
operations in the example, and the target contract in
[`ReinforceTargets`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/training/reinforce.rs).

This model family is useful near the upright state. Its simplicity does not
guarantee success across arbitrary initial states or changes to the dynamics.
The exact environment rules belong to
[`CartPole`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gymnasium/src/envs.rs),
with [reference provenance](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gymnasium/THIRD_PARTY_NOTICES.md).

## Read the result

The standard task reward measures survival within the track. A policy can balance
the pole while holding the cart away from the center.

Compare evaluation returns over separate reset seeds. Episode length and cart
position describe behavior; training loss describes the optimization step.
Keep the backend, settings, and build fixed when repeating a run. A successful
episode alone does not establish a reliable preset.

## Improve the task objective

Survival rewards do not prefer the center over another safe position. The
advanced [CartPole example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_cartpole_ppo.rs)
makes that preference explicit in `centered_reward`, a small function supplied
through `Env::with_reward`. Both training and evaluation use it. Its bounded
position cost and the reason for that formula stay beside the function.

These shaped rewards feed the learner's returns and advantages. The simulator
is not differentiated, so adding a standalone position penalty to a tensor loss
would not provide a gradient through the simulated motion. The policy learns
the preference through its action probabilities and the resulting rewards.

## Add complexity when it answers a question

Continue with
[`train_cartpole_ppo.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_cartpole_ppo.rs)
and [the PPO overview](ppo-design.md). That lesson adds a value estimate,
advantage targets, clipping, and repeated minibatch updates. Its own `ppo_loss`
shows every term. The two examples let you study the simpler method first and
then inspect why the next method uses a different objective and schedule.
