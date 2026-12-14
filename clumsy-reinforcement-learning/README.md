# Clumsy's Reinforcement Learning

Small, explicit learning examples built on typed
[`clumsy-gymnasium` environments](../clumsy-gymnasium/README.md) and shared
`clumsy-nn` models, optimizers, and checkpoints. Start with a linear CartPole
policy and a loss you can read in one function; continue to PPO when its extra
machinery has a purpose.

## Run the first lesson

From the workspace root after the [Rust setup](../docs/src/getting-started/installation.md):

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-reinforcement-learning \
  --no-default-features --example train_cartpole
```

| Example | What it introduces |
| --- | --- |
| [train_cartpole](examples/train_cartpole.rs) | Four-weight linear policy, complete episodes, and one policy-gradient update per batch |
| [train_cartpole_ppo](examples/train_cartpole_ppo.rs) | An actor-critic network, a clipped PPO objective, and repeated minibatch updates |
| [train_pendulum](examples/train_pendulum.rs) | Bounded continuous actions and an explicit PPO loss |
| [train_custom](examples/train_custom.rs) | A task-specific action enum connected to the same PPO training pieces |

Each file contains its model, reward choice, loss function, loop, evaluation,
and checkpoint save. Edit that example to study a setting; the code and its
comments own the precise equations and defaults.

After the [CUDA setup](../docs/src/backends/cuda.md):

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -p clumsy-reinforcement-learning \
  --features cuda --example train_cartpole
```

`Device::from_env()` selects the model's execution owner. Environment simulation
stays on CPU; tensor operations, gradients, and optimizer state use the selected
device. Rendering is deferred.

## Start with one visible objective

The first CartPole example uses `LinearPolicy<CartPoleAction, 4>`. Four learned
weights combine the observation features into an action decision; there is no
bias, hidden layer, or critic parameter. A linear decision is a useful model
family around the upright state, not a guarantee for arbitrary initial states
or changed dynamics.

The example's `policy_loss` weights recorded action log probabilities by
normalized Monte Carlo returns. Its tensor expression and explanation are in
[train_cartpole.rs](examples/train_cartpole.rs). The loop passes that function
to the trainer:

```rust,ignore
let mut trainer = ReinforceTrainer::new(&policy, policy_loss, config).await?;

for update in 1..=updates {
    let episodes = collector.collect_episodes(&mut policy, episode_step_limit).await?;
    let metrics = trainer.update(&mut policy, episodes).await?;
    println!("update={update} loss={}", metrics.loss);
}
```

Collection starts fresh under the current policy and selects complete episodes.
Unfinished tails do not enter the learning targets. The trainer consumes this
batch in one gradient step; the next update requires newly collected experience.
That schedule is part of this simple policy-gradient method.

## Progress to PPO

[train_cartpole_ppo.rs](examples/train_cartpole_ppo.rs) introduces a value
estimate, advantage targets, a likelihood-ratio objective, and repeated updates.
Its own `ppo_loss` contains the actual clipping, value, and entropy expressions.
The example supplies it through
`PpoTrainer::new(&policy, ppo_loss, ppo_config, seed)`.

It also defines `centered_reward` to express a preference for the cart's
position, and uses that function in both training and evaluation. This is a
separate task-design choice from the PPO loss; see
[improving the task objective](../docs/src/learn/reinforcement-learning/cartpole.md#improve-the-task-objective).

The [PPO overview](../docs/src/learn/reinforcement-learning/ppo-design.md) maps
that progression to the source. Changing only the beginner's loss while retaining
PPO's repeated-update schedule would not preserve the beginner method.

## Find the owning code

| Owner | Responsibility |
| --- | --- |
| [`clumsy-gymnasium`](../clumsy-gymnasium/README.md) | Typed environments, rewards, seeded simulation, and CPU parallelism |
| [`clumsy_nn::DiscreteAction`](../clumsy-nn/src/action.rs) | Safe categorical-index conversion for task-specific action enums |
| [`LinearPolicy`, `DiscreteModel`, `ContinuousModel`](src/policy.rs) | Policy networks, typed actions, and observation preparation |
| [`RolloutCollector`, `EpisodeBatch`](src/rollout.rs) | Current-policy collection and episode boundaries |
| [`ReinforceTrainer`, `ReinforceTargets`](src/training/reinforce.rs) | Monte Carlo targets and one full-batch update |
| [`PpoTrainer`](src/training.rs), [`PpoObjective`](src/training/objective.rs) | PPO scheduling and the loss input/output protocol |
| [`TrainablePolicy`, `PolicyEvaluation`](src/training/policy.rs) | Shared differentiable policy evaluation |
| [Shared optimizer state](src/training/optimizer.rs) | AdamW choices, gradient accumulation, and scratch reuse |

Environment reward, differentiable objective, and optimizer are separate choices.
The environment assigns the score; the example's loss converts collected data
into gradients; the shared optimizer changes the model parameters. Exact
numerical and storage contracts stay beside their implementation.

## Evaluation and checkpoints

Evaluate with separate reset seeds and report returns alongside training metrics.
Keep the seed, settings, backend, and build fixed when repeating a run. The
[CartPole lesson](../docs/src/learn/reinforcement-learning/cartpole.md) explains
survival and centering; the
[Pendulum lesson](../docs/src/learn/reinforcement-learning/pendulum.md) explains
why its episode length does not measure control quality. No single favorable
trajectory establishes a reliable training preset.

Models save through the shared NN checkpoint API. The model recipe and weights
support loading again; optimizer moments and live simulation state are not an
exact training-resume checkpoint. Environment construction stays explicit in the
example. Generic [forward capture](../docs/src/models/capture.md) remains a
separate `clumsy-nn` capability.
