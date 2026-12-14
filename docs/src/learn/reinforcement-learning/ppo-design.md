# Progress from a simple policy gradient to PPO

Start with [CartPole's four-weight policy](cartpole.md), then open
[`train_cartpole_ppo.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_cartpole_ppo.rs).
This page maps the additional learning machinery to its owners. The precise
loss equation and numerical reasoning stay beside `ppo_loss` in that example.

## What changes

The first lesson learns from normalized Monte Carlo returns and takes one step
per fresh batch of completed episodes. PPO adds a critic, advantage estimation,
a likelihood-ratio objective, and several shuffled passes over a rollout.
These are a coordinated objective and update schedule.

Collection keeps the policy fixed while environments produce actions and
rewards. For each training minibatch, the policy reevaluates the recorded actions
with gradients. The example's `ppo_loss` computes its clipped policy term, value
term, and entropy term. The trainer runs backward and applies the shared NN
optimizer. Evaluation drives a separate environment without updating parameters.

## Keep the choices visible

| Decision | Owner | Meaning |
| --- | --- | --- |
| Task reward | `Env::step` or `Env::with_reward` | Which behavior earns a higher score |
| Differentiable objective | The example's `ppo_loss` | How experience produces a learning loss |
| Parameter update | Trainer configuration and shared AdamW | How gradients change parameters |

The example implements the actual tensor expressions and passes its function
directly to the trainer:

```rust,ignore
let mut trainer = PpoTrainer::new(&policy, ppo_loss, ppo_config, seed).await?;
```

The [Pendulum](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_pendulum.rs)
and [ReachTarget](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_custom.rs)
examples own their loss functions too, so each lesson can change independently.
The shared
[`PpoObjective` protocol](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/training/objective.rs)
receives `PolicyEvaluation` and fixed `PpoTargets`, then returns `PpoLoss`.
The trainer validates that result before optimizer writes.

## Improve the task objective

The advanced CartPole example also defines `centered_reward` beside `ppo_loss`.
It expresses a preference that survival alone does not reward, then feeds the
shaped rewards into returns and advantages. Read
[the CartPole explanation](cartpole.md#improve-the-task-objective) for that
distinction; the exact cost and its rationale live in
[`train_cartpole_ppo.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_cartpole_ppo.rs).

## Find the owning code

| Start here | Responsibility |
| --- | --- |
| [Training examples](https://github.com/Wireless4024/clumsy-tensor/tree/main/clumsy-reinforcement-learning/examples) | Concrete setup, visible loss expressions, loop, evaluation, and saving |
| [`DiscreteModel`, `ContinuousModel`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/policy.rs) | Actor-critic networks and typed action boundaries |
| [`PpoTrainer`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/training.rs) | PPO minibatch scheduling and validation |
| [`TrainablePolicy`, `PolicyEvaluation`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/training/policy.rs) | Shared differentiable policy evaluation |
| [`RolloutBatch::advantages_scaled`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/rollout.rs) | Reward units, value targets, and episode boundaries |
| [Shared optimizer state](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/training/optimizer.rs) | AdamW moment/epsilon choices, gradient accumulation, and scratch reuse |
| [`BatchBuffer`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/batch.rs), [`TensorPool`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/pool.rs) | Input overwrite boundaries and backward-scratch lifetime |

Change one loss term or training setting and compare evaluation returns while
keeping other settings fixed. PPO loss and clipping diagnostics help explain
an update; they are not substitutes for measuring the task's behavior.
