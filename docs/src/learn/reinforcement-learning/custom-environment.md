# Train on your own environment

An environment owns its state, observations, actions, and rewards. A policy
turns observations into actions. The learning example defines a differentiable
loss and a loop that uses it. The complete
[`train_custom.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_custom.rs)
shows an original ReachTarget task using PPO. Begin with
[the simpler CartPole lesson](cartpole.md) if policy-gradient training is new.

## Run it

From the workspace root:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-reinforcement-learning \
  --no-default-features --example train_custom
```

Read the before/after evaluation alongside the training metrics. ReachTarget is
a small task for following the code; its result does not establish that the same
settings will solve a more complex control problem.

## Give the task its own action type

```rust
clumsy_nn::discrete_actions! {
    pub enum Movement { Left, Stay, Right }
}
```

The macro implements the shared
[`clumsy_nn::DiscreteAction`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/action.rs)
contract. The model converts a selected output index into `Movement`; the environment
can match the named actions directly.

Implement [`clumsy_gymnasium::Env`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gymnasium/src/env.rs)
with an observation type and that action type. `reset(seed)` returns the initial
observation. `step(action)` advances the state and returns the next observation,
reward, and episode-ending flags. Preserve the final observation before reset.

The example's `DiscreteModel<Movement, 2>` connects its action enum to two observation
features. `ContinuousModel<FEATURES, ACTIONS>` supports bounded array actions.
These models live in the
[learning crate's policy module](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/policy.rs);
the simulation remains independent of the chosen learner.

## Connect collection and learning

The example constructs `clumsy-gymnasium`'s `Simulation` from concrete environments and passes
it to the learning crate's `RolloutCollector`. Its own `ppo_loss` contains the
actual learning expression and is passed to
`PpoTrainer::new(&policy, ppo_loss, ppo_config, seed)`. Collection and update then
alternate in a normal loop. Action and observation types connect these pieces
at compile time; no central list of environments is needed.

If only the desired behavior changes, compose a reward with
[`Env::with_reward`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gymnasium/src/env.rs).
The [CartPole objective discussion](cartpole.md#improve-the-task-objective)
links an example-owned `centered_reward` function and explains how shaped rewards
reach the learner. To change the differentiable loss, edit the example's
`ppo_loss`; see [the PPO overview](ppo-design.md#keep-the-choices-visible) for its
input/output protocol.

Evaluate with a separate environment and reset seeds. A saved model does not
serialize arbitrary Rust environment state or resume a running experiment.
For another network or rollout record, the learning crate's `BatchPolicy` and
`TrainablePolicy` are the extension points; the PPO overview links their owners.
