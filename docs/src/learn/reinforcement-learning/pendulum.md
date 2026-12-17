# Pendulum: bounded continuous actions

Pendulum observes the sine and cosine of its angle and its angular velocity.
Its action is a one-element array, `[torque]`. The environment applies the torque
and rewards moving toward upright, reducing angular speed, and limiting effort.
The exact dynamics and bounds belong to `clumsy-gymnasium`'s
[`Pendulum`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-gymnasium/src/envs.rs).

This example uses PPO. Read [the simple CartPole lesson](cartpole.md) and
[the PPO progression](ppo-design.md) first if these learning methods are new.

## Run the example

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-reinforcement-learning \
  --no-default-features --example train_pendulum
```

The complete
[`train_pendulum.rs`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/examples/train_pendulum.rs)
contains the model, action bounds, `ppo_loss`, settings, and collection/update
loop. Device setup follows the
[learning crate overview](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/README.md#run-the-first-lesson).

## What changes for continuous actions

`ContinuousModel<3, 1>` takes three observation features and produces one bounded
continuous action component. It samples a Gaussian latent value and transforms
it into the torque range. Its record retains the information needed to evaluate
that action after the model changes.

The example supplies its own `ppo_loss` to `PpoTrainer::new`. Edit that function
to change the learning loss. The task reward and optimizer settings remain
separate choices. Action transforms and probabilities belong to the
[policy implementation](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/src/policy.rs);
the [PPO source map](ppo-design.md) links return targets and shared optimization.

## Evaluate control quality

This example demonstrates continuous-action training; its PPO settings are not
claimed to solve Pendulum reliably. Compare returns across initial states and
training seeds. Every episode can reach its time limit while the pendulum remains
poorly controlled, so episode length is not a success metric.

Use separate evaluation seeds, keep the reward definition fixed, and change one
training setting at a time. The example is the owner of its actual configuration
and loss expression.

For a different use of pendulum dynamics, see the
[differentiable scientific applications](../../development/higher-order-applications.md).
Those workloads differentiate through a numerical trajectory; this example
learns from rewards without differentiating the environment transition.
