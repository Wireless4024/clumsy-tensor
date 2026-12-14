# Learn by building

These lessons connect a model, an objective, and an observable result. Start with
the [installation guide](../getting-started/installation.md), then follow a small
example whose loss and training loop you can read together.

| Lesson | Main idea | What to inspect |
| --- | --- | --- |
| [A small neural network](supervised-learning/mlp.md) | Compose modules and optimize a supervised loss | Training error and checkpoint predictions |
| [CartPole with four weights](reinforcement-learning/cartpole.md) | Learn a linear policy from complete episodes | The simple loss, returns, and one update per fresh batch |
| [Progress to PPO](reinforcement-learning/ppo-design.md) | Add a critic and repeated minibatch learning | The explicit PPO loss and what its extra terms do |
| [Your own environment](reinforcement-learning/custom-environment.md) | Connect a concrete task to a learner | Typed observations/actions and task reward |
| [Pendulum](reinforcement-learning/pendulum.md) | Train with bounded continuous actions | Torque and episode return |

`clumsy-nn` supplies modules, typed discrete-action conversion, optimizers, and
checkpoints. `clumsy-gymnasium` owns the environments and parallel CPU simulation.
`clumsy-reinforcement-learning` owns policies, rollout collection, trainers, and
these learning examples. Each example implements its own loss beside the loop
that uses it. The [learning crate overview](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-reinforcement-learning/README.md)
owns commands, device selection, and checkpoint scope. Rendering is deferred.

Compare training with separate evaluation: held-out inputs for supervised
learning, and independent reset seeds for control. Keep the configuration with
the reported error or return.

For related subjects already in the workspace:

- [MAML with fixed SGD adaptation](../development/higher-order-applications.md#maml-with-fixed-sgd-adaptation)
  learns parameters that adapt using a small support set.
- [Fluid fields](../development/higher-order-applications.md#fluid-fields-and-physical-coordinate-derivatives)
  fit velocity and pressure while retaining physical-coordinate derivatives.
- [Scientific examples](../getting-started/scientific-examples.md) cover
  differentiable dynamics, inverse problems, and numerical verification.

Those applications have their own runners and numerical contracts.
