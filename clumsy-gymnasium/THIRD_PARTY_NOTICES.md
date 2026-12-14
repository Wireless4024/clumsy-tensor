# Third-party notices

Original Clumsy code retains MIT OR Apache-2.0. Adapted Gymnasium portions
retain MIT. The package license expression is `(MIT OR Apache-2.0) AND MIT`.
Linked dependencies retain their respective terms.

## Classic-control environments

The CartPole and Pendulum dynamics, constants, reward conventions and observation
definitions in `src/envs.rs` are Rust adaptations of the following Gymnasium
sources at commit **68c3f95def1b9d91922db5363a28dc1d4a83a960**:

- [gymnasium/envs/classic_control/cartpole.py](https://github.com/Farama-Foundation/Gymnasium/blob/68c3f95def1b9d91922db5363a28dc1d4a83a960/gymnasium/envs/classic_control/cartpole.py)
- [gymnasium/envs/classic_control/pendulum.py](https://github.com/Farama-Foundation/Gymnasium/blob/68c3f95def1b9d91922db5363a28dc1d4a83a960/gymnasium/envs/classic_control/pendulum.py)
- [Upstream license](https://github.com/Farama-Foundation/Gymnasium/blob/68c3f95def1b9d91922db5363a28dc1d4a83a960/LICENSE),
  retained in full as [LICENSE-GYMNASIUM](LICENSE-GYMNASIUM).

Upstream CartPole credits Rich Sutton et al. and the cart-pole problem of
Barto, Sutton and Anderson. Its source identifies the earlier
[pole.c reference](https://perma.cc/C9ZM-652R). Upstream Pendulum credits Carlos
Luis. The preserved license copyrights are OpenAI (2016) and Farama Foundation
(2022).

The Rust adaptation separates simulation from rendering, exposes typed actions
and observations, incorporates an explicit episode limit, validates finite
inputs, and rejects stepping an ended episode. Its internal physics state is
`f64` and its observations are `f32`. CartPole uses explicit Euler and reward
one including the terminating step; Pendulum uses its clipped new angular
velocity for the angular update and computes reward from the old state and
clipped torque.

Reset sampling uses Clumsy's shared deterministic Philox4x32-10 stream, not NumPy's
generator. Equal seed values do not promise identical initial states to Python
Gymnasium. The package does not claim drop-in Python Gymnasium compatibility.
Sutton–Barto alternative rewards, adjustable physical constants, rendering
assets, Python wrappers and upstream vector implementations are not imported.

The episode adapters, logical seed derivation and Rust-facing wrapper types
are original implementation work. The dynamics checks in
`tests/environments.rs` use analytic reference values and independently stated
episode invariants; no upstream test fixtures are shipped.

## Linked RNG interfaces

The `rand` 0.10.3 and `rand_core` 0.10.1 dependencies are licensed under
MIT OR Apache-2.0. Simulation sampling uses `clumsy-compute`'s Philox stream;
no Rand generator implementation is copied into this package. The shared compute package retains its own Philox
mathematical references and known-answer-vector notices.
