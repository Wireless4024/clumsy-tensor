# Run the scientific examples

Run these Bash commands from the repository root. Cargo builds each selected
example before running it. The CPU entry needs the repository's nightly Rust
toolchain; native builds additionally need the host and device SDKs below.
See [installation](installation.md) for host setup and local path dependencies.
Windows users should start with the [Windows installation guide](windows.md).

## First CPU run

Open [parameter_sensitivity.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs) while the example builds:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity -- \
  --dtype f64
```

The example checks its results against an analytic polynomial: loss JVP `11`,
joint curvature `vᵀHv = 41`, Taylor coefficients `[2.5, 11, 21.5, -3, 2]`, and
retained quadratic-seed gradient `[2, -2]`. The same command accepts `--dtype f32`,
`--dtype decimal128` or `--dtype decimal512`.

For a dynamics workload shared by CPU, CUDA and HIP, run
[scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).
Its verification workload is in [common/hamiltonian.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/hamiltonian.rs):

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example scientific -- \
  hamiltonian-verify --dtype f64
```

It checks oscillator refinement and reversal, a 1,000-step energy bound, a
coupled symplectic Jacobian and pendulum sensitivities. Repeat with `--dtype f32`
for the other floating dtype. Decimal Hamiltonian verification instead uses an
exact polynomial-history fixture; see [the workload and its checks](../tensors/autograd.md#shared-example-and-checks).

The `--no-default-features` recipes select CPU arithmetic
without requesting native kernel images. Setting `CLUMSY_DEVICE` chooses the
execution owner; Cargo features enable backend support. Both matter.

## Compare CPU precisions at a fixed timestep

Run one Verlet rollout with F64, DECIMAL128 and DECIMAL512. The checker needs
Python 3.10 or later and only the standard library. Use an optimized build for
the timing comparison:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example decimal_precision | \
  python3 clumsy-tensor/examples/verify_decimal_precision.py
```

The 64 independent oscillators start at `q = 1/64, 2/64, …, 1`, `p = 0`.
All three precisions represent these inputs and the timestep `h = 1/32` exactly.
After 32 steps the checker compares every position and momentum with an
independent calculation rounded at each operation. It reports maximum absolute
errors against the exact rational Verlet map (**rounding**) and the continuous
solution (**total**). The map itself differs from the continuous solution by
about `8.07e-5` (**discretization**). More digits reduce rounding, but they
cannot shrink that timestep error.

Times cover a batch from the prepared tensors to the returned state, without
gradient recording, input conversion or verification. After one warm-up per
dtype, the example varies the order over 12 rounds. It reports median time and
the median of same-round ratios to F64. Add `input_bytes` to `pool_bytes` for
the tensor data retained between runs of that dtype. The latter counts reusable
buffers after releasing the result. Neither figure measures transient allocations,
metadata or process peak memory.

## Gravity and a two-state quantum system

```sh
CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor \
  --no-default-features --example physics_verlet
```

[physics_verlet.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/physics_verlet.rs)
uses `dynamics::verlet_step` with F64 coordinates on CPU. Each case runs for
one period `T` with `dt = T/128`, then repeats with `dt = T/256`.

- **Gravity.** Set `G = 1` and all masses to one. Place two bodies at opposite
  ends of a diameter or three at the vertices of an equilateral triangle,
  centered at the origin with unit pair separation. Start each at `(x, y)`
  with velocity `√n (−y, x)` for `n` bodies. The exact orbit rotates at
  `√n` radians per unit time, so `T = 2π/√n`. The force calculation excludes
  self-interactions and keeps only the current pair displacements.
- **Quantum dynamics.** Set `ℏ = 1`, `H = [[0, g], [g, 0]]` and `g = 1.25`.
  With `ψ = q + i p`, the Schrödinger equation gives `q′ = H p`, `p′ = −H q`.
  The initial state `(1, 0)` evolves as `(cos(gt), −i sin(gt))` with
  `T = 2π/g`. The example checks both [C128 amplitudes](../tensors/datatypes.md#complex-numbers)
  as well as the transition probability `sin²(gt)`. Probabilities alone
  would miss a reversed sign in the phase.

Maximum errors over a CPU run:

| Quantity | 128 steps | 256 steps |
| --- | ---: | ---: |
| Two-body position error | 2.634e-3 | 6.590e-4 |
| Three-body position error | 3.042e-3 | 7.609e-4 |
| Transition probability error | 9.082e-4 | 2.272e-4 |
| Total probability drift from one | 6.024e-4 | 1.506e-4 |

For both orbits, maximum relative energy drift fell from `1.446e-6` to
`9.064e-8`; relative angular momentum drift stayed below `3e-15`. Verlet is
not exactly unitary. The state is never renormalized, so the measured drift
shows the timestep error, not physical loss of probability.

## Prepare a Bell pair

```sh
CLUMSY_DEVICE=cpu cargo run --locked -j 6 -p clumsy-tensor \
  --no-default-features --example two_qubit
```

A fair coin can reproduce a 50:50 split between `|00⟩` and `|11⟩`. It can't
reproduce their quantum coherence. That's why [two_qubit.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/two_qubit.rs)
checks the relative phase. In the basis `|00⟩, |01⟩, |10⟩, |11⟩`, set `ℏ = 1`
and apply two constant pulses, each with Hamiltonian `P/2` for a duration of `π/2`:

1. `P = X ⊗ X` takes `|00⟩` to `(|00⟩ − i|11⟩)/√2`. The density matrix
   entry `ρ[00,11]` is `i/2`.
2. `P = Z ⊗ I` rotates the first qubit, giving the Bell state
   `Φ+ = (|00⟩ + |11⟩)/√2` up to a global phase. Now `ρ[00,11] = 1/2`.

The F64 model evolves the 15 real expectations `r_AB = Tr(ρ (A ⊗ B))` in
`I, X, Y, Z` order on each qubit, omitting `II` because the trace is one.
An independent [C128](../tensors/datatypes.md#complex-numbers) calculation
evolves `ρ` directly as `U ρ U†`. Both use exact rotations for each constant
pulse, not a timestep approximation.

The example compares all 15 components and checks the trace initially and
after each of eight equal steps per pulse. It uses all 16 pairs drawn from
`|0⟩, |1⟩, |+x⟩, |+y⟩`, so even components that stay zero for `|00⟩` get
tested. For `|00⟩` it also checks both coherences, the final state fidelity
`(1 + r_XX − r_YY + r_ZZ)/4` against one and the six local expectations
against zero. All absolute errors must be below `1e-12`.

On CPU the largest component error was `1.888e-15`, and the Bell fidelity
rounded to `1.000000000000000`. This measures state preparation in a closed
system, not the fidelity of the entire gate.

### Give the pulses a memory

The same command runs [an implicit history solver](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/two_qubit/memory.rs).
Let `s = t/τ` for a fixed reference time `τ`. Each pulse lasts one unit of
`s`. From the same initial product states, solve
`D_s^α ρ = −i g [P, ρ]/2` in Pauli coordinates. Here `g = π/2` is
dimensionless; in physical time the coefficient would be `g/τ^α`.
The [Caputo history](../tensors/caputo.md#differentiate-a-history) starts at
zero and **does not reset** when `XX` switches to `ZI` after `s = 1`.

The solver uses implicit L1 for `0 < α < 1` and its backward Euler limit at
`α = 1`. Compare 16, 32 and 64 steps per pulse at matching times:

| Order | Largest change, 16 → 32 | 32 → 64 | Bell fidelity at 64 |
| --- | ---: | ---: | ---: |
| 1 | 0.06817 | 0.03632 | 0.981096 |
| 0.9 | 0.03969 | 0.02004 | 0.840561 |

Even the ordinary solver loses fidelity at finite spacing. Don't count that
loss as memory. Both final overlaps exceed `1/2`, the maximum for a separable
state. At every sample, the example reconstructs the density matrix and checks
unit trace, Hermiticity and positive semidefiniteness to `1e-12` without
repairing the state. These are numerical checks on a synthetic model, not
evidence for memory in a device.

### Recover the order and pulse gains

[The calibration experiment](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/two_qubit/inverse.rs)
uses two separate shots at unit drive. For `XX` on `|00⟩`, measure
`(ZI, −XY)`; for `ZI` on `|+x,0⟩`, measure `(XI, YI)`. Sample at `1/8`,
`1/4`, `1/2`, `3/4` and `1` of the active pulse. The L1 simulator uses 256
steps per pulse and adds fixed readout errors of at most `0.002` to the
20 scalar observations.

The fitter sees only those readings and the known experiment design. For each
pair, it evaluates the first 32 terms of `Σ (i g s^α)^k / Γ(1 + α k)` rather
than fitting the simulator's own grid. [Gauss–Newton](../training/optimizers.md)
differentiates the series and minimizes half the sum of squared residuals.
The search starts at `(0.85, 1.25, 1.25)` with order restricted to `0.7–1`
and positive gains to `0.5–2`. On CPU it recovered `(0.9090, 1.3767, 0.9367)`
for hidden `(α, g_XX, g_ZI) = (0.91, 1.38, 0.94)`.

The held-out experiment applies **both** pulses to `|+y,0⟩`. Over all 15
components in the second pulse, the 128-step prediction had RMSE `0.00212`
against the clean 256-step simulation at matching times. This tests prediction,
not uniqueness. Unknown drive scaling would be indistinguishable from a gain;
the order is shared across the two calibrated drives, not a recovered general
memory kernel.

### Optimize an entangling gate

A pulse can prepare the right Bell state and still get other inputs wrong.
[The controller](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/two_qubit/control.rs)
targets the entire ideal `XX` then `ZI` gate above. It scores the map from
`s = 0` to `s = 2` with one unbroken history. Each command `u` is in
`[0, 2.5]` and multiplies the fitted gain of its pulse. Starting at
`π/(2 × fitted gain)` capped at `2.5`, the search tests eight neighboring
command pairs within bounds. It halves the spacing from `0.25` over six
rounds, using 32 steps per pulse. Only the fitted model guides the search.

For four levels, [average gate fidelity](https://arxiv.org/abs/quant-ph/0205035)
is `(4 + T)/20`, where `T` is the trace of the simulated map followed by the
inverse ideal gate, acting on operators. The search computes `T` from the
identity and all 15 Pauli directions. A separate C128 simulation evolves the
16 product states by direct commutators and sums past density differences
for L1. It uses the dual basis to compute `T` because the inputs aren't
orthogonal. The two gate scores agreed within `1e-12` on the same grid.

Freeze the commands and run C128 at **64 steps per pulse** with the hidden
parameters, checking trace, Hermiticity and positivity at each step:

| Commands | Average gate fidelity |
| --- | ---: |
| `π/2` on each drive, assuming unit gains | 0.795683 |
| Correct only for the fitted gains | 0.875081 |
| Optimize with memory: `(1.015962, 1.442531)` | 0.888531 |

The optimized gate also gives Bell-state fidelity `0.870128` from `|00⟩`.
Vary the hidden order by `±0.02` and each gain independently by `±5%`.
Across all eight corners the optimized gate scored at least `0.866238`
and beat the uncalibrated commands by at least `0.060380`. It did **not**
always beat gain correction alone: the smallest paired difference was
`−0.002534`. These are finite-grid checks of one pulse pair, not a global
optimum or a robustness guarantee.

## Native build prerequisites

Complete the [LLVM 23 host setup](installation.md#llvm-23-build-host): LLVM
23 development libraries, libclang and a C++20 compiler. With the documented
Ubuntu installation layout:

```sh
export TABLEGEN_230_PREFIX=/usr/lib/llvm-23
export LIBCLANG_PATH="$TABLEGEN_230_PREFIX/lib"
export LLVM_CONFIG="$TABLEGEN_230_PREFIX/bin/llvm-config"
export PATH="$TABLEGEN_230_PREFIX/bin:$PATH"

rustup component add rust-src llvm-tools llvm-bitcode-linker
rustup target add nvptx64-nvidia-cuda
```

The NVPTX target is needed for CUDA. HIP's builder requires rustc and the host
SDK to use LLVM major version 23. Check `rustc --version --verbose` and
`"$LLVM_CONFIG" --version`; follow the installation guide for a different SDK
location. These are build-host dependencies, not requirements of the CPU example.

CUDA also needs a compatible NVIDIA driver and CUDA toolkit assembler. The
configured PTX version is 8.8; the SM helper below selects the GPU architecture,
not a different PTX version. `PTXAS` can select an explicit assembler.

HIP needs the compatible ROCm runtime and SDK, including OCML/OCKL device
bitcode. The first nonempty [ROCm SDK root alias](environment.md#visibility-and-sdk-roots)
selects its root (default `/opt/rocm`), or
`CLUMSY_ROCM_BITCODE` selects the device-bitcode directory. See the
[CUDA](../backends/cuda.md) and [HIP](../backends/hip.md) backend guides for these
runtime and toolchain boundaries.

Keep build and temporary files in the checkout. The shared assembler cache follows
the configured Cargo home, independently of the target directory:

```sh
export CARGO_TARGET_DIR="$PWD/target"
unset CUDAFORGE_HOME
mkdir -p "$PWD/target/tmp"
export TMPDIR="$PWD/target/tmp"
```

## CUDA

Identify the NVIDIA GPU and select its compile target. The helper checks that
rustc supports the requested architecture:

```sh
nvidia-smi --query-gpu=index,uuid,name,compute_cap --format=csv,noheader
source tools/cuda-env.sh --gpu 0
unset CLUMSY_KERNEL_IMAGES
```

`CLUMSY_KERNEL_IMAGES` is unset here so a prior external image directory cannot
replace the selected embedded CUDA images. If visibility settings remap device
ordinals, select the corresponding physical build target and runtime ordinal.

Source: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features cuda,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f64

CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features cuda,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f32
```

`hamiltonian-kernels` selects the UNARY and BINARY operations this workload
needs, for F32 and F64, and the whole DATA and REDUCE families; autograd is part
of every Tensor build. The build embeds selected PTX; first use
assembles each required family and stores the result under `CARGO_HOME/cudaforge`
(or `HOME/.cargo/cudaforge` when CARGO_HOME is absent).
A first run therefore includes compilation and assembly. Subsequent runs can
reuse those artifacts.

## HIP

Identify the actual AMD processor:

```sh
rocminfo
```

For an RX 9070 XT, select `gfx1201` and wave32. Set these values for the GPU you selected; `--wave auto` can instead
probe the compiler's native width on another supported processor.

```sh
hamiltonian_gpu=gfx1201
hamiltonian_wave=32
```

Build the four required image families. The selected UNARY and BINARY builds
include both floating dtypes and pass their own features, so each takes its own
call. DATA and REDUCE use whole-family selection, so one call builds both; their
decimal entries are host-only.

```sh
CARGO_BUILD_JOBS=2 cargo run --release --locked -p xtask -- amdgpu \
  --family unary --gfx "$hamiltonian_gpu" --wave "$hamiltonian_wave" \
  --features kernel-sin,kernel-cos,kernel-sqr,kernel-neg,kernel-uadd,kernel-usub,kernel-umul,kernel-udiv,kernel-identity,dtype-f32,dtype-f64

CARGO_BUILD_JOBS=2 cargo run --release --locked -p xtask -- amdgpu \
  --family binary --gfx "$hamiltonian_gpu" --wave "$hamiltonian_wave" \
  --features kernel-add,kernel-sub,kernel-mul,dtype-f32,dtype-f64

CARGO_BUILD_JOBS=2 cargo run --release --locked -p xtask -- amdgpu \
  --family data,reduce --gfx "$hamiltonian_gpu" --wave "$hamiltonian_wave"
```

Collect the newly built code objects in one immediate directory. The links point
to outputs generated by the commands above:

```sh
mkdir -p target/hamiltonian/hip-images
for family in unary binary; do
  ln -sf "$PWD/target/kernels/$family/$hamiltonian_gpu/release/selected/$family.$hamiltonian_gpu.hsaco" \
    "target/hamiltonian/hip-images/$family.$hamiltonian_gpu.hsaco"
done
for family in data reduce; do
  ln -sf "$PWD/target/kernels/$family/$hamiltonian_gpu/release/$family.$hamiltonian_gpu.hsaco" \
    "target/hamiltonian/hip-images/$family.$hamiltonian_gpu.hsaco"
done
```

Then build and run the [scientific.rs HIP host example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) against that directory:

```sh
CLUMSY_DEVICE='hip(0)' \
CLUMSY_KERNEL_IMAGES="$PWD/target/hamiltonian/hip-images" \
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features hip,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f64

CLUMSY_DEVICE='hip(0)' \
CLUMSY_KERNEL_IMAGES="$PWD/target/hamiltonian/hip-images" \
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features hip,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f32
```

This default-disabled HIP consumer loads the explicit directory; it does not
embed the published HIP images. Enabling `hip` alone does not build these device
images. A selected GPU or required image that is unavailable produces an error.
The result identifies the actual owner and dtype; reporting stages values back
to CPU after the GPU computation.

## Reproduce a clean build

A fresh checkout already has no local build artifacts. To repeat the walkthrough
from an existing checkout, first preserve any reports you want from `target/`,
then remove the build directory and recreate the temporary directory:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo clean
mkdir -p "$PWD/target/tmp"
```

Repeat the CPU command, CUDA setup/run commands, and HIP image builds/run commands
above. Cleaning removes files under `target/`, including generated HIP images.
A shared CUDA assembler cache or Cargo dependency cache outside `target/` is
retained, as are installed Rust/SDK toolchains. The public commands allow
dependency downloads; `--offline` is useful only after those dependencies have
been fetched.

The GPU recipes above cover F32 and F64. The decimal examples in this
walkthrough run on CPU.

## Choose another workload or precision

For measured histories, try the [Caputo L1 example](../tensors/caputo.md#try-five-physical-examples)
on CPU. It includes a thermal order fit and a held-out power prediction.
The [fractional calculus example](../tensors/caputo.md#integrate-a-history)
compares two half integrals with one full integral and combines Taylor and
L1 for derivative orders above one.
For sparse readings, the [inverse fPINN](../tensors/caputo.md#infer-tracer-transport)
fits a tracer field and diffusivity, then selects a fractional order by validation error.

The [autograd example index](../tensors/autograd.md#higher-order-derivatives-and-examples),
[Taylor examples](../tensors/taylor.md#runnable-examples), and
[optimizer applications](../training/optimizers.md#neural-ode-application) give the
other runnable workloads. Newton–CG and Gauss–Newton currently use CPU; native
Hamiltonian fitting uses SGD.

Read [datatype behavior](../tensors/datatypes.md) before changing precision.
`parameter_sensitivity` uses named `--dtype` arguments.
[decimal_li.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/decimal_li.rs) has its own
positional width and backend arguments, for example:

```sh
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --example decimal_li -- \
  128 cpu 20 full
```

For a new scientific expression, reuse Tensor composition and the public
[custom-operation hooks](../tensors/custom-operations.md#scientific-workloads-and-decimal-inputs).
