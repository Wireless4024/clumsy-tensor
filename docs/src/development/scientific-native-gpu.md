# Scientific execution on CUDA and HIP

The `scientific` example uses one explicitly selected CPU, CUDA or HIP owner
for inputs, parameters, solver controls and numerical work. Start with
[Run the scientific examples](../getting-started/scientific-examples.md) for
installation, architecture selection and complete image-building commands.

The broader scientific training application uses F64. Focused Hamiltonian
workloads also support F32, and dedicated decimal consumers use DECIMAL512.
Decimal Tensor kernels are host-only; the CUDA/HIP family catalogues do not
export decimal entries. See [build configuration](../kernels/build-configuration.md)
and the [decimal numerical contract](bigdecimal-scientific.md#numerical-contract).

## Select the execution owner

`CLUMSY_DEVICE` selects `cpu`, `cuda(0)` or `hip(0)`; CPU is the default.
A requested GPU or required kernel image that is unavailable produces an error.
Reporting may read detached values back to CPU, but that does not change the
owner of the integration, derivatives or updates.

For CUDA, follow the [CUDA setup](../getting-started/scientific-examples.md#cuda)
to select the actual GPU architecture. Selected PTX is embedded during the build
and assembled when first used. Leave `CUDAFORGE_HOME` unset: the assembler cache
uses `CARGO_HOME/cudaforge`, or `HOME/.cargo/cudaforge` when CARGO_HOME is absent.

For HIP, follow the [HIP setup](../getting-started/scientific-examples.md#hip)
to build the selected images for your AMD processor and collect them under
`target/hamiltonian/hip-images`. `CLUMSY_KERNEL_IMAGES` selects that immediate
directory. Enabling the host `hip` feature alone does not build device images.

The Hamiltonian selection contains UNARY, BINARY, DATA and REDUCE.
Other workloads may need TERNARY, NN, INDEXING or CONV as well. Match the
operation and dtype dependencies of the workload rather than reusing an
unrelated image directory.

## Symplectic Hamiltonian verification

`hamiltonian-verify` uses the public
[Verlet step and retained energy adapter](../tensors/autograd.md#symplectic-hamiltonian-dynamics).
F32/F64 run oscillator, coupled-Jacobian and pendulum checks.
Decimal CPU checks use an exact polynomial-history fixture.

After completing the native setup above, run
[scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs).
The shared verification workload is in [common/hamiltonian.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/hamiltonian.rs):

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features cuda,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f64

CLUMSY_DEVICE='hip(0)' \
CLUMSY_KERNEL_IMAGES="$PWD/target/hamiltonian/hip-images" \
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features hip,hamiltonian-kernels \
  --example scientific -- hamiltonian-verify --dtype f64
```

Use `--dtype f32` for the other floating dtype. The `hamiltonian-kernels`
feature selects the floating operations this workload needs, without requesting
the full kernel catalogue or decimal GPU exports; autograd is part of every
Tensor build.

The `hamiltonian` integration test also provides the ignored `native_floats`
entry. It rejects CPU selection and checks that states and derivative results
retain the selected owner.

### Learned-potential fitting

`hamiltonian-fit` learns a scalar potential from trajectories using retained
force derivatives. Its native optimizer is typed SGD. The optional
[Gauss–Newton driver](../tensors/autograd.md#gaussnewton-fitting-on-cpu)
requires CPU and rejects a selected GPU.

The same Hamiltonian images cover the polynomial energy, residual normalization
and updates; no OPTIM family is needed. For example:

```sh
CLUMSY_DEVICE='cuda(0)' cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features cuda,hamiltonian-kernels \
  --example scientific -- hamiltonian-fit --dtype f64
```

Sources: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) and
[common/hamiltonian_fit.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/hamiltonian_fit.rs).

For HIP, use the corresponding host features and image environment from the
previous section, replacing the trailing task with `hamiltonian-fit`.
See [learning a potential](../tensors/autograd.md#learn-a-potential-from-trajectories)
for the objective, diagnostics and acceptance criteria.

#### Neural fitting on the same images

Add `--potential neural` to [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) to select the four-unit sine network:

```sh
CLUMSY_DEVICE='hip(0)' \
CLUMSY_KERNEL_IMAGES="$PWD/target/hamiltonian/hip-images" \
cargo run --release --locked -j 2 -p clumsy-tensor \
  --no-default-features --features hip,hamiltonian-kernels \
  --example scientific -- hamiltonian-fit --potential neural --dtype f64
```

Its broadcast operations, Sin/Cos derivatives, retained backward and SGD use
the same four families. A different network may need additional operations
and their higher-order derivative rules.

#### Position-only observations on native devices

Add `--observe position`. Initial position and momentum remain known; only
future position enters the objective. Full reference momentum is supplied
separately to evaluation. The shared
[observation contract](../tensors/autograd.md#position-only-observations)
defines projection, normalization and recovery criteria.

For a bounded update check, add `--iterations 2` to either native command.
A few decreasing-loss updates establish neither full recovery nor convergence.
The CPU Gauss–Newton route and native SGD route have separate stopping behavior.

#### Learning initial momentum on native devices

Add `--learn-initial-momentum` with `--observe position` to train the initial
momentum block together with the potential. Each rollout reads the current
parameter block; known held-out initial conditions remain separate.

The same native image selection supports these bounded SGD updates.
Complete native joint convergence remains unqualified. See
[joint fitting](../tensors/autograd.md#learning-initial-momentum-with-the-potential)
for the parameter layout, identifiability limits and CPU optimization route.

## Higher-order behavior

Checkpoint graph VJP, terminal/graph JVP and automatic Taylor replay admit
matching dense F32, F64, DECIMAL128 and DECIMAL512 domains. Decimal numerical
entries are host-only, so their GPU requests fail at native kernel lookup.
Region inputs and output specifications share one exact owner. Every reachable
interior operation must support the requested transform.

Nonzero-order Taylor prepares reachable checkpoint regions before coefficient
callbacks, including nested regions and declared differentiable outputs.
Actual coefficient handles retain their histories. Structurally absent
coefficients remain distinct from explicitly supplied numerical zeros.

Coefficientwise transfer returns later gradients through the recorded transfer
edges. Mixed-owner decimal transport remains a separate support boundary. See
[checkpointing](../tensors/checkpointing.md),
[Taylor mode](../tensors/taylor.md) and [transfers](../runtime/transfers.md).

## Decimal neural ODE

`ode-verify --dtype decimal512` uses exact decimal inputs, portable GEMM and
certified Tanh. It computes a finite Taylor rollout, parameter gradients,
a Hessian-vector product and derivatives through supplied directions.

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- \
  ode-verify --dtype decimal512
```

Sources: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) and
[common/decimal_neural_ode.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_neural_ode.rs).

Reports preserve coefficient/scale pairs without routing inputs through F64.
The [neural ODE contract](bigdecimal-scientific.md#a-decimal512-neural-ode-workload)
separates primitive rounding, finite-map error and continuous ODE discretization.
The fixed fixture is not the broader training application's checkpoint envelope.

## Decimal Taylor-Green

`physics-verify --dtype decimal512` constructs exact coordinates and parameter
tails, evaluates coordinate jets and differentiates PDE residual objectives:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked -p clumsy-tensor \
  --no-default-features --example scientific -- \
  physics-verify --dtype decimal512
```

Sources: [scientific.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/scientific.rs) and
[common/decimal_taylor_green.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/common/decimal_taylor_green.rs).

The [Taylor-Green contract](bigdecimal-scientific.md#decimal512-taylor-green-fields-and-jets)
defines ordinary, zero-reference and tail-relative error gates.
This workload evaluates derivatives at an expansion point; it does not train
a PDE model or establish continuous PDE discretization accuracy.

For native compilation, `taylor-green-kernels` selects the F64 workload's
operations and support families, including INDEXING for its narrow adjoint.
The decimal workload remains CPU-only.
HIP images still require explicit builds and a complete image directory.
The Hamiltonian image selection does not cover this workload.

## Exact decimal time grids and ODE coefficients

`decimal-grid-verify` exercises exact constructors, uniform/explicit/normalized
grids and both coefficient engines, including live control and direction
histories. See [time grids and coefficients](bigdecimal-scientific.md#exact-decimal512-time-grids-and-ode-coefficients).

## Exact decimal normalization and diagnostics

`decimal-normalization-verify` uses the shared affine normalizer, physical-coordinate
jets and residual reporting. Detached norm/array diagnostics execute after readback;
live fields and jets remain on the selected owner.
See [normalization](bigdecimal-scientific.md#exact-decimal512-normalization-and-diagnostics).

## Exact decimal state and reference files

`decimal-checkpoint-verify` uses the shared Session and strict coefficient/scale
codec. Restored tensors are fresh and untracked; callers rebuild numerical graphs.
See [checkpoint and export contracts](bigdecimal-scientific.md#exact-decimal512-checkpoints-and-reference-exports).

## Exact decimal observations and inverse fitting

`decimal-inverse-verify` fits damping, rotation and a produced initial state
against exact fixed observations through both coefficient engines.
This is bounded finite-map fitting, not a guarantee of parameter recovery or
continuous-solver accuracy. See the
[observation contract](bigdecimal-scientific.md#exact-decimal512-observations-and-inverse-fitting).

## Exact decimal neural observation fitting

`decimal-neural-observations-verify` combines the shared Tanh MLP, ODE engines,
observation loss, exact SGD and Session on CPU, using Tanh/TanhSlope and
decimal GEMM.
See [neural observation fitting](bigdecimal-scientific.md#exact-decimal512-neural-observation-fitting).

## Exact decimal trajectory regularization and refinement

`decimal-regularization-verify` exercises live trajectory weights, mesh controls
and fixed-horizon refinement. Its
[regularization contract](bigdecimal-scientific.md#exact-decimal512-trajectory-regularization-and-refinement)
separates state truncation from penalty quadrature.

Run these dedicated consumers with the CPU command pattern above, replacing
the task and omitting `--dtype`; each selects DECIMAL512 internally.
For example, use `-- decimal-grid-verify`. Their decimal numerical entries,
including [portable GEMM](bigdecimal-scientific.md#portable-gemm-contract),
are host-only.

## Application checkpoint continuation

The shared Session retains the exact owner and homogeneous F64 or DECIMAL512
dtype from its parameter templates. F64 uses its bit-preserving envelope;
decimal state uses a versioned coefficient/scale envelope.
Restoration validates schema, metadata, values, producer, protocol and RNG state.

Backend, ordinal and dtype must match the saved state. Checkpoints do not
silently migrate between CUDA and HIP, and do not promise hardware-independent
or cross-backend bitwise reproduction. Save/resume and evaluation-only replay
retain those same constraints. The MAML application remains CPU-only.

## Scientific workloads and independent references

The broader F64 application includes `navier-stokes`, `cylinder`, `neural-ode`,
`neural-dynamics` and `inverse-dynamics`. Contract and diagnostic tasks include
`verify`, `dynamics-verify`, `coefficient-verify`, `rollout-verify`,
`controls-verify`, `grid-verify`, `inverse-verify`, `order-probe`,
`accuracy-probe` and `diagnostics-verify`.

Cylinder tasks and ordinary `verify` require the prepared dataset. Run
`tools/prepare-higher-order-data.py --dataset cylinder`, followed by
`tools/prepare-cylinder-data.py`, with NumPy/SciPy available.
Broader workloads need their own kernel selection beyond the Hamiltonian bundle.

For the dataset-free independent F64 comparisons, run the `verify` task with
`CLUMSY_HIGHER_ORDER_VERIFY=1`; other scientific tasks reject this setting.
Unset it before returning to ordinary training or diagnostic tasks. See the
[independent reference workflow](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/higher-order-verify.md).

The JAX/SciPy references run on CPU and are reported separately from the selected
execution owner. `CLUMSY_HIGHER_ORDER_PYTHON` selects another Python environment
containing NumPy, SciPy and JAX. Numerical implementation comparison and learned
physical or discretization accuracy remain distinct checks.

## Current limitations

The complete scientific training application is not dtype-generic.
Dedicated decimal consumers do not imply support for every controller,
operation or backend. General decimal indexing/scatter, mixed-owner decimal
transport and large scientific GPU learning studies remain separate work.

Decimal Exp2 and Cbrt are registered elementary functions with derivative
rules; see the
[elementary contracts](bigdecimal-scientific.md#base-two-exponential-and-real-cube-root).
Extend applications using supported operations and derivative rules, preserve
exact decimal inputs, and compare against independent high-precision references.
Casting F64 data cannot recover source digits that were already lost.
