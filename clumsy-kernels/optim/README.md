# Clumsy's Optimizer Kernels

`clumsy-kernels-optim` owns optimizer configuration, validation and coefficient
preparation, and the F32 AdamW recurrence its kernels run. `clumsy-compute` supplies
datatypes, precise division, traversal and kernel descriptors; it does not own
optimizer algorithms.
The same family crate exports a host rlib and CUDA and AMDGPU artifacts. The aggregator
reexports it as `clumsy_kernels::optim` and identifies its image as `OPTIM`.

Building this crate needs nightly Rust; the [installation guide](../../docs/src/getting-started/installation.md#rust-toolchain)
names the tested toolchain.

The family also exports blockwise dynamic-8-bit AdamW moments
(`clumsy_adamw_bnb8_f32`, `clumsy_adamw_bnb8_bf16`, `src/bnb8.rs`). Their contracts
are documented in that module.

The [generated capability table](CAPABILITIES.md) derives entry names and
parameter dtypes from the typed declarations, and states the BNB8 gradient flag
contract. Its current ragged matrix is the supported rule. Configuration types
and forward storage types imply no additional entry combinations. The owning
test checks the table and provides an explicit regeneration command.

`AdamWConfig` (`src/scalar.rs`) and `SgdConfig` (`src/config.rs`: learning rate,
momentum, weight decay and their validation) are generic over `OptimizerScalar`, the
working precision of configuration, moments and updates: F32, F64 and, with the
`bigdecimal` feature, `BigDecimal`. Its `try_*` arithmetic checks for failure
in the working precision; for decimals that is the default rounded context,
not the scalar `exact_*` contract.

## AdamW numerical contract

For a present gradient `g` and that parameter's positive update count `t`,
CPU/CUDA/HIP execute one F32 recurrence:

```text
p *= decay
m = lerp(m, g, 1 - beta1)
v = fma((1 - beta2) * g, g, beta2 * v)
denominator = sqrt(v) * correction2_recip_sqrt + epsilon
p = fma(-step_size, direction / denominator, p)
```

For ordinary AdamW, `direction = m`. Fixed-momentum NAdamW uses the prepared
Nesterov correction documented in `AdamWConfig`; the stored moment remains `m`.
Host preparation computes decay, step size and reciprocal square-root bias
correction in F64 from the effective F32 configuration, then rounds once to F32.
The update count stays `u64`. Preparation occurs once outside the element loop.

The first-moment `lerp` uses its stable small/large-weight forms. The second
moment scales the gradient before the second multiplication, avoiding an
overflowing unweighted square when the weighted result fits F32. Full square
root and division and the prepared reciprocal are common to every backend.
The pinned PyTorch CPU outputs provide tolerant comparisons for this stable
ordering, alongside independent F64 and hand-derived equation checks. The
implementation does not promise a backend's exact reference rounding sequence.

Decay is decoupled from moments and epsilon is outside the square root. There is
no AMSGrad, clipping, loss scaling or stochastic rounding in this dense entry.
Element division uses compute's explicit `div_full` and square root uses the target's
ordinary F32 square root; no arithmetic policy changes this recurrence.
Backend rounding is not promised to be bit-identical.
Nonfinite tensor values propagate through ordinary arithmetic; there is no
finite-value scan or numerical-zero shortcut. In particular, a zero gradient is
still an update. Missing gradients are a higher-level NN selection decision.

`AdamWConfig` requires finite nonnegative learning rate and weight decay, their
finite product, finite betas in `[0, 1)`, and finite positive epsilon. Defaults are
learning rate `0.001`, betas `0.9`/`0.999`, epsilon `1e-8`, and weight decay `0.01`.

## ABI and ownership

`AdamWArgs` is one by-value parameter containing four `Global` handles, a `u64` length
and prepared coefficients. Parameter, first moment and second moment are writable;
gradient is read-only. Each addresses `len` initialized F32 elements in the same
execution space. All four storage regions must be disjoint. Length zero returns
without accessing pointers.

The reference mapping assigns one element per job and uses the shared grid-stride
traversal. It is O(n), with no scratch storage or kernel allocations. The launch
policy prefers 256 work-items per workgroup and caps the grid at four workgroups per compute unit.
This is a correctness baseline without optimizer throughput claims.

`clumsy_tensor::optim::AdamWUpdate` validates dtype, exact shape, execution owner,
contiguity, untracked moments, pairwise storage disjointness and borrow availability.
The readable gradient may have a nonzero offset. CUDA and HIP hold all four
access guards through enqueue; updates preserve the live parameter/moment owners.
There is no rollback on a backend failure. Complete old backward work before
mutating parameters. See [AdamW](../../docs/src/training/optimizers.md) for named state,
selection, failure markers and checkpoint continuation.

## Build and verify

`std` supplies host runtime linkage. The core has no allocation-backed preparation
feature. Optional `serde` serializes the configuration and is not enabled for the
normal NVPTX artifact. `panic-messages` forwards to compute.

```sh
cargo test -p clumsy-kernels-optim --release --features std,serde
cargo test -p clumsy-tensor --release --features cuda --test adamw -- --include-ignored
cargo xtask cuda --family optim --sm 89 --ptx 8.7 --release --line-info
cargo xtask amdgpu --gfx gfx1036 --family optim
```

The CUDA command is an explicit target example; select the intended SM/PTX pair.
Family tests include hand-derived multi-step values, null-pointer empty work,
configuration rejection and serialization. Tensor tests compare multiple steps
against an independent F64 oracle across empty, tail and large grid-stride sizes,
preserve offset guards, and reject invalid mutation contracts before writes.

The production HIP module owner exposes this same F32 recurrence, and Tensor routes
HIP AdamW through it.
