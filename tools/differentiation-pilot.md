# Differentiation correctness pilot

This is a saved-input validity check, **not a differentiation benchmark**. JAX/jet
is an independent correctness oracle. Performance work remains limited to forward
kernel execution in the separate kernel-baseline tools. No derivative, jet, or
Taylor timing is collected here.

The pilot exercises Clumsy's public VJP, JVP, `jet`, and direct-DAG `taylor` APIs,
including their `_graph` variants. It uses F32 and F64 for three forward recipes:

| Recipe | Inputs / coverage |
| --- | --- |
| `cube` | Scalar `x*x*x`; known polynomial coefficients `[8,36,114,291,537]` |
| `broadcast_polynomial` | `(2,3)` and `(3,)`; `x*x*y + y*y`, broadcast reduction and mixed derivatives |
| `smooth_matmul` | Transposed `(2,3)` input, `(3,2)` weight, `(2,)` bias; column sum of `sin(x@w+b) + exp(x@w+b)` |

The fixtures store each primal, cotangent, and four input coefficients as raw
little-endian bytes with shape/permutation metadata and SHA256. The first
coefficient is also the JVP direction. All three engines read those same bytes;
results identify the exact input manifest hash and execution backend. Rust also
records its executable hash; Python references record their library versions.
Logical values are identical even where a reference materializes a view.

## What is checked

- Primal, VJP, and JVP values against independently generated JAX and PyTorch AD.
- Orders **1, 2, 3, and 4**, each requested separately, through both Clumsy `jet`
  (repeated normalized JVPs) and `taylor` (direct whole-series propagation).
- Ordinary polynomial coefficients: `x(t) = x0 + a1*t + ... + a4*t^4`.
  JAX uses `jax.experimental.jet(..., factorial_scaled=False)`. PyTorch uses
  repeated `torch.func.jvp` of the scalar path, normalized at each order. Neither
  reference contains hand-written derivative formulas. The cubic additionally
  checks known coefficients to catch a shared factorial-convention mistake.
- Retained history: a later gradient of the summed VJP with respect to primals
  **and cotangent**, of the summed JVP with respect to primals **and directions**,
  and of the highest coefficient at each requested order with respect to primals
  **and every supplied coefficient**. These checks cover `_graph` semantics, not
  just equality of first derivatives.
- Terminal Clumsy APIs must return detached results. Shapes, finiteness, case
  coverage, output coverage, and same-backend/input identity are mandatory.

Elementwise acceptance uses `abs(actual-reference) <= tol*max(abs(reference),1)`:
F32 `3e-5`; F64 VJP and its later gradients `1e-11`; other F64 results `2e-10`.
These are the existing gates in `tests/functional_autograd.rs`, `tests/jvp.rs`, and
`tests/jet.rs`. Taylor is compared at the stricter jet gate rather than enlarging
its existing `5e-5` test tolerance. Failures are not excused by average error.

JAX F64 is explicitly enabled. The JAX exporter intentionally selects CPU; it
cannot silently become a GPU reference. Cross-backend joins are rejected.
PyTorch is invoked in its own environment, without changing the native C++
benchmark bridge or enabling autograd inside that bridge's inference context.

## Run

From the repository root, choose a fresh output directory and Python executables:

Sources: [Rust exporter](../clumsy-tensor/examples/differentiation_pilot.rs) and
[Python reference and comparison tool](differentiation-pilot.py).

```sh
# Optional isolated environment; keep it and all outputs inside the workspace.
python3 -m venv target/jax-pilot-venv
target/jax-pilot-venv/bin/python -m pip install jax

JAX_PYTHON="$PWD/target/jax-pilot-venv/bin/python"
TORCH_PYTHON=/path/to/existing/torch/environment/bin/python
OUT="$PWD/target/differentiation-pilot-results"

"$JAX_PYTHON" tools/differentiation-pilot.py prepare "$OUT"
cargo run --locked -p clumsy-tensor --example differentiation_pilot -- \
  "$OUT/inputs.json" "$OUT/clumsy.json" cpu
"$JAX_PYTHON" tools/differentiation-pilot.py reference --engine jax \
  --inputs "$OUT/inputs.json" --output "$OUT/jax.json"
"$TORCH_PYTHON" tools/differentiation-pilot.py reference --engine torch \
  --inputs "$OUT/inputs.json" --output "$OUT/torch.json"
"$JAX_PYTHON" tools/differentiation-pilot.py compare --inputs "$OUT/inputs.json" \
  --actual "$OUT/clumsy.json" --reference "$OUT/jax.json" --reference "$OUT/torch.json" \
  --output "$OUT/comparison.json"
```

If the host lacks `ensurepip` but has system pip, create the isolated environment
with `python3 -m venv --without-pip PATH`, then install using
`python3 -m pip --python PATH/bin/python install jax`; no system package changes
are required. Record `pip freeze` with evidence when reproducing a particular run.

Outputs are create-only. The comparison saves per-tensor errors and failed-element
counts, then exits nonzero on numerical failure. Input/schema/coverage errors are
fatal. Keep a failed report; use a new output name after a correction.

The Rust exporter also accepts `cuda` when built with `--features cuda`,
and the PyTorch exporter accepts `--backend cuda`. Compare them separately against
same-backend references; a CPU JAX result is not CUDA-parity evidence.


Focused owner checks (the existing timing test remains ignored):

```sh
cargo test --locked -p clumsy-tensor \
  --test functional_autograd --test jvp --test jet --test taylor
# Real CUDA regression, explicitly selecting only the correctness test:
cargo test --locked -p clumsy-tensor --features cuda --test taylor \
  cuda_unary_coefficients_and_retained_history -- --ignored --exact
```
## Limits

This is a small composed-function pilot, not coverage of every Clumsy operation,
shape, layout, dtype, backend, nonsmooth point, structural-zero policy, alias,
checkpoint, or error path. It does not qualify the full kernel catalogue or a
model. Existing owner tests cover additional API contracts. Extending forward
recipes does not require adding reference derivative formulas, but each engine
still needs the corresponding forward recipe. No speed claim follows from these
correctness results.
