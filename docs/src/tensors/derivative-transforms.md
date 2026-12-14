# Choosing derivative transforms

Import these functions from `clumsy_tensor::autograd`.
For a training loop that accumulates into reusable gradient slots, see
[training with autograd](autograd.md). The functional helpers below return the
selected quantities directly. The [higher-order examples](autograd.md#higher-order-derivatives-and-examples)
connect these APIs to parameter sensitivity, an F64 PDE network and decimal Li
coefficients. All use the shared graph and coefficient machinery; dtype-specific
arithmetic and operation availability retain their own contracts.

## Choose the question and result layout

Every terminal function in this table has a corresponding graph variant.
Terminal results are detached. Graph variants retain supported dependencies for
later differentiation; constant or empty results need not have history.

| Practical question | Terminal / graph API | Returned indexing |
| --- | --- | --- |
| How does a scalar loss change with each selected parameter? | `grad` / `grad_graph` | `[input]` |
| How do outputs respond to one joint parameter direction? | `jvp` / `jvp_graph`: `Jv` | `[output]` |
| How do outputs respond to several joint directions? | `jvp_many` / `jvp_many_graph` | `[direction][output]` |
| Which parameter changes affect a weighted combination of outputs? | `vjp` / `vjp_graph`: sum of seeded `J^T u` products | `[input]` |
| What are the sensitivities for several output-weight tuples? | `vjp_many` / `vjp_many_graph` | `[seed tuple][input]` |
| What is one reverse-over-reverse curvature action? | `hvp` / `hvp_graph`: `H^T v` | `[input]` |
| What are several reverse-over-reverse curvature actions? | `hvp_many` / `hvp_many_graph`: `H^T v` | `[direction][input]` |
| What are forward-over-reverse curvature actions? | `hvp_forward_many` / `hvp_forward_many_graph`: `Hv` | `[direction][input]` |
| What are explicit coordinate derivatives, using input-coordinate sweeps? | `jacfwd` / `jacfwd_graph` | `[output][input]` |
| What are explicit coordinate derivatives, using output-coordinate sweeps? | `jacrev` / `jacrev_graph` | `[output][input]` |
| What is the expansion along a polynomial input path using repeated JVPs? | `jet` / `jet_graph` | `[order][output]`, including order zero |
| What are coefficients through an existing supported recorded graph in one walk? | `taylor` / `taylor_graph` | `[order][output]`, including order zero |
| What are the same automatic Taylor coefficients from a callback? | `taylor_with` / `taylor_graph_with` | `[order][output]`, including order zero |

Select all relevant parameters together for a joint Hessian product. The
weight/bias cross terms are part of that product. Both Hessian strategies first
record the loss gradient. Reverse-over-reverse then takes its VJP; forward-over-
reverse takes its JVP. They agree for a smooth scalar loss with a symmetric
Hessian. A custom declared gradient can distinguish their orientations.
There is no singular `hvp_forward` function: supply one direction tuple to
`hvp_forward_many`.

Collections are nested Rust vectors, without an added tensor axis. Each
`*_many` row supplies a complete direction or seed tuple and runs an ordinary
sequential sweep. Hessian collections share their first joint gradient. This
does not promise fused kernels or shared traversal across the later sweeps.
Repeated VJP output positions sum their seeds; repeated JVP/jet outputs remain
repeated positions, and Jacobians duplicate the corresponding blocks.

A Jacobian block has shape `output_shape ++ input_shape`, with logical row-major
coordinates. Scalars add no axes. With `N` selected input coordinates and `M`
output coordinates, forward assembly uses `max(1,N)` sweeps and reverse uses
`max(1,M)`; both materialize `M*N` scalar entries. Fewer sweeps are a useful
starting point when choosing a strategy, but actual operation and replay costs
also matter. Use a product when only a contraction is needed.

## Input domains and graph history

| Family | Input contract |
| --- | --- |
| Gradient, JVP, VJP and Hessian products | Nonempty unique tracked values not computed from one another, each treated as an independent variable whose producer is not traversed; dense F32, F64, DECIMAL128 or DECIMAL512 storage with matching tracked cotangent dtypes. Each direction matches its input, and each seed matches its output, in logical shape, dtype and exact device owner. |
| Dense Jacobians | The selected-input contract above, plus one common dtype from F32, F64, DECIMAL128 or DECIMAL512 and exact owner across all selected inputs and supplied outputs. |
| Jets | Primals are path values, so detached, nonleaf, repeated and aliased inputs are allowed. All primals, coefficients and callback outputs share one exact owner and one dense F32, F64, DECIMAL128 or DECIMAL512 dtype. Each coefficient matches its primal's shape; all coefficient lists have equal length. |

Dense storage does not require a contiguous logical layout. Distinct tracked
leaf identities sharing storage remain independent selected coordinates.
Product helpers do not impose the Jacobian/jet common-owner/common-dtype
restriction across the whole tuple; the actual graph still needs supported
operator and transfer rules. Admission to a transform does not imply identical
operator coverage across these dtypes. See [shared paths and examples](autograd.md#higher-order-derivatives-and-examples),
[operation coverage](backward-coverage.md) and [special-function coverage](special-functions.md).

Automatic Taylor uses the same selected-input and per-seed validation as the
product helpers, with one common coefficient order. Its callback forms also
accept detached, nonleaf and repeated primals while preserving their original
histories. The [Taylor guide](taylor.md) gives their precise calling conventions
and active-path capability checks; a Taylor rule is distinct from a JVP rule.

Gradient and Hessian helpers require a recorded rank-zero loss. Other helpers
take `ConstantOutputs`: use `Reject` normally, and `Allow` when an untracked
output is deliberately treated as constant. This cannot recover accidentally
detached history or admit an unsupported tracked rule. Graph variants enable
derivative recording even inside `no_grad`, but cannot reconstruct a forward
graph that was never recorded.

Seeds and directions are fixed during the current product. Their actual
history remains live in a graph result for a later derivative. For example,
`y=x^3` with direction `v=x^2` gives `jvp_graph(y,x,v)=3*x^4`; a later
derivative of that composition is `12*x^3`. Differentiating a dot product with
an input-dependent seed during the current request would answer a different
question.

Numerical zeros are not absent graph branches. JVP capability checks inspect
reachable tracked histories even when a branch has no seeded tangent.
Zero-coordinate Jacobians still run a zero sweep. Detachment may share storage,
including a direction's view layout; it is not a snapshot. Keep retained primal,
seed and coefficient storage unchanged until all derivative reuse is finished.
Checkpoint regions must satisfy their [explicit dependency and replay contract](checkpointing.md).

Jets supply ordinary polynomial coefficients:
`x(t)=x+a1*t+a2*t^2+...`, with returned `bk=f^(k)(0)/k!`.
The callback runs once initially; checkpoint replay is separate. Higher terminal
orders need graph JVP at intermediate stages, while positive-order `jet_graph`
needs graph JVP at every stage. There is no fixed public order cap, but supported
rules and graph growth constrain usable requests. See the
[Taylor guide](taylor.md) for order zero, constant handling and nonfinite domains.

## Run the parameter-sensitivity cookbook

From the repository root, using the repository toolchain and cached dependencies:

```sh
CLUMSY_DEVICE=cpu cargo run --release --locked --offline -p clumsy-tensor \
  --no-default-features --example parameter_sensitivity
```

The [complete example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/parameter_sensitivity.rs)
runs one shared workload on CPU F32, F64, DECIMAL128 or DECIMAL512. F64 remains
the default; append `-- --dtype f32`, `-- --dtype decimal128` or
`-- --dtype decimal512` to select another domain. It constructs exact integer
and half-integer inputs in the selected type, asserts shapes and independent
expected values, and checks retained coefficients after a later derivative.

Let `X=[[1,2],[-1,1]]`, `W=I2`, and `b=[1,-1]`. Bias is broadcast over rows,
`Y=XW+b`, and `L=0.5*sum(Y*Y)`. Choose the joint direction
`dW=[[1,-1],[2,1]]`, `db=[-1,2]`.

| Quantity | Expected value |
| --- | --- |
| Prediction `Y` | `[[2,1],[0,0]]` |
| Loss `L` | `5/2` |
| Prediction JVP `D=X*dW+db` | `[[4,3],[0,4]]` |
| Loss JVP `sum(Y*D)` | `11` |
| Weight gradient `X^T*Y` | `[[2,1],[4,2]]` |
| Bias gradient, row sum of `Y` | `[2,1]` |
| Weight block of `Hv`: `X^T*D` | `[[4,-1],[8,10]]` |
| Bias block of `Hv`: row sum of `D` | `[4,7]` |
| Joint curvature `v^T*Hv=sum(D*D)` | `41` |

The example calls JVP once for both prediction and loss, then `grad` and
`hvp_forward_many`. It checks both parameter blocks and contracts the returned
Hessian blocks with the original directions. Computing separate diagonal blocks
would miss the cross terms and fail these assertions.

Next choose `W(t)=W+t*dW` and `b(t)=b+t*db+t^2*c`, with `c=[1,-1]`.
Then `Y(t)=Y+t*D+t^2*E`, where `E=[[1,-1],[1,-1]]`. Expanding the squared
loss directly gives:

| Order | Coefficient formula | Value |
| --- | --- | --- |
| 0 | `0.5*sum(Y*Y)` | `5/2` |
| 1 | `sum(Y*D)` | `11` |
| 2 | `0.5*sum(D*D)+sum(Y*E)` | `43/2` |
| 3 | `sum(D*E)` | `-3` |
| 4 | `0.5*sum(E*E)` | `2` |

A quadratic parameter loss can have cubic and quartic coefficients on this
curved path. These coefficients do not imply nonzero third or fourth derivatives
with respect to the linear parameter vector. Raw path derivatives would multiply
each coefficient by its order's factorial; the supplied `c` is half the path
acceleration.

The example tracks `c` and supplies the same coefficient rows to `taylor_graph`
on the recorded loss and to the callback-based `jet_graph`. Both engines are
checked against the exact expansion above with dtype-specific tolerances.
Since the fourth coefficient is `sum(c*c)` for two rows, a later `grad` with
respect to the original `c` is checked against `[2,-2]` for both engines.
The shared example checks these retained seed histories
and confirms that later differentiation preserves the saved coefficients.
