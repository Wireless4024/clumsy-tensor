# Activation checkpointing

Activation checkpointing exchanges retained forward activations for recomputation
during backward. It is unrelated to saving model weights or optimizer state to a
checkpoint file. Use `operation::checkpoint::region` around a deterministic region
whose intermediate activations are expensive to retain.

With `region`, the original forward executes without an interior tape. The region retains its
explicit boundary inputs, output metadata, and repeatable callable. Differentiation
creates independent per-input identities, replays the region with recording, then
evaluates the same ordinary VJP or JVP rules. Terminal backward uses detached local
leaves. Graph derivatives use identity edges to the original inputs and stop the
local walk at those ports, preserving their history for later derivatives.

## Checkpoint the custom MLP

The [custom MLP](custom-mlp.md) supplies its own first-order VJP. This wrapper reuses
that exact operation, including its stable activation derivative. Output contracts
come from the operation's existing metadata resolver, not from its storage dtype:

```rust
{{#include ../../../tools/custom-mlp-example/src/checkpoint.rs}}
```

Run [checkpoint.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/tools/custom-mlp-example/examples/checkpoint.rs) from the repository root:

```sh
CARGO_TARGET_DIR="$PWD/target" cargo run --locked --offline \
  --manifest-path tools/custom-mlp-example/Cargo.toml \
  --example checkpoint -- cpu
```

Enable `cuda,hip` and select `cuda` or `hip` for native execution. The
example's README describes the numerical image requirements.

The complete program checks a nonuniform cotangent and all five original input
and parameter gradients against the ordinary custom MLP. Its counters distinguish
original forward, reconstructed save state, and the existing VJP:

```rust
{{#include ../../../tools/custom-mlp-example/examples/checkpoint.rs}}
```

## Region contract

`region(&inputs, output_specs, replay)` takes fixed arrays of boundary inputs and
`OutputSpec`s. The callable returns an array of Tensor outputs in the corresponding
slot order. Explicit metadata keeps primal storage and cotangent precision separate;
an unrecorded forward cannot infer an arbitrary operation's gradient dtype. The
original and replayed output shape, layout, origin, representation and owner must
match the declarations. Replayed tracked outputs must also accept the declared
cotangents. No silent casting or shape repair occurs.

`inferred_region(&inputs, replay)` takes a slice of boundary inputs and no
declarations. Use it for a module whose installed parameters decide both the
number of ports and the cotangent precision of its outputs, such as a decoder
block with optional adapters. Its original forward records normally. The region
reads each output's value and cotangent contract from that result, then detaches
the outputs. One region's interior tape therefore exists until its forward
returns. Replay, validation and the other rules in this chapter are the same as
for `region`.

Every numerical dependency, including frozen weights, belongs in `inputs`, not in
a hidden Tensor capture. The closure may retain owned configuration and construct
fresh custom operations each time; those operations need not be Clone, Copy, Send
or Sync. First-order CPU/CUDA/HIP backward retains its declared cotangent contracts.
Graph VJP, terminal/graph JVP and automatic Taylor replay require matching dense
primal/cotangent domains on tracked ports and differentiable outputs.
Shared transform admission includes F32, F64, DECIMAL128 and DECIMAL512.
CPU provides decimal numerical entries; the CUDA/HIP catalogues do not export
them. Native decimal work therefore fails at kernel lookup, without a separate
dtype guard in replay.
Every boundary value and output specification shares one concrete owner:
cloning a native device preserves that owner; constructing the same adapter
ordinal again does not. Prepare cross-owner inputs before entering the region
so the existing transfer edges remain outside it. Mixed-owner operations
*inside* replay are not qualified.

Operations inside any replay still require their own selected numerical entries.
The [Native scientific execution](../development/scientific-native-gpu.md)
describes the CUDA/HIP image requirements and current decimal support limits.

Only reachable output cotangents seed the recomputed graph. One multi-root request
uses the same reverse traversal and invokes each shared inner producer once.
Repeated output positions and repeated input identities accumulate correctly;
dropped siblings do not prevent another output from differentiating. Replayed
inputs have independent per-port identities, with their original cotangent
contracts; contributions return to the original graph edges afterward. Nonleaf
ports keep their original chain rule, and distinct leaf identities sharing
storage remain independent coordinates.

The boundary explicitly requests derivatives for its tracked input ports. A port
disconnected in replay returns a structural zero, finalized as a present zero on an
otherwise inactive leaf, following the custom-operation contract. It does not clear
earlier contributions in an accumulation window. This is distinct from omitting a
parameter entirely: existing optimizers distinguish an absent gradient from a
present zero. Frozen ports remain unrequested. Concrete zero-valued cotangents
still execute numerical backward; they are not scanned and skipped.

## Graph derivatives and direct JVP

The public functional APIs select unique tracked values not computed from one
another, leaf or not. A checkpoint may take nonleaf or repeated boundary inputs
internally, independently of that public contract:

```rust
# clumsy_runtime::block_on(async {
use clumsy_tensor::{Tensor, OutputSpec, ValueSpec, Result};
use clumsy_tensor::operation::checkpoint::region;
use clumsy_tensor::autograd::{grad, grad_graph};
let x = Tensor::from_slice(&[2.0f64], &[])?.with_grad()?;
let a = x.sqr().await?;
let output = OutputSpec { value: ValueSpec::of(&a), cotangent: a.gradient_spec() };
let [y] = region(&[a], [output], async |[a]| Ok([a.sqr().await?])).await?;
let first = grad_graph(&y, &[&x]).await?;
assert_eq!(first[0].as_slice::<f64>()?, [32.0]);
assert_eq!(grad(&first[0], &[&x]).await?[0].as_slice::<f64>()?, [48.0]);
# Ok::<(), clumsy_tensor::Error>(())
# }).unwrap();
```

Graph VJP retains the actual incoming seed history. `jvp_graph` retains both
primal and actual direction histories; seeds and directions are held fixed
during the current transform. Later differentiation includes their dependencies.
For checkpointed `x^3` with direction `x^2`, the tangent is `3*x^4` and its
later derivative is `12*x^3`. Numerical-zero directions keep their history;
absent directions remain absent and do not introduce zero-times-NaN arithmetic.

Both JVP modes, graph VJP and nonzero-order automatic Taylor prepare every
reachable region before running derivative callbacks, including inactive
branches. Preparation replays once, validates all declared output metadata,
checks all differentiable replay outputs
for supported rules, and recursively prepares nested regions. The subsequent
sweep consumes that prepared state without replaying it again. An unsupported
interior therefore rejects even when its eventual tangent or cotangent is
structurally absent. A dropped sibling does not seed a cotangent, but all declared
differentiable siblings participate in this region-level preflight.

Prepared state belongs to one request and is released after use or an inactive
skip. This can retain several reconstructed tapes during global preflight.
Returned graph derivatives may also retain replay-created values. These modes
have different peak and retained memory behavior from terminal backward;
the first-order memory measurements below do not establish savings for them.

Multi-direction JVP helpers validate every external direction tuple first, then
prepare a fresh plan for each sequential sweep. Prepared replay state is consumed
and is never reused across directions. Forward-over-reverse Hessian helpers build
one joint gradient tuple first; if it retains original checkpoint outputs, later
direction sweeps replay those regions as well. Repeated outputs share their
producer's single invocation within a sweep. A numerical-zero direction still
executes its tangent rule, while a structurally inactive region is prepared for
strict preflight and skips the tangent callback. See
[multiple directions](autograd.md#multiple-directions) for result ordering,
validation, retained graphs and failure semantics.

Multi-seed reverse helpers likewise validate all external tuples before replay.
Each row gets a fresh gradient store and consumed replay state; repeated roots
share one producer invocation within that row. Reverse Hessian batches build
one joint first gradient before their reverse rows. Selected disconnected leaves
do not prune the seeded output walk. Numerical-zero seeds remain active values;
structural-zero cotangents skip terminal replay, while graph mode still prepares
reachable regions before that zero is known. No JVP capability is required by
these reverse helpers. See [multiple reverse seeds](autograd.md#multiple-reverse-seeds).

Dense Jacobian assembly uses those same ordinary product sweeps: one per input
coordinate for `jacfwd` and one per output coordinate for `jacrev`. A zero total
in the chosen direction executes one numerical-zero witness, preserving the
requested terminal/graph capability and replay semantics. It does not skip
sweeps merely because the opposite coordinate domain is empty. Repeated output
positions each add reverse rows, but share their producer within a single row.
For an active nested outer/inner region and `K` sweeps, the fixture observes
`1+K` outer calls, `1+2*K` inner calls and `K` derivative callbacks, including
the original forward. A numerical-zero row is still active; a structural-zero
reverse contribution can retain terminal lazy replay. Graph blocks may retain
basis and replay-created values across sweeps. See
[dense Jacobian blocks](autograd.md#dense-jacobian-blocks).

## Automatic Taylor replay

`taylor` and `taylor_graph` propagate ordinary polynomial coefficients through
a prepared replay. Each tracked boundary position receives a fresh local
identity, so repeated handles and dependent nonleaf ports preserve the intended
cut semantics. Actual supplied coefficients retain their histories; they are
seeds for this propagation, not additional traversal roots.

Frozen integer masks and indices can be explicit boundary inputs without
becoming numerical Taylor series. Nondifferentiable output slots receive no
series. A differentiable output disconnected from the selected coefficients
remains structurally absent until public result assembly supplies correctly
shaped zeros. This skips inactive downstream callbacks and avoids introducing
operations such as zero multiplied by infinity. Explicit numerical-zero
coefficients remain active.

Every returned coefficient must match its replay output's logical shape,
dtype and exact owner. Graph mode retains histories for later differentiation;
terminal mode returns detached results. Unsupported interior Taylor rules
reject during global preflight when the region containing them lies on a
path from a selected input to a requested output; the interior is then
checked along every path from a tracked region input to a differentiable
output, even an unused one. A region constant along that path is neither
checked nor replayed. Order-zero Taylor returns the original values without
replay or Taylor capability checks. Terminal backward retains its existing
lazy replay behavior.

## Replayability and failures

The callable must execute equivalent numerical work on replay. Do not branch on
recording mode, Tensor identities, mutable global state or a newly advanced RNG.
Do not mutate boundary values, update running statistics, perform archive/cache
side effects, or hide trainable parameters inside the closure. Metadata validation
does **not** prove that two executions returned identical values. Boundary tensors
are live shared values, not snapshots or version-checked copies. These obligations
also apply to custom operations invoked inside the region.

Each derivative request creates fresh replay state. For terminal backward,
temporary interior saves are released before contributions reach the enclosing graph, subject to the existing
native last-use/completion ownership rules. Error and unwind paths use the normal
gradient-window contract: an earlier valid window survives failure before outer
state changes, but failure after an outer contribution invalidates the whole window.
Reset and redo all losses in that window. Reset does not recover a failed device,
revoke retained Tensor aliases or roll back partial numerical writes.

Native replay uses the existing queue resource retention and result-owned device
handles; it adds no checkpoint-specific fence. Dropping caller and replay handles
before readback is qualified for terminal backward, graph VJP and both JVP modes.
This does not measure peak device memory or make replay preparation a transaction
that rolls back already submitted numerical work.

Reachable tracked captures are rejected by the local boundary walk, including an
original input captured instead of using its supplied replay port. This check
cannot detect every frozen capture or side effect; replayability remains the
caller's obligation. Actual graph seeds must also have matching cotangent
signatures, including when a replayed output is locally constant.

Existing CPU/CUDA/HIP mixed-cotangent first-order replay remains supported.
Graph VJP, JVP and automatic Taylor use the matching-domain contracts above;
backend execution evidence is recorded separately. Arbitrary closure
serialization/capture, automatic RNG preservation, stateful replay and streamed
mutable training remain separate capabilities. A captured region call rejects
explicitly and leaves capture invalid even if the error is caught.

## Choosing boundaries and measuring memory

Checkpoint blocks or several layers, not necessarily the entire model as one region.
Replaying the entire model can reconstruct the same large tape and fail to lower peak
memory. Conversely, very small regions retain many boundary activations and add replay
overhead. Compare both retained activations after forward and peak live payloads during
backward on the actual model; callback counts alone are not memory evidence.

The ignored `tools/custom-mlp-example/tests/checkpoint_memory.rs` fixture uses six
MLP blocks and externally observable phase boundaries. Its numerical pass checks
gradients, not memory. Allocator/driver observation separately measures requested
payload allocation/release, excluding preexisting input/parameter/seed/control
buffers. Count shared storage once, and distinguish live payload ownership from
allocator caches, reserved memory and asynchronous native-free completion. No
unconditional throughput or whole-model memory-saving guarantee is implied.

The [PyTorch checkpoint documentation](https://docs.pytorch.org/docs/stable/checkpoint.html)
describes replay-equivalence and RNG pitfalls; [JAX's rematerialization guide](https://docs.jax.dev/en/latest/gradient-checkpointing.html)
illustrates the placement tradeoff. Their implementations are not Clumsy acceptance evidence.
