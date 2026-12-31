# Training resident models across devices

Protected resident model groups can participate in ordinary Tensor autograd.
Activations move through the group's explicit preparation boundary; gradients
return to each original value's concrete owner. The automatic-transfer convenience
switch can remain off. Placement policy stays in an explicitly selected external
profile, not in weight payload headers.

Choose which state the optimizer should own:

| Weight state | Setup and derivative behavior |
| --- | --- |
| Frozen protected weights | Use ordinary `materialize_resident` or acquire a deferred group. Tracked activations differentiate through the unchanged frozen weights. |
| Frozen resident base, trainable Linear adapters | Select [exact Linear scopes](lora.md#resident-adapters-through-auto-or-placement) before building. `materialize_training()` returns only their factors. |
| Trainable projection masters (QAT) | Call `placement.configure_qat_projections(&targets, format)` before declaring weights. `materialize_training()` returns only the selected masters, with F32 gradients; export them with `ExportRequest::Qat` (`ggml`). See [QAT training and export](../models/quantized-models.md#training-and-export). |
| Trainable protected state | Call `materialize_training()` after `resolve`, before ordinary acquisition or concurrent loader setup. It returns the authoritative `VarStore` used by the logical groups. |
| Selected full-rank weights | [Choose scopes](#select-full-rank-weights) before materialization. The same store holds the frozen weights, without tracking them. |

Both `Resident` and `Deferred` policies protect loaded weights from eviction.
Full-parameter `materialize_training` explicitly loads both; it does not defer mutable state to
the inference cache. `Streamed` groups still reject training or tracked inputs
before loading or reserving payloads.

## Select full-rank weights

`FullRank` selects from the complete parameter list before a device loads its
share. For example, train every other decoder layer and one more projection:

```rust,ignore
use clumsy_nn::{FullRank, WeightKinds};

let selection = FullRank {
    subtrees: (0..depth).step_by(2)
        .map(|i| format!("model.layers.{i}").into_boxed_str()).collect(),
    matrices: ["model.layers.1.mlp.down_proj".into()].into(),
    kinds: WeightKinds::All,
};
```

Use `model.layers` for all layers, or list just the desired subtrees.
`model.layers.1` does not include layer 10. An exact matrix scope selects only
its rank-two `.weight`, not the bias. `WeightKinds::Matrices` also limits
subtrees to rank-two weight leaves; `All` includes norms and biases. Paths use
the model's actual weight names, including its prefix. Aliases and overlapping
paths select the same canonical weight once. Empty selections and paths with
no eligible weight fail. Already disabled and encoded parameters stay frozen.

For a resident Auto model, set `mode: LoadMode::Training` and
`full_rank: Some(selection)` in `ModelLoadOptions`, without LoRA or QAT. For
`Placement`, call `placement.select_full_rank(&selection)?` after `resolve`
and before `materialize_training`. The store retains the original declarations
for saving; reapply the selection on load. `parameters()` includes frozen
dense parameters with updates disabled. Their operations still differentiate
with respect to tracked inputs.

For a [mesh program](mesh-training.md#bind-the-weights), call
`placement.select_full_rank(&selection)?` before `placement.mesh_parameters()?`.
If you build the inventory yourself, use `selection.select(&mut parameters, &aliases)?`
before `Parameter::place`. Use `StateAliases::new()` when there are no aliases.

On a dense HF Qwen3.5 model with tied embeddings, `lm_head` selects the same
embedding weight once, both on a resident model and in the
[mesh binding](mesh-training.md#qwen35-text-on-slices). The tie adds no alias
to the saved checkpoint.

## Canonical state, not mutable replicas

[`materialize_training`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/src/placement/training.rs)
without an adapter selection creates BF16/F32/F64 dense parameters on their resolved
owners. Logical groups retain those same Tensor handles, so updates through
the store are visible on the next forward. Repeating `materialize_training`
returns the same state identities; it does not reread the source or create new
gradient leaves. Aliases and parameter policies remain canonical.

This initializes declared weight state, not a full training-resume session.
Undeclared archive entries, arbitrary source metadata and optimizer state are not
restored by this method. Select the existing model/state resume APIs separately
when resuming an already serialized training session.

A canonical state entry must have one resolved owner in this initial training
path. Two tied groups requesting independent mutable replicas on different owners
are rejected before payload reads. Different parameters and groups may use
different owners. This does not implement distributed parameter synchronization.

Logical `Weight::reshape` and `Weight::permute` remain metadata-only before loading.
When a weight is tracked, acquisition replays those semantic transformations from
the canonical parameter, rather than making a raw view that loses provenance.
Inference keeps its untracked view path.

Packed Q8 parameters remain frozen and are excluded from mutable optimizer
enumeration. Their selected reconstruction policy is preserved while activation
gradients propagate; this is not QAT, packed-code training, or full QLoRA. Each
subsequent operation still needs its own
supported numerical signature. Narrow-output bias addition is not automatically
made trainable by frozen-Q8 support.

## Run the complete example

Run [resident_training.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/resident_training.rs) from the repository root:

```sh
cargo run --locked --offline -p clumsy-nn \
  --example resident_training -- cpu cpu
```

For two GPU owners:

```sh
cargo run --locked --offline -p clumsy-nn --features cuda,hip \
  --example resident_training -- cuda hip
```

The example constructs a tiny two-layer model, resolves its placement, loads
canonical training state, composes row gathering and slicing/concatenation, and
fits an affine target. It checks every parameter gradient's owner and reloads the
updated state on CPU. The existing AdamW implementation is unchanged: one optimizer
per owner consumes a selected parameter subset and keeps its moments on that owner.
The example saves model state only, not a complete multi-optimizer resume archive.

```rust
{{#include ../../../clumsy-nn/examples/resident_training.rs}}
```

## Lifetimes, errors, and memory accounting

Whole-state initialization validates policy before reading and publishes no
partial training store if a payload, alias, representation, or source-generation
check fails. A failed load leaves the placement failed; recreate it with a valid
source rather than interpreting partial state as ready.

The ordinary group lease completes forward submission as before. Autograd
retains the exact Tensor owners required by backward after the lease ends; protected
resident weights do not become evictable. Dropping the model or placement does not
free values still retained by the graph. No new cache pinning or replica system is
introduced.

Parameters and other saved values are live shared storage, not snapshots or
version-checked copies. Complete every backward that needs the old values before
mutating them. A failed gradient window retains the ordinary reset-and-redo
contract; neither placement nor optimizer updates provide rollback.

Weight and staging budgets do **not** include activation tapes, gradients, optimizer
moments, or driver-reserved memory. Reserve those separately. Source-read counts,
protected-weight bytes and lease counts describe Clumsy's owned work, not total RSS
or device memory. No throughput improvement follows merely from correct placement.

## Saving and concurrent loading

Save full-parameter updates through the returned `VarStore`. Ordinary copies
read immutable source ranges and reject a full-parameter training load rather than
exporting stale original weights. Model recipe and optimizer-resume handling remain
with the existing model/state APIs; bounded mutable placement export is not
implemented here.

The optional `WeightLoader` accepts tracked activations for protected resident or
deferred **frozen** groups. Its existing asynchronous completion and all-member
publication rules remain. Mutable training-state initialization currently uses
the direct-loading path and rejects a configured immutable concurrent loader.
Captured, streamed, stateful checkpoint replay and higher-order model transforms
remain separate capabilities.

## Saving and resuming a concrete SmolLM3 training run

Keep the original model configuration with the state checkpoint. Construct the
model from training-owned BF16 variables, and construct AdamW's F32 state
builder from the same `VarStore`, with a stable prefix such as `optimizer`.
Saving that shared store includes model parameters, optimizer buffers and
counters.

To continue, restore the store with `LoadMode::Training`, recreate the model
through `Model::from_variables`, and recreate AdamW with the same configuration
and state prefix. Select a KV format supported for full-sequence training;
Auto training defaults to BF16. The concrete
[Smol model and `with_kv_format`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/smollm/smollm3.rs)
own the current BF16/FP8 admission rules.

The [training/resume check](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/tests/smollm3_training.rs)
shows the complete continuation and compares the next update with an
uninterrupted run. [`TransformerModel::sft_loss`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-transformer/src/model.rs)
scores text on fresh state and delegates shifting and masking to `causal_lm_loss`.
Skip all-masked examples.
See [strict optimizer resume](optimizers.md#named-state-and-strict-resume) for
incomplete updates and state-policy compatibility.
