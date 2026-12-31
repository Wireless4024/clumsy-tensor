# Placing layers on devices

The inference CLI reads `--placement` first, then `CLUMSY_PLACEMENT`; an explicitly
empty flag overrides the environment. Transformer library callers pass the
specification through `ModelLoadOptions::placement`. Constructors do not read
that variable implicitly. See [environment readers](../getting-started/environment.md)
and [model integration limits](../inference/limitations.md#weight-loading-and-placement).

The same logical groups support [concurrent weight loading](concurrent-loading.md)
through Clumsy's owned runtime. Construction and execution use the same async
API without that optional loader; callers provide the executor boundary.

Use `Placement` when model groups need different concrete execution owners or
bounded streaming. It implements the VarBuilder backend; it is not a synthetic
automatic device.

Construct supported modules from `placement.builder(dtype)`, finalize and resolve
their groups, then call `materialize_resident`. Construction and resolution use
metadata; they do not load numerical payloads. Constructors requiring real weights
during discovery fail explicitly rather than receiving placeholder tensors.

Resident materialization performs [allocation preflight](resource-preflight.md)
before its first payload read. `resident_plan()` lets callers combine the
resolved backing with their own state and workspace before admission.

## Owners and defaults

Supply an ordered, nonempty list of `PlacementOwner::new(id, device, weight_budget)`.
Create each device once and retain its clones. With no profile, every group uses
the first owner and resident policy. CPU is not inserted as a fallback.

An owner ID is application-local. Duplicate IDs, repeated aliases of the same
execution owner, invalid rules, and budgets exceeding the owner's hard limit are
errors. Budgets apply to supplied owners, not a global physical-GPU quota.

Each CUDA/HIP owner also retains its own immutable completion policy. Clones and
upload streams share that policy; cooperative and blocking owners can coexist in
one placement. `Placement::from_profile` retains
the supplied default owner but constructs additional owners using their normal
initialization defaults, including `CLUMSY_GPU_COMPLETION`. Those new owners do
not inherit the supplied owner's explicit options. Use `Placement::new` with
explicitly configured owners to choose mixed policies. See
[GPU completion](../runtime/completion.md).

## Group declaration

A constructor calls `vb.with_group(kind, callback)` before requesting weights.
The group takes ownership of the builder. Use `vb.pp(...)` for a child or
`vb.clone()` if the caller also needs the same builder afterwards.
The builder prefix identifies the group; `kind` is a descriptive selector. An
explicit parent group absorbs its child Linear groups. A normal container does
not create a group automatically.

```text
MoE container (ungrouped)
    router
    expert 0 (one group containing its projections)
    expert 1 (a separate group)
    expert 2 (a separate group)
```

Do not wrap the whole MoE in a group when experts must load independently.
Canonical tied weights can belong to several groups without merging those groups
or duplicating the same physical replica on one owner. A group is one admission
and protected execution unit, not necessarily one allocation or file read.

## External profiles

Only an explicitly supplied profile is used. `PlacementProfile::from_json` parses
text; `load(path)` reads the requested file. `Placement::resolve` applies a profile
to existing owners, selecting their IDs and optionally lowering their budgets.

`Placement::from_profile(source, default, &profile, weight_budget)` binds a profile's `default_compute` and rule
`compute` selectors before group resolution. It retains the supplied default
device and opens additional devices named by those selectors, using
`DeviceSelector` spellings such as `cpu` or `cuda(0)`. Group validation happens
during `resolve`, after model declarations. Both paths use the caller-supplied
checkpoint source.

```json
{
  "format": "clumsy.placement.v1",
  "weight_blocks": { "compact": 1048576 },
  "default_residency": "streamed",
  "weight_budgets": { "primary": 67108864 },
  "host_cache_bytes": 0
}
```

This example assumes a supplied owner named `primary`. `weight_blocks` selects
one positive byte limit: `{"compact": n}` charges the populated extent, while
`{"fixed": n}` charges the full block. Omit it or use `null` for individual
allocations. See [weight blocks](streaming.md#fixed-capacity-weight-blocks).

Rules use an exact `group`, a group `prefix`, or a `kind` selector plus `compute`
and optional `residency`. Exact group rules win over prefix rules, prefix rules
win over kind rules, then defaults apply. Two prefixes that select the same group
are an error. Omitted rule residency means resident.
Unknown or ambiguous selectors fail. A member cannot be split out of an indivisible
group by a profile.

## Logical weights

`Linear::weight()` returns `&Weight`. Metadata, reshape, and permutation are
available even when a logical weight is absent. `as_tensor()` borrows direct
resident state; `acquire()` obtains a group-protected `WeightLease` for a logical
weight. Call `finish()` to observe completion errors. Escaped Tensor clones retain
physical storage and can prevent eviction.

Typed and erased module entry points share the execution-group hook. A custom
grouped module retains `vb.execution_group()?`; child modules reuse the active
parent acquisition. Ordinary resident modules keep their direct path.

Protected resident/deferred groups support tracked activations and explicit
[resident training state](../training/resident-models.md). Call
`materialize_training()` instead of `materialize_resident()` when the weights
themselves need gradients and updates. Streamed groups still reject training and
tracked inputs, and captured placement execution remains unsupported. Synchronous
group acquisition stays available independently of the optional concurrent loader.

Runnable consumer: [placed_mlp.rs](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-nn/examples/placed_mlp.rs). Continue with
[streaming and budgets](streaming.md).
