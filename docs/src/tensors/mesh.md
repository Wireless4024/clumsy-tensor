# Values spread over a mesh

`clumsy_tensor::mesh` describes one logical tensor that several owners hold
together. One owner holds some rows of a weight and another the rest; a sum is
finished only when each has added its part. You write the computation once as
a *region*, a function over `MeshValue`s. Every owner runs that same function
on the tensors it holds, and the places where owners must hand data to each
other are named steps of it.

A program enters a `World` and runs the coordinates it finds there. Started
on its own, it runs every coordinate as a task of one thread, and
`LocalExchange` hands bytes over in memory. This also works inside a Web
Worker. Two workers can instead use `World::pair`, one replica each, with a
`MessageChannel` or a WebSocket relay between browsers. See the
[standalone CPU example](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/examples/browser_mesh/README.md).

On a native host, started by
[`clumsy-gang`](../runtime/gangs.md), it is one member of a gang and runs one
coordinate, and `GangExchange` hands bytes over the sessions between the
members. Started as one of several gangs, its gang runs
[one replica](#replicas-in-gangs). The module settles what a split
computation means and computes it, forward and backward. It does not make
anything faster yet: a gang's payloads cross
[as a route carries them](../runtime/gangs.md#how-a-payload-crosses), as host
bytes but for the chunks of 1 MiB or more between two members whose cards
lend each other memory, where a tensor of 4 MiB or more lands with one copy.

## Split a feed-forward block over two slices

```rust
{{#include ../../../clumsy-tensor/examples/mesh_mlp.rs}}
```

```console
$ CLUMSY_DEVICE=cpu cargo run --locked -p clumsy-tensor --no-default-features --example mesh_mlp
the block exchanges 1 value forward and 1 backward
slice 0 holds an output that sums to 5.279976
slice 1 holds an output that sums to 5.279976
slice 0 gets cotangents of the shapes [[2, 8], [4, 8], [4, 8], [8, 4]]
slice 1 gets cotangents of the shapes [[2, 8], [2, 8], [2, 8], [8, 2]]
refused: step 2 (clumsy.mesh.linear) is refused: SpreadsDisagree at operand 0 along the Slice axis; missing step: Before { operand: 0, transition: TakeShard }
```

The same program [runs as two processes](../runtime/gangs.md), one slice in
each, and prints the same sums. Built for it and asked to, the two write the pass as
[spans of one trace](../runtime/gangs.md#follow-a-job-across-its-processes).

Every region goes through the same four steps:

1. **Label the inputs.** A `ValueLabel` describes a value's global shape,
   storage format and `MeshLayout` (how it lies on the mesh). It holds no
   tensor. `Declared::new(label, tracked)` supplies an operand as it is.
   A named state input can also specify an `InputBinding`. Use an array of
   declarations for `[MeshValue; N]` or a boxed slice for `Box<[MeshValue]>`
   when a model supplies the count. The same choice applies to local inputs
   and returned cotangents; outputs are a fixed array in either case.
2. **Dry-run the region.** `dry_run` runs the function on labels alone. It
   returns a `SemanticPlan`, the row of steps and exchanges, or the `Refusal`
   that names the step that does not fit and the transition that would repair
   it. No tensor exists yet, so a refusal costs nothing.
3. **Follow the row at every coordinate.** `follow` runs the region on one
   coordinate's local tensors. Each step is checked against the row first, so
   a coordinate that takes another step is refused instead of answering a
   different question. All coordinates use one pass number and run together,
   as the tasks of one thread do in the example: a coordinate waits at an exchange
   until its peer has sent. A coordinate that is refused, fails or is dropped
   part-way poisons its hand-off, so its peers end instead of waiting. A
   poisoned hand-off carries nothing for any pass, so a retry takes a new
   one. How a wait ends depends on the hand-off:
   - Tasks of one thread share one `LocalExchange`. Nothing times out, and
     the peers of a poisoned coordinate end with its cause.
   - Each member of a gang holds its own `GangExchange`. A wait ends at the
     gang's pass deadline. Poison closes the member's sessions: its peers end
     with a closed session, and the cause is on the standard error of the
     member that met it. `GangExchange::agree` compares the digest of a row
     with every other member, and a program calls it for each row before the
     gang starts. In a gang that
     [serves requests](../runtime/gangs.md#serve-requests), the member that
     accepted one tells the others each pass and they wait for it.
   - In a job of several gangs each member holds a hand-off that keeps the
     exchanges of its own gang as above and carries weights and gradients
     between [replicas in gangs](#replicas-in-gangs). Gang 0 coordinates the window and
     [times the other gangs](../runtime/gangs.md#run-several-gangs-as-one-job).
4. **Send cotangents back.** `Run::backward` takes the cotangent of each
   output and returns one per input. Every coordinate that ran the region
   calls it, again together.

## How a value lies on the mesh

A `MeshShape` has three axes: replica, stage and slice. A `MeshCoord` is one
owner's place on them. Along each axis a value is one of these:

| Along a mesh axis | A coordinate holds | Stated by |
| --- | --- | --- |
| Replica | A copy of the value | `Spread::Replica` |
| Shard | Its pieces of one tensor axis, joined in their global order | `Spread::Shard` with a `PieceMap` |
| Partial | A contribution to a reduction that has not happened yet | The result of `linear_partial` or `sum_squares`; it has its own type, `MeshPartial`. A weighted mean and a maximum before their reduction are a `MeshMean` and a `MeshMax` |
| Pinned | The value, at one index of the axis. The other coordinates hold nothing and pass `None` | `MeshLayout::at` |

A `PieceMap` cuts a tensor axis into pieces and names the holder of each. A
holder's pieces need not be neighbours, and every coordinate of the axis must
hold at least one: a run with an empty shard is refused. Two values line up
when they hold the same pieces, so the weights of the example are cut by
equal maps.

For one contiguous piece per holder, `PieceMap::from_shares(11, &[1, 2, 2])`
cuts at 2 and 6. It rounds each cumulative fraction down, so the last piece
ends at 11, not 10. The shares are positive `u32` weights in holder order;
an empty list or a piece that rounds to zero elements is refused. See
[setting replica shares](../training/mesh-training.md#set-replica-shares) for a training job.

A local tensor is always in this sense. `follow` takes a replica whole and a
shard as the held pieces, and gives its outputs back the same way.

## What a region can do

The [capability page](../features/clumsy-tensor.md#distributed-values) lists
every operation with the layouts it accepts, and the five transitions that
change a layout: `all_reduce`, `reduce_scatter`, `all_gather`, `take_shard`
and `broadcast_from`.

Three mistakes do not compile, because `MeshPartial` has only the operations a
sum can pass through:

- an activation applied to contributions, which is not the activation of
  their sum;
- a bias added to every contribution, which the sum would count once per
  owner;
- a product of two partials, which loses the cross terms.

Reduce first and each of them is an ordinary operation on a whole value. What
the types cannot see, the dry run refuses: operands cut differently, a replica
meeting a shard it does not broadcast over, a value pinned somewhere else. The
last line of the example's output is such a refusal.

Three reductions go beyond the sum of a product. `sum_squares` gives a
`MeshPartial` of a kind of its own, which adds to another sum of squares only.
`weighted_mean` gives a `MeshMean`: each owner holds its share of `Σ w·x` and
of `Σ w`, and a reduction adds the shares up in one exchange and divides.
`max_with_index` gives a `MeshMax`: each owner holds the maximum of its pieces
and where that element sits in the whole axis, and a reduction collects the
candidates, in one exchange for the values and one for the indices, and
chooses among them as one owner would: a NaN before a number, then the greater
value, then the lowest index. Only the selected element gets a cotangent. All
three keep the tensor axes they contract with extent one.

```rust,ignore
// `values` and `weights` have one shape and are cut alike along tensor axis 1.
let squares = values.sum_squares(&[1]).await?.all_reduce(MeshAxis::Slice).await?;
let mean = values.weighted_mean(&weights, &[1]).await?.all_reduce(MeshAxis::Slice).await?;
let (maximum, index) = values.max_with_index(1).await?.all_reduce(MeshAxis::Slice).await?;
```

A region takes its steps one at a time and awaits each before the next. The
row lists them in that order.

## Declaring a local operation

Use [`mesh::local`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/mesh/value.rs) for a stretch
of ordinary tensor math that can run independently on parts of its inputs.
The model calls it the same way on one owner and on slices:

```rust,ignore
let projected = mesh::local(&projection, &[&x, &weight, &gain]).await?;
let result = projected.add(&residual).await?;
```

[`LocalOperation::declare`](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/src/mesh/local.rs) checks the global shapes and formats of all the
input ports, including the frozen ones. It gives the output's shape and
format and names the families of independent units. For example, a projection
can **keep** samples and **sum** groups of heads. For each family, each input
either carries units on a tensor axis or is shared. A gain shared by both
families is a replica along both cuts.

`UnitAxis::shard` translates a `PieceMap` of units into tensor pieces.
Section widths `[2, 1]` put two rows per head in the first section and one
per head in the second. Both sections must assign each complete head to the
same holder, as must every other input carrying heads. A kept axis reuses the
pieces of the first input packed the same way, so adjacent pieces on one
holder still line up with a residual. For other output widths, it scales the
piece boundaries from the first section of the first carrier. The dry run
refuses split units, missing carriers and cuts on undeclared axes. The row
includes the key, version, port names, canonical JSON configuration and
declaration.

`LocalOperation::forward` receives only the local tensors and one `PieceSet`
per family. The operation owns the math and any fallback. The mesh checks the
result against its row and sums each cut of a summed family **before** the
next operation, so the residual above is added once. If the mesh needs to add
terms, the dry run checks that Tensor addition supports the output dtype.
Layout checks cannot prove independence. Compare the output and each gradient
with one owner, as in the [CPU fixture](https://github.com/Wireless4024/clumsy-tensor/blob/main/clumsy-tensor/tests/mesh_local.rs).

Set `LocalOperation::CHECKPOINT` to keep the input ports and recompute the
operation for its derivative instead of retaining its interior tensors.
Borrowing a ZeRO-3 weight always uses replay. Keep the local math repeatable:
the mesh handles the gathers and reductions outside `forward`.

## Going backward

For a [named weight](../training/optimizers.md#values-held-in-parts),
the input label describes storage. `GradientPlacement::Via(layout)` places
the weight first in `layout`, then in the compute view. `Frozen` goes
directly to compute. So do `Replicated { update }` (ZeRO-1) and `Sharded
{ update }` (ZeRO-2): neither needs the update cut to read the weight.
An unchanged layout needs no step. A changed axis uses a broadcast from a
pin or a gather of shards, then takes the requested pieces if needed. This
can materialize a replica; it is not a direct shard-to-shard transfer. On
an axis longer than one a view cannot introduce or move a pin. On a
length-one axis a pin is equivalent to a replica and needs no exchange.
Agreement includes the name, layouts and update cut, even when the sequence
of steps is the same.

On the way back, the ordinary adjoints combine the contributions of the
uses, assemble the specified gradient view and return only the stored
ranges. A broadcast does not sum copies of an already complete gradient.
Sharding along a replica axis of length one leaves the local weight intact.
For [ZeRO-3](#replicas-in-gangs) across multiple replicas, the last gather
is deferred until each use. Backward replays that use and reduces its
contribution directly to the holders, rather than accumulating a whole
gradient for tied weights.

`Declared::tracked` says which inputs get a cotangent, and the dry run derives
the rest under the recording mode around it: a row derived under `no_grad`
tracks no step, so its outputs take no cotangent and a tracked input gets
zeros back. The recording mode around `follow` is not read, and the history a
caller's tensor came with ends at the run. An output of a tracked region is a
leaf: compute a loss on it, read the gradient at the output and pass that to
`Run::backward`.

A cotangent is spread like its value, with a replica where the value is
partial. So the example's activations get their whole cotangent at both
slices, and each weight gets the cotangent of the pieces its slice holds. Its
element type is the one a leaf of that format takes by convention: F32 for
BF16 values. If the last operation inside `local` produces BF16 with a BF16
cotangent, the mesh still combines contributions in F32. The cast adjoint
converts that combined seed once at the local boundary, without changing
the forward value.

The exchanges a backward pass needs are entries of the row, beside the forward
ones. A replica that the slices read together with their shards is owed a
share of its cotangent by each of them, and the block's one backward exchange
carries those shares. Except for ZeRO-2 and ZeRO-3 per-use reduce-scatters,
uses in the same layout share a single local sum. The row carries that sum
through the intermediate layouts in slice, stage, replica order, skipping
unchanged axes. Only the last result is added to the value's cotangent.
A coordinate with nothing to send sends zeros, because silence would leave
its peers waiting.

The agreed row counts uses reachable from the outputs. After the last use
of a value it combines its contributions and releases the local tape for
that step. Ready input gradients and placement transitions take priority
over the next local derivative. `Run::backward` collects all input gradients;
`Run::backward_with` instead hands each tracked, locally held input to an
async callback once, including zeros. One callback can overlap the walk to
the next input. Do not update a weight there: backward may still need it,
and [the window can still be vetoed](../training/mesh-training.md#what-the-driver-settles).

For a [pipeline partition](../training/mesh-training.md#qwen35-text-on-stages)
pinned to one rank, `Run::backward_input` can instead return input 0's
cotangent before `WeightGradients::finish` delivers the named gradients.
This takes whole weights, one replica and one slice. No other unnamed input
may be tracked. A split checkpoint can replay twice, with different ports
tracked. Finish before changing weights; dropping unfinished work cancels
the pass.

`SemanticPlan::cotangent` describes the ranges each coordinate gets back:
storage ranges (the full replica for ZeRO-1), except for ZeRO-2, which
returns only the update ranges. `SemanticPlan::update_shard` describes the
independent cut of a replicated weight for both stages.
AdamW trains these [values held in parts](../training/optimizers.md#values-held-in-parts)
as one owner would train the whole.

## Replicas in gangs

One gang seats the entire mesh in coordinate order. With `clumsy-gang --gangs N`
for *N* greater than one, the gangs of a job are the replicas of the mesh.
The mesh has *N* replicas, gang *g* runs replica *g*, and each gang has one
member for every stage and slice. `World::enter` refuses a mesh with another
number of replicas than the job has gangs, and `World::agree` refuses a row
that was derived for another mesh than the `World`'s.

Cut the sample axis of a batch along the replica axis. Each replica computes
on its own samples. A named weight pinned on replica 0 can be broadcast to
the corresponding slots of the sealed gangs on the way forward. On the way
back each replica contributes its share of the input's cotangent, including
when the region uses a distributed view of a [single owner's weight](../training/mesh-training.md#bind-the-weights). The runtime
sends shares directly to the reducer for the corresponding slot. It adds them
in gang order, including its own in place, and sends every gang the same sum.
This matches the order used in one thread, so the results agree bit for bit
when the devices compute alike.

With every gang present, a named input sharded across replicas can instead
use an all-gather. For [ZeRO-3](../training/mesh-training.md#shard-weights-across-replicas),
the row lists `ExchangeEntry::Gather` at the consuming operand, first for
forward and again before its local backward computation. For a `local` step
with several such ports it gathers them in operand order, runs the local
derivative once and returns each contribution. ZeRO-2 keeps
the weights resident and omits both gathers. In both cases each use sends
a reduce-scatter straight to the gradient owners, which add only the terms
for their pieces in gang order. Even a replica with no seed participates.
ZeRO-1 instead uses the ordinary sum on every replica. For ZeRO-1 and
ZeRO-2, `World::gather_update` distributes the stepped weight pieces
after a commit and before the next window.
`World::agree` refuses other replica-axis traffic such as
forward reductions, activation gathers and sums of activation cotangents.

One gang and several use the same *windows*, the [rounds of the cohort](../runtime/gangs.md#run-several-gangs-as-one-job)
formed when the `World` starts. Slot 0 of gang 0 opens a window on
a version of the state, every process follows its row with the window's
number as the pass, and each closes the window with what it found:

```rust,ignore
let world = World::enter(mesh, &device).await?;
world.agree(&plan).await?;
world.start().await?;
loop {
    let window = if world.opens() {
        if version == last {
            break;
        }
        world.open(version, b"").await?
    } else {
        let Some(window) = world.opened().await? else { break };
        window
    };
    let run = follow(&plan, coord, window.number, &device, world.exchange(), inputs(), region).await?;
    let cotangents = run.backward([Some(seed())]).await?;
    let record = async |decided: &Decided<'_>| write_down(&window, decided).await;
    let outcome = world.close(&window, version, Finding::Holds, &note, record).await?;
    if outcome.verdict == Verdict::Commit {
        version = apply(cotangents);
    }
}
world.finish().await?;
```

The process that opens the windows ends the loop, here at the version `last`.
When it finishes, `opened` gives every other process nothing and they finish
too.

Each process closes the window with a short `note` of its own, and the
process that opened the window decides it. Before any other process hears the
decision, `write_down` is called there, once, with the verdict and
[every note](../runtime/gangs.md#run-several-gangs-as-one-job): it is where a
program writes down what must outlast the decision, and what it returns is
the note on the outcome. Every process passes the same closure, and it runs
in one. When it fails, that process ends its attempt with nothing said, and
no process applies the window. A closure that fails with a refusal refuses
the process, which ends the job with status 78 and no restart. For one that
fails after the process's attempt has ended,
[the build says](../kernels/build-configuration.md#what-a-late-refusal-answers)
what the process leaves with.

A process alone opens and closes the same windows, following every coordinate
it runs together inside each, as step 3 says. It decides each window by what
it found: committed, or skipped when it vetoes. Its notes are held to the
lengths they have in a job of one gang for each replica, so a program that
runs alone says nothing a job could not. A note that is longer, or a record
that fails, ends its windows as it ends a member's attempt: the window stays
undecided and every later call to open, await or close one returns the cause.
`world.replicas(&window)` says which replicas a window has terms of: all of
them alone or in one gang, and those of the gangs that stand in a job of several.
`world.coord_of(gang, slot)` maps a job member's report to its coordinate. A
process alone reports for all its coordinates at once.

What a program gets wrong about its windows it gets wrong in every attempt,
so the process is refused, with status 78 and no restart, alone and in a job
alike: when it opens or awaits a window, or parts, with one still open, when
it awaits a window that it is to open, and when it closes a window that is
not the open one. A job refuses what takes another process to get wrong as
well: a window opened or awaited before the World has started, a second
start, a window opened by a process that is to await it, a payload sent to
another gang, a term of another gang's replica, and a cotangent added across
the gangs outside the window of that number. Over a window that is open or
is not, a sum outside its window and a World that has not started, a process
whose attempt has ended leaves with what ended it instead: a window whose
close failed stays open, and a start that failed starts nothing. A process
alone whose windows have ended was told the cause when they did, and parts
without a refusal. A program whose step failed leaves with that error, and
does not finish first.

A window is committed when every process holds its results, computed from the
window's version, and only a committed window is applied. A spoke gang lost
inside a window makes it void: sums may be partial and shards may be
missing. A row that needs every shard cannot run under a smaller seal.
Otherwise the program can compute the window again under the next number.
A window opened without the lost gang has the sums of the replicas that are
left: what an owner of everything computes when the lost replica's samples
send nothing back. That is the next window when the process that opens it
knows of the loss by then, and the one after when the word of another slot
that found the loss [was still on its
way](../runtime/gangs.md#run-several-gangs-as-one-job). A mean over the
samples is the program's to divide by what is left, which
`world.replicas(&window)` tells it. The gangs of a window are sealed after its
note is taken, so the note cannot say which they are. A program that trains
leaves all of this to the driver in
[Training a mesh program in windows](../training/mesh-training.md), which
opens and closes the windows, weighs the samples and applies the steps.

A gang that was lost and that its launcher started again enters its World as
the gang before it did, and waits for a window. In the process that opens the
windows `world.asking()` names such gangs, and `world.admit(member)` has the
next window sealed with one, so that its replica has a term in the sums again.
The World carries nothing over to the gang and checks nothing of what it
holds. A program takes a gang back only into a window whose state the gang
can come by, and says where in that window's note, which is all the gang is
told. The driver does it with a checkpoint when the program
[says so](../training/mesh-training.md#take-a-lost-gang-back).

## Random values

`mesh::uniform` and `mesh::normal` draw a value inside a region. Each element
is addressed by a `DrawKey` (seed, site and stream) and its index in the
global shape, never by the order of calls. A coordinate therefore draws
exactly the elements it holds and finds the numbers one owner of the whole
value would find there, however the value is cut.

- The row records the site and refuses a second draw with the same one. The
  seed and the stream are run values: every coordinate must pass the same
  ones, and nothing checks that.
- No coordinate enters the address, so the copies of a replica are one value.
  Replicas that need different numbers shard a sample axis along the replica
  axis.
- A drawn value is never tracked. A drawn parameter is the output of one
  region and a tracked input of the next, as in the example.
- A coordinate fills every run of consecutive global indices it holds with a
  launch of its own. A shard along the last tensor axis has at least one run
  per row.
- Uniform values have the same bits on every backend. Normal values have the
  same bits on one backend and build, and agree within rounding across
  backends.

## Limits

- **Host bytes, in memory or between processes.** `LocalExchange` and
  `GangExchange` are the hand-offs, and between the gangs of a job the
  sessions of their cohort. All carry little-endian bytes that the sender
  reads back from its device, and the receiver lands them on its own, but
  for one pair: two members of a gang on one host whose cards
  [lend each other memory](../runtime/gangs.md#how-a-payload-crosses) hand a
  contiguous value from card to card in chunks of 1 MiB or more, which pass
  through no host memory, and a value of 4 MiB or more lands there with one
  copy. A shorter chunk of theirs is host bytes too. Between
  processes they cross [as a route carries them](../runtime/gangs.md#how-a-payload-crosses):
  through memory the two share on one address, and as bytes otherwise, in
  the session's framed TCP or over a fabric the program was built for.
  A member of a gang reads a contiguous value chunk by chunk into the slots
  of the route, from the CPU or from its card, and each chunk lands from its
  slot where the tensor will be. Where two members share their slots the
  value passes through no other host buffer; over framed TCP each chunk also
  passes through the buffers of the session, and a fabric's provider may use
  buffers of its own. A view that is not contiguous is
  copied out first, and so are FP4, U24 and decimal values and whatever a
  dynamic provider holds, which also land through a buffer of their own. A gang's members are
  processes that reach each other over the job's network, and they have run
  on [one machine](../runtime/gangs.md#limits). Each opens the device
  its program chooses, and a launcher's setting
  [can name one](../runtime/gangs.md#write-a-program-for-a-gang).
- **Between gangs only named weight transfers and sums of input cotangents
  cross** inside a window. Anything else that would cross refuses the
  process. In a `World` of one gang, or of a
  process alone, the replicas hand their shares to each other as its slices
  do. A gang that was lost joins again only when the
  program [takes it back](#replicas-in-gangs). A `World` weighs nothing:
  `world.replicas(&window)` says which replicas a window is left with, and
  the [training driver](../training/mesh-training.md#what-the-driver-settles)
  weighs their samples. The rotating reduction has run on the CPU. See
  [replicas on other devices](../training/mesh-training.md#replicas-on-other-devices)
  for the scope of the CUDA and HIP measurements.
- **A gang carries one ordered pass at a time.** A `LocalExchange` keeps
  several passes in flight apart by their keys. Between two members of a gang
  one transfer moves each way at a time. Independent runs can ask for each
  other's payloads and end the attempt naming both keys. The
  [pipeline schedule](../training/mesh-training.md#qwen35-text-on-stages)
  orders the microbatches within one pass. Stage peers run the same row in
  lockstep on the replica and slice axes. Only pipeline hand-offs use the
  routes between stages.
- **A split sum is added in another order.** Two owners agree with one owner
  within rounding, not bit for bit. The forward pass of a World of one,
  `MeshShape::ONE`, is the plain arithmetic bit for bit.
- **Local operations** return one dense value. Inputs are dense or frozen
  Q8_0 matrices held by whole rows, with no change of placement. The operation
  must support the local formats and device and owns any decoding. There
  are no built-in mesh operations for normalization or attention. The
  [Qwen3.5 decoder](../training/mesh-training.md#qwen35-text-on-slices)
  declares its own. Its [three-axis window](../training/mesh-training.md#replicas-stages-and-slices)
  checks cotangents on CPU and on two shared CUDA and HIP cards.
- **An input is never a partial.** A region takes replicas, shards and pinned
  values, and may hand back a `MeshPartial`. A `MeshMean` and a `MeshMax` are
  reduced inside the region.
- **Four kinds of partial.** A sum and a sum of squares add to their own
  kind only. A weighted mean and a maximum take nothing but `all_reduce` and
  `reduce_scatter`. A total weight of zero divides by zero as it does for one
  owner. `sum_squares` and `weighted_mean` take F32 and F64, `max_with_index`
  also BF16, and the tensor axes they contract may be cut along one mesh axis.
- **A maximum travels whole.** Every coordinate holds one candidate from each
  owner while it chooses, and `reduce_scatter` of a maximum sends what
  `all_reduce` sends before each coordinate keeps its pieces. The maximum uses
  only operations the CPU, CUDA and HIP have, and has run on the CPU.
- **Checked on the CPU**, with F64, F32 and BF16 values. Card tests include
  a small BF16 Qwen3.5 training window and a block like the one above in F32 as a
  [gang](../runtime/gangs.md#limits), with CUDA at slot 0 and HIP at slot 1,
  a value of several chunks handed between those two cards either way,
  and a job that trains such a block in F32 and F64 with
  [a device for each replica](../training/mesh-training.md#replicas-on-other-devices).
